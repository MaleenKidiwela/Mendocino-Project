#!/usr/bin/env python3
"""Ferndale fault-wide template matching, step 3: the matched-filter scan (plans/ferndale_fault_mf_plan.md, review
plans/ferndale_fault_mf_review.md changes 1, 2, 6, 8, 10, 11).

Data per day: the fixed stations (sci_fd_mf_common), 20 sps, 2-8 Hz 4-pole zero-phase Butterworth, as the reviewed
sci_fortuna_tremor_mf.load20 (gaps zero and masked +-2 s), but over the span day - 60 s .. day + 1 d + 60 s (review 6:
day padding) read from the neighbouring day files (filtering on day +-120 s, then cropped).  NC/BK 40-sps files are
decimated to 20 sps with resample_poly(1, 2) on the span (one chain for every NC/BK station and year); PB from the
20-sps archive.
Templates: BASE/templates_final.pkl (sci_fd_mf_templates.py): separate P (Z) and S (horizontals; Z at EH-only stations)
windows, unit-norm zero-mean, start w0 s after the template origin, length n samples (2-5 s).
Per template and day:
  cc_w(k)   normalised CC of window w at window start k (overlap-save FFT, float32; data FFT shared by all templates;
            normalisation by the sliding norm of the demeaned data window of the same length), clipped to +-1, 0 where the
            data window has a gap or is dead
  stack     mean over valid windows of cc_w(j + s_w), j = origin sample, s_w = round(w0 * 20); valid if >= 6 windows
  MAD       median absolute deviation of the stack over the day's samples (saved per template and day, review 6)
  peaks     stack > 9 x MAD, local maxima >= 4 s apart (greedy by height), origin inside the day
  station   >= 4 stations with CC >= 0.3 at the template lag (station value = max over its windows), >= 2 of them non-PB
            (review 6, eq_above lesson)
  dedupe    across all templates (box + guard) the highest mean CC within +-3 s (vectorised version of the fixed
            sci_fortuna_tremor_mf.dedupe, same rule; tests in sci_fd_mf_tests.py)
  extras    for kept detections, per window (CPU, time domain, from the filtered data): CC at the template lag, lag of the
            CC maximum within +-0.5 s with parabolic sub-sample refinement, projection amplitude
            a = (d . t) / (t . t) in counts (review 7) -> BASE/scan/<tag>/<day>_win.parquet
Null runs (review 6): --null shift: every window's CC trace is circularly shifted by an independent random 30..300 s
  before stacking (keeps the per-channel statistics, destroys the moveout); --null reverse: time-reversed templates.
Backends: --backend cpu (numpy/scipy, the reference) or gpu (cupy, env lfegpu; identical code path; equivalence test in
sci_fd_mf_tests.py before production, review 1).
Output: BASE/scan/<tag>/YYYY-MM-DD_cand.parquet (all template peaks passing the station rule), _det.parquet (deduped),
_win.parquet (per-window extras of _det), _mad.npy (per template MAD, nwin-valid fraction), _qc.json (channels present).
Resumable per day; days are scanned only when the day and both neighbours are downloaded (or the download has ended).
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_mf_scan.py --tag pilot --days 2014-02-14,... [--backend gpu]
       [--loaders 3] [--null shift|reverse] [--batch 8] [--all]
"""
import argparse
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402

SR = 20.0
NDAY = int(86400 * SR)
PAD = 60.0
NPAD = int(PAD * SR)
NSPAN = NDAY + 2 * NPAD
EXTRA = 60.0
K = 9.0
NWMIN = 6
CCSTA = 0.3
NSTA = 4
NNONPB = 2
DIST = int(4 * SR)
DEDUP = 3.0
L = 4096
NTMAX = 100
STEP = L - NTMAX + 1
LAGMAX = 10
PB = {c for c in C.CODES if C.KIND[c] == 'pb'}
SOS = butter(4, [2.0, 8.0], btype='band', fs=SR, output='sos')


# ------------------------------------------------------------------------------------------------------------ data
def _raw_span(code, t0, t1):
    """raw counts on the native grid (40 sps NC/BK, 20 sps PB) for [t0, t1) -> dict chan -> (x, ok), fs."""
    from obspy import read, UTCDateTime
    fs = 20.0 if C.KIND[code] == 'pb' else 40.0
    n = int(round((t1 - t0).total_seconds() * fs))
    u0 = UTCDateTime(t0.to_pydatetime())
    out = {}
    for d in pd.date_range(t0.floor('D'), (t1 - pd.Timedelta(seconds=1e-3)).floor('D')):
        fn = C.day_file(code, d)
        if fn is None:
            continue
        try:
            st = read(fn, starttime=u0 - 2, endtime=u0 + n / fs + 2)
        except Exception:
            continue
        locs = {}
        for tr in st:
            locs[tr.stats.location] = locs.get(tr.stats.location, 0) + tr.stats.npts
        if len(locs) > 1:
            st = st.select(location=max(locs, key=locs.get))
        for tr in st:
            if abs(tr.stats.sampling_rate - fs) > 1e-3 or np.ma.isMaskedArray(tr.data) or tr.stats.npts < 2:
                continue
            ch = tr.stats.channel
            if ch not in out:
                out[ch] = (np.zeros(n), np.zeros(n, bool))
            x, m = out[ch]
            k0 = int(round(float(tr.stats.starttime - u0) * fs))
            dd = np.asarray(tr.data, float)
            dd = dd - np.median(dd)
            a, b = max(k0, 0), min(k0 + len(dd), n)
            if b <= a:
                continue
            x[a:b] = dd[a - k0:b - k0]
            m[a:b] = True
    return out, fs


def load_station_span(code, t0, t1, min_ok=0.2):
    """2-8 Hz 20-sps data for [t0, t1) (t0 on the 0.05-s grid): dict 'NET.STA.CHAN' -> (y float64, ok bool)."""
    a0, a1 = t0 - pd.Timedelta(seconds=EXTRA), t1 + pd.Timedelta(seconds=EXTRA)
    raw, fs = _raw_span(code, a0, a1)
    n = int(round((t1 - t0).total_seconds() * SR))
    e = int(round(EXTRA * SR))
    out = {}
    for ch, (x, ok) in raw.items():
        if fs > SR:
            q = int(round(fs / SR))
            x = resample_poly(x, 1, q)
            ok = ok[:len(ok) // q * q].reshape(-1, q).all(1)
        y = sosfiltfilt(SOS, x)
        bad = ~ok
        if bad.any():
            c = np.convolve(bad.astype(np.int8), np.ones(81, np.int8), mode='same') > 0
            y[c] = 0.0
            ok = ~c
        y, ok = y[e:e + n], ok[e:e + n]
        if len(y) != n or ok.mean() < min_ok:
            continue
        out[f'{code}.{ch}'] = (y, ok)
    return out


def load_net_span(t0, t1, min_ok=0.2):
    t0 = pd.Timestamp(t0).floor('50ms')
    t1 = t0 + pd.Timedelta(seconds=round((pd.Timestamp(t1) - t0).total_seconds() * SR) / SR)
    out = {}
    for c in C.CODES:
        out.update(load_station_span(c, t0, t1, min_ok))
    return out


def load_day_net(day):
    """span day - PAD .. day + 1 d + PAD as float32 arrays (for the scan)."""
    net = load_net_span(day - pd.Timedelta(seconds=PAD), day + pd.Timedelta(days=1, seconds=PAD))
    return {k: (v[0].astype(np.float32), v[1]) for k, v in net.items()}


def day_ready(day, done):
    if done:
        return True
    for d in (day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)):
        if C.T0 <= d < C.T1 and any(C.day_status(c, d) == 'pending' for c in C.DL_CODES):
            return False
    return True


# ------------------------------------------------------------------------------------------------------------ engine
class Engine:
    """Same code for numpy (cpu, reference) and cupy (gpu)."""

    def __init__(self, tpls, backend='cpu', null=None):
        if backend == 'gpu':
            import cupy as xp
            import cupy.fft as fft
        else:
            import numpy as xp
            import scipy.fft as fft
        self.xp, self.fft, self.backend = xp, fft, backend
        self.tpls, self.null = tpls, null
        self.lengths = sorted({w['n'] for T in tpls for w in T['windows']})
        assert max(self.lengths) <= NTMAX
        self.T = []
        for T in tpls:
            ws = T['windows']
            arr = np.zeros((len(ws), L), np.float32)
            for i, w in enumerate(ws):
                t = w['tpl'][::-1] if null == 'reverse' else w['tpl']
                if backend == 'gpu':                             # reversed, ending at NTMAX: valid output of every
                    arr[i, NTMAX - w['n']:NTMAX] = t[::-1]      # length at the same index (fused GPU kernel)
                else:
                    arr[i, :w['n']] = t[::-1]                   # reversed -> convolution = correlation
            self.T.append(dict(TF=fft.rfft(xp.asarray(arr), axis=1),
                               cid=[w['cid'] for w in ws], n=np.array([w['n'] for w in ws]),
                               s=np.array([int(round(w['w0'] * SR)) for w in ws]),
                               sta=[w['code'] for w in ws]))

    def np_(self, a):
        return a.get() if self.backend == 'gpu' else np.asarray(a)

    def prep(self, net):
        xp, fft = self.xp, self.fft
        self.cids = sorted(net)
        self.ci = {c: i for i, c in enumerate(self.cids)}
        nb = int(np.ceil(NSPAN / STEP))
        X = xp.asarray(np.stack([net[c][0] for c in self.cids]).astype(np.float64))
        OK = xp.asarray(np.stack([net[c][1] for c in self.cids]))
        nch = len(self.cids)
        r = xp.sqrt((X * X * OK).sum(1) / xp.maximum(OK.sum(1), 1))
        X = X / xp.maximum(r, 1e-20)[:, None]
        pad = xp.zeros((nch, nb * STEP + L), xp.float32)
        pad[:, :NSPAN] = X
        idx = xp.asarray(np.arange(nb)[:, None] * STEP + np.arange(L)[None, :])
        self.Xf = fft.rfft(pad[:, idx], axis=2)                          # (nch, nb, L/2+1)
        del pad
        z = xp.zeros((nch, 1))
        cs = xp.concatenate([z, xp.cumsum(X, 1)], 1)
        cs2 = xp.concatenate([z, xp.cumsum(X * X, 1)], 1)
        cb = xp.concatenate([z.astype(xp.int32), xp.cumsum((~OK).astype(xp.int32), 1)], 1)
        self.SD, self.G = {}, {}
        for n in self.lengths:
            s1 = cs[:, n:] - cs[:, :-n]
            var = (cs2[:, n:] - cs2[:, :-n]) - s1 * s1 / n
            okw = (cb[:, n:] - cb[:, :-n]) == 0
            good = xp.zeros((nch, NSPAN), bool)
            for c in range(nch):
                if bool(okw[c].any()):
                    good[c, :var.shape[1]] = okw[c] & (var[c] > 1e-6 * xp.median(var[c][okw[c]]))
            sd = xp.full((nch, NSPAN), xp.inf, xp.float32)
            sd[:, :var.shape[1]] = xp.sqrt(xp.maximum(var, 1e-30))
            self.SD[n], self.G[n] = sd, good
        del cs, cs2, cb, X, OK
        if self.backend == 'gpu':
            self.INV = xp.stack([xp.where(self.G[n], 1.0 / self.SD[n], 0.0).astype(xp.float32) for n in self.lengths])
            self.SD, self.G = {}, {}
            self.nb = nb

    def template_stack(self, k, rng=None):
        """-> (mean stack, nwin, cc (W, NSPAN) at window start, good, shifts s (W), window stations) or None."""
        xp, fft = self.xp, self.fft
        T = self.T[k]
        use = [i for i, c in enumerate(T['cid']) if c in self.ci]
        if len(use) < NWMIN:
            return None
        ui = np.array(use)
        cidx = np.array([self.ci[T['cid'][i]] for i in use])
        if self.backend == 'gpu':
            return self._stack_gpu(T, ui, cidx, rng)
        Y = fft.irfft(self.Xf[xp.asarray(cidx)] * T['TF'][xp.asarray(ui)][:, None, :], L, axis=2)
        W = len(use)
        cc = xp.zeros((W, NSPAN), xp.float32)
        good = xp.zeros((W, NSPAN), bool)
        for n in self.lengths:
            g = np.where(T['n'][ui] == n)[0]
            if not len(g):
                continue
            v = Y[xp.asarray(g)][:, :, n - 1:n - 1 + STEP].reshape(len(g), -1)[:, :NSPAN]
            ci = xp.asarray(cidx[g])
            cc[xp.asarray(g)] = v / self.SD[n][ci]
            good[xp.asarray(g)] = self.G[n][ci]
        del Y
        cc = xp.where(good, xp.clip(cc, -1.0, 1.0), 0.0).astype(xp.float32)
        s = T['s'][ui].astype(np.int64)
        if self.null == 'shift':
            s = (s + rng.integers(int(30 * SR), int(300 * SR), size=W)) % NSPAN
        ccsum = xp.zeros(NSPAN, xp.float32)
        nwin = xp.zeros(NSPAN, xp.int32)
        for w in range(W):
            sw = int(s[w])
            if self.null == 'shift':
                ccsum += xp.roll(cc[w], -sw)
                nwin += xp.roll(good[w], -sw)
            elif sw >= 0:
                ccsum[:NSPAN - sw] += cc[w, sw:]
                nwin[:NSPAN - sw] += good[w, sw:]
            else:
                ccsum[-sw:] += cc[w, :NSPAN + sw]
                nwin[-sw:] += good[w, :NSPAN + sw]
        mean = xp.where(nwin >= NWMIN, ccsum / xp.maximum(nwin, 1), 0.0)

        def ccget(wi, q):
            return cc[wi, q]
        return mean, nwin, ccget, s, [T['sta'][i] for i in use]

    def _stack_gpu(self, T, ui, cidx, rng):
        """fused CUDA kernel: normalisation, clipping, gap mask, shift and mean in one pass over the irfft output."""
        cp = self.xp
        W = len(ui)
        Y = self.fft.irfft(self.Xf[cp.asarray(cidx)] * T['TF'][cp.asarray(ui)][:, None, :], L, axis=2)
        Y = cp.ascontiguousarray(Y, dtype=cp.float32)
        s = T['s'][ui].astype(np.int64)
        if self.null == 'shift':
            s = (s + rng.integers(int(30 * SR), int(300 * SR), size=W)) % NSPAN
        li = np.array([self.lengths.index(n) for n in T['n'][ui]], np.int32)
        sd_, li_, ci_ = cp.asarray(s.astype(np.int32)), cp.asarray(li), cp.asarray(cidx.astype(np.int32))
        mean = cp.zeros(NSPAN, cp.float32)
        nwin = cp.zeros(NSPAN, cp.int32)
        nch = self.INV.shape[1]
        _kernel()((int(np.ceil(NSPAN / 256)),), (256,),
                  (Y, self.INV, sd_, li_, ci_, np.int32(W), np.int32(NSPAN), np.int32(self.nb), np.int32(L), np.int32(STEP),
                   np.int32(NTMAX - 1), np.int32(nch), np.int32(self.null == 'shift'), np.int32(NWMIN), mean, nwin))
        INV = self.INV

        def ccget(wi, q):
            v = INV[li_[wi], ci_[wi], q]
            b, r = q // STEP, q % STEP
            c = cp.clip(Y[wi, b, r + NTMAX - 1] * v, -1.0, 1.0)
            return cp.where(v > 0, c, 0.0)
        return mean, nwin, ccget, s, [T['sta'][i] for i in ui]

    def scan(self, day, net, seed=0, null='keep', kpre=None, prepped=False):
        """-> (candidates, mads).  Candidates = every template peak above kpre x MAD (default K) with the station
        values (max CC over the station's windows at the template lag, columns cc_NET.STA) and the station-rule counts;
        rows with ratio >= 1 (K x MAD) and the station rule are the detections.  null: 'keep' = the engine's mode,
        None / 'shift' override it for this call (data prep can be shared: prepped=True)."""
        xp = self.xp
        if null != 'keep':
            self.null = null
        if not prepped:
            self.prep(net)
        kpre = K if kpre is None else kpre
        rng = np.random.default_rng(seed) if self.null == 'shift' else None
        rows, mads = [], np.full((len(self.tpls), 2), np.nan, np.float32)
        day_sl = slice(NPAD, NPAD + NDAY)
        for k, T0 in enumerate(self.tpls):
            r = self.template_stack(k, rng)
            if r is None:
                continue
            mean, nwin, ccget, s, stas = r
            md, nw = mean[day_sl], nwin[day_sl]
            v = md[nw >= NWMIN]
            if v.size < 1000:
                continue
            med = xp.median(v)
            mad = float(xp.median(xp.abs(v - med)))
            mads[k] = (mad, float(v.size) / NDAY)
            thr = K * mad
            m = mean
            lm = xp.zeros(NSPAN, bool)
            lm[1:-1] = (m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > kpre * mad)
            lm[:NPAD] = False
            lm[NPAD + NDAY:] = False
            cand = self.np_(xp.nonzero(lm)[0])
            if cand.size == 0:
                continue
            hv = self.np_(m[xp.asarray(cand)])
            keep = greedy_peaks(cand, hv, DIST)
            pk = cand[keep]
            q = pk[None, :] + s[:, None]                                 # window-start index of each peak
            if self.null == 'shift':
                q = q % NSPAN
            inr = (q >= 0) & (q < NSPAN)
            q = np.clip(q, 0, NSPAN - 1)
            wi = np.repeat(np.arange(len(s))[:, None], len(pk), 1)
            cw = self.np_(ccget(xp.asarray(wi), xp.asarray(q))) * inr       # (W, npk)
            nwp = self.np_(nwin[xp.asarray(pk)])
            ust = sorted(set(stas))
            sidx = np.array([ust.index(x) for x in stas])
            smax = np.full((len(ust), len(pk)), -1.0)
            np.maximum.at(smax, sidx, cw)
            ok3 = smax >= CCSTA
            nst = ok3.sum(0)
            nnp = ok3[[i for i, x in enumerate(ust) if x not in PB]].sum(0)
            for j, p in enumerate(pk):
                row = dict(tid=T0['tid'], p=int(p), meancc=float(hv[keep[j]]), mad=mad, thr=thr,
                           ratio=float(hv[keep[j]]) / thr, nwin=int(nwp[j]), nsta=int(nst[j]), nnonpb=int(nnp[j]))
                row.update({f'cc_{x}': float(smax[i, j]) for i, x in enumerate(ust)})
                rows.append(row)
        df = pd.DataFrame(rows)
        if len(df):
            df['time'] = day - pd.Timedelta(seconds=PAD) + pd.to_timedelta(df.p / SR, 's')
            df['is_det'] = (df.ratio >= 1.0) & (df.nsta >= NSTA) & (df.nnonpb >= NNONPB)
            for c in [f'cc_{x}' for x in C.CODES]:
                if c not in df:
                    df[c] = np.nan
                df[c] = df[c].astype(np.float32)
        return df, mads


_K = {}
_KSRC = r'''
extern "C" __global__
void stack(const float* Y, const float* INV, const int* s, const int* li, const int* ci,
           int W, int N, int nb, int L, int STEP, int OFF, int nch, int circ, int nwmin, float* out, int* nw) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j >= N) return;
  float sum = 0.f; int cnt = 0;
  for (int w = 0; w < W; w++) {
    long k = (long)j + s[w];
    if (circ) { k %= N; if (k < 0) k += N; }
    else if (k < 0 || k >= N) continue;
    float v = INV[((long)li[w] * nch + ci[w]) * N + k];
    if (v > 0.f) {
      long b = k / STEP; long r = k - b * STEP;
      float c = Y[((long)w * nb + b) * L + r + OFF] * v;
      c = fminf(fmaxf(c, -1.f), 1.f);
      sum += c; cnt++;
    }
  }
  nw[j] = cnt;
  out[j] = cnt >= nwmin ? sum / cnt : 0.f;
}
'''


def _kernel():
    if 'k' not in _K:
        import cupy as cp
        _K['k'] = cp.RawKernel(_KSRC, 'stack')
    return _K['k']


def greedy_peaks(idx, h, dist):
    """indices (into idx) of peaks kept greedily by height with >= dist samples separation (as scipy find_peaks)."""
    order = np.argsort(-h, kind='stable')
    taken = np.zeros(len(idx), bool)
    keep = []
    sidx = idx
    for o in order:
        if taken[o]:
            continue
        keep.append(o)
        lo, hi = np.searchsorted(sidx, sidx[o] - dist + 1), np.searchsorted(sidx, sidx[o] + dist, 'left')
        taken[lo:hi] = True
    return np.sort(np.array(keep, int))


def dedupe_fast(df, win, key='meancc'):
    """Greedy: highest `key` first; a row is kept if no kept row lies within +-win s (same rule as the fixed
    sci_fortuna_tremor_mf.dedupe, by row).  O(n log n)."""
    if not len(df):
        return df
    import bisect
    d = df.sort_values(key, ascending=False, kind='stable')
    tt = d.time.values.astype('datetime64[ns]').astype(np.int64)
    w = int(win * 1e9)
    kept_t, keep = [], []
    for i, t in zip(d.index, tt):
        j = bisect.bisect_left(kept_t, t - w)
        if j < len(kept_t) and kept_t[j] <= t + w:
            continue
        bisect.insort(kept_t, t)
        keep.append(i)
    return df.loc[keep].sort_values('time')


def extras(det, net, tpls, day):
    """per-window CC at the template lag, sub-sample lag of the max within +-0.5 s, projection amplitude (counts)."""
    rows = []
    t0 = day - pd.Timedelta(seconds=PAD)
    for r in det.itertuples():
        T = tpls[r.tid]
        for wi, w in enumerate(T['windows']):
            if w['cid'] not in net:
                continue
            x, ok = net[w['cid']]
            n = w['n']
            k0 = r.p + int(round(w['w0'] * SR))
            if k0 - LAGMAX < 0 or k0 + n + LAGMAX > len(x) or not ok[k0 - LAGMAX:k0 + n + LAGMAX].all():
                continue
            seg = x[k0 - LAGMAX:k0 + n + LAGMAX].astype(np.float64)
            t = w['tpl'].astype(np.float64)
            ccs = np.empty(2 * LAGMAX + 1)
            for j in range(2 * LAGMAX + 1):
                d = seg[j:j + n]
                d = d - d.mean()
                nd = np.linalg.norm(d)
                ccs[j] = d @ t / nd if nd > 0 else 0.0
            d0 = seg[LAGMAX:LAGMAX + n]
            d0 = d0 - d0.mean()
            amp = (d0 @ t) / (w['rms'] * np.sqrt(n))         # (d.traw)/(traw.traw), traw = t * rms * sqrt(n)
            j = int(np.argmax(ccs))
            dl = 0.0
            if 0 < j < 2 * LAGMAX:
                a, b, c = ccs[j - 1], ccs[j], ccs[j + 1]
                den = a - 2 * b + c
                dl = 0.5 * (a - c) / den if den < 0 else 0.0
            rows.append(dict(time=r.time, tid=r.tid, w=wi, cid=w['cid'], phase=w['phase'], cc0=ccs[LAGMAX],
                             ccmax=ccs[j], lag=((j - LAGMAX) + dl) / SR, amp=amp))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------ driver
def _loader(day):
    t = time.time()
    net = load_day_net(day)
    return day, net, time.time() - t


def run(a):
    tpls = pickle.load(open(f'{C.BASE}/{a.templates}', 'rb'))
    assert all(T['tid'] == i for i, T in enumerate(tpls))
    out = f'{C.BASE}/scan/{a.tag}'
    os.makedirs(out, exist_ok=True)
    if a.days:
        days = list(pd.to_datetime(a.days.split(',')))
    elif a.daysfile:
        days = list(pd.to_datetime(open(a.daysfile).read().split()))
    else:
        days = list(C.DAYS)
    todo = [d for d in days if not os.path.exists(f'{out}/{d:%Y-%m-%d}_det.parquet')]
    C.log(f'{len(tpls)} templates, {len(todo)} days to scan ({a.backend}, null={a.null}) -> {out}')
    E = Engine(tpls, a.backend, a.null)
    from concurrent.futures import ProcessPoolExecutor
    t_start = time.time()
    ndone = 0
    with ProcessPoolExecutor(a.loaders) as ex:
        pend = {}
        while todo or pend:
            dl_done = os.path.exists(f'{C.BASE}/download.done') or a.no_wait
            while len(pend) < a.loaders + 1:
                ready = [d for d in todo if day_ready(d, dl_done)]
                if not ready:
                    break
                d = ready[0]
                todo.remove(d)
                pend[d] = ex.submit(_loader, d)
            if not pend:
                time.sleep(60)
                continue
            d = min(pend)
            day, net, tload = pend.pop(d).result()
            t = time.time()
            if len(net) < NWMIN:
                det = pd.DataFrame()
                cand, mads = pd.DataFrame(), np.full((len(tpls), 2), np.nan, np.float32)
            else:
                seed = int(day.strftime('%Y%m%d'))
                cand, mads = E.scan(day, net, seed)
                det = dedupe_fast(cand, DEDUP) if len(cand) else cand
            win = extras(det, net, tpls, day) if len(det) else pd.DataFrame()
            fn = f'{out}/{day:%Y-%m-%d}'
            np.save(f'{fn}_mad.npy', mads)
            cand.to_parquet(f'{fn}_cand.parquet')
            win.to_parquet(f'{fn}_win.parquet')
            json.dump(dict(channels=sorted(net), tload=tload, tscan=time.time() - t), open(f'{fn}_qc.json', 'w'))
            det.to_parquet(f'{fn}_det.parquet')          # written last = day complete
            ndone += 1
            el = time.time() - t_start
            C.log(f'{day:%F} ch {len(net)} cand {len(cand)} det {len(det)} load {tload:.0f}s scan {time.time() - t:.1f}s; '
                  f'{ndone} done, {len(todo) + len(pend)} left, ETA {el / ndone * (len(todo) + len(pend)) / 3600:.1f} h')
    C.log('done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--days', default='')
    ap.add_argument('--daysfile', default='')
    ap.add_argument('--backend', default='cpu', choices=['cpu', 'gpu'])
    ap.add_argument('--null', default=None, choices=[None, 'shift', 'reverse'])
    ap.add_argument('--loaders', type=int, default=3)
    ap.add_argument('--templates', default='templates_final.pkl')
    ap.add_argument('--no-wait', action='store_true', help='scan days even if neighbours are not downloaded')
    run(ap.parse_args())

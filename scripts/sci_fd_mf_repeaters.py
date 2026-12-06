#!/usr/bin/env python3
"""Co-located / repeating earthquake families in the Ferndale fault-wide template-matching catalogue 2014-2026
(plans/ferndale_mf_repeaters_plan.md; review plans/ferndale_mf_repeaters_review.md, required changes 2-9 applied; change 1
(band) open: BOTH candidate bands are computed in one pass and the user chooses).

Rule = our existing catalogue's fixed rule (scripts/sci_repeaters_2008_2026.py: candidate_pairs, pair_job, stage_snr, votes,
components), on the MF data; the variants are named mf_* (review 1):
  candidate pairs: <= 5 km horizontal AND |dz| <= 5 km, |dM| <= 0.5 (NaN magnitudes excluded), and >= 3 s apart (closer
    pairs are duplicate detections; < 30 s listed for visual checks, review 5d);
  long window from event i's Furlong 3-D P/S times at event i's MF location (template location if unlocated):
    P - max(1, 0.03 r) .. S + max(5, 0.08 r), the SAME window cut from both events, lag +-1 s, CC per component on the
    RAW saved windows (not the 2-8 Hz scan data, not at the template lag; review 5a), station CC = mean over components;
  SNR = RMS(S - 1 .. S + 4 s) / median RMS of 1-s sub-windows of origin - 9.5 s .. P - 1.5 s (as stage_snr), in the band;
  a station votes only if both events are gap-free in the window, same band and sensor epoch, SNR >= 5 both;
  mf_90 / mf_95: CC >= 0.90 / 0.95 on >= 2 stations and >= 50 % of eligible; mf_90s: >= 3 votes with >= 4 eligible (review 4).
Bands (review 1; user decision 2026-12-05: both from the same pass):
  B  PRIMARY: 1-12 Hz at the 7 NC/BK stations only (40 sps); PB do not vote
  A  secondary: 1-8 Hz at all 13 stations (NC/BK 40 sps; PB 20 sps upsampled x2 to the 40-sps grid with resample_poly),
     threshold calibrated on the existing 100-Hz arrays first
  calibration of both against fixed_90 on the existing 100-Hz arrays: scripts/sci_fd_mf_rep_calib.py
Events: the primary set = unflagged HIGH + MEDIUM fault detections (teleseism / regional / low-station days out) with
  M >= M90 of the day's station-count regime (data/sci/ferndale_mf/completeness_regime.csv; plan), plus the same for the
  first 24 h after M >= 5.5 (flag pm24; secondary variant only, review 6). overlap flag: another detection (any tier, any
  template, flagged or not) or a ComCat event within origin - 15 s .. + 30 s (review 6).
Stages
  events    -> REP/events.csv
  extract   raw windows (BASE/windows/YYYY/*_raw.mseed) -> per event x station x component, 40-sps grid, origin - 45 .. + 35 s,
            band A and band B, float16 / per-trace scale -> BASE/repeaters/wfA.npy, wfB.npy, scaleA/B in meta.npz with P, S,
            r, SNR_A, SNR_B, sensor epoch (<= 10 processes, by day)  [optional review item: pre-extracted memmap]
  prescreen GPU: S-window (S - 1 .. S + 4 s) CC, lag +-1 s, mean over components, at the 3 eligible stations with the highest
            min(SNR_i, SNR_j); survive if the best >= 0.70 (in band A or band B) -> BASE/repeaters/prescreen.npz
  exact     the full rule on the survivors (CPU <= 10): one row per pair, float16 station-CC arrays for A and B, n_eligible
            -> REP/pairs.parquet (pairs with >= 1 station CC >= 0.8 in either band; review 3)
  validate  prescreen validation (review 3): (i) existing fixed_90 pairs among the overlap events (MF events with cat_id in
            fixed_90 families) that survive; (ii) random 1 % of 1-5 km candidate pairs through the full rule without the
            prescreen: pass rate vs separation and prescreen recall -> REP/prescreen_validation.json
  cluster   families for mf_90 / mf_95 / mf_90s x band A / B x set (primary; +pm24; without overlap events; fixed-subset
            stations present in >= 80 % of events every year) -> REP/families_<variant>.csv, REP/events_families.csv,
            REP/variants.csv
  checks    agreement with fixed_90 (290 overlap events), same-template separation null (both located, > 0.5 km apart;
            review 5b/7i), noise-window null (event i vs noise before event j, review 7ii), n_eligible by year and magnitude,
            station-loss re-vote of pre-2022 pairs with the post-2022-12 station set (review 8), template span and footprint
            class per family (5c), pairs < 30 s -> REP/checks.json, REP/pairs_lt30s.csv
  synth     synthetic recovery (review 7iii): accepted pairs, event j scaled down (alpha = 10^(-dM / c)) and added to real
            noise (pre-event window of another event at the same station); probability that the pair still passes vs
            magnitude for station regimes 13 / 11-12 / 10 stations -> REP/synthetic_recovery.csv
  figure    figures/ferndale_mf_repeaters.png
Wording (review 9): CC >= 0.9 at <= 12 Hz means sources within ~70-110 m at M < 1 -> "co-located families"; "repeating"
only for M >= 1 or dt.cc-overlapping sources; an M >= 1.5 subset is reported for comparison with the existing catalogue.
REP = data/sci/ferndale_mf/repeaters.
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_mf_repeaters.py STAGE [--procs 10] [--band A|B]   (prescreen: env lfegpu)
"""
import argparse
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402

REP = f'{C.OUT}/repeaters'
WB = f'{C.BASE}/repeaters'
SR = 40.0
PRE = 45.0                             # array start = origin - 45 s
NW = int(80 * SR)                      # origin - 45 .. + 35 s
STA = C.CODES
NST = len(STA)
ZONLY = {c for c in STA if C.KIND[c] == 'ez'}
ISPB = np.array([C.KIND[c] == 'pb' for c in STA])
BANDS = {'A': (1.0, 8.0), 'B': (1.0, 12.0)}
PRESCREEN = 0.70
M64 = pd.Timestamp('2022-12-20 10:34:24')
_G = {}


def cc_lag(a, b, maxlag, sub=True):
    """= scripts/sci_repeaters_2008_2026.cc_lag (normalised CC of a's centre slid over b, lag +-maxlag), plus a sub-sample
    peak (coordinator 2026-12-05: at 40 / 20 sps the sampled peak underestimates CC when the true lag falls between
    samples): parabola through the peak and its two neighbours; returns (peak CC, lag in samples, float)."""
    from scipy.signal import fftconvolve
    n = len(a) - 2 * maxlag
    r = a[maxlag:maxlag + n]
    r = r - r.mean()
    rn = np.linalg.norm(r) + 1e-20
    num = fftconvolve(b, r[::-1], mode='valid')
    c1 = np.concatenate([[0.0], np.cumsum(b)])
    c2 = np.concatenate([[0.0], np.cumsum(b * b)])
    S1 = c1[n:] - c1[:-n]
    S2 = c2[n:] - c2[:-n]
    var = np.clip(S2 - S1 ** 2 / n, 1e-30, None)
    v = num / (rn * np.sqrt(var))
    k = int(np.argmax(v))
    if not sub or k == 0 or k == len(v) - 1:
        return float(v[k]), float(k - maxlag)
    y0, y1, y2 = v[k - 1], v[k], v[k + 1]
    den = y0 - 2 * y1 + y2
    if den >= 0:
        return float(y1), float(k - maxlag)
    d = 0.5 * (y0 - y2) / den
    return float(min(1.0, y1 - 0.25 * (y0 - y2) * d)), float(k - maxlag + d)


# ------------------------------------------------------------------------------------------------------------ events
def stage_events(a):
    import sci_fd_mf_templates as TP
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    cr = pd.read_csv(f'{C.OUT}/completeness_regime.csv')
    m90 = {r.regime: r.M90 for r in cr[~cr.aftershock_day & ~cr.regime.str.startswith('year')].itertuples()}
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv').set_index('day').n_sta
    E = D[D.fault & D.tier.isin(['HIGH', 'MEDIUM']) & ~D.teleseism & ~D.regional & ~D.low_station_day
          & D.mag_mf.notna()].copy()
    E['pm24'] = E.post_mainshock_24h
    E['n_sta_day'] = E.day.map(Q)
    E['regime'] = np.where(E.n_sta_day >= 12, '>=12', np.where(E.n_sta_day >= 10, '10-11', '<=9'))
    E['mc'] = E.regime.map(m90)
    E = E[E.mag_mf >= E.mc].sort_values('time').reset_index(drop=True)
    # overlap flag: any other detection (any tier / template / flag) or ComCat event within origin - 15 .. + 30 s
    allt = np.sort(np.r_[D.time.values.astype('datetime64[ns]').astype(np.int64),
                         TP.comcat().t.values.astype('datetime64[ns]').astype(np.int64)])
    t = E.time.values.astype('datetime64[ns]').astype(np.int64)
    n_in = np.searchsorted(allt, t + 30_000_000_000, 'right') - np.searchsorted(allt, t - 15_000_000_000, 'left')
    E['overlap'] = n_in > 1                                              # itself counts once
    E['k'] = np.arange(len(E))
    os.makedirs(REP, exist_ok=True)
    E.to_csv(f'{REP}/events.csv', index=False)
    C.log(f'{len(E)} events (M90 by regime {m90}); pm24 {int(E.pm24.sum())}; overlap-flagged {int(E.overlap.sum())}; '
          f'with cat_id {int(E.cat_id.notna().sum())}')


# ------------------------------------------------------------------------------------------------------------ extract
def epochs():
    ch = pd.read_csv(f'{C.OUT}/station_changes.csv', parse_dates=['time'])
    ch = ch[ch.change.str.contains('sensor|loc ')]
    return {c: np.sort(g.time.unique()) for c, g in ch.groupby('code')}


def _extract_day(args):
    """raw windows of one day -> both bands, 40-sps grid, origin - 45 .. + 35 s (fast path: traces indexed per station once,
    no obspy slicing per event)."""
    day, rows = args
    from obspy import read, UTCDateTime
    fn = f'{C.BASE}/windows/{day[:4]}/{day}_raw.mseed'
    if not os.path.exists(fn):
        return []
    st = read(fn)
    W = {b: np.lib.format.open_memmap(f'{WB}/wf{b}.npy', mode='r+') for b in BANDS}
    sos = {b: butter(4, list(BANDS[b]), btype='band', fs=SR, output='sos') for b in BANDS}
    idx = {}
    for tr in st:
        code = f'{tr.stats.network}.{tr.stats.station}'
        if code not in STA:
            continue
        ci = {'Z': 0, 'N': 1, '1': 1, 'E': 2, '2': 2}.get(tr.stats.channel[-1])
        fs = tr.stats.sampling_rate
        if ci is None or (code in ZONLY and ci > 0) or np.ma.isMaskedArray(tr.data):
            continue
        if abs(fs - 20) > 1e-3 and abs(fs - 40) > 1e-3:
            continue
        t0 = tr.stats.starttime.timestamp
        idx.setdefault(code, []).append((t0, t0 + (tr.stats.npts - 1) / fs, fs, ci, tr.data))
    idx = {c: (np.array([v[0] for v in L]), np.array([v[1] for v in L]), L) for c, L in idx.items()}
    scales = []
    for k, t in rows:
        u = UTCDateTime(pd.Timestamp(t).to_pydatetime()).timestamp
        a0, a1 = u - PRE - 15, u + NW / SR - PRE + 15
        for si, code in enumerate(STA):
            if code not in idx:
                continue
            T0, T1, L = idx[code]
            buf = {}
            for q in np.where((T1 > a0) & (T0 < a1))[0]:
                t0, t1, fs, ci, data = L[q]
                i0 = max(0, int(np.floor((a0 - t0) * fs)))
                i1 = min(len(data), int(np.ceil((a1 - t0) * fs)) + 1)
                if i1 - i0 < 400:
                    continue
                x = data[i0:i1].astype(np.float64)
                x -= np.median(x)
                if abs(fs - 20) < 1e-3:
                    x = resample_poly(x, 2, 1)
                off = (t0 + i0 / fs) - (u - PRE)
                j0 = int(round(off * SR))
                for b in BANDS:
                    if b == 'B' and ISPB[si]:
                        continue
                    y = sosfiltfilt(sos[b], x)
                    y[:int(2 * SR)] = np.nan                       # filter transients at trace edges
                    y[-int(2 * SR):] = np.nan
                    lo, hi = max(0, j0), min(NW, j0 + len(y))
                    if hi - lo < 200:
                        continue
                    seg = buf.setdefault((b, ci), np.full(NW, np.nan))
                    v = y[lo - j0:hi - j0]
                    seg[lo:hi] = np.where(np.isfinite(v), v, seg[lo:hi])
            for (b, ci), seg in buf.items():
                m = np.nanmax(np.abs(seg)) if np.isfinite(seg).any() else 0.0
                if m > 0:
                    W[b][k, si, ci] = (seg / m).astype(np.float16)
                    scales.append((b, k, si, ci, m))
    for w in W.values():
        w.flush()
    return scales


def snr_from(W, P, S):
    """stage_snr of the existing code on the 40-sps arrays (all components with data)."""
    n = W.shape[0]
    out = np.full((n, NST), np.nan)
    for k in range(n):
        for si in range(NST):
            if not (np.isfinite(P[k, si]) and np.isfinite(S[k, si])):
                continue
            x = np.asarray(W[k, si], np.float64)
            s0, s1 = int((S[k, si] - 1 + PRE) * SR), int((S[k, si] + 4 + PRE) * SR)
            n0, n1 = int((PRE - 9.5) * SR), int((P[k, si] - 1.5 + PRE) * SR)
            if s1 > NW or n1 - n0 < 2 * SR:
                continue
            okc = np.isfinite(x[:, s0:s1]).all(axis=1)
            if not okc.any():
                continue
            sig, nz = x[okc, s0:s1], x[okc, n0:n1]
            w = int(SR)
            subs = [np.sqrt(np.mean(nz[:, m:m + w] ** 2)) for m in range(0, nz.shape[1] - w + 1, w // 2)
                    if np.isfinite(nz[:, m:m + w]).all()]
            if len(subs) >= 3:
                out[k, si] = np.sqrt(np.mean(sig ** 2)) / max(np.median(subs), 1e-20)
    return out


def _snr_chunk(args):
    b, k0, k1, P, S = args
    W = np.load(f'{WB}/wf{b}.npy', mmap_mode='r')
    sc = np.load(f'{WB}/scale{b}.npy', mmap_mode='r')
    Wc = np.asarray(W[k0:k1], np.float64) * np.asarray(sc[k0:k1])[..., None]
    return k0, snr_from(Wc, P, S)


def stage_extract(a):
    import sci_fd_mf_templates as TP
    E = pd.read_csv(f'{REP}/events.csv', parse_dates=['time'])
    n = len(E)
    os.makedirs(WB, exist_ok=True)
    for b in BANDS:
        if not os.path.exists(f'{WB}/wf{b}.npy') or a.redo:
            w = np.lib.format.open_memmap(f'{WB}/wf{b}.npy', mode='w+', dtype=np.float16, shape=(n, NST, 3, NW))
            for i0 in range(0, n, 1000):
                w[i0:i0 + 1000] = np.nan
            w.flush()
            del w
    # Furlong 3-D P / S at event i's MF location (template location if unlocated) and hypocentral distance
    _, ll = C.fault_frame()
    lat, lon = ll(E.x.values, E.y.values)
    dep = np.clip(E.z.values, 0, 45)
    T = TP.tt_tables()
    xx, yy = T['tr'].transform(lon, lat)
    st = C.FT.station_coords()
    P = np.full((n, NST), np.nan)
    S = np.full((n, NST), np.nan)
    R = np.full((n, NST), np.nan)
    EP = np.zeros((n, NST), np.int8)
    ep = epochs()
    for si, code in enumerate(STA):
        pts = np.c_[xx, yy, dep]
        P[:, si] = T['P'][code](pts)
        S[:, si] = T['S'][code](pts)
        h = np.hypot((lat - st.loc[code, 'lat']) * 111.195, (lon - st.loc[code, 'lon']) * 111.195 * np.cos(np.radians(40.5)))
        R[:, si] = np.hypot(h, dep)
        EP[:, si] = np.searchsorted(ep.get(code, np.array([], 'datetime64[ns]')), E.time.values.astype('datetime64[ns]'))
    E['day'] = E.time.dt.strftime('%Y-%m-%d')
    jobs = [(d, list(zip(g.k, g.time.astype(str)))) for d, g in E.groupby('day')]
    SC = {b: np.zeros((n, NST, 3), np.float32) for b in BANDS}
    for i, res in enumerate(C.elastic_map(_extract_day, jobs, maxp=a.procs)):
        for b, k, si, ci, m in res:
            SC[b][k, si, ci] = m
        if i % 300 == 0:
            C.log('extract', i, len(jobs))
    for b in BANDS:
        np.save(f'{WB}/scale{b}.npy', SC[b])
    SNR = {}
    for b in BANDS:
        SNR[b] = np.full((n, NST), np.nan)
        chunks = [(b, k0, min(k0 + 500, n), P[k0:k0 + 500], S[k0:k0 + 500]) for k0 in range(0, n, 500)]
        for k0, s_ in C.elastic_map(_snr_chunk, chunks, maxp=a.procs, per_worker=2):
            SNR[b][k0:k0 + len(s_)] = s_
    np.savez(f'{WB}/meta.npz', P=P, S=S, R=R, EP=EP, SNR_A=SNR['A'], SNR_B=SNR['B'], sta=np.array(STA))
    for b in BANDS:
        C.log(f'band {b}: SNR >= 5 fraction per station', dict(zip(STA, np.round(np.nanmean(SNR[b] >= 5, 0), 2))))


# ------------------------------------------------------------------------------------------------------------ pairs
def candidate_pairs(E):
    from scipy.spatial import cKDTree
    pr = cKDTree(E[['x', 'y']].values).query_pairs(5.0, output_type='ndarray')
    i, j = np.minimum(pr[:, 0], pr[:, 1]), np.maximum(pr[:, 0], pr[:, 1])
    t = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
    ok = ((np.abs(E.z.values[i] - E.z.values[j]) <= 5) & (np.abs(E.mag_mf.values[i] - E.mag_mf.values[j]) <= 0.5)
          & (np.abs(t[i] - t[j]) >= 3.0))
    return i[ok], j[ok]


def elig(M, b, i, j, si):
    sn = M[f'SNR_{b}'][:, si]
    return (sn[i] >= 5) & (sn[j] >= 5) & (M['EP'][i, si] == M['EP'][j, si])


def stage_prescreen(a):
    import cupy as cp
    E = pd.read_csv(f'{REP}/events.csv')
    M = dict(np.load(f'{WB}/meta.npz'))
    I, J = candidate_pairs(E)
    C.log(f'{len(I):,} candidate pairs')
    n = len(E)
    L, ML, NA = 512, int(SR), int(5 * SR)
    best = {b: np.zeros(len(I), np.float16) for b in BANDS}
    for b in BANDS:
        W = np.load(f'{WB}/wf{b}.npy', mmap_mode='r')
        # top-3 eligible stations per pair by min SNR
        sm = np.full((len(I), NST), -1.0, np.float32)
        for si in range(NST):
            e = elig(M, b, I, J, si)
            sm[e, si] = np.minimum(M[f'SNR_{b}'][I[e], si], M[f'SNR_{b}'][J[e], si])
        top = np.argsort(-sm, axis=1)[:, :3]
        topv = np.take_along_axis(sm, top, 1)
        for si, code in enumerate(STA):
            q = np.where(((top == si) & (topv > 0)).any(1))[0]
            if not len(q):
                continue
            nc = 1 if code in ZONLY else 3
            Sx = M['S'][:, si]
            A = np.zeros((n, nc, L), np.float32)
            B = np.zeros((n, nc, L), np.float32)
            ok = np.zeros(n, bool)
            for k in np.unique(np.r_[I[q], J[q]]):
                if not np.isfinite(Sx[k]):
                    continue
                s0 = int(round((Sx[k] - 1 + PRE) * SR))
                if s0 - ML < 0 or s0 + NA + ML > NW:
                    continue
                x = np.asarray(W[k, si, :nc, s0 - ML:s0 + NA + ML], np.float64)
                if not np.isfinite(x).all():
                    continue
                a_ = x[:, ML:ML + NA] - x[:, ML:ML + NA].mean(1, keepdims=True)
                a_ /= np.linalg.norm(a_, axis=1, keepdims=True) + 1e-20
                A[k, :, :NA] = a_[:, ::-1]
                B[k, :, :NA + 2 * ML] = x
                ok[k] = True
            Af = cp.fft.rfft(cp.asarray(A), axis=2)
            Bf = cp.fft.rfft(cp.asarray(B), axis=2)
            Bc = cp.asarray(B[:, :, :NA + 2 * ML])
            z = cp.zeros((n, nc, 1), cp.float32)
            c1 = cp.concatenate([z, cp.cumsum(Bc, 2)], 2)
            c2 = cp.concatenate([z, cp.cumsum(Bc * Bc, 2)], 2)
            s1 = c1[:, :, NA:] - c1[:, :, :-NA]
            SDB = cp.sqrt(cp.maximum(c2[:, :, NA:] - c2[:, :, :-NA] - s1 * s1 / NA, 1e-30))
            q = q[ok[I[q]] & ok[J[q]]]
            for b0 in range(0, len(q), 200000):
                qq = q[b0:b0 + 200000]
                ii, jj = cp.asarray(I[qq]), cp.asarray(J[qq])
                y = cp.fft.irfft(Af[ii] * Bf[jj], L, axis=2)[:, :, NA - 1:NA - 1 + 2 * ML + 1]
                v = cp.asnumpy(cp.clip(y / SDB[jj], -1, 1).max(2).mean(1)).astype(np.float16)
                best[b][qq] = np.maximum(best[b][qq], v)
            del Af, Bf, Bc, c1, c2, SDB
            cp.get_default_memory_pool().free_all_blocks()
            C.log(f'band {b} {code}: {len(q):,} pairs screened')
    keep = (best['A'] >= PRESCREEN) | (best['B'] >= PRESCREEN)
    np.savez(f'{WB}/prescreen.npz', I=I, J=J, bestA=best['A'], bestB=best['B'], keep=keep)
    C.log(f'prescreen: {keep.sum():,} of {len(I):,} pairs survive (A {int((best["A"] >= PRESCREEN).sum()):,}, '
          f'B {int((best["B"] >= PRESCREEN).sum()):,})')


def _exact(idx):
    I, J, M = _G['I'], _G['J'], _G['M']
    W = {b: np.load(f'{WB}/wf{b}.npy', mmap_mode='r') for b in BANDS}
    ml = int(SR)
    out = []
    for q in idx:
        i, j = I[q], J[q]
        row = {}
        for b in BANDS:
            cc = np.full(NST, np.nan, np.float32)
            for si, code in enumerate(STA):
                if (b == 'B' and ISPB[si]) or not elig(M, b, np.array([i]), np.array([j]), si)[0]:
                    continue
                P, S, r = M['P'][i, si], M['S'][i, si], M['R'][i, si]
                w0 = int(round((P - max(1.0, 0.03 * r) + PRE) * SR))
                w1 = int(round((S + max(5.0, 0.08 * r) + PRE) * SR))
                if w0 - ml < 0 or w1 + ml > NW:
                    continue
                v = []
                for ci in range(1 if code in ZONLY else 3):
                    x = np.asarray(W[b][i, si, ci, w0 - ml:w1 + ml], np.float64)
                    y = np.asarray(W[b][j, si, ci, w0 - ml:w1 + ml], np.float64)
                    if np.isfinite(x).all() and np.isfinite(y).all() and x.any() and y.any():
                        v.append(cc_lag(x, y, ml)[0])
                if v:
                    cc[si] = np.mean(v)
            row[b] = cc
        out.append((q, row['A'].astype(np.float16), row['B'].astype(np.float16)))
    return out


def run_exact(I, J, procs):
    _G.update(I=I, J=J, M=dict(np.load(f'{WB}/meta.npz')))
    chunks = np.array_split(np.arange(len(I)), max(1, len(I) // 300))
    res = [x for ch in C.elastic_map(_exact, chunks, maxp=procs) for x in ch]
    res.sort(key=lambda r: r[0])
    q = np.array([r[0] for r in res], int)
    CA = np.stack([r[1] for r in res]) if res else np.zeros((0, NST), np.float16)
    CB = np.stack([r[2] for r in res]) if res else np.zeros((0, NST), np.float16)
    return I[q], J[q], CA, CB


def _gpu_cc_group(cp, X, Ia, Ja, w0, n, ml, nc):
    """normalised CC of event i's window [w0, w0+n) over event j's [w0-ml, w0+n+ml), lag +-ml, per component, parabolic
    sub-sample peak (same as cc_lag(sub=True)); X = (n_ev, nc, NW) float32 cupy; -> (npairs, nc) peak CC (NaN = gap)."""
    m = len(Ia)
    ar = cp.arange(n)[None, :]
    arb = cp.arange(n + 2 * ml)[None, :]
    w0c = cp.asarray(w0)
    out = cp.full((m, nc), cp.nan, cp.float32)
    Lf = 1 << int(np.ceil(np.log2(2 * n + 2 * ml)))
    for ci in range(nc):
        a = X[cp.asarray(Ia), ci][cp.arange(m)[:, None], w0c[:, None] + ar]            # (m, n)
        b = X[cp.asarray(Ja), ci][cp.arange(m)[:, None], w0c[:, None] - ml + arb]      # (m, n + 2 ml)
        bad = cp.isnan(a).any(1) | cp.isnan(b).any(1) | (cp.abs(a).sum(1) == 0) | (cp.abs(b).sum(1) == 0)
        a = cp.where(cp.isnan(a), 0, a)
        b = cp.where(cp.isnan(b), 0, b)
        a = a - a.mean(1, keepdims=True)
        rn = cp.linalg.norm(a, axis=1) + 1e-20
        num = cp.fft.irfft(cp.fft.rfft(b, Lf, axis=1) * cp.fft.rfft(a[:, ::-1], Lf, axis=1), Lf, axis=1)[:, n - 1:n - 1 + 2 * ml + 1]
        z = cp.zeros((m, 1), cp.float32)
        c1 = cp.concatenate([z, cp.cumsum(b, 1)], 1)
        c2 = cp.concatenate([z, cp.cumsum(b * b, 1)], 1)
        s1 = c1[:, n:] - c1[:, :-n]
        var = cp.maximum(c2[:, n:] - c2[:, :-n] - s1 * s1 / n, 1e-30)
        v = num / (rn[:, None] * cp.sqrt(var))
        k = cp.argmax(v, 1)
        y1 = v[cp.arange(m), k]
        km, kp = cp.maximum(k - 1, 0), cp.minimum(k + 1, 2 * ml)
        y0, y2 = v[cp.arange(m), km], v[cp.arange(m), kp]
        den = y0 - 2 * y1 + y2
        inner = (k > 0) & (k < 2 * ml) & (den < 0)
        d = cp.where(inner, 0.5 * (y0 - y2) / cp.where(den < 0, den, -1), 0)
        pk = cp.where(inner, cp.minimum(1.0, y1 - 0.25 * (y0 - y2) * d), y1)
        out[:, ci] = cp.where(bad, cp.nan, pk)
    return out


def run_exact_gpu(I, J, batch=60000):
    """GPU version of run_exact (coordinator 2026-12-05: move the exact-rule CC to the GPU); identical windows / rule."""
    import cupy as cp
    M = dict(np.load(f'{WB}/meta.npz'))
    ml = int(SR)
    res = {b: np.full((len(I), NST), np.nan, np.float32) for b in BANDS}
    for b in BANDS:
        W = np.load(f'{WB}/wf{b}.npy', mmap_mode='r')
        for si, code in enumerate(STA):
            if b == 'B' and ISPB[si]:
                continue
            nc = 1 if code in ZONLY else 3
            e = elig(M, b, I, J, si)
            P, S, R = M['P'][I, si], M['S'][I, si], M['R'][I, si]
            w0 = np.round((P - np.maximum(1.0, 0.03 * R) + PRE) * SR)
            w1 = np.round((S + np.maximum(5.0, 0.08 * R) + PRE) * SR)
            ok = e & np.isfinite(w0) & np.isfinite(w1) & (w0 - ml >= 0) & (w1 + ml <= NW)
            q = np.where(ok)[0]
            if not len(q):
                continue
            X = cp.asarray(np.asarray(W[:, si, :nc], np.float32))
            nn = (w1[q] - w0[q]).astype(int)
            for n in np.unique(nn):
                qq = q[nn == n]
                for b0 in range(0, len(qq), batch):
                    g = qq[b0:b0 + batch]
                    cc = _gpu_cc_group(cp, X, I[g], J[g], w0[g].astype(int), int(n), ml, nc)
                    res[b][g, si] = cp.asnumpy(cp.nanmean(cc, 1)) if nc > 1 else cp.asnumpy(cc[:, 0])
            del X
            cp.get_default_memory_pool().free_all_blocks()
            C.log(f'gpu exact band {b} {code}: {len(q):,} pairs')
    return res['A'].astype(np.float16), res['B'].astype(np.float16)


def exact_any(I, J, procs, gpu=True):
    if gpu:
        CA, CB = run_exact_gpu(I, J)
        return I, J, CA, CB
    return run_exact(I, J, procs)


def pair_table(I, J, CA, CB):
    D = pd.DataFrame(dict(i=I, j=J))
    for b, Cm in (('A', CA), ('B', CB)):
        D[f'cc{b}'] = list(Cm)
        D[f'nel{b}'] = np.isfinite(Cm.astype(np.float32)).sum(1)
    return D


def stage_exact(a):
    z = np.load(f'{WB}/prescreen.npz')
    I, J = z['I'][z['keep']], z['J'][z['keep']]
    if a.cpu:
        I, J, CA, CB = run_exact(I, J, a.procs)
    else:
        CA, CB = run_exact_gpu(I, J)
    mx = np.fmax(np.nanmax(np.where(np.isfinite(CA.astype(np.float32)), CA, -1), 1), np.nanmax(np.where(np.isfinite(CB.astype(np.float32)), CB, -1), 1))
    k = mx >= 0.8
    D = pair_table(I[k], J[k], CA[k], CB[k])
    D.to_parquet(f'{REP}/pairs.parquet', index=False)
    C.log(f'exact: {len(I):,} pairs measured, {k.sum():,} with a station CC >= 0.8 stored')


def vote_arr(Cm, thr, strict=False, stations=None):
    """Cm (npairs, NST) station CC (NaN = not eligible) -> accepted mask, n_eligible, n_votes."""
    X = np.asarray(Cm, np.float32)
    if stations is not None:
        X = np.where(stations[None, :], X, np.nan)
    nel = np.isfinite(X).sum(1)
    nv = (X >= thr).sum(1)
    ok = (nv >= 2) & (nv >= 0.5 * nel)
    if strict:
        ok = ok & (nv >= 3) & (nel >= 4)          # code review R1: stricter than the base rule
    return ok, nel, nv


def components(n, i, j):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if not len(i):
        return np.full(n, -1)
    _, lab = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    sizes = np.bincount(lab)
    return np.where(sizes[lab] >= 2, lab, -1)


def fixed_subset(E, M, b):
    """stations with an eligible-quality SNR value for >= 80 % of events in EVERY year (review 8)."""
    sn = M[f'SNR_{b}']
    yr = E.time.dt.year.values
    keep = np.ones(NST, bool)
    for y in np.unique(yr):
        keep &= np.isfinite(sn[yr == y]).mean(0) >= 0.8
    if b == 'B':
        keep &= ~ISPB
    return keep


def stage_cluster(a):
    E = pd.read_csv(f'{REP}/events.csv', parse_dates=['time'])
    D = pd.read_parquet(f'{REP}/pairs.parquet')
    M = dict(np.load(f'{WB}/meta.npz'))
    I, J = D.i.values, D.j.values
    rows = []
    for b in BANDS:
        Cm = np.stack(D[f'cc{b}'].values)
        fs = fixed_subset(E, M, b)
        for name, thr, strict, stations in (('mf_90', 0.90, False, None), ('mf_95', 0.95, False, None),
                                            ('mf_90s', 0.90, True, None), ('mf_90_fixedsub', 0.90, False, fs)):
            ok, nel, nv = vote_arr(Cm, thr, strict, stations)
            # code review R2: secondary re-detections never form families; pairs < 30 s apart excluded (overlapping windows)
            nosec = ~E.secondary.fillna(False).values.astype(bool) & ~E.secondary_own.fillna(False).values.astype(bool)
            tt = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
            far = np.abs(tt[J] - tt[I]) >= 30
            for setname, evmask in (('primary', ~E.pm24.values & nosec), ('with_pm24', nosec),
                                    ('no_overlap', ~E.pm24.values & ~E.overlap.values & nosec)):
                m = ok & far & evmask[I] & evmask[J]
                lab = components(len(E), I[m], J[m])
                col = f'{name}_{b}_{setname}'
                E[col] = lab
                fam = E[lab >= 0].groupby(col)
                rows.append(dict(variant=col, band=b, rule=name, set=setname, pairs=int(m.sum()), families=int(fam.ngroups),
                                 events=int((lab >= 0).sum()), families_ge5=int((fam.size() >= 5).sum()),
                                 multi_template_frac=float((fam.tid.nunique() > 1).mean()) if fam.ngroups else np.nan,
                                 events_M_ge_1p5=int(((lab >= 0) & (E.mag_mf >= 1.5)).sum()),
                                 stations=','.join(np.array(STA)[fs]) if stations is not None else 'all eligible'))
                if setname == 'primary':
                    F = fam.agg(n=('k', 'size'), first=('time', 'min'), last=('time', 'max'), x=('x', 'median'),
                                y=('y', 'median'), z=('z', 'median'), mag=('mag_mf', 'median'), mag_max=('mag_mf', 'max'),
                                n_templates=('tid', 'nunique'), tepochs=('tepoch', lambda s: ','.join(sorted(set(s)))),
                                footprint=('footprint', lambda s: s.mode().iloc[0] if len(s.mode()) else ''),
                                n_overlap=('overlap', 'sum'), n_high=('tier', lambda s: int((s == 'HIGH').sum())))
                    F['median_recurrence_days'] = fam.time.apply(lambda s: s.sort_values().diff().dt.total_seconds().div(86400).median())
                    F['mag_min'] = fam.mag_mf.min()
                    # code review O3 / repeater review 9: 'repeating' needs overlapping dt.cc relocations (overlap stage)
                    # or ALL members M >= 1; otherwise 'co-located'
                    F['label'] = np.where(F.mag_min >= 1.0, 'repeating (all M >= 1)', 'co-located')
                    F.to_csv(f'{REP}/families_{name}_{b}.csv')
    E.to_csv(f'{REP}/events_families.csv', index=False)
    V = pd.DataFrame(rows)
    V.to_csv(f'{REP}/variants.csv', index=False)
    print(V.to_string())


# ------------------------------------------------------------------------------------------------------------ checks
def overlap_old_pairs(E):
    """directly accepted fixed_90 edges of the existing catalogue (pairs_cc.parquet + votes with the 28 base stations,
    code review R3) between events that are in the MF event set (cat_id matched)."""
    R0 = f'{C.ROOT}/data/sci/repeaters_2008_2026'
    X = pd.read_csv(f'{R0}/clusters.csv')
    X['cid'] = X.EventID.astype(str)
    X['row'] = np.arange(len(X))
    E = E.assign(cid=E.cat_id.astype(str).str.replace('nc', '', regex=False))
    m = E.merge(X[['cid', 'row', 'fixed_90']], on='cid', how='inner')
    Pp = pd.read_parquet(f'{R0}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'cc', 'band_i', 'band_j', 'snr_i', 'snr_j'])
    F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv')
    base = set(F.station[F.stage.str.startswith('base')])
    Pp = Pp[Pp.sta.isin(base) & (Pp.band_i == Pp.band_j) & (Pp.snr_i >= 5) & (Pp.snr_j >= 5) & Pp.cc.notna()]
    g = Pp.assign(v=Pp.cc >= 0.90).groupby(['i', 'j']).agg(n_el=('v', 'size'), n_v=('v', 'sum'))
    acc = g.index[((g.n_v >= 2) & (g.n_v >= 0.5 * g.n_el)).values]
    r2k = dict(zip(m.row, m.k))
    pairs = {(min(r2k[a_], r2k[b_]), max(r2k[a_], r2k[b_])) for a_, b_ in acc if a_ in r2k and b_ in r2k}
    return m[m.fixed_90 >= 0], pairs


def stage_validate(a):
    E = pd.read_csv(f'{REP}/events.csv', parse_dates=['time'])
    z = np.load(f'{WB}/prescreen.npz')
    I, J, keep = z['I'], z['J'], z['keep']
    m, old = overlap_old_pairs(E)
    cand = set(zip(I, J))
    surv = set(zip(I[keep], J[keep]))
    oldc = old & cand
    out = dict(overlap_events_in_fixed90=int(len(m)), old_fixed90_pairs=len(old), old_pairs_that_are_candidates=len(oldc),
               old_pairs_surviving_prescreen=len(oldc & surv), survival=len(oldc & surv) / max(len(oldc), 1))
    # random 1 % of 1-5 km candidate pairs through the full rule
    sep = np.linalg.norm(E[['x', 'y', 'z']].values[I] - E[['x', 'y', 'z']].values[J], axis=1)
    rng = np.random.default_rng(11)
    q = np.where((sep >= 1) & (sep <= 5))[0]
    q = rng.choice(q, max(1, len(q) // 100), replace=False)
    q = np.r_[q, rng.choice(np.where(sep < 1)[0], min(20000, (sep < 1).sum()), replace=False)]
    Ii, Jj, CA, CB = exact_any(I[q], J[q], a.procs)
    # GPU vs CPU reference on 2,000 of them
    q2 = q[:2000]
    _, _, gA, gB = exact_any(I[q2], J[q2], a.procs, gpu=True)
    cI, cJ, cA, cB = exact_any(I[q2], J[q2], a.procs, gpu=False)
    gi = {(x, y): k for k, (x, y) in enumerate(zip(I[q2], J[q2]))}
    rows = [gi[(x, y)] for x, y in zip(cI, cJ)]
    dA = np.abs(gA[rows].astype(np.float32) - cA.astype(np.float32))
    dB = np.abs(gB[rows].astype(np.float32) - cB.astype(np.float32))
    out['gpu_vs_cpu'] = dict(pairs=len(rows), max_abs_diff_A=float(np.nanmax(dA)) if np.isfinite(dA).any() else None,
                             max_abs_diff_B=float(np.nanmax(dB)) if np.isfinite(dB).any() else None,
                             nan_mismatch=int((np.isfinite(gA[rows].astype(np.float32)) != np.isfinite(cA.astype(np.float32))).sum()))
    kq = dict(zip(zip(I[q], J[q]), keep[q]))
    sq = dict(zip(zip(I[q], J[q]), sep[q]))
    for b, Cm in (('A', CA), ('B', CB)):
        ok, nel, nv = vote_arr(Cm, 0.90)
        s = np.array([sq[(x, y)] for x, y in zip(Ii, Jj)])
        kk = np.array([kq[(x, y)] for x, y in zip(Ii, Jj)])
        bins = pd.cut(s, [0, 0.25, 0.5, 1, 2, 3, 4, 5])
        curve = pd.DataFrame(dict(b=bins, ok=ok)).groupby('b', observed=False).ok.agg(['size', 'mean'])
        out[f'band{b}_pass_rate_vs_sep'] = {str(k): dict(n=int(v['size']), rate=float(v['mean'])) for k, v in curve.iterrows()}
        from scipy.stats import beta
        na, nk = int(ok.sum()), int((ok & kk).sum())
        lb = float(beta.ppf(0.05, nk, na - nk + 1)) if na and nk else None      # one-sided 95 % lower bound
        out[f'band{b}_prescreen_recall_mf90'] = dict(accepted=na, with_prescreen=nk, recall=float(nk / max(na, 1)),
                                                     recall_lower95=lb)
    json.dump(out, open(f'{REP}/prescreen_validation.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def stage_checks(a):
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'])
    D = pd.read_parquet(f'{REP}/pairs.parquet')
    M = dict(np.load(f'{WB}/meta.npz'))
    I, J = D.i.values, D.j.values
    out = {}
    # 1 agreement with fixed_90 among the overlap events
    m, old = overlap_old_pairs(E)
    for b in BANDS:
        for name, thr, strict in (('mf_90', 0.90, False), ('mf_95', 0.95, False), ('mf_90s', 0.90, True)):
            ok, _, _ = vote_arr(np.stack(D[f'cc{b}'].values), thr, strict)
            acc = set(zip(I[ok], J[ok]))
            mk = set(m.k)
            new_ov = {p for p in acc if p[0] in mk and p[1] in mk}
            out[f'agree_{name}_{b}'] = dict(old_pairs=len(old), recovered=len(old & acc), recovery=len(old & acc) / max(len(old), 1),
                                            new_pairs_among_overlap_events=len(new_ov - old))
    # 2 same-template separation null (both located, > 0.5 km apart): full rule on all such candidate pairs (<= 20000)
    z = np.load(f'{WB}/prescreen.npz')
    Ic, Jc = z['I'], z['J']
    loc = E.loc_ok.values
    sep = np.linalg.norm(E[['x', 'y', 'z']].values[Ic] - E[['x', 'y', 'z']].values[Jc], axis=1)
    st = (E.tid.values[Ic] == E.tid.values[Jc]) & loc[Ic] & loc[Jc]
    rng = np.random.default_rng(13)
    for lab_, msk in (('same_template_sep_gt_0p5km', st & (sep > 0.5)), ('same_template_sep_lt_0p25km', st & (sep < 0.25))):
        q = np.where(msk)[0]
        q = rng.choice(q, min(20000, len(q)), replace=False) if len(q) else q
        Ii, Jj, CA, CB = exact_any(Ic[q], Jc[q], a.procs)
        for b, Cm in (('A', CA), ('B', CB)):
            ok, _, _ = vote_arr(Cm, 0.90)
            out[f'null_{lab_}_{b}'] = dict(pairs=int(len(Ii)), accepted=int(ok.sum()), rate=float(ok.mean()) if len(ok) else None)
    # 3 noise-window null: event i's window vs the window of the same length 20 s earlier at event j (pre-event noise)
    out.update(noise_null(E, D, M, a.procs))
    # 4 n_eligible by year and magnitude (mf_90 accepted pairs, band A and B)
    for b in BANDS:
        ok, nel, nv = vote_arr(np.stack(D[f'cc{b}'].values), 0.90)
        T = pd.DataFrame(dict(year=E.time.dt.year.values[I], mag=pd.cut(E.mag_mf.values[I], [-9, 1, 1.5, 2, 9]), nel=nel, ok=ok))
        out[f'n_eligible_{b}_by_year'] = T[T.ok].groupby('year').nel.describe()[['count', 'mean', '50%', 'min']].round(2).to_dict('index')
        out[f'n_eligible_{b}_by_mag'] = T[T.ok].groupby('mag', observed=True).nel.describe()[['count', 'mean', '50%', 'min']].round(2).rename(index=str).to_dict('index')
        out[f'two_of_two_fraction_{b}'] = float(((nel == 2) & ok).sum() / max(ok.sum(), 1))
    # 5 station-loss re-vote: pre-2022 accepted pairs with only the stations available after 2022-12
    A = pd.read_csv(f'{C.OUT}/availability_daily.csv', index_col=0, parse_dates=True)
    post = (A.loc['2023-01-01':] >= 0.5).mean() >= 0.8
    post_set = np.array([bool(post.get(c, False)) for c in STA])
    pre = E.time.values[I] < np.datetime64('2022-01-01')
    for b in BANDS:
        Cm = np.stack(D[f'cc{b}'].values)
        ok, _, _ = vote_arr(Cm, 0.90)
        ok2, _, _ = vote_arr(Cm, 0.90, stations=post_set & (~ISPB if b == 'B' else True))
        out[f'station_loss_revote_{b}'] = dict(post_2022_12_stations=list(np.array(STA)[post_set]),
                                                pre2022_accepted=int((ok & pre).sum()), retained=int((ok & ok2 & pre).sum()),
                                                fraction=float((ok & ok2 & pre).sum() / max((ok & pre).sum(), 1)))
    # 6 template span / footprint per family; pairs < 30 s
    for b in BANDS:
        col = f'mf_90_{b}_primary'
        F = E[E[col] >= 0].groupby(col)
        out[f'family_template_span_{b}'] = dict(families=int(F.ngroups), multi_template=float((F.tid.nunique() > 1).mean()) if F.ngroups else None,
                                                footprint=E[E[col] >= 0].footprint.value_counts().to_dict())
    dt = np.abs((E.time.values[J] - E.time.values[I]).astype('timedelta64[ms]').astype(float) / 1000)
    L30 = D[dt < 30].assign(dt_s=dt[dt < 30])
    L30[['i', 'j', 'dt_s', 'nelA', 'nelB']].assign(time_i=E.time.values[L30.i], time_j=E.time.values[L30.j]).to_csv(f'{REP}/pairs_lt30s.csv', index=False)
    out['pairs_lt30s'] = int(len(L30))
    json.dump(out, open(f'{REP}/checks.json', 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


def _noise_job(idx):
    I, J, M = _G['I'], _G['J'], _G['M']
    W = {b: np.load(f'{WB}/wf{b}.npy', mmap_mode='r') for b in BANDS}
    ml = int(SR)
    out = []
    for q in idx:
        i, j = I[q], J[q]
        for b in BANDS:
            cc = np.full(NST, np.nan)
            for si, code in enumerate(STA):
                if (b == 'B' and ISPB[si]) or not elig(M, b, np.array([i]), np.array([j]), si)[0]:
                    continue
                P, S, r = M['P'][i, si], M['S'][i, si], M['R'][i, si]
                w0 = int(round((P - max(1.0, 0.03 * r) + PRE) * SR))
                w1 = int(round((S + max(5.0, 0.08 * r) + PRE) * SR))
                L = w1 - w0
                n0 = int(1 * SR)                              # noise at event j: array start + 1 s (origin - 44 s ..)
                if w0 - ml < 0 or w1 + ml > NW or n0 + L + 2 * ml > int((PRE - 10) * SR):
                    continue
                v = []
                for ci in range(1 if code in ZONLY else 3):
                    x = np.asarray(W[b][i, si, ci, w0 - ml:w1 + ml], np.float64)
                    y = np.asarray(W[b][j, si, ci, n0:n0 + L + 2 * ml], np.float64)
                    if np.isfinite(x).all() and np.isfinite(y).all() and x.any() and y.any():
                        v.append(cc_lag(x, y, ml)[0])
                if v:
                    cc[si] = np.mean(v)
            out.append((q, b, cc))
    return out


def noise_null(E, D, M, procs, n=20000):
    rng = np.random.default_rng(17)
    q = rng.choice(len(D), min(n, len(D)), replace=False)
    _G.update(I=D.i.values[q], J=D.j.values[q], M=M)
    res = [x for ch in C.elastic_map(_noise_job, np.array_split(np.arange(len(q)), max(1, len(q) // 300)), maxp=procs) for x in ch]
    out = {}
    for b in BANDS:
        Cm = np.stack([r[2] for r in res if r[1] == b])
        ok, nel, nv = vote_arr(Cm, 0.90)
        fin = np.isfinite(Cm)
        out[f'noise_null_{b}'] = dict(pairs=int(len(Cm)), station_values=int(fin.sum()),
                                      false_vote_rate=float((Cm[fin] >= 0.90).mean()) if fin.any() else None,
                                      pairs_accepted=int(ok.sum()))
    return out


def noise_rms(W, SC, k, si, nc):
    """median 1-s RMS of origin - 44 .. - 10 s (the stored pre-event noise), counts."""
    x = np.asarray(W[k, si, :nc, int(1 * SR):int((PRE - 10) * SR)], np.float64) * SC[k, si, :nc, None]
    if not np.isfinite(x).all():
        return np.nan
    w = int(SR)
    return float(np.median([np.sqrt(np.mean(x[:, m:m + w] ** 2)) for m in range(0, x.shape[1] - w + 1, w // 2)]))


def stage_synth(a):
    """review 7iii: accepted pairs, event j scaled by alpha = 10^(-dM / c) and added to the pre-event noise of another event
    (same station, same band) -> pass probability of the pair vs the scaled magnitude, per station regime."""
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'])
    D = pd.read_parquet(f'{REP}/pairs.parquet')
    M = dict(np.load(f'{WB}/meta.npz'))
    c = json.load(open(f'{C.OUT}/prod_magcal.json'))['c']
    rng = np.random.default_rng(19)
    rows = []
    for b in BANDS:
        Cm = np.stack(D[f'cc{b}'].values)
        ok, _, _ = vote_arr(Cm, 0.90)
        q = np.where(ok)[0]
        q = rng.choice(q, min(a.nsynth, len(q)), replace=False) if len(q) else q
        W = np.load(f'{WB}/wf{b}.npy', mmap_mode='r')
        SC = np.load(f'{WB}/scale{b}.npy')
        ml = int(SR)
        A = pd.read_csv(f'{C.OUT}/availability_daily.csv', index_col=0, parse_dates=True)
        regimes = {'13': np.ones(NST, bool),
                   '11-12': np.array([c_ not in ('NC.KCO', 'BK.JCC') for c_ in STA]),
                   '10': np.array([c_ not in ('NC.KCO', 'BK.JCC', 'NC.KCT') for c_ in STA])}
        for qq in q:
            i, j = D.i.values[qq], D.j.values[qq]
            dm = float(rng.uniform(0, 2.0))
            al = 10 ** (-dm / c)
            nz = rng.integers(len(E))
            cc = np.full(NST, np.nan)
            for si, code in enumerate(STA):
                if (b == 'B' and ISPB[si]) or not elig(M, b, np.array([i]), np.array([j]), si)[0]:
                    continue
                P, S, r = M['P'][i, si], M['S'][i, si], M['R'][i, si]
                w0 = int(round((P - max(1.0, 0.03 * r) + PRE) * SR))
                w1 = int(round((S + max(5.0, 0.08 * r) + PRE) * SR))
                L = w1 - w0 + 2 * ml
                n0 = int(1 * SR)
                if w0 - ml < 0 or w1 + ml > NW or n0 + L > int((PRE - 10) * SR):
                    continue
                v = []
                for ci in range(1 if code in ZONLY else 3):
                    x = np.asarray(W[i, si, ci, w0 - ml:w1 + ml], np.float64) * SC[i, si, ci]
                    y = np.asarray(W[j, si, ci, w0 - ml:w1 + ml], np.float64) * SC[j, si, ci]
                    nn = np.asarray(W[nz, si, ci, n0:n0 + L], np.float64) * SC[nz, si, ci]
                    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(nn).all()):
                        continue
                    # noise of event j's own window is kept (it is real); the added noise is from another event's pre-event
                    v.append(cc_lag(x, al * y + nn, ml)[0])
                # code review R4: SNR of the scaled event in the added noise must still be >= 5:
                # SNR' = sqrt(al^2 (SNR_j^2 - 1) Nj^2 + al^2 Nj^2 + Nn^2) / sqrt(al^2 Nj^2 + Nn^2)
                snj = M[f'SNR_{b}'][j, si]
                Nj = noise_rms(W, SC, j, si, nc_ := (1 if code in ZONLY else 3))
                Nn = noise_rms(W, SC, nz, si, nc_)
                if not (np.isfinite(Nj) and np.isfinite(Nn) and np.isfinite(snj)):
                    v = []
                else:
                    snr2 = np.sqrt(al ** 2 * snj ** 2 * Nj ** 2 + Nn ** 2) / np.sqrt(al ** 2 * Nj ** 2 + Nn ** 2)
                    if snr2 < 5:
                        v = []
                if v:
                    cc[si] = np.mean(v)
            for rg, stset in regimes.items():
                o, nel, nv = vote_arr(cc[None, :], 0.90, stations=stset)
                rows.append(dict(band=b, regime=rg, mag_j=float(E.mag_mf.values[j]) - dm, dm=dm, passed=bool(o[0]), nel=int(nel[0])))
    R = pd.DataFrame(rows)
    R['mbin'] = pd.cut(R.mag_j, np.arange(-2, 3.01, 0.25))
    S_ = R.groupby(['band', 'regime', 'mbin'], observed=True).passed.agg(['size', 'mean']).reset_index()
    S_.to_csv(f'{REP}/synthetic_recovery.csv', index=False)
    print(S_.to_string())


T100 = f'{C.BASE}/rep100'
ID0 = 800000000


def stage_topup_select(a):
    """100-sps top-up (user approval 2026-12-05): events of candidate pairs (any station CC >= 0.8, either band) that fail
    only for lack of eligible stations (not accepted, < 4 eligible) or are borderline (a station CC in 0.85-0.92), and every
    event of an mf_90 / mf_95 family (either band, primary or with_pm24 set) -> BASE/rep100/ncedc_events.txt in the layout
    of data/sci/repeaters_2008_2026 (EventID = 800000000 + k; time = MF origin; MF location and magnitude), so the
    existing pipeline (sci_dvv_deep_shallow_repdl -> sci_repeaters_tt3d -> sci_repeaters_2008_2026 load/snr/pairs/cluster,
    with REP_OUT / REP2_OUT = BASE/rep100) applies the exact fixed_90 rule at 100 sps, 1-12 Hz, the 28 base stations."""
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'])
    D = pd.read_parquet(f'{REP}/pairs.parquet')
    sel = set()
    for b in BANDS:
        Cm = np.stack(D[f'cc{b}'].values).astype(np.float32)
        ok, nel, nv = vote_arr(Cm, 0.90)
        few = ~ok & (nel < 4) & (np.nanmax(np.where(np.isfinite(Cm), Cm, -1), 1) >= 0.8)
        border = ((Cm >= 0.85) & (Cm < 0.92)).any(1)
        m = few | border
        sel |= set(D.i.values[m]) | set(D.j.values[m])
    fam_cols = [c for c in E.columns if c.startswith(('mf_90_', 'mf_95_')) and ('primary' in c or 'with_pm24' in c)]
    for c in fam_cols:
        sel |= set(E.k[E[c] >= 0])
    _, ll = C.fault_frame()
    X = E[E.k.isin(sel)].copy()
    lat, lon = ll(X.x.values, X.y.values)
    os.makedirs(T100, exist_ok=True)
    out = pd.DataFrame({'#EventID': ID0 + X.k.values, 'Time': X.time.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-2],
                        'Latitude': np.round(lat, 5), 'Longitude': np.round(lon, 5), 'Depth/km': np.round(X.z.values, 3),
                        'Author': 'MF', 'Catalog': 'MF', 'Contributor': 'MF', 'ContributorID': '', 'MagType': 'Mmf',
                        'Magnitude': np.round(X.mag_mf.values, 2), 'MagAuthor': 'MF', 'EventLocationName': 'Ferndale MF',
                        'EventType': 'earthquake'})
    out = out.sort_values('Time')
    out.to_csv(f'{T100}/ncedc_events.txt', sep='|', index=False)
    C.log(f'top-up: {len(out)} events -> {T100}/ncedc_events.txt')


def stage_topup_merge(a):
    """100-sps re-vote with the exact existing rule (sci_repeaters_2008_2026.votes, 'fixed' variant: 28 base stations, same
    band, SNR >= 5, co-located sites once, >= 2 votes and >= 50 %; thr 0.90 / 0.95) on BASE/rep100/pairs_cc.parquet, then
    the MF set rules (code review R2: no secondary / secondary_own events, pairs >= 30 s apart; primary = without the
    first-24-h events) -> families f100_90 / f100_95; compared with the 40-sps mf_90 families (both bands)."""
    import importlib
    os.environ['REP2_OUT'] = T100
    RR = importlib.import_module('sci_repeaters_2008_2026')
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'])
    X = pd.read_csv(f'{T100}/ncedc_events.txt', sep='|')
    X.columns = [c.strip().lstrip('#') for c in X.columns]
    X['t'] = pd.to_datetime(X.Time)
    X = X.sort_values('t').reset_index(drop=True)                 # catalog() order of the existing code
    row2k = (X.EventID - ID0).values
    Pp = pd.read_parquet(f'{T100}/pairs_cc.parquet')
    F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv')
    base = list(F.station[F.stage.str.startswith('base')])
    nosec = ~E.secondary.fillna(False).values.astype(bool) & ~E.secondary_own.fillna(False).values.astype(bool)
    pm = E.pm24.values.astype(bool)
    tt = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
    out = {}
    for thr in (0.90, 0.95):
        g, ok = RR.votes(Pp, thr, base, 5.0, 0.5, True, 'cc')
        pr = np.array(list(g.index[ok.values]))
        ki, kj = row2k[pr[:, 0]], row2k[pr[:, 1]]
        m = nosec[ki] & nosec[kj] & (np.abs(tt[ki] - tt[kj]) >= 30)
        for setname, ev in (('primary', ~pm), ('with_pm24', np.ones(len(E), bool))):
            mm = m & ev[ki] & ev[kj]
            lab = components(len(E), ki[mm], kj[mm])
            col = f'f100_{int(thr * 100)}_{setname}'
            E[col] = lab
            out[col] = dict(pairs=int(mm.sum()), families=int(len(set(lab[lab >= 0]))), events=int((lab >= 0).sum()),
                            families_ge5=int((pd.Series(lab[lab >= 0]).value_counts() >= 5).sum()))
        g.reset_index().assign(accepted=ok.values).to_csv(f'{REP}/f100_votes_{int(thr * 100)}.csv', index=False)
    # comparison with the 40-sps families (pairs in the same family)
    def fam_pairs(col):
        return {(p, q) for f, gg in E[E[col] >= 0].groupby(col) for p in gg.k for q in gg.k if p < q}
    f100 = fam_pairs('f100_90_primary')
    for b in BANDS:
        mf = fam_pairs(f'mf_90_{b}_primary')
        out[f'compare_mf_90_{b}'] = dict(mf_family_pairs=len(mf), f100_family_pairs=len(f100), common=len(mf & f100),
                                         mf_pairs_kept=len(mf & f100) / max(len(mf), 1), f100_new=len(f100 - mf))
    # merge labels with the existing catalogue (fixed_90 of results/repeaters_2008_2026): extends vs new
    Xo = pd.read_csv(f'{C.ROOT}/data/sci/repeaters_2008_2026/clusters.csv')
    Xo['cid'] = Xo.EventID.astype(str)
    E['cid'] = E.cat_id.astype(str).str.replace('nc', '', regex=False)
    E = E.merge(Xo[['cid', 'fixed_90']].rename(columns={'fixed_90': 'old_fixed_90'}), on='cid', how='left')
    E['old_fixed_90'] = E.old_fixed_90.fillna(-1).astype(int)
    fam = E[E.f100_90_primary >= 0].groupby('f100_90_primary')
    ext = fam.old_fixed_90.agg(lambda s: int((s >= 0).any()))
    out['merge_existing'] = dict(families=int(len(ext)), extend_existing=int(ext.sum()), new=int((ext == 0).sum()),
                                 existing_families_touched=int(E.old_fixed_90[(E.f100_90_primary >= 0) & (E.old_fixed_90 >= 0)].nunique()))
    Fm = fam.agg(n=('k', 'size'), first=('time', 'min'), last=('time', 'max'), x=('x', 'median'), y=('y', 'median'),
                 z=('z', 'median'), mag=('mag_mf', 'median'), mag_min=('mag_mf', 'min'), n_templates=('tid', 'nunique'),
                 old_fixed_90=('old_fixed_90', lambda s: ','.join(str(v) for v in sorted(set(s[s >= 0])))))
    Fm['extends_existing'] = Fm.old_fixed_90 != ''
    Fm.to_csv(f'{REP}/families_f100_90.csv')
    E.to_csv(f'{REP}/events_families.csv', index=False)
    json.dump(out, open(f'{REP}/topup_compare.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def stage_final_tables(a):
    """final review items 2 / 3: per-pair eligibility (n_eligible, n_votes, 2-of-2), the strict variant (base rule and
    >= 3 votes and >= 4 eligible), recurrence classes (reviewer's definitions), edge flag and the SVD overlap classes per
    family -> REP/f100_pairs_90.csv, REP/families_f100_90.csv (columns added), REP/events_families.csv (f100_90s_primary,
    f100_recurrence, f100_edge)."""
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'], low_memory=False)
    X = pd.read_csv(f'{T100}/ncedc_events.txt', sep='|')
    X.columns = [c.strip().lstrip('#') for c in X.columns]
    X['t'] = pd.to_datetime(X.Time)
    row2k = (X.sort_values('t').reset_index(drop=True).EventID - ID0).values
    V = pd.read_csv(f'{REP}/f100_votes_90.csv')
    V['ki'], V['kj'] = row2k[V.i.values], row2k[V.j.values]
    nosec = ~E.secondary.fillna(False).values.astype(bool) & ~E.secondary_own.fillna(False).values.astype(bool)
    tt = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
    filt = nosec[V.ki] & nosec[V.kj] & (np.abs(tt[V.ki] - tt[V.kj]) >= 30) & ~E.pm24.values[V.ki] & ~E.pm24.values[V.kj]
    col = 'f100_90_primary'
    fam = E[col].values
    A = V[V.accepted & filt].copy()
    A['family'] = np.where(fam[A.ki] == fam[A.kj], fam[A.ki], -1)
    A['two_of_two'] = (A.n_el == 2) & (A.n_v == 2)
    A['strict'] = (A.n_v >= 3) & (A.n_el >= 4)
    A = A.rename(columns={'n_el': 'n_eligible', 'n_v': 'n_votes'})
    A[['ki', 'kj', 'family', 'n_eligible', 'n_votes', 'two_of_two', 'strict']].to_csv(f'{REP}/f100_pairs_90.csv', index=False)
    S_ = A[A.strict]
    E['f100_90s_primary'] = components(len(E), S_.ki.values, S_.kj.values)
    # recurrence classes (final review definitions)
    rows = []
    for f, g in E[E[col] >= 0].groupby(col):
        t = g.time.sort_values()
        d = t.diff().dt.total_seconds().dropna().values
        ti = t.values.astype('datetime64[s]').astype(np.int64)
        nb = np.minimum(np.r_[np.inf, np.diff(ti)], np.r_[np.diff(ti), np.inf]) <= 86400
        span = (t.max() - t.min()).total_seconds() / 86400
        cv = float(np.std(d, ddof=1) / np.mean(d)) if len(d) >= 2 and np.mean(d) > 0 else np.nan
        # final catalogues review item 2: quasi-periodic needs >= 5 events (CV ddof 1); 3-4 events over >= 1 yr = recurring
        # (event-level class; the released labels are the episode-based ones of sci_fd_mf_final.py)
        cls = ('burst' if nb.mean() >= 0.5 else 'pair' if len(g) == 2
               else 'quasi-periodic' if (len(g) >= 5 and cv < 1.0 and span >= 365)
               else 'recurring' if (len(g) <= 4 and span >= 365) else 'irregular')
        pa = A[A.family == f]
        rows.append(dict(family=f, recurrence_class=cls, burst_frac=float(nb.mean()), cv=cv, span_d=span,
                         min_dt_s=float(d.min()) if len(d) else np.nan,
                         edge=bool(g.x.median() < -10 or (g.x < -15).any()),
                         pairs=len(pa), pairs_two_of_two=int(pa.two_of_two.sum()), pairs_strict=int(pa.strict.sum()),
                         median_n_eligible=float(pa.n_eligible.median()) if len(pa) else np.nan,
                         in_strict_variant=bool((E.f100_90s_primary.values[g.k.values] >= 0).any())))
    R = pd.DataFrame(rows).set_index('family')
    O = pd.read_csv(f'{C.OUT}/hypodd/family_overlap_svd_f100.csv').set_index('fam')
    keep = [c for c in O.columns if c.startswith('class_') or c in ('pairs_relocated', 'median_sep_m', 'median_err2s_m', 'large_family_subsets')]
    F = pd.read_csv(f'{REP}/families_f100_90.csv', index_col=0)
    F = F[[c for c in F.columns if c not in R.columns and c not in keep]].join(R).join(O[keep])
    for c in [c for c in F.columns if c.startswith('class_')]:
        F[c] = F[c].fillna('unclassified')
    F.index.name = 'family'
    F.to_csv(f'{REP}/families_f100_90.csv')
    E['f100_recurrence'] = E[col].map(R.recurrence_class)
    E['f100_edge'] = E[col].map(R.edge)
    E.to_csv(f'{REP}/events_families.csv', index=False)
    out = dict(pairs=len(A), two_of_two_share=float(A.two_of_two.mean()), median_n_eligible=float(A.n_eligible.median()),
               strict_families=int(len(set(E.f100_90s_primary[E.f100_90s_primary >= 0]))),
               strict_events=int((E.f100_90s_primary >= 0).sum()), strict_pairs=int(len(S_)),
               recurrence=R.recurrence_class.value_counts().to_dict(),
               recurrence_events=E[E[col] >= 0].f100_recurrence.value_counts().to_dict(),
               edge_families=int(R.edge.sum()), edge_events=int(E.f100_edge.fillna(False).astype(bool).sum()))
    for c in ('class_M_3MPa_1x', 'class_M_3MPa_2x', 'class_MM2018_3MPa_1x', 'class_MM2018_3MPa_2x',
              'class_R2016_3MPa_1x', 'class_R2016_3MPa_2x'):
        if c in F:
            out[c] = F[c].value_counts().to_dict()
            out[c + '_nonburst'] = F[F.recurrence_class != 'burst'][c].value_counts().to_dict()
    json.dump(out, open(f'{REP}/final_tables.json', 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


def rupture_radius_m(M, dsig=3e6):
    """circular crack radius (m) for moment magnitude M (MF magnitude used as Mw) and stress drop dsig (Pa)."""
    M0 = 10 ** (1.5 * np.asarray(M, float) + 9.1)
    return (7 * M0 / (16 * dsig)) ** (1 / 3)


def stage_overlap(a):
    """repeater review 9 / user 2026-12-05: label a family 'repeating' when its accepted pairs overlap on the hypoDD dt.cc
    relocations (separation <= r_i + r_j, Brune-type circular radii at 3 MPa; also at 1 and 10 MPa) for >= 50 % of its
    accepted pairs with both events relocated, or when all members have M >= 1; otherwise 'co-located'."""
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'])
    X = pd.read_csv(f'{C.OUT}/hypodd/reloc.csv')
    X = X[X.rep_k >= 0].set_index('rep_k')
    E['xr'], E['yr'], E['zr'] = E.k.map(X.xr), E.k.map(X.yr_f), E.k.map(X.depth)
    rows = []
    for b in BANDS:
        col = f'mf_90_{b}_primary'
        acc = pd.read_parquet(f'{REP}/pairs.parquet')
        Cm = np.stack(acc[f'cc{b}'].values)
        ok, _, _ = vote_arr(Cm, 0.90)
        A = acc[ok][['i', 'j']]
        A = A[(E[col].values[A.i] >= 0) & (E[col].values[A.i] == E[col].values[A.j])]
        P1, P2 = E.loc[A.i, ['xr', 'yr', 'zr']].values, E.loc[A.j, ['xr', 'yr', 'zr']].values
        sep = np.linalg.norm(P1 - P2, axis=1) * 1000
        for ds in (1e6, 3e6, 10e6):
            rr = rupture_radius_m(E.mag_mf.values[A.i], ds) + rupture_radius_m(E.mag_mf.values[A.j], ds)
            A[f'overlap_{int(ds / 1e6)}MPa'] = sep <= rr
        A['sep_m'] = sep
        A['fam'] = E[col].values[A.i]
        for f, g in A.groupby('fam'):
            gg = g[np.isfinite(g.sep_m)]
            mem = E[E[col] == f]
            frac = float(gg.overlap_3MPa.mean()) if len(gg) else np.nan
            rows.append(dict(band=b, family=int(f), n=len(mem), pairs_relocated=len(gg), median_sep_m=float(gg.sep_m.median()) if len(gg) else np.nan,
                             overlap_frac_1MPa=float(gg.overlap_1MPa.mean()) if len(gg) else np.nan, overlap_frac_3MPa=frac,
                             overlap_frac_10MPa=float(gg.overlap_10MPa.mean()) if len(gg) else np.nan,
                             mag_min=float(mem.mag_mf.min()), mag_median=float(mem.mag_mf.median()),
                             label='repeating' if ((np.isfinite(frac) and frac >= 0.5) or mem.mag_mf.min() >= 1.0) else 'co-located'))
    O = pd.DataFrame(rows)
    O.to_csv(f'{REP}/family_overlap.csv', index=False)
    print(O.groupby(['band', 'label']).agg(families=('family', 'size'), events=('n', 'sum')).to_string())
    print(O.groupby('band')[['median_sep_m', 'overlap_frac_3MPa']].median().round(2).to_string())


def stage_figure(a):
    """figures/ferndale_mf_repeaters.png from the final repeater catalogue (data/sci/ferndale_mf/final/: fixed_90 at 100 sps,
    strict variant, all families; final catalogues review item 5): quasi-periodic families (>= 5 events or episodes) most
    visible, recurring / irregular / pair repeaters lighter, bursts muted; isolated events = dots, burst episodes = open
    squares; overlap demonstrated at 2x the SVD errors starred (gold: MF magnitude as Mw; open: only with the R2016 or
    MM2018 ML -> Mw conversion); edge families outlined; M >= 5.5 events labelled; station-loss note."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIN = f'{C.OUT}/final'
    R = pd.read_csv(f'{FIN}/ferndale_repeaters.csv', parse_dates=['time'])
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv').set_index('family')
    H = pd.read_csv(f'{FIN}/ferndale_mf_catalog_robust.csv', parse_dates=['time'])
    sty = {'quasi-periodic': dict(c='#d62728', lw=1.2, ms=4.5, a=0.95, z=7),
           'burst+repeater, quasi-periodic episodes': dict(c='#7b1fa2', lw=1.0, ms=3.6, a=0.9, z=6),
           'recurring': dict(c='#ff7f0e', lw=0.6, ms=3.0, a=0.8, z=5),
           'irregular': dict(c='#1f77b4', lw=0.5, ms=2.6, a=0.7, z=4),
           'burst+repeater, other': dict(c='#c5a3d9', lw=0.4, ms=2.4, a=0.6, z=3),
           'pair': dict(c='#2ca02c', lw=0.4, ms=2.2, a=0.6, z=3),
           'burst': dict(c='0.55', lw=0.3, ms=2.0, a=0.45, z=2)}
    F['typ'] = np.where(F.rep_type == 'repeater', F.rep_subtype,
                        np.where(F.rep_type == 'burst', 'burst',
                                 np.where(F.episode_subtype == 'quasi-periodic', 'burst+repeater, quasi-periodic episodes',
                                          'burst+repeater, other')))
    fig, ax = plt.subplots(2, 1, figsize=(15.5, 9), gridspec_kw=dict(height_ratios=[2.3, 1]), sharex=True)
    from matplotlib.transforms import blended_transform_factory as btf
    ax[0].scatter(H.time, H.x, s=0.4, c='0.88', rasterized=True, label='HIGH-tier catalogue')
    for typ in ('burst', 'pair', 'burst+repeater, other', 'irregular', 'recurring', 'burst+repeater, quasi-periodic episodes',
                'quasi-periodic'):
        st = sty[typ]
        fams = F.index[F.typ == typ]
        n_ev = 0
        for f in fams:
            g = R[R.family == f].sort_values('time')
            n_ev += len(g)
            ax[0].plot(g.time, g.x, '-', c=st['c'], lw=st['lw'], alpha=st['a'], zorder=st['z'])
            iso, bu = g[~g.in_burst], g[g.in_burst]
            ax[0].scatter(iso.time, iso.x, s=st['ms'] ** 2, color=st['c'], alpha=st['a'], zorder=st['z'])           # isolated
            if len(bu):                                                  # one open square per burst episode
                ep = bu.groupby('episode_id').agg(t=('time', 'min'), x=('x', 'median'), n=('x', 'size'))
                ax[0].scatter(ep.t, ep.x, s=np.minimum(10 + 5 * ep.n, 120), marker='s', facecolor='none',
                              edgecolor=st['c'], alpha=min(1, st['a'] + 0.1), lw=0.8, zorder=st['z'])
        lab = typ if typ.startswith('burst') else f'repeater, {typ}'
        ax[0].scatter([], [], color=st['c'], s=16, label=f'{lab}: {len(fams)} families, {n_ev} events')
    ed = F.index[F.edge]
    for f in ed:
        g = R[R.family == f]
        ax[0].scatter(g.time, g.x, s=7, facecolor='none', edgecolor='0.3', lw=0.5, zorder=8)
    ax[0].scatter([], [], s=16, facecolor='none', edgecolor='0.3', label=f'edge families (median x < -10 km): {len(ed)}')
    ax[0].scatter([], [], s=12, c='k', label='isolated event (filled dot)')
    ax[0].scatter([], [], s=30, marker='s', facecolor='none', edgecolor='k', lw=0.8,
                  label='burst episode (open square, size ~ events; members <= 1 day apart)')
    dM = F.overlap_M_3MPa_2x == 'demonstrated'
    dR = F.overlap_R2016_3MPa_2x == 'demonstrated'
    dMM = F.overlap_MM2018_3MPa_2x == 'demonstrated'
    for f in F.index[dM]:
        g = R[R.family == f]
        ax[0].scatter(g.time.median(), g.x.median(), marker='*', s=170, c='gold', edgecolor='k', lw=0.7, zorder=10)
    for f in F.index[(dR | dMM) & ~dM]:
        g = R[R.family == f]
        ax[0].scatter(g.time.median(), g.x.median(), marker='*', s=60, facecolor='none', edgecolor='k', lw=0.5, zorder=9)
    ax[0].scatter([], [], marker='*', s=90, c='gold', edgecolor='k',
                  label=(f'same-patch overlap at 2x SVD errors, 3 MPa (PROVISIONAL):\n' if 'overlap_provisional' in F.columns else
                         f'same-patch overlap, 3 MPa, conservative errors\n(2 x max(2 x largest sigma_SVD over 3 cutoffs, cutoff range)):\n') +
                        f'{int(dM.sum())} (M as Mw) / {int(dR.sum())} (R2016) / '
                        f'{int(dMM.sum())} (MM2018) families;\ngold = M as Mw, open = only with R2016 / MM2018')
    ax[0].set_ylabel('along-fault x (km)')
    ax[0].set_ylim(-20, 52)
    ax[0].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.005, 1.0), ncol=1, frameon=False)
    ax[0].set_title(f'Co-located repeating earthquake families 2014-2026 (fixed_90 at 100 sps, strict: >= 3 votes of >= 4 '
                    f'eligible stations; {len(F)} families, {len(R)} events)', fontsize=9, loc='left', pad=14)
    for typ in ('quasi-periodic', 'recurring', 'irregular', 'burst+repeater, quasi-periodic episodes', 'burst+repeater, other'):
        for f in F.index[F.typ == typ]:
            g = R[R.family == f].sort_values('time')
            t_ep = g.groupby('episode_id').time.min().sort_values()        # episode recurrence (first event of each)
            if len(t_ep) >= 3:
                ax[1].plot(t_ep.iloc[1:], t_ep.diff().dt.total_seconds().iloc[1:] / 86400, 'o-', ms=2, lw=0.5,
                           c=sty[typ]['c'], alpha=0.75)
    ax[1].set_yscale('log')
    ax[1].set_ylabel('recurrence interval (days)')
    ax[1].set_title('episode recurrence intervals (families with >= 3 episodes; colours as above)', fontsize=9, loc='left')
    ax[1].text(1.005, 0.5, 'Many short intervals in 2023-24:\naftershock-period bursts\nof the 2022 M6.4.', transform=ax[1].transAxes,
               ha='left', va='center', fontsize=7, color='0.3')
    big = [('2014-03-10 05:18', 'M6.8'), ('2021-12-20 20:10', 'M6.2'), ('2022-12-20 10:34', 'M6.4'), ('2024-12-05 18:44', 'M7.0')]
    for t, lab in big:
        t = pd.Timestamp(t)
        for x_ in ax:
            x_.axvline(t, c='r', lw=0.6, alpha=0.5)
        ax[0].text(t, 1.003, lab, color='r', fontsize=7, va='bottom', ha='center', transform=btf(ax[0].transData, ax[0].transAxes))
    ax[0].text(1.005, 0.0, 'Station loss after 2022: re-voting pre-2022\npairs with the post-2023 stations keeps 71 %;\n'
               'family counts and rates across 2022\nare not directly comparable.', transform=ax[0].transAxes, ha='left',
               va='bottom', fontsize=7, color='0.25')
    fig.savefig(f'{C.FIG}/ferndale_mf_repeaters.png', dpi=130, bbox_inches='tight')
    C.log('saved', f'{C.FIG}/ferndale_mf_repeaters.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['events', 'extract', 'prescreen', 'exact', 'validate', 'cluster', 'checks', 'synth',
                                      'topup_select', 'topup_merge', 'overlap', 'final_tables', 'figure'])
    ap.add_argument('--procs', type=int, default=40, help='upper bound; the actual count follows the free cores')
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--band', default='B', choices=['A', 'B', 'f100'])
    ap.add_argument('--nsynth', type=int, default=3000)
    ap.add_argument('--cpu', action='store_true', help='exact stage on CPU (reference) instead of the GPU')
    a = ap.parse_args()
    globals()[f'stage_{a.stage}'](a)

#!/usr/bin/env python3
"""Fortuna 2014 tremor search, step 2: per station-day detector features (Krauss et al. STA/LTA inputs, envelopes for
the envelope cross-correlation locator, spectra for the classification).

Input: BASE/d40 (NC/BK, 40 sps) and the 20-sps PB archive (sci_fortuna_tremor_common.load_day), counts / overall
sensitivity -> m/s.  Classification channel ('cls'): N (HHN / EH1) where horizontals exist, else Z.
Saved per station-day (BASE/feat/NET.STA/NET.STA.YYYY-MM-DD.npz), all on the UTC day grid:
  medA  (8640,)  median |x| of the 2-8 Hz band-passed cls trace per 10 s (Krauss: 3-10 Hz, |x|, 10-s medians);
                 NaN where > 20 % of the 10 s is gap (gaps dilated by 5 s for filter edges)
  medK  (8640,)  same at 3-10 Hz (Krauss's band) - only for >= 40 sps stations (NaN for PB 20 sps)
  rmsA  (86400,) 1-s RMS of 2-8 Hz cls (impulsiveness and the 15-s Gaussian-smoothed envelope of the classifier)
  envA  (86400,) 1-Hz envelope for the locator: |analytic signal| of 2-8 Hz, RMS over the horizontal components
                 (Z for Z-only stations), low-passed at 0.2 Hz (Krauss: 5 s low-pass, 4-pole Butterworth, causal)
                 and sampled at 1 Hz (Wech & Creager 2008 use horizontal envelopes; the band here is 2-8 Hz)
  ok1   (86400,) bool, every sample of the second present (all comps used)
  psd   (8640, 101) float16 log10 PSD ((m/s)^2/Hz) of cls per 10 s: Welch, 5-s Hann segments, 50 % overlap (3 per
                 10 s), 0-20 Hz at 0.2 Hz - only for 40-sps stations (Krauss frequency ratio 5-10 / 10-15 Hz and
                 the tonal-noise peak flag need it).
Filters are causal 4-pole Butterworth (as obspy's default used by Krauss et al.).
Usage: python -I scripts/sci_fortuna_tremor_features.py [--workers 4] [--loop]   (--loop: rerun until all present)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402


def feat_path(code, day):
    return f'{C.FEAT}/{code}/{code}.{day:%Y-%m-%d}.npz'


def bp(x, f1, f2, fs):
    sos = butter(4, [f1, f2], btype='band', fs=fs, output='sos')
    return sosfilt(sos, x)


def lp(x, f, fs):
    sos = butter(4, f, btype='low', fs=fs, output='sos')
    return sosfilt(sos, x)


def channels(d):
    hz = [c for c in d if c[-1] in 'NE12']
    z = [c for c in d if c[-1] == 'Z']
    cls = next((c for c in d if c[-1] in 'N1'), z[0] if z else None)
    return hz, z, cls


def dilate(bad, k):
    if k <= 0 or not bad.any():
        return bad
    c = np.convolve(bad.astype(np.int8), np.ones(2 * k + 1, np.int8), mode='same')
    return c > 0


def compute(d, code, day, fs, inject=None):
    """d: chan -> (counts, ok) at fs.  inject(chan, t_axis) -> m/s array to add (calibration).  -> feature dict."""
    out = {}
    n = int(round(86400 * fs))
    hz, z, cls = channels(d)
    if cls is None:
        return None
    ms = {}
    okall = np.ones(n, bool)
    for ch, (x, ok) in d.items():
        s = C.sensitivity(code, ch, day)
        if not np.isfinite(s) or s <= 0:
            return None
        y = x / s
        if inject is not None:
            y = y + inject(ch) * ok
        ms[ch] = y
        okall &= ok
    bad = dilate(~d[cls][1], int(5 * fs))
    xa = bp(ms[cls], 2.0, 8.0, fs)
    xa[bad] = 0.0
    k10 = int(10 * fs)
    A = np.abs(xa).reshape(-1, k10)
    gf = bad.reshape(-1, k10).mean(1)
    out['medA'] = np.where(gf > 0.2, np.nan, np.median(A, 1)).astype(np.float32)
    if fs >= 40:
        xk = bp(ms[cls], 3.0, 10.0, fs)
        xk[bad] = 0.0
        out['medK'] = np.where(gf > 0.2, np.nan, np.median(np.abs(xk).reshape(-1, k10), 1)).astype(np.float32)
    else:
        out['medK'] = np.full(8640, np.nan, np.float32)
    k1 = int(fs)
    r = np.sqrt((xa.reshape(-1, k1) ** 2).mean(1))
    g1 = bad.reshape(-1, k1).any(1)
    out['rmsA'] = np.where(g1, np.nan, r).astype(np.float32)
    # locator envelope (horizontals RMS, or Z)
    comps = hz if hz else z
    e2 = np.zeros(n)
    for ch in comps:
        y = bp(ms[ch], 2.0, 8.0, fs)
        nf = 1 << int(np.ceil(np.log2(n)))
        e = np.abs(hilbert(y, nf)[:n])
        e2 += e ** 2
    env = lp(np.sqrt(e2 / len(comps)), 0.2, fs)
    okc = np.ones(n, bool)
    for ch in comps:
        okc &= d[ch][1]
    bad_e = dilate(~okc, int(10 * fs))
    out['envA'] = np.where(bad_e.reshape(-1, k1).any(1), np.nan, env.reshape(-1, k1)[:, 0]).astype(np.float32)
    out['ok1'] = okall.reshape(-1, k1).all(1)
    if fs >= 40:
        seg = int(5 * fs)
        y = ms[cls].reshape(-1, k10)
        segs = np.stack([y[:, 0:seg], y[:, seg // 2:seg // 2 + seg], y[:, seg:2 * seg]], 1)
        segs = segs - segs.mean(-1, keepdims=True)
        w = np.hanning(seg + 1)[:-1] if False else np.hanning(seg)
        from scipy.signal import get_window
        w = get_window('hann', seg)
        F = np.fft.rfft(segs * w, axis=-1)
        P = (np.abs(F) ** 2) / (fs * (w ** 2).sum())
        P[..., 1:-1] *= 2
        P = P.mean(1)[:, :101]
        P[gf > 0.2] = np.nan
        out['psd'] = np.log10(np.maximum(P, 1e-30)).astype(np.float16)
    out['cls'] = cls
    out['fs'] = fs
    return out


def job(args):
    code, day = args
    fn = feat_path(code, day)
    if os.path.exists(fn):
        return 'skip'
    d = C.load_day(code, day)
    if d is None:
        return 'nodata'
    o = compute(d, code, day, C.FS[C.KIND[code]])
    if o is None:
        return 'bad'
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn + '.tmp.npz', **o)
    os.replace(fn + '.tmp.npz', fn)
    return 'ok'


def ready(code, day):
    if C.KIND[code] == 'pb':
        return os.path.exists(C.pb20_path(code, day))
    p = C.d40_path(code, day)
    return os.path.exists(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--loop', action='store_true')
    a = ap.parse_args()
    while True:
        jobs = [(c, d) for d in C.DAYS for c in C.CODES if not os.path.exists(feat_path(c, d)) and ready(c, d)]
        C.log(f'{len(jobs)} station-days to do')
        if jobs:
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(job, jobs, chunksize=4))
            C.log(pd.Series(res).value_counts().to_dict())
        if not a.loop:
            break
        dl_alive = os.path.exists(f'{C.BASE}/download.pid') and os.path.exists(
            f'/proc/{open(f"{C.BASE}/download.pid").read().strip()}')
        if not dl_alive and not jobs:
            break
        if not jobs:
            time.sleep(60)


if __name__ == '__main__':
    main()

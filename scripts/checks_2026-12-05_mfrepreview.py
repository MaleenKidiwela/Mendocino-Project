#!/usr/bin/env python3
"""Review checks of the MF repeater / relocation code (plans/ferndale_fault_mf_code_review.md, section 'Repeaters +
relocation code review', 2026-12-05).  Read-only; CPU only (the cupy code paths are run with a numpy shim); prints only.
  gpucpu   R._gpu_cc_group (numpy shim) vs R.cc_lag(sub=True) on synthetic pairs incl. peaks at the +-1 s lag edge and
           gaps; the prescreen kernel arithmetic vs cc_lag on S windows
  parab    sub-sample peak accuracy vs known fractional shifts (band-limited noise, 40 sps)
  dtsign   hypoDD dt.cc: H.gpu_cc_lag (numpy shim) + the stage_dtcc dt formula on synthetic events with known arrival times
           and non-grid pseudo picks -> error of dt
  vote     vote_arr: strict variant vs the base rule
  grid     sample grid of the saved raw windows vs the detection times (is the origin-aligned extraction exact?)
  chunks   hypoDD data volume per x-chunk (HIGH unflagged + repeater events, 30 neighbours <= 2 km) vs MAXDATA 5e6, MAXEVE 8000
  pool     free_procs / elastic_map behaviour
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_mfrepreview.py <what>
"""
import sys
import types

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_repeaters as R  # noqa: E402


def shim():
    """numpy stand-in for the cupy calls used in the GPU code (asarray, asnumpy, fft, ...)."""
    s = types.SimpleNamespace()
    for k in ('arange', 'asarray', 'full', 'nan', 'float32', 'isnan', 'abs', 'where', 'linalg', 'zeros', 'concatenate',
              'cumsum', 'maximum', 'minimum', 'sqrt', 'argmax', 'clip', 'nanmean'):
        setattr(s, k, getattr(np, k))
    s.fft = np.fft
    s.asnumpy = np.asarray
    return s


def bandnoise(n, rng, f1=1.0, f2=12.0, sr=40.0):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [f1, f2], 'band', fs=sr, output='sos'), rng.standard_normal(n))


def fshift(x, d):
    """delay x by d samples (fractional, Fourier)."""
    n = len(x)
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * d), n)


def gpucpu():
    rng = np.random.default_rng(1)
    cp = shim()
    nev, NW, ml = 40, 1200, 40
    X = np.zeros((nev, 1, NW), np.float32)
    base = bandnoise(NW + 200, rng)
    for k in range(nev):
        d = rng.uniform(-45, 45)                                  # includes shifts beyond +-1 s (edge peaks)
        x = fshift(base, d)[100:100 + NW] + rng.uniform(0.05, 1.5) * bandnoise(NW, rng)
        X[k, 0] = x / np.abs(x).max()
    X[3, 0, 500:520] = np.nan                                     # a gap
    I, J = np.triu_indices(nev, 1)
    w0 = np.full(len(I), 300)
    n = 500
    g = R._gpu_cc_group(cp, X, I, J, w0, n, ml, 1)[:, 0]
    c = np.array([R.cc_lag(X[i, 0, 300 - ml:300 + n + ml].astype(np.float64), X[j, 0, 300 - ml:300 + n + ml].astype(np.float64), ml)[0]
                  if np.isfinite(X[i, 0, 300 - ml:300 + n + ml]).all() and np.isfinite(X[j, 0, 300 - ml:300 + n + ml]).all() else np.nan
                  for i, j in zip(I, J)])
    lag = np.array([R.cc_lag(X[i, 0, 300 - ml:300 + n + ml].astype(np.float64), X[j, 0, 300 - ml:300 + n + ml].astype(np.float64), ml)[1]
                    if np.isfinite(c[q]) else np.nan for q, (i, j) in enumerate(zip(I, J))])
    edge = np.abs(lag) >= ml - 0.5
    ok = np.isfinite(c)
    print(f'GPU kernel (numpy shim) vs cc_lag: pairs {len(I)}, NaN agreement {bool((np.isfinite(g) == ok).all())}, '
          f'max |d| {np.nanmax(np.abs(g - c)):.2e}; edge-peak pairs {int(edge.sum())}, max |d| there {np.nanmax(np.abs(g - c)[edge]) if edge.any() else 0:.2e}')
    # prescreen arithmetic: reversed-normalised S window in a 512 FFT, sliding norm of B (length NA + 2 ML)
    NA, ML, L = 200, 40, 512
    a = X[1, 0, 400:400 + NA].astype(np.float64)
    bseg = X[2, 0, 400 - ML:400 + NA + ML].astype(np.float64)
    a_ = (a - a.mean()) / np.linalg.norm(a - a.mean())
    A = np.zeros(L)
    A[:NA] = a_[::-1]
    B = np.zeros(L)
    B[:NA + 2 * ML] = bseg
    y = np.fft.irfft(np.fft.rfft(A) * np.fft.rfft(B), L)[NA - 1:NA - 1 + 2 * ML + 1]
    c1 = np.r_[0, np.cumsum(bseg)]
    c2 = np.r_[0, np.cumsum(bseg ** 2)]
    s1 = c1[NA:] - c1[:-NA]
    sd = np.sqrt(np.maximum(c2[NA:] - c2[:-NA] - s1 * s1 / NA, 1e-30))
    pv = np.clip(y / sd, -1, 1).max()
    ref = R.cc_lag(X[1, 0, 400 - ML:400 + NA + ML].astype(np.float64), bseg, ML, sub=False)[0]
    print(f'prescreen arithmetic vs cc_lag(sub=False): {pv:.6f} vs {ref:.6f}')


def parab():
    rng = np.random.default_rng(2)
    out = []
    for it in range(400):
        x = bandnoise(2000, rng, 1, 12)
        d = rng.uniform(-1, 1) * (39.9 if it % 4 == 0 else 5)
        y = fshift(x, d)
        a, b = x[500:500 + 680], y[500:500 + 680]
        c_s, l_s = R.cc_lag(a, b, 40, sub=True)
        c_n, _ = R.cc_lag(a, b, 40, sub=False)
        out.append((d, l_s, c_s, c_n))
    O = np.array(out)
    inner = np.abs(O[:, 0]) < 39
    print(f'identical shifted waveforms: lag error |sub-sample - true| median {np.median(np.abs(O[inner, 1] - O[inner, 0])):.3f} samples, '
          f'max {np.max(np.abs(O[inner, 1] - O[inner, 0])):.3f}; CC sub median {np.median(O[inner, 2]):.4f} (min {O[inner, 2].min():.4f}), '
          f'no-sub median {np.median(O[inner, 3]):.4f} (min {O[inner, 3].min():.4f}); any CC > 1: {bool((O[:, 2] > 1).any())}')


def dtsign():
    import sci_fd_mf_hypodd as H
    cp = shim()
    rng = np.random.default_rng(3)
    SR, PRE, NW = H.SR, H.PRE, H.NW
    n_ev = 30
    T = rng.uniform(5, 15, n_ev)                                   # true S arrival after each origin (s)
    pick = T + rng.uniform(-0.15, 0.15, n_ev) + rng.uniform(0, 1, n_ev) / SR   # pseudo picks with error, non-grid
    wav = bandnoise(400, rng, 1, 8)
    wav *= np.hanning(400)
    X = np.zeros((n_ev, NW), np.float32)
    for k in range(n_ev):
        x = np.zeros(NW)
        pos = (T[k] + PRE) * SR - 100                              # feature at T: wavelet centre index 100 -> start pos
        x[:400] = wav
        x = fshift(x, pos) + 0.02 * bandnoise(NW, rng, 1, 8)
        X[k] = x
    I, J = np.triu_indices(n_ev, 1)
    b0_, b1_ = H.WIN['S']
    n = int(round((b0_ + b1_) * SR))
    tt = pick
    w0i = np.round((tt[I] - b0_ + PRE) * SR).astype(int)
    w0j = np.round((tt[J] - b0_ + PRE) * SR).astype(int)
    ri = (tt[I] - b0_ + PRE) * SR - w0i
    rj = (tt[J] - b0_ + PRE) * SR - w0j
    cc, lag = H.gpu_cc_lag(cp, X, I, J, w0i, w0j, n)
    ok = (np.abs(pick[I] - pick[J] - (T[I] - T[J])) < 0.4) & (cc >= 0.7)
    dt_code = (tt[I] - tt[J]) - (lag + rj - ri) / SR               # as written in stage_dtcc
    dt_alt = (tt[I] - tt[J]) - (lag + ri - rj) / SR                # residual sign flipped
    dt_idx = (w0i - w0j - lag) / SR                                # directly from sample indices
    true = T[I] - T[J]
    for lab, d in (('code as written', dt_code), ('residual sign flipped', dt_alt), ('from sample indices', dt_idx)):
        e = (d - true)[ok] * 1000
        print(f'{lab}: dt error over {ok.sum()} pairs: rms {np.sqrt(np.mean(e ** 2)):.2f} ms, max {np.abs(e).max():.2f} ms')


def vote():
    X = np.array([[0.95, 0.93, 0.91, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1, 0.1]], np.float32)
    for strict in (False, True):
        ok, nel, nv = R.vote_arr(X, 0.90, strict)
        print(f'strict={strict}: 3 of 10 eligible stations >= 0.90 -> accepted {bool(ok[0])}')


def grid():
    from obspy import read
    E = pd.read_csv(f'{R.REP}/events.csv', parse_dates=['time'])
    t = E.time
    frac = ((t - t.dt.floor('s')).dt.total_seconds() * 1000) % 50
    print('detection origin times: ms modulo 50 -> unique values', np.unique(np.round(frac, 3))[:10])
    days = E.time.dt.strftime('%Y-%m-%d').drop_duplicates().sample(6, random_state=1)
    for d in days:
        st = read(f'{C.BASE}/windows/{d[:4]}/{d}_raw.mseed', headonly=True)
        offs = {}
        for tr in st:
            fs = tr.stats.sampling_rate
            ms = (tr.stats.starttime.timestamp * 1000) % (1000 / fs)
            offs.setdefault(f'{tr.stats.station} {fs:g}', set()).add(round(ms, 2))
        print(d, {k: sorted(v)[:3] for k, v in list(offs.items())[:13]})


def chunks():
    import sci_fd_mf_hypodd as H
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    Hh = D[D.fault & ~D.flagged & (D.tier == 'HIGH')]
    Re = pd.read_csv(f'{R.REP}/events.csv', parse_dates=['time'])
    key = lambda df: df.time.astype(str) + '_' + df.tid.astype(str)   # noqa: E731
    U = pd.concat([Re, Hh[~key(Hh).isin(set(key(Re)))]], ignore_index=True).sort_values('time').reset_index(drop=True)
    I, J = H.neighbour_pairs(U)
    nw = U.nwin.values
    print(f'events {len(U)}; neighbour pairs {len(I):,}')
    for ci, (core, allk) in enumerate(H.chunks_of(U)):
        m = np.isin(I, allk) & np.isin(J, allk)
        # upper bound per pair: common station-phases <= min(nwin_i, nwin_j) for ct and again for cc
        ub = int(np.minimum(nw[I[m]], nw[J[m]]).sum())
        print(f'chunk {ci}: core {len(core)}, events {len(allk)} (MAXEVE 8000), pairs {int(m.sum()):,}, '
              f'dt rows upper bound ct + cc {2 * ub:,} (MAXDATA 5,000,000)')


def pool():
    import inspect
    print(inspect.getsource(C.free_procs))
    print('free_procs now:', C.free_procs(40), '| load', open('/proc/loadavg').read().split()[:3])


if __name__ == '__main__':
    globals()[sys.argv[1]]()

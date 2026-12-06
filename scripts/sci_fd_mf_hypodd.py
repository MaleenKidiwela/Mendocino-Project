#!/usr/bin/env python3
"""hypoDD relocation of the HIGH tier of the Ferndale fault-wide MF catalogue (amendment 1 item 4; coordinator 2026-12-05:
whole HIGH tier, fed by the repeater pair pass) + the repeater-family events, and the repeater overlap test on the result.

Events: unflagged HIGH fault detections (all magnitudes) UNION the repeater event set (data/sci/ferndale_mf/repeaters/
events.csv, incl. its first-24-h events) -> REL/events.csv (hid = 1..N, hypoDD ids).
Waveforms: band A (1-8 Hz, 40-sps grid, all 13 stations) as in sci_fd_mf_repeaters: rows of repeater events copied from
BASE/repeaters/wfA.npy, the others extracted once from the saved raw windows (same code) -> BASE/hypodd/wfA.npy.
Pseudo picks (catalogue times): per event and station-phase, the template's window pick (window start + 0.5 s, P on Z,
S on the horizontals / Z at EH-only stations) relative to the detection origin, shifted by the detection's sub-sample window
lag (production _win.parquet, window CC >= 0.5); weight 1 (window CC >= 0.7) / 0.5 (0.5-0.7); no pick without a template
window or with window CC < 0.5.
Pairs: each event's <= 30 nearest neighbours within 2 km (MF locations).
dt.ct: pseudo-pick differences for those pairs (stations with picks in both).
dt.cc (GPU): per pair x station x phase, event i's window [pick_i - 0.5, pick_i + 1.5 s] (P, Z) or [pick_i - 0.5,
pick_i + 2.5 s] (S; per horizontal component, the component with the higher CC kept) slid over event j's data around
pick_j, lag +-0.5 s, parabolic sub-sample peak; dt = t_i - t_j = (w0i - w0j - lag) / SR (code review H1, synthetic test
asserted before every run); edge peaks dropped (H2); kept if CC >= 0.70; weight = CC (as run_cc_v2_main).
RE-RUN (coordinator 2026-12-05, after scripts/checks_2026-12-05_dtcc_diag.py): windows P -0.2 .. +0.8 s, S -0.3 .. +1.2 s,
lag +-0.3 s with edge rejection, 1-12 Hz at NC/BK (band B) and 1-8 Hz at PB (band A), CC >= 0.80, weight CC^2, outlier
test against dt predicted from the first-run relocations (reloc_run1.csv): |dt.cc - dt_pred| > max(60 ms, 3 robust SD per
station-phase) removed; cc-led iteration sets with WRCC 3 (runs 2-3); run 4 (final catalogues review item 1): absolute cc
cutoff in sets 4-5 = 3 x the robust cc residual spread at the iteration-13 solution, per chunk (stages abscut, famabscut,
rmsall).
Chunks <= 4,000 core events, <= 4.5 M dt rows asserted (H3); OBSCC 4, OBSCT 4 (H4); a run fails loudly on '>>>' or a
missing hypoDD.reloc (H3); events without production _win rows get picks from the saved processed windows (H5).
hypoDD (tools/HypoDD_big5, MAXEVE 8000): control file and 1-D model as data/sci/ferndale_hypodd/run_cc_v2_main/hypoDD.inp
(IDAT 3, ISTART 2 = start from the MF locations, LSQR, 5 iteration sets, DAMP 200/300), split along x into chunks of
<= 7,000 core events with 1-km overlap halos (halo events relocated but reported from their own chunk); one process per
chunk.
Outputs: REL/events.csv, REL/reloc.csv (hypoDD locations, x/y/z in fault coordinates, which chunk), REL/run_summary.csv;
chunk directories in BASE/hypodd/chunk_NN.
Then: repeater overlap test (sci_fd_mf_repeaters stage 'overlap' uses REL/reloc.csv).
REL = data/sci/ferndale_mf/hypodd.
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_mf_hypodd.py {events,extract,picks,dtcc,inputs,run,collect} [--procs 6]
       (dtcc: env lfegpu)
"""
import argparse
import glob
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import shutil
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_repeaters as R  # noqa: E402

REL = f'{C.OUT}/hypodd'
T100 = f'{C.BASE}/rep100'
HB = f'{C.BASE}/hypodd'
BIN = f'{C.ROOT}/tools/HypoDD_big5/src/hypoDD/hypoDD'
INP = f'{C.ROOT}/data/sci/ferndale_hypodd/run_cc_v2_main/hypoDD.inp'
SR, PRE, NW = R.SR, R.PRE, R.NW
STA = R.STA
NST = R.NST
WIN = {'P': (0.2, 0.8), 'S': (0.3, 1.2)}          # re-run (coordinator 2026-12-05): short windows around P and S
ML = int(0.3 * SR)                               # lag +-0.3 s, edge peaks rejected
CCMIN = 0.80
CHUNK = 4000                 # code review H3: <= 4.5 M dt rows per chunk (MAXDATA 5 M)
ROUNDS = 6                   # final review item 1: subset rounds for families > 195 members
SUB = 90                     # subset size: keeps the SVD data count below MAXDATA0 = 100,000 (190-member subsets overflowed)


def stage_events(a):
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    H = D[D.fault & ~D.flagged & (D.tier == 'HIGH')]
    Re = pd.read_csv(f'{R.REP}/events.csv', parse_dates=['time'])
    key = lambda df: df.time.astype(str) + '_' + df.tid.astype(str)           # noqa: E731
    Re['key'] = key(Re)
    H = H.assign(key=key(H))
    U = pd.concat([Re.drop(columns=[c for c in Re.columns if c in ('k',)]).assign(rep_k=Re.k.values),
                   H[~H.key.isin(set(Re.key))].assign(rep_k=-1)], ignore_index=True)
    U = U.sort_values('time').reset_index(drop=True)
    U['hid'] = np.arange(1, len(U) + 1)
    U['k'] = U.hid - 1
    os.makedirs(REL, exist_ok=True)
    U.to_csv(f'{REL}/events.csv', index=False)
    C.log(f'{len(U)} events ({(U.rep_k >= 0).sum()} from the repeater set, {(U.rep_k < 0).sum()} more HIGH)')


def stage_extract(a):
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    n = len(U)
    os.makedirs(HB, exist_ok=True)
    rk = U.rep_k.values
    have = np.where(rk >= 0)[0]
    for b in ('A', 'B'):
        if os.path.exists(f'{HB}/wf{b}.npy') and not a.redo:
            continue
        W = np.lib.format.open_memmap(f'{HB}/wf{b}.npy', mode='w+', dtype=np.float16, shape=(n, NST, 3, NW))
        src = np.load(f'{R.WB}/wf{b}.npy', mmap_mode='r')
        for b0 in range(0, len(have), 2000):
            g = have[b0:b0 + 2000]
            W[g] = src[rk[g]]
        for b0 in range(0, n, 2000):
            g = np.arange(b0, min(n, b0 + 2000))
            g = g[rk[g] < 0]
            if len(g):
                W[g] = np.nan
        W.flush()
        del W
    # the other events: extract once from the raw day windows with the repeater code (both bands)
    R.WB = HB
    X = U[rk < 0].copy()
    X['day'] = X.time.dt.strftime('%Y-%m-%d')
    jobs = [(d, list(zip(g.k, g.time.astype(str)))) for d, g in X.groupby('day')]
    for i, _ in enumerate(C.elastic_map(R._extract_day, jobs, maxp=a.procs)):
        if i % 300 == 0:
            C.log('extract', i, len(jobs))
    C.log('extracted')


def stage_picks(a):
    """pseudo picks from template window picks + the detection's window lag."""
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    days = sorted(U.time.dt.strftime('%Y-%m-%d').unique())
    Ws = []
    for d in days:
        f = f'{C.BASE}/scan/prod/{d}_win.parquet'
        if os.path.exists(f) and os.path.getsize(f) > 0:
            w = pd.read_parquet(f)
            if len(w):
                Ws.append(w)
    W = pd.concat(Ws, ignore_index=True)
    W = W.merge(U[['time', 'tid', 'k']], on=['time', 'tid'])
    rows = []
    for r in W.itertuples():
        if r.ccmax < 0.5:
            continue
        w = tp[int(r.tid)]['windows'][int(r.w)]
        rows.append(dict(k=r.k, code=w['code'], cid=w['cid'], phase=w['phase'], t=w['w0'] + 0.5 + r.lag,
                         wt=1.0 if r.ccmax >= 0.7 else 0.5, cc=r.ccmax))
    # code review H5: events without _win rows (winners added at K = 9.5) -> extras from the saved processed windows
    miss = U[~U.k.isin(set(W.k))]
    if len(miss):
        import sci_fd_mf_post as PO
        X = PO.extras_from_windows('prod', miss[['time', 'tid']].assign(time=pd.to_datetime(miss.time)), tp)
        if len(X):
            X = X.merge(U[['time', 'tid', 'k']], on=['time', 'tid'])
            for r in X.itertuples():
                if r.ccmax < 0.5:
                    continue
                w = tp[int(r.tid)]['windows'][int(r.w)]
                rows.append(dict(k=r.k, code=w['code'], cid=w['cid'], phase=w['phase'], t=w['w0'] + 0.5 + r.lag,
                                 wt=1.0 if r.ccmax >= 0.7 else 0.5, cc=r.ccmax))
        C.log(f'{len(miss)} events without _win rows: extras from the saved windows')
    P = pd.DataFrame(rows)
    # one pick per event x station x phase: the window with the highest CC
    P = P.sort_values('cc', ascending=False).drop_duplicates(['k', 'code', 'phase'])
    P.to_parquet(f'{REL}/picks.parquet', index=False)
    C.log(f'{len(P):,} pseudo picks for {P.k.nunique()} of {len(U)} events')


def neighbour_pairs(U, maxn=30, maxd=2.0):
    from scipy.spatial import cKDTree
    xyz = U[['x', 'y', 'z']].values
    d, j = cKDTree(xyz).query(xyz, k=maxn + 1, distance_upper_bound=maxd)
    I = np.repeat(np.arange(len(U)), maxn + 1)
    J = j.ravel()
    ok = (J < len(U)) & (J != I)
    I, J = np.minimum(I[ok], J[ok]), np.maximum(I[ok], J[ok])
    pr = np.unique(np.c_[I, J], axis=0)
    return pr[:, 0], pr[:, 1]


def synthetic_dt_test(cp):
    """code review H1: known arrivals at non-grid pseudo picks -> the dt.cc formula must recover them (< 2 ms rms)."""
    rng = np.random.default_rng(0)
    m, nwf = 400, NW
    t = np.arange(nwf) / SR
    X = np.zeros((2 * m, nwf), np.float32)
    true_dt, tti, ttj = [], [], []
    for p in range(m):
        Ti, Tj = rng.uniform(8, 20), rng.uniform(8, 20)            # arrival times after origin
        f0 = rng.uniform(2, 6)
        w = lambda T: np.exp(-((t - PRE - T) / 0.25) ** 2) * np.cos(2 * np.pi * f0 * (t - PRE - T))   # noqa: E731
        X[2 * p], X[2 * p + 1] = w(Ti), w(Tj)
        true_dt.append(Ti - Tj)
        tti.append(Ti + rng.uniform(-0.1, 0.1))                    # pseudo picks with errors (relative < the +-0.3 s
        ttj.append(Tj + rng.uniform(-0.1, 0.1))                    # lag range), off the sample grid
    tti, ttj = np.array(tti), np.array(ttj)
    b0_ = WIN['P'][0]
    n = int(round(sum(WIN['P']) * SR))
    w0i = np.round((tti - b0_ + PRE) * SR).astype(int)
    w0j = np.round((ttj - b0_ + PRE) * SR).astype(int)
    cc, lag = gpu_cc_lag(cp, cp.asarray(X), np.arange(0, 2 * m, 2), np.arange(1, 2 * m, 2), w0i, w0j, n)
    dt = (w0i - w0j - lag) / SR
    ok = np.abs(lag) < ML - 0.5
    err = np.sqrt(np.mean((dt[ok] - np.array(true_dt)[ok]) ** 2))
    assert err < 0.002, f'dt.cc synthetic test failed: {err * 1000:.1f} ms rms'
    C.log(f'dt.cc synthetic test: {err * 1000:.2f} ms rms over {ok.sum()} pairs')


def stage_dtcc(a):
    import cupy as cp
    synthetic_dt_test(cp)
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    P = pd.read_parquet(f'{REL}/picks.parquet')
    I, J = neighbour_pairs(U)
    C.log(f'{len(I):,} neighbour pairs')
    WA = np.load(f'{HB}/wfA.npy', mmap_mode='r')
    WB_ = np.load(f'{HB}/wfB.npy', mmap_mode='r')
    out = []
    for si, code in enumerate(STA):
        zonly = code in R.ZONLY
        W = WA if R.ISPB[si] else WB_            # re-run: 1-12 Hz at NC/BK (40 sps), 1-8 Hz at PB
        X = cp.asarray(np.asarray(W[:, si, :(1 if zonly else 3)], np.float32))
        for ph in ('P', 'S'):
            pk = P[(P.code == code) & (P.phase == ph)].set_index('k').t
            tt = np.full(len(U), np.nan)
            tt[pk.index.values] = pk.values
            q = np.where(np.isfinite(tt[I]) & np.isfinite(tt[J]))[0]
            if not len(q):
                continue
            b0_, b1_ = WIN[ph]
            n = int(round((b0_ + b1_) * SR))
            w0i = np.round((tt[I[q]] - b0_ + PRE) * SR).astype(int)
            w0j = np.round((tt[J[q]] - b0_ + PRE) * SR).astype(int)
            ok = (w0i >= 0) & (w0i + n <= NW) & (w0j - ML >= 0) & (w0j + n + ML <= NW)
            q, w0i, w0j = q[ok], w0i[ok], w0j[ok]
            comps = [0] if (ph == 'P' or zonly) else [1, 2]
            best = np.full((len(q), 2), np.nan)               # cc, lag (samples)
            for ci in comps:
                for b0 in range(0, len(q), 200000):
                    g = slice(b0, b0 + 200000)
                    cc, lag = gpu_cc_lag(cp, X[:, ci], I[q][g], J[q][g], w0i[g], w0j[g], n)
                    upd = ~(best[g, 0] >= cc)
                    bb = best[g]
                    bb[upd] = np.c_[cc, lag][upd]
                    best[g] = bb
            edge = np.abs(best[:, 1]) >= ML - 0.5          # code review H2: no measured peak at the lag edge
            keep = (best[:, 0] >= CCMIN) & ~edge
            dt = (w0i - w0j - best[:, 1]) / SR             # code review H1
            out.append(pd.DataFrame(dict(i=I[q][keep], j=J[q][keep], sta=code.split('.')[1], phase=ph, dt=dt[keep],
                                         cc=best[keep, 0], tti=tt[I[q]][keep], ttj=tt[J[q]][keep])))
            C.log(f'{code} {ph}: {len(q):,} pairs; CC >= {CCMIN}: {int((best[:, 0] >= CCMIN).sum()):,}; '
                  f'edge peaks dropped {int((edge & (best[:, 0] >= CCMIN)).sum()):,}; kept {keep.sum():,}')
        del X
        cp.get_default_memory_pool().free_all_blocks()
    D = pd.concat(out, ignore_index=True)
    # outlier test against predicted differential times (coordinator 2026-12-05): dt_pred from the first-run hypoDD
    # locations and origins (MF locations, unchanged origins, for events not relocated), Furlong 3-D tables;
    # reject |dt.cc - dt_pred| > max(60 ms, 3 x robust SD of the station-phase)
    n0 = len(D)
    D = D.assign(dt_pred=predicted_dt(U, D))
    r = D.dt - D.dt_pred
    sd = r.groupby([D.sta, D.phase]).transform(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    out_ = np.abs(r) > np.maximum(0.06, 3 * sd)
    C.log(f'outlier test vs predicted dt: {int(out_.sum()):,} of {n0:,} rows removed '
          f'(robust SD per station-phase median {float(sd.median()) * 1000:.0f} ms)')
    D = D[~out_]
    D['w'] = D.cc ** 2                                  # re-run: weight CC^2
    D = D.drop(columns=['tti', 'ttj'])
    D.to_parquet(f'{REL}/dtcc.parquet', index=False)
    C.log(f'dt.cc rows {len(D):,} for {D[["i", "j"]].drop_duplicates().shape[0]:,} pairs')


def predicted_dt(U, D):
    """t_i - t_j predicted for each dt.cc row from the first-run relocations (reloc_run1.csv: position + origin shift
    relative to the MF origin), MF positions otherwise; 3-D tables of sci_fd_mf_templates."""
    import sci_fd_mf_templates as TP
    T = TP.tt_tables()
    X = pd.read_csv(f'{REL}/reloc_run1.csv', parse_dates=['time']).set_index('k')
    _, ll = C.fault_frame()
    lat, lon = ll(U.x.values, U.y.values)
    dep = U.z.values.astype(float).copy()
    dO = np.zeros(len(U))
    r = X.reindex(U.k.values)
    m = r.relocated.fillna(False).values.astype(bool)
    lat[m], lon[m], dep[m] = r.lat.values[m], r.lon.values[m], r.depth.values[m]
    tr = pd.to_datetime(dict(year=r.yr, month=r.mo, day=r.dy, hour=r.hr, minute=r.mi), errors='coerce') + pd.to_timedelta(r.sc, 's')
    dO[m] = (tr.values[m] - U.time.values[m]).astype('timedelta64[ns]').astype(float) / 1e9
    xx, yy = T['tr'].transform(lon, lat)
    pts = np.c_[xx, yy, np.clip(dep, 0, 45)]
    pred = np.full(len(D), np.nan)
    sta2code = {c.split('.')[1]: c for c in STA}
    for (sta, ph), g in D.groupby(['sta', 'phase']):
        f = T[ph][sta2code[sta]]
        ti, tj = f(pts[g.i.values]), f(pts[g.j.values])
        pred[D.index.get_indexer(g.index)] = (ti + dO[g.i.values]) - (tj + dO[g.j.values])
    return pred


def gpu_cc_lag(cp, X, Ia, Ja, w0i, w0j, n):
    """CC of event i's window [w0i, w0i+n) over j's [w0j-ML, w0j+n+ML); parabolic peak; -> (cc, lag in samples) numpy."""
    m = len(Ia)
    ar, arb = cp.arange(n)[None, :], cp.arange(n + 2 * ML)[None, :]
    rows = cp.arange(m)[:, None]
    a = X[cp.asarray(Ia)][rows, cp.asarray(w0i)[:, None] + ar]
    b = X[cp.asarray(Ja)][rows, cp.asarray(w0j)[:, None] - ML + arb]
    bad = cp.isnan(a).any(1) | cp.isnan(b).any(1)
    a = cp.where(cp.isnan(a), 0, a)
    b = cp.where(cp.isnan(b), 0, b)
    a = a - a.mean(1, keepdims=True)
    rn = cp.linalg.norm(a, axis=1) + 1e-20
    Lf = 1 << int(np.ceil(np.log2(2 * n + 2 * ML)))
    num = cp.fft.irfft(cp.fft.rfft(b, Lf, axis=1) * cp.fft.rfft(a[:, ::-1], Lf, axis=1), Lf, axis=1)[:, n - 1:n - 1 + 2 * ML + 1]
    z = cp.zeros((m, 1), cp.float32)
    c1 = cp.concatenate([z, cp.cumsum(b, 1)], 1)
    c2 = cp.concatenate([z, cp.cumsum(b * b, 1)], 1)
    s1 = c1[:, n:] - c1[:, :-n]
    v = num / (rn[:, None] * cp.sqrt(cp.maximum(c2[:, n:] - c2[:, :-n] - s1 * s1 / n, 1e-30)))
    k = cp.argmax(v, 1)
    ix = cp.arange(m)
    y1 = v[ix, k]
    y0, y2 = v[ix, cp.maximum(k - 1, 0)], v[ix, cp.minimum(k + 1, 2 * ML)]
    den = y0 - 2 * y1 + y2
    inner = (k > 0) & (k < 2 * ML) & (den < 0)
    d = cp.where(inner, 0.5 * (y0 - y2) / cp.where(den < 0, den, -1), 0)
    pk = cp.where(inner, cp.minimum(1.0, y1 - 0.25 * (y0 - y2) * d), y1)
    pk = cp.where(bad, cp.nan, pk)
    return cp.asnumpy(pk), cp.asnumpy(k - ML + d)


def stage_dtcc100(a):
    """100-sps dt.cc for pairs whose both events were topped up (BASE/rep100 arrays of the existing pipeline: 100 Hz,
    origin - 10 .. + 60 s, 1-12 Hz as sci_repeaters_2008_2026.load_station): same pseudo picks, windows, lag +-0.3 s, edge
    rejection, CC >= 0.80, weight CC^2 and predicted-dt outlier test as the 40-sps re-run; these rows REPLACE the 40-sps
    rows of the same pair / station / phase in dtcc.parquet (the 40-sps file is kept as dtcc40.parquet).
    Replace rule (final review item 4): a 100-sps row replaces the 40-sps row of the same (i, j, station, phase) only if
    the 100-sps measurement itself passed CC >= 0.80, the edge test and the outlier test; if the 100-sps measurement was
    attempted but rejected (or not possible: gaps, window outside the 100-Hz array), the 40-sps row is kept. The merge is
    therefore not one-directional: a key can carry a 40-sps value although a 100-sps measurement was tried. Where both
    exist, dt100 - dt40 has median 0.00 ms and robust SD 1.2 ms (final review, 520,367 keys), so the mix does not bias dt."""
    import cupy as cp
    import importlib
    os.environ['REP2_OUT'] = T100
    RR = importlib.import_module('sci_repeaters_2008_2026')
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    P = pd.read_parquet(f'{REL}/picks.parquet')
    E100 = pd.read_csv(f'{T100}/ncedc_events.txt', sep='|')
    E100.columns = [c.strip().lstrip('#') for c in E100.columns]
    E100['t'] = pd.to_datetime(E100.Time)
    E100 = E100.sort_values('t').reset_index(drop=True)            # catalog() order of the existing code
    rk2row = dict(zip(E100.EventID - 800000000, E100.index))       # repeater k -> array row
    k2row = np.full(len(U), -1)
    for k, rk in zip(U.k, U.rep_k):
        if rk >= 0 and rk in rk2row:
            k2row[k] = rk2row[rk]
    I, J = neighbour_pairs(U)
    m = (k2row[I] >= 0) & (k2row[J] >= 0)
    I, J = I[m], J[m]
    C.log(f'{len(I):,} neighbour pairs with 100-sps data for both events')
    sr = 100.0
    mlh = int(0.3 * sr)
    out = []
    Mt = np.load(f'{T100}/arrays/meta.npz')
    for code in STA:
        if code not in list(Mt['sta']):
            continue
        Y = RR.load_station(code)                                    # (n_ev, ncomp, 7000) 1-12 Hz, NaN gaps
        X = cp.asarray(np.where(np.isfinite(Y), Y, np.nan).astype(np.float32))
        zonly = Y.shape[1] == 1
        for ph in ('P', 'S'):
            pk = P[(P.code == code) & (P.phase == ph)].set_index('k').t
            tt = np.full(len(U), np.nan)
            tt[pk.index.values] = pk.values
            q = np.where(np.isfinite(tt[I]) & np.isfinite(tt[J]))[0]
            if not len(q):
                continue
            b0_, b1_ = WIN[ph]
            n = int(round((b0_ + b1_) * sr))
            # array time axis: catalogue-time origin - 10 s; the top-up 'catalogue time' IS the MF origin
            w0i = np.round((tt[I[q]] - b0_ + 10.0) * sr).astype(int)
            w0j = np.round((tt[J[q]] - b0_ + 10.0) * sr).astype(int)
            ok = (w0i >= 0) & (w0i + n <= Y.shape[2]) & (w0j - mlh >= 0) & (w0j + n + mlh <= Y.shape[2])
            q, w0i, w0j = q[ok], w0i[ok], w0j[ok]
            comps = [0] if (ph == 'P' or zonly) else [1, 2]
            best = np.full((len(q), 2), np.nan)
            global ML
            ml_save, ML = ML, mlh
            for ci in comps:
                cc, lag = gpu_cc_lag(cp, X[:, ci], k2row[I[q]], k2row[J[q]], w0i, w0j, n)
                upd = ~(best[:, 0] >= cc)
                best[upd] = np.c_[cc, lag][upd]
            ML = ml_save
            edge = np.abs(best[:, 1]) >= mlh - 0.5
            keep = (best[:, 0] >= CCMIN) & ~edge
            dt = (w0i - w0j - best[:, 1]) / sr
            out.append(pd.DataFrame(dict(i=I[q][keep], j=J[q][keep], sta=code.split('.')[1], phase=ph, dt=dt[keep], cc=best[keep, 0])))
            C.log(f'100 sps {code} {ph}: {len(q):,} pairs, kept {keep.sum():,}')
        del X
        cp.get_default_memory_pool().free_all_blocks()
    D = pd.concat(out, ignore_index=True)
    D = D.assign(dt_pred=predicted_dt(U, D))
    r = D.dt - D.dt_pred
    sd = r.groupby([D.sta, D.phase]).transform(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    bad = np.abs(r) > np.maximum(0.06, 3 * sd)
    C.log(f'100 sps outlier test: {int(bad.sum()):,} of {len(D):,} rows removed')
    D = D[~bad].assign(w=lambda d: d.cc ** 2)
    D40 = pd.read_parquet(f'{REL}/dtcc.parquet')
    if not os.path.exists(f'{REL}/dtcc40.parquet'):
        D40.to_parquet(f'{REL}/dtcc40.parquet', index=False)
    D40 = pd.read_parquet(f'{REL}/dtcc40.parquet')
    key = lambda d: d.i.astype(str) + '_' + d.j.astype(str) + '_' + d.sta + '_' + d.phase       # noqa: E731
    D40 = D40[~key(D40).isin(set(key(D)))]
    M = pd.concat([D40.assign(sps=40), D.assign(sps=100)], ignore_index=True)
    M.to_parquet(f'{REL}/dtcc.parquet', index=False)
    C.log(f'dt.cc: {len(D):,} rows at 100 sps replace / add to {len(D40):,} 40-sps rows')


FAMD = f'{C.BASE}/hypodd_fam'


INPUT_FILES = ('event.sel', 'station.sel', 'dt.cc', 'dt.ct', 'hypoDD.inp', 'core_hid.npy')


def _lock_inputs(d):
    """final catalogues re-check item 2: hypoDD input files read-only (chmod a-w) once written, so that a later write
    fails instead of truncating a file that may be hard-linked into another run directory."""
    import stat
    for fn in INPUT_FILES:
        f = f'{d}/{fn}'
        if os.path.exists(f):
            os.chmod(f, os.stat(f).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _unlink_inputs(d):
    for fn in INPUT_FILES:
        if os.path.exists(f'{d}/{fn}'):
            os.remove(f'{d}/{fn}')


def _write_run(d, ks, U, lat, lon, dep, st, D, P, inp):
    """hypoDD input files for one family run (events ks: start positions lat/lon/dep, ids k + 1)."""
    os.makedirs(d, exist_ok=True)
    _unlink_inputs(d)
    with open(f'{d}/event.sel', 'w') as fo:
        for k in ks:
            t = U.time.iloc[k]
            fo.write(f'{t:%Y%m%d}  {t:%H%M%S}{int(t.microsecond / 1e4):02d}  {lat[k]:9.5f} {lon[k]:10.5f} {dep[k]:9.4f} '
                     f'{(U.mag_mf.iloc[k] if np.isfinite(U.mag_mf.iloc[k]) else 0):6.2f} 0.00 0.00 0.00 {k + 1:10d}\n')
    with open(f'{d}/station.sel', 'w') as fo:
        for code, sr_ in st.iterrows():
            if code in STA:
                fo.write(f'{code.split(".")[1]:<7s} {sr_.lat:10.5f} {sr_.lon:11.5f} {sr_.elev:7.1f}\n')
    kset = set(ks)
    Dc = D[D.i.isin(kset) & D.j.isin(kset)]
    with open(f'{d}/dt.cc', 'w') as fo:
        for (i, j), g in Dc.groupby(['i', 'j'], sort=False):
            fo.write(f'# {i + 1:9d} {j + 1:9d} 0.0\n')
            fo.write(''.join(f'{s_:<6s} {d_:9.5f} {w_:6.4f} {p_}\n' for s_, d_, w_, p_ in zip(g.sta, g.dt, g.w, g.phase)))
    Pk = P[P.k.isin(kset)]
    CT = Pk.merge(Pk, on=['sta', 'phase'], suffixes=('_i', '_j'))
    CT = CT[CT.k_i < CT.k_j]
    with open(f'{d}/dt.ct', 'w') as fo:
        for (i, j), g in CT.groupby(['k_i', 'k_j'], sort=False):
            if len(g) < 4:
                continue
            fo.write(f'# {i + 1:9d} {j + 1:9d}\n')
            fo.write(''.join(f'{s_:<6s} {a_:8.3f} {b_:8.3f} {min(w1, w2):5.2f} {p_}\n'
                             for s_, a_, b_, w1, w2, p_ in zip(g.sta, g.t_i, g.t_j, g.wt_i, g.wt_j, g.phase)))
    open(f'{d}/hypoDD.inp', 'w').write(inp)
    _lock_inputs(d)


def _family_pairs(band, E, rk2k, col):
    """accepted pairs inside one family of column col (rep indices i, j; hypoDD k = ki, kj; family fi), with the
    topup_merge filters (no secondary events, pairs >= 30 s apart)."""
    import sci_fd_mf_repeaters as RP
    if band == 'f100':
        V = pd.read_csv(f'{RP.REP}/f100_votes_90.csv')
        X100 = pd.read_csv(f'{T100}/ncedc_events.txt', sep='|')
        X100.columns = [c.strip().lstrip('#') for c in X100.columns]
        X100['t'] = pd.to_datetime(X100.Time)
        row2k = (X100.sort_values('t').EventID - 800000000).values
        V = V[V.accepted]
        A = pd.DataFrame(dict(i=row2k[V.i.values], j=row2k[V.j.values]))
    else:
        acc = pd.read_parquet(f'{RP.REP}/pairs.parquet')
        ok, _, _ = RP.vote_arr(np.stack(acc[f'cc{band}'].values), 0.90)
        A = acc[ok][['i', 'j']].copy()
    A['fi'], A['fj'] = E[col].values[A.i], E[col].values[A.j]
    A = A[(A.fi >= 0) & (A.fi == A.fj)]
    A['ki'], A['kj'] = A.i.map(rk2k), A.j.map(rk2k)
    # pair filters as topup_merge (final review optional): no secondary events, pairs >= 30 s apart
    nosec = ~E.secondary.fillna(False).values.astype(bool) & ~E.secondary_own.fillna(False).values.astype(bool)
    tt = pd.to_datetime(E.time).values.astype('datetime64[ns]').astype(np.int64) / 1e9
    A = A[nosec[A.i.values] & nosec[A.j.values] & (np.abs(tt[A.i.values] - tt[A.j.values]) >= 30)]
    return A


def stage_famreloc(a):
    """per-family relative relocation with error estimates (coordinator 2026-12-05): each mf_90 band-B primary family plus
    its <= 20 nearest non-member events (MF locations), hypoDD in SVD mode (ISOLV 1: per-event formal errors), start =
    the HIGH-tier relocation (run 2) where available, dt.cc = the current dtcc.parquet (100 sps where topped up), dt.ct =
    pseudo picks. Families above 195 members exceed the SVD size (MAXEVE0 215) and are listed as 'too large'.
    Overlap classes per accepted pair (separation s, combined 2-sigma error e = 2 sqrt(sx_i^2+sy_i^2+sz_i^2 + same for j),
    Brune radii r1 + r2 at 3 MPa (also 1 / 10 MPa)):
      demonstrated  s + e <= r1 + r2          (overlap even at the upper error bound)
      consistent    s - e <= r1 + r2 < s + e  (the errors cannot tell)
      separated     s - e >  r1 + r2          (separated beyond error)
    family class = the class of the majority of its relocated accepted pairs."""
    import sci_fd_mf_repeaters as RP
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    X = pd.read_csv(f'{REL}/reloc.csv').set_index('k')
    E = pd.read_csv(f'{RP.REP}/events_families.csv')
    col = 'f100_90_primary' if a.band == 'f100' else f'mf_90_{a.band}_primary'
    rk2k = dict(zip(U.rep_k, U.k))
    fam = {f: [rk2k[k] for k in g.k if k in rk2k] for f, g in E[E[col] >= 0].groupby(col)}
    P = pd.read_parquet(f'{REL}/picks.parquet')
    P['sta'] = P.code.str.split('.').str[1]
    D = pd.read_parquet(f'{REL}/dtcc.parquet')
    st = C.FT.station_coords()
    _, ll = C.fault_frame()
    lat0, lon0 = ll(U.x.values, U.y.values)
    lat = np.where(X.reindex(U.k).relocated.fillna(False).values.astype(bool), X.reindex(U.k).lat.values, lat0)
    lon = np.where(X.reindex(U.k).relocated.fillna(False).values.astype(bool), X.reindex(U.k).lon.values, lon0)
    dep = np.where(X.reindex(U.k).relocated.fillna(False).values.astype(bool), X.reindex(U.k).depth.values, U.z.values)
    from scipy.spatial import cKDTree
    tree = cKDTree(U[['x', 'y', 'z']].values)
    inp = open(INP).read().replace('    0     8    -999   -999   -999', '    0     4    -999   -999   -999')
    inp = inp.replace('    2     2     1    5', '    2     1     1    5')                          # ISOLV 1 = SVD
    if a.fresh:
        shutil.rmtree(FAMD, ignore_errors=True)
    jobs, skipped = [], []
    rng = np.random.default_rng(29)
    for f, mem in fam.items():
        d0 = f'{FAMD}/fam_{f:05d}'
        failed_single = os.path.exists(f'{d0}/hypoDD.stdout') and (not os.path.exists(f'{d0}/hypoDD.reloc')
                                                                    or os.path.getsize(f'{d0}/hypoDD.reloc') == 0)
        if len(mem) > 195 or failed_single:
            # final review item 1: random subsets of <= SUB members (190 overflowed MAXDATA0), ROUNDS rounds of a random
            # partition (every member in ROUNDS runs; pairs co-occur in several runs), no extra neighbours; also used for
            # families whose single run failed (no hypoDD.reloc)
            skipped.append(f)
            for rd in range(ROUNDS):
                perm = rng.permutation(mem)
                nch = int(np.ceil(len(perm) / SUB))
                for ci, ch in enumerate(np.array_split(perm, nch)):
                    d = f'{FAMD}/fam_{f:05d}_r{rd}_c{ci}'
                    if not a.collect_only and not os.path.exists(f'{d}/hypoDD.reloc'):
                        _write_run(d, sorted(ch), U, lat, lon, dep, st, D, P, inp)
                    jobs.append(d)
            continue
        c = U[['x', 'y', 'z']].values[mem].mean(0)
        _, nb = tree.query(c, k=len(mem) + 40)
        nb = [k for k in nb if k not in set(mem)][:20]
        ks = sorted(set(mem) | set(nb))
        d = f'{FAMD}/fam_{f:05d}'
        if a.collect_only or os.path.exists(f'{d}/hypoDD.reloc'):
            jobs.append(d)
            continue
        _write_run(d, ks, U, lat, lon, dep, st, D, P, inp)
        jobs.append(d)
    C.log(f'{len(jobs)} family runs (SVD); {len(skipped)} families > 195 members run as {ROUNDS} rounds of <= 190-member subsets: {skipped}')
    fails = []
    todo = [d for d in jobs if not _done(d)]
    for d, rc, bad, ncl in ([] if a.collect_only else C.elastic_map(_run, todo, maxp=a.procs, per_worker=4)):
        if bad:
            fails.append(d)
    C.log(f'family runs done; failed {len(fails)}')
    # collect + overlap classes
    rows = []
    for d in jobs:
        f = f'{d}/hypoDD.reloc'
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            continue
        R_ = pd.read_csv(f, sep=r'\s+', header=None, usecols=range(10))
        R_.columns = ['hid', 'lat', 'lon', 'depth', 'xm', 'ym', 'zm', 'ex', 'ey', 'ez']
        R_ = R_.apply(pd.to_numeric, errors='coerce')          # overflowed fields ('*****') -> NaN
        R_ = R_.dropna(subset=['hid']).drop_duplicates('hid')
        R_['fam'] = int(os.path.basename(d).split('_')[1])
        R_['run'] = os.path.basename(d)
        rows.append(R_)
    Rf = pd.concat(rows, ignore_index=True)
    Rf['k'] = Rf.hid - 1
    Rf.to_csv(f'{REL}/family_reloc_svd_{a.band}.csv', index=False)
    A = _family_pairs(a.band, E, rk2k, col)
    # per pair: every run holding both events -> separation and combined 1-sigma error; combined over runs by the median
    Rk = {run: g.set_index('k') for run, g in Rf.groupby('run')}
    runs_of = {}
    for run, g in Rk.items():
        for k in g.index:
            runs_of.setdefault(k, set()).add(run)
    out = []
    for r in A.itertuples():
        common = runs_of.get(r.ki, set()) & runs_of.get(r.kj, set())
        seps, sig = [], []
        for run in common:
            p, q = Rk[run].loc[r.ki], Rk[run].loc[r.kj]
            if not np.isfinite([p.ex, p.ey, p.ez, q.ex, q.ey, q.ez]).all():
                continue
            seps.append(np.sqrt((p.xm - q.xm) ** 2 + (p.ym - q.ym) ** 2 + (p.zm - q.zm) ** 2))
            sig.append(np.sqrt(p.ex ** 2 + p.ey ** 2 + p.ez ** 2 + q.ex ** 2 + q.ey ** 2 + q.ez ** 2))
        if not seps:
            continue
        out.append(dict(fam=r.fi, i=r.i, j=r.j, n_runs=len(seps), sep_m=float(np.median(seps)), sig1_m=float(np.median(sig)),
                        sep_spread_m=float(np.ptp(seps)) if len(seps) > 1 else 0.0,
                        mi=float(E.mag_mf.values[r.i]), mj=float(E.mag_mf.values[r.j])))
    O = pd.DataFrame(out)
    # classes: error scale (1x / 2x the 2-sigma SVD error), stress drop (1 / 3 / 10 MPa), magnitude used as Mw
    #   'M'      : MF magnitude taken as Mw
    #   'MM2018' : Mw = 2/3 ML + 1.14 (Malagnini & Munafo 2018, BSSA 108, central-northern Apennines, ML below ~4.3;
    #              the 2/3 slope for small events as in Munafo et al. 2016, BSSA 106, and Deichmann 2017, BSSA 107)
    #   'R2016'  : Mw = 0.754 ML + 0.88 (Ross, Ben-Zion, White & Vernon 2016, Geophys. J. Int. 207(2), 1158-1164, Fig. 4 caption;
    #              > 8000 events of 2013 around the San Jacinto fault zone, southern California, 0 < ML < 4; coefficients
    #              read from the paper's text, not from memory)
    conv = {'M': lambda m: m, 'MM2018': lambda m: np.where(m < 4.3, 2.0 / 3.0 * m + 1.14, m),
            'R2016': lambda m: np.where(m < 4.0, 0.754 * m + 0.88, m)}
    for cn, fconv in conv.items():
        for ds in (1, 3, 10):
            rr = RP.rupture_radius_m(fconv(O.mi.values), ds * 1e6) + RP.rupture_radius_m(fconv(O.mj.values), ds * 1e6)
            O[f'rsum_{cn}_{ds}MPa'] = rr
            for sc in (1, 2):
                e = sc * 2 * O.sig1_m.values
                O[f'class_{cn}_{ds}MPa_{sc}x'] = np.where(O.sep_m + e <= rr, 'demonstrated',
                                                          np.where(O.sep_m - e <= rr, 'consistent', 'separated'))
    O.to_csv(f'{REL}/family_pair_overlap_svd_{a.band}.csv', index=False)
    # families: majority class of their relocated accepted pairs; unclassified = no relocated accepted pair
    allf = sorted(fam)
    rows = []
    for f in allf:
        g = O[O.fam == f]
        row = dict(fam=f, n=len(fam[f]), pairs_relocated=len(g), median_sep_m=float(g.sep_m.median()) if len(g) else np.nan,
                   median_err2s_m=float(2 * g.sig1_m.median()) if len(g) else np.nan,
                   large_family_subsets=bool(len(fam[f]) > 195))
        for c_ in [c for c in O.columns if c.startswith('class_')]:
            row[c_] = g[c_].value_counts().idxmax() if len(g) else 'unclassified'
        rows.append(row)
    F = pd.DataFrame(rows)
    F.to_csv(f'{REL}/family_overlap_svd_{a.band}.csv', index=False)
    cnt = []
    for c_ in [c for c in F.columns if c.startswith('class_')]:
        _, cn, dsx, sc = c_.split('_')
        vc = F[c_].value_counts()
        cnt.append(dict(magnitude_as_Mw=cn, stress_drop=dsx, error_scale=sc, **{k: int(vc.get(k, 0)) for k in
                                                                                ('demonstrated', 'consistent', 'separated', 'unclassified')}))
    CN = pd.DataFrame(cnt)
    CN.to_csv(f'{REL}/family_overlap_class_counts_{a.band}.csv', index=False)
    print(CN.to_string())
    C.log(f'pairs {len(O)} (median separation {O.sep_m.median():.0f} m, median 2-sigma error {2 * O.sig1_m.median():.0f} m); '
          f'families {len(F)}, unclassified {int((F.pairs_relocated == 0).sum())}')


def stage_stats(a):
    """run statistics (final run vs run 2): per chunk the final-iteration RMSCC / RMSCT of each cluster (event-weighted
    mean over clusters and the largest cluster), events relocated, shift vs reloc_run2.csv, and events not relocated by
    reason (not in event set of a chunk core / isolated = no links to a cluster / clustered but dropped during the
    iterations) -> REL/run_stats.csv, REL/run_stats.json."""
    import re
    rows = []
    iso_tot = clu_tot = 0
    for d in sorted(glob.glob(f'{HB}/chunk_*')):
        txt = open(f'{d}/hypoDD.log', errors='replace').read()
        n_iso = int(re.findall(r'# isolated events =\s*(\d+)', txt)[-1])
        n_clu = int(re.findall(r'# clustered events =\s*(\d+)', txt)[-1])
        blocks = re.split(r'RELOCATION OF CLUSTER:\s*\d+', txt)[1:]
        ct, cc, w = [], [], []
        ccp, cc12, ct12, conv, cc13 = [], [], [], [], []
        for bl in blocks:
            # iteration table: IT IT(cum) EV% CT% CC% RMSCT(ms) % RMSCC(ms) % RMSST ...
            its = re.findall(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)', bl, re.M)
            if its:
                last = its[-1]
                ct.append(float(last[5]))
                cc.append(float(last[7]))
                ccp.append(float(last[4]))
                conv.append(bool(len(its) >= 2 and float(its[-2][4]) == float(last[4])))
                cc13.append(float(its[12][4]) if len(its) >= 13 else np.nan)
                # end of iteration set 3 (iteration 12): last iteration before the cc residual cutoff of sets 4-5
                i12 = its[11] if len(its) >= 12 else last
                cc12.append(float(i12[7]))
                ct12.append(float(i12[5]))
        sizes = [int(x) for x in re.findall(r'Cluster\s+\d+:\s+(\d+) events', txt)]
        w = np.array(sizes[:len(ct)], float)
        core = set(np.load(f'{d}/core_hid.npy'))
        R_ = pd.read_csv(f'{d}/hypoDD.reloc', sep=r'\s+', header=None, usecols=[0])
        nrel = int(R_[0].isin(core).sum())
        rows.append(dict(chunk=os.path.basename(d), core=len(core), clustered_all=n_clu, isolated_all=n_iso, relocated_core=nrel,
                         rmsct_largest_ms=ct[0] if ct else np.nan, rmscc_largest_ms=cc[0] if cc else np.nan,
                         cc_data_kept_pct_largest=ccp[0] if ccp else np.nan,
                         converged_largest=conv[0] if conv else False,
                         cc_kept_pct_it13_largest=cc13[0] if cc13 else np.nan,
                         clusters=len(ccp), clusters_converged=int(np.sum(conv)),
                         cc_kept_pct_median_clusters=float(np.median(ccp)) if ccp else np.nan,
                         cc_kept_pct_min_clusters=float(np.min(ccp)) if ccp else np.nan,
                         rmscc_it12_largest_ms=cc12[0] if cc12 else np.nan, rmsct_it12_largest_ms=ct12[0] if ct12 else np.nan,
                         rmsct_weighted_ms=float(np.sum(w * ct) / w.sum()) if len(w) else np.nan,
                         rmscc_weighted_ms=float(np.sum(w * cc) / w.sum()) if len(w) else np.nan))
    S = pd.DataFrame(rows)
    S.to_csv(f'{REL}/run_stats.csv', index=False)
    X = pd.read_csv(f'{REL}/reloc.csv')
    X2 = pd.read_csv(f'{REL}/reloc_{a.ref}.csv')
    m = X[['hid', 'xr', 'yr_f', 'depth', 'relocated']].merge(X2[['hid', 'xr', 'yr_f', 'depth', 'relocated']], on='hid', suffixes=('', '_2'))
    both = m.relocated & m.relocated_2
    sh = np.sqrt((m.xr - m.xr_2) ** 2 + (m.yr_f - m.yr_f_2) ** 2 + (m.depth - m.depth_2) ** 2)[both] * 1000
    U = pd.read_csv(f'{REL}/events.csv')
    P = pd.read_parquet(f'{REL}/picks.parquet')
    nopick = ~U.k.isin(set(P.k))
    notrel = ~X.relocated
    out = dict(events=len(X), relocated=int(X.relocated.sum()), relocated_ref=int(X2.relocated.sum()),
               ref=a.ref, shift_vs_ref_median_m=float(np.median(sh)), shift_vs_ref_p90_m=float(np.percentile(sh, 90)),
               not_relocated=int(notrel.sum()), not_relocated_no_picks=int((notrel & nopick.values).sum()),
               isolated_in_chunks=int(S.isolated_all.sum()),
               not_relocated_other=int(notrel.sum() - (notrel & nopick.values).sum()),
               rmscc_largest_ms=S.set_index('chunk').rmscc_largest_ms.to_dict(), rmsct_largest_ms=S.set_index('chunk').rmsct_largest_ms.to_dict(),
               cc_data_kept_pct_largest=S.set_index('chunk').cc_data_kept_pct_largest.to_dict(),
               rmscc_it12_largest_ms=S.set_index('chunk').rmscc_it12_largest_ms.to_dict(),
               clusters=int(S.clusters.sum()), clusters_converged=int(S.clusters_converged.sum()))
    json.dump(out, open(f'{REL}/run_stats.json', 'w'), indent=1)
    print(S.round(1).to_string())
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))


def chunks_of(U):
    """split along x into chunks of <= CHUNK core events, 1-km halo on each side."""
    o = np.argsort(U.x.values)
    out = []
    for c0 in range(0, len(U), CHUNK):
        core = o[c0:c0 + CHUNK]
        x0, x1 = U.x.values[core].min(), U.x.values[core].max()
        halo = np.where((U.x.values >= x0 - 1) & (U.x.values <= x1 + 1))[0]
        allk = np.union1d(core, halo)
        if len(allk) > 8000:
            allk = np.union1d(core, halo[np.argsort(np.minimum(np.abs(U.x.values[halo] - x0), np.abs(U.x.values[halo] - x1)))[:8000 - len(core)]])
        out.append((core, allk))
    return out


def stage_inputs(a):
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    P = pd.read_parquet(f'{REL}/picks.parquet')
    D = pd.read_parquet(f'{REL}/dtcc.parquet')
    I, J = neighbour_pairs(U)
    st = C.FT.station_coords()
    _, ll = C.fault_frame()
    lat, lon = ll(U.x.values, U.y.values)
    U['lat'], U['lon'] = lat, lon
    inp = open(INP).read()
    os.makedirs(HB, exist_ok=True)
    # dt.ct rows for all neighbour pairs at once (pseudo picks of both events at the same station-phase, >= 4 per pair)
    Ps = P.assign(sta=P.code.str.split('.').str[1])[['k', 'sta', 'phase', 't', 'wt']]
    PR = pd.DataFrame(dict(i=I, j=J))
    CTall = PR.merge(Ps.rename(columns={'k': 'i', 't': 't_i', 'wt': 'w_i'}), on='i').merge(
        Ps.rename(columns={'k': 'j', 't': 't_j', 'wt': 'w_j'}), on=['j', 'sta', 'phase'])
    CTall['w'] = np.minimum(CTall.w_i, CTall.w_j)
    nob = CTall.groupby(['i', 'j']).size()
    CTall = CTall.set_index(['i', 'j']).loc[nob.index[nob.values >= 4]].reset_index()
    C.log(f'dt.ct: {len(CTall):,} rows for {CTall[["i", "j"]].drop_duplicates().shape[0]:,} pairs')
    summary = []
    for ci, (core, allk) in enumerate(chunks_of(U)):
        d = f'{HB}/chunk_{ci:02d}'
        os.makedirs(d, exist_ok=True)
        _unlink_inputs(d)                       # inputs may be hard links to an earlier run's files: unlink, do not truncate
        ks = set(allk)
        with open(f'{d}/event.sel', 'w') as f:
            for k in allk:
                r = U.iloc[k]
                t = r.time
                f.write(f'{t:%Y%m%d}  {t:%H%M%S}{int(t.microsecond / 1e4):02d}  {r.lat:9.4f} {r.lon:10.4f} {r.z:9.3f} '
                        f'{(r.mag_mf if np.isfinite(r.mag_mf) else 0):6.2f} 0.00 0.00 0.00 {int(r.hid):10d}\n')
        with open(f'{d}/station.sel', 'w') as f:
            for code, s in st.iterrows():
                if code in STA:
                    f.write(f'{code.split(".")[1]:<7s} {s.lat:10.5f} {s.lon:11.5f} {s.elev:7.1f}\n')
        m = np.isin(I, allk) & np.isin(J, allk)
        CT = CTall[np.isin(CTall.i, allk) & np.isin(CTall.j, allk)]
        with open(f'{d}/dt.ct', 'w') as f:
            for (i, j), g in CT.groupby(['i', 'j'], sort=False):
                f.write(f'# {U.hid.values[i]:9d} {U.hid.values[j]:9d}\n')
                f.write(''.join(f'{s_:<6s} {a_:8.3f} {b_:8.3f} {w_:5.2f} {p_}\n'
                                for s_, a_, b_, w_, p_ in zip(g.sta, g.t_i, g.t_j, g.w, g.phase)))
        Dc = D[np.isin(D.i, allk) & np.isin(D.j, allk)]
        with open(f'{d}/dt.cc', 'w') as f:
            for (i, j), g in Dc.groupby(['i', 'j'], sort=False):
                f.write(f'# {U.hid.values[i]:9d} {U.hid.values[j]:9d} 0.0\n')
                f.write(''.join(f'{s_:<6s} {d_:9.5f} {c_:6.4f} {p_}\n' for s_, d_, c_, p_ in zip(g.sta, g.dt, g.w, g.phase)))
        # code review H4: cluster on cc links (OBSCC 4) and ct links with >= 4 picks (OBSCT 4)
        txt = inp.replace('    0     8    -999   -999   -999', '    4     4    -999   -999   -999')
        assert txt != inp, 'OBSCC/OBSCT line not found in the hypoDD.inp template'
        t2 = txt.replace('   4  1  0.5  6  2  0.01  0.005  4  6  300', '   4  1  0.5  3  2  0.01  0.005  4  6  300').replace(
            '   4  1  0.5  4  1.5  0.01  0.005  4  6  300', '   4  1  0.5  3  1.5  0.01  0.005  4  6  300')
        assert t2 != txt, 'cc-led iteration lines not found'
        txt = t2
        # final catalogues review item 1: absolute cc cutoff in sets 4-5 once stage abscut has measured it (run 4)
        if os.path.exists(f'{REL}/abs_cutoff_chunks.csv'):
            cut = pd.read_csv(f'{REL}/abs_cutoff_chunks.csv').set_index('chunk').abs_cutoff_s.get(f'chunk_{ci:02d}')
            if cut is not None:
                txt = _abs_inp(txt, {'   4  1  0.5  3  2  ': 3, '   4  1  0.5  3  1.5  ': 3}, float(cut))
        open(f'{d}/hypoDD.inp', 'w').write(txt)
        nrows = sum(1 for _ in open(f'{d}/dt.cc')) + sum(1 for _ in open(f'{d}/dt.ct'))
        assert nrows < 4_500_000, f'chunk {ci}: {nrows:,} dt rows > 4.5 M (MAXDATA 5 M); reduce CHUNK or neighbours'
        np.save(f'{d}/core_hid.npy', U.hid.values[core])
        _lock_inputs(d)
        summary.append(dict(chunk=ci, core=len(core), total=len(allk), x0=float(U.x.values[core].min()), x1=float(U.x.values[core].max()),
                            cc_pairs=int(Dc[['i', 'j']].drop_duplicates().shape[0]), dt_rows=int(nrows)))
        C.log(f'chunk {ci}: {len(core)} core / {len(allk)} events, {summary[-1]["cc_pairs"]:,} cc pairs')
    pd.DataFrame(summary).to_csv(f'{REL}/run_summary.csv', index=False)


def _done(d):
    f = f'{d}/hypoDD.stdout'
    if not os.path.exists(f) or not os.path.exists(f'{d}/hypoDD.reloc'):
        return False
    return 'Program hypoDD finished' in open(f, errors='replace').read()


def _take_lock(d):
    """run lock (empirical-error review): O_EXCL lock file with the owner PID; a stale lock (owner gone) is taken over."""
    lf = f'{d}/.run.lock'
    for _ in range(2):
        try:
            fd = os.open(lf, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(open(lf).read().strip() or 0)
                os.kill(pid, 0)                  # owner alive -> the run belongs to another runner
                return False
            except (ValueError, ProcessLookupError, FileNotFoundError):
                try:
                    os.remove(lf)                # stale
                except FileNotFoundError:
                    pass
            except PermissionError:
                return False
    return False


def _run(d):
    if not _done(d):
        if not _take_lock(d):
            return d, 0, False, None             # in progress in another runner: skipped, not a failure
        try:
            if not _done(d):
                with open(f'{d}/hypoDD.stdout', 'w') as fo:
                    subprocess.run([BIN, 'hypoDD.inp'], cwd=d, stdout=fo, stderr=subprocess.STDOUT)
        finally:
            os.remove(f'{d}/.run.lock')
    txt = open(f'{d}/hypoDD.stdout', errors='replace').read()
    import re
    # code review H3: gfortran 'stop' exits 0 -> fatal if a '>>> Increase' / error message or no finished line / no reloc
    fatal = bool(re.search(r'>>>\s*(Increase|Error|ERROR|error)', txt)) or ('Program hypoDD finished' not in txt) \
        or not os.path.exists(f'{d}/hypoDD.reloc')
    ncl = re.findall(r'clusters:\s*(\d+)', txt)
    return d, 0, fatal, (int(ncl[-1]) if ncl else None)


def stage_run(a):
    ds = sorted(glob.glob(f'{HB}/chunk_*'))
    failed = []
    for d, rc, bad, ncl in C.elastic_map(_run, ds, maxp=a.procs, per_worker=1):
        C.log(d, 'exit', rc, 'FAILED (>>> or no hypoDD.reloc)' if bad else 'ok', 'clusters', ncl)
        if bad:
            failed.append(d)
    if failed:
        raise SystemExit(f'hypoDD failed in {failed}: see hypoDD.stdout')


def stage_collect(a):
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    xy, _ = C.fault_frame()
    rows = []
    for d in sorted(glob.glob(f'{HB}/chunk_*')):
        core = set(np.load(f'{d}/core_hid.npy'))
        f = f'{d}/hypoDD.reloc'
        if not os.path.exists(f):
            continue
        R_ = pd.read_csv(f, sep=r'\s+', header=None, usecols=range(16))
        R_.columns = ['hid', 'lat', 'lon', 'depth', 'xh', 'yh', 'zh', 'ex', 'ey', 'ez', 'yr', 'mo', 'dy', 'hr', 'mi', 'sc']
        R_ = R_[R_.hid.isin(core)]
        R_['chunk'] = os.path.basename(d)
        rows.append(R_)
    X = pd.concat(rows, ignore_index=True)
    frac = X.groupby('chunk').size()
    C.log('relocated per chunk:', frac.to_dict())
    X['xr'], X['yr_f'] = xy(X.lat.values, X.lon.values)
    X = U[['hid', 'k', 'rep_k', 'time', 'tid', 'x', 'y', 'z', 'mag_mf', 'tier']].merge(X, on='hid', how='left')
    X['relocated'] = X.lat.notna()
    X.to_csv(f'{REL}/reloc.csv', index=False)
    C.log(f'relocated {int(X.relocated.sum())} of {len(X)}; median shift from the MF location '
          f'{np.nanmedian(np.hypot(X.xr - X.x, X.yr_f - X.y)):.2f} km horizontal, {np.nanmedian(np.abs(X.depth - X.z)):.2f} km depth')



# ---------------------------------------------------------------------------------------------------------------------
# Absolute cc cutoff in iteration sets 4-5 (final catalogues review item 1, coordinator 2026-12-05).
# hypoDD (weighting.f) recomputes a WRCC >= 1 cutoff every iteration as WRCC x MAD/0.67449 of the current cc residuals; the
# kept data fit better each iteration, the MAD shrinks and more data are cut (not converged in 29 of 33 large clusters).
# Replacement: a fixed absolute cutoff (WRCC < 1 = seconds in hypoDD) = 3 x the robust spread (MAD/0.67449, as hypoDD
# computes it) of the cc residuals at the iteration-13 solution (the first cc-led iteration). hypoDD logs WRCC x that spread
# as the 'cc res/dist cutoff' at the start of iteration 14 -> spread = logged / WRCC(set 4). Per chunk (largest cluster) and
# per family run (cluster 1); runs whose log has no iteration 14 get the median of the others.
CUT_K = 3.0


def _it14_cutoff(logf):
    """'cc res/dist cutoff' logged at the start of iteration 14 of cluster 1 (seconds), or NaN."""
    import re
    if not os.path.exists(logf):
        return np.nan
    txt = open(logf, errors='replace').read()
    bl = re.split(r'RELOCATION OF CLUSTER:\s*\d+', txt)
    if len(bl) < 2:
        return np.nan
    m = re.search(r'===ITERATION\s+14 .*?cc res/dist cutoff:\s*([\d.]+)s', bl[1], re.S)
    return float(m.group(1)) if m else np.nan


def _abs_inp(inp, lines_wrcc, cut):
    """replace WRCC in the cc-led set lines (dict old_line_prefix -> wrcc) by the absolute cutoff cut (s)."""
    out = inp
    for old, w in lines_wrcc.items():
        assert old in out, f'line not found: {old}'
        out = out.replace(old, old.replace(f'0.5  {w}  ', f'0.5  {cut:.4f}  ', 1))
    return out


def _link_inputs(src, dst, files):
    os.makedirs(dst, exist_ok=True)
    for fn in files:
        if os.path.exists(f'{src}/{fn}'):
            if os.path.exists(f'{dst}/{fn}'):
                os.remove(f'{dst}/{fn}')
            os.link(f'{src}/{fn}', f'{dst}/{fn}')          # same file system; inputs are read-only for hypoDD


def stage_abscut(a):
    """set up run 4 (chunks) with the absolute cc cutoff: run-3 chunk directories -> BASE/hypodd_run3 (kept), new
    BASE/hypodd/chunk_NN with the same inputs (hard links) and hypoDD.inp sets 4-5 WRCC 3 -> CUT_K x spread;
    REL/reloc.csv -> REL/reloc_run3.csv; cutoffs -> REL/abs_cutoff_chunks.csv. Then: run, collect, stats --ref run3."""
    R3 = f'{C.BASE}/hypodd_run3'
    if not os.path.exists(R3):
        os.rename(HB, R3)
        shutil.copy(f'{REL}/reloc.csv', f'{REL}/reloc_run3.csv')
    rows = []
    for d3 in sorted(glob.glob(f'{R3}/chunk_*')):
        logged = _it14_cutoff(f'{d3}/hypoDD.log')
        cut = logged / 3.0 * CUT_K                                    # run 3 used WRCC 3 in set 4
        d = f'{HB}/{os.path.basename(d3)}'
        _link_inputs(d3, d, ('dt.cc', 'dt.ct', 'event.sel', 'station.sel', 'core_hid.npy'))
        inp = _abs_inp(open(f'{d3}/hypoDD.inp').read(), {'   4  1  0.5  3  2  ': 3, '   4  1  0.5  3  1.5  ': 3}, cut)
        if os.path.exists(f'{d}/hypoDD.inp'):
            os.remove(f'{d}/hypoDD.inp')
        open(f'{d}/hypoDD.inp', 'w').write(inp)
        _lock_inputs(d)
        rows.append(dict(chunk=os.path.basename(d), logged_it14_cutoff_s=logged, robust_spread_it13_s=logged / 3.0, abs_cutoff_s=cut))
        C.log(f'{os.path.basename(d)}: iteration-13 robust spread {1000 * logged / 3:.1f} ms -> absolute cc cutoff {1000 * cut:.1f} ms')
    pd.DataFrame(rows).to_csv(f'{REL}/abs_cutoff_chunks.csv', index=False)


def _famrun(d):
    return _run(d)


def stage_famabscut(a):
    """rerun every family SVD run with the absolute cutoff: BASE/hypodd_fam -> BASE/hypodd_fam_wrcc (kept); new
    BASE/hypodd_fam/<run> with the same inputs (hard links), sets 4-5 WRCC 6 / 4 -> CUT_K x spread (spread = iteration-14
    logged cutoff / 6); runs that failed before (no hypoDD.reloc) keep only their hypoDD.stdout so famreloc --collect-only
    still routes those families to their subset runs. Cutoffs -> REL/abs_cutoff_families.csv. Old outputs
    family_*_svd_f100.csv -> *_wrcc.csv. Then: famreloc --band f100 --collect-only."""
    OLD = f'{C.BASE}/hypodd_fam_wrcc'
    if not os.path.exists(OLD):
        os.rename(FAMD, OLD)
        for fn in ('family_reloc_svd_f100', 'family_pair_overlap_svd_f100', 'family_overlap_svd_f100', 'family_overlap_class_counts_f100'):
            if os.path.exists(f'{REL}/{fn}.csv'):
                shutil.copy(f'{REL}/{fn}.csv', f'{REL}/{fn}_wrcc.csv')
    rows, todo = [], []
    for d0 in sorted(glob.glob(f'{OLD}/fam_*')):
        name = os.path.basename(d0)
        ok = os.path.exists(f'{d0}/hypoDD.reloc') and os.path.getsize(f'{d0}/hypoDD.reloc') > 0
        rows.append(dict(run=name, ok_before=ok, logged_it14_cutoff_s=_it14_cutoff(f'{d0}/hypoDD.log') if ok else np.nan))
    Cf = pd.DataFrame(rows)
    med = float(Cf.logged_it14_cutoff_s.median())
    Cf['fallback'] = Cf.ok_before & Cf.logged_it14_cutoff_s.isna()
    Cf['robust_spread_it13_s'] = Cf.logged_it14_cutoff_s.fillna(med) / 6.0        # WRCC 6 in set 4
    Cf['abs_cutoff_s'] = CUT_K * Cf.robust_spread_it13_s
    for r in Cf.itertuples():
        d0, d = f'{OLD}/{r.run}', f'{FAMD}/{r.run}'
        if not r.ok_before:
            os.makedirs(d, exist_ok=True)
            shutil.copy(f'{d0}/hypoDD.stdout', d)                    # failure marker only (not rerun)
            continue
        if _done(d):
            todo.append(d)
            continue
        for fn in ('hypoDD.stdout', 'hypoDD.reloc'):
            if os.path.exists(f'{d}/{fn}'):
                os.remove(f'{d}/{fn}')
        _link_inputs(d0, d, ('dt.cc', 'dt.ct', 'event.sel', 'station.sel'))
        inp = _abs_inp(open(f'{d0}/hypoDD.inp').read(), {'   4  1  0.5  6  2  ': 6, '   4  1  0.5  4  1.5  ': 4}, r.abs_cutoff_s)
        if os.path.exists(f'{d}/hypoDD.inp'):
            os.remove(f'{d}/hypoDD.inp')
        open(f'{d}/hypoDD.inp', 'w').write(inp)
        _lock_inputs(d)
        todo.append(d)
    Cf.to_csv(f'{REL}/abs_cutoff_families.csv', index=False)
    C.log(f'{len(todo)} family runs to rerun ({int((~Cf.ok_before).sum())} failed before, not rerun; {int(Cf.fallback.sum())} use the '
          f'median spread); absolute cutoff median {1000 * Cf.abs_cutoff_s[Cf.ok_before].median():.1f} ms '
          f'(p10 {1000 * Cf.abs_cutoff_s[Cf.ok_before].quantile(.1):.1f}, p90 {1000 * Cf.abs_cutoff_s[Cf.ok_before].quantile(.9):.1f})')
    # longest first (big runs dominate the wall time)
    todo.sort(key=lambda d: -os.path.getsize(f'{d}/dt.cc'))
    fails = []
    todo = [d for d in todo if not _done(d)]
    for d, rc, bad, ncl in C.elastic_threads(_famrun, todo, maxp=a.procs):
        if bad:
            fails.append(os.path.basename(d))
    C.log(f'family reruns done; failed {len(fails)}: {fails[:30]}')
    json.dump(dict(failed=fails), open(f'{REL}/abs_cutoff_families_failed.json', 'w'))


def _eval_run(d):
    """one hypoDD pass (1 iteration, no trimming) from the final relocations of chunk d -> 'Residual summary of initial data'
    = residuals of ALL cc data among the relocated events at the final model."""
    import re
    e = f'{d}/eval'
    shutil.rmtree(e, ignore_errors=True)       # never open a hard-linked input for writing (it would truncate the shared file)
    _link_inputs(d, e, ('dt.ct', 'station.sel'))
    R_ = pd.read_csv(f'{d}/hypoDD.reloc', sep=r'\s+', header=None, usecols=range(17))
    # origin-time shifts of the run (src_t, restarted at 0 in a new run) -> OTC of every dt.cc pair: dt_used = dt - (s_i - s_j)
    ev0 = pd.read_csv(f'{d}/event.sel', sep=r'\s+', header=None, dtype={0: str, 1: str})
    t0 = pd.to_datetime(ev0[0] + ev0[1].str.zfill(8), format='%Y%m%d%H%M%S%f')
    t0 = pd.Series(t0.values, index=ev0[9].values)
    tr = pd.to_datetime(dict(year=R_[10], month=R_[11], day=R_[12], hour=R_[13], minute=R_[14])) + pd.to_timedelta(R_[15], unit='s')
    shift = dict(zip(R_[0].values, (tr.values - t0.reindex(R_[0].values).values) / np.timedelta64(1, 's')))
    with open(f'{d}/dt.cc') as fi, open(f'{e}/dt.cc', 'w') as fo:
        for line in fi:
            if line.startswith('#'):
                _, i, j, _o = line.split()
                otc = shift.get(int(i), 0.0) - shift.get(int(j), 0.0)
                fo.write(f'# {i} {j} {otc:.5f}\n')
            else:
                fo.write(line)
    with open(f'{e}/event.sel', 'w') as fo:
        for r in R_.itertuples(index=False):
            t = (pd.Timestamp(int(r[10]), int(r[11]), int(r[12]), int(r[13]), int(r[14])) + pd.Timedelta(seconds=float(r[15]))).round('10ms')
            fo.write(f'{t:%Y%m%d}  {t:%H%M%S}{int(t.microsecond / 1e4):02d}  {r[1]:9.5f} {r[2]:10.5f} {r[3]:9.4f} '
                     f'{r[16]:6.2f} 0.00 0.00 0.00 {int(r[0]):10d}\n')
    inp = open(f'{d}/hypoDD.inp').read()
    lines = inp.split('\n')
    i0 = next(i for i, l in enumerate(lines) if l.split()[:4] == ['2', '2', '1', '5'])
    lines[i0] = '    2     2     1    1'
    sets = [i for i in range(i0 + 1, len(lines)) if lines[i].strip() and not lines[i].startswith('*')][:5]
    assert all(len(lines[i].split()) == 10 for i in sets), 'iteration set lines not found'
    for i in sorted(sets, reverse=True):
        del lines[i]
    lines.insert(i0 + 1, '   1  1  0.5  -9  -9  1  0.5  -9  -9  100000')
    cid = [i for i, l in enumerate(lines) if l.strip() and not l.startswith('*')][-1]
    assert lines[cid].strip() == '0', 'CID line not found'
    lines[cid] = '    1'                         # cluster 1 only (the largest) -> hypoDD.res holds its residuals
    open(f'{e}/hypoDD.inp', 'w').write('\n'.join(lines))
    _lock_inputs(e)
    with open(f'{e}/hypoDD.stdout', 'w') as fo:
        subprocess.run([BIN, 'hypoDD.inp'], cwd=e, stdout=fo, stderr=subprocess.STDOUT)
    txt = open(f'{e}/hypoDD.log', errors='replace').read()
    out = []
    for bl in re.split(r'RELOCATION OF CLUSTER:\s*\d+', txt)[1:]:
        ccp = re.search(r'# cross corr P dtimes =\s*(\d+)', bl)
        ccs = re.search(r'# cross corr S dtimes =\s*(\d+)', bl)
        rms = re.search(r'absolute cc rms \[s\] =\s*([\d.]+)', bl)
        nev = re.search(r'# events after dtime match =\s*(\d+)', bl)
        if ccp and rms:
            out.append(dict(n_cc=int(ccp.group(1)) + int(ccs.group(1)), rms_all_cc_ms=1000 * float(rms.group(1)),
                            n_events=int(nev.group(1)) if nev else -1))
    if out and os.path.exists(f'{e}/hypoDD.res'):
        R = pd.read_csv(f'{e}/hypoDD.res', sep=r'\s+', header=None, skiprows=1, usecols=range(9), low_memory=False)
        R.columns = ['sta', 'dt', 'c1', 'c2', 'idx', 'qual', 'res', 'wt', 'offs']
        R = R.apply(pd.to_numeric, errors='coerce')
        cc = R[R.idx <= 2].res.abs().values                       # ms
        cut = 1000 * float(pd.read_csv(f'{REL}/abs_cutoff_chunks.csv').set_index('chunk').abs_cutoff_s[os.path.basename(d)]) \
            if os.path.exists(f'{REL}/abs_cutoff_chunks.csv') else np.nan
        out[0].update(res_n=len(cc), res_median_abs_ms=float(np.median(cc)), res_rms_ms=float(np.sqrt(np.mean(cc ** 2))),
                      res_mad_spread_ms=float(np.median(cc) / 0.67449), frac_within_cutoff=float(np.mean(cc <= cut)),
                      rms_within_cutoff_ms=float(np.sqrt(np.mean(cc[cc <= cut] ** 2))), frac_gt_100ms=float(np.mean(cc > 100)),
                      rms_within_100ms=float(np.sqrt(np.mean(cc[cc <= 100] ** 2))))
    return d, out


def stage_rmsall(a):
    """residuals of ALL cc data (no trimming) of the largest cluster of each chunk at the final model: one hypoDD pass with
    CID 1 from the final relocations; RMS, median |res|, robust spread, share within the absolute cutoff and > 100 ms
    -> REL/rms_allcc.csv."""
    rows = []
    for d, out in C.elastic_map(_eval_run, sorted(glob.glob(f'{HB}/chunk_*')), maxp=a.procs, per_worker=1):
        if not out:
            C.log(d, 'no evaluation output')
            continue
        big = out[0]                                              # cluster 1 = the largest
        rows.append(dict(chunk=os.path.basename(d), n_events_cluster1=big['n_events'], n_cc_cluster1=big['n_cc'],
                         rms_allcc_cluster1_ms=big['rms_all_cc_ms'],
                         **{k: v for k, v in big.items() if k.startswith(('res_', 'frac_', 'rms_within'))}))
    S = pd.DataFrame(rows).sort_values('chunk')
    S.to_csv(f'{REL}/rms_allcc.csv', index=False)
    print(S.round(1).to_string())


EMPD = f'{C.BASE}/hypodd_famemp'
EMP_SCALES = (0.8, 1.0, 1.25)


def _read_fam_reloc(d):
    f = f'{d}/hypoDD.reloc'
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        return None
    R_ = pd.read_csv(f, sep=r'\s+', header=None, usecols=range(10))
    R_.columns = ['hid', 'lat', 'lon', 'depth', 'xm', 'ym', 'zm', 'ex', 'ey', 'ez']
    R_ = R_.apply(pd.to_numeric, errors='coerce').dropna(subset=['hid']).drop_duplicates('hid')
    R_['k'] = R_.hid.astype(int) - 1
    return R_.set_index('k')


def stage_famemp(a):
    """empirical-error family pass (final catalogues re-check, coordinator 2026-12-05):
    family cutoff c0 = max(3 x the family's iteration-13 robust spread (REL/abs_cutoff_families.csv), the absolute cutoff
    of the chunk that holds most of the run's relocated events (REL/abs_cutoff_chunks.csv)); every family run (same inputs
    as hypodd_fam_wrcc, hard links) at c0 x 0.8, x 1, x 1.25 -> BASE/hypodd_famemp/s080|s100|s125/<run>.
    Per accepted pair: separation s and SVD sigma from the x 1 runs (median over the runs holding both events);
    spread = range of s over the three cutoffs; e = max(2 x the largest SVD sigma of the three cutoffs, spread)
    (empirical-error review 2026-12-06: conservative; e_x1sigma = max(2 sigma at x 1, spread) kept, not conservative);
    classes at 2 e:
      demonstrated s + 2e <= r1 + r2; separated s - 2e > r1 + r2; consistent otherwise (conversions M / MM2018 / R2016,
      1 / 3 / 10 MPa). Family class = majority of its pairs.
    -> REL/family_pair_overlap_emp_f100.csv, REL/family_overlap_emp_f100.csv, REL/family_overlap_class_counts_emp_f100.csv,
       REL/famemp_cutoffs.csv. --collect-only skips the runs."""
    import sci_fd_mf_repeaters as RP
    OLD = f'{C.BASE}/hypodd_fam_wrcc'
    Cf = pd.read_csv(f'{REL}/abs_cutoff_families.csv').set_index('run')
    cc = pd.read_csv(f'{REL}/abs_cutoff_chunks.csv').set_index('chunk').abs_cutoff_s
    X = pd.read_csv(f'{REL}/reloc.csv', usecols=['k', 'chunk', 'relocated', 'x'])
    k2chunk = dict(zip(X.k[X.relocated], X.chunk[X.relocated]))
    RS = pd.read_csv(f'{REL}/run_summary.csv')
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'x', 'rep_k'])
    rows, jobs = [], []
    for run, r in Cf.iterrows():
        if not r.ok_before:
            continue
        ids = pd.read_csv(f'{OLD}/{run}/event.sel', sep=r'\s+', header=None, usecols=[9])[9].values - 1
        chs = pd.Series([k2chunk[k] for k in ids if k in k2chunk])
        if len(chs):
            ch = chs.mode().iloc[0]
        else:                                    # no relocated event: chunk whose core x range holds the median x
            xm = float(np.median(U.x.values[ids]))
            ch = f'chunk_{int(RS.iloc[(np.clip(xm, RS.x0, RS.x1) - xm).abs().values.argmin()].chunk):02d}'
        c0 = max(CUT_K * r.robust_spread_it13_s, float(cc[ch]))
        rows.append(dict(run=run, chunk=ch, fam_cutoff_s=CUT_K * r.robust_spread_it13_s, chunk_cutoff_s=float(cc[ch]), c0_s=c0))
        if a.collect_only:
            continue
        for sc in EMP_SCALES:
            d = f'{EMPD}/s{int(round(100 * sc)):03d}/{run}'
            if _done(d):
                continue
            os.makedirs(d, exist_ok=True)
            for fn in ('hypoDD.stdout', 'hypoDD.reloc'):
                if os.path.exists(f'{d}/{fn}'):
                    os.remove(f'{d}/{fn}')
            _link_inputs(f'{OLD}/{run}', d, ('dt.cc', 'dt.ct', 'event.sel', 'station.sel'))
            if os.path.exists(f'{d}/hypoDD.inp'):
                os.remove(f'{d}/hypoDD.inp')
            inp = _abs_inp(open(f'{OLD}/{run}/hypoDD.inp').read(), {'   4  1  0.5  6  2  ': 6, '   4  1  0.5  4  1.5  ': 4}, c0 * sc)
            open(f'{d}/hypoDD.inp', 'w').write(inp)
            _lock_inputs(d)
            jobs.append(d)
    CT = pd.DataFrame(rows)
    CT.to_csv(f'{REL}/famemp_cutoffs.csv', index=False)
    C.log(f'{len(CT)} family runs x {len(EMP_SCALES)} cutoffs; c0 median {1000 * CT.c0_s.median():.1f} ms (10-90 % '
          f'{1000 * CT.c0_s.quantile(.1):.1f}-{1000 * CT.c0_s.quantile(.9):.1f}); chunk cutoff binding in '
          f'{100 * (CT.chunk_cutoff_s >= CT.fam_cutoff_s).mean():.0f} %; {len(jobs)} runs to do')
    if a.helper:
        assert a.collect_only, 'run the helper with --collect-only (the setup would reset runs in progress)'
        # second runner (coordinator 2026-12-06: cap 40 while the main pass runs with 30): smallest runs first, only runs
        # not started by anyone (no hypoDD.stdout); stops while >= 80 unstarted runs remain so that it never meets the
        # main runner, which works from the largest end
        allj = [f'{EMPD}/s{int(round(100 * sc)):03d}/{run}' for run in CT.run for sc in EMP_SCALES]
        allj.sort(key=lambda d: os.path.getsize(f'{d}/dt.cc') * os.path.getsize(f'{d}/event.sel'))

        taken = set()

        def nxt():
            un = [d for d in allj if d not in taken and not os.path.exists(f'{d}/hypoDD.stdout')]
            if len(un) <= 80:
                return None
            taken.add(un[0])
            return un[0]

        def gen():
            while True:
                d = nxt()
                if d is None:
                    return
                yield d
        n = 0
        for d, rc, bad, ncl in C.elastic_threads(_famrun, gen(), maxp=a.procs, lazy=True):
            n += 1
        C.log(f'helper ran {n} runs')
        return
    if jobs:
        jobs.sort(key=lambda d: -os.path.getsize(f'{d}/dt.cc') * os.path.getsize(f'{d}/event.sel'))
        fails = []
        for d, rc, bad, ncl in C.elastic_threads(_famrun, jobs, maxp=a.procs):
            if bad:
                fails.append(d)
        C.log(f'empirical-error runs done; failed {len(fails)}: {[os.path.relpath(f, EMPD) for f in fails[:20]]}')
    # ---- collect
    E = pd.read_csv(f'{RP.REP}/events_families.csv')
    col = 'f100_90_primary'
    rk2k = dict(zip(U.rep_k, U.k))
    A = _family_pairs('f100', E, rk2k, col)
    res = {}
    for sc in EMP_SCALES:
        Rk, runs_of = {}, {}
        for run in CT.run:
            R_ = _read_fam_reloc(f'{EMPD}/s{int(round(100 * sc)):03d}/{run}')
            if R_ is None:
                continue
            Rk[run] = R_
            for k in R_.index:
                runs_of.setdefault(k, set()).add(run)
        res[sc] = (Rk, runs_of)
    out = []
    for r in A.itertuples():
        seps, sigs = {}, {}
        for sc in EMP_SCALES:
            Rk, runs_of = res[sc]
            ss, gg = [], []
            for run in runs_of.get(r.ki, set()) & runs_of.get(r.kj, set()):
                p, q = Rk[run].loc[r.ki], Rk[run].loc[r.kj]
                if not np.isfinite([p.ex, p.ey, p.ez, q.ex, q.ey, q.ez, p.xm, q.xm]).all():
                    continue
                ss.append(np.sqrt((p.xm - q.xm) ** 2 + (p.ym - q.ym) ** 2 + (p.zm - q.zm) ** 2))
                gg.append(np.sqrt(p.ex ** 2 + p.ey ** 2 + p.ez ** 2 + q.ex ** 2 + q.ey ** 2 + q.ez ** 2))
            if ss:
                seps[sc] = float(np.median(ss))
                sigs[sc] = float(np.median(gg))
        if 1.0 not in seps:
            continue
        sv = np.array(list(seps.values()))
        spread = float(np.ptp(sv)) if len(sv) >= 2 else np.nan
        smax = float(max(sigs.values()))
        # empirical-error review (2026-12-06): conservative e uses the largest SVD sigma over the three cutoffs
        out.append(dict(fam=r.fi, i=r.i, j=r.j, sep_m=seps[1.0], sig1_m=sigs[1.0], sig_080=sigs.get(0.8, np.nan),
                        sig_125=sigs.get(1.25, np.nan), sig_max_m=smax, sep_080=seps.get(0.8, np.nan),
                        sep_125=seps.get(1.25, np.nan), n_scales=len(sv), sep_spread_m=spread,
                        e_m=float(np.nanmax([2 * smax, spread])), e_x1sigma_m=float(np.nanmax([2 * sigs[1.0], spread])),
                        mi=float(E.mag_mf.values[r.i]), mj=float(E.mag_mf.values[r.j])))
    O = pd.DataFrame(out)
    conv = {'M': lambda m: m, 'MM2018': lambda m: np.where(m < 4.3, 2.0 / 3.0 * m + 1.14, m),
            'R2016': lambda m: np.where(m < 4.0, 0.754 * m + 0.88, m)}
    for cn, fconv in conv.items():
        for ds in (1, 3, 10):
            rr = RP.rupture_radius_m(fconv(O.mi.values), ds * 1e6) + RP.rupture_radius_m(fconv(O.mj.values), ds * 1e6)
            O[f'rsum_{cn}_{ds}MPa'] = rr
            for tag, ecol in (('emp2x', 'e_m'), ('emp2x_x1sigma', 'e_x1sigma_m')):
                e = 2 * O[ecol].values
                O[f'class_{cn}_{ds}MPa_{tag}'] = np.where(O.sep_m + e <= rr, 'demonstrated',
                                                          np.where(O.sep_m - e <= rr, 'consistent', 'separated'))
    O.to_csv(f'{REL}/family_pair_overlap_emp_f100.csv', index=False)
    fams = sorted(set(E[col][E[col] >= 0]))
    rows = []
    for f in fams:
        g = O[O.fam == f]
        row = dict(fam=f, pairs_relocated=len(g), median_sep_m=float(g.sep_m.median()) if len(g) else np.nan,
                   median_e_m=float(g.e_m.median()) if len(g) else np.nan)
        for c_ in [c for c in O.columns if c.startswith('class_')]:
            row[c_] = g[c_].value_counts().idxmax() if len(g) else 'unclassified'
        rows.append(row)
    F = pd.DataFrame(rows)
    F.to_csv(f'{REL}/family_overlap_emp_f100.csv', index=False)
    cnt = []
    for c_ in [c for c in F.columns if c.startswith('class_')]:
        cn, dsx = c_.split('_')[1:3]
        vc = F[c_].value_counts()
        cnt.append(dict(magnitude_as_Mw=cn, stress_drop=dsx,
                        error=('2 x max(2 sigma_SVD at x1, cutoff spread) [not conservative]' if c_.endswith('x1sigma')
                               else '2 x max(2 max(sigma_SVD over the 3 cutoffs), cutoff spread)'),
                        **{k: int(vc.get(k, 0)) for k in ('demonstrated', 'consistent', 'separated', 'unclassified')}))
    CN = pd.DataFrame(cnt)
    CN.to_csv(f'{REL}/family_overlap_class_counts_emp_f100.csv', index=False)
    print(CN.to_string())
    C.log(f'pairs {len(O)}: median s {O.sep_m.median():.0f} m, 2 sigma_SVD {2 * O.sig1_m.median():.0f} m, cutoff spread '
          f'{O.sep_spread_m.median():.0f} m (p90 {O.sep_spread_m.quantile(.9):.0f}), e {O.e_m.median():.0f} m; spread > 2 sigma in '
          f'{100 * (O.sep_spread_m > 2 * O.sig1_m).mean():.0f} % of pairs; sigma varies > 2x across cutoffs in '
          f'{100 * (O[["sig_080", "sig1_m", "sig_125"]].max(1) > 2 * O[["sig_080", "sig1_m", "sig_125"]].min(1)).mean():.0f} % of pairs; '
          'demonstrated pairs (3 MPa, conservative): ' + ' / '.join(f'{cn} {int((O[f"class_{cn}_3MPa_emp2x"] == "demonstrated").sum())}'
                                                                 for cn in conv))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['events', 'extract', 'picks', 'dtcc', 'dtcc100', 'inputs', 'run', 'collect', 'famreloc', 'stats',
                                          'abscut', 'famabscut', 'rmsall', 'famemp'])
    ap.add_argument('--band', default='B')
    ap.add_argument('--collect-only', action='store_true')
    ap.add_argument('--fresh', action='store_true', help='delete earlier family runs first')
    ap.add_argument('--procs', type=int, default=40, help='upper bound; the actual count follows the free cores')
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--helper', action='store_true', help='famemp: second runner from the small end')
    ap.add_argument('--ref', default='run2', help='stats: reference run for the shift (reloc_<ref>.csv)')
    a = ap.parse_args()
    globals()[f'stage_{a.stage}'](a)

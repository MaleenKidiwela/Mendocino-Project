#!/usr/bin/env python3
"""Ferndale slip history, stage S1: trajectory model and window velocities (2026-12-03; plans/ferndale_slowslip_final_plan.md
sections 1.4, 2, 5 and S1; check plans/ferndale_slowslip_final_check.md must-fixes 3, 4, 7; code review
plans/ferndale_slowslip_s0s1_code_review.md must-fixes 1-5 and should-fixes a-g, l, m applied 2026-12-03). NOT REVIEWED after fixes.

Purpose
- RAW NGL IGS20 tenv3 daily E/N/U (loaders of scripts/sci_gnss.py: load_tenv3, steps_for, usable_steps); near_clean is NOT used.
- Common mode (CME) from the FAR stations only (check must-fix 4): each far station gets offset + one velocity + annual/semiannual
  + NGL equipment AND earthquake steps (robust fit, 2008-06-20 .. 2024-12-04); the daily median of their residuals (>= 8
  stations) is the CME. Two versions: all far stations and west-only (lon < -122.3; the full far set is centred on the Sacramento
  Valley/Sierra). Default --cme mixed = E, N from all far stations, U from west-only (review must-fix 4: U scatter 2.9 -> 2.2).
  The CME window rates of both versions are written, and |all - west| per window and component is carried as the systematic
  'sys_cme'. Far-station window velocities (no CME removed) are written for the far-station check (alternative A3).
- One trajectory model per near station and component (E, N, U fitted separately, except shared network amplitudes):
  offset; piecewise-constant velocity per window with continuous position; annual + semiannual constant over the record
  (--seasonal-epoch: separate before/after 2022-12-20; run it before reading the half-year and 2-month windows 2021-06..2023-02,
  review should-fix l); NGL equipment steps; free per-station coseismic steps for 2010-01-10 and 2014-03-10 (where NGL lists the
  station: 10-15 mm signals, site effects such as P161's 2010 N step) and for 2021-12-20 and 2022-12-20 (stations within 150 km
  of the M6.4; NOTE review should-fix m: the first ~day of afterslip goes into these steps, so compare 'step + 0-2-month rate x
  0.167 yr' with Shelly's 2-month offsets in S4). The quake day itself is dropped for every modelled quake.
- Network terms (one amplitude each, solved jointly over all near stations and components by partitioned least squares, each
  station/component weighted by 1/residual variance of the previous iteration, review should-fix a):
  postseismic of the 2010, 2014, 2016 distant quakes = FIXED S0 spatial pattern x log(1 + dt/tau) (check must-fix 3), bound >= 0;
  coseismic STEPS = S0 pattern x amplitude (bounds 0..5) for the 2016-12-08 M6.6 (review must-fix 2; --q2016-step free restores
  free per-station steps) and for the five smaller quakes with NGL steps 2010-02-04 M5.9, 2012-02-13 M5.6, 2015-01-28 M5.7,
  2019-06-23 M5.6, 2020-03-09 M5.8 (review must-fix 1; --small-steps free = free per-station steps where NGL lists them,
  --small-steps none = no steps; sensitivities). --amp-free removes all amplitude bounds.
  tau: default --tau scan fits tau = 10, 30, 100, 300, 1000 d, picks the smallest weighted network misfit (weights from the tau-30 fit)
  and carries max - min of each window velocity over the four as the systematic 'sys_tau' (review must-fix 5).
  No log terms at swarm dates or for 2021/2022 (that motion is the slip history). No velocity break at a tested date.
- Windows (plan 1.4): 1-yr windows with edges at 20 June from 2008-06-20, extra edges at the 2021-12-20 and 2022-12-20 quakes,
  sub-windows 0-2 and 2-12 months after the M6.4 (edges 2023-02-20, 2023-12-20), then one window to 2024-12-05 (the M7.0;
  data stop 2024-12-04). --shift6 moves the June edges to 20 December (sensitivity). A check refuses edges within 30 d of
  the tested dates 2012-02-13, 2014-03-10, 2015-12-19, 2016-12-08 (2014-06-20 lies inside the 2014 Fortuna swarm: carried by
  the s1 episode term later, plan 1.4).
- Stations: co-located duplicates dropped (CME6 = CME5, P793 = P327; review should-fix d; note the check excluded CME5/6 too).
  P170 windows 2019-06-20..2021-06-20 are flagged non-tectonic (coverage 'nontectonic', v = NaN, v_raw kept; review should-fix e)
  and left out of the noise statistics.
- Uncertainties (review must-fix 3): our own quiet-window rate-change scatter (median of near stations) vs the check's table;
  sig_dv(L) uses max(check, ours) at L = 1 and 2 yr, the check's 0.5/1-yr ratio below 1 yr, L^-1.5 below 0.5 yr and L^-1 above
  2 yr; per-window sig_v = sig_dv / sqrt(2) x station factor (max(1, own 1-yr scatter / network median); network 75th percentile
  of the factors when a station has no quiet windows, should-fix f); x1.5 column. Quiet windows: 1-yr windows inside 2008-06-20..
  2013-06-20 and 2016-06-20..2021-06-20; the 'clean' sample also drops every window that contains or lies within 30 d of a tested
  date (2010-01-10, 2012-02-13, 2014-03-10, 2015-12-19, 2016-12-08; should-fix c) - use 'clean' for the random-date null.
- Roy & Jackson comparison: a separate fit with velocity periods split at their dates 2012-02-13, 2014-03-10, 2016-12-08,
  2021-12-20, 2022-12-20, network amplitudes FIXED at the main-fit values (should-fix b) -> dV = v(after) - v(before).
- inject (synthetic recovery tests, S2; should-fix g): fit_all(..., inject=f) adds f(sta, mjd) -> (n, 3) mm to the RAW series
  before everything, far stations included. f must be a module-level function when procs > 1 (checked). cme_pre= passes a
  precomputed CME (when the injection is zero at the far stations). linear_response(res, f) gives the window-velocity response to
  an injection using the stored designs and masks with the network amplitudes held fixed (fast null runs); use full runs for
  injections near 2010, 2014 and 2016, where the bounded amplitudes make the fit nonlinear (a landward 2014 transient can be
  absorbed by the 2014 amplitude).
Inputs: data/sci/gnss/raw/tenv3/*.tenv3, data/sci/gnss/raw/steps.txt, data/sci/gnss/stations.csv,
  data/sci/ferndale_slip/s0_quake_patterns.csv (from scripts/sci_ffslip_s0_geometry.py).
Outputs (data/sci/ferndale_slip/, or .../smoke/, variants in .../variant_*/): s1_windows.csv, s1_window_velocities.csv (near +
  far; v, v_raw, sig_formal, sig_dv, sig_v, sig_v_x1p5, sys_tau, sys_cme), s1_station_terms.csv, s1_network_amplitudes.json,
  s1_tau_scan.csv, s1_cme.csv.gz (all, west, used), s1_cme_window_rates.csv, s1_quiet_scatter.csv, s1_noise_table.csv,
  s1_quiet_dv.npz, s1_rj_dv.csv, s1_summary.json; quick looks figures/ffslip_s1_fit_P161[_smoke].png,
  figures/ffslip_s1_velocities[_smoke].png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s1_velocities.py [--smoke] [--shift6] [--seasonal-epoch] [--tau scan|30]
       [--cme mixed|all|west] [--small-steps pattern|free|none] [--q2016-step pattern|free] [--amp-free] [--procs 6]
       (--smoke: near P161, P159, P160, P168; all 100 far stations, needed for the west-only CME; writes to .../smoke/)
"""
import os
import sys
import json
import pickle
import argparse
import warnings
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_gnss as SG                                                    # noqa: E402  (loaders only; not modified)

OUT0 = f'{R0}/data/sci/ferndale_slip'
D0, D1 = pd.Timestamp('2008-06-20'), pd.Timestamp('2024-12-05')        # data used: D0 <= day < D1 (M7.0 2024-12-05 18:44)
EPI = (40.525, -124.423)
QK = {   # quake: (date UTC, fraction of day at origin time, kind, NGL event id)
    'q2010': ('2010-01-10', 0.019, 'distant', 'nc71338066'), 'q2014': ('2014-03-10', 0.221, 'distant', 'nc72182046'),
    'q2016': ('2016-12-08', 0.617, 'distant', 'us20007z6r'), 'q2021': ('2021-12-20', 0.840, 'local', 'nc73666231'),
    'q2022': ('2022-12-20', 0.441, 'local', 'nc73821036'),
    'q2010b': ('2010-02-04', 0.848, 'small', 'nc71348851'), 'q2012': ('2012-02-13', 0.880, 'small', 'nc71734741'),
    'q2015': ('2015-01-28', 0.881, 'small', 'nc72387946'), 'q2019': ('2019-06-23', 0.162, 'small', 'nc73201181'),
    'q2020': ('2020-03-09', 0.125, 'small', 'nc73351710')}
POST = ('q2010', 'q2014', 'q2016')
SMALL = ('q2010b', 'q2012', 'q2015', 'q2019', 'q2020')
TESTED = {'R&J 2012-02-13': '2012-02-13', 'R&J/M6.8 2014-03-10': '2014-03-10', '2015-16 swarm start': '2015-12-19',
          'R&J/M6.6 2016-12-08': '2016-12-08'}
TESTED_NULL = ['2010-01-10', '2012-02-13', '2014-03-10', '2015-12-19', '2016-12-08']   # excluded from the 'clean' quiet sample
RJ_DATES = ['2012-02-13', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20']
NOISE_CHECK = {'E': {0.5: 2.4, 1.0: 0.9, 2.0: 0.45}, 'N': {0.5: 1.8, 1.0: 0.6, 2.0: 0.25}, 'U': {0.5: 5.5, 1.0: 2.0, 2.0: 0.6}}
QUIET = [(pd.Timestamp('2008-06-20'), pd.Timestamp('2013-06-20')), (pd.Timestamp('2016-06-20'), pd.Timestamp('2021-06-20'))]
DROP = {'CME6': 'co-located with CME5', 'P793': 'co-located with P327',
        'P340': 'station factor 7-14 (S1 output review M3, 2026-12-03)'}
NONTECTONIC = {'P170': [('2019-06-20', '2021-06-20')],                  # monument/landslide motion (review should-fix e)
               'P794': [('2022-12-20', '2023-02-20')],                  # 2088 m, N -393 mm/yr in the 0-2 month window (snow/ice; M3)
               'P312': [('2021-12-20', '2023-12-20')],                  # E -46, N -13 / -10.7 mm/yr jumps (M3)
               'WDCB': [('2013-06-20', '2014-06-20')]}                  # E +-6.9 mm/yr jumps (M3)
WEST_LON = -122.3
TAUS = (10.0, 30.0, 100.0, 300.0)   # 1000 d dropped (S1 output review M1: 2x the coseismic step by 2024, implausible)
TAU_CENTRAL = 300.0                 # NOT chosen by misfit (spread 0.03 %, M1): central value; S3/S5 carry every tau + free q2014 amp
COMP = ['E', 'N', 'U']


def mjd(d):
    return float(SG.dt2mjd(pd.Timestamp(d)))


def dist_epi(lat, lon):
    return np.hypot((np.asarray(lon) - EPI[1]) * 111.195 * np.cos(np.radians(40.55)), (np.asarray(lat) - EPI[0]) * 111.195)


def net_columns(opt):
    """network terms: list of (name, quake, kind 'post'|'step', lower, upper)"""
    lo = -np.inf if opt.amp_free else 0.0; hi = np.inf if opt.amp_free else 5.0
    cols = [(f'post_{q}', q, 'post', lo, np.inf) for q in POST]
    if opt.q2016_step == 'pattern':
        cols.append(('step_q2016', 'q2016', 'step', lo, hi))
    if opt.small_steps == 'pattern':
        cols += [(f'step_{q}', q, 'step', lo, hi) for q in SMALL]
    return cols


# ---------------- windows ----------------
def window_edges(shift6=False, kind='main'):
    if kind == 'rj':
        e = [D0] + [pd.Timestamp(d) for d in RJ_DATES] + [D1]
    elif kind in ('half', 'two'):                                         # noise windows (M6): 6-month or 2-month edges from D0
        st = 6 if kind == 'half' else 2                                    # edges on the 20th: Jun/Dec (half) or every 2nd month
        e = sorted({D0 + pd.DateOffset(months=st * i) for i in range(200) if D0 + pd.DateOffset(months=st * i) <= D1} | {D1})
    else:
        md = '12-20' if shift6 else '06-20'
        e = [pd.Timestamp(f'{y}-{md}') for y in range(2008, 2022)] + [pd.Timestamp('2021-12-20'), pd.Timestamp('2022-06-20'),
                                                                      pd.Timestamp('2022-12-20'), pd.Timestamp('2023-02-20'),
                                                                      pd.Timestamp('2023-12-20'), D1]
        e = sorted(set(d for d in e if D0 <= d <= D1) | {D0})
    W = pd.DataFrame(dict(t0=e[:-1], t1=e[1:]))
    W['mjd0'] = [mjd(t) for t in W.t0]; W['mjd1'] = [mjd(t) for t in W.t1]
    for k, (d, fr, _, _) in QK.items():                                   # quake edges start at the first full post-quake day
        W.loc[W.t0 == pd.Timestamp(d), 'mjd0'] += 1; W.loc[W.t1 == pd.Timestamp(d), 'mjd1'] += 1
    W['L_yr'] = (W.mjd1 - W.mjd0) / 365.25
    W['label'] = [f'{a:%Y-%m-%d}..{b:%Y-%m-%d}' for a, b in zip(W.t0, W.t1)]
    W['epoch'] = np.where(W.t0 >= pd.Timestamp('2022-12-20'), 'II', 'I')
    near_tested = []
    for d in TESTED_NULL:
        t = pd.Timestamp(d); near_tested.append((W.t0 - pd.Timedelta('30D') <= t) & (t <= W.t1 + pd.Timedelta('30D')))
    W['touches_tested'] = np.any(near_tested, axis=0)
    if kind == 'main':
        for nm, d in TESTED.items():
            dd = np.abs(np.r_[W.t0.values, W.t1.values[-1:]] - np.datetime64(pd.Timestamp(d))).min() / np.timedelta64(1, 'D')
            if shift6:                                                    # sensitivity run: allowed, but say so
                if dd <= 30:
                    print(f'WARNING (--shift6): window edge {dd:.0f} d from tested date {nm}', flush=True)
            else:
                assert dd > 30, f'window edge within 30 d of tested date {nm}'
    return W.reset_index(drop=True)


# ---------------- noise model ----------------
def sig_dv(L, comp, table):
    t = table[comp]; Ls = np.array(sorted(t)); s = np.array([t[k] for k in Ls]); L = np.asarray(L, float)
    v = np.exp(np.interp(np.log(L), np.log(Ls), np.log(s)))
    v = np.where(L < Ls[0], s[0] * (Ls[0] / L) ** 1.5, v); v = np.where(L > Ls[-1], s[-1] * (Ls[-1] / L), v)
    return v


def noise_table(own):
    """review must-fix 3: max(check, our network median) at 1 and 2 yr. 0.5 yr and 2 months (L 1/6): measured directly from
    6-month / 2-month windows in the quiet periods (S1 output review M6); fallback = the check's 0.5/1-yr ratio (no 2-month value)"""
    T = {}
    for c in COMP:
        ck = NOISE_CHECK[c]; t1 = max(ck[1.0], own.get((c, 1), 0) or 0); t2 = max(ck[2.0], own.get((c, 2), 0) or 0)
        h = own.get((c, 0.5)); T[c] = {0.5: max(ck[0.5] * t1 / ck[1.0], h) if h and np.isfinite(h) else ck[0.5] * t1 / ck[1.0],
                                       1.0: t1, 2.0: t2}
        q = own.get((c, 'two'))
        if q and np.isfinite(q):
            T[c][1.0 / 6.0] = q
    return T


# ---------------- data ----------------
def load(sta, inject=None):
    df = SG.load_tenv3(sta)
    df = df[(df.mjd >= mjd(D0)) & (df.mjd < mjd(D1))].copy()
    sig = df[['se', 'sn', 'su']].values
    df = df[(sig < 4 * np.nanmedian(sig, axis=0)).all(axis=1)]
    qd = [mjd(v[0]) for v in QK.values()]
    df = df[~df.mjd.isin(qd)].reset_index(drop=True)                    # quake days (mixed pre/post solutions)
    Y = df[['e', 'n', 'u']].values * 1e3                                 # mm
    if inject is not None:
        Y = Y + inject(sta, df.mjd.values.astype(float))
    return df.mjd.values.astype(float), Y


def station_steps(sta, m, near, d_epi, opt):
    st = SG.steps_for(sta); steps, src = [], []
    for r in st.itertuples():
        if r.typ == 1:
            steps.append(float(r.mjd)); src.append('equip')
    listed = set(st[st.typ == 2]['info'].astype(str))
    free = ['q2010', 'q2014'] + (['q2016'] if opt.q2016_step == 'free' else []) + (list(SMALL) if opt.small_steps == 'free' else [])
    for k in free:
        if QK[k][3] in listed:
            steps.append(mjd(QK[k][0]) + 1); src.append(k)
    for k in ('q2021', 'q2022'):
        if QK[k][3] in listed or (near and d_epi <= 150):
            steps.append(mjd(QK[k][0]) + 1); src.append(k)
    o = np.argsort(steps); steps = np.array(steps)[o]; src = np.array(src)[o]
    keep = SG.usable_steps(m, steps)
    return [(s, src[list(steps).index(s)]) for s in keep]


def design(m, W, steps, seasonal_epoch=False):
    """columns: off, v_k (integrated window indicator, yr), seasonal, steps; returns G, names, window column ids, flags"""
    t = (m - 55000.0) / 365.25; cols, names = [np.ones_like(m)], ['off']
    wid, wflag = [], []
    for k, w in W.iterrows():
        c = np.clip(m - w.mjd0, 0, w.mjd1 - w.mjd0) / 365.25
        inside = (m >= w.mjd0) & (m < w.mjd1); n = int(inside.sum()); span = w.mjd1 - w.mjd0
        if m.min() >= w.mjd1 or m.max() < w.mjd0:                          # before the record (= offset) or after it (= 0)
            wflag.append((k, 'no_data', n)); continue
        q1 = (m >= w.mjd0) & (m < w.mjd0 + span / 4); q4 = (m >= w.mjd1 - span / 4) & (m < w.mjd1)
        ok = n >= max(20, 0.4 * span) and q1.any() and q4.any()
        cols.append(c); names.append(f'v{k}'); wid.append(k); wflag.append((k, 'ok' if ok else 'poor_coverage', n))
    ep = [np.ones_like(m, bool)] if not seasonal_epoch else [m < mjd('2022-12-20') + 1, m >= mjd('2022-12-20') + 1]
    for j, e in enumerate(ep):
        for kk in (1, 2):
            cols += [np.sin(2 * np.pi * kk * t) * e, np.cos(2 * np.pi * kk * t) * e]; names += [f's{kk}_{j}', f'c{kk}_{j}']
    for s, src in steps:
        cols.append((m >= s).astype(float)); names.append(f'step_{int(s)}_{src}')
    return np.column_stack(cols), names, wid, wflag


def net_design(P, sta, m, cols, tau):
    """(n, ncol, 3): network columns (mm per unit amplitude) for one station"""
    out = np.zeros((len(m), len(cols), 3))
    for j, (_, q, kind, _, _) in enumerate(cols):
        d, fr, _, _ = QK[q]; r = P[(P.quake == q) & (P.sta == sta)]
        if not len(r):
            raise KeyError(f'no S0 pattern for {sta} {q} (re-run sci_ffslip_s0_geometry.py)')
        pat = r[['pe', 'pn', 'pu']].values[0]
        if kind == 'post':
            tf = np.log1p(np.clip(m + 0.5 - (mjd(d) + fr), 0, None) / tau)
        else:
            tf = (m >= mjd(d) + 1).astype(float)
        out[:, j, :] = tf[:, None] * pat[None, :]
    return out


# ---------------- far stations: common mode ----------------
def far_fit(sta, inject=None):
    m, Y = load(sta, inject)
    if len(m) < 1000:
        return None
    st = SG.steps_for(sta)                                                 # equipment AND earthquake steps (review must-fix 4)
    steps = [(s, 'ngl') for s in SG.usable_steps(m, np.sort(st.mjd.values.astype(float)))]
    W1 = pd.DataFrame(dict(mjd0=[mjd(D0)], mjd1=[mjd(D1)], t0=[D0], t1=[D1]))
    G, names, _, _ = design(m, W1, steps)
    R = np.full((len(m), 3), np.nan)
    for c in range(3):
        x, r, ok = SG.robust_fit(G, Y[:, c]); r[~ok] = np.nan; R[:, c] = r
    return m, R


def common_mode(far, meta, inject=None, procs=1):
    """returns dict(all=DataFrame, west=DataFrame), stations used"""
    from multiprocessing import Pool
    days = np.arange(mjd(D0), mjd(D1)); stack = []
    if inject is not None and procs > 1:
        try:
            pickle.dumps(inject)
        except Exception as e:                                            # lambdas / closures cannot go to the pool
            raise TypeError(f'inject must be a module-level (picklable) function when procs > 1: {e}')
    if procs > 1:
        with Pool(procs) as p:
            res = p.starmap(far_fit, [(s, inject) for s in far])
    else:
        res = [far_fit(s, inject) for s in far]
    used = []
    for s, rr in zip(far, res):
        if rr is None:
            continue
        m, R = rr; A = np.full((len(days), 3), np.nan); A[(m - days[0]).astype(int)] = R; stack.append(A); used.append(s)
    S = np.array(stack); lon = meta.loc[used, 'lon'].values; out = {}
    for nm, sel in (('all', np.ones(len(used), bool)), ('west', lon < WEST_LON)):
        n = np.isfinite(S[sel][:, :, 0]).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)               # all-NaN days -> NaN (and n < 8 anyway)
            cme = np.nanmedian(S[sel], axis=0)
        cme[n < 8] = np.nan
        out[nm] = pd.DataFrame(dict(mjd=days, cme_e=cme[:, 0], cme_n=cme[:, 1], cme_u=cme[:, 2], nfar=n))
    return out, used


def cme_choice(cmes, kind):
    if kind in ('all', 'west'):
        return cmes[kind]
    c = cmes['all'].copy(); c['cme_u'] = cmes['west'].cme_u.values; c['nfar_u'] = cmes['west'].nfar.values
    return c


def cme_window_rates(cmes, W):
    rows = []
    for nm, c in cmes.items():
        for j, cn in enumerate(COMP):
            y = c[f'cme_{cn.lower()}'].values; ok = np.isfinite(y); m = c.mjd.values[ok]
            G, names, wid, wflag = design(m, W, [])
            x = np.linalg.lstsq(G, y[ok], rcond=None)[0]
            for k in wid:
                rows.append(dict(cme=nm, comp=cn, k=k, rate=x[names.index(f'v{k}')]))
    return pd.DataFrame(rows)


# ---------------- near stations: joint fit with network amplitudes ----------------
def prepare(stations, W, cme, opt, meta, inject=None):
    """load, remove the CME, build the local design once (independent of tau and of the network amplitudes)"""
    days0 = cme.mjd.values[0]; C = cme[['cme_e', 'cme_n', 'cme_u']].values; D = {}
    for s in stations:
        m, Y = load(s, inject)
        if len(m) < 365:
            continue
        Y = Y - C[(m - days0).astype(int)]; good = np.isfinite(Y).all(1); m, Y = m[good], Y[good]
        r = meta.loc[s]; steps = station_steps(s, m, r.set == 'near', dist_epi(r.lat, r.lon), opt)
        G, names, wid, wflag = design(m, W, steps, opt.seasonal_epoch)
        D[s] = dict(m=m, Y=Y, G=G, names=names, wid=wid, wflag=wflag)
    return D


def solve_amp(A, b, lo, hi):
    """reduced normal equations A a = b with bounds: min |L^T a - L^-1 b| with A = L L^T"""
    from scipy.optimize import lsq_linear
    if np.all(np.isinf(lo)) and np.all(np.isinf(hi)):
        return np.linalg.lstsq(A, b, rcond=None)[0]
    L = np.linalg.cholesky(A + 1e-12 * np.trace(A) / len(A) * np.eye(len(A)))
    return lsq_linear(L.T, np.linalg.solve(L, b), bounds=(lo, hi)).x


def fit_network(D, P, cols, tau, nit=3, fixed_amp=None):
    """D from prepare(); cols = net_columns(); fixed_amp: hold the network amplitudes (Roy & Jackson fit, linear responses)"""
    nc = len(cols); lo = np.array([c[3] for c in cols]); hi = np.array([c[4] for c in cols])
    for s, d in D.items():
        d['Pq'] = net_design(P, s, d['m'], cols, tau) if nc else np.zeros((len(d['m']), 0, 3))
        d['ok'] = np.ones((len(d['m']), 3), bool); d['s2'] = np.zeros(3)
        for c in range(3):                                                # initial weights: fit without network terms
            x = np.linalg.lstsq(d['G'], d['Y'][:, c], rcond=None)[0]; r = d['Y'][:, c] - d['G'] @ x
            d['s2'][c] = max(np.mean(r ** 2), 1e-6)
    a = np.zeros(nc) if fixed_amp is None else np.asarray(fixed_amp, float)
    A = np.eye(max(nc, 1))
    for it in range(nit):
        if nc and fixed_amp is None:
            A = np.zeros((nc, nc)); b = np.zeros(nc)
            for s, d in D.items():
                for c in range(3):
                    ok = d['ok'][:, c]; Gm = d['G'][ok]; Pm = d['Pq'][ok, :, c]; y = d['Y'][ok, c]; w = 1.0 / d['s2'][c]
                    X = np.linalg.lstsq(Gm, np.c_[y, Pm], rcond=None)[0]
                    ry = y - Gm @ X[:, 0]; rP = Pm - Gm @ X[:, 1:]; A += w * rP.T @ rP; b += w * rP.T @ ry
            a = solve_amp(A, b, lo, hi)
        for s, d in D.items():                                            # residuals, outlier masks and weights with this a
            for c in range(3):
                y = d['Y'][:, c] - d['Pq'][:, :, c] @ a; ok = d['ok'][:, c]
                x = np.linalg.lstsq(d['G'][ok], y[ok], rcond=None)[0]; r = y - d['G'] @ x
                sd = 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok])))
                d['ok'][:, c] = np.abs(r) < 5 * max(sd, 1e-3)
                d['s2'][c] = max(np.mean(r[d['ok'][:, c]] ** 2), 1e-6)
    res = {}
    for s, d in D.items():
        res[s] = dict(x=[], cov=[], wrms=[], nobs=[], rss=[], names=d['names'], wid=d['wid'], wflag=d['wflag'], m=d['m'], r=[],
                      ok=d['ok'].copy(), G=d['G'])
        for c in range(3):
            ok = d['ok'][:, c]; y = d['Y'][:, c] - d['Pq'][:, :, c] @ a
            x = np.linalg.lstsq(d['G'][ok], y[ok], rcond=None)[0]; r = y - d['G'] @ x
            dof = max(ok.sum() - d['G'].shape[1], 1); s2c = float(np.sum(r[ok] ** 2) / dof)
            res[s]['x'].append(x); res[s]['cov'].append(s2c * np.linalg.pinv(d['G'][ok].T @ d['G'][ok]))
            res[s]['wrms'].append(float(np.sqrt(np.mean(r[ok] ** 2)))); res[s]['rss'].append(float(np.sum(r[ok] ** 2)))
            res[s]['nobs'].append(int(ok.sum())); res[s]['r'].append(np.where(ok, r, np.nan))
    sa = np.sqrt(np.diag(np.linalg.inv(A))) if (nc and fixed_amp is None) else np.full(nc, np.nan)   # weighted -> formal sigma
    return res, a, sa


def linear_response(res, inject):
    """window-velocity response (mm/yr) to an injected signal, using the stored designs and masks, network amplitudes held fixed
    and no CME change (injection assumed zero at the far stations). Valid away from 2010, 2014, 2016 (bounded amplitudes)."""
    rows = []
    for s, R in res.items():
        d = inject(s, R['m'])
        for c, cn in enumerate(COMP):
            ok = R['ok'][:, c]; x = np.linalg.lstsq(R['G'][ok], d[ok, c], rcond=None)[0]
            for j, nm in enumerate(R['names']):
                if nm.startswith('v'):
                    rows.append(dict(sta=s, comp=cn, k=int(nm[1:]), dv=x[j]))
    return pd.DataFrame(rows)


def window_table(res, W, setname):
    rows = []
    for s, R in res.items():
        flags = {k: (f, n) for k, f, n in R['wflag']}
        bad = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in NONTECTONIC.get(s, [])]
        for c, cn in enumerate(COMP):
            for j, nm in enumerate(R['names']):
                if not nm.startswith('v'):
                    continue
                k = int(nm[1:]); w = W.loc[k]; cov = flags[k][0]
                if any(w.t0 < b and w.t1 > a for a, b in bad):
                    cov = 'nontectonic'
                rows.append(dict(set=setname, sta=s, comp=cn, k=k, t0=w.t0.date(), t1=w.t1.date(), L_yr=w.L_yr, epoch=w.epoch,
                                 v_raw=R['x'][c][j], sig_formal=np.sqrt(R['cov'][c][j, j]), ndays=flags[k][1], coverage=cov))
            for k, (f, n) in flags.items():
                if f == 'no_data':
                    w = W.loc[k]
                    rows.append(dict(set=setname, sta=s, comp=cn, k=k, t0=w.t0.date(), t1=w.t1.date(), L_yr=w.L_yr, epoch=w.epoch,
                                     v_raw=np.nan, sig_formal=np.nan, ndays=n, coverage=f))
    T = pd.DataFrame(rows).sort_values(['sta', 'comp', 'k']).reset_index(drop=True)
    T['v'] = np.where(T.coverage == 'ok', T.v_raw, np.nan)
    T['touches_tested'] = W.touches_tested.values[T.k.values]
    return T


def quiet_scatter(T):
    """rate changes between adjacent quiet 1-yr windows and adjacent 2-yr (pair-averaged) windows, per station/component;
    'all' sample and 'clean' sample (no window containing or within 30 d of a tested date)"""
    out, dv1 = [], {}
    for (s, c), g in T[T.set == 'near'].groupby(['sta', 'comp']):
        g = g.set_index('k').sort_index(); row = dict(sta=s, comp=c)
        for smp in ('all', 'clean'):
            d1, d2 = [], []
            for a, b in QUIET:
                q = g[(pd.to_datetime(g.t0) >= a) & (pd.to_datetime(g.t1) <= b) & (np.abs(g.L_yr - 1) < 0.02)]
                v = q.v.values.copy(); t0 = pd.to_datetime(q.t0).values
                if smp == 'clean':
                    v[q.touches_tested.values.astype(bool)] = np.nan
                for i in range(len(v) - 1):
                    if np.isfinite(v[i]) and np.isfinite(v[i + 1]):
                        d1.append(v[i + 1] - v[i]); dv1.setdefault((smp, s, c), {})[str(t0[i + 1])[:10]] = v[i + 1] - v[i]
                for i in range(len(v) - 3):                              # 2-yr windows (i, i+1) vs (i+2, i+3)
                    if np.all(np.isfinite(v[i:i + 4])):
                        d2.append(0.5 * (v[i + 2] + v[i + 3]) - 0.5 * (v[i] + v[i + 1]))
            sf = '' if smp == 'all' else '_clean'
            row.update({f'n1{sf}': len(d1), f'sd1{sf}': np.sqrt(np.mean(np.square(d1))) if len(d1) >= 3 else np.nan,
                        f'n2{sf}': len(d2), f'sd2{sf}': np.sqrt(np.mean(np.square(d2))) if len(d2) >= 2 else np.nan})
        out.append(row)
    return pd.DataFrame(out), dv1


def add_noise(T, Q, table):
    med = Q.groupby('comp').sd1.median()
    f = {(r.sta, r.comp): max(1.0, r.sd1 / med[r.comp]) for r in Q.itertuples() if np.isfinite(r.sd1)}
    p75 = {c: np.percentile([v for (s, cc), v in f.items() if cc == c], 75) if any(cc == c for (s, cc) in f) else 1.0 for c in COMP}
    T['station_factor'] = [f.get((s, c), p75[c]) if st == 'near' else 1.0 for s, c, st in zip(T.sta, T.comp, T.set)]
    T['sig_dv'] = np.array([float(sig_dv(L, c, table)) for L, c in zip(T.L_yr, T.comp)]) * T.station_factor.values
    T['sig_v'] = T.sig_dv / np.sqrt(2); T['sig_v_x1p5'] = 1.5 * T.sig_v
    return T


def rj_table(res, W, table, sfac=None, tau=np.nan):
    rows = []
    for s, R in res.items():
        for c, cn in enumerate(COMP):
            vk = {int(n[1:]): (R['x'][c][j], R['cov'][c][j, j]) for j, n in enumerate(R['names']) if n.startswith('v')}
            ok = {k: f == 'ok' for k, f, n in R['wflag']}
            for i, d in enumerate(RJ_DATES):
                kb, ka = i, i + 1
                if kb in vk and ka in vk and ok[kb] and ok[ka]:
                    jb = R['names'].index(f'v{kb}'); ja = R['names'].index(f'v{ka}'); cov = R['cov'][c]
                    sf = np.sqrt(cov[ja, ja] + cov[jb, jb] - 2 * cov[ja, jb])
                    sv = np.sqrt((sig_dv(W.L_yr[kb], cn, table) ** 2 + sig_dv(W.L_yr[ka], cn, table) ** 2) / 2)
                    sv = sv * (sfac.get((s, cn), 1.0) if sfac else 1.0)    # station factor (M2)
                    rows.append(dict(sta=s, date=d, comp=cn, dV=vk[ka][0] - vk[kb][0], sig_formal=sf, sig_emp=float(sv),
                                     L_before=W.L_yr[kb], L_after=W.L_yr[ka]))
    T = pd.DataFrame(rows)
    if len(T):
        T = T.pivot_table(index=['sta', 'date'], columns='comp', values=['dV', 'sig_formal', 'sig_emp'])
        T.columns = [f'{a}_{b}' for a, b in T.columns]; T = T.reset_index(); T.insert(0, 'tau_d', tau)
    return T


# ---------------- quick-look figures ----------------
def figures(res, T, W, sta, sfx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if sta in res:
        R = res[sta]; t = pd.to_datetime(SG.mjd2dt(R['m']))
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for c in range(3):
            ax[c].plot(t, R['r'][c], '.', ms=1, color='0.4'); ax[c].set_ylabel(f'{COMP[c]} residual (mm)')
            for w in W.t0:
                ax[c].axvline(w, color='0.85', lw=0.5)
            ax[c].set_title(f'{sta} {COMP[c]}: WRMS {R["wrms"][c]:.2f} mm', fontsize=9, loc='left')
        fig.suptitle(f'S1 trajectory-model residuals (quick look), {sta}'); fig.tight_layout()
        fig.savefig(f'{R0}/figures/ffslip_s1_fit_{sta}{sfx}.png', dpi=100); plt.close(fig)
    near = T[(T.set == 'near') & (T.comp != 'U')]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for c, a in zip(('E', 'N'), ax):
        for s, g in near[near.comp == c].groupby('sta'):
            g = g.dropna(subset=['v']); tm = pd.to_datetime(g.t0) + (pd.to_datetime(g.t1) - pd.to_datetime(g.t0)) / 2
            a.errorbar(tm, g.v - np.nanmedian(g.v), yerr=g.sig_v, fmt='o-', ms=3, lw=0.8, capsize=0, label=s)
        a.set_ylabel(f'{c} window velocity minus station median (mm/yr)'); a.axhline(0, color='k', lw=0.5)
        for d in ('2021-12-20', '2022-12-20'):
            a.axvline(pd.Timestamp(d), color='r', ls='--', lw=0.8)
    ax[0].legend(fontsize=7, ncol=6); fig.suptitle('S1 window velocities (quick look; error bars = empirical sig_v)')
    fig.tight_layout(); fig.savefig(f'{R0}/figures/ffslip_s1_velocities{sfx}.png', dpi=100); plt.close(fig)


# ---------------- main ----------------
def fit_all(near, far, out, opt, inject=None, write=True, cme_pre=None):
    os.makedirs(out, exist_ok=True)
    Smeta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    P = pd.read_csv(f'{OUT0}/smoke/s0_quake_patterns.csv' if opt.smoke else f'{OUT0}/s0_quake_patterns.csv')
    W = window_edges(opt.shift6); Wrj = window_edges(kind='rj')
    if cme_pre is None:
        cmes, used = common_mode(far, Smeta, inject, opt.procs)
    else:
        cmes, used = cme_pre
    cme = cme_choice(cmes, opt.cme); cmes_all = dict(cmes, used=cme)
    print(f'common mode from {len(used)} far stations ({int((Smeta.loc[used, "lon"] < WEST_LON).sum())} west of {WEST_LON}); '
          f'days with >= 8: all {np.mean(cmes["all"].nfar >= 8):.3f}, west {np.mean(cmes["west"].nfar >= 8):.3f}; used = {opt.cme}', flush=True)
    CR = cme_window_rates(cmes_all, W)
    sys_cme = (CR[CR.cme == 'all'].set_index(['k', 'comp']).rate - CR[CR.cme == 'west'].set_index(['k', 'comp']).rate).abs()
    cols = net_columns(opt)
    D = prepare(near, W, cme, opt, Smeta, inject)
    taus = TAUS if opt.tau == 'scan' else (float(opt.tau),)
    fits, scan = {}, []
    for tau in taus:
        fits[tau] = fit_network(D, P, cols, tau)
    ref = fits[30.0][0] if 30.0 in fits else fits[taus[0]][0]
    for tau in taus:
        res, amp, samp = fits[tau]
        chi = sum(res[s]['rss'][c] / (ref[s]['rss'][c] / max(ref[s]['nobs'][c], 1)) for s in res for c in range(3))
        scan.append(dict(tau_d=tau, weighted_misfit=chi, **{f'amp_{c[0]}': v for c, v in zip(cols, amp)}))
    scan = pd.DataFrame(scan)
    best = TAU_CENTRAL if (opt.tau == 'scan' and TAU_CENTRAL in fits) else float(taus[0])   # M1: not chosen by misfit
    print('tau scan (weighted network misfit, amplitudes; misfit does NOT constrain tau):\n' + scan.round(4).to_string(index=False)
          + f'\n -> central tau = {best:g} d', flush=True)
    res, amp, samp = fits[best]
    # M4: amplitude uncertainty = tau-scan half-range and a delete-a-group station jackknife (10 groups) at the central tau
    rng = np.random.default_rng(1); grp = rng.permutation(len(D)) % 10; keys = list(D)
    jk = np.array([fit_network({k: D[k] for k, g in zip(keys, grp) if g != j}, P, cols, best)[1] for j in range(10)]) if len(cols) else np.zeros((10, 0))
    s_jk = np.sqrt(9.0 / 10.0 * np.sum((jk - jk.mean(0)) ** 2, 0)) if len(cols) else np.zeros(0)
    s_tau = 0.5 * (scan[[f'amp_{c[0]}' for c in cols]].max() - scan[[f'amp_{c[0]}' for c in cols]].min()).values if len(cols) else np.zeros(0)
    if opt.tau != 'scan':
        s_tau = np.full(len(cols), np.nan)
    print('network amplitudes (tau %g d): ' % best + ', '.join(f'{c[0]} {v:+.4f} +- {s:.4f}' for c, v, s in zip(cols, amp, samp)), flush=True)
    T = window_table(res, W, 'near')
    V = np.array([window_table(fits[t][0], W, 'near').v_raw.values for t in taus])
    T['sys_tau'] = np.nanmax(V, 0) - np.nanmin(V, 0)
    VT = pd.concat([T[['sta', 'comp', 'k']].assign(tau_d=t, v_raw=V[i]) for i, t in enumerate(taus)], ignore_index=True)   # M1
    PR = post_unit_rates(res, P, W, taus, dict(zip(taus, [fits[t][1] for t in taus])), cols)                              # M1
    T['sys_cme'] = [sys_cme.get((k, c), np.nan) for k, c in zip(T.k, T.comp)]
    # far-station window velocities (raw IGS20, no CME, no network terms): far-station check
    zero = cmes['all'].copy(); zero[['cme_e', 'cme_n', 'cme_u']] = 0.0
    Df = prepare(far, W, zero, opt, Smeta, inject); resf, _, _ = fit_network(Df, P, [], best, nit=2)
    Tf = window_table(resf, W, 'far'); Tf['sys_tau'] = np.nan; Tf['sys_cme'] = np.nan
    T = pd.concat([T, Tf], ignore_index=True)
    Q, dv1 = quiet_scatter(T)
    own = {}
    for c in COMP:
        q = Q[Q.comp == c]; own[(c, 1)] = float(q.sd1.median()); own[(c, 2)] = float(q.sd2.median())
        own[(c, 'n2')] = float(q.n2.median())
    SN = short_noise(near, cme, opt, Smeta, inject, P, cols, best, amp, T)                                               # M6
    for c in COMP:
        own[(c, 0.5)] = SN.get((c, 'half')); own[(c, 'two')] = SN.get((c, 'two'))
    table = noise_table(own); T = add_noise(T, Q, table)
    NT = pd.DataFrame([dict(comp=c, L_yr=L, check=NOISE_CHECK[c].get(L, np.nan),
                            ours_all=own.get((c, int(L))) if L >= 1 else own.get((c, 0.5 if L == 0.5 else 'two')),
                            ours_clean=float(Q[Q.comp == c][f'sd{int(L)}_clean'].median()) if L >= 1 else np.nan,
                            same_season_2mo=SN.get((c, 'season')) if L < 0.5 else np.nan,
                            n_pairs_median=own.get((c, 'n2')) if L == 2.0 else np.nan, used=table[c].get(L, np.nan))
                       for c in COMP for L in (1.0 / 6.0, 0.5, 1.0, 2.0)])
    sfac = {(r.sta, r.comp): r.station_factor for r in T[T.set == 'near'][['sta', 'comp', 'station_factor']].drop_duplicates().itertuples()}
    print('noise table, rate-change scatter between adjacent quiet windows (median near stations, mm/yr):\n' + NT.round(2).to_string(index=False), flush=True)
    Drj = prepare(near, Wrj, cme, opt, Smeta, inject)
    RJs = []
    for t in taus:                                                                # M2: every tau, amplitudes fixed at that tau's fit
        resrj, _, _ = fit_network(Drj, P, cols, t, fixed_amp=fits[t][1]); RJs.append(rj_table(resrj, Wrj, table, sfac, t))
    RJ = pd.concat(RJs, ignore_index=True)
    if write:
        W.to_csv(f'{out}/s1_windows.csv', index=False); T.to_csv(f'{out}/s1_window_velocities.csv', index=False)
        scan.to_csv(f'{out}/s1_tau_scan.csv', index=False); NT.to_csv(f'{out}/s1_noise_table.csv', index=False)
        C = cmes['all'][['mjd']].copy()
        for nm, c in cmes_all.items():
            for cn in 'enu':
                C[f'{nm}_{cn}'] = c[f'cme_{cn}'].values
        C['nfar_all'] = cmes['all'].nfar.values; C['nfar_west'] = cmes['west'].nfar.values
        C.to_csv(f'{out}/s1_cme.csv.gz', index=False); CR.to_csv(f'{out}/s1_cme_window_rates.csv', index=False)
        Q.to_csv(f'{out}/s1_quiet_scatter.csv', index=False); RJ.to_csv(f'{out}/s1_rj_dv.csv', index=False)
        VT.to_csv(f'{out}/s1_window_velocities_bytau.csv.gz', index=False); PR.to_csv(f'{out}/s1_post_unit_rates.csv.gz', index=False)
        terms = []
        for s, R in res.items():
            for c, cn in enumerate(COMP):
                d = dict(sta=s, comp=cn, wrms=R['wrms'][c], nobs=R['nobs'][c])
                d.update({n: R['x'][c][j] for j, n in enumerate(R['names']) if not n.startswith('v')}); terms.append(d)
        pd.DataFrame(terms).to_csv(f'{out}/s1_station_terms.csv', index=False)
        npz = {}
        for smp in ('all', 'clean'):
            keys = sorted({k for (sm, s, c), v in dv1.items() if sm == smp for k in v}); st = sorted({s for (sm, s, c) in dv1 if sm == smp})
            npz[f'{smp}_sta'] = np.array(st); npz[f'{smp}_dates'] = np.array(keys)
            for c in COMP:
                npz[f'{smp}_{c}'] = np.array([[dv1.get((smp, s, c), {}).get(k, np.nan) for s in st] for k in keys])
        np.savez(f'{out}/s1_quiet_dv.npz', **npz)
        vz = {}                                                                   # 6-month / 2-month quiet adjacent-window changes
        for kind in ('half', 'two'):
            V = {k[1:]: v for k, v in SN['vectors'].items() if k[0] == kind}
            keys = sorted({d for v in V.values() for d in v}); st = sorted({s for s, c in V})
            vz[f'{kind}_sta'] = np.array(st); vz[f'{kind}_dates'] = np.array(keys)
            for c in COMP:
                vz[f'{kind}_{c}'] = np.array([[V.get((s, c), {}).get(k, np.nan) for s in st] for k in keys])
        np.savez(f'{out}/s1_quiet_dv_short.npz', **vz)
        json.dump(dict(columns=[c[0] for c in cols], amplitudes=dict(zip([c[0] for c in cols], amp.tolist())),
                       amp_sigma_formal=dict(zip([c[0] for c in cols], samp.tolist())),
                       amp_sigma_jackknife=dict(zip([c[0] for c in cols], s_jk.tolist())),
                       amp_halfrange_tau=dict(zip([c[0] for c in cols], s_tau.tolist())),
                       amp_by_tau={f'{t:g}': dict(zip([c[0] for c in cols], fits[t][1].tolist())) for t in taus}, tau_d=best,
                       tau_note='central value, not a misfit optimum (spread 0.03 %); carry all taus + free post_q2014 amplitude in S3/S5',
                       units='dimensionless; post: amp x log(1 + dt/tau) x S0 pattern; step: amp x S0 coseismic pattern (mm)'),
                  open(f'{out}/s1_network_amplitudes.json', 'w'), indent=1)
        json.dump(dict(far_used=used, n_near=len(res), noise_table=NT.to_dict('records'), options=vars(opt), tau=best,
                       windows=W.label.tolist(), dropped=DROP, nontectonic=NONTECTONIC), open(f'{out}/s1_summary.json', 'w'),
                  indent=1, default=str)
        figures(res, T, W, 'P161', '_smoke' if opt.smoke else '')
    return dict(W=W, T=T, Q=Q, RJ=RJ, amp=amp, cols=cols, res=res, cme=cme, cmes=(cmes, used), scan=scan, table=NT, VT=VT, PR=PR)


def post_unit_rates(res, P, W, taus, amps, cols):
    """M1: per station, window, quake and tau, the mean log-postseismic velocity (mm/yr) for UNIT network amplitude, and the
    fitted amplitude at that tau -> S3/S5 can carry the amplitude (esp. post_q2014) as a free nuisance and every tau."""
    rows = []
    for j, (nm, q, kind, _, _) in enumerate(cols):
        if kind != 'post':
            continue
        d, fr, _, _ = QK[q]; t_q = mjd(d) + fr
        for s in res:
            r = P[(P.quake == q) & (P.sta == s)]
            pat = r[['pe', 'pn', 'pu']].values[0]
            for tau in taus:
                f = lambda mm: np.log1p(np.clip(mm - t_q, 0, None) / tau)                    # noqa: E731
                for k, w in W.iterrows():
                    rate = (f(w.mjd1) - f(w.mjd0)) / w.L_yr
                    rows.append(dict(sta=s, quake=q, tau_d=tau, k=k, amp=float(amps[tau][j]),
                                     unit_E=rate * pat[0], unit_N=rate * pat[1], unit_U=rate * pat[2]))
    return pd.DataFrame(rows)


def short_noise(near, cme, opt, meta, inject, P, cols, tau, amp, T):
    """M6: direct 0.5-yr and 2-month velocity-change noise. Same trajectory model with 6-month and 2-month windows, network
    amplitudes fixed. Adjacent-window rate changes inside the quiet periods (QUIET), windows touching tested dates excluded;
    rms per station, median over stations. Also 'season': the 2-month window Dec 20 - Feb 20 (same season as the 0-2 month
    window after the M6.4) minus that station's mean 1-yr quiet velocity, rms over quiet years, median over stations."""
    out = {'vectors': {}}                                                 # (kind, sta, comp) -> {date of later window: dv}  (S2 review b)
    q1 = T[(T.set == 'near') & (np.abs(T.L_yr - 1) < 0.02)].copy(); q1['t0'] = pd.to_datetime(q1.t0); q1['t1'] = pd.to_datetime(q1.t1)
    inq = np.zeros(len(q1), bool)
    for a, b in QUIET:
        inq |= ((q1.t0 >= a) & (q1.t1 <= b)).values
    vref = q1[inq].groupby(['sta', 'comp']).v.mean()
    for kind in ('half', 'two'):
        Wn = window_edges(kind=kind); Dn = prepare(near, Wn, cme, opt, meta, inject)
        rn, _, _ = fit_network(Dn, P, cols, tau, fixed_amp=amp); Tn = window_table(rn, Wn, 'near')
        Tn['t0'] = pd.to_datetime(Tn.t0); Tn['t1'] = pd.to_datetime(Tn.t1)
        Tn = Tn.merge(Wn[['touches_tested']].rename_axis('k').reset_index(), on='k', suffixes=('', '_w'))
        for c in COMP:
            sd, ss = [], []
            for s, g in Tn[Tn.comp == c].groupby('sta'):
                g = g.sort_values('k'); d = []
                for a, b in QUIET:
                    h = g[(g.t0 >= a) & (g.t1 <= b)]; v = np.where(h.touches_tested_w.values.astype(bool), np.nan, h.v.values)
                    t0s = h.t0.dt.strftime('%Y-%m-%d').values
                    for i in range(len(v) - 1):
                        if np.isfinite(v[i]) and np.isfinite(v[i + 1]):
                            d.append(v[i + 1] - v[i]); out['vectors'].setdefault((kind, s, c), {})[t0s[i + 1]] = v[i + 1] - v[i]
                if len(d) >= 3:
                    sd.append(np.sqrt(np.mean(np.square(d))))
                if kind == 'two' and (s, c) in vref.index:
                    h = g[(g.t0.dt.month == 12) & np.any([(g.t0 >= a) & (g.t1 <= b) for a, b in QUIET], axis=0)
                          & ~g.touches_tested_w.values.astype(bool)]
                    e = (h.v - vref[(s, c)]).dropna().values
                    if len(e) >= 3:
                        ss.append(np.sqrt(np.mean(e ** 2)) * np.sqrt(2))      # x sqrt2: same scale as an adjacent-window change
            out[(c, kind)] = float(np.median(sd)) if sd else np.nan
            if kind == 'two':
                out[(c, 'season')] = float(np.median(ss)) if ss else np.nan
        print(f'short-window noise ({kind}): ' + ', '.join(f'{c} {out[(c, kind)]:.2f}' for c in COMP)
              + ('; same-season 2-month: ' + ', '.join(f'{c} {out[(c, "season")]:.2f}' for c in COMP) if kind == 'two' else ''), flush=True)
    return out


def options(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--shift6', action='store_true')
    ap.add_argument('--seasonal-epoch', action='store_true'); ap.add_argument('--tau', default='scan')
    ap.add_argument('--cme', default='mixed', choices=['mixed', 'all', 'west'])
    ap.add_argument('--small-steps', default='pattern', choices=['pattern', 'free', 'none'])
    ap.add_argument('--q2016-step', default='pattern', choices=['pattern', 'free'])
    ap.add_argument('--amp-free', action='store_true', help='no bounds on the network amplitudes (sensitivity)')
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args(argv); a.procs = min(a.procs, 8)
    return a


def station_lists(smoke):
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta')
    S = S[np.array([os.path.exists(f'{SG.TEN}/{s}.tenv3') for s in S.sta]) & ~S.sta.isin(list(DROP)).values]
    near = S[S.set == 'near'].sta.tolist(); far = S[S.set == 'far'].sta.tolist()
    if smoke:
        near = ['P161', 'P159', 'P160', 'P168']
    return near, far


def main():
    a = options()
    near, far = station_lists(a.smoke)
    out = f'{OUT0}/smoke' if a.smoke else OUT0
    tags = [k for k, v in (('shift6', a.shift6), ('seasepoch', a.seasonal_epoch), (f'tau{a.tau}', a.tau != 'scan'),
                           (f'cme{a.cme}', a.cme != 'mixed'), (f'small{a.small_steps}', a.small_steps != 'pattern'),
                           (f'q2016{a.q2016_step}', a.q2016_step != 'pattern'), ('ampfree', a.amp_free)) if v]
    if tags:
        out += '/variant_' + '_'.join(tags)
    W = window_edges(a.shift6); print(W[['label', 'L_yr', 'epoch', 'touches_tested']].to_string(), flush=True)
    r = fit_all(near, far, out, a)
    T = r['T']; nr = T[(T.set == 'near')]
    print(nr[nr.sta == 'P161'].pivot_table(index='t0', columns='comp', values='v').round(2).to_string(), flush=True)
    print(r['RJ'].round(2).to_string(), flush=True)
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()

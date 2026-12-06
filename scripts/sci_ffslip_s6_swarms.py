#!/usr/bin/env python3
"""Ferndale slip history, stage S6: the 2014 Fortuna swarm (s1) and the 2015-16 swarm (s2) inside the slip history (plan section 7
and the S6 row of section 9). 2026-12-03. Revised after the S6/S7 code review (M1-M7, checks_2026_12_03_s67review.py); NOT yet
re-reviewed (verification before any real-data verdict).

Reviewed S5 machinery throughout: W0 reference (2008-06-20..2013-06-20, S1 1-yr windows, tau 300), per-kind parametric
between-station covariance (S2), the reference error carried as a full covariance, U x3 in the weighting only, offshore not
interpreted, lam 0.1, damping 0.3.

EPISODES (coordinator 2026-12-03): s1 onset 2014-01-27 (reviewed template-matching onset, ~6 weeks before the M6.8), split at the
  M6.8: s1_pre 2014-01-27..03-10 (free of the M6.8 relaxation) and s1_post 2014-03-10..2014-11-24 (END from the same >= 30 MF
  detections / week rule as the onset: first of >= 3 weeks below 30, checks_2026_12_03_s67 'end'; the earlier 2014-08-29 =
  catalogue onset + 180 d is a sensitivity); s2 2015-12-19..2016-03-28. In the 1-yr windows s1_pre and s1_post are strongly
  anticorrelated (review: r -0.82): the history reports their SUM; the pre / post split rests on the short windows.
A. EPISODE TERMS INSIDE THE S5 HISTORY (hist.Bordered over all S1 windows): one slip per episode (boxcar), column_k =
   G_patch (f_k - sum_l wref_l f_l) (review M2: reference-weighted mean removed, as q2014_cols), per-window swarm terms prior-
   constrained in every window. MAIN = free episode slip; 'moment' prior N(0, slip of Mw 6.0) = sensitivity (event only).
   M6.8 term: MAIN 'T2' = T2 relaxation (Burgers, steady eta 1e19, CME-corrected S1-window rates) at the fitted amplitude
   (a_near 0.587) with a prior on its change (0.5 x amplitude); variant 'S0' = S5 (S0 log at the S1 amplitude + prior).
   Review M1: the T2 data transform (+ S1 S0-log x amp1 - T2 x A) is applied to REAL data only; synthetic histories carry a
   physical relaxation (T2 shape, true amplitude 0.46 / 0.587 / 0.76) as S1 processing leaves it (true T2 - amp1 x S0 log) and
   then go through the same transform (relaxation trade-off test).
   Nulls per configuration (review M4): the s1 (pre + post shifted together) and s2 episode columns at random quiet dates and at
   the same calendar date in quiet years (symmetric 30-d margin around tested dates), leave-one-out within 30 km of the patch,
   for both M6.8 variants (free prior); moment-prior rows have no null (NaN).
B. SHORT WINDOWS (single-window inversions, Epoch I operator, s1 / s2 free): TESTS below (precursory 2013-11-23..01-27, pre-swarm
   01-27..03-10, 3 months from 01-27 / 03-02 / 03-10 / 2015-12-19, 2- and 6-month windows over each swarm). Window velocities
   from S1 refits of each tiling (stage refit). M6.8 term variants: 'S0' (S0 log at the S1 amplitude, removed in the refit),
   'T2' (refit without it, minus T2 x 0.587), 'T2_0.46' and 'T2_0.76' (T2 amplitude range of the T2 fits; review).
   SEASON CORRECTION (review M3, as S5): statistic = event - mean of the same-season windows (runs); same-season null = each
   same-season value minus the mean of the others; random-date null = each quiet run minus the mean of ITS same-season set
   (periodic tilings) or minus the overall mean (the non-periodic 42-d / 65-d tilings of the precursory / pre-swarm tests: their
   spread includes the seasonal cycle -> conservative). sigma_c = sqrt(sigma^2 + var(same-season) / n).
DETECTION (pre-registered): |c / sigma_c| > 2 AND |c| beyond the 95 % of the corrected random-date null AND beyond EVERY corrected
   same-season value AND leave-one-out within 30 km of the patch keeps the sign with |z| > 1.5. Otherwise BOUND: slip
   |c| + 1.645 sigma_eff (sigma_eff = max(sigma_c, sd of the corrected random-date null)); reported as slip (mm), Mw on the patch
   area (s1 ~12 km2: Mw 6.0 = 3.5 m slip) and, for scale only, the Mw if that slip covered 100 km2 (not an inversion).
SYNTHETIC RECOVERY (stage synth; the real stage refuses without it; review M5: the SAME rule incl. same-season and leave-one-out):
   episodes Mw 5.4-6.6 (0.1 steps) over the event span: (i) added to every corrected random-date run (real noise), (ii)
   parametric draws at the event windows (+ the same-season correction noise); null injection -> false-positive rate; Mw90.
   History: parametric noise + episodes + relaxation (above).
Stages: refit (S1 refits of the tilings; reads raw series), t2 (T2 window rates per tiling), synth, real. --fake-data: real-stage
   code path (s1_post Mw 6.2 + parametric noise; history fake data carry the T2 relaxation at 0.587 like real S1 output).
Outputs: data/sci/ferndale_slip/s6_* (smoke / fake subfolders), figures/ffslip_s6_*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s6_swarms.py --stage refit|t2|synth|real [--smoke] [--fake-data] [--procs 4] [--nreal 100]
"""
import os
import sys
import json
import time
import copy
import zlib
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
import scipy.linalg as sla                                               # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)
import sci_ffslip_hist as H                                              # noqa: E402
import sci_ffslip_s3_state as S3                                         # noqa: E402
import sci_ffslip_s5_history as S5                                       # noqa: E402  (reviewed S5 machinery)

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
LAM, DAMP, U_FACTOR, TAU, NET_RADIUS = S5.LAM, S5.DAMP, S5.U_FACTOR, S5.TAU_MAIN, S5.NET_RADIUS
MU = 30e9
SWARMS = {'s1': dict(label='2014 Fortuna swarm', onset='2014-01-27', catalogue_onset='2014-03-02'),
          's2': dict(label='2015-16 swarm', onset='2015-12-19')}
T_M68 = '2014-03-10'
S1_END, S1_END_CAT = '2014-11-24', '2014-08-29'
EPISODES = {'s1_pre': ('s1', '2014-01-27', T_M68), 's1_post': ('s1', T_M68, S1_END), 's2': ('s2', '2015-12-19', '2016-03-28')}
EPI_SENS = {'s1 end 2014-08-29 (catalogue onset + 180 d)': {'s1_pre': EPISODES['s1_pre'], 's1_post': ('s1', T_M68, S1_END_CAT), 's2': EPISODES['s2']},
            's1 one episode from the catalogue onset 2014-03-02': {'s1_catalogue': ('s1', '2014-03-02', S1_END), 's2': EPISODES['s2']}}
GROUPS = {'s1': ('s1_pre', 's1_post'), 's2': ('s2',)}
SPLIT_ONLY = ('s1_pre', 's1_post')              # history: no detection for the split parts (r ~ -0.8 in the 1-yr windows); use s1_sum                    # episodes shifted together for the history nulls
TILINGS = {'two': ('S1', 'two'), 'half': ('S1', 'half'), 'q3_s1': ('step', '2014-01-27', 3), 'q3_s1cat': ('step', '2014-03-02', 3),
           'q3_post': ('step', T_M68, 3), 'q3_s2': ('step', '2015-12-19', 3), 'yr_pre': ('annual', ('11-23', '01-27', '03-10')),
           'c42': ('days', '2014-01-27', 42), 'c65': ('days', '2013-11-23', 65)}
NONE_MODE = ('two', 'half', 'q3_s1', 'q3_s1cat', 'q3_post', 'q3_s2')          # tilings that also get a 'none' refit (T2 variants)
T2V = ('T2', 'S0', 'T2_0.46', 'T2_0.76')
TESTS = [('s1 precursory 2013-11-23..2014-01-27', 's1', 'yr_pre', '2013-11-23', None, 'c65', ('S0',)),
         ('s1 pre-M6.8 2014-01-27..03-10', 's1', 'yr_pre', '2014-01-27', None, 'c42', ('S0',)),
         ('s1 post-M6.8 3 months from 03-10', 's1', 'q3_post', T_M68, None, 'q3_post', T2V),
         ('s1 3 months from the onset 01-27', 's1', 'q3_s1', '2014-01-27', None, 'q3_s1', T2V),
         ('s1 3 months from the catalogue onset 03-02', 's1', 'q3_s1cat', '2014-03-02', None, 'q3_s1cat', T2V),
         ('s1 2-month windows over the swarm', 's1', 'two', None, ('2014-01-27', S1_END), 'two', T2V),
         ('s1 6-month windows over the swarm', 's1', 'half', None, ('2014-01-27', S1_END), 'half', T2V),
         ('s2 3 months from the onset 12-19', 's2', 'q3_s2', '2015-12-19', None, 'q3_s2', ('S0', 'T2')),
         ('s2 2-month windows over the swarm', 's2', 'two', None, ('2015-12-19', '2016-03-28'), 'two', ('S0', 'T2')),
         ('s2 6-month windows over the swarm', 's2', 'half', None, ('2015-12-19', '2016-03-28'), 'half', ('S0', 'T2'))]
OTHER_AGENT = ('reviewed onset re-check (NOTES 2026-12-03, other agent; not redone): GNSS network-median westward ramp ~23 Nov 2013 -> '
               '~21 Jan 2014, E -0.83 mm (0/10 other years as large, p <~ 0.09), ends before / within the onset week; pre-swarm phase '
               '2014-01-27..03-01: no fault or deep slip (p 0.37 / 0.46), detection Mw 5.6 (slip done by 27 Jan) to ~5.8 (spread '
               'through P1); swarm seismic moment ~Mw 3.5')
T2_MODEL, T2_FITSET = ('B', 19.0), 'a_near'
T2_TRUE = (0.46, None, 0.76)                    # synthetic relaxation amplitudes (None = the fitted amplitude)
EPI_PRIOR_MW = 6.0
FREE_SIG_MM = 1e5                               # 'free' episode: N(0, 100 m) - numerically regular when two null-date episodes share windows
MW_GRID = tuple(np.round(np.arange(5.4, 6.61, 0.1), 1))
MW_HIST = (5.4, 5.7, 6.0, 6.3, 6.6)
AREA_SCALE = 100.0
LOO_KM = 30.0
SURF_IDX = {'b_near': 0, 'c_near': 1, 'NminusS': 2, 's1': 6, 's2': 7}
CTX = {}



class A:
    def __init__(self, smoke):
        self.smoke = smoke


# ======================================================================== windows
def finish_windows(e):
    e = sorted({d for d in e if S1.D0 <= d <= S1.D1} | {S1.D0, S1.D1})
    W = pd.DataFrame(dict(t0=e[:-1], t1=e[1:])); W['mjd0'] = [S1.mjd(t) for t in W.t0]; W['mjd1'] = [S1.mjd(t) for t in W.t1]
    for k, (d, fr, _, _) in S1.QK.items():
        W.loc[W.t0 == pd.Timestamp(d), 'mjd0'] += 1; W.loc[W.t1 == pd.Timestamp(d), 'mjd1'] += 1
    W['L_yr'] = (W.mjd1 - W.mjd0) / 365.25; W['label'] = [f'{a:%Y-%m-%d}..{b:%Y-%m-%d}' for a, b in zip(W.t0, W.t1)]
    W['epoch'] = np.where(W.t0 >= pd.Timestamp('2022-12-20'), 'II', 'I')
    W['touches_tested'] = [any(a - pd.Timedelta('30D') <= pd.Timestamp(d) <= b + pd.Timedelta('30D') for d in S1.TESTED_NULL) for a, b in zip(W.t0, W.t1)]
    return W


def tiling_windows(name):
    kind, *p = TILINGS[name]
    if kind == 'S1':
        return S1.window_edges(kind=p[0])
    if kind == 'step':
        a = pd.Timestamp(p[0]); return finish_windows([a + pd.DateOffset(months=p[1] * i) for i in range(-80, 80)])
    if kind == 'days':
        a = pd.Timestamp(p[0]); return finish_windows([a + pd.Timedelta(days=p[1] * i) for i in range(-60, 60)])
    return finish_windows([pd.Timestamp(f'{y - (1 if md.startswith("11") or md.startswith("12") else 0)}-{md}') for y in range(2008, 2026) for md in p[0]])


def overlap_days(t0, t1, a0, a1):
    return max(0.0, (min(t1, a1) - max(t0, a0)).total_seconds() / 86400.0)


def event_windows(W, start, span):
    if start is not None:
        return [k for k in range(len(W)) if W.t0[k] == pd.Timestamp(start)]
    o, e = map(pd.Timestamp, span); return [k for k in range(len(W)) if W.epoch[k] == 'I' and W.t0[k] < e and W.t1[k] > o]


def quiet_windows(W, Lnom):
    return [k for k in range(len(W)) if W.epoch[k] == 'I' and not W.touches_tested[k] and abs(W.L_yr[k] - Lnom) < 0.05
            and any(W.t0[k] >= a0 and W.t1[k] <= b0 for a0, b0 in S1.QUIET)]


def runs_of(ks, n):
    return [ks[i:i + n] for i in range(len(ks) - n + 1) if ks[i + n - 1] - ks[i] == n - 1]


def same_season(W, run, t_event, tol=30):
    d = abs(W.t0[run[0]].day_of_year - pd.Timestamp(t_event).day_of_year); return min(d, 365 - d) <= tol


# ======================================================================== inputs
def load(a):
    I = S5.load(S5.A(a.smoke)); geo, gr = I['geo'], I['gr']
    st_ref, v_ref, Le, cover, full = S3.secular(I, 'W0', TAU)
    keep = [s for s in st_ref if I['dtr'][I['pos'][s]] <= NET_RADIUS]; pos = {s: i for i, s in enumerate(st_ref)}
    I['keep'] = keep; I['vref'] = {s: v_ref[pos[s]] for s in keep}
    ks = I['span_k']['W0']; L = I['W'].L_yr.values; ia = np.array([I['pos'][s] for s in keep])
    Sg = np.stack([S5.window_sigma(I, keep, k) for k in ks], 1)                                      # (nkeep, nref, 3)
    Wt = np.array([[[(L[k] / L[cover[(s, c)]].sum()) if k in cover.get((s, c), []) else 0.0 for c in H.COMP] for k in ks] for s in keep])
    I['Cref'] = [((Wt[:, :, c] * Sg[:, :, c]) @ (Wt[:, :, c] * Sg[:, :, c]).T) * I['corr_kind']['1yr'].R(H.COMP[c], ia) for c in range(3)]
    I['kpos'] = {s: i for i, s in enumerate(keep)}
    I['G_sw'] = {nm: gr[f'G_{nm}'][:, :, 0, 0].astype(float) for nm in ('s1', 's2')}
    I['area'], I['cen'] = {}, {}
    for nm in ('s1', 's2'):
        x, y, z, Ar = H.tri_geom(geo[f'{nm}_tris']); I['area'][nm] = float(Ar.sum()); I['cen'][nm] = (float((x * Ar).sum() / Ar.sum()), float((y * Ar).sum() / Ar.sum()))
    I['sxy'] = np.c_[gr['sta_x'], gr['sta_y']]
    fz = f'{OUT0}/s2014_visco_fits.csv'
    I['t2_amp'] = float(pd.read_csv(fz).query("model == @T2_MODEL[0] and log10_eta == @T2_MODEL[1] and fitset == @T2_FITSET").A.values[0]) if os.path.exists(fz) else np.nan
    return I


def mw_of(I, nm, slip_mm):
    M0 = MU * I['area'][nm] * 1e6 * np.abs(slip_mm) * 1e-3
    return np.where(M0 > 0, (np.log10(np.maximum(M0, 1.0)) - 9.1) / 1.5, np.nan)


def slip_of_mw(I, nm, mw):
    return 10 ** (1.5 * mw + 9.1) / (MU * I['area'][nm] * 1e6) * 1e3


def near_patch(I, nm, stas):
    xc, yc = I['cen'][nm]; return [s for s in stas if np.hypot(*(I['sxy'][I['pos'][s]] - (xc, yc))) <= LOO_KM]


# ======================================================================== stage: refits of the tilings
def refit_stage(a, out):
    opt = S1.options((['--smoke'] if a.smoke else []) + ['--tau', '300', '--procs', str(a.procs)])
    near, far = S1.station_lists(a.smoke); meta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    P = pd.read_csv(f'{OUT0}/smoke/s0_quake_patterns.csv' if a.smoke else f'{OUT0}/s0_quake_patterns.csv')
    t0 = time.time(); cmes, used = S1.common_mode(far, meta, None, a.procs); cme = S1.cme_choice(cmes, opt.cme)
    AM = json.load(open(f'{OUT0}/s1_network_amplitudes.json'))['amp_by_tau']['300']; cols = S1.net_columns(opt)
    for name in TILINGS:
        W = tiling_windows(name); W.to_csv(f'{out}/s6_windows_{name}.csv', index=False); D0 = S1.prepare(near, W, cme, opt, meta)
        for mode in (('S0', 'none') if name in NONE_MODE else ('S0',)):
            fn = f'{out}/s6_tiling_{name}_{mode}.csv'; s4 = f'{out}/s4_twomonth_velocities.csv'
            if name == 'two' and mode == 'S0' and os.path.exists(s4):            # identical settings (S4 stage twomonth)
                pd.read_csv(s4).to_csv(fn, index=False); continue
            amp = np.array([0.0 if (mode == 'none' and c[0] == 'post_q2014') else AM.get(c[0], 0.0) for c in cols])
            res, _, _ = S1.fit_network(copy.deepcopy(D0), P, cols, 300.0, fixed_amp=amp); S1.window_table(res, W, 'near').to_csv(fn, index=False)
        print(f'refit {name}: {len(W)} windows, {time.time() - t0:.0f} s', flush=True)


# ======================================================================== stage: T2 relaxation predicted on the tilings
def t2_stage(a, out):
    import sci_ffslip_2014_visco as V2                                     # T2 (other script, imported read-only)
    S = V2.stations(); PR = V2.Pred(S); FD = V2.far_designs(S); m, le = T2_MODEL; eta = 10 ** le; keep = set(S1.station_lists(a.smoke)[0])
    for name in NONE_MODE:
        W = tiling_windows(name); V = np.array([PR.vel(m, eta, w.t0, w.t1, extend=True) for _, w in W.iterrows()])
        Vc = V - V2.cme_windows(PR, m, eta, FD, W)[:, None, :]; rows = []
        for i, s in enumerate(S.sta):
            if s in keep:
                rows += [dict(sta=s, k=k, vE=Vc[k, i, 0], vN=Vc[k, i, 1], vU=Vc[k, i, 2]) for k in range(len(W))]
        pd.DataFrame(rows).to_csv(f'{out}/s6_t2_{name}.csv.gz', index=False); print(f'T2 {m} 1e{le:g} on {name}: done', flush=True)


# ======================================================================== short-window machinery
class OpFull(H.Operator):
    """hist.Operator with a full data covariance (window per-kind parametric part + propagated W0 reference part); light: keeps H
    (npar x nd) and Ct only, noise sigmas of functionals from (F H) Ct (F H)'"""

    def __init__(self, P, sta_idx, sig, cov_full):
        self.P = P; self.sta_idx = np.asarray(sta_idx); self.comps = (0, 1, 2); self.bounds = None
        self.sel, self.Ct, W = H.data_cov(sig, self.comps, None, self.sta_idx, U_FACTOR, cov_full=cov_full)
        Gd = P.G[self.sta_idx][:, [0, 1, 2], :][self.sel]; A = W @ Gd; Rg = P.reg(LAM, 1.0, 1e-4, DAMP)
        N = A.T @ A + (Rg.T @ Rg).toarray(); self.H = sla.cho_solve(sla.cho_factor(N, lower=True), A.T @ W)
        self.R = None; self.nd = Gd.shape[0]

    def fsig(self, F, kind='noise'):
        FH = np.atleast_2d(F) @ self.H; C = FH @ self.Ct @ FH.T; s = np.sqrt(np.clip(np.diag(C), 0, None)); sd = np.where(s > 0, s, np.nan)
        return s, C / sd[:, None] / sd[None, :]


def t2_amp_of(I, variant):
    return I['t2_amp'] if variant == 'T2' else float(variant.split('_')[1])


def tables(I, out, name, variant, fake=None):
    """{k: DataFrame(index sta, columns E N U)} of a tiling; 'S0' or a T2 variant (= 'none' refit - amplitude x T2 window rates)"""
    if fake is not None:
        return fake[name]
    key = (out, name, variant)
    if key in CTX.setdefault('tables', {}):
        return CTX['tables'][key]
    T = pd.read_csv(f'{out}/s6_tiling_{name}_{"S0" if variant == "S0" else "none"}.csv'); T = T[(T.coverage == 'ok')]
    g = {k: d.pivot_table(index='sta', columns='comp', values='v').reindex(columns=list(H.COMP)) for k, d in T.groupby('k')}
    if variant != 'S0':
        t2 = pd.read_csv(f'{out}/s6_t2_{name}.csv.gz').set_index(['k', 'sta']); A = t2_amp_of(I, variant); ks = set(t2.index.get_level_values(0))
        for k in g:
            assert k in ks, f'T2 table {name}: window {k} missing'
            sub = t2.loc[k]; miss = [s for s in g[k].index if s in I['keep'] and s not in sub.index]
            assert not miss, f'T2 table {name} window {k}: stations missing {miss}'
            g[k] = g[k] - A * sub.reindex(g[k].index)[['vE', 'vN', 'vU']].fillna(0.0).values
    CTX['tables'][key] = g; return g


def window_problem(I, g, L, drop=()):
    st = [s for s in I['keep'] if s in g.index and s not in drop and np.all(np.isfinite(g.loc[s].values))]
    if len(st) < 4:
        return None
    kind = H.noise_kind(L); ii = np.array([I['pos'][s] for s in st]); kp = np.array([I['kpos'][s] for s in st]); n = len(st)
    sig = np.array([[float(S1.sig_dv(L, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) * I['a_kind'][(kind, c)] for c in H.COMP] for s in st])
    C = np.zeros((3 * n, 3 * n))
    for c in range(3):
        R = I['corr_kind'][kind].R(H.COMP[c], ii); C[c::3, c::3] = np.outer(sig[:, c], sig[:, c]) * R + I['Cref'][c][np.ix_(kp, kp)]
    d = np.array([g.loc[s].values - I['vref'][s] for s in st])
    return dict(sta=st, ii=ii, sig=sig, C=C, d=d, L=L, kind=kind)


def operator(I, wp, P=None, tag='e1'):
    key = (tag, tuple(wp['sta']), wp['kind'], round(wp['L'], 4))
    if key not in CTX.setdefault('ops', {}):
        if len(CTX['ops']) > 1500:
            CTX['ops'].clear()
        CTX['ops'][key] = OpFull(I['Ps'][1] if P is None else P, wp['ii'], wp['sig'], wp['C'])
    return CTX['ops'][key]


def wstats(I, op, d):
    """d (n, 3) or (nreal, n, 3) -> values (5,) / (5, nreal) and noise sigmas (5,): s1, s2 (mm/yr), c_near, b_near, NminusS"""
    F = I['F'][1][[SURF_IDX[s] for s in ('s1', 's2', 'c_near', 'b_near', 'NminusS')]]; m = op.solve(d)
    return F @ m, op.fsig(F, 'noise')[0]


def run_value(I, W, g, run, j, drop=(), add=None, noise=None):
    """slip on patch j summed over a run of windows (rate x L, mm) and its parametric sigma (windows independent: descriptive; the
    empirical nulls carry the window correlation). add: per-window (nsta_all, 3) synthetic rates; noise: per-window
    (nreal, n_full, 3) draws on the FULL station set of each window (rows of dropped stations removed here) -> values (nreal,)"""
    v = 0.0; s2 = 0.0
    for i, k in enumerate(run):
        if k not in g:
            return np.nan, np.nan
        key = ('wp', id(g), k, drop)
        wp = CTX.setdefault('wps', {}).get(key)
        if wp is None:
            wp = window_problem(I, g[k], W.L_yr[k], drop)
            if len(CTX['wps']) > 4000:
                CTX['wps'].clear()
            CTX['wps'][key] = wp
        if wp is None:
            return np.nan, np.nan
        op = operator(I, wp); d = wp['d'] + (add[i][wp['ii']] if add is not None else 0.0)
        if noise is not None:
            full = [s for s in I['keep'] if s in g[k].index and np.all(np.isfinite(g[k].loc[s].values))]
            keep_rows = [full.index(s) for s in wp['sta']]; d = d[None] + noise[i][:, keep_rows]
        vv, ss = wstats(I, op, d); v = v + vv[j] * W.L_yr[k]; s2 += (ss[j] * W.L_yr[k]) ** 2
    return v, float(np.sqrt(s2))


# ======================================================================== season-corrected statistics (review M3)
def test_setup(I, out, test, variant):
    name, nm, til, start, span, rtil, variants = test
    W = tiling_windows(til); ev = event_windows(W, start, span)
    if not ev:
        return None
    Lnom = float(np.median(W.L_yr[ev])); g = tables(I, out, til, variant, CTX.get('fake_tab'))
    ss = [r for r in runs_of(quiet_windows(W, Lnom), len(ev)) if same_season(W, r, W.t0[ev[0]])]
    Wr = tiling_windows(rtil); gr_ = g if rtil == til else tables(I, out, rtil, variant, CTX.get('fake_tab'))
    rr = runs_of(quiet_windows(Wr, Lnom), len(ev)); j = ('s1', 's2').index(nm)
    T = dict(W=W, g=g, ev=ev, ss=ss, Wr=Wr, gr=gr_, rr=rr, j=j, nm=nm, periodic=rtil == til)
    T['v_ss'] = {tuple(r): run_value(I, W, g, r, j) for r in ss}; T['v_ss'] = {r: v for r, v in T['v_ss'].items() if np.isfinite(v[0])}
    T['v_rr'] = {tuple(r): run_value(I, Wr, gr_, r, j) for r in rr}; T['v_rr'] = {r: v for r, v in T['v_rr'].items() if np.isfinite(v[0])}
    vs = np.array([v[0] for v in T['v_ss'].values()]); T['m_ss'] = float(vs.mean()) if len(vs) else 0.0
    T['var_ss_n'] = float(vs.var(ddof=1) / len(vs)) if len(vs) > 1 else 0.0; T['n_ss'] = len(vs)
    T['c_ss'] = np.array([v - (vs.sum() - v) / (len(vs) - 1) for v in vs]) if len(vs) > 1 else np.array([])
    T['m_r'] = {}                                                          # correction of each random-date run
    allr = np.array([v[0] for v in T['v_rr'].values()])
    for r, (v, s) in T['v_rr'].items():
        if T['periodic']:
            peers = [T['v_rr'][q][0] for q in T['v_rr'] if q != r and same_season(Wr, list(q), Wr.t0[r[0]])]
            if len(peers) >= 2:
                T['m_r'][r] = float(np.mean(peers))
        else:
            T['m_r'][r] = float(allr.mean())
    T['c_rr'] = np.array([T['v_rr'][r][0] - m for r, m in T['m_r'].items()])
    T['q95'] = float(np.quantile(np.abs(T['c_rr']), 0.95)) if len(T['c_rr']) else np.nan
    T['ssmax'] = float(np.max(np.abs(T['c_ss']))) if len(T['c_ss']) else np.nan
    T['near'] = near_patch(I, nm, sorted(set(I['keep'])))
    return T


def decide(T, c, sc, loo):
    """the pre-registered rule; c, sc: season-corrected value / sigma; loo: list of (c_d, sc_d)"""
    ok_loo = bool(len(loo)) and all(np.sign(cd) == np.sign(c) and abs(cd / sd) > 1.5 for cd, sd in loo)
    return bool(abs(c / sc) > 2 and np.isfinite(T['q95']) and abs(c) > T['q95'] and np.isfinite(T['ssmax']) and abs(c) > T['ssmax'] and ok_loo)


def same_season_mean(I, T, drop):
    vs = [run_value(I, T['W'], T['g'], list(r), T['j'], drop=drop)[0] for r in T['v_ss']]; vs = [v for v in vs if np.isfinite(v)]
    return (float(np.mean(vs)), float(np.var(vs, ddof=1) / len(vs))) if len(vs) > 1 else (0.0, 0.0)


def synth_window_rates(I, nm, W, run, a0, a1, slip):
    dur = (a1 - a0).days; return [I['G_sw'][nm] * slip * overlap_days(W.t0[k], W.t1[k], a0, a1) / dur / W.L_yr[k] for k in run]


def short_synth(I, a, T, test, variant, rng):
    """real-noise (every corrected random-date run) and parametric injections, SAME rule as the real stage (review M5)"""
    name, nm = test[0], test[1]; W = T['W']; ev = T['ev']; rows = []
    a0, a1 = (W.t0[ev[0]], W.t1[ev[-1]]) if test[3] is not None else tuple(map(pd.Timestamp, test[4]))
    unit = synth_window_rates(I, nm, W, ev, a0, a1, 1.0)
    # real noise: the quiet run's own data + the event-timed signal (the run's windows take the event windows' signal in order)
    base = {}
    for r, m in T['m_r'].items():
        v0, s0 = T['v_rr'][r]; sc = np.sqrt(s0 ** 2 + T['var_ss_n']); lo = []
        for st_ in T['near']:
            vd, sd = run_value(I, T['Wr'], T['gr'], list(r), T['j'], drop=(st_,))
            if np.isfinite(vd):
                lo.append((st_, vd, sd))
        base[r] = (v0, sc, m, lo)
    Gv = {}                                                                # response of the statistic to the unit signal (linear)
    for r in base:
        Gv[r] = run_value(I, T['Wr'], T['gr'], list(r), T['j'], add=unit)[0] - base[r][0]
        Gv[(r, 'loo')] = [run_value(I, T['Wr'], T['gr'], list(r), T['j'], drop=(st_,), add=unit)[0] - vd for st_, vd, sd in base[r][3]]
    # parametric: draws at the event windows (full station sets) + the correction noise
    nr = a.nreal; draws = []
    for k in ev:
        wp = window_problem(I, T['g'][k], W.L_yr[k]) if k in T['g'] else None
        if wp is None:
            draws = None; break
        Lc = np.linalg.cholesky(wp['C'] + 1e-9 * np.eye(len(wp['C']))); draws.append((Lc @ rng.standard_normal((len(wp['C']), nr))).T.reshape(nr, -1, 3))
    if draws is not None:
        gz = {k: (T['g'][k] * 0.0 + np.array([I['vref'].get(s, np.zeros(3)) for s in T['g'][k].index])) for k in ev}   # zero change
        p0, ps = run_value(I, W, gz, ev, T['j'], noise=draws); pu = run_value(I, W, gz, ev, T['j'], add=unit)[0]
        pl = [(run_value(I, W, gz, ev, T['j'], drop=(st_,), noise=draws), run_value(I, W, gz, ev, T['j'], drop=(st_,), add=unit)[0]) for st_ in T['near']]
        pl = [(x, u) for x, u in pl if np.all(np.isfinite(x[0]))]
        corr_noise = rng.standard_normal(nr) * np.sqrt(T['var_ss_n']); psc = np.sqrt(ps ** 2 + T['var_ss_n'])
    for mw in (0.0,) + MW_GRID:
        slip = slip_of_mw(I, nm, mw) if mw > 0 else 0.0; det = []
        for r, (v0, sc, m, lo) in base.items():
            c = v0 + slip * Gv[r] - m; loo = [(vd + slip * gl - m, sd) for (st_, vd, sd), gl in zip(lo, Gv[(r, 'loo')])]
            det.append(decide(T, c, sc, [(cd, np.sqrt(sd ** 2 + T['var_ss_n'])) for cd, sd in loo]))
        rows.append(dict(test=name, swarm=nm, variant=variant, noise='real quiet windows', Mw=mw, slip_mm=slip, n=len(det), detect=float(np.mean(det)) if det else np.nan))
        if draws is not None:
            c = p0 + slip * pu - corr_noise; dd = []
            for i in range(nr):
                loo = [(x[0][i] + slip * u - corr_noise[i], np.sqrt(x[1] ** 2 + T['var_ss_n'])) for x, u in pl]
                dd.append(decide(T, c[i], psc, loo))
            rows.append(dict(test=name, swarm=nm, variant=variant, noise='parametric', Mw=mw, slip_mm=slip, n=nr, detect=float(np.mean(dd))))
    return rows


def short_nulls_rows(T, test, variant):
    out = [dict(test=test[0], swarm=test[1], variant=variant, null='same-season', first=T['W'].label[r[0]], value=T['v_ss'][r][0], corrected=c)
           for r, c in zip(T['v_ss'], T['c_ss'])] if len(T['c_ss']) else []
    out += [dict(test=test[0], swarm=test[1], variant=variant, null='random-date', first=T['Wr'].label[r[0]], value=T['v_rr'][r][0], corrected=T['v_rr'][r][0] - m)
            for r, m in T['m_r'].items()]
    return out


def short_event(I, T, test, variant):
    v, s = run_value(I, T['W'], T['g'], T['ev'], T['j'])
    if not np.isfinite(v):
        return None
    c = v - T['m_ss']; sc = np.sqrt(s ** 2 + T['var_ss_n']); loo = []
    for st_ in T['near']:
        vd, sd = run_value(I, T['W'], T['g'], T['ev'], T['j'], drop=(st_,))
        if np.isfinite(vd):
            md, vn = same_season_mean(I, T, (st_,)); loo.append((vd - md, np.sqrt(sd ** 2 + vn)))
    det = decide(T, c, sc, loo); seff = max(sc, float(np.std(T['c_rr'])) if len(T['c_rr']) else 0.0); b = abs(c) + 1.645 * seff
    return dict(test=test[0], swarm=test[1], variant=variant, main=variant == test[6][0], windows=' '.join(T['W'].label[k] for k in T['ev']),
                slip_raw_mm=v, same_season_mean=T['m_ss'], n_same_season=T['n_ss'], slip_corrected_mm=c, sig_corrected_mm=sc, z=c / sc,
                n_random=len(T['c_rr']), null95_abs=T['q95'], p_random_date=float((1 + np.sum(np.abs(T['c_rr']) >= abs(c))) / (1 + len(T['c_rr']))),
                same_season_max_abs=T['ssmax'], loo_n=len(loo), loo_min_absz=min([abs(x[0] / x[1]) for x in loo]) if loo else np.nan,
                loo_sign_kept=bool(loo) and all(np.sign(x[0]) == np.sign(c) for x in loo), detected=det,
                slip95_bound_mm=np.nan if det else b, Mw95_patch=np.nan if det else float(mw_of(I, test[1], b)),
                Mw95_if_100km2=np.nan if det else float(mw_area(b, AREA_SCALE)))


def mw_area(slip_mm, area_km2):
    M0 = MU * area_km2 * 1e6 * abs(slip_mm) * 1e-3; return (np.log10(M0) - 9.1) / 1.5 if M0 > 0 else np.nan


def short_job(args):
    """one test x variant: nulls + synthetics (synth) or the event (real)"""
    test, variant, stage, seed = args; I = CTX['I']; a = CTX['a']; out = CTX['out']; rng = np.random.default_rng(seed)
    CTX['ops'] = {}; CTX['wps'] = {}
    T = test_setup(I, out, test, variant)
    if T is None:
        return [], [], None
    if stage == 'synth':
        return short_nulls_rows(T, test, variant), short_synth(I, a, T, test, variant, rng), None
    return [], [], short_event(I, T, test, variant)


# ======================================================================== A: episode terms inside the S5 history
def t2_s1_windows(I):
    if 'T2_S1' not in I:
        P2 = pd.read_csv(f'{OUT0}/s2014_visco_patterns.csv.gz').query("model == @T2_MODEL[0] and log10_eta == @T2_MODEL[1] and set == 'near'")
        T2 = np.full((len(I['W']), len(I['sta_all']), 3), np.nan)
        for r in P2.itertuples():
            if r.sta in I['pos'] and r.k < len(I['W']):
                T2[r.k, I['pos'][r.sta]] = (r.vE_cme, r.vN_cme, r.vU_cme)
        miss = [s for s in I['keep'] if np.isnan(T2[:, I['pos'][s]]).any()]
        assert not miss, f'T2 S1-window rates missing for stations {miss}'
        I['T2_S1'] = np.nan_to_num(T2)
    return I['T2_S1']


def relax_cols(I, wins, aux, X0):
    """per window (nsta_all, 3): S0-log column (S5 q2014 column, already reference-corrected) and the T2 column (T2 window rate
    minus its reference-weighted mean)"""
    T2 = t2_s1_windows(I); S0c, T2c = [], []
    for k, w in enumerate(wins):
        Tk = np.zeros((len(I['sta_all']), 3))
        for s in w['sta']:
            i = I['pos'][s]
            for c, cn in enumerate(H.COMP):
                Tk[i, c] = T2[w['k'], i, c] - sum(wt * T2[l, i, c] for l, wt in aux['wref'][(s, cn)].items())
        S0c.append(X0[k][:, :, 0]); T2c.append(Tk)
    return S0c, T2c


def hist_inputs(I, variant, vel=None, drop=(), relax=None):
    """S5 history data / nuisances. relax (synthetic / fake only): physical T2 relaxation of that amplitude as S1 processing
    leaves it (+ relax x T2 - amp1 x S0 log). variant 'T2': data + amp1 x S0 log - A x T2, nuisance = change of the T2 amplitude
    (prior 0.5 A). Review M1: real data get only the variant transform; synthetic data get the relaxation AND the transform."""
    wins, data, aux = S5.build(I, TAU, 'W0', vel=vel, drop=drop); X0, names, gp = S5.nuisance(I, wins, TAU, aux['wref'])
    if variant == 'S0' and relax is None:
        return wins, data, aux, X0, names, gp
    S0c, T2c = relax_cols(I, wins, aux, X0); amp1 = I['amp_tau'][TAU]; At = I['t2_amp']; data = list(data)
    for k, w in enumerate(wins):
        ii = w['sta_idx']
        if relax is not None:
            data[k] = data[k] + relax * T2c[k][ii] - amp1 * S0c[k][ii]
        if variant == 'T2':
            data[k] = data[k] + amp1 * S0c[k][ii] - At * T2c[k][ii]
    if variant == 'T2':
        return wins, data, aux, [t[:, :, None] for t in T2c], ['d_amp_T2'], np.array([S5.Q2014_REL * At])
    return wins, data, aux, X0, names, gp


def episode_cols(I, wins, aux, eps):
    """eps {label: (patch, start, end)} -> per window (nsta_all, 3, n_eps): episode slip (mm, boxcar) -> window-average velocity
    CHANGE: G (f_k - sum_l wref_l f_l) per station / component (review M2)"""
    W = I['W']; f = {}
    for lab, (nm, t0, t1) in eps.items():
        a0, a1 = pd.Timestamp(t0), pd.Timestamp(t1); dur = (a1 - a0).days
        f[lab] = np.array([overlap_days(W.t0[k], W.t1[k], a0, a1) / dur / W.L_yr[k] for k in range(len(W))])
    out = []
    for w in wins:
        Z = np.zeros((len(I['sta_all']), 3, len(eps)))
        for j, (lab, (nm, t0, t1)) in enumerate(eps.items()):
            for s in w['sta']:
                i = I['pos'][s]
                for c, cn in enumerate(H.COMP):
                    Z[i, c, j] = I['G_sw'][nm][i, c] * (f[lab][w['k']] - sum(wt * f[lab][l] for l, wt in aux['wref'][(s, cn)].items()))
        out.append(Z)
    return out


def all_prior(I, wins):
    """per-window swarm-patch terms prior-constrained in EVERY window (the episode columns carry the swarm slip)"""
    out = []
    for w in wins:
        P = I['Ps'][w['epoch']]; w2 = np.zeros(P.npar)
        for nm in ('s1', 's2'):
            if f'{nm}_ll' in P.sl:
                w2[P.sl[f'{nm}_ll']] = 1.0 / S5.SWARM_SIG ** 2
        out.append((w2, np.zeros(P.npar)))
    return out


def episode_bordered(I, wins, X, gp, aux, eps, prior):
    Xe = [np.concatenate([x, z], 2) for x, z in zip(X, episode_cols(I, wins, aux, eps))]
    sig = [slip_of_mw(I, nm, EPI_PRIOR_MW) if prior == 'moment' else FREE_SIG_MM for nm, _, _ in eps.values()]
    return H.Bordered([I['Ps'][w['epoch']] for w in wins], wins, Xe, LAM, damp=DAMP, u_factor=U_FACTOR, prior=all_prior(I, wins),
                      gprior=np.r_[gp, sig], cross=aux['cross'])


def episode_values(I, B, wins, eps, sol, n0):
    """episode slips (mm) + the s1 sum (s1_pre + s1_post) where both are present; sigmas from the full posterior noise covariance"""
    labs = list(eps); Fm = np.zeros((1, I['Ps'][wins[0]['epoch']].npar)); out = []
    combos = [(lab, [lab]) for lab in labs] + ([('s1_sum', ['s1_pre', 's1_post'])] if {'s1_pre', 's1_post'} <= set(labs) else [])
    for lab, parts in combos:
        Fg = np.zeros((1, B.ng))
        for p_ in parts:
            Fg[0, n0 + labs.index(p_)] = 1.0
        val = float(sum(sol['g'][n0 + labs.index(p_)] for p_ in parts))
        out.append(dict(episode=lab, patch=eps[parts[0]][0], start=eps[parts[0]][1], end=eps[parts[-1]][2], slip_mm=val, sig_mm=float(B.fsig(0, Fm, Fg)[0])))
    return out


def null_groups(n_random):
    """history null episodes: each group (s1 = s1_pre + s1_post shifted together; s2) placed at evenly spaced quiet onsets
    (random-date) and at the same calendar day in quiet years (same-season); the whole group inside a quiet period, with a
    symmetric 30-d margin around every tested date (review nice-to-have)"""
    out = {}
    for gname, labs in GROUPS.items():
        a0 = pd.Timestamp(EPISODES[labs[0]][1]); a1 = pd.Timestamp(EPISODES[labs[-1]][2]); dur = (a1 - a0).days
        ok = (lambda dur_: (lambda t: any(t >= q0 and t + pd.Timedelta(days=dur_) <= q1 for q0, q1 in S1.QUIET)
                            and not any(-30 <= (pd.Timestamp(d) - t).days <= dur_ + 30 for d in S1.TESTED_NULL)))(dur)
        cand = [t for t in pd.date_range('2008-07-01', '2021-01-01', freq='23D') if ok(t)]
        rnd = [cand[i] for i in np.linspace(0, len(cand) - 1, min(n_random, len(cand))).astype(int)] if cand else []
        ss = [t for t in (a0.replace(year=y) for y in range(2008, 2022)) if ok(t)]
        shift = lambda t: {lab: (EPISODES[lab][0], str((pd.Timestamp(EPISODES[lab][1]) + (t - a0)).date()),
                                 str((pd.Timestamp(EPISODES[lab][2]) + (t - a0)).date())) for lab in labs}                # noqa: E731
        out[gname] = dict(rnd=[shift(t) for t in rnd], ss=[shift(t) for t in ss])
    return out


def hist_one(args):
    """one history solve with episode columns: (variant, prior, eps dict, drop, tag) -> episode rows"""
    variant, prior, eps, drop, tag = args; I = CTX['I']
    wins, data, aux, X, names, gp = hist_inputs(I, variant, vel=CTX.get('fake_vel'), drop=drop, relax=CTX.get('fake_relax'))
    B = episode_bordered(I, wins, X, gp, aux, eps, prior); sol = B.solve(data)
    return [dict(variant=variant, prior=prior, drop=' '.join(drop), tag=tag, **e) for e in episode_values(I, B, wins, eps, sol, len(gp))]


def hist_null_jobs(I, variants, smoke):
    jobs = []; NG = null_groups(3 if smoke else 16)
    for v in variants:
        for gname, d in NG.items():
            jobs += [(v, 'free', e, (), f'random-date {gname}') for e in d['rnd']] + [(v, 'free', e, (), f'same-season {gname}') for e in (d['ss'][:2] if smoke else d['ss'])]
    return jobs


def near_all(I, keep, smoke):
    st = sorted(set(near_patch(I, 's1', keep)) | set(near_patch(I, 's2', keep))); return st[:2] if smoke else st


def hist_synth(I, a, rng, HN):
    """S5 history + parametric noise + one episode (Mw grid) + T2 relaxation (true amplitude At; 0.46 / 0.76 for the trade-off
    test), free episodes, both M6.8 variants. The estimate is linear in the data: d = noise + slip x unit episode + relax x T2col
    - amp1 x S0col (S1 processing) [+ amp1 x S0col - At x T2col for the T2 variant (review M1)]. Detection = the real rule:
    |z| > 2, beyond the 95 % random-date null and every same-season null (HN, real data), leave-one-out within 30 km."""
    wins0, _, aux0 = S5.build(I, TAU, 'W0'); S5.CTX['keep'] = aux0['keep']; nr = max(3, a.nreal // 4)
    V = [S5.noise_velocities(I, rng, len(I['W'])) for _ in range(nr)]; W = I['W']; At = I['t2_amp']; amp1 = I['amp_tau'][TAU]
    units = {}
    for lab, (nm, t0, t1) in EPISODES.items():
        a0, a1 = pd.Timestamp(t0), pd.Timestamp(t1); dur = (a1 - a0).days
        units[lab] = np.array([I['G_sw'][nm] * overlap_days(w.t0, w.t1, a0, a1) / dur / w.L_yr for _, w in W.iterrows()])
    drops = [()] + [(s,) for s in near_all(I, aux0['keep'], a.smoke)]; EST = {}
    for var in hist_variants(I):
        for drop in drops:
            wins, _, aux, X, names, gp = hist_inputs(I, var, vel=V[0], drop=drop)
            S0c, T2c = relax_cols(I, wins, aux, S5.nuisance(I, wins, TAU, aux['wref'])[0])
            B = episode_bordered(I, wins, X, gp, aux, EPISODES, 'free'); n0 = len(gp)
            def est(dd):                                                                                   # noqa: E306
                return {e['episode']: (e['slip_mm'], e['sig_mm']) for e in episode_values(I, B, wins, EPISODES, B.solve(dd), n0)}
            EST[(var, drop)] = dict(noise=[est(S5.build(I, TAU, 'W0', vel=v, drop=drop)[1]) for v in V],
                                    unit={lab: est(S5.build(I, TAU, 'W0', vel=units[lab], drop=drop)[1]) for lab in EPISODES},
                                    T2=est([t[w['sta_idx']] for t, w in zip(T2c, wins)]), S0=est([t[w['sta_idx']] for t, w in zip(S0c, wins)]))
    rows = []
    for var in hist_variants(I):
        null = HN[HN.variant == var] if HN is not None and len(HN) else pd.DataFrame(columns=['tag', 'episode', 'slip_mm'])
        for lab in list(EPISODES) + ['s1_sum']:
            patch = 's1' if lab.startswith('s1') else 's2'; near = [s for s in near_patch(I, patch, aux0['keep']) if (var, (s,)) in EST]
            rn = null[null.tag.str.startswith('random') & (null.episode == lab)].slip_mm.values
            sn = null[null.tag.str.startswith('same') & (null.episode == lab)].slip_mm.values
            q95 = np.quantile(np.abs(rn), 0.95) if len(rn) else np.nan; smax = np.max(np.abs(sn)) if len(sn) else np.nan
            injs = ['s1_pre', 's1_post'] if lab == 's1_sum' else [lab]
            for inj in injs:
                for mw in (0.0,) + MW_HIST:
                    if mw == 0 and inj != injs[0]:
                        continue
                    for relax in ((At,) + tuple(x for x in T2_TRUE if x is not None)) if mw == 0 else (At,):
                        slip = slip_of_mw(I, patch, mw) if mw > 0 else 0.0; cT = relax - At if var == 'T2' else relax; cS = 0.0 if var == 'T2' else -amp1
                        def value(drop, i):                                                                # noqa: E306
                            E = EST[(var, drop)]
                            v = E['noise'][i][lab][0] + slip * E['unit'][inj][lab][0] + cT * E['T2'][lab][0] + cS * E['S0'][lab][0]
                            return v, E['noise'][i][lab][1]
                        vals, dz, dfull = [], [], []
                        for i in range(nr):
                            v, s = value((), i); vals.append(v); z = v / s; dz.append(abs(z) > 2)
                            loo = [value((st_,), i) for st_ in near]
                            ok_loo = bool(loo) and all(np.sign(x[0]) == np.sign(v) and abs(x[0] / x[1]) > 1.5 for x in loo)
                            dfull.append(bool(abs(z) > 2 and np.isfinite(q95) and abs(v) > q95 and np.isfinite(smax) and abs(v) > smax and ok_loo))
                        rows.append(dict(episode=lab, injected=inj if mw > 0 else 'none', variant=var, Mw_true=mw, slip_true=slip, relax_true=relax, n=nr,
                                         slip_mean=float(np.mean(vals)), slip_sd=float(np.std(vals)), sig=float(EST[(var, ())]['noise'][0][lab][1]),
                                         detect_z_only=float(np.mean(dz)), detect=np.nan if lab in SPLIT_ONLY else float(np.mean(dfull)),
                                         n_random_null=len(rn), n_same_season_null=len(sn)))
    return pd.DataFrame(rows)


def hist_variants(I):
    ok = os.path.exists(f'{OUT0}/s2014_visco_patterns.csv.gz') and np.isfinite(I['t2_amp'])
    return ('T2', 'S0') if ok else ('S0',)


# ======================================================================== stages
def synth_stage(I, a, out, sfx):
    from multiprocessing import Pool
    have_t2 = all(os.path.exists(f'{out}/s6_t2_{t}.csv.gz') for t in NONE_MODE) or CTX.get('fake_tab') is not None
    jobs = [(t, v, 'synth', zlib.crc32(f'{t[0]}|{v}'.encode())) for t in TESTS for v in t[6] if v == 'S0' or have_t2]
    with Pool(a.procs) as p:
        res = p.map(short_job, jobs)
    NL = pd.DataFrame([r for x in res for r in x[0]]); SYN = pd.DataFrame([r for x in res for r in x[1]])
    NL.to_csv(f'{out}/s6_short_nulls.csv', index=False); SYN.to_csv(f'{out}/s6_synthetic_short.csv', index=False)
    M9 = mw90(SYN); M9.to_csv(f'{out}/s6_synthetic_mw90.csv', index=False)
    with Pool(a.procs) as p:                                               # history nulls (real data; calibration) per M6.8 variant
        HN = pd.DataFrame([r for rr in p.map(hist_one, hist_null_jobs(I, hist_variants(I), a.smoke)) for r in rr])
    HN.to_csv(f'{out}/s6_history_nulls.csv', index=False)
    HD = hist_synth(I, a, np.random.default_rng(zlib.crc32(b's6hist')), HN); HD.to_csv(f'{out}/s6_synthetic_history_summary.csv', index=False)
    fig_synth(SYN, HD, f'{FIG}/ffslip_s6_synthetic{sfx}.png')
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print('S6 SYNTHETIC: short windows, detection fraction vs Mw (the real rule incl. season correction, same-season and leave-one-out):\n'
          + SYN.pivot_table(index=['test', 'variant', 'noise'], columns='Mw', values='detect').round(2).to_string())
    print('Mw90 (90 % detection):\n' + M9.round(2).to_string(index=False))
    print('history episodes (free; parametric noise + T2 relaxation; detect = real rule, detect_z_only = |z| > 2):\n' + HD.round(2).to_string(index=False), flush=True)


def mw90(df):
    out = []
    for key, g in df[df.Mw > 0].groupby(['test', 'variant', 'noise']):
        g = g.sort_values('Mw'); x, y = g.Mw.values, g.detect.values; hit = np.flatnonzero(y >= 0.9)
        m = np.nan if not len(hit) else (x[0] if hit[0] == 0 else float(np.interp(0.9, y[hit[0] - 1:hit[0] + 1], x[hit[0] - 1:hit[0] + 1])))
        fp = df[(df.Mw == 0) & (df.test == key[0]) & (df.variant == key[1]) & (df.noise == key[2])].detect
        out.append(dict(zip(['test', 'variant', 'noise'], key), Mw90=m, false_positive=float(fp.iloc[0]) if len(fp) else np.nan))
    return pd.DataFrame(out)


def real_stage(I, a, out, sfx):
    from multiprocessing import Pool
    need = [f'{out}/s6_synthetic_short.csv', f'{out}/s6_synthetic_history_summary.csv', f'{out}/s6_short_nulls.csv', f'{out}/s6_history_nulls.csv']
    if not all(os.path.exists(f) for f in need):
        raise SystemExit(f'S6 real stage refused: run the synthetic stage first (missing {[f for f in need if not os.path.exists(f)]})')
    M9 = pd.read_csv(f'{out}/s6_synthetic_mw90.csv'); HD = pd.read_csv(f'{out}/s6_synthetic_history_summary.csv'); HN = pd.read_csv(f'{out}/s6_history_nulls.csv')
    if a.fake_data:
        print('FAKE DATA: s1_post Mw 6.2 (2014-03-10..11-24) + parametric noise; history fake data carry the T2 relaxation at the fitted amplitude', flush=True)
    have_t2 = all(os.path.exists(f'{out}/s6_t2_{t}.csv.gz') for t in NONE_MODE) or CTX.get('fake_tab') is not None
    jobs = [(t, v, 'real', 0) for t in TESTS for v in t[6] if v == 'S0' or have_t2]
    with Pool(a.procs) as p:
        EV = pd.DataFrame([x[2] for x in p.map(short_job, jobs) if x[2] is not None])
    EV.to_csv(f'{out}/s6_short_events.csv', index=False)
    hv = hist_variants(I); jobs = [(v, pr, EPISODES, (), 'event') for v in hv for pr in ('free', 'moment')]
    jobs += [(hv[0], 'free', e, (), f'event, {k}') for k, e in EPI_SENS.items()]
    wins0, _, aux0 = S5.build(I, TAU, 'W0'); jobs += [(v, 'free', EPISODES, (s_,), 'LOO') for v in hv for s_ in near_all(I, aux0['keep'], a.smoke)]
    with Pool(a.procs) as p:
        HE = pd.DataFrame([r for rr in p.map(hist_one, jobs) for r in rr])
    HE['z'] = HE.slip_mm / HE.sig_mm; rows = []
    for _, e in HE[HE.tag.str.startswith('event')].iterrows():
        base = e.tag == 'event' and e.prior == 'free' and e.episode not in SPLIT_ONLY   # nulls / LOO: free main configurations; s1 split: sum only
        sel = (HN.variant == e.variant) & (HN.episode == e.episode); rn = HN[sel & HN.tag.str.startswith('random')].slip_mm.values
        sn = HN[sel & HN.tag.str.startswith('same')].slip_mm.values
        near = near_patch(I, e.patch, aux0['keep']); lo = HE[(HE.tag == 'LOO') & (HE.variant == e.variant) & (HE.episode == e.episode) & HE['drop'].isin(near)]
        det = bool(abs(e.z) > 2 and len(rn) and abs(e.slip_mm) > np.quantile(np.abs(rn), 0.95) and len(sn) and np.all(np.abs(sn) < abs(e.slip_mm))
                   and len(lo) and np.all(np.sign(lo.slip_mm) == np.sign(e.slip_mm)) and np.all(np.abs(lo.z) > 1.5)) if base else None
        seff = max(e.sig_mm, float(np.std(rn)) if (base and len(rn)) else 0.0); b = abs(e.slip_mm) + 1.645 * seff
        rows.append(dict(episode=e.episode, patch=e.patch, start=e.start, end=e.end, tag=e.tag, variant=e.variant, prior=e.prior, main=bool(base and e.variant == hv[0]),
                         slip_mm=e.slip_mm, sig_mm=e.sig_mm, z=e.z, n_random=len(rn) if base else np.nan,
                         p_random_date=float((1 + np.sum(np.abs(rn) >= abs(e.slip_mm))) / (1 + len(rn))) if (base and len(rn)) else np.nan,
                         n_same_season=len(sn) if base else np.nan, beyond_all_same_season=bool(len(sn) and np.all(np.abs(sn) < abs(e.slip_mm))) if base else None,
                         loo_n=len(lo) if base else np.nan, detected=det, slip95_bound_mm=np.nan if det else b,
                         Mw95_patch=np.nan if det else float(mw_of(I, e.patch, b)), Mw95_if_100km2=np.nan if det else float(mw_area(b, AREA_SCALE)),
                         note='s1_pre / s1_post anticorrelated in the 1-yr windows: use s1_sum; the split rests on the short windows' if e.episode.startswith('s1_p') else ''))
    HV = pd.DataFrame(rows); HE.to_csv(f'{out}/s6_history_episodes_all.csv', index=False); HV.to_csv(f'{out}/s6_history_episodes.csv', index=False)
    wins, data, aux = S5.build(I, TAU, 'W0', vel=CTX.get('fake_vel')); X, gn, gp = S5.nuisance(I, wins, TAU, aux['wref'])
    PW = pd.concat([S5.solve(I, wins, data, X, gp, swarm=sw, cross=aux['cross'])[2].assign(swarm_variant=sw) for sw in ('prior', 'free')])
    PW = PW[PW.surface.isin(['s1', 's2'])]; PW.to_csv(f'{out}/s6_history_window_terms.csv', index=False)
    fig_events(EV, pd.read_csv(f'{out}/s6_short_nulls.csv'), f'{FIG}/ffslip_s6_events{sfx}.png')
    pd.set_option('display.width', 260); pd.set_option('display.max_rows', 400)
    print('\n==== S6 SUMMARY' + (' -- FAKE DATA, NOT A RESULT' if a.fake_data else '') + ' ====')
    print('short windows (slip on the swarm patch, mm, season-corrected; nulls from quiet windows of the same length):\n' + EV.round(3).to_string(index=False))
    print('history episodes (main: free, ' + hv[0] + '; s1_sum = s1_pre + s1_post):\n' + HV.round(3).to_string(index=False))
    print('synthetic Mw90 (pre-registered expectation: bounds, Mw >= ~5.9 needed):\n' + M9.round(2).to_string(index=False))
    print('synthetic history detection:\n' + HD.round(2).to_string(index=False))
    print('COMPARE (not redone): ' + OTHER_AGENT, flush=True)


# ======================================================================== fake data (code-path test)
def fake_inputs(I, a):
    """tilings: v_ref + parametric per-kind noise per window + an s1_post episode Mw 6.2 (no relaxation in the fake tables, so all
    short-window variants see the same data); history: the same episode in the S1 windows + S5 noise + the T2 relaxation at the
    fitted amplitude as S1 processing leaves it (hist_inputs relax)"""
    rng = np.random.default_rng(7); nm, t0, t1 = EPISODES['s1_post']; o, e = pd.Timestamp(t0), pd.Timestamp(t1); dur = (e - o).days
    slip = slip_of_mw(I, 's1', 6.2); tabs = {}
    for name in TILINGS:
        W = tiling_windows(name); g = {}
        for k in range(len(W)):
            if W.epoch[k] != 'I':
                continue
            st = I['keep']; gg = pd.DataFrame(np.array([I['vref'][s] for s in st]), index=st, columns=list(H.COMP)); wp = window_problem(I, gg, W.L_yr[k])
            noise = (np.linalg.cholesky(wp['C'] + 1e-9 * np.eye(len(wp['C']))) @ rng.standard_normal(len(wp['C']))).reshape(-1, 3)
            g[k] = gg + noise + I['G_sw']['s1'][wp['ii']] * slip * overlap_days(W.t0[k], W.t1[k], o, e) / dur / W.L_yr[k]
        tabs[name] = g
    CTX['fake_tab'] = tabs; CTX['fake_relax'] = I['t2_amp']
    wins0, _, aux0 = S5.build(I, TAU, 'W0'); S5.CTX['keep'] = aux0['keep']
    Vt = np.array([I['G_sw']['s1'] * slip * overlap_days(w.t0, w.t1, o, e) / dur / w.L_yr for _, w in I['W'].iterrows()])
    CTX['fake_vel'] = Vt + S5.noise_velocities(I, rng, len(I['W']))


# ======================================================================== figures
def fig_synth(SYN, HD, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, nm in enumerate(('s1', 's2')):
        a_ = ax[i]; g0 = SYN[(SYN.swarm == nm) & (SYN.Mw > 0) & SYN.noise.str.startswith('real') & SYN.variant.isin(['S0', 'T2'])]
        for (tst, var), g in g0.groupby(['test', 'variant']):
            g = g.sort_values('Mw'); a_.plot(g.Mw, g.detect, 'o-', ms=2.5, lw=1, label=f'{tst[3:]} [{var}]')
        a_.axhline(0.9, color='k', lw=0.6, ls=':'); a_.set_ylim(-0.03, 1.03); a_.set_xlabel('episode Mw on the swarm patch'); a_.set_ylabel('detection fraction (real noise, full rule)')
        a_.set_title(f'{SWARMS[nm]["label"]} ({nm}): short windows', fontsize=9); a_.legend(fontsize=4.5)
    a_ = ax[2]
    for (ep, var), g in HD[(HD.Mw_true > 0) & (HD.injected == HD.episode)].groupby(['episode', 'variant']):
        a_.plot(g.Mw_true, g.detect, 'o-', ms=3, label=f'{ep} [{var}]')
    a_.axhline(0.9, color='k', lw=0.6, ls=':'); a_.set_ylim(-0.03, 1.03); a_.set_xlabel('episode Mw'); a_.set_title('episode terms in the S5 history (full rule)', fontsize=9)
    a_.legend(fontsize=6)
    fig.suptitle('S6 synthetic recovery tests: swarm-patch episodes of known size', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_events(EV, NL, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    E = EV[EV.main]
    if not len(E):
        return
    n = len(E); nc = min(5, n); nr_ = int(np.ceil(n / nc)); fig, ax = plt.subplots(nr_, nc, figsize=(3.3 * nc, 3.0 * nr_), squeeze=False)
    for a_, (_, e) in zip(ax.ravel(), E.iterrows()):
        q = NL[(NL.test == e.test) & (NL.variant == e.variant)]
        a_.hist(q[q.null == 'random-date'].corrected, bins=20, color='0.75')
        for x in q[q.null == 'same-season'].corrected:
            a_.axvline(x, color='tab:blue', lw=0.8)
        a_.axvline(e.slip_corrected_mm, color='tab:red', lw=2)
        a_.set_title(f'{e.test} [{e.variant}]\n' + ('DETECTED' if e.detected else f'bound {e.slip95_bound_mm:.0f} mm (Mw {e.Mw95_patch:.1f} on the patch)'), fontsize=7)
        a_.set_xlabel('season-corrected slip on the swarm patch (mm)', fontsize=7); a_.tick_params(labelsize=6)
    for a_ in ax.ravel()[n:]:
        a_.axis('off')
    fig.suptitle('S6: swarm windows (red) against the random-date (grey) and same-season (blue) nulls, season-corrected', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='synth', choices=['refit', 't2', 'synth', 'real'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--fake-data', action='store_true'); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--nreal', type=int, default=100); a = ap.parse_args(); a.procs = min(a.procs, 4)
    if a.smoke:
        a.nreal = min(a.nreal, 8)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True); t0 = time.time()
    if a.stage == 'refit':
        refit_stage(a, out); return
    if a.stage == 't2':
        t2_stage(a, out); return
    I = load(a); CTX.update(I=I, a=a, out=out)
    if a.fake_data:
        fake_inputs(I, a)
    print(f'S6 inputs ({time.time() - t0:.0f} s): {len(I["keep"])} reference stations; patch areas {I["area"]}; T2 amplitude {I["t2_amp"]:.3f}', flush=True)
    synth_stage(I, a, out, sfx) if a.stage == 'synth' else real_stage(I, a, out, sfx)
    print('saved', out, f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

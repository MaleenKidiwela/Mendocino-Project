#!/usr/bin/env python3
"""2014-15 separation tests T1 (time shape) and T4 (vertical weight) (plans/ferndale_2014_separation_plan.md, review must-fixes;
T5 dropped by the user 2026-12-03). 2026-12-03. NOT REVIEWED.

Data: velocity changes of the near stations (<= 100 km of the trace) relative to their own W0 (2008-06..2013-06) mean, from the
  custom-window S1 refit (sci_ffslip_2014_refit.py: 6-month windows, a 3-month window right after the M6.8, edge at the
  2016-12-08 M6.6, the M6.8 postseismic NOT removed, M5.7 2015-01-28 step pattern in, ETS steps for inland stations).
  Analysis windows 2013-06-20 .. 2016-12-08 (the analysis ends at the M6.6). Exact reference-propagated covariance with the
  cross-window terms (sci_ffslip_s5_history.build), GLS on the stacked windows; U at low weight (x3) or full weight (T4).
Hypotheses (one amplitude each, + nuisances: s1 in the windows overlapping the 2014 Fortuna swarm, s2 in the 2015-16 swarm
  window, both free):
  L_persist  south-interface locking change on c_near (onshore near-fault south box), constant 2014-03-10..2016-12-08;
  L_trans    the same pattern with a log(1 + t/tau) decay from 2014-03-10 (tau 10..1000 d): local transient locking;
  P          the S0 M6.8 postseismic pattern x log(1 + t/tau) (tau 10..1000 d; physical pattern; a T2 pattern file can replace
             it later: --post-pattern CSV with sta, pe, pn, pu);
  R          regional Materna-type change: uniform east-west velocity change, constant 2014-03-10..2016-12-08;
  null       nuisances only.
  L_trans vs P is a SPATIAL question (same time function); L_persist vs P / L_trans a temporal one (the 3-month window and the
  2015-16 windows carry it). DECISION RULE (2026-12-03): nested likelihood-ratio test for L on top of P + R (+ translation),
  threshold calibrated on synthetic P-only / R-only / noise-only realisations (lrt()). The family-AIC pick (best two within
  delta-AIC 2 -> 'not separable') is DESCRIPTIVE ONLY. Also reported: the L_persist amplitude with P free (joint model).
  CODE REVIEW 2026-12-03: persistent / transient locking pooled into the family L; 'both' candidates L+P (and L+P+R without the
  translation); a per-window E/N translation nuisance (then a uniform regional ramp R is absorbed and not tested separately);
  P injected at 0.03 / 0.1 / 0.3 and an L+P mixture; MAIN QUANTITY = persistent-locking amplitude with P free; wording: T1 cannot
  resolve a -4 mm/yr change (sigma ~2.6), 'not separable' is not evidence against locking. Power vs S5 k6 (sigma 1.2): T1 fits a
  uniform, unregularised c_near amplitude on 6-month windows (noise ~3x the 1-yr level) with per-window translations; S5's k6 is a
  regularised (smoothed, damped) average on 1-yr windows -> smaller sigma with shrinkage. The k6 slip pattern of S5 is also fit
  with a free amplitude per window (persistence test, real stage). The reversal ratio is reported but NON-DISCRIMINATING.
  Along-strike null (as in S3): the L_persist pattern moved to random 40-km bands south of random lines within 20 deg of the
  Ferndale line; p = rank of the Ferndale-line band.
Reversal-amplitude test (Materna et al. 2019 epochs, coordinator 2026-12-03): epoch velocities T2 = 2010-06-20..2014-03-10,
  T3 = 2014-03-10..2016-12-08, T4 = 2016-12-08..2018-12-20 (time-weighted means of the custom 6-month windows); per station
  ratio rho = ((T4 - T3) . (T3 - T2)) / |T3 - T2|^2 and the network ratio sum((T4-T3).(T3-T2)) / sum |T3-T2|^2. Predictions
  (independent of the spatial pattern for one time function): persistent change reversed at the M6.6 -> -1; persistent, not
  reversed -> 0; log decay (postseismic or transient locking) -> (r_T4 - r_T3) / r_T3 for each tau (~ -0.5 at 300 d). The M6.6
  step and postseismic are removed in the refit (S0 patterns, S1 amplitudes). Figures use Materna's sign: east = coupling increase.
Stages: synth (synthetic recovery + confusion matrix with the real station / window geometry; works without the refit, using
  the S1 coverage) -> real (refuses without the synthetic output and the refit tables). T4 = both stages at U weight 1 and 3.
Outputs: data/sci/ferndale_slip/s2014_timeshape_*.csv; figures/ffslip_2014_timeshape*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_2014_timeshape.py --stage synth|real [--smoke] [--nreal 100] [--procs 4]
"""
import os
import json
import sys
import time
import zlib
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s1_velocities as S1                                    # noqa: E402
import sci_ffslip_hist as H                                              # noqa: E402
import sci_ffslip_s3_state as S3                                         # noqa: E402
import sci_ffslip_s5_history as S5                                       # noqa: E402

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
A0, A1 = '2013-06-20', '2016-12-09'           # analysis windows (end at the M6.6)
T_ON, T_OFF = '2014-03-10', '2016-12-08'
TQ = S1.mjd('2014-03-10') + 0.221
TAUS = (10.0, 30.0, 100.0, 300.0, 1000.0)     # capped at 1000 d (review)
SWARM = {'s1': ('2014-03-02', '2014-09-30'), 's2': ('2015-12-19', '2016-03-31')}
HYPS = ('null', 'L_persist', 'L_trans', 'P', 'R')
FAMILIES = ('null', 'L', 'P', 'R', 'L+P', 'L+P+R')        # code review: persistent / transient locking pooled into one family 'L'
TRANSLATION = True                                       # per-window E/N translation nuisance (CME window-rate leakage +-0.5-1 mm/yr)
INJECT_CLASSES = {'null': {}, 'L_persist': {'L_persist': -4.0}, 'L_trans': {'L_trans': -4.0}, 'P 0.03': {'P': 0.03}, 'P 0.1': {'P': 0.1},
                  'P 0.3': {'P': 0.3}, 'R': {'R': -2.0}, 'L+P': {'L_persist': -4.0, 'P': 0.05},
                  'L_persist -2': {'L_persist': -2.0}, 'L_persist -6': {'L_persist': -6.0}, 'L_persist -2 + P 0.1': {'L_persist': -2.0, 'P': 0.1},
                  'L_persist -4 + P 0.1': {'L_persist': -4.0, 'P': 0.1}, 'L_persist -6 + P 0.1': {'L_persist': -6.0, 'P': 0.1},
                  'P 1.0': {'P': 1.0}, 'P_T2 0.13': {'Pv': 0.13}, 'P_T2 0.4': {'Pv': 0.4}}
LRT_NULLS = ('null', 'P 0.03', 'P 0.1', 'P 0.3', 'P 1.0', 'P_T2 0.13', 'P_T2 0.4', 'R')   # P_T2: T2 viscoelastic field (time shape not log)          # LRT threshold calibrated on these (no locking change injected)
LRT_LEVEL = 0.95
EPOCHS = {'T2': ('2010-06-20', '2014-03-10'), 'T3': ('2014-03-10', '2016-12-08'), 'T4': ('2016-12-08', '2018-12-20')}
INJECT = dict(L_persist=-4.0, L_trans=-4.0, P=0.3, R=-2.0)   # L: mm/yr in year 1 (more locking); P: amplitude at tau 100; R: mm/yr E
TAU_INJ = 100.0
CTX = {}
LAYOUT, LSX = 'annual', '_annual'       # T1 main: 1-yr windows (review 2026-12-03 noise-model must-fix, option b); 'half' superseded
A0_ANNUAL, W0_ANNUAL = '2013-03-10', ('2009-03-10', '2013-06-20')
SHORT_SEP = 0.3                          # annual layout: windows shorter than this (2014-03-10..06-10) get their own locking term
VISCO_NULL = 'M:17.5'                    # T2 best viscosity (a_near / b_all), used as a null class (P with the T2 time shape)
TAG, VTAG, ETSSFX = '', '', ''        # output tags: TAG = ETS + visco variant; VTAG = visco only (LRT calibration); ETSSFX = refit table


# ======================================================================== inputs
def inputs(a, out):
    I = S5.load(S5.A(a.smoke)); J = dict(I)
    fw, fv = f'{out}/s2014_windows{LSX}.csv', f'{out}/s2014_window_velocities{LSX}{ETSSFX}.csv'
    if not os.path.exists(fw):
        fw = f'{OUT0}/s2014_windows{LSX}.csv' if os.path.exists(f'{OUT0}/s2014_windows{LSX}.csv') else None
    if fw is None:
        sys.path.insert(0, f'{R0}/scripts'); import sci_ffslip_2014_refit as RF; W = RF.windows(LAYOUT)
    else:
        W = pd.read_csv(fw, parse_dates=['t0', 't1'])
    have = os.path.exists(fv) and not a.smoke                   # smoke: S1-coverage geometry (the smoke refit has 4 stations)
    T = pd.read_csv(fv) if have else geometry_table(I, W)
    VT = T[['sta', 'comp', 'k', 'v']].rename(columns={'v': 'v_raw'}).assign(tau_d=0.0) if have else T[['sta', 'comp', 'k']].assign(v_raw=0.0, tau_d=0.0)
    J.update(W=W, T=T, VT=VT, sfac=I['sfac'], span_k={nm: [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(x0) and w.t1 <= pd.Timestamp(x1)]
                                                    for nm, (x0, x1) in S3.SPANS.items()},
             kind=[H.noise_kind(L) for L in W.L_yr], epoch=[1 if e == 'I' else 2 for e in W.epoch])
    a0 = A0_ANNUAL if LAYOUT == 'annual' else A0
    J['KA'] = [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(a0) and w.t1 <= pd.Timestamp(A1)]
    if LAYOUT == 'annual':                                       # reference: the four 1-yr windows 2009-03..2013-03 (not the 0.72-yr first one)
        J['span_k']['W0'] = [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(W0_ANNUAL[0]) and w.t1 <= pd.Timestamp(W0_ANNUAL[1])]
    J['refit'] = have
    return J


def geometry_table(I, W):
    """station availability for the custom windows from the S1 coverage (synthetic stage without the refit): ok if ok in every
    overlapping S1 window"""
    T = I['T']; ok = T[T.coverage == 'ok'].groupby(['sta', 'k']).comp.nunique(); Wm = I['W']; rows = []
    for k, w in W.iterrows():
        ks = [j for j in range(len(Wm)) if Wm.t0[j] < w.t1 and Wm.t1[j] > w.t0]
        for s in T.sta.unique():
            if all(ok.get((s, j), 0) == 3 for j in ks):
                rows += [dict(sta=s, comp=c, k=k, coverage='ok', v=0.0) for c in H.COMP]
    return pd.DataFrame(rows)


# ======================================================================== patterns and time functions
def visco_field(J, spec):
    """T2 viscoelastic postseismic model (s2014_visco_timeseries.csv.gz, 'MODEL:log10eta'): window rates (nW, nsta_all, 3) per
    unit T2 amplitude, from the displacement time series (t_day since the M6.8) interpolated at the window edges"""
    m, e = spec.split(':'); d = pd.read_csv(f'{OUT0}/s2014_visco_timeseries.csv.gz'); d = d[(d.model == m) & np.isclose(d.log10_eta, float(e))]
    if not len(d):
        raise SystemExit(f'visco model {spec} not in the T2 time series')
    W = J['W']; F = np.zeros((len(W), len(J['sta_all']), 3))
    for s_, g in d.groupby('sta'):
        if s_ not in J['pos']:
            continue
        g = g.sort_values('t_day'); u = g[['uE', 'uN', 'uU']].values
        at = lambda mj: np.array([np.interp(np.clip(mj - TQ, 0, None), g.t_day.values, u[:, c]) for c in range(3)])   # noqa: E731
        for k in range(len(W)):
            F[k, J['pos'][s_]] = (at(W.mjd1[k]) - at(W.mjd0[k])) / W.L_yr[k]
    return F


def p_cols(J, S, pat):
    """P columns: (label, column) - log decay of the S0 M6.8 pattern for each tau, or the T2 viscoelastic field (one column)"""
    if 'post_field' in pat:
        return [('visco', np.concatenate([pat['post_field'][k][S['wins'][k]['sta_idx']].ravel() for k in S['KA']]))]
    return [(t, column(J, S, pat['post'], tf_log(J, t))) for t in TAUS]


def patterns(J, post_file=None, visco=None):
    P = J['P']; gr = J['gr']; m = P.f_near & (P.f_surf == 'c') & ~P.f_off
    pat = {'cnear': np.einsum('nkf,f->nk', gr['G_int'][:, :, :, 0], m.astype(np.float32)).astype(float)}
    Pq = pd.read_csv(post_file) if post_file else pd.read_csv(f'{OUT0}/s0_quake_patterns.csv').query("quake == 'q2014'")
    Pq = Pq.set_index('sta'); pp = np.zeros((len(J['sta_all']), 3))
    for s, i in J['pos'].items():
        if s in Pq.index:
            pp[i] = Pq.loc[s, ['pe', 'pn', 'pu']].values
    pat['post'] = pp; e = np.zeros((len(J['sta_all']), 3)); e[:, 0] = 1.0; pat['eastward'] = e
    pat['s1'] = gr['G_s1'][:, :, 0, 0]; pat['s2'] = gr['G_s2'][:, :, 0, 0]
    if visco:
        pat['post_field'] = visco_field(J, visco)
    return pat


def tf_ramp(J):
    W = J['W']; a, b = pd.Timestamp(T_ON), pd.Timestamp(T_OFF)
    return np.array([max(0.0, (min(W.t1[k], b) - max(W.t0[k], a)).days) / (W.t1[k] - W.t0[k]).days for k in range(len(W))])


def tf_log(J, tau):
    W = J['W']; f = lambda m: np.log1p(np.clip(m - TQ, 0, None) / tau)       # noqa: E731
    return np.array([(f(W.mjd1[k]) - f(W.mjd0[k])) / W.L_yr[k] for k in range(len(W))])


def tf_window(J, span):
    W = J['W']; a, b = map(pd.Timestamp, span); return [k for k in range(len(W)) if W.t0[k] < b and W.t1[k] > a]


# ======================================================================== stacked GLS
def stack(J, wins, data, aux, u_factor):
    KA = [k for k in J['KA'] if len(wins[k]['sta'])]; sizes = [3 * len(wins[k]['sta']) for k in KA]; off = np.r_[0, np.cumsum(sizes)]
    C = np.zeros((off[-1], off[-1])); y = np.zeros(off[-1])
    for a_, k in enumerate(KA):
        y[off[a_]:off[a_ + 1]] = np.asarray(data[k]).ravel(); C[off[a_]:off[a_ + 1], off[a_]:off[a_ + 1]] = wins[k]['cov_full']
        for b_, l in enumerate(KA):
            if l != k:
                C[off[a_]:off[a_ + 1], off[b_]:off[b_ + 1]] = aux['cross'][(k, l)]
    f = np.ones(off[-1]); f[2::3] = u_factor; Cw = C * f[:, None] * f[None, :]
    return dict(KA=KA, off=off, y=y, L=np.linalg.cholesky(Cw), Lt=np.linalg.cholesky(C), wins=wins)


def column(J, S, V, r):
    """stacked column: pattern V (nsta_all, 3) x window rate factor r (per window)"""
    return np.concatenate([V[S['wins'][k]['sta_idx']].ravel() * r[k] for k in S['KA']])


def nuisance_cols(J, S, pat):
    cols = []
    if TRANSLATION:                                                      # per-window uniform E / N translation
        for k in S['KA']:
            r = np.zeros(len(J['W'])); r[k] = 1.0
            for c in range(2):
                V = np.zeros((len(J['sta_all']), 3)); V[:, c] = 1.0; cols.append(column(J, S, V, r))
    if LAYOUT == 'annual':                                              # the 3-month window: its own locking-pattern term
        for k in S['KA']:
            if J['W'].L_yr[k] < SHORT_SEP:
                r = np.zeros(len(J['W'])); r[k] = 1.0; cols.append(column(J, S, pat['cnear'], r))
    for nm in ('s1', 's2'):
        for k in tf_window(J, SWARM[nm]):
            if k in S['KA']:
                r = np.zeros(len(J['W'])); r[k] = 1.0; cols.append(column(J, S, pat[nm], r))
    return cols


def gls(S, cols, y=None):
    y = S['y'] if y is None else y; X = np.array(cols).T if cols else np.zeros((len(S['y']), 0))
    from scipy.linalg import solve_triangular
    Xw = solve_triangular(S['L'], X, lower=True) if X.shape[1] else X; yw = solve_triangular(S['L'], y, lower=True)
    if X.shape[1]:
        x, *_ = np.linalg.lstsq(Xw, yw, rcond=None); r = yw - Xw @ x; C = np.linalg.pinv(Xw.T @ Xw)
    else:
        x, r, C = np.zeros(0), yw, np.zeros((0, 0))
    return x, float(r @ r), C


def fit_models(J, S, pat, y=None, cnear=None):
    """single hypotheses and the 'both' candidates (+ nuisances: swarm terms and, if TRANSLATION, per-window E/N translations ->
    then the uniform R ramp is absorbed and R is not a separate family). Families: L (best of persistent / transient locking),
    P, R, L+P, L+P+R; tau profiled where a log term enters. Main quantity: the persistent-locking amplitude with P free."""
    nu = nuisance_cols(J, S, pat); n0 = len(nu); ramp = tf_ramp(J); V = pat['cnear'] if cnear is None else cnear; rows = []
    cL = {'L_persist': [(None, column(J, S, V, ramp))], 'L_trans': [(t, column(J, S, V, tf_log(J, t))) for t in TAUS]}
    cP = p_cols(J, S, pat); cR = column(J, S, pat['eastward'], ramp)
    x, chi, _ = gls(S, nu, y); rows.append(dict(model='null', family='null', chi2=chi, k=n0, amp=np.nan, amp_sig=np.nan, tau=np.nan))
    def best(nm, fam, combos, extra_k):                                                          # noqa: E306
        b = None
        for lab, cols in combos:
            x, chi, C = gls(S, nu + cols, y)
            if b is None or chi < b['chi2']:
                b = dict(model=nm, family=fam, chi2=chi, k=n0 + len(cols) + extra_k, amp=x[n0], amp_sig=np.sqrt(C[n0, n0]), tau=lab,
                         amp_P=x[-1] if 'P' in fam and len(cols) > 1 else np.nan)
        return b
    rows.append(best('L_persist', 'L', [(None, [cL['L_persist'][0][1]])], 0))
    rows.append(best('L_trans', 'L', [(t, [c]) for t, c in cL['L_trans']], 1))
    rows.append(best('P', 'P', [(t, [c]) for t, c in cP], 1))
    if not TRANSLATION:
        rows.append(best('R', 'R', [(None, [cR])], 0))
    rows.append(best('L_persist+P', 'L+P', [(t, [cL['L_persist'][0][1], c]) for t, c in cP], 1))
    rows.append(best('L_trans+P', 'L+P', [((tl, tp), [cl, c]) for tl, cl in cL['L_trans'] for tp, c in cP], 2))
    if not TRANSLATION:
        rows.append(best('L_persist+P+R', 'L+P+R', [(t, [cL['L_persist'][0][1], cR, c]) for t, c in cP], 1))
    M = pd.DataFrame(rows); M['AIC'] = M.chi2 + 2 * M.k; M['dAIC_vs_null'] = M[M.model == 'null'].AIC.values[0] - M.AIC
    return M


def lrt(M):
    """T1 DECISION STATISTIC (coordinator 2026-12-03): nested likelihood-ratio test for a locking change. H0 = P (tau profiled) +
    R + nuisances (per-window E/N translation, which contains the uniform R ramp exactly; swarm terms). H1 = H0 + L, L either
    persistent (ramp) or transient (log, tau profiled). dchi2_L = chi2(H0) - min chi2(H1). The threshold is calibrated on the
    synthetic P-only / R-only / noise-only realisations (LRT_NULLS), not on chi2 theory."""
    c = M.set_index('model'); h0 = c.loc['P', 'chi2']; h1 = c.loc[['L_persist+P', 'L_trans+P']]; w = h1.chi2.idxmin()
    return dict(dchi2_L=float(h0 - h1.chi2.min()), dchi2_Lpersist=float(h0 - c.loc['L_persist+P', 'chi2']), L_variant=w,
                L_amp_variant=float(h1.loc[w, 'amp']))


def h0_bootstrap(J, S, pat, n=300, seed=11):
    """review 2026-12-03: LRT null distribution simulated from the REAL H0 fit (P with its best tau + R/translation + swarms):
    y_sim = H0 prediction + noise drawn from the true data covariance (U not inflated). Returns dchi2_L samples and the H0 fit."""
    M = fit_models(J, S, pat); tau = M.set_index('model').loc['P', 'tau']; nu = nuisance_cols(J, S, pat)
    cp = dict(p_cols(J, S, pat))[tau]; X = np.array(nu + [cp]).T; x, chi, _ = gls(S, nu + [cp]); pred = X @ x
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        y = pred + S['Lt'] @ rng.standard_normal(len(pred)); out.append(lrt(fit_models(J, S, pat, y=y))['dchi2_L'])
    return np.array(out), dict(chi2=chi, N=len(S['y']), k=X.shape[1], tau_P=tau, amp_P=float(x[-1]))


def pick(M):
    """best family by AIC (within a family the best member); 'not separable' if the best two families are within 2"""
    f = M.groupby('family').AIC.min().sort_values(); return f.index[0] if f.iloc[1] - f.iloc[0] >= 2.0 else 'not separable'


def k6_persistence(J, S, pat, y=None):
    """code review: the locking pattern of the S5 2014-15 (k6) slip solution, free amplitude per analysis window (+ P with tau
    profiled, + nuisances): does it persist after 2014-03-10?"""
    fz = f'{OUT0}/s5_fields.npz'
    if not os.path.exists(fz):
        return None
    z = np.load(fz); P1 = J['P']; c1 = P1.c1_fine(z['m6'])
    Vk = np.einsum('nkf,f->nk', J['gr']['G_int'][:, :, :, 0], c1.astype(np.float32)).astype(float); Vk /= max(np.abs(c1[P1.f_near]).mean(), 1e-6)
    nu = nuisance_cols(J, S, pat); best = None
    for tau, cp in p_cols(J, S, pat):
        cols = [column(J, S, Vk, np.eye(len(J['W']))[k]) for k in S['KA']] + [cp]
        x, chi, C = gls(S, nu + cols, y)
        if best is None or chi < best[1]:
            best = (tau, chi, x, C)
    tau, chi, x, C = best; n0 = len(nu)
    return pd.DataFrame([dict(k=k, window=J['W'].label[k], amp_k6pattern=x[n0 + i], sig=np.sqrt(C[n0 + i, n0 + i]), tau_P=tau) for i, k in enumerate(S['KA'])])


def along_strike(J, S, pat, y, n=60, seed=0):
    """L_persist with its pattern moved to 40-km bands south of random lines within 20 deg of the Ferndale line"""
    P = J['P']; rng = np.random.default_rng(seed); nu = nuisance_cols(J, S, pat); ramp = tf_ramp(J); x0, chi0, _ = gls(S, nu, y); out = []
    def band(th, y0):                                                                            # noqa: E306
        d = np.cos(np.radians(th)) * (P.fy - y0) - np.sin(np.radians(th)) * (P.fx - 20.0)
        return (d <= 0) & (d > -40) & (P.fx >= -20) & (P.fx <= 60) & ~P.f_off
    for j in range(n + 1):
        th, y0 = (0.0, 0.0) if j == 0 else (rng.uniform(-20, 20), rng.uniform(-40, 40))
        m = band(th, y0)
        if m.sum() < 50:
            continue
        V = np.einsum('nkf,f->nk', J['gr']['G_int'][:, :, :, 0], m.astype(np.float32)).astype(float)
        x, chi, C = gls(S, nu + [column(J, S, V, ramp)], y); out.append(dict(line=j, angle=th, y0=y0, dchi2=chi0 - chi, amp=x[-1], ferndale=j == 0))
    D = pd.DataFrame(out); d0 = D[D.ferndale].dchi2.values[0]; rnd = D[~D.ferndale]
    return D, float((1 + np.sum(rnd.dchi2 >= d0)) / (1 + len(rnd)))


# ======================================================================== reversal-amplitude test (Materna epochs)
def epoch_k(J):
    W = J['W']; out = {}
    for e, (a0, a1) in EPOCHS.items():
        a0, a1 = pd.Timestamp(a0), pd.Timestamp(a1); out[e] = [k for k in range(len(W)) if W.t0[k] >= a0 and W.t1[k] <= a1 + pd.Timedelta('2D')]
    return out


def epoch_means(J, V=None):
    """per station epoch-mean E, N velocities (time-weighted over the covered windows; >= half of the epoch's windows); V: window
    velocities (nW, nsta_all, 3) for the synthetic path, else the refit table"""
    W = J['W']; L = W.L_yr.values; ek = epoch_k(J); T = J['T']; ok = T[T.coverage == 'ok']
    cov = ok.groupby(['sta', 'k']).comp.nunique(); val = ok.pivot_table(index=['sta', 'k'], columns='comp', values='v') if V is None else None
    rows = []
    for s in sorted(T.sta.unique()):
        if s not in J['pos'] or J['dtr'][J['pos'][s]] > 100:
            continue
        r = dict(sta=s)
        for e, ks in ek.items():
            kk = [k for k in ks if cov.get((s, k), 0) == 3]
            if len(kk) < 0.5 * len(ks):
                r = None; break
            v = np.array([V[k, J['pos'][s], :2] if V is not None else val.loc[(s, k), ['E', 'N']].values for k in kk])
            r[e] = (v * L[kk, None]).sum(0) / L[kk].sum()
        if r is not None:
            rows.append(r)
    return rows


def reversal(J, V=None):
    """per-station and network reversal ratio rho = ((T4-T3).(T3-T2)) / |T3-T2|^2"""
    rows = epoch_means(J, V); out = []
    for r in rows:
        a, b = r['T3'] - r['T2'], r['T4'] - r['T3']
        out.append(dict(sta=r['sta'], d32_E=a[0], d32_N=a[1], d43_E=b[0], d43_N=b[1], dotp=float(a @ b), norm2=float(a @ a), rho=float(a @ b / (a @ a)) if a @ a > 0 else np.nan))
    D = pd.DataFrame(out); net = float(D['dotp'].sum() / D['norm2'].sum()) if len(D) else np.nan
    return D, net


def reversal_predictions(J):
    """network ratio predicted by each time function (pattern-independent)"""
    W = J['W']; L = W.L_yr.values; ek = epoch_k(J)
    em = lambda r: {e: float((r[ks] * L[ks]).sum() / L[ks].sum()) for e, ks in ek.items()}      # noqa: E731
    out = {'persistent, reversed at the M6.6': -1.0, 'persistent, not reversed': 0.0}
    for tau in TAUS:
        m = em(tf_log(J, tau)); out[f'log decay tau {tau:g} d (postseismic or transient locking)'] = (m['T4'] - m['T3']) / (m['T3'] - m['T2'])
    return out


# ======================================================================== synthetic recovery
def signal(J, pat, name):
    """window velocities (nW, nsta_all, 3) of an injected class (dict of components, INJECT_CLASSES)"""
    W = J['W']; ramp = tf_ramp(J); lg = tf_log(J, TAU_INJ); out = np.zeros((len(W), len(J['sta_all']), 3))
    for comp, amp in INJECT_CLASSES.get(name, {name: INJECT.get(name, 0.0)}).items():
        if comp == 'L_persist':
            out = out + amp * pat['cnear'][None] * ramp[:, None, None]
        elif comp == 'L_trans':
            out = out + amp / np.log1p(365.25 / TAU_INJ) * pat['cnear'][None] * lg[:, None, None]
        elif comp == 'P':
            out = out + (amp * pat['post_field'] if 'post_field' in pat else amp * pat['post'][None] * lg[:, None, None])
        elif comp == 'Pv':
            out = out + amp * pat['visco_null']
        elif comp == 'R':
            out = out + amp * pat['eastward'][None] * ramp[:, None, None]
    return out


def run_synth(args):
    name, j0, nr, uf = args; J = CTX['J']; pat = CTX['pat']; rows = []; rng = np.random.default_rng(zlib.crc32(f'{name}|{j0}|{uf}'.encode()))
    Vs = signal(J, pat, name)
    for j in range(j0, j0 + nr):
        V = Vs + (S5.noise_velocities(J, rng, len(J['W'])) if j > 0 else 0.0)
        wins, data, aux = S5.build(J, 0.0, 'W0', vel=V); S = stack(J, wins, data, aux, uf); M = fit_models(J, S, pat)
        r = dict(injected=name, real=j, u_factor=uf, picked=pick(M), reversal_ratio=reversal(J, V)[1] if uf == 3.0 else np.nan)
        lp = M[M.model == 'L_persist+P'].iloc[0]; r['L_joint_amp'] = lp.amp; r['L_joint_sig'] = lp.amp_sig; r.update(lrt(M))
        for _, m in M.iterrows():
            r[f'dAIC_{m.model}'] = m.dAIC_vs_null; r[f'amp_{m.model}'] = m.amp; r[f'sig_{m.model}'] = m.amp_sig; r[f'tau_{m.model}'] = m.tau
        if j % 10 == 1 and name in ('null', 'L_persist') and uf == 3.0:
            _, p = along_strike(J, S, pat, S['y'], n=30, seed=j); r['p_along_strike'] = p
        rows.append(r)
    return rows


def synth_stage(J, a, out, sfx):
    from multiprocessing import Pool
    pat = patterns(J, a.post_pattern, a.visco)
    if os.path.exists(f'{OUT0}/s2014_visco_timeseries.csv.gz'):
        pat['visco_null'] = visco_field(J, VISCO_NULL)
    else:
        print('T2 time series missing: P_T2 null classes dropped', flush=True)
        for h in [h for h in INJECT_CLASSES if h.startswith('P_T2')]:
            INJECT_CLASSES.pop(h)
    CTX.update(J=J, pat=pat)
    wins, data, aux = S5.build(J, 0.0, 'W0'); S5.CTX['keep'] = aux['keep']; CTX['keep'] = aux['keep']
    nreal = a.nreal; chunk = max(1, nreal // a.procs)
    jobs = [(h, j0, min(chunk, nreal + 1 - j0), uf) for uf in (3.0, 1.0) for h in INJECT_CLASSES for j0 in range(0, nreal + 1, chunk)]
    t0 = time.time()
    with Pool(a.procs) as p:
        R = pd.DataFrame([r for rr in p.map(run_synth, jobs) for r in rr])
    R.to_csv(f'{out}/s2014_timeshape_synthetic{TAG}.csv', index=False)
    n = R[R.real > 0]; cm = pd.crosstab([n.u_factor, n.injected], n.picked, normalize='index')
    cm.to_csv(f'{out}/s2014_timeshape_confusion{TAG}.csv')
    nf = R[R.real == 0][['u_factor', 'injected', 'picked'] + [c for c in R.columns if c.startswith('amp_')]]
    rec = n.groupby(['u_factor', 'injected'])[[c for c in R.columns if c.startswith('amp_')]].agg(['mean', 'std'])
    figure_confusion(cm, f'{FIG}/ffslip_2014_timeshape_confusion{sfx}.png')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(f'T1 synthetic recovery ({nreal} realisations per class, U weight factor 3 and 1 (T4), {time.time() - t0:.0f} s; '
          f'{len(J["KA"])} analysis windows; injected {INJECT}, tau {TAU_INJ:g} d; refit tables {"YES" if J["refit"] else "no (S1 coverage)"}):')
    print('DESCRIPTIVE ONLY (not the decision rule; P is nested in L+P so family-AIC cannot pick P) - family-AIC picks '
          '(rows injected, columns picked family; fraction):\n' + cm.round(2).to_string())
    jl = n.groupby(['u_factor', 'injected']).agg(L_joint_mean=('L_joint_amp', 'mean'), L_joint_sd=('L_joint_amp', 'std'), L_joint_sig=('L_joint_sig', 'mean'))
    jl.to_csv(f'{out}/s2014_timeshape_joint_locking{TAG}.csv')
    print('MAIN QUANTITY: persistent-locking amplitude with P free (mm/yr; injected amplitude in the class name, L_persist / L_trans / L+P = -4):\n' + jl.round(2).to_string())
    # ---- decision rule: nested LRT for L, threshold from the synthetic nulls
    thr = {}; LR = []
    for uf, g in n.groupby('u_factor'):
        z = g[g.injected.isin(LRT_NULLS)]
        pc = {h: float(np.quantile(z[z.injected == h].dchi2_L, LRT_LEVEL)) for h in LRT_NULLS if (z.injected == h).any()}
        pcp = {h: float(np.quantile(z[z.injected == h].dchi2_Lpersist, LRT_LEVEL)) for h in LRT_NULLS if (z.injected == h).any()}
        thr[uf] = dict(dchi2_L=max(pc.values()), dchi2_Lpersist=max(pcp.values()), pooled_q95=float(np.quantile(z.dchi2_L, LRT_LEVEL)),
                       n_null=int(len(z)), per_class_q95=pc)      # review: the LARGEST per-class null threshold, not the pooled one
        for h, gh in g.groupby('injected'):
            LR.append(dict(u_factor=uf, injected=h, n=len(gh), detect=float((gh.dchi2_L > thr[uf]['dchi2_L']).mean()),
                           detect_locking_sign=float(((gh.dchi2_L > thr[uf]['dchi2_L']) & (gh.L_amp_variant < 0)).mean()),
                           detect_persist=float((gh.dchi2_Lpersist > thr[uf]['dchi2_Lpersist']).mean()),
                           dchi2_L_median=float(gh.dchi2_L.median()), null_class=h in LRT_NULLS))
    LR = pd.DataFrame(LR); LR.to_csv(f'{out}/s2014_timeshape_lrt_power{TAG}.csv', index=False)
    power = {str(uf): dict(zip(g.injected, g.detect)) for uf, g in LR.groupby('u_factor')}
    json.dump(dict(level=LRT_LEVEL, nulls=list(LRT_NULLS), nreal=nreal, refit=bool(J['refit']), layout=LAYOUT, threshold={str(k): v for k, v in thr.items()}, power=power),
              open(f'{out}/s2014_timeshape_lrt{VTAG}.json', 'w'), indent=1)
    print(f'DECISION RULE: nested LRT for L (H0 = P + R + translation + swarms; H1 = H0 + L persistent or transient). Thresholds '
          f'(largest per-class {LRT_LEVEL:.0%} point of the synthetic nulls {LRT_NULLS}; chi2(1) theory would be 3.84 for one fixed L):\n' + json.dumps(thr, indent=1))
    print('LRT detection fraction (null classes = false-positive rate; others = power):\n' + LR.round(3).to_string(index=False))
    print('noise-free picks and amplitudes:\n' + nf.round(3).to_string(index=False))
    print('recovered amplitudes (mean, sd):\n' + rec.round(3).to_string())
    pred = reversal_predictions(J); pd.Series(pred).to_csv(f'{out}/s2014_reversal_predictions.csv')
    print('reversal ratio predictions (network) - NON-DISCRIMINATING at these amplitudes (noise alone gives ~ -0.55):\n' + pd.Series(pred).round(3).to_string())
    print('reversal ratio recovered in the synthetics (U x3):\n' + n[n.u_factor == 3.0].groupby('injected').reversal_ratio.describe().round(3).to_string())
    figure_reversal(None, None, pred, n[n.u_factor == 3.0], f'{FIG}/ffslip_2014_reversal{sfx}.png')
    if 'p_along_strike' in n:
        print('along-strike null p (subset of realisations):\n' + n.dropna(subset=['p_along_strike']).groupby(['u_factor', 'injected']).p_along_strike.describe().round(3).to_string())


def real_stage(J, a, out, sfx):
    if not os.path.exists(f'{out}/s2014_timeshape_lrt{VTAG}.json'):
        raise SystemExit('T1 real stage refused: run the synthetic stage first (LRT threshold calibration)')
    LT = json.load(open(f'{out}/s2014_timeshape_lrt{VTAG}.json'))
    pat = patterns(J, a.post_pattern, a.visco); rows, LS = [], []
    if a.fake_data:                                                     # code-path test: L_persist + P + noise in the window table
        CTX.update(J=J, pat=pat); w0, _, ax0 = S5.build(J, 0.0, 'W0'); S5.CTX['keep'] = ax0['keep']
        V = signal(J, pat, 'L_persist') + signal(J, pat, 'P') + S5.noise_velocities(J, np.random.default_rng(5), len(J['W']))
        T = J['T'].copy(); T['v'] = [V[k, J['pos'][s_], H.COMP.index(c)] for s_, c, k in zip(T.sta, T.comp, T.k)]
        J['T'] = T; J['VT'] = T[['sta', 'comp', 'k', 'v']].rename(columns={'v': 'v_raw'}).assign(tau_d=0.0); J['refit'] = True
        S5.COV_CACHE.clear(); print('FAKE DATA: window velocities = L_persist + P + noise (code-path test)', flush=True)
    if not J['refit']:
        raise SystemExit('T1 real stage refused: the custom-window refit tables (sci_ffslip_2014_refit.py) are missing')
    for uf in (3.0, 1.0):
        wins, data, aux = S5.build(J, 0.0, 'W0'); S = stack(J, wins, data, aux, uf); M = fit_models(J, S, pat)
        M['u_factor'] = uf; M['family_AIC_descriptive'] = pick(M); t = LT['threshold'][str(uf)]; L_ = lrt(M)
        bs, h0 = h0_bootstrap(J, S, pat, n=30 if a.smoke else 300); t_bs = float(np.quantile(bs, LRT_LEVEL)); thr = max(t['dchi2_L'], t_bs)
        M = M.assign(**L_, lrt_threshold_synth=t['dchi2_L'], lrt_threshold_H0boot=t_bs, lrt_threshold=thr, L_detected=L_['dchi2_L'] > thr,
                     p_H0boot=float((1 + np.sum(bs >= L_['dchi2_L'])) / (1 + len(bs))), chi2_H0=h0['chi2'], N=h0['N'], dof_H0=h0['N'] - h0['k'])
        rows.append(M); pw = LT.get('power', {}).get(str(uf), {})
        print(f'H0 fit (U x{uf:g}): chi2 {h0["chi2"]:.1f}, N {h0["N"]}, dof {h0["N"] - h0["k"]}, chi2/dof {h0["chi2"] / (h0["N"] - h0["k"]):.3f}'
              f'{" (U weighted x3: not a noise check)" if uf != 1.0 else ""}; P amp {h0["amp_P"]:.3f} (tau {h0["tau_P"]})', flush=True)
        jl = M.set_index('model').loc['L_persist+P']
        msg = (f'L detected (dchi2_L {L_["dchi2_L"]:.2f} > {thr:.2f})' if L_['dchi2_L'] > thr else
               f'T1 does not detect a locking change at 95 %; power for -4 mm/yr is {100 * pw.get("L_persist", np.nan):.0f} % under the noise model; '
               f'joint L = {jl.amp:.2f} +- {jl.amp_sig:.2f} mm/yr. That is not evidence against locking.')
        print(f'LRT (U x{uf:g}): dchi2_L {L_["dchi2_L"]:.2f}; thresholds synthetic max-class {t["dchi2_L"]:.2f}, H0-bootstrap {t_bs:.2f} '
              f'(p {M.p_H0boot.iloc[0]:.3f}) -> {msg}', flush=True)
        K6 = k6_persistence(J, S, pat)
        if K6 is not None:
            K6['u_factor'] = uf; K6.to_csv(f'{out}/s2014_k6pattern_persistence{TAG}_u{uf:g}.csv', index=False); print(f'k6-pattern amplitude per window (U x{uf:g}):\n' + K6.round(3).to_string(index=False))
        D, p = along_strike(J, S, pat, S['y'], n=30 if a.smoke else 200); D['u_factor'] = uf; D['p'] = p; LS.append(D)
    M = pd.concat(rows); D = pd.concat(LS); M.to_csv(f'{out}/s2014_timeshape_real{TAG}.csv', index=False); D.to_csv(f'{out}/s2014_timeshape_alongstrike{TAG}.csv', index=False)
    # T4 for the S5 2014-15 windows: U at full weight (real data only)
    if a.fake_data:
        M.to_csv(f'{out}/s2014_timeshape_real{TAG}.csv', index=False); pd.set_option('display.width', 220)
        print('FAKE T1 result (not a verdict):\n' + M.round(3).to_string(index=False)); print('along-strike p:', D.groupby('u_factor').p.first().to_dict())
        print('verdict wording (rule): report the persistent-locking amplitude with P free; "not separable" means T1 cannot resolve the change, '
              'not evidence against locking')
        RV, net = reversal(J); print(f'FAKE reversal network ratio {net:.3f}; predictions {reversal_predictions(J)}')
        figure_reversal(RV, net, reversal_predictions(J), None, f'{FIG}/ffslip_2014_reversal{sfx}.png'); return
    I = S5.load(S5.A(False)); S5.CTX['I'] = I; old = S5.U_FACTOR; S5.U_FACTOR = 1.0
    w5, d5, a5 = S5.build(I, S5.TAU_MAIN, 'W0'); X5, _, g5 = S5.nuisance(I, w5, S5.TAU_MAIN, a5['wref']); S5.CTX['X'] = X5
    _, _, R5 = S5.solve(I, w5, d5, X5, g5, cross=a5['cross'], ref='W0'); S5.U_FACTOR = old
    R5 = R5[R5.k.isin([5, 6, 7]) & R5.surface.isin(['b_near', 'c_near', 'NminusS'])]; R5.to_csv(f'{out}/s2014_t4_s5windows{TAG}.csv', index=False)
    RV, net = reversal(J); RV.to_csv(f'{out}/s2014_reversal_stations{TAG}.csv', index=False); pred = reversal_predictions(J)
    figure_reversal(RV, net, pred, None, f'{FIG}/ffslip_2014_reversal{sfx}.png')
    pd.set_option('display.width', 220)
    print(f'reversal ratio: network {net:.3f}; per-station median {RV.rho.median():.3f} (stations with |T3-T2| > 1 mm/yr: '
          f'{RV[np.sqrt(RV.norm2) > 1].rho.median():.3f}); predictions {pred}')
    print('T1 real (W0 reference, analysis 2013-06..2016-12-08):\n' + M.round(3).to_string(index=False))
    print('along-strike null p:', D.groupby('u_factor').p.first().to_dict())
    print('T4: S5 2014-15 windows with U at full weight:\n' + R5[['k', 'label', 'surface', 'value', 'sig', 'z']].round(2).to_string(index=False))


def figure_reversal(RV, net, pred, SY, fn):
    """Materna sign convention: east (+) = coupling increase"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8)); a = ax[0]
    if RV is not None:
        a.plot(RV.d32_E, RV.d43_E, 'ko', ms=4, label='stations (east component)')
        lim = max(np.abs(RV[['d32_E', 'd43_E']].values).max(), 1)
    else:
        lim = 3.0
    xx = np.linspace(-lim, lim, 2)
    for (nm, r), col in zip(pred.items(), plt.cm.viridis(np.linspace(0, 0.9, len(pred)))):
        a.plot(xx, r * xx, '-', color=col, lw=1, label=f'{nm}: {r:+.2f}')
    if net is not None:
        a.plot(xx, net * xx, 'r--', lw=2, label=f'network ratio {net:+.2f}')
    a.axhline(0, color='0.6', lw=0.5); a.axvline(0, color='0.6', lw=0.5); a.set_xlabel('T3 - T2 east velocity (mm/yr; + = east = coupling increase)')
    a.set_ylabel('T4 - T3 east velocity (mm/yr)'); a.legend(fontsize=6); a.set_title('Reversal after the 2016 M6.6 (Materna epochs)', fontsize=9)
    a = ax[1]
    if SY is not None and len(SY):
        for h, g in SY.groupby('injected'):
            a.hist(g.reversal_ratio.clip(-3, 2), bins=np.linspace(-3, 2, 41), histtype='step', lw=1.5, label=h)
        for nm, r in pred.items():
            a.axvline(r, color='0.5', lw=0.6, ls=':')
        a.set_xlabel('network reversal ratio (synthetic)'); a.legend(fontsize=7); a.set_title('Synthetic recovery of the reversal ratio', fontsize=9)
    else:
        a.axis('off')
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def figure_confusion(cm, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, uf in zip(ax, (3.0, 1.0)):
        if uf not in cm.index.get_level_values(0):
            continue
        m = cm.loc[uf].reindex(index=list(INJECT_CLASSES)); cols = [c for c in list(FAMILIES) + ['not separable'] if c in m.columns]; m = m[cols].fillna(0)
        im = a.imshow(m.values, cmap='Blues', vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                a.text(j, i, f'{m.values[i, j]:.2f}', ha='center', va='center', fontsize=8)
        a.set_xticks(range(len(cols))); a.set_xticklabels(cols, rotation=30, fontsize=8); a.set_yticks(range(len(m))); a.set_yticklabels(m.index, fontsize=8)
        a.set_xlabel('picked (AIC)'); a.set_ylabel('injected'); a.set_title(f'U weight factor {uf:g}', fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle('DESCRIPTIVE (not the decision rule): T1 family picked by AIC; per-window translation on. "Not separable" is not evidence against locking', fontsize=10)
    fig.savefig(fn, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='synth', choices=['synth', 'real'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--nreal', type=int, default=100); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--fake-data', action='store_true', help='real-stage code path on a known synthetic history (test only)')
    ap.add_argument('--post-pattern', default=None, help='CSV sta, pe, pn, pu (mm per unit amplitude) replacing the S0 M6.8 pattern (T2)')
    ap.add_argument('--visco', default=None, help="T2 viscoelastic model 'MODEL:log10eta' (s2014_visco_timeseries.csv.gz) as the P term")
    ap.add_argument('--layout', default='annual', choices=['annual', 'half'], help="window layout: 'annual' (main) or 'half' (superseded noise model)")
    ap.add_argument('--ets', default='none', choices=['none', 'free'], help='refit table: ETS off (main) or free ETS steps (sensitivity)')
    a = ap.parse_args(); a.procs = min(a.procs, 4)
    global TAG, VTAG, ETSSFX
    global LAYOUT, LSX
    LAYOUT = a.layout; LSX = '_annual' if a.layout == 'annual' else ''
    ETSSFX = '' if a.ets == 'none' else '_etsfree'; VTAG = LSX + ('' if not a.visco else '_visco' + a.visco.replace(':', '')); TAG = ETSSFX + VTAG
    if a.smoke:
        a.nreal = min(a.nreal, 8)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = ('_smoke' if a.smoke else '') + TAG
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True)
    J = inputs(a, out); print(f'T1 inputs: {len(J["W"])} windows, analysis windows {[J["W"].label[k] for k in J["KA"]]}', flush=True)
    if a.stage == 'synth':
        synth_stage(J, a, out, sfx)
    else:
        real_stage(J, a, out, sfx)


if __name__ == '__main__':
    main()

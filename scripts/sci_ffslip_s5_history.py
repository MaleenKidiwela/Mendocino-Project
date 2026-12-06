#!/usr/bin/env python3
"""Ferndale slip history, stage S5: windowed slip-rate-change history 2008-06-20 .. 2024-12-05 (plan sections 1.2-1.4, 3, 6, 7, S5
row; tests P2 and P4 of section 0). 2026-12-03. NOT REVIEWED (code review before any real-data run).

Data: window velocity CHANGES d_k = v_k - v_ref of the near stations (<= NET_RADIUS of the trace; 75 / 125 km variants), v_k =
  S1 window velocities (per tau, s1_window_velocities_bytau.csv.gz), v_ref = each station's time-weighted mean over its own
  covered 1-yr windows of W0 = 2008-06-20..2013-06-20 (MAIN, plan 1.3; variant: the 2008-2021 secular state). Because v_ref is a
  linear combination of the same window velocities, the reference error is carried EXACTLY: with independent window
  velocities v_l (sigma_v = S1 sig_dv(L) / sqrt 2 x station factor x a(kind), parametric between-station correlation of the
  window's noise kind, S2), Cov(d_ik, d_jk) = s_ik s_jk R_k (1 - w_ik - w_jk) + sum_l w_il w_jl s_il s_jl R_l (w = reference
  weights, 0 outside the reference); this full covariance is used for weighting (U x3) and for every noise sigma. The static
  Euler / strain / quadratic terms of the reference cancel exactly in the changes (same frame, observed reference).
Model per window (sci_ffslip_hist.Param, S2/S3 settings: 20-km nodal interface, two rake components within +-30 deg of
  convergence, lam 0.1, damping 0.3 x lam): Epoch I (to 2022-12-20) b+c shared nodes, a/u locked; Epoch II b, c split, a, u
  free (LL). Swarm patches (plan section 7): s1 free in the windows overlapping the 2014 Fortuna swarm (2014-03-02..2014-09),
  s2 free in the window of the 2015-16 swarm, elsewhere a Gaussian prior on the seismic-moment rate (sigma 3 mm/yr);
  variant 'free' everywhere. s1 is not in Epoch II (S0 note).
GLOBAL nuisance (hist.Bordered, Schur complement over all windows): the change of the S1 2014 postseismic amplitude (column per
  window = unit rate_k - reference-weighted unit rate, prior N(0, 0.5 x S1 amplitude at that tau)); sensitivity: a uniform
  translation (E, N) in the windows with common-mode rate jumps (S1 review M7: k = 14, 16, 18) only. tau is an outer loop.
Outputs per window: slip-rate change (c1, mm/yr, + = forward = coupling decrease) averaged over b_near / c_near (onshore,
  plan near box), the N - S contrast (b_near - c_near), a and u (Epoch II), s1, s2; noise sigma from the full covariance; z vs
  the parametric null (|z| > 2 marked; false-positive rate calibrated in the synthetic stage). Offshore: x1.38, not
  interpreted. Small-multiple maps per window, triangle shear / areal strain change per window observed vs predicted.
Tests: P2 (south episodes: forward slip-rate increase on c, not b, in the 2014 swarm windows (k 5, 6), the 2015-16 swarm window
  (k 7), Roy & Jackson 2016-12-08 (k 8)); P4 (after 2022-12-20: N and S decouple / afterslip south (k 16, 17, 18), relocking =
  change k 18 - k 17). Random-date null: the same statistic in every Epoch I window not touching a tested date (dates shifted);
  p = rank. Same-season null for the 2-month window: the identical inversion of the Dec 20 - Feb 20 windows of the quiet years
  (S4 s4_twomonth_velocities.csv, if present). Leave-one-station-out within 30 km (P161 named), variants tau, radius, reference,
  swarm, CME translation.
Kalman check (plan section 3): implemented on the WINDOW velocities as a state-space (random-walk slip-rate, q per window step)
  forward filter + RTS smoother (hist.kalman_windows; equal to the joint time-smoothed solve, checks_2026_12_03_s45), NOT on
  daily data (a daily filter with ~800 states per epoch and 6000 days is too large here). Agreement: windowed vs smoothed
  within 2 sigma (combined) wherever either has |z| > 2.
Stages: synth (synthetic recovery of known histories + null history with the real station / window geometry and the exact
  noise model; writes s5_synthetic_summary.csv) -> real (refuses without it). --fake-data: real-stage code path on window
  velocities replaced by a known history (south unlocking by 0.25 after 2022 + a 2016-18 south near-fault episode) + noise.
Outputs: data/sci/ferndale_slip/s5_* (smoke / fake subfolders), figures/ffslip_s5_*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s5_history.py --stage synth|real|all [--smoke] [--fake-data] [--procs 6] [--nreal 100]
"""
import os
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
import sci_ffslip_s0_geometry as S0                                      # noqa: E402
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)
import sci_ffslip_hist as H                                              # noqa: E402
import sci_ffslip_s3_state as S3                                         # noqa: E402  (secular reference, swarm moments, triangles)

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
LAM, DAMP, U_FACTOR = 0.1, 0.3, 3.0
NET_RADIUS, RADII = 100.0, (75.0, 125.0)
TAUS, TAU_MAIN = (10.0, 30.0, 100.0, 300.0), 300.0
Q2014_REL = 0.5
CME_WINDOWS = (14, 16, 18)
SWARM_FREE = {'s1': ('2014-03-02', '2014-09-30'), 's2': ('2015-12-19', '2016-03-31')}
SWARM_SIG = 3.0
KALMAN_Q = 5.0                     # mm/yr per sqrt(yr): random-walk step into window k has sigma KALMAN_Q x sqrt(L_k)
REF_MAIN = 'W0'                    # plan 1.3 (review): W0 = 2008-06-20..2013-06-20; 'secular' = variant
Z_DET = 2.0
EVENTS = {'2010-01-10': 'M6.5', '2014-03-10': 'M6.8 / Fortuna swarm', '2015-12-19': '2015-16 swarm', '2016-12-08': 'M6.6 (R&J)',
          '2021-12-20': 'M6.2 Petrolia', '2022-12-20': 'M6.4 Ferndale'}
P2_WINDOWS = {'2014 Fortuna swarm': (5, 6), '2015-16 swarm': (7,), 'Roy & Jackson 2016-12-08': (8,)}
P4_WINDOWS = {'0-2 months after M6.4': (16,), '2-12 months': (17,), '2024': (18,)}
SURF = ('b_near', 'c_near', 'NminusS', 'offshore', 'a', 'u', 's1', 's2')
BSURF = ('block_N', 'block_S', 'block_NminusS')     # two-block uniform model (onshore, 30 km): independent-parameterisation check
STA_NAMED = ('P161', 'P160', 'P159', 'P168', 'P158', 'P167')
TRADEOFF_K = {6: 'trades off with the M6.8 postseismic (q2014 amplitude, tau): see s5_q2014_joint'}   # review of the real results
CTX = {}


class A:
    def __init__(self, smoke):
        self.smoke = smoke


# ======================================================================== inputs
def load(a):
    I = S3.load_inputs(A(a.smoke)); geo, gr = I['geo'], I['gr']
    I['Ps'] = {1: I['P'], 2: H.Param(geo, gr, 2)}
    NM = pd.read_csv(f'{OUT0}/s2_noise_model.csv')
    I['corr_kind'] = {k: H.CorrModel(gr['sta_e'], gr['sta_n'], {c: tuple(NM[(NM.comp == c) & (NM.fit == k)][['rho', 'ell_km']].values[0]) for c in H.COMP})
                      for k in ('1yr', 'half', 'two')}
    I['a_kind'] = {(k, c): float(NM[(NM.comp == c) & (NM.fit == k)].a.values[0]) for k in ('1yr', 'half', 'two') for c in H.COMP}
    W = I['W']; I['kind'] = [H.noise_kind(L) for L in W.L_yr]; I['epoch'] = [1 if e == 'I' else 2 for e in W.epoch]
    I['F'] = {e: functionals(I['Ps'][e]) for e in (1, 2)}
    SM = S3.swarm_moments(); I['swarm_rate'] = dict(zip(SM.patch, SM.rate_mm_yr))
    return I


def functionals(P):
    """rows: b_near, c_near (c1 average, onshore near box), N - S contrast, offshore average, a, u, s1, s2 averages"""
    Fb = P.F_avg(P.f_near & (P.f_surf == 'b')); Fc = P.F_avg(P.f_near & (P.f_surf == 'c'))
    return np.array([Fb, Fc, Fb - Fc, P.F_avg(P.f_off), P.F_panels('a', kind='avg'), P.F_panels('u', kind='avg'),
                     P.F_panels('s1', kind='avg'), P.F_panels('s2', kind='avg')])


# ======================================================================== data
def window_sigma(I, stas, k):
    L = I['W'].L_yr.values[k]; kd = I['kind'][k]
    return np.array([[float(S1.sig_dv(L, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) * I['a_kind'][(kd, c)] for c in H.COMP]
                     for s in stas]).reshape(-1, 3)


def build(I, tau, ref=REF_MAIN, radius=NET_RADIUS, drop=(), fake=None, vel=None):
    """window data dicts with the exact reference-propagated covariance. vel: optional (nW, nsta_all, 3) window velocities
    replacing v_raw (synthetic / fake); window availability always from S1 coverage."""
    W = I['W']; nW = len(W); T = I['T']
    st_ref, v_ref, Le, cover, full = S3.secular(I, ref, tau)
    ok = T[T.coverage == 'ok'].groupby(['k', 'sta']).comp.nunique(); ok = {(k, s) for (k, s), n in ok.items() if n == 3}
    VT = I['VT'][I['VT'].tau_d == tau].pivot_table(index=['k', 'sta'], columns='comp', values='v_raw')
    ks_ref = I['span_k'][ref]; L = W.L_yr.values; dset = S3.drop_set(I, drop, st_ref)
    keep = [s for s in st_ref if I['dtr'][I['pos'][s]] <= radius and s not in dset]
    wref = {}                                                               # station -> comp -> {k: weight}
    for s in keep:
        for c in H.COMP:
            kk = cover.get((s, c), []); tot = L[kk].sum(); wref[(s, c)] = {k: L[k] / tot for k in kk}
    vel_of = (lambda k, s: vel[k, I['pos'][s]]) if vel is not None else (lambda k, s: VT.loc[(k, s), list(H.COMP)].values)   # noqa: E731
    vref = {s: np.array([sum(w * vel_of(k, s)[ci] for k, w in wref[(s, c)].items()) for ci, c in enumerate(H.COMP)]) for s in keep}
    sta_k = [[s for s in keep if (k, s) in ok and (vel is not None or (k, s) in VT.index)] for k in range(nW)]
    key = (ref, radius, str(drop), tuple(W.label), tuple(tuple(x) for x in sta_k))
    if key not in COV_CACHE:
        COV_CACHE.clear(); COV_CACHE[key] = ref_covariance(I, keep, wref, sta_k, ks_ref)
    Cd, cross = COV_CACHE[key]
    wins, data = [], []
    for k in range(nW):
        st = sta_k[k]; ii = np.array([I['pos'][s] for s in st], int); n = len(st)
        d = np.array([vel_of(k, s) - vref[s] for s in st]).reshape(-1, 3); C = Cd[k]; sig = np.sqrt(np.diag(C)).reshape(n, 3)
        wins.append(dict(k=k, epoch=I['epoch'][k], kind=I['kind'][k], sta=st, sta_idx=ii, sig=sig, cov_full=C, L=L[k], label=W.label[k]))
        data.append(d)
    return wins, data, dict(keep=keep, wref=wref, cross=cross, ref=ref)


COV_CACHE = {}


def ref_covariance(I, keep, wref, sta_k, ks_ref):
    """exact covariance of d_k = v_k - v_ref for all windows: diagonal blocks Cd[k] and cross-window blocks cross[(j, l)]
    (station-major, E/N/U). Window velocities independent across windows, per-kind parametric correlation."""
    nW = len(sta_k); pos = {s: i for i, s in enumerate(keep)}; ia = np.array([I['pos'][s] for s in keep])
    S = np.stack([window_sigma(I, keep, k) for k in range(nW)], 1)                         # (nkeep, nW, 3)
    Wt = np.array([[[wref[(s, c)].get(k, 0.0) for c in H.COMP] for k in range(nW)] for s in keep])   # (nkeep, nW, 3)
    Rkind = {(kd, c): I['corr_kind'][kd].R(cn, ia) for kd in ('1yr', 'half', 'two') for c, cn in enumerate(H.COMP)}
    Cref = {}
    for c in range(3):
        Z = Wt[:, ks_ref, c] * S[:, ks_ref, c]; Cref[c] = (Z @ Z.T) * Rkind[('1yr', c)]
    def block(j, l):                                                                        # noqa: E306
        A = np.array([pos[s] for s in sta_k[j]], int); Bi = np.array([pos[s] for s in sta_k[l]], int)
        out = np.zeros((3 * len(A), 3 * len(Bi)))
        for c in range(3):
            Rj = Rkind[(I['kind'][j], c)][np.ix_(A, Bi)]; Rl = Rkind[(I['kind'][l], c)][np.ix_(A, Bi)]
            if j == l:
                M = np.outer(S[A, j, c], S[Bi, j, c]) * Rj * (1 - Wt[A, j, c][:, None] - Wt[Bi, j, c][None, :])
            else:
                M = -np.outer(S[A, j, c], S[Bi, j, c]) * Rj * Wt[Bi, j, c][None, :] - np.outer(S[A, l, c], S[Bi, l, c]) * Rl * Wt[A, l, c][:, None]
            M = M + Cref[c][np.ix_(A, Bi)]
            out[np.ix_(np.arange(len(A)) * 3 + c, np.arange(len(Bi)) * 3 + c)] = M
        return out
    Cd = [block(k, k) for k in range(nW)]; cross = {(j, l): block(j, l) for j in range(nW) for l in range(nW) if j != l}
    return Cd, cross


def q2014_cols(I, wins, tau, wref):
    """(nsta_all, 3, 1) per window: unit postseismic rate (2014 M6.8, tau) of window k minus the station's reference-weighted mean"""
    PR = I['PR']; g = PR[(PR.quake == 'q2014') & (PR.tau_d == tau)].pivot_table(index=['sta', 'k'], values=['unit_E', 'unit_N', 'unit_U'])
    out = []
    for w in wins:
        X = np.zeros((len(I['sta_all']), 3, 1))
        for s in w['sta']:
            for c, cn in enumerate(H.COMP):
                u = lambda k: float(g.loc[(s, k), f'unit_{cn}']) if (s, k) in g.index else 0.0          # noqa: E731
                X[I['pos'][s], c, 0] = u(w['k']) - sum(wt * u(l) for l, wt in wref[(s, cn)].items())
        out.append(X)
    return out


def nuisance(I, wins, tau, wref, cme=False):
    Xq = q2014_cols(I, wins, tau, wref); names = ['d_amp_post_q2014']; gp = [Q2014_REL * I['amp_tau'][tau]]; X = Xq
    if cme:
        add = []
        for w in wins:
            Z = np.zeros((len(I['sta_all']), 3, 2 * len(CME_WINDOWS)))
            if w['k'] in CME_WINDOWS:
                j = CME_WINDOWS.index(w['k']); Z[:, 0, 2 * j] = 1.0; Z[:, 1, 2 * j + 1] = 1.0
            add.append(Z)
        X = [np.concatenate([x, z], 2) for x, z in zip(X, add)]; names += [f'cme_{k}_{c}' for k in CME_WINDOWS for c in 'EN']; gp += [np.inf] * 6
    return X, names, np.array(gp)


def swarm_priors(I, wins, variant='prior', ref=REF_MAIN, Ps=None):
    """s1/s2 prior on the slip-rate CHANGE: target ~ -(reference-span seismic-moment rate): -secular rate for the secular
    reference, 0 for W0 (no swarm in 2008-2013; seismic rates are ~0.05 mm/yr anyway), sigma SWARM_SIG; free in the swarm windows"""
    W = I['W']; out = []
    for k, w in enumerate(wins):
        P = (I['Ps'][w['epoch']] if Ps is None else Ps[k]); w2 = np.zeros(P.npar); t = np.zeros(P.npar)
        for nm in ('s1', 's2'):
            key = f'{nm}_ll'
            if key not in P.sl or variant == 'free':
                continue
            a0, a1 = map(pd.Timestamp, SWARM_FREE[nm]); free = (W.t0[w['k']] < a1) and (W.t1[w['k']] > a0)
            if not free:
                w2[P.sl[key]] = 1.0 / SWARM_SIG ** 2; t[P.sl[key]] = -I['swarm_rate'][nm] if ref == 'secular' else 0.0
        out.append((w2, t))
    return out


# ======================================================================== solve
def solve(I, wins, data, X, gp, swarm='prior', cross=None, ref=REF_MAIN, Ps=None, F=None):
    Ps = [I['Ps'][w['epoch']] for w in wins] if Ps is None else Ps
    pri = swarm_priors(I, wins, swarm, ref, Ps)
    B = H.Bordered(Ps, wins, X, LAM, damp=DAMP, u_factor=U_FACTOR, prior=pri, gprior=gp, cross=cross)
    sol = B.solve(data); rows = []
    for k, w in enumerate(wins):
        Fk = I['F'][w['epoch']] if F is None else F[w['epoch']]; v = Fk @ sol['m'][k]; s = B.fsig(k, Fk, np.zeros((len(Fk), len(gp)))); P = Ps[k]
        for j, nm in enumerate(SURF if F is None else BSURF):
            if s[j] > 0:
                st = 'not interpreted' if nm == 'offshore' else ''
                if nm in ('s1', 's2') and pri[k][0][P.sl[f'{nm}_ll']].max() > 0:
                    st = 'prior-constrained (no test)'
                z = v[j] / s[j] if not st.startswith('prior') else np.nan
                rows.append(dict(k=w['k'], label=w['label'], epoch=w['epoch'], L=w['L'], nsta=len(w['sta']), surface=nm, value=v[j], sig=s[j],
                                 z=z, detected=bool(np.isfinite(z) and abs(z) > Z_DET), status=st))
    return B, sol, pd.DataFrame(rows)


def kalman(I, wins, data, B, sol, swarm='prior'):
    """TIME-SMOOTHING SENSITIVITY (review: not an independent check - same data, G, regularisation and noise; equal to the batch
    solve with lam_t = 1/q): random-walk state-space smoother on the windows, step sigma KALMAN_Q x sqrt(L_k), the bordered
    nuisance held at its estimate"""
    dd = [d - np.einsum('scg,g->sc', X[w['sta_idx']], sol['g']) for d, w, X in zip(data, wins, CTX['X'])]
    qk = {k: KALMAN_Q * np.sqrt(w['L']) for k, w in enumerate(wins)}
    K = H.kalman_windows(I['Ps'], wins, dd, LAM, qk, damp=DAMP, u_factor=U_FACTOR, prior=swarm_priors(I, wins, swarm),
                         functionals=I['F'])
    rows = []
    for k, w in enumerate(wins):
        for j, nm in enumerate(SURF):
            if K[k]['f_sig'][j] > 0:
                rows.append(dict(k=w['k'], surface=nm, kalman=K[k]['f'][j], kalman_sig=K[k]['f_sig'][j]))
    return pd.DataFrame(rows)


def agreement(R, K):
    """windowed vs time-smoothed values side by side (descriptive; no pass/fail: the smoothed sigma is a posterior sigma and the
    two estimates share the data)"""
    M = R.merge(K, on=['k', 'surface']); M['difference'] = M.value - M.kalman
    M['either_claims'] = M.detected | (np.abs(M.kalman / M.kalman_sig) > Z_DET)
    return M


def triangles(I, wins, data, B, sol):
    rows = []
    for k, w in enumerate(wins):
        P = I['Ps'][w['epoch']]; X = CTX['X'][k]
        for tri, kind in S3.TRIANGLES.items():
            st, ii, C = S3.tri_coeffs(I, tri)
            if not all(s in w['sta'] for s in st):
                continue
            jj = [w['sta'].index(s) for s in st]; obs = np.einsum('qsc,sc->q', C, data[k][jj])
            idx = np.array([3 * j + c for j in jj for c in range(3)]); Cf = C.reshape(2, 9); so = np.sqrt(np.diag(Cf @ w['cov_full'][np.ix_(idx, idx)] @ Cf.T))
            Fm = np.einsum('qsc,scp->qp', C, P.G[ii]); Fg = np.einsum('qsc,scg->qg', C, X[ii])
            pred = Fm @ sol['m'][k] + Fg @ sol['g']; sp = B.fsig(k, Fm, Fg)
            for q, qn in enumerate(('shear_exy', 'areal')):
                rows.append(dict(k=w['k'], label=w['label'], triangle=tri, kind=kind, quantity=qn, observed=obs[q], sig_obs=so[q],
                                 predicted=pred[q], sig_pred=sp[q]))
    return pd.DataFrame(rows)


# ======================================================================== tests P2 / P4 and the random-date null
def tests(I, R, SN=None):
    """P2 / P4 statistics (z of the mean over the tested windows) vs the random-date null (the same statistic in Epoch I 1-yr
    windows that do not touch a tested date; multi-window statistics only from ADJACENT null windows). DESCRIPTIVE: with
    ~7 null windows the smallest attainable p is ~0.12. Window 16 (0-2 months after the M6.4) is judged against the
    same-season identical-inversion null (SN) as well (review: seasonal residuals are spatially coherent)."""
    W = I['W']; z = R.pivot_table(index='k', columns='surface', values='z'); v = R.pivot_table(index='k', columns='surface', values='value')
    nullk = [k for k in range(len(W)) if I['epoch'][k] == 1 and not W.touches_tested[k] and abs(W.L_yr[k] - 1) < 0.05
             and k not in sum(P2_WINDOWS.values(), ())]
    rows = []
    defs = [('P2', nm, ks, 'c_near', 'forward slip-rate increase on the south interface') for nm, ks in P2_WINDOWS.items()]
    defs += [('P2', nm, ks, 'NminusS', 'south episode: c increases, b does not (expect negative)') for nm, ks in P2_WINDOWS.items()]
    defs += [('P4', nm, ks, s_, 'decoupling (+) / relocking (-) after the M6.4') for nm, ks in P4_WINDOWS.items() for s_ in ('c_near', 'b_near', 'NminusS')]
    for test, nm, ks, surf, desc in defs:
        if surf not in z or not all(k in z.index for k in ks):
            continue
        stat = float(np.mean(z.loc[list(ks), surf])) * np.sqrt(len(ks)); n_ = len(ks)
        runs = [nullk[i:i + n_] for i in range(len(nullk) - n_ + 1) if nullk[i + n_ - 1] == nullk[i] + n_ - 1]
        nul = np.array([float(np.mean(z.loc[r, surf])) * np.sqrt(n_) for r in runs if all(k in z.index for k in r)])
        p = float((1 + np.sum(np.abs(nul) >= abs(stat))) / (1 + len(nul))) if len(nul) else np.nan
        row = dict(test=test, name=nm, windows=' '.join(map(str, ks)), surface=surf, value=float(v.loc[list(ks), surf].mean()),
                   z=stat, n_null=len(nul), null_abs_z_95=float(np.percentile(np.abs(nul), 95)) if len(nul) else np.nan,
                   p_random_date=p, p_note='descriptive (rank among few windows)', description=desc)
        if ks == (16,) and SN is not None and surf in SN and SN.event.any():
            q = SN[~SN.event][surf].values; e = float(SN[SN.event][surf].values[0])
            row.update(same_season_event_value=e, same_season_n=len(q), p_same_season=float((1 + np.sum(np.abs(q) >= abs(e))) / (1 + len(q))))
        rows.append(row)
    if 17 in v.index and 18 in v.index:
        for surf in ('c_near', 'b_near'):
            j = SURF.index(surf); F2 = I['F'][2][j]
            d = v.loc[18, surf] - v.loc[17, surf]; s = float(CTX['B'].fsig_multi([(18, F2), (17, -F2)], np.zeros((1, CTX['B'].ng)))[0])
            nul = [(v.loc[nullk[i + 1], surf] - v.loc[nullk[i], surf]) for i in range(len(nullk) - 1) if nullk[i + 1] == nullk[i] + 1]
            rows.append(dict(test='P4', name='relocking 2024 vs 2-12 months', windows='18-17', surface=surf, value=d, z=d / s, n_null=len(nul),
                             null_abs_z_95=np.nan, p_random_date=float((1 + np.sum(np.abs(nul) >= abs(d))) / (1 + len(nul))) if nul else np.nan,
                             p_note='descriptive', description='change of the slip-rate change; random-date null = adjacent Epoch I differences (mm/yr)'))
    return pd.DataFrame(rows)


def annotate(R, SN=None, QZ=None, ref=REF_MAIN):
    """review of the real results: reference column; season-corrected k16 (value minus the mean of the quiet same-season windows
    of the identical single-window inversion; sigma = sqrt(sigma_k16^2 + sd_quiet^2 / n)); k6 trade-off note; z scaled by the rms
    z of the real quiet windows"""
    R = R.copy(); R['reference'] = ref
    R['note'] = [TRADEOFF_K.get(k, '') if s_ in ('b_near', 'c_near', 'NminusS') else '' for k, s_ in zip(R.k, R.surface)]
    if QZ is not None:
        R['z_quiet_scaled'] = [z / QZ.get(s_, np.nan) if s_ in QZ.index else np.nan for z, s_ in zip(R.z, R.surface)]
    if SN is not None and SN.event.any():
        q = SN[~SN.event]; R['season_corrected_value'] = np.nan; R['season_corrected_sig'] = np.nan
        for i, r in R[R.k == 16].iterrows():
            if r.surface in q and r.surface not in ('s1', 's2'):
                R.loc[i, 'season_corrected_value'] = r.value - q[r.surface].mean()
                R.loc[i, 'season_corrected_sig'] = float(np.sqrt(r.sig ** 2 + q[r.surface].var() / len(q)))
    return R


def quiet_rms_z(I, R):
    """noise-scale diagnostic: rms z of the real Epoch I 1-yr windows that touch no tested date (expected ~1)"""
    W = I['W']; ks = [k for k in range(len(W)) if I['epoch'][k] == 1 and not W.touches_tested[k] and abs(W.L_yr[k] - 1) < 0.05
                      and k not in sum(P2_WINDOWS.values(), ())]
    g = R[R.k.isin(ks) & R.z.notna()]; return g.groupby('surface').z.apply(lambda z: float(np.sqrt(np.mean(z ** 2)))).rename(f'rms_z_quiet ({len(ks)} windows)')


def station_changes(I, wins, data, B, sol):
    """model-free velocity changes at the named near-fault stations (fault frame: along-strike x, across y) vs predicted"""
    rows = []
    for k, w in enumerate(wins):
        P = I['Ps'][w['epoch']]; X = CTX['X'][k]
        for s_ in STA_NAMED:
            if s_ not in w['sta']:
                continue
            j = w['sta'].index(s_); ii = I['pos'][s_]; o = data[k][j]; p = P.G[ii] @ sol['m'][k] + X[ii] @ sol['g']
            idx = np.arange(3) + 3 * j; C = w['cov_full'][np.ix_(idx, idx)]
            for nm, vec in (('along_x', np.r_[S0.U, 0.0]), ('across_y', np.r_[S0.V, 0.0])):
                rows.append(dict(k=w['k'], label=w['label'], sta=s_, component=nm, observed=float(vec @ o), sig_obs=float(np.sqrt(vec @ C @ vec)),
                                 predicted=float(vec @ p)))
    return pd.DataFrame(rows)


def block_model(I, wins, data, X, gp, ref=REF_MAIN):
    """independent-parameterisation check: uniform N and S blocks (onshore, within 30 km of the trace) + 'far' + a/u/s1/s2"""
    Pb = {e: H.BlockParam(I['Ps'][e], I['gr'], 30.0, onshore=True) for e in (1, 2)}
    Fb = {e: np.array([Pb[e].F_avg_block('N'), Pb[e].F_avg_block('S'), Pb[e].F_avg_block('N') - Pb[e].F_avg_block('S')]) for e in (1, 2)}
    _, _, R = solve(I, wins, data, X, gp, cross=CTX.get('cross'), ref=ref, Ps=[Pb[w['epoch']] for w in wins], F=Fb)
    return R


def variant_inputs(I, d):
    """inputs with the S1 window tables of another S1 run folder (e.g. variant_shift6: window edges at 20 December)"""
    J = dict(I); W = pd.read_csv(f'{d}/s1_windows.csv', parse_dates=['t0', 't1']); T = pd.read_csv(f'{d}/s1_window_velocities.csv'); T = T[T.set == 'near']
    J.update(W=W, T=T, VT=pd.read_csv(f'{d}/s1_window_velocities_bytau.csv.gz'), PR=pd.read_csv(f'{d}/s1_post_unit_rates.csv.gz'),
             sfac=T[['sta', 'comp', 'station_factor']].drop_duplicates(['sta', 'comp']).set_index(['sta', 'comp']).station_factor.to_dict(),
             span_k={nm: [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(a0) and w.t1 <= pd.Timestamp(a1)] for nm, (a0, a1) in S3.SPANS.items()},
             kind=[H.noise_kind(L) for L in W.L_yr], epoch=[1 if e == 'I' else 2 for e in W.epoch])
    return J


def season_null(I, out, tau):
    """identical inversion (Epoch II operator, kind 'two') of the Dec 20 - Feb 20 windows of the quiet years (S4 two-month table)"""
    f = f'{out}/s4_twomonth_velocities.csv'
    if not os.path.exists(f):
        return None
    vt = pd.read_csv(f); vt['t0'] = vt.t0.astype(str); quiet, ev = __import__('sci_ffslip_s4_calibration').season_windows(vt)
    st_ref, v_ref, Le, cover, full = S3.secular(I, REF_MAIN, tau); pos = {s: i for i, s in enumerate(st_ref)}; rows = []
    for t in quiet + [ev]:
        g = vt[(vt.t0 == t) & (vt.coverage == 'ok')].pivot_table(index='sta', columns='comp', values='v')
        st = [s for s in g.index if s in pos and I['dtr'][I['pos'][s]] <= NET_RADIUS and np.all(np.isfinite(g.loc[s].reindex(list(H.COMP)).values))]
        if len(st) < 8:
            continue
        ii = np.array([I['pos'][s] for s in st]); d = np.array([g.loc[s, list(H.COMP)].values - v_ref[pos[s]] for s in st])
        sig = np.array([[float(S1.sig_dv(1 / 6, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) * I['a_kind'][('two', c)] for c in H.COMP] for s in st])
        op = H.Operator(I['Ps'][2], ii, sig, LAM, corr=I['corr_kind']['two'], damp=DAMP, u_factor=U_FACTOR, want_R=False)
        m = op.solve(d); F = I['F'][2]; s = op.fsig(F, 'noise')[0]
        rows.append(dict(window=t, event=t == ev, **{f'{nm}': float(F[j] @ m) for j, nm in enumerate(SURF) if s[j] > 0},
                         **{f'{nm}_sig': float(s[j]) for j, nm in enumerate(SURF) if s[j] > 0}))
    return pd.DataFrame(rows)


# ======================================================================== synthetic histories
def truth_rates(I, name):
    """per S1 window: true c1 slip-rate field on the fine triangles (mm/yr) and LL rates on a, u"""
    P = I['P']; W = I['W']; nf = len(P.fx); out = []
    for k, w in W.iterrows():
        f = np.zeros(nf)
        if name in ('south_unlock_post2022', 'combined') and w.t0 >= pd.Timestamp('2022-12-20'):
            f = f + 0.25 * 30.0 * (P.f_surf == 'c')                                      # south unlocks by 0.25 (forward slip)
        if name in ('south_episode_2016_18', 'combined'):
            ov = max(0.0, (min(w.t1, pd.Timestamp('2018-06-20')) - max(w.t0, pd.Timestamp('2016-06-20'))).days) / (w.t1 - w.t0).days
            f = f + 10.0 * ov * ((P.f_surf == 'c') & (P.f_dtr <= 30) & ~P.f_off)
        out.append(f)
    return np.array(out)


def truth_velocities(I, name):
    Gc1 = I['gr']['G_int'][:, :, :, 0]; F = truth_rates(I, name)
    return np.array([np.einsum('nkf,f->nk', Gc1, f.astype(np.float32)).astype(float) for f in F]), F


def truth_functionals(I, wins, Ftrue, ref=REF_MAIN):
    """true window values relative to the SAME reference the inversion uses (time-weighted over its windows, full coverage)"""
    P = I['P']; ks = I['span_k'][ref]; L = I['W'].L_yr.values; fref = (Ftrue[ks] * L[ks, None]).sum(0) / L[ks].sum()
    rows = []
    for w in wins:
        f = Ftrue[w['k']] - fref; b = (P.fA * P.f_near * (P.f_surf == 'b')); c = (P.fA * P.f_near * (P.f_surf == 'c'))
        tb = float(np.sum(b * f) / b.sum()); tc = float(np.sum(c * f) / c.sum())
        rows += [dict(k=w['k'], surface='b_near', true=tb), dict(k=w['k'], surface='c_near', true=tc), dict(k=w['k'], surface='NminusS', true=tb - tc)]
    return pd.DataFrame(rows)


def noise_velocities(I, rng, nW):
    """independent window-velocity noise (nW, nsta_all, 3) with the per-kind parametric covariance on the near stations"""
    keep = CTX['keep']; ii = np.array([I['pos'][s] for s in keep]); out = np.zeros((nW, len(I['sta_all']), 3))
    for k in range(nW):
        sig = window_sigma(I, keep, k); _, Ct, _ = H.data_cov(sig, (0, 1, 2), I['corr_kind'][I['kind'][k]], ii)
        out[k, ii] = (np.linalg.cholesky(Ct) @ rng.standard_normal(Ct.shape[0])).reshape(-1, 3)
    return out


def run_synth(args):
    name, j0, nr = args; I = CTX['I']; nW = len(I['W']); Vt, Ft = truth_velocities(I, name); rows = []
    rng = np.random.default_rng(zlib.crc32(f'{name}|{j0}'.encode()))
    for j in range(j0, j0 + nr):
        V = Vt + (noise_velocities(I, rng, nW) if j > 0 else 0.0)
        wins, data, aux = build(I, TAU_MAIN, vel=V); X, gn, gp = nuisance(I, wins, TAU_MAIN, aux['wref'])
        B, sol, R = solve(I, wins, data, X, gp, cross=aux['cross'])
        R = R.merge(truth_functionals(I, wins, Ft, aux['ref']), on=['k', 'surface'], how='left'); R['history'] = name; R['real'] = j
        rows.append(R)
    return pd.concat(rows, ignore_index=True)


def synth_stage(I, a, out, sfx):
    from multiprocessing import Pool
    wins, data, aux = build(I, TAU_MAIN); CTX['keep'] = aux['keep']
    nreal = a.nreal; chunk = max(1, nreal // a.procs); hist = ('null_history', 'south_unlock_post2022', 'south_episode_2016_18', 'combined')
    jobs = [(h, j0, min(chunk, nreal + 1 - j0)) for h in hist for j0 in range(0, nreal + 1, chunk)]
    t0 = time.time()
    with Pool(a.procs) as p:
        R = pd.concat(p.map(run_synth, jobs), ignore_index=True)
    R.to_csv(f'{out}/s5_synthetic_windows.csv.gz', index=False)
    n = R[R.real > 0]; nf = R[R.real == 0]
    fp = n[(n.history == 'null_history') & n.z.notna()].groupby('surface').detected.mean().rename('false_positive_rate')
    zr = n[n.history == 'null_history'].groupby('surface').z.apply(lambda z: float(np.sqrt(np.nanmean(z ** 2)))).rename('null_rms_z')
    rec = n[n.true.notna()].groupby(['history', 'surface', 'k']).agg(true=('true', 'first'), mean=('value', 'mean'), sd=('value', 'std'),
                                                                     sig=('sig', 'mean'), det=('detected', 'mean')).reset_index()
    rec = rec.merge(nf[['history', 'surface', 'k', 'value']].rename(columns={'value': 'noise_free'}), on=['history', 'surface', 'k'])
    S = pd.concat([fp, zr], axis=1).reset_index(); S.to_csv(f'{out}/s5_synthetic_summary.csv', index=False)
    rec.to_csv(f'{out}/s5_synthetic_recovery.csv', index=False); fig_synth(rec, f'{FIG}/ffslip_s5_synthetic{sfx}.png')
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
    print(f'S5 synthetic stage: {nreal} realisations per history in {time.time() - t0:.0f} s')
    print('null history: false-positive rate (|z| > %g) and rms z per surface:\n' % Z_DET + S.round(3).to_string(index=False))
    show = rec[(rec.true.abs() > 0.5) | rec.k.isin([8, 9, 16, 17, 18])]
    print('recovery (true vs noise-free / mean / sd, detection fraction) where the truth is non-zero:\n' +
          show[show.history != 'null_history'].round(2).to_string(index=False), flush=True)


# ======================================================================== real stage
def run_variant(args):
    lab, tau, ref, radius, drop, swarm, cme = args; I = CTX['I']
    wins, data, aux = build(I, tau, ref, radius, drop, vel=CTX.get('fake_vel'))
    X, gn, gp = nuisance(I, wins, tau, aux['wref'], cme); B, sol, R = solve(I, wins, data, X, gp, swarm, aux['cross'], ref)
    R['variant'] = lab; R['tau'] = tau; R['q2014_change'] = float(sol['g'][0]); R['q2014_rel_change'] = float(sol['g'][0]) / I['amp_tau'][tau]
    return R


def real_stage(I, a, out, sfx):
    from multiprocessing import Pool
    if not os.path.exists(f'{out}/s5_synthetic_summary.csv'):
        raise SystemExit(f'S5 real stage refused: run the synthetic stage first ({out}/s5_synthetic_summary.csv missing)')
    SS = pd.read_csv(f'{out}/s5_synthetic_summary.csv')
    if a.fake_data:
        Vt, Ft = truth_velocities(I, 'combined'); wins0, _, aux0 = build(I, TAU_MAIN); CTX['keep'] = aux0['keep']
        CTX['fake_vel'] = Vt + noise_velocities(I, np.random.default_rng(3), len(I['W']))
        print('FAKE DATA: window velocities = combined history (south unlocking 0.25 after 2022 + 2016-18 south episode) + noise', flush=True)
    wins, data, aux = build(I, TAU_MAIN, vel=CTX.get('fake_vel')); X, gn, gp = nuisance(I, wins, TAU_MAIN, aux['wref']); CTX['X'] = X
    CTX['cross'] = aux['cross']; B, sol, R = solve(I, wins, data, X, gp, cross=aux['cross']); CTX['B'] = B
    K = kalman(I, wins, data, B, sol); AG = agreement(R, K); TR = triangles(I, wins, data, B, sol); STc = station_changes(I, wins, data, B, sol)
    SN = season_null(I, out, TAU_MAIN); TS = tests(I, R, SN); QZ = quiet_rms_z(I, R); BL = block_model(I, wins, data, X, gp)
    # independent window edges: S1 variant_shift6 (20 December edges)
    SH = None; dsh = f'{OUT0}/variant_shift6'
    if os.path.exists(f'{dsh}/s1_window_velocities_bytau.csv.gz'):
        J = variant_inputs(I, dsh); COV_CACHE.clear()
        vel = None
        if a.fake_data:
            Vs, _ = truth_velocities(J, 'combined'); CTXk = CTX.get('keep'); CTX['keep'] = build(J, TAU_MAIN)[2]['keep']
            vel = Vs + noise_velocities(J, np.random.default_rng(4), len(J['W'])); CTX['keep'] = CTXk
        w6, d6, a6 = build(J, TAU_MAIN, vel=vel); X6, _, g6 = nuisance(J, w6, TAU_MAIN, a6['wref'])
        J['F'] = I['F']; _, _, SH = solve(J, w6, d6, X6, g6, cross=a6['cross']); COV_CACHE.clear()
    taus = (TAU_MAIN,) if a.smoke else TAUS
    near30 = [s for s in aux['keep'] if I['dtr'][I['pos'][s]] <= 30] if not a.smoke else ['P161', 'P160']
    jobs = [(f'tau {t:g}', t, REF_MAIN, NET_RADIUS, (), 'prior', False) for t in taus if t != TAU_MAIN]
    jobs += [(f'radius {r:g}', TAU_MAIN, REF_MAIN, r, (), 'prior', False) for r in RADII]
    jobs += [('reference secular 2008-2021', TAU_MAIN, 'secular', NET_RADIUS, (), 'prior', False), ('swarm free', TAU_MAIN, REF_MAIN, NET_RADIUS, (), 'free', False),
             ('CME translation k14/16/18', TAU_MAIN, REF_MAIN, NET_RADIUS, (), 'prior', True)]
    jobs += [(f'drop {s}', TAU_MAIN, REF_MAIN, NET_RADIUS, (s,), 'prior', False) for s in near30]
    with Pool(a.procs) as p:
        V = pd.concat(p.map(run_variant, jobs), ignore_index=True)
    R = annotate(R, SN, QZ)
    for df in (K, AG, TR, STc, TS, BL):
        df['reference'] = REF_MAIN
    V['reference'] = np.where(V.variant.str.startswith('reference secular'), 'secular', REF_MAIN)
    R.to_csv(f'{out}/s5_history.csv', index=False); K.to_csv(f'{out}/s5_time_smoothing.csv', index=False); AG.to_csv(f'{out}/s5_windowed_vs_smoothed.csv', index=False)
    TR.to_csv(f'{out}/s5_triangles.csv', index=False); STc.to_csv(f'{out}/s5_station_changes.csv', index=False); TS.to_csv(f'{out}/s5_tests.csv', index=False)
    V.to_csv(f'{out}/s5_variants.csv', index=False); BL.to_csv(f'{out}/s5_blocks.csv', index=False)
    np.savez_compressed(f'{out}/s5_fields.npz', **{f'm{k}': sol['m'][k] for k in range(len(wins))}, g=sol['g'], epoch=np.array([w['epoch'] for w in wins]),
                        reference=REF_MAIN)
    if SN is not None:
        SN.assign(reference=REF_MAIN).to_csv(f'{out}/s5_season_null.csv', index=False)
    if SH is not None:
        SH.assign(reference=REF_MAIN).to_csv(f'{out}/s5_shift6_history.csv', index=False)
    maps = [I['Ps'][w['epoch']].c1_fine(sol['m'][k]) for k, w in enumerate(wins)]
    fig_timeseries(I, R, K, f'{FIG}/ffslip_s5_timeseries{sfx}.png', SH, (J if SH is not None else None)); fig_maps(I, wins, maps, f'{FIG}/ffslip_s5_maps{sfx}.png')
    fig_triangles(TR, f'{FIG}/ffslip_s5_triangles{sfx}.png'); fig_tests(TS, f'{FIG}/ffslip_s5_tests{sfx}.png')
    pd.set_option('display.width', 240); pd.set_option('display.max_rows', 400)
    print('\n==== S5 SUMMARY (for NOTES)' + (' -- FAKE DATA, NOT A RESULT' if a.fake_data else '') + ' ====')
    print(f'reference {REF_MAIN} (plan 1.3); q2014 amplitude change {sol["g"][0]:+.4f} (S1 {I["amp_tau"][TAU_MAIN]:.4f}, prior sigma {gp[0]:.4f}); '
          f'synthetic null calibration:\n' + SS.round(3).to_string(index=False))
    print('noise-scale diagnostic, real quiet windows:\n' + QZ.round(2).to_string())
    print('history (main: tau 300, W0 reference, 100 km; z vs the parametric null):\n' +
          R[R.surface.isin(['b_near', 'c_near', 'NminusS', 'a', 'u', 's1', 's2'])].pivot_table(index=['k', 'label'], columns='surface', values='z').round(2).to_string())
    print('values (mm/yr, + forward = coupling decrease):\n' + R.pivot_table(index='k', columns='surface', values='value').round(2).to_string())
    print('two-block uniform model (onshore N / S within 30 km; independent parameterisation), z:\n' + BL.pivot_table(index='k', columns='surface', values='z').round(2).to_string())
    if SH is not None:
        print('independent window edges (S1 variant_shift6, 20 December edges), z:\n' +
              SH[SH.surface.isin(['b_near', 'c_near', 'NminusS'])].pivot_table(index=['label'], columns='surface', values='z').round(2).to_string())
    print('tests P2 / P4 vs the random-date null (p descriptive; window 16 also vs the same-season null):\n' + TS.round(3).to_string(index=False))
    print(f'time-smoothing sensitivity (random-walk smoother, step sigma {KALMAN_Q} mm/yr x sqrt(L); NOT an independent check), windows where '
          f'either claims a change:\n' + AG[AG.either_claims][['k', 'label', 'surface', 'value', 'sig', 'kalman', 'kalman_sig', 'difference']].round(2).to_string(index=False))
    if SN is not None:
        print('same-season null for the 0-2 month window (identical inversion, quiet Dec 20 - Feb 20 windows):\n' + SN.round(2).to_string(index=False))
    print('model-free crossing-triangle shear change (nstrain/yr) vs predicted:\n' +
          TR[(TR.kind == 'crossing') & (TR.quantity == 'shear_exy')].pivot_table(index='k', columns='triangle', values=['observed', 'predicted']).round(0).to_string())
    print('model-free station changes (along-strike x, mm/yr) vs predicted:\n' +
          STc[STc.component == 'along_x'].pivot_table(index='k', columns='sta', values=['observed', 'predicted']).round(2).to_string())
    sv = V[V.surface.isin(['c_near', 'b_near', 'NminusS']) & V.k.isin([5, 6, 7, 8, 16, 17, 18])]
    print('variants (z):\n' + sv.pivot_table(index=['variant'], columns=['surface', 'k'], values='z').round(1).to_string())
    print('q2014 change by variant:\n' + V.groupby('variant')[['q2014_change', 'q2014_rel_change']].first().round(4).to_string())
    print('offshore interface: not interpreted (sigma x%.2f in S2)' % I['off_infl'])


# ======================================================================== figures
def fig_timeseries(I, R, K, fn, SH=None, J=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W = I['W']; mid = {k: W.t0[k] + (W.t1[k] - W.t0[k]) / 2 for k in range(len(W))}
    surfs = [('b_near', 'north interface (b, near)'), ('c_near', 'south interface (c, near)'), ('NminusS', 'N - S contrast'),
             ('a', 'slab fault a (Epoch II)'), ('u', 'upper-plate fault u (Epoch II)'), ('s1', 'swarm patch s1'), ('s2', 'swarm patch s2')]
    fig, ax = plt.subplots(len(surfs), 1, figsize=(12, 2.1 * len(surfs)), sharex=True)
    for a, (s, lab) in zip(ax, surfs):
        g = R[R.surface == s].sort_values('k'); kk = K[K.surface == s].sort_values('k')
        for _, r in g.iterrows():
            a.fill_between([W.t0[r.k], W.t1[r.k]], r.value - r.sig, r.value + r.sig, color='#0072B2', alpha=0.25, lw=0)
            a.plot([W.t0[r.k], W.t1[r.k]], [r.value, r.value], color='#0072B2', lw=1.5)
            if r.detected:
                a.plot(mid[r.k], r.value, 'r*', ms=9)
        if len(kk):
            a.errorbar([mid[k] for k in kk.k], kk.kalman, yerr=kk.kalman_sig, fmt='o', color='#D55E00', ms=3, lw=0.8, label='time-smoothed (sensitivity)')
        if SH is not None:
            h = SH[SH.surface == s]
            for _, r in h.iterrows():
                a.plot([J['W'].t0[r.k], J['W'].t1[r.k]], [r.value, r.value], color='#009E73', lw=1.2, ls='--', label='_')
            a.plot([], [], color='#009E73', ls='--', label='window edges 20 Dec (S1 shift6)')
        if 'season_corrected_value' in g:
            h16 = g[(g.k == 16) & g.season_corrected_value.notna()]
            for _, r in h16.iterrows():
                a.errorbar(mid[16], r.season_corrected_value, yerr=r.season_corrected_sig, fmt='D', color='k', ms=5, label='0-2 months, season-corrected')
        for k6, txt in TRADEOFF_K.items():
            if s in ('b_near', 'c_near', 'NminusS') and k6 < len(W):
                a.axvspan(W.t0[k6], W.t1[k6], color='0.85', zorder=0); a.text(W.t0[k6], a.get_ylim()[0], 'trades off with\nM6.8 postseismic', fontsize=6, va='bottom')
        for d, nm in EVENTS.items():
            a.axvline(pd.Timestamp(d), color='0.5', lw=0.7, ls='--')
        a.axhline(0, color='0.6', lw=0.6); a.set_ylabel('mm/yr', fontsize=8); a.set_title(lab, fontsize=8, loc='left')
    ax[0].legend(fontsize=7, loc='upper left')
    for d, nm in EVENTS.items():
        ax[0].text(pd.Timestamp(d), ax[0].get_ylim()[1], nm, fontsize=6, rotation=90, va='top')
    fig.suptitle('S5 slip-rate change relative to W0 (2008-06..2013-06) (+ forward = coupling decrease; band 1 sigma; star |z| > 2; diamond: 0-2 months season-corrected)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_maps(I, wins, maps, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = I['P']; n = len(wins); nc = 5; nr = int(np.ceil(n / nc)); vmax = max(np.percentile(np.abs(np.concatenate(maps)), 99), 1e-3)
    fig, ax = plt.subplots(nr, nc, figsize=(3.2 * nc, 3.4 * nr), squeeze=False)
    coast = S3.coast_xy()
    for a, w, m in zip(ax.ravel(), wins, maps):
        im = a.scatter(P.fx, P.fy, c=np.where(P.f_off, np.nan, m), s=1, cmap='RdBu_r', vmin=-vmax, vmax=vmax, rasterized=True)
        for cx, cy in coast:
            a.plot(cx, cy, color='0.3', lw=0.5)
        a.plot([S0.FX0, S0.FX1], [0, 0], 'k-', lw=1); a.set_xlim(-40, 100); a.set_ylim(-80, 60); a.set_aspect('equal')
        a.set_title(w['label'] + (' (Epoch II)' if w['epoch'] == 2 else ''), fontsize=7); a.tick_params(labelsize=6)
    for a in ax.ravel()[n:]:
        a.axis('off')
    fig.colorbar(im, ax=ax, shrink=0.5, label='slip-rate change (mm/yr, + forward); offshore blank (not interpreted)')
    fig.suptitle('S5 slip-rate change per window relative to W0 (2008-06..2013-06) (true scale)', fontsize=10); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_triangles(TR, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tris = list(S3.TRIANGLES); fig, ax = plt.subplots(len(tris), 1, figsize=(11, 1.9 * len(tris)), sharex=True)
    for a, t in zip(ax, tris):
        g = TR[(TR.triangle == t) & (TR.quantity == 'shear_exy')].sort_values('k')
        a.errorbar(g.k - 0.1, g.observed, yerr=g.sig_obs, fmt='ko', ms=3, label='observed'); a.errorbar(g.k + 0.1, g.predicted, yerr=g.sig_pred, fmt='s', color='#D55E00', ms=3, label='predicted')
        a.axhline(0, color='0.6', lw=0.6); a.set_title(f'{t} ({S3.TRIANGLES[t]}): e_xy change (nstrain/yr)', fontsize=8, loc='left')
    ax[0].legend(fontsize=7); ax[-1].set_xlabel('window index k (S1 windows)')
    fig.suptitle('S5 triangle shear-strain-rate change per window, observed vs predicted', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_tests(TS, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(TS) + 1.5)); y = np.arange(len(TS))
    ax.barh(y, TS.z, color=['#D55E00' if t == 'P4' else '#0072B2' for t in TS.test]); ax.plot(TS.null_abs_z_95, y, 'k|', ms=12, label='95 % |z| random-date null')
    ax.plot(-TS.null_abs_z_95, y, 'k|', ms=12); ax.set_yticks(y); ax.set_yticklabels([f'{r.test} {r.name} [{r.surface}]' for r in TS.itertuples()], fontsize=7)
    ax.axvline(0, color='0.5', lw=0.6); ax.set_xlabel('z'); ax.legend(fontsize=7); ax.invert_yaxis()
    ax.set_title('S5 tests P2 (south episodes) and P4 (post-2022) vs the random-date null', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_synth(rec, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hs = [h for h in rec.history.unique() if h != 'null_history']; fig, ax = plt.subplots(len(hs), 3, figsize=(14, 2.6 * len(hs)), squeeze=False)
    for i, h in enumerate(hs):
        for j, s in enumerate(('b_near', 'c_near', 'NminusS')):
            g = rec[(rec.history == h) & (rec.surface == s)].sort_values('k'); a = ax[i, j]
            a.step(g.k, g.true, where='mid', color='k', label='true'); a.errorbar(g.k, g['mean'], yerr=g.sd, fmt='o', ms=3, color='#0072B2', label='recovered mean +- sd')
            a.plot(g.k, g.noise_free, 'x', color='#D55E00', label='noise-free'); a.set_title(f'{h}: {s}', fontsize=8); a.axhline(0, color='0.6', lw=0.5)
    ax[0, 0].legend(fontsize=6); fig.suptitle('S5 synthetic recovery of known histories (window index k; mm/yr)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='all', choices=['synth', 'real', 'all'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--fake-data', action='store_true'); ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--nreal', type=int, default=100); a = ap.parse_args(); a.procs = min(a.procs, 6)
    if a.smoke:
        a.nreal = min(a.nreal, 6)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True); t0 = time.time(); I = load(a); CTX['I'] = I
    print(f'S5 inputs loaded ({time.time() - t0:.0f} s): {len(I["W"])} windows, kinds {I["kind"]}', flush=True)
    if a.stage in ('synth', 'all'):
        synth_stage(I, a, out, sfx)
    if a.stage in ('real', 'all'):
        real_stage(I, a, out, sfx)
    print('saved', out, f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

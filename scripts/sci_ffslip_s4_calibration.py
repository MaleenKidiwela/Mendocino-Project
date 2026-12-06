#!/usr/bin/env python3
"""Ferndale slip history, stage S4: calibration of the 2022 post-M6.4 window against Shelly et al. (2024) (plan section 5,
must-fixes 6-7 of the final check). 2026-12-03. NOT REVIEWED (code review before any real-data run).

(i)  Inversion of Shelly's 2-month GNSS offsets (gnss_displacements_122122_022823.txt, Dec 21 2022 - Feb 28 2023, mm, their
     sigmas) with our Epoch II surfaces (b / c split at the trace, a and u free, s2), S2 regularisation (lam 0.1, damping 0.3 x
     lam), U at low weight -> moment, centroid, N/S split, a / u potency; compared with Shelly's afterslip model
     (ps_slip_dist_outfile.txt mapped onto our mesh, convergence rake) and with Shelly's model predicted at the stations.
(ii) Our S1 trajectory-model window rates after the M6.4 (0-2 months, 2-12 months) minus the 2008-2021 secular rate, times the
     window length, vs Shelly's offsets at common stations (NOTE: our free 2022 step holds the first ~day of afterslip, and
     Shelly's span is 69 d vs our 61 d window).
(iii) Same-season null (random-date null over the same calendar window): the identical inversion of the Dec 20 - Feb 20
     window velocity change in every quiet year (S1 trajectory model refitted with 2-month windows, network amplitudes fixed at
     the S1 tau-300 values; stage 'twomonth' writes s4_twomonth_velocities.csv), statistics = near-fault interface potency
     (within 30 km of the trace) total / south / north, a, u, and the moment-equivalent Mw.
(iv) Stop rule (plan must-fix 6): a Shelly-like synthetic (Shelly slip pattern, log(1 + t/10 d) decay, Mw ~6.2 over 69 d) is
     added to every same-season quiet-year data vector (real noise) and inverted identically; GO for the short-episode part if
     the median recovered near-fault potency exceeds the 95 % level of the same-season null AND >= 50 % of the realisations do;
     otherwise NO-GO (report bounds; the multi-year history S5 continues).
Data covariance of a window velocity change relative to the reference: per-kind parametric model (S2, kind 'two') for the
  2-month window, plus the reference (secular) velocity error added in quadrature (independent approximation, small).
Stages: twomonth (S1 refit; reads raw series), null (needs twomonth; same-season null + stop rule; prints GO / NO-GO), real
  (refuses without s4_null.csv and s4_stoprule.json; Shelly inversion, rate comparison, the post-M6.4 window vs the null).
  --fake-data: all data replaced by known forward models + parametric noise (code-path test; .../fake/).
Outputs: data/sci/ferndale_slip/s4_* (smoke: .../smoke/, fake: .../fake/); figures/ffslip_s4_*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s4_calibration.py --stage twomonth|null|real|all [--smoke] [--fake-data] [--procs 6]
"""
import os
import sys
import json
import time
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
import sci_ffslip_s2_resolution as S2                                    # noqa: E402  (shelly_on_mesh, tf_value)
import sci_ffslip_s3_state as S3                                         # noqa: E402  (secular reference, inputs)

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
LAM, DAMP, U_FACTOR = 0.1, 0.3, 3.0
NET_RADIUS = 100.0
NEAR_RAD = 30.0                       # km from the trace: 'near-fault' potency statistics
T22 = S1.mjd('2022-12-20') + 0.441    # M6.4 origin (mjd)
TAU_AS = 10.0                         # d, Shelly-like log decay
SHELLY_SPAN_D = 69.0                  # Dec 21 2022 - Feb 28 2023
EVENT_T0 = '2022-12-20'
MU = 30e9
STATS = ('pot_near', 'pot_near_S', 'pot_near_N', 'pot_a', 'pot_u')
CTX = {}


class A:
    def __init__(self, smoke):
        self.smoke = smoke


# ======================================================================== inputs
def load(a):
    I = S3.load_inputs(A(a.smoke)); I['P2'] = H.Param(I['geo'], I['gr'], 2)
    NM = pd.read_csv(f'{OUT0}/s2_noise_model.csv'); nm = NM[NM.fit == 'two'].set_index('comp')
    I['corr_two'] = H.CorrModel(I['gr']['sta_e'], I['gr']['sta_n'], {c: (float(nm.loc[c, 'rho']), float(nm.loc[c, 'ell_km'])) for c in H.COMP})
    I['a_two'] = {c: float(nm.loc[c, 'a']) for c in H.COMP}
    st, v, Le, cover, full = S3.secular(I, 'secular', S3.TAU_MAIN); I['ref'] = dict(sta=st, v=v, Le=Le)
    P2 = I['P2']; near = P2.f_dtr <= NEAR_RAD; I['shelly_mm'] = S2.shelly_on_mesh(P2)
    I['F'] = {'pot_near': P2.F_pot(near), 'pot_near_S': P2.F_pot(near & (P2.f_surf == 'c')), 'pot_near_N': P2.F_pot(near & (P2.f_surf == 'b')),
              'pot_a': P2.F_panels('a'), 'pot_u': P2.F_panels('u')}
    return I


def ref_sigma(I, stas):
    """(n, 3) sigma of the secular reference velocity (S1 noise table at L_eff, / sqrt 2, station factor, a(1 yr))"""
    pos = {s: i for i, s in enumerate(I['ref']['sta'])}; out = np.full((len(stas), 3), np.nan)
    for j, s in enumerate(stas):
        if s in pos:
            L = I['ref']['Le'][pos[s]]
            out[j] = [float(S1.sig_dv(L, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) * I['a1'][c] for c in H.COMP]
    return out


def window_data(I, vt, t0):
    """velocity change of one 2-month window (rows of the twomonth table starting at t0) relative to the secular reference, for
    stations within NET_RADIUS -> dict(sta, sta_idx, d (n, 3), sig (n, 3))"""
    g = vt[(vt.t0 == t0) & (vt.coverage == 'ok')].pivot_table(index='sta', columns='comp', values='v')
    pos = {s: i for i, s in enumerate(I['ref']['sta'])}
    st = [s for s in g.index if s in pos and np.all(np.isfinite(g.loc[s].reindex(list(H.COMP)).values)) and I['dtr'][I['pos'][s]] <= NET_RADIUS]
    d = np.array([g.loc[s, list(H.COMP)].values - I['ref']['v'][pos[s]] for s in st]).reshape(-1, 3)
    s2 = np.array([[float(S1.sig_dv(1.0 / 6.0, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) * I['a_two'][c] for c in H.COMP] for s in st]).reshape(-1, 3)
    sig = np.sqrt(s2 ** 2 + ref_sigma(I, st) ** 2)
    return dict(sta=st, sta_idx=np.array([I['pos'][s] for s in st], int), d=d, sig=sig)


def invert(I, wd, d=None):
    op = H.Operator(I['P2'], wd['sta_idx'], wd['sig'], LAM, corr=I['corr_two'], damp=DAMP, u_factor=U_FACTOR, want_R=False)
    m = op.solve(wd['d'] if d is None else d); return op, m


def stats(I, op, m, L):
    out = {}
    for k in STATS:
        F = I['F'][k]; out[k] = float(F @ m) if m.ndim == 1 else F @ m; out[f'{k}_sig'] = float(op.fsig(F, 'noise')[0][0])
    pot = out['pot_near']; M0 = MU * np.abs(pot) * 1e6 * 1e-3 * L                 # km^2 mm/yr -> m^3/yr x yr
    out['Mw_near'] = np.where(M0 > 0, (np.log10(np.maximum(M0, 1)) - 9.1) / 1.5, np.nan)
    return out


# ======================================================================== Shelly-like synthetic
def shelly_rate(I, m0, m1):
    """station velocity (nsta_all, 3; mm/yr) of the Shelly afterslip model over [m0, m1] (log decay, slip = Shelly at 69 d)"""
    f = (S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m1) - S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m0)) / ((m1 - m0) / 365.25)
    return np.einsum('nkf,f->nk', I['gr']['G_int'][:, :, :, 0], I['shelly_mm'].astype(np.float32)).astype(float) * float(f)


def shelly_disp(I):
    """station displacement (mm) of Shelly's model over its 69-day span"""
    return np.einsum('nkf,f->nk', I['gr']['G_int'][:, :, :, 0], I['shelly_mm'].astype(np.float32)).astype(float)


# ======================================================================== stage: two-month refit
def twomonth_stage(I, a, out):
    """S1 trajectory model refitted with 2-month windows (network amplitudes fixed at the S1 tau-300 values): window velocities
    for the same-season null. Fake: noise-only quiet windows + Shelly-like signal in the post-M6.4 window."""
    Wn = S1.window_edges(kind='two')
    if a.fake_data:
        rng = np.random.default_rng(11); rows = []
        st = [s for s in I['ref']['sta'] if I['dtr'][I['pos'][s]] <= NET_RADIUS]; ii = np.array([I['pos'][s] for s in st])
        refv = {s: I['ref']['v'][I['ref']['sta'].index(s)] for s in st}
        sig = np.array([[float(S1.sig_dv(1.0 / 6.0, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in st])
        _, Ct, _ = H.data_cov(sig, (0, 1, 2), I['corr_two'], ii); Lc = np.linalg.cholesky(Ct)
        for k, w in Wn.iterrows():
            v = np.array([refv[s] for s in st]) + (Lc @ rng.standard_normal(Lc.shape[0])).reshape(-1, 3)
            if w.t0 == pd.Timestamp(EVENT_T0):
                v = v + shelly_rate(I, w.mjd0, w.mjd1)[ii]
            for j, s in enumerate(st):
                for c, cn in enumerate(H.COMP):
                    rows.append(dict(sta=s, comp=cn, k=k, t0=w.t0.date(), t1=w.t1.date(), L_yr=w.L_yr, v=v[j, c], coverage='ok'))
        T = pd.DataFrame(rows)
    else:
        opt = S1.options((['--smoke'] if a.smoke else []) + ['--tau', '300', '--procs', str(a.procs)])
        near, far = S1.station_lists(a.smoke); meta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
        P = pd.read_csv(f'{OUT0}/smoke/s0_quake_patterns.csv' if a.smoke else f'{OUT0}/s0_quake_patterns.csv')
        t0 = time.time(); cmes, used = S1.common_mode(far, meta, None, a.procs); cme = S1.cme_choice(cmes, opt.cme)
        AM = json.load(open(f'{OUT0}/s1_network_amplitudes.json'))['amp_by_tau']['300']
        cols = S1.net_columns(opt); amp = np.array([AM.get(c[0], 0.0) for c in cols])
        Dn = S1.prepare(near, Wn, cme, opt, meta); rn, _, _ = S1.fit_network(Dn, P, cols, 300.0, fixed_amp=amp)
        T = S1.window_table(rn, Wn, 'near'); print(f'two-month refit: {len(near)} near stations, {time.time() - t0:.0f} s', flush=True)
    T.to_csv(f'{out}/s4_twomonth_velocities.csv', index=False); return T


# ======================================================================== stage: same-season null + stop rule
def season_windows(vt):
    """Dec 20 - Feb 20 windows: quiet-year ones (inside S1.QUIET, not touching tested dates) and the post-M6.4 one"""
    w = vt[['t0', 't1']].drop_duplicates(); w = w[pd.to_datetime(w.t0).dt.month == 12]; t0s = pd.to_datetime(w.t0)
    quiet = []
    for t in t0s:
        inq = any((t >= a0) and (t + pd.Timedelta('62D') <= b0) for a0, b0 in S1.QUIET)
        touch = any(abs((pd.Timestamp(d) - t).days) <= 92 for d in S1.TESTED_NULL)
        if inq and not touch:
            quiet.append(str(t.date()))
    return quiet, EVENT_T0


def null_stage(I, a, out, sfx):
    vt = pd.read_csv(f'{out}/s4_twomonth_velocities.csv'); vt['t0'] = vt.t0.astype(str)
    quiet, ev = season_windows(vt); rows = []
    W = S1.window_edges(kind='two'); Lev = float(W[W.t0 == pd.Timestamp(ev)].L_yr.values[0]); wev = W[W.t0 == pd.Timestamp(ev)].iloc[0]
    syn = []
    for t in quiet:
        wd = window_data(I, vt, t)
        if len(wd['sta']) < 8:
            continue
        op, m = invert(I, wd); s = stats(I, op, m, Lev); rows.append(dict(window=t, nsta=len(wd['sta']), **s))
        dsyn = wd['d'] + shelly_rate(I, wev.mjd0, wev.mjd1)[wd['sta_idx']]           # Shelly-like synthetic + real same-season noise
        ms = op.solve(dsyn); ss = stats(I, op, ms, Lev); syn.append(dict(noise_window=t, **ss))
    N = pd.DataFrame(rows); SY = pd.DataFrame(syn); N.to_csv(f'{out}/s4_null.csv', index=False); SY.to_csv(f'{out}/s4_stoprule_synthetic.csv', index=False)
    wd0 = window_data(I, vt, ev); op0, _ = invert(I, wd0)
    nf = stats(I, op0, op0.solve(shelly_rate(I, wev.mjd0, wev.mjd1)[wd0['sta_idx']]), Lev)                   # noise-free synthetic
    true_pot = float(np.sum(I['P2'].fA * (I['P2'].f_dtr <= NEAR_RAD) * I['shelly_mm']) * shelly_rate_factor(wev))   # injected
    thr_emp = float(np.percentile(N.pot_near, 95)) if len(N) else np.nan
    thr_par = 1.645 * float(nf['pot_near_sig'])                                             # one-sided 95 %, parametric noise
    thr = float(np.nanmax([thr_emp, thr_par]))                                              # review: the larger of the two
    det = float(np.mean(SY.pot_near > thr)) if len(SY) else np.nan; med = float(SY.pot_near.median()) if len(SY) else np.nan
    go = bool(len(N) >= 3 and med > thr and det >= 0.5)
    nat = shelly_native(I)
    rule = dict(go=go, n_null_years=len(N), null_pot_near_95=thr, threshold_empirical_95=thr_emp, threshold_parametric_95=thr_par,
                synthetic_median_pot_near=med, synthetic_detect_frac=det,
                synthetic_noise_free_pot_near=nf['pot_near'], true_pot_near_rate=true_pot, synthetic_Mw_noise_free=float(nf['Mw_near']),
                shelly_Mw_native=nat['Mw_native'], shelly_Mw_on_mesh=nat['Mw_on_mesh'], shelly_frac_on_mesh=nat['frac_on_mesh'],
                note='stop rule (plan must-fix 6): Shelly-like synthetic vs the same-season null; the synthetic uses only the part of '
                     'Shelly\'s model that maps onto our mesh (on-mesh Mw ~5.9 vs native ~6.2): CONSERVATIVE. NO-GO -> report bounds '
                     'for short episodes, the multi-year history (S5) continues', fake=bool(a.fake_data))
    json.dump(rule, open(f'{out}/s4_stoprule.json', 'w'), indent=1, default=float)
    fig_null(N, SY, None, thr, f'{FIG}/ffslip_s4_season_null{sfx}.png')
    pd.set_option('display.width', 220)
    print(f'same-season null ({len(N)} quiet Dec 20 - Feb 20 windows):\n' + N.round(2).to_string(index=False))
    print('Shelly-like synthetic + real same-season noise:\n' + SY.round(2).to_string(index=False))
    print(f'STOP RULE: {"GO" if go else "NO-GO"} for the short-episode part ({rule})', flush=True)
    return rule


def shelly_rate_factor(w):
    m0, m1 = w.mjd0, w.mjd1
    return (S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m1) - S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m0)) / ((m1 - m0) / 365.25)


def shelly_native(I):
    """Shelly's native map potency (triangle map areas x slip) / median cos(dip) of our interface under it -> native Mw (mu 30
    GPa) vs the part that maps onto our fine triangles (review: ~42 % on the mesh; native Mw ~6.17)"""
    tris, slip, cur = [], [], None
    for ln in open(f'{R0}/data/faults/ffm/shelly2024/ps_slip_dist_outfile.txt'):
        if ln.startswith('>'):
            if cur:
                tris.append(cur[:3])
            slip.append(float(ln.split('-Z')[1])); cur = []
        else:
            cur.append(tuple(map(float, ln.split()[:2])))
    if cur:
        tris.append(cur[:3])
    Tr = np.array(tris); s = np.array(slip)[:len(Tr)] * 1e3
    xy = np.stack([np.stack(S0.to_xy(Tr[:, j, 1], Tr[:, j, 0]), 1) for j in range(3)], 1)
    Amap = 0.5 * np.abs(np.cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]))
    P2 = I['P2']; F = I['geo']['ftris'] / 1e3; fxy = np.stack([np.stack(S0.en2xy(F[:, j, 0], F[:, j, 1]), 1) for j in range(3)], 1)
    fAmap = 0.5 * np.abs(np.cross(fxy[:, 1] - fxy[:, 0], fxy[:, 2] - fxy[:, 0])); sh = I['shelly_mm']
    cmed = float(np.median((fAmap / P2.fA)[sh > 0])) if np.any(sh > 0) else 1.0
    pn = float(np.sum(Amap * s)); pm = float(np.sum(fAmap * sh)); mw = lambda M: (np.log10(M) - 9.1) / 1.5      # noqa: E731
    return dict(Mw_native=mw(MU * pn / cmed * 1e3), Mw_on_mesh=mw(MU * float(np.sum(P2.fA * sh)) * 1e3), frac_on_mesh=pm / pn)


# ======================================================================== stage: real (Shelly comparison, event window)
def read_offsets():
    return pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gnss_displacements_122122_022823.txt', sep=r'\s+', comment='#', header=None,
                       names=['lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su', 'sta']).dropna()


def slip_metrics(P, c1, label, a_pot=np.nan, u_pot=np.nan):
    """moment, centroid and N/S split of a c1 slip field (mm) on the fine triangles"""
    pot = P.fA * c1; tot = float(pot.sum()); M0 = MU * abs(tot) * 1e6 * 1e-3; ww = np.clip(pot, 0, None)
    cen = (float(np.sum(ww * P.fx) / ww.sum()), float(np.sum(ww * P.fy) / ww.sum()), float(np.sum(ww * P.fz) / ww.sum())) if ww.sum() > 0 else (np.nan,) * 3
    return dict(model=label, potency_km2mm=tot, M0_Nm=M0, Mw=(np.log10(M0) - 9.1) / 1.5 if M0 > 0 else np.nan, peak_mm=float(c1.max()),
                centroid_x_km=cen[0], centroid_y_km=cen[1], centroid_depth_km=cen[2],
                frac_north=float(np.sum(pot[P.fy > 0]) / tot) if tot else np.nan, pot_a=a_pot, pot_u=u_pot)


def real_stage(I, a, out, sfx):
    for f in ('s4_null.csv', 's4_stoprule.json'):
        if not os.path.exists(f'{out}/{f}'):
            raise SystemExit(f'S4 real stage refused: {out}/{f} missing (run --stage null first)')
    rule = json.load(open(f'{out}/s4_stoprule.json')); N = pd.read_csv(f'{out}/s4_null.csv'); P2 = I['P2']
    # (i) Shelly offsets inverted with our surfaces
    O = read_offsets(); O = O[O.sta.isin(I['pos'])].reset_index(drop=True); ii = np.array([I['pos'][s] for s in O.sta])
    d = O[['de', 'dn', 'du']].values; sig = O[['se', 'sn', 'su']].values
    if a.fake_data:
        d = shelly_disp(I)[ii] + np.random.default_rng(5).standard_normal(d.shape) * sig
    op = H.Operator(P2, ii, sig, LAM, corr=None, damp=DAMP, u_factor=U_FACTOR, want_R=False); m = op.solve(d)
    pred_ours = np.einsum('nkp,p->nk', P2.G[ii], m); pred_sh = shelly_disp(I)[ii]
    msh = op.solve(pred_sh)                                         # review: Shelly-PREDICTED offsets through the same operator
    M = pd.DataFrame([slip_metrics(P2, I['shelly_mm'], 'Shelly afterslip model mapped onto our mesh (reference only)'),
                      slip_metrics(P2, P2.c1_fine(msh), 'our operator on Shelly-model offsets (noise-free; the comparison target)',
                                   float(P2.F_panels('a') @ msh), float(P2.F_panels('u') @ msh)),
                      slip_metrics(P2, P2.c1_fine(m), 'our inversion of the real Shelly offsets', float(P2.F_panels('a') @ m), float(P2.F_panels('u') @ m))])
    wr = lambda p: float(np.sqrt(np.mean(((d - p)[:, :2] / sig[:, :2]) ** 2)))           # noqa: E731
    M['wrms_horizontal'] = [wr(pred_sh), wr(np.einsum('nkp,p->nk', P2.G[ii], msh)), wr(pred_ours)]
    nat = shelly_native(I); M['note'] = [f"native Mw {nat['Mw_native']:.2f}, {100 * nat['frac_on_mesh']:.0f} % of the potency on our mesh", '', '']
    M.to_csv(f'{out}/s4_shelly_comparison.csv', index=False)
    # (ii) S1 window rates after the M6.4 vs the Shelly offsets (common stations)
    T = I['T']; W = I['W']; rows = []
    for k in (16, 17):
        w = W.loc[k]; g = T[(T.k == k) & (T.coverage == 'ok')].pivot_table(index='sta', columns='comp', values='v_raw')
        for s in O.sta:
            if s in g.index and s in I['ref']['sta']:
                vref = I['ref']['v'][I['ref']['sta'].index(s)]; v = g.loc[s, list(H.COMP)].values
                if a.fake_data:
                    v = vref + shelly_rate(I, w.mjd0, w.mjd1)[I['pos'][s]]
                dd = (v - vref) * w.L_yr; r = O[O.sta == s].iloc[0]
                sh = shelly_disp(I)[I['pos'][s]] if a.fake_data else np.array([r.de, r.dn, r.du])      # fake: model offsets
                rows.append(dict(window=w.label, sta=s, ours_E=dd[0], ours_N=dd[1], ours_U=dd[2], shelly_E=sh[0], shelly_N=sh[1], shelly_U=sh[2],
                                 sig_E=r.se, sig_N=r.sn))
    C = pd.DataFrame(rows); C.to_csv(f'{out}/s4_rates_vs_offsets.csv', index=False)
    # (iii) the post-M6.4 2-month window vs the same-season null
    vt = pd.read_csv(f'{out}/s4_twomonth_velocities.csv'); vt['t0'] = vt.t0.astype(str)
    Wt = S1.window_edges(kind='two'); Lev = float(Wt[Wt.t0 == pd.Timestamp(EVENT_T0)].L_yr.values[0])
    wd = window_data(I, vt, EVENT_T0); ope, me = invert(I, wd); se = stats(I, ope, me, Lev)
    two = ('pot_near_N', 'pot_a', 'pot_u')                                  # review: two-sided where the sign is not predicted
    pz = {k: float((1 + np.sum((np.abs(N[k]) >= abs(se[k])) if k in two else (N[k] >= se[k]))) / (1 + len(N))) for k in STATS}
    E = pd.DataFrame([dict(window=EVENT_T0, nsta=len(wd['sta']), **se, **{f'p_{k}': v for k, v in pz.items()})]); E.to_csv(f'{out}/s4_event_window.csv', index=False)
    fig_shelly(I, m, f'{FIG}/ffslip_s4_shelly_maps{sfx}.png'); fig_rates(C, f'{FIG}/ffslip_s4_rates_vs_offsets{sfx}.png')
    fig_null(N, pd.read_csv(f'{out}/s4_stoprule_synthetic.csv'), se, rule['null_pot_near_95'], f'{FIG}/ffslip_s4_season_null{sfx}.png')
    pd.set_option('display.width', 220)
    print('\n==== S4 SUMMARY (for NOTES)' + (' -- FAKE DATA, NOT A RESULT' if a.fake_data else '') + ' ====')
    print(f'stop rule: {"GO" if rule["go"] else "NO-GO"} ({rule})')
    print('(i) Shelly offsets inverted with our Epoch II surfaces vs Shelly afterslip model:\n' + M.round(3).to_string(index=False))
    if len(C):
        for wl, g in C.groupby('window'):
            sl = {c: float(np.sum(g[f'ours_{c}'] * g[f'shelly_{c}']) / np.sum(g[f'shelly_{c}'] ** 2)) for c in ('E', 'N')}
            print(f'(ii) {wl}: {len(g)} common stations; ours/Shelly regression slope E {sl["E"]:.2f} N {sl["N"]:.2f}; rms difference E '
                  f'{np.sqrt(np.mean((g.ours_E - g.shelly_E) ** 2)):.2f} N {np.sqrt(np.mean((g.ours_N - g.shelly_N) ** 2)):.2f} mm')
    print('(iii) post-M6.4 2-month window vs the same-season null (potency km^2 mm/yr; p = rank among quiet years):\n' + E.round(3).to_string(index=False))


# ======================================================================== figures
def fig_null(N, SY, ev, thr, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(N.pot_near, np.zeros(len(N)), 'ko', label='same-season quiet years (null)')
    if len(SY):
        ax.plot(SY.pot_near, np.ones(len(SY)), 's', color='#0072B2', label='Shelly-like synthetic + same-season noise')
    if ev is not None:
        ax.plot([ev['pot_near']], [2], 'r*', ms=14, label='post-M6.4 window')
    ax.axvline(thr, color='k', ls='--', lw=0.8, label='95 % of the null'); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(['null', 'synthetic', 'event'])
    ax.set_xlabel('near-fault interface potency rate (km$^2$ mm/yr, forward slip +)'); ax.legend(fontsize=7)
    ax.set_title('S4 same-season null for the 0-2 month window after the M6.4', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_shelly(I, m, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P2 = I['P2']; fig, ax = plt.subplots(1, 2, figsize=(12, 6)); c1 = P2.c1_fine(m); vmax = max(np.abs(I['shelly_mm']).max(), np.abs(c1).max(), 1e-3)
    for a, val, ttl in zip(ax, (I['shelly_mm'], c1), ('Shelly afterslip model (Dec 21 - Feb 28)', 'our inversion of the Shelly offsets')):
        im = a.scatter(P2.fx, P2.fy, c=val, s=2, cmap='RdBu_r', vmin=-vmax, vmax=vmax, rasterized=True)
        for cx, cy in S3.coast_xy():
            a.plot(cx, cy, color='0.3', lw=0.7)
        a.plot([S0.FX0, S0.FX1], [0, 0], 'k-', lw=1.5); a.set_xlim(-60, 110); a.set_ylim(-85, 95); a.set_aspect('equal'); a.set_title(ttl, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7, label='forward (thrust-sense) slip (mm)')
    fig.suptitle('S4: 2-month afterslip after the M6.4, Shelly model vs our surfaces (offshore not interpreted)', fontsize=10)
    fig.savefig(fn, dpi=110); plt.close(fig)


def fig_rates(C, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for a, (wl, g) in zip(ax, C.groupby('window')):
        for c, col in (('E', '#0072B2'), ('N', '#D55E00')):
            a.errorbar(g[f'shelly_{c}'], g[f'ours_{c}'], xerr=g[f'sig_{c}'], fmt='o', color=col, ms=3, label=c)
        lim = max(np.abs(g[['shelly_E', 'shelly_N', 'ours_E', 'ours_N']].values).max(), 1); a.plot([-lim, lim], [-lim, lim], 'k-', lw=0.5)
        a.set_xlabel('Shelly 2-month offset (mm)'); a.set_ylabel('our (window rate - secular) x window length (mm)'); a.set_title(wl, fontsize=9); a.legend(fontsize=7)
    fig.suptitle('S4: our trajectory-model rates after the M6.4 vs the Shelly offsets', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='all', choices=['twomonth', 'null', 'real', 'all'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--fake-data', action='store_true'); ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args(); a.procs = min(a.procs, 6)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True); t0 = time.time(); I = load(a)
    if a.stage in ('twomonth', 'all'):
        twomonth_stage(I, a, out)
    if a.stage in ('null', 'all'):
        null_stage(I, a, out, sfx)
    if a.stage in ('real', 'all'):
        real_stage(I, a, out, sfx)
    print('saved', out, f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

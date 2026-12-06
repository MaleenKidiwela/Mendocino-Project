#!/usr/bin/env python3
"""Fable code review checks (2026-12-03) of the 2014-15 separation scripts (read-only; no outputs written)."""
import sys
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'; sys.path.insert(0, f'{R0}/scripts'); OUT = f'{R0}/data/sci/ferndale_slip'
import sci_ffslip_2014_step0 as ST  # noqa: E402
import sci_ffslip_s5_history as S5  # noqa: E402
import sci_ffslip_s1_velocities as S1  # noqa: E402

import argparse  # noqa: E402
import sci_ffslip_2014_timeshape as TS  # noqa: E402


def first_pass():
    # 1. T1 synthetics: noise-free dAIC per class (signal size), and L_persist vs L_trans AIC gap in noisy runs
    R = pd.read_csv(f'{OUT}/s2014_timeshape_synthetic.csv')
    c = [x for x in R.columns if x.startswith('dAIC_')]
    print('noise-free dAIC vs null (U x3):\n', R[(R.real == 0) & (R.u_factor == 3)][['injected'] + c].round(1).to_string(index=False))
    n = R[(R.real > 0) & (R.u_factor == 3)].copy()
    n['bestL'] = n[['dAIC_L_persist', 'dAIC_L_trans']].max(1)
    n['gap_Lfam_vs_next'] = n.bestL - n[['dAIC_P', 'dAIC_R', 'dAIC_null']].max(1)
    n['gap_Lp_Lt'] = n.dAIC_L_persist - n.dAIC_L_trans
    print('median dAIC by class:\n', n.groupby('injected')[c + ['gap_Lp_Lt']].median().round(2).to_string())
    fam = lambda g: np.mean(g.gap_Lfam_vs_next >= 2)  # noqa: E731
    print('fraction where the pooled locking family beats P/R/null by dAIC>=2:\n', n.groupby('injected').apply(fam).round(2).to_string())
    print('joint L_persist amplitude (P free), mean/sd:\n', n.groupby('injected')['amp_L_persist+P'].agg(['mean', 'std']).round(2).to_string())

    # 2. step 0: MAD cut, Roy masks, far leave-one-station-out at tau 100
    I = S5.load(S5.A(False)); D = ST.changes(I); F = D[D.set == 'far']
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    keep = (np.abs(F.dE - F.dE.median()) <= 5 * mad(F.dE)) & (np.abs(F.dN - F.dN.median()) <= 5 * mad(F.dN))
    print(f'MAD cut: {(~keep).sum()} of {len(F)} far station-windows removed; MAD E {mad(F.dE):.2f} N {mad(F.dN):.2f}')
    print(F[~keep][['sta', 'k', 'dE', 'dN', 'lat', 'lon']].round(2).to_string(index=False))
    m = ST.roy_masks(I['P']); print('Roy mask element counts:', {k: int(v.sum()) for k, v in m.items()})
    Pq = pd.read_csv(f'{OUT}/s0_quake_patterns.csv').query("quake=='q2014'").set_index('sta')
    Fs = F[keep].sta.unique(); pm = np.hypot(Pq.reindex(Fs).pe, Pq.reindex(Fs).pn).sort_values(ascending=False)
    print('far stations with the largest M6.8 unit pattern |pe,pn|:\n', pm.head(8).round(3).to_string())
    base = ST.fit_far(I, D, 'post', 100.0)['amp']; rows = []
    for s in pm.head(8).index:
        rows.append((s, ST.fit_far(I, D[D.sta != s], 'post', 100.0)['amp']))
    print(f'far amp tau100 all {base:.3f}; leave-one-out:', [(s, round(a, 3)) for s, a in rows])
    top = list(pm.head(5).index); print('drop top-5 pattern stations:', round(ST.fit_far(I, D[~D.sta.isin(top)], 'post', 100.0)['amp'], 3),
                                       '+-', round(ST.fit_far(I, D[~D.sta.isin(top)], 'post', 100.0)['amp_sig_scaled'], 3))
    # per-window far amplitude (decay check), tau 100
    for k in ST.KS:
        Dk = D[(D.set != 'far') | (D.k == k)]; KS0 = ST.KS; ST.KS = (k,)
        o = ST.fit_far(I, Dk, 'post', 100.0); ST.KS = KS0; print(f'far amp tau100, window k{k} only: {o["amp"]:.3f} +- {o["amp_sig_scaled"]:.3f}')
    # 3. refit ETS steps: near stations east of -124.0
    meta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    near = [s for s in I['pos'] if I['dtr'][I['pos'][s]] <= 100 and s in meta.index]
    inl = [s for s in near if meta.loc[s, 'lon'] > -124.0]
    print(f'near (<=100 km) stations: {len(near)}; with free ETS steps (lon > -124.0): {len(inl)}; lon range {meta.loc[inl, "lon"].min():.2f}..{meta.loc[inl, "lon"].max():.2f}')
    print('of these west of -123.6 (>~40 km from the 123.2 W ETS band):', sum(meta.loc[s, 'lon'] < -123.6 for s in inl))

    # 4. step 0 without Bay Area / Napa (2014-08-24 M6.0, 38.22 N 122.31 W) far stations (lat < 38.9), tau 100, all and per window
    Dn = D[~((D.set == 'far') & (D.lat < 38.9))]
    print('far stations kept north of 38.9 N:', Dn[Dn.set == 'far'].sta.nunique(), 'of', D[D.set == 'far'].sta.nunique())
    for t in (10.0, 100.0, 300.0):
        o = ST.fit_far(I, Dn, 'post', t); print(f'no-Napa far amp tau {t:g}: {o["amp"]:.3f} +- {o["amp_sig_scaled"]:.3f}, chi2/dof {o["chi2_dof"]:.2f}')
    for k in ST.KS:
        KS0 = ST.KS; ST.KS = (k,); o = ST.fit_far(I, Dn[(Dn.set != 'far') | (Dn.k == k)], 'post', 100.0); ST.KS = KS0
        print(f'no-Napa far amp tau100, k{k} only: {o["amp"]:.3f} +- {o["amp_sig_scaled"]:.3f}')

    # 5. T1 power: sigma of the L_persist amplitude with / without the per-window swarm nuisances (noise covariance only)
    import argparse  # noqa: E402
    import sci_ffslip_2014_timeshape as TS  # noqa: E402
    a = argparse.Namespace(smoke=False, post_pattern=None, fake_data=False)
    J = TS.inputs(a, OUT); pat = TS.patterns(J); wins, data, aux = S5.build(J, 0.0, 'W0'); S5.CTX['keep'] = aux['keep']
    S = TS.stack(J, wins, data, aux, 3.0); ramp = TS.tf_ramp(J); colL = TS.column(J, S, pat['cnear'], ramp); nu = TS.nuisance_cols(J, S, pat)
    print('analysis windows:', [J['W'].label[k] for k in S['KA']], '; swarm nuisance columns:', len(nu))
    for nm, cols in (('with swarm nuisances', nu + [colL]), ('no swarm nuisances', [colL]),
                     ('one s1 + one s2 amplitude', [np.sum(nu[:-1], 0) if len(nu) > 1 else nu[0], nu[-1], colL])):
        _, _, C = TS.gls(S, cols); print(f'sigma(L_persist) {nm}: {np.sqrt(C[-1, -1]):.2f} mm/yr')
    for k in S['KA']:
        r = np.zeros(len(J['W'])); r[k] = 1.0; _, _, C = TS.gls(S, nu + [TS.column(J, S, pat['cnear'], r)])
        _, _, C0 = TS.gls(S, [TS.column(J, S, pat['cnear'], r)])
        print(f'  window {J["W"].label[k]}: sigma(c_near rate) {np.sqrt(C[-1, -1]):.2f} (no swarm nuisance {np.sqrt(C0[-1, -1]):.2f})')


def verify_fixes():
    """2026-12-03 second pass: sigma of the joint locking amplitude (P tau 100 free) with / without per-window translation"""
    import importlib
    importlib.reload(TS)
    a = argparse.Namespace(smoke=False, post_pattern=None, fake_data=False)
    J = TS.inputs(a, OUT); pat = TS.patterns(J); wins, data, aux = S5.build(J, 0.0, 'W0'); S5.CTX['keep'] = aux['keep']
    for uf in (1.0, 3.0):
        S = TS.stack(J, wins, data, aux, uf); colL = TS.column(J, S, pat['cnear'], TS.tf_ramp(J)); colP = TS.column(J, S, pat['post'], TS.tf_log(J, 100.0))
        for tr in (True, False):
            TS.TRANSLATION = tr; nu = TS.nuisance_cols(J, S, pat); _, _, C = TS.gls(S, nu + [colP, colL])
            print(f'U x{uf:g} translation {tr}: sigma(L_persist | P free) {np.sqrt(C[-1, -1]):.2f} mm/yr')
        TS.TRANSLATION = True
    print('real chi2/dof check needs the real-stage outputs')




def lag1():
    """lag-1 correlation of adjacent 1-yr S1 window-velocity anomalies (near set, W0 windows k0-k4), E and N; bias for mean
    removal over 5 windows is -0.25"""
    T = pd.read_csv(f'{OUT}/s1_window_velocities.csv'); T = T[(T.set == 'near') & (T.coverage == 'ok') & (T.k <= 4) & (T.comp != 'U')]
    for c, g in T.groupby('comp'):
        P = g.pivot_table(index='sta', columns='k', values='v').dropna(); A = P.sub(P.mean(1), axis=0).values
        r = np.corrcoef(A[:, :-1].ravel(), A[:, 1:].ravel())[0, 1]; print(f'{c}: {len(P)} stations, lag-1 corr {r:.2f} (independence -> -0.25)')




def sig_ratio():
    """S1 empirical window-velocity-change sigma vs window length, and the T1 per-kind scale factors"""
    import sci_ffslip_s5_history as S5b
    I = S5b.load(S5b.A(False))
    for L in (0.25, 0.5, 1.0, 2.75):
        print(f'L {L} yr: sig_dv E {float(S1.sig_dv(L, "E", I["table"])):.2f} N {float(S1.sig_dv(L, "N", I["table"])):.2f}')
    print('a_kind:', {k: round(float(v), 2) for k, v in I['a_kind'].items()})


if __name__ == '__main__':
    sig_ratio() if 'sigratio' in sys.argv else lag1() if 'lag1' in sys.argv else (verify_fixes() if 'verify' in sys.argv else first_pass())

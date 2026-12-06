#!/usr/bin/env python3
"""Quick checks for S2 (resolution and synthetic recovery tests), 2026-12-03. Each check is a function; run with the name.
Usage: nice -n 10 python -I scripts/checks_2026_12_03_s2.py <check>"""
import os
import sys
import time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
OUT = f'{R0}/data/sci/ferndale_slip'


def inventory():
    """S0/S1 inventory: import time of S0, station sets, panel geometry, S1 near stations vs S0 'near'"""
    t = time.time(); import sci_ffslip_s0_geometry as S0; print('S0 import %.1f s' % (time.time() - t))
    g = np.load(f'{OUT}/s0_greens.npz', allow_pickle=True); geo = np.load(f'{OUT}/s0_geometry.npz', allow_pickle=True)
    print(pd.Series(g['sta_set']).value_counts().to_dict())
    T = pd.read_csv(f'{OUT}/s1_window_velocities.csv', usecols=['set', 'sta', 'comp', 'k', 'coverage', 'v', 'station_factor', 'sig_dv'])
    nr = T[T.set == 'near']; s1n = sorted(nr.sta.unique()); s0n = sorted(g['sta'][g['sta_set'] == 'near'])
    print('S1 near', len(s1n), 'S0 near', len(s0n), 'S1 not in S0', set(s1n) - set(g['sta']), 'S0 near not in S1', set(s0n) - set(s1n))
    ok = nr[(nr.comp == 'E') & np.isfinite(nr.v)].groupby('k').sta.count(); print('stations with v per window', ok.to_dict())
    print(pd.DataFrame(geo['fa_tab']).head(6)); print(pd.DataFrame(geo['fu_tab']).head(6))
    v = geo['fa_tris'].reshape(-1, 3) / 1e3; x, y = S0.en2xy(v[:, 0], v[:, 1]); print('fa x range', x.min(), x.max(), 'y', np.abs(y).max())
    M = S0.node_map(dict(geo), 1); print('node map', M.shape, 'row sums', M.sum(1).min(), M.sum(1).max())
    M2 = S0.node_map(dict(geo), 2); print('node map 2', M2.shape, 'col sums min', M2.sum(0).min())
    sx, sy = g['sta_x'], g['sta_y']; near = g['sta_set'] == 'near'
    print('near station x/y range', sx[near].min(), sx[near].max(), sy[near].min(), sy[near].max())
    print('nodes x/y range', geo['nodes'][:, 0].min(), geo['nodes'][:, 0].max(), geo['nodes'][:, 1].min(), geo['nodes'][:, 1].max())
    print('offshore nodes', geo['node_offshore'].sum(), 'updip ext', geo['node_updip_ext'].sum())



def hist_basic():
    """sci_ffslip_hist: build Param (epochs 1, 2), operator timing, noise-free recovery of a smooth in-model c1 pattern near the
    fault (expected: close to exact where resolution is good), signs (forward c1 slip under P161 moves it seaward)"""
    import sci_ffslip_hist as H
    geo, gr = H.load_s0()
    T = pd.read_csv(f'{OUT}/s1_window_velocities.csv', usecols=['set', 'sta', 'comp', 'k', 'v', 'sig_dv'])
    nr = T[(T.set == 'near') & (T.k == 10)].pivot_table(index='sta', columns='comp', values='sig_dv')
    v = T[(T.set == 'near') & (T.k == 10)].pivot_table(index='sta', columns='comp', values='v')
    stas = [s for s in nr.index if s in v.index and np.isfinite(v.loc[s]).all()]
    pos = {s: i for i, s in enumerate(gr['sta'])}; idx = np.array([pos[s] for s in stas]); sig = nr.loc[stas, ['E', 'N', 'U']].values.copy()
    sig[:, 2] *= 3
    for ep in (1, 2):
        t = time.time(); P = H.Param(geo, gr, ep); t1 = time.time() - t
        print(f'epoch {ep}: npar {P.npar}, blocks', {k: (v.stop - v.start) for k, v in P.sl.items()}, 'build %.1f s' % t1)
        # sign: unit forward c1 (both rake amplitudes 1/(2 ca)) on fine tris within 15 km of P161 -> P161 moves against N55E
        i = pos['P161']; mt = np.zeros(P.npar); near = np.hypot(P.node_xyz[:, 0] - gr['sta_x'][i], P.node_xyz[:, 1] - gr['sta_y'][i]) < 15
        mt[P.sl['int_p']][near] = 0; mt[np.arange(P.npar)[P.sl['int_p']][near]] = 1 / (2 * P.ca); mt[np.arange(P.npar)[P.sl['int_m']][near]] = 1 / (2 * P.ca)
        u = P.G[i] @ mt; az = np.radians(55); print('  P161 response to forward c1 near it (E,N,U):', np.round(u, 3), 'along N55E', round(u[0] * np.sin(az) + u[1] * np.cos(az), 3))
        # smooth Gaussian c1 bump 10 mm/yr at (20, -10), sigma 12 km, in model space
        g = 10 * np.exp(-((P.node_xyz[:, 0] - 20) ** 2 + (P.node_xyz[:, 1] + 10) ** 2) / (2 * 12 ** 2))
        mt = np.zeros(P.npar); mt[P.sl['int_p']] = g / (2 * P.ca); mt[P.sl['int_m']] = g / (2 * P.ca)
        d = np.einsum('nkp,p->nk', P.G[idx], mt)
        for lam in (0.01, 0.1, 1.0):
            t = time.time(); op = H.Operator(P, idx, sig, lam); tt = time.time() - t
            m = op.solve(d); F = P.F_avg(P.square(20, -10)); Fn = P.F_avg(P.f_near & (P.fy > 0)); Fs = P.F_avg(P.f_near & (P.fy < 0))
            s, r = op.fsig(np.array([F, Fn, Fs]))
            print(f'  lam {lam}: op {tt:.2f} s; patch(20,-10) true {F @ mt:.2f} rec {F @ m:.2f} sig {s[0]:.2f}; whole N true {Fn @ mt:.2f} rec {Fn @ m:.2f} '
                  f'sig {s[1]:.2f}; S true {Fs @ mt:.2f} rec {Fs @ m:.2f} sig {s[2]:.2f} r(N,S) {r[1, 2]:+.2f}; chi2 {op.chi2(d, m):.3f}; diag R int max {np.diag(op.R)[:2 * P.nn].max():.2f}')
    # correlation estimate
    Cr = H.empirical_corr(f'{OUT}/s1_quiet_dv.npz', list(gr['sta']))
    for c in 'ENU':
        R = Cr[c][np.ix_(idx, idx)]; off = R[~np.eye(len(idx), dtype=bool)]; print(f'corr {c}: mean off-diag {off.mean():+.3f}, |r|>0.3 frac {np.mean(np.abs(off) > 0.3):.3f}')
    P = H.Param(geo, gr, 1); op = H.Operator(P, idx, sig, 0.1, corr=Cr); m = op.solve(d)
    print('with correlation: patch rec', round(P.F_avg(P.square(20, -10)) @ m, 2), 'sig', np.round(op.fsig(P.F_avg(P.square(20, -10)))[0], 2))
    op = H.Operator(P, idx, sig, 0.1, comps=(0, 1)); m = op.solve(d); print('no U: patch rec', round(P.F_avg(P.square(20, -10)) @ m, 2), 'sig', np.round(op.fsig(P.F_avg(P.square(20, -10)))[0], 2))



def checklike_validation():
    """S2 check-like resolution code (20x20 km c1 patches, no smoothing) with the FINAL CHECK's noise (1-yr 0.9/0.6/2.0, 2-yr
    0.45/0.25/0.6 mm/yr, no station factors, U at full weight) -> should land near the pre-registered sigmas; then switch on
    our noise pieces one at a time (S1 table, station factors, U x3) to show where the difference comes from"""
    import sci_ffslip_s2_resolution as S2
    import sci_ffslip_hist as H

    class A:
        smoke = True
    I = S2.load_inputs(A()); ws = S2.window_sets(I); P = I['Ps'][1]; cs = S2.patch_centres(P)
    chk = {1.0: (0.9, 0.6, 2.0), 2.0: (0.45, 0.25, 0.6)}
    for L, wn in ((1.0, 'w1'), (2.0, 'w2')):
        w0 = S2.best_window([w for w in ws[wn] if abs(w['L'] - L) < 0.1], 1)
        # station subset like the check: within 110 km of the trace origin? report both all and <= 60 km from (20, 0)
        d = np.hypot(I['gr']['sta_x'][w0['sta_idx']] - 15, I['gr']['sta_y'][w0['sta_idx']])
        for nm, keep in (('all %d' % len(d), np.ones(len(d), bool)), ('<= 80 km of (15,0): %d' % (d <= 80).sum(), d <= 80)):
            w = dict(w0, sta_idx=w0['sta_idx'][keep], sta=[s for s, k in zip(w0['sta'], keep) if k])
            ours, _ = S2.sig_window(I, w['sta'], L)
            for lab, sig in (('check noise', np.tile(chk[L], (keep.sum(), 1))),
                             ('S1 table, no stn factor', np.tile([float(S2.S1.sig_dv(L, c, I['table'])) for c in H.COMP], (keep.sum(), 1))),
                             ('S1 table + stn factors', ours), ('S1 + factors + U x3', ours * [1, 1, 3])):
                rows = S2.checklike(I, P, 1, w, sig, cs, dict(epoch=1, L='1yr' if L == 1 else '2yr'))
                df = pd.DataFrame(rows).set_index('quantity')
                q = ['patch (10,-10)', 'patch (30,-10)', 'patch (10,10)', 'patch (30,10)', 'patch (30,30)']
                print(f'L {L:g} {nm:>22s} {lab:>24s}: joint ' + ' '.join(f'{df.loc[x].ours:5.1f}' for x in q) + ' | alone ' +
                      ' '.join(f'{df.loc[x + " alone"].ours:4.1f}' for x in q) + f' | whole N/S {df.loc["whole N"].ours:.2f}/{df.loc["whole S"].ours:.2f} r {df.loc["r(N,S)"].ours:+.2f}')
        print('   pre-registered joint ' + ' '.join(f'{v[1 if L == 1 else 3]:5.1f}' for v in S2.PREREG_PATCH.values()) +
              ' | alone ' + ' '.join(f'{v[0 if L == 1 else 2]:4.1f}' for v in S2.PREREG_PATCH.values()) +
              f' | whole N/S {S2.PREREG["whole N"][int(L) - 1]}/{S2.PREREG["whole S"][int(L) - 1]} r -0.6')



def zero_noise_exact():
    """zero-noise exact recovery where the model can represent the injection and the data resolve it:
    (1) check-like 20x20 km patch model (no smoothing): test-1a injection (17.5 mm/yr on patch (30,-10)) through the S2 forward
        path -> patch values; (2) node model, lam 1e-6: s1 / s2 episode rates; uniform south-side c1 7.5 (Epoch II, split);
    (3) signs: test-1a forward slip moves P159/P160 (south, above the patch) seaward (against N55E); u LL moves P161 (north) -x"""
    import sci_ffslip_s2_resolution as S2
    import sci_ffslip_hist as H

    class A:
        smoke = True
    I = S2.load_inputs(A()); ws = S2.window_sets(I); T = S2.build_tests(I); P1, P2 = I['Ps'][1], I['Ps'][2]
    w = [x for x in ws['w2'] if x['label'].startswith('2014-06-20')][0]; D, tr, _ = S2.forward(I, T['1a'], [w])
    cs = S2.patch_centres(P1); G1 = I['gr']['G_int'][w['sta_idx']][:, :, :, 0].astype(float)
    Gp = np.stack([np.einsum('nkf,f->nk', G1, P1.square(xc, yc).astype(float)) for xc, yc in cs], -1)   # (n, 3, np)
    A_ = (Gp / w['sig'][:, :, None]).reshape(-1, len(cs)); b = (D[0][w['sta_idx']] / w['sig']).ravel()
    x = np.linalg.lstsq(A_, b, rcond=None)[0]; i = cs.index((30, -10))
    print('(1) check-like patch model, test 1a noise-free (2014-06..2016-06 window, true 17.5 x 1.73/2 = %.3f): patch (30,-10) %.4f, '
          'max |other| %.2e' % (tr[0]['int'].max(), x[i], np.abs(np.delete(x, i)).max()))
    for nm, mw in (('5_s1_180d_M5.9', 's1'), ('5_s2_100d_M5.9', 's2')):
        if nm not in T:
            continue
        wins = ws['w1']; D, tr, _ = S2.forward(I, T[nm], wins)
        k = int(np.argmax([abs(t[mw]) for t in tr])); w1 = wins[k]; P = I['Ps'][w1['epoch']]
        op = H.Operator(P, w1['sta_idx'], w1['sig'], 1e-6, eps=1e-6, want_R=False); m = op.solve(D[k][w1['sta_idx']])
        print(f'(2) {nm} window {w1["label"]}: true {tr[k][mw]:.3f} recovered {float(P.block(m, mw)[0]):.3f} mm/yr; '
              f'max |interface c1| {np.abs(P.c1_nodes(m)).max():.2e}')
    w2 = ws['w2'][-1]; D, tr, _ = S2.forward(I, T['3_south_post'], [w2])
    op = H.Operator(P2, w2['sta_idx'], w2['sig'], 1e-6, eps=1e-6, want_R=False); m = op.solve(D[0][w2['sta_idx']])
    c1 = P2.c1_nodes(m); print(f'(2) uniform south 7.5 mm/yr, Epoch II, lam 1e-6: c-node c1 mean {c1[P2.node_surf == "c"].mean():.3f} '
                               f'(sd {c1[P2.node_surf == "c"].std():.1e}), b-node mean {c1[P2.node_surf == "b"].mean():.2e}')
    pos = I['pos']; az = np.radians(55.0)
    D, _, _ = S2.forward(I, T['1a'], [ws['w2'][3]])
    for s in ('P159', 'P160', 'P161'):
        v = D[0][pos[s]]; print(f'(3) test 1a forward slip, {s} (y {I["gr"]["sta_y"][pos[s]]:+.1f}): E {v[0]:+.3f} N {v[1]:+.3f} along N55E {v[0] * np.sin(az) + v[1] * np.cos(az):+.3f} mm/yr')
    D, _, _ = S2.forward(I, T['4_u10'], [ws['w2'][-1]]); v = D[0][pos['P161']]; U = S2.S0.U
    print(f'(3) u LL 10 mm/yr x 10-40: P161 along +x {v[0] * U[0] + v[1] * U[1]:+.3f} mm/yr (LL -> north side -x)')



def swarm_damp_v2():
    """review MF1 after the fix (new API: damp= is area-weighted on interface + a/u, s1/s2 exempt): test 5 noise-free recovery vs
    damping, with the review's own reference numbers (old uniform eps: s1 13.9 / s2 51 of 1404 / 988 at damp 0.3)"""
    import sci_ffslip_s2_resolution as S2
    import sci_ffslip_hist as H

    class A:
        smoke = True
    I = S2.load_inputs(A()); ws = S2.window_sets(I); T = S2.build_tests(I)
    for nm, blk in (('5_s1_180d_M5.9', 's1'), ('5_s2_100d_M5.9', 's2')):
        wins = ws['w1']; D, tr, _ = S2.forward(I, T[nm], wins); k = int(np.argmax([abs(t[blk]) for t in tr])); w = wins[k]
        P = I['Ps'][w['epoch']]
        for damp in (0.0, 0.3, 1.0):
            op = H.Operator(P, w['sta_idx'], w['sig'], 0.1, damp=damp, u_factor=3.0, want_R=False); m = op.solve(D[k][w['sta_idx']])
            print(f'{nm} lam 0.1 damp {damp}: true {tr[k][blk]:.0f} rec {float(P.block(m, blk)[0]):.1f} mm/yr; '
                  f'max |interface c1| {np.abs(P.c1_nodes(m)).max():.2f}')



def jointcn_limit():
    """time-smoothed joint solve (invert_history lam_t > 0) in the lam_t -> 0 limit must reproduce the single-window models and
    noise sigmas (posterior and noise-propagated) of the target functional; diagonal covariance, 2 Epoch I + 1 Epoch II windows"""
    import sci_ffslip_s2_resolution as S2
    import sci_ffslip_hist as H

    class A:
        smoke = True
    I = S2.load_inputs(A()); ws = S2.window_sets(I); T = S2.build_tests(I); wins = [ws['w2'][2], ws['w2'][3], ws['w2'][-1]]
    D, tr, _ = S2.forward(I, T['1a'], wins); data = [D[k][w['sta_idx']] for k, w in enumerate(wins)]
    winp = [dict(epoch=w['epoch'], sta_idx=w['sta_idx'], sig=w['sig'], kind=w['kind']) for w in wins]
    F = {e: I['Ps'][e].F_avg(I['Ps'][e].square(30, -10))[None] for e in (1, 2)}
    jt = H.invert_history(I['Ps'], winp, data, 0.1, lam_t=1e-6, damp=0.3, u_factor=3.0, functionals=F)
    sg = H.invert_history(I['Ps'], winp, data, 0.1, lam_t=0.0, damp=0.3, u_factor=3.0)
    for k, w in enumerate(wins):
        Fe = F[w['epoch']]; op = sg[k]['op']
        print(f'{w["label"]}: model {float((Fe @ jt[k]["m"])[0]):.4f} vs {float((Fe @ sg[k]["m"])[0]):.4f}; sig_post {jt[k]["fsig"][0]:.4f} vs '
              f'{op.fsig(Fe)[0][0]:.4f}; sig_noise {jt[k]["fsig_noise"][0]:.4f} vs {op.fsig(Fe, "noise")[0][0]:.4f}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

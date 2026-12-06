#!/usr/bin/env python3
"""Quick checks for S4 / S5, 2026-12-03. Usage: nice -n 10 python -I scripts/checks_2026_12_03_s45.py <check>"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')


def kalman_vs_batch():
    """hist.kalman_windows (forward filter + RTS) vs hist.invert_history joint time-smoothed solve with lam_t = 1/q (same spatial
    regularisation, no priors, diagonal covariance): smoothed models must agree; also q -> large equals independent windows"""
    import sci_ffslip_hist as H
    geo, gr = H.load_s0(); Ps = {1: H.Param(geo, gr, 1), 2: H.Param(geo, gr, 2)}; rng = np.random.default_rng(2)
    near = np.flatnonzero(gr['sta_set'] == 'near')[:30]
    wins = [dict(epoch=1, sta_idx=near, sig=rng.uniform(0.5, 2, (30, 3))) for _ in range(4)] + \
           [dict(epoch=2, sta_idx=near[:25], sig=rng.uniform(0.5, 2, (25, 3))) for _ in range(3)]
    data = [rng.normal(size=(len(w['sta_idx']), 3)) for w in wins]
    for q in (2.0, 1e4):
        K = H.kalman_windows(Ps, wins, data, 0.1, q, damp=0.3, u_factor=3.0)
        B = H.invert_history(Ps, wins, data, 0.1, lam_t=1.0 / q, damp=0.3, u_factor=3.0) if q < 100 else H.invert_history(Ps, wins, data, 0.1, damp=0.3, u_factor=3.0)
        ii = {e: np.r_[0:2 * Ps[e].nn] for e in (1, 2)}
        dm = max(np.abs(K[k]['m'] - B[k]['m'])[ii[w['epoch']]].max() for k, w in enumerate(wins))
        sc = max(np.abs(B[k]['m'][ii[w['epoch']]]).max() for k, w in enumerate(wins))
        print('  all entries incl. s1/s2/a/u: max diff %.2e' % max(np.abs(K[k]['m'] - B[k]['m']).max() for k in range(len(wins))))
        print(f'q {q:g}: max |kalman - batch| {dm:.2e} (model scale {sc:.2e})')



def s5_null_calibration(nreal=40):
    """S5 null history (noise only, exact reference-propagated window noise): per surface and window the empirical sd of the
    estimate vs the noise sigma of the Bordered solve, with and without the cross-window covariance terms"""
    import pandas as pd
    import sci_ffslip_s5_history as S5

    I = S5.load(S5.A(True)); S5.CTX['I'] = I; wins, data, aux = S5.build(I, S5.TAU_MAIN); S5.CTX['keep'] = aux['keep']
    rng = np.random.default_rng(9); nW = len(I['W']); vals = []
    X, gn, gp = S5.nuisance(I, wins, S5.TAU_MAIN, aux['wref'])
    for j in range(nreal):
        V = S5.noise_velocities(I, rng, nW); w2, d2, a2 = S5.build(I, S5.TAU_MAIN, vel=V)
        B, sol, R = S5.solve(I, w2, d2, X, gp, cross=a2['cross']); vals.append(R)
    R = pd.concat(vals); B0, _, R0 = S5.solve(I, w2, d2, X, gp, cross=None)
    g = R.groupby(['surface', 'k']).agg(sd=('value', 'std'), sig_cross=('sig', 'mean')).reset_index()
    g = g.merge(R0[['surface', 'k', 'sig']].rename(columns={'sig': 'sig_nocross'}), on=['surface', 'k'])
    g['ratio_cross'] = g.sd / g.sig_cross; g['ratio_nocross'] = g.sd / g.sig_nocross
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
    print(g.groupby('surface')[['ratio_cross', 'ratio_nocross']].median().round(2).to_string())
    print(g[g.surface.isin(['s1', 'a', 's2', 'u'])].round(3).to_string(index=False))


if __name__ == '__main__':
    globals()[sys.argv[1]]()

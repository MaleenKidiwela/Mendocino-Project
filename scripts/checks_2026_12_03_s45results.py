#!/usr/bin/env python3
"""Fable review of the S4 / S5 real-data results (2026-12-03). Read-only on production outputs; nothing written to data/.
Usage: nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/checks_2026_12_03_s45results.py <check>
  q2014_fixed  S5 main setup (W0, 100 km) with the q2014 amplitude change FIXED at 0 (= S1 value) for tau 10/30/100/300, and
               with the postseismic removed entirely (change = -S1 amp); c_near / b_near / N-S in k4-k10 and k16.
  regional     along-strike (x) velocity change vs each station's W0 mean: near <= 100 km, ring 100-125, 125-150, and the S1
               far set (CME-removed residuals), median per window k5-k10 and k16.
  k16_map      where the k16 slip-rate change sits: potency of the c1 change in the near box split onshore/offshore, by depth
               and distance from the trace; the uniform part of the near-station residual.
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s5_history as S5   # noqa: E402

KS = [4, 5, 6, 7, 8, 9, 10, 16]


def _main(I, tau, gfix=None):
    wins, data, aux = S5.build(I, tau, 'W0'); X, gn, gp = S5.nuisance(I, wins, tau, aux['wref'])
    if gfix is not None:                     # fixed q2014 change: subtract its columns from the data, tiny prior sigma
        data = [d - gfix * X[k][w['sta_idx'], :, 0] for k, (d, w) in enumerate(zip(data, wins))]; gp = gp.copy(); gp[0] = 1e-6
    S5.CTX['X'] = X
    B, sol, R = S5.solve(I, wins, data, X, gp, cross=aux['cross'], ref='W0')
    return R, sol, wins, data, B


def q2014_fixed():
    I = S5.load(S5.A(False)); S5.CTX['I'] = I; pd.set_option('display.width', 220)
    for tau in (10.0, 30.0, 100.0, 300.0):
        amp = I['amp_tau'][tau]
        for lab, g in (('prior (production)', None), ('fixed at S1', 0.0), ('postseismic removed', -amp)):
            R, sol, *_ = _main(I, tau, g)
            P = R[R.k.isin(KS) & R.surface.isin(['c_near', 'b_near', 'NminusS'])].pivot_table(index='surface', columns='k', values='z')
            V = R[R.k.isin([6, 16]) & (R.surface == 'c_near')].set_index('k').value
            print(f'tau {tau:g} S1 amp {amp:.3f} | {lab:20s} | g {float(sol["g"][0]):+.3f} | c_near k6 {V[6]:+.2f} k16 {V[16]:+.2f} mm/yr | z:')
            print(P.round(2).to_string())


def regional():
    I = S5.load(S5.A(False)); S5.CTX['I'] = I
    import sci_ffslip_s0_geometry as S0
    T = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s1_window_velocities.csv')
    T = T[(T.coverage == 'ok')]
    ks0 = I['span_k']['W0']; L = I['W'].L_yr.values
    piv = T.pivot_table(index=['set', 'sta', 'k'], columns='comp', values='v')
    rows = []
    for (st, s), g in piv.groupby(level=[0, 1]):
        g = g.droplevel([0, 1]); r = g.loc[[k for k in ks0 if k in g.index]].dropna()
        if len(r) < 3:
            continue
        ref = (r.mul(L[r.index], axis=0)).sum() / L[r.index].sum()
        x = (g[['E', 'N']] - ref[['E', 'N']]).values @ np.array([S0.U[0], S0.U[1]]) if hasattr(S0, 'U') else None
        d = I['dtr'][I['pos'][s]] if s in I['pos'] else np.nan
        for k, v in zip(g.index, x):
            rows.append(dict(set=st, sta=s, k=k, dtr=d, dx=v))
    D = pd.DataFrame(rows)
    D['ring'] = np.where(D.set == 'far', 'far set', pd.cut(D.dtr, [0, 30, 100, 125, 150, 1e4], labels=['<=30', '30-100', '100-125', '125-150', '>150']).astype(str))
    out = D[D.k.isin(KS)].groupby(['ring', 'k']).dx.agg(['median', 'count']).unstack('k')
    pd.set_option('display.width', 250); print('along-strike (x, + = ENE) velocity change vs own W0 mean, median mm/yr (count):'); print(out.round(2).to_string())


def k16_map():
    I = S5.load(S5.A(False)); S5.CTX['I'] = I
    R, sol, wins, data, B = _main(I, 300.0)
    k = 16; P = I['Ps'][2]; c1 = P.c1_fine(sol['m'][k]); pot = P.fA * c1
    nb = P.f_near
    for nm, m in (('c near onshore', nb & (P.f_surf == 'c') & ~P.f_off), ('c near offshore', nb & (P.f_surf == 'c') & P.f_off),
                  ('b near onshore', nb & (P.f_surf == 'b') & ~P.f_off), ('b near offshore', nb & (P.f_surf == 'b') & P.f_off),
                  ('outside near box', ~nb)):
        print(f'{nm:18s} potency rate {pot[m].sum():9.0f} km2 mm/yr  area {P.fA[m].sum():6.0f} km2  mean {pot[m].sum() / max(P.fA[m].sum(), 1):6.2f} mm/yr')
    cm = nb & (P.f_surf == 'c'); w = np.clip(pot * cm, 0, None)
    print(f'c near positive-potency centroid x {np.sum(w * P.fx) / w.sum():.1f} y {np.sum(w * P.fy) / w.sum():.1f} depth {np.sum(w * P.fz) / w.sum():.1f} km; '
          f'dtr {np.sum(w * P.f_dtr) / w.sum():.1f} km')
    for z0, z1 in ((0, 10), (10, 20), (20, 30), (30, 60)):
        m = cm & (P.fz >= z0) & (P.fz < z1); print(f'  c near depth {z0}-{z1} km: potency rate {pot[m].sum():8.0f}')
    # uniform part of the residual at the near stations (E, N)
    w = wins[k]; X = S5.CTX['X'][k]; ii = w['sta_idx']; pred = np.einsum('skp,p->sk', P.G[ii], sol['m'][k]) + np.einsum('skg,g->sk', X[ii], sol['g'])
    res = data[k] - pred; near30 = np.array([I['dtr'][i] <= 30 for i in ii])
    print(f'k16 residual mean E/N all {res[:, 0].mean():+.2f}/{res[:, 1].mean():+.2f}, <=30 km {res[near30, 0].mean():+.2f}/{res[near30, 1].mean():+.2f} mm/yr; '
          f'data mean E/N <=30 km {data[k][near30, 0].mean():+.2f}/{data[k][near30, 1].mean():+.2f}; n {len(ii)} / {near30.sum()}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

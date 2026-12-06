#!/usr/bin/env python3
"""S3 code-review checks (2026-12-03, Fable reviewer). No real-data velocities are printed: only geometry, signs and coverage.
Usage: nice -n 10 python -I scripts/checks_2026_12_03_s3review.py"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s3_state as S3  # noqa: E402


class A:
    smoke = True


I = S3.load_inputs(A())
# 1) backslip sign: phi = 1 everywhere, azimuth of predicted horizontal velocity at the near stations
v = S3.forward_velocity(I, np.ones(len(I['P'].fy)), g=dict(omega_x=0, omega_y=0, omega_z=0, e_EE=0, e_EN=0, e_NN=0))
gr = I['gr']; nr = np.flatnonzero(gr['sta_set'] == 'near')
az = np.degrees(np.arctan2(v[nr, 0], v[nr, 1])) % 360; sp = np.hypot(v[nr, 0], v[nr, 1])
big = sp > np.percentile(sp, 50)
print('phi=1 forward: median az (largest half) %.0f deg, speed range %.1f-%.1f mm/yr, median U %.2f' %
      (np.median(az[big]), sp.min(), sp.max(), np.median(v[nr, 2])))
# 2) Euler column check: rotation about the local vertical through the network centroid = pure rotation (no translation)
la0, lo0 = np.radians(gr['sta_lat'][nr].mean()), np.radians(gr['sta_lon'][nr].mean())
w = np.array([np.cos(la0) * np.cos(lo0), np.cos(la0) * np.sin(lo0), np.sin(la0)])     # 1 deg/Myr about the local vertical
ve = np.einsum('nkg,g->nk', I['Xe'][nr], w)
print('Euler about local vertical, 1 deg/Myr: mean |v| %.3f mm/yr (expected ~ r[km] x 0.01745), max r %.0f km' %
      (np.abs(ve[:, :2]).mean(), np.hypot(gr['sta_e'][nr], gr['sta_n'][nr]).max()))
# 3) secular coverage: stations kept with incomplete window coverage (mean != net displacement / span; q2014 column mismatch)
ks = I['span_k']['secular']; T = I['T']; ok = T[(T.coverage == 'ok') & T.k.isin(ks)]
keep, _, Le = S3.secular(I, 'secular', S3.TAU_MAIN)[:3]   # secular() returns 5 values since the MF3 fix
cnt = ok[ok.sta.isin(keep)].groupby(['sta', 'comp']).k.nunique().unstack()
miss = {s: sorted(set(ks) - set(ok[(ok.sta == s) & (ok.comp == 'E')].k)) for s in keep}
inc = {s: m for s, m in miss.items() if m}
print(f'secular: {len(keep)} stations kept, {len(inc)} with missing windows (of {len(ks)}):')
for s, m in inc.items():
    print('  ', s, 'missing k', m, 'y=%.0f km' % gr['sta_y'][I['pos'][s]])
# q2014 column: all-window average vs the station's own window average
PR = I['PR']; L = I['W'].L_yr.values; dq = []
for s, m in inc.items():
    h = PR[(PR.quake == 'q2014') & (PR.tau_d == S3.TAU_MAIN) & (PR.sta == s)].set_index('k')
    kk = [k for k in ks if k not in m]; u = h[['unit_E', 'unit_N']]
    a_all = (u.reindex(ks).values * L[ks, None]).sum(0) / L[ks].sum(); a_own = (u.reindex(kk).values * L[kk, None]).sum(0) / L[kk].sum()
    dq.append((s, np.round(a_all, 3), np.round(a_own, 3)))
print('q2014 unit-rate column (E, N per unit amplitude): all windows vs own windows:', dq)
# 4) two-region stress: line-dislocation estimate mu dphi V / (2 pi r), r = 3 km
print('line-dislocation estimate for a sharp dphi 0.48 step at r = 3 km: %.1f kPa/yr' % (30e9 * 0.48 * 0.030 / (2 * np.pi * 3000) / 1e3))

#!/usr/bin/env python3
"""Fable code review of S4 / S5 (2026-12-03): quick checks. Read-only on the reviewed scripts; no real-data stage is run.
Usage: nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/checks_2026_12_03_s45review.py <check>
Checks:
  shelly_moment  native moment of ps_slip_dist (map area x slip / cos dip of our interface) vs the mesh-mapped moment;
                 fraction of Shelly's potency that lands on our b/c fine triangles; recovery of the mapped potency by the
                 S4 operator (noise-free Shelly displacements and Shelly-rate window).
  twomonth_sigma S5 / S4 per-window sigma of the 0-2-month window (parametric kind 'two') vs the S1 same-season scatter.
  ref_coverage   stations in the S5 secular reference with partial coverage; P2 windows inside the reference span.
  s4_null_scale  S4 fake-path noise: empirical sd of pot_near over parametric draws vs the operator noise sigma.
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')


def shelly_moment():
    import sci_ffslip_hist as H
    import sci_ffslip_s0_geometry as S0
    import sci_ffslip_s2_resolution as S2
    geo, gr = H.load_s0(); P2 = H.Param(geo, gr, 2)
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
    Tr = np.array(tris); s = np.array(slip)[:len(Tr)] * 1e3                         # mm
    xy = np.stack([np.stack(S0.to_xy(Tr[:, j, 1], Tr[:, j, 0]), 1) for j in range(3)], 1)   # (n, 3, 2) km
    Amap = 0.5 * np.abs(np.cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]))
    F = geo['ftris'] / 1e3; fxy = np.stack([np.stack(S0.en2xy(F[:, j, 0], F[:, j, 1]), 1) for j in range(3)], 1)
    fAmap = 0.5 * np.abs(np.cross(fxy[:, 1] - fxy[:, 0], fxy[:, 2] - fxy[:, 0])); cosd = fAmap / P2.fA
    sh = S2.shelly_on_mesh(P2); MU = 30e9
    pot_map_native = float(np.sum(Amap * s)); pot_map_mesh = float(np.sum(fAmap * sh))
    cmed = float(np.median(cosd[sh > 0])) if np.any(sh > 0) else np.nan
    M0n = MU * pot_map_native / cmed * 1e3; M0m = MU * float(np.sum(P2.fA * sh)) * 1e3
    mw = lambda M: (np.log10(M) - 9.1) / 1.5                                        # noqa: E731
    cx, cy = xy.mean(1).T
    print(f'Shelly triangles {len(s)}, total map area {Amap.sum():.0f} km2, slip max {s.max():.1f} mm, map potency {pot_map_native:.0f} km2 mm')
    print(f'  extent x {cx.min():.0f}..{cx.max():.0f}, y {cy.min():.0f}..{cy.max():.0f} km (fault frame); our fine mesh x {P2.fx.min():.0f}..{P2.fx.max():.0f}, y {P2.fy.min():.0f}..{P2.fy.max():.0f}')
    print(f'  mapped onto our mesh: map potency {pot_map_mesh:.0f} km2 mm = {pot_map_mesh / pot_map_native:.2f} of native; median cos(dip) {cmed:.3f}')
    print(f'  Mw native (mu 30 GPa, our dip) {mw(M0n):.2f}; mapped (code) {mw(M0m):.2f}; native with mu 40 GPa {mw(M0n * 4 / 3):.2f}')
    # where is the potency that does not land on the mesh?
    la, lo = S0.ll_of_xy(P2.fx, P2.fy)
    from matplotlib.path import Path
    hit = np.zeros(len(s), bool)
    for j in range(len(s)):
        pth = Path(Tr[j]); hit[j] = pth.contains_points(np.c_[lo, la]).any()
    miss = ~hit
    print(f'  Shelly triangles containing no fine-triangle centroid: {miss.sum()} of {len(s)}, their map potency {np.sum(Amap[miss] * s[miss]):.0f} km2 mm; '
          f'centroid of missed potency x {np.sum(cx[miss] * Amap[miss] * s[miss]) / max(np.sum(Amap[miss] * s[miss]), 1e-9):.0f}, '
          f'y {np.sum(cy[miss] * Amap[miss] * s[miss]) / max(np.sum(Amap[miss] * s[miss]), 1e-9):.0f}')
    # sampling: our fine triangles vs Shelly triangle size
    print(f'  median Shelly triangle map area {np.median(Amap):.1f} km2; median our fine triangle map area {np.median(fAmap):.1f} km2')


def twomonth_sigma():
    T = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s1_noise_table.csv'); NM = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s2_noise_model.csv')
    for c in 'ENU':
        r = T[(T.comp == c) & (T.L_yr < 0.2)].iloc[0]; a = float(NM[(NM.comp == c) & (NM.fit == 'two')].a.values[0])
        par = r.used / np.sqrt(2) * a; ss = r.same_season_2mo / np.sqrt(2)
        print(f'{c}: parametric per-window sigma (sig_dv/sqrt2 x a_two) {par:.2f} mm/yr (median station); same-season per-window rms {ss:.2f}; ratio {par / ss:.2f}')


def ref_coverage():
    import sci_ffslip_s5_history as S5
    I = S5.load(S5.A(False)); S5.CTX['I'] = I
    for ref in ('secular', 'W0'):
        st, v, Le, cover, full = S5.S3.secular(I, ref, S5.TAU_MAIN)
        near = [i for i, s in enumerate(st) if I['dtr'][I['pos'][s]] <= S5.NET_RADIUS]
        print(f'{ref}: span windows {I["span_k"][ref]}; {len(near)} stations <= 100 km, {int(np.sum(~full[near]))} with partial coverage; '
              f'L_eff min/median {np.min(Le[near]):.1f}/{np.median(Le[near]):.1f} yr')
    W = I['W']; ks = I['span_k']['secular']
    print('P2 windows inside the secular reference:', [k for k in (5, 6, 7, 8) if k in ks], '; fraction of reference weight:', round(sum(W.L_yr[k] for k in (5, 6, 7, 8)) / W.L_yr[ks].sum(), 3))
    nullk = [k for k in range(len(W)) if I['epoch'][k] == 1 and not W.touches_tested[k] and abs(W.L_yr[k] - 1) < 0.05 and k not in (5, 6, 7, 8)]
    print('random-date null windows:', nullk)


def s4_null_scale(nreal=300):
    import sci_ffslip_s4_calibration as S4
    import sci_ffslip_hist as H
    I = S4.load(S4.A(True)); vt = pd.read_csv(f'{R0}/data/sci/ferndale_slip/smoke/fake/s4_twomonth_velocities.csv'); vt['t0'] = vt.t0.astype(str)
    wd = S4.window_data(I, vt, '2010-12-20'); op, _ = S4.invert(I, wd)
    sig = np.array([[float(S4.S1.sig_dv(1 / 6, c, I['table'])) / np.sqrt(2) * I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in wd['sta']])
    _, Ct, _ = H.data_cov(sig, (0, 1, 2), I['corr_two'], wd['sta_idx']); L = np.linalg.cholesky(Ct); rng = np.random.default_rng(1)
    D = (L @ rng.standard_normal((L.shape[0], nreal))).T.reshape(nreal, -1, 3); M = op.solve(D)
    F = I['F']['pot_near']; vals = F @ M
    print(f'S4 fake-path noise (no a_two, as in the fake twomonth stage): empirical sd pot_near {np.std(vals):.0f} vs operator noise sigma '
          f'{op.fsig(F, "noise")[0][0]:.0f} (operator sigma includes a_two and the reference term)')
    N = pd.read_csv(f'{R0}/data/sci/ferndale_slip/smoke/fake/s4_null.csv'); print(f'smoke null sd of 7 quiet years: {N.pot_near.std():.0f}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

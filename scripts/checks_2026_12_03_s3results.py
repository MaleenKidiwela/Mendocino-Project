#!/usr/bin/env python3
"""Review checks of the first real-data S3 results (2026-12-03). CHECKS, not production; production scripts not modified.
(a) triangle e_xy sign/frame: direct computation from the secular velocities vs s3_triangles.csv; nuisance-strain e_xy in the
    fault frame; model-predicted velocities at the triangle stations.
(b) residuals of the main fit by station (diagonal-normalised and whitened), residual map figures/ffslip_s3_residuals_check.png.
(c) H1 test against a down-dip coupling profile shared by N and S (depth bins), and an along-strike-only random-boundary null.
Usage: nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/checks_2026_12_03_s3results.py [--part a|b|c|all]
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s3_state as S3          # noqa: E402
from sci_ffslip_s3_state import H, S0      # noqa: E402

OUT = f'{R0}/data/sci/ferndale_slip/checks_s3results'
os.makedirs(OUT, exist_ok=True)


class A:
    smoke = True          # only dpsi 0 RegionParams (all we need)


def setup():
    I = S3.load_inputs(A()); S3.CTX['I'] = I
    SM = S3.swarm_moments(); S3.CTX['swarm_rate'] = dict(zip(SM.patch, SM.rate_mm_yr))
    st, v, Le, cover, full = S3.secular(I, 'secular', S3.TAU_MAIN)
    ds = S3.dataset(I, st, v, Le, S3.RHO_MAIN); ds['cover'] = cover
    X, gn = S3.nuisance(I, 'secular', S3.TAU_MAIN, True, cover)
    return I, ds, X, gn


def solve_region(I, ds, X, Rp, sw='prior', extra_prior=None):
    pr = S3.swarm_prior(Rp.npar, Rp.npar - 2, Rp.npar - 1, sw)
    B = H.Bordered([Rp], [ds], [X], 0.0, corr=ds['corr'], u_factor=S3.U_FACTOR, prior=[pr]); sol = B.solve([ds['v']])
    return B, sol, float(B.chi2([ds['v']], sol)[0])


def exy_fault_from_tensor(eEE, eEN, eNN):
    U, V = S0.U, S0.V; E = np.array([[eEE, eEN], [eEN, eNN]]); return float(U @ E @ V), float(np.trace(E))


def part_a(I, ds, X, gn):
    print('=== (a) triangle e_xy check ===')
    print('frame: U (x, along az %.1f) =' % S0.AZF, S0.U, ' V (y) =', S0.V)
    gr = I['gr']; pos = I['pos']
    # frame consistency: sta_x == e U + n V ?
    xe = gr['sta_e'] * S0.U[0] + gr['sta_n'] * S0.U[1]; ye = gr['sta_e'] * S0.V[0] + gr['sta_n'] * S0.V[1]
    print('max |sta_x - (e,n).U - O.U| =', np.abs(gr['sta_x'] - xe - (gr['sta_x'] - xe).mean()).max(),
          ' offset x', (gr['sta_x'] - xe).mean(), ' max |sta_y - (e,n).V - off| =', np.abs(gr['sta_y'] - ye - (gr['sta_y'] - ye).mean()).max())
    B, sol, chi = solve_region(I, ds, X, I['RP'][0.0]['uniform'])
    g = dict(zip(gn, sol['g'])); print('uniform-model nuisance:', {k: round(float(x), 3) for k, x in g.items()}, 'chi2', round(chi, 1))
    exy_n, ar_n = exy_fault_from_tensor(g['e_EE'], g['e_EN'], g['e_NN'])
    print(f'uniform strain nuisance in the fault frame: e_xy {exy_n:+.1f}, areal {ar_n:+.1f} nstrain/yr')
    # Euler contribution to triangle strain (should be ~0: rigid rotation)
    Rp = I['RP'][0.0]['uniform']; rows = []
    for tri in S3.TRIANGLES:
        st = tri.split('-'); jj = [ds['sta'].index(s) for s in st]; ii = [pos[s] for s in st]
        x, y = gr['sta_x'][ii], gr['sta_y'][ii]; vE, vN = ds['v'][jj, 0], ds['v'][jj, 1]
        vx = vE * S0.U[0] + vN * S0.U[1]; vy = vE * S0.V[0] + vN * S0.V[1]
        M = np.c_[np.ones(3), x, y]; ax = np.linalg.solve(M, vx); ay = np.linalg.solve(M, vy)
        exy_obs = 0.5 * (ax[2] + ay[1]) * 1e3; rot = 0.5 * (ay[1] - ax[2]) * 1e3
        pred = np.einsum('scp,p->sc', Rp.G[ii], sol['m'][0]) + np.einsum('scg,g->sc', X[ii], sol['g'])
        parts = {}
        for lab, vv in (('pred_total', pred), ('pred_euler', np.einsum('scg,g->sc', X[ii][:, :, :3], sol['g'][:3])),
                        ('pred_strain', np.einsum('scg,g->sc', X[ii][:, :, 3:6], sol['g'][3:6])),
                        ('pred_coupling', np.einsum('scp,p->sc', Rp.G[ii], sol['m'][0]))):
            px = vv[:, 0] * S0.U[0] + vv[:, 1] * S0.U[1]; py = vv[:, 0] * S0.V[0] + vv[:, 1] * S0.V[1]
            bx = np.linalg.solve(M, px); by = np.linalg.solve(M, py); parts[lab] = 0.5 * (bx[2] + by[1]) * 1e3
        rows.append(dict(triangle=tri, exy_obs_direct=exy_obs, rotation_obs=rot, **parts))
        print(tri, 'station v (E,N) obs:', np.round(ds['v'][jj, :2], 2).tolist(), ' pred:', np.round(pred[:, :2], 2).tolist())
    T = pd.DataFrame(rows); TR = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s3_triangles.csv')
    T = T.merge(TR[(TR.quantity == 'shear_exy') & (TR.model == 'uniform')][['triangle', 'observed', 'predicted']], on='triangle')
    print(T.round(1).to_string(index=False)); T.to_csv(f'{OUT}/a_triangles_direct.csv', index=False)
    return sol


def part_b(I, ds, X, gn):
    print('=== (b) residuals of the main two-region fit ===')
    Rp = I['RP'][0.0]['two']; B, sol, chi = solve_region(I, ds, X, Rp)
    ii = ds['sta_idx']; pred = np.einsum('scp,p->sc', Rp.G[ii], sol['m'][0]) + np.einsum('scg,g->sc', X[ii], sol['g'])
    r = ds['v'] - pred; z = r / ds['sig']; pt = B.parts[0]
    rw = (pt['W'] @ (ds['v'] - pred)[pt['sel']]).ravel()             # whitened residuals, data order station-major
    gr = I['gr']; nsel = pt['sel'].sum(1); idx = np.repeat(np.arange(len(ds['sta'])), nsel); cw = np.bincount(idx, rw ** 2)
    D = pd.DataFrame(dict(sta=ds['sta'], x=gr['sta_x'][ii], y=gr['sta_y'][ii], lon=gr['sta_lon'][ii], lat=gr['sta_lat'][ii],
                          rE=r[:, 0], rN=r[:, 1], rU=r[:, 2], sE=ds['sig'][:, 0], sN=ds['sig'][:, 1], sU=ds['sig'][:, 2],
                          zE=z[:, 0], zN=z[:, 1], zU=z[:, 2], chi2_white=cw))
    D['chi2_diag_h'] = D.zE ** 2 + D.zN ** 2; D['chi2_diag_u'] = (D.zU / S3.U_FACTOR) ** 2
    D = D.sort_values('chi2_white', ascending=False); D.to_csv(f'{OUT}/b_residuals.csv', index=False)
    print(f'chi2 (whitened) {chi:.0f}; sum per-station {cw.sum():.0f}; diag horizontal {D.chi2_diag_h.sum():.0f}, diag U/3 {D.chi2_diag_u.sum():.0f}')
    print('sigma E/N/U median', np.round(np.median(ds['sig'], 0), 3), ' fraction at floor E/N', np.mean(ds['sig'][:, :2] <= 0.2001, 0))
    print('rms residual E/N/U (mm/yr)', np.round(np.sqrt(np.mean(r ** 2, 0)), 2), ' median |r| E/N', np.round(np.median(np.abs(r[:, :2]), 0), 2))
    cs = np.cumsum(D.chi2_white.values) / chi; print('top-5 stations share of chi2', np.round(cs[:5], 2))
    print(D.head(15).round(2).to_string(index=False))
    # whitened chi2 by component
    comp = np.tile(np.arange(3), len(ds['sta'])).reshape(-1, 3)[pt['sel']]
    print('whitened chi2 by comp (E,N,U):', [round(float(np.sum(rw[comp == c] ** 2)), 0) for c in range(3)])
    # sigma needed for chi2/dof 1 if uniform inflation: factor sqrt(chi2/dof)
    print('uniform sigma inflation for chi2/dof=1: x%.1f  (floor 0.2 -> %.1f mm/yr)' % (np.sqrt(chi / 141), 0.2 * np.sqrt(chi / 141)))
    # simple fits: does a far-field shear / higher-order field absorb it? add quadratic (2nd order) velocity field nuisance
    e, n = gr['sta_e'], gr['sta_n']; Q = np.zeros((len(e), 3, 6))
    for c in range(2):
        Q[:, c, 0 + 3 * c] = 1e-4 * e ** 2; Q[:, c, 1 + 3 * c] = 1e-4 * e * n; Q[:, c, 2 + 3 * c] = 1e-4 * n ** 2
    X2 = np.concatenate([X, Q], 2); _, _, chi_q = solve_region(I, ds, X2, Rp)
    print(f'chi2 with an added quadratic horizontal velocity field (6 extra params): {chi_q:.0f} (was {chi:.0f})')
    plot_residuals(D, I)
    return D


def plot_residuals(D, I):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
    for a_, (lab, sc) in zip(ax, (('horizontal residual (obs - two-region model), mm/yr', 1.0),)) if False else []:
        pass
    a0 = ax[0]
    q = a0.quiver(D.x, D.y, D.rE * S0.U[0] + D.rN * S0.U[1], D.rE * S0.V[0] + D.rN * S0.V[1], angles='xy', scale_units='xy', scale=0.25,
                  color='#D55E00', width=0.004)
    a0.quiverkey(q, 0.12, 0.95, 2.0, '2 mm/yr', labelpos='E')
    a0.scatter(D.x, D.y, s=8, c='k', zorder=3)
    for r_ in D.head(10).itertuples():
        a0.annotate(r_.sta, (r_.x, r_.y), fontsize=6, xytext=(2, 2), textcoords='offset points')
    a0.axhline(0, color='0.4', lw=0.8, ls='--'); a0.text(2, 1.5, 'Ferndale line (y = 0)', fontsize=7, color='0.3')
    a0.set_aspect('equal'); a0.set_xlabel('x along az 72.3 (km)'); a0.set_ylabel('y (km, + NNW)')
    a0.set_title('Horizontal residuals of the main fit (fault frame, true scale)', fontsize=9)
    a1 = ax[1]; sc_ = a1.scatter(D.x, D.y, c=np.log10(D.chi2_white), s=40, cmap='magma_r', zorder=3)
    plt.colorbar(sc_, ax=a1, shrink=0.7, label='log10 whitened chi2 per station')
    a1.axhline(0, color='0.4', lw=0.8, ls='--'); a1.set_aspect('equal'); a1.set_xlabel('x (km)')
    a1.set_title('Misfit per station (vertical included at 1/3 weight)', fontsize=9)
    fig.suptitle('S3 check: residuals of the 2008-2021 secular fit (two-region, tau 300, rho 0.5, strain on)', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{R0}/figures/ffslip_s3_residuals_check.png', dpi=140); plt.close(fig)


def part_c(I, ds, X, gn, nlines=200):
    print('=== (c) N/S contrast on top of a shared down-dip profile ===')
    P = I['P']; Gd = I['Gdir'][0.0]; V = S3.CONV['V']
    z = P.fz if hasattr(P, 'fz') else None
    if z is None:
        raise SystemExit('no fine-triangle depth P.fz')
    zb = [0, 10, 15, 20, 25, 1e9]
    print('fine-triangle depth range', float(np.min(z)), float(np.max(z)), ' near-fault area by bin:',
          [round(float(np.sum(P.fA * P.f_near * ((z >= a) & (z < b)))), 0) for a, b in zip(zb[:-1], zb[1:])])

    def param(side, dz=True):
        masks = {}
        if dz:
            for a, b in zip(zb[:-1], zb[1:]):
                m = (z >= a) & (z < b)
                if m.any():
                    masks[f'z{a:g}'] = m
        else:
            masks['all'] = np.ones(len(z), bool)
        if side is not None:
            masks['dN'] = side                                      # extra phi on the 'N' side (contrast on top of the profile)
        return S3.RegionParam(P, Gd, V, masks)

    def fit(side, dz=True, sw='prior', dsx=None, Xx=None):
        dsx = ds if dsx is None else dsx; Xx = X if Xx is None else Xx
        Rp = param(side, dz); B, sol, chi = solve_region(I, dsx, Xx, Rp, sw)
        k = Rp.names.index('dN') if 'dN' in Rp.names else None
        dphi = float(sol['m'][0][k]) if k is not None else np.nan
        sig = np.nan
        if k is not None:
            F = np.zeros((1, Rp.npar)); F[0, k] = 1; sig = float(B.fsig(0, F, np.zeros((1, Xx.shape[2])))[0])
        return chi, dphi, sig, dict(zip(Rp.names, sol['m'][0]))

    north = P.fy > 0
    chi0, _, _, prof = fit(None); chi1, d1, s1, prof1 = fit(north)
    chiu, _, _, _ = fit(None, dz=False); chi2u, d2u, _, _ = fit(north, dz=False)
    print(f'uniform: chi2 {chiu:.0f}; uniform+N/S: {chi2u:.0f} (dphi {d2u:+.3f})')
    print(f'depth-binned profile: chi2 {chi0:.0f} (gain over uniform {chiu - chi0:.0f}); profile', {k: round(float(x), 3) for k, x in prof.items()})
    print(f'profile + N/S contrast at y=0: chi2 {chi1:.0f}, dchi2 {chi0 - chi1:.1f}, dphi_N-S {d1:+.3f} +- {s1:.3f} (formal)')
    rows = [dict(variant='main', dchi2=chi0 - chi1, dphi=d1, sig=s1)]
    for y0 in S3.SCAN:
        c0, _, _, _ = (chi0, 0, 0, 0); c1, dd, ss, _ = fit(P.fy > y0); rows.append(dict(variant=f'scan y0={y0:+.0f}', dchi2=chi0 - c1, dphi=dd, sig=ss))
    for sw in ('zero', 'free'):
        a_, _, _, _ = fit(None, sw=sw); b_, dd, ss, _ = fit(north, sw=sw); rows.append(dict(variant=f'swarm {sw}', dchi2=a_ - b_, dphi=dd, sig=ss))
    Xns = X[:, :, [i for i, n in enumerate(gn) if not n.startswith('e_')]]
    a_, _, _, _ = fit(None, Xx=Xns); b_, dd, ss, _ = fit(north, Xx=Xns); rows.append(dict(variant='strain off', dchi2=a_ - b_, dphi=dd, sig=ss))
    for drop in ('north', 'band:-10:0', 'band:0:10'):
        dsx = S3.dataset(I, *S3.secular(I, 'secular', S3.TAU_MAIN)[:3], S3.RHO_MAIN, drop=drop)
        a_, _, _, _ = fit(None, dsx=dsx); b_, dd, ss, _ = fit(north, dsx=dsx); rows.append(dict(variant=f'drop {drop}', dchi2=a_ - b_, dphi=dd, sig=ss))
    stw, vw, Lw, cw, fw = S3.secular(I, 'W0', S3.TAU_MAIN); dsw = S3.dataset(I, stw, vw, Lw, S3.RHO_MAIN); dsw['cover'] = cw
    Xw, _ = S3.nuisance(I, 'W0', S3.TAU_MAIN, True, cw)
    a_, _, _, _ = fit(None, dsx=dsw, Xx=Xw); b_, dd, ss, _ = fit(north, dsx=dsw, Xx=Xw); rows.append(dict(variant='W0 2008-13', dchi2=a_ - b_, dphi=dd, sig=ss))
    for rho in (0.35, 0.7):
        dsr = S3.dataset(I, *S3.secular(I, 'secular', S3.TAU_MAIN)[:3], rho); dsr['cover'] = ds['cover']
        a_, _, _, _ = fit(None, dsx=dsr); b_, dd, ss, _ = fit(north, dsx=dsr); rows.append(dict(variant=f'rho {rho}', dchi2=a_ - b_, dphi=dd, sig=ss))
    Rv = pd.DataFrame(rows); print(Rv.round(3).to_string(index=False)); Rv.to_csv(f'{OUT}/c_profile_contrast.csv', index=False)
    # along-strike random-boundary null: lines within +-20 deg of the margin-normal ... i.e. of the Ferndale line direction (x axis)
    rng = np.random.default_rng(42); rl = []
    for j in range(nlines):
        for _ in range(200):
            th = np.radians(rng.uniform(-20, 20)); px, py = rng.uniform(-10, 70), rng.uniform(-50, 30)
            side = (np.cos(th) * (P.fy - py) - np.sin(th) * (P.fx - px)) > 0
            fa = np.sum(P.fA * P.f_near * side) / np.sum(P.fA * P.f_near)
            if 0.25 <= fa <= 0.75:
                break
        c1, dd, _, _ = fit(side); rl.append(dict(line=j, th_deg=float(np.degrees(th)), py=py, frac=fa, dchi2=chi0 - c1, dphi=dd))
    RL = pd.DataFrame(rl); RL.to_csv(f'{OUT}/c_alongstrike_null.csv', index=False)
    p = float(np.mean(RL.dchi2 >= chi0 - chi1))
    print(f'along-strike null ({nlines} lines, |angle to Ferndale line| <= 20 deg): median dchi2 {RL.dchi2.median():.1f}, 95% '
          f'{RL.dchi2.quantile(0.95):.1f}, max {RL.dchi2.max():.1f}; Ferndale line {chi0 - chi1:.1f}; p = {p:.3f}; '
          f'fraction of lines with dphi>0: {np.mean(RL.dphi > 0):.2f}')


def part_q(I, ds, X, gn):
    """(a2) the 2014 postseismic amplitude-change nuisance: size, strain at the triangles, and the fit without it"""
    print('=== (a2) q2014 amplitude-change column ===')
    PR = I['PR']; amp = PR[(PR.quake == 'q2014') & (PR.tau_d == S3.TAU_MAIN)].amp.iloc[0]
    print('S1 fitted network amplitude of the 2014 M6.8 postseismic at tau 300:', amp)
    q = X[:, :, gn.index('d_amp_post_q2014')]; ii = ds['sta_idx']; qh = np.hypot(q[ii, 0], q[ii, 1])
    gr = I['gr']; o = np.argsort(-qh)
    print('unit column |v_h| (mm/yr per unit change) at the 8 largest stations:',
          [(ds['sta'][k], round(float(qh[k]), 3), round(float(gr['sta_x'][ii[k]]), 0), round(float(gr['sta_y'][ii[k]]), 0)) for k in o[:8]])
    print('median |v_h| of the unit column:', round(float(np.median(qh)), 3))
    out = []
    for lab, keep in (('all nuisance (main)', gn), ('no q2014 column', [n for n in gn if n != 'd_amp_post_q2014']),
                      ('no q2014, no strain', ['omega_x', 'omega_y', 'omega_z'])):
        Xk = X[:, :, [gn.index(n) for n in keep]]
        for m in ('uniform', 'two'):
            Rp = I['RP'][0.0][m]; B, sol, chi = solve_region(I, ds, Xk, Rp)
            r = dict(nuisance=lab, model=m, chi2=chi, **{f'm_{n}': float(x) for n, x in zip(Rp.names, sol['m'][0])},
                     **{f'g_{n}': float(x) for n, x in zip(keep, sol['g'])})
            if m == 'two':
                pos = I['pos']
                for tri in S3.TRIANGLES:
                    st = tri.split('-'); jj = [pos[s] for s in st]; x, y = gr['sta_x'][jj], gr['sta_y'][jj]
                    pred = np.einsum('scp,p->sc', Rp.G[jj], sol['m'][0]) + np.einsum('scg,g->sc', Xk[jj], sol['g'])
                    px = pred[:, 0] * S0.U[0] + pred[:, 1] * S0.U[1]; py = pred[:, 0] * S0.V[0] + pred[:, 1] * S0.V[1]
                    M = np.c_[np.ones(3), x, y]; r[f'exy_{tri}'] = 0.5 * (np.linalg.solve(M, px)[2] + np.linalg.solve(M, py)[1]) * 1e3
                if 'd_amp_post_q2014' in keep:
                    qc = np.zeros(Xk.shape[2]); qc[keep.index('d_amp_post_q2014')] = sol['g'][keep.index('d_amp_post_q2014')]
                    for tri in list(S3.TRIANGLES)[:2]:
                        st = tri.split('-'); jj = [pos[s] for s in st]; x, y = gr['sta_x'][jj], gr['sta_y'][jj]
                        pv = np.einsum('scg,g->sc', Xk[jj], qc); px = pv[:, 0] * S0.U[0] + pv[:, 1] * S0.U[1]; py = pv[:, 0] * S0.V[0] + pv[:, 1] * S0.V[1]
                        M = np.c_[np.ones(3), x, y]
                        print(f'  q2014 term alone, e_xy on {tri}: {0.5 * (np.linalg.solve(M, px)[2] + np.linalg.solve(M, py)[1]) * 1e3:+.1f}')
            out.append(r)
    D = pd.DataFrame(out); D.to_csv(f'{OUT}/a2_q2014.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(D.round(3).T.to_string())


def quad_cols(gr):
    e, n = gr['sta_e'], gr['sta_n']; Q = np.zeros((len(e), 3, 6))
    for c in range(2):
        Q[:, c, 0 + 3 * c] = 1e-4 * e ** 2; Q[:, c, 1 + 3 * c] = 1e-4 * e * n; Q[:, c, 2 + 3 * c] = 1e-4 * n ** 2
    return Q


def part_c2(I, ds, X, gn, nlines=200):
    """H1 against a shared down-dip (depth-binned) coupling profile, variants of network and nuisance, along-strike null"""
    print('=== (c2) N/S contrast on top of a shared depth-binned profile; network / nuisance variants ===')
    P = I['P']; Gd = I['Gdir'][0.0]; V = S3.CONV['V']; z = P.fz; gr = I['gr']
    zb = [0, 10, 15, 20, 25, 1e9]; prof = {f'z{a:g}': (z >= a) & (z < b) for a, b in zip(zb[:-1], zb[1:])}
    Q = quad_cols(gr); iq = gn.index('d_amp_post_q2014')
    nus = {'main': X, 'no_q2014': np.delete(X, iq, 2), 'main+quad': np.concatenate([X, Q], 2),
           'no_q2014+quad': np.concatenate([np.delete(X, iq, 2), Q], 2)}
    st, v, Le, cover, full = S3.secular(I, 'secular', S3.TAU_MAIN)
    dist = {s: float(np.hypot(gr['sta_x'][I['pos'][s]], gr['sta_y'][I['pos'][s]])) for s in st}
    dsets = {'all50': ds}
    for R in (75, 100):
        dsr = S3.dataset(I, st, v, Le, S3.RHO_MAIN, drop=tuple(s for s in st if dist[s] > R)); dsr['cover'] = cover; dsets[f'r<={R}km'] = dsr

    def fit(dsx, Xx, side, use_prof=True):
        m = dict(prof) if use_prof else {'all': np.ones(len(z), bool)}
        if side is not None:
            m['dN'] = side
        Rp = S3.RegionParam(P, Gd, V, m); B, sol, chi = solve_region(I, dsx, Xx, Rp)
        out = dict(chi2=chi, **dict(zip(Rp.names, np.round(sol['m'][0], 3))))
        if side is not None:
            k = Rp.names.index('dN'); F = np.zeros((1, Rp.npar)); F[0, k] = 1
            out['dphi'] = float(sol['m'][0][k]); out['dphi_sig'] = float(B.fsig(0, F, np.zeros((1, Xx.shape[2])))[0])
        return out

    rows = []
    north = P.fy > 0
    for dn, dsx in dsets.items():
        for nn, Xx in nus.items():
            nd = int(np.isfinite(dsx['sig']).sum())
            u = fit(dsx, Xx, None, False); u2 = fit(dsx, Xx, north, False); p0 = fit(dsx, Xx, None); p1 = fit(dsx, Xx, north)
            rows.append(dict(data=dn, nuis=nn, nsta=len(dsx['sta']), chi2_unif=u['chi2'], chi2_prof=p0['chi2'], chi2_prof_dof=p0['chi2'] / (nd - 7 - Xx.shape[2]),
                             dchi2_NS_on_unif=u['chi2'] - u2['chi2'], dphi_on_unif=u2['dphi'],
                             dchi2_NS_on_prof=p0['chi2'] - p1['chi2'], dphi_on_prof=p1['dphi'], dphi_sig_formal=p1['dphi_sig'],
                             profile=' '.join(f"{k}:{p0[k]:.2f}" for k in prof), s1=p1['s1'], s2=p1['s2']))
    Rv = pd.DataFrame(rows); Rv.to_csv(f'{OUT}/c2_profile_contrast.csv', index=False)
    with pd.option_context('display.width', 300, 'display.max_colwidth', 80):
        print(Rv.round(3).to_string(index=False))
    # W0 and rho variants, main nuisance and no_q2014+quad, r<=100
    for nn in ('main', 'no_q2014+quad'):
        for lab, rho, span in (('rho0.35', 0.35, 'secular'), ('rho0.7', 0.7, 'secular'), ('W0', 0.5, 'W0')):
            st_, v_, L_, c_, _ = S3.secular(I, span, S3.TAU_MAIN)
            d_ = {s: float(np.hypot(gr['sta_x'][I['pos'][s]], gr['sta_y'][I['pos'][s]])) for s in st_}
            dsx = S3.dataset(I, st_, v_, L_, rho, drop=tuple(s for s in st_ if d_[s] > 100)); dsx['cover'] = c_
            Xs, gs = S3.nuisance(I, span, S3.TAU_MAIN, True, c_)
            if nn != 'main':
                Xs = np.concatenate([Xs[:, :, [i for i, g in enumerate(gs) if g != 'd_amp_post_q2014']], Q], 2)
            p0 = fit(dsx, Xs, None); p1 = fit(dsx, Xs, north)
            print(f'r<=100km {nn:14s} {lab:8s}: dchi2 {p0["chi2"] - p1["chi2"]:8.1f}  dphi {p1["dphi"]:+.3f} +- {p1["dphi_sig"]:.3f}  chi2/dof-ish {p0["chi2"] / (np.isfinite(dsx["sig"]).sum() - 7 - Xs.shape[2]):.1f}')
    # along-strike random-boundary null (lines within +-20 deg of the Ferndale line = margin-normal lines = along-strike splits)
    for dn, nn in (('all50', 'main'), ('r<=100km', 'no_q2014+quad')):
        dsx, Xx = dsets[dn], nus[nn]; c0 = fit(dsx, Xx, None)['chi2']; obs = fit(dsx, Xx, north)
        rng = np.random.default_rng(42); rl = []
        for j in range(nlines):
            for _ in range(200):
                th = np.radians(rng.uniform(-20, 20)); px, py = rng.uniform(-10, 70), rng.uniform(-50, 30)
                side = (np.cos(th) * (P.fy - py) - np.sin(th) * (P.fx - px)) > 0
                fa = np.sum(P.fA * P.f_near * side) / np.sum(P.fA * P.f_near)
                if 0.25 <= fa <= 0.75:
                    break
            o = fit(dsx, Xx, side); rl.append(dict(line=j, th_deg=float(np.degrees(th)), py=py, frac=fa, dchi2=c0 - o['chi2'], dphi=o['dphi']))
        RL = pd.DataFrame(rl); RL.to_csv(f'{OUT}/c2_alongstrike_null_{dn}_{nn}.csv', index=False); d0 = c0 - obs['chi2']
        print(f'along-strike null [{dn}, {nn}] ({nlines} lines, <=20 deg from the Ferndale line, on the depth profile): Ferndale dchi2 {d0:.1f} '
              f'(dphi {obs["dphi"]:+.3f}); null median {RL.dchi2.median():.1f}, 95% {RL.dchi2.quantile(0.95):.1f}, max {RL.dchi2.max():.1f}; '
              f'p = {np.mean(RL.dchi2 >= d0):.3f}; lines with dphi>0: {np.mean(RL.dphi > 0):.2f}; dphi median {RL.dphi.median():+.3f}')


def part_lines():
    """(c0) production random-boundary null: delta-chi2 vs line angle relative to the Ferndale line (x axis)"""
    import glob
    f = sorted(glob.glob(f'{R0}/data/sci/ferndale_slip/s3_random*'))[0]; L = pd.read_csv(f); print(f, len(L))
    ang = np.abs(((L.azimuth_xy_deg + 90) % 180) - 90)          # 0 = parallel to the Ferndale line (along-strike split)
    L['ang'] = ang
    for a0, a1 in ((0, 20), (20, 45), (45, 70), (70, 90)):
        g = L[(ang >= a0) & (ang < a1)]
        print(f'angle to Ferndale line {a0:2d}-{a1:2d} deg: n {len(g):3d}, dchi2 median {g.dchi2.median():8.1f}, max {g.dchi2.max():8.1f}')
    print('Ferndale-line dchi2 rank among lines within 20 deg:', float(np.mean(L[ang < 20].dchi2 >= 296.6)))


def part_rev():
    """revised S3 code check (2026-12-03, second review): no coupling result printed.
    (1) sigma_add calibrated on the null (profile-only) model vs on H1; (2) posterior correlation of dphi_N-S with the quadratic
    coefficients (depends on geometry and covariance only)."""
    import importlib; M = importlib.reload(S3)

    class A2:
        smoke = True; fake_data = False
    I = M.load_inputs(A2()); M.CTX['I'] = I; SM = M.swarm_moments(); M.CTX['swarm_rate'] = dict(zip(SM.patch, SM.rate_mm_yr))
    import json
    s_add = json.load(open(f'{R0}/data/sci/ferndale_slip/s3_sigma_add.json'))['sigma_add_mm_yr']; M.CTX['s_add'] = s_add
    st, v, Le, cover, full = M.secular(I, 'secular', M.TAU_MAIN)
    ds = M.dataset(I, st, v, Le, M.RHO_MAIN, s_add=s_add); ds['cover'] = cover
    X, gn, gp, groups = M.nuisance(I, 'secular', M.TAU_MAIN, cover)
    RP = I['RP'][0.0]; nd = int(np.isfinite(ds['sig']).sum())
    for lab, Pm in (('H1 (prof1)', RP['prof1']), ('null (prof0)', RP['prof0'])):
        f = M.fit_prof(I, ds, X, gp, Pm, 'prior'); pr = M.predict(Pm, X, f['sol'], ds['sta_idx']); tc = M.true_chi2_by_comp(ds, pr)
        dof = nd - Pm.npar - X.shape[2] + 2; sa = {}
        for c, cn in enumerate(H.COMP):
            ratio = tc[cn] / (ds['sig'].shape[0] * dof / nd)
            sa[cn] = float(np.sqrt(max(1e-4, ratio * np.mean(ds['sig'][:, c] ** 2) - np.mean(ds['sig_formal'][:, c] ** 2))))
        print(f'{lab}: chi2/dof per comp at current sigma_add', {k: round(tc[k] / (ds["sig"].shape[0] * dof / nd), 4) for k in tc},
              ' -> one-step sigma_add', {k: round(x, 3) for k, x in sa.items()})
        if lab.startswith('H1'):
            B, sol = f['B'], f['sol']
    pt = B.parts[0]; Si = B.Sinv; Cm = pt['Ninv'] + pt['NAB'] @ Si @ pt['NAB'].T; Cmg = -pt['NAB'] @ Si
    k = RP['prof1'].i_dN; iq = groups['quad']
    var_d = Cm[k, k]; cdq = Cmg[k, iq]; Cqq = Si[np.ix_(iq, iq)]
    corr = cdq / np.sqrt(var_d * np.diag(Cqq)); R2 = float(cdq @ np.linalg.solve(Cqq, cdq) / var_d)
    print('posterior corr(dphi_N-S, quad coefs)', dict(zip([gn[i] for i in iq], np.round(corr, 3))), f'; multiple R^2 with all 6: {R2:.3f}'
          f' (dphi sigma inflation from the quad block ~ x{1 / np.sqrt(1 - R2):.2f})')
    for grp in ('euler', 'strain', 'q2014'):
        ig = groups.get(grp)
        if ig:
            c_ = Cmg[k, ig]; Cg = Si[np.ix_(ig, ig)]; print(f'  multiple R^2 with {grp}: {float(c_ @ np.linalg.solve(Cg, c_) / var_d):.3f}')
    for j, nm in enumerate(RP['prof1'].names[:RP['prof1'].nb]):
        print(f'  corr(dphi, {nm}) = {Cm[k, j] / np.sqrt(var_d * Cm[j, j]):+.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', default='all'); ap.add_argument('--nlines', type=int, default=200)
    a = ap.parse_args()
    if a.part == 'rev':
        part_rev(); sys.exit()
    I, ds, X, gn = setup()
    print('nuisance names', gn, ' nsta', len(ds['sta']))
    if a.part in ('lines', 'all'):
        part_lines()
    if a.part in ('a', 'all'):
        part_a(I, ds, X, gn)
    if a.part in ('q', 'all'):
        part_q(I, ds, X, gn)
    if a.part in ('b', 'all'):
        part_b(I, ds, X, gn)
    if a.part in ('c2', 'all'):
        part_c2(I, ds, X, gn, a.nlines)
    if a.part == 'c':
        part_c(I, ds, X, gn, a.nlines)




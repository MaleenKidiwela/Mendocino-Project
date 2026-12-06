#!/usr/bin/env python3
"""Fable S2 code review checks, 2026-12-03 (read-only on the reviewed scripts).
Usage: nice -n 10 env OMP_NUM_THREADS=1 python scripts/checks_2026_12_03_s2review.py <check>"""
import os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'; sys.path.insert(0, f'{R0}/scripts'); OUT = f'{R0}/data/sci/ferndale_slip'


def setup():
    import sci_ffslip_s2_resolution as S2
    class A: smoke = True
    I = S2.load_inputs(A()); ws = S2.window_sets(I); T = S2.build_tests(I)
    return S2, I, ws, T


def basics():
    """fault_comps order, quiet-noise npz content, column norms vs damping"""
    S2, I, ws, T = setup(); import sci_ffslip_hist as H
    gr = I['gr']; print('fault_comps', gr['fault_comps'], 'G_int', gr['G_int'].shape, 'G_s1', gr['G_s1'].shape)
    z = np.load(f'{OUT}/s1_quiet_dv.npz')
    for s in ('all', 'clean'):
        X = z[f'{s}_E']; print(s, 'dates', list(z[f'{s}_dates']), 'nsta', X.shape[1], 'finite frac', np.isfinite(X).mean().round(2))
    P = I['Ps'][1]; w = ws['w2'][3]; sig = w['sig'] * [1, 1, 3]
    G = P.G[w['sta_idx']]; A = (G / sig[:, :, None]).reshape(-1, P.npar)
    cn = np.linalg.norm(A, axis=0)
    for b, sl in P.sl.items():
        print(f'  col norm {b}: median {np.median(cn[sl]):.3g} max {cn[sl].max():.3g}')
    print('  area s1, s2 (km2)', P.pan['s1']['area'], P.pan['s2']['area'], 'damping eps at lam .1 x .3 =', 0.1 * 0.3 + 1e-4)


def swarm_damp():
    """test 5 s1/s2 noise-free recovery vs damping"""
    S2, I, ws, T = setup(); import sci_ffslip_hist as H
    for nm, blk in (('5_s1_180d_M5.9', 's1'), ('5_s2_100d_M5.9', 's2')):
        wins = ws['w1']; D, tr, _ = S2.forward(I, T[nm], wins); k = int(np.argmax([abs(t[blk]) for t in tr])); w = wins[k]
        P = I['Ps'][w['epoch']]
        for lam, damp in ((0.1, 0.3), (0.1, 0.0), (0.1, 1.0)):
            op = H.Operator(P, w['sta_idx'], w['sig'] * [1, 1, 3], lam, eps=lam * damp + 1e-4, want_R=False)
            m = op.solve(D[k][w['sta_idx']])
            print(f'{nm} lam {lam} damp {damp}: true {tr[k][blk]:.0f} rec {float(P.block(m, blk)[0]):.1f} mm/yr')


def null_exhaustive():
    """all 8 quiet dates (sign irrelevant for |z|) through each window operator: exact null exceedance fraction per surface"""
    S2, I, ws, T = setup(); import sci_ffslip_hist as H
    S2.CTX.update(lam=0.1, damp=0.3, corr=None)
    qn = H.QuietNoise(f'{OUT}/s1_quiet_dv.npz', I['sta_all'], flip=False); nd = len(qn.dates)
    for wn in ('w1', 'w2'):
        Z = []
        for w in ws[wn]:
            P = I['Ps'][w['epoch']]; op = S2.mkop(P, w['sta_idx'], w['sig'])
            X = qn.dv[:, w['sta_idx'], :] * w['kscale'][None, None]
            gap = ~np.isfinite(X); X[gap] = 0.0          # gaps -> 0 (lower bound on real-noise exceedance)
            sn, SF = S2.surf_functionals(P); s = op.fsig(SF, 'noise')[0]; v = SF @ op.solve(X)
            Z.append(np.where(s[:, None] > 0, v / np.where(s > 0, s, 1)[:, None], np.nan))
        Z = np.array(Z)   # (nwin, nsurf, ndates)
        print(wn, 'rms z per surface (over windows x dates):', dict(zip(sn, np.round(np.sqrt(np.nanmean(Z ** 2, axis=(0, 2))), 2))))
        print(wn, '|z|>2 fraction:', dict(zip(sn, np.round(np.nanmean(np.abs(Z) > 2, axis=(0, 2)), 3))),
              'n samples per surface', Z.shape[0] * Z.shape[2], 'distinct noise vectors', nd)


def _sets():
    S2, I, ws, T = setup(); import sci_ffslip_hist as H
    qn = H.QuietNoise(f'{OUT}/s1_quiet_dv.npz', I['sta_all'], npz_short=S2.NPZ_SHORT)
    near = sorted(set(I['T'].sta)); ii = np.array([I['pos'][s] for s in near])
    e, n = I['gr']['sta_e'][ii], I['gr']['sta_n'][ii]; dist = np.hypot(e[:, None] - e[None, :], n[:, None] - n[None, :])
    sets = {}
    for kind in qn.kinds:
        ref = np.array([float(S2.S1.sig_dv(H.KIND_L[kind], c, I['table'])) for c in H.COMP])
        fac = np.array([[I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in near])
        sets[kind] = qn.vectors(kind, ii) / (ref[None, None, :] * fac[None])
    return S2, I, ws, T, H, qn, sets, dist, near


def cov_profile():
    """review 2: profile log-likelihood in rho and ell per kind; LR of per-kind rho vs pooled; station spacing; date overlap;
    network-average variance implied by each fit"""
    S2, I, ws, T, H, qn, sets, dist, near = _sets()
    dd = dist + np.eye(len(dist)) * 1e9
    print('nearest-neighbour station distance km: median %.1f, 10-90%% %.1f-%.1f; pair dist 10/50%%: %.1f %.1f' % (
        np.median(dd.min(1)), *np.percentile(dd.min(1), [10, 90]), *np.percentile(dist[np.triu_indices(len(dist), 1)], [10, 50])))
    for kind in qn.kinds:
        print(kind, 'dates', list(qn.dates[kind])[:60])
    ells = (2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 40.0)
    rhos = np.round(np.arange(0, 0.61, 0.05), 2)
    for c, cn in enumerate(H.COMP):
        tot = {}
        for kind in qn.kinds:
            Z = sets[kind]; tab = {(r, l): H.corr_loglik(Z[:, :, c], dist, r, l) for r in rhos for l in ells}
            for k, v in tab.items():
                tot[k] = tot.get(k, 0) + v[0]
            best = max(tab, key=lambda k: tab[k][0]); L0 = tab[best][0]
            prof_l = {l: round(max(tab[(r, l)][0] for r in rhos) - L0, 1) for l in ells}
            prof_r = {r: round(max(tab[(r, l)][0] for l in ells) - L0, 1) for r in rhos}
            print(f'{cn} {kind}: best rho {best[0]} ell {best[1]} a {tab[best][1]:.2f}; dlogL profile ell {prof_l}')
            print(f'      profile rho {prof_r}')
            sets[kind + '_tab' + cn] = tab
        bj = max(tot, key=tot.get)
        lr = 2 * (sum(max(sets[k + '_tab' + cn][key][0] for key in sets[k + '_tab' + cn]) for k in qn.kinds) - tot[bj])
        print(f'{cn} joint best {bj}; LR per-kind (rho,ell) vs pooled = {lr:.1f} on {2 * (len(qn.kinds) - 1)} dof')
        # network-average variance (all near stations, equal weights) per fit, in units of the table sigma^2
        for kind in qn.kinds:
            for lab, (r, l) in (('own', max(sets[kind + '_tab' + cn], key=lambda k: sets[kind + '_tab' + cn][k][0])), ('pooled', bj)):
                a = sets[kind + '_tab' + cn][(r, l)][1]; R = r + (1 - r) * np.exp(-dist / l); np.fill_diagonal(R, 1)
                print(f'   {kind} {lab} rho {r} ell {l}: a {a:.2f}, sd of the {len(near)}-station mean {a * np.sqrt(R.mean()):.3f}')
        # direct: empirical sd of the network mean vs prediction
        for kind in qn.kinds:
            Z = sets[kind]
            m = np.nanmean(Z[:, :, c], 1); print(f'   {kind}: empirical rms of the per-date network mean {np.sqrt(np.mean(m ** 2)):.3f} (n {len(m)})')


def blocks_check():
    """review 3: block model with a truth that is uniform on the N (S) block -> must return 1; column correlation N/S/far;
    test 1a through the block model with and without the far block"""
    S2, I, ws, T = setup(); import sci_ffslip_hist as H
    for ep, w in ((1, ws['w2'][3]), (2, ws['w2'][-1])):
        P = I['Ps'][ep]; B = I['Pb'][ep]; ii = w['sta_idx']
        print('epoch', ep, w['label'], 'surfaces within 30 km:', pd.Series(P.f_surf[P.f_dtr <= 30]).value_counts().to_dict(),
              'off-shore within 30 km area frac', round(float((P.fA * (P.f_dtr <= 30) * P.f_off).sum() / (P.fA * (P.f_dtr <= 30)).sum()), 2))
        op = H.Operator(B, ii, w['sig'], 0.0, eps=1e-4, u_factor=S2.U_FACTOR, want_R=False)
        A = op.A; An = A / np.linalg.norm(A, axis=0); C = An.T @ An
        nm = list(B.sl); print('  whitened column correlation (p comps):', {f'{a}-{b}': round(float(C[B.sl[a].start, B.sl[b].start]), 2)
              for a, b in (('N_p', 'far_p'), ('S_p', 'far_p'), ('N_p', 'S_p'), ('N_p', 'N_m'), ('far_p', 'far_m'))})
        for blk in ('N', 'S'):
            m = np.zeros(B.npar); m[B.sl[f'{blk}_p']] = 1 / (2 * B.ca); m[B.sl[f'{blk}_m']] = 1 / (2 * B.ca)   # c1 = 1 mm/yr
            d = np.einsum('nkp,p->nk', B.G[ii], m); r = op.solve(d)
            print(f'  uniform {blk} truth -> rec N {B.F_avg_block("N") @ r:.3f} S {B.F_avg_block("S") @ r:.3f} far {B.F_avg_block("far") @ r:.3f}')
        for tn in ('1a', '1b'):
            D, tr, _ = S2.forward(I, T[tn], ws['w2']); k = ws['w2'].index(w) if True else 0
            kk = int(np.argmax([np.abs(t['int']).sum() if np.ndim(t['int']) else 0 for t in tr]))
            if ws['w2'][kk]['epoch'] != ep:
                continue
            w2 = ws['w2'][kk]; ii2 = w2['sta_idx']; op2 = H.Operator(B, ii2, w2['sig'], 0.0, eps=1e-4, u_factor=S2.U_FACTOR, want_R=False)
            bt = S2.BLOCK_TARGET[tn]; tv = float(np.sum(P.fA * B.masks[bt] * tr[kk]['int']) / B.area[bt])
            r = op2.solve(D[kk][ii2]); inj = float(np.sum(P.fA * tr[kk]['int']))
            print(f'  {tn} {w2["label"]}: true {bt}-avg {tv:.2f}; rec {B.F_avg_block(bt) @ r / tv:.2f}, far pot/inj {B.F_pot_block("far") @ r / inj:.2f}; '
                  f'truth potency inside N+S {float(np.sum(P.fA * (B.masks["N"] | B.masks["S"]) * tr[kk]["int"])) / inj:.2f}')
            # drop far block
            keep = np.ones(B.npar, bool); keep[B.sl['far_p']] = keep[B.sl['far_m']] = False
            Aw = op2.A[:, keep]; dw = op2.W @ op2.data(D[kk][ii2])
            if dw is not None:
                x = np.linalg.lstsq(Aw, dw, rcond=None)[0]; full = np.zeros(B.npar); full[keep] = x
                print(f'     without far block: rec {B.F_avg_block(bt) @ full / tv:.2f}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

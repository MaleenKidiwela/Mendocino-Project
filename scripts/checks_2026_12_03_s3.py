#!/usr/bin/env python3
"""Quick checks for S3 (coupling state), 2026-12-03. Usage: nice -n 10 python -I scripts/checks_2026_12_03_s3.py <check>"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')


def bordered_vs_direct():
    """hist.Bordered (Schur complement, 2 windows, shared nuisance, priors) vs one direct augmented least-squares solve:
    model, nuisance, posterior sigma (inverse normal matrix) and noise sigma (explicit linear operator)"""
    import sci_ffslip_hist as H
    from scipy import linalg as sla
    rng = np.random.default_rng(3)

    class Pm:
        def __init__(s, G, L):
            s.G = G; s.npar = G.shape[2]; s.L = L

        def reg(s, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
            from scipy import sparse as sp
            return sp.vstack([sp.csr_matrix(lam * s.L), sp.diags(np.full(s.npar, eps))]).tocsr()
    nsta, np1, np2, ng = 12, 6, 5, 3
    Ps = [Pm(rng.normal(size=(nsta, 3, np1)), rng.normal(size=(np1, np1))), Pm(rng.normal(size=(nsta, 3, np2)), rng.normal(size=(np2, np2)))]
    X = [rng.normal(size=(nsta, 3, ng)) for _ in range(2)]
    wins = [dict(sta_idx=np.arange(nsta), sig=rng.uniform(0.5, 2, size=(nsta, 3)), epoch=1),
            dict(sta_idx=np.arange(2, nsta), sig=rng.uniform(0.5, 2, size=(nsta - 2, 3)), epoch=1)]
    corr = H.CorrModel(rng.uniform(0, 50, nsta), rng.uniform(0, 50, nsta), {c: (0.3, 15.0) for c in H.COMP})
    pri = [(rng.uniform(0, 1, np1), rng.normal(size=np1)), None]; data = [rng.normal(size=(nsta, 3)), rng.normal(size=(nsta - 2, 3))]
    B = H.Bordered(Ps, wins, X, 0.7, corr=corr, u_factor=3.0, prior=pri); sol = B.solve(data)
    # direct: stack [A1 0 B1; 0 A2 B2; R1 0 0; 0 R2 0; prior rows] [m1 m2 g]
    rows, rhs, Ys = [], [], []
    for k, (P, w) in enumerate(zip(Ps, wins)):
        sel, Ct, W = H.data_cov(w['sig'], (0, 1, 2), corr, w['sta_idx'], 3.0)
        Gd = P.G[w['sta_idx']][sel]; Xd = X[k][w['sta_idx']][sel]
        blk = [np.zeros((len(Gd), np1)), np.zeros((len(Gd), np2))]; blk[k] = W @ Gd; rows.append(np.hstack(blk + [W @ Xd]))
        rhs.append(W @ data[k][sel]); Ys.append((W, Ct, sel))
        Rg = P.reg(0.7).toarray(); blk = [np.zeros((len(Rg), np1)), np.zeros((len(Rg), np2))]; blk[k] = Rg
        rows.append(np.hstack(blk + [np.zeros((len(Rg), ng))])); rhs.append(np.zeros(len(Rg)))
    w2, t = pri[0]; Pr = np.hstack([np.diag(np.sqrt(w2)), np.zeros((np1, np2 + ng))]); rows.append(Pr); rhs.append(np.sqrt(w2) * t)
    A = np.vstack(rows); b = np.concatenate(rhs); x = np.linalg.lstsq(A, b, rcond=None)[0]
    print('max |m1 diff|', np.abs(x[:np1] - sol['m'][0]).max(), '|m2 diff|', np.abs(x[np1:np1 + np2] - sol['m'][1]).max(),
          '|g diff|', np.abs(x[-ng:] - sol['g']).max())
    Ninv = np.linalg.inv(A.T @ A)
    Fm = rng.normal(size=(2, np2)); Fg = rng.normal(size=(2, ng)); F = np.hstack([np.zeros((2, np1)), Fm, Fg])
    print('post sigma direct', np.sqrt(np.diag(F @ Ninv @ F.T)).round(5), 'bordered', B.fsig(1, Fm, Fg, 'post').round(5))
    # noise: estimate = Ninv A' b, data part of b = W d -> cov = sum over windows of K_k Ct_k K_k'
    K = Ninv @ A.T; C = 0; r0 = 0
    for k, (W, Ct, sel) in enumerate(Ys):
        n = sel.sum(); Kk = K[:, r0:r0 + n] @ W; C = C + Kk @ Ct @ Kk.T; r0 += n + Ps[k].reg(0.7).shape[0]
    print('noise sigma direct', np.sqrt(np.diag(F @ C @ F.T)).round(5), 'bordered', B.fsig(1, Fm, Fg, 'noise').round(5))


def stress_sign():
    """sign convention of the slab-fault shear stress sigma_xy (fault frame x = along strike +ENE, y = +NNW): stress CHANGE from
    LL slip (north side moves -x) on a vertical patch, evaluated on the patch plane just beyond its edge and at its centre
    (off the plane by 0.5 km). Loading in the LL sense has the opposite sign of the stress drop at the patch centre."""
    import sci_ffslip_s0_geometry as S0
    P = S0.p3([0, 20, 20, 0], [0] * 4, [10, 10, 20, 20]); T = np.array([P[[0, 1, 2]], P[[0, 2, 3]]])
    bl, side = S0.fault_comps(2)[0][0]; sl = S0.local_slip(T, bl, side)
    obs = S0.p3([10, 10, 25], [0.5, -0.5, 0.0], [15, 15, 15])
    e = S0.HS.strain_free(np.ascontiguousarray(obs), T, sl, S0.NU); s = S0.HS.strain_to_stress(e, 30e9, S0.NU)
    Sg = np.zeros((3, 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        Sg[:, i, j] = Sg[:, j, i] = s[:, k]
    u = np.r_[S0.U, 0]; n = np.r_[S0.V, 0]; t = np.einsum('i,nij,j->n', u, Sg, n)
    print('sigma_xy (Pa per m LL slip): centre north side %.3e, centre south side %.3e, along strike beyond the edge %.3e' % tuple(t))
    print('-> LL slip lowers sigma_xy at the patch (stress drop) if the centre values are of opposite sign to the edge value;'
          ' LL-sense LOADING therefore has the sign of the edge value')



def swarm_moments():
    """seismic moment summed over ComCat events (data/faults/cat/comcat_nc_*.csv) near the s1 / s2 patches, 2008-06-20..2021-06-20
    (the S3 secular span), M0 from mag treated as Mw (Hanks-Kanamori). Boxes: see sci_ffslip_s3_state.SWARM_BOX."""
    import sci_ffslip_s3_state as S3
    print(S3.swarm_moments().to_string(index=False))


if __name__ == '__main__':
    globals()[sys.argv[1]]()

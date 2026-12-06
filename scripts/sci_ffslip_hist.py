#!/usr/bin/env python3
"""Ferndale slip history: windowed slip-rate-change inversion (module; used by S2 now, S3/S5 later). 2026-12-03.
NOT REVIEWED (Fable code review before any production run). Plan: plans/ferndale_slowslip_final_plan.md sections 1.1-1.4, 3.

Data
- Per window k: velocity CHANGE of the near stations relative to a reference (mm/yr), E/N/U. U gets sigma x u_factor (low
  weight, default 3); comps=(0, 1) drops U entirely (results must not depend on U).
- Data covariance (review MF3): Ct = sigma_i sigma_j r_ij per component, sigma = S1 sig_dv(L) x station factor (x fitted scale),
  r from a correlation model: CorrModel r = rho + (1 - rho) exp(-d/ell) fitted by fit_corr_model on the quiet 1-yr / 6-month /
  2-month vectors; None = diagonal; MatrixCorr (empirical_corr, sensitivity). Weighting uses Ct with U x u_factor; Cn uses the
  true Ct.

Unknowns (one Param object per epoch; slip-rate CHANGE in mm/yr; G is m/m, so mm/yr slip -> mm/yr velocity)
- Interface (plan 1.2): nodal slip rates on the S0 coarse mesh, linear inside each coarse triangle (S0 hat functions evaluated
  at the fine sub-triangles, S0.node_map). Epoch I: 366 shared nodes, b + c one continuous surface. Epoch II: 389 nodes (the
  trace nodes duplicated, S0 tri2 / nodes2_src), b and c independent. Two rake components r+ / r- = convergence direction
  (S0 'c1' = forward / thrust sense, hanging wall toward az 235) rotated by +-30 deg in the plane: slip = a+ r+ + a- r-, so the
  convergence-parallel (c1) slip is cos30 (a+ + a-), the perpendicular (c2) slip sin30 (a+ - a-). Both amplitudes may take
  either sign (default bounds +-inf); with sign=+1 / -1 bounds the slip vector is confined to the +-30 deg cone.
  Positive c1 = forward (thrust-sense) slip-rate increase = coupling decrease; backslip / locking increase is negative.
- Epoch II only: slab-fault panels a (39) and upper-plate panels u (39), component 'll' (LL = north side moves -x, S0 sign
  test) by default ('nup' can be added).
- Swarm patches s1, s2: always free ('ll'). In Epoch II s1 lies in the plane of the a/u panels (S0 note, code review should-fix
  i), so it is dropped there unless s1_epoch2=True.

Regularisation
- Spatial graph Laplacian per surface (S0 edges1/len1 for Epoch I, edges2/len2 for Epoch II: no edge crosses the trace),
  1/L^2 weights x LREF^2 (10 km), applied to each rake component; rows of offshore nodes x off_mult (plan 1.1: offshore part is
  a heavily smoothed nuisance). a and u: Laplacian on their own panel grids (no smoothing between a, u and the interface).
  Weight lam (interface) and lam * fault_mult (a, u). s1/s2: no smoothing. Optional norm damping lam x damp x (area / median node
  area) on the interface and a/u (the Laplacian leaves uniform slip per surface free); s1/s2 exempt (review MF1); floor eps.
- Optional first difference in time between consecutive windows of the SAME epoch (none across 2022-12-20), weight lam_t,
  on the interface and a/u blocks (not on s1/s2). OFF by default; its noise covariance is checked only in the lam_t -> 0 limit.

Solver
- Unbounded (default): linear operator H = (A'A + R'R)^-1 A'W (A = W G), m = H d; this is identical to scipy lsq_linear with
  infinite bounds. Finite bounds -> scipy.optimize.lsq_linear on the stacked system.
- Returns the model, the linearised (unbounded) posterior covariance Cm = (A'A + R'R)^-1 and the model resolution R = H G.
- Joint time-smoothed solve: sparse normal equations per epoch (splu); covariance / resolution for requested functionals.
Import: sys.path.insert(0, '/home/seismic/LFE/scripts'); import sci_ffslip_hist as H.
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                                       # noqa: E402
from scipy import linalg as sla                                          # noqa: E402
from scipy import sparse as sp                                           # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0                                      # noqa: E402  (frame, laplacian, node_map)

OUT0 = S0.OUT0
RAKE_HALF = 30.0                      # deg, rake components = convergence +- this
LREF = 10.0                           # km, Laplacian scale (1/L^2 weights x LREF^2)
NEAR_BOX = (-20.0, 60.0, -40.0, 40.0)   # x0, x1, y0, y1 (km): 'near-fault' interface used for whole-north/south averages
COMP = ('E', 'N', 'U')


# ---------------- loading ----------------
def load_s0(out=OUT0):
    # allow_pickle: our own S0 files (fa_tab / fu_tab are record arrays, sta columns object arrays), written by S0
    geo = dict(np.load(f'{out}/s0_geometry.npz', allow_pickle=True))
    gr = dict(np.load(f'{out}/s0_greens.npz', allow_pickle=True))
    for k in ('sta', 'sta_set'):
        gr[k] = gr[k].astype(str)
    return geo, gr


def tri_geom(tris_m):
    """triangles (m, 3, 3) east/north/up in METRES (S0 local frame, not rotated) -> centroid x, y (km, az-72.3 fault frame),
    depth (km), area (km^2)"""
    c = tris_m.mean(1) / 1e3; x, y = S0.en2xy(c[:, 0], c[:, 1])
    A = 0.5 * np.linalg.norm(np.cross(tris_m[:, 1] - tris_m[:, 0], tris_m[:, 2] - tris_m[:, 0]), axis=1) / 1e6
    return x, y, -c[:, 2], A


def panel_grid_edges(tab):
    """edges between vertical panels: same row / adjacent column, same column / adjacent row; centre distances (km)"""
    x0 = np.round(np.asarray(tab['x0'], float), 3); x1 = np.round(np.asarray(tab['x1'], float), 3); row = np.asarray(tab['row'], int)
    xc = 0.5 * (x0 + x1); zc = 0.5 * (np.asarray(tab['ztop'], float) + np.asarray(tab['zbot'], float))
    key = {(a, r): i for i, (a, r) in enumerate(zip(x0, row))}; e = []
    for i in range(len(x0)):
        for j in (key.get((x1[i], row[i])), key.get((x0[i], row[i] + 1))):
            if j is not None:
                e.append((i, j))
    e = np.array(e, int); return e, np.hypot(xc[e[:, 0]] - xc[e[:, 1]], zc[e[:, 0]] - zc[e[:, 1]])


# ---------------- parameterisation ----------------
class Param:
    """Unknowns of one epoch (1 or 2). Attributes: G (nsta, 3, npar) for every S0 station; sl {block: slice}; Lint, Lflt (sparse
    regularisation rows per block); fine-triangle and panel geometry for summaries."""

    def __init__(self, geo, gr, epoch, fault_comps=('ll',), s1_epoch2=False, off_mult=3.0, rake_half=RAKE_HALF):
        self.epoch = epoch; self.geo = geo
        M = S0.node_map(geo, epoch).tocsr(); nfine, nn = M.shape; self.M = M; self.nn = nn
        Gi = gr['G_int']                                                  # (nsta, 3, nfine, 2) float32
        nsta = Gi.shape[0]
        Gn = np.asarray((M.T @ np.moveaxis(Gi, 2, 0).reshape(nfine, -1)).T).reshape(nsta, 3, 2, nn).astype(float)
        ca, sa = np.cos(np.radians(rake_half)), np.sin(np.radians(rake_half)); self.ca, self.sa = ca, sa
        cols, blocks = [ca * Gn[:, :, 0] + sa * Gn[:, :, 1], ca * Gn[:, :, 0] - sa * Gn[:, :, 1]], [('int_p', nn), ('int_m', nn)]
        fc = list(gr['fault_comps'].astype(str)); kk = [fc.index(c) for c in fault_comps]; self.fault_comps = tuple(fault_comps)
        if epoch == 2:
            for nm in ('a', 'u'):
                for c, k in zip(fault_comps, kk):
                    cols.append(gr[f'G_{nm}'][:, :, :, k]); blocks.append((f'{nm}_{c}', gr[f'G_{nm}'].shape[2]))
        self.swarm = ['s2'] if (epoch == 2 and not s1_epoch2) else ['s1', 's2']
        for nm in self.swarm:
            cols.append(gr[f'G_{nm}'][:, :, :, kk[0]]); blocks.append((f'{nm}_{fault_comps[0]}', 1))
        self.G = np.concatenate(cols, axis=2); self.npar = self.G.shape[2]
        self.sl, i0 = {}, 0
        for nm, n in blocks:
            self.sl[nm] = slice(i0, i0 + n); i0 += n
        self.blocks = [b for b, _ in blocks]
        # --- interface geometry (fine triangles) and node flags
        fx, fy, fz, fA = tri_geom(geo['ftris']); self.fx, self.fy, self.fz, self.fA = fx, fy, fz, fA
        src = np.arange(len(geo['nodes'])) if epoch == 1 else geo['nodes2_src']
        self.node_xyz = geo['nodes'][src]; self.node_off = geo['node_offshore'][src].astype(bool)
        self.node_surf = (geo['nsurf1'] if epoch == 1 else geo['nsurf2']).astype(str)
        M1 = S0.node_map(geo, 1)
        self.f_off = np.asarray(M1 @ geo['node_offshore'].astype(float)).ravel() > 0.5
        self.f_surf = geo['surf'].astype(str)[geo['parent']]
        self.f_cat = np.where(self.f_off, 'off', self.f_surf)
        x0, x1, y0, y1 = NEAR_BOX
        self.f_near = (fx >= x0) & (fx <= x1) & (fy >= y0) & (fy <= y1) & ~self.f_off
        # --- panels
        self.pan = {}
        for nm in ('a', 'u'):
            tab = geo[f'f{nm}_tab']; tris = geo[f'f{nm}_tris']; _, _, _, A2 = tri_geom(tris)
            self.pan[nm] = dict(x0=np.asarray(tab['x0'], float), x1=np.asarray(tab['x1'], float), row=np.asarray(tab['row'], int),
                                ztop=np.asarray(tab['ztop'], float), zbot=np.asarray(tab['zbot'], float), area=A2.reshape(-1, 2).sum(1))
        for nm in ('s1', 's2'):
            self.pan[nm] = dict(area=np.array([tri_geom(geo[f'{nm}_tris'])[3].sum()]))
        # --- regularisation rows
        e, L = (geo['edges1'], geo['len1']) if epoch == 1 else (geo['edges2'], geo['len2'])
        Li = S0.laplacian(e, L, nn) * LREF ** 2
        Li = sp.diags(np.where(self.node_off, off_mult, 1.0)) @ Li
        self.Lint = sp.block_diag([Li, Li]).tocsr()
        Lf = []
        if epoch == 2:
            for nm in ('a', 'u'):
                ee, ll = panel_grid_edges(self.pan[nm]); Lp = S0.laplacian(ee, ll, len(self.pan[nm]['x0'])) * LREF ** 2
                Lf += [Lp] * len(fault_comps)
        self.Lflt = sp.block_diag(Lf).tocsr() if Lf else None
        # --- norm-damping weights (review MF1): potency-like, area / median node area; s1/s2 exempt (single small patches whose
        # column norms are ~0.4x an interface node's: a common eps removed them)
        self.node_area = np.asarray(M.T @ fA).ravel(); aref = float(np.median(self.node_area)); self.aref = aref
        dw = np.zeros(self.npar); dw[self.sl['int_p']] = self.node_area / aref; dw[self.sl['int_m']] = self.node_area / aref
        for nm in self.sl:
            if nm[0] in 'au':
                dw[self.sl[nm]] = self.pan[nm[0]]['area'] / aref
        self.dwt = dw
        self.f_dtr = np.hypot(fx - np.clip(fx, S0.FX0, S0.FX1), fy)       # km from the Ferndale trace segment (x -20..45, y 0)

    # ---- regularisation matrix (rows x npar) for given weights
    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        """rows: lam x interface Laplacian, lam x fault_mult x a/u Laplacian, diag(eps + lam x damp x area weight) (s1/s2: eps only)"""
        nint = 2 * self.nn; rows = [sp.hstack([lam * self.Lint, sp.csr_matrix((self.Lint.shape[0], self.npar - nint))])]
        if self.Lflt is not None:
            nf = self.Lflt.shape[1]
            rows.append(sp.hstack([sp.csr_matrix((self.Lflt.shape[0], nint)), lam * fault_mult * self.Lflt,
                                   sp.csr_matrix((self.Lflt.shape[0], self.npar - nint - nf))]))
        rows.append(sp.diags(eps + lam * damp * self.dwt).tocsr())
        return sp.vstack(rows).tocsr()

    # ---- model -> physical quantities (m: (npar,) or (npar, n))
    def c1_nodes(self, m):
        return self.ca * (m[self.sl['int_p']] + m[self.sl['int_m']])

    def c1_fine(self, m):
        return self.M @ self.c1_nodes(m)

    def c2_fine(self, m):
        return self.M @ (self.sa * (m[self.sl['int_p']] - m[self.sl['int_m']]))

    def block(self, m, nm):
        k = f'{nm}_{self.fault_comps[0]}'
        return m[self.sl[k]] if k in self.sl else None

    # ---- linear functionals F (nf x npar): F @ m
    def F_fine(self, w):
        """weights w on fine triangles (applied to the c1 slip) -> functional on the model"""
        f = np.asarray(self.M.T @ w).ravel() * self.ca; F = np.zeros(self.npar); F[self.sl['int_p']] = f; F[self.sl['int_m']] = f
        return F

    def F_avg(self, mask):
        """area-weighted average c1 slip rate over fine triangles in mask (mm/yr)"""
        w = self.fA * mask; return self.F_fine(w / max(w.sum(), 1e-12))

    def F_pot(self, mask):
        """c1 potency rate over fine triangles in mask (km^2 mm/yr)"""
        return self.F_fine(self.fA * mask)

    def F_panels(self, nm, sel=None, kind='pot'):
        k = f'{nm}_{self.fault_comps[0]}'; F = np.zeros(self.npar)
        if k not in self.sl:
            return F
        A = self.pan[nm]['area'].copy()
        if sel is not None:
            A = A * sel
        F[self.sl[k]] = A if kind == 'pot' else A / max(A.sum(), 1e-12)
        return F

    def square(self, xc, yc, half=10.0, near_only=False):
        m = (np.abs(self.fx - xc) <= half) & (np.abs(self.fy - yc) <= half)
        return m & ~self.f_off if near_only else m

    def F_categories(self, rad=30.0):
        """potency functionals per surface category: interface within rad km of the trace segment: b (north, onshore), c (south,
        onshore), off (offshore); 'far' = interface beyond rad km; a, u, s1, s2"""
        inb = self.f_dtr <= rad
        out = {c: self.F_pot((self.f_cat == c) & inb) for c in ('b', 'c', 'off')}; out['far'] = self.F_pot(~inb)
        for nm in ('a', 'u', 's1', 's2'):
            out[nm] = self.F_panels(nm)
        return out


class BlockParam:
    """Coarse alternative to the nodal model (review MF4): uniform slip-rate change (two rake components) on interface blocks
    N = north within rad km of the trace, S = south within rad km, far = the rest; plus the fault blocks of the nodal Param
    (Epoch II: whole a and whole u, LL; s1/s2 as in Param). No smoothing, tiny damping. Same interface as Param for Operator."""

    def __init__(self, P, gr, rad=30.0, onshore=False):
        """onshore=True: N and S blocks only onshore (offshore parts within rad km go to 'far'); ~37 % of each 30-km block is
        offshore, which makes the 30-km block value a sensitivity-weighted average dominated by the onshore part (review 2)"""
        self.base = P; self.epoch = P.epoch; self.ca, self.sa = P.ca, P.sa; self.fault_comps = P.fault_comps
        on = ~P.f_off if onshore else np.ones(len(P.fx), bool)
        nb = (P.f_surf == 'b') & (P.f_dtr <= rad) & on; sb = (P.f_surf == 'c') & (P.f_dtr <= rad) & on
        self.masks = {'N': nb, 'S': sb, 'far': ~(nb | sb)}
        Gi = gr['G_int']; cols, self.sl = [], {}
        for nm, mk in self.masks.items():
            g = np.einsum('nkfc,f->nkc', Gi, mk.astype(np.float32)).astype(float)
            for sg, tag in ((1, 'p'), (-1, 'm')):
                self.sl[f'{nm}_{tag}'] = slice(len(cols), len(cols) + 1); cols.append(P.ca * g[:, :, 0] + sg * P.sa * g[:, :, 1])
        for nm, slc in P.sl.items():
            if nm[0] in 'aus':
                self.sl[nm] = slice(len(cols), len(cols) + 1); cols.append(P.G[:, :, slc].sum(2))     # uniform slip on the block
        self.G = np.stack(cols, 2); self.npar = self.G.shape[2]
        self.area = {nm: float(np.sum(P.fA * mk)) for nm, mk in self.masks.items()}

    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        return sp.diags(np.full(self.npar, eps)).tocsr()

    def F_avg_block(self, nm):
        F = np.zeros(self.npar)
        if nm in self.masks:
            F[self.sl[f'{nm}_p']] = self.ca; F[self.sl[f'{nm}_m']] = self.ca
        else:
            F[self.sl[f'{nm}_{self.fault_comps[0]}']] = 1.0
        return F

    def F_pot_block(self, nm):
        return self.F_avg_block(nm) * self.area[nm]


# ---------------- data covariance ----------------
class MatrixCorr:
    """correlation from full matrices indexed by global station index: {comp: (nsta_all x nsta_all)}"""

    def __init__(self, mats):
        self.mats = mats

    def R(self, c, idx):
        return self.mats[c][np.ix_(idx, idx)]


class CorrModel:
    """parametric between-station correlation per component (review MF3): r_ij = rho + (1 - rho) exp(-d_ij / ell), d in km
    (common-mode part rho, distance-decaying part with length ell). params {comp: (rho, ell)}."""

    def __init__(self, sta_e, sta_n, params):
        self.e = np.asarray(sta_e, float); self.n = np.asarray(sta_n, float); self.params = dict(params)

    def R(self, c, idx):
        rho, ell = self.params[c]; e, n = self.e[idx], self.n[idx]
        d = np.hypot(e[:, None] - e[None, :], n[:, None] - n[None, :]); R = rho + (1 - rho) * np.exp(-d / ell)
        np.fill_diagonal(R, 1.0); return R


def corr_loglik(Z, dist, rho, ell):
    """Gaussian log-likelihood of standardised vectors Z (ndates, nsta; NaN = missing) under r = rho + (1-rho) exp(-d/ell) with a
    free variance scale a^2 (ML): returns (loglik, a, n)"""
    R = rho + (1 - rho) * np.exp(-dist / ell); np.fill_diagonal(R, 1.0)
    q, ld, nn = 0.0, 0.0, 0
    for z in Z:
        ok = np.isfinite(z)
        if ok.sum() < 2:
            continue
        L = np.linalg.cholesky(R[np.ix_(ok, ok)]); y = sla.solve_triangular(L, z[ok], lower=True)
        q += y @ y; ld += 2 * np.log(np.diag(L)).sum(); nn += ok.sum()
    a2 = q / max(nn, 1); return -0.5 * (nn * np.log(a2) + ld + nn), np.sqrt(a2), nn


RHO_GRID = np.round(np.arange(0.0, 0.91, 0.05), 2)
ELL_GRID = (5.0, 7.0, 10.0, 15.0, 20.0, 40.0, 80.0, 160.0, 320.0, 1000.0)


def fit_corr_model(sets, dist):
    """sets: {kind: Z (ndates, nsta, 3)} standardised by the S1 noise table x station factor; dist (nsta, nsta) km.
    Per component: best (rho, ell, a) per kind, and joint (rho, ell shared, a per kind). Returns DataFrame rows."""
    import pandas as pd
    rows = []
    for c, cn in enumerate(COMP):
        tab = {}
        for kind, Z in sets.items():
            for rho in RHO_GRID:
                for ell in ELL_GRID:
                    tab[(kind, rho, ell)] = corr_loglik(Z[:, :, c], dist, rho, ell)
        for kind in sets:
            k = max((key for key in tab if key[0] == kind), key=lambda key: tab[key][0])
            rows.append(dict(comp=cn, fit=kind, rho=k[1], ell_km=k[2], a=tab[k][1], loglik=tab[k][0], n=tab[k][2],
                             ndates=len(sets[kind])))
        best = max(((rho, ell) for rho in RHO_GRID for ell in ELL_GRID), key=lambda p: sum(tab[(kd, *p)][0] for kd in sets))
        for kind in sets:
            t = tab[(kind, *best)]
            rows.append(dict(comp=cn, fit=f'joint:{kind}', rho=best[0], ell_km=best[1], a=t[1], loglik=t[0], n=t[2], ndates=len(sets[kind])))
    return pd.DataFrame(rows)


def empirical_corr(npz, sta_names, sample='all', shrink=0.5, comps=COMP):
    """between-station correlation per component from the quiet-window rate changes (s1_quiet_dv.npz), shrunk toward the
    identity (only ~8 dates). Sensitivity only (in-sample with the same vectors used as test noise). -> MatrixCorr"""
    z = np.load(npz); st = list(z[f'{sample}_sta'].astype(str)); out = {}
    idx = np.array([st.index(s) if s in st else -1 for s in sta_names])
    for c in comps:
        X = z[f'{sample}_{c}']; ok = np.isfinite(X); Xz = np.where(ok, X, 0.0)
        rms = np.sqrt((Xz ** 2).sum(0) / np.maximum(ok.sum(0), 1)); Z = Xz / np.where(rms > 0, rms, 1.0)
        n = ok.T.astype(float) @ ok.astype(float); Rq = (Z.T @ Z) / np.maximum(n, 1.0); Rq[n < 3] = 0.0
        d = np.sqrt(np.clip(np.diag(Rq), 1e-12, None)); Rq = Rq / d[:, None] / d[None, :]
        Rfull = np.eye(len(sta_names)); have = idx >= 0
        Rfull[np.ix_(have, have)] = Rq[np.ix_(idx[have], idx[have])]
        Rfull = (1 - shrink) * Rfull + shrink * np.eye(len(sta_names))
        w, V = np.linalg.eigh(Rfull); Rfull = (V * np.clip(w, 1e-3, None)) @ V.T; d = np.sqrt(np.diag(Rfull))
        out[c] = Rfull / d[:, None] / d[None, :]
    return MatrixCorr(out)


def data_cov(sig, comps, corr, sta_idx, u_factor=1.0, cov_full=None):
    """sig (n, 3) TRUE 1-sigma (NaN = missing) -> sel (n, ncomp), Ct (true data covariance, data order = row-major station then
    component), W (whitening for the WEIGHTING covariance = Ct with U rows/columns x u_factor: U at low weight).
    cov_full: optional full (3n x 3n) covariance in station-major / E,N,U order (e.g. with a propagated reference term); it
    replaces sig x corr (sig still marks missing data)"""
    s = np.asarray(sig, float)[:, list(comps)]; sel = np.isfinite(s); nc = len(comps)
    order = np.flatnonzero(sel.ravel()); pos = -np.ones(sel.size, int); pos[order] = np.arange(len(order)); nd = len(order)
    Ct = np.zeros((nd, nd)); f = np.ones(nd)
    if cov_full is not None:
        n = sel.shape[0]; full_idx = (np.arange(n)[:, None] * 3 + np.asarray(comps)[None, :])[sel]
        Ct = np.asarray(cov_full)[np.ix_(full_idx, full_idx)].copy()
        cc = np.tile(np.asarray(comps), (n, 1))[sel]; f[cc == 2] = u_factor
        Cw = Ct * f[:, None] * f[None, :]
        return sel, Ct, sla.solve_triangular(np.linalg.cholesky(Cw), np.eye(nd), lower=True)
    for j, c in enumerate(comps):
        ii = np.flatnonzero(sel[:, j]); p = pos[ii * nc + j]
        R = np.eye(len(ii)) if corr is None else corr.R(COMP[c], np.asarray(sta_idx)[ii])
        Ct[np.ix_(p, p)] = s[ii, j][:, None] * s[ii, j][None, :] * R
        if COMP[c] == 'U':
            f[p] = u_factor
    Cw = Ct * f[:, None] * f[None, :]
    W = np.diag(1.0 / np.sqrt(np.diag(Cw))) if corr is None else sla.solve_triangular(np.linalg.cholesky(Cw), np.eye(nd), lower=True)
    return sel, Ct, W


# ---------------- single-window operator ----------------
class Operator:
    """Inversion of one window: data d (n_sta_window, 3), TRUE sigma sig (same shape, NaN = missing), optional correlation model
    corr (CorrModel / MatrixCorr), U weighting inflation u_factor (weighting only; Ct stays true).
    sta_idx: global station indices (rows of P.G); comps: (0, 1, 2) or (0, 1) for no U.
    Attributes: Cm = (A'A + R'R)^-1 (linearised posterior covariance; includes the regularisation 'prior'); Cn = H Ct H' (noise-
    propagated covariance of the estimate under the TRUE data covariance: use for z-scores / detection); H (npar x nd);
    R = H G. solve(d) -> m (npar,) or (npar, nreal)."""

    def __init__(self, P, sta_idx, sig, lam, comps=(0, 1, 2), corr=None, fault_mult=1.0, eps=1e-4, damp=0.0, u_factor=1.0,
                 bounds=None, want_R=True):
        self.P = P; self.sta_idx = np.asarray(sta_idx); self.comps = tuple(comps); self.bounds = bounds
        self.sel, self.Ct, self.W = data_cov(sig, comps, corr, self.sta_idx, u_factor)
        self.Gd = P.G[self.sta_idx][:, list(comps), :][self.sel]                    # (nd, npar)
        self.A = self.W @ self.Gd; self.Rg = P.reg(lam, fault_mult, eps, damp)
        N = self.A.T @ self.A + (self.Rg.T @ self.Rg).toarray()
        cho = sla.cho_factor(N, lower=True); self.Cm = sla.cho_solve(cho, np.eye(P.npar))
        self.H = self.Cm @ self.A.T @ self.W
        self.Cn = self.H @ self.Ct @ self.H.T
        self.R = self.H @ self.Gd if want_R else None
        self.nd = self.Gd.shape[0]

    def data(self, d):
        """d (n_sta_window, 3) or (nreal, n_sta_window, 3) -> (nd,) or (nd, nreal) in the operator's data order"""
        d = np.asarray(d, float)[..., list(self.comps)]
        return d[self.sel] if d.ndim == 2 else d[:, self.sel].T

    def solve(self, d):
        y = self.data(d)
        if self.bounds is None:
            return self.H @ y
        from scipy.optimize import lsq_linear
        Ab = sp.vstack([sp.csr_matrix(self.A), self.Rg]).tocsr(); lo, hi = self.bounds
        Y = y if y.ndim == 2 else y[:, None]; out = np.zeros((self.P.npar, Y.shape[1]))
        for j in range(Y.shape[1]):
            b = np.r_[self.W @ Y[:, j], np.zeros(self.Rg.shape[0])]
            out[:, j] = lsq_linear(Ab, b, bounds=(lo, hi), lsmr_tol='auto').x
        return out if y.ndim == 2 else out[:, 0]

    def predict(self, m):
        return self.Gd @ m

    def chi2(self, d, m):
        r = self.W @ (self.data(d) - self.predict(m)); return float(np.sum(r ** 2)) if r.ndim == 1 else np.sum(r ** 2, 0)

    def fsig(self, F, kind='post'):
        """1-sigma and correlation of functionals F (nf x npar): kind 'post' (Cm) or 'noise' (Cn, true data covariance)"""
        F = np.atleast_2d(F); C = F @ (self.Cm if kind == 'post' else self.Cn) @ F.T
        s = np.sqrt(np.clip(np.diag(C), 0, None)); sd = np.where(s > 0, s, np.nan)
        return s, C / sd[:, None] / sd[None, :]


def bounds_for(P, sign=0, vmax=np.inf):
    """sign 0: either sign (default, +-vmax); +1 / -1: both rake amplitudes >= 0 / <= 0 on the interface (+-30 deg cone);
    faults and swarm patches always +-vmax"""
    if sign == 0 and not np.isfinite(vmax):
        return None
    lo = np.full(P.npar, -vmax); hi = np.full(P.npar, vmax); ii = np.r_[np.arange(P.npar)[P.sl['int_p']], np.arange(P.npar)[P.sl['int_m']]]
    if sign > 0:
        lo[ii] = 0.0
    elif sign < 0:
        hi[ii] = 0.0
    return lo, hi


# ---------------- multi-window history ----------------
def invert_history(Ps, wins, data, lam, lam_t=0.0, comps=(0, 1, 2), corr=None, fault_mult=1.0, eps=1e-4, damp=0.0, u_factor=1.0,
                   bounds=None, functionals=None, cache=None):
    """Ps: {1: Param, 2: Param}; wins: list of dict(epoch, sta_idx, sig (n,3) TRUE sigma); data: list of (n,3) or (nreal, n, 3).
    lam_t = 0: independent windows (operators cached) -> list of dict(m, op).
    lam_t > 0: joint solve per epoch with first differences in time on the interface and a/u blocks (not s1/s2, not across
    epochs) -> list of dict(m); with functionals {epoch: F (nf x npar)} also per window 'fsig' / 'fcorr' (posterior) and
    'fsig_noise' (noise-propagated, true data covariance). NOTE: the joint (lam_t > 0) path and its fsig_noise are checked only
    in the lam_t -> 0 limit against single-window operators (checks_2026_12_03_s2.py jointcn_limit); OFF by default.
    corr: one correlation model, or {noise kind: model} with wins[k]['kind'] selecting it."""
    out = [None] * len(wins)
    if lam_t <= 0:
        cache = {} if cache is None else cache
        for k, (w, d) in enumerate(zip(wins, data)):
            P = Ps[w['epoch']]; bd = bounds(P) if callable(bounds) else bounds
            ck = corr[w.get('kind', '1yr')] if isinstance(corr, dict) else corr
            key = (w['epoch'], tuple(w['sta_idx']), np.round(np.asarray(w['sig'], float), 6).tobytes(), lam, comps, id(ck),
                   fault_mult, eps, damp, u_factor, None if bd is None else (bd[0].tobytes(), bd[1].tobytes()))
            if key not in cache:
                cache[key] = Operator(P, w['sta_idx'], w['sig'], lam, comps, ck, fault_mult, eps, damp, u_factor, bounds=bd)
            op = cache[key]; out[k] = dict(m=op.solve(d), op=op)
        return out
    from scipy.sparse.linalg import splu
    for ep in sorted({w['epoch'] for w in wins}):
        ks = [k for k, w in enumerate(wins) if w['epoch'] == ep]; P = Ps[ep]; npar = P.npar; nk = len(ks)
        Rg = P.reg(lam, fault_mult, eps, damp); RtR = (Rg.T @ Rg).tocsr()
        blocks, rhs, parts = [], [], []
        for k in ks:
            w = wins[k]; ck = corr[w.get('kind', '1yr')] if isinstance(corr, dict) else corr
            sel, Ct, W = data_cov(w['sig'], comps, ck, np.asarray(w['sta_idx']), u_factor)
            Gd = P.G[np.asarray(w['sta_idx'])][:, list(comps), :][sel]; A = W @ Gd
            d = np.asarray(data[k], float)[..., list(comps)]; y = d[sel] if d.ndim == 2 else d[:, sel].T
            blocks.append(sp.csr_matrix(A.T @ A) + RtR); rhs.append(A.T @ (W @ y)); parts.append((A, W, Ct)); out[k] = {}
        N = sp.block_diag(blocks).tocsr()
        tmask = np.zeros(npar); tmask[:2 * P.nn] = 1.0
        for nm in P.sl:
            if nm[0] in 'au':
                tmask[P.sl[nm]] = 1.0
        if nk > 1:
            D = sp.diags([-np.ones(nk - 1), np.ones(nk - 1)], [0, 1], shape=(nk - 1, nk))
            N = N + lam_t ** 2 * sp.kron(D.T @ D, sp.diags(tmask)).tocsr()
        lu = splu(N.tocsc()); X = lu.solve(np.concatenate(rhs, 0))
        for j, k in enumerate(ks):
            out[k]['m'] = X[j * npar:(j + 1) * npar]
        if functionals is not None and ep in functionals:
            F = np.atleast_2d(functionals[ep]); nf = len(F)
            for j, k in enumerate(ks):
                E = np.zeros((nk * npar, nf)); E[j * npar:(j + 1) * npar] = F.T
                Z = lu.solve(E); C = F @ Z[j * npar:(j + 1) * npar]; s = np.sqrt(np.diag(C))
                Cn = np.zeros((nf, nf))
                for jj, (A, W, Ct) in enumerate(parts):                      # F m_j = sum_k Z_k' A_k' W_k y_k
                    B = Z[jj * npar:(jj + 1) * npar].T @ A.T @ W; Cn += B @ Ct @ B.T
                out[k]['fsig'] = s; out[k]['fcorr'] = C / s[:, None] / s[None, :]; out[k]['fsig_noise'] = np.sqrt(np.diag(Cn))
    return out


# ---------------- noise from the quiet windows ----------------
KIND_L = {'1yr': 1.0, 'half': 0.5, 'two': 1.0 / 6.0}


def noise_kind(L, have=('1yr', 'half', 'two')):
    """which quiet-window vectors represent a window of length L (yr)"""
    if L < 0.3 and 'two' in have:
        return 'two'
    if L < 0.75 and 'half' in have:
        return 'half'
    return '1yr'


class QuietNoise:
    """Real, spatially correlated noise vectors: adjacent-quiet-window velocity changes per date, all stations of one date kept
    together. Kinds: '1yr' (s1_quiet_dv.npz, sample 'all'), 'half' and 'two' (s1_quiet_dv_short.npz, 6-month / 2-month windows).
    draw() resamples dates of the window's kind with replacement (random sign: a change between adjacent windows is
    antisymmetric in their order), scales to the window length (sig_dv(L) / sig_dv(L_kind)), and fills gaps with Gaussian noise
    of the station sigma. vectors() returns all dates of a kind (exhaustive null)."""

    def __init__(self, npz, sta_names, sample='all', flip=True, npz_short=None):
        self.flip = flip; self.dv, self.dates = {}, {}
        srcs = [('1yr', npz, sample)] + ([('half', npz_short, 'half'), ('two', npz_short, 'two')] if npz_short else [])
        for kind, fn, pre in srcs:
            z = np.load(fn); st = list(z[f'{pre}_sta'].astype(str)); idx = np.array([st.index(s) if s in st else -1 for s in sta_names])
            self.dates[kind] = z[f'{pre}_dates'].astype(str); A = np.full((len(self.dates[kind]), len(sta_names), 3), np.nan)
            for c, cn in enumerate(COMP):
                X = z[f'{pre}_{cn}']; have = idx >= 0; A[:, have, c] = X[:, idx[have]]
            self.dv[kind] = A
        self.kinds = tuple(self.dv)

    def vectors(self, kind, ii):
        return self.dv[kind][:, ii, :]

    def draw(self, rng, nreal, wins, scale, fill_sig, kinds=None):
        """wins: list of global station index arrays; scale: (nwin, 3) factor sig_dv(L_k)/sig_dv(L_kind); fill_sig: list of
        (n_k, 3); kinds: list of kind names (default '1yr') -> list over windows of arrays (nreal, n_k, 3) mm/yr"""
        out = []
        for k, ii in enumerate(wins):
            A = self.dv[kinds[k] if kinds else '1yr']
            di = rng.integers(len(A), size=nreal); sg = rng.choice([-1.0, 1.0], size=nreal) if self.flip else np.ones(nreal)
            X = A[di][:, ii, :] * sg[:, None, None] * np.asarray(scale[k])[None, None, :]
            gap = ~np.isfinite(X); X[gap] = (rng.standard_normal(X.shape) * np.asarray(fill_sig[k])[None])[gap]
            out.append(X)
        return out


# ---------------- global nuisance columns: bordered system (S3 review requirement) ----------------
class Bordered:
    """Per-window models m_k (regularised, Param-like objects with G and reg()) plus GLOBAL nuisance parameters g shared by all
    windows (e.g. Euler vector, uniform far-field strain rate, network postseismic amplitude), solved with the Schur complement
    on top of the per-window normal equations:
        [N_k  A_k'B_k] [m_k]   [A_k'y_k + p_k]        N_k = A_k'A_k + R_k'R_k + diag(w2_k)  (prior / soft-bound rows)
        [B_k'A_k  sum B'B] [g] = [sum B_k'y_k]         S = sum_k B_k'(B_k - A_k N_k^-1 A_k'B_k) + diag(1/gprior^2)
    X: list over windows of (nsta_all, 3, ng) nuisance columns (mm/yr per unit g); prior: list of (w2 (npar,), target (npar,))
    or None (quadratic penalty sum w2 (m - target)^2); gprior: (ng,) prior sigma (inf = free) or None.
    The estimate is linear in the data: noise covariances use the TRUE data covariance Ct (weighting may inflate U).
    Time smoothing is not supported here (lam_t = 0)."""

    def __init__(self, Ps, wins, X, lam, comps=(0, 1, 2), corr=None, eps=1e-4, damp=0.0, u_factor=1.0, fault_mult=1.0,
                 prior=None, gprior=None, cross=None):
        """cross: optional {(j, l): (3 n_j x 3 n_l) covariance between the data of windows j != l (station-major, E/N/U; e.g. a
        shared reference velocity)} -> used in the noise covariances (the weighting stays per window)"""
        self.comps = tuple(comps); self.parts = []; ng = X[0].shape[2]; self.ng = ng; S = np.zeros((ng, ng)); self.cross = cross or {}
        for k, w in enumerate(wins):
            P = Ps[k] if isinstance(Ps, (list, tuple)) else Ps[w['epoch']]
            ck = corr[w.get('kind', '1yr')] if isinstance(corr, dict) else corr
            ii = np.asarray(w['sta_idx']); sel, Ct, W = data_cov(w['sig'], comps, ck, ii, u_factor, w.get('cov_full'))
            Gd = P.G[ii][:, list(comps), :][sel]; Xd = X[k][ii][:, list(comps), :][sel]
            A = W @ Gd; B = W @ Xd; Rg = P.reg(lam, fault_mult, eps, damp); N = A.T @ A + (Rg.T @ Rg).toarray()
            w2, t = (np.zeros(P.npar), np.zeros(P.npar)) if prior is None or prior[k] is None else prior[k]
            N[np.diag_indices_from(N)] += w2
            Ninv = sla.cho_solve(sla.cho_factor(N, lower=True), np.eye(P.npar))
            NAB = Ninv @ (A.T @ B); Q = B - A @ NAB; S += B.T @ Q
            n_ = sel.shape[0]; fidx = (np.arange(n_)[:, None] * 3 + np.asarray(comps)[None, :])[sel]
            self.parts.append(dict(P=P, sel=sel, Ct=Ct, W=W, Gd=Gd, Xd=Xd, A=A, B=B, Ninv=Ninv, NAB=NAB, Q=Q, p=w2 * t,
                                   Cy=W @ Ct @ W.T, sta_idx=ii, fidx=fidx))
        if gprior is not None:
            S[np.diag_indices_from(S)] += 1.0 / np.asarray(gprior, float) ** 2
        self.S = S; self.Sinv = np.linalg.inv(S)

    def _y(self, k, d):
        pt = self.parts[k]; d = np.asarray(d, float)[..., list(self.comps)]
        y = d[pt['sel']] if d.ndim == 2 else d[:, pt['sel']].T
        return pt['W'] @ y

    def solve(self, data):
        """data: list over windows of (n_k, 3) or (nreal, n_k, 3) -> dict(g (ng,[nreal]), m list)"""
        ys = [self._y(k, d) for k, d in enumerate(data)]; nr = ys[0].shape[1:] if ys[0].ndim == 2 else ()
        r = sum(pt['Q'].T @ y - (pt['B'].T @ pt['A'] @ (pt['Ninv'] @ (pt['p'][:, None] if nr else pt['p']))) for pt, y in zip(self.parts, ys))
        g = self.Sinv @ r
        m = [pt['Ninv'] @ (pt['A'].T @ y + (pt['p'][:, None] if nr else pt['p'])) - pt['NAB'] @ g for pt, y in zip(self.parts, ys)]
        return dict(g=g, m=m)

    def chi2(self, data, sol):
        """weighted misfit per window (weighting covariance)"""
        out = []
        for k, (pt, d) in enumerate(zip(self.parts, data)):
            r = self._y(k, d) - pt['A'] @ sol['m'][k] - pt['B'] @ sol['g']; out.append(np.sum(r ** 2, 0))
        return out

    def fsig(self, k, Fm, Fg, kind='noise'):
        """1-sigma of functionals f = Fm m_k + Fg g (rows), kind 'noise' (true data covariance, incl. cross-window terms) or
        'post' (linearised posterior)"""
        Fm = np.atleast_2d(Fm); Fg = np.atleast_2d(Fg); pt = self.parts[k]
        if kind == 'post':
            Cmg = -pt['NAB'] @ self.Sinv; Cm = pt['Ninv'] + pt['NAB'] @ self.Sinv @ pt['NAB'].T
            C = Fm @ Cm @ Fm.T + Fm @ Cmg @ Fg.T + (Fm @ Cmg @ Fg.T).T + Fg @ self.Sinv @ Fg.T
            return np.sqrt(np.clip(np.diag(C), 0, None))
        return self.fsig_multi([(k, Fm)], Fg)

    def fsig_multi(self, terms, Fg):
        """noise 1-sigma of f = sum_t Fm_t m_{k_t} + Fg g (e.g. a difference between windows), with cross-window covariance"""
        Fg = np.atleast_2d(Fg); u = Fg.copy().astype(float); hs = {}
        for k, Fm in terms:
            Fm = np.atleast_2d(Fm); pt = self.parts[k]; u = u - Fm @ pt['NAB']
            hs[k] = hs.get(k, 0.0) + Fm @ pt['Ninv'] @ pt['A'].T
        u = u @ self.Sinv
        cs = [u @ pj['Q'].T + hs.get(j, 0.0) for j, pj in enumerate(self.parts)]
        C = sum(c @ pj['Cy'] @ c.T for c, pj in zip(cs, self.parts))
        for (j, l), Cjl in self.cross.items():
            pj, pl = self.parts[j], self.parts[l]
            Cy = pj['W'] @ np.asarray(Cjl)[np.ix_(pj['fidx'], pl['fidx'])] @ pl['W'].T; C = C + cs[j] @ Cy @ cs[l].T
        return np.sqrt(np.clip(np.diag(C), 0, None))


# ---------------- state-space (Kalman / RTS) smoother over windows ----------------
def kalman_windows(Ps, wins, data, lam, q, comps=(0, 1, 2), corr=None, eps=1e-4, damp=0.0, u_factor=1.0, fault_mult=1.0,
                   prior=None, q_free=1e6, functionals=None):
    """Random-walk slip-rate state per window, one epoch at a time (reset at each epoch boundary): m_k = m_{k-1} + w,
    w ~ N(0, q^2) on the interface and a/u entries (q_free^2 on the others, e.g. s1/s2: effectively independent per window);
    q: scalar or per-window values indexed by the window index (variance of the step INTO that window).
    Each window contributes its data (whitened with its own covariance; wins[k] may carry 'cov_full') plus the spatial
    regularisation R'R (+ diagonal prior w2 / target) as a pseudo-measurement. Forward filter + Rauch-Tung-Striebel smoother
    (dense, covariance form). Equivalent to the joint time-smoothed solve of invert_history with lam_t = 1/q (checks_2026_12_03_s45).
    Returns per window dict(m, P (smoothed covariance), f / f_sig for functionals[epoch] if given)."""
    out = [None] * len(wins)
    for ep in sorted({w['epoch'] for w in wins}):
        ks = [k for k, w in enumerate(wins) if w['epoch'] == ep]; P = Ps[ep]; n = P.npar
        Rg = P.reg(lam, fault_mult, eps, damp); R0 = (Rg.T @ Rg).toarray()
        smooth = np.zeros(n, bool); smooth[:2 * P.nn] = True
        for nm in P.sl:
            if nm[0] in 'au':
                smooth[P.sl[nm]] = True
        qk = lambda k: (q[k] if isinstance(q, (dict, list, tuple, np.ndarray)) else q)                    # noqa: E731
        qdiag = lambda k: np.where(smooth, qk(k) ** 2, q_free ** 2)                                      # noqa: E731
        mf, Pf, mp, Pp = [], [], [], []
        for j, k in enumerate(ks):
            w = wins[k]; ck = corr[w.get('kind', '1yr')] if isinstance(corr, dict) else corr
            sel, Ct, W = data_cov(w['sig'], comps, ck, np.asarray(w['sta_idx']), u_factor, w.get('cov_full'))
            A = W @ P.G[np.asarray(w['sta_idx'])][:, list(comps), :][sel]; d = np.asarray(data[k], float)[:, list(comps)][sel]
            J = A.T @ A + R0; h = A.T @ (W @ d)
            if prior is not None and prior[k] is not None:
                J[np.diag_indices_from(J)] += prior[k][0]; h = h + prior[k][0] * prior[k][1]
            if j == 0:
                m_pred = np.zeros(n); P_pred = None; Pk = np.linalg.inv(J); mk = Pk @ h
            else:
                m_pred = mf[-1]; P_pred = Pf[-1] + np.diag(qdiag(k)); Pinv = np.linalg.inv(P_pred)
                Pk = np.linalg.inv(Pinv + J); mk = Pk @ (Pinv @ m_pred + h)
            mf.append(mk); Pf.append(Pk); mp.append(m_pred); Pp.append(P_pred)
        ms, Ps_ = [None] * len(ks), [None] * len(ks); ms[-1], Ps_[-1] = mf[-1], Pf[-1]
        for j in range(len(ks) - 2, -1, -1):
            C = Pf[j] @ np.linalg.inv(Pp[j + 1]); ms[j] = mf[j] + C @ (ms[j + 1] - mp[j + 1]); Ps_[j] = Pf[j] + C @ (Ps_[j + 1] - Pp[j + 1]) @ C.T
        for j, k in enumerate(ks):
            o = dict(m=ms[j], P=Ps_[j])
            if functionals is not None and ep in functionals:
                F = np.atleast_2d(functionals[ep]); o['f'] = F @ ms[j]; o['f_sig'] = np.sqrt(np.clip(np.einsum('ij,jk,ik->i', F, Ps_[j], F), 0, None))
            out[k] = o
    return out

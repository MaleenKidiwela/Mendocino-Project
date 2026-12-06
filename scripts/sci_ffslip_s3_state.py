#!/usr/bin/env python3
"""Ferndale slip history, stage S3: reference coupling state 2009-2021 (2026-12-03; plans/ferndale_slowslip_final_plan.md
sections 0, 1.3, 2, 3, 9; check plans/ferndale_slowslip_final_check.md C2 / must-fix 6). Revision 2 after the review of the first
real-data run (scripts/checks_2026_12_03_s3results.py) and the user decisions of 2026-12-03. NOT REVIEWED.

Network and data
- Stations within NET_RADIUS (100 km, main; 75 / 125 km sensitivities) of the Ferndale trace segment (x -20..45 km, y 0).
- Secular velocity (2008-06-20..2021-06-20; W0 = 2008-06-20..2013-06-20 sensitivity) = time-weighted mean of each station's own
  covered S1 1-yr window velocities v_raw (per tau, s1_window_velocities_bytau.csv.gz); variant: full-coverage stations only.
- Sigma per station and component = sqrt(sigma_formal^2 + sigma_add^2): sigma_formal = S1 sig_dv(L_eff) / sqrt(2) x station
  factor x a(1 yr) (no floor); sigma_add per component (E, N, U) = an additive station-noise term chosen (stage 'calib') so
  that chi2/dof of the H1 model on the near network is ~1 per component under the TRUE covariance; written to
  s3_sigma_add.json and used by the synthetic and real stages (review: the 0.2 mm/yr floor was unrealistic).
- Between-station correlation r = rho + (1 - rho) exp(-d / ell) (ell from the S2 1-yr fit), rho = 0.35 / 0.5 (main) / 0.7.
  U at low weight (x3) in the weighting only.
Model: v = backslip (-V phi G_dir; convergence fixed in advance V = 30 +- 3 mm/yr, N55E +- 5 deg) + swarm patches s1/s2 (prior
  on the seismic-moment rate, sigma 3 mm/yr; variant 'zero') + GLOBAL nuisance (hist.Bordered, Schur complement):
  Euler vector (3), uniform strain rate (3), quadratic horizontal velocity field (6: e^2, e n, n^2 for E and N; user decision:
  smooth regional field, no San Andreas-system faults), and the change of the S1 2014 postseismic amplitude with a Gaussian
  prior N(0, Q2014_REL x S1 amplitude at that tau) (variants: 'fixed' = no change, 'jackknife' = S1 jackknife sigma); the
  basis rank / condition of the whitened nuisance block is reported.
H1 test (review): DEPTH-PROFILE model = five coupling values shared by N and S in fine-triangle depth bins 0-10, 10-15, 15-20,
  20-25, > 25 km (first-difference smoothing LAM_PROF; the 0-10 km bin, mostly offshore, tied to 10-15 km with LAM_OFF and
  not interpreted; soft bounds [0, 1] on the bins) + an extra phi on the north side dphi_N-S (boundary at the Ferndale line).
  delta-chi2 = chi2(profile) - chi2(profile + dphi_N-S). Boundary-position scan of the same model (y0 -30..30 km). Nulls:
  synthetic (same model and noise; single-boundary and max-over-scan), and on the real data 200 random ALONG-STRIKE lines
  within 20 deg of the Ferndale line (p with and without excluding lines within 15 deg AND 10 km of the Ferndale line).
  The uniform-vs-two-region comparison is kept in the CSV, labelled 'not the H1 test' (it is dominated by the down-dip
  decrease of coupling). The distributed phi map (S2 regularisation) is a display. Offshore: sigma x1.38, not interpreted.
P1 triangles: observed vs predicted for the H1 model, contribution of coupling, swarm and each nuisance group in the CSV.
P3: kinematic loading from dphi_N-S, and the slab-fault shear-stress rate (sigma_xy < 0 = LL loading) vs distance below the
  interface for the distributed display model and for the profile + dphi_N-S model with transitions of 5 / 10 / 20 km.
Stages: calib (sigma_add from the real data; prints only sigma_add, chi2/dof and the basis rank) -> synth (synthetic recovery and
  nulls; needs s3_sigma_add.json, else defaults with a warning) -> real (refuses without the synthetic summary). --fake-data
  runs calib/real on window velocities replaced by a known forward model (code-path test).
Outputs: data/sci/ferndale_slip/s3_* (smoke: .../smoke/, fake: .../fake/), figures/ffslip_s3_*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s3_state.py --stage calib|synth|real|all [--smoke] [--fake-data] [--procs 6]
       [--nreal 200]
"""
import os
import sys
import json
import time
import zlib
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from scipy import sparse as sp                                           # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0                                      # noqa: E402
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)
import sci_ffslip_hist as H                                              # noqa: E402

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
CONV = dict(V=30.0, V_sig=3.0, az=S0.CONV_AZ, az_sig=5.0,
            source='plan 1.3 (Gorda-NA ~N55E, ~30 mm/yr) and S0 CONV_AZ; fixed in advance 2026-12-03 before any S3 fit')
SPANS = {'secular': ('2008-06-20', '2021-06-20'), 'W0': ('2008-06-20', '2013-06-20')}
U_FACTOR = 3.0
TAUS = (10.0, 30.0, 100.0, 300.0)
TAU_MAIN = 300.0
RHOS = (0.35, 0.5, 0.7)
RHO_MAIN = 0.5
NET_RADIUS = 100.0
RADII = (75.0, 100.0, 125.0)
LAM, DAMP, PHI_PRIOR = 0.1, 0.3, 0.5       # S2 choice (user) for the distributed display: lam on V*phi, damping toward phi 0.5
KAPPA = 100.0                              # soft-bound penalty (whitened units per unit phi)
ZBINS = (0.0, 10.0, 15.0, 20.0, 25.0, 1e9)
LAM_PROF, LAM_OFF = 3.0, 30.0              # first-difference weights between depth bins (whitened units per unit phi)
Q2014_REL = 0.5                            # prior sigma of the 2014 amplitude change / S1 amplitude at that tau
SADD_DEFAULT = {'E': 0.8, 'N': 0.8, 'U': 2.0}   # mm/yr, only if s3_sigma_add.json is missing (smoke / first synthetic run)
SCAN = np.arange(-30.0, 30.1, 5.0)
DPSI = (-5.0, 0.0, 5.0)
SLIP_2022 = (0.3, 0.5)                     # m, mean coseismic slip for Mw 6.4 (plan P3)
OBLIQ = 17.0                               # deg, convergence vs fault-normal (plan P3)
MU = 30e9
TRIANGLES = {'P161-P159-P160': 'crossing', 'P168-P161-P160': 'crossing', 'P167-P168-P160': 'crossing',
             'P168-P167-P326': 'crossing', 'P159-P158-P160': 'south control', 'P158-P167-P160': 'south control'}
NAMED = ('P160', 'P161', 'P168')
SWARM_SIG = 3.0                            # mm/yr
SWARM_BOX = {'s1': dict(x=(23.0, 35.0), y=(-5.0, 5.0), z=(12.0, 24.0)), 's2': dict(x=(3.0, 15.0), y=(-9.0, 1.0), z=(10.0, 25.0))}
NRAND_LINES = 200
LINE_MAXANG, EXCL_ANG, EXCL_DIST = 20.0, 15.0, 10.0
STRESS_W = (5.0, 10.0, 20.0)
CTX = {}


# ======================================================================== parameterisations
class CouplingParam:
    """phi on the Epoch I nodes (columns -V G_dir per node) + s1, s2 (LL, mm/yr). reg(): lam x V x interface Laplacian; the
    damping toward PHI_PRIOR and the soft bounds enter as priors in the Bordered solve."""

    def __init__(self, P, V, dpsi=0.0):
        nn = P.nn; Gp, Gm = P.G[:, :, P.sl['int_p']], P.G[:, :, P.sl['int_m']]
        Gc1 = (Gp + Gm) / (2 * P.ca); Gc2 = (Gp - Gm) / (2 * P.sa); d = np.radians(dpsi)
        cols = [-V * (np.cos(d) * Gc1 - np.sin(d) * Gc2), P.G[:, :, P.sl['s1_ll']], P.G[:, :, P.sl['s2_ll']]]
        self.G = np.concatenate(cols, 2); self.npar = self.G.shape[2]; self.nn = nn; self.P = P; self.V = V
        self.sl = {'phi': slice(0, nn), 's1': slice(nn, nn + 1), 's2': slice(nn + 1, nn + 2)}
        self.Li = P.Lint[:nn, :nn]

    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        R = sp.hstack([lam * self.V * self.Li, sp.csr_matrix((self.nn, 2))])
        return sp.vstack([R, sp.diags(np.full(self.npar, eps))]).tocsr()

    def F_avg(self, mask):
        w = self.P.fA * mask; F = np.zeros(self.npar); F[:self.nn] = np.asarray(self.P.M.T @ (w / max(w.sum(), 1e-12))).ravel(); return F

    def prior(self, lam=LAM, damp=DAMP):
        w2 = np.zeros(self.npar); t = np.zeros(self.npar)
        w2[:self.nn] = (lam * damp * self.V * self.P.dwt[self.P.sl['int_p']]) ** 2; t[:self.nn] = PHI_PRIOR
        return w2, t


class RegionParam:
    """uniform phi per region (fine-triangle masks) + s1, s2; no smoothing"""

    def __init__(self, P, Gdir, V, masks):
        cols = [-V * np.einsum('nkf,f->nk', Gdir, m.astype(np.float32)).astype(float) for m in masks.values()]
        cols += [P.G[:, :, P.sl['s1_ll']][:, :, 0], P.G[:, :, P.sl['s2_ll']][:, :, 0]]
        self.G = np.stack(cols, 2); self.npar = self.G.shape[2]; self.names = list(masks) + ['s1', 's2']

    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        return sp.diags(np.full(self.npar, 1e-4)).tocsr()


class ProfileParam:
    """depth-profile coupling: five phi values in fine-triangle depth bins (ZBINS), shared by north and south, + optional extra phi
    'dN' on the side mask (= phi_N - phi_S) + s1, s2. reg(): first differences between bins (0-10 km bin tied with LAM_OFF)."""

    def __init__(self, P, Gdir, V, side=None):
        masks = {f'z{a:g}-{b:g}' if b < 1e8 else f'z>{a:g}': (P.fz >= a) & (P.fz < b) for a, b in zip(ZBINS[:-1], ZBINS[1:])}
        self.nb = len(masks)
        if side is not None:
            masks['dN'] = side
        cols = [-V * np.einsum('nkf,f->nk', Gdir, m.astype(np.float32)).astype(float) for m in masks.values()]
        cols += [P.G[:, :, P.sl['s1_ll']][:, :, 0], P.G[:, :, P.sl['s2_ll']][:, :, 0]]
        self.G = np.stack(cols, 2); self.npar = self.G.shape[2]; self.names = list(masks) + ['s1', 's2']; self.masks = masks
        self.i_dN = self.names.index('dN') if side is not None else None

    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        D = np.zeros((self.nb - 1, self.npar))
        for k in range(self.nb - 1):
            w = LAM_OFF if k == 0 else LAM_PROF; D[k, k] = w; D[k, k + 1] = -w
        return sp.vstack([sp.csr_matrix(D), sp.diags(np.full(self.npar, 1e-4))]).tocsr()

    def field(self, m, P, side_w=None):
        """phi per fine triangle from the bin values (+ dN on the side, optionally smoothed: side_w = weights 0..1)"""
        f = np.zeros(len(P.fz))
        for k, (nm, msk) in enumerate(list(self.masks.items())[:self.nb]):
            f[msk] = m[k]
        if self.i_dN is not None:
            f = f + m[self.i_dN] * (self.masks['dN'] if side_w is None else side_w)
        return f


# ======================================================================== swarm priors
def swarm_moments():
    """sum of seismic moment (ComCat data/faults/cat/comcat_nc_*.csv, mag taken as Mw) in the SWARM_BOX of each patch over the
    secular span; -> time-averaged LL slip rate M0 / (mu A T) (mm/yr); the sign of the aseismic slip is unknown: LL assumed"""
    a0, a1 = SPANS['secular']; rows = []
    C = pd.concat([pd.read_csv(f'{R0}/data/faults/cat/comcat_nc_{y}.csv', usecols=['time', 'latitude', 'longitude', 'depth', 'mag'])
                   for y in range(int(a0[:4]), int(a1[:4]) + 1)], ignore_index=True)
    C['t'] = pd.to_datetime(C.time).dt.tz_localize(None); C = C[(C.t >= a0) & (C.t < a1) & np.isfinite(C.mag)]
    x, y = S0.to_xy(C.latitude.values, C.longitude.values)
    geo = H.load_s0()[0]; areas = {nm: float(H.tri_geom(geo[f'{nm}_tris'])[3].sum()) for nm in ('s1', 's2')}
    T = (pd.Timestamp(a1) - pd.Timestamp(a0)).days / 365.25
    for nm, b in SWARM_BOX.items():
        m = (x >= b['x'][0]) & (x <= b['x'][1]) & (y >= b['y'][0]) & (y <= b['y'][1]) & (C.depth >= b['z'][0]) & (C.depth <= b['z'][1])
        M0 = float(np.sum(10 ** (1.5 * C.mag[m] + 9.1)))
        rows.append(dict(patch=nm, n_events=int(m.sum()), max_mag=float(C.mag[m].max()) if m.any() else np.nan, sum_M0_Nm=M0,
                         Mw_sum=(np.log10(M0) - 9.1) / 1.5 if M0 > 0 else np.nan, area_km2=areas[nm],
                         rate_mm_yr=M0 / (MU * areas[nm] * 1e6) * 1e3 / T, span_yr=T, source='ComCat nc (data/faults/cat), box ' + str(b)))
    return pd.DataFrame(rows)


def swarm_prior(npar, i_s1, i_s2, variant):
    """(w2, target) arrays for the swarm entries: 'prior' N(rate_M0, SWARM_SIG), 'zero' fixed ~0 (sigma 1e-3), 'free' none"""
    w2 = np.zeros(npar); t = np.zeros(npar)
    if variant == 'free':
        return w2, t
    sig = SWARM_SIG if variant == 'prior' else 1e-3; r = CTX['swarm_rate'] if variant == 'prior' else {'s1': 0.0, 's2': 0.0}
    w2[[i_s1, i_s2]] = 1.0 / sig ** 2; t[i_s1], t[i_s2] = r['s1'], r['s2']
    return w2, t


def combine_priors(*pr):
    w2 = sum(p[0] for p in pr); num = sum(p[0] * p[1] for p in pr)
    return w2, np.where(w2 > 0, num / np.where(w2 > 0, w2, 1), 0.0)


# ======================================================================== nuisance columns
def euler_cols(gr):
    """(nsta, 3, 3): velocity (mm/yr, E/N/U) per 1 deg/Myr about the ECEF x, y, z axes"""
    la, lo = np.radians(gr['sta_lat']), np.radians(gr['sta_lon'])
    r = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371e3 * 1e3     # mm
    e = np.c_[-np.sin(lo), np.cos(lo), np.zeros_like(lo)]; n = np.c_[-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)]
    out = np.zeros((len(la), 3, 3)); k = np.radians(1.0) * 1e-6
    for j in range(3):
        om = np.zeros(3); om[j] = k; v = np.cross(om[None, :], r)
        out[:, 0, j] = np.sum(v * e, 1); out[:, 1, j] = np.sum(v * n, 1)
    return out


def strain_cols(gr):
    """(nsta, 3, 3): velocity (mm/yr) per 1 nstrain/yr of exx, exy, eyy (east/north frame, origin O)"""
    e, n = gr['sta_e'], gr['sta_n']; out = np.zeros((len(e), 3, 3))
    out[:, 0, 0] = 1e-3 * e; out[:, 0, 1] = 1e-3 * n; out[:, 1, 1] = 1e-3 * e; out[:, 1, 2] = 1e-3 * n
    return out


def q2014_col(I, span, tau, cover=None):
    """(nsta, 3, 1): time-averaged unit postseismic rate of the 2014 M6.8 (S1 post_unit_rates, tau) over EACH station's own
    covered windows (cover: {(sta, comp): window ids}; review MF3) or over all span windows"""
    PR = I['PR']; ks = I['span_k'][span]; L = I['W'].L_yr.values
    g = PR[(PR.quake == 'q2014') & (PR.tau_d == tau) & PR.k.isin(ks)]
    out = np.zeros((len(I['sta_all']), 3, 1))
    for s, h in g.groupby('sta'):
        h = h.set_index('k')
        for c, cn in enumerate(H.COMP):
            kk = cover.get((s, cn), ks) if cover is not None else ks; kk = [k for k in kk if k in h.index]
            if kk:
                out[I['pos'][s], c, 0] = float(np.sum(h.loc[kk, f'unit_{cn}'].values * L[kk]) / L[kk].sum())
    return out


def quad_cols(gr):
    """(nsta, 3, 6): horizontal velocity per unit of e^2, e n, n^2 (x 1e-4 km^-2: 1 unit = 1 mm/yr at 100 km) for E and N"""
    e, n = gr['sta_e'], gr['sta_n']; Q = np.zeros((len(e), 3, 6))
    for c in range(2):
        Q[:, c, 3 * c] = 1e-4 * e ** 2; Q[:, c, 3 * c + 1] = 1e-4 * e * n; Q[:, c, 3 * c + 2] = 1e-4 * n ** 2
    return Q


def q2014_sigma(I, tau, mode):
    amp = I['amp_tau'][tau]
    return Q2014_REL * amp if mode == 'prior' else I['amp_jk'] * amp / I['amp_tau'][TAU_MAIN]


def nuisance(I, span, tau, cover=None, q2014='prior', quad=True):
    """-> X (nsta, 3, ng), names, gprior (ng,) sigma (inf = free), groups {group: column ids}"""
    cols = [I['Xe'], I['Xs']]; names = ['omega_x', 'omega_y', 'omega_z', 'e_EE', 'e_EN', 'e_NN']; gp = [np.inf] * 6
    groups = {'euler': [0, 1, 2], 'strain': [3, 4, 5]}
    if quad:
        cols.append(I['Xq']); groups['quad'] = list(range(len(names), len(names) + 6))
        names += ['qE_ee', 'qE_en', 'qE_nn', 'qN_ee', 'qN_en', 'qN_nn']; gp += [np.inf] * 6
    q = q2014_col(I, span, tau, cover)
    if q2014 != 'fixed' and np.abs(q).max() > 0:
        cols.append(q); groups['q2014'] = [len(names)]; names.append('d_amp_post_q2014'); gp.append(q2014_sigma(I, tau, q2014))
    return np.concatenate(cols, 2), names, np.array(gp), groups


def basis_check(ds, X):
    """rank and condition number of the whitened nuisance block (diagonal weights) on the dataset's stations"""
    ii = ds['sta_idx']; A = (X[ii] / ds['sig'][:, :, None]).reshape(-1, X.shape[2]); sv = np.linalg.svd(A, compute_uv=False)
    return dict(n_columns=X.shape[2], rank=int(np.sum(sv > 1e-9 * sv[0])), condition=float(sv[0] / sv[-1]), smallest_sv=float(sv[-1]))


# ======================================================================== inputs and data
def load_inputs(a):
    geo, gr = H.load_s0(); P = H.Param(geo, gr, 1)
    W = pd.read_csv(f'{OUT0}/s1_windows.csv', parse_dates=['t0', 't1'])
    T = pd.read_csv(f'{OUT0}/s1_window_velocities.csv'); T = T[T.set == 'near']
    VT = pd.read_csv(f'{OUT0}/s1_window_velocities_bytau.csv.gz'); PR = pd.read_csv(f'{OUT0}/s1_post_unit_rates.csv.gz')
    NT = pd.read_csv(f'{OUT0}/s1_noise_table.csv')
    table = {c: {float(r.L_yr): float(r.used) for r in NT[NT.comp == c].itertuples()} for c in H.COMP}
    NM = pd.read_csv(f'{OUT0}/s2_noise_model.csv'); nm1 = NM[NM.fit == '1yr'].set_index('comp')
    off = json.load(open(f'{OUT0}/s2_offshore_inflation.json'))['offshore_sigma_inflation']
    AM = json.load(open(f'{OUT0}/s1_network_amplitudes.json'))
    sfac = T[['sta', 'comp', 'station_factor']].drop_duplicates(['sta', 'comp']).set_index(['sta', 'comp']).station_factor.to_dict()
    span_k = {nm: [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(a0) and w.t1 <= pd.Timestamp(a1)] for nm, (a0, a1) in SPANS.items()}
    sta_all = list(gr['sta']); pos = {s: i for i, s in enumerate(sta_all)}
    Gi = gr['G_int']; dps = DPSI if not a.smoke else (0.0,)
    Gdir = {d: (np.cos(np.radians(d)) * Gi[:, :, :, 0] - np.sin(np.radians(d)) * Gi[:, :, :, 1]).astype(np.float32) for d in dps}
    I = dict(geo=geo, gr=gr, P=P, W=W, T=T, VT=VT, PR=PR, table=table, sfac=sfac, span_k=span_k, sta_all=sta_all, pos=pos,
             ell={c: float(nm1.loc[c, 'ell_km']) for c in H.COMP}, a1={c: float(nm1.loc[c, 'a']) for c in H.COMP}, off_infl=off,
             Gdir=Gdir, Xe=euler_cols(gr), Xs=strain_cols(gr), Xq=quad_cols(gr),
             amp_tau={float(t): float(v['post_q2014']) for t, v in AM['amp_by_tau'].items()},
             amp_jk=float(AM['amp_sigma_jackknife']['post_q2014']),
             dtr=np.hypot(gr['sta_x'] - np.clip(gr['sta_x'], S0.FX0, S0.FX1), gr['sta_y']))
    I['CP'] = {d: CouplingParam(P, CONV['V'], d) for d in dps}
    north = P.fy > 0
    I['RP'] = {d: dict(uniform=RegionParam(P, Gdir[d], CONV['V'], {'all': np.ones(len(P.fy), bool)}),
                       two=RegionParam(P, Gdir[d], CONV['V'], {'N': north, 'S': ~north}),
                       prof0=ProfileParam(P, Gdir[d], CONV['V']), prof1=ProfileParam(P, Gdir[d], CONV['V'], north),
                       scan={y0: ProfileParam(P, Gdir[d], CONV['V'], P.fy > y0) for y0 in SCAN}) for d in dps}
    return I


def secular(I, span, tau, fake=None):
    """time-weighted mean of the window velocities (tau) over each station's OWN covered windows in the span; fake: (nsta_all, 3)
    velocity field replacing v_raw in every window (code-path test). Returns station list, v (n, 3), L_eff (n,), cover
    {(sta, comp): window ids}, full (n,) bool = all span windows covered"""
    ks = I['span_k'][span]; L = I['W'].L_yr.values
    T = I['T']; ok = T[(T.coverage == 'ok') & T.k.isin(ks)][['sta', 'comp', 'k']]
    V = I['VT'][(I['VT'].tau_d == tau) & I['VT'].k.isin(ks)].merge(ok, on=['sta', 'comp', 'k'])
    if fake is not None:
        V = V.assign(v_raw=[fake[I['pos'][s], H.COMP.index(c)] for s, c in zip(V.sta, V.comp)])
    V = V.dropna(subset=['v_raw']).assign(L=lambda d: L[d.k.values])
    g = V.groupby(['sta', 'comp']).apply(lambda d: pd.Series(dict(v=np.sum(d.v_raw * d.L) / d.L.sum(), Leff=d.L.sum(), nw=len(d))),
                                         include_groups=False).reset_index()
    cover = {(s, c): sorted(d.k) for (s, c), d in V.groupby(['sta', 'comp'])}
    piv = g.pivot(index='sta', columns='comp', values='v'); Le = g.pivot(index='sta', columns='comp', values='Leff')
    nw = g.pivot(index='sta', columns='comp', values='nw')
    need = 0.6 * L[ks].sum(); keep = [s for s in piv.index if np.all(np.isfinite(piv.loc[s].values)) and Le.loc[s].min() >= need]
    full = np.array([nw.loc[s].min() == len(ks) for s in keep])
    return keep, piv.loc[keep, list(H.COMP)].values, Le.loc[keep].min(axis=1).values, cover, full


def drop_set(I, drop, stas):
    """drop spec -> set of station names: tuple of names, 'north' (y > 0), 'band:y0:y1' (stations with y0 <= y < y1)"""
    if isinstance(drop, (tuple, list, set)):
        return set(drop)
    if drop == 'north':
        return {s for s in stas if I['gr']['sta_y'][I['pos'][s]] > 0}
    if isinstance(drop, str) and drop.startswith('band:'):
        y0, y1 = map(float, drop.split(':')[1:]); return {s for s in stas if y0 <= I['gr']['sta_y'][I['pos'][s]] < y1}
    return set()


def dataset(I, stas, v, Leff, rho, drop=(), full=None, radius=NET_RADIUS, s_add=None):
    s_add = CTX.get('s_add', SADD_DEFAULT) if s_add is None else s_add; ds_ = drop_set(I, drop, stas)
    keep = [i for i, s in enumerate(stas) if s not in ds_ and (full is None or full[i]) and I['dtr'][I['pos'][s]] <= radius]
    st = [stas[i] for i in keep]; Le = Leff[keep]
    base = np.array([[float(S1.sig_dv(L, c, I['table'])) / np.sqrt(2) * I['a1'][c] for c in H.COMP] for L in Le]).reshape(-1, 3)
    f = np.array([[I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in st]).reshape(-1, 3); sf = base * f
    sig = np.sqrt(sf ** 2 + np.array([s_add[c] for c in H.COMP])[None, :] ** 2)
    return dict(sta=st, sta_idx=np.array([I['pos'][s] for s in st], int), v=v[keep], sig=sig, sig_formal=sf, epoch=1, kind='1yr',
                corr=H.CorrModel(I['gr']['sta_e'], I['gr']['sta_n'], {c: (rho, I['ell'][c]) for c in H.COMP}))


# ======================================================================== fitting
def tri_coeffs(I, tri):
    """(2, 3 stations x 2 comps E/N) coefficients: e_xy (fault frame) and areal strain rate (nstrain/yr) from E/N velocities"""
    st = tri.split('-'); ii = [I['pos'][s] for s in st]; x, y = I['gr']['sta_x'][ii], I['gr']['sta_y'][ii]
    Minv = np.linalg.inv(np.c_[np.ones(3), x, y]); U, V = S0.U, S0.V
    C = np.zeros((2, 3, 3))                                               # quantity, station, comp (E, N, U)
    for j in range(3):                                                    # vx_j = vE U0 + vN U1 ; vy_j = vE V0 + vN V1
        dvx_dx, dvx_dy = Minv[1, j], Minv[2, j]; dvy_dx, dvy_dy = Minv[1, j], Minv[2, j]
        exy = np.array([0.5 * dvx_dy * U[0] + 0.5 * dvy_dx * V[0], 0.5 * dvx_dy * U[1] + 0.5 * dvy_dx * V[1]])
        are = np.array([dvx_dx * U[0] + dvy_dy * V[0], dvx_dx * U[1] + dvy_dy * V[1]])
        C[0, j, :2] = exy * 1e3; C[1, j, :2] = are * 1e3                  # mm/yr/km = microstrain/yr -> nstrain/yr
    return st, ii, C


def solve_soft(Pm, ds, X, gprior, base_prior, bound_idx, lam=0.0):
    """Bordered solve with soft bounds [0, 1] on the entries bound_idx (iterated sticky penalty rows, KAPPA)"""
    w2d, td = base_prior; wsb = np.zeros(Pm.npar); tsb = np.zeros(Pm.npar)
    for it in range(8):
        w2, t = combine_priors((w2d, td), (wsb, tsb))
        B = H.Bordered([Pm], [ds], [X], lam, corr=ds['corr'], u_factor=U_FACTOR, prior=[(w2, t)], gprior=gprior)
        sol = B.solve([ds['v']]); m = sol['m'][0][bound_idx]
        viol = ((m < -1e-3) | (m > 1 + 1e-3)) & (wsb[bound_idx] == 0)
        if not viol.any():
            break
        idx = np.asarray(bound_idx)[viol]; wsb[idx] = KAPPA ** 2; tsb[idx] = np.clip(sol['m'][0][idx], 0, 1)
    return B, sol, float(B.chi2([ds['v']], sol)[0]), it


def fit_prof(I, ds, X, gp, Pm, sw):
    B, sol, chi, _ = solve_soft(Pm, ds, X, gp, swarm_prior(Pm.npar, Pm.npar - 2, Pm.npar - 1, sw), list(range(Pm.nb)))
    out = dict(chi2=chi, bins=sol['m'][0][:Pm.nb].copy(), B=B, sol=sol)
    if Pm.i_dN is not None:
        F = np.zeros((1, Pm.npar)); F[0, Pm.i_dN] = 1; out['dN'] = float(sol['m'][0][Pm.i_dN])
        out['dN_sig'] = float(B.fsig(0, F, np.zeros((1, X.shape[2])))[0])
    return out


def true_chi2_by_comp(ds, pred):
    """chi2 per component under the TRUE covariance (sigma incl. sigma_add, correlation, no U inflation)"""
    r = ds['v'] - pred; out = {}
    for c, cn in enumerate(H.COMP):
        R = ds['corr'].R(cn, ds['sta_idx']); C = ds['sig'][:, c][:, None] * ds['sig'][:, c][None, :] * R
        L = np.linalg.cholesky(C); y = np.linalg.solve(L, r[:, c]); out[cn] = float(y @ y)
    return out


def predict(Pm, X, sol, ii):
    return np.einsum('scp,p->sc', Pm.G[ii], sol['m'][0]) + np.einsum('scg,g->sc', X[ii], sol['g'])


def fit_one(I, ds, cfg, want_detail=False):
    """H1 depth-profile test, scan, legacy two-region, distributed display; cfg: span, tau, dpsi, swarm, q2014"""
    X, gn, gp, groups = nuisance(I, cfg['span'], cfg['tau'], ds.get('cover'), cfg.get('q2014', 'prior'))
    dpsi = cfg['dpsi']; RP = I['RP'][dpsi]; P = I['P']; sw = cfg.get('swarm', 'prior')
    out = dict(**{k: v for k, v in cfg.items()}, nsta=len(ds['sta']))
    p0 = fit_prof(I, ds, X, gp, RP['prof0'], sw); p1 = fit_prof(I, ds, X, gp, RP['prof1'], sw)
    nd = int(p1['B'].parts[0]['sel'].sum()); dof = nd - RP['prof1'].npar - X.shape[2] + 2 * (sw != 'free')
    out.update(ndata=nd, dof=dof, chi2_profile=p0['chi2'], chi2_H1=p1['chi2'], chi2_dof_H1=p1['chi2'] / dof,
               dphi_NS=p1['dN'], dphi_NS_sig=p1['dN_sig'], dphiV_mm_yr=p1['dN'] * CONV['V'], dchi2_H1=p0['chi2'] - p1['chi2'])
    out['dchi2_H1_scaled'] = out['dchi2_H1'] / out['chi2_dof_H1']
    for k, nm in enumerate(RP['prof1'].names[:RP['prof1'].nb]):
        out[f'phi_{nm}'] = float(p1['bins'][k])
    out['phi_z0-10_status'] = 'mostly offshore: not interpreted'
    for j, g in enumerate(gn):
        out[f'g_{g}'] = float(p1['sol']['g'][j])
    if 'd_amp_post_q2014' in gn:
        out['q2014_amp_S1'] = I['amp_tau'][cfg['tau']]; out['q2014_rel_change'] = out['g_d_amp_post_q2014'] / I['amp_tau'][cfg['tau']]
    out['s1'], out['s2'] = float(p1['sol']['m'][0][-2]), float(p1['sol']['m'][0][-1])
    pr = predict(RP['prof1'], X, p1['sol'], ds['sta_idx']); tc = true_chi2_by_comp(ds, pr)
    for c in H.COMP:
        n_c = int(p1['B'].parts[0]['sel'][:, H.COMP.index(c)].sum()); out[f'chi2true_{c}'] = tc[c]; out[f'chi2true_dof_{c}'] = tc[c] / (n_c * dof / nd)
    sc = {}
    for y0, Pm in RP['scan'].items():
        f = fit_prof(I, ds, X, gp, Pm, sw); sc[y0] = (p0['chi2'] - f['chi2'], f['dN'])
    out['scan_best_y0'] = float(max(sc, key=lambda y: sc[y][0])); out['scan_dchi2_max'] = max(v[0] for v in sc.values())
    # legacy (NOT the H1 test): uniform vs two-region
    for nm in ('uniform', 'two'):
        Rp = RP[nm]; B, sol, chi, _ = solve_soft(Rp, ds, X, gp, swarm_prior(Rp.npar, Rp.npar - 2, Rp.npar - 1, sw), [])
        out[f'legacy_chi2_{nm}'] = chi
        if nm == 'two':
            out['legacy_dphi_two_region'] = float(sol['m'][0][0] - sol['m'][0][1])
    out['legacy_dchi2_two_vs_uniform_NOT_H1_test'] = out['legacy_chi2_uniform'] - out['legacy_chi2_two']
    # distributed display
    CP = I['CP'][dpsi]; Bd, sd, chid, _ = solve_soft(CP, ds, X, gp, combine_priors(CP.prior(), swarm_prior(CP.npar, CP.nn, CP.nn + 1, sw)),
                                                       list(range(CP.nn)), LAM)
    zg = np.zeros((1, X.shape[2]))
    for lab, msk in (('N_near', P.f_near & (P.f_surf == 'b')), ('S_near', P.f_near & (P.f_surf == 'c'))):
        F = CP.F_avg(msk); out[f'display_phi_{lab}'] = float(F @ sd['m'][0]); out[f'display_phi_{lab}_sig'] = float(Bd.fsig(0, F, zg)[0])
    if not want_detail:
        return out
    det = dict(X=X, gn=gn, gp=gp, ds=ds, p0=p0, p1=p1, scan=sc, phi=sd['m'][0][:CP.nn],
               phi_sig=Bd.fsig(0, np.c_[np.eye(CP.nn), np.zeros((CP.nn, 2))], np.zeros((CP.nn, X.shape[2]))))
    Pm = RP['prof1']; rows = []
    for tri, kind in TRIANGLES.items():
        st, ii, C = tri_coeffs(I, tri); have = all(s in ds['sta'] for s in st)
        obs = sig_obs = [np.nan, np.nan]
        if have:
            jj = [ds['sta'].index(s) for s in st]; obs = np.einsum('qsc,sc->q', C, ds['v'][jj]); Ct = np.zeros((9, 9))
            for c in range(3):
                Rc = ds['corr'].R(H.COMP[c], np.array(ii)); s_ = ds['sig'][jj, c]
                for a_ in range(3):
                    for b_ in range(3):
                        Ct[a_ * 3 + c, b_ * 3 + c] = s_[a_] * s_[b_] * Rc[a_, b_]
            Cf = C.reshape(2, 9); sig_obs = np.sqrt(np.diag(Cf @ Ct @ Cf.T))
        m = p1['sol']['m'][0]; g = p1['sol']['g']
        Fm = np.einsum('qsc,scp->qp', C, Pm.G[ii]); Fg = np.einsum('qsc,scg->qg', C, X[ii])
        pred = Fm @ m + Fg @ g; ps = p1['B'].fsig(0, Fm, Fg)
        contrib = {'coupling': Fm[:, :Pm.nb + 1] @ m[:Pm.nb + 1], 'swarm': Fm[:, Pm.nb + 1:] @ m[Pm.nb + 1:]}
        for grp, idx in groups.items():
            contrib[grp] = Fg[:, idx] @ g[idx]
        for q, qn in enumerate(('shear_exy', 'areal')):
            rows.append(dict(triangle=tri, kind=kind, quantity=qn, model='profile + dphi_N-S (H1)', observed=obs[q], sig_obs=sig_obs[q],
                             predicted=pred[q], sig_pred=ps[q], **{f'contrib_{k}': float(v[q]) for k, v in contrib.items()}))
    det['triangles'] = pd.DataFrame(rows)
    return out, det


# ======================================================================== sigma_add calibration
def calibrate(I, st, v, Le, cover, rho=RHO_MAIN, radius=NET_RADIUS, nit=12):
    """sigma_add per component so that the TRUE-covariance chi2 per component of the H1 model is ~ its share of dof"""
    s = dict(SADD_DEFAULT); hist = []
    for it in range(nit):
        ds = dataset(I, st, v, Le, rho, radius=radius, s_add=s); ds['cover'] = cover
        X, gn, gp, groups = nuisance(I, 'secular', TAU_MAIN, cover)
        f = fit_prof(I, ds, X, gp, I['RP'][0.0]['prof1'], 'prior'); pr = predict(I['RP'][0.0]['prof1'], X, f['sol'], ds['sta_idx'])
        tc = true_chi2_by_comp(ds, pr); nd = int(np.isfinite(ds['sig']).sum()); dof = nd - I['RP'][0.0]['prof1'].npar - X.shape[2] + 2
        new = {}
        for c, cn in enumerate(H.COMP):
            n_c = ds['sig'].shape[0]; ratio = tc[cn] / (n_c * dof / nd)
            new[cn] = float(np.sqrt(max(1e-4, ratio * np.mean(ds['sig'][:, c] ** 2) - np.mean(ds['sig_formal'][:, c] ** 2))))
        hist.append(dict(it=it, **{f'sadd_{c}': s[c] for c in H.COMP}, **{f'chi2dof_{c}': tc[c] / (ds['sig'].shape[0] * dof / nd) for c in H.COMP}))
        if max(abs(new[c] - s[c]) for c in H.COMP) < 1e-3:
            s = new; break
        s = new
    bc = basis_check(ds, X)
    return s, pd.DataFrame(hist), bc, len(ds['sta'])


def calib_stage(I, a, out, fake=None):
    st, v, Le, cover, full = secular(I, 'secular', TAU_MAIN, fake)
    if fake is not None:
        v = add_fake_noise(I, st, v, Le)
    s, hist, bc, n = calibrate(I, st, v, Le, cover)
    json.dump(dict(sigma_add_mm_yr=s, model='profile + dphi_N-S (H1), secular, tau 300, rho 0.5, radius 100 km, swarm prior, q2014 prior',
                   n_stations=n, basis=bc, iterations=hist.to_dict('records')), open(f'{out}/s3_sigma_add.json', 'w'), indent=1)
    print(f'sigma_add (mm/yr, additive station noise; chi2/dof ~ 1 per component): {s}; {n} stations within {NET_RADIUS:g} km', flush=True)
    print('calibration iterations (sigma_add, chi2/dof per component):\n' + hist.round(3).to_string(index=False), flush=True)
    print(f'nuisance basis (Euler 3 + strain 3 + quadratic 6 + q2014 1), whitened: {bc}', flush=True)
    return s


def load_sadd(out, fallback_dir=None):
    for d in (out, fallback_dir):
        if d and os.path.exists(f'{d}/s3_sigma_add.json'):
            return json.load(open(f'{d}/s3_sigma_add.json'))['sigma_add_mm_yr'], f'{d}/s3_sigma_add.json'
    return dict(SADD_DEFAULT), None


# ======================================================================== P3 loading
def loading(I, fields, phiN_minus_S):
    """slab-fault shear-stress rate sigma_xy (kPa/yr, fault frame; < 0 = LL-sense loading, checks stress_sign) on the fault plane
    (y = 0) at x = 10, 20, 30 km and r = 1..15 km below the interface, for the given phi fields; kinematic loading from dphi"""
    F = I['geo']['ftris']; ic, _, nv = S0.interface_comps(F); dirv = ic[0][0]
    nd = I['geo']['nodes']; on0 = np.isclose(nd[:, 1], 0); o = np.argsort(nd[on0, 0]); jx, jz = nd[on0, 0][o], nd[on0, 2][o]
    rs = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0]); xs = np.array([10.0, 20.0, 30.0])
    X_, R_ = np.meshgrid(xs, rs); zz = np.interp(X_.ravel(), jx, jz) + R_.ravel(); obs = S0.p3(X_.ravel(), np.zeros(X_.size), zz)
    rows = []
    for nm, phif in fields:
        b = -(phif * CONV['V'] * 1e-3)[:, None] * dirv
        sl = S0.local_slip(F, b, nv); e = S0.HS.strain_free(np.ascontiguousarray(obs), np.ascontiguousarray(F), sl, S0.NU)
        st = S0.HS.strain_to_stress(e, MU, S0.NU); Sg = np.zeros((len(obs), 3, 3))
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            Sg[:, i, j] = Sg[:, j, i] = st[:, k]
        u = np.r_[S0.U, 0.0]; n = np.r_[S0.V, 0.0]; txy = np.einsum('i,nij,j->n', u, Sg, n) / 1e3
        for x, r, z, t in zip(X_.ravel(), R_.ravel(), zz, txy):
            rows.append(dict(model=nm, x_km=x, r_below_interface_km=r, depth_km=z, sigma_xy_kPa_yr=t, sense='LL loading' if t < 0 else 'RL loading'))
    rate = phiN_minus_S * CONV['V'] * np.cos(np.radians(OBLIQ))
    kin = dict(dphi_NS=phiN_minus_S, differential_deficit_mm_yr=rate, **{f'years_to_{s:g}m': (s * 1e3 / rate if rate > 0 else np.nan) for s in SLIP_2022})
    return pd.DataFrame(rows), kin


# ======================================================================== synthetic recovery
PROF_TRUE = (0.5, 0.9, 0.8, 0.5, 0.2)          # depth bins 0-10, 10-15, 15-20, 20-25, > 25 km
TRUTHS = {'null_profile': dict(dN=0.0, y0=0.0), 'dN+0.25': dict(dN=0.25, y0=0.0), 'dN+0.5': dict(dN=0.5, y0=0.0),
          'dN-0.25': dict(dN=-0.25, y0=0.0), 'dN+0.5_at_y+15': dict(dN=0.5, y0=15.0)}
G_TRUE = dict(omega_x=0.05, omega_y=-0.10, omega_z=0.30, e_EE=10.0, e_EN=-20.0, e_NN=5.0, quad=(0.5, -0.3, 0.2, -0.4, 0.3, 0.1))


def truth_field(I, t):
    P = I['P']; f = np.zeros(len(P.fz))
    for v_, a_, b_ in zip(PROF_TRUE, ZBINS[:-1], ZBINS[1:]):
        f[(P.fz >= a_) & (P.fz < b_)] = v_
    return f + t['dN'] * (P.fy > t['y0'])


def forward_velocity(I, phif, g=G_TRUE):
    v = -CONV['V'] * np.einsum('nkf,f->nk', I['Gdir'][0.0], phif.astype(np.float32)).astype(float)
    v += np.einsum('nkg,g->nk', I['Xe'], [g['omega_x'], g['omega_y'], g['omega_z']])
    v += np.einsum('nkg,g->nk', I['Xs'], [g['e_EE'], g['e_EN'], g['e_NN']]) + np.einsum('nkg,g->nk', I['Xq'], g['quad'])
    return v


def add_fake_noise(I, st, v, Le, seed=7):
    ds = dataset(I, st, v, Le, RHO_MAIN, radius=1e9); _, Ct, _ = H.data_cov(ds['sig'], (0, 1, 2), ds['corr'], ds['sta_idx'])
    return v + (np.linalg.cholesky(Ct) @ np.random.default_rng(seed).standard_normal(Ct.shape[0])).reshape(-1, 3)


def run_synth(args):
    tname, rho, j0, nr = args; I = CTX['I']; base = CTX['synth_base']
    ds = dataset(I, base['sta'], np.zeros((len(base['sta']), 3)), base['Leff'], rho); ds['cover'] = base['cover']
    v0 = forward_velocity(I, truth_field(I, TRUTHS[tname]))[ds['sta_idx']]
    _, Ct, _ = H.data_cov(ds['sig'], (0, 1, 2), ds['corr'], ds['sta_idx']); Lc = np.linalg.cholesky(Ct)
    sel = np.isfinite(ds['sig']); rng = np.random.default_rng(zlib.crc32(f'{tname}|{rho}|{j0}'.encode())); rows = []
    for j in range(j0, j0 + nr):
        v = v0.copy()
        if j > 0:
            e = np.zeros_like(v); e[sel] = Lc @ rng.standard_normal(Lc.shape[0]); v = v + e
        o = fit_one(I, dict(ds, v=v), dict(dpsi=0.0, span='secular', tau=TAU_MAIN, swarm='prior', q2014='prior'))
        rows.append(dict(truth=tname, rho=rho, real=j, noise_free=j == 0, **{k: o[k] for k in o if k not in ('span', 'tau', 'dpsi')}))
    return rows


def synth_stage(I, a, out, sfx):
    from multiprocessing import Pool
    st, v, Le, cover, full = secular(I, 'secular', TAU_MAIN)            # station set and coverage only (values unused)
    CTX['synth_base'] = dict(sta=st, Leff=Le, cover=cover)
    nreal = a.nreal; chunk = max(1, nreal // a.procs)
    jobs = [(t, r, j0, min(chunk, nreal + 1 - j0)) for t in TRUTHS for r in RHOS for j0 in range(0, nreal + 1, chunk)]
    t0 = time.time()
    with Pool(a.procs) as p:
        R = pd.DataFrame([r for rr in p.map(run_synth, jobs) for r in rr])
    R.to_csv(f'{out}/s3_synthetic_realisations.csv', index=False)
    rows = []
    for rho in RHOS:
        nul = R[(R.truth == 'null_profile') & (R.rho == rho) & ~R.noise_free]
        thr = float(np.percentile(nul.dchi2_H1, 95)); thrm = float(np.percentile(nul.scan_dchi2_max, 95))
        thrs = float(np.percentile(nul.dchi2_H1_scaled, 95))
        for t, tt in TRUTHS.items():
            g = R[(R.truth == t) & (R.rho == rho)]; nf = g[g.noise_free].iloc[0]; n = g[~g.noise_free]
            rows.append(dict(truth=t, rho=rho, n=len(n), dphi_true=tt['dN'], dphi_nf=nf.dphi_NS, dphi_mean=n.dphi_NS.mean(),
                             dphi_bias=n.dphi_NS.mean() - tt['dN'], dphi_sd=n.dphi_NS.std(), dphi_sig_formal=n.dphi_NS_sig.mean(),
                             dchi2_null95=thr, dchi2_scaled_null95=thrs, scan_max_null95=thrm,
                             detect_frac=float(np.mean(n.dchi2_H1 > thr)), detect_frac_scanmax=float(np.mean(n.scan_dchi2_max > thrm)),
                             scan_best_y0_nf=nf.scan_best_y0, scan_best_y0_median=n.scan_best_y0.median(),
                             scan_within_5km=float(np.mean(np.abs(n.scan_best_y0 - tt['y0']) <= 5)),
                             chi2_dof_mean=n.chi2_dof_H1.mean(), chi2_dof_sd=n.chi2_dof_H1.std(),
                             prof_nf=' '.join(f'{nf[c]:.2f}' for c in R.columns if c.startswith('phi_z') and not c.endswith('status')),
                             q2014_rel_change_sd=n.q2014_rel_change.std(), s1_sd=n.s1.std(),
                             display_dphi_mean=(n.display_phi_N_near - n.display_phi_S_near).mean()))
    S = pd.DataFrame(rows); S.to_csv(f'{out}/s3_synthetic_summary.csv', index=False)
    swarm_moments().to_csv(f'{out}/s3_swarm_moments.csv', index=False)
    fig_synth(R, S, f'{FIG}/ffslip_s3_synthetic{sfx}.png')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(f'synthetic recovery, depth-profile H1 model ({nreal} realisations per truth and rho, {time.time() - t0:.0f} s; sigma_add '
          f'{CTX["s_add"]}; truth profile {PROF_TRUE}):\n' + S.round(3).to_string(index=False), flush=True)
    return S


# ======================================================================== long-window rho
def rho_long(I):
    """rough common-mode estimate for long windows: adjacent 2-yr window differences in the quiet years (pairs of 1-yr windows;
    4 overlapping dates), standardised by sig_dv(2 yr) x station factor, ML fit of rho / ell / a"""
    T = I['T']; v = T[np.abs(T.L_yr - 1) < 0.02].pivot_table(index=['k'], columns=['sta', 'comp'], values='v')
    sets = []
    for a0, a1 in S1.QUIET:
        ks = [k for k, w in I['W'].iterrows() if w.t0 >= a0 and w.t1 <= a1 and abs(w.L_yr - 1) < 0.02]
        for i in range(len(ks) - 3):
            sets.append(0.5 * (v.loc[ks[i + 2]] + v.loc[ks[i + 3]]) - 0.5 * (v.loc[ks[i]] + v.loc[ks[i + 1]]))
    D = pd.DataFrame(sets); near = sorted({s for s, c in D.columns}); ii = np.array([I['pos'][s] for s in near])
    Z = np.full((len(D), len(near), 3), np.nan)
    for c, cn in enumerate(H.COMP):
        ref = float(S1.sig_dv(2.0, cn, I['table']))
        for j, s in enumerate(near):
            if (s, cn) in D.columns:
                Z[:, j, c] = D[(s, cn)].values / (ref * I['sfac'].get((s, cn), 1.0))
    e, n = I['gr']['sta_e'][ii], I['gr']['sta_n'][ii]; dist = np.hypot(e[:, None] - e[None, :], n[:, None] - n[None, :])
    NM = H.fit_corr_model({'2yr_diff': Z}, dist); return NM[~NM.fit.str.startswith('joint')].assign(n_dates=len(D), overlapping=True)


# ======================================================================== real stage
def run_fit(args):
    span, tau, rho, dpsi, drop, swarm, cov, q14, radius = args; I = CTX['I']; stas, v, Le, cover, full = CTX['sec'][(span, tau)]
    ds = dataset(I, stas, v, Le, rho, drop, full if cov == 'full' else None, radius); ds['cover'] = cover
    dl = drop if isinstance(drop, str) else ('+'.join(drop) or 'none')
    return fit_one(I, ds, dict(span=span, tau=tau, rho=rho, dpsi=dpsi, drop=dl, swarm=swarm, coverage=cov, q2014=q14, radius=radius))


def line_mask(P, th_deg, px, py):
    th = np.radians(th_deg); return (np.cos(th) * (P.fy - py) - np.sin(th) * (P.fx - px)) > 0


def run_line(j):
    """random along-strike boundary (angle to the Ferndale line <= LINE_MAXANG) through a random point; both sides >= 25 % of the
    near-fault interface; extra phi on the side 'above' the line on top of the shared depth profile -> delta-chi2"""
    I = CTX['I']; P = I['P']; ds, X, gp, chi0, sw = CTX['line_data']; rng = np.random.default_rng(1000 + j)
    for _ in range(200):
        th = rng.uniform(-LINE_MAXANG, LINE_MAXANG); px, py = rng.uniform(-10, 70), rng.uniform(-50, 30)
        side = line_mask(P, th, px, py); fa = np.sum(P.fA * P.f_near * side) / np.sum(P.fA * P.f_near)
        if 0.25 <= fa <= 0.75:
            break
    y_mid = py + np.tan(np.radians(th)) * (12.5 - px)                   # line's y at the trace midpoint x 12.5
    Pm = ProfileParam(P, I['Gdir'][0.0], CONV['V'], side); f = fit_prof(I, ds, X, gp, Pm, sw)
    return dict(line=j, angle_deg=th, px=px, py=py, y_at_trace_mid=y_mid, frac_side=float(fa), dchi2=chi0 - f['chi2'], dphi=f['dN'],
                near_ferndale_line=bool(abs(th) < EXCL_ANG and abs(y_mid) < EXCL_DIST))


def real_stage(I, a, out, sfx):
    from multiprocessing import Pool
    syn = f'{out}/s3_synthetic_summary.csv'
    if not os.path.exists(syn):
        raise SystemExit(f'S3 real stage refused: run the synthetic recovery stage first ({syn} missing)')
    SY = pd.read_csv(syn); SR = pd.read_csv(f'{out}/s3_synthetic_realisations.csv')
    fake = forward_velocity(I, truth_field(I, TRUTHS['dN+0.5'])) if a.fake_data else None
    if fake is not None:
        print('FAKE DATA: window velocities replaced by the forward model of dN+0.5 + G_TRUE (code-path test only)', flush=True)
    taus = (TAU_MAIN,) if a.smoke else TAUS
    CTX['sec'] = {}
    for sp_ in SPANS:
        for t in taus:
            st, v, Le, cv, fu = secular(I, sp_, t, fake)
            CTX['sec'][(sp_, t)] = (st, add_fake_noise(I, st, v, Le) if fake is not None else v, Le, cv, fu)
    st, v, Le, cover, full = CTX['sec'][('secular', TAU_MAIN)]
    print(f'secular coverage: {len(st)} stations ({int(np.sum(I["dtr"][[I["pos"][s] for s in st]] <= NET_RADIUS))} within '
          f'{NET_RADIUS:g} km), incomplete windows: {[s_ for s_, f_ in zip(st, full) if not f_]}', flush=True)
    RL = rho_long(I); RL.to_csv(f'{out}/s3_rho_long.csv', index=False)
    M = ('secular', TAU_MAIN, RHO_MAIN, 0.0, (), 'prior', 'all', 'prior', NET_RADIUS)
    var = lambda **kw: tuple(kw.get(k, M[i]) for i, k in enumerate(('span', 'tau', 'rho', 'dpsi', 'drop', 'swarm', 'cov', 'q14', 'radius')))  # noqa: E731
    jobs = [M] + [var(tau=t, rho=r) for t in taus for r in RHOS if (t, r) != (TAU_MAIN, RHO_MAIN)]
    jobs += [var(radius=R) for R in RADII if R != NET_RADIUS] + [var(swarm='zero'), var(cov='full'), var(q14='fixed'), var(q14='jackknife'),
                                                                   var(span='W0')]
    jobs += [var(dpsi=d) for d in DPSI if d != 0.0 and d in I['RP']]
    near30 = sorted(s_ for s_ in st if I['dtr'][I['pos'][s_]] <= 30) if not a.smoke else list(NAMED)
    jobs += [var(drop=(s_,)) for s_ in near30]
    t0 = time.time()
    with Pool(a.procs) as p:
        Fi = pd.DataFrame(p.map(run_fit, jobs))
    S0n = SY[SY.truth == 'null_profile'].set_index('rho'); nul = {r: SR[(SR.truth == 'null_profile') & (SR.rho == r) & ~SR.noise_free] for r in RHOS}
    match = (Fi.span == 'secular') & (Fi.tau == TAU_MAIN) & (Fi.dpsi == 0.0) & (Fi['drop'] == 'none') & (Fi.swarm == 'prior') & \
            (Fi.coverage == 'all') & (Fi.q2014 == 'prior') & (Fi.radius == NET_RADIUS)
    Fi['p_null_synthetic'] = [float(np.mean(nul[r].dchi2_H1 >= d)) if mt else np.nan for r, d, mt in zip(Fi.rho, Fi.dchi2_H1, match)]
    Fi['p_null_scanmax'] = [float(np.mean(nul[r].scan_dchi2_max >= d)) if mt else np.nan for r, d, mt in zip(Fi.rho, Fi.scan_dchi2_max, match)]
    Fi['dchi2_null95'] = np.where(match, Fi.rho.map(S0n.dchi2_null95), np.nan)
    Fi.to_csv(f'{out}/s3_fits.csv', index=False)
    print(f'real-stage fits: {len(jobs)} in {time.time() - t0:.0f} s', flush=True)
    ds_main = dataset(I, st, v, Le, RHO_MAIN); ds_main['cover'] = cover
    o, det = fit_one(I, ds_main, dict(span='secular', tau=TAU_MAIN, rho=RHO_MAIN, dpsi=0.0, swarm='prior', q2014='prior'), True)
    CTX['line_data'] = (det['ds'], det['X'], det['gp'], o['chi2_profile'], 'prior'); nl = 24 if a.smoke else NRAND_LINES
    with Pool(a.procs) as p:
        RLn = pd.DataFrame(p.map(run_line, range(nl)))
    d0 = o['dchi2_H1']; ex = RLn[~RLn.near_ferndale_line]
    p_all = (1 + int(np.sum(RLn.dchi2 >= d0))) / (1 + len(RLn)); p_ex = (1 + int(np.sum(ex.dchi2 >= d0))) / (1 + len(ex))
    RLn.to_csv(f'{out}/s3_alongstrike_null.csv', index=False)
    SC = pd.DataFrame([dict(y0=y, dchi2=d, dphi=dp) for y, (d, dp) in det['scan'].items()]); SC.to_csv(f'{out}/s3_scan.csv', index=False)
    P = I['P']; nd = pd.DataFrame(dict(node=np.arange(P.nn), x=P.node_xyz[:, 0], y=P.node_xyz[:, 1], z=P.node_xyz[:, 2], offshore=P.node_off,
                                       phi=det['phi'], phi_sig=det['phi_sig'] * np.where(P.node_off, I['off_infl'], 1.0),
                                       status=np.where(P.node_off, 'offshore: not interpreted', 'display only')))
    nd.to_csv(f'{out}/s3_phi_nodes_display.csv', index=False); det['triangles'].to_csv(f'{out}/s3_triangles.csv', index=False)
    Pm = I['RP'][0.0]['prof1']; m1 = det['p1']['sol']['m'][0]
    fields = [('distributed (display)', np.asarray(P.M @ det['phi']).ravel())]
    fields += [(f'profile + dphi_N-S, transition {w:g} km', Pm.field(m1, P, np.clip(P.fy / w + 0.5, 0, 1))) for w in STRESS_W]
    LD, kin = loading(I, fields, o['dphi_NS']); LD.to_csv(f'{out}/s3_loading.csv', index=False)
    json.dump(dict(kinematic=kin, convergence=CONV, note='forward model only (plan P3); sigma_xy < 0 = LL-sense loading'),
              open(f'{out}/s3_loading.json', 'w'), indent=1, default=float)
    fig_phi_map(I, nd, f'{FIG}/ffslip_s3_phi0_map{sfx}.png'); fig_scan(SC, S0n.loc[RHO_MAIN, 'scan_max_null95'], f'{FIG}/ffslip_s3_boundary_scan{sfx}.png')
    fig_triangles(det['triangles'], f'{FIG}/ffslip_s3_triangles{sfx}.png'); fig_variants(Fi, f'{FIG}/ffslip_s3_dphi_variants{sfx}.png')
    fig_stress(LD, f'{FIG}/ffslip_s3_stress_rate{sfx}.png'); fig_lines(RLn, d0, f'{FIG}/ffslip_s3_alongstrike_null{sfx}.png')
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60)
    print('\n==== S3 SUMMARY (for NOTES)' + (' -- FAKE DATA, NOT A RESULT' if fake is not None else '') + ' ====')
    print(f'convergence fixed in advance: {CONV}; sigma_add {CTX["s_add"]} ({CTX["s_add_src"]}); swarm prior {CTX["swarm_rate"]} +- {SWARM_SIG}')
    print(f'nuisance basis: {basis_check(det["ds"], det["X"])}')
    cols = ['span', 'tau', 'rho', 'radius', 'dpsi', 'drop', 'swarm', 'coverage', 'q2014', 'nsta', 'dphi_NS', 'dphiV_mm_yr', 'dphi_NS_sig',
            'dchi2_H1', 'dchi2_H1_scaled', 'p_null_synthetic', 'scan_best_y0', 'scan_dchi2_max', 'p_null_scanmax', 'chi2_dof_H1',
            'chi2true_dof_E', 'chi2true_dof_N', 'chi2true_dof_U', 'q2014_rel_change', 'phi_z0-10', 'phi_z10-15', 'phi_z15-20', 'phi_z20-25',
            'phi_z>25', 's1', 's2', 'legacy_dchi2_two_vs_uniform_NOT_H1_test']
    print('fits, depth-profile H1 model (p only for the configuration of the synthetic null):\n' + Fi[[c for c in cols if c in Fi]].round(3).to_string(index=False))
    grp = {'tau': Fi[(Fi.rho == RHO_MAIN) & (Fi.span == 'secular') & (Fi['drop'] == 'none') & (Fi.radius == NET_RADIUS) & (Fi.swarm == 'prior') &
                     (Fi.coverage == 'all') & (Fi.q2014 == 'prior') & (Fi.dpsi == 0)],
           'rho': Fi[(Fi.tau == TAU_MAIN) & (Fi.span == 'secular') & (Fi['drop'] == 'none') & (Fi.radius == NET_RADIUS) & (Fi.swarm == 'prior') &
                     (Fi.coverage == 'all') & (Fi.q2014 == 'prior') & (Fi.dpsi == 0)],
           'radius': Fi[(Fi.tau == TAU_MAIN) & (Fi.rho == RHO_MAIN) & (Fi.span == 'secular') & (Fi['drop'] == 'none') & (Fi.swarm == 'prior') &
                        (Fi.coverage == 'all') & (Fi.q2014 == 'prior') & (Fi.dpsi == 0)],
           'leave-one-out <= 30 km': Fi[Fi['drop'] != 'none']}
    print('spread of dphi_N-S (and dphi V, mm/yr):\n' + '\n'.join(
        f'  {k:24s} n {len(g):3d}: dphi {g.dphi_NS.min():+.3f} .. {g.dphi_NS.max():+.3f} ({g.dphiV_mm_yr.min():+.1f} .. {g.dphiV_mm_yr.max():+.1f} mm/yr)'
        for k, g in grp.items() if len(g)))
    print(f'main chi2_H1 {o["chi2_H1"]:.1f} (dof {o["dof"]}, chi2/dof {o["chi2_dof_H1"]:.2f}) vs synthetic null chi2/dof '
          f'{S0n.loc[RHO_MAIN, "chi2_dof_mean"]:.2f} +- {S0n.loc[RHO_MAIN, "chi2_dof_sd"]:.2f}')
    print(f'along-strike null (real-data test, {len(RLn)} lines <= {LINE_MAXANG:g} deg): Ferndale-line delta-chi2 {d0:.1f}; null median '
          f'{RLn.dchi2.median():.1f}, 95 % {np.percentile(RLn.dchi2, 95):.1f}; p = {p_all:.3f} (all lines), {p_ex:.3f} (excluding '
          f'{int(RLn.near_ferndale_line.sum())} lines within {EXCL_ANG:g} deg and {EXCL_DIST:g} km of the Ferndale line)')
    print('boundary scan (depth-profile model; threshold = max-over-scan synthetic null):\n' + SC.round(2).to_string(index=False))
    print('triangles (nstrain/yr; observed vs predicted, contributions):\n' + det['triangles'].round(1).to_string(index=False))
    print(f'P3 loading: {kin}\nslab-fault shear-stress rate on the trace plane (kPa/yr, < 0 = LL loading), x = 20 km:\n' +
          LD[LD.x_km == 20].pivot(index='r_below_interface_km', columns='model', values='sigma_xy_kPa_yr').round(2).to_string())
    print('long-window common-mode estimate (adjacent 2-yr differences, 4 overlapping dates; rough):\n' + RL.round(3).to_string(index=False))
    print('offshore interface and the 0-10 km depth bin: NOT interpreted (sigma x%.2f)' % I['off_infl'])


# ======================================================================== figures
def coast_xy():
    c = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv'); return [S0.to_xy(g.lat.values, g.lon.values) for _, g in c.groupby('seg')]


def fig_phi_map(I, nd, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8)); geo = I['geo']
    im = ax.tripcolor(nd.x, nd.y, geo['tri'], nd.phi, shading='gouraud', cmap='viridis', vmin=0, vmax=1)
    off = nd.offshore.values; ax.tripcolor(nd.x, nd.y, geo['tri'], np.where(off, 1.0, np.nan), shading='flat', cmap='Greys', vmin=0, vmax=3, alpha=0.6)
    for cx, cy in coast_xy():
        ax.plot(cx, cy, color='0.3', lw=0.8)
    ax.plot([S0.FX0, S0.FX1], [0, 0], 'r-', lw=2); g = I['gr']; nr = g['sta_set'] == 'near'
    ax.plot(g['sta_x'][nr], g['sta_y'][nr], 'k^', ms=4, mfc='w')
    ax.set_xlim(-60, 110); ax.set_ylim(-85, 95); ax.set_aspect('equal'); ax.set_xlabel('x along strike (km)'); ax.set_ylabel('y (km, + NNW)')
    plt.colorbar(im, ax=ax, shrink=0.7, label='coupling phi0 (2008-2021)'); ax.set_title('S3 coupling state; grey = offshore, not interpreted', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_stress(LD, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2)); g = LD[LD.x_km == 20]
    for m, h in g.groupby('model'):
        h = h.sort_values('r_below_interface_km'); ax.plot(h.r_below_interface_km, h.sigma_xy_kPa_yr, 'o-', ms=4, label=m)
    ax.axhline(0, color='0.6', lw=0.6); ax.set_xlabel('distance below the interface on the Ferndale plane (km), x = 20 km')
    ax.set_ylabel('shear-stress rate sigma_xy (kPa/yr; < 0 = LL loading)'); ax.legend(fontsize=7)
    ax.set_title('S3 P3: slab-fault loading rate from the coupling state', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_lines(RLn, d0, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4)); ax.hist(RLn.dchi2, bins=30, color='0.6', label=f'{len(RLn)} random boundaries')
    ax.axvline(d0, color='r', lw=2, label='Ferndale line'); ax.set_xlabel('delta-chi2 (two-region vs uniform)'); ax.legend(fontsize=8)
    ax.set_title('S3 random-boundary null on the data', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_synth(R, S, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8)); n = R[~R.noise_free]; ts = list(TRUTHS)
    for i, rho in enumerate(RHOS):
        for j, t in enumerate(ts):
            g = n[(n.truth == t) & (n.rho == rho)]
            ax[0].boxplot(g.dphi_NS, positions=[j + (i - 1) * 0.25], widths=0.2, showfliers=False)
        ax[0].plot([], [])
    for j, t in enumerate(ts):
        ax[0].plot(j, TRUTHS[t]['dN'], 'r_', ms=18, mew=2)
    ax[0].set_xticks(range(len(ts))); ax[0].set_xticklabels(ts, rotation=20, fontsize=7); ax[0].set_ylabel('recovered dphi_N-S')
    ax[0].set_title('depth-profile + dphi_N-S (boxes: rho 0.35 / 0.5 / 0.7; red: injected)', fontsize=9)
    for t, col in zip(ts, plt.cm.tab10.colors):
        g = n[(n.truth == t) & (n.rho == RHO_MAIN)]; ax[1].hist(g.dchi2_H1, bins=30, histtype='step', color=col, label=t, density=True)
    thr = S[(S.truth == 'null_profile') & (S.rho == RHO_MAIN)].dchi2_null95.values[0]
    ax[1].axvline(thr, color='k', ls='--', label='95 % of the null'); ax[1].set_xlabel('delta-chi2 (profile vs profile + dphi_N-S)')
    ax[1].set_xscale('symlog'); ax[1].legend(fontsize=6); ax[1].set_title(f'detection, rho {RHO_MAIN}', fontsize=9)
    for t, col in zip(ts, plt.cm.tab10.colors):
        g = n[(n.truth == t) & (n.rho == RHO_MAIN)]
        ax[2].hist(g.scan_best_y0, bins=np.arange(-32.5, 33, 5), histtype='step', color=col, label=t, lw=1.5)
    ax[2].set_xlabel('best boundary position y0 (km)'); ax[2].set_title('boundary-position scan', fontsize=9); ax[2].legend(fontsize=6)
    fig.suptitle('S3 synthetic recovery: N/S coupling contrast on top of a shared depth profile (same code and noise as the data fit)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_scan(SC, thr, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.plot(SC.y0, SC.dchi2, 'o-', ms=4)
    ax.axhline(thr, ls=':', color='k', label='95 % of the max-over-scan synthetic null'); ax.axvline(0, color='r', lw=1, label='Ferndale line')
    ax.set_xlabel('N/S boundary position y0 (km, + NNW)'); ax.set_ylabel('delta-chi2 vs the shared depth profile'); ax.legend(fontsize=7)
    ax.set_title('S3 boundary-position scan, depth-profile + dphi_N-S model', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_triangles(TR, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); tris = list(TRIANGLES)
    for a, q in zip(ax, ('shear_exy', 'areal')):
        g = TR[TR.quantity == q].set_index('triangle').reindex(tris); x = np.arange(len(tris))
        a.errorbar(x - 0.1, g.observed, yerr=g.sig_obs, fmt='ko', label='observed')
        a.errorbar(x + 0.1, g.predicted, yerr=g.sig_pred, fmt='s', color='#D55E00', ms=4, label='predicted (H1 model, all terms)')
        a.plot(x + 0.1, g.contrib_coupling, 'x', color='#009E73', ms=7, label='coupling part')
        a.axhline(0, color='0.6', lw=0.6); a.set_xticks(x); a.set_xticklabels([f'{t}\n({TRIANGLES[t]})' for t in tris], fontsize=6)
        a.set_ylabel(f'{q} (nstrain/yr)'); a.legend(fontsize=7)
    fig.suptitle('S3 P1: strain rate on the triangles across the trace, observed vs predicted (+ e_xy = RL sense in the upper plate)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_variants(Fi, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lab = [f'{r.span} tau{r.tau:g} rho{r.rho:g} R{r.radius:g} {r.swarm} {r.coverage} q:{r.q2014} dpsi{r.dpsi:g} {r["drop"]}' for _, r in Fi.iterrows()]
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(Fi) + 1.5)); y = np.arange(len(Fi))
    ax.errorbar(Fi.dphi_NS, y, xerr=Fi.dphi_NS_sig, fmt='o', ms=3, color='#0072B2'); ax.axvline(0, color='0.5', lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=5); ax.invert_yaxis(); ax.set_xlabel('dphi_N-S (depth-profile model)')
    ax.set_title('S3: N/S coupling contrast across variants (first row = main)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='synth', choices=['calib', 'synth', 'real', 'all'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--procs', type=int, default=6); ap.add_argument('--nreal', type=int, default=200)
    ap.add_argument('--fake-data', action='store_true'); a = ap.parse_args(); a.procs = min(a.procs, 6)
    if a.smoke:
        a.nreal = min(a.nreal, 12)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True); t00 = time.time()
    I = load_inputs(a); CTX['I'] = I
    SM = swarm_moments(); CTX['swarm_rate'] = dict(zip(SM.patch, SM.rate_mm_yr))
    print(f'S3 inputs loaded ({time.time() - t00:.0f} s); convergence {CONV}; S1 q2014 amplitude by tau {I["amp_tau"]}', flush=True)
    fake = forward_velocity(I, truth_field(I, TRUTHS['dN+0.5'])) if a.fake_data else None
    if a.stage in ('calib', 'all'):
        calib_stage(I, a, out, fake)
    CTX['s_add'], CTX['s_add_src'] = load_sadd(out, OUT0 if (a.smoke and not a.fake_data) else None)
    if CTX['s_add_src'] is None:
        print(f'WARNING: no s3_sigma_add.json: default sigma_add {SADD_DEFAULT} (run --stage calib first for production)', flush=True)
    if a.stage in ('synth', 'all'):
        synth_stage(I, a, out, sfx)
    if a.stage in ('real', 'all'):
        real_stage(I, a, out, sfx)
    print('saved', out, f'({time.time() - t00:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

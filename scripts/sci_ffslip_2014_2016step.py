#!/usr/bin/env python
"""(2026-12-03, coordinator after the T2 review) Decisive 2014-2016 test: is the 2014-16 eastward velocity change near the Ferndale
fault plus its reversal after 2016-12 explained by viscoelastic relaxation of the 2014 M6.8 and the 2016 M6.6 alone (A), or does
it need an interface coupling-change step at 2016-12-08 (B), and a 2014-15 local term (C)? FIRST LOOK, not reviewed.

DATA: near-set stations <= 100 km from the Ferndale trace, S1 yearly window velocities k2..k12 (2010-06-20..2021-06-20), E and N,
  'Materna-style' = S1 velocities (far-station common mode removed) with the S1 distant-quake log postseismic (q2010, q2014, q2016,
  tau 300 d, S1 amplitudes) ADDED BACK (as scripts/fig_materna_epochs.py; the q2010 remainder is <= 0.05 mm/yr after 2013). The
  2016 M6.6 coseismic step stays removed (S1 pattern step); its postseismic is modelled. Windows k2-k4 (2010-13) carry no 2014/2016
  signal and pin each station's velocity. Stations need all of k2-k4 and >= 3 windows in k5-k12. sigma = S1 sig_v (diagonal).
MODEL for window velocity of station s, component c, window k:
  v = vel_sc (free) + T_kc (free per-window translation, k3..k12; k2 = reference; variant without) + A68 R68 + A66 R66 [+ step] [+ k6]
  R68: 2014 M6.8 relaxation (scripts/sci_ffslip_2014_visco.py runs: Burgers steady 1e19 or 1e19.5 (transient eta/10), Maxwell 1e19),
       unit = USGS Mww M0; A68 free (see review fixes; first version: grid 0.5..1.0).
  R66: 2016-12-08 M6.6 relaxation, same rheology, own PSGRN/PSCMP runs (source depths 3-17 km, 0-700 km): USGS Mww us20007z6r
       M0 1.11e19 N m (Mw 6.63), plane 95/81/-158, hypocentre 40.4535 N 126.1936 W, W&C rectangle 34.7 x 10.7 km centred at 10 km
       (between the hypocentre 8.45 km and the Mww centroid 11.5 km). A66 FIXED at its coseismic-consistent factor (S1 fitted
       M6.6 coseismic step, 0.84 x S0 pattern, vs the PSCMP t = 0 field at the USGS moment; least squares over near stations).
  Both relaxation fields get the S1-style common mode of the predicted field removed (sci_ffslip_2014_visco.cme_windows logic).
  (B) + coupling-change step at 2016-12-08 (window k8 gets the fraction 0.53 of the window after the step, k9.. full): uniform
      forward (c1) slip-rate change on (i) the south near-fault interface c_near, (ii) the north near-fault interface b_near (S5 /
      sci_ffslip_hist NEAR_BOX, onshore), (iii) a Materna/Roy-type patch (S0 interface triangles within 50 km of 40.3 N 123.2 W;
      23-35 km deep in S0; the mesh ends ~10 km east of the centre). One amplitude each (mm/yr of slip-rate change, + = coupling decrease), any sign.
  (C) B + the 2014-15 local term: the S5 k6 slip-rate field's surface pattern (s5_fields.npz m6 through sci_ffslip_hist.Param),
      window k6 only, one amplitude.
  chi2 and AIC (= chi2 + 2 x number of free parameters) for A, B (and each single step pattern), C.
NULL: the same step at every other Jun-20 / Dec-20 edge 2013-06-20 .. 2020-06-20 (2016-12-20 excluded): delta chi2 (A - B).
SYNTHETIC RECOVERY: data = fitted model A (best rheology) + Gaussian noise (sigma x sqrt(chi2_A / dof)); cases (1) relaxation only,
  (2) + a Materna-patch step, (3) + a c_near step, each scaled to a 2.5 mm/yr largest horizontal surface change at the stations;
  NSYN realisations; detection = delta chi2 (A - B) above the 95th percentile of case (1); recovered step amplitudes.
REVIEW FIXES (Fable, 2026-12-03; first look): (1) M6.8 amplitude free (continuous column) as the main fit, plus a grid 0..1 and the
  value at 0.5 (s2014_2016step_a68.csv, _a68_profile.csv); (2) the 2014-15 local term from a split-half test: a k6-only pattern on
  a 6-pattern interface basis (c_near and b_near split at 20 km depth, the Materna patch, the 2014 Fortuna swarm patch s1) fitted on
  half the stations (alternating by distance from the trace), tested on the other half, both directions (s2014_2016step_splithalf.csv;
  the S5-k6 pattern of C is circular); (3) ring medians of Materna-style yearly velocity changes (each station minus its 2010-13
  mean) for near-set rings 0-30 / 30-100 / 100-200 / 200-400 km and far-set rings (raw, frame drift not removed) plus the S1 CME
  window rates (s2014_2016step_rings*.csv, figures/ffslip_2014_rings.png); (4) a ramp 2016-12-08 -> 2018-06-20 as an alternative
  to the step (variants Bramp, Bramp_mat); (5) wording: a step concentrated on a patch near 40.3N 123.2W of the reported size would
  show as a gradient across our network and is not seen; a broad change over >= 100 km cannot be tested with the near stations once
  per-window translations are free.
Outputs: data/sci/ferndale_slip/s2014_2016step_{fits,a68,a68_profile,splithalf,null,synthetic,patterns,rings,rings_epochs}.csv, _summary.json,
  figures/ffslip_2014_2016step.png. PSGRN/PSCMP runs: data/sci/ferndale_slip/visco_runs/{grn,cmp}_q16*/ (not synced).
Usage: python scripts/sci_ffslip_2014_2016step.py --stage {grn,cmp,fit,rings,all} [--procs 3] [--nsyn 300]
Rules: nice -n 10, OMP_NUM_THREADS=1, <= 3 concurrent PSGRN/PSCMP processes."""
import argparse
import json
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_2014_visco as V                                        # noqa: E402  (our T2 script)

D = V.D
OUT = f'{D}/s2014_2016step'
T16 = pd.Timestamp('2016-12-08 14:49:46')                                # UTC, ComCat us20007z6r
SRC16 = dict(id='us20007z6r', lat=40.4535, lon=-126.1936, z_hypo_km=8.45, z_centre_km=10.0, M0=1.11e19, strike=95.0, dip=81.0,
             rake=-158.0, ref='USGS ComCat us20007z6r W-phase Mww (fetched 2026-12-03); W&C 1994 strike-slip L, W')
SRC16['Mw'] = 2.0 / 3.0 * (np.log10(SRC16['M0']) - 9.1)
SRC16['L_km'] = 10 ** (-2.57 + 0.62 * SRC16['Mw'])
SRC16['W_km'] = 10 ** (-0.76 + 0.27 * SRC16['Mw'])
GRID16 = dict(NR=141, R1=0.0, R2=700.0, RRATIO=10.0, NZS=8, ZS1=3.0, ZS2=17.0)
RHEO = [('B', 19.0), ('B', 19.5), ('M', 19.0)]
A68_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 3)       # review fix 1: down to 0 (and a free continuous amplitude)
RAMP = (pd.Timestamp('2016-12-08'), pd.Timestamp('2018-06-20'))   # review fix 4: gradual 2017-18 slowdown
KWIN = list(range(2, 13))
STEP_DATE = pd.Timestamp('2016-12-08')
NET_RADIUS = 100.0
MATERNA = (40.3, -123.2, 50.0)   # lat, lon, radius km (50 km: Materna/R&J-size patch; 2.5 mm/yr surface needs ~18 mm/yr slip change)
NULL_DATES = [pd.Timestamp(f'{y}-{md}') for y in range(2013, 2021) for md in ('06-20', '12-20')
              if pd.Timestamp('2013-06-20') <= pd.Timestamp(f'{y}-{md}') <= pd.Timestamp('2020-06-20')
              and pd.Timestamp(f'{y}-{md}') != pd.Timestamp('2016-12-20')]
SYN_SIZE = 2.5                                                           # mm/yr, largest horizontal surface change (Materna size)


# ---------------- PSGRN / PSCMP for the 2016 M6.6 ----------------
def run16(m, le):
    return f'grn_q16{m}_e{le:.1f}'


def stage_grn(a):
    jobs = [(V.write_psgrn(m, 10 ** le, grid=GRID16, name=run16(m, le)), 'psgrn2008a') for m, le in RHEO]
    V.run_jobs(jobs, a.procs)


def stage_cmp(a):
    S = V.stations()
    jobs = []
    for m, le in RHEO:
        g = f'{V.RUNS}/{run16(m, le)}/'
        if 'End of computations' not in open(g + 'psgrn.log', errors='ignore').read():
            print('PSGRN not finished:', g, flush=True); continue
        jobs.append((V.write_pscmp(g, m, 10 ** le, False, S, src=SRC16), 'pscmp2008a'))
    V.run_jobs(jobs, a.procs)


# ---------------- relaxation predictions ----------------
class Relax:
    """u(t) - u(0) (mm) at all stations from one PSCMP run; t in days after the quake; beyond the 7-yr window: linear
    extrapolation of the last 2 yr (only reached by the far-station common-mode fit)"""
    def __init__(self, d, nsta):
        from scipy.interpolate import PchipInterpolator
        t, U, _ = V.read_ts(d, nsta)
        self.t, self.U0 = t, U[0] * 1e3
        self.f = PchipInterpolator(t, (U - U[0]) * 1e3, axis=0, extrapolate=False)

    def u(self, td):
        td = np.atleast_1d(np.asarray(td, float)); out = np.zeros((len(td), self.U0.shape[0], 3))
        ins = (td > 0) & (td <= self.t[-1]); out[ins] = self.f(td[ins])
        bey = td > self.t[-1]
        if bey.any():
            te = self.t[-1]; ua = self.f(np.array([te - 730.0]))[0]; ub = self.f(np.array([te]))[0]
            out[bey] = ub + ((ub - ua) / 730.0)[None] * (td[bey] - te)[:, None, None]
        return out


def cme_windows(ufun, FD, W, t_quake):
    """S1-style common mode of a predicted field (same logic as sci_ffslip_2014_visco.cme_windows, any quake date)"""
    import warnings
    mq = FD['mjd_quake'] + (t_quake - V.T_QUAKE).total_seconds() / 86400.0
    grid = np.arange(FD['d0'], FD['d1'])
    u = ufun(grid + 0.5 - mq)
    R = np.full((len(grid), len(FD['st']), 3), np.nan); west = np.zeros(len(FD['st']), bool)
    for j, (i, mm, G, Gp, wst) in enumerate(FD['st']):
        Y = u[(mm - grid[0]).astype(int), i, :]
        R[(mm - grid[0]).astype(int), j, :] = Y - G @ (Gp @ Y); west[j] = wst
    c = np.full((len(grid), 3), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for k, sel in ((0, np.ones_like(west)), (1, np.ones_like(west)), (2, west)):
            n = np.isfinite(R[:, sel, k]).sum(1); c[:, k] = np.nanmedian(R[:, sel, k], axis=1); c[n < 8, k] = np.nan
    out = np.full((len(W), 3), np.nan)
    for k, w in W.iterrows():
        a_ = (w.t0 - V.T_QUAKE).total_seconds() / 86400.0 + FD['mjd_quake'] - grid[0]
        b_ = (w.t1 - V.T_QUAKE).total_seconds() / 86400.0 + FD['mjd_quake'] - grid[0]
        ia = np.clip(np.arange(int(a_) - 5, int(a_) + 6), 0, len(grid) - 1); ib = np.clip(np.arange(int(b_) - 5, int(b_) + 6), 0, len(grid) - 1)
        out[k] = (np.nanmean(c[ib], 0) - np.nanmean(c[ia], 0)) / w.L_yr
    return out


def window_vel(ufun, W, t_quake):
    """mean velocity per window (nwin, nsta, 3), mm/yr"""
    out = []
    for _, w in W.iterrows():
        a_, b_ = (w.t0 - t_quake).total_seconds() / 86400.0, (w.t1 - t_quake).total_seconds() / 86400.0
        u = ufun([a_, b_]); out.append((u[1] - u[0]) / w.L_yr)
    return np.array(out)


def relaxation_fields(S, W):
    """dict (m, le) -> (R68, R66) CME-removed window velocities (nwin, nsta, 3) per unit USGS moment; plus coseismic fields"""
    FD = V.far_designs(S)
    PR = V.Pred(S)
    out = {}
    for m, le in RHEO:
        eta = 10 ** le
        f68 = lambda td, m=m, eta=eta: PR.u(m, eta, td, extend=True)        # noqa: E731
        R68 = window_vel(f68, W, V.T_QUAKE) - cme_windows(f68, FD, W, V.T_QUAKE)[:, None, :]
        r16 = Relax(f'{V.RUNS}/cmp_{run16(m, le)[4:]}/', len(S))
        R66 = window_vel(r16.u, W, T16) - cme_windows(r16.u, FD, W, T16)[:, None, :]
        out[(m, le)] = (R68, R66, r16.U0)
    return out


def coseismic_factor(S, co16):
    """S1 2016 coseismic step (0.84 x S0 pattern) vs the PSCMP t = 0 field at the USGS moment: least-squares factor, near
    stations, E and N; and the same for 2014 (S1 free per-station steps vs PSCMP)"""
    AM = json.load(open(f'{D}/s1_network_amplitudes.json'))['amplitudes']['step_q2016']
    P0 = pd.read_csv(f'{D}/s0_quake_patterns.csv')
    p = P0[P0.quake == 'q2016'].set_index('sta')[['pe', 'pn']] * AM
    co = pd.DataFrame(co16[:, :2], columns=['pe', 'pn'], index=S.sta)
    j = p.join(co.add_suffix('_ps'), how='inner'); j = j[j.index.isin(S.sta[(S.set == 'near').values])]
    obs = np.r_[j.pe, j.pn]; prd = np.r_[j.pe_ps, j.pn_ps]
    f16 = float(obs @ prd / (prd @ prd))
    T = pd.read_csv(f'{D}/s1_station_terms.csv')[['sta', 'comp', 'step_56727_q2014']].dropna()
    T = T.pivot(index='sta', columns='comp', values='step_56727_q2014')
    t, U, _ = V.read_ts(f'{V.RUNS}/cmp_M_e19.0/', len(S))
    c14 = pd.DataFrame(U[0][:, :2] * 1e3, columns=['pe', 'pn'], index=S.sta)
    j = T.join(c14, how='inner'); j = j[j.index.isin(S.sta[(S.set == 'near').values])]
    obs = np.r_[j.E, j.N]; prd = np.r_[j.pe, j.pn]
    return f16, float(obs @ prd / (prd @ prd))


# ---------------- interface patterns ----------------
def interface_patterns(S):
    """unit (1 mm/yr forward c1 slip-rate change) surface velocity patterns (nsta, 3) for c_near, b_near, Materna patch, and the
    S5 k6 field pattern; index aligned with S"""
    import sci_ffslip_hist as H
    import sci_ffslip_s0_geometry as S0
    geo, gr = H.load_s0()
    fx, fy, fz, fA = H.tri_geom(geo['ftris'])
    surf = geo['surf'].astype(str)[geo['parent']]
    off = np.asarray(S0.node_map(geo, 1) @ geo['node_offshore'].astype(float)).ravel() > 0.5
    x0, x1, y0, y1 = H.NEAR_BOX
    near = (fx >= x0) & (fx <= x1) & (fy >= y0) & (fy <= y1) & ~off
    mx, my = S0.to_xy(MATERNA[0], MATERNA[1])
    masks = {'c_near': near & (surf == 'c'), 'b_near': near & (surf == 'b'), 'materna': np.hypot(fx - mx, fy - my) <= MATERNA[2],
             'c_near_shallow': near & (surf == 'c') & (fz < 20), 'c_near_deep': near & (surf == 'c') & (fz >= 20),
             'b_near_shallow': near & (surf == 'b') & (fz < 20), 'b_near_deep': near & (surf == 'b') & (fz >= 20),
             'broad_bc': ~off & (fz >= 10) & (fz <= 35), 'broad_b': ~off & (fz >= 10) & (fz <= 35) & (surf == 'b'),
             'broad_c': ~off & (fz >= 10) & (fz <= 35) & (surf == 'c')}
    Gi = gr['G_int'][:, :, :, list(gr['int_comps'].astype(str)).index('c1')].astype(float)
    pos = {s: i for i, s in enumerate(gr['sta'])}
    idx = np.array([pos.get(s, -1) for s in S.sta])
    out, info = {}, {}
    for nm, mk in masks.items():
        g = Gi[:, :, mk].sum(2)
        out[nm] = np.where(idx[:, None] >= 0, g[np.clip(idx, 0, None)], np.nan)
        info[nm] = dict(n_tri=int(mk.sum()), area_km2=float(fA[mk].sum()), depth_min=float(fz[mk].min()), depth_max=float(fz[mk].max()))
    g1 = gr['G_s1'][:, :, 0, list(gr['fault_comps'].astype(str)).index('ll')].astype(float)    # 2014 Fortuna swarm patch, LL
    out['s1_patch'] = np.where(idx[:, None] >= 0, g1[np.clip(idx, 0, None)], np.nan)
    info['s1_patch'] = dict(source='S0 swarm patch s1 (Fortuna 2014), left-lateral, 1 mm/yr')
    P = H.Param(geo, gr, 1)
    m6 = np.load(f'{D}/s5_fields.npz')['m6']
    g6 = np.einsum('skp,p->sk', P.G, m6)
    out['s5_k6'] = np.where(idx[:, None] >= 0, g6[np.clip(idx, 0, None)], np.nan)
    info['s5_k6'] = dict(source='s5_fields.npz m6 (S5 k6 2014-06..2015-06 slip-rate change field) x S0 Green functions')
    return out, info


# ---------------- data ----------------
def load_data(S, W, radius=None):
    T = pd.read_csv(f'{D}/s1_window_velocities.csv')
    T = T[(T.set == 'near') & T.coverage.eq('ok') & T.v.notna() & T.comp.isin(['E', 'N']) & T.k.isin(KWIN)].copy()
    Pq = pd.read_csv(f'{D}/s1_post_unit_rates.csv.gz'); Pq = Pq[Pq.tau_d == 300.0]
    for c in 'EN':
        add = (Pq.amp * Pq[f'unit_{c}']).groupby([Pq.sta, Pq.k]).sum()
        m = T.comp == c
        T.loc[m, 'v'] = T.v[m] + [add.get((s, k), 0.0) for s, k in zip(T.sta[m], T.k[m])]
    dtr = S.set_index('sta').dtr
    T = T[T.sta.map(dtr) <= (NET_RADIUS if radius is None else radius)]
    ok = []
    for s, g in T.groupby('sta'):
        for c in 'EN':
            ks = set(g[g.comp == c].k)
            if set(EPOCH_T2) <= ks and len(ks & set(range(5, 13))) >= 3:
                ok.append((s, c))
    T = T.set_index(['sta', 'comp']).loc[ok].reset_index()
    return T[['sta', 'comp', 'k', 'v', 'sig_v']].reset_index(drop=True)


EPOCH_T2 = [2, 3, 4]


def step_fraction(W, date):
    """fraction of each window after the date (0 before, 1 after)"""
    return np.array([np.clip((w.t1 - date).total_seconds() / (w.t1 - w.t0).total_seconds(), 0, 1) for _, w in W.iterrows()])


# ---------------- fitting ----------------
class Fitter:
    """weighted least squares with nuisance columns (station velocity per sta/comp, translation per window/comp k3..k12)"""
    def __init__(self, T, S, translation=True):
        self.T, self.w = T, 1.0 / T.sig_v.values
        self.pos = {s: i for i, s in enumerate(S.sta)}
        self.si = np.array([self.pos[s] for s in T.sta]); self.ci = np.where(T.comp == 'E', 0, 1); self.k = T.k.values
        sc = pd.factorize(T.sta + '_' + T.comp)[0]
        Xn = np.zeros((len(T), sc.max() + 1)); Xn[np.arange(len(T)), sc] = 1
        cols = []
        for k in (KWIN[1:] if translation else []):
            for c in (0, 1):
                cols.append(((self.k == k) & (self.ci == c)).astype(float))
        self.Xn = np.column_stack([Xn] + cols); self.nn = self.Xn.shape[1]

    def col(self, F, wins=None):
        """data column from a field (nwin, nsta, 3) or a pattern (nsta, 3) x per-window factor wins (nwin,)"""
        if F.ndim == 3:
            return F[self.k, self.si, self.ci]
        return F[self.si, self.ci] * wins[self.k]

    def fit(self, y, X=None):
        A = self.Xn if X is None else np.column_stack([self.Xn, X])
        Aw = A * self.w[:, None]; yw = y * self.w
        b, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        r = yw - Aw @ b
        return float(r @ r), b[self.nn:], A @ b


def ramp_fraction(W, t0, t1):
    """window mean of a ramp 0 (before t0) -> 1 (after t1), linear in between (daily average)"""
    out = []
    for _, w in W.iterrows():
        d = pd.date_range(w.t0, w.t1, freq='D')
        out.append(np.mean(np.clip((d - t0).total_seconds() / (t1 - t0).total_seconds(), 0, 1)))
    return np.array(out)


def model_columns(F, W, pats, step_date, which, shape='step', ramp=None):
    f = step_fraction(W, step_date) if shape == 'step' else ramp_fraction(W, *(ramp or RAMP))
    X, names = [], []
    for nm in which:
        X.append(F.col(pats[nm], f)); names.append(f'{shape}_{nm}')
    return X, names


VARIANTS = {'A': ([], 'step', False), 'B_c': (['c_near'], 'step', False), 'B_b': (['b_near'], 'step', False),
            'B_mat': (['materna'], 'step', False), 'B': (['c_near', 'b_near', 'materna'], 'step', False),
            'C': (['c_near', 'b_near', 'materna'], 'step', True),
            'Bramp_mat': (['materna'], 'ramp', False), 'Bramp': (['c_near', 'b_near', 'materna'], 'ramp', False),
            'D_step': (['broad_bc'], 'step', False), 'D2_step': (['broad_b', 'broad_c'], 'step', False),
            'D_ramp': (['broad_bc'], 'ramp', False), 'D2_ramp': (['broad_b', 'broad_c'], 'ramp', False)}


def fit_all(F, T, W, fields, pats, f66, step_date=STEP_DATE, y=None, a68_mode='free', variants=None, k6pat='s5_k6', ramp=None):
    """rows per rheology x variant. a68_mode: 'free' (continuous, free column), 'grid' (A68_GRID, best), or a number (fixed)"""
    y = T.v.values if y is None else y
    rows = []
    k6 = (np.arange(len(W)) == 6).astype(float)
    for (m, le), (R68, R66, _) in fields.items():
        c68, c66 = F.col(R68), F.col(R66)
        for vn, (which, shape, with_k6) in (variants or VARIANTS).items():
            X, names = model_columns(F, W, pats, step_date, which, shape, ramp)
            if with_k6:
                X.append(F.col(pats[k6pat], k6)); names.append(f'k6_{k6pat}')
            if a68_mode == 'free':
                chi, b, _ = F.fit(y - f66 * c66, np.column_stack(X + [c68]))
                a68, b = float(b[-1]), b[:-1]; extra = 1
            else:
                best = None
                for a68 in (A68_GRID if a68_mode == 'grid' else [float(a68_mode)]):
                    chi, b, _ = F.fit(y - a68 * c68 - f66 * c66, np.column_stack(X) if X else None)
                    if best is None or chi < best[0]:
                        best = (chi, a68, b)
                chi, a68, b = best; extra = 1 if a68_mode == 'grid' else 0
            npar = F.nn + len(names) + extra
            rows.append(dict(model=m, log10_eta=le, variant=vn, a68_mode=str(a68_mode), chi2=chi, n=len(y), npar=npar,
                             aic=chi + 2 * npar, A68=a68, A66=f66, **{nm: float(v) for nm, v in zip(names, b)}))
    return rows


def add_deltas(R):
    base = R[R.variant == 'A'].set_index(['model', 'log10_eta'])
    R['dchi2_vs_A'] = [base.loc[(m, le), 'chi2'] - c for m, le, c in zip(R.model, R.log10_eta, R.chi2)]
    R['daic_vs_A'] = [base.loc[(m, le), 'aic'] - c for m, le, c in zip(R.model, R.log10_eta, R.aic)]
    return R


def split_half(T, S, W, fields, pats, f66):
    """review fix 2: the 2014-15 (k6) local pattern from half of the stations (k6-only term on a 6-pattern interface basis, M6.8
    amplitude free), tested on the other half (one free amplitude, and amplitude fixed at 1); both directions"""
    st = T.drop_duplicates('sta').assign(dtr=lambda x: x.sta.map(S.set_index('sta').dtr)).sort_values('dtr').sta.tolist()
    halves = {'H1': st[0::2], 'H2': st[1::2]}
    basis = ['c_near_shallow', 'c_near_deep', 'b_near_shallow', 'b_near_deep', 'materna', 's1_patch']
    k6 = (np.arange(len(W)) == 6).astype(float)
    rows = []
    for (m, le), (R68, R66, _) in fields.items():
        for h_fit, h_test in (('H1', 'H2'), ('H2', 'H1')):
            Tf = T[T.sta.isin(halves[h_fit])].reset_index(drop=True); Ff = Fitter(Tf, S)
            X = [Ff.col(pats[b], k6) for b in basis] + [Ff.col(R68)]
            _, b, _ = Ff.fit(Tf.v.values - f66 * Ff.col(R66), np.column_stack(X))
            pat = sum(c * pats[nm] for c, nm in zip(b[:len(basis)], basis))
            Tt = T[T.sta.isin(halves[h_test])].reset_index(drop=True); Ft = Fitter(Tt, S)
            yt = Tt.v.values - f66 * Ft.col(R66)
            c0, b0, _ = Ft.fit(yt, Ft.col(R68)[:, None])
            c1, b1, _ = Ft.fit(yt, np.column_stack([Ft.col(pat, k6), Ft.col(R68)]))
            c_fix, _, _ = Ft.fit(yt - Ft.col(pat, k6), Ft.col(R68)[:, None])
            hz = np.hypot(pat[:, 0], pat[:, 1]); tst = np.array([Ft.pos[s_] for s_ in halves[h_test]])
            rows.append(dict(model=m, log10_eta=le, fit_half=h_fit, test_half=h_test, n_fit_sta=len(halves[h_fit]),
                             n_test_sta=len(halves[h_test]), **{f'coef_{nm}': float(c) for nm, c in zip(basis, b)},
                             A68_fit_half=float(b[-1]), test_chi2_without=c0, test_chi2_free_amp=c1, test_amp=float(b1[0]),
                             test_dchi2_free=c0 - c1, test_dchi2_fixed1=c0 - c_fix, A68_test_without=float(b0[0]),
                             max_pattern_test_mm_yr=float(np.nanmax(hz[tst]))))
    return pd.DataFrame(rows), halves


# ---------------- main ----------------
def stage_fit(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pd.set_option('display.width', 250)
    S = V.stations(); W = pd.read_csv(f'{D}/s1_windows.csv', parse_dates=['t0', 't1'])
    Xr, RG, EP = rings(S, W, plt)
    seasonal_change(S)
    fields = relaxation_fields(S, W)
    pats, pinfo = interface_patterns(S)
    f16, f14 = coseismic_factor(S, fields[RHEO[0]][2])
    print(f'coseismic-consistent factors (S1 steps / PSCMP at the USGS moment): 2014 {f14:.2f}, 2016 {f16:.2f}', flush=True)
    T = load_data(S, W)
    F = Fitter(T, S)
    n30 = ((S.dtr <= 30) & S.sta.isin(T.sta)).values
    for (m, le), (R68, R66, _) in fields.items():
        print(f'{m} 10^{le}: near-30 km median E per window k5..k12, M6.8 (unit) ' + ' '.join(f'{np.median(R68[k, n30, 0]):.2f}' for k in range(5, 13))
              + f' | M6.6 (x {f16:.2f}) ' + ' '.join(f'{f16 * np.median(R66[k, n30, 0]):.2f}' for k in range(5, 13)), flush=True)
    print(f'data: {T.sta.nunique()} stations, {len(T)} window velocities (E, N), nuisance parameters {F.nn}', flush=True)
    # ---- fix 1: M6.8 amplitude free / grid 0-1 / fixed 0.5 ----
    R = add_deltas(pd.DataFrame(fit_all(F, T, W, fields, pats, f16, a68_mode='free'))); R['translation'] = True
    Rg = add_deltas(pd.DataFrame(fit_all(F, T, W, fields, pats, f16, a68_mode='grid'))); Rg['translation'] = True
    R5 = add_deltas(pd.DataFrame(fit_all(F, T, W, fields, pats, f16, a68_mode=0.5))); R5['translation'] = True
    Fn = Fitter(T, S, translation=False)
    Rn = add_deltas(pd.DataFrame(fit_all(Fn, T, W, fields, pats, f16, a68_mode='free'))); Rn['translation'] = False
    ALL = pd.concat([R, Rg, R5, Rn], ignore_index=True); ALL.to_csv(f'{OUT}_fits.csv', index=False)
    key = ['model', 'log10_eta', 'variant']
    AM = R[key + ['A68', 'chi2']].rename(columns={'A68': 'A68_free', 'chi2': 'chi2_free'}).merge(
        Rg[key + ['A68', 'chi2']].rename(columns={'A68': 'A68_grid', 'chi2': 'chi2_grid'}), on=key).merge(
        R5[key + ['chi2']].rename(columns={'chi2': 'chi2_A68_0.5'}), on=key)
    AM['dchi2_0.5_minus_free'] = AM['chi2_A68_0.5'] - AM.chi2_free
    prof = []
    for (m, le) in fields:
        for a68 in A68_GRID:
            r = fit_all(F, T, W, {(m, le): fields[(m, le)]}, pats, f16, a68_mode=a68, variants={'A': VARIANTS['A']})[0]
            prof.append(dict(model=m, log10_eta=le, A68=a68, chi2_A=r['chi2']))
    PF = pd.DataFrame(prof)
    AM.to_csv(f'{OUT}_a68.csv', index=False); PF.to_csv(f'{OUT}_a68_profile.csv', index=False)
    print('M6.8 amplitude (fix 1):'); print(AM.round(3).to_string(), flush=True)
    print('fits (A68 free, per-window translation):'); print(R.round(3).to_string(), flush=True)
    print('no per-window translation:'); print(Rn[key + ['chi2', 'A68', 'dchi2_vs_A', 'daic_vs_A', 'step_materna']].round(3).to_string(), flush=True)
    # ---- network to 200 km (the rings show no plateau / stop at 100-200 km): the per-window translation is then pinned by
    # stations outside the signal, so a broad 0-100 km change becomes testable ----
    T2_ = load_data(S, W, radius=200.0); F2_ = Fitter(T2_, S)
    R2 = add_deltas(pd.DataFrame(fit_all(F2_, T2_, W, fields, pats, f16))); R2['translation'] = True; R2['radius_km'] = 200.0
    R2.to_csv(f'{OUT}_fits_r200.csv', index=False)
    print(f'network to 200 km: {T2_.sta.nunique()} stations, {len(T2_)} data')
    amp_cols = [c for c in R2.columns if c.startswith(('step_', 'ramp_'))]
    print(R2[key + ['chi2', 'A68', 'dchi2_vs_A', 'daic_vs_A'] + amp_cols].round(3).to_string(), flush=True)
    print('broad interface pattern (round 3), 100-km network:'); print(R[R.variant.str.startswith('D')][key + ['chi2', 'A68', 'dchi2_vs_A', 'daic_vs_A']
          + [c for c in R.columns if 'broad' in c]].round(3).to_string(), flush=True)
    # ---- round 3: random-date null at 200 km for the broad step and ramp (ramp length kept: 2016-12-08 -> 2018-06-20) ----
    rlen = RAMP[1] - RAMP[0]
    n2 = []
    for d in NULL_DATES + [STEP_DATE]:
        rr = pd.DataFrame(fit_all(F2_, T2_, W, fields, pats, f16, step_date=d, ramp=(d, d + rlen),
                                  variants={k: VARIANTS[k] for k in ('A', 'D_step', 'D2_step', 'D_ramp', 'D2_ramp', 'B', 'Bramp')}))
        for (m, le), g in rr.groupby(['model', 'log10_eta']):
            ga = g.set_index('variant')
            for vn in ('D_step', 'D2_step', 'D_ramp', 'D2_ramp', 'B', 'Bramp'):
                n2.append(dict(date=d.date(), true_date=d == STEP_DATE, model=m, log10_eta=le, variant=vn,
                               dchi2=ga.loc['A', 'chi2'] - ga.loc[vn, 'chi2'],
                               **{c: ga.loc[vn].get(c, np.nan) for c in amp_cols if 'broad' in c}))
    N2 = pd.DataFrame(n2); N2.to_csv(f'{OUT}_null_r200.csv', index=False)
    for (m, le, vn), g in N2.groupby(['model', 'log10_eta', 'variant']):
        tr = g[g.true_date].dchi2.iloc[0]; oth = g[~g.true_date].dchi2
        print(f'null r200 {m} {le} {vn}: true-date dchi2 {tr:.1f}; others median {oth.median():.1f}, max {oth.max():.1f} '
              f'({g[~g.true_date].date.iloc[int(np.argmax(oth.values))]}); rank {int((oth >= tr).sum()) + 1} of {len(oth) + 1}', flush=True)
    # ---- fix 2: split-half 2014-15 pattern ----
    SH, halves = split_half(T, S, W, fields, pats, f16)
    SH.to_csv(f'{OUT}_splithalf.csv', index=False)
    print('split-half k6 test (fix 2): the 2014-15 term is not reproducible across station halves (one half\'s fit is ill-conditioned)'); print(SH[['model', 'log10_eta', 'fit_half', 'test_half', 'A68_fit_half', 'test_amp', 'test_dchi2_free',
                                                    'test_dchi2_fixed1', 'max_pattern_test_mm_yr']].round(3).to_string(), flush=True)
    # ---- random-date null for the step date (A68 free) ----
    nl = []
    for d in NULL_DATES + [STEP_DATE]:
        Rn_ = pd.DataFrame(fit_all(F, T, W, fields, pats, f16, step_date=d,
                                   variants={k: VARIANTS[k] for k in ('A', 'B', 'B_c', 'B_b', 'B_mat')}))
        for (m, le), g in Rn_.groupby(['model', 'log10_eta']):
            ga = g.set_index('variant')
            for vn in ('B', 'B_c', 'B_b', 'B_mat'):
                nl.append(dict(date=d.date(), true_date=d == STEP_DATE, model=m, log10_eta=le, variant=vn,
                               dchi2=ga.loc['A', 'chi2'] - ga.loc[vn, 'chi2'], **{k: ga.loc[vn].get(k, np.nan) for k in
                                                                                  ('step_c_near', 'step_b_near', 'step_materna')}))
    NL = pd.DataFrame(nl); NL.to_csv(f'{OUT}_null.csv', index=False)
    for (m, le, vn), g in NL.groupby(['model', 'log10_eta', 'variant']):
        tr = g[g.true_date].dchi2.iloc[0]; oth = g[~g.true_date].dchi2
        print(f'null {m} {le} {vn}: true-date dchi2 {tr:.1f}; other dates median {oth.median():.1f}, max {oth.max():.1f}, '
              f'rank {int((oth >= tr).sum())} of {len(oth)} at or above', flush=True)
    # ---- synthetic recovery (best rheology by AIC of A, A68 free) ----
    rb = R[R.variant == 'A'].sort_values('aic').iloc[0]; mb, lb = rb.model, rb.log10_eta
    R68, R66, _ = fields[(mb, lb)]
    yy = T.v.values - rb.A68 * F.col(R68) - f16 * F.col(R66)
    _, _, pred_nuis = F.fit(yy)
    yA = pred_nuis + rb.A68 * F.col(R68) + f16 * F.col(R66)
    scale = np.sqrt(rb.chi2 / (rb.n - rb.npar))
    fstep = step_fraction(W, STEP_DATE)
    rng = np.random.default_rng(20261203)
    syn = []
    stas_used = np.unique(F.si)
    sv = {k: VARIANTS[k] for k in ('A', 'B', 'B_c', 'B_mat')}
    for case, pat in (('relaxation_only', None), ('materna_step', 'materna'), ('c_near_step', 'c_near')):
        amp = 0.0
        if pat is not None:
            hz = np.hypot(pats[pat][stas_used, 0], pats[pat][stas_used, 1]); amp = SYN_SIZE / np.nanmax(hz)
        ytrue = yA + (amp * F.col(pats[pat], fstep) if pat is not None else 0.0)
        for it in range(a.nsyn):
            y = ytrue + rng.standard_normal(len(ytrue)) * T.sig_v.values * scale
            ga = pd.DataFrame(fit_all(F, T, W, {(mb, lb): fields[(mb, lb)]}, pats, f16, y=y, variants=sv)).set_index('variant')
            syn.append(dict(case=case, it=it, true_amp=amp, true_pattern=pat or '', dchi2_B=ga.loc['A', 'chi2'] - ga.loc['B', 'chi2'],
                            dchi2_Bmat=ga.loc['A', 'chi2'] - ga.loc['B_mat', 'chi2'], dchi2_Bc=ga.loc['A', 'chi2'] - ga.loc['B_c', 'chi2'],
                            daic_B=ga.loc['A', 'aic'] - ga.loc['B', 'aic'],
                            **{f'B_{k}': ga.loc['B', f'step_{k}'] for k in ('c_near', 'b_near', 'materna')},
                            Bmat_materna=ga.loc['B_mat', 'step_materna'], Bc_c_near=ga.loc['B_c', 'step_c_near']))
    SY = pd.DataFrame(syn); SY.to_csv(f'{OUT}_synthetic.csv', index=False)
    thr = SY[SY.case == 'relaxation_only'].dchi2_B.quantile(0.95)
    for case, g in SY.groupby('case'):
        print(f'synthetic {case}: true amp {g.true_amp.iloc[0]:.2f} mm/yr slip; dchi2_B median {g.dchi2_B.median():.1f}; detected '
              f'(> relaxation-only 95th pct {thr:.1f}) {np.mean(g.dchi2_B > thr):.2f}; B amplitudes median c {g.B_c_near.median():.2f} '
              f'b {g.B_b_near.median():.2f} mat {g.B_materna.median():.2f}; single-pattern mat {g.Bmat_materna.median():.2f} '
              f'+- {g.Bmat_materna.std():.2f}', flush=True)
    PT = pd.DataFrame({'sta': S.sta, 'set': S.set, 'lon': S.lon, 'lat': S.lat, 'dtr': S.dtr})
    for nm, p_ in pats.items():
        PT[f'{nm}_E'], PT[f'{nm}_N'], PT[f'{nm}_U'] = p_[:, 0], p_[:, 1], p_[:, 2]
    PT.to_csv(f'{OUT}_patterns.csv', index=False)
    real = R[(R.model == mb) & (R.log10_eta == lb)].set_index('variant')
    nb = NL[(NL.model == mb) & (NL.log10_eta == lb) & (NL.variant == 'B')]
    summ = dict(source_2016={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in SRC16.items()},
                coseismic_factor_2016=f16, coseismic_factor_2014=f14, pattern_info=pinfo, best_rheology_A=[mb, float(lb)],
                n_stations=int(T.sta.nunique()), n_data=int(len(T)), halves=halves,
                fits_best_rheology=real[['chi2', 'npar', 'aic', 'dchi2_vs_A', 'daic_vs_A', 'A68']].to_dict(orient='index'),
                a68=AM.to_dict(orient='records'), splithalf=SH.to_dict(orient='records'),
                null_B=dict(true=float(nb[nb.true_date].dchi2.iloc[0]), others=nb[~nb.true_date].dchi2.round(2).tolist(),
                            dates=[str(d) for d in nb[~nb.true_date].date]),
                synthetic_threshold_95=float(thr), synthetic_noise_scale=float(scale),
                synthetic={c: dict(detect=float(np.mean(g.dchi2_B > thr)), dchi2_median=float(g.dchi2_B.median()))
                           for c, g in SY.groupby('case')},
                wording=WORDING, wording_k6='The 2014-15 local term is not reproducible across station halves (one half\'s fit is '
                'ill-conditioned).')
    json.dump(summ, open(f'{OUT}_summary.json', 'w'), indent=1, default=str)
    make_figure(S, T, F, W, fields, pats, f16, R, NL, SY, thr, mb, lb, plt, PF, SH)
    after2017(S, W, Xr, RG, EP, fields, pats, f16, R, R2, plt, (mb, lb))


WORDING = ('A step concentrated on a patch near 40.3N 123.2W of the reported size would show as a gradient across our network and is '
           'not seen; a broad change over >= 100 km cannot be tested with the near stations once per-window translations are free.')


RING_DEF = [('near 0-30 km', 'near', 0, 30), ('near 30-100 km', 'near', 30, 100), ('near 100-200 km', 'near', 100, 200),
            ('far 100-200 km', 'far', 100, 200), ('far 200-400 km', 'far', 200, 400), ('far all', 'far', 0, 1e9)]
FLAGS = {('near 30-100 km', 'E', 5): 'probable leakage from the M6.8 coseismic step or the 2014 Fortuna swarm',
         ('near 0-30 km', 'E', 10): 'odd window (2018-19), not explained'}


def ring_table(S):
    """station changes (each station minus its own 2010-13 = k2-k4 mean), E, N, U. Near set: S1 velocities (S1 'used' common mode
    removed: E, N from all far stations, U from those west of 122.3 W) + S1 distant-quake postseismic added back. Far set: raw."""
    Tw = pd.read_csv(f'{D}/s1_window_velocities.csv')
    Tw = Tw[Tw.coverage.eq('ok') & Tw.v.notna()].copy()
    Pq = pd.read_csv(f'{D}/s1_post_unit_rates.csv.gz'); Pq = Pq[Pq.tau_d == 300.0]
    for c in 'ENU':
        add = (Pq.amp * Pq[f'unit_{c}']).groupby([Pq.sta, Pq.k]).sum()
        m = (Tw.comp == c) & (Tw.set == 'near')
        Tw.loc[m, 'v'] = Tw.v[m] + [add.get((s_, k_), 0.0) for s_, k_ in zip(Tw.sta[m], Tw.k[m])]
    dtr = S.set_index('sta').dtr; Tw['dtr'] = Tw.sta.map(dtr)
    rows = []
    for (st, c), g in Tw.groupby(['sta', 'comp']):
        g = g.set_index('k')
        if not all(k in g.index for k in EPOCH_T2):
            continue
        ref = g.loc[EPOCH_T2, 'v'].mean()
        for k in range(2, 13):
            if k in g.index:
                rows.append(dict(sta=st, comp=c, set=g.set.iloc[0], dtr=g.dtr.iloc[0], k=k, dv=g.loc[k, 'v'] - ref, sig=g.loc[k, 'sig_v']))
    return pd.DataFrame(rows)


def seasonal_change(S):
    """annual amplitude (E, N, U) per near station in 2010-06-20..2016-12-08 vs 2017-01-01..2021-06-20 (daily data; offset, velocity,
    annual + semiannual, NGL steps per period; robust fit) -> station table and ring medians (coastal hydrologic loading check)"""
    sys.path.insert(0, f'{R0}/scripts')
    import sci_ffslip_s1_velocities as S1
    SG = S1.SG
    per = {'P1_2010-2016': (S1.mjd('2010-06-20'), S1.mjd('2016-12-08')), 'P2_2017-2021': (S1.mjd('2017-01-01'), S1.mjd('2021-06-20'))}
    rows = []
    for st in S.sta[((S.set == 'near') & (S.dtr <= 200)).values]:
        try:
            m, Y = S1.load(st)
        except Exception:                      # noqa: BLE001
            continue
        sm = np.sort(SG.steps_for(st).mjd.values.astype(float))
        for pn, (a_, b_) in per.items():
            sel = (m >= a_) & (m < b_)
            if sel.sum() < 0.6 * (b_ - a_):
                continue
            mm = m[sel]; G, names = SG.design(mm, SG.usable_steps(mm, sm), seasonal=True)
            for ci, c in enumerate('ENU'):
                x, r, ok = SG.robust_fit(G, Y[sel, ci])
                rows.append(dict(sta=st, dtr=float(S.dtr[S.sta == st].iloc[0]), period=pn, comp=c,
                                 annual_amp=float(np.hypot(x[names.index('s1')], x[names.index('c1')])),
                                 semiannual_amp=float(np.hypot(x[names.index('s2')], x[names.index('c2')]))))
    SE = pd.DataFrame(rows)
    SE.to_csv(f'{OUT}_seasonal_stations.csv', index=False)
    W_ = SE.pivot_table(index=['sta', 'dtr', 'comp'], columns='period', values='annual_amp').dropna().reset_index()
    W_['ring'] = pd.cut(W_.dtr, [0, 30, 100, 200], labels=['near 0-30 km', 'near 30-100 km', 'near 100-200 km'])
    W_['change'] = W_['P2_2017-2021'] - W_['P1_2010-2016']
    RS = W_.groupby(['ring', 'comp'], observed=True).agg(n=('sta', 'size'), annual_P1=('P1_2010-2016', 'median'),
                                                          annual_P2=('P2_2017-2021', 'median'), change_median=('change', 'median')).reset_index()
    RS.to_csv(f'{OUT}_seasonal_rings.csv', index=False)
    print('annual amplitude (mm) before / after 2017 per ring (fix 3):'); print(RS.round(2).to_string(), flush=True)
    return RS


def rings(S, W, plt):
    """review fixes 3 / 5: Materna-style yearly velocity medians per distance ring (from the Ferndale trace), E, N, U; epoch
    differences; S1 'used' CME window rates; odd windows flagged. The figure is drawn in after2017()."""
    X = ring_table(S)
    out = []
    for nm, st, r0, r1 in RING_DEF:
        h = X[(X.set == st) & (X.dtr >= r0) & (X.dtr < r1)]
        for (c, k), g in h.groupby(['comp', 'k']):
            mad = 1.4826 * np.median(np.abs(g.dv - g.dv.median()))
            out.append(dict(ring=nm, comp=c, k=k, n=len(g), median=g.dv.median(), se=1.253 * mad / np.sqrt(len(g)) if len(g) > 1 else np.nan,
                            flag=FLAGS.get((nm, c, k), '')))
    C = pd.read_csv(f'{D}/s1_cme_window_rates.csv'); C = C[C.cme == 'used']
    for c, g in C.groupby('comp'):
        g = g.set_index('k'); ref = g.loc[EPOCH_T2, 'rate'].mean()
        for k in range(2, 13):
            out.append(dict(ring="S1 CME 'used' (far median)", comp=c, k=k, n=np.nan, median=g.loc[k, 'rate'] - ref, se=np.nan, flag=''))
    RG = pd.DataFrame(out); RG.to_csv(f'{OUT}_rings.csv', index=False)
    ep = []
    for (nm, c), g in RG.groupby(['ring', 'comp']):
        g = g.set_index('k')
        t3 = g.loc[[6, 7], 'median'].mean() if all(k in g.index for k in (6, 7)) else np.nan
        t4 = g.loc[[9, 10], 'median'].mean() if all(k in g.index for k in (9, 10)) else np.nan
        post = g.loc[[k for k in (9, 10, 11, 12) if k in g.index], 'median'].mean()
        ep.append(dict(ring=nm, comp=c, n=g.n.max(), T3_minus_T2=t3, T4_minus_T3=t4 - t3, after2017_minus_T2=post,
                       flags='; '.join(f'k{k}: {f}' for k, f in g.flag.items() if f)))
    EP = pd.DataFrame(ep); EP.to_csv(f'{OUT}_rings_epochs.csv', index=False)
    print("ring epoch differences (medians of station changes, mm/yr; U near set: west-only CME; caveat: the near set has the far "
          "common mode removed):"); print(EP.round(2).to_string(), flush=True)
    return X, RG, EP


def azimuth(e, n):
    return float(np.degrees(np.arctan2(e, n)) % 360)


def after2017(S, W, X, RG, EP, fields, pats, f16, R, R2, plt, best):
    """review round 3: direction test per ring and the figure ffslip_2014_after2017.png"""
    mb, lb = best
    R68, R66, _ = fields[(mb, lb)]
    a68 = float(R[(R.model == mb) & (R.log10_eta == lb) & (R.variant == 'A')].A68.iloc[0])
    pos = {s_: i for i, s_ in enumerate(S.sta)}
    ep = {'T3-T2': ([6, 7], EPOCH_T2), 'T4-T3': ([9, 10], [6, 7])}
    rows = []
    for nm, st, r0, r1 in RING_DEF[:3]:
        stas = sorted(set(X[(X.set == st) & (X.dtr >= r0) & (X.dtr < r1)].sta))
        ii = np.array([pos[s_] for s_ in stas])
        for dif, (k1, k0) in ep.items():
            ob = {}
            for c in 'EN':
                h = X[(X.sta.isin(stas)) & (X.comp == c)].pivot_table(index='sta', columns='k', values='dv')
                ok = h[[k for k in k1 + k0 if k in h.columns]].dropna()
                ob[c] = float((ok[k1].mean(axis=1) - ok[k0].mean(axis=1)).median())
            p68 = a68 * (R68[k1].mean(0) - R68[k0].mean(0))[ii, :2]
            p66 = f16 * (R66[k1].mean(0) - R66[k0].mean(0))[ii, :2]
            pb = pats['broad_bc'][ii, :2]
            rows.append(dict(ring=nm, diff=dif, n=len(stas), obs_E=ob['E'], obs_N=ob['N'], obs_az=azimuth(ob['E'], ob['N']),
                             obs_mag=float(np.hypot(ob['E'], ob['N'])),
                             m68_E=float(np.median(p68[:, 0])), m68_N=float(np.median(p68[:, 1])),
                             m68_az=azimuth(np.median(p68[:, 0]), np.median(p68[:, 1])),
                             m66_E=float(np.median(p66[:, 0])), m66_N=float(np.median(p66[:, 1])),
                             m66_az=azimuth(np.median(p66[:, 0]), np.median(p66[:, 1])) if np.abs(p66).max() > 0 else np.nan,
                             broad_unit_E=float(np.nanmedian(pb[:, 0])), broad_unit_N=float(np.nanmedian(pb[:, 1])),
                             broad_az_coupling_decrease=azimuth(np.nanmedian(pb[:, 0]), np.nanmedian(pb[:, 1])),
                             convergence_az=55.0))
    DR = pd.DataFrame(rows); DR.to_csv(f'{OUT}_directions.csv', index=False)
    print(f'direction test (M6.8 x {a68:.2f}, M6.6 x {f16:.2f}, {mb} 10^{lb}; broad = uniform 1 mm/yr forward slip-rate increase '
          '(coupling decrease) on b+c 10-35 km):'); print(DR.round(2).to_string(), flush=True)
    # ---- figure ----
    co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    G = np.load(f'{D}/s0_geometry.npz'); la0, lo0, KX, KY, Oe, On = G['frame'][:6]
    fa = G['fa_tris'] / 1000.0; flon, flat = (fa[..., 0] + Oe) / KX + lo0, (fa[..., 1] + On) / KY + la0
    fig = plt.figure(figsize=(20, 11))
    ax = fig.add_axes([0.03, 0.08, 0.36, 0.84])
    for _, c in co.groupby('seg'):
        ax.plot(c.lon, c.lat, color='0.35', lw=0.7)
    for x_, y_ in zip(flon, flat):
        ax.plot(np.r_[x_, x_[0]], np.r_[y_, y_[0]], color='#d6604d', lw=1.0, alpha=0.5)
    sc = 4.0
    St = S.set_index('sta')
    for dif, col in (('T3-T2', '0.6'), ('T4-T3', 'k')):
        k1, k0 = ep[dif]
        for c_set in ('near',):
            h = X[(X.set == c_set) & (X.dtr <= 200)]
            vE = h[h.comp == 'E'].pivot_table(index='sta', columns='k', values='dv'); vN = h[h.comp == 'N'].pivot_table(index='sta', columns='k', values='dv')
            ok = vE.index.intersection(vN.index)
            dE = (vE.loc[ok, k1].mean(axis=1) - vE.loc[ok, k0].mean(axis=1)); dN = (vN.loc[ok, k1].mean(axis=1) - vN.loc[ok, k0].mean(axis=1))
            m = dE.notna() & dN.notna()
            ax.quiver(St.loc[dE.index[m], 'lon'], St.loc[dE.index[m], 'lat'], dE[m], dN[m], angles='xy', scale_units='xy', scale=sc,
                      width=0.003, color=col, label=f'{dif} observed')
    # predicted directions at ring centroids (unit arrows, 1.5 mm/yr length)
    for r_, rw in DR[DR['diff'] == 'T4-T3'].iterrows():
        stas = X[(X.set == 'near') & (X.dtr >= dict((a[0], a[2]) for a in RING_DEF)[rw.ring]) & (X.dtr < dict((a[0], a[3]) for a in RING_DEF)[rw.ring])].sta.unique()
        lo_, la_ = St.loc[stas, 'lon'].mean(), St.loc[stas, 'lat'].mean() - 0.55
        for az, col, lab in ((rw.obs_az, 'k', 'obs T4-T3'), (rw.broad_az_coupling_decrease + 180, '#1b9e77', 'broad coupling increase'),
                             (rw.broad_az_coupling_decrease, '#7fbf7b', 'broad coupling decrease'), (rw.m68_az, '#2166ac', 'M6.8 relax.'),
                             (rw.m66_az, '#e41a1c', 'M6.6 relax.')):
            if np.isfinite(az):
                ax.quiver(lo_, la_, 1.5 * np.sin(np.radians(az)), 1.5 * np.cos(np.radians(az)), angles='xy', scale_units='xy', scale=sc,
                          width=0.005, color=col)
        ax.text(lo_, la_ - 0.08, rw.ring.replace('near ', ''), fontsize=8, ha='center')
    ax.quiver(-124.6, 41.4, 2, 0, angles='xy', scale_units='xy', scale=sc, width=0.004, color='k'); ax.text(-124.6, 41.45, '2 mm/yr', fontsize=8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c_, lw=2, label=l_) for c_, l_ in
                       (('0.6', 'T3-T2 observed (2014-16 minus 2010-13)'), ('k', 'T4-T3 observed (2017-19 minus 2014-16)'),
                        ('#1b9e77', 'predicted: broad coupling increase (b+c 10-35 km)'), ('#7fbf7b', 'predicted: broad coupling decrease'),
                        ('#2166ac', 'predicted: M6.8 relaxation T4-T3'), ('#e41a1c', 'predicted: M6.6 relaxation T4-T3'))],
              fontsize=7.5, loc='lower left')
    ax.set_xlim(-124.7, -122.4); ax.set_ylim(39.2, 41.6); ax.set_aspect(1 / np.cos(np.radians(40.5)))
    ax.set_title('(a) Near-station epoch changes and predicted directions per ring\n(direction arrows below each ring: unit length)', loc='left', fontsize=9.5)
    tm = {k: W.t0[k] + (W.t1[k] - W.t0[k]) / 2 for k in range(2, 13)}
    cols = {'near 0-30 km': '#b2182b', 'near 30-100 km': '#ef8a62', 'near 100-200 km': '#fddbc7', 'far all': '#053061',
            "S1 CME 'used' (far median)": 'k'}
    for j, c in enumerate('ENU'):
        ax2 = fig.add_axes([0.45, 0.70 - 0.31 * j, 0.53, 0.25])
        for nm, col in cols.items():
            g = RG[(RG.ring == nm) & (RG.comp == c)].sort_values('k')
            ls = '--' if nm.startswith('S1') else ('-' if nm.startswith('near') else ':')
            ax2.errorbar([tm[k] for k in g.k], g['median'], g.se, ls=ls, marker='o', ms=4, color=col, capsize=2, label=nm)
            for _, rr in g[g.flag != ''].iterrows():
                ax2.plot(tm[rr.k], rr['median'], 'x', color='m', ms=12, mew=2)
        for d_, lab in ((V.T_QUAKE, 'M6.8'), (T16, 'M6.6')):
            ax2.axvline(d_, color='0.5', lw=0.8, ls='--'); ax2.text(d_, 0.95, lab, transform=ax2.get_xaxis_transform(), fontsize=8, va='top')
        ax2.axhline(0, color='0.5', lw=0.6); ax2.set_ylabel(f'{c} (mm/yr)')
        ax2.set_title(f'({"bcd"[j]}) {c}: yearly velocity minus each station\'s 2010-13 mean, ring medians (x = flagged odd window)', loc='left', fontsize=9)
        if j == 0:
            ax2.legend(fontsize=7.5, ncol=3)
    fig.suptitle('After 2017: near stations move west of their 2010-13 velocity (first look). Near set: S1 common mode removed (U: west-only); '
                 'far: raw', fontsize=11.5, fontweight='bold')
    fig.savefig(f'{R0}/figures/ffslip_2014_after2017.png', dpi=110)
    return DR


def make_figure(S, T, F, W, fields, pats, f16, R, NL, SY, thr, mb, lb, plt, PF, SH):
    R68, R66, _ = fields[(mb, lb)]
    fig, axs = plt.subplots(2, 3, figsize=(22, 11.5))
    # (a) near-30 km mean E per window: data minus model-A nuisance; lines = model terms (relaxation + step / ramp / k6)
    ax = axs[0, 0]
    near30 = set(S.sta[(S.dtr <= 30).values])
    mk = T.sta.isin(near30).values & (T.comp == 'E').values
    tm = [w.t0 + (w.t1 - w.t0) / 2 for _, w in W.iterrows()]
    k6 = (np.arange(len(W)) == 6).astype(float)
    curves = {}
    for lab in ('A', 'B', 'Bramp', 'C'):
        which, shape, with_k6 = VARIANTS[lab]
        X, _ = model_columns(F, W, pats, STEP_DATE, which, shape)
        if with_k6:
            X.append(F.col(pats['s5_k6'], k6))
        X.append(F.col(R68))
        y = T.v.values - f16 * F.col(R66)
        A_ = np.column_stack([F.Xn] + X); b, *_ = np.linalg.lstsq(A_ * F.w[:, None], y * F.w, rcond=None)
        nuis = F.Xn @ b[:F.nn]; model = np.column_stack(X) @ b[F.nn:] + f16 * F.col(R66)
        curves[lab] = (T.v.values - nuis, model, b[-1])
    for k in KWIN:
        sel = mk & (T.k.values == k)
        if sel.any():
            ax.errorbar(tm[k], curves['A'][0][sel].mean(), np.sqrt(np.sum(T.sig_v.values[sel] ** 2)) / sel.sum(), fmt='o', color='k', capsize=2)
    for lab, col in (('A', '#2166ac'), ('B', '#e41a1c'), ('Bramp', '#d95f02'), ('C', '#1b9e77')):
        yy = [curves[lab][1][mk & (T.k.values == k)].mean() for k in KWIN]
        ax.step([W.t0[k] for k in KWIN] + [W.t1[KWIN[-1]]], yy + [yy[-1]], where='post', color=col, label=f'{lab} (M6.8 amp {curves[lab][2]:.2f})')
    for d_, nm in ((V.T_QUAKE, 'M6.8'), (T16, 'M6.6')):
        ax.axvline(d_, color='0.5', ls='--', lw=0.8); ax.text(d_, 0.97, nm, transform=ax.get_xaxis_transform(), fontsize=8, va='top')
    ax.axhline(0, color='0.5', lw=0.6); ax.set_ylabel('E (mm/yr)'); ax.legend(fontsize=7.5)
    ax.set_title(f'(a) <= 30 km from the trace: data minus station velocity and window translation (model A),\nmean per window; '
                 f'lines: model terms ({mb} 10^{lb:.1f}, M6.8 amplitude free)', loc='left', fontsize=9)
    # (b) M6.8 amplitude profile
    ax = axs[0, 1]
    for (m, le), g in PF.groupby(['model', 'log10_eta']):
        h = R[(R.model == m) & (R.log10_eta == le) & (R.variant == 'A')].iloc[0]
        ax.plot(g.A68, g.chi2_A - h.chi2, 'o-', ms=3, label=f'{m} 10^{le:.1f}: free amplitude {h.A68:.2f}')
    ax.axvline(0.5, color='0.5', ls=':'); ax.set_xlabel('M6.8 amplitude (x USGS M0)'); ax.set_ylabel('chi2 - chi2(free), model A')
    ax.set_title('(b) M6.8 relaxation amplitude (fix 1)', loc='left', fontsize=9); ax.legend(fontsize=7.5)
    # (c) delta chi2 by variant
    ax = axs[0, 2]
    vs = ['B_c', 'B_b', 'B_mat', 'B', 'Bramp_mat', 'Bramp', 'C']
    for j, (m, le) in enumerate(RHEO):
        g = R[(R.model == m) & (R.log10_eta == le)].set_index('variant')
        ax.bar(np.arange(len(vs)) + 0.27 * (j - 1), [g.loc[v, 'dchi2_vs_A'] for v in vs], 0.25, label=f'{m} 10^{le:.1f}')
    ax.set_xticks(range(len(vs))); ax.set_xticklabels(['step\nc_near', 'step\nb_near', 'step\nMaterna', 'step\nall 3', 'ramp\nMaterna',
                                                       'ramp\nall 3', 'C: step +\nS5 k6'], fontsize=8)
    ax.set_ylabel('chi2 decrease vs A'); ax.legend(fontsize=8)
    ax.set_title('(c) Improvement over relaxation only (A68 free; AIC needs > 2 per parameter)', loc='left', fontsize=9)
    # (d) random-date null
    ax = axs[1, 0]
    g = NL[(NL.model == mb) & (NL.log10_eta == lb) & (NL.variant == 'B')]
    ax.plot(pd.to_datetime(g.date[~g.true_date]), g.dchi2[~g.true_date], 'o', color='0.4', label='step at other window edges')
    ax.plot(pd.to_datetime(g.date[g.true_date]), g.dchi2[g.true_date], '*', color='#e41a1c', ms=16, label='2016-12-08')
    rr = R[(R.model == mb) & (R.log10_eta == lb) & (R.variant == 'Bramp')].dchi2_vs_A.iloc[0]
    ax.axhline(rr, color='#d95f02', ls='--', label=f'ramp 2016-12..2018-06 ({rr:.1f})')
    ax.set_ylabel('chi2 decrease vs A (three patterns)'); ax.legend(fontsize=8)
    ax.set_title('(d) Random-date null for the step date (fix 4: ramp alternative)', loc='left', fontsize=9)
    # (e) split-half 2014-15 test
    ax = axs[1, 1]
    lab = [f'{r.model} {r.log10_eta:.1f}\n{r.fit_half}->{r.test_half}' for r in SH.itertuples()]
    x = np.arange(len(SH))
    ax.bar(x - 0.2, SH.test_dchi2_free, 0.4, label='test half: free amplitude (1 parameter)')
    ax.bar(x + 0.2, SH.test_dchi2_fixed1, 0.4, label='test half: amplitude fixed at 1 (0 parameters)')
    ax.axhline(0, color='0.5', lw=0.6); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7); ax.legend(fontsize=7.5)
    ax.set_ylabel('chi2 decrease on the test half')
    ax.set_title('(e) 2014-15 (k6) local pattern fitted on one half of the stations, tested on the other (fix 2)', loc='left', fontsize=9)
    # (f) synthetic recovery
    ax = axs[1, 2]
    bins = np.linspace(min(SY.dchi2_B.min(), 0), SY.dchi2_B.max(), 40)
    for (case, gg), col in zip(SY.groupby('case'), ('#e41a1c', '#d95f02', '#2166ac')):
        ax.hist(gg.dchi2_B, bins, histtype='step', lw=1.6, color=col, label=f'{case}: detected {np.mean(gg.dchi2_B > thr):.0%}')
    ax.axvline(thr, color='k', ls=':', label='95th pct, relaxation only')
    rB = R[(R.model == mb) & (R.log10_eta == lb) & (R.variant == 'B')].dchi2_vs_A.iloc[0]
    ax.axvline(rB, color='k', lw=2, label=f'real data ({rB:.1f})')
    ax.set_xlabel('chi2 decrease A -> B'); ax.legend(fontsize=7.5)
    ax.set_title(f'(f) Synthetic recovery ({mb} 10^{lb:.1f}; step {SYN_SIZE} mm/yr largest surface change;\nwhite noise, optimistic)',
                 loc='left', fontsize=9)
    fig.suptitle('2014-2016 test (first look): near-station step patterns are tested only against what the free per-window translation '
                 'leaves; a broad change over >= 100 km is not testable here (see figures/ffslip_2014_rings.png)', fontsize=11.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(f'{R0}/figures/ffslip_2014_2016step.png', dpi=110)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--nsyn', type=int, default=300)
    a = ap.parse_args()
    if a.stage in ('grn', 'all'):
        stage_grn(a)
    if a.stage in ('cmp', 'all'):
        stage_cmp(a)
    if a.stage in ('fit', 'all'):
        stage_fit(a)
    if a.stage == 'rings':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rings(V.stations(), pd.read_csv(f'{D}/s1_windows.csv', parse_dates=['t0', 't1']), plt)

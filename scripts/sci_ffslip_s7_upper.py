#!/usr/bin/env python3
"""Ferndale slip history, stage S7: slip on the upper-plate extension u of the Ferndale fault after the 2022 M6.4 (plan sections
1.1, 4 and the S7 row of section 9; prediction P4). 2026-12-03. Revised after the S6/S7 code review (M3, M6, M7); NOT yet
re-reviewed (verification before any real-data verdict).

Machinery = reviewed S5 / S6 single-window inversion: window velocity change relative to the W0 reference (2008-06-20..2013-06-20,
S1 1-yr windows, tau 300) with the full covariance (per-kind parametric window part + propagated reference part; S6.OpFull),
Epoch II operator (b / c split at the trace, a and u free LL, s2), lam 0.1, damping 0.3, U x3 in the weighting only; offshore
not interpreted. S5 gave u = -10 +- 5.8 mm/yr in 0-2 months (not detected).
AFTERSLIP TERM (review M6): one free amplitude of the Shelly et al. (2024) afterslip pattern (on our mesh, convergence rake) per
  window, estimated jointly (the log decay is integrated over the window; in a single window it is one free scale).
STATISTIC (review M7): u = area-averaged LL slip rate on the u panels x 10-40 km (the synthetic truth region); u over all panels
  descriptive. Also a, c_near, b_near, the afterslip amplitude.
Windows: VERDICT on 2-12 months (S1 k17, 2023-02-20..2023-12-20) and 2024 (S1 k18). 0-2 months (2022-12-20..2023-02-20, S4
  2-month table): u is reported ONLY jointly with c_near (both season-corrected; correlation, sum), never as a separate detection.
Nulls (identical Epoch II inversion of quiet Epoch I windows): 2-12 months and 2024 -> the quiet S1 1-yr windows OUTSIDE the W0
  span (2016-2021, ~4: p >= 0.2, descriptive); 0-2 months -> season correction (event minus the mean of the quiet Dec 20 - Feb 20
  windows; each null year minus the mean of the others) and the random-date quiet 2-month windows.
OBSERVED (2-12 months and 2024; coordinator / reviewer rule 2026-12-03): |z| >= 2.5 with AND without P161, the same sign, |u|
  beyond all quiet years (4), stable (same sign, |z| >= 2.5) across the mapped-fault variants. Wording 'u = X +- s mm/yr (z),
  larger than in all 4 quiet years (p >= 0.2)'. Otherwise the 95 % bound |u| + 1.645 sigma_eff (never 'no slip'). (The synthetic
  stage used |z| > 2 + beyond the 95 % null + same sign with and without P161; afterslip leakage up to -0.62 mm/yr.)
Variants: with / without P161 (event windows AND nulls); optional sensitivity: mapped upper-plate faults as extra panels, one at
  a time (USGS Qfaults): Russ fault zone (dip unspecified -> vertical, ASSUMED) and Little Salmon fault zone (NE-dipping thrust,
  dip 35 deg ASSUMED); one straight trace per fault (principal axis of the mapped strands), 5-km panels, rows 2-7 / 7-12 km,
  strike-slip and dip-slip (cutde, S0.greens), first-difference smoothing, area damping. (No 'Eel River fault' in Qfaults.)
Also reported (descriptive): u in the joint S5 history (no afterslip term) with and without P161.
SYNTHETIC RECOVERY (stage synth; the real stage refuses without it): u = 0 / 5 / 10 mm/yr LL on x 10-40 in each event window, with
  interface afterslip of DIFFERENT shapes (review M6: none; Shelly; uniform on the S5 c_near box; Shelly shifted x +-5 km and
  y +-5 km; the same potency as Shelly, log(1 + t/10 d) decay); noise = parametric draws at the event-window station set and the
  real quiet windows; detection = the real rule incl. leave-P161-out -> detection fraction (u = 0: false-detection rate; target
  <= 10 %), recovered u.
Stages: synth, real. --fake-data: real-stage code path with u = 10 mm/yr + Shelly afterslip + parametric noise.
Outputs: data/sci/ferndale_slip/s7_* (smoke / fake subfolders), figures/ffslip_s7_*.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s7_upper.py --stage synth|real [--smoke] [--fake-data] [--procs 4] [--nreal 200]
"""
import os
import sys
import time
import zlib
import types
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
import scipy.sparse as sp                                                # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0                                      # noqa: E402
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)
import sci_ffslip_hist as H                                              # noqa: E402
import sci_ffslip_s2_resolution as S2                                    # noqa: E402  (shelly_on_mesh, tf_value)
import sci_ffslip_s5_history as S5                                       # noqa: E402
import sci_ffslip_s6_swarms as S6                                        # noqa: E402  (W0-reference single-window machinery)

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
LAM, DAMP, TAU = S5.LAM, S5.DAMP, S5.TAU_MAIN
T22 = S1.mjd('2022-12-20') + 0.441; TAU_AS, SHELLY_SPAN_D = 10.0, 69.0
EVENTS = {'0-2 months': ('two', '2022-12-20'), '2-12 months': ('S1', 17), '2024': ('S1', 18)}
VERDICT = ('2-12 months', '2024')
U_X = (10.0, 40.0)
U_RATES = (5.0, 10.0)
STATS = ('u_x10_40', 'u_all', 'a', 'c_near', 'b_near', 'afterslip_amp')
SHAPES = ('none', 'Shelly', 'c_near uniform', 'Shelly x+5', 'Shelly x-5', 'Shelly y+5', 'Shelly y-5')
MAPPED = {'Russ fault zone': dict(dip=90.0, dipdir=None), 'Little Salmon fault zone': dict(dip=35.0, dipdir='NE')}
PANEL_KM, ROWS = 5.0, ((2.0, 7.0), (7.0, 12.0))
DROP_NAMED = 'P161'
Z_OBS = 2.5                                      # 'observed' rule (coordinator 2026-12-03, reviewer)
W0_END = pd.Timestamp('2013-06-20')
CTX = {}


# ======================================================================== extra parameters (afterslip amplitude, mapped faults)
def mapped_panels(name):
    """one straight trace (principal axis of the mapped strands) -> triangles (m), panel table, slip components (strike, up-dip)"""
    Q = pd.read_csv(f'{R0}/data/faults/qf_Qfaults_US_Database_mtj.csv'); Q = Q[Q.fault_name == name]
    x, y = S0.to_xy(Q.lat.values, Q.lon.values); c = np.c_[x, y]; m0 = c.mean(0); _, _, Vt = np.linalg.svd(c - m0, full_matrices=False)
    d = Vt[0]; t = (c - m0) @ d; s0, s1 = t.min(), t.max(); nrm = np.r_[-d[1], d[0]]
    spec = MAPPED[name]; dip = np.radians(spec['dip'])
    if spec['dipdir'] == 'NE':
        dd = np.array(S0.en2xy(np.sqrt(0.5), np.sqrt(0.5))); nrm = nrm if nrm @ dd > 0 else -nrm
    off = (lambda z: 0.0) if spec['dip'] >= 89.9 else (lambda z: (z - ROWS[0][0]) / np.tan(dip))
    tris, rows = [], []
    for a0 in np.arange(s0, s1, PANEL_KM):
        a1 = min(a0 + PANEL_KM, s1)
        for r, (z0, z1) in enumerate(ROWS):
            P4 = [m0 + d * a0 + nrm * off(z0), m0 + d * a1 + nrm * off(z0), m0 + d * a1 + nrm * off(z1), m0 + d * a0 + nrm * off(z1)]
            Pm = S0.p3([p[0] for p in P4], [p[1] for p in P4], [z0, z0, z1, z1]); tris += [Pm[[0, 1, 2]], Pm[[0, 2, 3]]]
            rows.append(dict(s0=a0, s1=a1, row=r, ztop=z0, zbot=z1))
    T = np.array(tris); tab = pd.DataFrame(rows)
    st = np.r_[np.array(S0.xy2en(d[0], d[1])), 0.0]; st /= np.linalg.norm(st)
    nv = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nv /= np.linalg.norm(nv, axis=1)[:, None]
    hw = np.r_[np.array(S0.xy2en(nrm[0], nrm[1])), 0.0]; side = np.where((nv @ hw)[:, None] >= 0, nv, -nv)
    updip = np.cross(side, st); updip *= np.sign(updip[:, 2] + 1e-12)[:, None]; updip /= np.linalg.norm(updip, axis=1)[:, None]
    return T, tab, [(np.tile(st, (len(T), 1)), side), (updip, side)], dict(length_km=float(s1 - s0), centre_xy=m0)


class AugParam:
    """Epoch II Param + one free afterslip-pattern amplitude (+ optional mapped-fault panels, strike- and dip-slip); same
    interface as hist.Param for Operator (G, npar, reg)"""

    def __init__(self, P, G_as, gr=None, fault=None):
        self.base = P; cols = [P.G, G_as[:, :, None]]; self.nx = 0; self.info = None; self.Lx = None
        if fault is not None:
            T, tab, comps, info = mapped_panels(fault); self.info = info; self.tab = tab
            G = S0.greens(np.c_[gr['sta_e'], gr['sta_n']], T, comps); Gp = G.reshape(G.shape[0], 3, -1, 2, G.shape[3]).sum(3)
            self.nx = Gp.shape[2]; cols += [Gp[:, :, :, 0], Gp[:, :, :, 1]]
            self.area = np.array([H.tri_geom(T[2 * i:2 * i + 2])[3].sum() for i in range(self.nx)])
            D = []
            for i in range(self.nx):
                for j in range(i + 1, self.nx):
                    if (abs(tab.s0[i] - tab.s0[j]) < 1e-6 and abs(tab.row[i] - tab.row[j]) == 1) or (tab.row[i] == tab.row[j] and abs(tab.s1[i] - tab.s0[j]) < 1e-6):
                        r = np.zeros(self.nx); r[i], r[j] = 1.0, -1.0; D.append(r)
            Dm = sp.csr_matrix(np.array(D)) if D else sp.csr_matrix((0, self.nx)); self.Lx = sp.block_diag([Dm, Dm]).tocsr() * H.LREF ** 2 / PANEL_KM ** 2
        self.G = np.concatenate(cols, 2); self.npar = self.G.shape[2]; nb = P.npar
        self.sl = dict(P.sl); self.sl['afterslip'] = slice(nb, nb + 1)
        if self.nx:
            self.sl['x_ss'] = slice(nb + 1, nb + 1 + self.nx); self.sl['x_ds'] = slice(nb + 1 + self.nx, nb + 1 + 2 * self.nx)

    def reg(self, lam, fault_mult=1.0, eps=1e-4, damp=0.0):
        Rb = self.base.reg(lam, fault_mult, eps, damp); nb = self.base.npar; ne = self.npar - nb
        rows = [sp.hstack([Rb, sp.csr_matrix((Rb.shape[0], ne))]), sp.hstack([sp.csr_matrix((1, nb)), sp.csr_matrix(np.r_[eps, np.zeros(ne - 1)][None])])]
        if self.nx:
            dw = np.r_[self.area, self.area] / self.base.aref
            rows += [sp.hstack([sp.csr_matrix((self.Lx.shape[0], nb + 1)), lam * fault_mult * self.Lx]),
                     sp.hstack([sp.csr_matrix((2 * self.nx, nb + 1)), sp.diags(eps + lam * damp * dw)])]
        return sp.vstack(rows).tocsr()

    def F(self, F7):
        F = np.c_[np.atleast_2d(F7), np.zeros((len(np.atleast_2d(F7)), self.npar - self.base.npar))]; Fa = np.zeros((1, self.npar)); Fa[0, self.sl['afterslip']] = 1.0
        rows = [F, Fa]
        if self.nx:
            Fx = np.zeros((2, self.npar)); w = self.area / self.area.sum(); Fx[0, self.sl['x_ss']] = w; Fx[1, self.sl['x_ds']] = w; rows.append(Fx)
        return np.vstack(rows)


# ======================================================================== inputs
def afterslip_field(I, shape):
    """(nfine,) afterslip on the interface (mm at 69 d, convergence rake) of a given shape, potency equal to Shelly's on-mesh"""
    P2 = I['Ps'][2]; sh = I['shelly_mm']; pot = float(np.sum(P2.fA * sh))
    if shape == 'Shelly':
        return sh
    if shape == 'c_near uniform':
        m = P2.f_near & (P2.f_surf == 'c'); return m * pot / float(np.sum(P2.fA * m))
    dx = float(shape.split()[1][1:]) * (1 if '+' in shape else -1); ax = shape.split()[1][0]
    Q = types.SimpleNamespace(fx=P2.fx - (dx if ax == 'x' else 0.0), fy=P2.fy - (dx if ax == 'y' else 0.0)); f = S2.shelly_on_mesh(Q)
    return f * pot / max(float(np.sum(P2.fA * f)), 1e-9)


def load(a):
    I = S6.load(a); P2 = I['Ps'][2]; tab = P2.pan['u']; sel = (tab['x0'] >= U_X[0]) & (tab['x1'] <= U_X[1])
    I['u_sel'] = sel; I['G_u'] = I['gr']['G_u'][:, :, :, 0].astype(float); I['shelly_mm'] = S2.shelly_on_mesh(P2)
    Gc1 = I['gr']['G_int'][:, :, :, 0]
    I['G_as'] = {sh: np.einsum('nkf,f->nk', Gc1, afterslip_field(I, sh).astype(np.float32)).astype(float) for sh in SHAPES if sh != 'none'}
    I['F7'] = np.array([P2.F_panels('u', sel=sel.astype(float), kind='avg'), P2.F_panels('u', kind='avg'), P2.F_panels('a', kind='avg'), I['F'][2][1], I['F'][2][0]])
    I['P7'] = {'main': AugParam(P2, I['G_as']['Shelly'])}
    return I


def tables_S1(I, vel=None):
    T = I['T']; ok = T[T.coverage == 'ok'].groupby(['k', 'sta']).comp.nunique(); VT = I['VT'][I['VT'].tau_d == TAU]; g = {}
    for k, d in VT.groupby('k'):
        p = d.pivot_table(index='sta', columns='comp', values='v_raw').reindex(columns=list(H.COMP)); p = p[[ok.get((k, s), 0) == 3 for s in p.index]]
        if vel is not None:
            p = pd.DataFrame(np.array([vel[k, I['pos'][s]] for s in p.index]), index=p.index, columns=list(H.COMP))
        g[k] = p
    return g


def tables_two(I, out, fake=None):
    if fake is not None:
        return fake
    f = f'{out}/s4_twomonth_velocities.csv' if os.path.exists(f'{out}/s4_twomonth_velocities.csv') else f'{OUT0}/s4_twomonth_velocities.csv'
    T = pd.read_csv(f); T = T[T.coverage == 'ok']; return {k: d.pivot_table(index='sta', columns='comp', values='v').reindex(columns=list(H.COMP)) for k, d in T.groupby('k')}


def window_sets(I, out):
    W2 = S1.window_edges(kind='two'); g2 = tables_two(I, out, CTX.get('fake_two')); W1 = I['W']; g1 = tables_S1(I, CTX.get('fake_vel')); res = {}
    for ev, (src, key) in EVENTS.items():
        if src == 'two':
            k = int(np.flatnonzero(W2.t0 == pd.Timestamp(key))[0]); q = S6.quiet_windows(W2, W2.L_yr[k])
            res[ev] = dict(W=W2, g=g2, k=k, rnd=q, ss=[j for j in q if S6.same_season(W2, [j], W2.t0[k])])
        else:                                                              # nice-to-have: quiet 1-yr windows outside the W0 span
            q = [j for j in range(len(W1)) if I['epoch'][j] == 1 and not W1.touches_tested[j] and abs(W1.L_yr[j] - 1) < 0.05 and W1.t0[j] >= W0_END
                 and any(W1.t0[j] >= a0 and W1.t1[j] <= b0 for a0, b0 in S1.QUIET)]
            res[ev] = dict(W=W1, g=g1, k=key, rnd=q, ss=[])
    return res


def solve_one(I, WS, k, drop=(), pkey='main', add=None, noise=None):
    """values / noise sigmas (STATS (+ mapped-fault extras)) of window k; add: (nsta_all, 3) synthetic rate; noise: (nreal, n_full, 3)"""
    if k not in WS['g']:
        return None
    wp = S6.window_problem(I, WS['g'][k], WS['W'].L_yr[k], drop)
    if wp is None:
        return None
    P = I['P7'][pkey]; op = S6.operator(I, wp, P=P, tag=pkey); F = P.F(I['F7']); d = wp['d'] + (add[wp['ii']] if add is not None else 0.0)
    if noise is not None:
        full = [s for s in I['keep'] if s in WS['g'][k].index and np.all(np.isfinite(WS['g'][k].loc[s].values))]
        d = d[None] + noise[:, [full.index(s) for s in wp['sta']]]
    return F @ op.solve(d), op.fsig(F, 'noise')[0], op, wp


def truth_rate(I, mw_window, u_rate, shape):
    """window-average velocity (nsta_all, 3): LL u_rate on the u panels x 10-40 + afterslip of the given shape (log decay)"""
    v = np.einsum('nkp,p->nk', I['G_u'], u_rate * I['u_sel'].astype(float))
    if shape != 'none':
        m0, m1 = mw_window
        f = (S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m1) - S2.tf_value(('log', T22, TAU_AS, SHELLY_SPAN_D), m0)) / ((m1 - m0) / 365.25)
        v = v + I['G_as'][shape] * float(f)
    return v


def null_values(I, WS, drop):
    out = {}
    for j in WS['rnd'] + WS['ss']:
        r = solve_one(I, WS, j, drop)
        if r is not None:
            out[j] = r[:2]
    return out


# ======================================================================== stage: synthetic recovery
def synth_job(args):
    ev, shape, seed = args; I = CTX['I']; a = CTX['a']; WS = CTX['WS'][ev]; W = WS['W']; k = WS['k']; rng = np.random.default_rng(seed)
    CTX['ops'] = {}; rows = []; mw = (W.mjd0[k], W.mjd1[k])
    NV = {drop: null_values(I, WS, drop) for drop in ((), (DROP_NAMED,))}
    thr = {drop: (float(np.quantile(np.abs([v[0][0] for j, v in nv.items() if j in WS['rnd']]), 0.95)) if any(j in WS['rnd'] for j in nv) else np.nan)
           for drop, nv in NV.items()}
    E = solve_one(I, WS, k)
    if E is None:
        return rows
    Cf = S6.window_problem(I, WS['g'][k], W.L_yr[k])['C']; nr = a.nreal
    Z = (np.linalg.cholesky(Cf + 1e-9 * np.eye(len(Cf))) @ rng.standard_normal((len(Cf), nr))).T.reshape(nr, -1, 3)
    for ur in (0.0,) + U_RATES:
        syn = truth_rate(I, mw, ur, shape); res = {}
        for drop in ((), (DROP_NAMED,)):
            r_ = solve_one(I, WS, k, drop, add=syn, noise=Z)
            if r_ is None:
                break
            res[drop] = (r_[0] - solve_one(I, WS, k, drop)[0][:, None], r_[1])   # linear: remove the real event data, keep noise + signal
        if () not in res:
            continue
        if (DROP_NAMED,) not in res:                                       # (smoke: too few stations without P161) -> no detection
            res[(DROP_NAMED,)] = (np.full_like(res[()][0], np.nan), np.full_like(res[()][1], np.nan))
        u = res[()][0][0]; su = res[()][1][0]; ud = res[(DROP_NAMED,)][0][0]; sud = res[(DROP_NAMED,)][1][0]
        det = (np.abs(u / su) > 2) & (np.abs(u) > thr[()]) & (np.abs(ud / sud) > 2) & (np.abs(ud) > thr[(DROP_NAMED,)]) & (np.sign(u) == np.sign(ud))
        rows.append(dict(event=ev, afterslip=shape, noise='parametric', u_true=ur, n=nr, u_mean=float(np.mean(u)), u_sd=float(np.std(u)), u_sig=float(su),
                         u_mean_noP161=float(np.mean(ud)), c_near_mean=float(np.mean(res[()][0][3])), afterslip_amp_mean=float(np.mean(res[()][0][5])),
                         detect=float(np.mean(det)) if ev in VERDICT else np.nan, null95=thr[()], null95_noP161=thr[(DROP_NAMED,)]))
        dd, uu = [], []                                                     # real noise: each quiet null window + the signal
        for j in WS['rnd']:
            r0, r1 = solve_one(I, WS, j, (), add=syn), solve_one(I, WS, j, (DROP_NAMED,), add=syn)
            if r0 is None or r1 is None:
                continue
            u0, s0 = r0[0][0], r0[1][0]; u1, s1 = r1[0][0], r1[1][0]; uu.append(u0)
            dd.append(bool(abs(u0 / s0) > 2 and abs(u0) > thr[()] and abs(u1 / s1) > 2 and abs(u1) > thr[(DROP_NAMED,)] and np.sign(u0) == np.sign(u1)))
        rows.append(dict(event=ev, afterslip=shape, noise='real quiet windows', u_true=ur, n=len(dd), u_mean=float(np.mean(uu)) if uu else np.nan,
                         u_sd=float(np.std(uu)) if uu else np.nan, u_sig=float(su), detect=float(np.mean(dd)) if (dd and ev in VERDICT) else np.nan,
                         null95=thr[()], null95_noP161=thr[(DROP_NAMED,)]))
    return rows


def synth_stage(I, a, out, sfx):
    from multiprocessing import Pool
    WSs = window_sets(I, out); CTX['WS'] = WSs; nulls = []
    for ev, WS in WSs.items():
        for drop in ((), (DROP_NAMED,)):
            for j, (v, s) in null_values(I, WS, drop).items():
                nulls.append(dict(event=ev, drop=' '.join(drop), window=WS['W'].label[j], null='same-season' if j in WS['ss'] else 'random-date',
                                  **{st: v[i] for i, st in enumerate(STATS)}, **{f'{st}_sig': s[i] for i, st in enumerate(STATS)}))
    NL = pd.DataFrame(nulls); NL.to_csv(f'{out}/s7_nulls.csv', index=False)
    jobs = [(ev, sh, zlib.crc32(f'{ev}|{sh}'.encode())) for ev in WSs for sh in SHAPES]
    with Pool(a.procs) as p:
        SY = pd.DataFrame([r for rr in p.map(synth_job, jobs) for r in rr])
    SY.to_csv(f'{out}/s7_synthetic.csv', index=False); fig_synth(SY, f'{FIG}/ffslip_s7_synthetic{sfx}.png')
    pd.set_option('display.width', 230); pd.set_option('display.max_rows', 300)
    print('S7 SYNTHETIC (u true on x 10-40; detection (2-12 months, 2024) = |z| > 2 and beyond the 95 % null, WITH AND WITHOUT P161;\n'
          'u = 0 rows = false-detection rate under each afterslip shape, target <= 10 %):\n'
          + SY.pivot_table(index=['event', 'noise', 'afterslip'], columns='u_true', values='detect').round(2).to_string())
    print('recovered u (parametric noise; mean):\n' + SY[SY.noise == 'parametric'].pivot_table(index=['event', 'afterslip'], columns='u_true', values='u_mean').round(2).to_string(), flush=True)


# ======================================================================== real stage
def real_stage(I, a, out, sfx):
    for f in ('s7_synthetic.csv', 's7_nulls.csv'):
        if not os.path.exists(f'{out}/{f}'):
            raise SystemExit(f'S7 real stage refused: run the synthetic stage first ({out}/{f} missing)')
    SY = pd.read_csv(f'{out}/s7_synthetic.csv'); NL = pd.read_csv(f'{out}/s7_nulls.csv'); NL['drop'] = NL['drop'].fillna('')
    WSs = window_sets(I, out); P2 = I['Ps'][2]
    for nm in MAPPED:
        try:
            I['P7'][nm] = AugParam(P2, I['G_as']['Shelly'], I['gr'], nm); inf = I['P7'][nm].info
            print(f'mapped fault {nm}: {I["P7"][nm].nx} panels, trace {inf["length_km"]:.0f} km, centre x/y {np.round(inf["centre_xy"], 1)} km, dip {MAPPED[nm]["dip"]:g} (ASSUMED)', flush=True)
        except Exception as e:                                             # noqa: BLE001  optional sensitivity
            print(f'mapped fault {nm} skipped: {e}', flush=True)
    rows = []
    for ev, WS in WSs.items():
        k = WS['k']; W = WS['W']
        for drop in ((), (DROP_NAMED,)):
            nl = NL[(NL.event == ev) & (NL['drop'] == ' '.join(drop))]; rn = nl[nl.null == 'random-date']; ss = nl[nl.null == 'same-season']
            for pk in I['P7']:
                E = solve_one(I, WS, k, drop, pkey=pk)
                if E is None:
                    continue
                v, s = E[0], E[1]; row = dict(event=ev, window=W.label[k], drop=' '.join(drop), model=pk, **{st: v[i] for i, st in enumerate(STATS)},
                                              **{f'{st}_sig': s[i] for i, st in enumerate(STATS)})
                if pk != 'main':
                    row.update(extra_ss=v[len(STATS)], extra_ss_sig=s[len(STATS)], extra_ds=v[len(STATS) + 1], extra_ds_sig=s[len(STATS) + 1])
                if ev in VERDICT:
                    rv = rn.u_x10_40.values; q95 = float(np.quantile(np.abs(rv), 0.95)) if len(rv) else np.nan
                    row.update(z=v[0] / s[0], n_null=len(rv), null95_abs=q95, p_null=float((1 + np.sum(np.abs(rv) >= abs(v[0]))) / (1 + len(rv))) if len(rv) else np.nan,
                               null_max_abs=float(np.max(np.abs(rv))) if len(rv) else np.nan,
                               beyond_all_null=bool(len(rv) and abs(v[0]) > np.max(np.abs(rv))),
                               detected_this_set=bool(abs(v[0] / s[0]) >= Z_OBS and len(rv) and abs(v[0]) > np.max(np.abs(rv))),
                               u_bound=float(abs(v[0]) + 1.645 * max(s[0], float(np.std(rv)) if len(rv) else 0.0)))
                else:                                                      # 0-2 months: u only jointly with c_near, season-corrected
                    su, sc_ = ss.u_x10_40.values, ss.c_near.values; n = len(su)
                    cu = v[0] - su.mean() if n else np.nan; cc = v[3] - sc_.mean() if n else np.nan
                    Fj = I['P7'][pk].F(I['F7'])[[0, 3]]; C = Fj @ E[2].H @ E[2].Ct @ (Fj @ E[2].H).T
                    if n > 1:
                        C = C + np.cov(np.c_[su, sc_].T) / n
                    row.update(n_same_season=n, u_season_corrected=cu, c_near_season_corrected=cc, sig_u_c=float(np.sqrt(C[0, 0])), sig_c_c=float(np.sqrt(C[1, 1])),
                               corr_u_c=float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])), sum_u_plus_c=cu + cc, sig_sum=float(np.sqrt(C[0, 0] + C[1, 1] + 2 * C[0, 1])),
                               note='u reported only jointly with c_near (afterslip trade-off); no separate detection')
                rows.append(row)
    EV = pd.DataFrame(rows)
    VD = []
    for ev in VERDICT:                                                     # coordinator's 'observed' rule (2026-12-03)
        e = EV[EV.event == ev]
        if not len(e):
            continue
        m0 = e[(e.model == 'main') & (e['drop'] == '')].iloc[0]; m1 = e[(e.model == 'main') & (e['drop'] == DROP_NAMED)]
        m1 = m1.iloc[0] if len(m1) else None; mf = e[(e.model != 'main') & (e['drop'] == '')]
        both = m1 is not None and abs(m0.z) >= Z_OBS and abs(m1.z) >= Z_OBS and np.sign(m0.u_x10_40) == np.sign(m1.u_x10_40)
        beyond = bool(m0.beyond_all_null and (m1 is not None and m1.beyond_all_null))
        stable = bool(len(mf) == 0 or all((np.sign(r.u_x10_40) == np.sign(m0.u_x10_40)) and abs(r.z) >= Z_OBS for _, r in mf.iterrows()))
        obs = bool(both and beyond and stable)
        txt = (f'u = {m0.u_x10_40:.1f} +- {m0.u_x10_40_sig:.1f} mm/yr (z {m0.z:.1f}; without P161 {m1.u_x10_40:.1f} +- {m1.u_x10_40_sig:.1f}, z {m1.z:.1f}), '
               f'larger than in all {int(m0.n_null)} quiet years (p >= {1 / (1 + m0.n_null):.1f})' if obs else
               f'not observed: u = {m0.u_x10_40:.1f} +- {m0.u_x10_40_sig:.1f} mm/yr (z {m0.z:.1f}' + (f'; without P161 {m1.u_x10_40:.1f} +- {m1.u_x10_40_sig:.1f}, z {m1.z:.1f}' if m1 is not None else '')
               + f'); bound |u| <= {max(m0.u_bound, m1.u_bound if m1 is not None else 0):.1f} mm/yr (95 %, x 10-40 km)')
        VD.append(dict(event=ev, z_all=m0.z, z_noP161=m1.z if m1 is not None else np.nan, same_sign=bool(m1 is not None and np.sign(m0.u_x10_40) == np.sign(m1.u_x10_40)),
                       beyond_all_quiet_years=beyond, stable_mapped_faults=stable, observed=obs, statement=txt,
                       leakage_note='synthetic afterslip leakage into u up to -0.62 mm/yr (Shelly shifted x +-5 km)'))
    VD = pd.DataFrame(VD); VD.to_csv(f'{out}/s7_verdict.csv', index=False)
    EV.to_csv(f'{out}/s7_events.csv', index=False)
    HJ = []
    for drop in ((), (DROP_NAMED,)):
        wins, data, aux = S5.build(I, TAU, 'W0', vel=CTX.get('fake_vel'), drop=drop); X, gn, gp = S5.nuisance(I, wins, TAU, aux['wref'])
        _, _, R = S5.solve(I, wins, data, X, gp, cross=aux['cross']); HJ.append(R[R.k.isin([16, 17, 18]) & R.surface.isin(['u', 'a', 'c_near', 'b_near'])].assign(drop=' '.join(drop)))
    HJ = pd.concat(HJ); HJ.to_csv(f'{out}/s7_history_joint.csv', index=False)
    fig_events(EV, NL, f'{FIG}/ffslip_s7_events{sfx}.png')
    pd.set_option('display.width', 260); pd.set_option('display.max_rows', 300)
    print('\n==== S7 SUMMARY' + (' -- FAKE DATA, NOT A RESULT' if a.fake_data else '') + ' ====')
    cols = [c for c in ['event', 'window', 'drop', 'model', 'u_x10_40', 'u_x10_40_sig', 'z', 'u_all', 'afterslip_amp', 'c_near', 'p_null', 'n_null', 'detected_this_set',
                        'beyond_all_null', 'u_bound'] if c in EV]
    print('VERDICT windows (2-12 months, 2024):\n' + EV[EV.event.isin(VERDICT)][cols].round(2).to_string(index=False))
    c2 = [c for c in ['event', 'drop', 'model', 'n_same_season', 'u_season_corrected', 'sig_u_c', 'c_near_season_corrected', 'sig_c_c', 'corr_u_c', 'sum_u_plus_c', 'sig_sum'] if c in EV]
    print('VERDICT (observed = |z| >= 2.5 with AND without P161, same sign, beyond all quiet years, stable across mapped faults):\n'
          + '\n'.join(f'  {r.event}: {r.statement}' for r in VD.itertuples()))
    print('0-2 months (u only jointly with c_near; season-corrected):\n' + EV[~EV.event.isin(VERDICT)][c2].round(2).to_string(index=False))
    print('joint S5 history (descriptive, no afterslip term):\n' + HJ[['k', 'label', 'surface', 'drop', 'value', 'sig', 'z']].round(2).to_string(index=False))
    print('synthetic false-detection rates (u = 0) and power:\n' + SY[SY.noise == 'parametric'].pivot_table(index=['event', 'afterslip'], columns='u_true', values='detect').round(2).to_string(), flush=True)


# ======================================================================== fake data
def fake_inputs(I, out):
    rng = np.random.default_rng(9); W2 = S1.window_edges(kind='two'); g2 = {}
    for k in range(len(W2)):
        st = I['keep']; gg = pd.DataFrame(np.array([I['vref'][s] for s in st]), index=st, columns=list(H.COMP)); wp = S6.window_problem(I, gg, W2.L_yr[k])
        noise = (np.linalg.cholesky(wp['C'] + 1e-9 * np.eye(len(wp['C']))) @ rng.standard_normal(len(wp['C']))).reshape(-1, 3)
        sig = truth_rate(I, (W2.mjd0[k], W2.mjd1[k]), 10.0, 'Shelly')[wp['ii']] if W2.t0[k] >= pd.Timestamp('2022-12-20') else 0.0
        g2[k] = gg + noise + sig
    CTX['fake_two'] = g2
    wins0, _, aux0 = S5.build(I, TAU, 'W0'); S5.CTX['keep'] = aux0['keep']; W = I['W']
    Vt = np.array([truth_rate(I, (W.mjd0[k], W.mjd1[k]), 10.0, 'Shelly') if W.t0[k] >= pd.Timestamp('2022-12-20') else np.zeros((len(I['sta_all']), 3)) for k in range(len(W))])
    vref = np.zeros((len(I['sta_all']), 3))
    for s in I['keep']:
        vref[I['pos'][s]] = I['vref'][s]
    CTX['fake_vel'] = vref[None] + Vt + S5.noise_velocities(I, rng, len(W))


# ======================================================================== figures
def fig_synth(SY, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
    for a_, ev in zip(ax[0], VERDICT):
        for (noise, sh), g in SY[(SY.event == ev)].groupby(['noise', 'afterslip']):
            g = g.sort_values('u_true'); a_.plot(g.u_true, g.detect, 'o-' if noise == 'parametric' else 's--', ms=3, lw=1, label=f'{sh} ({noise[:4]})')
        a_.axhline(0.9, color='k', lw=0.6, ls=':'); a_.axhline(0.1, color='r', lw=0.6, ls=':'); a_.set_ylim(-0.03, 1.03)
        a_.set_xlabel('true u slip rate, x 10-40 km (mm/yr)'); a_.set_title(ev, fontsize=9)
    ax[0][0].set_ylabel('detection fraction (with AND without P161)'); ax[0][0].legend(fontsize=5)
    fig.suptitle('S7 synthetic recovery under different afterslip shapes (u = 0: false detections; red line 10 %)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_events(EV, NL, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), squeeze=False)
    for a_, ev in zip(ax[0], VERDICT):
        n = NL[(NL.event == ev) & (NL['drop'] == '')]
        for x in n.u_x10_40:
            a_.axvline(x, color='0.6', lw=1)
        for _, e in EV[(EV.event == ev) & (EV.model == 'main')].iterrows():
            a_.errorbar(e.u_x10_40, 0.5 if e['drop'] else 1.0, xerr=e.u_x10_40_sig, fmt='o', color='tab:orange' if e['drop'] else 'tab:red',
                        label='event' + (f' without {e["drop"]}' if e['drop'] else ''))
        a_.set_ylim(0, 1.5); a_.set_yticks([]); a_.set_xlabel('u slip rate, x 10-40 km (mm/yr, LL +)'); a_.set_title(ev + ' (grey: quiet-window null)', fontsize=9); a_.legend(fontsize=6)
    fig.suptitle('S7: upper-plate slip after the M6.4 (afterslip amplitude estimated jointly)', fontsize=10); fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='synth', choices=['synth', 'real'])
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--fake-data', action='store_true'); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--nreal', type=int, default=200); a = ap.parse_args(); a.procs = min(a.procs, 4)
    if a.smoke:
        a.nreal = min(a.nreal, 20)
    out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    if a.fake_data:
        out = f'{out}/fake'; sfx += '_fake'
    os.makedirs(out, exist_ok=True); t0 = time.time(); I = load(a); CTX.update(I=I, a=a)
    if a.fake_data:
        fake_inputs(I, out)
    print(f'S7 inputs ({time.time() - t0:.0f} s): {len(I["keep"])} reference stations; u panels x 10-40: {int(I["u_sel"].sum())}', flush=True)
    synth_stage(I, a, out, sfx) if a.stage == 'synth' else real_stage(I, a, out, sfx)
    print('saved', out, f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

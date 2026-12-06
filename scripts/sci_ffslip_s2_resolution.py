#!/usr/bin/env python3
"""Ferndale slip history, stage S2: resolution and synthetic recovery tests (2026-12-03; plans/ferndale_slowslip_final_plan.md
section 4 and S2 row; pre-registered numbers from plans/ferndale_slowslip_final_check.md). NOT REVIEWED (Fable code review
before the production run).

What it does
(d) Regularisation chosen on synthetic recovery tests, not on real data: grid of lam (interface Laplacian; a/u panels
    lam x fault_mult) x norm damping (DAMP_GRID x lam; the Laplacian alone leaves uniform slip per surface unpenalised), tests
    1a, 1b, 2, 3 (2-yr windows, noise x1), criterion = mean normalised near-fault field error in the signal windows; the L-curve (misfit vs roughness) of test 1a is drawn for reference. Optional time-smoothing weight
    grid (--lam-t-grid) on 1-yr windows. Written to s2_regularisation.csv / s2_choice.json.
(a) Resolution per surface for 1-yr and 2-yr windows (Epoch I: b+c shared nodes, s1, s2; Epoch II: b, c split, a, u, s2),
    station set of the best-covered window of the epoch: diagonal of the resolution matrix, posterior 1-sigma of 20x20 km
    patch averages, whole near-fault north / south interface sigma and correlation, u 10-km column sigma, whole-u sigma, |r|
    of u with interface patches and of a with the south interface. Also a 'check-like' model (20x20 km c1 patches, no
    smoothing; whole N / S as a 2-parameter model) for the direct comparison with the pre-registered numbers.
(b) Synthetic recovery tests 1-6 (plan section 4). Forward: S0 Green's functions x slip pattern x time function -> station
    velocity change per window. Data path: 'linear' = S1 linear_response of the baseline trajectory fit (default in a
    production run, needs the baseline pipeline fit), 'forward' = window-average rate (smoke default). Noise: real quiet-window
    rate-change vectors (s1_quiet_dv.npz), all stations of one date together, random sign, scaled to the window length with
    the S1 noise table (station factors are in the vectors; gaps filled with Gaussian sig_dv x station factor); variants
    x1, x1.5 and x1 without U. Tests 1-2 also run once through the FULL S1 pipeline (raw-series injection, fit_all(inject=)),
    compared with linear_response and the forward window rates.
    Tests: 1a/1b Roy & Jackson-like 17.5 mm/yr forward slip-rate change on one onshore 20x20 km patch (south x 20-40,
    y -20..0 from 2014-03-10; north x 20-40, y 0..20 from 2016-12-08; 2 yr); 1c offshore patch (x -30..-10, y -10..10) from
    2014-03-10. 2 Shelly-like 2022 afterslip (ps_slip_dist_outfile.txt mapped onto our interface, convergence rake, 2-month
    slip = Shelly, log(1 + t/tau) decay, tau 10 d). 3 N/S locking contrast dphi 0.25 / 0.5 x 30 mm/yr, sharp / 10-km smooth,
    as a change (2017-06-20 .. 2022-12-20) and as a state (13-yr secular window, sigma floor 0.2 / 0.6 mm/yr), plus the south
    unlocking by 0.25 after 2022-12-20. 4 upper-plate u LL 5 / 10 mm/yr on x 10-40 after 2022-12-20, with and without the test-2
    afterslip. 5 swarm episodes s1 (2014-03-10, 180 d) and s2 (2015-12-19, 100 d; 60 d variant) at Mw 5.5 / 5.9 / 6.2. 6 null
    injection (random-date null analogue): false-positive rate per surface and 95 % null levels.
    Reported per test: recovered pattern (area-weighted correlation with the truth near the fault), amplitude (target
    recovered / true at the peak window), timing (windows with z > 2), detection fraction, spread vs posterior sigma, and the
    leakage matrix (cumulative potency recovered per surface category / injected potency).
(c) Leave-one-station-out for every station (P160, P161, P168 named in advance), leave-north-out (stations y > 0) and
    leave-south-out (y < 0), tests 1a, 1b, 2, 3 (2-yr windows): noise-free recovery and posterior sigma at the peak window.
Sign convention: interface c1 = forward (thrust-sense) slip-rate change, + = coupling decrease; faults LL = north side moves
  -x (S0 sign tests).
Outputs: data/sci/ferndale_slip/s2_*.csv/json (smoke: .../smoke/s2_*), figures/ffslip_s2_*.png (_smoke).
Usage: nice -n 10 python -I scripts/sci_ffslip_s2_resolution.py [--smoke] [--procs 6] [--nreal 200] [--lam auto|<value> --damp <x>]
       [--data linear|forward] [--no-pipeline] [--corr] [--lam-t-grid 0,1,3]
       (--smoke: 10 realisations, lam grid 0.02/0.1/0.5, 12 tests, LOO only P160/P161/P168 + north/south, pipeline on the S1
       smoke set P161/P159/P160/P168 with tau 300 d, forward data path; ~70 s on 6 processes)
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
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0                                      # noqa: E402
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)
import sci_ffslip_hist as H                                              # noqa: E402

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
V_CONV = 30.0                    # mm/yr, Gorda-NA convergence (plan 1.3)
MU = 30e9
U_FACTOR = 3.0                   # U sigma multiplier (low weight)
STATE_FLOOR = {'E': 0.2, 'N': 0.2, 'U': 0.6}   # mm/yr, secular-velocity floor for the 'state' window (check: 0.15-0.2)
TAU_AFTER = 10.0                 # d, Shelly-like afterslip log decay (test 2)
LAM_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
DAMP_GRID = (0.0, 0.3, 1.0)     # norm damping x lam (area-weighted, interface + a/u; s1/s2 exempt); the Laplacian leaves uniform slip free
FAR_RAD = 30.0                   # km from the trace: interface beyond = 'far' (leakage) and outside the N / S blocks
PIPE_TESTS = ('1a', '1a_shift', '1b', '1c', '2', '5_s1_180d_M5.9')   # run through the full S1 pipeline; 2014-03-10 starts use its data
NPZ_SHORT = f'{OUT0}/s1_quiet_dv_short.npz'
VARIANTS = {'x1': (1.0, (0, 1, 2)), 'x1.5': (1.5, (0, 1, 2)), 'x1_noU': (1.0, (0, 1))}
NAMED = ('P160', 'P161', 'P168')
CHECK_NOISE = {1.0: (0.9, 0.6, 2.0), 2.0: (0.45, 0.25, 0.6)}   # final check's rate-change noise (mm/yr), for the validation rows
# pre-registered (final check, plan section 4): mm/yr, 1-sigma of the slip-rate change
PREREG_PATCH = {(10, -10): (4.7, 10.8, 2.2, 4.7), (30, -10): (4.8, 8.5, 2.2, 3.5), (10, 10): (4.5, 18.7, 2.1, 8.3),
                (30, 10): (4.1, 8.1, 1.8, 3.6), (30, 30): (5.6, 12.8, 2.6, 5.5)}   # alone 1yr, joint 1yr, alone 2yr, joint 2yr
PREREG = {'whole N': (1.2, 0.6), 'whole S': (2.1, 1.0), 'r(N,S)': (-0.6, -0.6), 'u 10-km joint': ((9, 16), (4.6, 8)),
          'u 10-km alone': ((5, 6), (2.5, 3)), 'u whole': (1.5, 0.7), 'u max |r| interface patch': ((0.3, 0.5), (0.3, 0.5)),
          'a |r| whole S': ((0.7, 0.8), (0.7, 0.8))}
CTX = {}                         # filled in main() before any Pool (fork) -> workers read it


# ======================================================================== inputs
def load_inputs(a):
    t0 = time.time()
    geo, gr = H.load_s0()
    Ps = {1: H.Param(geo, gr, 1), 2: H.Param(geo, gr, 2)}
    W = pd.read_csv(f'{OUT0}/s1_windows.csv', parse_dates=['t0', 't1'])
    T = pd.read_csv(f'{OUT0}/s1_window_velocities.csv')
    T = T[T.set == 'near']
    NT = pd.read_csv(f'{OUT0}/s1_noise_table.csv')
    table = {c: {float(r.L_yr): float(r.used) for r in NT[NT.comp == c].itertuples()} for c in H.COMP}
    sfac = T[['sta', 'comp', 'station_factor']].drop_duplicates(['sta', 'comp']).set_index(['sta', 'comp']).station_factor.to_dict()
    ok = T[(T.coverage == 'ok') & np.isfinite(T.v)].groupby(['k', 'sta']).comp.nunique()
    avail = {k: sorted(g.index.get_level_values('sta')[g.values == 3]) for k, g in ok.groupby(level='k')}
    sta_all = list(gr['sta']); miss = sorted(set(T.sta) - set(sta_all))
    assert not miss, f'S1 stations without S0 Green functions: {miss}'
    print(f'inputs: {len(set(T.sta))} near stations in S1, {len(W)} S1 windows, noise table (mm/yr, L: E/N/U) ' +
          ', '.join(f'{L:.2f}: ' + '/'.join(f'{table[c].get(L, np.nan):.2f}' for c in H.COMP) for L in sorted(table['E'])) +
          f'; load {time.time() - t0:.1f} s', flush=True)
    Pb = {f'blocks {FAR_RAD:g} km': {e: H.BlockParam(Ps[e], gr, FAR_RAD) for e in (1, 2)},
          f'onshore blocks {FAR_RAD:g} km': {e: H.BlockParam(Ps[e], gr, FAR_RAD, onshore=True) for e in (1, 2)}}
    return dict(geo=geo, gr=gr, Ps=Ps, Pb=Pb[f'blocks {FAR_RAD:g} km'], Pbv=Pb, W=W, T=T,
                table=table, sfac=sfac, avail=avail, sta_all=sta_all, pos={s: i for i, s in enumerate(sta_all)},
                kinds=('1yr', 'half', 'two') if os.path.exists(NPZ_SHORT) else ('1yr',), ascale={})


def sig_window(I, stas, L, floor=None):
    """(n, 3) TRUE sigma of a velocity change over a window of length L (S1 sig_dv x station factor x fitted noise scale a of the
    window's noise kind), the noise kind, and the (3,) factor sig_dv(L) / sig_dv(L_kind) that scales that kind's quiet vectors"""
    kind = H.noise_kind(L, I['kinds'])
    base = np.array([float(S1.sig_dv(L, c, I['table'])) for c in H.COMP])
    if floor is not None:
        base = np.maximum(base, [floor[c] for c in H.COMP])
    ref = np.array([float(S1.sig_dv(H.KIND_L[kind], c, I['table'])) for c in H.COMP])
    a = np.array([I['ascale'].get((kind, c), 1.0) for c in H.COMP])
    f = np.array([[I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in stas]).reshape(-1, 3)
    return base[None, :] * f * a[None, :], kind, base / ref


def window_sets(I):
    """w1 = S1 windows; w2 = 2-yr display windows (pairs; 2020-06..2021-12 1.5 yr, 2021-12..2022-12 1 yr, Epoch II 2 yr);
    sec = 2008-06-20 .. 2021-06-20 secular window (test 3 'state')"""
    W = I['W']; ep = lambda s: 1 if s == 'I' else 2                      # noqa: E731
    sets = {'w1': []}
    for k, w in W.iterrows():
        st = I['avail'].get(k, []); s, kd, ks = sig_window(I, st, w.L_yr)
        sets['w1'].append(dict(label=w.label, epoch=ep(w.epoch), m0=w.mjd0, m1=w.mjd1, L=w.L_yr, parts=[k], sta=st,
                               sta_idx=np.array([I['pos'][x] for x in st], int), sig=s, kind=kd, kscale=ks))

    def combo(t0, t1, frac=1.0, floor=None):
        ks = [k for k, w in W.iterrows() if w.t0 >= pd.Timestamp(t0) and w.t1 <= pd.Timestamp(t1)]
        cnt = pd.Series([s for k in ks for s in I['avail'].get(k, [])]).value_counts()
        st = sorted(cnt.index[cnt >= frac * len(ks)]); m0, m1 = W.mjd0[ks[0]], W.mjd1[ks[-1]]; L = (m1 - m0) / 365.25
        s, kd, kss = sig_window(I, st, L, floor)
        return dict(label=f'{t0}..{t1}', epoch=ep(W.epoch[ks[0]]), m0=m0, m1=m1, L=L, parts=ks, sta=st,
                    sta_idx=np.array([I['pos'][x] for x in st], int), sig=s, kind=kd, kscale=kss)
    e2 = ['2008-06-20', '2010-06-20', '2012-06-20', '2014-06-20', '2016-06-20', '2018-06-20', '2020-06-20', '2021-12-20', '2022-12-20']
    sets['w2'] = [combo(a, b) for a, b in zip(e2[:-1], e2[1:])] + [combo('2022-12-20', '2024-12-05')]
    sets['sec'] = [combo('2008-06-20', '2021-06-20', frac=0.6, floor=STATE_FLOOR)]
    return sets


# ======================================================================== sources and tests
def tf_value(tf, m):
    """cumulative time function at mjd m: ('ramp', t0, dur_yr) -> years elapsed (pattern = rate, mm/yr);
    ('box', t0, dur_d) -> fraction 0..1 (pattern = total slip, mm); ('log', t0, tau_d, tn_d) -> log(1+dt/tau)/log(1+tn/tau)
    (pattern = slip at tn, mm)"""
    m = np.asarray(m, float); k = tf[0]
    if k == 'ramp':
        return np.clip((m - tf[1]) / 365.25, 0.0, tf[2])
    if k == 'box':
        return np.clip((m - tf[1]) / tf[2], 0.0, 1.0)
    if k == 'log':
        return np.log1p(np.clip(m - tf[1], 0.0, None) / tf[2]) / np.log1p(tf[3] / tf[2])
    raise ValueError(tf)


class Injector:
    """Picklable raw-series injection for S1 fit_all(inject=...): f(sta, mjd) -> (n, 3) mm (E, N, U). resp: {sta: (nsrc, 3)
    mm per unit time function}; tfs: list of time functions. Stations without Green's functions get zero."""

    def __init__(self, resp, tfs):
        self.resp = resp; self.tfs = list(tfs)

    def __call__(self, sta, m):
        out = np.zeros((len(m), 3)); R = self.resp.get(sta)
        if R is None:
            return out
        for r, tf in zip(R, self.tfs):
            out += tf_value(tf, m)[:, None] * r[None, :]
        return out


def shelly_on_mesh(P):
    """Shelly et al. (2024) postseismic slip (ps_slip_dist_outfile.txt, m) at our fine-triangle centroids (point in triangle,
    lat/lon) -> mm; convergence rake (c1, forward)"""
    tris, slip, cur = [], [], None
    for ln in open(f'{R0}/data/faults/ffm/shelly2024/ps_slip_dist_outfile.txt'):
        if ln.startswith('>'):
            if cur:
                tris.append(cur[:3])
            slip.append(float(ln.split('-Z')[1])); cur = []
        else:
            lo, la = map(float, ln.split()[:2]); cur.append((lo, la))
    if cur:
        tris.append(cur[:3])
    Tr = np.array(tris); s = np.array(slip)[:len(Tr)]
    la, lo = S0.ll_of_xy(P.fx, P.fy); p = np.c_[lo, la]
    a, b, c = Tr[:, 0], Tr[:, 1], Tr[:, 2]
    v0, v1 = c - a, b - a; v2 = p[:, None, :] - a[None]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d02 = (v2 * v0[None]).sum(2); d12 = (v2 * v1[None]).sum(2); den = d00 * d11 - d01 ** 2
    u = (d11 * d02 - d01 * d12) / den; v = (d00 * d12 - d01 * d02) / den
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    j = np.where(inside.any(1), inside.argmax(1), -1)
    return np.where(j >= 0, s[np.maximum(j, 0)], 0.0) * 1e3


def build_tests(I):
    P = I['Ps'][1]; nf = len(P.fx); m = S1.mjd
    zero = lambda: dict(int=np.zeros(nf), a=np.zeros(39), u=np.zeros(39), s1=0.0, s2=0.0)   # noqa: E731
    sq = lambda xc, yc: P.square(xc, yc)                                  # noqa: E731
    T = {}

    def pat(**kw):
        p = zero(); p.update(kw); return p
    # 1 Roy & Jackson-like
    for nm, (xc, yc, d) in {'1a': (30, -10, '2014-03-10'), '1a_shift': (30, -10, '2014-09-20'), '1b': (30, 10, '2016-12-08'),
                            '1c': (-20, 0, '2014-03-10')}.items():
        msk = sq(xc, yc)
        T[nm] = dict(src=[(pat(int=17.5 * msk), ('ramp', m(d), 2.0))], target=dict(int=msk), wsets=('w1', 'w2'),
                     desc=f'17.5 mm/yr on 20x20 km at ({xc},{yc}) from {d}, 2 yr')
    # 2 Shelly-like afterslip
    sh = shelly_on_mesh(P); t22 = m('2022-12-20') + 0.441; I['shelly_mm'] = sh
    for tau, nm in ((TAU_AFTER, '2'), (3.0, '2_tau3'), (30.0, '2_tau30')):
        T[nm] = dict(src=[(pat(int=sh), ('log', t22, tau, 69.0))], target=dict(int=sh > 0.25 * sh.max()), wsets=('w1', 'w2'),
                     desc=f'Shelly 2-month afterslip (peak {sh.max():.0f} mm), log decay tau {tau:g} d')
    # 3 N/S contrast (forward slip: north -dphi V/2, south +dphi V/2)
    for dp in (0.25, 0.5):
        for shp in ('sharp', 'smooth'):
            w = -np.sign(P.fy) if shp == 'sharp' else -np.clip(P.fy / 5.0, -1, 1)
            p = pat(int=0.5 * dp * V_CONV * w); tg = dict(int=None, contrast=True)
            T[f'3_d{dp}_{shp}'] = dict(src=[(p, ('ramp', m('2017-06-20'), 5.5))], target=tg, wsets=('w1', 'w2'),
                                       desc=f'N/S contrast change dphi {dp} {shp}, 2017-06-20..2022-12-20')
            T[f'3s_d{dp}_{shp}'] = dict(src=[(p, ('ramp', m('2008-06-20'), 13.0))], target=tg, wsets=('sec',),
                                        desc=f'N/S contrast state dphi {dp} {shp}, secular 2008-2021')
    T['3_south_post'] = dict(src=[(pat(int=0.25 * V_CONV * (P.fy < 0)), ('ramp', m('2022-12-20') + 1, 3.0))],
                             target=dict(int=None, contrast=True), wsets=('w1', 'w2'), desc='south unlocks by 0.25 after 2022-12-20')
    # 4 upper-plate extension
    uu = (I['Ps'][2].pan['u']['x0'] >= 10) & (I['Ps'][2].pan['u']['x1'] <= 40)
    for v in (5.0, 10.0):
        base = [(pat(u=v * uu), ('ramp', m('2022-12-20') + 1, 3.0))]
        T[f'4_u{v:g}'] = dict(src=base, target=dict(u=uu), wsets=('w1', 'w2'), desc=f'u LL {v:g} mm/yr on x 10-40 after 2022')
        T[f'4_u{v:g}_after'] = dict(src=base + T['2']['src'], target=dict(u=uu), wsets=('w1', 'w2'),
                                    desc=f'u LL {v:g} mm/yr on x 10-40 + Shelly-like afterslip')
    # 5 swarm episodes
    for nm, d, dur in (('s1', '2014-03-10', 180.0), ('s2', '2015-12-19', 100.0), ('s2', '2015-12-19', 60.0)):
        A = float(I['Ps'][1].pan[nm]['area'][0])
        for mw in ((5.5, 5.9, 6.2) if dur != 60.0 else (5.9,)):
            slip = 10 ** (1.5 * mw + 9.1) / (MU * A * 1e6) * 1e3        # mm
            T[f'5_{nm}_{dur:g}d_M{mw}'] = dict(src=[(pat(**{nm: slip}), ('box', m(d), dur))], target={nm: True}, wsets=('w1', 'w2'),
                                               desc=f'{nm} episode Mw {mw} ({slip / 1e3:.2f} m) over {dur:g} d from {d}')
    return T


def station_resp(I, p):
    """(nsta, 3) mm per unit time function"""
    gr = I['gr']; R = np.einsum('nkf,f->nk', gr['G_int'][:, :, :, 0], p['int'].astype(np.float32)).astype(float)
    R += np.einsum('nkp,p->nk', gr['G_a'][:, :, :, 0], p['a']) + np.einsum('nkp,p->nk', gr['G_u'][:, :, :, 0], p['u'])
    R += gr['G_s1'][:, :, 0, 0] * p['s1'] + gr['G_s2'][:, :, 0, 0] * p['s2']
    return R


def forward(I, test, wins):
    """window data (nsta_all, 3) per window = sum resp x (f(t1) - f(t0)) / L, and the true physical rates per window"""
    resp = [station_resp(I, p) for p, _ in test['src']]; D, truth = [], []
    for w in wins:
        d = np.zeros((len(I['sta_all']), 3)); tr = dict(int=0.0, a=0.0, u=0.0, s1=0.0, s2=0.0)
        for (p, tf), r in zip(test['src'], resp):
            f = (tf_value(tf, w['m1']) - tf_value(tf, w['m0'])) / w['L']; d += r * f
            for kk in tr:
                tr[kk] = tr[kk] + p[kk] * f
        D.append(d); truth.append(tr)
    return D, truth, resp


# ======================================================================== metrics
def target_functional(P, tg):
    """returns (F (npar,), value(truth dict))"""
    if tg.get('contrast'):
        Fs = P.F_avg(P.f_near & (P.fy < 0)); Fn = P.F_avg(P.f_near & (P.fy > 0))
        ws = P.fA * (P.f_near & (P.fy < 0)); wn = P.fA * (P.f_near & (P.fy > 0))
        return Fs - Fn, lambda t: float(np.sum(ws * t['int']) / ws.sum() - np.sum(wn * t['int']) / wn.sum()) if np.ndim(t['int']) else 0.0
    if tg.get('int') is not None:
        msk = np.asarray(tg['int'], bool); w = P.fA * msk
        return P.F_avg(msk), lambda t: float(np.sum(w * t['int']) / w.sum()) if np.ndim(t['int']) else 0.0
    if tg.get('u') is not None:
        sel = np.asarray(tg['u'], float); A = P.pan['u']['area'] * sel
        F = P.F_panels('u', sel, kind='avg')
        return F, lambda t: float(np.sum(A * t['u']) / A.sum()) if np.ndim(t['u']) else 0.0
    for nm in ('s1', 's2'):
        if tg.get(nm):
            return P.F_panels(nm, kind='avg'), lambda t, nm=nm: float(t[nm])
    raise ValueError(tg)


def surf_functionals(P):
    """surface averages (mm/yr): b, c near-fault onshore, offshore, a, u, s1, s2 -> (names, F matrix)"""
    rows = {'b_near': P.F_avg(P.f_near & (P.f_surf == 'b')), 'c_near': P.F_avg(P.f_near & (P.f_surf == 'c')),
            'off': P.F_avg(P.f_off), 'a': P.F_panels('a', kind='avg'), 'u': P.F_panels('u', kind='avg'),
            's1': P.F_panels('s1', kind='avg'), 's2': P.F_panels('s2', kind='avg')}
    return list(rows), np.array(list(rows.values()))


CATS = ('b', 'c', 'off', 'far', 'a', 'u', 's1', 's2')     # b / c / off within FAR_RAD km of the trace, 'far' beyond


def cat_functionals(P):
    d = P.F_categories(FAR_RAD); return np.array([d[c] for c in CATS])


def cat_truth(P, t):
    """true potency rate per category (km^2 mm/yr)"""
    out = []
    for c in CATS:
        if c in ('b', 'c', 'off', 'far'):
            inb = P.f_dtr <= FAR_RAD
            msk = ~inb if c == 'far' else (P.f_cat == c) & inb
            out.append(float(np.sum(P.fA * msk * t['int'])) if np.ndim(t['int']) else 0.0)
        else:
            v = t[c]; out.append(float(np.sum(P.pan[c]['area'] * v)) if np.ndim(v) else float(P.pan[c]['area'][0] * v))
    return np.array(out)


def pattern_weights(P):
    """area weights of the region used for pattern correlations: x -40..60, |y| <= 40 km, offshore included"""
    return P.fA * ((P.fx >= -40) & (P.fx <= 60) & (np.abs(P.fy) <= 40))


def wcorr(a, b, w):
    a = a - np.sum(w * a) / w.sum(); b = b - np.sum(w * b) / w.sum()
    den = np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)); return float(np.sum(w * a * b) / den) if den > 0 else np.nan


def corr_of(corr, kind):
    """correlation model for a window's noise kind: per-kind dict (review 2: rho grows with window length) or a single model"""
    c = CTX['corr'] if isinstance(corr, str) and corr == 'ctx' else corr
    return c[kind] if isinstance(c, dict) else c


def mkop(P, sta_idx, sig, comps=(0, 1, 2), want_R=False, corr='ctx', lam=None, damp=None, kind='1yr'):
    """operator with the chosen regularisation (CTX lam, damping), data covariance model (CTX['corr'], per noise kind) and U
    weighting x U_FACTOR; sig (n, 3) is the TRUE sigma (Cn uses it uninflated)"""
    return H.Operator(P, sta_idx, sig, CTX['lam'] if lam is None else lam, comps, corr_of(corr, kind),
                      eps=1e-4, damp=CTX['damp'] if damp is None else damp, u_factor=U_FACTOR, want_R=want_R)


def run_test(args):
    """one test x window set x noise variant: noise-free and noisy recoveries -> per-window rows and leakage rows"""
    tname, wname, vname = args
    I, test, wins = CTX['I'], CTX['tests'][tname], CTX['wsets'][wname]; scale, comps = VARIANTS[vname]
    nreal = CTX['nreal']; D, truth = CTX['data'][(tname, wname)]
    rng = np.random.default_rng(zlib.crc32(f'{tname}|{wname}|{vname}'.encode()))
    noise = CTX['qn'].draw(rng, nreal, [w['sta_idx'] for w in wins], [w['kscale'] * scale for w in wins],
                           [w['sig'] * scale for w in wins], [w['kind'] for w in wins])
    rows, cum_rec, cum_rec_n, cum_true = [], np.zeros(len(CATS)), np.zeros(len(CATS)), np.zeros(len(CATS))
    for k, w in enumerate(wins):
        P = I['Ps'][w['epoch']]
        op = mkop(P, w['sta_idx'], w['sig'] * scale, comps, kind=w['kind'])
        d = D[k][w['sta_idx']]; m0 = op.solve(d); mn = op.solve(d[None] + noise[k])
        F, val = target_functional(P, test['target']); tv = val(truth[k]); s_post = float(op.fsig(F)[0][0])
        s_noise = float(op.fsig(F, 'noise')[0][0])
        rec0 = float(F @ m0); recn = F @ mn
        sn, SF = surf_functionals(P); ssig = op.fsig(SF, 'noise')[0]; s0v = SF @ m0; snv = SF @ mn
        ssig[sn.index('off')] *= CTX.get('off_infl', 1.0)                 # offshore: empirical rms z of the null (not interpreted)
        Fc = cat_functionals(P); ct = cat_truth(P, truth[k]); cr = Fc @ m0; crn = (Fc @ mn).mean(1)
        cum_true += ct * w['L']; cum_rec += cr * w['L']; cum_rec_n += crn * w['L']
        r_nf = r_n = np.nan
        if np.ndim(truth[k]['int']) and np.any(truth[k]['int'] != 0):
            wt = pattern_weights(P); c1 = P.c1_fine(m0); r_nf = wcorr(c1, truth[k]['int'], wt)
            c1n = P.c1_fine(mn); r_n = float(np.nanmean([wcorr(c1n[:, j], truth[k]['int'], wt) for j in range(min(nreal, 50))]))
        row = dict(test=tname, wset=wname, variant=vname, k=k, label=w['label'], epoch=w['epoch'], L=w['L'], nsta=len(w['sta']),
                   true=tv, rec_nf=rec0, rec_mean=float(recn.mean()), rec_std=float(recn.std()), sig_post=s_post, sig_noise=s_noise,
                   det=(float(np.mean((recn / s_noise > 2) if tv >= 0 else (recn / s_noise < -2))) if s_noise > 0 else np.nan),
                   r_pattern_nf=r_nf, r_pattern_noisy=r_n)
        for j, nm in enumerate(sn):
            row[f'{nm}_nf'] = s0v[j]; row[f'{nm}_mean'] = snv[j].mean(); row[f'{nm}_sig'] = ssig[j]
            row[f'{nm}_fp'] = float(np.mean(np.abs(snv[j]) > 2 * ssig[j])) if ssig[j] > 0 else np.nan
            row[f'{nm}_q95'] = float(np.percentile(np.abs(snv[j]), 95))
        rows.append(row)
    tot = np.sum(np.abs(cum_true))
    leak = dict(test=tname, wset=wname, variant=vname, injected_potency=float(np.sum(cum_true)),
                **{f'true_{c}': cum_true[i] / tot if tot > 0 else np.nan for i, c in enumerate(CATS)},
                **{f'rec_{c}': cum_rec[i] / tot if tot > 0 else np.nan for i, c in enumerate(CATS)},
                **{f'recnoisy_{c}': cum_rec_n[i] / tot if tot > 0 else np.nan for i, c in enumerate(CATS)})
    return rows, leak


def summarise(R):
    """per test / window set / variant: peak window, amplitude ratio, detection, timing, pattern, spread vs sigma"""
    out = []
    for (t, ws, v), g in R.groupby(['test', 'wset', 'variant'], sort=False):
        g = g.sort_values('k'); pk = int(g.true.abs().values.argmax()) if g.true.abs().max() > 0 else 0; r = g.iloc[pk]
        z = g.rec_mean / g.sig_noise; on_true = g.k[g.true.abs() > 0.2 * g.true.abs().max()].tolist() if g.true.abs().max() > 0 else []
        on_rec = g.k[(g.det > 0.5)].tolist()
        out.append(dict(test=t, wset=ws, variant=v, peak_window=r.label, true_peak=r.true, rec_nf_peak=r.rec_nf,
                        amp_ratio_nf=r.rec_nf / r.true if r.true else np.nan, amp_ratio_noisy=r.rec_mean / r.true if r.true else np.nan,
                        sig_post_peak=r.sig_post, sig_noise_peak=r.sig_noise, spread_over_signoise=r.rec_std / r.sig_noise,
                        det_frac_peak=r.det, snr_nf=r.rec_nf / r.sig_noise,
                        windows_true=' '.join(map(str, on_true)), windows_detected=' '.join(map(str, on_rec)),
                        r_pattern_nf=r.r_pattern_nf, r_pattern_noisy=r.r_pattern_noisy, max_abs_z=float(np.nanmax(np.abs(z)))))
    return pd.DataFrame(out)


# ======================================================================== (d) regularisation
def field_error(P, m, truth_int, w):
    c1 = P.c1_fine(m); e = c1 - truth_int[:, None] if c1.ndim == 2 else c1 - truth_int
    den = np.sqrt(np.sum(w * truth_int ** 2)); return np.sqrt(np.sum(w[:, None] * e ** 2, 0) if e.ndim == 2 else np.sum(w * e ** 2)) / den


BLOCK_TARGET = {'1a': 'S', '1a_shift': 'S', '1b': 'N', '1c': 'S', '2': 'S'}   # contrast tests (3*): S - N


def signal_windows(truth, frac=0.3):
    mx = [np.abs(t['int']).max() if np.ndim(t['int']) else 0.0 for t in truth]
    return [k for k, v in enumerate(mx) if v > frac * max(max(mx), 1e-12)]


def run_reg(lam_damp):
    """one (lam, damping): per regularisation test and signal window: noise-free recovered fraction of the target, far-interface
    leakage (potency beyond FAR_RAD km / injected potency), noise sigma / true, field error, misfit, roughness"""
    I = CTX['I']; out = []; lam, damp = lam_damp
    for tname in CTX['reg_tests']:
        for wname in ('w2', 'w1'):
            test, wins = CTX['tests'][tname], CTX['wsets'][wname]; D, truth = CTX['data'][(tname, wname)]
            rng = np.random.default_rng(zlib.crc32(f'reg|{tname}|{wname}'.encode()))
            noise = CTX['qn'].draw(rng, CTX['nreal_reg'], [w['sta_idx'] for w in wins], [w['kscale'] for w in wins], [w['sig'] for w in wins],
                                   [w['kind'] for w in wins])
            for k in signal_windows(truth):
                w = wins[k]; P = I['Ps'][w['epoch']]; op = mkop(P, w['sta_idx'], w['sig'], lam=lam, damp=damp, kind=w['kind'])
                d = D[k][w['sta_idx']]; m0 = op.solve(d); mn = op.solve(d[None] + noise[k]); wt = P.fA * P.f_near
                F, val = target_functional(P, test['target']); tv = val(truth[k]); inj = cat_truth(P, truth[k]).sum()
                Ff = cat_functionals(P)[CATS.index('far')]
                out.append(dict(model='nodal', lam=lam, damp=damp, test=tname, wset=wname, k=k, label=w['label'], true=tv,
                                amp_nf=float(F @ m0) / tv, amp_noisy=float(np.mean(F @ mn)) / tv, far_leak_nf=float(Ff @ m0) / inj,
                                sig_noise_over_true=float(op.fsig(F, 'noise')[0][0]) / abs(tv),
                                err_field_nf=float(field_error(P, m0, truth[k]['int'], wt)),
                                err_field_noisy=float(np.mean(field_error(P, mn, truth[k]['int'], wt))),
                                misfit_noisy=float(op.chi2(d[None] + noise[k], mn)[0] / op.nd),
                                rough_noisy=float(np.linalg.norm(P.Lint @ (mn[:2 * P.nn, 0])))))
    return out


def run_blocks(_=None):
    """coarse alternatives: N / S blocks within FAR_RAD km of the trace (all, or onshore only) + 'far' (+ whole a, u, swarm
    patches), no smoothing. Target = block average (N or S; S - N for contrast tests), compared with BOTH the true area average
    and the block's averaging kernel applied to the true slip (kernel k_f = response of the block estimate to unit c1 slip on
    fine triangle f; kernel average = sum k t / sum k). A block value is a sensitivity-weighted average, not an area average."""
    I = CTX['I']; out = []
    for tname in CTX['reg_tests']:
        for wname in ('w2', 'w1'):
            wins = CTX['wsets'][wname]; D, truth = CTX['data'][(tname, wname)]
            for k in signal_windows(truth):
                w = wins[k]; P = I['Ps'][w['epoch']]; inj = cat_truth(P, truth[k]).sum(); t_int = truth[k]['int']
                G1 = np.moveaxis(I['gr']['G_int'][w['sta_idx']][:, :, :, 0].astype(float), 2, 0)       # (nf, n, 3)
                for bname, Bs in I['Pbv'].items():
                    B = Bs[w['epoch']]
                    op = H.Operator(B, w['sta_idx'], w['sig'], 0.0, corr=corr_of('ctx', w['kind']), eps=1e-4, u_factor=U_FACTOR, want_R=False)
                    Gd = op.data(G1)                                                             # (nd, nf)
                    m0 = op.solve(D[k][w['sta_idx']])
                    area = lambda nm: float(np.sum(P.fA * B.masks[nm] * t_int) / B.area[nm])   # noqa: E731

                    def kern(Fb):
                        kk = (Fb @ op.H) @ Gd; return float(kk @ t_int / kk.sum()), float(kk.sum())
                    bt = BLOCK_TARGET.get(tname)
                    if bt is None:
                        F = B.F_avg_block('S') - B.F_avg_block('N'); tv = area('S') - area('N')
                        ks, ss = kern(B.F_avg_block('S')); kn, sn = kern(B.F_avg_block('N')); tk, ksum = ks - kn, 0.5 * (ss + sn)
                    else:
                        F = B.F_avg_block(bt); tv = area(bt); tk, ksum = kern(F)
                    rec = float(F @ m0)
                    out.append(dict(model=bname, lam=np.nan, damp=np.nan, test=tname, wset=wname, k=k, label=w['label'], true=tv,
                                    true_kernel=tk, kernel_sum=ksum, amp_nf=rec / tv, amp_kernel_nf=rec / tk if tk else np.nan,
                                    far_leak_nf=float(B.F_pot_block('far') @ m0) / inj,
                                    sig_noise_over_true=float(op.fsig(F, 'noise')[0][0]) / abs(tv)))
    return out


def null_functionals(P):
    names, SF = surf_functionals(P)
    extra = {'patch (30,-10)': P.F_avg(P.square(30, -10)), 'patch (30,10)': P.F_avg(P.square(30, 10)),
             'contrast S-N': P.F_avg(P.f_near & (P.fy < 0)) - P.F_avg(P.f_near & (P.fy > 0))}
    return names + list(extra), np.vstack([SF, np.array(list(extra.values()))])


def run_null(args):
    """exhaustive null (random-date null test analogue): every quiet date of the window's noise kind (1-yr, 6-month or 2-month
    vectors; no sign flip: |z| is sign-free) through every window operator; gaps set to 0 (lower bound). z = value / noise
    sigma from Cn (true data covariance of the chosen model)"""
    wname, vname, cov = args; scale, comps = VARIANTS[vname]; corr = CTX['corrs'][cov]; I = CTX['I']; rows = []
    for k, w in enumerate(CTX['wsets'][wname]):
        P = I['Ps'][w['epoch']]; op = mkop(P, w['sta_idx'], w['sig'] * scale, comps, corr=corr, kind=w['kind'])
        X = CTX['qn'].vectors(w['kind'], w['sta_idx']) * w['kscale'][None, None, :] * scale
        gap = ~np.isfinite(X); X[gap] = 0.0
        names, SF = null_functionals(P); sg = op.fsig(SF, 'noise')[0]; V = SF @ op.solve(X)
        for j, nm in enumerate(names):
            if sg[j] <= 0:
                continue
            for d in range(X.shape[0]):
                rows.append(dict(wset=wname, variant=vname, cov=cov, k=k, label=w['label'], kind=w['kind'], date=CTX['qn'].dates[w['kind']][d],
                                 gap_frac=float(gap[d].mean()), surface=nm, value=V[j, d], sig_noise=sg[j], z=V[j, d] / sg[j]))
    return rows


def null_summary(N):
    """per window set / variant / covariance / surface: rms z, fraction |z| > 2 over all quiet dates x windows, and an honest
    95 % upper bound treating the n_dates distinct noise vectors as the independent draws (Clopper-Pearson). All IN-SAMPLE: the
    covariance model was fitted to the same vectors."""
    from scipy.stats import beta

    def one(d):
        nd = d.date.nunique(); fp = np.mean(np.abs(d.z) > 2); k = int(round(fp * nd))
        return pd.Series(dict(n=len(d), n_dates_independent=nd, rms_z=np.sqrt(np.mean(d.z ** 2)), fp_z2=fp,
                              fp_z2_ub95=float(beta.ppf(0.95, k + 1, nd - k)) if k < nd else 1.0, fp_z2_sig1p5=np.mean(np.abs(d.z) > 3),
                              q95_abs_mmyr=np.percentile(np.abs(d.value), 95), note='in-sample'))
    return N.groupby(['wset', 'variant', 'cov', 'surface']).apply(one, include_groups=False).reset_index()


def run_lam_t(lam_t):
    """time smoothing on 1-yr windows (joint per epoch): target error of tests 1a, 1b"""
    I = CTX['I']; out = []
    for tname in ('1a', '1b'):
        wins = CTX['wsets']['w1']; D, truth = CTX['data'][(tname, 'w1')]
        rng = np.random.default_rng(zlib.crc32(f'lamt|{tname}'.encode())); nr = CTX['nreal_reg']
        noise = CTX['qn'].draw(rng, nr, [w['sta_idx'] for w in wins], [w['kscale'] for w in wins], [w['sig'] for w in wins],
                               [w['kind'] for w in wins])
        winp = [dict(epoch=w['epoch'], sta_idx=w['sta_idx'], sig=w['sig'], kind=w['kind']) for w in wins]
        data = [D[k][w['sta_idx']][None] + noise[k] for k, w in enumerate(wins)]
        res = H.invert_history(I['Ps'], winp, data, CTX['lam'], lam_t=lam_t, corr=CTX['corr'], damp=CTX['damp'], u_factor=U_FACTOR)
        F, val = target_functional(I['Ps'][1], CTX['tests'][tname]['target'])
        for k, w in enumerate(wins):
            if w['epoch'] != 1:
                continue
            tv = val(truth[k]); rec = F @ res[k]['m']
            out.append(dict(lam_t=lam_t, test=tname, k=k, true=tv, rec_mean=float(rec.mean()), rec_std=float(rec.std()),
                            rmse=float(np.sqrt(np.mean((rec - tv) ** 2)))))
    return out


# ======================================================================== (a) resolution
def best_window(wins, ep):
    c = [(len(w['sta']), -abs(w['L'] - round(w['L'])), i) for i, w in enumerate(wins) if w['epoch'] == ep]
    return wins[max(c)[2]]


def patch_centres(P, need=0.5):
    cs = []
    for xc in (-30, -10, 10, 30, 50):
        for yc in (-30, -10, 10, 30, 50):
            if np.sum(P.fA * P.square(xc, yc)) >= need * 400.0:
                cs.append((xc, yc))
    return cs


def resolution(I, wsets, lam):
    """returns node table, panel table, summary rows (ours vs pre-registered)"""
    nodes, pans, rows, patches = [], [], [], []
    for ep in (1, 2):
        P = I['Ps'][ep]; cs = patch_centres(I['Ps'][1])
        for Lname, wname in (('1yr', 'w1'), ('2yr', 'w2')):
            w0 = best_window([w for w in wsets[wname] if abs(w['L'] - (1 if Lname == '1yr' else 2)) < 0.1], ep)
            L = 1.0 if Lname == '1yr' else 2.0; sig0, _, _ = sig_window(I, w0['sta'], L)
            sig = sig0 * np.array([1.0, 1.0, U_FACTOR])
            op = mkop(P, w0['sta_idx'], sig0, want_R=True, kind=w0['kind'])
            dR = np.diag(op.R)
            patches.append(patch_recovery(I, P, op, w0, ep, Lname))
            Fnode = _node_F(P); FR = Fnode @ op.R; ii = np.arange(P.nn)
            dc1 = (FR[ii, P.sl['int_p'].start + ii] + FR[ii, P.sl['int_m'].start + ii]) / (2 * P.ca)   # c1 out per unit c1 in, same node
            nodes.append(pd.DataFrame(dict(epoch=ep, L=Lname, node=np.arange(P.nn), x=P.node_xyz[:, 0], y=P.node_xyz[:, 1], z=P.node_xyz[:, 2],
                                           surf=P.node_surf, offshore=P.node_off, diagR=0.5 * (dR[P.sl['int_p']] + dR[P.sl['int_m']]),
                                           diagR_c1=dc1,
                                           sig_node_c1=np.sqrt(np.einsum('ij,ij->i', Fnode @ op.Cm, Fnode)))))
            for nm in ('a', 'u'):
                k = f'{nm}_ll'
                if k in P.sl:
                    pn = P.pan[nm]; s = np.sqrt(np.diag(op.Cm)[P.sl[k]])
                    pans.append(pd.DataFrame(dict(epoch=ep, L=Lname, surf=nm, x0=pn['x0'], x1=pn['x1'], ztop=pn['ztop'], zbot=pn['zbot'],
                                                  diagR=dR[P.sl[k]], sig=s)))
            # functionals: patches, whole N/S, u columns, whole u, whole a
            Fp = np.array([P.F_avg(P.square(xc, yc)) for xc, yc in cs]); sp_, rp = op.fsig(Fp); spn = op.fsig(Fp, 'noise')[0]
            Fn = P.F_avg(P.f_near & (P.f_surf == 'b')); Fs = P.F_avg(P.f_near & (P.f_surf == 'c')); sNS, rNS = op.fsig(np.array([Fn, Fs]))
            sNSn = op.fsig(np.array([Fn, Fs]), 'noise')[0]
            base = dict(epoch=ep, L=Lname, window=w0['label'], nsta=len(w0['sta']), model='smoothed lam %g' % lam)
            for (xc, yc), s, sn in zip(cs, sp_, spn):
                pr = PREREG_PATCH.get((xc, yc)); rows.append(dict(base, quantity=f'patch ({xc},{yc})', ours=s, ours_noise=sn,
                                                                   prereg=(pr[1] if L == 1 else pr[3]) if pr else np.nan))
            rows += [dict(base, quantity='whole N', ours=sNS[0], ours_noise=sNSn[0], prereg=PREREG['whole N'][int(L) - 1]),
                     dict(base, quantity='whole S', ours=sNS[1], ours_noise=sNSn[1], prereg=PREREG['whole S'][int(L) - 1]),
                     dict(base, quantity='r(N,S)', ours=rNS[0, 1], prereg=-0.6)]
            if ep == 2:
                pu = P.pan['u']; cols = [(x, x + 10) for x in (-20, -10, 0, 10, 20, 30)] + [(40, 45)]
                Fu = np.array([P.F_panels('u', ((pu['x0'] >= a) & (pu['x1'] <= b)).astype(float), 'avg') for a, b in cols])
                Fuw = P.F_panels('u', kind='avg'); Faw = P.F_panels('a', kind='avg')
                su, _ = op.fsig(Fu); allF = np.vstack([Fu, Fp, Fuw, Fn, Fs, Faw]); s_all, r_all = op.fsig(allF)
                nu, npch = len(Fu), len(Fp); rup = np.abs(r_all[:nu, nu:nu + npch])
                for (a, b), s, rr in zip(cols, su, rup):
                    lo_hi = PREREG['u 10-km joint'][int(L) - 1]
                    rows.append(dict(base, quantity=f'u column x {a}..{b}', ours=s, prereg=np.mean(lo_hi) if a >= 0 else np.nan))
                    rows.append(dict(base, quantity=f'u column x {a}..{b} max|r| patch', ours=rr.max(), prereg=0.5 if a >= 0 else np.nan))
                iw = nu + npch
                rows += [dict(base, quantity='u whole', ours=s_all[iw], prereg=PREREG['u whole'][int(L) - 1]),
                         dict(base, quantity='|r| u whole, whole N', ours=abs(r_all[iw, iw + 1]), prereg=0.27),
                         dict(base, quantity='a whole', ours=s_all[iw + 3], prereg=np.nan),
                         dict(base, quantity='|r| a whole, whole S', ours=abs(r_all[iw + 3, iw + 2]), prereg=0.75)]
            # check-like: c1 patches without smoothing (+ u 10-km columns ll in epoch 2), whole N / S 2-parameter model
            rows += checklike(I, P, ep, w0, sig, cs, base)
            ck = np.tile(CHECK_NOISE[L], (len(w0['sta']), 1))                 # validation: the final check's noise, U full weight
            rows += [dict(r, model='check-like, check noise') for r in checklike(I, P, ep, w0, ck, cs, base)]
    return (pd.concat(nodes, ignore_index=True), (pd.concat(pans, ignore_index=True) if pans else pd.DataFrame()), pd.DataFrame(rows),
            pd.concat(patches, ignore_index=True))


def patch_recovery(I, P, op, w0, ep, Lname):
    """noise-free recovery of a uniform unit c1 slip-rate change on 20x20 km squares centred on a 10-km grid (forward from the
    fine triangles, so not in the model space): recovered square average / 1 and the noise sigma of that average"""
    G1 = I['gr']['G_int'][w0['sta_idx']][:, :, :, 0]; out = []
    for xc in range(-40, 101, 10):
        for yc in range(-80, 91, 10):
            msk = P.square(xc, yc)
            if np.sum(P.fA * msk) < 0.5 * 400.0:
                continue
            d = np.einsum('nkf,f->nk', G1, msk.astype(np.float32)).astype(float); F = P.F_avg(msk)
            out.append(dict(epoch=ep, L=Lname, xc=xc, yc=yc, recovered=float(F @ op.solve(d)), sig_noise=float(op.fsig(F, 'noise')[0][0]),
                            offshore_frac=float(np.sum(P.fA * msk * P.f_off) / np.sum(P.fA * msk))))
    return pd.DataFrame(out)


def _node_F(P):
    """functional rows = c1 at each node"""
    F = np.zeros((P.nn, P.npar)); i = np.arange(P.nn); F[i, P.sl['int_p'].start + i] = P.ca; F[i, P.sl['int_m'].start + i] = P.ca
    return F


def checklike(I, P, ep, w0, sig, cs, base):
    """the final check's set-up: c1 slip on 20x20 km patches, no smoothing (eps damping only), alone and joint; whole near-fault
    N / S as two uniform-slip unknowns; u 10-km columns (all rows, LL) joint with the patches in Epoch II"""
    gr = I['gr']; G1 = gr['G_int'][w0['sta_idx']][:, :, :, 0].astype(float)          # (n, 3, nfine)
    cols = [np.einsum('nkf,f->nk', G1, P.square(xc, yc).astype(float)) for xc, yc in cs]
    names = [f'patch ({xc},{yc})' for xc, yc in cs]
    ok = np.isfinite(sig); wv = 1.0 / sig[ok]
    def sig_of(cl, eps=1e-6):
        A = np.array([c[ok] * wv for c in cl]).T; N = A.T @ A + eps * np.eye(A.shape[1]); C = np.linalg.inv(N); s = np.sqrt(np.diag(C))
        return s, C / s[:, None] / s[None, :]
    s_alone = [sig_of([c])[0][0] for c in cols]; s_joint, _ = sig_of(cols)
    b = dict(base, model='check-like (patches, no smoothing)'); rows = []
    for nm, (xc, yc), sa, sj in zip(names, cs, s_alone, s_joint):
        pr = PREREG_PATCH.get((xc, yc)); L = 1 if base['L'] == '1yr' else 2
        rows += [dict(b, quantity=nm + ' alone', ours=sa, prereg=(pr[0] if L == 1 else pr[2]) if pr else np.nan),
                 dict(b, quantity=nm, ours=sj, prereg=(pr[1] if L == 1 else pr[3]) if pr else np.nan)]
    L = 1 if base['L'] == '1yr' else 2
    cn = np.einsum('nkf,f->nk', G1, (P.f_near & (P.f_surf == 'b')).astype(float))   # uniform unit c1 slip on each part
    cs_ = np.einsum('nkf,f->nk', G1, (P.f_near & (P.f_surf == 'c')).astype(float))
    s2, r2 = sig_of([cn, cs_])
    rows += [dict(b, quantity='whole N', ours=s2[0], prereg=PREREG['whole N'][L - 1]),
             dict(b, quantity='whole S', ours=s2[1], prereg=PREREG['whole S'][L - 1]), dict(b, quantity='r(N,S)', ours=r2[0, 1], prereg=-0.6)]
    if ep == 2:
        Gu = gr['G_u'][w0['sta_idx']][:, :, :, 0]; pu = P.pan['u']
        ucols = [(x, x + 10) for x in (0, 10, 20, 30)]
        uc = [Gu[:, :, (pu['x0'] >= a) & (pu['x1'] <= bb)].sum(2) for a, bb in ucols]
        sj, rj = sig_of(cols + uc); nP = len(cols)
        for i, (a, bb) in enumerate(ucols):
            rows += [dict(b, quantity=f'u column x {a}..{bb}', ours=sj[nP + i], prereg=np.mean(PREREG['u 10-km joint'][L - 1])),
                     dict(b, quantity=f'u column x {a}..{bb} alone', ours=sig_of([uc[i]])[0][0], prereg=np.mean(PREREG['u 10-km alone'][L - 1])),
                     dict(b, quantity=f'u column x {a}..{bb} max|r| patch', ours=np.abs(rj[nP + i, :nP]).max(), prereg=0.5)]
        uw = Gu.sum(2); s3, r3 = sig_of([cn, cs_, uw])
        rows += [dict(b, quantity='u whole', ours=s3[2], prereg=PREREG['u whole'][L - 1]),
                 dict(b, quantity='|r| u whole, whole N', ours=abs(r3[2, 0]), prereg=0.27)]
        Ga = gr['G_a'][w0['sta_idx']][:, :, :, 0].sum(2); s4, r4 = sig_of([cn, cs_, Ga])
        rows += [dict(b, quantity='a whole', ours=s4[2], prereg=np.nan), dict(b, quantity='|r| a whole, whole S', ours=abs(r4[2, 1]), prereg=0.75)]
    return rows


# ======================================================================== (c) leave-one-out
def run_loo(drop):
    I = CTX['I']; wins = CTX['wsets']['w2']; out = []
    dset = set(drop if isinstance(drop, (list, tuple)) else [drop])
    if drop == 'north':
        dset = {s for s in I['sta_all'] if I['gr']['sta_y'][I['pos'][s]] > 0}
    elif drop == 'south':
        dset = {s for s in I['sta_all'] if I['gr']['sta_y'][I['pos'][s]] < 0}
    for tname in CTX['loo_tests']:
        D, truth = CTX['data'][(tname, 'w2')]; F_val = [target_functional(I['Ps'][w['epoch']], CTX['tests'][tname]['target']) for w in wins]
        tv = np.array([F_val[k][1](truth[k]) for k in range(len(wins))]); k = int(np.abs(tv).argmax()); w = wins[k]
        keep = np.array([s not in dset for s in w['sta']]); P = I['Ps'][w['epoch']]
        op = mkop(P, w['sta_idx'][keep], w['sig'][keep], kind=w['kind'])
        m0 = op.solve(D[k][w['sta_idx'][keep]]); F = F_val[k][0]
        out.append(dict(drop=drop if isinstance(drop, str) else '+'.join(drop), n_dropped=int((~keep).sum()), test=tname, window=w['label'],
                        true=tv[k], rec_nf=float(F @ m0), ratio=float(F @ m0) / tv[k], sig_post=float(op.fsig(F)[0][0]),
                        sig_noise=float(op.fsig(F, 'noise')[0][0])))
    return out


# ======================================================================== full pipeline (tests 1-2)
def pipeline(I, tests, a, out):
    """baseline S1 fit (no injection) and one injected full-pipeline run per PIPE_TESTS (CME precomputed: injection ~0 at the
    168-479 km far stations); returns base result, {test: dict(T, VT, scan)}"""
    from multiprocessing import Pool
    opt = S1.options((['--smoke', '--tau', '300'] if a.smoke else []) + ['--procs', str(a.procs)])
    near, far = S1.station_lists(a.smoke); t0 = time.time()
    tmp = f'{out}/s2_pipeline_tmp'
    base = S1.fit_all(near, far, tmp, opt, inject=None, write=False)
    print(f'pipeline baseline: {len(near)} near stations, {time.time() - t0:.0f} s', flush=True)
    CTX['pipe'] = dict(near=near, far=far, opt=S1.options((['--smoke', '--tau', '300'] if a.smoke else []) + ['--procs', '1']),
                       cmes=base['cmes'], tmp=tmp)
    inj = {t: make_injector(I, tests[t]) for t in PIPE_TESTS if t in tests}
    CTX['pipe']['inj'] = inj
    with Pool(min(a.procs, len(inj))) as p:
        res = dict(zip(inj, p.map(_pipe_one, list(inj))))
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    print(f'pipeline injections done, {time.time() - t0:.0f} s', flush=True)
    return base, res


def make_injector(I, test):
    resp = [station_resp(I, p) for p, _ in test['src']]
    R = {s: np.array([r[i] for r in resp]) for i, s in enumerate(I['sta_all'])}
    inj = Injector(R, [tf for _, tf in test['src']])
    import pickle
    pickle.dumps(inj)                                                     # must be picklable for S1 (should-fix g)
    return inj


def _pipe_one(tname):
    c = CTX['pipe']; r = S1.fit_all(c['near'], c['far'], c['tmp'], c['opt'], inject=c['inj'][tname], write=False, cme_pre=c['cmes'])
    return dict(T=r['T'][r['T'].set == 'near'][['sta', 'comp', 'k', 'v_raw', 'coverage']], VT=r['VT'], scan=r['scan'])


def pipeline_amp(base, res):
    """network amplitudes (every tau) baseline vs injected: how much of each injection the trajectory model's network terms take"""
    rows = []; sb = base['scan'].set_index('tau_d')
    for t, r in res.items():
        si = r['scan'].set_index('tau_d')
        for tau in si.index:
            for c in [c for c in si.columns if c.startswith('amp_')]:
                rows.append(dict(test=t, tau_d=tau, column=c[4:], amp_base=sb.loc[tau, c], amp_injected=si.loc[tau, c],
                                 shift=si.loc[tau, c] - sb.loc[tau, c]))
    return pd.DataFrame(rows)


def full_data(I, base, res, wsets, tau=None):
    """full-pipeline window data (injected minus baseline v_raw; per tau from the by-tau tables, or the central tau) -> w1 / w2
    data dict like CTX['data'] (stations / windows missing -> forward value) and the number of stations with full data"""
    W = I['W']; out = {}
    for t, r in res.items():
        if tau is None:
            Tb = base['T'][base['T'].set == 'near'].set_index(['sta', 'comp', 'k']).v_raw; Ti = r['T'].set_index(['sta', 'comp', 'k']).v_raw
        else:
            Tb = base['VT'][base['VT'].tau_d == tau].set_index(['sta', 'comp', 'k']).v_raw
            Ti = r['VT'][r['VT'].tau_d == tau].set_index(['sta', 'comp', 'k']).v_raw
        dv = (Ti - Tb).dropna().reset_index()
        A = np.full((len(W), len(I['sta_all']), 3), np.nan)
        A[dv.k.values, [I['pos'][s] for s in dv.sta], [H.COMP.index(c) for c in dv.comp]] = dv.v_raw.values
        for wname in ('w1', 'w2'):
            if (t, wname) not in CTX['data_fwd']:
                continue
            Df, tr = CTX['data_fwd'][(t, wname)]; D = []
            for w, df in zip(wsets[wname], Df):
                Ls = W.L_yr.values[w['parts']]; v = np.nansum(A[w['parts']] * Ls[:, None, None], 0) / Ls.sum()
                bad = np.isnan(A[w['parts']]).any(0); D.append(np.where(bad, df, v))
            out[(t, wname)] = (D, tr, int(dv.sta.nunique()))
    return out


def pipeline_recovery(I, base, res, wsets):
    """noise-free recovered target at the peak 2-yr window from forward, linear_response and full-pipeline data (every tau)"""
    rows = []; taus = sorted(base['VT'].tau_d.unique()); lin = linear_data(I, base, {t: CTX['tests'][t] for t in res}, wsets)
    srcs = [('forward', CTX['data_fwd'], 0), ('linear', lin, 0)]
    for tau in taus:
        fd = full_data(I, base, res, wsets, tau); srcs.append((f'full tau {tau:g}', {k: v[:2] for k, v in fd.items()}, max(v[2] for v in fd.values())))
    for t in res:
        wins = wsets['w2']; _, truth = CTX['data_fwd'][(t, 'w2')]
        F_val = [target_functional(I['Ps'][w['epoch']], CTX['tests'][t]['target']) for w in wins]
        tv = np.array([F_val[k][1](truth[k]) for k in range(len(wins))]); k = int(np.abs(tv).argmax()); w = wins[k]
        op = mkop(I['Ps'][w['epoch']], w['sta_idx'], w['sig'], kind=w['kind'])
        for nm, dd, nfull in srcs:
            if (t, 'w2') in dd:
                rec = float(F_val[k][0] @ op.solve(dd[(t, 'w2')][0][k][w['sta_idx']]))
                rows.append(dict(test=t, window=w['label'], data=nm, n_full_stations=nfull, true=tv[k], rec_nf=rec, ratio=rec / tv[k]))
    return pd.DataFrame(rows)


def pipeline_compare(I, base, res, tests, wins):
    rows = []
    Tb = base['T'][base['T'].set == 'near'].set_index(['sta', 'comp', 'k']).v_raw
    for t, r in res.items():
        full = (r['T'].set_index(['sta', 'comp', 'k']).v_raw - Tb).rename('full')
        lin = S1.linear_response(base['res'], CTX['pipe']['inj'][t]).set_index(['sta', 'comp', 'k']).dv.rename('linear')
        D, _ = CTX['data_fwd'][(t, 'w1')]
        fw = pd.Series({(s, c, k): D[k][I['pos'][s], j] for k in range(len(wins)) for s in set(full.index.get_level_values(0))
                        for j, c in enumerate(H.COMP)}, name='forward')
        df = pd.concat([full, lin, fw], axis=1).dropna().reset_index(); df.columns = ['sta', 'comp', 'k', 'full', 'linear', 'forward']
        df['test'] = t; rows.append(df)
    return pd.concat(rows, ignore_index=True)


def linear_data(I, base, tests, wsets):
    """S1 linear_response of each test signal (baseline trajectory model, amplitudes fixed) -> w1 window data; w2 = L-weighted
    mean of its w1 parts; stations / windows missing -> forward value"""
    W = I['W']; out = {}
    for t, test in tests.items():
        if not test['src'] or not ({'w1', 'w2'} & set(test['wsets'])):
            continue
        inj = make_injector(I, test); lr = S1.linear_response(base['res'], inj)
        A = np.full((len(W), len(I['sta_all']), 3), np.nan)
        A[lr.k.values, [I['pos'][s] for s in lr.sta], [H.COMP.index(c) for c in lr.comp]] = lr.dv.values
        for wname in ('w1', 'w2'):
            if (t, wname) not in CTX['data_fwd']:
                continue
            Df, tr = CTX['data_fwd'][(t, wname)]; D = []
            for w, df in zip(wsets[wname], Df):
                Ls = W.L_yr.values[w['parts']]; v = np.nansum(A[w['parts']] * Ls[:, None, None], 0) / Ls.sum()
                bad = np.isnan(A[w['parts']]).any(0); D.append(np.where(bad, df, v))
            out[(t, wname)] = (D, tr)
    return out


# ======================================================================== figures
def coast_xy():
    c = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv'); return [S0.to_xy(g.lat.values, g.lon.values) for _, g in c.groupby('seg')]


def map_axes(ax, I, stas=None, xl=(-60, 110), yl=(-85, 95)):
    for cx, cy in CTX['coast']:
        ax.plot(cx, cy, color='0.35', lw=0.7)
    ax.plot([S0.FX0, S0.FX1], [0, 0], color='k', lw=1.5)
    if stas is not None:
        ii = [I['pos'][s] for s in stas]; ax.plot(I['gr']['sta_x'][ii], I['gr']['sta_y'][ii], 'k^', ms=3.5, mfc='w', mew=0.7)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal')


def tri_of(I, ep):
    geo = I['geo']; return (geo['tri'], geo['nodes']) if ep == 1 else (geo['tri2'], geo['nodes'][geo['nodes2_src']])


def fig_resolution(I, Nd, Pn, Pr, wsets, fn):
    """per epoch: diag R of the nodal model (1-yr, 2-yr), recovered fraction of a 20x20 km uniform patch (2-yr), fault panels"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.75]), constrained_layout=True)
    for i, ep in enumerate((1, 2)):
        tri, nd = tri_of(I, ep); en = 'I' if ep == 1 else 'II'
        for j, L in enumerate(('1yr', '2yr')):
            a = ax[i, j]; g = Nd[(Nd.epoch == ep) & (Nd.L == L)].sort_values('node')
            im = a.tripcolor(nd[:, 0], nd[:, 1], tri, g.diagR_c1.values, shading='gouraud', cmap='magma_r', vmin=0,
                             vmax=max(0.02, float(np.percentile(Nd.diagR_c1, 99))))
            w0 = best_window([w for w in wsets['w1' if L == '1yr' else 'w2'] if abs(w['L'] - (1 if L == '1yr' else 2)) < 0.1], ep)
            map_axes(a, I, w0['sta']); a.set_title(f'Epoch {en}, {L}: c1 resolution diagonal (nodes), {len(w0["sta"])} stations', fontsize=9)
            a.set_xlabel('x along strike (km)'); a.set_ylabel('y across strike (km, + NNW)')
        fig.colorbar(im, ax=ax[i, :2], shrink=0.7, label='diag R (c1)')
        a = ax[i, 2]; g = Pr[(Pr.epoch == ep) & (Pr.L == '2yr')]
        im = a.scatter(g.xc, g.yc, c=g.recovered, s=95, marker='s', cmap='viridis', vmin=0, vmax=1)
        map_axes(a, I); a.set_title(f'Epoch {en}, 2yr: recovered fraction, 20x20 km patch (noise-free)', fontsize=9)
        fig.colorbar(im, ax=a, shrink=0.7, label='recovered / injected patch average')
        a = ax[i, 3]
        if ep == 2 and len(Pn):
            import matplotlib.colors as mc
            nrm = mc.Normalize(0, 0.5); h = Pn[(Pn.epoch == 2) & (Pn.L == '2yr')]
            for r in h.itertuples():
                a.add_patch(plt.Rectangle((r.x0, r.ztop), r.x1 - r.x0, r.zbot - r.ztop, fc=plt.cm.magma_r(nrm(r.diagR)), ec='w', lw=0.5))
            a.set_xlim(-22, 47); a.set_ylim(32, 0); a.set_aspect('equal'); a.set_xlabel('x (km)'); a.set_ylabel('depth (km)')
            fig.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap='magma_r'), ax=a, shrink=0.7, label='diag R')
            a.set_title('Epoch II 2yr: u above, a below the interface', fontsize=9)
        else:
            a.axis('off')
    fig.suptitle(f'S2 resolution of slip-rate changes (lam {CTX["lam"]:g}, damping {CTX["damp"]:g} x lam)', fontsize=11)
    fig.savefig(fn, dpi=100); plt.close(fig)


def fig_prereg(S, fn):
    """check-like set-up only: ours with our noise, ours with the check's noise (code validation), pre-registered"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q = S[S.model.str.startswith('check') & np.isfinite(S.prereg) & ~S.quantity.str.contains(r'\|r\||r\(N|alone', regex=True)]
    q = q[(q.epoch == 1) | q.quantity.str.startswith('u ')]
    keys = list(dict.fromkeys(q.quantity)); yy = np.arange(len(keys))
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.4 * len(keys) + 1.8), sharey=True)
    for a, L in zip(ax, ('1yr', '2yr')):
        for i, k in enumerate(keys):
            g = q[(q.quantity == k) & (q.L == L)]
            o = g[g.model == 'check-like (patches, no smoothing)']; c = g[g.model == 'check-like, check noise']
            if len(o):
                a.plot(o.ours.values[0], i, 'o', color='#D55E00', ms=7)
            if len(c):
                a.plot(c.ours.values[0], i, 'o', mfc='none', mec='#0072B2', ms=7, mew=1.5)
            if len(g):
                a.plot(g.prereg.values[0], i, '|', color='k', ms=14, mew=2.5)
        a.set_xscale('log'); a.set_xlabel('1-sigma of the slip-rate change (mm/yr)'); a.grid(alpha=0.3)
        a.set_title(f'{L} windows', fontsize=10)
    ax[0].plot([], [], '|', color='k', ms=10, mew=2.5, label='pre-registered (final check)')
    ax[0].plot([], [], 'o', mfc='none', mec='#0072B2', label='our code, check noise')
    ax[0].plot([], [], 'o', color='#D55E00', label='our code, our S1 noise')
    ax[0].legend(fontsize=8, loc='lower right'); ax[0].set_yticks(yy); ax[0].set_yticklabels(keys, fontsize=8); ax[0].invert_yaxis()
    fig.suptitle('S2: with the check\'s noise our code is within ~2x of the pre-registered sigma (patch (30,30) ~2x worse: different '
                 'tiling); our S1 noise raises sigma further', fontsize=9)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_recovery(I, R, wsets, fn):
    """noise-free recovered vs true c1 field at the peak 2-yr window (true-scale maps)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = [t for t in ('1a', '1b', '1c', '2', '3_d0.5_sharp', '3_south_post') if (t, 'w2') in CTX['data']]
    fig, ax = plt.subplots(2, len(show), figsize=(3.6 * len(show), 7.5), squeeze=False, constrained_layout=True)
    for i, t in enumerate(show):
        D, truth = CTX['data'][(t, 'w2')]; g = R[(R.test == t) & (R.wset == 'w2') & (R.variant == 'x1')].sort_values('k')
        k = int(g.true.abs().values.argmax()); w = wsets['w2'][k]; P = I['Ps'][w['epoch']]
        op = mkop(P, w['sta_idx'], w['sig'], kind=w['kind'])
        m0 = op.solve(D[k][w['sta_idx']]); vmax = max(np.abs(truth[k]['int']).max(), 1e-6)
        for j, (val, ttl) in enumerate(((truth[k]['int'], 'injected'), (P.c1_fine(m0), 'recovered, noise-free'))):
            a = ax[j, i]; im = a.scatter(P.fx, P.fy, c=val, s=1.5, cmap='RdBu_r', vmin=-vmax, vmax=vmax, rasterized=True)
            map_axes(a, I, w['sta'] if j else None); a.set_title(f'{t} {ttl}\n{w["label"]}', fontsize=8); a.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax[:, i], orientation='horizontal', shrink=0.8, label='c1 (mm/yr, + forward)')
    fig.suptitle(f'S2 synthetic recovery tests, 2-yr windows (lam {CTX["lam"]:g}, damping {CTX["damp"]:g} x lam): smoothed estimates '
                 'recover only part of the amplitude; offshore (1c) not interpreted', fontsize=10)
    fig.savefig(fn, dpi=100); plt.close(fig)


def fig_timeseries(R, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tests = [t for t in R.test.unique() if not t.startswith('3s_')]
    n = len(tests); nc = 4; nr = int(np.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(16, 2.6 * nr), squeeze=False)
    for a, t in zip(ax.ravel(), tests):
        for ws, col in (('w1', '#0072B2'), ('w2', '#D55E00')):
            g = R[(R.test == t) & (R.wset == ws) & (R.variant == 'x1')].sort_values('k')
            lab = g.label.str.slice(0, 4).astype(int).values + 0.5 * g.L.values
            a.step(lab, g.true, where='mid', color='k', lw=1)
            a.errorbar(lab, g.rec_mean, yerr=g.rec_std, fmt='o', color=col, ms=3, lw=0.8, label=f'{ws} mean +- spread')
        a.axvline(2022.97, color='r', lw=0.6, ls='--'); a.set_title(t, fontsize=8); a.tick_params(labelsize=7)
    for a in ax.ravel()[n:]:
        a.axis('off')
    ax[0, 0].legend(fontsize=6)
    fig.suptitle('S2: target quantity per window, injected (black) vs recovered (noise x1; blue 1-yr S1 windows, orange 2-yr)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_leakage(L, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = L[(L.wset == 'w2') & (L.variant == 'x1') & (L.test != '6_null')]
    M = g[[f'rec_{c}' for c in CATS]].values; Tm = g[[f'true_{c}' for c in CATS]].values
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(g) + 2))
    im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:+.2f}', ha='center', va='center', fontsize=6, fontweight='bold' if abs(Tm[i, j]) > 0.1 else 'normal')
    ax.set_xticks(range(len(CATS))); ax.set_xticklabels([c if c != 'off' else 'off\n(not interpreted)' for c in CATS], fontsize=8)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([t if t != '1c' else '1c (offshore, not interpreted)' for t in g.test], fontsize=7)
    plt.colorbar(im, ax=ax, label='recovered potency / injected potency (bold = injected surface)')
    ax.set_title('S2 leakage matrix (2-yr windows, noise-free, cumulative potency)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_null(NS, fn):
    """exhaustive null: fraction |z| > 2 per surface, diagonal vs parametric data covariance"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = NS[NS.variant == 'x1']; sn = list(dict.fromkeys(g.surface)); fig, ax = plt.subplots(figsize=(12, 4.2)); w = 0.14; i = 0
    for ws in ('w1', 'w2'):
        for cov, hatch in (('diag', ''), ('pooled', '..'), ('param', '//')):
            h = g[(g.wset == ws) & (g['cov'] == cov)].set_index('surface').reindex(sn)
            ax.bar(np.arange(len(sn)) + (i - 2.5) * w, h.fp_z2, w, hatch=hatch, color='#0072B2' if ws == 'w1' else '#D55E00', alpha=0.85,
                   label=f'{ws} ({"1-yr" if ws == "w1" else "2-yr"}), {cov} covariance'); i += 1
    ax.axhline(0.0455, color='k', ls='--', lw=1, label='nominal 4.6 %')
    ax.set_xticks(range(len(sn))); ax.set_xticklabels([x if x != 'off' else 'off (raw; not interpreted)' for x in sn], rotation=25, fontsize=7)
    ax.set_ylabel('fraction |z| > 2 (all quiet dates x windows)')
    ax.text(0.01, 0.97, '2-yr windows: n = 8 independent 1-yr vectors, in-sample -> 95 % upper bound ~31 % for 0 hits; not a pass',
            transform=ax.transAxes, fontsize=7, va='top')
    ax.legend(fontsize=7, ncol=3); ax.set_title('S2 null test, exhaustive over the real quiet-window noise vectors', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


def fig_loo(Lo, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tests = Lo.test.unique(); fig, ax = plt.subplots(len(tests), 1, figsize=(14, 2.4 * len(tests)), squeeze=False)
    for a, t in zip(ax[:, 0], tests):
        g = Lo[Lo.test == t].reset_index(drop=True)
        col = ['#D55E00' if d in NAMED or d in ('north', 'south', 'none') else '0.5' for d in g['drop']]
        a.bar(range(len(g)), g.ratio, color=col); a.errorbar(range(len(g)), g.ratio, yerr=g.sig_noise / np.abs(g.true), fmt='none', ecolor='k', lw=0.5)
        a.axhline(1, color='k', lw=0.6); a.set_xticks(range(len(g))); a.set_xticklabels(g['drop'], rotation=90, fontsize=6)
        a.set_ylabel('recovered / true'); a.set_title(f'test {t} ({g.window[0]}), noise-free, bars +- noise sigma / true', fontsize=8)
    fig.suptitle('S2 leave-one-station-out (named in advance: P160, P161, P168; plus leave-north-out / leave-south-out)', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_reg(Rg, fn):
    """recovered fraction, far-interface leakage and noise sigma / true vs lam (lines: damping, 20-km nodal model), 2-yr signal
    windows; horizontal lines: block models (30-km blocks, onshore blocks; dotted = block estimate / kernel-weighted truth)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = Rg[Rg.wset == 'w2']; tests = list(dict.fromkeys(g.test))
    rows = (('amp_nf', 'recovered / true (noise-free)'), ('far_leak_nf', f'far-interface leakage (> {FAR_RAD:g} km)'),
            ('sig_noise_over_true', 'noise sigma / true'))
    bstyle = {f'blocks {FAR_RAD:g} km': ('k', '--'), f'onshore blocks {FAR_RAD:g} km': ('#CC79A7', '-.')}
    fig, ax = plt.subplots(3, len(tests), figsize=(3.8 * len(tests), 8.8), squeeze=False)
    for j, t in enumerate(tests):
        h = g[g.test == t]; nod = h[h.model == 'nodal']; lams = sorted(nod.lam.unique())
        for i, (col, lab) in enumerate(rows):
            a = ax[i, j]
            for dmp, q in nod.groupby('damp'):
                m = q.groupby('lam')[col].mean(); a.plot(m.index, m.values, 'o-', ms=3, label=f'20-km patches (nodal), damping {dmp:g} x lam')
            for bn, (cl, ls) in bstyle.items():
                b = h[h.model == bn]
                if len(b):
                    a.axhline(b[col].mean(), color=cl, ls=ls, lw=1.3, label=bn + ' (vs area average)')
                    if col == 'amp_nf':
                        a.axhline(b.amp_kernel_nf.mean(), color=cl, ls=':', lw=1.3, label=bn + ' (vs kernel-weighted truth)')
            if i < 2:
                a.axhline(1.0 if col == 'amp_nf' else 0.0, color='0.6', lw=0.6)
            a.set_xscale('log'); a.set_xticks(lams); a.set_xticklabels([f'{v:g}' for v in lams], fontsize=7); a.minorticks_off()
            if j == 0:
                a.set_ylabel(lab, fontsize=8)
            if i == 0:
                a.set_title(f'test {t}', fontsize=9)
            if i == 2:
                a.set_xlabel('lam (Laplacian weight)'); a.set_yscale('log')
    ax[0, 0].legend(fontsize=5.5)
    fig.suptitle('S2: amplitude bias and leakage vs regularisation, 20-km patches vs blocks (2-yr windows) - for the user to choose', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def fig_pipeline(Cmp, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tests = Cmp.test.unique(); fig, ax = plt.subplots(1, len(tests), figsize=(4 * len(tests), 4), squeeze=False)
    for a, t in zip(ax[0], tests):
        g = Cmp[(Cmp.test == t) & (Cmp.comp != 'U')]; lim = max(np.abs(g[['full', 'linear', 'forward']].values).max(), 0.1)
        a.plot(g.forward, g.full, 'o', ms=3, label='full pipeline'); a.plot(g.forward, g.linear, 'x', ms=3, label='linear_response')
        a.plot([-lim, lim], [-lim, lim], 'k-', lw=0.5); a.set_xlabel('forward window rate (mm/yr)'); a.set_ylabel('recovered window velocity change')
        a.set_title(f'test {t}, E/N', fontsize=9); a.legend(fontsize=7)
    fig.suptitle('S2 tests 1-2 through the full S1 pipeline vs the linear paths', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


# ======================================================================== main
def fit_noise_model(I, qn):
    """review MF3: parametric covariance sigma_i sigma_j [rho + (1 - rho) exp(-d/ell)] per component, fitted (ML grid) on the
    standardised 1-yr, 6-month and 2-month quiet vectors, separately and jointly (rho, ell shared; scale a per kind)"""
    near = sorted(set(I['T'].sta)); ii = np.array([I['pos'][s] for s in near])
    e, n = I['gr']['sta_e'][ii], I['gr']['sta_n'][ii]; dist = np.hypot(e[:, None] - e[None, :], n[:, None] - n[None, :])
    sets = {}
    for kind in qn.kinds:
        ref = np.array([float(S1.sig_dv(H.KIND_L[kind], c, I['table'])) for c in H.COMP])
        fac = np.array([[I['sfac'].get((s, c), 1.0) for c in H.COMP] for s in near])
        sets[kind] = qn.vectors(kind, ii) / (ref[None, None, :] * fac[None])
    NM = H.fit_corr_model(sets, dist)
    e0, n0 = I['gr']['sta_e'], I['gr']['sta_n']
    pooled = H.CorrModel(e0, n0, {c: tuple(NM[(NM.comp == c) & NM.fit.str.startswith('joint')][['rho', 'ell_km']].values[0]) for c in H.COMP})
    perkind = {k: H.CorrModel(e0, n0, {c: tuple(NM[(NM.comp == c) & (NM.fit == k)][['rho', 'ell_km']].values[0]) for c in H.COMP})
               for k in qn.kinds}                                      # review 2: pooling rejected; windows >= 1 yr use '1yr'
    asc = {(r.fit, r.comp): float(r.a) for r in NM[~NM.fit.str.startswith('joint')].itertuples()}   # own scale a per kind
    return NM, perkind, pooled, asc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--damp', default='0'); ap.add_argument('--nreal', type=int, default=200); ap.add_argument('--lam', default='auto')
    ap.add_argument('--data', default='auto', choices=['auto', 'linear', 'forward'],
                    help='auto: forward in smoke; production = full-pipeline data for PIPE_TESTS, linear_response for the rest')
    ap.add_argument('--no-pipeline', action='store_true')
    ap.add_argument('--cov', default='param', choices=['param', 'pooled', 'diag', 'emp'],
                    help='data covariance: param = rho/ell/a fitted per noise kind (default; windows >= 1 yr use the 1-yr fit), '
                         'pooled = one fit for all kinds (rejected, comparison), diag, emp (sensitivity)')
    ap.add_argument('--lam-t-grid', default='', help='comma list of time-smoothing weights to test on 1-yr windows')
    a = ap.parse_args(); a.procs = min(a.procs, 6)
    from multiprocessing import Pool
    t00 = time.time(); out = f'{OUT0}/smoke' if a.smoke else OUT0; sfx = '_smoke' if a.smoke else ''
    os.makedirs(out, exist_ok=True)
    nreal = min(a.nreal, 10) if a.smoke else a.nreal
    I = load_inputs(a)
    qn = H.QuietNoise(f'{OUT0}/s1_quiet_dv.npz', I['sta_all'], npz_short=NPZ_SHORT if os.path.exists(NPZ_SHORT) else None)
    NM, cm, pooled, asc = fit_noise_model(I, qn); I['ascale'] = asc; NM.to_csv(f'{out}/s2_noise_model.csv', index=False)
    print('noise model (per component and noise kind; joint rows = pooled fit, rejected by the review, kept as a comparison):\n'
          + NM.round(3).to_string(index=False), flush=True)
    wsets = window_sets(I); tests = build_tests(I)
    if a.smoke:
        keep = ['1a', '1a_shift', '1b', '1c', '2', '2_tau3', '3_d0.5_sharp', '3s_d0.5_sharp', '3_south_post', '4_u10', '4_u10_after',
                '5_s1_180d_M5.9', '5_s2_100d_M5.9']
        tests = {k: v for k, v in tests.items() if k in keep}
    for nm, ws in wsets.items():
        print(f'window set {nm}: ' + '; '.join(f'{w["label"]} L {w["L"]:.2f} n {len(w["sta"])} {w["kind"]}' for w in ws), flush=True)
    corrs = {'diag': None, 'param': cm, 'pooled': pooled, 'emp': H.empirical_corr(f'{OUT0}/s1_quiet_dv.npz', I['sta_all'])}
    CTX.update(I=I, tests=tests, wsets=wsets, nreal=nreal, coast=coast_xy(), qn=qn, corrs=corrs, corr=corrs[a.cov])
    data = {}
    for t, test in tests.items():
        for wn in test['wsets']:
            D, tr, _ = forward(I, test, wsets[wn]); data[(t, wn)] = (D, tr)
    CTX['data'] = data; CTX['data_fwd'] = dict(data); CTX['data_path'] = 'forward'
    # ---- full pipeline (tests 1-2, 2014-03-10 starts, shifted control) and the data path
    base = pres = None
    if not a.no_pipeline:
        base, pres = pipeline(I, tests, a, out)
    path = a.data if a.data != 'auto' else ('forward' if (a.smoke or base is None) else 'full+linear')
    if path in ('linear', 'full+linear'):
        assert base is not None, '--data linear needs the pipeline baseline (drop --no-pipeline)'
        CTX['data'].update(linear_data(I, base, tests, wsets))
    if path == 'full+linear':                                           # linear_response is invalid near 2014 (S1 docstring)
        CTX['data'].update({k: v[:2] for k, v in full_data(I, base, pres, wsets).items()})
    CTX['data_path'] = path; print(f'data path: {path}', flush=True)
    # ---- (d) regularisation: provisional automatic choice + the amplitude / leakage table for the user
    CTX['reg_tests'] = ['1a', '1b', '2', '3_d0.5_sharp']; CTX['nreal_reg'] = 5 if a.smoke else 50
    grid = [(l, d) for l in ((0.02, 0.1, 0.5) if a.smoke else LAM_GRID) for d in DAMP_GRID]
    with Pool(a.procs) as p:
        Rg = pd.DataFrame([r for rr in p.map(run_reg, grid) for r in rr] + run_blocks())
    crit = Rg[(Rg.wset == 'w2') & (Rg.model == 'nodal')].groupby(['lam', 'damp']).err_field_noisy.mean()
    lam, damp = crit.idxmin()
    if a.lam != 'auto':
        lam, damp = float(a.lam), float(a.damp)
    CTX['lam'], CTX['damp'] = float(lam), float(damp)
    print('regularisation (mean near-fault field error, 2-yr windows, noisy; rows lam, columns damping / lam):\n' +
          crit.unstack().round(3).to_string() + f'\n -> provisional lam {lam:g}, damping {damp:g} x lam (criterion to be chosen by the user)', flush=True)
    Rg.to_csv(f'{out}/s2_regularisation.csv', index=False)
    if a.lam_t_grid:
        lts = [float(x) for x in a.lam_t_grid.split(',')]
        with Pool(min(a.procs, len(lts))) as p:
            LT = pd.DataFrame([r for rr in p.map(run_lam_t, lts) for r in rr])
        LT.to_csv(f'{out}/s2_time_smoothing.csv', index=False)
        print('time smoothing (rmse of the target, 1-yr windows, Epoch I):\n' + LT.groupby(['lam_t', 'test']).rmse.mean().round(2).to_string(), flush=True)
    # ---- exhaustive null (random-date null test analogue), diagonal vs parametric covariance
    jobs = [(wn, v, c) for wn in ('w1', 'w2') for v in ('x1', 'x1_noU') for c in ('diag', 'pooled', 'param')]
    with Pool(a.procs) as p:
        N = pd.DataFrame([r for rr in p.map(run_null, jobs) for r in rr])
    # offshore: sigma inflated by the empirical rms z of the null (1-yr windows, x1, chosen covariance); offshore NOT interpreted
    # (conservative: the largest rms z over window sets and noise kinds)
    q = N[(N.surface == 'off') & (N.variant == 'x1') & (N['cov'] == a.cov)]
    grp = q.groupby(['wset', 'kind']).z.apply(lambda z: float(np.sqrt(np.mean(z ** 2))))
    off_infl = max(1.0, float(grp.max())) if len(grp) else 1.0; CTX['off_infl'] = off_infl
    Ni = N[N.surface == 'off'].assign(surface=f'off x{off_infl:.2f} (not interpreted)'); Ni['z'] = Ni.z / off_infl
    N = pd.concat([N, Ni], ignore_index=True)
    json.dump(dict(offshore_sigma_inflation=off_infl, from_='max rms z of the exhaustive null over window sets / noise kinds, x1, cov '
                   + a.cov, rms_z_by_wset_kind={f'{k[0]}_{k[1]}': v for k, v in grp.items()}, n=int(len(q)),
                   status='offshore interface results NOT interpreted'), open(f'{out}/s2_offshore_inflation.json', 'w'), indent=1)
    NS = null_summary(N); N.to_csv(f'{out}/s2_null.csv.gz', index=False); NS.to_csv(f'{out}/s2_null_summary.csv', index=False)
    print(f'offshore sigma inflation (max rms z of the null by window set / kind {grp.round(2).to_dict()}): {off_infl:.2f} -> offshore results not interpreted', flush=True)
    # ---- (a) resolution
    Nd, Pn, S, Pr = resolution(I, wsets, CTX['lam'])
    Pr.to_csv(f'{out}/s2_resolution_patches.csv', index=False)
    Nd.to_csv(f'{out}/s2_resolution_nodes.csv', index=False); Pn.to_csv(f'{out}/s2_resolution_panels.csv', index=False)
    S.to_csv(f'{out}/s2_resolution_summary.csv', index=False)
    # ---- (b) tests
    jobs = [(t, wn, v) for t, test in tests.items() for wn in test['wsets'] for v in VARIANTS]
    t0 = time.time()
    with Pool(a.procs) as p:
        res = p.map(run_test, jobs)
    R = pd.DataFrame([r for rr, _ in res for r in rr]); Lk = pd.DataFrame([lk for _, lk in res])
    Sm = summarise(R)
    R.to_csv(f'{out}/s2_tests_windows.csv', index=False); Lk.to_csv(f'{out}/s2_leakage.csv', index=False); Sm.to_csv(f'{out}/s2_tests_summary.csv', index=False)
    print(f'tests: {len(jobs)} jobs x {nreal} realisations in {time.time() - t0:.0f} s', flush=True)
    # ---- (c) leave-one-out
    CTX['loo_tests'] = ['1a', '1b', '2', '3_d0.5_sharp']
    used = sorted({s for w in wsets['w2'] for s in w['sta']})
    drops = ['none'] + (list(NAMED) if a.smoke else used) + ['north', 'south']
    with Pool(a.procs) as p:
        Lo = pd.DataFrame([r for rr in p.map(run_loo, [d if d != 'none' else () for d in drops]) for r in rr])
    Lo['drop'] = Lo['drop'].replace('', 'none'); Lo.to_csv(f'{out}/s2_loo.csv', index=False)
    # ---- pipeline comparison, amplitude shifts, recovery per tau
    Cmp = PA = PRc = None
    if pres is not None:
        Cmp = pipeline_compare(I, base, pres, tests, wsets['w1']); Cmp.to_csv(f'{out}/s2_pipeline_vs_linear.csv', index=False)
        PA = pipeline_amp(base, pres); PA.to_csv(f'{out}/s2_pipeline_amplitudes.csv', index=False)
        PRc = pipeline_recovery(I, base, pres, wsets); PRc.to_csv(f'{out}/s2_pipeline_recovery.csv', index=False)
    # ---- figures
    fig_reg(Rg, f'{FIG}/ffslip_s2_regularisation{sfx}.png')
    fig_resolution(I, Nd, Pn, Pr, wsets, f'{FIG}/ffslip_s2_resolution{sfx}.png')
    fig_prereg(S, f'{FIG}/ffslip_s2_sigma_vs_prereg{sfx}.png')
    fig_recovery(I, R, wsets, f'{FIG}/ffslip_s2_recovery_maps{sfx}.png')
    fig_timeseries(R, f'{FIG}/ffslip_s2_recovery_timeseries{sfx}.png')
    fig_leakage(Lk, f'{FIG}/ffslip_s2_leakage{sfx}.png'); fig_null(NS, f'{FIG}/ffslip_s2_null{sfx}.png')
    fig_loo(Lo, f'{FIG}/ffslip_s2_loo{sfx}.png')
    if Cmp is not None:
        fig_pipeline(Cmp, f'{FIG}/ffslip_s2_pipeline{sfx}.png')
    # ---- summary
    choice = dict(lam=CTX['lam'], damping_x_lam=CTX['damp'], lam_status='PROVISIONAL (min field error); the user chooses the criterion '
                  '(amplitude bias / leakage) or coarser surfaces from s2_regularisation.csv / ffslip_s2_regularisation.png',
                  lam_criterion='min mean near-fault field error, tests ' + ','.join(CTX['reg_tests']) + ', 2-yr windows, noise x1',
                  lam_damp_grid=[list(g) for g in grid], damping='area-weighted, interface + a/u, s1/s2 exempt', fault_mult=1.0, off_mult=3.0,
                  eps_floor=1e-4, lam_t=0.0, u_factor=U_FACTOR, rake_half_deg=H.RAKE_HALF, data_path=path, cov=a.cov,
                  cov_params={k: {c: list(map(float, m.params[c])) for c in H.COMP} for k, m in cm.items()},
                  noise_scale_a={f'{k}_{c}': v for (k, c), v in asc.items()},
                  nreal=nreal, tau_afterslip_d=TAU_AFTER, far_rad_km=FAR_RAD, smoke=a.smoke, runtime_s=round(time.time() - t00),
                  offshore_inflation=CTX['off_infl'], offshore_status='not interpreted')
    json.dump(choice, open(f'{out}/s2_choice.json', 'w'), indent=1)
    print_summary(S, Sm, Lk, Lo, Cmp, choice, NS, Rg, Pr, PA, PRc)
    print('saved', out, f'{FIG}/ffslip_s2_*{sfx}.png', f'({time.time() - t00:.0f} s)', flush=True)


def print_summary(S, Sm, Lk, Lo, Cmp, choice, NS, Rg, Pr, PA, PRc):
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print('\n==== S2 SUMMARY (for NOTES) ====')
    print('FLAGS: (1) smoothed 20-km patch estimates recover only part of the amplitude (see recovered fractions): report them as '
          'recovered fractions / bounds, not as slip rates. (2) Offshore interface results are NOT interpreted (sigma inflated '
          f'x{choice.get("offshore_inflation", float("nan")):.2f} from the null). (3) The 2-yr null uses 8 independent, in-sample '
          '1-yr vectors: 0 hits means a 95 % upper bound of ~31 %, not a pass. (4) The time-smoothed solve (lam_t > 0) and its noise '
          'covariance are checked only in the lam_t -> 0 limit; off by default. (5) Full pipeline: network postseismic/step '
          'amplitudes absorb part of multi-year 2014-16 signals (also for the 2014-09-20 control); s1 (2014 swarm) is recovered '
          'at the pipeline ratio printed below.')
    print(f'lam {choice["lam"]:g}, damping {choice["damping_x_lam"]:g} x lam - {choice["lam_status"]}; data path {choice["data_path"]}; '
          f'covariance {choice["cov"]} {choice["cov_params"]}; {choice["nreal"]} noise realisations')
    q = S[S.model.str.startswith('check') & S.quantity.isin(['patch (10,-10)', 'patch (30,-10)', 'patch (10,10)', 'patch (30,10)', 'patch (30,30)',
                                                              'whole N', 'whole S', 'r(N,S)', 'u whole'])]
    print('resolution, check-like set-up (1-sigma mm/yr; with the check\'s noise our code is within ~2x of the pre-registered values):\n' +
          q.pivot_table(index=['model', 'quantity'], columns=['epoch', 'L'], values='ours').round(2).to_string())
    sm = S[S.model.str.startswith('smoothed') & S.quantity.str.startswith('patch')].copy()
    sm['xc'] = sm.quantity.str.extract(r'\((-?\d+),')[0].astype(int); sm['yc'] = sm.quantity.str.extract(r',(-?\d+)\)')[0].astype(int)
    sm = sm.merge(Pr[['epoch', 'L', 'xc', 'yc', 'recovered']], on=['epoch', 'L', 'xc', 'yc'], how='left')
    print('smoothed model: 20x20 km patch sigma ONLY with its recovered fraction (noise-free uniform patch):\n' +
          sm[['epoch', 'L', 'quantity', 'ours', 'ours_noise', 'recovered']].rename(columns=dict(ours='sig_post', ours_noise='sig_noise')).round(2).to_string(index=False))
    k = Sm[Sm.variant == 'x1'][['test', 'wset', 'peak_window', 'true_peak', 'amp_ratio_nf', 'amp_ratio_noisy', 'snr_nf', 'det_frac_peak',
                                'spread_over_signoise', 'r_pattern_nf', 'windows_true', 'windows_detected']]
    print('synthetic recovery (noise x1):\n' + k.round(2).to_string(index=False))
    k = Sm[Sm.variant != 'x1'][['test', 'wset', 'variant', 'amp_ratio_noisy', 'det_frac_peak', 'snr_nf']]
    print('variants x1.5 / no U:\n' + k.round(2).to_string(index=False))
    print('exhaustive null (all quiet dates x windows; nominal |z|>2 = 0.046):\n' +
          NS.pivot_table(index=['surface'], columns=['wset', 'variant', 'cov'], values='fp_z2').round(3).to_string())
    print('null rms z:\n' + NS.pivot_table(index=['surface'], columns=['wset', 'variant', 'cov'], values='rms_z').round(2).to_string())
    print('null 95 % upper bound on the |z|>2 rate (distinct noise vectors as independent draws; in-sample):\n' +
          NS[NS.variant == 'x1'].pivot_table(index=['surface'], columns=['wset', 'cov'], values='fp_z2_ub95').round(2).to_string())
    print('independent noise vectors per window set:', NS.groupby('wset').n_dates_independent.max().to_dict())
    cols = ['amp_nf', 'amp_kernel_nf', 'far_leak_nf', 'sig_noise_over_true']
    g = Rg[Rg.wset == 'w2'].groupby(['test', 'model', 'lam', 'damp'], dropna=False)[[c for c in cols if c in Rg]].mean()
    print('recovered fraction / far leakage / noise sigma over true vs regularisation (2-yr signal windows):\n' + g.round(2).to_string())
    print('leakage (2-yr, noise-free, potency / injected):\n' + Lk[(Lk.wset == 'w2') & (Lk.variant == 'x1')][['test'] + [f'rec_{c}' for c in CATS]].round(2).to_string(index=False))
    print('leave-one-out (ratio recovered / true, noise-free, 2-yr peak window):\n' +
          Lo.pivot_table(index='drop', columns='test', values='ratio').loc[lambda d: d.index.isin(['none', *NAMED, 'north', 'south'])].round(2).to_string())
    print('LOO range over all stations:\n' + Lo.groupby('test').ratio.agg(['min', 'median', 'max']).round(2).to_string())
    if Cmp is not None:
        g = Cmp[Cmp.comp != 'U'].groupby('test').apply(lambda d: pd.Series(dict(
            rms_forward=np.sqrt(np.mean(d.forward ** 2)), rms_full_minus_forward=np.sqrt(np.mean((d.full - d.forward) ** 2)),
            rms_linear_minus_forward=np.sqrt(np.mean((d.linear - d.forward) ** 2)), rms_full_minus_linear=np.sqrt(np.mean((d.full - d.linear) ** 2)))),
            include_groups=False)
        print('full pipeline vs linear vs forward (E/N window velocity changes, mm/yr):\n' + g.round(3).to_string())
        print('network-amplitude shifts caused by each injection (|shift| > 0.005):\n' + PA[PA['shift'].abs() > 0.005].round(4).to_string(index=False))
        print('recovered target, peak 2-yr window, by data path / tau:\n' + PRc.pivot_table(index='test', columns='data', values='ratio').round(2).to_string())


if __name__ == '__main__':
    main()

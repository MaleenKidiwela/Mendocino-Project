#!/usr/bin/env python
"""(2026-12-03, 2014 separation test T2; plans/ferndale_2014_separation_plan.md, review T2 section)
Viscoelastic postseismic relaxation of the 2014-03-10 Mw 6.8 (Mww 6.9) offshore Gorda-plate earthquake with PSGRN/PSCMP 2008a
(Wang et al. 2006; pyrocko/fomosto-psgrn-pscmp build in /home/seismic/tools/psgrn/bin). Can mantle relaxation make the Materna-type
2014-16 eastward velocity change (T3-T2) near the Ferndale fault and its 2017-19 reversal (T4-T3)?

SOURCE (USGS ComCat nc72182046, fetched 2026-12-03): epicentre 40.8287 N, 125.1338 W (NC hypocentre 16.4 km), W-phase Mww moment
tensor M0 3.1e19 N m (Mw 6.93), nodal plane 228/82/-14 (left-lateral on the NE-striking plane, the plane used in S0/S1; the other
plane is 320/75/-172). No USGS finite-fault model exists for this event. Rectangle from Wells & Coppersmith (1994) strike-slip
relations for Mw 6.93: L 53.1 km, W 12.9 km, centred on the epicentre at 18 km depth (between the NC hypocentre 16.4 km and the
Mww centroid 21.5 km; NC Mw and Mwb centroids 17-18 km) -> 11.6-24.4 km deep. Uniform slip = M0 / (mu_avg L W), mu_avg = mean
shear modulus of our layered model over the fault depth range, so the PSCMP moment equals the USGS M0 ("nominal moment", amp 1).

EARTH MODELS (elastic layers simplified from the Furlong et al. 2024 1-D model data/velocity/furlong2024/vel_p.1d, Vs = Vp/1.78,
density from Brocher 2005 Nafe-Drake; Vp reaches 7.8-8.0 km/s at 30-35 km in that model):
  M  elastic 0-30 km over a Maxwell half-space (viscosity eta)                                              [baseline]
  B  same structure, Burgers half-space: steady (Maxwell) viscosity eta, transient (Kelvin) viscosity eta/10, alpha = mu1/(mu1+mu2)
     = 0.5 (Kelvin modulus = unrelaxed modulus; Pollitz-type biviscous mantle)
  W  weak layer under a thin lid (young Gorda plate / slab window south of the MTJ): elastic 0-25 km (the M6.8 extends to 24 km and
     the 2010 M6.5 was at 29 km, so the brittle lid is >= ~25 km), Maxwell weak layer 25-60 km at eta, Maxwell mantle below 60 km at
     10 eta.
  eta grid 10^17.5 ... 10^20 Pa s (half-decade steps).
TIME SAMPLING: one PSGRN run per model and viscosity (7-yr window, 128 samples, 20 days apart). In M, B and W every viscosity is
proportional to eta (gravity included), so u(t; eta) = u_ref(t * eta_ref / eta); the run a decade lower is used (i) as a sampling
check (s2014_visco_check_scaling.csv) and (ii) to extend a run beyond its 7-yr window (needed only for the far-station common-mode
fit through 2024; windows that use it are flagged 'extended'). K (added after the first fits; weak Burgers transient, steady 1e20)
has no scaling. One relaxed-limit run per lid (nt = 2: coseismic and t -> infinity) gives the bound.
NOMINAL AMPLITUDE: slip = M0 / (mu_avg L W) carries the USGS Mww moment 3.1e19 N m (PSCMP's printed 'moment' is potency x 3e10 Pa and
is not used for scaling; code review 2026-12-03 must-fix 1). The S1 coseismic steps are ~0.7 x the predicted coseismic at this moment
(scripts/checks_2026_12_03_t2.py coseismic).
COMMON MODE: near predictions get the S1 common mode of the predicted field: each far station's predicted daily series on its real
epochs is fitted with the S1 far-station design (offset, one velocity 2008-06-20..2024-12-05, seasonal, NGL steps), residuals are
median-stacked per day (E, N all; U west of 122.3 W; >= 8 stations), and the window rate is the chord over each window.
EPOCHS / WINDOWS: T2 2010-06-20..2013-06-20 (no 2014 effect), T3 2014-06-20..2016-06-20, T4 2017-06-20..2019-06-20; S1 windows from
data/sci/ferndale_slip/s1_windows.csv. Predicted window velocity = (u(t1) - u(t0)) / L (postseismic only, coseismic excluded; mean
velocity, not a least-squares slope).
OBSERVED: data/sci/ferndale_slip/materna_epochs_ours.csv version 'as_materna' (near set, far-station common mode (CME) removed, S1
postseismic added back = no postseismic correction). Far set: raw (no CME) S1 window velocities, epoch means as in
scripts/fig_materna_epochs.py (T2 k2-4, T3 k6-7, T4 k9-10, all windows required, sigma = sqrt(mean(sig_v^2)/n)), differenced
between epochs (cancels the constant frame velocity).
FIT: one amplitude per model and viscosity, bounded 0-2 x nominal moment, weighted least squares on T3-T2 E and N:
  (a) near stations only; (b) near + far; (b') near + far with a free far-station translation (frame/regional change).
Outputs: data/sci/ferndale_slip/s2014_visco_{summary.json,fits.csv,station_pred.csv,check_scaling.csv,window_shape.csv,timeseries.csv.gz}
  (s2014_visco_bound.csv from scripts/checks_2026_12_03_t2.py),
  data/sci/ferndale_slip/s2014_visco_patterns.csv.gz (unit amplitude, per station x S1 window x model x viscosity),
  figures/ffslip_2014_visco.png. PSGRN/PSCMP runs in data/sci/ferndale_slip/visco_runs/ (not synced to the repo: sync_repo.sh copies
  only top-level files of data/sci/*/).
Usage: python scripts/sci_ffslip_2014_visco.py --stage {bound,grn,cmp,analyse,figure,all} [--procs 3] [--only grn_M_e18.0,...]
Rules: nice -n 10, OMP_NUM_THREADS=1, <= 3 concurrent PSGRN/PSCMP processes."""
import argparse
import json
import os
import subprocess
import time
import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
D = f'{R0}/data/sci/ferndale_slip'
RUNS = f'{D}/visco_runs'
BIN = '/home/seismic/tools/psgrn/bin'
T_QUAKE = pd.Timestamp('2014-03-10 05:18:13')   # UTC (ComCat; fixed 2026-12-03 after the Fable review, was 17:18)

# ---------------- source ----------------
SRC = dict(id='nc72182046', lat=40.8286667, lon=-125.1338333, z_hypo_km=16.441, z_centre_km=18.0, M0=3.1e19, strike=228.0, dip=82.0,
           rake=-14.0, ref='USGS ComCat nc72182046 W-phase Mww moment tensor (us, fetched 2026-12-03); NC hypocentre; '
                           'no USGS finite-fault product; Wells & Coppersmith 1994 strike-slip L, W')
SRC['Mw'] = 2.0 / 3.0 * (np.log10(SRC['M0']) - 9.1)
SRC['L_km'] = 10 ** (-2.57 + 0.62 * SRC['Mw'])
SRC['W_km'] = 10 ** (-0.76 + 0.27 * SRC['Mw'])

# ---------------- layered models ----------------
# (top_km, bottom_km or None, vp, rho) ; vs = vp / 1.78 ; elastic lid layers from Furlong vel_p.1d averages
LID = [(0.0, 5.0, 4.70, 2450.0), (5.0, 11.0, 5.30, 2550.0), (11.0, 17.0, 5.90, 2670.0), (17.0, 23.0, 6.50, 2820.0),
       (23.0, 30.0, 7.15, 3000.0), (30.0, None, 7.90, 3300.0)]
ETAS = [10 ** e for e in (17.5, 18.0, 18.5, 19.0, 19.5, 20.0)]
ETA_REFS = [10 ** 17.5, 10 ** 18.5, 10 ** 19.5]
K_STEADY, K_ALPHA = 1e20, 0.85
MODELS = {'M': 'elastic 0-30 km / Maxwell mantle (eta)',
          'B': 'elastic 0-30 km / Burgers mantle (steady eta, transient eta/10, alpha 0.5)',
          'W': 'elastic 0-25 km / Maxwell weak layer 25-60 km (eta) / Maxwell mantle (10 eta)',
          'K': 'elastic 0-30 km / Burgers mantle with a weak transient: transient viscosity eta, steady 1e20, alpha 0.85 '
               '(15 % modulus drop); added after the first fits (no time scaling: one run per eta)'}
# code review 2026-12-03 (should-fix 2): every viscosity has its own run (20-day sampling); the runs a decade lower serve only as the
# time-sampling check and to extend a run beyond its 7-yr window (late, smooth part) for the S1-style common-mode fit through 2024.
# K at 10^17.5 was dropped (PSGRN hit nfmax = 1024 frequencies).
REFS = {'M': ETAS, 'B': ETAS, 'W': ETAS, 'K': [10 ** 18.0]}
SCALES = {'M': True, 'B': True, 'W': True, 'K': False}
ETAS_OF = {'M': ETAS, 'B': ETAS, 'W': ETAS, 'K': REFS['K']}
NT, TWIN_D = 128, 7.0 * 365.25          # PSGRN time samples and window (days) at eta_ref
NR, R1, R2, RRATIO = 121, 0.0, 600.0, 10.0
NZS, ZS1, ZS2 = 9, 10.0, 26.0           # source depths every 2 km (fault 11.6-24.4 km)


def model_lines(model, eta):
    """PSGRN model lines: (depth_km, vp, vs, rho, eta1, eta2, alpha); discontinuities as two lines"""
    if model == 'W':
        bounds = [(0.0, 5.0, 4.70, 2450.0, 0), (5.0, 11.0, 5.30, 2550.0, 0), (11.0, 17.0, 5.90, 2670.0, 0),
                  (17.0, 23.0, 6.50, 2820.0, 0), (23.0, 25.0, 7.15, 3000.0, 0), (25.0, 30.0, 7.15, 3000.0, 1),
                  (30.0, 60.0, 7.90, 3300.0, 1), (60.0, None, 7.90, 3300.0, 10)]
    else:
        bounds = [(a, b, vp, rho, 0 if b is not None else 1) for a, b, vp, rho in LID]
    lines = []
    for a, b, vp, rho, ef in bounds:
        if ef == 0:
            e1, e2, al = 0.0, 0.0, 1.0
        elif model == 'B':
            e1, e2, al = ef * eta / 10.0, ef * eta, 0.5
        elif model == 'K':
            e1, e2, al = eta, K_STEADY, K_ALPHA
        else:
            e1, e2, al = 0.0, ef * eta, 1.0
        vs = vp / 1.78
        lines.append((a, vp, vs, rho, e1, e2, al))
        if b is not None:
            lines.append((b, vp, vs, rho, e1, e2, al))
    return lines


def mu_at(z_km, model='M'):
    for a, b, vp, rho in LID:
        if z_km >= a and (b is None or z_km < b):
            return rho * (vp / 1.78 * 1e3) ** 2
    raise ValueError(z_km)


def fault_geometry(src=None):
    """top reference corner (PSCMP: origin on the top edge, fault extends along +strike and down-dip), slip"""
    SRC = src if src is not None else globals()['SRC']
    st, di = np.radians(SRC['strike']), np.radians(SRC['dip'])
    L, W, zc = SRC['L_km'], SRC['W_km'], SRC['z_centre_km']
    us = np.array([np.sin(st), np.cos(st)])                       # strike unit (E, N)
    ud = np.array([np.sin(st + np.pi / 2), np.cos(st + np.pi / 2)])   # horizontal down-dip unit (dip to the right of strike)
    off = -L / 2 * us - W / 2 * np.cos(di) * ud                    # centre -> top corner (km E, N)
    kx = 111.195 * np.cos(np.radians(SRC['lat']))
    lat0 = SRC['lat'] + off[1] / 111.195; lon0 = SRC['lon'] + off[0] / kx
    ztop = zc - W / 2 * np.sin(di); zbot = zc + W / 2 * np.sin(di)
    zz = np.linspace(ztop, zbot, 201); mu = np.mean([mu_at(z) for z in zz])
    slip = SRC['M0'] / (mu * L * 1e3 * W * 1e3)
    rk = np.radians(SRC['rake'])
    return dict(lat0=lat0, lon0=lon0, ztop=ztop, zbot=zbot, mu_avg=mu, slip=slip, s_strike=slip * np.cos(rk),
                s_dip=-slip * np.sin(rk))   # PSCMP: rake = atan2(-slip_dip, slip_strike) (pscdisc.f)


# ---------------- PSGRN / PSCMP inputs ----------------
def run_name(model, eta_ref, relaxed=False):
    return f'grn_{model}_relaxed' if relaxed else f'grn_{model}_e{np.log10(eta_ref):.1f}'


def write_psgrn(model, eta_ref, relaxed=False, grid=None, name=None):
    """grid: optional dict(NR, R1, R2, RRATIO, NZS, ZS1, ZS2) for other sources (e.g. the 2016 M6.6); name: run directory name"""
    gr = {**dict(NR=NR, R1=R1, R2=R2, RRATIO=RRATIO, NZS=NZS, ZS1=ZS1, ZS2=ZS2), **(grid or {})}
    d = f'{RUNS}/{name or run_name(model, eta_ref, relaxed)}/'
    os.makedirs(d, exist_ok=True)
    nt, tw = (2, TWIN_D) if relaxed else (NT, TWIN_D)
    ml = model_lines(model, eta_ref)
    txt = ['# PSGRN input written by scripts/sci_ffslip_2014_visco.py (%s, eta_ref %.3g Pa s, relaxed=%s)' % (MODELS[model], eta_ref, relaxed),
           '  0.0  1', f'  {gr["NR"]}  {gr["R1"]:.1f}  {gr["R2"]:.1f}  {gr["RRATIO"]:.1f}', f'  {gr["NZS"]}  {gr["ZS1"]:.2f}  {gr["ZS2"]:.2f}',
           f'  {nt}  {tw:.3f}', '  0.025', '  1.00', "  './'", "  'uz'  'ur'  'ut'",
           "  'szz' 'srr' 'stt' 'szr' 'srt' 'stz'", "  'tr'  'tt'  'rot' 'gd'  'gr'", f'  {len(ml)}']
    for i, (z, vp, vs, rho, e1, e2, al) in enumerate(ml, 1):
        txt.append(f'{i:3d} {z:8.2f} {vp:8.4f} {vs:8.4f} {rho:8.1f} {e1:12.4E} {e2:12.4E} {al:6.3f}')
    open(d + 'psgrn.inp', 'w').write('\n'.join(txt) + '\n')
    return d


def stations():
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').reset_index(drop=True)
    G = np.load(f'{D}/s0_geometry.npz')
    la0, lo0, KX, KY, Oe, On, Ux, Uy, Vx, Vy = G['frame'][:10]
    e, n = (S.lon.values - lo0) * KX - Oe, (S.lat.values - la0) * KY - On
    S['fx'], S['fy'] = e * Ux + n * Uy, e * Vx + n * Vy                  # Ferndale fault frame (scripts/poster_ferndale_fault_slip.py)
    S['dtr'] = np.hypot(S.fx - np.clip(S.fx, -20.0, 45.0), S.fy)      # distance to the trace segment (as S3/S5)
    kx = 111.195 * np.cos(np.radians(SRC['lat']))
    S['d_epi'] = np.hypot((S.lon - SRC['lon']) * kx, (S.lat - SRC['lat']) * 111.195)
    return S


def write_pscmp(grn_dir, model, eta_ref, relaxed, S, src=None):
    """src: optional source dict (keys as SRC); default the 2014 M6.8"""
    SRC = src if src is not None else globals()['SRC']
    name = ('cmp_' + os.path.basename(grn_dir.rstrip('/'))[4:])
    d = f'{RUNS}/{name}/'
    os.makedirs(d, exist_ok=True)
    F = fault_geometry(SRC)
    rel = '../' + os.path.basename(grn_dir.rstrip('/')) + '/'
    assert len(rel) <= 80 and len(d) <= 200
    txt = ['# PSCMP input written by scripts/sci_ffslip_2014_visco.py', '  0', f'  {len(S)}']
    pts = [f'({la:10.5f}, {lo:11.5f})' for la, lo in zip(S.lat, S.lon)]
    for i in range(0, len(pts), 4):
        txt.append(' ' + ' '.join(pts[i:i + 4]))
    txt += [' 0    -0.072  0.408  -0.910', ' 0', "'./'", '  1           1           1', "  'ux.dat'    'uy.dat'    'uz.dat'",
            '  0           0           0           0            0           0',
            "  'sxx.dat'   'syy.dat'   'szz.dat'   'sxy.dat'    'syz.dat'   'szx.dat'",
            '  0           0           0           0           0', "  'tx.dat'    'ty.dat'    'rot.dat'   'gd.dat'    'gr.dat'",
            '  1', "     0.00  'snap0.dat'", f" '{rel}'", " 'uz'  'ur'  'ut'", " 'szz' 'srr' 'stt' 'szr' 'srt' 'stz'",
            " 'tr'  'tt'  'rot' 'gd'  'gr'", '  1',
            f" 1  {F['lat0']:.5f} {F['lon0']:.5f} {F['ztop']:.3f} {SRC['L_km']:.3f} {SRC['W_km']:.3f} {SRC['strike']:.2f} "
            f"{SRC['dip']:.2f} 1 1 0.00",
            f"  {SRC['L_km'] / 2:.4f} {SRC['W_km'] / 2:.4f} {F['s_strike']:.5f} {F['s_dip']:.5f} 0.00"]
    open(d + 'pscmp.inp', 'w').write('\n'.join(txt) + '\n')
    return d


def run_jobs(jobs, procs):
    """jobs: list of (dir, exe); runs 'nice -n 10 exe < inp' in dir, <= procs at once; skips finished runs"""
    env = dict(os.environ, OMP_NUM_THREADS='1')
    todo = []
    for d, exe in jobs:
        log = d + ('psgrn.log' if 'psgrn' in exe else 'pscmp.log')
        if os.path.exists(log) and 'End of computations' in open(log, errors='ignore').read():
            print('done already:', d, flush=True)
            continue
        if os.path.exists(log) and time.time() - os.path.getmtime(log) < 120:
            print('running in another driver (log updated < 2 min ago), skipped:', d, flush=True)
            continue
        todo.append((d, exe, log))
    running = []
    while todo or running:
        while todo and len(running) < procs:
            d, exe, log = todo.pop(0)
            # re-check at launch time (another driver may have finished or started this run meanwhile)
            if os.path.exists(log) and ('End of computations' in open(log, errors='ignore').read()
                                        or time.time() - os.path.getmtime(log) < 120):
                print('done or running elsewhere, skipped at launch:', d, flush=True)
                continue
            inp = 'psgrn.inp' if 'psgrn' in exe else 'pscmp.inp'
            p = subprocess.Popen(['nice', '-n', '10', f'{BIN}/{exe}'], cwd=d, stdin=subprocess.PIPE,
                                 stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env)
            p.stdin.write((inp + '\n').encode()); p.stdin.close()
            running.append((p, d, time.time()))
            print(f'started pid {p.pid}: {exe} in {d}', flush=True)
        for r in list(running):
            if r[0].poll() is not None:
                print(f'finished pid {r[0].pid} rc {r[0].returncode} in {(time.time() - r[2]) / 60:.1f} min: {r[1]}', flush=True)
                running.remove(r)
        time.sleep(5)


def read_ts(d, nsta):
    """PSCMP time series ux (north), uy (east), uz (down) -> t_days (nt,), U (nt, nsta, 3) E, N, Up in m"""
    out = {}
    for c in ('ux', 'uy', 'uz'):
        A = np.loadtxt(d + c + '.dat', skiprows=1)
        out[c] = A
    t = out['ux'][:, 0]
    assert out['ux'].shape[1] == nsta + 1, (out['ux'].shape, nsta)
    U = np.stack([out['uy'][:, 1:], out['ux'][:, 1:], -out['uz'][:, 1:]], axis=2)
    # no rescaling (code review must-fix 1): PSCMP prints potency x 3e10 Pa as 'total seismic moment' (pscdisc.f), while the Green's
    # functions use the layer modulus at the source; slip = M0 / (mu_avg L W) already carries the USGS moment. Returned for the record:
    # the potency (m^3) from the log.
    m0 = [ln for ln in open(d + 'pscmp.log') if 'total seismic moment' in ln][0]
    pot = float(m0.split('=')[1].split('Nm')[0]) / 3e10
    return t, U, pot


def stage_bound(a):
    S = stations()
    jobs = [(write_psgrn(m, ETA_REFS[0], relaxed=True), 'psgrn2008a') for m in ('M', 'W')]
    run_jobs(jobs, a.procs)
    jobs = [(write_pscmp(d, m, ETA_REFS[0], True, S), 'pscmp2008a') for (d, _), m in zip(jobs, ('M', 'W'))]
    run_jobs(jobs, a.procs)


def stage_grn(a):
    jobs = [(write_psgrn(m, er), 'psgrn2008a') for m in MODELS for er in REFS[m]
            if not a.only or run_name(m, er) in a.only.split(',')]
    run_jobs(jobs, a.procs)


def stage_cmp(a):
    S = stations()
    jobs = []
    for m in MODELS:
        for er in REFS[m]:
            g = f'{RUNS}/{run_name(m, er)}/'
            if not (os.path.exists(g + 'psgrn.log') and 'End of computations' in open(g + 'psgrn.log', errors='ignore').read()):
                print('PSGRN not finished, skipped:', g, flush=True)
                continue
            jobs.append((write_pscmp(g, m, er, False, S), 'pscmp2008a'))
    run_jobs(jobs, a.procs)


# ---------------- analysis ----------------
EPOCHS = {'T2': [2, 3, 4], 'T3': [6, 7], 'T4': [9, 10]}
WEST_LON = -122.3
D0, D1 = pd.Timestamp('2008-06-20'), pd.Timestamp('2024-12-05')        # S1 data span (far-station velocity fit)


def days(ts):
    return (pd.to_datetime(ts) - T_QUAKE).total_seconds() / 86400.0 if np.isscalar(ts) or isinstance(ts, (str, pd.Timestamp)) \
        else np.asarray((pd.to_datetime(ts) - T_QUAKE).total_seconds() / 86400.0)


class Pred:
    """postseismic displacement u(t) - u(0) (mm, E N U) at all stations for (model, eta), by time scaling of the PSGRN runs"""
    def __init__(self, S):
        from scipy.interpolate import PchipInterpolator
        self.S, self.f = S, {}
        for m in MODELS:
            for er in REFS[m]:
                dd = f'{RUNS}/cmp_{run_name(m, er)[4:]}/'
                if not (os.path.exists(dd + 'pscmp.log') and 'End of computations' in open(dd + 'pscmp.log').read()):
                    print('missing PSCMP run (skipped):', dd, flush=True)
                    continue
                t, U, m0 = read_ts(dd, len(S))
                P = (U - U[0]) * 1e3
                self.f[(m, er)] = (t, PchipInterpolator(t, P, axis=0, extrapolate=False), m0)

    def u(self, m, eta, tdays, er=None, extend=False):
        """tdays array -> (nt, nsta, 3) mm; zero before the quake. extend=True: times beyond the run window come from the
        lowest-viscosity scaled run that covers them (M, B, W), else (K, or nothing covers) linear extrapolation of the last 2 yr"""
        if er is None:
            er = self.ref(m, eta)
        t, f, _ = self.f[(m, er)]
        td = np.atleast_1d(np.asarray(tdays, float)); tr = td * er / eta
        beyond = tr > t[-1] + 1e-6
        if beyond.any() and not extend:
            raise ValueError(f'time {np.nanmax(tr):.0f} d beyond the {m} eta_ref {er:.2g} window')
        out = np.zeros((len(td), len(self.S), 3))
        ins = ~beyond & (tr > 0)
        out[ins] = f(tr[ins])
        if beyond.any():
            lows = [r for r in REFS[m] if r < er and (m, r) in self.f and SCALES[m]
                    and self.f[(m, r)][0][-1] * eta / r >= td[beyond].max()]
            if lows:
                r2 = max(lows); t2, f2, _ = self.f[(m, r2)]
                # continuous joint: shift the scaled run to match the native one at the end of the native window
                tj = t[-1] * eta / er
                off = f(t[-1:])[0] - f2(np.array([tj * r2 / eta]))[0]
                out[beyond] = f2(td[beyond] * r2 / eta) + off
            else:
                te = t[-1]; ua = f(np.array([te - 730.0 * er / eta]))[0]; ub = f(np.array([te]))[0]
                slope = (ub - ua) / (730.0 * er / eta)
                out[beyond] = ub + slope[None] * (tr[beyond] - te)[:, None, None]
        return out

    def has(self, m, eta):
        try:
            self.ref(m, eta)
            return True
        except ValueError:
            return False

    def ref(self, m, eta):
        if SCALES[m]:
            return max(r for r in REFS[m] if r <= eta * 1.0001 and (m, r) in self.f)
        r = [r for r in REFS[m] if abs(r / eta - 1) < 1e-4 and (m, r) in self.f]
        if not r:
            raise ValueError('no run')
        return r[0]

    def tmax(self, m, eta, er=None):
        """last real time (days) covered for (m, eta)"""
        if er is None:
            er = self.ref(m, eta)
        return self.f[(m, er)][0][-1] * eta / er

    def vel(self, m, eta, t0, t1, er=None, extend=False):
        """mean velocity (mm/yr) over [t0, t1] (Timestamps); NaN if t1 is beyond the computed time window (unless extend)"""
        a, b = days(t0), days(t1)
        if b > self.tmax(m, eta, er) + 1e-6 and not extend:
            return np.full((len(self.S), 3), np.nan)
        u = self.u(m, eta, [a, b], er, extend=extend)
        return (u[1] - u[0]) / ((b - a) / 365.25)


def observed():
    O = pd.read_csv(f'{D}/materna_epochs_ours.csv')
    O = O[O.version == 'as_materna'].assign(set='near')
    T = pd.read_csv(f'{D}/s1_window_velocities.csv')
    T = T[(T.set == 'far') & T.coverage.eq('ok') & T.v.notna() & T.comp.isin(['E', 'N'])]
    rows = []
    for (s, c), g in T.groupby(['sta', 'comp']):
        g = g.set_index('k'); d = dict(sta=s, comp=c)
        for e, ks in EPOCHS.items():
            if all(k in g.index for k in ks):
                d[e] = g.loc[ks, 'v'].mean(); d[e + '_sig'] = np.sqrt(np.mean(g.loc[ks, 'sig_v'].values ** 2) / len(ks))
            else:
                d[e] = np.nan; d[e + '_sig'] = np.nan
        rows.append(d)
    M = pd.DataFrame(rows).pivot(index='sta', columns='comp'); M.columns = [f'{a}_{b}' for a, b in M.columns]
    St = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    far = []
    for d1, d0 in (('T3', 'T2'), ('T4', 'T3')):
        for s in M.index:
            r = dict(version='far_raw', diff=f'{d1}-{d0}', sta=s, lon=St.loc[s, 'lon'], lat=St.loc[s, 'lat'], set='far')
            for c in 'EN':
                r[f'd{c}'] = M.loc[s, f'{d1}_{c}'] - M.loc[s, f'{d0}_{c}']
                r[f's{c}'] = np.hypot(M.loc[s, f'{d1}_sig_{c}'], M.loc[s, f'{d0}_sig_{c}'])
            far.append(r)
    F = pd.DataFrame(far).dropna(subset=['dE', 'dN'])
    F['z'] = np.maximum(np.abs(F.dE / F.sE), np.abs(F.dN / F.sN))
    return pd.concat([O, F], ignore_index=True)


def far_designs(S):
    """S1 far-station fit design (scripts/sci_ffslip_s1_velocities.py far_fit: offset + one velocity 2008-06-20..2024-12-05 +
    annual/semiannual + NGL equipment/earthquake steps) on each far station's real daily epochs (code review should-fix 3)"""
    import sys
    sys.path.insert(0, f'{R0}/scripts')
    import sci_ffslip_s1_velocities as S1
    W1 = pd.DataFrame(dict(mjd0=[S1.mjd(S1.D0)], mjd1=[S1.mjd(S1.D1)], t0=[S1.D0], t1=[S1.D1]))
    out = []
    for i in np.where(S.set == 'far')[0]:
        try:
            m, _ = S1.load(S.sta[i])
        except Exception as e:                       # noqa: BLE001  station without a time series file
            print('far station skipped:', S.sta[i], e, flush=True)
            continue
        if len(m) < 1000:
            continue
        st = S1.SG.steps_for(S.sta[i]); steps = [(x, 'ngl') for x in S1.SG.usable_steps(m, np.sort(st.mjd.values.astype(float)))]
        G, _, _, _ = S1.design(m, W1, steps)
        out.append((i, m, G, np.linalg.pinv(G), S.lon[i] < WEST_LON))
    q = float(S1.mjd(T_QUAKE.normalize())) + (T_QUAKE - T_QUAKE.normalize()).total_seconds() / 86400.0
    return dict(st=out, mjd_quake=q, d0=float(S1.mjd(S1.D0)), d1=float(S1.mjd(S1.D1)))


def cme_windows(PR, m, eta, FD, W):
    """predicted S1 common mode: residuals of each far station's predicted daily series after the S1 far-station fit, median per day
    over stations (E, N: all; U: west of 122.3 W; >= 8 stations), then the window rate as the chord over each window (mm/yr)"""
    grid = np.arange(FD['d0'], FD['d1'])
    u = PR.u(m, eta, grid + 0.5 - FD['mjd_quake'], extend=True)          # daily solutions at noon
    R = np.full((len(grid), len(FD['st']), 3), np.nan); west = np.zeros(len(FD['st']), bool)
    for j, (i, mm, G, Gp, wst) in enumerate(FD['st']):
        Y = u[(mm - grid[0]).astype(int), i, :]
        R[(mm - grid[0]).astype(int), j, :] = Y - G @ (Gp @ Y); west[j] = wst
    c = np.full((len(grid), 3), np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for k, sel in ((0, np.ones_like(west)), (1, np.ones_like(west)), (2, west)):
                n = np.isfinite(R[:, sel, k]).sum(1)
                c[:, k] = np.nanmedian(R[:, sel, k], axis=1); c[n < 8, k] = np.nan
    out = np.full((len(W), 3), np.nan)
    for k, w in W.iterrows():
        a, b = days(w.t0) + FD['mjd_quake'] - grid[0], days(w.t1) + FD['mjd_quake'] - grid[0]
        ia = np.clip(np.arange(int(a) - 5, int(a) + 6), 0, len(grid) - 1); ib = np.clip(np.arange(int(b) - 5, int(b) + 6), 0, len(grid) - 1)
        out[k] = (np.nanmean(c[ib], 0) - np.nanmean(c[ia], 0)) / w.L_yr
    return out


def predictions(PR, S, W, FD):
    """unit-amplitude window velocities for every model x eta: dict -> (V (nwin, nsta, 3), CME window rates (nwin, 3),
    extended flag per window)"""
    out = {}
    for m in MODELS:
        for eta in ETAS_OF[m]:
            if not PR.has(m, eta):
                print(f'no PSGRN/PSCMP run for {m} eta {eta:.3g}: skipped', flush=True)
                continue
            V = np.array([PR.vel(m, eta, w.t0, w.t1, extend=True) for _, w in W.iterrows()])
            ext = np.array([days(w.t1) > PR.tmax(m, eta) + 1e-6 for _, w in W.iterrows()])
            out[(m, eta)] = (V, cme_windows(PR, m, eta, FD, W), ext)
    return out


def fit_amp(d, s, p, free_far=None, amax=2.0):
    """min sum((d - A p - o)/s)^2, A in [0, amax]; free_far: boolean mask -> one free offset per component group ('E','N' handled
    by caller via grp ids); returns A, chi2(A), chi2(0), chi2(1), sigma_A"""
    w = 1.0 / s ** 2
    if free_far is None:
        A = np.clip(np.sum(w * d * p) / np.sum(w * p * p), 0, amax)
        chi = lambda a: float(np.sum(w * (d - a * p) ** 2))   # noqa: E731
        return A, chi(A), chi(0.0), chi(1.0), 1 / np.sqrt(np.sum(w * p * p))
    grid = np.linspace(0, amax, 2001)

    def chi(a):
        r = d - a * p; tot = 0.0
        for g in np.unique(free_far):
            m = free_far == g
            if g >= 0:                               # free offset for this group
                o = np.sum(w[m] * r[m]) / np.sum(w[m]); tot += np.sum(w[m] * (r[m] - o) ** 2)
            else:
                tot += np.sum(w[m] * r[m] ** 2)
        return float(tot)
    c = np.array([chi(a) for a in grid]); A = grid[np.argmin(c)]
    return A, float(c.min()), chi(0.0), chi(1.0), np.nan


def stage_analyse(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = stations(); W = pd.read_csv(f'{D}/s1_windows.csv', parse_dates=['t0', 't1'])
    PR = Pred(S)
    pos = {s: i for i, s in enumerate(S.sta)}
    # --- scaling / sampling check: eta 10^18.5 and 10^19.5 from the run one decade below vs native ---
    chk = []
    for m in MODELS:
        for eta, lo in [(10 ** (e + 1.0), 10 ** e) for e in (17.5, 18.5)] + [(10 ** (e + 0.5), 10 ** e) for e in (17.5, 18.0, 18.5, 19.0, 19.5)]:
            if (m, lo) not in PR.f or (m, eta) not in PR.f:
                continue
            for _, w in W[(W.t0 >= pd.Timestamp('2014-06-20')) & (W.t1 <= pd.Timestamp('2020-06-21'))].iterrows():
                v0 = PR.vel(m, eta, w.t0, w.t1); v1 = PR.vel(m, eta, w.t0, w.t1, er=lo)
                nr = (S.set == 'near').values
                chk.append(dict(model=m, log10_eta=np.log10(eta), log10_eta_from=np.log10(lo), k=w.name, max_abs_native=np.abs(v0[nr, :2]).max(),
                                max_abs_diff=np.abs(v1[nr, :2] - v0[nr, :2]).max()))
    C = pd.DataFrame(chk); C.to_csv(f'{D}/s2014_visco_check_scaling.csv', index=False)
    C['rel'] = C.max_abs_diff / C.max_abs_native
    print('time-sampling check (near E/N window velocities from the scaled lower-viscosity run vs native), max relative difference:\n',
          C.assign(step=(C.log10_eta - C.log10_eta_from).round(1)).groupby(['step', 'k']).rel.max().unstack().round(3).to_string(), flush=True)
    # --- unit patterns per S1 window ---
    FD = far_designs(S)
    print(f'S1-style far-station fits: {len(FD["st"])} far stations', flush=True)
    PV = predictions(PR, S, W, FD)
    rows = []
    for (m, eta), (V, c, ext) in PV.items():
        for k, w in W.iterrows():
            for i, s in enumerate(S.sta):
                rows.append((s, S.set[i], m, round(np.log10(eta), 2), k, w.t0.date(), w.t1.date(), bool(ext[k]), *V[k, i], *(V[k, i] - c[k]),
                             *c[k]))
    P = pd.DataFrame(rows, columns=['sta', 'set', 'model', 'log10_eta', 'k', 't0', 't1', 'extended', 'vE', 'vN', 'vU', 'vE_cme', 'vN_cme',
                                    'vU_cme', 'cmeE', 'cmeN', 'cmeU'])
    P.round(5).to_csv(f'{D}/s2014_visco_patterns.csv.gz', index=False, compression='gzip')
    # --- displacement time series (30-day sampling, 0-2300 d) ---
    tt = np.arange(0, 2310, 30.0); ts = []
    for m in MODELS:
        for eta in ETAS_OF[m]:
            if not PR.has(m, eta):
                continue
            u = PR.u(m, eta, tt)
            for i, s in enumerate(S.sta):
                ts.append(pd.DataFrame(dict(sta=s, model=m, log10_eta=round(np.log10(eta), 2), t_day=tt, uE=u[:, i, 0], uN=u[:, i, 1],
                                            uU=u[:, i, 2])))
    pd.concat(ts).round(4).to_csv(f'{D}/s2014_visco_timeseries.csv.gz', index=False, compression='gzip')
    # --- epoch predictions and fits ---
    O = observed()
    ep = {e: ks for e, ks in EPOCHS.items()}
    fits, sp = [], []
    for (m, eta), (V, c, _) in PV.items():
        E = {e: V[ks].mean(0) for e, ks in ep.items()}; Ec = {e: (V[ks] - c[ks][:, None]).mean(0) for e, ks in ep.items()}
        pr = {'T3-T2': (E['T3'] - E['T2'], Ec['T3'] - Ec['T2']), 'T4-T3': (E['T4'] - E['T3'], Ec['T4'] - Ec['T3'])}
        for dif, (raw, cm) in pr.items():
            for _, o in O[O['diff'] == dif].iterrows():
                i = pos[o.sta]; p = cm[i] if o.set == 'near' else raw[i]
                sp.append(dict(model=m, log10_eta=round(np.log10(eta), 2), diff=dif, sta=o.sta, set=o.set, lon=o.lon, lat=o.lat,
                               dtr=S.dtr[i], d_epi=S.d_epi[i], obs_E=o.dE, sig_E=o.sE, obs_N=o.dN, sig_N=o.sN, pred_E=p[0], pred_N=p[1],
                               pred_U=p[2], pred_E_nocme=raw[i, 0], pred_N_nocme=raw[i, 1]))
    SP = pd.DataFrame(sp)
    for (m, le), g in SP.groupby(['model', 'log10_eta']):
        g3 = g[g['diff'] == 'T3-T2']; g4 = g[g['diff'] == 'T4-T3']
        for fs, sel in (('a_near', g3.set == 'near'), ('b_all', g3.set.isin(['near', 'far'])), ('b_all_freefar', g3.set.isin(['near', 'far']))):
            h = g3[sel]
            d = np.r_[h.obs_E, h.obs_N]; s = np.r_[h.sig_E, h.sig_N]; p = np.r_[h.pred_E, h.pred_N]
            ff = None
            if fs == 'b_all_freefar':
                isf = (h.set == 'far').values; ff = np.r_[np.where(isf, 0, -1), np.where(isf, 1, -1)]
            A, c2, c0, c1, sA = fit_amp(d, s, p, ff)
            nfree = 1 + (2 if ff is not None else 0)
            # T4-T3 with this amplitude (near stations only, or the same station set)
            h4 = g4[g4.set == 'near'] if fs == 'a_near' else g4
            d4 = np.r_[h4.obs_E, h4.obs_N]; s4 = np.r_[h4.sig_E, h4.sig_N]; p4 = np.r_[h4.pred_E, h4.pred_N]
            r4 = d4 - A * p4
            if ff is not None:                       # (b'): free far E / N offsets for T4-T3 as well (code review should-fix 4)
                isf4 = (h4.set == 'far').values
                for msk in (np.r_[isf4, np.zeros_like(isf4)], np.r_[np.zeros_like(isf4), isf4]):
                    w4 = 1 / s4[msk] ** 2; r4[msk] -= np.sum(w4 * r4[msk]) / np.sum(w4)
            hn = g3[g3.set == 'near']; hn4 = g4[g4.set == 'near']
            fits.append(dict(model=m, log10_eta=le, fitset=fs, n_data=len(d), A=A, sig_A=sA, chi2=c2, chi2_A0=c0, chi2_A1=c1, dof=len(d) - nfree,
                             chi2_T4T3=float(np.sum((r4 / s4) ** 2)), chi2_T4T3_A0=float(np.sum((d4 / s4) ** 2)), n_T4T3=len(d4),
                             near_med_obs_E=hn.obs_E.median(), near_med_pred_E=A * hn.pred_E.median(),
                             near30_med_obs_E=hn[hn.dtr <= 30].obs_E.median(), near30_med_pred_E=A * hn[hn.dtr <= 30].pred_E.median(),
                             near30_med_pred_E_A1=hn[hn.dtr <= 30].pred_E.median(), corr_near_E=np.corrcoef(hn.obs_E, hn.pred_E)[0, 1],
                             near_med_obs_E_T4T3=hn4.obs_E.median(), near_med_pred_E_T4T3=A * hn4.pred_E.median(),
                             ratio_pred_T4T3_T3T2=hn4.pred_E.median() / hn.pred_E.median()))
    FT = pd.DataFrame(fits); FT.to_csv(f'{D}/s2014_visco_fits.csv', index=False)
    SP.to_csv(f'{D}/s2014_visco_station_pred.csv', index=False)
    pd.set_option('display.width', 250)
    print(FT[['model', 'log10_eta', 'fitset', 'n_data', 'A', 'chi2', 'chi2_A0', 'chi2_A1', 'chi2_T4T3', 'chi2_T4T3_A0', 'near30_med_obs_E',
              'near30_med_pred_E', 'near30_med_pred_E_A1', 'corr_near_E', 'near_med_obs_E_T4T3', 'near_med_pred_E_T4T3']].round(3).to_string())
    # --- best viscosity (near fit, model M) and summary ---
    summ = dict(source={**{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in SRC.items()},
                        **{k: float(v) for k, v in fault_geometry().items()}},
                models=MODELS, potency_pscmp_m3={f'{m}_{np.log10(er):.1f}': PR.f[(m, er)][2] for m, er in PR.f})
    best = {}
    for fs in ('a_near', 'b_all', 'b_all_freefar'):
        for m in MODELS:
            g = FT[(FT.fitset == fs) & (FT.model == m)]
            if g.empty:
                continue
            r = g.loc[g.chi2.idxmin()]
            best[f'{fs}_{m}'] = r.to_dict()
    summ['best'] = best
    near30 = SP[(SP.set == 'near') & (SP.dtr <= 30) & (SP['diff'] == 'T3-T2')].sta.unique()
    WS = window_shape(P, near30, FT); WS.to_csv(f'{D}/s2014_visco_window_shape.csv', index=False)
    print(WS.round(3).to_string(), flush=True)
    summ['window_shape_observed'] = WS.iloc[0].to_dict()
    json.dump(summ, open(f'{D}/s2014_visco_summary.json', 'w'), indent=1, default=float)
    make_figure(S, SP, FT, plt, P, W)


def observed_windows(stas):
    """near-station S1 window E velocities with the S1 distant-quake postseismic added back (as Materna), minus each station's T2
    mean; mean over the given stations per window, with its standard error from sig_v"""
    T = pd.read_csv(f'{D}/s1_window_velocities.csv')
    T = T[(T.set == 'near') & T.coverage.eq('ok') & T.v.notna() & (T.comp == 'E') & T.sta.isin(stas)].copy()
    Pq = pd.read_csv(f'{D}/s1_post_unit_rates.csv.gz'); Pq = Pq[Pq.tau_d == 300.0]
    post = (Pq.amp * Pq.unit_E).groupby([Pq.sta, Pq.k]).sum()
    T['v'] = T.v + [post.get((s_, k_), 0.0) for s_, k_ in zip(T.sta, T.k)]
    t2g = T[T.k.isin(EPOCHS['T2'])].groupby('sta').v
    t2 = t2g.mean()[t2g.size() == len(EPOCHS['T2'])]                # all three T2 windows required (as observed())
    T = T[T.sta.isin(t2.index)]; T['dv'] = T.v - T.sta.map(t2)
    g = T.groupby('k').agg(dv=('dv', 'mean'), n=('dv', 'size'), se=('sig_v', lambda x: np.sqrt(np.sum(x ** 2)) / len(x)))
    g.attrs['pairs'] = T[['sta', 'k']].copy()                         # (station, window) pairs used (code review should-fix 5)
    return g


SHAPE_K = [6, 7, 9, 10, 11]       # yearly windows fully after the M6.8 and not straddling the 2016-12-08 M6.6 (k5, k8 left out)


def pred_windows(P, pairs, m, le):
    """unit-amplitude predicted E velocity per window (CME removed), minus each station's T2 mean, mean over the same (station,
    window) pairs as the observations"""
    q = P[(P.model == m) & (P.log10_eta == le) & P.sta.isin(pairs.sta.unique())]
    t2 = q[q.k.isin(EPOCHS['T2'])].groupby('sta').vE_cme.mean()
    q = q.assign(dv=q.vE_cme - q.sta.map(t2)).merge(pairs, on=['sta', 'k'])
    return q.groupby('k').dv.mean()


def window_shape(P, stas, FT):
    """time-shape check on the yearly windows (stations <= 30 km from the trace): amplitude fit to windows SHAPE_K, chi2, and
    ratios k7/k6 and mean(k9, k10)/mean(k6, k7) observed vs predicted"""
    ob = observed_windows(stas)
    o = ob.reindex(SHAPE_K)
    rows = []
    for (m, le), _ in FT.groupby(['model', 'log10_eta']):
        pw = pred_windows(P, ob.attrs['pairs'], m, le)
        p = pw.reindex(SHAPE_K).values; d = o.dv.values; s_ = o.se.values; w = 1 / s_ ** 2
        A = float(np.clip(np.sum(w * d * p) / np.sum(w * p * p), 0, 2))
        A3 = FT[(FT.model == m) & (FT.log10_eta == le) & (FT.fitset == 'a_near')].A.iloc[0]
        rows.append(dict(model=m, log10_eta=le, A_shape=A, chi2_shape=float(np.sum(w * (d - A * p) ** 2)),
                         chi2_shape_A_T3T2=float(np.sum(w * (d - A3 * p) ** 2)), chi2_shape_A0=float(np.sum(w * d ** 2)), n=len(d),
                         **{f'pred_k{k}': float(pw.get(k, np.nan)) for k in range(5, 12)},
                         ratio_k7_k6=float(pw[7] / pw[6]), ratio_T4_T3=float((pw[9] + pw[10]) / (pw[6] + pw[7]))))
    # reference time shapes (one free amplitude each): box = rate change 2014-03..2016-12 (reverses at the M6.6, Materna / Roy &
    # Jackson coupling change), persistent = rate change lasting through 2020
    for nm, shp in (('ref_box_2014_2016', {6: 1, 7: 1, 9: 0, 10: 0, 11: 0}), ('ref_persistent', {k: 1 for k in SHAPE_K})):
        p = np.array([shp[k] for k in SHAPE_K], float); d = o.dv.values; w = 1 / o.se.values ** 2
        A = float(np.sum(w * d * p) / np.sum(w * p * p))
        rows.append(dict(model=nm, A_shape=A, chi2_shape=float(np.sum(w * (d - A * p) ** 2)), chi2_shape_A0=float(np.sum(w * d ** 2)),
                         n=len(d)))
    R = pd.DataFrame(rows)
    obs = dict(model='observed', log10_eta=np.nan, n=len(o), **{f'pred_k{k}': float(ob.dv.get(k, np.nan)) for k in range(5, 12)},
               ratio_k7_k6=float(ob.dv[7] / ob.dv[6]), ratio_T4_T3=float((ob.dv[9] + ob.dv[10]) / (ob.dv[6] + ob.dv[7])))
    obs.update({f'se_k{k}': float(ob.se.get(k, np.nan)) for k in range(5, 12)})
    return pd.concat([pd.DataFrame([obs]), R], ignore_index=True)


def make_figure(S, SP, FT, plt, P=None, W=None):
    co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    G = np.load(f'{D}/s0_geometry.npz')
    la0, lo0, KX, KY, Oe, On = G['frame'][:6]
    fa = G['fa_tris'] / 1000.0
    flon, flat = (fa[..., 0] + Oe) / KX + lo0, (fa[..., 1] + On) / KY + la0
    st = np.radians(SRC['strike']); kx = 111.195 * np.cos(np.radians(SRC['lat'])); L = SRC['L_km']
    qx = SRC['lon'] + np.array([-1, 1]) * L / 2 * np.sin(st) / kx; qy = SRC['lat'] + np.array([-1, 1]) * L / 2 * np.cos(st) / 111.195
    ga = FT[(FT.fitset == 'a_near') & (FT.model == 'M')]; rb = ga.loc[ga.chi2.idxmin()]
    m, le, A = rb.model, rb.log10_eta, rb.A
    g = SP[(SP.model == m) & (SP.log10_eta == le)]
    g19 = SP[(SP.model == 'M') & (SP.log10_eta == 19.0)]
    fig = plt.figure(figsize=(20, 12.5))
    axs = [fig.add_axes([0.02 + 0.245 * i, 0.47, 0.23, 0.46]) for i in range(4)]
    XL, YL = (-125.45, -122.55), (39.6, 41.55)
    lab1 = f'Maxwell 10^{le:.1f}, {A:.2f} x USGS M0 (best fit)'
    panels = [('T3-T2', [], '(a) Observed 2014-16 minus 2010-13 (no postseismic\ncorrection; near: CME removed; far: raw); black > 2 sigma'),
              ('T3-T2', [(g, A, '#e41a1c')], f'(b) Observed (black/grey) and prediction (red):\n{lab1}'),
              ('T3-T2', [(g19, 1.0, '#2166ac')], '(c) Observed and prediction (blue):\nMaxwell 10^19.0 at the USGS moment'),
              ('T4-T3', [(g, A, '#e41a1c'), (g19, 1.0, '#2166ac')], '(d) 2017-19 minus 2014-16: observed;\nred and blue predictions as in (b), (c)')]
    sc = 5.0
    for ax, (dif, preds, ttl) in zip(axs, panels):
        for _, c in co.groupby('seg'):
            ax.plot(c.lon, c.lat, color='0.35', lw=0.7)
        for x_, y_ in zip(flon, flat):
            ax.plot(np.r_[x_, x_[0]], np.r_[y_, y_[0]], color='#d6604d', lw=1.0, alpha=0.5)
        ax.plot(qx, qy, color='#7570b3', lw=4, solid_capstyle='butt'); ax.plot(SRC['lon'], SRC['lat'], '*', color='#7570b3', ms=14)
        h = g[g['diff'] == dif]
        for sig, col in ((False, '0.65'), (True, 'k')):
            z = np.maximum(np.abs(h.obs_E / h.sig_E), np.abs(h.obs_N / h.sig_N)) > 2
            k = z.values == sig
            ax.quiver(h.lon[k], h.lat[k], h.obs_E[k], h.obs_N[k], angles='xy', scale_units='xy', scale=sc, width=0.004, color=col)
        for gp, aa, col in preds:
            hp = gp[gp['diff'] == dif]
            ax.quiver(hp.lon, hp.lat, aa * hp.pred_E, aa * hp.pred_N, angles='xy', scale_units='xy', scale=sc, width=0.004, color=col)
        ax.quiver(-125.3, 41.45, 2, 0, angles='xy', scale_units='xy', scale=sc, width=0.004, color='k')
        ax.text(-125.3, 41.49, '2 mm/yr', fontsize=8.5)
        ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1 / np.cos(np.radians(40.5))); ax.tick_params(labelsize=7.5)
        ax.set_title(ttl, loc='left', fontsize=9.5)
    axs[0].text(SRC['lon'], SRC['lat'] - 0.08, '2014 Mww 6.9\n(W&C rectangle)', color='#7570b3', fontsize=8, ha='center', va='top')
    axs[0].text(-124.0, 40.38, 'Ferndale\nfault', color='#d6604d', fontsize=8)
    cols = {'M': '#2166ac', 'B': '#1b9e77', 'W': '#d95f02', 'K': '#7570b3'}
    # (d) misfit vs viscosity
    ax = fig.add_axes([0.04, 0.05, 0.27, 0.33])
    c0 = FT[FT.fitset == 'a_near'].chi2_A0.iloc[0]
    for mm in MODELS:
        h = FT[(FT.fitset == 'a_near') & (FT.model == mm)]
        ax.plot(h.log10_eta, h.chi2, 'o-', color=cols[mm], label=f'{mm}: best amplitude (0-2)')
        ax.plot(h.log10_eta, h.chi2_A1, 's--', color=cols[mm], alpha=0.45, label=f'{mm}: USGS moment')
    ax.axhline(c0, color='k', ls=':', label='no postseismic term')
    ax.set_yscale('log'); ax.set_ylim(60, 1e4); ax.set_xlabel('log10 viscosity (Pa s) (K: transient viscosity)')
    ax.set_ylabel('chi2, near stations, T3-T2 E+N')
    ax.set_title(f'(d) Misfit vs viscosity, near stations (n = {int(FT[FT.fitset == "a_near"].n_data.iloc[0])})', loc='left', fontsize=10)
    ax.legend(fontsize=6.5, ncol=2)
    # (e) time shape: near-30-km mean E velocity change per S1 window
    ax = fig.add_axes([0.37, 0.05, 0.27, 0.33])
    near30 = g[(g['diff'] == 'T3-T2') & (g.set == 'near') & (g.dtr <= 30)].sta.unique()
    if P is not None:
        ob = observed_windows(near30); pairs = ob.attrs['pairs']
        tm = {k: w.t0 + (w.t1 - w.t0) / 2 for k, w in W.iterrows()}
        ob = ob[ob.index.isin([k for k in tm if tm[k] < pd.Timestamp('2021-01-01')])]
        ax.errorbar([tm[k] for k in ob.index], ob.dv, ob.se, fmt='o', color='k', capsize=2, label=f'observed (mean of {len(near30)} stations)')
        for mm, lg, aa, ls in ((m, le, A, '-'), ('M', 19.0, 1.0, '--'), ('M', 17.5, 1.0, ':'), ('B', 20.0, 1.0, '-')):
            if P[(P.model == mm) & (P.log10_eta == lg)].empty:
                continue
            q = pred_windows(P, pairs, mm, lg)
            q = q[[k for k in q.index if tm[k] < pd.Timestamp('2021-01-01')]]
            col = cols[mm] if not (mm == m and lg == le and aa == A) else '#e41a1c'
            ax.step([W.t0[k] for k in q.index] + [W.t1[q.index[-1]]], np.r_[aa * q.values, aa * q.values[-1]], where='post', ls=ls,
                    color=col, label=f'{mm} 10^{lg:.1f}, amplitude {aa:.2f}')
        ax.axvline(T_QUAKE, color='#7570b3', lw=0.8); ax.axvline(pd.Timestamp('2016-12-08'), color='0.5', lw=0.8, ls='--')
        ax.text(pd.Timestamp('2016-12-20'), 0.97, 'M6.6\n2016-12', transform=ax.get_xaxis_transform(), fontsize=7, va='top', color='0.4')
        ax.set_ylim(-3, 6)
    ax.axhline(0, color='0.5', lw=0.7); ax.set_ylabel('E velocity minus 2010-13 mean (mm/yr)')
    ax.set_title('(e) Stations <= 30 km from the Ferndale trace: yearly windows', loc='left', fontsize=10); ax.legend(fontsize=6.5)
    # (f) profile vs distance from the Ferndale trace
    ax = fig.add_axes([0.70, 0.05, 0.28, 0.33])
    h = g[(g['diff'] == 'T3-T2') & (g.set == 'near')]
    ax.errorbar(h.dtr, h.obs_E, h.sig_E, fmt='o', color='k', ms=4, label='observed E')
    ax.plot(h.dtr, A * h.pred_E, 's', color='#e41a1c', ms=5, label=f'M 10^{le:.1f}, amplitude {A:.2f}')
    h19 = SP[(SP.model == 'M') & (SP.log10_eta == 19.0) & (SP['diff'] == 'T3-T2') & (SP.set == 'near')]
    ax.plot(h19.dtr, h19.pred_E, '^', color='#2166ac', ms=5, mfc='none', label='M 10^19.0, USGS moment')
    ax.axhline(0, color='0.5', lw=0.7); ax.set_xlabel('distance from the Ferndale trace (km)'); ax.set_ylabel('T3-T2 east (mm/yr)')
    ax.set_title('(f) Near stations: T3-T2 east vs distance', loc='left', fontsize=10); ax.legend(fontsize=7)
    fig.suptitle('Test T2: viscoelastic relaxation after the 2014-03-10 Mww 6.9 offshore Gorda-plate earthquake (PSGRN/PSCMP) vs '
                 'the 2014-16 velocity change (first look)', fontsize=13, fontweight='bold', y=0.985)
    fig.savefig(f'{R0}/figures/ffslip_2014_visco.png', dpi=120, bbox_inches='tight')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--only', default='', help='comma list of PSGRN run names (grn stage), e.g. grn_M_e18.0')
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    F = fault_geometry()
    print('source:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in {**SRC, **F}.items()}, flush=True)
    if a.stage in ('bound', 'all'):
        stage_bound(a)
    if a.stage in ('grn', 'all'):
        stage_grn(a)
    if a.stage in ('cmp', 'all'):
        stage_cmp(a)
    if a.stage in ('analyse', 'all'):
        stage_analyse(a)
    if a.stage == 'figure':                      # redraw from the written tables
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        make_figure(stations(), pd.read_csv(f'{D}/s2014_visco_station_pred.csv'), pd.read_csv(f'{D}/s2014_visco_fits.csv'), plt,
                    pd.read_csv(f'{D}/s2014_visco_patterns.csv.gz'), pd.read_csv(f'{D}/s1_windows.csv', parse_dates=['t0', 't1']))

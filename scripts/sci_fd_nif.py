#!/usr/bin/env python
"""Network Inversion Filter (Segall & Matthews 1997; McGuire & Segall 2003) for time-dependent slip on the 2022 M6.4
Ferndale fault from daily GNSS, with the common mode estimated JOINTLY. Plan plans/ferndale_nif_plan.md, all 14 changes of the
Fable review plans/ferndale_nif_review.md applied (2026-12-02). FIRST LOOK, not reviewed.

SIGN: positive Ferndale slip = the 2022 coseismic sense = LEFT-lateral on the ENE plane (north side moves WSW, toward -x).
  (The earlier scripts sci_fd_okada_*.py call this sense 'right-lateral'; the physics is the same, the label was wrong.)
Data: NGL IGS20 daily tenv3 (data/sci/gnss/raw/tenv3), raw, E and N only (near_clean / near_resid of sci_gnss.py have the
  far-station CME removed and are NOT used). Quality cut as sci_gnss (formal sigma < 4 x median).
  Near set: all sci_gnss near stations within 110 km of the M6.4 epicentre (30, incl. CME5/CME6, P058, P170, CAEU, P793);
  far set: 35 of the sci_gnss far stations (168-480 km from the epicentre), long records, low WRMS, spread in azimuth,
  Central Valley / Santa Clara aquifer sites excluded; every station has its own benchmark state.
  Pre-fit (fixed): a provisional far-station mean residual is subtracted, then offset + velocity + annual + semiannual (+ NGL
  steps inside the window) are fitted robustly on 2009-01-01..2021-11-30 and removed (offset/velocity/seasonal/steps); the
  common mode stays in the data. 5-day bin means, bin edges at every quake date used for a free offset and at the span dates.
  Bin sigma = scale x daily white sigma (MAD of day-to-day differences / sqrt 2) / sqrt(days in bin).
  Steps: equipment steps always free; NGL earthquake steps free only where a point-source estimate of the coseismic offset,
  M0 / (4 pi mu r^2) with r = sqrt(d^2 + 10^2), exceeds 0.5 sigma of a 5-day bin (scale 1.5). Free offset = process-noise
  impulse (100 mm) on the station-component benchmark state; quake day dropped; bins straddling an equipment step dropped.
State: Ferndale plane (az 72.3 deg through the epicentre, vertical, x along strike from the epicentre, z depth),
  6 patches x in [-15,0], [0,25], [25,45] km x z in [5,15], [15,30] km; the shallow row (5-15 km) lies above the slab
  interface and is a 'shallow / above-interface' test source, not the same fault. Per source slip (mm) and slip rate; rate =
  random walk whose scale is set in MOMENT RATE (alpha, 1e16 N m/yr/sqrt(yr)) so all patch sizes get the same moment prior;
  slip-rate states start at 0 with a tight prior (0.1 mm/yr).
  Mendocino fault (all variants, active from 2021-12-20, Petrolia + later M7 postseismic): the plane of the USGS FFM
  nc75095651 (strike 96, dip 88, 0.4-22 km), W part = the FFM plane, E part = its extension to -124.25; right-lateral;
  moment-rate random walk alpha_mend.
  Common mode cE, cN: white, sd 50 mm (free each epoch). Benchmark per station-component: random walk tau + free offsets.
  Near stations: + first-order Gauss-Markov state (sd sgm, correlation time tc) per component.
  Variant a = the above; b = + 4 slab-interface regions (slab2 depth, Shelly et al. postseismic area -124.4..-122.7 E,
  39.9..40.9 N, split at -123.55 E and 40.4 N), each with 2 free slip components (strike- and dip-slip), same alpha;
  c = a + network-wide planar gradient of E and N (4 random-walk states, sgrad mm/100 km/sqrt(yr)).
  Green's functions: cutde triangles (= Okada), half-space nu 0.25.
Estimation: Kalman filter + RTS smoother (lagged slip covariances via the smoother gains); hyperparameters by maximum
  innovation log-likelihood (coordinate grid search, profile likelihood reported); runs also at 3x and 10x the ML alpha.
  Main run 2009-01-01..2024-11-30. Synthetic data sets are filtered in the same pass as the real data (the filter is linear,
  so 'recovered' = smoother applied to the injected signal; the noise level comes from the random-date null).
Stages: prep | grid | run | fig | all. Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_nif.py all
Outputs data/sci/ferndale_nif/, figures/fd_nif.png."""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
sys.path.append('/home/seismic/pylib')
import sci_gnss as SG  # noqa: E402
OUT = f'{R0}/data/sci/ferndale_nif'
os.makedirs(OUT, exist_ok=True)

EPI = (40.525, -124.423)
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195                                                   # noqa: E702
AZF = 72.3                                    # aftershock-fitted trace (scripts/poster_ferndale_fault_slip.py)
NU, MU = 0.25, 3e10
STA13 = ['P157', 'P158', 'P159', 'P160', 'P161', 'P162', 'P163', 'P166', 'P167', 'P168', 'P169', 'P165', 'P326']
PATCHES = [('W shallow', -15, 0, 5, 15), ('W deep', -15, 0, 15, 30), ('R shallow', 0, 25, 5, 15), ('R deep', 0, 25, 15, 30),
           ('E shallow', 25, 45, 5, 15), ('E deep', 25, 45, 15, 30)]
NP = len(PATCHES)
AREA = np.array([(p[2] - p[1]) * (p[4] - p[3]) * 1e6 for p in PATCHES])                                  # m^2
T0 = '2009-01-01'
FIT0, FIT1 = '2009-01-01', '2021-11-30'
BIN = 5
QD = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20', '2022-12-20', '2024-12-05'])
SIG_C, SIG_FREE, V0SD, SIG_JUMP = 50.0, 100.0, 0.1, 3000.0
T_MEND = '2021-12-20'
EXCL_FAR = {'P265', 'P267', 'P268', 'P275', 'UCD1', 'CMOD', 'P309', 'LUTZ', 'SLAC'}
NFAR = 35
SPAN_L = None


def spans(T1):
    S = {'2014': ('2014-03-02', '2014-05-01'), '2016': ('2015-12-19', '2016-02-17'), '2022': ('2023-01-19', min(T1, '2024-12-01'))}
    if T1 > '2025-01-01':
        S['postM7'] = ('2024-12-06', T1)
    return S


def mjd(d):
    return SG.dt2mjd(d)


def en(lat, lon):
    return (np.asarray(lon) - EPI[1]) * KX, (np.asarray(lat) - EPI[0]) * KY


# ---- Green's functions ------------------------------------------------------------------------------------------
def tri_disp(E, N, tris_km, slipvec):
    """Surface E, N displacement (same unit as slip) at points (km) from triangles (k, 3, 3) in km (z up, negative down)."""
    import cutde.halfspace as HS
    obs = np.ascontiguousarray(np.c_[E, N, np.zeros(len(E))] * 1e3)
    tr = np.ascontiguousarray(np.asarray(tris_km, float) * 1e3)
    sl = np.ascontiguousarray(np.tile(np.asarray(slipvec, float), (len(tr), 1)))
    return HS.disp_free(obs, tr, sl, NU)[:, :2]


def orient_up(tris):
    """Make every triangle's normal point up (consistent strike/dip-slip directions on a mesh)."""
    tris = np.array(tris, float)
    nz = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])[:, 2]
    tris[nz < 0] = tris[nz < 0][:, [0, 2, 1]]
    return tris


def fern_rect(x0, x1, z0, z1):
    ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)])                                       # noqa: E702
    p = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    c = np.array([[px * u[0], px * u[1], -pz] for px, pz in p])
    return np.array([c[[0, 1, 2]], c[[0, 2, 3]]])


def fern_sign():
    """+1 if unit strike-slip [1,0,0] moves a point north of the fault toward -x (WSW) = 2022 coseismic sense (left-lateral)."""
    ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)]); v = np.array([-u[1], u[0]])          # noqa: E702
    pt = 10 * u + 5 * v
    d = tri_disp(np.array([pt[0]]), np.array([pt[1]]), fern_rect(0, 30, 10, 25), [1, 0, 0])[0]
    return 1.0 if d @ u < 0 else -1.0


def mend_tris():
    """Mendocino plane of the USGS FFM nc75095651: strike 96, dip 88 (to az 186), 0.4-22 km; W = FFM extent, E = extension to -124.25."""
    top = [(-125.165550, 40.3842850), (-124.517105, 40.3323593)]
    e0, n0 = en(top[0][1], top[0][0]); e1, n1 = en(top[1][1], top[1][0])
    s = np.array([e1 - e0, n1 - n0]); L = np.hypot(*s); s = s / L                                    # noqa: E702
    lE = (en(40.31, -124.25)[0] - e0) / s[0]                                                           # along-strike km to -124.25
    off = (22 - 0.4) / np.tan(np.radians(88)) * np.array([np.sin(np.radians(186)), np.cos(np.radians(186))])
    out = {}
    for lab, a, b in (('W', 0, L), ('E', L, lE)):
        P0 = np.array([e0, n0]) + a * s; P1 = np.array([e0, n0]) + b * s                              # noqa: E702
        c = np.array([[*P0, -0.4], [*P1, -0.4], [*(P1 + off), -22], [*(P0 + off), -22]])
        out[lab] = np.array([c[[0, 1, 2]], c[[0, 2, 3]]])
    return out


def tri_area(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() * 1e6


def slab_interp():
    from scipy.interpolate import RegularGridInterpolator
    S = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep'])
    S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon)
    lo = np.sort(S.lon.unique()); la = np.sort(S.lat.unique())
    Z = S.pivot_table(index='lat', columns='lon', values='dep', dropna=False).reindex(index=la, columns=lo).values
    return RegularGridInterpolator((la, lo), Z, bounds_error=False)


def slab_regions():
    f = slab_interp(); out = {}
    for lab, (l0, l1, a0, a1) in {'slab SW': (-124.4, -123.55, 39.9, 40.4), 'slab SE': (-123.55, -122.7, 39.9, 40.4),
                                  'slab NW': (-124.4, -123.55, 40.4, 40.9), 'slab NE': (-123.55, -122.7, 40.4, 40.9)}.items():
        lo = np.linspace(l0, l1, 10); la = np.linspace(a0, a1, 6); tris = []
        for i in range(len(lo) - 1):
            for j in range(len(la) - 1):
                q = [(la[j], lo[i]), (la[j], lo[i + 1]), (la[j + 1], lo[i + 1]), (la[j + 1], lo[i])]
                z = f(q)
                if np.isnan(z).any():
                    continue
                c = np.array([[*en(a, b), d] for (a, b), d in zip(q, z)])
                tris += [c[[0, 1, 2]], c[[0, 2, 3]]]
        out[lab] = orient_up(tris)
    return out


def shelly_ps():
    """Shelly et al. (2024) 2-month postseismic interface slip (triangles, slip m); depth from slab2 at the corners."""
    f = slab_interp(); tris, slip = [], []
    cur = None
    for l in open(f'{R0}/data/faults/ffm/shelly2024/ps_slip_dist_outfile.txt'):
        if l.startswith('>'):
            if cur:
                tris.append(cur[:3]); cur = None                                                      # noqa: E702
            slip.append(float(l.split('-Z')[1])); cur = []
        else:
            lo, la = map(float, l.split()[:2]); cur.append((la, lo))
    if cur:
        tris.append(cur[:3])
    T = []
    for t in tris:
        z = f(t)
        T.append([[*en(a, b), d] for (a, b), d in zip(t, z)])
    T = np.array(T); ok = np.isfinite(T).all(axis=(1, 2))
    return orient_up(T[ok]), np.array(slip)[ok]


def shelly_field(E, N):
    """Surface E, N (mm) of Shelly's postseismic model at points, slip direction (ss, ds) fitted to their 2-month GNSS."""
    T, s = shelly_ps()
    G = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gnss_displacements_122122_022823.txt', sep=r'\s+', comment='#', header=None,
                    names=['lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su', 'sta']).dropna()
    ge, gn = en(G.lat.values, G.lon.values)

    def fld(e, n, comp):
        import cutde.halfspace as HS
        obs = np.ascontiguousarray(np.c_[e, n, np.zeros(len(e))] * 1e3)
        sl = np.zeros((len(T), 3)); sl[:, comp] = s
        return HS.disp_free(obs, np.ascontiguousarray(T * 1e3), np.ascontiguousarray(sl), NU)[:, :2] * 1e3   # mm
    A = np.c_[np.r_[fld(ge, gn, 0)[:, 0], fld(ge, gn, 0)[:, 1]], np.r_[fld(ge, gn, 1)[:, 0], fld(ge, gn, 1)[:, 1]]]
    d = np.r_[G.de, G.dn]; w = 1 / np.r_[G.se, G.sn]
    ab = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]
    ab_u = ab / np.hypot(*ab)                                                # direction from the fit, amplitude = model slip
    U = ab_u[0] * fld(E, N, 0) + ab_u[1] * fld(E, N, 1)
    return U, dict(ss=float(ab[0]), ds=float(ab[1]), norm=float(np.hypot(*ab)),
                   chi2_fit=float(((A @ ab - d) * w) @ ((A @ ab - d) * w)), chi2_zero=float((d * w) @ (d * w)), n=len(d))


def ffm_field(E, N):
    """USGS FFM nc73821036 (2022 M6.4) static field at the stations (mm, E/N) via Okada rectangles (sci_dose_response.Rect,
    rake 0 = left-lateral = coseismic sense here), and its moment projected on the 6 patches: subfault centre -> (x, z) on the
    Ferndale plane, LL component mu A slip cos(rake) with mu = 30 GPa (as the NIF; the FFM's own moment uses a larger rigidity). Returns U (ns, 2) and per-patch moments (NP + 1, last = outside the patches)."""
    import sci_dose_response as DR
    F = pd.read_csv(f'{R0}/data/faults/ffm/nc73821036_basic_inversion.param', sep=r'\s+', comment='#', header=None,
                    names=['lat', 'lon', 'dep', 'slip', 'rake', 'strike', 'dip', 't_rup', 't_ris', 't_fal', 'mo'], skiprows=9)
    F = F[pd.to_numeric(F.mo, errors='coerce').notna()].astype(float)
    fe, fn = en(F.lat.values, F.lon.values)
    P = np.column_stack([E, N, np.zeros(len(E))])
    U = sum(DR.Rect(e, n, r.dep, r.strike, r.dip, r.rake, 4.0, 4.0, r.slip / 100).disp(P) for e, n, r in zip(fe, fn, F.itertuples()))[:, :2] * 1e3  # slip in cm
    ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)])                                          # noqa: E702
    x = fe * u[0] + fn * u[1]; m0 = MU * 16e6 * F.slip.values / 100 * np.cos(np.radians(F.rake.values))  # noqa: E702  potency x 30 GPa (as the NIF)
    pm = np.zeros(NP + 1)
    for xi, zi, mi in zip(x, F.dep.values, m0):
        k = [i for i, p in enumerate(PATCHES) if p[1] <= xi < p[2] and p[3] <= zi < p[4]]
        pm[k[0] if k else NP] += mi
    return U, pm


SW_INFL = {('P170', 'e'): 2.45, ('P170', 'n'): 2.11, ('CABL', 'e'): 2.55, ('P388', 'e'): 1.45, ('P388', 'n'): 1.53}   # sqrt(chi2/obs) of run 1


# ---- prep -------------------------------------------------------------------------------------------------------
def choose_stations():
    S = pd.read_csv(f'{R0}/data/sci/gnss/station_meta.csv')
    S['e'], S['n'] = en(S.lat.values, S.lon.values); S['dist_epi'] = np.hypot(S.e, S.n)
    near = S[(S.set == 'near') & (S.dist_epi <= 110)].sort_values('dist_epi')
    F = S[(S.set == 'far') & ~S.sta.isin(EXCL_FAR) & (S.mjd0 <= mjd('2009-01-01')) & (S.mjd1 >= mjd('2025-01-01'))
          & (S.wrms_e < 2.0) & (S.wrms_n < 2.0)].copy()
    cv = F.lat.between(37.0, 40.5) & F.lon.between(-122.3, -120.9)                                       # Central Valley floor
    sc = F.lat.between(37.1, 37.5) & F.lon.between(-122.1, -121.6)                                       # Santa Clara valley
    F = F[~(cv | sc)].copy()
    F['az'] = np.degrees(np.arctan2(F.e, F.n)) % 360; F['sec'] = (F.az // 10).astype(int)
    F['score'] = F.wrms_e + F.wrms_n; F['rk'] = F.groupby('sec').score.rank(method='first')              # noqa: E702
    far = F.sort_values(['rk', 'score']).head(NFAR)
    return near.sta.tolist(), far.sta.tolist()


def parse_steps():
    rows = []
    for l in open(f'{SG.RAW}/steps.txt'):
        p = l.split()
        if len(p) < 3:
            continue
        try:
            d = pd.to_datetime(p[1], format='%y%b%d')
        except Exception:
            continue
        if p[2] == '2':
            rows.append((p[0], mjd(d), 2, float(p[4]), float(p[5]), p[6] if len(p) > 6 else ''))
        else:
            rows.append((p[0], mjd(d), 1, np.nan, np.nan, ' '.join(p[3:])))
    return pd.DataFrame(rows, columns=['sta', 'mjd', 'typ', 'dist', 'mag', 'info'])


def fit_station(df, steps, cm=None):
    m = df.mjd.values.astype(float)
    fw = (m >= mjd(FIT0)) & (m <= mjd(FIT1))
    sm = SG.usable_steps(m[fw], np.array(sorted(set(steps)), float))
    G, names = SG.design(m, sm)
    out = {'mjd': m.astype(int)}
    for k, c in enumerate('en'):
        y = df[c].values * 1e3
        yc = y - (cm[k][(m - mjd(T0)).astype(int)] if cm is not None else 0)
        okc = fw & np.isfinite(yc)
        x, r, ok = SG.robust_fit(G[okc], yc[okc])
        res = y - G @ x                                                     # the common mode stays in the data
        out[c] = res; out['vel_' + c] = x[1]
        mm = m[okc][ok]; rr = r[ok]; cons = np.diff(mm) == 1                                          # noqa: E702
        dr = np.diff(rr)[cons]
        out['sw_' + c] = 1.4826 * np.median(np.abs(dr - np.median(dr))) / np.sqrt(2)
        out['wrms_' + c] = float(np.nanstd(r[ok]))
    return out


def load_station(s, T1):
    df = SG.load_tenv3(s)
    df = df[(df.mjd >= mjd(T0)) & (df.mjd < mjd(T1))]
    sig = df[['se', 'sn', 'su']].values
    return df[(sig < 4 * np.nanmedian(sig, axis=0)).all(axis=1)].reset_index(drop=True)


def stage_prep(T1='2024-12-01', tag='main'):
    near, far = choose_stations(); stas = near + far; nnear = len(near)
    STP = parse_steps()
    raw = {s: load_station(s, T1) for s in stas}
    # provisional far-station mean residual (pre-fit consistency, review item 8)
    nday = mjd(T1) - mjd(T0); acc = np.zeros((2, nday)); cnt = np.zeros((2, nday))
    for s in far:
        o = fit_station(raw[s], STP[STP.sta == s].mjd.values)
        i = o['mjd'] - mjd(T0)
        for k, c in enumerate('en'):
            ok = np.isfinite(o[c]); acc[k, i[ok]] += o[c][ok]; cnt[k, i[ok]] += 1
    cm = np.where(cnt >= 8, acc / np.maximum(cnt, 1), 0.0)
    fits = {s: fit_station(raw[s], STP[STP.sta == s].mjd.values, cm) for s in stas}
    sw = np.array([[fits[s]['sw_e'], fits[s]['sw_n']] for s in stas])
    # free offsets
    free = []                                                                # (sta index, mjd, typ, info)
    for j, s in enumerate(stas):
        st = STP[(STP.sta == s) & (STP.mjd >= mjd(T0)) & (STP.mjd < mjd(T1))]
        sb = 0.5 * 1.5 * sw[j].min() / np.sqrt(BIN)
        for r in st.itertuples():
            if r.typ == 1:
                free.append((j, r.mjd, 1, r.info, np.nan))
            else:
                u = 10 ** (1.5 * r.mag + 9.1) / (4 * np.pi * MU * ((r.dist ** 2 + 100) * 1e6)) * 1e3
                if u > sb:
                    free.append((j, r.mjd, 2, r.info, u))
    FR = pd.DataFrame(free, columns=['j', 'mjd', 'typ', 'info', 'u_pred_mm']).drop_duplicates(['j', 'mjd'])
    # refit: the pre-fit uses only the steps the filter frees (equipment + freed quake steps), code review 9
    fits = {s: fit_station(raw[s], FR[FR.j == j].mjd.values, cm) for j, s in enumerate(stas)}
    # down-weight the stations whose normalised innovations had chi2/obs > 2 in the first run (code review 10)
    for (s_, c_), f_ in SW_INFL.items():
        if s_ in stas:
            sw[stas.index(s_), 'en'.index(c_)] *= f_
    qdays = sorted(set(FR[FR.typ == 2].mjd) | {mjd(d) for d in QD if mjd(T0) < mjd(d) < mjd(T1)})
    SP = spans(T1)
    spec = np.array(sorted(set(qdays) | {mjd(a) for a, b in SP.values()} | {mjd(b) for a, b in SP.values() if mjd(b) < mjd(T1)}), float)
    reg = np.arange(mjd(T0), mjd(T1), BIN).astype(float)
    reg = reg[[np.all(np.abs(r - spec) > 2) or r == mjd(T0) for r in reg]]
    edges = np.unique(np.r_[reg, spec, mjd(T1)]); nb = len(edges) - 1
    tm = 0.5 * (edges[:-1] + edges[1:])
    Y = np.full((nb, len(stas), 2), np.nan); NN = np.zeros((nb, len(stas)), int)
    FREE = np.zeros((nb, len(stas)), bool); FREE22 = np.zeros((nb, len(stas)), bool); meta = []
    for j, s in enumerate(stas):
        o = fits[s]; m = o['mjd']; keep = np.ones(len(m), bool)
        b_of = np.searchsorted(edges, m, 'right') - 1
        for r in FR[FR.j == j].itertuples():
            b = np.searchsorted(edges, r.mjd, 'right') - 1
            if edges[b] == r.mjd:
                keep &= m != r.mjd; FREE[b, j] = True                                                  # noqa: E702
                if r.mjd == mjd('2022-12-20'):
                    FREE22[b, j] = True
            else:
                keep &= b_of != b
                if b + 1 < nb:
                    FREE[b + 1, j] = True
        for k, c in enumerate('en'):
            v = o[c]; ok = keep & np.isfinite(v)
            sums = np.bincount(b_of[ok], v[ok], minlength=nb); cn = np.bincount(b_of[ok], minlength=nb)
            Y[:, j, k] = np.where(cn >= 2, sums / np.maximum(cn, 1), np.nan)
            NN[:, j] = np.maximum(NN[:, j], cn)
        meta.append(dict(sta=s, set='near' if j < nnear else 'far', n_days=len(m), n_bins=int(np.isfinite(Y[:, j, 0]).sum()),
                         n_free=int(FREE[:, j].sum()), sw_e=sw[j, 0], sw_n=sw[j, 1], wrms_e=o['wrms_e'], wrms_n=o['wrms_n'],
                         vel_e_fixed=o['vel_e'], vel_n_fixed=o['vel_n']))
    S = pd.read_csv(f'{R0}/data/sci/gnss/station_meta.csv').set_index('sta')
    M = pd.DataFrame(meta); M['lat'] = S.lat[M.sta].values; M['lon'] = S.lon[M.sta].values
    M['E_km'], M['N_km'] = en(M.lat.values, M.lon.values); M['dist_epi_km'] = np.hypot(M.E_km, M.N_km)
    M.to_csv(f'{OUT}/stations_{tag}.csv', index=False)
    FR['sta'] = [stas[j] for j in FR.j]; FR.to_csv(f'{OUT}/free_offsets_{tag}.csv', index=False)
    E, N = M.E_km.values, M.N_km.values
    sg = fern_sign()
    SRC = {}
    for (lab, x0, x1, z0, z1) in PATCHES:
        SRC[lab] = (sg * tri_disp(E, N, fern_rect(x0, x1, z0, z1), [1, 0, 0]), (x1 - x0) * (z1 - z0) * 1e6)
    for lab, tr in mend_tris().items():
        g = tri_disp(E, N, tr, [1, 0, 0])
        # right-lateral check: a point 10 km north of the plane middle must move east
        c = tr[0].mean(0)
        gt = tri_disp(np.array([c[0]]), np.array([c[1] + 10]), tr, [1, 0, 0])[0]
        SRC['Mendocino ' + lab] = ((1 if gt[0] > 0 else -1) * g, tri_area(tr))
    for lab, tr in slab_regions().items():
        SRC[lab + ' ss'] = (tri_disp(E, N, tr, [1, 0, 0]), tri_area(tr))
        SRC[lab + ' ds'] = (tri_disp(E, N, tr, [0, 1, 0]), tri_area(tr))
    d = np.hypot(E, N)                    # near-only westward drift pattern (code review 4): 1 at <= 12 km, 0 at >= 80 km, E only
    SRC['drift W'] = (np.c_[-np.clip((80 - d) / (80 - 12), 0, 1), np.zeros_like(d)], np.nan)
    names = list(SRC)
    G = np.stack([SRC[k][0] for k in names], -1); A = np.array([SRC[k][1] for k in names])
    UFFM, ffm_patch = ffm_field(E, N)
    np.savez(f'{OUT}/prep_{tag}.npz', UFFM=UFFM, FFM_PATCH=ffm_patch, Y=Y, NN=NN, SW=sw, FREE=FREE, FREE22=FREE22, edges=edges, tm=tm, G=G, A=A,
             src=np.array(names), sta=np.array(stas), nnear=nnear, E=E, N=N, sign=sg, T1=mjd(T1))
    print(f'prep {tag}: {nnear} near + {len(far)} far, {nb} bins, free offsets {int(FREE.sum())} ({int(FREE22.sum())} at 2022-12-20); '
          f'sign {sg}; max|G| Ferndale far {np.abs(G[nnear:, :, :NP]).max():.4f} near {np.abs(G[:nnear, :, :NP]).max():.4f}', flush=True)


def load_prep(tag='main'):
    D = dict(np.load(f'{OUT}/prep_{tag}.npz', allow_pickle=False))
    D['nnear'] = int(D['nnear']); D['src'] = list(D['src']); D['sta'] = list(D['sta'])
    return D


# ---- filter -----------------------------------------------------------------------------------------------------
HDEF = dict(alpha=1.0, alpha_mend=10.0, tau=1.0, scale=1.5, sgm=1.0, tc=60.0, sgrad=0.3, qdrift=1.0)


def model(D, variant):
    """a: Ferndale + Mendocino; b: a + slab regions; c: a + network gradient (MAIN, preferred by the likelihood);
    d: c + near-only westward drift nuisance (amplitude at <= 12 km, integrated random walk from 2021-12-20)."""
    use = [k for k in D['src'] if not (k.startswith('slab') and variant != 'b') and not (k.startswith('drift') and variant != 'd')]
    idx = [D['src'].index(k) for k in use]
    return use, idx


def nif(D, variant, H, Ys=None, store=False, coseis=False, drop=()):
    """Batched Kalman filter (+ RTS smoother if store). Ys: (m, nb, ns, 2) data sets sharing the real-data mask
    (set 0 = the real data). Returns dict with ll (set 0), XS (nb, n, m) etc."""
    names, idx = model(D, variant)
    G = D['G'][:, :, idx]; A = D['A'][idx]; nsrc = len(idx)
    Y0 = D['Y'].copy()
    for s in drop:
        Y0[:, D['sta'].index(s)] = np.nan
    if Ys is None:
        Ys = Y0[None]
    nb, ns = Y0.shape[:2]; nn = D['nnear']; m = Ys.shape[0]
    tm = D['tm']; tonm = mjd(T_MEND)
    ngr = 4 if variant in ('c', 'd') else 0
    iV, iC = nsrc, 2 * nsrc; iGr = iC + 2; iB = iGr + ngr; iM = iB + 2 * ns; n = iM + 2 * nn
    Hf = np.zeros((2 * ns, n))
    xs, ys = D['E'] / 100, D['N'] / 100
    for j in range(ns):
        for c in range(2):
            r = 2 * j + c
            Hf[r, :nsrc] = G[j, c]; Hf[r, iC + c] = 1; Hf[r, iB + r] = 1                              # noqa: E702
            if ngr:
                Hf[r, iGr + 2 * c] = xs[j]; Hf[r, iGr + 2 * c + 1] = ys[j]                            # noqa: E702
            if j < nn:
                Hf[r, iM + r] = 1
    mask = np.isfinite(Y0.reshape(nb, 2 * ns))
    yall = Ys.reshape(m, nb, 2 * ns)
    rall = ((H['scale'] * D['SW'][None] / np.sqrt(np.maximum(D['NN'], 1))[:, :, None]) ** 2).reshape(nb, 2 * ns)
    # per-source slip-rate random-walk scale (mm/yr/sqrt(yr)) from the moment-rate scale (1e16 N m/yr/sqrt(yr))
    mend = np.array([k.startswith('Mendocino') for k in names])
    drift = np.array([k.startswith('drift') for k in names])
    with np.errstate(invalid='ignore'):
        qs = np.where(drift, H.get('qdrift', 1.0), np.where(mend, H['alpha_mend'], H['alpha']) * 1e16 / (MU * A) * 1e3)
    ton = np.where(mend | drift, tonm, -1e9)
    FREE = D['FREE'] & ~D['FREE22'] if coseis else D['FREE']
    k22 = int(np.searchsorted(D['edges'], mjd('2022-12-20'), 'right') - 1)
    x = np.zeros((n, m)); P = np.zeros((n, n))
    P[:nsrc, :nsrc] = np.eye(nsrc) * 1e-6; P[iV:iC, iV:iC] = np.diag(np.where(ton < 0, V0SD ** 2, 1e-10))  # noqa: E702
    if ngr:
        P[iGr:iB, iGr:iB] = np.eye(ngr) * 1.0
    P[iB:iM, iB:iM] = np.eye(2 * ns) * SIG_FREE ** 2
    P[iM:, iM:] = np.eye(2 * nn) * H['sgm'] ** 2
    ll = 0.0; nobs = 0; NU_ = np.full((nb, 2 * ns), np.nan)
    if store:
        XP = np.zeros((nb, n, m)); XF = np.zeros((nb, n, m)); PP = np.zeros((nb, n, n)); PF = np.zeros((nb, n, n)); DT = np.zeros(nb)
    a2 = qs ** 2
    for k in range(nb):
        dt = (tm[k] - tm[k - 1]) / 365.25 if k else 0.0
        phi = np.exp(-dt * 365.25 / H['tc'])
        x[:nsrc] += dt * x[iV:iC]; x[iC:iGr] = 0; x[iM:] *= phi
        P[:nsrc, :] += dt * P[iV:iC, :]; P[:, :nsrc] += dt * P[:, iV:iC]
        P[iC:iGr, :] = 0; P[:, iC:iGr] = 0
        P[iM:, :] *= phi; P[:, iM:] *= phi
        act = (tm[k] >= ton) * a2
        di = np.arange(nsrc)
        P[di, di] += act * dt ** 3 / 3; P[di, iV + di] += act * dt ** 2 / 2; P[iV + di, di] += act * dt ** 2 / 2; P[iV + di, iV + di] += act * dt
        P[iC, iC] = P[iC + 1, iC + 1] = SIG_C ** 2
        if ngr:
            P[np.arange(iGr, iB), np.arange(iGr, iB)] += H['sgrad'] ** 2 * dt
        P[np.arange(iB, iM), np.arange(iB, iM)] += H['tau'] ** 2 * dt + np.repeat(FREE[k], 2) * SIG_FREE ** 2
        P[np.arange(iM, n), np.arange(iM, n)] += H['sgm'] ** 2 * (1 - phi ** 2)
        if coseis and k == k22:
            P[np.arange(NP), np.arange(NP)] += SIG_JUMP ** 2
        if store:
            XP[k] = x; PP[k] = P; DT[k] = dt
        ok = mask[k]
        if ok.any():
            Hk = Hf[ok]; yk = yall[:, k, ok].T
            HP = Hk @ P
            S = HP @ Hk.T + np.diag(rall[k, ok])
            cf = cho_factor(S, lower=True)
            v = yk - Hk @ x
            KT = cho_solve(cf, HP)
            x = x + KT.T @ v
            P = P - HP.T @ KT; P = 0.5 * (P + P.T)                                                      # noqa: E702
            ll += -0.5 * (2 * np.log(np.diag(cf[0])).sum() + v[:, 0] @ cho_solve(cf, v[:, 0]) + ok.sum() * np.log(2 * np.pi))
            Si = cho_solve(cf, np.eye(len(S)))                     # conditional (leave-one-out) normalised innovations
            nobs += ok.sum(); NU_[k, ok] = (Si @ v[:, 0]) / np.sqrt(np.diag(Si))
        if store:
            XF[k] = x; PF[k] = P
    out = dict(ll=ll, nobs=int(nobs), nu=NU_, names=names, nsrc=nsrc, n=n, iC=iC, iGr=iGr, iB=iB, iM=iM)
    if not store:
        return out
    XS = np.zeros((nb, n, m)); XS[-1] = XF[-1]; Ps = PF[-1].copy()
    PSd = np.zeros((nb, n)); PSd[-1] = np.diag(Ps)
    PSs = np.zeros((nb, n, NP)); PSs[-1] = Ps[:, :NP]
    C = np.zeros((nb, n, n))
    for k in range(nb - 2, -1, -1):
        dt = DT[k + 1]; phi = np.exp(-dt * 365.25 / H['tc'])
        F = np.eye(n); F[np.arange(nsrc), iV + np.arange(nsrc)] = dt; F[iC, iC] = F[iC + 1, iC + 1] = 0
        F[np.arange(iM, n), np.arange(iM, n)] = phi
        Ck = cho_solve(cho_factor(PP[k + 1], lower=True), F @ PF[k]).T
        XS[k] = XF[k] + Ck @ (XS[k + 1] - XP[k + 1])
        Ps = PF[k] + Ck @ (Ps - PP[k + 1]) @ Ck.T; Ps = 0.5 * (Ps + Ps.T)                               # noqa: E702
        C[k] = Ck; PSd[k] = np.diag(Ps); PSs[k] = Ps[:, :NP]
    out.update(XS=XS, PSd=PSd, PSs=PSs, C=C, Hf=Hf, resid=Y0.reshape(nb, 2 * ns) - XS[:, :, 0] @ Hf.T)
    return out


def slip_cov(R, j, k):
    M = R['PSs'][k]
    for i in range(k - 1, j - 1, -1):
        M = R['C'][i] @ M
    return M[:NP]


def delta(R, k0, k1, w, iset=0):
    d = R['XS'][k1, :NP, iset] - R['XS'][k0, :NP, iset]
    V0 = R['PSs'][k0][:NP]; V1 = R['PSs'][k1][:NP]; C01 = slip_cov(R, k0, k1)
    return float(w @ d), float(np.sqrt(max(w @ (V0 + V1 - C01 - C01.T) @ w, 0)))


def kidx(edges, t):
    """last bin ending <= t."""
    return int(np.searchsorted(edges, min(mjd(t), edges[-1]), 'right') - 2)


GROUPS = {'W (x -15..0)': [0, 1], 'rupture (x 0..25)': [2, 3], 'E/Fortuna (x 25..45)': [4, 5], 'shallow (5-15 km)': [0, 2, 4],
          'deep (15-30 km)': [1, 3, 5], 'total': list(range(NP))}


def wvec(ps):
    w = np.zeros(NP); w[ps] = MU * AREA[ps] / 1e3
    return w


def mw(m0):
    return (np.log10(abs(m0)) - 9.1) / 1.5 if m0 else np.nan


def span_table(R, D, run, iset=0):
    rows = []
    for sp, (a, b) in spans(T1str(D)).items():
        k0, k1 = kidx(D['edges'], a), kidx(D['edges'], b)
        for p, P in enumerate(PATCHES):
            w = np.zeros(NP); w[p] = 1
            ds, sd = delta(R, k0, k1, w, iset)
            rows.append(dict(run=run, span=sp, what=P[0], slip_mm=ds, slip_sd_mm=sd, M0=MU * AREA[p] * ds / 1e3, M0_sd=MU * AREA[p] * sd / 1e3))
        for g, ps in GROUPS.items():
            m0, sd = delta(R, k0, k1, wvec(ps), iset)
            rows.append(dict(run=run, span=sp, what=g, slip_mm=np.nan, slip_sd_mm=np.nan, M0=m0, M0_sd=sd))
    T = pd.DataFrame(rows); T['z_formal'] = T.M0 / T.M0_sd
    return T


def T1str(D):
    return str((pd.Timestamp('1858-11-17') + pd.Timedelta(days=int(D['edges'][-1]))).date())


# ---- hyperparameter search --------------------------------------------------------------------------------------
def _ll(args):
    variant, H = args
    D = load_prep()
    return dict(variant=variant, **H, ll=nif(D, variant, H)['ll'])


def pool_map(f, jobs, nproc=12):
    from multiprocessing import Pool
    with Pool(min(nproc, len(jobs))) as p:
        return p.map(f, jobs, chunksize=1)


def lr_edge(alpha, ll, dll):
    """Largest alpha with ll >= max - dll, interpolated linearly in log(alpha) on the profile."""
    o = np.argsort(alpha); a = np.log(np.asarray(alpha)[o]); l = np.asarray(ll)[o] - np.max(ll) + dll   # noqa: E702
    k = int(np.argmax(np.asarray(ll)[o]))
    for i in range(k, len(a) - 1):
        if l[i] >= 0 > l[i + 1]:
            return float(np.exp(a[i] + (a[i + 1] - a[i]) * l[i] / (l[i] - l[i + 1])))
    return float(np.exp(a[-1]))


def stage_grid():
    """Hyperparameters tuned in variant c (network gradient), the model the likelihood prefers (code review 6)."""
    rows = []
    H = dict(HDEF)
    jobs = [('c', dict(H, tau=t, scale=s, sgm=g, tc=c, sgrad=gr)) for t in (0.7, 1.4, 2.8) for s in (1.2, 1.5, 1.9) for g in (0.35, 0.5, 0.7)
            for c in (30, 60, 120) for gr in (0.3,)]
    R = pd.DataFrame(pool_map(_ll, jobs, 20)); R['pass'] = 'noise1'; rows.append(R)
    b = R.iloc[R.ll.argmax()]; H.update({k: float(b[k]) for k in ('tau', 'scale', 'sgm', 'tc')})
    jobs = [('c', dict(H, sgrad=g, alpha_mend=am)) for g in (0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9) for am in (30, 100, 300)]
    R = pd.DataFrame(pool_map(_ll, jobs, 20)); R['pass'] = 'sgrad_mend'; rows.append(R)
    b = R.iloc[R.ll.argmax()]; H.update(sgrad=float(b.sgrad), alpha_mend=float(b.alpha_mend))
    jobs = [('c', dict(H, tau=H['tau'] * t, scale=H['scale'] * s, sgm=H['sgm'] * g, tc=H['tc'] * c))
            for t in (0.8, 1, 1.25) for s in (0.9, 1, 1.1) for g in (0.8, 1, 1.25) for c in (0.7, 1, 1.4)]
    R = pd.DataFrame(pool_map(_ll, jobs, 20)); R['pass'] = 'noise2'; rows.append(R)
    b = R.iloc[R.ll.argmax()]; H.update({k: float(b[k]) for k in ('tau', 'scale', 'sgm', 'tc')})
    AL = (0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.85, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2, 3, 10, 30, 100)
    jobs = [('c', dict(H, alpha=a)) for a in AL] + [('a', dict(H, alpha=a)) for a in AL[:-3]] + \
           [('d', dict(H, qdrift=q)) for q in (0.1, 0.3, 1, 3, 10, 30)]
    R = pd.DataFrame(pool_map(_ll, jobs, 20)); R['pass'] = 'profile'; rows.append(R)
    C = R[R.variant == 'c']; H['alpha'] = float(C.alpha.values[C.ll.argmax()])
    H['alpha_LR'] = lr_edge(C.alpha.values, C.ll.values, 1.92)          # chi2_1 95 %
    H['alpha_LR_mix'] = lr_edge(C.alpha.values, C.ll.values, 1.35)      # 50:50 chi2_0/chi2_1 mixture (boundary), for reference
    Dd = R[R.variant == 'd']; H['qdrift'] = float(Dd.qdrift.values[Dd.ll.argmax()])
    H['ll_c_minus_a_at_ML'] = float(C.ll.max() - R[R.variant == 'a'].ll.max())
    H['ll_d_minus_c'] = float(Dd.ll.max() - C.ll.max())
    pd.concat(rows).to_csv(f'{OUT}/grid_loglik.csv', index=False)
    json.dump(H, open(f'{OUT}/hyper.json', 'w'), indent=1)
    print('ML hyperparameters (variant c)', H, flush=True)


# ---- synthetic data sets ----------------------------------------------------------------------------------------
def fern_box_field(D, box):
    return D['sign'] * tri_disp(D['E'], D['N'], fern_rect(*box), [1, 0, 0])


RBOX, FBOX = (0, 30, 10, 25), (25, 31, 15, 21)


def synth_sets(D):
    """List of (name, U (nb, ns, 2) mm, info) synthetic signals."""
    tm = D['tm']; T1 = T1str(D); L = mjd(T1) - mjd('2023-01-19'); sets = []
    gR = fern_box_field(D, RBOX); aR = (RBOX[1] - RBOX[0]) * (RBOX[3] - RBOX[2]) * 1e6
    rng = np.random.default_rng(7); starts = ['2022-12-20']
    while len(starts) < 4:
        t = pd.Timestamp(rng.uniform(pd.Timestamp('2009-06-01').value, (pd.Timestamp('2021-11-30') - pd.Timedelta(days=L + 30)).value)).floor('D')
        t1 = t + pd.Timedelta(days=L + 30)
        if not ((QD > t - pd.Timedelta(days=70)) & (QD < t1)).any() and not (t < pd.Timestamp('2016-12-31') and t1 > pd.Timestamp('2014-01-01')) \
                and all(abs((t - pd.Timestamp(x)).days) > 200 for x in starts):
            starts.append(str(t.date()))
    for ts in starts:
        t0 = mjd(ts); te = t0 + 30 + L
        f = np.where(tm > t0, np.log1p(np.clip(tm - t0, 0, None) / 30) / np.log1p((te - t0) / 30), 0)
        for M in (5.4, 5.6, 5.8, 6.0):
            m0 = 10 ** (1.5 * M + 9.1); sl = m0 / (MU * aR) * 1e3
            sets.append((f'afterslip Mw{M} {ts}', sl * f[:, None, None] * gR[None], dict(kind='afterslip', Mw=M, start=ts, M0=m0,
                         win=(str((pd.Timestamp(ts) + pd.Timedelta(days=30)).date()), str((pd.Timestamp(ts) + pd.Timedelta(days=30 + L)).date())), f=f * m0)))
    gF = fern_box_field(D, FBOX); f = np.clip((tm - mjd('2014-03-02')) / 60, 0, 1)
    for M in (5.6, 5.8, 6.0, 6.2):                                   # 60-d dose sweep on the Fortuna patch (code review 1)
        m0 = 10 ** (1.5 * M + 9.1); sl = m0 / (MU * 36e6) * 1e3
        sets.append((f'sse2014 Mw{M} Fortuna', sl * f[:, None, None] * gF[None], dict(kind='sse', Mw=M, M0=m0, start='2014-03-02',
                     win=('2014-03-02', '2014-05-01'), f=f * m0)))
    t0 = mjd('2017-06-01'); f = np.clip((tm - t0) / 90, 0, 1) - np.clip((tm - t0 - 270) / 90, 0, 1)
    U = np.zeros_like(D['Y']); U[:, :, 0] = 6 * f[:, None]; U[:, :, 1] = -4 * f[:, None]
    sets.append(('common mode 6E -4N 2017', U, dict(kind='cm', f=f, win=('2017-06-01', '2018-06-01'))))
    Ush, info = shelly_field(D['E'], D['N']); t0 = mjd('2022-12-21')
    f = np.where(tm > t0, np.log1p(np.clip(tm - t0, 0, None) / 10) / np.log1p(70 / 10), 0)
    sets.append(('Shelly interface postseismic', f[:, None, None] * Ush[None], dict(kind='leak', fit=info, win=('2022-12-20', '2023-03-01'))))
    d = np.hypot(D['E'], D['N']); ve = -2.5 * np.clip((80 - d) / (80 - 12), 0, 1)
    f = np.clip((tm - mjd('2023-01-19')) / 365.25, 0, None)
    U = np.zeros_like(D['Y']); U[:, :, 0] = f[:, None] * ve[None]
    sets.append(('westward drift decaying 12-80 km', U, dict(kind='leak', win=('2023-01-19', T1))))
    return sets


# ---- run --------------------------------------------------------------------------------------------------------
def null_calib(R, D, run, seed=11):
    """Random-date null (review 12e): smoothed moment increments over 60 d, 1 yr and the 2022-span length at quiet dates in
    2009-2021 (avoiding 2014-2016 and +-70 d of the quakes); z = increment / formal sigma; sd(z) = inflation factor."""
    rng = np.random.default_rng(seed); rows = []; L22 = mjd(spans(T1str(D))['2022'][1]) - mjd('2023-01-19')
    for L in (60, 365, L22):
        got = 0
        for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-03-01').value, (pd.Timestamp('2021-11-30') - pd.Timedelta(days=L)).value, 5000)).floor('D'):
            t1 = t0 + pd.Timedelta(days=L)
            if ((QD > t0 - pd.Timedelta(days=70)) & (QD < t1 + pd.Timedelta(days=30))).any() or (t0 < pd.Timestamp('2016-12-31') and t1 > pd.Timestamp('2014-01-01')):
                continue
            k0, k1 = kidx(D['edges'], t0), kidx(D['edges'], t1)
            d = R['XS'][k1, :NP, 0] - R['XS'][k0, :NP, 0]; C01 = slip_cov(R, k0, k1)
            Vd = R['PSs'][k0][:NP] + R['PSs'][k1][:NP] - C01 - C01.T
            for g in ('total', 'rupture (x 0..25)', 'W (x -15..0)', 'E/Fortuna (x 25..45)'):
                w = wvec(GROUPS[g]); m0 = float(w @ d); sd = float(np.sqrt(max(w @ Vd @ w, 0)))
                rows.append(dict(run=run, L=L, t0=t0, what=g, M0=m0, M0_sd=sd, z=m0 / sd))
            got += 1
            if got >= 120:
                break
    return pd.DataFrame(rows)


def innov_stats(R, D, run):
    nu = R['nu']; rows = []
    for j, s in enumerate(D['sta']):
        for c in range(2):
            v = nu[:, 2 * j + c]; ok = np.isfinite(v)
            x = v[ok]; ac = [np.corrcoef(x[:-h], x[h:])[0, 1] if len(x) > h + 10 else np.nan for h in range(1, 11)]
            rows.append(dict(run=run, sta=s, comp='EN'[c], n=int(ok.sum()), chi2_per_obs=float(np.mean(x ** 2)), **{f'acf{h}': a for h, a in zip(range(1, 11), ac)}))
    return pd.DataFrame(rows)


def run_one(args):
    run, variant, H, opts = args
    D = load_prep(opts.get('tag', 'main'))
    sets = synth_sets(D) if opts.get('synth') else []
    if opts.get('coseis'):                       # USGS FFM nc73821036 injected as a step at 2022-12-20 (code review 5)
        f = (D['tm'] >= mjd('2022-12-20')).astype(float)
        sets = [('FFM nc73821036 step', f[:, None, None] * D['UFFM'][None], dict(kind='ffm', win=('2022-12-20', '2022-12-20'), f=f))]
    Ys = np.concatenate([D['Y'][None]] + [(D['Y'] + U)[None] for _, U, _ in sets]) if sets else None
    if Ys is not None and opts.get('drop'):
        for s in opts['drop']:
            Ys[:, :, D['sta'].index(s)] = np.nan
    R = nif(D, variant, H, Ys=Ys, store=True, coseis=opts.get('coseis', False), drop=opts.get('drop', ()))
    out = dict(run=run, variant=variant, H=H, ll=R['ll'])
    out['spans'] = span_table(R, D, run)
    out['null'] = null_calib(R, D, run)
    out['innov'] = innov_stats(R, D, run)
    if opts.get('coseis'):
        k22 = int(np.searchsorted(D['edges'], mjd('2022-12-20'), 'right') - 1)
        rows = []
        for g, ps in list(GROUPS.items()) + [(P[0], [i]) for i, P in enumerate(PATCHES)]:
            m0, sd = delta(R, k22 - 1, k22, wvec(ps))
            rec = float((R['XS'][k22, :NP, 1] - R['XS'][k22 - 1, :NP, 1] - R['XS'][k22, :NP, 0] + R['XS'][k22 - 1, :NP, 0]) @ wvec(ps))
            rows.append(dict(what=g, M0=m0, M0_sd=sd, Mw=mw(m0) if m0 > 0 else np.nan, ffm_projected_M0=float(D['FFM_PATCH'][ps].sum()),
                             ffm_recovered_M0=rec))
        rows.append(dict(what='FFM outside the 6 patches', ffm_projected_M0=float(D['FFM_PATCH'][NP])))
        out['coseis'] = pd.DataFrame(rows)
        sets = []
    if opts.get('save'):
        tm = D['tm']; t = pd.to_datetime(tm, unit='D', origin=pd.Timestamp('1858-11-17')); sd = np.sqrt(R['PSd'])
        cols = {'t': t}
        for p, P in enumerate(PATCHES):
            cols[f'slip_{P[0]}'] = R['XS'][:, p, 0]; cols[f'slip_sd_{P[0]}'] = sd[:, p]
        for g, ps in GROUPS.items():
            w = wvec(ps); cols[f'M0_{g}'] = R['XS'][:, :NP, 0] @ w
            cols[f'M0_sd_{g}'] = np.sqrt(np.einsum('i,kij,j->k', w, R['PSs'][:, :NP, :], w))
        for i, nm in enumerate(R['names'][NP:]):
            cols[f'slip_{nm}'] = R['XS'][:, NP + i, 0]; cols[f'slip_sd_{nm}'] = sd[:, NP + i]
        cols['cm_e'] = R['XS'][:, R['iC'], 0]; cols['cm_n'] = R['XS'][:, R['iC'] + 1, 0]
        cols['cm_e_sd'] = sd[:, R['iC']]; cols['cm_n_sd'] = sd[:, R['iC'] + 1]
        if variant in ('c', 'd'):
            for i, nm in enumerate(('dE/dx', 'dE/dy', 'dN/dx', 'dN/dy')):
                cols[f'grad_{nm}'] = R['XS'][:, R['iGr'] + i, 0]
        pd.DataFrame(cols).to_csv(f'{OUT}/{run}_timeseries.csv', index=False)
        ns = len(D['sta'])
        np.savez_compressed(f'{OUT}/{run}_stations.npz', t=tm, sta=np.array(D['sta']), resid=R['resid'].reshape(len(tm), ns, 2),
                            bench=R['XS'][:, R['iB']:R['iM'], 0].reshape(len(tm), ns, 2), gm=R['XS'][:, R['iM']:, 0].reshape(len(tm), -1, 2),
                            innov_norm=R['nu'].reshape(len(tm), ns, 2))
        if variant in ('c', 'd'):
            areal_check(R, D, run)
            cm_compare(R, D, run)
    if sets:
        rows, curves = [], {}
        for i, (nm, U, info) in enumerate(sets, start=1):
            rec = {}
            a, b = info['win']; k0, k1 = kidx(D['edges'], a), kidx(D['edges'], b)
            for g, ps in GROUPS.items():
                w = wvec(ps)
                rec[g] = float((R['XS'][k1, :NP, i] - R['XS'][k0, :NP, i]) @ w - (R['XS'][k1, :NP, 0] - R['XS'][k0, :NP, 0]) @ w)
                curves[f'{i}|{g}'] = (R['XS'][:, :NP, i] - R['XS'][:, :NP, 0]) @ w
            curves[f'{i}|cm'] = R['XS'][:, R['iC']:R['iC'] + 2, i] - R['XS'][:, R['iC']:R['iC'] + 2, 0]
            true = (info['f'][k1] - info['f'][k0]) if info['kind'] in ('afterslip', 'sse') else np.nan
            rows.append(dict(run=run, set=nm, kind=info['kind'], Mw=info.get('Mw', np.nan), start=info.get('start', ''), win0=a, win1=b,
                             true_M0=true, **{f'rec_{g}': v for g, v in rec.items()},
                             cm_rms_err=float(np.sqrt(np.mean((curves[f'{i}|cm'] - np.c_[6 * info['f'], -4 * info['f']]) ** 2))) if info['kind'] == 'cm' else np.nan,
                             extra=json.dumps(info.get('fit', {}))))
            if info['kind'] in ('afterslip', 'sse'):
                curves[f'{i}|true'] = info['f']
        out['synth'] = pd.DataFrame(rows)
        if opts.get('save'):
            np.savez_compressed(f'{OUT}/{run}_synth_curves.npz', tm=D['tm'], names=np.array([s[0] for s in sets]),
                                **{k.replace('|', '__').replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '').replace('.', 'p'): v
                                   for k, v in curves.items()})
    return out


def cm_compare(R, D, run):
    """NIF common mode vs the far-station weighted mean of the same pre-fit residuals (review 2/12c) and the old CME."""
    nn = D['nnear']; Y = D['Y'][:, nn:]; w = 1 / D['SW'][None, nn:] ** 2 * D['NN'][:, nn:, None]
    w = np.where(np.isfinite(Y), w, 0); ws = w.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        fm = np.where(ws > 0, np.nansum(np.nan_to_num(Y) * w, 1) / ws, np.nan); fsd = 1 / np.sqrt(ws)
    cm = R['XS'][:, R['iC']:R['iC'] + 2, 0]; csd = np.sqrt(R['PSd'][:, R['iC']:R['iC'] + 2])
    C = pd.read_csv(f'{R0}/data/sci/gnss/cme.csv.gz'); b = np.searchsorted(D['edges'], C.mjd.values, 'right') - 1
    ok = (b >= 0) & (b < len(D['tm'])); old = np.zeros((len(D['tm']), 2))
    for k, c in enumerate('en'):
        v = C[f'cme_{c}'].values; g = ok & np.isfinite(v)
        old[:, k] = np.bincount(b[g], v[g], minlength=len(D['tm'])) / np.maximum(np.bincount(b[g], minlength=len(D['tm'])), 1)
    res = {}
    for k, c in enumerate('en'):                 # only r and rms difference (code review 7); nan-aware (code review 8)
        ok = np.isfinite(fm[:, k]) & np.isfinite(cm[:, k]); oo = ok & (old[:, k] != 0)
        d = cm[ok, k] - fm[ok, k]; d = d - d.mean()
        res[c] = dict(corr_farmean=float(np.corrcoef(cm[ok, k], fm[ok, k])[0, 1]), rms_cm=float(np.std(cm[ok, k])),
                      rms_diff_farmean=float(np.std(d)), n_epochs=int(ok.sum()),
                      corr_old_cme=float(np.corrcoef(cm[oo, k], old[oo, k])[0, 1]))
    json.dump(res, open(f'{OUT}/{run}_cm_vs_farmean.json', 'w'), indent=1)
    np.savez(f'{OUT}/{run}_cm_compare.npz', tm=D['tm'], cm=cm, cm_sd=csd, farmean=fm, farmean_sd=fsd, old_cme=old)
    print('common mode:', res, flush=True)


def areal_check(R, D, run):
    """Predicted (Ferndale slip only) vs observed (data - common mode) at STA13 and the 14 panel triangles, for each span:
    mean over the span's last 60 d (2014/2016: first 60 d after the start) minus the 60 d before the start (mm, nanostrain)."""
    tri = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, nrows=1).columns
    ix = {s: D['sta'].index(s) for s in STA13}; tm = D['tm']
    obs = D['Y'] - R['XS'][:, None, R['iC']:R['iC'] + 2, 0]
    pred = np.einsum('jcp,kp->kjc', D['G'][:, :, :NP], R['XS'][:, :NP, 0])
    rows = []
    for sp, (a, b) in spans(T1str(D)).items():
        pre = (tm >= mjd(a) - 60) & (tm < mjd(a))
        post = (tm >= mjd(a)) & (tm < mjd(a) + 60) if sp != '2022' else (tm >= mjd(b) - 60) & (tm < mjd(b))
        do = np.nanmean(obs[post], 0) - np.nanmean(obs[pre], 0); dp = pred[post].mean(0) - pred[pre].mean(0)
        for t in tri:
            k = [ix[s] for s in t.split('-')]
            X = np.c_[np.ones(3), D['E'][k] * 1e3, D['N'][k] * 1e3]
            f = lambda d: (np.linalg.solve(X, d[k, 0])[1] + np.linalg.solve(X, d[k, 1])[2]) * 1e6       # noqa: E731
            rows.append(dict(span=sp, tri=t, obs_nanostrain=f(do), pred_nanostrain=f(dp)))
        for s in STA13:
            j = ix[s]; rows.append(dict(span=sp, sta=s, obs_dE=do[j, 0], obs_dN=do[j, 1], pred_dE=dp[j, 0], pred_dN=dp[j, 1]))
    pd.DataFrame(rows).to_csv(f'{OUT}/{run}_areal_check.csv', index=False)


def stage_run():
    H = json.load(open(f'{OUT}/hyper.json'))
    AL = {'ML': H['alpha'], 'LR': H['alpha_LR'], 'LRx3': 3 * H['alpha_LR'], 'LRx10': 10 * H['alpha_LR'],
          'LRx30': 30 * H['alpha_LR'], 'LRx100': 100 * H['alpha_LR']}
    jobs = [(f'c_{k}', 'c', dict(H, alpha=v), dict(synth=True, save=True)) for k, v in AL.items()]
    for v in 'dab':
        jobs += [(f'{v}_{k}', v, dict(H, alpha=AL[k]), dict(synth=True, save=(v == 'd' and k in ('LR', 'LRx30', 'LRx100'))))
                 for k in ('LR', 'LRx10', 'LRx30', 'LRx100')]
    jobs += [('c_coseis', 'c', dict(H, alpha=AL['LR']), dict(coseis=True))]
    for k in ('LR', 'LRx30'):
        jobs += [(f'c_{k}_drop_{s}', 'c', dict(H, alpha=AL[k]), dict(drop=(s,))) for s in ('P159', 'P160', 'P161', 'CME5', 'P170')]
    res = pool_map(run_one, jobs, nproc=20)
    SPN = pd.concat([r['spans'] for r in res]); NUL = pd.concat([r['null'] for r in res]); INN = pd.concat([r['innov'] for r in res])
    NUL.to_csv(f'{OUT}/null_random_dates_diagnostic.csv', index=False); INN.to_csv(f'{OUT}/innovation_stats.csv', index=False)
    NUL.groupby(['run', 'L', 'what']).z.agg(lambda z: float(np.sqrt(np.mean(z ** 2)))).rename('rms_z').reset_index().to_csv(
        f'{OUT}/null_rms_z_diagnostic.csv', index=False)
    SPN['z'] = SPN.M0 / SPN.M0_sd
    # data-driven bounds only from the near-unbiased runs (x30, x100) and only for the 2-yr span (code review 1)
    nb = SPN.run.str.match(r'^[a-d]_LRx(30|100)$') & SPN.span.isin(['2022', 'postM7'])
    SPN['ub95_one_sided'] = np.where(nb, SPN.M0 + 1.645 * SPN.M0_sd, np.nan)
    SPN['lo95_two_sided'] = np.where(nb, SPN.M0 - 1.96 * SPN.M0_sd, np.nan)
    SPN['hi95_two_sided'] = np.where(nb, SPN.M0 + 1.96 * SPN.M0_sd, np.nan)
    SPN['Mw_ub95_one_sided'] = [mw(m) if m > 0 else np.nan for m in SPN.ub95_one_sided]
    SPN['bound_note'] = np.where(nb, 'near-unbiased prior', np.where(SPN.span.isin(['2014', '2016']), 'not constrained by this filter',
                                                                     'prior-dominated: no bound'))
    SPN.to_csv(f'{OUT}/spans_all_runs.csv', index=False)
    SY = pd.concat([r['synth'] for r in res if 'synth' in r]); SY.to_csv(f'{OUT}/synthetic_tests.csv', index=False)
    CO = [r['coseis'] for r in res if 'coseis' in r][0]; CO.to_csv(f'{OUT}/coseismic_check.csv', index=False)
    json.dump({r['run']: dict(variant=r['variant'], ll=r['ll'], **r['H']) for r in res}, open(f'{OUT}/runs.json', 'w'), indent=1)
    st = []
    for f in ('LR', 'LRx10', 'LRx30', 'LRx100'):
        S = SPN[SPN.run.isin([f'{v}_{f}' for v in 'abcd'])]
        for (sp, wh), g in S.groupby(['span', 'what']):
            st.append(dict(alpha=f, span=sp, what=wh, **{f'{r.run[0]}_M0': r.M0 for r in g.itertuples()},
                           **{f'{r.run[0]}_z': r.z for r in g.itertuples()}, max_dz=float(g.z.max() - g.z.min()),
                           stable_formal=bool((np.sign(g.M0).nunique() == 1) and (g.z.abs() >= 2.5).all())))
    pd.DataFrame(st).to_csv(f'{OUT}/variant_agreement.csv', index=False)
    main = SPN[~SPN.run.str.contains('drop') & (SPN.run != 'c_coseis')].reset_index(drop=True)
    grp = main[main.what.isin(GROUPS)]; pat = main[main.what.isin([p[0] for p in PATCHES])]
    mx = dict(groups=grp.loc[grp.z.abs().idxmax(), ['run', 'span', 'what', 'z']].to_dict(),
              patches=pat.loc[pat.z.abs().idxmax(), ['run', 'span', 'what', 'z']].to_dict(),
              variant_max_dz=float(pd.DataFrame(st).max_dz.max()))
    json.dump(mx, open(f'{OUT}/formal_z_maxima.json', 'w'), indent=1, default=str)
    Dd = dose_summary()
    pd.set_option('display.width', 260); pd.set_option('display.max_rows', 500)
    print(json.dumps(mx, indent=1, default=str))
    print(SPN[SPN.what.isin(['total', 'rupture (x 0..25)', 'W (x -15..0)', 'E/Fortuna (x 25..45)']) & ~SPN.run.str.contains('drop')][
        ['run', 'span', 'what', 'M0', 'M0_sd', 'z', 'Mw_ub95_one_sided']].round(3).to_string())
    print(CO.round(3).to_string()); print(Dd.groupby(['run', 'kind']).Mw_det.median())


def stage_run2026():
    """Variant to 2026-11 (review 11): same hyperparameters, Mendocino source takes the M7 postseismic; variants a and c."""
    if not os.path.exists(f'{OUT}/prep_2026.npz'):
        stage_prep('2026-11-15', '2026')
    H = json.load(open(f'{OUT}/hyper.json'))
    jobs = [(f'{v}_{k}_to2026', v, dict(H, alpha=f * H['alpha_LR']), dict(tag='2026', save=True)) for v in 'cd' for k, f in (('LR', 1), ('LRx30', 30), ('LRx100', 100))]
    res = pool_map(run_one, jobs, nproc=6)
    T = pd.concat([r['spans'] for r in res]); T['z'] = T.M0 / T.M0_sd; T.to_csv(f'{OUT}/spans_to2026.csv', index=False)
    t = T[T.what.isin(list(GROUPS) + [p[0] for p in PATCHES])].reset_index(drop=True)
    json.dump(t.loc[t.z.abs().idxmax(), ['run', 'span', 'what', 'z']].to_dict(), open(f'{OUT}/formal_z_maxima_to2026.json', 'w'), indent=1, default=str)
    print(pd.concat([r['spans'] for r in res]).query("what in ['total', 'W (x -15..0)', 'rupture (x 0..25)', 'E/Fortuna (x 25..45)']").round(3).to_string())


# ---- detection threshold from the dose sweep --------------------------------------------------------------------
def dose_summary():
    """Formal z of the recovered moment in the injection window; Mw at which the expected z = 2.5 (50 % detection level,
    z scales with moment); afterslip = 2023-01..2024-11-type window, SSE = the 2014 60-d span."""
    SY = pd.read_csv(f'{OUT}/synthetic_tests.csv'); SPN = pd.read_csv(f'{OUT}/spans_all_runs.csv', dtype={'span': str})
    rows = []
    for _, r in SY[SY.kind.isin(['afterslip', 'sse'])].iterrows():
        sp = '2022' if r.kind == 'afterslip' else '2014'
        sd = SPN[(SPN.run == r.run) & (SPN.span == sp) & (SPN.what == 'total')].M0_sd.iloc[0]
        z = r.rec_total / sd
        rows.append(dict(run=r.run, kind=r.kind, start=r.start, Mw=r.Mw, true=r.true_M0, rec_total=r.rec_total, frac=r.rec_total / r.true_M0,
                         frac_rupture=r['rec_rupture (x 0..25)'] / r.true_M0, frac_W=r['rec_W (x -15..0)'] / r.true_M0,
                         frac_E=r['rec_E/Fortuna (x 25..45)'] / r.true_M0, z=z,
                         Mw_det=r.Mw + (2 / 3) * np.log10(2.5 / z) if z > 0 else np.nan))
    Dd = pd.DataFrame(rows); Dd.to_csv(f'{OUT}/dose_sweep.csv', index=False)
    return Dd


# ---- figure -----------------------------------------------------------------------------------------------------
def cm_compare_ts(run, tag='main'):
    """Common mode vs the far-station weighted mean of the same residuals, from the saved time series. With the network
    gradient (variants c, d) the common mode is the translation AT THE EPICENTRE, so it is also evaluated at the far-station
    centroid (common mode + gradient x centroid) for a like-for-like comparison. r and rms difference only (code review 7, 8)."""
    D = load_prep(tag); T = pd.read_csv(f'{OUT}/{run}_timeseries.csv'); nn = D['nnear']
    Y = D['Y'][:, nn:]; w = np.where(np.isfinite(Y), 1 / D['SW'][None, nn:] ** 2 * D['NN'][:, nn:, None], 0); ws = w.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        fm = np.where(ws > 0, np.nansum(np.nan_to_num(Y) * w, 1) / ws, np.nan)
    xc, yc = D['E'][nn:].mean() / 100, D['N'][nn:].mean() / 100
    out = {}
    for k, c in enumerate('en'):
        cm = T[f'cm_{c}'].values
        if f'grad_d{c.upper()}/dx' in T:
            cmf = cm + T[f'grad_d{c.upper()}/dx'].values * xc + T[f'grad_d{c.upper()}/dy'].values * yc
        else:
            cmf = cm
        o = {}
        for lab, v in (('cm_at_epicentre', cm), ('cm_at_far_centroid', cmf)):
            ok = np.isfinite(v) & np.isfinite(fm[:, k]); d = v[ok] - fm[ok, k]
            o[lab] = dict(r=float(np.corrcoef(v[ok], fm[ok, k])[0, 1]), rms_diff_mm=float(np.std(d - d.mean())), n=int(ok.sum()))
        out[c] = o
    json.dump(out, open(f'{OUT}/{run}_cm_vs_farmean_ts.json', 'w'), indent=1)
    return out, fm


def design_notes():
    D = load_prep(); FR = pd.read_csv(f'{OUT}/free_offsets_main.csv'); nn = D['nnear']
    q = FR[(FR.typ == 2) & (FR.j < nn)].groupby('mjd').size()
    q = {str((pd.Timestamp('1858-11-17') + pd.Timedelta(days=int(k))).date()): int(v) for k, v in q.items() if v >= 10}
    N = dict(sign='+ = 2022 coseismic sense = left-lateral on the ENE plane (north side moves WSW)',
             free_steps=('Every freed step is a free offset on that station\'s benchmark state, so sudden (step-like) Ferndale slip at '
                         'those dates is invisible by design, including any slip at the 2014-03-10 M6.8 inside the 2014 Fortuna span. '
                         f'Near stations (of {nn}) freed at each quake date with >= 10: {q}'),
             free_criterion='quake steps freed where M0/(4 pi mu r^2), r = sqrt(d^2 + 10^2), > 0.5 bin sigma (point-source stand-in for '
                            'Okada with USGS sources; it over-frees)',
             prefit='pre-fit 2009-01..2021-11 uses only the steps the filter frees (equipment + freed quake steps)',
             downweighted={f'{a} {b}': v for (a, b), v in SW_INFL.items()},
             main_model='variant c (Ferndale + Mendocino + network-wide planar gradient), preferred by the likelihood',
             bounds='data-driven bounds only from 30x and 100x alpha_LR (near-unbiased recovery of 2-yr afterslip); '
                    'no bound for the 60-d spans (not constrained by this filter)',
             random_date_null='diagnostic only: the rate prior is not stationary and long windows give ~3-4 independent samples; '
                              'the scatter of a shrunk estimate is expected to be smaller than its posterior sigma',
             status='first look, code-review fixes applied, not re-reviewed')
    json.dump(N, open(f'{OUT}/design_notes.json', 'w'), indent=1)


def stage_fig():
    import posterfig as PF
    import matplotlib.pyplot as plt
    PF.style(); design_notes()
    D = load_prep(); H = json.load(open(f'{OUT}/hyper.json')); T1 = T1str(D); SP = spans(T1)
    TS = {r: pd.read_csv(f'{OUT}/{r}_timeseries.csv', parse_dates=['t']) for r in ('c_LR', 'c_LRx30', 'c_LRx100', 'd_LRx30')}
    SPN = pd.read_csv(f'{OUT}/spans_all_runs.csv', dtype={'span': str}); SY = pd.read_csv(f'{OUT}/synthetic_tests.csv'); Dd = dose_summary()
    CO = pd.read_csv(f'{OUT}/coseismic_check.csv')
    fig = plt.figure(figsize=(24, 23)); gs = fig.add_gridspec(4, 3, hspace=0.45, wspace=0.24, top=0.95, bottom=0.04, left=0.05, right=0.97)
    span_d = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in SP.values()]

    def marks(ax):
        for a, b in span_d:
            ax.axvspan(a, b, color='#56B4E9', alpha=0.25, lw=0)
        for q in QD:
            ax.axvline(q, color='k', lw=0.6, ls=':')
        ax.axhline(0, color='0.5', lw=0.6)
    col = {'W (x -15..0)': '#1b9e77', 'rupture (x 0..25)': '#d95f02', 'E/Fortuna (x 25..45)': '#7570b3', 'total': 'k'}
    ax = fig.add_subplot(gs[0, :2]); t = TS['c_LRx30'].t
    for g in col:
        m = TS['c_LRx30'][f'M0_{g}'] / 1e17; s = TS['c_LRx30'][f'M0_sd_{g}'] / 1e17
        ax.plot(t, m, color=col[g], lw=2 if g == 'total' else 1.2, label=f'{g}')
        if g == 'total':
            ax.fill_between(t, m - s, m + s, color='k', alpha=0.12, lw=0, label='1-sigma (total)')
    ax.plot(TS['d_LRx30'].t, TS['d_LRx30']['M0_total'] / 1e17, 'k--', lw=1.2, label='total, with near-only drift nuisance (d)')
    ax.plot(TS['c_LR'].t, TS['c_LR']['M0_total'] / 1e17, color='c', lw=1.2, label='total, alpha_LR (shrunk)')
    marks(ax); ax.legend(ncol=3, fontsize=10, loc='upper left')
    ax.set_ylabel('moment since 2009 (1e17 N m)\n+ = 2022 coseismic sense (left-lateral)')
    ax.set_title(f'(a) Ferndale-plane moment per patch group, main model c at 30x alpha_LR (near-unbiased for 2-yr signals; '
                 f'alpha_LR {H["alpha_LR"]:.2f}e16 N m/yr/sqrt(yr), likelihood-ratio edge, dll 1.92)\nblue = the three spans, dotted = quakes '
                 '(free station offsets: sudden slip at those dates is invisible by design); patch splits are not resolved, only the total is',
                 loc='left', fontsize=12)
    txt = ['2023-01-19..2024-11-30, total moment (1e17 N m), formal 1-sigma; one-sided 95 % bound:']
    for r in ('c_LRx30', 'c_LRx100', 'd_LRx30', 'd_LRx100'):
        q = SPN[(SPN.run == r) & (SPN.span == '2022') & (SPN.what == 'total')].iloc[0]
        txt.append(f'{r}: {q.M0 / 1e17:+.1f} +- {q.M0_sd / 1e17:.1f}  -> <= Mw {q.Mw_ub95_one_sided:.2f}')
    txt.append('2014 / 2016 60-d spans: not constrained by this filter')
    ax.text(0.99, 0.03, '\n'.join(txt), transform=ax.transAxes, ha='right', va='bottom', fontsize=10, bbox=dict(fc='w', ec='0.7'))
    ax = fig.add_subplot(gs[0, 2])
    for i, (lab, x0, x1, z0, z1) in enumerate(PATCHES):
        ax.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fc=list(col.values())[i // 2], alpha=0.25, ec='k'))
        r = CO[CO.what == lab].iloc[0]
        ax.text((x0 + x1) / 2, (z0 + z1) / 2, f'{lab}\nFFM {r.ffm_projected_M0 / 1e17:.1f}\nrec. {r.ffm_recovered_M0 / 1e17:.1f}',
                ha='center', va='center', fontsize=9)
    for (x0, x1, z0, z1), lab, c in ((RBOX, '2022 rupture', 'r'), (FBOX, 'Fortuna patch', 'b')):
        ax.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec=c, lw=2, ls='--')); ax.text(x0, z0 - 0.5, lab, color=c, fontsize=10)
    ax.plot(0, 17.6, '*', ms=18, mfc=PF.STAR, mec='k'); ax.set_xlim(-17, 47); ax.set_ylim(32, 0)
    tot = CO[CO.what == 'total'].iloc[0]
    ax.set_xlabel('along strike from epicentre (km, + ENE)'); ax.set_ylabel('depth (km)')
    ax.set_title(f'(b) patches; USGS FFM step injected at 2022-12-20 vs recovered (1e17 N m);\ntotal FFM {tot.ffm_projected_M0 / 1e17:.1f} '
                 f'(+{CO[CO.what == "FFM outside the 6 patches"].ffm_projected_M0.iloc[0] / 1e17:.1f} outside), recovered {tot.ffm_recovered_M0 / 1e17:.1f}; '
                 f'real data Mw {tot.Mw:.2f}', loc='left', fontsize=11)
    C = np.load(f'{OUT}/c_LR_cm_compare.npz'); tc = pd.to_datetime(C['tm'], unit='D', origin=pd.Timestamp('1858-11-17'))
    J, _ = cm_compare_ts('c_LR'); TC = pd.read_csv(f'{OUT}/c_LR_timeseries.csv'); nn = D['nnear']
    xc, yc = D['E'][nn:].mean() / 100, D['N'][nn:].mean() / 100
    for r_ in ('c_LR_to2026', 'd_LR_to2026'):
        if os.path.exists(f'{OUT}/{r_}_timeseries.csv'):
            cm_compare_ts(r_, '2026')
    for k, c in enumerate('EN'):
        ax = fig.add_subplot(gs[1, k])
        ax.plot(tc, C['farmean'][:, k] - np.nanmean(C['farmean'][:, k]), color='#E69F00', lw=0.9, label='far-station weighted mean of the same residuals')
        cf = TC[f'cm_{c.lower()}'] + TC[f'grad_d{c}/dx'] * xc + TC[f'grad_d{c}/dy'] * yc
        ax.plot(tc, cf - cf.mean(), color='k', lw=0.8, label='NIF common mode + gradient at the far-station centroid')
        ax.plot(tc, C['old_cme'][:, k] - 6, color='0.6', lw=0.6, label='old CME (sci_gnss), offset -6 mm')
        marks(ax); ax.legend(fontsize=9, loc='upper left'); ax.set_ylabel('mm')
        j = J[c.lower()]['cm_at_far_centroid']; j0 = J[c.lower()]['cm_at_epicentre']
        ax.set_title(f'(c{k + 1}) common mode {c} vs far mean: r = {j["r"]:.2f}, rms diff {j["rms_diff_mm"]:.2f} mm '
                     f'(translation at the epicentre alone: r {j0["r"]:.2f}, {j0["rms_diff_mm"]:.2f} mm)',
                     loc='left', fontsize=11)
    ax = fig.add_subplot(gs[1, 2])
    for run, mk in (('c_LR', 's'), ('c_LRx10', 'D'), ('c_LRx30', 'o'), ('c_LRx100', '^')):
        g = Dd[(Dd.run == run) & (Dd.kind == 'afterslip')].groupby('Mw').z.mean()
        ax.plot(g.index, g.values, mk + '-', color='k', ms=6, lw=1, label=f'2-yr afterslip, {run}')
        g = Dd[(Dd.run == run) & (Dd.kind == 'sse')].groupby('Mw').z.mean()
        ax.plot(g.index, g.values, mk + '--', color='#0072B2', ms=6, lw=1, mfc='none', label=f'60-d SSE 2014, {run}')
    ax.axhline(2.5, color='r', ls=':', lw=1)
    ax.set_xlabel('injected Mw (afterslip: rupture box, 4 start dates averaged; SSE: Fortuna patch)')
    ax.set_ylabel('expected z = recovered moment / formal sigma'); ax.legend(fontsize=8, ncol=2)
    ax.set_title('(d) dose sweep: 50 % detection level where z = 2.5 (total injected moment)', loc='left', fontsize=11)
    def key(i, g):
        return f'{i}__{g}'.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '').replace('.', 'p')
    for pi, (nm, sp) in enumerate((('sse2014 Mw5.6 Fortuna', '2014'), ('afterslip Mw5.8 2022-12-20', '2022'))):
        ax = fig.add_subplot(gs[2, pi]); a, b = SP[sp]
        for run, c in (('c_LR', 'c'), ('c_LRx30', 'k'), ('c_LRx100', '#d95f02')):
            Z = np.load(f'{OUT}/{run}_synth_curves.npz'); names = list(Z['names']); tz = pd.to_datetime(Z['tm'], unit='D', origin=pd.Timestamp('1858-11-17'))
            i = names.index(nm) + 1
            win = (tz > pd.Timestamp(a) - pd.Timedelta(days=300)) & (tz < pd.Timestamp(b) + pd.Timedelta(days=300))
            if run == 'c_LR':
                tr = Z[key(i, 'true')]; ax.plot(tz[win], (tr[win] - tr[win][0]) / 1e16, 'r--', lw=2, label='injected')
            m = Z[key(i, 'total')][win] / 1e16; ax.plot(tz[win], m - m[0], color=c, lw=1.6, label=f'recovered total, {run}')
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='#56B4E9', alpha=0.25, lw=0); ax.axhline(0, color='0.5', lw=0.6)
        ax.legend(fontsize=9, loc='upper left'); ax.set_ylabel('moment (1e16 N m)'); ax.tick_params(axis='x', labelrotation=30)
        ax.set_title(f'(e{pi + 1}) recovery vs prior strength: {nm}' + (' (not visible at alpha_LR does not mean excluded)' if pi == 0 else ''),
                     loc='left', fontsize=11)
    Z = np.load(f'{OUT}/c_LR_synth_curves.npz'); names = list(Z['names']); tz = pd.to_datetime(Z['tm'], unit='D', origin=pd.Timestamp('1858-11-17'))
    i = names.index('common mode 6E -4N 2017') + 1; ax = fig.add_subplot(gs[2, 2]); win = (tz > '2016-09-01') & (tz < '2018-09-01')
    cmr = Z[key(i, 'cm')]
    tru = np.clip((Z['tm'] - mjd('2017-06-01')) / 90, 0, 1) - np.clip((Z['tm'] - mjd('2017-06-01') - 270) / 90, 0, 1)
    for k, c in enumerate('EN'):
        ax.plot(tz[win], [6, -4][k] * tru[win], '--', color=['#0072B2', '#CC79A7'][k], lw=2, label=f'injected common mode {c}')
        ax.plot(tz[win], cmr[win, k], color=['#0072B2', '#CC79A7'][k], lw=1, label=f'recovered common mode {c}')
    ax2 = ax.twinx(); ax2.plot(tz[win], Z[key(i, 'total')][win] / 1e16, 'k', lw=1.2, label='leaked Ferndale moment (total)')
    ax2.set_ylabel('leaked moment (1e16 N m)'); ax2.set_ylim(-1, 1); ax.tick_params(axis='x', labelrotation=30)
    ax.legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8, loc='lower right'); ax.set_ylabel('mm')
    ax.set_title('(e3) uniform common-mode transient -> common mode, not slip', loc='left', fontsize=11)
    ax = fig.add_subplot(gs[3, 0]); L = SY[SY.kind == 'leak']
    runs = [f'{v}_{k}' for v in 'cd' for k in ('LR', 'LRx30', 'LRx100')]; xs = np.arange(len(runs)); w = 0.38
    for o, (nm, lab) in enumerate((('Shelly interface postseismic', 'Shelly interface postseismic (to 2023-03-01)'),
                                   ('westward drift decaying 12-80 km', 'westward near-only drift (2023-24 span)'))):
        v = []
        for r in runs:
            q = L[(L.run == r) & (L.set == nm)].rec_total.iloc[0]
            sd = SPN[(SPN.run == r) & (SPN.span == '2022') & (SPN.what == 'total')].M0_sd.iloc[0]
            v.append(q / sd)
        ax.bar(xs + (o - 0.5) * w, v, w, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(runs, rotation=30); ax.axhline(0, color='k', lw=0.6); ax.legend(fontsize=9)
    ax.set_ylabel('spurious Ferndale moment / formal sigma (2023-24)')
    ax.set_title('(f) leakage of signals seen only by the near stations\n(d = c + drift nuisance state)', loc='left', fontsize=11)
    ax = fig.add_subplot(gs[3, 1:]); ax.axis('off')
    RUNS = ('c_LR', 'c_LRx30', 'c_LRx100', 'd_LRx30', 'd_LRx100', 'a_LRx30')
    S = SPN[SPN.what.isin(['total', 'rupture (x 0..25)', 'W (x -15..0)', 'E/Fortuna (x 25..45)']) & SPN.run.isin(RUNS)]
    lines = ['span  group                 ' + ''.join(f'{r:>17s}' for r in RUNS)]
    for (sp, wh), g in S.groupby(['span', 'what'], sort=False):
        g = g.set_index('run')
        lines.append(f'{sp}  {wh:22s}' + ''.join(f'{g.M0[r] / 1e16:+8.2f} +-{g.M0_sd[r] / 1e16:6.2f}' for r in RUNS))
    ax.text(0, 1, '(g) moment change over the spans, 1e16 N m (+ = coseismic sense), formal (posterior) 1-sigma. At alpha_LR the estimates are\n'
            'shrunk toward 0 (prior-dominated); x30/x100 recover ~100 % of 2-yr afterslip but only 20-50 % of a 60-d slow slip.\n'
            'Group splits (W / rupture / E) are not resolved by the FFM test; only the total is.\n\n' + '\n'.join(lines),
            family='monospace', fontsize=10, va='top')
    fig.suptitle(f'Network Inversion Filter, 2022 Ferndale fault: {D["nnear"]} near + {len(D["sta"]) - D["nnear"]} far GNSS, common mode joint, '
                 f'2009-01 .. {T1} (first look; code-review fixes applied)', fontsize=17, fontweight='bold', y=0.995)
    PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_nif')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for name in ('prep', 'grid', 'run', 'run2026', 'fig'):
        if st in (name, 'all'):
            globals()[f'stage_{name}']()

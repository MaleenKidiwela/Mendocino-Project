#!/usr/bin/env python3
"""Fortuna 2014: was there a small slow-slip event (SSE) on the plate interface in Dec 2013 - Jan 2014, before the swarm?
Plan plans/fortuna2014_sse_story_plan.md (parts A and B) with the review must-fixes M1-M6 (plans/fortuna2014_sse_story_review.md).
2026-12-03. NOT REVIEWED (code review before the real verdict; the 'real' stage refuses without the calibration outputs).

DATA (the other agent's reviewed onset re-check, re-used read-only: scripts/sci_fortuna2014_gps.py = A (series(), green_load,
  rect_green, wls, QK) and the configuration / null logic of sci_fortuna2014_onset_recheck.py, re-implemented here): per-station
  offsets of the DecJan configuration (mean 2013-12-01..2014-01-26 minus mean 2013-09-01..10-31), variants 'resid' (seasonal
  fit removed; PRIMARY) and 'resid+cme' (common mode restored); per-station sigma = sd over the all-season shifted configurations
  (7-d steps 2008-09..2021-11; quake spans and 2013-09..2014-03-10 excluded), as the re-check.
LOAD MODEL (M1, not tuned to the anomaly): PRIMARY = per-station E/N/U winter TEMPLATE = mean 'noseas' offset of the same calendar
  configuration in the other years (whole-year shifts), one free amplitude (a 2013-14 load deficit = negative amplitude);
  ALTERNATIVE (different spatial model) = the other agent's uniform-land Boussinesq unloading (A.green_load). External ESMGFZ /
  NLDAS loading was NOT downloaded (no quick official per-station product at hand): stated, the template stands in for it.
PRIMARY MODEL (M2): horizontal translation T_E, T_N + load template; NO free U translation (the load's U is nearly uniform and a
  free T_U absorbs ~90 % of it); the predicted network U is reported. Secondary: + T_U.
SSE REGIONS (uniform forward slip per region, amplitude >= 0): nearN / nearS = our S0 interface b / c fine triangles at 10-35 km
  (cutde Green's functions, data/sci/ferndale_slip/s0_greens.npz); downdip = Slab2 35-50 km, 40.25-41.3 N (cutde triangles built
  here); tremor = the other agent's deepT plane (Okada, for comparison; M5: its sign is checked against cutde triangles of the
  same rectangle). SLIP DIRECTION (M3): convergence-parallel (hanging wall towards az 235, S0 'c1') vs dip-direction (up-dip);
  N is fitted, so the direction test uses N.
STATISTIC: delta-chi2 of adding one region (one direction) to the primary model; REGION-MAXIMUM over the 4 regions x 2 directions
  (M4: the trials are counted) against the same statistic in every null configuration -> p, 95 % threshold.
CALIBRATION (stage calib; M4): (i) the region-max null; (ii) DROUGHT INJECTION: a load deficit from the DIFFERENT spatial model
  (uniform-land unloading) added to every null configuration, sized (a) to the observed U anomaly (+0.8 mm network median) and
  (b) to the E anomaly (-0.71 mm; needs ~+4.5 mm U) -> false SSE detections (target <= 10 %); (iii) synthetic recovery: SSEs
  Mw 5.4-6.6 per region (convergence direction) + the realistic drought load in the null configurations -> detection fraction
  (region-max), correct-region fraction, Mw90; (iv) M5 sign check; (v) Coulomb per mm of slip (part B).
PART B (Coulomb on the swarm patch, M6): receivers at the S0 s1 swarm-patch triangle centroids (17-19 km): (a) vertical plane,
  strike az 72 / 72.3 / 74, LEFT-LATERAL (2022 sense; north side moves WSW); (b) slab-top thrust (local S0 interface plane,
  hanging wall towards az 235). Delta-tau and delta-sigma_n (tension +) reported separately; Coulomb = dtau + mu' dsn, mu' 0.1,
  0.2, 0.4; source cells closer than an exclusion distance (scan 5 / 7.5 / 10 / 15 km; never < 5 km) to the receiver are dropped;
  signed range over receivers, strikes and exclusion distances; lam = mu = 30 GPa. Real stage: at the best-fit and the 95 % upper
  slip of each region. Scale: tides ~0.5 kPa, triggering threshold ~0.6 kPa, interseismic loading 5-10 kPa/yr.
Stages: calib, real. --smoke: fewer null configurations / injections. Outputs data/sci/fortuna2014_sse/, figures/fortuna2014_sse.png.
Usage: nice -n 10 python -I scripts/sci_fortuna2014_sse.py --stage calib|real [--smoke] [--procs 4]
"""
import os
import sys
import json
import time
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_gnss as G                                                     # noqa: E402
import sci_fortuna2014_gps as A                                          # noqa: E402  (other agent, read-only)
import sci_dose_response as DR                                           # noqa: E402
import sci_ffslip_s0_geometry as S0                                      # noqa: E402  (cutde, frame, interface comps)
import sci_ffslip_hist as H                                              # noqa: E402

OUT = f'{R0}/data/sci/fortuna2014_sse'
FIG = f'{R0}/figures/fortuna2014_sse.png'
mj = G.dt2mjd
REF, TGT = ('2013-09-01', '2013-10-31'), ('2013-12-01', '2014-01-26')
EXCL = ('2013-09-01', '2014-03-10')
VARIANTS = ('resid', 'resid+cme')
REGIONS = ('nearN', 'nearS', 'downdip', 'tremor')
DIRS = ('conv', 'dip')
CONV_HW_AZ = 235.0
MU = LAM = 30e9
NEAR_KM = 45.0
OBS_U_ANOM, OBS_E_ANOM = 0.80, -0.71                                     # review (2013-14 minus the other-winter mean, no seasonal fit)
MW_GRID = tuple(np.round(np.arange(5.4, 6.61, 0.2), 1))
EXCL_KM = (5.0, 7.5, 10.0, 15.0)
STRIKES = (72.0, 72.3, 74.0)
MUP = (0.1, 0.2, 0.4)
INJ_LOADS = ('coastal', 'inland')                                        # injection load shapes (land <= / > 60 km from the coast)
SCALE_KPA = 'tides ~0.5 kPa; triggering threshold ~0.6 kPa; interseismic loading 5-10 kPa/yr'


# ======================================================================== configurations (re-check logic, re-implemented)
def bad_span(lo, hi):
    return any(lo <= q <= hi for q in A.QK) or (hi >= mj(EXCL[0]) and lo <= mj(EXCL[1]))


def configs():
    r0, r1, t0, t1 = (mj(x) for x in (*REF, *TGT)); alls = []
    for s in range(mj('2008-09-01') - r0, mj('2021-11-25') - t1 + 1, 7):
        if s != 0 and not bad_span(r0 + s - 6, t1 + s + 5):
            alls.append((r0 + s, r1 + s, t0 + s, t1 + s))
    yrs = []
    for n in range(-6, 9):
        if n == 0:
            continue
        c = tuple(mj(pd.Timestamp(x) + pd.DateOffset(years=n)) for x in (*REF, *TGT))
        if c[0] >= mj('2008-01-15') and c[3] <= mj('2021-11-25') and not bad_span(c[0] - 6, c[3] + 5):
            yrs.append(c)
    return (r0, r1, t0, t1), alls, yrs


def offs(days, Y, c):
    r0, r1, t0, t1 = c; a = (days >= r0) & (days <= r1); b = (days >= t0) & (days <= t1)
    na, nb = np.isfinite(Y[a]).sum(0), np.isfinite(Y[b]).sum(0)
    with np.errstate(invalid='ignore'):
        o = np.nanmean(Y[b], 0) - np.nanmean(Y[a], 0)
    o[(na < max(4, 0.36 * (r1 - r0 + 1))) | (nb < max(4, 0.36 * (t1 - t0 + 1)))] = np.nan
    return o


def data_offsets(smoke):
    """offsets (ns, 3) of the event configuration, of all null configurations, and the other-year noseas template; cached (derived
    offsets only, no raw data)"""
    fc = f'{OUT}/offsets_cache.npz'
    if os.path.exists(fc):
        z = np.load(fc); return {k: z[k] for k in z.files}                 # numeric / fixed-width string arrays only (no pickle)
    days, M, V = A.series(); c0, alls, yrs = configs()
    out = dict(sta=np.array(M.sta.tolist(), dtype='U16'), lat=np.asarray(M.lat, float), lon=np.asarray(M.lon, float))      # code review MF1: no object arrays
    for v in VARIANTS:
        out[f'obs_{v}'] = offs(days, V[v], c0); out[f'null_{v}'] = np.array([offs(days, V[v], c) for c in alls])
        out[f'year_{v}'] = np.array([offs(days, V[v], c) for c in yrs])                                         # same-season rank (nice-to-have)
    for v, src in (('resid', 'noseas'), ('resid+cme', 'noseas+cme')):                                            # code review MF3: CME-consistent template
        tmpl = np.array([offs(days, V[src], c) for c in yrs]); out[f'template_{v}'] = np.nanmean(tmpl, 0); out[f'template_n_{v}'] = np.isfinite(tmpl).sum(0)
    out['null_cfg'] = np.array(alls); out['year_cfg'] = np.array(yrs)
    np.savez_compressed(fc, **out); return out


# ======================================================================== Green's functions
def s0_regions(gr, geo, idx):
    """nearN / nearS from the S0 fine triangles (b / c, 10-35 km): (ns, 3) mm per mm of uniform slip, conv and dip directions"""
    F = geo['ftris']; (c1, nv), (c2, _) = S0.interface_comps(F)[0]; x, y, z, Ar = H.tri_geom(F); surf = geo['surf'].astype(str)[geo['parent']]
    ez = np.array([0, 0, 1.0]); u = ez - (nv @ ez)[:, None] * nv; u /= np.linalg.norm(u, axis=1)[:, None]          # up-dip
    a, b = np.sum(u * c1, 1), np.sum(u * c2, 1); Gi = gr['G_int'][idx]                                            # (ns, 3, nf, 2)
    out = {}
    for nm, sv in (('nearN', 'b'), ('nearS', 'c')):
        m = (surf == sv) & (z >= 10) & (z <= 35)
        out[nm] = dict(conv=Gi[:, :, m, 0].sum(2).astype(float), dip=(Gi[:, :, m, 0] * a[m] + Gi[:, :, m, 1] * b[m]).sum(2).astype(float),
                       tris=F[m], area=float(Ar[m].sum()), comps_conv=c1[m], comps_dip=u[m], nv=nv[m])
    return out


def slab2_triangles(la0=40.25, la1=41.3, z0=35.0, z1=50.0):
    from scipy.spatial import Delaunay
    S = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon); S['z'] = -S.dep
    s = S[S.lat.between(la0, la1) & S.z.between(z0, z1) & S.lon.between(-125.5, -121.5)]
    x, y = S0.to_xy(s.lat.values, s.lon.values); tri = Delaunay(np.c_[s.lon.values, s.lat.values]).simplices
    P = S0.p3(x, y, s.z.values); T = P[tri]
    edge = np.max([np.linalg.norm(T[:, i] - T[:, (i + 1) % 3], axis=1) for i in range(3)], 0)
    return T[edge < 15e3]


def tri_region(T, obs_en):
    (c1, nv), (c2, _) = S0.interface_comps(T)[0]
    ez = np.array([0, 0, 1.0]); u = ez - (nv @ ez)[:, None] * nv; u /= np.linalg.norm(u, axis=1)[:, None]
    Gm = S0.greens(obs_en, T, [(c1, nv), (u, nv)]) * 1.0                                                          # (ns, 3, m, 2)
    Ar = H.tri_geom(T)[3]
    return dict(conv=Gm[:, :, :, 0].sum(2), dip=Gm[:, :, :, 1].sum(2), tris=T, area=float(Ar.sum()), comps_conv=c1, comps_dip=u, nv=nv)


def tremor_region(M):
    g = pd.read_csv(f'{R0}/data/sci/fortuna2014_onset/gnss_source_geometry.csv').set_index('model').loc['deepT']
    r_conv = float(((g.strike - CONV_HW_AZ + 180) % 360) - 180)
    Gc = A.rect_green(M, g.lat, g.lon, g.dep, g.strike, g.dip, g.L, g.W, [r_conv, 90.0])                    # mm per 1 m
    return dict(conv=Gc[0] / 1e3, dip=Gc[1] / 1e3, geom=g, rake_conv=r_conv, area=float(g.L * g.W))


def tremor_sign_check(M, g):
    """M5: Okada (A.rect_green, rake 90) vs cutde triangles of the same rectangle (thrust: hanging wall up-dip)"""
    ok = A.rect_green(M, g.lat, g.lon, g.dep, g.strike, g.dip, g.L, g.W, [90.0])[0] / 1e3
    e0, n0 = S0.en(g.lat, g.lon); s, d = np.radians(g.strike), np.radians(g.dip)
    st = np.array([np.sin(s), np.cos(s), 0.0]); dd = np.array([np.cos(s) * np.cos(d), -np.sin(s) * np.cos(d), -np.sin(d)])     # down-dip (ENU)
    c = np.array([e0, n0, -g.dep]); corners = [c + a * g.L / 2 * st + b * g.W / 2 * dd for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    Pm = np.array(corners) * 1e3; T = np.array([Pm[[0, 1, 2]], Pm[[0, 2, 3]]])
    nv = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nv /= np.linalg.norm(nv, axis=1)[:, None]; nv *= np.sign(nv[:, 2])[:, None]
    up = -dd / np.linalg.norm(dd); obs = np.c_[S0.en(M.lat.values, M.lon.values)]
    cu = S0.greens(obs, T, [(np.tile(up, (2, 1)), nv)])[:, :, :, 0].sum(2)
    r = float(np.corrcoef(ok.ravel(), cu.ravel())[0, 1]); ratio = float(np.median(ok[:, 0] / np.where(np.abs(cu[:, 0]) > 1e-9, cu[:, 0], np.nan)))
    coast = M.lon.values < -123.9
    return dict(corr_okada_cutde=r, median_ratio_E=ratio, okada_coast_E_per_mm=float(np.median(ok[coast, 0])), cutde_coast_E_per_mm=float(np.median(cu[coast, 0])),
                okada_coast_U_per_mm=float(np.median(ok[coast, 2])), sign_agrees=bool(r > 0.9 and ratio > 0))


def region_greens(M, geo, gr, Tdd):
    names = list(gr['sta'].astype(str)); idx = np.array([names.index(s) for s in M.sta])
    RG = s0_regions(gr, geo, idx); obs = np.c_[gr['sta_e'][idx], gr['sta_n'][idx]]
    RG['downdip'] = tri_region(Tdd, obs); RG['tremor'] = tremor_region(M); return RG


def greens(D):
    """near-station Green's functions and loads, and their FAR-station (150-400 km, the CME stations) medians: the 'resid' data
    have the far-station median removed, so every model and injection for 'resid' gets the same removal (code review MF2)"""
    M = pd.DataFrame(dict(sta=D['sta'], lat=D['lat'], lon=D['lon'])); geo, gr = H.load_s0(); Tdd = slab2_triangles()
    Mf = pd.read_csv(f'{G.OUT}/station_meta.csv'); Mf = Mf[Mf.set == 'far'].reset_index(drop=True)
    RG = region_greens(M, geo, gr, Tdd); RGf = region_greens(Mf, geo, gr, Tdd)
    LG = A.green_load(M); LGf = A.green_load(Mf)                                                                    # mm per -1 m water
    for r in REGIONS:
        for d_ in DIRS:
            RG[r][f'{d_}_farmed'] = np.median(RGf[r][d_], 0)
    inj = {p: (green_load_region(M, p), np.median(green_load_region(Mf, p), 0)) for p in INJ_LOADS}
    return M, RG, dict(full=LG, farmed=np.median(LGf, 0), inj=inj), tremor_sign_check(M, RG['tremor']['geom'])


def green_load_region(Mx, part, split_km=60.0):
    """(ns, 3) mm for -1 m water uniform over PART of the land (Boussinesq, as A.green_load): 'coastal' = within split_km of the
    coast, 'inland' = farther; injection loads of a DIFFERENT spatial model than both loads of the primary fit (M4)"""
    la, lo = np.meshgrid(np.arange(37.05, 43.5, 0.1), np.arange(-124.95, -119.0, 0.1), indexing='ij'); la, lo = la.ravel(), lo.ravel()
    cl = A.coast_lon(la); land = lo > cl; dco = (lo - cl) * 111.195 * np.cos(np.radians(la))
    m = land & ((dco <= split_km) if part == 'coastal' else (dco > split_km)); la, lo = la[m], lo[m]
    F = -1.0 * A.RHO_G * (0.1 * 111.195e3) ** 2 * np.cos(np.radians(la)); out = np.zeros((len(Mx), 3))
    for j, (sla, slo) in enumerate(zip(Mx.lat.values, Mx.lon.values)):
        de = (lo - slo) * 111.195e3 * np.cos(np.radians(sla)); dn = (la - sla) * 111.195e3; r = np.maximum(np.hypot(de, dn), 3e3)
        uz = -F * (1 - A.NU_L) / (2 * np.pi * A.MU_L * r); ur = F * (1 - 2 * A.NU_L) / (4 * np.pi * A.MU_L * r)
        out[j] = (np.sum(ur * de / r) * 1e3, np.sum(ur * dn / r) * 1e3, np.sum(uz) * 1e3)
    return out


def variant_models(D, RG, LGd, v):
    """per variant: region Green's functions, uniform-land load and template consistent with the data processing: 'resid' =
    CME (far-station median) removed -> subtract the far median from every model; 'resid+cme' -> full fields, template with the
    CME restored (noseas + cme)"""
    rm = v == 'resid'
    RGv = {r: {d_: RG[r][d_] - (RG[r][f'{d_}_farmed'] if rm else 0.0) for d_ in DIRS} | {k: RG[r][k] for k in ('area',)} for r in REGIONS}
    LG = LGd['full'] - (LGd['farmed'] if rm else 0.0)
    INJ = {p: g - (f if rm else 0.0) for p, (g, f) in LGd['inj'].items()}
    return RGv, LG, D[f'template_{v}'], INJ


# ======================================================================== fitting
BASES = ('primary', '+TU', 'template only')


def cols_base(ns, template, LG, kind='primary'):
    """primary (code review MF4): T_E, T_N + other-year template + CME-consistent uniform-land load, both amplitudes free; no T_U"""
    T = [np.kron(np.ones(ns), np.eye(3)[k]) for k in range(3)]; tm = np.nan_to_num(template).ravel()
    if kind == 'primary':
        return [T[0], T[1], tm, LG.ravel()]
    if kind == '+TU':
        return T + [tm, LG.ravel()]
    if kind == 'template only':
        return [T[0], T[1], tm]
    raise ValueError(kind)


def fit(y, s, cols):
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0); Am = np.column_stack(cols)[ok] / s[ok, None]; b = y[ok] / s[ok]
    x, *_ = np.linalg.lstsq(Am, b, rcond=None); C = np.linalg.pinv(Am.T @ Am); return x, float(np.sum((b - Am @ x) ** 2)), C


def sse_scan(y, s, base, RG):
    """delta-chi2 (amplitude >= 0) per region x direction and the region-max; returns dict"""
    _, chi0, _ = fit(y, s, base); out = {}
    for r in REGIONS:
        for d_ in DIRS:
            x, chi, C = fit(y, s, base + [RG[r][d_].ravel()])
            amp = x[-1]; out[(r, d_)] = (max(chi0 - chi, 0.0) if amp > 0 else 0.0, amp, float(np.sqrt(C[-1, -1])))
    out['max'] = max(v[0] for v in out.values()); return out


def mw_of(slip_mm, area_km2):
    M0 = MU * area_km2 * 1e6 * abs(slip_mm) * 1e-3; return (np.log10(M0) - 9.1) / 1.5 if M0 > 0 else np.nan


def slip_of_mw(mw, area_km2):
    return 10 ** (1.5 * mw + 9.1) / (MU * area_km2 * 1e6) * 1e3


def drought_scale(LG, which):
    """water deficit (m) of the uniform-land unloading giving the observed network-median U (+0.8 mm) or E (-0.71 mm)"""
    return OBS_U_ANOM / np.nanmedian(LG[:, 2]) if which == 'U' else OBS_E_ANOM / np.nanmedian(LG[:, 0])


# ======================================================================== part B: Coulomb on the swarm patch
def receivers():
    geo, _ = H.load_s0(); T = geo['s1_tris']; c = T.mean(1)                                 # metres ENU, s1 swarm patch (vertical)
    F = geo['ftris']; fc = F.mean(1); out = []
    for p in c:
        j = int(np.argmin(np.linalg.norm(fc - p, axis=1)))                                 # local interface plane (slab-top receiver)
        (c1, nv), _ = S0.interface_comps(F[j:j + 1])[0]; out.append(dict(xyz=p, slab_nv=nv[0], slab_slip=c1[0]))
    return out


def stress_tensor(eps):
    return LAM * np.trace(eps) * np.eye(3) + 2 * MU * eps


def strain_at(src, p, excl_km, slip_mm=1.0, d_='conv'):
    """strain (3x3) at point p (m ENU) from 'slip_mm' uniform slip on a region; triangles closer than excl_km dropped"""
    if 'tris' in src:
        T = src['tris']; keep = np.linalg.norm(T.mean(1) - p, axis=1) >= excl_km * 1e3
        if not keep.any():
            return np.zeros((3, 3))
        T = T[keep]; b = (src['comps_conv'] if d_ == 'conv' else src['comps_dip'])[keep]; nv = src['nv'][keep]
        import cutde.halfspace as HS
        S6 = HS.strain_matrix(p[None], np.ascontiguousarray(T), S0.NU)[0]                   # (6, m, 3)
        e6 = np.einsum('kmj,mj->k', S6, S0.local_slip(T, b, nv)) * slip_mm * 1e-3
        xx, yy, zz, xy, xz, yz = e6; return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    g = src['geom']; e0, n0 = S0.en(g.lat, g.lon); en_p = p[:2] / 1e3
    if np.hypot(en_p[0] - e0, en_p[1] - n0) < excl_km and abs(-p[2] / 1e3 - g.dep) < g.W:
        return np.zeros((3, 3))
    rk = src['rake_conv'] if d_ == 'conv' else 90.0
    r = DR.Rect(float(e0), float(n0), float(g.dep), float(g.strike), float(g.dip), rk, float(g.L), float(g.W), slip_mm * 1e-3)
    return DR.strain_fd([r], np.array([[en_p[0], en_p[1], p[2] / 1e3]]))[0]


def resolve(sig, rec, kind, strike=72.3):
    if kind == 'vertical_LL':
        a = np.radians(strike); st = np.array([np.sin(a), np.cos(a), 0.0]); nrm = np.array([-np.cos(a), np.sin(a), 0.0])   # +nrm = north side
        if nrm[1] < 0:
            nrm = -nrm
        sl = -st                                                                           # north side moves towards az strike+180 (WSW): LL
    else:
        nrm = rec['slab_nv']; sl = rec['slab_slip']                                         # hanging wall (upper) side, thrust
    t = sig @ nrm; return float(t @ sl), float(t @ nrm)                                     # dtau, dsigma_n (tension +)


def coulomb_table(RG, d_='conv'):
    """per region: dtau, dsn per mm of slip at every receiver x strike x exclusion distance -> long table (Pa per mm)"""
    rows = []
    for r in REGIONS:
        for i, rec in enumerate(receivers()):
            for ex in EXCL_KM:
                sig = stress_tensor(strain_at(RG[r], rec['xyz'], ex, 1.0, d_))
                for kind, strikes in (('vertical_LL', STRIKES), ('slab_top_thrust', (None,))):
                    for st_ in strikes:
                        tau, sn = resolve(sig, rec, kind, st_ if st_ is not None else 72.3)
                        rows.append(dict(region=r, direction=d_, receiver=i, depth_km=-rec['xyz'][2] / 1e3, excl_km=ex, receiver_plane=kind, strike=st_,
                                         dtau_Pa_per_mm=tau, dsn_Pa_per_mm=sn))
    return pd.DataFrame(rows)


def coulomb_range(CT, region, slip_mm, kind):
    g = CT[(CT.region == region) & (CT.receiver_plane == kind)]; out = dict(region=region, receiver_plane=kind, slip_mm=slip_mm)
    out.update(dtau_kPa_min=float(g.dtau_Pa_per_mm.min() * slip_mm / 1e3), dtau_kPa_max=float(g.dtau_Pa_per_mm.max() * slip_mm / 1e3),
               dsn_kPa_min=float(g.dsn_Pa_per_mm.min() * slip_mm / 1e3), dsn_kPa_max=float(g.dsn_Pa_per_mm.max() * slip_mm / 1e3))
    for m in MUP:
        c = (g.dtau_Pa_per_mm + m * g.dsn_Pa_per_mm) * slip_mm / 1e3; out[f'CFS_kPa_mu{m:g}_min'] = float(c.min()); out[f'CFS_kPa_mu{m:g}_max'] = float(c.max())
    return out


# ======================================================================== stages
RULE = ('PRE-REGISTERED (code review 2026-12-03, written before the real run): an SSE is OBSERVED only if (1) resid region-max p < 0.05, '
        '(2) resid+cme region-max p < 0.10 with the same (primary) model, and (3) the network-median U predicted by the best SSE model is within '
        '2 sigma (null sd of the network-median U) of the observed U. resid is the primary result. Otherwise: Mw90 bounds per region.')


def near_mask(M):
    return (np.hypot((M.lon - A.FORT[1]) * 111.195 * np.cos(np.radians(40.6)), (M.lat - A.FORT[0]) * 111.195) <= NEAR_KM).values


def fitted_load(D, v, RGv, LG, tm, ns):
    """the load the primary model fits to the DecJan data (no SSE): template x a_t + uniform-land x a_l -> injection sizes"""
    y = D[f'obs_{v}'].ravel(); s = np.nanstd(D[f'null_{v}'], axis=0).ravel(); x, _, C = fit(y, s, cols_base(ns, tm, LG, 'primary'))
    L = x[2] * np.nan_to_num(tm) + x[3] * LG; return x[2], x[3], L


def calib_stage(a):
    t0 = time.time(); D = data_offsets(a.smoke); M, RG, LGd, sgn = greens(D); ns = len(M); near = near_mask(M)
    areas = ', '.join(f'{r} {RG[r]["area"]:.0f} km2' for r in REGIONS)
    sparse = [str(st) for st, n in zip(D['sta'], D['template_n_resid'][:, 0]) if n < 5]
    print(f'data + Green functions ({time.time() - t0:.0f} s): {ns} stations, {len(D["null_cfg"])} null configurations (~25-30 independent windows), '
          f'{len(D["year_cfg"])} template years; region areas {areas}; stations with sparse templates (< 5 years): {sparse}', flush=True)
    print(f'M5 tremor-patch sign check (Okada vs cutde, thrust): {sgn}', flush=True)
    print(RULE, flush=True)
    diag = []
    for v in VARIANTS:
        RGv, LG, tm, INJL = variant_models(D, RG, LGd, v)
        for r in REGIONS:
            for d_ in DIRS:
                g = RGv[r][d_]
                diag.append(dict(variant=v, region=r, direction=d_, netE_per_mm=float(np.median(g[:, 0])), near_minus_far_E_per_mm=float(np.median(g[near, 0]) - np.median(g[~near, 0])),
                                 netN_per_mm=float(np.median(g[:, 1])), netU_per_mm=float(np.median(g[:, 2])),
                                 absE_over_absU_near=float(np.median(np.abs(g[near, 0])) / max(np.median(np.abs(g[near, 2])), 1e-12))))
    DG = pd.DataFrame(diag); DG.to_csv(f'{OUT}/sse_green_diagnostics.csv', index=False)
    rng = np.random.default_rng(3); rows, inj, syn = [], [], []; nmax = 40 if a.smoke else None; thr = {}; sizes = {}
    for v in VARIANTS:
        RGv, LG, tm, INJL = variant_models(D, RG, LGd, v)
        Nl = D[f'null_{v}']; s = np.nanstd(Nl, axis=0).ravel()
        sel = np.arange(len(Nl)) if nmax is None else rng.choice(len(Nl), min(nmax, len(Nl)), replace=False)
        for kind in BASES:
            base = cols_base(ns, tm, LG, kind); mx = []
            for i in sel:
                sc = sse_scan(Nl[i].ravel(), s, base, RGv); mx.append(sc['max'])
                rows.append(dict(variant=v, base=kind, cfg=int(i), max_dchi2=sc['max'], **{f'dchi2_{r}_{d_}': sc[(r, d_)][0] for r in REGIONS for d_ in DIRS}))
            thr[(v, kind)] = float(np.percentile(mx, 95))
        base = cols_base(ns, tm, LG, 'primary'); T95 = thr[(v, 'primary')]
        at, al, Lfit = fitted_load(D, v, RGv, LG, tm, ns)                                # size of the load the model fits to the data
        sizes[v] = dict(template_amp=float(at), uniform_load_water_change_mm=float(-1e3 * al), fitted_load_netU=float(np.nanmedian(Lfit[:, 2])),
                        fitted_load_netE=float(np.nanmedian(Lfit[:, 0])))
        for p, Lp in INJL.items():                                                       # injection loads of a DIFFERENT spatial model (M4)
            wfit = float(np.nanmedian(Lfit[:, 2]) / np.nanmedian(Lp[:, 2])); wE = OBS_E_ANOM / float(np.nanmedian(Lp[:, 0]))
            sizes[v][f'{p}_water_deficit_mm_fitted_U'] = 1e3 * wfit
            for lab, w in ((f'{p} load, sized to the fitted load U', wfit), (f'STRESS TEST: {p} load sized to E -0.71 mm', wE)):
                hits = [sse_scan((Nl[i] + w * Lp).ravel(), s, base, RGv)['max'] > T95 for i in sel]
                inj.append(dict(variant=v, drought=lab, water_deficit_mm=1e3 * w, netU_mm=float(np.nanmedian(w * Lp[:, 2])), netE_mm=float(np.nanmedian(w * Lp[:, 0])),
                                n=len(hits), false_sse_rate=float(np.mean(hits))))
        Lsyn = sizes[v]['coastal_water_deficit_mm_fitted_U'] / 1e3 * INJL['coastal']    # synthetic recovery: SSE + the fitted-size coastal drought
        sub = sel if a.smoke else rng.choice(sel, min(150, len(sel)), replace=False)
        for r in REGIONS:
            for mw in MW_GRID:
                slip = slip_of_mw(mw, RG[r]['area']); det, right = [], []
                for i in sub:
                    sc = sse_scan((Nl[i] + Lsyn + slip * RGv[r]['conv']).ravel(), s, base, RGv)
                    det.append(sc['max'] > T95); best = max(((k, vv[0]) for k, vv in sc.items() if k != 'max'), key=lambda t: t[1])[0]
                    right.append(sc['max'] > T95 and best[0] == r)
                syn.append(dict(variant=v, region=r, Mw=mw, slip_mm=slip, n=len(det), detect=float(np.mean(det)), detect_right_region=float(np.mean(right))))
    NL = pd.DataFrame(rows); INJ = pd.DataFrame(inj); SY = pd.DataFrame(syn); M9 = []
    for (v, r), g in SY.groupby(['variant', 'region']):
        g = g.sort_values('Mw'); h = np.flatnonzero(g.detect.values >= 0.9)
        M9.append(dict(variant=v, region=r, Mw90=float(g.Mw.values[h[0]]) if len(h) else np.nan, slip90_mm=float(g.slip_mm.values[h[0]]) if len(h) else np.nan))
    M9 = pd.DataFrame(M9)
    CT = pd.concat([coulomb_table(RG, d_) for d_ in DIRS], ignore_index=True)
    CR = pd.DataFrame([dict(direction='conv', slip_case='Mw90 bound', **coulomb_range(CT[CT.direction == 'conv'], row.region, row.slip90_mm, k))
                       for row in M9[M9.variant == 'resid'].itertuples() if np.isfinite(row.slip90_mm) for k in ('vertical_LL', 'slab_top_thrust')])
    NL.to_csv(f'{OUT}/null_region_max.csv', index=False); INJ.to_csv(f'{OUT}/drought_injection.csv', index=False); SY.to_csv(f'{OUT}/synthetic_recovery.csv', index=False)
    M9.to_csv(f'{OUT}/synthetic_mw90.csv', index=False); CT.to_csv(f'{OUT}/coulomb_per_mm.csv', index=False); CR.to_csv(f'{OUT}/coulomb_at_mw90.csv', index=False)
    json.dump(dict(rule=RULE, thresholds={f'{k[0]}|{k[1]}': v for k, v in thr.items()}, injection_sizes=sizes, sign_check=sgn, n_null=int(len(D['null_cfg'])),
                   sparse_template_stations=sparse, smoke=bool(a.smoke),
                   load_external='not downloaded (no quick official per-station ESMGFZ/NLDAS product); other-year template + uniform-land model used'),
              open(f'{OUT}/calibration.json', 'w'), indent=1)
    figure(NL, SY, CR, INJ, None)
    pd.set_option('display.width', 230); pd.set_option('display.max_rows', 200)
    print('Green diagnostics (per mm of uniform slip, CME-consistent per variant):\n' + DG.round(4).to_string(index=False))
    print('region-max null 95 % thresholds (delta-chi2):', {f'{k[0]} {k[1]}': round(v, 2) for k, v in thr.items()})
    print('injection sizes:', json.dumps(sizes))
    print('M4 drought injection (uniform-land model), false SSE rate (target <= 10 %):\n' + INJ.round(3).to_string(index=False))
    print('synthetic recovery (SSE + the fitted-size drought in the null configurations):\n' + SY.pivot_table(index=['variant', 'region'], columns='Mw', values='detect').round(2).to_string())
    print('Mw90:\n' + M9.round(2).to_string(index=False))
    print(f'Coulomb on the swarm patch at the Mw90 slip (signed range over receivers, strikes, exclusion >= 5 km; {SCALE_KPA}):\n' + CR.round(3).to_string(index=False), flush=True)


def real_stage(a):
    need = [f'{OUT}/{f}' for f in ('calibration.json', 'null_region_max.csv', 'drought_injection.csv', 'synthetic_mw90.csv', 'coulomb_per_mm.csv')]
    if not all(os.path.exists(f) for f in need):
        raise SystemExit('real stage refused: run the calibration stage first')
    print(RULE, flush=True)
    INJ = pd.read_csv(f'{OUT}/drought_injection.csv'); M9 = pd.read_csv(f'{OUT}/synthetic_mw90.csv')
    D = data_offsets(a.smoke); M, RG, LGd, sgn = greens(D); ns = len(M); near = near_mask(M)
    NL = pd.read_csv(f'{OUT}/null_region_max.csv'); CT = pd.read_csv(f'{OUT}/coulomb_per_mm.csv'); rows, ranks = [], []
    for v in VARIANTS:
        RGv, LG, tm, INJL = variant_models(D, RG, LGd, v)
        o = D[f'obs_{v}']; s = np.nanstd(D[f'null_{v}'], axis=0).ravel(); y = o.ravel(); sdU = float(np.nanstd(np.nanmedian(D[f'null_{v}'][:, :, 2], 1)))
        for kind in BASES:
            base = cols_base(ns, tm, LG, kind); xb, chib, Cb = fit(y, s, base); sc = sse_scan(y, s, base, RGv)
            nm = NL[(NL.variant == v) & (NL.base == kind)].max_dchi2.values; p = float((1 + np.sum(nm >= sc['max'])) / (1 + len(nm)))
            yr = [sse_scan(Y.ravel(), s, base, RGv)['max'] for Y in D[f'year_{v}']]
            ranks.append(dict(variant=v, base=kind, region_max=sc['max'], n_winters=len(yr), k_winters_ge=int(np.sum(np.array(yr) >= sc['max'])), winters=';'.join(f'{x:.1f}' for x in yr)))
            predb = (np.column_stack(base) @ xb).reshape(ns, 3)
            for r in REGIONS:
                for d_ in DIRS:
                    dchi, amp, sa = sc[(r, d_)]; cols = base + [RGv[r][d_].ravel()]; x, chi, C = fit(y, s, cols); pred = (np.column_stack(cols) @ x).reshape(ns, 3)
                    nmr = NL[(NL.variant == v) & (NL.base == kind)][f'dchi2_{r}_{d_}'].values
                    rows.append(dict(variant=v, base=kind, region=r, direction=d_, dchi2=dchi, p_region=float((1 + np.sum(nmr >= dchi)) / (1 + len(nmr))),
                                     region_max=sc['max'], p_region_max=p, slip_mm=amp, slip_sig_mm=sa, Mw=mw_of(amp, RG[r]['area']) if amp > 0 else np.nan,
                                     slip95_mm=max(amp, 0) + 1.645 * sa, Mw95=mw_of(max(amp, 0) + 1.645 * sa, RG[r]['area']),
                                     template_amp=x[2] if kind != '+TU' else x[3], pred_netU_base=float(np.nanmedian(predb[:, 2])), pred_netU=float(np.nanmedian(pred[:, 2])),
                                     obs_netU=float(np.nanmedian(o[:, 2])), sd_netU_null=sdU, U_within_2sd=bool(abs(np.nanmedian(pred[:, 2]) - np.nanmedian(o[:, 2])) <= 2 * sdU),
                                     obs_near_minus_far_E=float(np.nanmedian(o[near, 0]) - np.nanmedian(o[~near, 0])),
                                     pred_near_minus_far_E=float(np.nanmedian(pred[near, 0]) - np.nanmedian(pred[~near, 0])),
                                     obs_netN=float(np.nanmedian(o[:, 1])), pred_netN=float(np.nanmedian(pred[:, 1]))))
    RS = pd.DataFrame(rows); RK = pd.DataFrame(ranks)
    P = RS[RS.base == 'primary']; pr = P[P.variant == 'resid'].sort_values('dchi2', ascending=False).iloc[0]; pc = P[P.variant == 'resid+cme']
    best_c = pc[(pc.region == pr.region) & (pc.direction == pr.direction)].iloc[0]
    observed = bool(pr.p_region_max < 0.05 and pc.p_region_max.iloc[0] < 0.10 and pr.U_within_2sd)
    verdict = dict(rule=RULE, resid_best=f'{pr.region} {pr.direction}', resid_region_max=float(pr.region_max), resid_p=float(pr.p_region_max),
                   residcme_region_max=float(pc.region_max.iloc[0]), residcme_p=float(pc.p_region_max.iloc[0]), residcme_same_region_dchi2=float(best_c.dchi2),
                   U_check=bool(pr.U_within_2sd), observed=observed,
                   statement=('SSE OBSERVED' if observed else 'no SSE observed: bounds Mw90 ' + ', '.join(f'{r.region} {r.Mw90:.1f}' for r in M9[M9.variant == 'resid'].itertuples())))
    cr = []
    for r in REGIONS:
        row = P[(P.variant == 'resid') & (P.region == r) & (P.direction == 'conv')].iloc[0]; m9 = M9[(M9.variant == 'resid') & (M9.region == r)].iloc[0]
        for k in ('vertical_LL', 'slab_top_thrust'):
            for lab, sl in (('best fit', max(row.slip_mm, 0.0)), ('95 % upper', row.slip95_mm), ('Mw90 bound', m9.slip90_mm)):
                if np.isfinite(sl):
                    cr.append(dict(slip_case=lab, **coulomb_range(CT[CT.direction == 'conv'], r, sl, k)))
    CR = pd.DataFrame(cr)
    RS.to_csv(f'{OUT}/real_fits.csv', index=False); CR.to_csv(f'{OUT}/real_coulomb.csv', index=False); RK.to_csv(f'{OUT}/real_same_season_rank.csv', index=False)
    json.dump(verdict, open(f'{OUT}/real_verdict.json', 'w'), indent=1, default=float)
    figure(NL, pd.read_csv(f'{OUT}/synthetic_recovery.csv'), CR[CR.slip_case == 'Mw90 bound'], INJ, RS)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print('REAL fits, primary model (DecJan; p per region and region-max vs the shifted-configuration null):\n'
          + P[['variant', 'region', 'direction', 'dchi2', 'p_region', 'region_max', 'p_region_max', 'slip_mm', 'slip_sig_mm', 'Mw95', 'pred_netU', 'obs_netU', 'sd_netU_null',
               'U_within_2sd', 'obs_near_minus_far_E', 'pred_near_minus_far_E', 'obs_netN', 'pred_netN']].round(3).to_string(index=False))
    print('other bases (region-max, p):\n' + RS.groupby(['variant', 'base'])[['region_max', 'p_region_max']].first().round(3).to_string())
    print('same-season rank among the other winters (region-max delta-chi2):\n' + RK.round(2).to_string(index=False))
    print(f'Coulomb on the swarm patch ({SCALE_KPA}):\n' + CR.round(3).to_string(index=False))
    print('VERDICT: ' + json.dumps(verdict, default=float), flush=True)


def figure(NL, SY, CR, INJ, RS):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    g = NL[(NL.variant == 'resid') & (NL.base == 'primary')]
    ax[0].hist(g.max_dchi2, bins=30, color='0.7', label='null: region-max delta-chi2'); t = np.percentile(g.max_dchi2, 95); ax[0].axvline(t, color='k', ls='--', label='95 %')
    if RS is not None:
        o = RS[(RS.variant == 'resid') & (RS.base == 'primary')].region_max.iloc[0]; ax[0].axvline(o, color='tab:red', lw=2, label=f'Dec-Jan 2013-14 (p {RS.p_region_max.iloc[0]:.2f})')
    ax[0].set_xlabel('delta-chi2 of the best SSE region'); ax[0].legend(fontsize=7); ax[0].set_title('SSE test vs shifted-date null (resid, T_E,N + load template)', fontsize=9)
    for r, gg in SY[SY.variant == 'resid'].groupby('region'):
        ax[1].plot(gg.Mw, gg.detect, 'o-', ms=3, label=r)
    ax[1].axhline(0.9, color='k', ls=':', lw=0.7); ax[1].set_xlabel('injected SSE Mw (+ drought load)'); ax[1].set_ylabel('detection fraction'); ax[1].legend(fontsize=7)
    ax[1].set_title('synthetic recovery (false SSE with drought only: ' + ', '.join(f'{x:.0%}' for x in INJ[INJ.variant == 'resid'].false_sse_rate) + ')', fontsize=9)
    if CR is not None and len(CR):
        c = CR[CR.receiver_plane == 'vertical_LL'].reset_index(drop=True)
        for i, row in c.iterrows():
            ax[2].plot([row['CFS_kPa_mu0.4_min'], row['CFS_kPa_mu0.4_max']], [i, i], 'o-', color='tab:blue')
        ax[2].set_yticks(range(len(c))); ax[2].set_yticklabels([f'{r.region} {r.get("slip_case", "Mw90")}' for _, r in c.iterrows()], fontsize=6)
        ax[2].axvline(0, color='k', lw=0.6); [ax[2].axvline(x, color='0.6', ls=':') for x in (-0.6, 0.6)]
        ax[2].set_xlabel('Coulomb stress on the swarm patch (kPa; vertical LL, mu\' 0.4)'); ax[2].set_title('signed range (receivers, strike 72-74, exclusion >= 5 km)', fontsize=9)
    fig.suptitle('Fortuna 2014: interface slow-slip test before the swarm' + (' (calibration only)' if RS is None else ''), fontsize=10)
    fig.tight_layout(); fig.savefig(FIG, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='calib', choices=['calib', 'real']); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--procs', type=int, default=1); a = ap.parse_args()
    global OUT, FIG
    if a.smoke:
        OUT = f'{OUT}/smoke'; FIG = FIG.replace('.png', '_smoke.png')
    os.makedirs(OUT, exist_ok=True)
    calib_stage(a) if a.stage == 'calib' else real_stage(a)


if __name__ == '__main__':
    main()

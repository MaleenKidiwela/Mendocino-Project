#!/usr/bin/env python
"""(2026-12-03) Re-check of the Fortuna 2014 'before the swarm' GNSS and (non-ambient-noise) dv/v tests with the NEW swarm onset
~2014-01-27 (template matching, plans/fortuna_tremor_lfe_vlfe_code_review.md). Plan plans/fortuna2014_onset_recheck_plan.md with
the required changes 1-7, 9, 10 of plans/fortuna2014_onset_recheck_review.md (item 8 / plan B2 repeater coda DROPPED by the user;
optional BSM item skipped). NO ambient-noise dv/v here (another agent's work): the earlier noise-based Fortuna dv/v
(sci_fortuna2014_sc.py, sci_dvv_nearfar_back.py, 2026-11-30 'near-swarm drop at 2014-03-09') used the 03-02 onset; only flagged.

Timeline: P0 2013-09-01..10-31 (reference, before the GNSS excursion and the late-Nov burst) | Nov 11-01..11-27 | DecJan
12-01..2014-01-26 | T 12-24..01-20 (PNSN deep tremor burst ~110 km E; window of the reviewed GPS test) | P1 2014-01-27..03-01
(precursory swarm phase; 2nd tremor burst ~02-25..03-02 inside it; first rain 01-29) | P2 03-02..03-09 | M6.8 03-10.

PRE-REGISTERED PRIMARY RESULTS (review item 9); everything else is descriptive:
 (i)  P1 cumulative GNSS offset vs Sep-Oct 2013 (network median E/N/U), against (a) random windows of the same configuration
      (all-season), (b) the same calendar windows in every other year (k of n years; quake seasons excluded), (c) a rain-adjusted
      null (null-window network medians regressed on the window rain covariate; P1 residual vs null residuals).
 (ii) A2 timing of the westward (and upward) motion: flat-ramp-slope fit to the daily network median 2013-09-01..2014-03-09
      (ramp start ts, end te, amplitude, free slope after te to absorb the P1 reversal); 95 % ranges from a 30-day moving-block
      residual bootstrap and a station bootstrap; amplitude vs the same fit on the same calendar span of every other year.
 (iii) T + fault (Fortuna/Ferndale plane) synthetic-recovery detection limit for P1. Expected: ~Mw 5.6 for 60 d (reviewed test),
      P1 (34 d) similar or worse, vs the swarm's summed Mw ~3.5 -> a null is the expected outcome and is reported as a bound.

A. GNSS (reviewed code imported, never modified: scripts/sci_fortuna2014_gps.py = A: series(), Green's functions, wls/MODELS,
   synthetic-recovery recipe; the superposition and broad model sets of sci_fortuna2014_gps_superpos(_broad).py re-built here with
   A's functions (those scripts run at import and write fixed outputs); sci_areal_panel.py = AP (13-station triangles).
   Configurations (ref -> target; offset = mean(target) - mean(ref)):
     Nov, DecJan, P1, P2       Sep-Oct 2013 -> window (cumulative; review item 1)
     P1_vs_60d                 60 d before P1 -> P1 (secondary; measures the reversal)
     WA_vs_60d                 60 d before the onset window 2013-11-28..2014-01-26 (RE-STATEMENT of the old test, item 2)
     T_old                     old tremor window vs 60 d before (code check vs data/sci/fortuna2014/gps_offsets.csv)
   Nulls: the whole configuration shifted in 7-d steps 2008-09..2021-11 (all-season), ones within +-21 d of the calendar offset
   (same-season, overlapping; used for the noseas variants as in A) and exact whole-year shifts (k of n years). Every shifted
   configuration whose [ref start - 6 d, target end + 5 d] touches an M >= 6 quake (A.QK) or overlaps 2013-09-01..2014-03-10 is
   excluded (item 4). Rain covariate (item 3): Eureka GHCN daily rain -> antecedent index API (e-folding 60 d); covariate =
   mean API(target) - mean API(ref) (and a cumulative-rain variant). Models: A.MODELS + superposition + broad; p = fraction of
   null configurations with delta-chi2 >= observed (sigma = null sd per station/component, as A).
B1. LFE-coda dv/v (item 7). Geometry first: Shelly families 64-77 km S of the swarm (~40.07 N, 24-31 km); S+3..7 s coda at the
   nearest receivers (BJES, B045, KMPB ~18-19 km from the swarm) samples the source region and the near-receiver crust, not 18 km
   under Fortuna -> bounds regional / near-receiver change. Expected size of a swarm-volume signal: Mw 4.5-5.5 slip at 18-20 km ->
   strain ~1e-9..1e-7 -> dv/v <~ 0.001-0.06 % (eta 1e3-1e4), below per-station resolution: a null is expected.
   Data: raw per-(family, station) 60-d measurements data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_
   joint_*.csv (bins from 2004-01-01, dates = bin centres; [2014-01-08, 2014-03-09) centre 02-07 contains all of P1 and ends 1 d
   before the M6.8). Step = bin 2014-02-07 minus bin 2013-12-09 per (family, station), err-weighted over families per station.
   Null: (a) the bin pair at the same calendar position in every other year, (b) all consecutive bin pairs (not straddling
   M >= 6 quakes / break edges). Per family: isolated LFEs in the 02-07 bin and the fraction after 01-27. The smoothed srcrcv /
   pool products are NOT used (damped, no 2014-03-10 break). Unregularised monthly bins (data/sci/decline/monthly_bins.csv;
   every month a free level): Feb 2014 minus mean(Dec, Jan), descriptive.
MF timeline (item 6): the onset = first of >= 5 consecutive weeks with swarm-location MF detections (mf_all) >= 30; the earlier
   weeks are described (late-Nov burst: template, location vs the swarm hypocentre; ComCat events in the box); no extra p values.
Outputs data/sci/fortuna2014_onset/*.csv, summary.json ('reportable' = the code review's statements); figures/fortuna2014_onset_recheck.png
(no ambient-noise panels). Network medians: 55 series = 53 sites (CME5/CME6, P327/P793 co-located; kept as in the reviewed test).
Year labels: gnss_network_medians.years_values = target year; timing_changepoint.years_amp = start year of the Sep..Mar span.
noseas: only k-of-n-years numbers are kept (all-season fractions and rain columns NaN; code review fix 2).
Code review plans/fortuna2014_onset_recheck_code_review.md: GO; fixes 1-9 applied 2026-12-03.
Usage: python -I scripts/sci_fortuna2014_onset_recheck.py [--stage all|gnss|areal|timing|lfe|mf|fig] [--nproc 7] [--nboot 500]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, glob, argparse  # noqa: E402,E401
from multiprocessing import Pool  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import sci_gnss as G  # noqa: E402
import sci_fortuna2014_gps as A  # noqa: E402
import sci_areal_panel as AP  # noqa: E402

OUT = f'{R}/data/sci/fortuna2014_onset'
FIG = f'{R}/figures/fortuna2014_onset_recheck.png'
os.makedirs(OUT, exist_ok=True)
mj = G.dt2mjd
ONSET, CATSTART, M68 = '2014-01-27', '2014-03-02', '2014-03-10'
EXCL = ('2013-09-01', '2014-03-10')                                          # never inside a null configuration (item 4)
REF = ('2013-09-01', '2013-10-31')
CONFIGS = {                                                                  # name: (ref, target, role)
    'Nov': (REF, ('2013-11-01', '2013-11-27'), 'cumulative'),
    'DecJan': (REF, ('2013-12-01', '2014-01-26'), 'cumulative'),
    'P1': (REF, ('2014-01-27', '2014-03-01'), 'PRIMARY cumulative'),
    'P2': (REF, ('2014-03-02', '2014-03-09'), 'cumulative'),
    'P1_vs_60d': (('2013-11-28', '2014-01-26'), ('2014-01-27', '2014-03-01'), 'secondary: reversal'),
    'WA_vs_60d': (('2013-09-29', '2013-11-27'), ('2013-11-28', '2014-01-26'), 're-statement of the old test'),
    'T_old': (('2013-10-25', '2013-12-23'), ('2013-12-24', '2014-01-20'), 'code check (old window)'),
}
FORT = A.FORT
KX = 111.195 * np.cos(np.radians(40.6))
TAU_RAIN = 60.0


def dist_fort(lat, lon):
    return np.hypot((np.asarray(lon) - FORT[1]) * KX, (np.asarray(lat) - FORT[0]) * 111.195)


def rain_daily():
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
    g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    s = g.set_index('DATE').P
    return s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0.0).fillna(0.0)


# =============================================================================================== configuration machinery
def cfg_mjd(cfg):
    (r0, r1), (t0, t1), _ = cfg
    return tuple(mj(x) for x in (r0, r1, t0, t1))


def bad_span(lo, hi):
    return any(lo <= q <= hi for q in A.QK) or (hi >= mj(EXCL[0]) and lo <= mj(EXCL[1]))


def null_configs(cfg):
    """(all-season shifts, same-season +-21 d shifts, whole-year configs) as lists of (r0, r1, t0, t1) mjd."""
    r0, r1, t0, t1 = cfg_mjd(cfg)
    alls, ss = [], []
    for s in range(mj('2008-09-01') - r0, mj('2021-11-25') - t1 + 1, 7):
        if bad_span(r0 + s - 6, t1 + s + 5) or s == 0:
            continue
        c = (r0 + s, r1 + s, t0 + s, t1 + s)
        alls.append(c)
        if min(s % 365.25, 365.25 - s % 365.25) <= 21:
            ss.append(c)
    yrs = []
    (a0, a1), (b0, b1), _ = cfg
    for n in range(-6, 9):
        if n == 0:
            continue
        c = tuple(mj(pd.Timestamp(x) + pd.DateOffset(years=n)) for x in (a0, a1, b0, b1))
        if c[0] < mj('2008-01-15') or c[3] > mj('2021-11-25') or bad_span(c[0] - 6, c[3] + 5):
            continue
        yrs.append(c)
    return alls, ss, yrs


def offs(days, Y, c):
    r0, r1, t0, t1 = c
    a = (days >= r0) & (days <= r1)
    b = (days >= t0) & (days <= t1)
    na, nb = np.isfinite(Y[a]).sum(0), np.isfinite(Y[b]).sum(0)
    with np.errstate(invalid='ignore'):
        o = np.nanmean(Y[b], 0) - np.nanmean(Y[a], 0)
    o[(na < max(4, 0.36 * (r1 - r0 + 1))) | (nb < max(4, 0.36 * (t1 - t0 + 1)))] = np.nan
    return o


def rain_cov(c, api, cum):
    r0, r1, t0, t1 = c
    f = lambda s: s[t0:t1 + 1].mean() - s[r0:r1 + 1].mean()                 # noqa: E731
    return float(f(api)), float(f(cum))


# =============================================================================================== A1/A3: offsets, nulls, models
_S = {}                                                                      # filled in the parent, inherited by forked workers


def broad_geom(M, la0, la1, z0, z1):
    """Copied from scripts/sci_fortuna2014_gps_superpos_broad.py (broad()), unchanged: interface plane fitted to slab2 nodes."""
    S = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon); S['z'] = -S.dep                                   # noqa: E702
    s = S[S.lat.between(la0, la1) & S.z.between(z0, z1)]
    e, n = A.en(s.lat.values, s.lon.values)
    c, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(e)), e, n]), s.z.values, rcond=None)
    dip = np.degrees(np.arctan(np.hypot(c[1], c[2]))); strike = (np.degrees(np.arctan2(c[1], c[2])) - 90) % 360   # noqa: E702
    lat, lon = s.lat.mean(), s.lon.mean(); zc = c[0] + c[1] * A.en(lat, lon)[0] + c[2] * A.en(lat, lon)[1]          # noqa: E702
    g = dict(lat=float(lat), lon=float(lon), dep=float(zc), strike=float(strike), dip=float(dip),
             L=(la1 - la0) * 111.195 / max(abs(np.cos(np.radians(strike))), 0.5), W=(z1 - z0) / np.sin(np.radians(dip)), n=len(s))
    return g, A.rect_green(M, g['lat'], g['lon'], g['dep'], g['strike'], g['dip'], g['L'], g['W'], [90.0, 0.0])


BROAD = {'broad_40-42N_25-45km': (40.0, 42.0, 25, 45), 'broad_40.5-42.5N_25-45km': (40.5, 42.5, 25, 45), 'broad_40-42N_28-40km': (40.0, 42.0, 28, 40)}


def model_sets():
    """model -> (parts, base): A.MODELS, the superposition set and the broad set (as the reviewed scripts)."""
    MS = {m: (parts, 'T' if m.startswith('T+') else 'none') for m, parts in A.MODELS.items()}
    for k in ('fault', 'deep', 'deepT'):
        MS[f'load+{k}'] = (['load', k], 'load'); MS[f'T+load+{k}'] = (['T', 'load', k], 'T+load')            # noqa: E702
    MS['load+fault+deep'] = (['load', 'fault', 'deep'], 'load'); MS['load+fault+deepT'] = (['load', 'fault', 'deepT'], 'load')   # noqa: E702
    for k in BROAD:
        MS[k] = ([k], 'none'); MS[f'load+{k}'] = (['load', k], 'load'); MS[f'T+load+{k}'] = (['T', 'load', k], 'T+load')  # noqa: E702
    return MS


def setup_gnss():
    days, M, V = A.series()
    T, d = A.tremor_daily()
    tw = T[(T.t >= '2013-12-24') & (T.t < '2014-01-21')]                       # deep patch = reviewed geometry (tremor burst T)
    clat, clon, cdep = float(tw.lat.median()), float(tw.lon.median()), float(tw.depth.median())
    Fg = A.fault_geom(); Dg = A.deep_geom(clat, clon); DgT = A.deep_geom(clat, clon, cdep)                    # noqa: E702
    GEO = {'fault': Fg, 'deep': Dg, 'deepT': DgT}
    B = {'load': [A.green_load(M)],
         'fault': A.rect_green(M, Fg['lat'], Fg['lon'], Fg['dep'], Fg['strike'], Fg['dip'], Fg['L'], Fg['W'], [0.0, 90.0]),
         'deep': A.rect_green(M, Dg['lat'], Dg['lon'], Dg['dep'], Dg['strike'], Dg['dip'], Dg['L'], Dg['W'], [90.0, 0.0]),
         'deepT': A.rect_green(M, DgT['lat'], DgT['lon'], DgT['dep'], DgT['strike'], DgT['dip'], DgT['L'], DgT['W'], [90.0, 0.0])}
    for k, a in BROAD.items():
        GEO[k], B[k] = broad_geom(M, *a)
    rn = rain_daily()
    idx = np.arange(rn.index.min().value // 86400e9 + 40587, rn.index.max().value // 86400e9 + 40588).astype(int)   # mjd of each day
    P = np.zeros(idx.max() + 1); P[idx] = rn.values                                                                 # noqa: E702
    api = np.zeros_like(P); k = np.exp(-1.0 / TAU_RAIN)
    for i in range(idx.min(), len(P)):
        api[i] = api[i - 1] * k + P[i]
    _S.update(days=days, M=M, V=V, B=B, GEO=GEO, cols=A.design_cols(len(M), B), tremor=d, MS=model_sets(), api=api, cum=np.cumsum(P))


def run_config(name):
    cfg = CONFIGS[name]
    c0 = cfg_mjd(cfg)
    days, M, V, B, GEO, cols, MS = (_S[k] for k in ('days', 'M', 'V', 'B', 'GEO', 'cols', 'MS'))
    ns = len(M)
    NSa, NSs, NSy = null_configs(cfg)
    rng = np.random.default_rng(0)
    off, net, fits, det = [], [], [], []
    dist = dist_fort(M.lat.values, M.lon.values)
    rc_obs = rain_cov(c0, _S['api'], _S['cum'])
    rc_all = np.array([rain_cov(c, _S['api'], _S['cum']) for c in NSa])
    rc_yrs = np.array([rain_cov(c, _S['api'], _S['cum']) for c in NSy])
    lab = f'{name}: {cfg[0][0]}..{cfg[0][1]} -> {cfg[1][0]}..{cfg[1][1]}'
    for var, Y in V.items():
        o = offs(days, Y, c0)
        NS = NSs if var.startswith('noseas') else NSa
        Nl = np.array([offs(days, Y, c) for c in NS])
        Nla = Nl if NS is NSa else np.array([offs(days, Y, c) for c in NSa])
        Nly = np.array([offs(days, Y, c) for c in NSy])
        sd = np.nanstd(Nl, axis=0)
        for j, s in enumerate(M.sta):
            off.append(dict(config=name, variant=var, sta=s, lat=M.lat[j], lon=M.lon[j], dist_fortuna=dist[j], dE=o[j, 0], dN=o[j, 1], dU=o[j, 2],
                            sdE=sd[j, 0], sdN=sd[j, 1], sdU=sd[j, 2], pctE=100 * np.nanmean(Nl[:, j, 0] <= o[j, 0]),
                            pctU=100 * np.nanmean(Nl[:, j, 2] >= o[j, 2])))
        for sel_nm, sel in (('all', np.ones(ns, bool)), ('le45km', dist <= 45), ('gt45km', dist > 45)):
            for k, c in enumerate('ENU'):
                v = np.nanmedian(o[sel, k])
                na, ny = np.nanmedian(Nla[:, sel, k], axis=1), np.nanmedian(Nly[:, sel, k], axis=1)
                row = dict(config=name, role=cfg[2], label=lab, variant=var, stations=sel_nm, comp=c, median_mm=v, n_sta=int(np.isfinite(o[sel, k]).sum()),
                           n_null_all=len(na), frac_le_all=float(np.mean(na <= v)), frac_ge_all=float(np.mean(na >= v)), null_sd_all=float(np.nanstd(na)),
                           n_years=len(ny), k_le_years=int(np.sum(ny <= v)), k_ge_years=int(np.sum(ny >= v)),
                           years_values=';'.join(f'{pd.Timestamp(G.mjd2dt(cc[2])).year}:{x:+.2f}' for cc, x in zip(NSy, ny)),
                           rain_api_obs=rc_obs[0], rain_cum_obs=rc_obs[1],
                           n_west=int(np.nansum(o[sel, 0] < 0)) if c == 'E' else np.nan, n_up=int(np.nansum(o[sel, 2] > 0)) if c == 'U' else np.nan)
                for ri, rnm in ((0, 'api'), (1, 'cum')):                        # rain-adjusted null (item 3)
                    ok = np.isfinite(na)
                    b = np.polyfit(rc_all[ok, ri], na[ok], 1)
                    res_n = na - np.polyval(b, rc_all[:, ri]); res_o = v - np.polyval(b, rc_obs[ri]); res_y = ny - np.polyval(b, rc_yrs[:, ri])
                    row.update({f'rain_{rnm}_slope': b[0], f'rain_{rnm}_r': float(np.corrcoef(rc_all[ok, ri], na[ok])[0, 1]),
                                f'rain_{rnm}_pred': float(np.polyval(b, rc_obs[ri])), f'rain_{rnm}_resid': float(res_o),
                                f'rain_{rnm}_frac_le_all': float(np.nanmean(res_n <= res_o)), f'rain_{rnm}_frac_ge_all': float(np.nanmean(res_n >= res_o)),
                                f'rain_{rnm}_k_le_years': int(np.sum(res_y <= res_o)), f'rain_{rnm}_k_ge_years': int(np.sum(res_y >= res_o))})
                if var.startswith('noseas'):                                   # code review fix 2: the all-season null contains the seasonal
                    for kk in list(row):                                         # cycle for noseas -> only the k-of-n-years numbers are quoted
                        if ('_all' in kk or kk.startswith('rain_')) and kk not in ('n_null_all',):
                            row[kk] = np.nan
                net.append(row)
        if var == 'cme':
            continue
        y, s = o.ravel(), sd.ravel()

        def fitall(yv):
            r = {m: A.wls(yv, s, sum((cols[p] for p in parts), [])) for m, (parts, _) in MS.items()}
            r['none'] = (np.array([]), float(np.nansum((yv / s) ** 2)), int(np.isfinite(yv).sum()))
            return r
        F = fitall(y)
        NF = [fitall(n.ravel()) for n in Nl]
        NFy = [fitall(n.ravel()) for n in Nly]
        for m, (parts, base) in MS.items():
            x, chi, n = F[m]
            dchi = F[base][1] - chi
            nd = np.array([nf[base][1] - nf[m][1] for nf in NF])
            ndy = np.array([nf[base][1] - nf[m][1] for nf in NFy])
            pred = (np.column_stack(sum((cols[q] for q in parts), [])) @ x).reshape(ns, 3)
            row = dict(config=name, role=cfg[2], variant=var, null='same-season +-21 d' if NS is NSs else 'all-season', n_null=len(NS), model=m,
                       vs=base, chi2=chi, n=n, dchi2=dchi, p_null=float(np.mean(nd >= dchi)), dchi2_null_p95=float(np.percentile(nd, 95)),
                       k_years_ge=int(np.sum(ndy >= dchi)), n_years=len(ndy),
                       obs_netE=float(np.nanmedian(o[:, 0])), pred_netE=float(np.nanmedian(np.where(np.isfinite(o[:, 0]), pred[:, 0], np.nan))),
                       obs_netU=float(np.nanmedian(o[:, 2])), pred_netU=float(np.nanmedian(np.where(np.isfinite(o[:, 2]), pred[:, 2], np.nan))),
                       params=';'.join(f'{v:.4g}' for v in x))
            i = 0
            for p in parts:
                kk = len(cols[p]); xx = x[i:i + kk]; i += kk                                                   # noqa: E702
                if p == 'load':
                    row['water_mm'] = -xx[0] * 1e3
                if p == 'T':
                    row.update(TE=xx[0], TN=xx[1], TU=xx[2])
                if p in GEO:
                    row[f'{p}_Mw'] = A.mw_slip(float(np.hypot(*xx)), GEO[p]['L'], GEO[p]['W'])
                    row[f'{p}_c1_mm'], row[f'{p}_c2_mm'] = 1e3 * xx[0], 1e3 * xx[1]   # fault: left-lateral, reverse; others: thrust, strike-slip
            fits.append(row)
        if var in ('resid', 'resid+cme'):                                     # synthetic recovery (A.main recipe)
            for k in ('fault', 'deep', 'deepT'):
                geo = GEO[k]
                for base, m in (('T', 'T+' + k), ('none', k)):
                    nd = np.array([nf[base][1] - nf[m][1] for nf in NF]); thr = np.percentile(nd, 95)          # noqa: E702
                    cb = cols['T'] if base == 'T' else []
                    for mw in np.arange(4.8, 6.81, 0.2):
                        slip_m = 10 ** (1.5 * mw + 9.1) / (A.DR.MU * geo['L'] * geo['W'] * 1e6)
                        hit = []
                        for n in Nl[rng.permutation(len(Nl))[:150]]:
                            yy = (n + slip_m * B[k][0]).ravel()                # rake 0 (fault: left-lateral; deep: thrust), as A
                            f1 = A.wls(yy, s, cb)[1] if cb else float(np.nansum((yy / s) ** 2))
                            hit.append(f1 - A.wls(yy, s, cb + cols[k])[1] > thr)
                        det.append(dict(config=name, variant=var, model=m, Mw=round(mw, 1), slip_mm=1e3 * slip_m, p_detect=float(np.mean(hit))))
    return off, net, fits, det


def stage_gnss(nproc):
    with Pool(min(nproc, len(CONFIGS))) as P:
        res = P.map(run_config, list(CONFIGS))
    off, net, fits, det = (pd.DataFrame(sum((r[i] for r in res), [])) for i in range(4))
    off.to_csv(f'{OUT}/gnss_offsets.csv', index=False)
    net.to_csv(f'{OUT}/gnss_network_medians.csv', index=False)
    fits.to_csv(f'{OUT}/gnss_model_fits.csv', index=False)
    det.to_csv(f'{OUT}/gnss_detection.csv', index=False)
    pd.DataFrame([dict(model=k, **g) for k, g in _S['GEO'].items()]).to_csv(f'{OUT}/gnss_source_geometry.csv', index=False)
    report_gnss()


def report_gnss():
    net = pd.read_csv(f'{OUT}/gnss_network_medians.csv'); fits = pd.read_csv(f'{OUT}/gnss_model_fits.csv'); det = pd.read_csv(f'{OUT}/gnss_detection.csv')   # noqa: E702
    print('== network medians, all stations (mm); null: all-season fraction as extreme | k of n years | rain-adjusted (API 60 d)')
    for (w, var), g in net[(net.stations == 'all') & net.variant.isin(['resid', 'resid+cme', 'noseas'])].groupby(['config', 'variant'], sort=False):
        e, nn, u = (g[g.comp == c].iloc[0] for c in 'ENU')
        print(f'  {w:10s} {var:10s} E {e.median_mm:+.2f} (west {e.frac_le_all:.3f}; {e.k_le_years}/{e.n_years} yrs; rain-adj resid {e.rain_api_resid:+.2f} '
              f'frac {e.rain_api_frac_le_all:.3f}, {e.rain_api_k_le_years}/{e.n_years} yrs; {int(e.n_west)}/{e.n_sta} west) '
              f'N {nn.median_mm:+.2f} ({nn.frac_le_all:.2f}/{nn.frac_ge_all:.2f}) U {u.median_mm:+.2f} (up {u.frac_ge_all:.3f}; {u.k_ge_years}/{u.n_years} yrs; '
              f'rain-adj {u.rain_api_resid:+.2f}, frac le {u.rain_api_frac_le_all:.3f} ge {u.rain_api_frac_ge_all:.3f}) | rain cov {e.rain_api_obs:+.0f}')
    print('== models (p = null fraction with delta-chi2 >= obs; k of n years)')
    for (w, var), g in fits[fits.variant.isin(['resid', 'resid+cme'])].groupby(['config', 'variant'], sort=False):
        print(f'  -- {w} {var} ({g.null.iloc[0]}, {g.n_null.iloc[0]} null configurations)')
        for _, r in g.iterrows():
            extra = ' '.join(f'{c} {r[c]:.3g}' for c in g.columns if (c.endswith('_Mw') or c == 'water_mm') and pd.notna(r[c]))
            print(f'     {r.model:30s} vs {r.vs:6s} dchi2 {r.dchi2:7.1f} p {r.p_null:.3f} ({r.k_years_ge}/{r.n_years} yrs) | E pred {r.pred_netE:+.2f} '
                  f'obs {r.obs_netE:+.2f} U pred {r.pred_netU:+.2f} obs {r.obs_netU:+.2f} | {extra}')
    print('== detection thresholds (90 % detected at the null 95th pct)')
    for (w, var, m), g in det.groupby(['config', 'variant', 'model'], sort=False):
        ok = g[g.p_detect >= 0.9]
        print(f'  {w:10s} {var:10s} {m:8s} Mw {ok.Mw.min() if len(ok) else "> 6.8"}  ' + ' '.join(f'{a:.1f}:{b:.2f}' for a, b in zip(g.Mw, g.p_detect)))




# =============================================================================================== areal strain (13 stations)
def stage_areal():
    Gc = pd.read_csv(f'{R}/data/sci/gnss/near_clean.csv.gz')
    Gc = Gc[Gc.sta.isin(AP.STA13)]
    S = pd.read_csv(f'{R}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta').loc[AP.STA13]
    T = pd.read_csv(f'{R}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True) * 1e9
    days = np.arange(mj('2008-01-01'), mj('2021-12-31') + 1)
    cols = [(s, c) for s in AP.STA13 for c in 'enu'] + [(k, 'a') for k in T.columns]
    Y = np.full((len(days), len(cols)), np.nan)
    for j, (s, c) in enumerate(cols):
        if c == 'a':
            x = T[s]; m = np.array([mj(t) for t in x.index])
            ok = (m >= days[0]) & (m <= days[-1]); Y[m[ok] - days[0], j] = x.values[ok]                    # noqa: E702
        else:
            g = Gc[Gc.sta == s]; ok = (g.mjd >= days[0]) & (g.mjd <= days[-1])                              # noqa: E702
            Y[g.mjd[ok].values - days[0], j] = g[c][ok].values
    rows = []
    fault5 = [t[0] for t in AP.FAULT5]
    for name, cfg in CONFIGS.items():
        c0 = cfg_mjd(cfg)
        NSa, _, NSy = null_configs(cfg)
        o = offs(days, Y, c0)
        Nl = np.array([offs(days, Y, c) for c in NSa]); Ny = np.array([offs(days, Y, c) for c in NSy])
        sd = np.nanstd(Nl, 0)
        med = np.nanmedian(Nl, 0)                                            # near_clean / triangles keep the secular trend: use anomalies
        an = o - med
        for j, (it, c) in enumerate(cols):
            rows.append(dict(config=name, role=cfg[2], kind='triangle' if c == 'a' else 'station', item=it, comp=c, raw=o[j], null_median=med[j],
                             val=an[j], sd=sd[j], z=an[j] / sd[j],
                             frac_as_extreme=float(np.nanmean(np.abs(Nl[:, j] - med[j]) >= abs(an[j]))) if np.isfinite(an[j]) else np.nan,
                             k_years_as_extreme=int(np.nansum(np.abs(Ny[:, j] - med[j]) >= abs(an[j]))), n_years=int(np.isfinite(Ny[:, j]).sum()),
                             fault5=it in fault5, dist_fortuna=float(dist_fort(S.lat[it], S.lon[it])) if c != 'a' else np.nan))
    D = pd.DataFrame(rows)
    D.to_csv(f'{OUT}/areal13.csv', index=False)
    print('== 13-station areal strain (nanostrain) and station offsets (mm): value = raw minus the null median (secular trend); z vs all-season null sd; descriptive')
    for w, g in D.groupby('config', sort=False):
        t = g[g.kind == 'triangle']
        print(f'  {w:10s}: triangles |z| >= 2: {int((t.z.abs() >= 2).sum())} of {t.z.notna().sum()}; median {t.val.median():+.0f}; fault-5: '
              + ', '.join(f'{r.item} {r.val:+.0f} (z {r.z:+.1f})' for r in t[t.fault5].itertuples()))
        st = g[(g.kind == 'station') & (g.comp == 'e')]
        print('      P160/P161/P168 E: ' + ', '.join(f'{r.item} {r.val:+.2f} (z {r.z:+.1f})' for r in st[st.item.isin(['P160', 'P161', 'P168'])].itertuples()))


# =============================================================================================== A2: timing
FIT0, FIT1 = '2013-09-01', '2014-03-09'
_BANK = {}


def ramp_bank(n, minlen=5):
    """All (ts, te) day-index pairs and, per model, design and projection matrices:
    flat-ramp-slope [1, r, h] (PRIMARY, pre-specified: free slope after te absorbs the P1 reversal); flat-ramp-flat [1, r]."""
    if n in _BANK:
        return _BANK[n]
    pairs = np.array([(a, b) for a in range(5, n - 10) for b in range(a + minlen, n - 3)])
    tt = np.arange(n)[None, :]
    ts, te = pairs[:, :1], pairs[:, 1:]
    r = np.clip((tt - ts) / (te - ts), 0, 1)
    h = np.clip(tt - te, 0, None) / 30.0
    one = np.ones_like(r)
    X = {'flat-ramp-slope': np.stack([one, r, h], -1), 'flat-ramp-flat': np.stack([one, r], -1)}
    Pm = {k: np.linalg.pinv(x) for k, x in X.items()}
    _BANK[n] = (pairs, X, Pm)
    return _BANK[n]


def fit_bank(y, X, Pm):
    beta = np.einsum('kpn,n->kp', Pm, y)
    rss = ((y[None, :] - np.einsum('knp,kp->kn', X, beta)) ** 2).sum(1)
    i = int(np.argmin(rss))
    return i, beta[i], rss[i]


def _netmed(Y, idx=None):
    y = np.nanmedian(Y if idx is None else Y[:, idx], axis=1)
    if np.isnan(y).any():
        ok = np.isfinite(y)
        y = np.interp(np.arange(len(y)), np.where(ok)[0], y[ok])
    return y


def _boot_worker(args):
    kind, seed, nb, mod = args
    T = _S['timing']
    pairs, X, Pm = ramp_bank(len(T['fitted']))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        if kind == 'station':
            y = _netmed(T['Ywin'], rng.integers(0, T['Ywin'].shape[1], T['Ywin'].shape[1]))
        else:                                                                # moving-block residual bootstrap, 30-d blocks (item 5)
            res = T['res']; n = len(res); bl = 30
            k0 = rng.integers(0, n - bl + 1, int(np.ceil(n / bl)))
            y = T['fitted'] + np.concatenate([res[k:k + bl] for k in k0])[:n]
        i, beta, _ = fit_bank(y, X[mod], Pm[mod])
        out.append((pairs[i, 0], pairs[i, 1], beta[1]))
    return out


def stage_timing(nproc, nboot):
    days, M, V = _S['days'], _S['M'], _S['V']
    dist = dist_fort(M.lat.values, M.lon.values)
    # daily medians for the figure / table
    w = (days >= mj('2013-07-01')) & (days <= mj('2014-06-30'))
    out = {'date': G.mjd2dt(days[w])}
    ref = (days >= mj(REF[0])) & (days <= mj(REF[1]))
    for var in ('resid', 'resid+cme'):
        for sel_nm, sel in (('all', np.ones(len(M), bool)), ('le45km', dist <= 45), ('gt45km', dist > 45)):
            for k, c in enumerate('ENU'):
                Yd = V[var][:, sel, k] - np.nanmean(V[var][ref][:, sel, k], axis=0)        # each station relative to its Sep-Oct mean
                out[f'{var}_{sel_nm}_{c}'] = np.nanmedian(Yd[w], axis=1)
                out[f'{var}_{sel_nm}_{c}_nsta'] = np.isfinite(Yd[w]).sum(1)
    pd.DataFrame(out).to_csv(f'{OUT}/timing_daily_network_median.csv', index=False)
    on_i = (pd.Timestamp(ONSET) - pd.Timestamp(FIT0)).days
    rows, boots, yrows = [], [], []
    for var in ('resid', 'resid+cme'):
        for sel_nm, sel in (('all', np.ones(len(M), bool)), ('le45km', dist <= 45)):
            for k, comp in ((0, 'E'), (2, 'U')):
                wf = (days >= mj(FIT0)) & (days <= mj(FIT1))
                Ywin = V[var][wf][:, sel, k]
                y = _netmed(Ywin); n = len(y)                                                                    # noqa: E702
                pairs, X, Pm = ramp_bank(n)
                t0 = pd.Timestamp(FIT0)
                # other-year null: same calendar span, same fit (item 5)
                yfits = {}
                for yr in range(2008, 2021):
                    a, b = pd.Timestamp(f'{yr}-09-01'), pd.Timestamp(f'{yr + 1}-03-09')
                    if yr == 2013 or bad_span(mj(a) - 6, mj(b) + 5):
                        continue
                    wy = (days >= mj(a)) & (days <= mj(b))
                    if wy.sum() < 150:
                        continue
                    yy = _netmed(V[var][wy][:, sel, k])
                    pr, Xy, Py = ramp_bank(len(yy))
                    yfits[yr] = {m: fit_bank(yy, Xy[m], Py[m]) + (pr,) for m in Xy}
                for mod in X:
                    i, beta, rss = fit_bank(y, X[mod], Pm[mod])
                    fitted = X[mod][i] @ beta
                    _S['timing'] = dict(Ywin=Ywin, res=y - fitted, fitted=fitted)
                    jobs = [(kk, 1000 * s + 7 * len(rows), nboot // nproc + 1, mod) for kk in ('station', 'block30') for s in range(nproc)]
                    with Pool(nproc) as P:
                        res = P.map(_boot_worker, jobs)
                    bs = {kk: np.array(sum((r for (j, *_), r in zip(jobs, res) if j == kk), [])[:nboot]) for kk in ('station', 'block30')}
                    ts, te = pairs[i]
                    amp_y = np.array([yf[mod][1][1] for yf in yfits.values()])
                    D2 = lambda q: str((t0 + pd.Timedelta(days=int(round(q)))).date())                  # noqa: E731
                    row = dict(variant=var, stations=sel_nm, comp=comp, model=mod, primary=(mod == 'flat-ramp-slope'), ts=D2(ts), te=D2(te),
                               amp_mm=beta[1], post_slope_mm_per_30d=beta[2] if len(beta) > 2 else np.nan, rms_mm=float(np.sqrt(rss / n)),
                               n_years=len(amp_y), k_years_amp_as_west=int(np.sum(amp_y <= beta[1])), k_years_amp_as_up=int(np.sum(amp_y >= beta[1])),
                               years_amp=';'.join(f'{yr}:{yf[mod][1][1]:+.2f}({D2(yf[mod][3][yf[mod][0]][0])[5:]}->{D2(yf[mod][3][yf[mod][0]][1])[5:]})'
                                                  for yr, yf in yfits.items()))
                    for kk, b in bs.items():
                        row[f'{kk}_ts_2.5'], row[f'{kk}_ts_97.5'] = (D2(q) for q in np.percentile(b[:, 0], [2.5, 97.5]))
                        row[f'{kk}_te_2.5'], row[f'{kk}_te_97.5'] = (D2(q) for q in np.percentile(b[:, 1], [2.5, 97.5]))
                        row[f'{kk}_P_te_before_onset'] = float(np.mean(b[:, 1] < on_i))
                        row[f'{kk}_P_te_le_onset_plus7'] = float(np.mean(b[:, 1] <= on_i + 7))
                        row[f'{kk}_P_ts_before_onset'] = float(np.mean(b[:, 0] < on_i))
                        row[f'{kk}_amp_2.5'], row[f'{kk}_amp_97.5'] = np.percentile(b[:, 2], [2.5, 97.5])
                        boots += [dict(variant=var, stations=sel_nm, comp=comp, model=mod, boot=kk, ts=int(q[0]), te=int(q[1]), amp=q[2]) for q in b]
                    rows.append(row)
                    print(f'  {var:10s} {sel_nm:6s} {comp} {mod:16s} ramp {row["ts"]} -> {row["te"]} amp {beta[1]:+.2f} mm'
                          + (f' then {beta[2]:+.2f}/30 d' if len(beta) > 2 else '')
                          + f' | te 95 %: stat {row["station_te_2.5"]}..{row["station_te_97.5"]}, blk30 {row["block30_te_2.5"]}..{row["block30_te_97.5"]}'
                          f' P(te<onset) {row["station_P_te_before_onset"]:.2f}/{row["block30_P_te_before_onset"]:.2f}'
                          f' | ts 95 %: {row["station_ts_2.5"]}..{row["station_ts_97.5"]} / {row["block30_ts_2.5"]}..{row["block30_ts_97.5"]}'
                          f' | other years: {row["k_years_amp_as_west"] if comp == "E" else row["k_years_amp_as_up"]} of {len(amp_y)} as large')
    pd.DataFrame(rows).to_csv(f'{OUT}/timing_changepoint.csv', index=False)
    pd.DataFrame(boots).to_csv(f'{OUT}/timing_bootstrap.csv.gz', index=False)


# =============================================================================================== B1: LFE-coda dv/v
NEAR = ['BJES', 'B045', 'KMPB']
MID = ['B046', 'KMR']
QDATES = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
B_PRE, B_P1 = pd.Timestamp('2013-12-09'), pd.Timestamp('2014-02-07')       # bin centres: [11-09, 01-08) and [01-08, 03-09)


def sta_coords():
    st = pd.concat([pd.read_csv(f'{R}/data/stations/{f}', sep='|') for f in ('sta_ncedc.txt', 'sta_iris.txt')])
    st.columns = [c.strip('# ').strip() for c in st.columns]
    st = st[st.Network.isin(['BK', 'NC', 'PB'])].drop_duplicates('Station').set_index('Station')
    return st[['Latitude', 'Longitude']]


def lfe_family_counts():
    """Isolated LFEs per family in the P1 bin [2014-01-08, 2014-03-09) and the fraction after 01-27 (as sci_shelly_bin_stacks.py)."""
    import h5py
    cat = pd.read_csv(f'{R}/data/merged/LFEcat_MTJ_merged_v1v2.csv', usecols=['time_utc', 'source']); cat = cat[cat.source != 'v1_only']   # noqa: E702
    allt = np.sort(pd.to_datetime(cat.time_utc).values.astype('datetime64[ms]').astype(np.int64) / 1e3)
    rows = []
    for F in range(1, 28):
        fn = f'{R}/data/waveforms/fam{F}.h5'
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, 'r') as h:
            t = pd.to_datetime(h['events/time_utc'][:].astype(str))
        te = t.values.astype('datetime64[ms]').astype(np.int64) / 1e3
        iso = (np.searchsorted(allt, te + 5.0, side='right') - np.searchsorted(allt, te - 5.0)) == 1
        ti = t[iso]
        inb = (ti >= '2014-01-08') & (ti < '2014-03-09'); inpre = (ti >= '2013-11-09') & (ti < '2014-01-08')       # noqa: E702
        js = json.load(open(f'{R}/data/locations/fam{F}_3d.json'))
        rows.append(dict(family=F, lat=js['lat'], lon=js['lon'], depth_km=js['depth_km'], dist_swarm_km=float(dist_fort(js['lat'], js['lon'])),
                         n_iso_pre_bin=int(inpre.sum()), n_iso_P1_bin=int(inb.sum()), n_after_onset=int((inb & (ti >= ONSET)).sum()),
                         frac_after_onset=float((inb & (ti >= ONSET)).sum() / max(inb.sum(), 1))))
    return pd.DataFrame(rows)


def stage_lfe():
    st = sta_coords()
    FC = lfe_family_counts()
    FC.to_csv(f'{OUT}/lfe_family_counts_P1bin.csv', index=False)
    print(f'== LFE families: distance to the swarm {FC.dist_swarm_km.min():.0f}-{FC.dist_swarm_km.max():.0f} km, depth {FC.depth_km.min():.0f}-{FC.depth_km.max():.0f} km; '
          f'isolated LFEs in the P1 bin {FC.n_iso_P1_bin.sum()} (after 01-27: {FC.n_after_onset.sum()}, '
          f'{FC.n_after_onset.sum() / max(FC.n_iso_P1_bin.sum(), 1):.2f}); families with >= 10 in the bin: {int((FC.n_iso_P1_bin >= 10).sum())}')
    print(FC.round(2).to_string(index=False))
    # raw per-(family, station) 60-d bins
    rows = []
    for f in sorted(glob.glob(f'{R}/data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_joint_*.csv')):
        F = int(os.path.basename(f).split('shelly')[1][:2]); sta = f.rsplit('_', 1)[1][:-4]
        d = pd.read_csv(f, parse_dates=['date'])[['date', 'dvv_joint_pct', 'err_joint_pct']].dropna()
        d = d[d.err_joint_pct > 0]
        rows.append(d.assign(family=F, sta=sta))
    Dall = pd.concat(rows, ignore_index=True)
    centres = np.array(sorted(Dall.date.unique()))
    # consecutive-bin steps per (family, station)
    St = []
    for (F, sta), d in Dall.groupby(['family', 'sta']):
        d = d.set_index('date').sort_index()
        dd = d.reindex(centres)
        a, b = dd.iloc[:-1], dd.iloc[1:]
        St.append(pd.DataFrame(dict(family=F, sta=sta, c0=centres[:-1], c1=centres[1:], step=b.dvv_joint_pct.values - a.dvv_joint_pct.values,
                                    err=np.hypot(a.err_joint_pct.values, b.err_joint_pct.values))).dropna())
    St = pd.concat(St, ignore_index=True)
    St = St[(St.c1 - St.c0) <= pd.Timedelta(days=61)]                            # adjacent 60-d bins only (no gap, no break bins)
    half = pd.Timedelta(days=30)
    straddle = np.zeros(len(St), bool)
    for q in QDATES:
        straddle |= ((St.c0 - half) <= q) & ((St.c1 + half) >= q)
    St = St[~straddle]
    St['w'] = 1 / St.err ** 2
    agg = St.groupby(['sta', 'c0', 'c1']).apply(lambda g: pd.Series(dict(step=np.sum(g.w * g.step) / g.w.sum(), err=1 / np.sqrt(g.w.sum()),
                                                                         nfam=len(g))), include_groups=False).reset_index()
    agg.to_csv(f'{OUT}/lfe_coda_bin60_steps_station.csv', index=False)
    # same calendar position in other years: the pair whose second centre is nearest to Feb 7 of that year
    out = []
    for sta, g in agg.groupby('sta'):
        tg = g[(g.c0 == B_PRE) & (g.c1 == B_P1)]
        if not len(tg):
            continue
        tg = tg.iloc[0]
        rest = g[~((g.c0 >= pd.Timestamp('2013-06-01')) & (g.c1 <= pd.Timestamp('2014-06-01')))]
        yrs = []
        for yr in range(2008, 2027):
            if yr == 2014:
                continue
            c = pd.Timestamp(f'{yr}-02-07'); gg = rest[(rest.c1 - c).abs() <= pd.Timedelta(days=30)]                # noqa: E702
            if len(gg):
                yrs.append(gg.iloc[np.argmin((gg.c1 - c).abs().values)].step)
        yrs = np.array(yrs)
        sd_all = rest.step.std()
        dist = float(dist_fort(st.Latitude[sta], st.Longitude[sta])) if sta in st.index else np.nan
        out.append(dict(sta=sta, group='near' if sta in NEAR else ('mid' if sta in MID else 'far'), dist_swarm_km=dist, step_pct=tg.step, err_pct=tg.err,
                        nfam=int(tg.nfam), null_sd_all=sd_all, z_all=tg.step / sd_all, frac_le_all=float(np.mean(rest.step <= tg.step)), n_all=len(rest),
                        null_sd_years=float(np.std(yrs)) if len(yrs) > 2 else np.nan, k_le_years=int(np.sum(yrs <= tg.step)), n_years=len(yrs),
                        z_years=tg.step / np.std(yrs) if len(yrs) > 2 else np.nan))
    T = pd.DataFrame(out).sort_values('dist_swarm_km')
    # group: near (err-weighted) and near minus far; null from consecutive pairs present at all near stations
    def grp(df, sel):
        x = df[df.sta.isin(sel)]
        return np.sum(x.step / x.err ** 2) / np.sum(1 / x.err ** 2) if len(x) else np.nan
    gn = []
    farst = list(T[T.group == 'far'].sta)
    for (c0, c1), g in agg.groupby(['c0', 'c1']):
        if c0 >= pd.Timestamp('2013-06-01') and c1 <= pd.Timestamp('2014-06-01'):
            continue
        if g.sta.isin(NEAR).sum() >= 2:
            gn.append((c1, grp(g, NEAR), grp(g, NEAR) - grp(g, farst)))
    gn = np.array([(x[1], x[2]) for x in gn])
    tgt = agg[(agg.c0 == B_PRE) & (agg.c1 == B_P1)]
    vn, vd = grp(tgt, NEAR), grp(tgt, NEAR) - grp(tgt, farst)
    for nm, v, col in (('near_weighted', vn, 0), ('near_minus_far', vd, 1)):
        T = pd.concat([T, pd.DataFrame([dict(sta=nm, group='group', step_pct=v, null_sd_all=np.nanstd(gn[:, col]), z_all=v / np.nanstd(gn[:, col]),
                                             frac_le_all=float(np.nanmean(gn[:, col] <= v)), n_all=int(np.isfinite(gn[:, col]).sum()))])])
    T.to_csv(f'{OUT}/lfe_coda_bin60_P1_step.csv', index=False)
    print('== LFE-coda 60-d bins: step bin 2014-02-07 minus 2013-12-09 (%, + = faster); null all consecutive pairs / other years')
    print(T.round(3).to_string(index=False))
    # per-station bin series (err-weighted over families, each family referenced to its own 2012-2013 mean) for the figure
    Dall['ref'] = Dall.groupby(['family', 'sta']).dvv_joint_pct.transform(lambda s: s[(Dall.loc[s.index, 'date'] >= '2012-06-01') & (Dall.loc[s.index, 'date'] < '2013-11-09')].mean())
    Dr = Dall.dropna(subset=['ref']).assign(v=lambda d: d.dvv_joint_pct - d.ref, w=lambda d: 1 / d.err_joint_pct ** 2)
    Dr = Dr[Dr.sta.isin(NEAR + MID) & Dr.date.between('2012-06-01', '2014-12-31')]
    ser = Dr.groupby(['sta', 'date']).apply(lambda g: pd.Series(dict(dvv=np.sum(g.w * g.v) / g.w.sum(), err=1 / np.sqrt(g.w.sum()), nfam=len(g))),
                                            include_groups=False).reset_index()
    ser.to_csv(f'{OUT}/lfe_coda_bin60_series_near.csv', index=False)
    # unregularised monthly bins (descriptive)
    Bm = pd.read_csv(f'{R}/data/sci/decline/monthly_bins.csv', parse_dates=['month'])
    X = Bm.pivot_table(index='month', columns='chan', values='dvv_pct')
    Xs = X.T.groupby(X.columns.str.split('.').str[1]).mean().T
    stat = Xs - (Xs.shift(1) + Xs.shift(2)) / 2
    okm = [m for m in stat.index if pd.Timestamp('2009-01-01') <= m <= pd.Timestamp('2021-12-01')
           and not pd.date_range(m - pd.DateOffset(months=2), m, freq='MS').isin(QDATES.to_period('M').to_timestamp()).any()
           and not (pd.Timestamp('2013-09-01') <= m <= pd.Timestamp('2014-06-01'))]
    mrows = []
    for s in Xs.columns:
        v = stat.loc['2014-02-01', s]; nl = stat.loc[okm, s].dropna(); ny = stat.loc[[m for m in okm if m.month == 2], s].dropna()   # noqa: E702
        mrows.append(dict(sta=s, dist_swarm_km=float(dist_fort(st.Latitude[s], st.Longitude[s])) if s in st.index else np.nan, feb_minus_decjan_pct=v,
                          null_sd=nl.std(), z=v / nl.std(), frac_le=float(np.mean(nl <= v)) if np.isfinite(v) else np.nan, k_le_feb_years=int(np.sum(ny <= v)), n_feb_years=len(ny)))
    MT = pd.DataFrame(mrows).sort_values('dist_swarm_km')
    MT.to_csv(f'{OUT}/lfe_coda_monthly_feb2014.csv', index=False)
    print('== LFE-coda unregularised monthly bins (descriptive): Feb 2014 minus mean(Dec, Jan)')
    print(MT.head(8).round(3).to_string(index=False))


# =============================================================================================== MF timeline (item 6)
def stage_mf():
    import sci_fortuna_tremor_common as C
    W = pd.read_csv(f'{R}/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')
    hi = W.mf_all >= 30
    run = hi.astype(int).groupby((~hi).cumsum()).cumsum()
    first5 = run[run >= 5].index.min()
    onset_week = first5 - pd.Timedelta(weeks=4)
    pre = W[:onset_week - pd.Timedelta(days=1)]
    print(f'== MF onset: first of >= 5 consecutive weeks with mf_all >= 30 = week of {onset_week.date()}; before it (from 2013-09-02): '
          f'mf_all max {pre.mf_all.max()} (weeks: ' + ', '.join(f'{d.date()} {v}' for d, v in pre.mf_all.nlargest(3).items())
          + f'), median {pre.mf_all.median():.0f}; ratio>=3 max {pre.mf_ratio_ge3.max()}; weeks with mf_all <= 8: {int((pre.mf_all <= 8).sum())} of {len(pre)}')
    cat = C.load_catalog()
    b = cat[cat.x.between(24, 34) & (cat.y.abs() < 6)]
    sw = b[(b.t >= CATSTART) & (b.t < '2014-08-01')]
    h = dict(x=sw.x.median(), y=sw.y.median(), dep=sw.depth.median())
    ev = b[(b.t >= '2013-09-01') & (b.t < CATSTART)].copy()
    ev['dist_from_swarm_centroid_km'] = np.sqrt((ev.x - h['x']) ** 2 + (ev.y - h['y']) ** 2 + (ev.depth - h['dep']) ** 2)
    ev = ev[['t', 'latitude', 'longitude', 'depth', 'mag', 'x', 'y', 'dist_from_swarm_centroid_km']]
    ev.to_csv(f'{OUT}/mf_box_comcat_preswarm.csv', index=False)
    print(f'  swarm centroid (ComCat 03-02..07-31 in the box, n {len(sw)}): x {h["x"]:.1f} y {h["y"]:.1f} km, {h["dep"]:.1f} km deep; '
          f'10-90 % x {sw.x.quantile(.1):.1f}-{sw.x.quantile(.9):.1f}, y {sw.y.quantile(.1):.1f}-{sw.y.quantile(.9):.1f}')
    print('  ComCat events in the box before 03-02:'); print(ev.round(2).to_string(index=False))
    sens = {}                                                                # code review fix 7: how close the onset week is to the threshold
    for thr in range(20, 41, 2):
        hh = W.mf_all >= thr
        rr = hh.astype(int).groupby((~hh).cumsum()).cumsum()
        f5 = rr[rr >= 5].index.min()
        sens[thr] = str((f5 - pd.Timedelta(weeks=4)).date()) if pd.notna(f5) else None
    print('  onset week vs threshold (>= 5 consecutive weeks with mf_all >= thr):', sens)
    print(f'  mf_all in the onset week {int(W.mf_all[onset_week])}; ratio>=3 {int(W.mf_ratio_ge3[onset_week])} (late-Nov week {int(W.mf_ratio_ge3.get(pd.Timestamp("2013-11-25"), -1))})')
    json.dump(dict(onset_week=str(onset_week.date()), mf_all_onset_week=int(W.mf_all[onset_week]), pre_max=int(pre.mf_all.max()), threshold_sensitivity=sens,
                   swarm_centroid=h, note='onset definition set after the data were seen; late-Nov single-week burst does not meet it'),
              open(f'{OUT}/mf_onset.json', 'w'), indent=1, default=float)


# =============================================================================================== figure
def stage_fig():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    D = pd.read_csv(f'{OUT}/timing_daily_network_median.csv', parse_dates=['date']).set_index('date')
    CP = pd.read_csv(f'{OUT}/timing_changepoint.csv')
    NT = pd.read_csv(f'{OUT}/gnss_network_medians.csv')
    LS = pd.read_csv(f'{OUT}/lfe_coda_bin60_series_near.csv', parse_dates=['date'])
    LT = pd.read_csv(f'{OUT}/lfe_coda_bin60_P1_step.csv')
    DT = pd.read_csv(f'{OUT}/gnss_detection.csv')
    t0, t1 = pd.Timestamp('2013-09-01'), pd.Timestamp('2014-04-30')
    rain = rain_daily()[t0:t1]
    _, trem = A.tremor_daily()
    trem = trem[t0:t1]
    sw = pd.read_csv(f'{R}/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')[t0:t1]
    X, sd5 = AP.fault_series()
    fig, ax = plt.subplots(8, 1, figsize=(10.5, 16), sharex=True, gridspec_kw=dict(height_ratios=[0.7, 0.9, 0.6, 1.4, 0.8, 1.2, 1.0, 1.1]))
    ax[0].bar(rain.index, rain.values, width=1, color='#2c7fb8'); ax[0].set_ylabel('rain, Eureka\n(mm/day)')
    ax[0].annotate('no rain 12-27 Jan; first rain 29 Jan (13.7 mm);\n95 mm in 9-15 Feb (= MF peak week)', (pd.Timestamp('2013-11-05'), 40), fontsize=7, color='#2c7fb8')
    ax[1].bar(sw.index + pd.Timedelta(days=3.5), sw.mf_all, width=6.5, color='#cab2d6', label='swarm-location MF detections / week (all)')
    ax[1].bar(sw.index + pd.Timedelta(days=3.5), sw.mf_ratio_ge3, width=6.5, color='#6a3d9a', label='MF, mean CC / threshold >= 3')
    ax[1].plot(sw.index + pd.Timedelta(days=3.5), sw.comcat * 10, 'o', color='#ff7f00', ms=4, label='ComCat events in the box / week (x10)')
    ax[1].set_ylabel('Fortuna swarm\nper week'); ax[1].legend(fontsize=6.5, loc='upper left')
    mb = pd.read_csv(f'{OUT}/mf_box_comcat_preswarm.csv', parse_dates=['t'])
    mn = mb[(mb.t >= '2013-11-25') & (mb.t < '2013-12-02')].nsmallest(1, 'dist_from_swarm_centroid_km').iloc[0]
    ax[1].annotate(f'late-Nov burst coincides with the M{mn.mag:.2f} of {mn.t:%d %b},\n{mn.dist_from_swarm_centroid_km:.1f} km from the swarm centroid',
                   (pd.Timestamp('2013-11-12'), 60), fontsize=6.5)
    ax[2].bar(trem.index, trem.values, width=1, color='#d95f02'); ax[2].set_ylabel('PNSN tremor / day\n(< 41.5 N; ~110 km E)')
    nser = int(NT[(NT.config == 'P1') & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == 'E')].n_sta.iloc[0])
    for k, (comp, lab) in zip((3, 4, 5), (('E', 'east'), ('N', 'north'), ('U', 'up'))):
        lines = ([('resid', 'le45km', 'k', '-', 1.5, 'resid, stations <= 45 km of Fortuna'), ('resid', 'gt45km', 'k', ':', 1.2, 'resid, stations > 45 km')]
                 if comp == 'N' else [('resid+cme', 'all', '#9ecae1', '-', 1.0, 'resid+cme: far-station common mode kept'),
                                      ('resid', 'all', 'k', '-', 1.6, f'resid: common mode removed ({nser} series, 53 sites)')])
        for var, sel, col, ls, lw, lb in lines:
            s = D[f'{var}_{sel}_{comp}'][t0:t1]
            if ls == '-':
                ax[k].plot(s.index, s.values, '-', color=col, lw=0.4, alpha=0.35)
            ax[k].plot(s.index, s.rolling(15, center=True, min_periods=8).mean(), ls, color=col, lw=lw, label=lb + ', 15-d mean')
        ax[k].axhline(0, color='k', lw=0.4); ax[k].set_ylabel(f'GNSS {lab} (mm)\nvs Sep-Oct 2013')
        if comp in 'EU':
            r = CP[(CP.variant == 'resid') & (CP.stations == 'all') & (CP.comp == comp) & (CP.model == 'flat-ramp-slope')].iloc[0]
            tt = pd.date_range(FIT0, FIT1)
            ts, te = pd.Timestamp(r.ts), pd.Timestamp(r.te)
            rr = np.clip((tt - ts).days / max((te - ts).days, 1), 0, 1); hh = np.clip((tt - te).days, 0, None) / 30   # noqa: E702
            base = D[f'resid_all_{comp}'][FIT0:FIT1].values
            y = rr * r.amp_mm + hh * r.post_slope_mm_per_30d
            ax[k].plot(tt, y - np.mean(y) + np.mean(base), color='#e31a1c', lw=1.2, label='ramp fit (resid)')
            ax[k].axvspan(pd.Timestamp(r['block30_te_2.5']), pd.Timestamp(r['block30_te_97.5']), color='#e31a1c', alpha=0.10, lw=0)
            ax[k].axvspan(pd.Timestamp(r['block30_ts_2.5']), pd.Timestamp(r['block30_ts_97.5']), color='#33a02c', alpha=0.10, lw=0)
            ky = r.k_years_amp_as_west if comp == 'E' else r.k_years_amp_as_up
            ax[k].annotate(f'ramp {ts:%d %b} -> {te:%d %b %Y}, {r.amp_mm:+.2f} mm (other years as large: {ky} of {r.n_years});\n'
                           f'green / red = 95 % ramp start / end (30-d block bootstrap); P(end < 27 Jan) {r.block30_P_te_before_onset:.2f}, '
                           f'P(end <= 3 Feb) {r.block30_P_te_le_onset_plus7:.2f}' + (' -> ends before or within the onset week' if comp == 'E' else ''),
                           (0.01, 0.03), xycoords='axes fraction', fontsize=6.5)
        ax[k].legend(fontsize=6, ncol=3, loc='upper left')
    e = NT[(NT.config == 'P1') & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == 'E')].iloc[0]
    u = NT[(NT.config == 'P1') & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == 'U')].iloc[0]
    det = DT[(DT.config == 'P1') & (DT.variant == 'resid') & (DT.model == 'T+fault') & (DT.p_detect >= 0.9)]
    ax[4].annotate(f'P1 vs Sep-Oct (resid): E {e.median_mm:+.2f} mm ({100 * e.frac_le_all:.1f} % of random windows, {e.k_le_years} of {e.n_years} other years; '
                   f'rain-adjusted {e.rain_api_resid:+.2f}) = the Dec-Jan excursion persisting (~2 sigma), not a new P1 signal;\n'
                   f'U {u.median_mm:+.2f} mm (regional, > 45 km). '
                   f'fault-slip detection (T+fault, 90 %): Mw {det.Mw.min() if len(det) else "> 6.8"} for slip completed by 27 Jan, ~Mw 5.8 if spread over P1 '
                   f'(swarm summed ~Mw 3.5).\nNorth offset at <= 45 km: descriptive only', (0.01, 0.04), xycoords='axes fraction', fontsize=6.3)
    for kk, nm, col in AP.FAULT5:
        s = X[kk][t0:t1]
        ax[6].plot(s.index, s.values, color=col, lw=1.1, label=f'{kk} ({nm})')
    ax[6].plot(X['mean'][t0:t1].index, X['mean'][t0:t1].values, 'k', lw=2, label=f'mean (random-date sd {sd5:.0f})')
    ax[6].axhline(0, color='k', lw=0.4); ax[6].set_ylabel('areal strain\n(nanostrain, 30-d)'); ax[6].legend(fontsize=5.8, ncol=3, loc='lower left')
    mcol = {'BJES': '#1b9e77', 'B045': '#d95f02', 'KMPB': '#7570b3', 'B046': '#e7298a', 'KMR': '#66a61e'}
    for s, g in LS.groupby('sta'):
        r = LT[LT.sta == s]
        lab = f'{s} ({r.dist_swarm_km.iloc[0]:.0f} km; P1-bin step {r.step_pct.iloc[0]:+.3f} %, z {r.z_all.iloc[0]:+.1f})' if len(r) else s
        ax[7].errorbar(g.date, g.dvv, yerr=g.err, fmt='o', color=mcol.get(s, 'grey'), ms=4, capsize=2, label=lab)
    gz = LT[LT.sta == 'near_weighted']
    near_used = [s for s in NEAR if s in set(LT.sta)]
    ax[7].axhline(0, color='k', lw=0.4); ax[7].set_ylabel('LFE-coda dv/v (%)\n60-d bins (centres)')
    ax[7].legend(fontsize=6, ncol=2, loc='lower left',
                 title=(f'near ({", ".join(near_used)}) weighted step {gz.step_pct.iloc[0]:+.3f} % (z {gz.z_all.iloc[0]:+.1f}); ' if len(gz) else '')
                 + 'LFE sources 64-77 km S of the swarm', title_fontsize=6)
    for a in ax:
        a.axvspan(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20'), color='#d95f02', alpha=0.07, lw=0)
        a.axvspan(pd.Timestamp('2014-02-25'), pd.Timestamp('2014-03-02'), color='#d95f02', alpha=0.10, lw=0)
        a.axvspan(pd.Timestamp(ONSET), pd.Timestamp('2014-03-01'), color='#6a3d9a', alpha=0.07, lw=0)
        a.axvspan(pd.Timestamp(REF[0]), pd.Timestamp(REF[1]), color='0.5', alpha=0.06, lw=0)
        a.axvline(pd.Timestamp(ONSET), color='#6a3d9a', lw=1.2)
        a.axvline(pd.Timestamp(CATSTART), color='#6a3d9a', ls=':', lw=1)
        a.axvline(pd.Timestamp(M68), color='r', ls='--', lw=1)
        a.grid(alpha=0.25)
    ax[0].set_title('Fortuna 2014 with the new swarm onset 27 Jan (solid purple; purple shade = precursory phase P1 27 Jan-1 Mar; orange shade = '
                    'tremor bursts\n24 Dec-20 Jan and ~25 Feb-2 Mar; grey = Sep-Oct reference; dotted = first catalogued event 2 Mar; red dashed = M6.8 10 Mar).\n'
                    'No ambient-noise dv/v. Code-reviewed 2026-12-03', fontsize=8, loc='left')
    ax[-1].set_xlim(t0, t1); ax[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.tight_layout(); fig.savefig(FIG, dpi=140)
    print('figure', FIG)


# =============================================================================================== main
def summary():
    S = {}
    NT = pd.read_csv(f'{OUT}/gnss_network_medians.csv')
    for c in CONFIGS:
        for comp in 'ENU':
            r = NT[(NT.config == c) & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == comp)].iloc[0]
            S[f'{c}_{comp}_resid_all'] = {k: r[k] for k in ('median_mm', 'frac_le_all', 'frac_ge_all', 'k_le_years', 'k_ge_years', 'n_years',
                                                            'rain_api_resid', 'rain_api_frac_le_all', 'rain_api_frac_ge_all', 'rain_api_k_le_years', 'rain_api_k_ge_years')}
    CP = pd.read_csv(f'{OUT}/timing_changepoint.csv')
    for _, r in CP[CP.primary & (CP.stations == 'all')].iterrows():
        S[f'timing_{r.variant}_{r.comp}'] = dict(ts=r.ts, te=r.te, amp=r.amp_mm, te_95_block30=[r['block30_te_2.5'], r['block30_te_97.5']],
                                                 ts_95_block30=[r['block30_ts_2.5'], r['block30_ts_97.5']],
                                                 P_te_before_onset_block30=r.block30_P_te_before_onset, P_te_before_onset_station=r.station_P_te_before_onset,
                                                 k_years_as_large=int(r.k_years_amp_as_west if r.comp == 'E' else r.k_years_amp_as_up), n_years=int(r.n_years))
    DT = pd.read_csv(f'{OUT}/gnss_detection.csv')
    for c in ('P1', 'DecJan', 'T_old'):
        for m in ('T+fault', 'fault', 'T+deep'):
            g = DT[(DT.config == c) & (DT.variant == 'resid') & (DT.model == m) & (DT.p_detect >= 0.9)]
            S[f'detect90_{c}_{m}_resid'] = float(g.Mw.min()) if len(g) else '>6.8'
    # reportable statements (code review plans/fortuna2014_onset_recheck_code_review.md, items 4-9), numbers from the CSVs
    tE = CP[(CP.variant == 'resid') & (CP.stations == 'all') & (CP.comp == 'E') & CP.primary].iloc[0]
    tF = CP[(CP.variant == 'resid') & (CP.stations == 'all') & (CP.comp == 'E') & (CP.model == 'flat-ramp-flat')].iloc[0]
    p1E, p1U = S['P1_E_resid_all'], S['P1_U_resid_all']
    v60 = {c: NT[(NT.config == 'P1_vs_60d') & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == c)].median_mm.iloc[0] for c in 'ENU'}
    FI = pd.read_csv(f'{OUT}/gnss_model_fits.csv')
    pf = lambda c, m: FI[(FI.config == c) & (FI.variant == 'resid') & (FI.model == m)].iloc[0]                       # noqa: E731
    nser = int(NT[(NT.config == 'P1') & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == 'E')].n_sta.iloc[0])
    MT = pd.read_csv(f'{OUT}/lfe_coda_monthly_feb2014.csv').set_index('sta')
    mo = json.load(open(f'{OUT}/mf_onset.json')) if os.path.exists(f'{OUT}/mf_onset.json') else {}
    S['reportable'] = [
        f"TIMING: relative to the far-station common mode, the median of {nser} GNSS series (53 sites) moved west by {-tE.amp_mm:.2f} mm along a ramp from "
        f"{tE.ts} (95 % {tE['block30_ts_2.5']}..{tE['block30_ts_97.5']}) to {tE.te} (95 % {tE['block30_te_2.5']}..{tE['block30_te_97.5']}); "
        f"{tE.k_years_amp_as_west} of {tE.n_years} other years show a ramp as large on the same calendar span; the ramp ends before the onset week (27 Jan) "
        f"with probability {tE.block30_P_te_before_onset:.2f} and by 3 Feb with {tE.block30_P_te_le_onset_plus7:.2f} -> ends before or within the onset week: "
        f"the motion preceded the precursory swarm phase. A ramp with no free slope after it gives the same answer (end {tF.te}). The ramp start coincides with "
        f"the late-Nov MF burst / M1.88 of 27 Nov (description only).",
        f"P1 OFFSET: during P1 the network stays west of its Sep-Oct position by {-p1E['median_mm']:.2f} mm ({100 * p1E['frac_le_all']:.1f} % of random windows, "
        f"{p1E['k_le_years']} of {p1E['n_years']} other years, p <~ 0.09; rain-adjusted {p1E['rain_api_resid']:+.2f} mm, {100 * p1E['rain_api_frac_le_all']:.1f} %): "
        f"the Dec-Jan excursion persisting at a marginal ~2 sigma level (resid+cme: 20 %, 2/10 years), not a new P1 signal. P1 mean = mean of the preceding "
        f"60 d within {v60['E']:+.2f} mm E / {v60['U']:+.2f} mm U (no new network-median E/U motion). U {p1U['median_mm']:+.2f} mm is regional (> 45 km). "
        f"The partial recovery from the late-January peak coincides with the return of rain (first rain 29 Jan); a load model does not reproduce it as reloading "
        f"(P1 vs 60 d: load alone p {pf('P1_vs_60d', 'load').p_null:.2f}, T+load has the unloading sign).",
        f"FAULT SLIP: no fault- or interface-slip model improves the P1 fit beyond the null (T+fault p {pf('P1', 'T+fault').p_null:.2f}, "
        f"T+deep p {pf('P1', 'T+deep').p_null:.2f}); fault slip of Mw {S['detect90_P1_T+fault_resid']} completed by 27 Jan (~Mw 5.8 if spread over P1) would "
        f"be detected 90 % of the time; the swarm's summed ~Mw 3.5 is far below -> the GNSS null is expected and is a bound.",
        "LOAD PATTERN: through Dec-Mar the offset field (after a uniform translation) is fitted better by a regional surface-load pattern than by chance "
        "(0/10 other years in every window Dec..P1), consistent with the 2013-14 drought; not P1-specific; its amplitude cannot be separated from the translation "
        "(water amplitudes not quotable); it vanishes for noseas / same-season.",
        f"LFE CODA: at the receivers nearest the swarm (B045, KMPB; sources 64-77 km S) no change from Dec-Jan to Feb 2014: monthly bins "
        f"{MT.feb_minus_decjan_pct.get('B045', np.nan):+.2f} % and {MT.feb_minus_decjan_pct.get('KMPB', np.nan):+.2f} % (noise "
        f"{MT.null_sd.get('B045', np.nan):.2f}-{MT.null_sd.get('KMPB', np.nan):.2f} %); bounds regional / near-receiver change to <~ 0.1 %; "
        "the expected swarm-volume signal (<= 0.06 %) is at or below this noise. 60-d raw bins: noise 0.12-0.8 %.",
        f"ONSET: week of 27 Jan = first of >= 5 consecutive weeks with >= 30 swarm-location detections (mf_all {mo.get('mf_all_onset_week', '?')}, 51, 164, ...); "
        f"threshold barely passed (>= 32 moves it to 3 Feb: {mo.get('threshold_sensitivity', {})}); onset definition set after the data were seen; the late-Nov "
        "single-week burst (22; M1.88 5 km from the centroid) does not meet it. The onset falls 2 d before the first rain after a dry spell (none 12-27 Jan) and "
        "the MF peak week (164) coincides with the 95-mm rain week (not tested as a trigger).",
    ]
    S['not_reportable'] = ['north offset at <= 45 km (~36 unplanned looks)', '4/14 areal triangles in P1', "KMPB's 60-d step (4 families)",
                           'water amplitudes', 'any noseas all-season fraction (set to NaN in the CSVs)']
    S['notes'] = ['network medians: 55 series = 53 sites (CME5/CME6 and P327/P793 co-located, kept for consistency with the reviewed test)',
                  'gnss_network_medians.years_values labels = TARGET year; timing_changepoint.years_amp labels = START year of the Sep..Mar span',
                  '0/10 years means p <~ 1/11 ~ 0.09; all-season fractions use overlapping configurations (~13 independent years)']
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--nproc', type=int, default=7)
    ap.add_argument('--nboot', type=int, default=500)
    a = ap.parse_args()
    st = a.stage.split(',')
    run = lambda s: 'all' in st or s in st                                    # noqa: E731
    if run('gnss') or run('timing'):
        setup_gnss()
    if run('mf'):
        stage_mf()
    if run('timing'):
        print('== A2 timing'); stage_timing(min(a.nproc, 8), a.nboot)                                                   # noqa: E702
    if run('gnss'):
        stage_gnss(min(a.nproc, 8))
    if 'gnssreport' in st:
        report_gnss()
    if run('areal'):
        stage_areal()
    if run('lfe'):
        stage_lfe()
    if run('fig'):
        stage_fig()
    if all(os.path.exists(f'{OUT}/{f}') for f in ('gnss_network_medians.csv', 'timing_changepoint.csv', 'gnss_detection.csv')):
        summary()


if __name__ == '__main__':
    main()

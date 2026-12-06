#!/usr/bin/env python3
"""Ferndale fault-wide template-matching catalogue: completeness per station-count regime and tier, annual rates per
cluster for the pre- and post-M6.4 template groups (review A1, A6), and rates per window-count class (code review O7).

Input: data/sci/ferndale_mf/prod_catalog.csv (sci_fd_mf_post.py, final K = 9.5), prod_magcal.json, BASE/scan/prod
(_inj.parquet production injections, _nullcand.parquet, _qc.json), data/sci/ferndale_mf/availability_daily.csv.

Station-count regime of a day = number of fixed stations with data that day in the scan (_qc.json): >= 12, 10-11, <= 9.
Completeness
  injections: production injections of held-out donors (mostly within 0.5 km of a template), magnitude of each injection
    on the catalogue scale M = M_donor + c log10(alpha) (c = the production magnitude slope, code review O9); found = a
    box-template detection at the final K within +-2 s (code review O2/4); logistic fit -> M50, M90 per regime.
  catalogue Mc per regime and tier: maximum-curvature magnitude + 0.2 of the unflagged fault detections (mag_mf).
Clusters (detection location = template + relative location if located, else the template), fault coordinates:
  fortuna         x 22-34 km, |y| <= 4 km, 10-30 km depth (as scripts/hdd_select.py, Fortuna 2014 swarm)
  interseismic    the swarm patch > 4 km south of the plane (scripts/poster_ferndale_fault_slip.in_patch, y < -4 km;
                  'interseismic clusters', user naming 2026-12-01)
  east_end        x > 34 km, |y| <= 6 km, 10-30 km
  m64_rupture     |y| <= 3 km, x -10..22 km, 12-28 km (the 2022 rupture zone west of Fortuna, zone 'on' of the poster)
  above_interface event depth > 2 km above BOTH the Bloch et al. (2023) and Slab2 interface (scripts/sci_above_interface.py)
  (classes can overlap: above_interface is a depth class.)
Annual counts of unflagged fault detections, all tiers and HIGH only, per cluster and template epoch group, also per
template of that group in the cluster.
Output: data/sci/ferndale_mf/completeness_regime.csv, mc_regime_tier.csv, rates_cluster_year.csv, rates_nwin.csv
Usage: python -I scripts/sci_fd_mf_rates.py
"""
import glob
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402

SD = f'{C.BASE}/scan/prod'


def regime(n):
    return np.where(n >= 12, '>=12', np.where(n >= 10, '10-11', '<=9'))


def n_sta_days():
    out = {}
    for f in glob.glob(f'{SD}/*_qc.json'):
        out[os.path.basename(f)[:10]] = len({'.'.join(c.split('.')[:2]) for c in json.load(open(f))['channels']})
    return pd.Series(out)


def logistic(m, y):
    from scipy.optimize import curve_fit
    f = lambda x, m50, w: 1 / (1 + np.exp(-(x - m50) / w))      # noqa: E731
    try:
        p, _ = curve_fit(f, m, y.astype(float), p0=[0.5, 0.2], bounds=([-3, 0.01], [5, 3]))
        return p[0], p[0] + p[1] * np.log(9)
    except Exception:
        return np.nan, np.nan


def mc_maxc(m):
    m = m[np.isfinite(m)]
    if len(m) < 50:
        return np.nan
    h, e = np.histogram(m, np.arange(np.floor(m.min() * 10) / 10, m.max() + 0.1, 0.1))
    return float(e[np.argmax(h)] + 0.05 + 0.2)


def in_patch_xy(lat, lon, z):
    PATCH = (40.50, -124.30, 4.0)
    KXP = 111.195 * np.cos(np.radians(40.6))
    return (np.hypot((np.asarray(lon) - PATCH[1]) * KXP, (np.asarray(lat) - PATCH[0]) * 111.195) <= PATCH[2]) & (z >= 12) & (z <= 26)


def interface(lat, lon):
    import h5py
    from scipy.interpolate import RegularGridInterpolator, griddata
    f = h5py.File(f'{C.ROOT}/data/slab/bloch2023/grids_unmasked/t_depth.nc', 'r')
    lo, la, z = f['lon'][:], f['lat'][:], f['z'][:]
    lo = np.where(lo > 180, lo - 360, lo)
    bl = RegularGridInterpolator((la, lo), np.abs(z), bounds_error=False, fill_value=np.nan)(np.c_[lat, lon])
    S2 = pd.read_csv(f'{C.ROOT}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S2 = S2[S2.lat.between(39.5, 41.8) & (S2.lon - 360).between(-126, -122.5)]
    s2 = griddata(np.c_[S2.lon - 360, S2.lat], -S2.dep, np.c_[lon, lat], method='linear')
    return bl, s2


def main():
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    c = json.load(open(f'{C.OUT}/prod_magcal.json'))['c']
    ns = n_sta_days()
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    grp = {T['tid']: T['group'] for T in tp}
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp])
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    # ---- completeness from production injections
    I = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{SD}/*_inj.parquet'))], ignore_index=True)
    I['M'] = I.donor_mag + c * np.log10(I.alpha)
    I['found_k'] = I.found & (I.ratio * S.K >= kf - 1e-9) & (I.tid.map(grp) == 'box')
    I['n_sta'] = I.day.dt.strftime('%Y-%m-%d').map(ns)
    I['regime'] = regime(I.n_sta)
    I['aftershock'] = I.day.dt.strftime('%Y-%m-%d').isin(['2021-12-20', '2022-12-20', '2022-12-21', '2022-12-28', '2024-12-05', '2024-12-06'])
    rows = []
    for (rg, af), g in I.groupby(['regime', 'aftershock']):
        m50, m90 = logistic(g.M.values, g.found_k.values)
        rows.append(dict(regime=rg, aftershock_day=af, n_inj=len(g), n_days=g.day.nunique(), M50=m50, M90=m90,
                         frac_found_M_gt_1=float(g[g.M > 1].found_k.mean()) if (g.M > 1).any() else np.nan))
    for y, g in I[~I.aftershock].groupby(I.day.dt.year):
        m50, m90 = logistic(g.M.values, g.found_k.values)
        rows.append(dict(regime=f'year {y}', aftershock_day=False, n_inj=len(g), n_days=g.day.nunique(), M50=m50, M90=m90,
                         frac_found_M_gt_1=float(g[g.M > 1].found_k.mean())))
    CR = pd.DataFrame(rows)
    CR.to_csv(f'{C.OUT}/completeness_regime.csv', index=False)
    print('completeness (injections; donors mostly < 0.5 km from a template):')
    print(CR.round(2).to_string())
    # ---- catalogue Mc per regime and tier
    D['n_sta_scan'] = D.time.dt.strftime('%Y-%m-%d').map(ns)
    D['regime'] = regime(D.n_sta_scan.fillna(0))
    F = D[D.fault & ~D.flagged]
    rows = []
    for rg in ('>=12', '10-11', '<=9'):
        for tier in ('HIGH', 'MEDIUM', 'LOW', 'all'):
            g = F[(F.regime == rg) & ((F.tier == tier) if tier != 'all' else True)]
            rows.append(dict(regime=rg, tier=tier, n=len(g), days=int(g.time.dt.date.nunique()), Mc_maxc=mc_maxc(g.mag_mf.values)))
    MC = pd.DataFrame(rows)
    MC.to_csv(f'{C.OUT}/mc_regime_tier.csv', index=False)
    print(MC.round(2).to_string())
    # ---- clusters
    _, ll = C.fault_frame()
    lat, lon = ll(D.x.values, D.y.values)
    D['lat'], D['lon'] = lat, lon
    bl, s2 = interface(lat, lon)
    D['above_interface'] = (D.z - bl < -2) & (D.z - s2 < -2)
    x, y, z = D.x, D.y, D.z
    cl = {'fortuna': x.between(22, 34) & (y.abs() <= 4) & z.between(10, 30),
          'interseismic': in_patch_xy(D.lat, D.lon, D.z) & (y < -4),
          'east_end': (x > 34) & (y.abs() <= 6) & z.between(10, 30),
          'm64_rupture': x.between(-10, 22) & (y.abs() <= 3) & z.between(12, 28),
          'above_interface': D.above_interface}
    U = D[D.fault & ~D.flagged].copy()
    TI['lat'], TI['lon'] = TI.lat, TI.lon
    rows = []
    for name, m in cl.items():
        g = U[m[U.index]]
        # templates of each epoch group whose own location is in the cluster (rate per template)
        tx, ty, tz = TI.x, TI.y, TI.z
        tcl = {'fortuna': tx.between(22, 34) & (ty.abs() <= 4) & tz.between(10, 30),
               'interseismic': in_patch_xy(TI.lat, TI.lon, TI.z) & (ty < -4),
               'east_end': (tx > 34) & (ty.abs() <= 6) & tz.between(10, 30),
               'm64_rupture': tx.between(-10, 22) & (ty.abs() <= 3) & tz.between(12, 28)}.get(name)
        for ep in ('pre', 'post'):
            ntpl = int((tcl & (TI.group == 'box') & (TI.epoch == ep)).sum()) if tcl is not None else np.nan
            h = g[g.tepoch == ep]
            for yv in range(2014, 2027):
                hy = h[h.time.dt.year == yv]
                nsy = ns[[d for d in ns.index if d.startswith(str(yv))]]
                usable = int((nsy >= 10).sum())               # days not flagged low_station_day
                rows.append(dict(cluster=name, template_group=ep, year=yv, n_templates_in_cluster=ntpl, n_all=len(hy),
                                 n_high=int((hy.tier == 'HIGH').sum()), usable_days=usable,
                                 n_m10=int((hy.mag_mf >= 1.0).sum()), n_m13=int((hy.mag_mf >= 1.3).sum()),
                                 m10_per_100_usable_days=100 * int((hy.mag_mf >= 1.0).sum()) / max(usable, 1),
                                 m13_per_100_usable_days=100 * int((hy.mag_mf >= 1.3).sum()) / max(usable, 1),
                                 all_per_100_usable_days=100 * len(hy) / max(usable, 1),
                                 high_per_100_usable_days=100 * int((hy.tier == 'HIGH').sum()) / max(usable, 1),
                                 mean_regime_stations=float(nsy.mean())))
    RC = pd.DataFrame(rows)
    RC.to_csv(f'{C.OUT}/rates_cluster_year.csv', index=False)
    piv = RC.pivot_table(index=['cluster', 'template_group'], columns='year', values='n_all', aggfunc='sum')
    print('annual unflagged fault detections per cluster and template group (all tiers):')
    print(piv.to_string())
    print('usable days (>= 10 stations) per year:', RC.groupby('year').usable_days.first().to_dict())
    # post-production review change 4: all-tier M >= 1.0 / 1.3 rates per 100 usable days, Poisson test 2024-26 vs the
    # reference years (2014-21; Fortuna 2017-21, after the 2014-15 swarm and its decay)
    from scipy.stats import poisson
    tests = []
    for (cl_, ep), g in RC.groupby(['cluster', 'template_group']):
        ref = (2017, 2021) if cl_ == 'fortuna' else (2014, 2021)
        gr = g[g.year.between(*ref)]
        gt = g[g.year.between(2024, 2026)]
        for col in ('n_m10', 'n_m13'):
            rate = gr[col].sum() / max(gr.usable_days.sum(), 1)
            exp = rate * gt.usable_days.sum()
            obs = int(gt[col].sum())
            pv = float(poisson.cdf(obs, exp)) if obs < exp else float(poisson.sf(obs - 1, exp))
            tests.append(dict(cluster=cl_, template_group=ep, cut=col.replace('n_m', 'M>=').replace('10', '1.0').replace('13', '1.3'),
                              ref_years=f'{ref[0]}-{ref[1]}', ref_per_100d=100 * rate, obs_2024_26=obs, exp_2024_26=exp,
                              obs_per_100d=100 * obs / max(gt.usable_days.sum(), 1), p=pv,
                              direction='lower' if obs < exp else 'higher'))
    PT = pd.DataFrame(tests)
    PT.to_csv(f'{C.OUT}/rates_poisson_2024_26.csv', index=False)
    print('all-tier M-cut rates, 2024-26 vs reference (per 100 usable days, Poisson):')
    print(PT.round(4).to_string())
    print('all-tier M >= 1.0 per 100 usable days:')
    print(RC.pivot_table(index=['cluster', 'template_group'], columns='year', values='m10_per_100_usable_days').round(1).to_string())
    print('HIGH tier per 100 usable days:')
    print(RC.pivot_table(index=['cluster', 'template_group'], columns='year', values='high_per_100_usable_days').round(1).to_string())
    print('HIGH tier:')
    print(RC.pivot_table(index=['cluster', 'template_group'], columns='year', values='n_high', aggfunc='sum').to_string())
    # ---- window-count classes (code review O7): real and null detections per nwin class
    real = D[D.fault & ~D.flagged]
    real_cls = pd.cut(real.nwin, [0, 15, 25, 35, 999]).value_counts().sort_index()
    nn = []
    for f in sorted(glob.glob(f'{SD}/*_nullcand.parquet')):
        x = pd.read_parquet(f)
        if len(x) and 'is_det' in x:
            x = x[x.is_det & (x.ratio * S.K >= kf - 1e-9)]
            if len(x):
                x = S.dedupe_fast(x, S.DEDUP)
                nn.append(x[x.tid.map(grp) == 'box'][['time', 'nwin', 'nsta']])
    N = pd.concat(nn, ignore_index=True) if nn else pd.DataFrame(columns=['nwin'])
    ndays_null = sum(1 for f in glob.glob(f'{SD}/*_nullmad.npy') if np.isfinite(np.load(f)[:, 0]).any())
    null_cls = pd.cut(N.nwin, [0, 15, 25, 35, 999]).value_counts().sort_index()
    RW = pd.DataFrame(dict(real=real_cls, null=null_cls)).fillna(0).astype(int)
    RW['null_per_day'] = RW.null / max(ndays_null, 1)
    RW.index = RW.index.astype(str)
    RW.to_csv(f'{C.OUT}/rates_nwin.csv')
    print(f'null days {ndays_null}; real vs null by window count at the peak:')
    print(RW.to_string())


if __name__ == '__main__':
    main()

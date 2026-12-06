#!/usr/bin/env python
"""T3 of plans/ferndale_2014_separation_plan.md (review plans/ferndale_2014_separation_review.md), 2026-12-03.
Question: did interface seismicity and repeating earthquakes on the SOUTH interface near the Ferndale line change rate at the
2014-03-10 offshore M6.8?  More locking (GNSS S5 k6, c_near ~ -4 mm/yr 2014-15) predicts FEWER interface events / repeats after it;
M6.8 postseismic drift predicts no change or a brief increase.  Comparison: north interface, Roy & Jackson onshore patch.

Catalogue: ComCat NC (data/faults/cat/comcat_nc_2008..2026.csv, all magnitudes; same file set as S3 swarm moments) in the az-72.3
fault frame (sci_ffslip_s0_geometry.to_xy = poster_ferndale_fault_slip frame).  The cc hypoDD relocations (run_cc_v2_main) start only
2014-01 and cover only the Ferndale box, so they cannot give a before/after rate; the NCEDC double-difference catalogue
(data/catalogs/ncedc_DD_studybox_2008_2026.txt) gives a relocated-location sensitivity (variant 'ddloc').
Bands: interface = |depth - S0 smoothed Slab2 surface| <= 2 km; south x 0..60, -40 <= y < -3 (y < -3 keeps the on-fault slab events
|y| <= 3 out; variant 'y0' uses y < 0); north x 0..60, 3 < y <= 40; Roy patch 40.25-40.45 N, 123.35-123.05 W, 24-34 km.
Completeness: maximum curvature + 0.2 per band (2010-2020, bootstrap), common Mc = max over the south/north bands (rounded up).
Declustering: Zaliapin & Ben-Zion (2013) nearest-neighbour (b 1, d_f 1.6, epicentral distance) on the whole catalogue above Mc,
threshold from a 2-Gaussian fit to log10 eta.  Swarms: the S3 swarm boxes (s3_swarm_moments.csv: s1 = 2014 Fortuna, s2 = 2015-16)
are removed at ALL times (variant 'swarmwin': only 2014 / 2015-10..2016-12).
Repeaters: the 53 fixed_90 families (>= 3 events) of figures/fd_family_counts.png (scripts/fig_fd_family_counts.py selection);
south = family median y < -3; also non-burst repeats (> 30 d after the family's previous event) and families active per window;
plus band families (fixed_90 >= 2 events, median catalogue position in the south / north interface band, |dz| <= 4 km).
Tests: N_after / N_before in 2 yr | 2 yr and 1 yr | 1 yr windows at 2014-03-10 (and 2016-12-08, 2012-02-13, 2021-12-20 as context);
random-date null test: same statistic at weekly dates 2010-01-01..2021-12-31 excluding +-182 d of every M >= 5.5 within 200 km
of the M6.4 epicentre (ComCat; incl. the tested date).  p_low = fraction of null dates with a ratio <= observed (locking predicts a
decrease); 95 % bounds on the rate ratio: Poisson (Clopper-Pearson, conditional binomial) and null-calibrated (observed log ratio
minus the 2.5/97.5 % spread of the null about its median).
Outputs data/sci/ferndale_slip/s2014_seismic_{mc,tests,null,monthly,yearly,meta}.csv/json (counts only, no event lists);
figures/ffslip_2014_seismic.png.
Usage: nice -n 10 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_ffslip_2014_seismic.py"""
import sys
import ast
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0  # noqa: E402

OUT = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures/ffslip_2014_seismic.png'
T_START, T_END = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-01-01')
DATES = {'2014-03-10': 'M6.8 offshore (main test)', '2016-12-08': 'M6.6 offshore', '2012-02-13': 'M5.6', '2021-12-20': 'Petrolia doublet'}
EPI = (40.525, -124.423)
NULL0, NULL1 = pd.Timestamp('2010-01-01'), pd.Timestamp('2021-12-31')
EXCL_DAYS = 182
BURST_D = 30
ROY = dict(lat=(40.25, 40.45), lon=(-123.35, -123.05), z=(24.0, 34.0))
SWARM_WIN = {'s1': ('2014-01-01', '2015-01-01'), 's2': ('2015-10-01', '2017-01-01')}


# ------------------------------------------------------------------ data
def load_catalogue():
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id'])
                   for f in sorted(glob.glob(f'{R0}/data/faults/cat/comcat_nc_20*.csv'))], ignore_index=True).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time).dt.tz_localize(None)
    C = C[(C.t >= T_START) & (C.t < T_END) & np.isfinite(C.mag)].sort_values('t').reset_index(drop=True)
    # NCEDC DD locations where the event is in the DD catalogue (sensitivity only)
    D = pd.read_csv(f'{R0}/data/catalogs/ncedc_DD_studybox_2008_2026.txt', sep='|')
    D.columns = [c.strip('#').strip() for c in D.columns]
    D['id'] = 'nc' + D.EventID.astype(str)
    D = D.drop_duplicates('id').set_index('id')
    C['dd_lat'] = C.id.map(D.Latitude); C['dd_lon'] = C.id.map(D.Longitude); C['dd_z'] = C.id.map(D['Depth/km'])
    return C


def regional_quakes():
    E = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'mag', 'id'])
                   for f in glob.glob(f'{R0}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id').reset_index(drop=True)
    E['t'] = pd.to_datetime(E.time).dt.tz_localize(None)
    d = np.hypot((E.longitude - EPI[1]) * 111.195 * np.cos(np.radians(EPI[0])), (E.latitude - EPI[0]) * 111.195)
    E = E[(E.mag >= 5.5) & (d <= 200) & (E.t >= '2007-01-01') & (E.t < '2025-01-01')].sort_values('t')
    return E.assign(dist_km=d[E.index].round(1))


def swarm_boxes():
    S = pd.read_csv(f'{OUT}/s3_swarm_moments.csv')
    return {r.patch: ast.literal_eval(r.source.split('box ', 1)[1]) for r in S.itertuples()}


# ------------------------------------------------------------------ completeness and declustering
def mc_maxc(m, dm=0.1):
    m = np.asarray(m)
    if len(m) < 20:
        return np.nan
    b = np.arange(np.floor(m.min() * 10) / 10 - dm / 2, m.max() + dm, dm)
    h, e = np.histogram(m, b)
    return float(e[np.argmax(h)] + dm / 2 + 0.2)


def mc_table(C, bands):
    rows = []; rng = np.random.default_rng(0)
    per = (C.t >= '2010-01-01') & (C.t < '2021-01-01')
    for nm, msk in bands.items():
        m = C.mag[msk & per].values
        boot = [mc_maxc(rng.choice(m, len(m))) for _ in range(500)] if len(m) >= 20 else [np.nan]
        rows.append(dict(band=nm, n_2010_2020=len(m), mc_maxc02=mc_maxc(m), mc_boot_p84=float(np.nanpercentile(boot, 84)),
                         mc_boot_p97p5=float(np.nanpercentile(boot, 97.5))))
    # stationarity: per-year MAXC+0.2 in the region of all bands (x -20..100, y -60..60), all depths
    reg = C.x.between(-20, 100) & C.y.between(-60, 60)
    for y in range(2008, 2026):
        m = C.mag[reg & (C.t.dt.year == y)].values
        rows.append(dict(band=f'region_year_{y}', n_2010_2020=len(m), mc_maxc02=mc_maxc(m)))
    return pd.DataFrame(rows)


def zbz_decluster(C, mc, b=1.0, df=1.6):
    """Zaliapin & Ben-Zion nearest-neighbour proximity; returns (log10 eta per event, threshold, background mask) for events M >= mc"""
    A = C[C.mag >= mc].sort_values('t')
    t = (A.t - T_START).dt.total_seconds().values / (365.25 * 86400)
    ex = (A.longitude.values - EPI[1]) * 111.195 * np.cos(np.radians(EPI[0])); ny = (A.latitude.values - EPI[0]) * 111.195
    mm = A.mag.values; n = len(A); leta = np.full(n, np.inf)
    for j in range(1, n):
        dt = t[j] - t[:j]; ok = dt > 0
        if not ok.any():
            continue
        r = np.maximum(np.hypot(ex[j] - ex[:j], ny[j] - ny[:j]), 0.1)
        eta = np.where(ok, dt * r ** df * 10 ** (-b * mm[:j]), np.inf)
        leta[j] = np.log10(eta.min())
    x = leta[np.isfinite(leta)]
    # two-Gaussian mixture by EM
    mu = np.percentile(x, [20, 80]).astype(float); sd = np.array([x.std(), x.std()]) / 2; w = np.array([0.5, 0.5])
    for _ in range(500):
        p = w * stats.norm.pdf(x[:, None], mu, sd); g = p / p.sum(1, keepdims=True)
        w = g.mean(0); mu = (g * x[:, None]).sum(0) / g.sum(0); sd = np.sqrt((g * (x[:, None] - mu) ** 2).sum(0) / g.sum(0))
    lo, hi = np.argsort(mu); grid = np.linspace(mu[lo], mu[hi], 2001)
    d = w[lo] * stats.norm.pdf(grid, mu[lo], sd[lo]) - w[hi] * stats.norm.pdf(grid, mu[hi], sd[hi])
    thr = float(grid[np.argmax(d < 0)])
    out = pd.Series(leta, index=A.index)
    return out, thr, dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), thr=thr, n=int(n))


# ------------------------------------------------------------------ tests
def counts(tv, fam, d, W, stat):
    """events (stat 'n') or distinct families ('nfam') in [d-W, d) and [d, d+W)"""
    b = (tv >= d - W) & (tv < d); a = (tv >= d) & (tv < d + W)
    if stat == 'nfam':
        return len(np.unique(fam[b])), len(np.unique(fam[a]))
    return int(b.sum()), int(a.sum())


def lratio(nb, na):
    return np.log((na + 0.5) / (nb + 0.5))


def null_dates(quakes):
    ds = pd.date_range(NULL0, NULL1, freq='7D')
    keep = np.ones(len(ds), bool)
    for q in quakes.t:
        keep &= np.abs((ds - q.normalize()).days) > EXCL_DAYS
    return ds[keep]


def run_tests(series, quakes, ndates):
    rows, nulls = [], []
    for sname, (tv, fam, stat) in series.items():
        tv = tv.values.astype('datetime64[ns]'); fam = np.asarray(fam)
        for wyr in (2, 1):
            W = np.timedelta64(int(round(wyr * 365.25)), 'D')
            nl = np.array([lratio(*counts(tv, fam, np.datetime64(d), W, stat)) for d in ndates])
            nulls.append(pd.DataFrame(dict(series=sname, window_yr=wyr, date=ndates, log_ratio=nl)))
            med = np.median(nl); q = np.percentile(nl - med, [2.5, 97.5])
            for ds, lab in DATES.items():
                nb, na = counts(tv, fam, np.datetime64(ds), W, stat); lr = lratio(nb, na)
                n = nb + na
                lo_p = stats.beta.ppf(0.025, na, nb + 1) if na > 0 else 0.0
                hi_p = stats.beta.ppf(0.975, na + 1, nb) if nb > 0 else 1.0
                pbin = stats.binomtest(na, n, 0.5, alternative='less').pvalue if n > 0 else np.nan
                rows.append(dict(series=sname, stat=stat, date=ds, event=lab, window_yr=wyr, n_before=nb, n_after=na,
                                 ratio=na / nb if nb > 0 else np.nan, log_ratio=lr,
                                 p_low=float(np.mean(nl <= lr)), p_high=float(np.mean(nl >= lr)),
                                 null_median_ratio=float(np.exp(med)), null_p2p5=float(np.exp(np.percentile(nl, 2.5))),
                                 null_p97p5=float(np.exp(np.percentile(nl, 97.5))), n_null_dates=len(nl),
                                 n_null_indep=round(len(nl) * 7 / (2 * W.astype(int)), 1),
                                 poisson_ratio_lo95=lo_p / (1 - lo_p), poisson_ratio_hi95=hi_p / (1 - hi_p) if hi_p < 1 else np.inf,
                                 p_poisson_less=pbin,
                                 nullcal_ratio_lo95=float(np.exp(lr - q[1])), nullcal_ratio_hi95=float(np.exp(lr - q[0]))))
    return pd.DataFrame(rows), pd.concat(nulls, ignore_index=True)


# ------------------------------------------------------------------ main
def main():
    C = load_catalogue()
    zf, _ = S0.interface_surface('slab2')
    C['x'], C['y'] = S0.to_xy(C.latitude.values, C.longitude.values)
    C['zs'] = zf(C.x.values, C.y.values); C['dz'] = C.depth - C.zs
    hasdd = C.dd_lat.notna()
    C['xd'], C['yd'] = S0.to_xy(C.dd_lat.fillna(C.latitude).values, C.dd_lon.fillna(C.longitude).values)
    C['dzd'] = C.dd_z.fillna(C.depth) - zf(C.xd.values, C.yd.values)
    SB = swarm_boxes()

    def inbox(x, y, z, b):
        return (x >= b['x'][0]) & (x <= b['x'][1]) & (y >= b['y'][0]) & (y <= b['y'][1]) & (z >= b['z'][0]) & (z <= b['z'][1])

    sw_all = np.zeros(len(C), bool); sw_win = np.zeros(len(C), bool)
    for k, b in SB.items():
        m = inbox(C.x, C.y, C.depth, b); sw_all |= m
        sw_win |= m & (C.t >= SWARM_WIN[k][0]) & (C.t < SWARM_WIN[k][1])
    C['sw_all'] = sw_all; C['sw_win'] = sw_win

    def band(side, x='x', y='y', dz='dz', w=2.0, ycut=3.0):
        xx, yy, d = C[x], C[y], C[dz]
        m = xx.between(0, 60) & (d.abs() <= w)
        return m & ((yy < -ycut) & (yy >= -40) if side == 'S' else (yy > ycut) & (yy <= 40))
    roy = C.latitude.between(*ROY['lat']) & C.longitude.between(*ROY['lon']) & C.depth.between(*ROY['z'])
    B = {'south': band('S'), 'north': band('N'), 'roy': roy,
         'south_y0': band('S', ycut=0.0), 'south_dz4': band('S', w=4.0), 'north_dz4': band('N', w=4.0),
         'south_ddloc': band('S', 'xd', 'yd', 'dzd'),
         'south_box12_30': C.x.between(0, 60) & (C.y < -3) & (C.y > -40) & C.depth.between(12, 30)}

    # completeness
    MC = mc_table(C, {k: B[k] for k in ('south', 'north', 'roy', 'south_dz4', 'north_dz4')})
    mcs = MC.set_index('band').mc_maxc02
    mc = float(np.ceil(max(mcs['south'], mcs['north'], mcs['south_dz4'], mcs['north_dz4']) * 10 - 1e-6) / 10)
    MC.to_csv(f'{OUT}/s2014_seismic_mc.csv', index=False)
    print(MC.round(2).to_string()); print('common Mc', mc)

    leta, thr, zinfo = zbz_decluster(C, mc)
    C['leta'] = leta; C['bg'] = C.leta > thr
    print('ZBZ', zinfo, 'background fraction', round(float(C.bg[C.mag >= mc].mean()), 3))
    # threshold sensitivity
    C['bg_lo'] = C.leta > thr - 0.5; C['bg_hi'] = C.leta > thr + 0.5

    quakes = regional_quakes(); nd = null_dates(quakes)
    print('regional M>=5.5 (exclusion list):', [(str(q.t.date()), q.mag) for q in quakes.itertuples()]); print('null dates', len(nd))

    above = C.mag >= mc
    series = {}

    def add(name, m, stat='n'):
        D = C[m]; series[name] = (D.t, D.id.values, stat)
    for bn in ('south', 'north', 'roy', 'south_y0', 'south_dz4', 'north_dz4', 'south_ddloc', 'south_box12_30'):
        add(f'{bn}_raw', B[bn] & above & ~C.sw_all)
        add(f'{bn}_decl', B[bn] & above & ~C.sw_all & C.bg)
    box = C.x.between(0, 60) & (C.y < -3) & (C.y >= -40)
    for nm, m in (('south_upper', C.dz < -2), ('south_slabtop', (C.dz > 2) & (C.dz <= 6)), ('south_slab', C.dz > 6)):
        add(f'{nm}_decl', box & m & above & ~C.sw_all & C.bg)
    for mm in (2.3, 2.6):
        add(f'south_box12_30_decl_m{mm}', B['south_box12_30'] & (C.mag >= mm) & ~C.sw_all & C.bg)
    add('south_decl_swarmwin', B['south'] & above & ~C.sw_win & C.bg)
    add('south_decl_eta-0.5', B['south'] & above & ~C.sw_all & C.bg_lo)
    add('south_decl_eta+0.5', B['south'] & above & ~C.sw_all & C.bg_hi)
    add('south_decl_mc+0.3', B['south'] & (C.mag >= mc + 0.3) & ~C.sw_all & C.bg)
    add('north_decl_mc+0.3', B['north'] & (C.mag >= mc + 0.3) & ~C.sw_all & C.bg)
    add('south_allmag_raw', B['south'] & ~C.sw_all)
    add('north_allmag_raw', B['north'] & ~C.sw_all)
    add('roy_allmag_raw', B['roy'])

    # repeaters
    K = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv'); K = K[K.fixed_90 >= 0].copy()
    K['t'] = pd.to_datetime(K.Time.astype(str).str[:19])
    Rl = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv').set_index('id')
    K['lat'] = K.EventID.map(Rl.lat).fillna(K.Latitude); K['lon'] = K.EventID.map(Rl.lon).fillna(K.Longitude)
    K['z'] = K.EventID.map(Rl.depth).fillna(K.depth); K['x'], K['y'] = S0.to_xy(K.lat.values, K.lon.values)
    K['xc'], K['yc'] = S0.to_xy(K.Latitude.values, K.Longitude.values); K['dzc'] = K.depth - zf(K.xc.values, K.yc.values)
    K = K.sort_values('t')
    K['burst'] = K.groupby('fixed_90').t.diff().dt.days < BURST_D
    K['sw'] = np.zeros(len(K), bool)
    for b in SB.values():
        K['sw'] |= inbox(K.x, K.y, K.z, b)
    print('repeater events in swarm boxes:', int(K.sw.sum()))
    F = K.groupby('fixed_90').agg(n=('t', 'size'), x=('x', 'median'), y=('y', 'median'), z=('z', 'median'),
                                  xc=('xc', 'median'), yc=('yc', 'median'), dzc=('dzc', 'median'))
    F53 = F[F.x.between(-15, 45) & F.y.between(-10, 8) & F.z.between(12, 28) & (F.n >= 3)]
    side = np.where(F53.y.abs() <= 3, 'on', np.where(F53.y < -3, 'south', 'north'))
    print('53-family set:', len(F53), pd.Series(side).value_counts().to_dict())
    for sd in ('south', 'on', 'north'):
        fams = F53.index[side == sd]; Dw = K[K.fixed_90.isin(fams)]; D = Dw[~Dw.sw]
        series[f'rep53_{sd}_events_withswarms'] = (Dw.t, Dw.fixed_90.values, 'n')
        series[f'rep53_{sd}_events'] = (D.t, D.fixed_90.values, 'n')
        series[f'rep53_{sd}_nonburst'] = (D.t[~D.burst], D.fixed_90.values[~D.burst], 'n')
        series[f'rep53_{sd}_families'] = (D.t, D.fixed_90.values, 'nfam')
    Fb = F[F.n >= 2]
    for sd, ym in (('south', (Fb.yc < -3) & (Fb.yc >= -40)), ('north', (Fb.yc > 3) & (Fb.yc <= 40))):
        fams = Fb.index[Fb.xc.between(0, 60) & ym & (Fb.dzc.abs() <= 4)]; D = K[K.fixed_90.isin(fams) & ~K.sw]
        print(f'band families {sd}: {len(fams)} families, {len(D)} events')
        series[f'repband_{sd}_events'] = (D.t, D.fixed_90.values, 'n')
        series[f'repband_{sd}_families'] = (D.t, D.fixed_90.values, 'nfam')

    T, N = run_tests(series, quakes, nd)
    T.to_csv(f'{OUT}/s2014_seismic_tests.csv', index=False)
    N.to_csv(f'{OUT}/s2014_seismic_null.csv.gz', index=False)
    # monthly / yearly counts
    mon = pd.DataFrame({k: pd.Series(1, index=pd.DatetimeIndex(v[0])).resample('MS').sum() for k, v in series.items() if v[2] == 'n'})
    mon = mon.reindex(pd.date_range(T_START, T_END - pd.Timedelta(days=1), freq='MS')).fillna(0).astype(int)
    mon.index.name = 'month'; mon.to_csv(f'{OUT}/s2014_seismic_monthly.csv')
    yr = mon.groupby(mon.index.year).sum(); yr.index.name = 'year'; yr.to_csv(f'{OUT}/s2014_seismic_yearly.csv')
    meta = dict(mc=mc, zbz=zinfo, null_dates=len(nd), excl_quakes=[(str(q.t), float(q.mag), float(q.dist_km)) for q in quakes.itertuples()],
                swarm_boxes=SB, swarm_windows=SWARM_WIN, roy_box=ROY, n_dd_matched=int(hasdd.sum()), n_cat=len(C),
                families53=len(F53), date='2026-12-03')
    json.dump(meta, open(f'{OUT}/s2014_seismic_meta.json', 'w'), indent=1, default=str)
    pd.set_option('display.width', 250)
    cols = ['series', 'window_yr', 'n_before', 'n_after', 'ratio', 'p_low', 'p_high', 'null_p2p5', 'null_p97p5',
            'poisson_ratio_lo95', 'poisson_ratio_hi95', 'nullcal_ratio_lo95', 'nullcal_ratio_hi95']
    for ds in DATES:
        print('\n===', ds, DATES[ds]); print(T[T.date == ds][cols].round(3).to_string(index=False))
    figure(C, B, above, series, T, N, quakes, SB, zf, mc)


# ------------------------------------------------------------------ figure
def figure(C, B, above, series, T, N, quakes, SB, zf, mc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Polygon
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig = plt.figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.95], hspace=0.45, wspace=0.45)
    t0, t1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2024-01-01')
    COL = dict(south='#0072B2', north='#009E73', roy='#CC79A7', on='#D55E00')

    def lines(ax):
        for ds in DATES:
            ax.axvline(pd.Timestamp(ds), color='#c0392b' if ds == '2014-03-10' else '0.55', lw=1.6 if ds == '2014-03-10' else 0.9, ls='--')
        ax.axvspan(pd.Timestamp('2012-03-10'), pd.Timestamp('2016-03-10'), color='#f4c430', alpha=0.12, lw=0)
        ax.set_xlim(t0, t1); ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    def cum(ax, name, col, lab, ls='-'):
        tv = np.sort(series[name][0].values); tv = tv[(tv >= np.datetime64(t0)) & (tv < np.datetime64(t1))]
        ax.step(np.r_[np.datetime64(t0), tv, np.datetime64(t1)], np.r_[0, np.arange(1, len(tv) + 1), len(tv)], where='post', color=col, ls=ls, lw=1.8, label=lab)

    def tv(name, ds, w):
        r = T[(T.series == name) & (T.date == ds) & (T.window_yr == w)].iloc[0]; return r
    ax = fig.add_subplot(gs[0, 0:2])
    cum(ax, 'south_raw', COL['south'], f'south interface, M≥{mc:.1f}, raw (swarm boxes removed)', ':')
    cum(ax, 'south_decl', COL['south'], 'south, declustered (ZBZ)')
    cum(ax, 'north_raw', COL['north'], 'north interface, raw', ':')
    cum(ax, 'north_decl', COL['north'], 'north, declustered')
    lines(ax); ax.set_ylabel('cumulative count (interface bands)'); ax.legend(fontsize=8.5, loc='upper left')
    ax2 = ax.twinx(); cum(ax2, 'south_box12_30_decl', '0.45', 'south 12-30 km box (mostly slab), declustered (right axis)')
    ax2.set_ylabel('12-30 km box count', color='0.45', fontsize=9); ax2.legend(fontsize=8.5, loc='lower right')
    r = tv('south_decl', '2014-03-10', 2)
    ax.set_title(f'(a) Events ±2 km of Slab2, x 0-60 km (south decl. 2 yr after/before M6.8: {r.n_after}/{r.n_before})', fontsize=10, loc='left')
    ax = fig.add_subplot(gs[0, 2:4])
    cum(ax, 'rep53_south_events', COL['south'], 'repeats, south families (53-family set)')
    cum(ax, 'rep53_south_nonburst', COL['south'], 'south, non-burst repeats (> 30 d)', ':')
    cum(ax, 'rep53_on_events', COL['on'], 'repeats, on-fault families')
    cum(ax, 'repband_north_events', COL['north'], 'repeats, north interface-band families')
    cum(ax, 'roy_raw', COL['roy'], f'Roy & Jackson patch events, M≥{mc:.1f}')
    lines(ax); ax.set_ylabel('cumulative count'); ax.legend(fontsize=8.5, loc='upper left')
    r = tv('rep53_south_events', '2014-03-10', 2)
    ax.set_title(f'(b) Repeats (fixed_90, swarm boxes removed) and Roy patch (south 2 yr: {r.n_after}/{r.n_before})', fontsize=10, loc='left')
    # null distributions for the 2014 test
    pan = [('south_decl', 'south interface ±2 km, decl.'), ('south_box12_30_decl', 'south 12-30 km box, decl.'), ('rep53_south_events', 'south repeats'),
           ('rep53_south_families', 'south families active')]
    for k, (nm, lab) in enumerate(pan):
        ax = fig.add_subplot(gs[1, k])
        for w, c in ((2, '0.35'), (1, '0.75')):
            nl = N[(N.series == nm) & (N.window_yr == w)].log_ratio.values
            ax.hist(np.exp(nl), bins=np.exp(np.linspace(np.log(0.1), np.log(10), 41)), color=c, alpha=0.8, label=f'null, {w} yr | {w} yr')
            r = tv(nm, '2014-03-10', w)
            ax.axvline(np.exp(r.log_ratio), color='#c0392b', lw=2.2 if w == 2 else 1.2, ls='-' if w == 2 else '--')
            ax.text(0.02, 0.95 - 0.1 * (w == 1), f'{w} yr: {r.n_after}/{r.n_before}, p_low {r.p_low:.2f}', transform=ax.transAxes,
                    fontsize=8.5, va='top', color='#c0392b')
        ax.set_xscale('log'); ax.set_xlabel('rate ratio after / before'); ax.set_title(f'({chr(99 + k)}) {lab}', fontsize=10, loc='left')
        if k == 0:
            ax.set_ylabel('null dates (weekly)'); ax.legend(fontsize=7.5, loc='upper right')
    # ratio summary across dates
    ax = fig.add_subplot(gs[2, 0:2])
    sers = [('south_decl', COL['south'], 'south interface decl'), ('north_decl', COL['north'], 'north interface decl'),
            ('south_box12_30_decl', '0.45', 'south 12-30 km box decl'),
            ('rep53_south_events', '#56B4E9', 'south repeats'), ('roy_raw', COL['roy'], 'Roy patch')]
    for i, ds in enumerate(DATES):
        for j, (nm, c, lab) in enumerate(sers):
            r = tv(nm, ds, 2); xp = i + (j - 2) * 0.16
            ax.plot([xp, xp], [r.null_p2p5, r.null_p97p5], color='0.75', lw=6, solid_capstyle='butt')
            ax.errorbar(xp, max(r.ratio, 0.05) if np.isfinite(r.ratio) else 0.05,
                        yerr=[[max(r.ratio, 0.05) - max(r.poisson_ratio_lo95, 0.05)], [min(r.poisson_ratio_hi95, 20) - max(r.ratio, 0.05)]],
                        fmt='o', color=c, ms=6, capsize=2, label=lab if i == 0 else None)
    ax.axhline(1, color='k', lw=0.8); ax.set_yscale('log'); ax.set_ylim(0.05, 20)
    ax.set_xticks(range(len(DATES))); ax.set_xticklabels([f'{d}\n{DATES[d].split(" (")[0]}' for d in DATES], fontsize=9)
    ax.set_ylabel('ratio, 2 yr after / before (0 plotted at 0.05)'); ax.legend(fontsize=8, ncol=4, loc='upper left')
    ax.set_title('(g) Observed ratio (Poisson 95 %) vs random-date null 95 % range (grey bar)', fontsize=10, loc='left')
    # true-scale map
    ax = fig.add_subplot(gs[2, 2:4])
    cst = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    for _, g in cst.groupby('seg'):
        cx, cy = S0.to_xy(g.lat.values, g.lon.values); ax.plot(cx, cy, color='0.5', lw=0.8)
    gx, gy = np.meshgrid(np.arange(-40, 121, 1.0), np.arange(-70, 61, 1.0)); zz = zf(gx, gy)
    cs = ax.contour(gx, gy, zz, levels=[10, 15, 20, 25, 30, 35], colors='0.7', linewidths=0.6); ax.clabel(cs, fmt='%d km', fontsize=7)
    D = C[above]
    ax.plot(D.x, D.y, '.', color='0.85', ms=1.5, zorder=1)
    for bn, c in (('south', COL['south']), ('north', COL['north']), ('roy', COL['roy'])):
        E = C[B[bn] & above]; ax.plot(E.x, E.y, '.', color=c, ms=3, zorder=3)
    for yy0, yy1, c in ((-40, -3, COL['south']), (3, 40, COL['north'])):
        ax.add_patch(Polygon([(0, yy0), (60, yy0), (60, yy1), (0, yy1)], fill=False, ec=c, lw=1.4))
    for k, b in SB.items():
        ax.add_patch(Polygon([(b['x'][0], b['y'][0]), (b['x'][1], b['y'][0]), (b['x'][1], b['y'][1]), (b['x'][0], b['y'][1])],
                             fill=True, fc='#f4c430', alpha=0.4, ec='k', lw=0.6))
        ax.text(b['x'][1] + 1, b['y'][1], {'s1': '2014 Fortuna swarm', 's2': '2015-16 swarm'}[k], fontsize=7)
    rx, ry = S0.to_xy(np.array([ROY['lat'][0], ROY['lat'][0], ROY['lat'][1], ROY['lat'][1]]),
                      np.array([ROY['lon'][0], ROY['lon'][1], ROY['lon'][1], ROY['lon'][0]]))
    ax.add_patch(Polygon(np.c_[rx, ry], fill=False, ec=COL['roy'], lw=1.4)); ax.text(rx.max() + 1, ry.max(), 'Roy & Jackson patch', fontsize=7, color=COL['roy'])
    ax.plot([-20, 45], [0, 0], color='#D55E00', lw=2); ax.text(-20, 1.5, 'Ferndale line (M6.4 fault)', fontsize=7, color='#D55E00')
    qx, qy = S0.to_xy(quakes.latitude.values, quakes.longitude.values)
    ax.plot(qx, qy, '*', color='k', ms=7)
    ax.set_xlim(-40, 120); ax.set_ylim(-70, 60); ax.set_aspect('equal'); ax.set_xlabel('x along strike az 72.3 (km)'); ax.set_ylabel('y (km, + NNW)')
    ax.set_title('(h) Bands, true scale (fault frame): coloured = band events M≥Mc; stars M≥5.5', fontsize=10, loc='left')
    fig.suptitle('T3: interface seismicity and repeating-earthquake rates around the 2014-03-10 M6.8 (yellow = ±2 yr test windows)',
                 fontsize=13, fontweight='bold', y=0.995)
    fig.savefig(FIG, dpi=150, bbox_inches='tight', facecolor='white'); print('saved', FIG)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Quick checks run inline on 2026-12-01/02 (user: 'you are saving all python scripts for everything we do right'), saved here so
every number quoted in the conversation can be reproduced.  Usage: python scripts/checks_2026_12_01_02.py <check> (or 'all').
  shelly_gnss     baseline strains from the Shelly et al. 2024 2-month postseismic GNSS offsets
  shelly_ps       postseismic interface slip (ps_slip_dist_outfile.txt): peak and slip near Fortuna / M6.4 / Petrolia
  post_m7         station motion 2024-12-07..2026-06 minus the 2020-24 trend (GNSS, near_clean)
  fault_tri       GNSS triangles crossed by the 2022 fault line and centroid distances
  p160_2016       station motion Jan-Jun 2016 minus Jun-Dec 2015 (2009-21 trend removed)
  activity        fault-box quake activity per window (ComCat), M>=5 within 100 km
  onfault_q       relocated on-fault quakes per quarter 2014-2022 and M>=4.5 within 60 km (quiet-window choice)
  panel_g_2017    on/off-fault classification of the fault-box events Apr 2017-Sep 2018 (relocated)
  fam_trends      LFE deep (family) terms: trend/error by sign group, location, |z| > 2 count
  sta_means       station-term means before demeaning (LFE separation)
  pgv_2014_2022   status counts and big-event PGV per station from data/sci/pgv_*/pgv_measured.csv"""
import glob
import sys
import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
EPI = (40.525, -124.423)
KX = 111.195 * np.cos(np.radians(40.55))
U74 = np.array([np.sin(np.radians(74)), np.cos(np.radians(74))])


def frame(lat, lon):
    e = (np.asarray(lon) - EPI[1]) * KX; n = (np.asarray(lat) - EPI[0]) * 111.195          # noqa: E702
    return e * U74[0] + n * U74[1], -e * U74[1] + n * U74[0]


def gnss():
    G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
    G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
    return G


def comcat():
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id'])
                   for f in glob.glob(f'{R0}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time.str[:19])
    x, y = frame(C.latitude, C.longitude)
    C['x'], C['y'] = x, y
    C['dfault'] = np.hypot(np.where(x < 0, -x, np.where(x > 32, x - 32, 0)), y)
    return C


def reloc():
    R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv')
    R['t'] = pd.to_datetime(R.time.str[:19])
    R['x'], R['y'] = frame(R.lat, R.lon)
    return R


def shelly_gnss():
    D = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gnss_displacements_122122_022823.txt', sep=r'\s+', header=None, comment='#',
                    names=['lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su', 'name'])
    D = D[(D.lat > 39.9) & (D.lat < 41.0) & (D.lon < -123.5)]
    kx = 111.195 * np.cos(np.radians(40.5)); x = D.lon.values * kx; y = D.lat.values * 111.195   # noqa: E702
    out = []
    for i in range(len(D)):
        for j in range(i + 1, len(D)):
            dx, dy = x[j] - x[i], y[j] - y[i]; L = np.hypot(dx, dy)                               # noqa: E702
            if 5 < L < 40:
                du = np.array([D.de.values[j] - D.de.values[i], D.dn.values[j] - D.dn.values[i]]) / 1e3
                out.append((L, (du @ np.array([dx, dy]) / L) / (L * 1e3), np.hypot(D.se.values[i], D.se.values[j]) / 1e3 / (L * 1e3)))
    O = pd.DataFrame(out, columns=['L', 'strain', 'sig'])
    print(f'{len(O)} baselines: median |strain| {O.strain.abs().median():.1e}, max {O.strain.abs().max():.1e}, '
          f'median 1 sd {O.sig.median():.1e}, > 2 sd: {(O.strain.abs() > 2 * O.sig).sum()}')


def shelly_ps():
    rows = []
    for b in open(f'{R0}/data/faults/ffm/shelly2024/ps_slip_dist_outfile.txt').read().split('>')[1:]:
        ln = b.strip().splitlines(); s = float(ln[0].split('-Z')[1])                                # noqa: E702
        rows.append((s, *np.array([list(map(float, q.split())) for q in ln[1:4]]).mean(0)))
    D = pd.DataFrame(rows, columns=['slip', 'lon', 'lat'])
    print(len(D), 'triangles; peak %.3f m' % D.slip.max())
    kx = 111.195 * np.cos(np.radians(40.5))
    for nm, (la, lo) in {'Fortuna': (40.586, -124.086), 'M6.4': EPI, 'Petrolia': (40.325, -124.287)}.items():
        d = np.hypot((D.lon - lo) * kx, (D.lat - la) * 111.195)
        print(f'  {nm}: max slip within 15 km {D.slip[d < 15].max():.3f} m')


def _trend_resid(x, a0, a1):
    x = x.dropna(); tt = (x.index - pd.Timestamp('2009-01-01')).days.values / 365.25                 # noqa: E702
    m = (x.index >= a0) & (x.index <= a1)
    return x - np.polyval(np.polyfit(tt[m], x.values[m], 1), tt)


def post_m7():
    G = gnss()
    for s in ['P158', 'P159', 'P160', 'P157', 'P161', 'P163', 'P167', 'P166']:
        g = G[G.sta == s].set_index('t').sort_index(); out = []                                      # noqa: E702
        for c in 'enu':
            r = _trend_resid(g[c], '2020-01-01', '2024-11-30')['2024-12-07':'2026-06-30']
            out.append(r.iloc[-60:].median() - r.iloc[:10].median())
        print(f'  {s}: dE {out[0]:+.1f}  dN {out[1]:+.1f}  dU {out[2]:+.1f} mm')


def fault_tri():
    from matplotlib.path import Path
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    T = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', nrows=1, index_col=0).columns
    kx = 111.195 * np.cos(np.radians(40.5)); a = np.radians(74)                                     # noqa: E702
    pts = [(EPI[1] + d * np.sin(a) / kx, EPI[0] + d * np.cos(a) / 111.195) for d in np.linspace(0, 44, 200)]
    u = np.array([np.sin(a), np.cos(a)])
    for k in T:
        v = k.split('-'); P = np.c_[S.lon[v], S.lat[v]]                                              # noqa: E702
        c = np.c_[(S.lon[v] - EPI[1]) * kx, (S.lat[v] - EPI[0]) * 111.195].mean(0)
        t = np.clip(c @ u, 0, 44)
        print(f'  {k:16s} fault inside {Path(P).contains_points(pts).sum() * 44 / 200:5.1f} km, centroid {np.linalg.norm(c - t * u):5.1f} km')


def p160_2016():
    G = gnss()
    for s in ['P159', 'P160', 'P161', 'P167', 'P168', 'P158']:
        g = G[G.sta == s].set_index('t').sort_index(); out = []                                      # noqa: E702
        for c in 'en':
            r = _trend_resid(g[c], '2009-01-01', '2021-11-30')
            out.append(r['2016-01-15':'2016-06-30'].mean() - r['2015-06-01':'2015-12-15'].mean())
        print(f'  {s}: dE {out[0]:+.2f}  dN {out[1]:+.2f} mm')


def activity():
    C = comcat()
    for a, b in [('2018-04-01', '2019-09-30'), ('2013-09-01', '2015-03-01'), ('2015-05-22', '2016-11-22'), ('2022-03-20', '2023-09-20'),
                 ('2009-01-01', '2021-11-30')]:
        q = C[C.t.between(a, b)]; yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25            # noqa: E702
        f = q[(q.dfault <= 5) & q.depth.between(10, 30)]
        print(a, b, 'fault-box /yr', round(len(f) / yrs, 1), 'max M', f.mag.max(), 'M4 within 60 km', len(q[(q.dfault <= 60) & (q.mag >= 4)]),
              'M5 within 100 km', q[(q.dfault <= 100) & (q.mag >= 5)][['time', 'mag']].values.tolist())


def onfault_q():
    R = reloc()
    on = R[(R.y.abs() <= 1) & R.x.between(-5, 37) & R.depth.between(15, 21)]
    print(on[on.t.between('2014-01-01', '2022-12-15')].set_index('t').resample('QS').size().to_string())
    C = comcat(); d = np.hypot((C.longitude + 124.25) * KX, (C.latitude - 40.55) * 111.195)             # noqa: E702
    print(C[(d <= 60) & (C.mag >= 4.5) & C.t.between('2014-01-01', '2022-12-15')][['time', 'mag', 'latitude', 'longitude']].to_string(index=False))


def panel_g_2017():
    C = comcat(); R = reloc()                                                                         # noqa: E702
    S = C[(C.dfault <= 5) & C.depth.between(10, 30) & C.t.between('2017-04-01', '2018-09-30')].copy()
    S['nid'] = S.id.str.replace('nc', '', regex=False)
    S = S.merge(R.assign(nid=R.id.astype(str))[['nid', 'depth', 'y']].rename(columns={'depth': 'zr', 'y': 'yr'}), on='nid', how='left')
    S['class'] = np.where(S.yr.isna(), 'not relocated', np.where(S.yr.abs() > 1, 'off the fault',
                                                                  np.where(S.zr.between(15, 21), 'on the plane', 'under the trace, deeper')))
    print(S[['time', 'mag', 'zr', 'yr', 'class']].round(1).to_string(index=False))


def fam_trends():
    T = pd.read_csv(f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/source_terms.csv', dtype={'fam': str})
    T['z'] = T.trend / T.trend_err; T['g'] = np.sign(T.trend)                                         # noqa: E702
    print(T.groupby('g')[['lon', 'lat', 'depth', 'z']].median().round(3).to_string())
    print('|z| > 2:', (T.z.abs() > 2).sum(), 'of', len(T))


def sta_means():
    R = pd.read_csv(f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/receiver_series.csv',
                    parse_dates=['date']).set_index('date')
    m = R.select_dtypes('number').mean()
    print('station-term means (%): min', round(m.min(), 4), 'max', round(m.max(), 4), 'median abs', round(m.abs().median(), 4))


def pgv_2014_2022():
    for ep in ('2014', '2016', '2022'):
        P = pd.read_csv(f'{R0}/data/sci/pgv_{ep}/pgv_measured.csv')
        print('==', ep); print(P.groupby('sta').status.value_counts().unstack(fill_value=0).to_string())
        print(P[(P.pgv >= 0.5)][['time', 'mag', 'sta', 'band', 'status', 'pgv']].round(2).to_string(index=False))



def fanout_common():
    """(2026-12-03) percentile of F and of the common change C at the three events, vs quiet days (from sci_fanout.py output)"""
    O = pd.read_csv(f'{R0}/data/sci/gnss/fanout_daily.csv', index_col=0, parse_dates=True)
    QK = pd.to_datetime(['2010-01-10', '2010-02-04', '2012-02-13', '2014-03-10', '2015-01-28', '2016-12-08', '2019-06-23', '2020-03-09',
                         '2020-03-18', '2021-07-18', '2021-12-20', '2022-12-20', '2023-01-01', '2024-12-05'])
    far = np.ones(len(O), bool)
    for q in QK:
        far &= ~((O.index > q - pd.Timedelta(days=90)) & (O.index < q + pd.Timedelta(days=90)))
    quiet = far & (O.index >= '2009-01-01') & (O.index <= '2021-11-30')
    qC = O.common[quiet].dropna()
    rng = np.random.default_rng(0); qd = O.index[quiet & O.common.notna().values]                    # noqa: E702
    mins = [O.common[d - pd.Timedelta(days=10):d + pd.Timedelta(days=60)].min() for d in rng.choice(qd, 400)]
    for t, lab in [('2014-03-02', '2014 swarm'), ('2015-12-19', '2015-16 swarm'), ('2022-12-20', '2022 M6.4')]:
        w = O.common[pd.Timestamp(t) - pd.Timedelta(days=10):pd.Timestamp(t) + pd.Timedelta(days=60)]
        print(f'{lab}: min common {w.min():+.2f} on {w.idxmin().date()}; quiet-day fraction below: {(qC <= w.min()).mean():.3f}; '
              f'P(random 70-d window min <= this) = {(np.array(mins) <= w.min()).mean():.2f}')


def p161_petrolia():
    """(2026-12-03) P161 and neighbours: position change across the 2021-12-20 Petrolia doublet in near_clean (steps supposedly removed)
    and in the raw tenv3 (via sci_gnss), mean 30 d after minus 30 d before, and 60-90 d after minus 30 d before"""
    G = gnss()
    T0 = pd.Timestamp('2021-12-20')
    for s in ['P161', 'P159', 'P160', 'P162', 'P168', 'P158']:
        g = G[G.sta == s].set_index('t').sort_index()
        a = g[T0 - pd.Timedelta(days=30):T0 - pd.Timedelta(days=1)][['e', 'n', 'u']].mean()
        b = g[T0 + pd.Timedelta(days=1):T0 + pd.Timedelta(days=30)][['e', 'n', 'u']].mean()
        c = g[T0 + pd.Timedelta(days=60):T0 + pd.Timedelta(days=90)][['e', 'n', 'u']].mean()
        print(f'  {s}: 0-30 d after minus 30 d before  dE {b.e - a.e:+.1f} dN {b.n - a.n:+.1f} dU {b.u - a.u:+.1f} mm;'
              f'  60-90 d after  dE {c.e - a.e:+.1f} dN {c.n - a.n:+.1f} mm')
    sys.path.insert(0, f'{R0}/scripts'); import sci_gnss as SG                                       # noqa: E702,E401
    print('  steps listed for P161 in sci_gnss:', SG.steps_for('P161').tail(6).to_dict('records') if hasattr(SG, 'steps_for') else 'n/a')


def lfe_rate_2016():
    """(2026-12-03, user: 'there was a 2016 lull') LFE catalogue (sci_gnss.CAT) counts per quarter 2013-2019 and the 2016
    repeater lull from sci_creep (between-quake repeat rate per 100 family-years, NOTES 2026-11-29)"""
    sys.path.insert(0, f'{R0}/scripts'); import sci_gnss as SG                                       # noqa: E702,E401
    L = pd.read_csv(SG.CAT, usecols=['%year', 'month', 'day']).rename(columns={'%year': 'year'})
    t = pd.to_datetime(L[['year', 'month', 'day']])
    q = t.value_counts().sort_index().resample('QS').sum()
    print('LFE events per quarter (catalogue used in the GNSS/LFE work):')
    print(q['2013-01-01':'2019-12-31'].to_string())
    y = t.dt.year.value_counts().sort_index()
    print('per year:', y.to_dict())
    C = pd.read_csv(SG.CAT)
    cc = [c for c in C.columns if 'meancc' in c.lower() or c.lower() in ('cc', 'mean_cc')]
    if cc:
        th = C[C[cc[0]] >= 0.13]
        tt = pd.to_datetime(th.rename(columns={'%year': 'year'})[['year', 'month', 'day']])
        print(f'thin catalogue ({cc[0]} >= 0.13) per year:', tt.dt.year.value_counts().sort_index().to_dict())
        fam = [c for c in C.columns if c in ('ID', 'idnum')][:1]
        if fam:
            th2 = th.assign(yr=tt.dt.year.values)
            nf = th2.groupby('yr')[fam[0]].nunique()
            print('families active per year (thin):', nf.to_dict())
            g = th2[th2.yr.between(2013, 2021)].groupby(['yr', fam[0]]).size().unstack(fill_value=0)
            r = g.loc[2016:2020].mean() / g.loc[2013:2015].mean()
            print('per-family ratio 2016-20 / 2013-15: median %.2f, families with ratio < 0.8: %d of %d' % (r.median(), (r < 0.8).sum(), r.notna().sum()))
        print('thin catalogue per quarter 2015-2022:', tt[(tt >= '2015-01-01') & (tt < '2023-01-01')].value_counts().sort_index().resample('QS').sum().to_dict())
        print('median NSta per year (thin):', th.assign(yr=tt.dt.year.values).groupby('yr').NSta.median().to_dict())
        print('median meancc per year (all):', C.assign(yr=t.dt.year.values).groupby('yr').meancc.median().round(3).to_dict())


def lfe_amp_lull():
    """(2026-12-03, user: 'check if LFE got small') LFE S amplitudes (data/sci/moments/event_amplitudes.csv.gz, scripts/sci_moments.py:
    matched-filter S amplitudes, 15 long-running stations, gain-screened) in the lull 2016-2020 vs 2013-2015, per family.
    (1) median log10 A (all QC-good events; PB-only and NC-only separately as a gain check);
    (2) counts above fixed amplitude levels (each family's 2013-15 50th / 80th / 95th percentile): if all levels drop alike, LFEs got
        fewer, not smaller; if the big ones drop more, they got smaller;
    (3) moment-rate proxy: sum of A above the completeness threshold T per year."""
    A = pd.read_csv(f'{R0}/data/sci/moments/event_amplitudes.csv.gz', parse_dates=['time'])
    A = A[~A.qc_bad & np.isfinite(A.A) & (A.A > 0)].copy()
    A['la'] = np.log10(A.A)
    pre = A[A.time.between('2013-01-01', '2015-12-31')]; lul = A[A.time.between('2016-01-01', '2020-12-31')]     # noqa: E702
    rows = []
    for fm in sorted(A.fam.unique()):
        a, b = pre[pre.fam == fm], lul[lul.fam == fm]
        if len(a) < 50 or len(b) < 50:
            continue
        r = dict(fam=fm, n_pre_yr=len(a) / 3, n_lull_yr=len(b) / 5, dlogA=b.la.median() - a.la.median(),
                 dlogA_pb=b.A_pb.pipe(np.log10).median() - a.A_pb.pipe(np.log10).median(),
                 dlogA_nc=b.A_nc.pipe(np.log10).median() - a.A_nc.pipe(np.log10).median())
        for q in (50, 80, 95):
            thr = np.percentile(a.A, q)
            r[f'ratio_above_p{q}'] = ((b.A >= thr).sum() / 5) / ((a.A >= thr).sum() / 3)
        T = a.T_fam.iloc[0]
        r['ratio_aboveT'] = ((b.A >= T).sum() / 5) / ((a.A >= T).sum() / 3)
        r['ratio_moment_aboveT'] = (b.A[b.A >= T].sum() / 5) / (a.A[a.A >= T].sum() / 3)
        rows.append(r)
    R = pd.DataFrame(rows)
    R['ratio_all'] = R.n_lull_yr / R.n_pre_yr
    print(R.round(3).to_string(index=False))
    print('\nmedians over families:')
    print(R.drop(columns=['fam', 'n_pre_yr', 'n_lull_yr']).median().round(3).to_string())
    print('\nnetwork amplitude percentiles (all families pooled, log10 A relative to each family median 2013-15):')
    med = pre.groupby('fam').la.median()
    for nm, d in (('2013-15', pre), ('2016-20', lul), ('2021-25', A[A.time.between('2021-01-01', '2025-12-31')])):
        x = d.la - d.fam.map(med)
        print(f'  {nm}: n/yr {len(d) / (3 if nm == "2013-15" else 5):7.0f}  p50 {x.median():+.3f}  p80 {x.quantile(0.8):+.3f}  p95 {x.quantile(0.95):+.3f}')


def lfe_amp_years():
    """(2026-12-03) per year: all QC-good events, events above each family's completeness threshold T (constant-detection subset of
    sci_moments.py), and noise/SNR proxies (median rel_noise, snr_rms) -> is the 2016-20 lull only in events below T?"""
    A = pd.read_csv(f'{R0}/data/sci/moments/event_amplitudes.csv.gz', parse_dates=['time'])
    A = A[~A.qc_bad & np.isfinite(A.A) & (A.A > 0)]
    A['yr'] = A.time.dt.year
    g = A.groupby('yr')
    out = pd.DataFrame({'n_all': g.size(), 'n_aboveT': g.above_T.sum(), 'frac_aboveT': g.above_T.mean(),
                        'sumA_aboveT': A[A.above_T].groupby('yr').A.sum(), 'med_rel_noise': g.rel_noise.median(), 'med_snr': g.snr_rms.median()})
    print(out.loc[2009:2025].round(3).to_string())


def interface_ns():
    """(2026-12-03, user: 'is the southern interface deeper than the northern interface') Interface depth from Slab2, McCrory 2012 and
    Bloch 2023 (t = top of the low-velocity layer, m = slab Moho) sampled 5 and 10 km north (+y) and south (-y) of the 2022 fault line
    (fault frame of poster_ferndale_fault_slip.py, az 72.3), at along-fault x = 0, 10, 20, 30 km; plus the seismicity top (10th pct)
    and floor (95th pct) of relocated events 3-12 km north vs south of the fault (hypoDD run_main)."""
    import h5py
    from scipy.interpolate import LinearNDInterpolator
    src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); g = {}                       # noqa: E702
    exec(src[:src.index('Ev = pd.read_csv')], g)
    xy = g['xy']

    def mod(lon, lat, z):
        m = (lat > 39.9) & (lat < 41.1) & (lon > -125) & (lon < -123.4) & np.isfinite(z)
        x, y = xy(lat[m], lon[m]); return LinearNDInterpolator(np.c_[x, y], z[m])                  # noqa: E702
    S2 = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'z'])
    M = pd.read_csv(f'{R0}/data/slab/mccrory/DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt')
    F = {'Slab2': mod(S2.lon.values - 360, S2.lat.values, -S2.z.values), 'McCrory': mod(M.Longitude.values, M.Latitude.values, -M.Depth_km.values)}
    for k in 'tm':
        h = h5py.File(f'{R0}/data/slab/bloch2023/grids_masked/{k}_depth_masked.nc', 'r')
        lo, la = np.meshgrid(h['lon'][:], h['lat'][:]); z = np.abs(np.array(h['z'][:], float))        # noqa: E702
        F[f'Bloch_{k}'] = mod(lo.ravel(), la.ravel(), z.ravel())
    rows = []
    for x in (0, 10, 20, 30):
        r = {'x_km': x}
        for nm, f_ in F.items():
            for yy in (10, 5, -5, -10):
                r[f'{nm}_y{yy:+d}'] = float(f_([[x, yy]])[0])
            r[f'{nm}_S-N(5km)'] = r[f'{nm}_y-5'] - r[f'{nm}_y+5']
        rows.append(r)
    T = pd.DataFrame(rows).set_index('x_km')
    print('depth difference south minus north at 5 km either side (km; + = south deeper):')
    print(T[[c for c in T.columns if 'S-N' in c]].round(2).to_string())
    print('\nfull table (km):'); print(T[[c for c in T.columns if 'S-N' not in c]].round(1).T.to_string())
    R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); R['x'], R['y'] = xy(R.lat, R.lon)
    print('\nrelocated seismicity 3-12 km from the fault (x -5..35):')
    for nm, msk in (('north', R.y.between(3, 12)), ('south', R.y.between(-12, -3))):
        q = R[msk & R.x.between(-5, 35)]
        print(f'  {nm}: n {len(q)}, depth 10th pct {q.depth.quantile(0.1):.1f}, median {q.depth.median():.1f}, 95th pct {q.depth.quantile(0.95):.1f} km')


if __name__ == '__main__':
    CH = {k: v for k, v in globals().items() if callable(v) and not k.startswith('_') and k not in ('frame', 'gnss', 'comcat', 'reloc')}
    for k in (CH if (len(sys.argv) < 2 or sys.argv[1] == 'all') else sys.argv[1:]):
        print(f'\n##### {k}'); CH[k]()                                                               # noqa: E702

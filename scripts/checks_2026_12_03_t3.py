"""Quick checks for plan T3 (2014 south-interface seismicity / repeater rates), 2026-12-03.
Usage: nice -n 10 python -I scripts/checks_2026_12_03_t3.py <check>"""
import sys, glob, time
import numpy as np, pandas as pd
R0 = '/home/seismic/LFE'; sys.path.insert(0, f'{R0}/scripts')
chk = sys.argv[1] if len(sys.argv) > 1 else 'explore'

if chk == 'explore':
    t = time.time(); import sci_ffslip_s0_geometry as S0; print('import S0', time.time() - t)
    zf, _ = S0.interface_surface('slab2'); print('surface', time.time() - t)
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'magType', 'id'])
                   for f in sorted(glob.glob(f'{R0}/data/faults/cat/comcat_nc_20*.csv'))], ignore_index=True).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time).dt.tz_localize(None)
    C['x'], C['y'] = S0.to_xy(C.latitude.values, C.longitude.values); C['zs'] = zf(C.x.values, C.y.values); C['dz'] = C.depth - C.zs
    print(C.magType.value_counts().to_dict())
    for nm, m in (('S y<-3', C.x.between(0, 60) & (C.y < -3) & (C.y > -60)), ('S y<0', C.x.between(0, 60) & (C.y < 0) & (C.y > -60)),
                  ('N y>3', C.x.between(0, 60) & (C.y > 3) & (C.y < 60))):
        D = C[m]
        print(nm, 'n', len(D), 'dz quantiles', D.dz.quantile([.1, .25, .5, .75, .9]).round(1).values, 'y range', D.y.min().round(), D.y.max().round())
        for w in (2, 4):
            B = D[D.dz.abs() <= w]
            print(f'  |dz|<={w}', len(B), B.groupby(B.t.dt.year).size().to_dict())
            print('   mag pct', B.mag.quantile([.1, .5]).values, ' M>=1.5/yr', B[B.mag >= 1.5].groupby(B.t.dt.year).size().to_dict())
        print('  depth hist', np.histogram(D.dz, bins=np.arange(-20, 21, 2))[0])
    lat, lon = C.latitude, C.longitude
    for z0, z1 in ((24, 34), (20, 36)):
        m = lat.between(40.25, 40.45) & lon.between(-123.35, -123.05) & C.depth.between(z0, z1)
        print('Roy box', z0, z1, m.sum(), C[m].groupby(C.t.dt.year).size().to_dict(), 'slab z', C[m].zs.median())

if chk == 'boxdrop':
    # is the 2014 drop in the broad south box (x 0-60, y -40..-3, 12-30 km) an interface, slab or detection effect?
    import sci_ffslip_s0_geometry as S0
    zf, _ = S0.interface_surface('slab2')
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id'])
                   for f in sorted(glob.glob(f'{R0}/data/faults/cat/comcat_nc_20*.csv'))], ignore_index=True).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time).dt.tz_localize(None)
    C['x'], C['y'] = S0.to_xy(C.latitude.values, C.longitude.values); C['dz'] = C.depth - zf(C.x.values, C.y.values)
    sw = (C.x.between(23, 35) & C.y.between(-5, 5) & C.depth.between(12, 24)) | (C.x.between(3, 15) & C.y.between(-9, 1) & C.depth.between(10, 25))
    S = C[C.x.between(0, 60) & (C.y < -3) & (C.y > -40) & ~sw]
    d = pd.Timestamp('2014-03-10'); W = pd.Timedelta(days=730)
    for lab, m in (('dz<-2 (upper plate)', S.dz < -2), ('|dz|<=2 interface', S.dz.abs() <= 2), ('2<dz<=6 slab top', S.dz.between(2, 6, 'right')),
                   ('dz>6 slab', S.dz > 6), ('depth 12-30 all', S.depth.between(12, 30))):
        for mc in (1.5, 2.0, 2.3, 2.6):
            D = S[m & (S.mag >= mc)]
            nb = ((D.t >= d - W) & (D.t < d)).sum(); na = ((D.t >= d) & (D.t < d + W)).sum()
            print(f'{lab:22s} M>={mc}: before {nb:3d} after {na:3d} ratio {na / max(nb, 1):.2f}')
    D = S[S.depth.between(12, 30)]
    print('yearly M>=2.0', D[D.mag >= 2].groupby(D.t.dt.year).size().to_dict())
    print('yearly M>=2.5', D[D.mag >= 2.5].groupby(D.t.dt.year).size().to_dict())
    print('half-year M>=2.0', D[D.mag >= 2].groupby(D.t.dt.to_period('6M') if False else (D.t.dt.year + (D.t.dt.month > 6) / 2)).size().loc[2011:2017].to_dict())
    # where in x / y are the before-window events?
    B = D[(D.mag >= 2) & (D.t >= d - W) & (D.t < d)]; A = D[(D.mag >= 2) & (D.t >= d) & (D.t < d + W)]
    print('before x hist', np.histogram(B.x, np.arange(0, 61, 10))[0], 'after', np.histogram(A.x, np.arange(0, 61, 10))[0])
    print('before y hist', np.histogram(B.y, np.arange(-40, -2, 6))[0], 'after', np.histogram(A.y, np.arange(-40, -2, 6))[0])
    print('before months', B.t.dt.to_period('Q').value_counts().sort_index().to_dict())
    N = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s2014_seismic_null.csv.gz')
    n = N[(N.series == 'south_box12_30_decl') & (N.window_yr == 2)]
    print('null south_box12_30_decl 2yr ratio by year of date:', n.assign(y=n.date.str[:4], r=np.exp(n.log_ratio)).groupby('y').r.agg(['min', 'median', 'max', 'size']).round(2).to_dict('index'))

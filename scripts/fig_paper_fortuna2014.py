#!/usr/bin/env python
"""Publication figure: the 2014 Fortuna episode (user 2026-11-30: 'make a high quality publication worthy figure').
Same data and selections as scripts/fig_fortuna2014_combined.py (load() is that script's data part); paperfig style (190 mm, 7 pt,
Okabe-Ito colours, vector PDF + 600 dpi PNG) -> figures/paper/fig_fortuna2014.{pdf,png}.
(a) GPS offset 24 Dec 2013-20 Jan 2014 vs the 60 d before (far-station common mode removed), model drought unloading + broad deep
    slow slip (slab2 interface 40-42 N, 25-45 km), tremor in the window, long-period pairs <= 30 km from the swarm, 2022 Ferndale
    fault (extended), 2014 M6.8.  (b) Ferndale fault zoom: 2014 swarm, 2015-16 swarm, 2022 M6.4 aftershocks (60 d) and USGS slip.
(c) True-scale depth section 40.45-40.65 N with the slab2 top.  (d-j) 2013-09..2015-03: Eureka rain; GPS east/up network medians
    (<= 45 km vs > 45 km from the swarm, common mode removed; thin blue = kept); PNSN tremor (< 41.5 N, E of 124 W); swarm; dv/v
    long-period pairs 0.1-0.2 Hz and single stations 1-3 Hz near vs far (10-d bins, demeaned 2013-09..2014-02).
Data cached in the scratchpad after the first run (--reload to rebuild).
--nomodel (user 2026-12-01): no GPS model arrows/legend in (a), and (i)/(j) from the 30-day backward stacks (1-day step; value at the
    stack's last day) of scripts/dvv_cache.py [pairs panel: short-period IS 0.3-0.6 Hz, 2026-12-01]; no blue 'regional common motion kept' GPS lines in (e)/(f) instead of the 10-day bins/blocks: LP pairs 0.1-0.2 Hz (production selection, stack cc >= 0.3,
    mean over components) and SC 1-3 Hz from the 30-DAY backward stack (near = <= 30 km from the swarm: B045, KMPB, KCT, JCC); fixed sets = entities with >= 70 % of days 2013-09..2015-03 and >= 50 % of the reference
    window; each referenced to its 2013-09-01..2014-02-27 mean; daily median, shown where >= 50 % of the set has a value.
    The map's near-swarm pairs are the same fixed near set. Rain (d) from the Scotia gauge (NOAA GHCN-D USC00048045; file
    data/sci/decline/raw/ghcn_USC00048045.csv, from NCEI by_station, QFLAG-flagged values dropped) instead of Eureka.  -> figures/paper/fig_fortuna2014_nomodel.{pdf,png}.
--areal (user 2026-12-02): panel (a) shows GNSS areal strain on triangles of all near stations (scripts/sci_areal_panel.py) instead of
    the GPS arrows: 2014/2016 = 60 d after the swarm start minus 60 d before; 2022 = strain-rate change 2023-24 vs 2009-21.
    Faded + hatched = |value| < 2 sd of the same measurement on random dates. Output name + '_areal'.
--onset (2026-12-03, --ep 2014 only; onset re-check, reviewed): swarm-start line at the matched-filter onset 2014-01-27; map (a) -> (a1)
    GNSS offsets 1 Dec 2013-26 Jan 2014 and (a2) 27 Jan-1 Mar 2014 (re-check configs DecJan / P1, both vs. Sep-Oct 2013, same arrow
    scale; a1 with areal strain, a2 without: not a reviewed result); new panel (e) daily network-median GNSS east with the 10 other years
    and near-minus-far; quake panel = template-matching detections + ComCat + weekly counts (see onset_maps/onset_gps/onset_quakes).
    Output name fig_fortuna2014_onset_*. The noise dv/v panels are unchanged."""
import glob
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import sci_gnss as G  # noqa: E402
import sci_noise_lp_net as L  # noqa: E402
import sci_fortuna2014_gps as A  # noqa: E402
import paperfig as P  # noqa: E402

FOR = (40.586, -124.086); M68 = (40.829, -125.134); EPI64 = (40.525, -124.423)
T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01')
REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-27'))
SW0, Q68 = pd.Timestamp('2014-03-02'), pd.Timestamp('2014-03-10 05:18')
TREM = [(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20')), (pd.Timestamp('2014-02-25'), pd.Timestamp('2014-03-02'))]
# --ep 2016 (user 2026-12-01: 'the exact figure for the 2015-16 swarm, centred on 2016 Feb 20-25'): same panels and recipes.
EP = sys.argv[sys.argv.index('--ep') + 1] if '--ep' in sys.argv else '2014'
SWR = 5.0                                                     # swarm selection radius (km) around FOR
TXT = dict(sw0='swarm starts', q='M6.8', trem='tremor', maptitle='GPS motion, 24 Dec 2013-20 Jan 2014 (vs. 60 days before)',
           tremmap='deep tremor\n24 Dec-20 Jan', swname='Fortuna swarm', swxy=(-123.78, 40.90), out='fig_fortuna2014')
if EP == '2016':
    FOR = (40.50, -124.30); SWR = 3.0; M68 = None              # 2015-16 swarm (families F2702/F2716), as panel (b)'s 2015-16 selection
    T1, T2 = pd.Timestamp('2015-05-22'), pd.Timestamp('2016-11-22')           # +-9 months around the 2016-02-20..25 main burst
    REF = (pd.Timestamp('2015-05-22'), pd.Timestamp('2015-12-16'))           # before the first burst (2015-12-19)
    SW0, Q68 = pd.Timestamp('2015-12-19'), pd.Timestamp('2016-02-20')
    TREM = [(pd.Timestamp('2015-12-11'), pd.Timestamp('2015-12-28')), (pd.Timestamp('2016-02-09'), pd.Timestamp('2016-02-11'))]  # PNSN daily counts
    TXT = dict(sw0='swarm starts', q='main burst', trem='tremor', maptitle='GPS motion, 11-28 Dec 2015 (vs. 60 days before)',
               tremmap='deep tremor\n11-28 Dec 2015', swname='2015-16 swarm', swxy=(-123.78, 40.90), out='fig_swarm2016')
MAPWIN = TREM[0]                                              # GPS map window (2014, 2016: the tremor episode)
if EP == '2022':                                              # user 2026-12-01: 'do the reproduction for 2022 earthquake too'
    FOR = EPI64; M68 = EPI64; SWR = None                      # near = <= 30 km from the M6.4 epicentre; panel (h) = events <= 5 km off the fault
    T1, T2 = pd.Timestamp('2022-03-20'), pd.Timestamp('2023-09-20')           # +-9 months
    REF = (pd.Timestamp('2022-03-20'), pd.Timestamp('2022-12-15'))
    SW0, Q68 = pd.Timestamp('2022-12-20 10:34'), None
    TREM = [(pd.Timestamp('2022-05-06'), pd.Timestamp('2022-06-02')), (pd.Timestamp('2023-01-09'), pd.Timestamp('2023-02-05'))]  # A.tremor_episodes
    MAPWIN = (pd.Timestamp('2022-11-21'), pd.Timestamp('2022-12-19'))       # no tremor episode in the months before: the 4 weeks before the M6.4
    A.SPAN = (A.mj('2008-01-01'), A.mj('2024-06-30'))          # GPS series beyond the 2021-11-30 default
    TXT = dict(sw0='M6.4', q='', trem='tremor', maptitle='GPS motion, 21 Nov-19 Dec 2022 (vs. 60 days before)',
               tremmap='deep tremor\n21 Nov-19 Dec 2022', swname='2022 M6.4 epicentre', swxy=(-123.78, 40.90), out='fig_ferndale2022',
               qname='2022 M6.4', swpanel='Fault\nquakes (M)')
if EP == '2021':                                              # user 2026-12-03: centred on the 2021-12-20 Petrolia M6.2 doublet
    FOR = EPI64; M68 = None; SWR = None                       # (g) = all quakes in the 5-km fault box
    T1, T2 = pd.Timestamp('2021-07-01'), pd.Timestamp('2022-09-30')
    REF = (pd.Timestamp('2021-07-01'), pd.Timestamp('2021-12-15'))
    SW0, Q68 = pd.Timestamp('2021-12-20 20:10'), None
    TREM = [(SW0, SW0)]
    MAPWIN = (SW0, SW0 + pd.Timedelta(days=59))
    A.SPAN = (A.mj('2008-01-01'), A.mj('2024-06-30'))
    TXT = dict(sw0='M6.2 Petrolia doublet', q='', trem='tremor', maptitle='GPS motion, 20 Dec 2021-17 Feb 2022 (vs. 60 days before)',
               tremmap='deep tremor', swname='quakes in the fault box', swxy=(-123.78, 40.90), out='fig_petrolia2021', qname='',
               swpanel='Quakes in\nfault box (M)', **{'from': 'epicentre'})
QUIET = {'2017': ('2017-06-15', '2018-09-30', '2017-12-31', '15 Jun 2017-Sep 2018'),   # quiet periods on the fault (user 2026-12-02)
         '2020': ('2020-04-15', '2021-07-15', '2020-10-31', '15 Apr 2020-15 Jul 2021'),
         '2022pre': ('2022-03-01', '2022-12-20', '2022-06-30', '1 Mar-19 Dec 2022')}   # up to the M6.4 (user 2026-12-03)
ONFAULT = ('2017', '2020')                                    # (g) = relocated on-fault quakes; others: every quake in the 5-km fault box
if EP in QUIET:                                               # same figure, no event line; (g) = relocated on-fault quakes
    FOR = EPI64; M68 = None; SWR = None
    T1, T2 = pd.Timestamp(QUIET[EP][0]), pd.Timestamp(QUIET[EP][1])
    REF = (T1, pd.Timestamp(QUIET[EP][2]))
    SW0, Q68 = None, None
    TREM = []
    MAPWIN = (T1, T2)
    if T2 > pd.Timestamp('2021-11-30'):
        A.SPAN = (A.mj('2008-01-01'), A.mj('2024-06-30'))      # GPS series beyond the 2021-11-30 default
    TXT = dict(sw0='', q='', trem='tremor', maptitle=f'GPS motion, {QUIET[EP][3]}', tremmap='deep tremor',
               swname=('quakes in the fault box' if EP == '2022pre' else 'quakes on the fault'), swxy=(-123.78, 40.90), out=('fig_ferndale2022_pre' if EP == '2022pre' else f'fig_quiet{EP}'), qname='', swpanel=('Quakes in\nfault box (M)' if EP == '2022pre' else 'Fault\nquakes (M)'), **{'from': 'epicentre'})
TXT.setdefault('qname', '2014 M6.8'); TXT.setdefault('swpanel', 'Swarm\n(M)'); TXT.setdefault('from', 'swarm')
if EP == '2022':
    TXT.update({'from': 'epicentre', 'swname': 'quakes on the fault'})
FORT14 = (40.586, -124.086)
kx = 111.195 * np.cos(np.radians(40.6))
km = lambda la, lo: np.hypot((np.asarray(lo) - FOR[1]) * kx, (np.asarray(la) - FOR[0]) * 111.195)
C_NEAR, C_FAR = '#c0392b', '#555555'


def load():
    # ---------------- data
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
    g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    g = g[g.DATE.between(T1, T2)]
    Mg = pd.read_csv(f'{G.OUT}/station_meta.csv'); Mg = Mg[Mg.set == 'near']
    Rz = pd.read_csv(f'{G.OUT}/near_resid.csv.gz')
    Rz['t'] = G.mjd2dt(Rz.mjd.values); Rz = Rz[Rz.t.between(T1 - pd.Timedelta(days=20), T2 + pd.Timedelta(days=20))]
    Rz['near'] = Rz.sta.map(dict(zip(Mg.sta, km(Mg.lat, Mg.lon) <= 45)))
    gps = {}
    for nm, sel in (('near', True), ('far', False)):
        q = Rz[Rz.near == sel].groupby('t')[['e', 'u']].median()
        q = q.reindex(pd.date_range(q.index.min(), q.index.max())).rolling(15, center=True, min_periods=8).mean()
        gps[nm] = (q, int(Mg[(km(Mg.lat, Mg.lon) <= 45) == sel].shape[0]))
    T, d = A.tremor_daily(); d = d[(d.index >= T1) & (d.index <= T2)]
    lfe = pd.read_csv(G.CAT, usecols=['%year', 'month', 'day']).rename(columns={'%year': 'year'})
    lfe = pd.to_datetime(lfe).value_counts().sort_index(); lfe = lfe[(lfe.index >= T1) & (lfe.index <= T2)]
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time.str[:19])
    if SWR is not None:
        SW = C[(km(C.latitude, C.longitude) <= SWR) & C.depth.between(12, 26) & C.t.between(T1, T2)]
    else:                                                      # 2022: within 5 km of the 32-km M6.4 fault segment (as near_ferndale, 5 km)
        SW = C[near_ferndale(C.latitude.values, C.longitude.values, 5.0) & C.depth.between(10, 30) & C.t.between(T1, T2)]
    # LP dv/v 0.1-0.2 Hz
    E, data = L.load(); sel = L.select(E, '0.1-0.2', 'all', L.COMPS)
    jj = len(L.GRID) + list(L.EVD).index('M6.8_2014')
    nb = len(next(iter(data.values()))['bin10_full_both_dvv']); bt = L.DAY0 + pd.to_timedelta(np.arange(nb) * 10 + 5, 'D')
    ref = (bt >= REF[0]) & (bt <= REF[1]); rows = {}
    for e in sel.itertuples():
        dd = data[(e.pair, e.comp, '0.1-0.2')]
        if not np.isfinite(dd['step30_both'][jj]):
            continue
        v = dd['bin10_full_both_dvv'].astype(float)
        if np.isfinite(v[ref]).sum() >= 5:
            rows.setdefault(e.pair, []).append(v - np.nanmean(v[ref]))
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    P = list(rows); S = np.array([np.nanmean(rows[p], axis=0) for p in P]) * 100
    pa = [p.split('_')[0] for p in P]; pb = [p.split('_')[1] for p in P]
    nr = km((CL.lat[pa].values + CL.lat[pb].values) / 2, (CL.lon[pa].values + CL.lon[pb].values) / 2) <= 30
    # SC 1-3 Hz
    D = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_10day.csv', parse_dates=['t'])
    D = D[(D.combo == 'SC') & (D.band == '1-3Hz') & D.t.between(T1, T2)]
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site')
    sc = {}
    for sta, h in D.groupby('sta'):
        c = sta.split('.')[1]
        s = h.set_index('t').dvv_pct; m = s[REF[0]:REF[1]]
        if m.count() >= 5 and c in SI.index:
            sc[c] = (float(km(SI.lat[c], SI.lon[c])), s - m.mean())
    scn = pd.concat([v[1] for v in sc.values() if v[0] <= 30], axis=1).median(axis=1)
    scf = pd.concat([v[1] for v in sc.values() if v[0] > 30], axis=1).median(axis=1)
    nn_sc, nf_sc = sum(v[0] <= 30 for v in sc.values()), sum(v[0] > 30 for v in sc.values())
    # GPS map: offsets + load + broad deep slip fit (CME removed)
    O = pd.read_csv(f'{R}/data/sci/fortuna2014/gps_offsets.csv'); O = O[O.variant == 'resid'].reset_index(drop=True)
    days, M, V = A.series()
    if EP != '2014':                                              # same offset rule (A.offsets: window mean minus 60-d pre mean), new window
        o_ = A.offsets(days, V['resid'], A.mj(MAPWIN[0]), A.mj(MAPWIN[1]))
        O = pd.DataFrame(dict(sta=M.sta, lon=M.lon, lat=M.lat, dE=o_[:, 0], dN=o_[:, 1], dU=o_[:, 2])).dropna().reset_index(drop=True)
    S2 = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S2['lon'] = np.where(S2.lon > 180, S2.lon - 360, S2.lon); S2['z'] = -S2.dep
    s2 = S2[S2.lat.between(40.0, 42.0) & S2.z.between(25, 45)]
    e_, n_ = A.en(s2.lat.values, s2.lon.values)
    cc, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(e_)), e_, n_]), s2.z.values, rcond=None)
    dip = np.degrees(np.arctan(np.hypot(cc[1], cc[2]))); strike = (np.degrees(np.arctan2(cc[1], cc[2])) - 90) % 360
    la_, lo_ = s2.lat.mean(), s2.lon.mean(); zc = cc[0] + cc[1] * A.en(la_, lo_)[0] + cc[2] * A.en(la_, lo_)[1]
    Lb = 2.0 * 111.195 / max(abs(np.cos(np.radians(strike))), 0.5); Wb = 20.0 / np.sin(np.radians(dip))
    Bb = A.rect_green(M, la_, lo_, zc, strike, dip, Lb, Wb, [90.0, 0.0]); Bl = A.green_load(M)
    o = A.offsets(days, V['resid'], *A.W_DUR)
    NS = A.null_starts(A.W_DUR[1] - A.W_DUR[0])
    sd = np.nanstd(np.array([A.offsets(days, V['resid'], t, t + A.W_DUR[1] - A.W_DUR[0]) for t in NS]), axis=0)
    x, chi, n = A.wls(o.ravel(), sd.ravel(), [Bl.ravel(), Bb[0].ravel(), Bb[1].ravel()])
    pred = x[0] * Bl + x[1] * Bb[0] + x[2] * Bb[1]
    mw = A.mw_slip(float(np.hypot(x[1], x[2])), Lb, Wb)
    print(f'map fit load+broad: water {-x[0] * 1e3:.0f} mm, deep slip Mw {mw:.2f}, chi2 {chi:.1f} (n {n})')
    # GPS with the far-station common mode kept (blue), near/far medians, 15-d
    tt = G.mjd2dt(days); wd = (tt >= T1 - pd.Timedelta(days=20)) & (tt <= T2 + pd.Timedelta(days=20))
    dS = km(M.lat.values, M.lon.values)
    gpsK = {nm: pd.DataFrame({c: np.nanmedian(V['resid+cme'][wd][:, sel, k], axis=1) for k, c in enumerate('enu')}, index=tt[wd])
                 .rolling(15, center=True, min_periods=8).mean() for nm, sel in (('near', dS <= 45), ('far', dS > 45))}
    # P160 (5.6 km from the swarm), CME removed, 10-d medians
    p160 = Rz[Rz.sta == 'P160'].set_index('t')[['e', 'u']].resample('10D').median()
    # Ferndale fault panels
    Cf = C[C.mag >= 1.5].copy()
    F14 = Cf[(np.hypot((Cf.longitude - FORT14[1]) * kx, (Cf.latitude - FORT14[0]) * 111.195) <= 5) & Cf.depth.between(12, 26) & (Cf.t.dt.year == 2014)]
    k16 = np.hypot((Cf.longitude + 124.30) * kx, (Cf.latitude - 40.50) * 111.195) <= 3
    S16 = Cf[k16 & Cf.depth.between(12, 26) & Cf.t.between('2015-12-01', '2016-04-01')]
    A22 = Cf[Cf.t.between('2022-12-20', '2023-02-18') & Cf.latitude.between(40.3, 40.8) & Cf.longitude.between(-125.0, -123.7)]
    BGf = Cf[(Cf.t >= '2008-01-01') & Cf.longitude.between(-125.0, -123.7) & Cf.latitude.between(40.25, 40.85)]
    FF = json.load(open(f'{R}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
    fsl = np.array([q['properties']['slip'] for q in FF]); fxy = np.array([np.mean(np.array(q['geometry']['coordinates'][0]), axis=0) for q in FF])
    fbig = fsl >= 0.25 * fsl.max()
    sl2 = S2[S2.lat.between(40.53, 40.57)].groupby((S2.lon / 0.02).round() * 0.02).z.mean()

    return dict(g=g, gps=gps, T=T, d=d, lfe=lfe, SW=SW, bt=bt, S=S, nr=nr, pa=pa, pb=pb, CL=CL, scn=scn, scf=scf, nn_sc=nn_sc, nf_sc=nf_sc,
                O=O, pred=pred, mw=mw, water=-x[0] * 1e3, gpsK=gpsK, F14=F14, S16=S16, A22=A22, BGf=BGf, fxy=fxy, fbig=fbig, sl2=sl2)


def near_ferndale(lat, lon, dmax=20.0):
    """within 20 km of the 2022 M6.4 fault segment (epicentre, azimuth 74 deg, 32 km); copy of sci_dvv_nearfar_v2.near_ferndale"""
    KX_, U = 111.195 * np.cos(np.radians(40.55)), np.array([np.sin(np.radians(74.0)), np.cos(np.radians(74.0))])
    e = (np.asarray(lon) - EPI64[1]) * KX_; n = (np.asarray(lat) - EPI64[0]) * 111.195
    x = e * U[0] + n * U[1]; y = -e * U[1] + n * U[0]
    return np.hypot(np.where(x < 0, -x, np.where(x > 32.0, x - 32.0, 0.0)), y) <= dmax


def back10():
    """10-day backward-stack near/far series (see --nomodel in the docstring)"""
    import dvv_cache as DC
    w = (DC.idx >= T1) & (DC.idx <= T2); r = (DC.idx >= REF[0]) & (DC.idx <= REF[1]); t = DC.idx[w]
    out = {}
    for meth, band, nst in (('IS', '0.3-0.6', 30), ('SC', '1-3Hz', 30)):   # pairs: short-period 0.3-0.6 Hz (user 2026-12-01; tried LP 0.1-0.2, IS 0.5-1)
          # both 30-day; SC 1-3 Hz, 4 stations <= 30 km (user 2026-12-01; SC 0.5-1 Hz and 10-day tried, dropped)
        X, meta = DC.pairs(DC.load(nst, meth), band, ccmin=0.3 if meth != 'SC' else None)
        ok = (np.isfinite(X[:, w]).mean(1) >= 0.7) & (np.isfinite(X[:, r]).mean(1) >= 0.5)
        X, meta = X[ok], meta[ok].reset_index(drop=True)
        with np.errstate(all='ignore'):
            X = X - np.nanmean(X[:, r], axis=1, keepdims=True)
        # pairs: midpoint <= 30 km from the swarm; SC: <= 20 km from the 2022 Ferndale fault (as sci_dvv_nearfar_v2.near_ferndale;
        # B045, KMPB, KCT; user 2026-12-01 'near (3 stations)')
        near = km(meta.lat.values, meta.lon.values) <= 30      # SC: back to <= 30 km from the swarm, 4 stations (user 2026-12-01)
        ser = {}
        for nm, m in (('near', near), ('far', ~near)):
            Y = X[m][:, w]
            with np.errstate(all='ignore'):
                med = np.nanmedian(Y, axis=0)
            med[np.isfinite(Y).mean(0) < 0.5] = np.nan
            ser[nm] = (pd.Series(med, index=t), int(m.sum()))
        out[meth] = (ser, meta, near, nst)
        print(meth, band, 'near:', list(meta.pair[near]))
    return out


ONSET = '--onset' in sys.argv and EP == '2014'
SWLINE = pd.Timestamp('2014-01-27') if ONSET else SW0              # --onset: swarm-start line at the matched-filter onset
RAMP = (pd.Timestamp('2013-11-23'), pd.Timestamp('2014-01-21'))   # re-check GNSS east ramp (timing_changepoint.csv, resid/all/E)
ONS = f'{R}/data/sci/fortuna2014_onset'


def load_onset():
    """--onset (2026-12-03) data, all from the reviewed onset re-check (scripts/sci_fortuna2014_onset_recheck.py) and the MF scans:
    gpsE = daily network-median GNSS east, 'resid' series of sci_fortuna2014_gps.series() (CME removed, seasonal removed), each
           station relative to its 2013-09-01..10-31 mean (= timing_daily_network_median.csv, extended to Mar 2015); all / <= 45 km /
           > 45 km from the swarm;
    years = same recipe for the re-check's 10 other years (Sep 1 .. Mar 9, the year's own Sep-Oct reference), on 2013-14 dates;
    mf    = swarm-location MF detections as sci_fortuna_tremor_onset.py (swarm-scan fault-box templates at x 24-34 km, |y| < 6 km +
           near-fault low-FI templates, deduplicated +-3 s), cat_match = within +-5 s of a ComCat event (local catalogue, all M)."""
    import sci_fortuna2014_onset_recheck as RC
    import sci_fortuna_tremor_common as TC
    from sci_fortuna_tremor_mf import dedupe
    Mg = pd.read_csv(f'{G.OUT}/station_meta.csv'); Mg = Mg[Mg.set == 'near'].reset_index(drop=True)
    days = np.arange(A.SPAN[0], A.SPAN[1] + 1)
    Rz = pd.read_csv(f'{G.OUT}/near_resid.csv.gz')
    V = np.full((len(days), len(Mg), 3), np.nan)                   # = A.series()['resid'] (the noseas variants are not needed)
    for j, s in enumerate(Mg.sta):
        d = Rz[(Rz.sta == s) & (Rz.mjd >= A.SPAN[0]) & (Rz.mjd <= A.SPAN[1])]
        V[(d.mjd.values - A.SPAN[0]).astype(int), j] = d[['e', 'n', 'u']].values
    dist = RC.dist_fort(Mg.lat.values, Mg.lon.values)

    def netmed(a, b, r0, r1, sel):
        w = (days >= G.dt2mjd(a)) & (days <= G.dt2mjd(b)); r = (days >= G.dt2mjd(r0)) & (days <= G.dt2mjd(r1))
        Yd = V[:, sel, 0] - np.nanmean(V[r][:, sel, 0], axis=0)
        with np.errstate(all='ignore'):
            return pd.Series(np.nanmedian(Yd[w], axis=1), index=G.mjd2dt(days[w]))
    gpsE = pd.DataFrame({nm: netmed('2013-07-01', '2015-04-30', *RC.REF, sel) for nm, sel in
                         (('all', np.ones(len(Mg), bool)), ('near', dist <= 45), ('far', dist > 45))})
    nE = dict(all=len(Mg), near=int((dist <= 45).sum()), far=int((dist > 45).sum()))
    yrs = {}
    for yr in range(2008, 2021):                                    # the re-check's other-year selection (stage_timing)
        a, b = pd.Timestamp(f'{yr}-09-01'), pd.Timestamp(f'{yr + 1}-03-09')
        if yr == 2013 or RC.bad_span(G.dt2mjd(a) - 6, G.dt2mjd(b) + 5):
            continue
        s = netmed(a, b, a, pd.Timestamp(f'{yr}-10-31'), np.ones(len(Mg), bool))
        if s.notna().sum() < 150:
            continue
        s.index = pd.Timestamp('2013-09-01') + (s.index - a)
        yrs[yr] = s
    years = pd.DataFrame(yrs)
    T = pd.read_csv(f'{TC.OUT}/mf_swarm_templates.csv'); TL = pd.read_csv(f'{TC.OUT}/mf_lfe_templates.csv')
    sw_ids = set(T[(T.group == 'fault_box') & T.x.between(24, 34) & (T.y.abs() < 6)].id)
    lf_ids = set(TL[TC.near_fault(TL.x, TL.y, TL.dep)].id)
    S = pd.read_csv(f'{TC.OUT}/mf_swarm_detections.csv'); L = pd.read_csv(f'{TC.OUT}/mf_lfe_detections.csv')
    D = pd.concat([S[S.template.isin(sw_ids)].assign(scan='swarm'), L[L.template.isin(lf_ids)].assign(scan='lowFI')], ignore_index=True)
    D['time'] = pd.to_datetime(D.time)
    D = dedupe(D, 3.0).reset_index(drop=True)
    cat = TC.load_catalog()
    ct = np.sort(cat.t.values.astype('datetime64[ms]').astype(np.int64)); dt_ = D.time.values.astype('datetime64[ms]').astype(np.int64)
    k = np.clip(np.searchsorted(ct, dt_), 1, len(ct) - 1)
    D['cat_match'] = np.minimum(np.abs(dt_ - ct[k - 1]), np.abs(dt_ - ct[k])) <= 5000
    CP = pd.read_csv(f'{ONS}/timing_changepoint.csv')
    cp = CP[(CP.variant == 'resid') & (CP.stations == 'all') & (CP.comp == 'E') & (CP.model == 'flat-ramp-slope')].iloc[0].to_dict()
    A13 = pd.read_csv(f'{ONS}/areal13.csv'); A13 = A13[A13.config == 'DecJan']
    return dict(gpsE=gpsE, nE=nE, years=years, mf=D[['time', 'mag', 'ratio', 'scan', 'cat_match']], cp=cp, A13=A13)


CACHE = f'/tmp/claude-39217/-home-seismic-LFE/d78b0ece-5a22-4a69-a8eb-eb2c7e784844/scratchpad/fig_fortuna2014_cache{"" if EP == "2014" else "_" + EP}.pkl'
VER = '#D55E00'; GREY = '#6e6e6e'; SKY = '#56B4E9'; TREMC = '#009E73'; SWC = '#5e3c99'; RAINC = '#0072B2'; FAULTC = '#E69F00'; S16C = '#0072B2'


def tsfmt(a, label, last=False):
    a.set_ylabel(label, labelpad=2)
    a.set_xlim(T1, T2)
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    a.xaxis.set_minor_locator(mdates.MonthLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    a.yaxis.set_major_locator(MaxNLocator(3))
    if not last:
        plt.setp(a.get_xticklabels(), visible=False)
    for t0, t1 in ([] if '--nomodel' in sys.argv else TREM):     # no tremor shading in --nomodel (user 2026-12-01: tremor is far from the swarm)
        a.axvspan(t0, t1 + pd.Timedelta(days=1), color=TREMC, alpha=0.12, lw=0, zorder=0)
    if SW0 is not None:
        a.axvline(SWLINE, color=SWC, ls=(0, (1.5, 1.2)), lw=0.9, zorder=1)
    if Q68 is not None:
        a.axvline(Q68, color=P.RED, ls=(0, (4, 2)), lw=0.8, zorder=1)


MINUS = lambda x, f='+.2f': format(x, f).replace('-', '−')   # noqa: E731


def onset_maps(fig, am1, am2, co, D, OD, lgx):
    """--onset maps, same style and arrow scale, true-scale geometry. Arrows = GNSS offsets of the onset re-check
    (gnss_offsets.csv, variant resid = CME and seasonal removed; black = |offset / random-date sd| > 2.5).
    (a1) config DecJan: mean 2013-12-01..2014-01-26 minus mean 2013-09-01..10-31; triangles = areal13.csv DecJan (value = raw minus the
         random-date median, z vs random dates; no triangle |z| >= 2, drawn faded).
    (a2) config P1: mean 2014-01-27..03-01 minus the same Sep-Oct 2013 mean (the re-check's reviewed early-swarm window, ends 9 days
         before the M6.8); areal strain and north offsets are not reviewed results -> triangles as outlines only, with a note.
    CME6 is left out: same site as CME5 but east -3.5 mm (CME5 -0.4 mm) in DecJan, a single-series problem."""
    from matplotlib.colors import TwoSlopeNorm
    Og = pd.read_csv(f'{ONS}/gnss_offsets.csv'); Og = Og[(Og.variant == 'resid') & (Og.sta != 'CME6')]
    NT = pd.read_csv(f'{ONS}/gnss_network_medians.csv')
    St = pd.read_csv(f'{R}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    A13 = OD['A13']; tri = A13[A13.kind == 'triangle']
    vmA = 150.0; cmA = plt.get_cmap('RdBu_r'); nA = TwoSlopeNorm(0, -vmA, vmA)
    ASC = 0.07                                                     # degrees of latitude per mm, both maps
    X0, X1, Y0, Y1 = -124.47, -123.66, 40.07, 40.87
    SW = D['SW']; nsig = 0
    for am, cfg, lab, ttl in ((am1, 'DecJan', 'a1', 'Before the swarm: 1 Dec 2013-26 Jan 2014'),
                              (am2, 'P1', 'a2', 'Early swarm: 27 Jan-1 Mar 2014')):
        am.plot(co.lon, co.lat, '-', color=P.INK, lw=0.5, zorder=2)
        for r in tri.itertuples():
            v = r.item.split('-'); lo, la = St.lon[v].values, St.lat[v].values
            if cfg == 'DecJan' and np.isfinite(r.val):
                am.fill(lo, la, facecolor=cmA(nA(np.clip(r.val, -vmA, vmA))), edgecolor='0.55', lw=0.3, alpha=0.45, zorder=1.5)
                am.text(lo.mean(), la.mean(), f'{MINUS(r.val, "+.0f")}\n(z {MINUS(r.z, "+.1f")})', ha='center', va='center', fontsize=4.0,
                        color='0.25', zorder=8)
            else:
                am.fill(lo, la, facecolor='none', edgecolor='0.7', lw=0.3, zorder=1.5)
        a74 = np.radians(74); Lf = 44.0
        am.plot([EPI64[1], EPI64[1] + Lf * np.sin(a74) / (111.195 * np.cos(np.radians(EPI64[0])))], [EPI64[0], EPI64[0] + Lf * np.cos(a74) / 111.195],
                '-', color=FAULTC, lw=2.0, solid_capstyle='round', zorder=3)
        am.scatter(SW.longitude, SW.latitude, s=6, c=SWC, edgecolor='white', lw=0.2, zorder=7)
        o = Og[(Og.config == cfg) & Og.lon.between(X0, X1) & Og.lat.between(Y0, Y1)]
        for r in o.itertuples():
            am.plot(r.lon, r.lat, '^', ms=3.0, color=P.INK, zorder=9)
            e_ = r.lon > -123.75                                   # east-edge stations: label on the left
            am.text(r.lon + (-0.010 if e_ else 0.012), r.lat + (-0.015 if e_ else 0.010), r.sta, fontsize=4.5, zorder=9, clip_on=True,
                    ha='right' if e_ else 'left', va='top' if e_ else 'baseline')
            if np.isfinite(r.dE) and np.isfinite(r.dN):
                sig = np.hypot(r.dE / r.sdE, r.dN / r.sdN) > 2.5; nsig += int(sig)
                am.annotate('', (r.lon + ASC * r.dE / np.cos(np.radians(r.lat)), r.lat + ASC * r.dN), (r.lon, r.lat),
                            arrowprops=dict(arrowstyle='-|>', color=P.INK if sig else '0.45', lw=0.9 if sig else 0.7, mutation_scale=5), zorder=9)
        nm = NT[(NT.config == cfg) & (NT.variant == 'resid') & (NT.stations == 'all') & (NT.comp == 'E')].iloc[0]
        am.text(0.03, 0.03, f'median east of {int(nm.n_sta)} series: {MINUS(nm.median_mm)} mm\n'
                f'{int(nm.k_le_years)} of {int(nm.n_years)} other years as far west'
                + ('\nareal strain, north offsets: not significant (review)' if cfg == 'P1' else ''), transform=am.transAxes, fontsize=5.5, va='bottom', ha='left',
                zorder=10, bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
        am.set_xlim(X0, X1); am.set_ylim(Y0, Y1); am.set_aspect(1 / np.cos(np.radians(40.5)))
        am.set_xlabel('Longitude (°)'); am.xaxis.set_major_locator(MaxNLocator(3)); am.yaxis.set_major_locator(MaxNLocator(4))
        am.set_title(f'{ttl}\nGPS vs. Sep-Oct 2013', loc='left', pad=3)
        P.letter(am, lab, x=-0.01)
    am1.set_ylabel('Latitude (°)', labelpad=1); plt.setp(am2.get_yticklabels(), visible=False)
    for am in (am1, am2):
        am.annotate('', (-124.42 + ASC / np.cos(np.radians(40.82)), 40.82), (-124.42, 40.82), arrowprops=dict(arrowstyle='-|>', color=P.INK, lw=0.9, mutation_scale=5))
        am.text(-124.42, 40.835, '1 mm', fontsize=5.5)
    cax = lgx[0].inset_axes([0.12, 0.80, 0.6, 0.14])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=nA, cmap=cmA), cax=cax, orientation='horizontal', ticks=[-vmA, 0, vmA])
    cb.set_label('(a1) areal strain (nanostrain, + = expansion);\nno triangle |z| ≥ 2 (z vs. random dates)', fontsize=5.5, labelpad=1)
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1); cb.outline.set_linewidth(0.4)
    hl = [*([Line2D([], [], color=P.INK, lw=1, label='GPS offset > 2.5 sd of random dates')] if nsig else []),
          Line2D([], [], color='0.45', lw=0.8, label='GPS offset ≤ 2.5 sd' if nsig else 'GPS offset (each station ≤ 2.5 sd of random dates)'),
          Line2D([], [], color=FAULTC, lw=2, label='2022 M6.4 fault (purple dots: 2014 Fortuna swarm)')]
    lgx[1].legend(handles=hl, loc='upper left', ncol=1, fontsize=5.6, handlelength=1.3, borderpad=0.0, labelspacing=0.3, columnspacing=0.8)


def onset_gps(a, OD):
    """--onset panel: daily network-median GNSS east (resid, each series vs its Sep-Oct 2013 mean), 15-day centred mean; grey band =
    the same calendar weeks (Sep 1 - Mar 9) in the re-check's 10 other years, each vs its own Sep-Oct (10-90 % of the 15-day means)."""
    sm = lambda s: s.rolling(15, center=True, min_periods=8).mean()  # noqa: E731
    E = OD['gpsE']; Y = sm(OD['years']); cp = OD['cp']
    NT = pd.read_csv(f'{ONS}/gnss_network_medians.csv'); NT = NT[(NT.config == 'P1') & (NT.variant == 'resid') & (NT.comp == 'E')].set_index('stations')
    nE = dict(all=int(NT.n_sta['all']), near=int(NT.n_sta['le45km']), far=int(NT.n_sta['gt45km']))   # series with data (1 of 56 has none)
    a.axvspan(*RAMP, color=FAULTC, alpha=0.16, lw=0, zorder=0)
    a.fill_between(Y.index, Y.quantile(0.1, axis=1), Y.quantile(0.9, axis=1), color='0.80', lw=0, zorder=1)
    a.plot(E.index, E['all'], '-', color=P.INK, lw=0.3, alpha=0.22, zorder=2)
    a.plot(E.index, sm(E['all']), '-', color=P.INK, lw=1.4, zorder=4)
    nf = sm(E['near'] - E['far'])[:Q68.normalize() - pd.Timedelta(days=1)]          # near minus far up to the M6.8
    a.plot(nf.index, nf.values, '-', color=VER, lw=1.0, zorder=3)
    a.axhline(0, color=P.INK, lw=0.4, zorder=1)
    tsfmt(a, 'GPS east (mm)\nvs. Sep-Oct 2013')
    a.set_ylim(-1.35, 1.35)
    a.text(RAMP[1] - pd.Timedelta(days=4), 1.30, f'westward {MINUS(cp["amp_mm"], "+.1f")} mm, 23 Nov-21 Jan:\n{int(cp["k_years_amp_as_west"])} of {int(cp["n_years"])} other years as large',
           fontsize=5.8, ha='right', va='top', color=P.INK)
    hg = [Line2D([], [], color=P.INK, lw=1.4, label=f'network median, {nE["all"]} series (15-day mean; thin = daily)'),
          Patch(color='0.80', label='same weeks, 10 other years (10-90 %)'),
          Line2D([], [], color=VER, lw=1.0, label=f'{nE["near"]} series ≤ 45 km minus {nE["far"]} > 45 km from swarm (to the M6.8)')]
    a.legend(handles=hg, loc='upper left', bbox_to_anchor=(0.36, 1.0), ncol=1, fontsize=5.8, handlelength=1.4, labelspacing=0.3)


def onset_quakes(a, SW, OD):
    """--onset panel (h): ONLY the swarm-location MF detections behind swarm_onset_weekly.csv (sci_fortuna_tremor_onset.py: swarm-scan
    fault-box templates at x 24-34 km, |y| < 6 km + near-fault low-FI templates, deduplicated +-3 s), 2013-09-02..2015-03-01 (= the weekly
    table, N 5,225). Dots = detections not within +-5 s of a ComCat event (amplitude-ratio M): dark = ratio (mean CC / threshold) >= 2,
    light = 1-2. Purple = catalogued swarm events (ComCat). Bars (right, log) = weekly mf_all and mf_ratio_ge2 from swarm_onset_weekly.csv."""
    W = pd.read_csv(f'{R}/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')
    Dm = OD['mf']; Dm = Dm[(Dm.time >= W.index[0]) & (Dm.time < W.index[-1] + pd.Timedelta(days=7))]
    N = len(Dm); assert N == int(W.mf_all.sum()), (N, int(W.mf_all.sum()))
    mo = Dm[~Dm.cat_match]; lo, hi = mo[mo.ratio < 2], mo[mo.ratio >= 2]
    y0 = -1.0
    a.scatter(hi.time, hi.mag, s=1.4, c='0.22', lw=0, zorder=2.5, rasterized=True)
    a.vlines(SW.t, y0, SW.mag, color=SWC, lw=0.7, zorder=3); a.plot(SW.t, SW.mag, 'o', ms=1.8, color=SWC, zorder=3)
    tsfmt(a, 'Swarm\n(M)')
    a.set_ylim(y0, 5.65); a.set_yticks([0, 2])
    b = a.twinx()                                                  # weekly counts behind the magnitudes
    x = W.index
    b.bar(x, W.mf_ratio_ge2.where(W.mf_ratio_ge2 > 0).values, width=7, align='edge', bottom=0, color='#a58fc8', lw=0, zorder=0.5)
    a.set_zorder(b.get_zorder() + 1); a.patch.set_visible(False)
    b.set_yscale('log'); b.set_ylim(0.6, 3e3); b.set_yticks([1, 10, 100]); b.set_yticklabels(['1', '10', '100'])
    b.spines['right'].set_visible(True); b.spines['top'].set_visible(False); b.tick_params(axis='y', labelsize=5.5, length=2, pad=1)
    b.set_ylabel('per week', fontsize=6, labelpad=1)
    a.annotate('27 Nov M1.9, 5 km E of the swarm\n+ aftershocks', xy=(pd.Timestamp('2013-11-27'), 2.05), xytext=(pd.Timestamp('2013-09-06'), 2.25),
               fontsize=5.6, ha='left', va='bottom', arrowprops=dict(arrowstyle='-', color=P.INK, lw=0.5))
    on = pd.Timestamp('2014-01-27'); r_on = int(W.mf_ratio_ge2[on]); r_pre = W.mf_ratio_ge2['2013-12-02':'2014-01-20']
    a.text(on - pd.Timedelta(days=4), 5.5, f'swarm starts: high-quality detections\njump from {int(r_pre.min())}-{int(r_pre.max())}/week '
           f'(2 Dec-20 Jan) to {r_on}/week', fontsize=5.6, ha='right', va='top', color=SWC, zorder=12)
    hq = [Line2D([], [], ls='', marker='o', ms=2.0, color='0.22', label=f'not catalogued ({len(hi):,})'),
          Patch(color='#a58fc8', label=f'per week, right ({int(W.mf_ratio_ge2.sum()):,})'),
          Line2D([], [], color=SWC, lw=0.8, marker='o', ms=1.8, label=f'catalogued, ComCat ({len(SW)})')]
    lg = a.legend(handles=hq, loc='upper right', ncol=3, fontsize=5.6, handlelength=1.2, columnspacing=0.9, labelspacing=0.25,
                  title='template matching at the swarm location, ratio \u2265 2 (meancc \u2265 2 \u00d7 threshold)', title_fontsize=5.6)
    lg._legend_box.align = 'left'; lg.set_zorder(12)


def main():
    import pickle, os
    if os.path.exists(CACHE) and '--reload' not in sys.argv:
        D = pickle.load(open(CACHE, 'rb'))
    else:
        D = load(); pickle.dump(D, open(CACHE, 'wb'))
    NOMODEL = '--nomodel' in sys.argv
    if EP in ONFAULT:                                             # (g) = quakes ON the fault (user 2026-12-02): hypoDD relocations
        Rl = pd.read_csv(f'{R}/data/sci/ferndale_hypodd/run_main/reloc.csv')   # within 1 km of the plane, 15-21 km deep
        KX_, U_ = 111.195 * np.cos(np.radians(40.55)), np.array([np.sin(np.radians(74.0)), np.cos(np.radians(74.0))])
        e_ = (Rl.lon - EPI64[1]) * KX_; n_ = (Rl.lat - EPI64[0]) * 111.195
        xf, yf = e_ * U_[0] + n_ * U_[1], -e_ * U_[1] + n_ * U_[0]
        Rl['t'] = pd.to_datetime(Rl.time.str[:19])
        q_ = Rl[(yf.abs() <= 1.0) & xf.between(-5, 37) & Rl.depth.between(15, 21) & Rl.t.between(T1, T2)]
        D['SW'] = pd.DataFrame(dict(t=q_.t, mag=q_.mag, latitude=q_.lat, longitude=q_.lon, depth=q_.depth))
        TXT['swpanel'] = 'On-fault\nquakes (M)'; TXT['swname'] = 'quakes on the fault plane'
        print('on-fault quakes in the window:', len(q_))
    if NOMODEL:
        B10 = back10()
        ser, meta, near, _ = B10['IS']
        D['pa'], D['pb'], D['nr'] = list(meta.a), list(meta.b), near
        SI_ = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI_.loc['KCPC'] = SI_.loc['KCPB']
        D['CL'] = SI_                                                     # coordinates for the short-period pairs on map (a)
    OD = None
    if ONSET:
        PK = CACHE.replace('.pkl', '_onset.pkl')
        if os.path.exists(PK) and '--reload' not in sys.argv:
            OD = pickle.load(open(PK, 'rb'))
        else:
            OD = load_onset(); pickle.dump(OD, open(PK, 'wb'))
    P.style()
    fig = plt.figure(figsize=(P.COL2, (252 if ONSET else 228) * P.MM))
    top = GridSpec(2, 2, width_ratios=[1.0, 1.08], height_ratios=[1.0, 0.62], left=0.065, right=0.99, top=0.985, bottom=0.60, wspace=0.16, hspace=0.30)
    hr = [0.55, 1.35, 0.75, 0.6, 0.6, 1.2, 1.2] if NOMODEL else [0.55, 1.0, 1.0, 0.6, 0.6, 1.25, 1.25]   # --nomodel: GPS east emphasised
    ATS = '--areal' in sys.argv                                   # user 2026-12-02: GPS east/up panels -> one areal-strain panel
    if ATS:
        hr = [0.55, 1.75, 0.6, 0.6, 1.2, 1.2]
    if ONSET:                                                     # (a1) | (a2) | (b) over (c); new GPS east panel above the areal strain
        hr = [0.5, 1.4, 1.25, 0.5, 1.05, 1.2, 1.2]
        topm = GridSpec(1, 2, left=0.055, right=0.655, top=0.985, bottom=0.685, wspace=0.05)
        topr = GridSpec(2, 1, height_ratios=[1.0, 0.85], left=0.725, right=0.99, top=0.985, bottom=0.685, hspace=0.32)
        lgx = [fig.add_axes([0.055, 0.600, 0.29, 0.045]), fig.add_axes([0.365, 0.600, 0.29, 0.045]), fig.add_axes([0.70, 0.600, 0.29, 0.045])]
        for a_ in lgx:
            a_.axis('off')
    bot = GridSpec(len(hr), 1, height_ratios=hr, left=0.065, right=0.99, top=0.572 if ONSET else 0.555, bottom=0.035, hspace=0.14)
    if ONSET:
        am1 = fig.add_subplot(topm[0]); am2 = fig.add_subplot(topm[1], sharex=am1, sharey=am1)
        az = fig.add_subplot(topr[0]); asec = fig.add_subplot(topr[1])
    else:
        am = fig.add_subplot(top[:, 0]); az = fig.add_subplot(top[0, 1]); asec = fig.add_subplot(top[1, 1])
    ax = [fig.add_subplot(bot[i]) for i in range(len(hr))]
    for a in ax[1:]:
        a.sharex(ax[0])
    axE = ax.pop(1) if ONSET else None                            # --onset: GPS east (new panel e)
    if ATS:
        ax.insert(2, None)                                        # keep the old indices: ax[1] = areal strain, no ax[2]
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    if not ONSET:                                                 # --onset: maps (a1)/(a2) drawn by onset_maps()
        # ---------------- (a) regional map
        am.plot(co.lon, co.lat, '-', color=P.INK, lw=0.5, zorder=2)
        CL, pa, pb, nr = D['CL'], D['pa'], D['pb'], D['nr']
        for i in np.where(nr)[0]:                                   # station pairs near the swarm (kept in --areal, user 2026-12-02)
            am.plot([CL.lon[pa[i]], CL.lon[pb[i]]], [CL.lat[pa[i]], CL.lat[pb[i]]], '-', color=VER, lw=0.25 if '--areal' not in sys.argv else 0.3, alpha=0.30 if '--areal' not in sys.argv else 0.6, zorder=1 if '--areal' not in sys.argv else 2)
        AWIN = {'2014': (SW0, SW0 + pd.Timedelta(days=59)), '2016': (SW0, SW0 + pd.Timedelta(days=59)), '2021': (SW0, SW0 + pd.Timedelta(days=59)), **{k: (T1, T2) for k in QUIET},
                '2022': (pd.Timestamp('2023-01-19'), pd.Timestamp('2024-12-04'))}[EP] if '--areal' in sys.argv else MAPWIN
        T = D['T']; tw = T[(T.t >= AWIN[0]) & (T.t <= AWIN[1] + pd.Timedelta(days=1))]
        if '--areal' not in sys.argv:
            am.scatter(tw.lon, tw.lat, s=0.6, c=TREMC, alpha=0.35, lw=0, zorder=1, rasterized=True)
        O, pred = D['O'], D['pred']; cl = np.cos(np.radians(O.lat.values)); sc_ = 5.0
        AREAL = '--areal' in sys.argv
        if AREAL:                                                     # user 2026-12-02: as figures/gnss_rate_change_2022.png
            import sci_areal_panel as AP
            from matplotlib.colors import TwoSlopeNorm
            EA, ST13 = AP.panel13(EP)
            vmA = 300.0 if (EP == '2022' or EP in QUIET) else float(np.ceil(np.nanpercentile(np.abs(EA.val), 95) / 50) * 50)
            cmA = plt.get_cmap('RdBu_r'); nA = TwoSlopeNorm(0, -vmA, vmA)
            for r in EA.itertuples():
                cxy = (np.mean(r.lon), np.mean(r.lat))
                if not np.isfinite(r.val):
                    am.fill(r.lon, r.lat, facecolor='white', hatch='////', edgecolor='0.6', lw=0.3, zorder=1.5)
                    am.text(*cxy, 'no data', ha='center', va='center', fontsize=4.5, color='0.4', zorder=8)
                    continue
                am.fill(r.lon, r.lat, facecolor=cmA(nA(np.clip(r.val, -vmA, vmA))), edgecolor='0.4', lw=0.3, alpha=0.9, zorder=1.5)
                am.text(*cxy, f'{r.val:+.0f}\n(z {r.val / r.sd:+.1f})', ha='center', va='center', fontsize=4.5, zorder=8)
            ASC = 0.03                                                 # degrees of latitude per mm (or mm/yr)
            for r in ST13.itertuples():
                am.plot(r.lon, r.lat, '^', ms=3.2, color=P.INK, zorder=9)
                am.text(r.lon + 0.012, r.lat + 0.012, r.sta, fontsize=4.8, zorder=9)
                if np.isfinite(r.dE) and np.isfinite(r.dN):
                    sig = np.hypot(r.dE / r.sE, r.dN / r.sN) > 2.5
                    am.annotate('', (r.lon + ASC * r.dE / np.cos(np.radians(r.lat)), r.lat + ASC * r.dN), (r.lon, r.lat),
                                arrowprops=dict(arrowstyle='-|>', color=P.INK if sig else '0.55', lw=0.9 if sig else 0.6,
                                                mutation_scale=5), zorder=9)
            u_ = '2 mm/yr' if (EP == '2022' or EP in QUIET) else '1 mm'; k_ = 2.0 if (EP == '2022' or EP in QUIET) else 1.0
            am.annotate('', (-124.58 + ASC * k_ / np.cos(np.radians(40.86)), 40.86), (-124.58, 40.86),
                        arrowprops=dict(arrowstyle='-|>', color=P.INK, lw=0.9, mutation_scale=5))
            am.text(-124.58, 40.875, u_, fontsize=5.5)
        if AREAL:
            pass
        elif not NOMODEL:
            am.quiver(O.lon, O.lat, pred[:, 0] / cl, pred[:, 1], angles='xy', scale_units='xy', scale=sc_, color=SKY, width=0.0045, headwidth=3.5, zorder=4)
        if not AREAL:
            am.quiver(O.lon, O.lat, O.dE / cl, O.dN, angles='xy', scale_units='xy', scale=sc_, color=P.INK, width=0.0030, headwidth=3.5, zorder=5)
            up = am.scatter(O.lon, O.lat, s=9, c=O.dU, cmap='RdBu_r', vmin=-3, vmax=3, edgecolor=P.INK, lw=0.25, zorder=6)
        a74 = np.radians(74); Lf = 44.0
        am.plot([EPI64[1], EPI64[1] + Lf * np.sin(a74) / (111.195 * np.cos(np.radians(EPI64[0])))], [EPI64[0], EPI64[0] + Lf * np.cos(a74) / 111.195],
                '-', color=FAULTC, lw=2.2, solid_capstyle='round', zorder=3)
        SW = D['SW']; am.scatter(SW.longitude, SW.latitude, s=7, c=SWC, edgecolor='white', lw=0.2, zorder=7)
        if M68 is not None and not ('--areal' in sys.argv and EP == '2014'):     # the 2014 M6.8 is outside the zoomed areal map
            am.plot(M68[1], M68[0], '*', ms=9, color=P.RED, mec=P.INK, mew=0.4, zorder=7)
            am.text(M68[1], M68[0] - (0.03 if '--areal' in sys.argv else 0.09), TXT['qname'], ha='center', va='top', fontsize=6.5, color=P.RED)
        am.annotate(TXT['swname'], xy=(FOR[1], FOR[0]), xytext=({'2014': (-124.05, 40.86), '2016': (-124.6, 40.40), '2022': (-124.6, 40.68), '2021': (-124.6, 40.68), **{k: (-124.6, 40.68) for k in QUIET}}[EP] if '--areal' in sys.argv else TXT['swxy']), fontsize=6.5, color=SWC, ha='left',
                    arrowprops=dict(arrowstyle='-', color=SWC, lw=0.5))
        if not AREAL:
            am.text(-122.95, 41.28, TXT['tremmap'], color=TREMC, fontsize=6.5, ha='center')
        if not AREAL:
            am.quiver([-125.25], [41.30], [1 / np.cos(np.radians(41.3))], [0], angles='xy', scale_units='xy', scale=sc_, color=P.INK, width=0.0030, headwidth=3.5)
            am.text(-125.25, 41.35, '1 mm', fontsize=6.5)
        if AREAL:                                                     # zoom on the near-Fortuna triangles
            am.set_xlim(-124.62, -123.45); am.set_ylim(40.08, 40.92); am.set_aspect(1 / np.cos(np.radians(40.5)))
        else:
            am.set_xlim(-125.35, -122.35); am.set_ylim(39.05, 41.45); am.set_aspect(1 / np.cos(np.radians(40.25)))
        am.set_xlabel('Longitude (°)'); am.set_ylabel('Latitude (°)', labelpad=1)
        am.xaxis.set_major_locator(MaxNLocator(4)); am.yaxis.set_major_locator(MaxNLocator(5))
        hl = [Line2D([], [], color=P.INK, lw=1, label=('GPS ' + ('velocity change' if (EP == '2022' or EP in QUIET) else 'offset') + ', black > 2.5 sd') if AREAL else 'GPS, observed'),
              *([] if NOMODEL else [Line2D([], [], color=SKY, lw=1.6, label=f'model: drought ({D["water"]:.0f} mm water)\n+ deep slow slip (Mw {D["mw"]:.1f})')]),
              Line2D([], [], color=FAULTC, lw=2, label='2022 Ferndale M6.4 fault'),
              Line2D([], [], color=VER, lw=0.6, label='station pairs near the swarm')]
        am.legend(handles=hl, loc='lower left', bbox_to_anchor=(0.0, 0.0), fontsize=6, handlelength=1.4, borderpad=0.3)
        cax = am.inset_axes([0.66, 0.13, 0.30, 0.025] if '--areal' in sys.argv else [0.66, 0.06, 0.30, 0.025])
        if AREAL:
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=nA, cmap=cmA), cax=cax, orientation='horizontal', ticks=[-vmA, 0, vmA])
            cb.set_label('areal strain (nanostrain' + ('/yr' if (EP == '2022' or EP in QUIET) else '') + '); z vs random dates\nred = expansion, blue = contraction', fontsize=6, labelpad=1)
        else:
            cb = fig.colorbar(up, cax=cax, orientation='horizontal', ticks=[-3, 0, 3])
            cb.set_label('GPS up (mm)', fontsize=6, labelpad=1)
        cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1); cb.outline.set_linewidth(0.4)
        ATT = {'2014': 'GPS and areal strain, 2 Mar-30 Apr 2014 (vs. 60 days before)', '2016': 'GPS and areal strain, 19 Dec 2015-16 Feb 2016 (vs. 60 days before)',
               '2022': 'Change in GPS velocity and areal strain rate, Jan 2023-Dec 2024 (vs. 2009-21)',
               '2021': 'GPS and areal strain, 20 Dec 2021-17 Feb 2022 (vs. 60 days before)',
               **{k: f'GPS velocity and strain-rate change, {v[3]} (vs. 2009-21)' for k, v in QUIET.items()}}
        am.set_title(ATT[EP] if AREAL else TXT['maptitle'], loc='left', pad=3)
        P.letter(am, 'a', x=-0.01)
    else:
        onset_maps(fig, am1, am2, co, D, OD, lgx)
    # ---------------- (b) fault map
    X0, X1, Y0, Y1 = -124.62, -123.82, 40.40, 40.72
    BGf, A22, S16, F14, fxy, fbig = D['BGf'], D['A22'], D['S16'], D['F14'], D['fxy'], D['fbig']
    az.plot(co.lon, co.lat, '-', color=P.INK, lw=0.5, zorder=2)
    az.scatter(BGf.longitude, BGf.latitude, s=0.8, c=P.QUIET, lw=0, zorder=1, rasterized=True)
    az.scatter(fxy[fbig, 0], fxy[fbig, 1], s=22, marker='s', c='#fdd49e', lw=0, zorder=1)
    az.scatter(A22.longitude, A22.latitude, s=3, c=FAULTC, lw=0, zorder=3)
    az.scatter(S16.longitude, S16.latitude, s=9, c=S16C, edgecolor='white', lw=0.2, zorder=4)
    az.scatter(F14.longitude, F14.latitude, s=9, c=SWC, edgecolor='white', lw=0.2, zorder=5)
    az.plot(EPI64[1], EPI64[0], '*', ms=8, color=P.RED, mec=P.INK, mew=0.4, zorder=6)
    az.set_xlim(X0, X1); az.set_ylim(Y0, Y1); az.set_aspect(1 / np.cos(np.radians(40.56)))
    az.xaxis.set_major_locator(MaxNLocator(4)); az.yaxis.set_major_locator(MaxNLocator(3)); az.set_ylabel('Latitude (°)', labelpad=1)
    hb = [Line2D([], [], ls='', marker='o', ms=3, color=SWC, label=f'2014 Fortuna swarm ({len(F14)})'),
          Line2D([], [], ls='', marker='o', ms=3, color=S16C, label=f'2015-16 swarm ({len(S16)})'),
          Line2D([], [], ls='', marker='o', ms=2, color=FAULTC, label=f'2022 M6.4 aftershocks, 60 d ({len(A22)})'),
          Line2D([], [], ls='', marker='s', ms=4, color='#fdd49e', label='2022 M6.4 slip ≥ 25 % of peak'),
          Line2D([], [], ls='', marker='*', ms=6, color=P.RED, mec=P.INK, mew=0.4, label='2022 M6.4 epicentre')]
    if ONSET:
        lgx[2].legend(handles=hb, loc='upper left', ncol=1, fontsize=5.6, handlelength=1.0, borderpad=0.0, labelspacing=0.3, columnspacing=0.8)
    else:
        az.legend(handles=hb, loc='upper left', fontsize=5.8, handlelength=1.0, borderpad=0.2, labelspacing=0.25)
    az.set_title('The swarm lies on the fault that broke in 2022', loc='left', pad=3)
    P.letter(az, 'b', x=-0.01)
    # ---------------- (c) depth section, true scale
    sl2 = D['sl2']
    for q, c_, z, sz in [(BGf[BGf.latitude.between(40.45, 40.65)], P.QUIET, 1, 0.8), (A22[A22.latitude.between(40.45, 40.65)], FAULTC, 2, 3),
                         (S16, S16C, 3, 9), (F14, SWC, 4, 9)]:
        asec.scatter(q.longitude, q.depth, s=sz, c=c_, lw=0, zorder=z, rasterized=(z == 1))
    asec.plot(sl2.index, sl2.values, '--', color=P.INK, lw=0.7, zorder=5)
    asec.text(-124.58, 9.0, 'top of the Gorda slab (slab2)', fontsize=6, color=P.INK, rotation=-6)
    asec.set_xlim(X0, X1); asec.set_ylim(32, 4)
    asec.set_aspect(1 / (111.195 * np.cos(np.radians(40.56))))         # true scale: 1 km depth = 1 km horizontal
    asec.set_xlabel('Longitude (°), events 40.45-40.65° N'); asec.set_ylabel('Depth (km)', labelpad=1)
    asec.xaxis.set_major_locator(MaxNLocator(4)); asec.yaxis.set_major_locator(MaxNLocator(3))
    P.letter(asec, 'c', x=-0.01)
    # ---------------- (d-j) time series
    g = D['g']; rlab = 'Rain\n(mm/day)'
    if NOMODEL:   # rain gauge Scotia (NOAA GHCN-D USC00048045, 40.48 N 124.10 W; 12-27 km from the events) instead of Eureka (user 2026-12-01)
        g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USC00048045.csv', parse_dates=['DATE'])
        g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10; g = g[g.DATE.between(T1, T2)]
        rlab = 'Rain, Scotia\n(mm/day)'
    ax[0].bar(g.DATE, g.P, width=1.0, color=RAINC, lw=0); tsfmt(ax[0], rlab)
    if EP == '2016' and not NOMODEL:
        ax[0].text(TREM[0][1] + pd.Timedelta(days=3), ax[0].get_ylim()[1] * 0.95, TXT['sw0'], color=SWC, fontsize=6, ha='left', va='top')
    else:
        if SW0 is not None: ax[0].text(SWLINE - pd.Timedelta(days=4), ax[0].get_ylim()[1] * 0.95, 'swarm starts\n(template matching)' if ONSET else TXT['sw0'], color=SWC, fontsize=6, ha='right', va='top')
    if Q68 is not None:
        ax[0].text(Q68 + pd.Timedelta(days=4), ax[0].get_ylim()[1] * 0.95, TXT['q'], color=P.RED, fontsize=6, ha='left', va='top')
    if NOMODEL:
        pass
    elif EP == '2016':      # tremor window contains the swarm start: tremor label before it
        ax[0].text(TREM[0][0] - pd.Timedelta(days=30), ax[0].get_ylim()[1] * 0.95, 'tremor', color=TREMC, fontsize=6, ha='right', va='top')
    else:
        ax[0].text(TREM[0][0] + pd.Timedelta(days=13), ax[0].get_ylim()[1] * 0.95, 'tremor', color=TREMC, fontsize=6, ha='center', va='top')
    gps, gpsK = D['gps'], D['gpsK']
    if ATS:                                                       # areal strain of the 5 triangles on / next to the 2022 fault
        import sci_areal_panel as AP2
        XA, sdA = AP2.fault_series(); a = ax[1]
        hA = []                                                   # no average line, no bands (user 2026-12-02)
        for k_, lab_, c_ in AP2.FAULT5:
            y = XA[k_][T1 - pd.Timedelta(days=20):T2 + pd.Timedelta(days=20)]
            y = y - XA[k_][REF[0]:REF[1]].mean()
            a.plot(y.index, y.values, '-', color=c_, lw=1.0, zorder=2)
            hA.append(Line2D([], [], color=c_, lw=1.0, label=f'{k_} {lab_}'))
            yl_ = (min(yl_[0], np.nanmin(y.values)), max(yl_[1], np.nanmax(y.values))) if 'yl_' in dir() else (np.nanmin(y.values), np.nanmax(y.values))
        a.axhline(0, color=P.INK, lw=0.4, zorder=1); tsfmt(a, 'GPS areal strain\n(nanostrain, + = exp.)')
        rg_ = yl_[1] - yl_[0]; a.set_ylim(yl_[0] - 0.42 * rg_, yl_[1] + 0.08 * rg_)
        a.legend(handles=hA, loc='lower left', ncol=5, fontsize=5.5, handlelength=1.2, columnspacing=0.8)
        a.legend_.set_title('GPS triangles on the 2022 fault (map' + ('s a1, a2' if ONSET else ' a') + '); 2009-21 trend removed, 30-day mean', prop=dict(size=5.5))
        a.legend_._legend_box.align = 'left'
    for k, (col, lab) in enumerate(() if ATS else (('e', 'GPS east\n(mm)'), ('u', 'GPS up\n(mm)'))):
        a = ax[1 + k]
        if not NOMODEL:              # regional common motion kept (blue) removed in the --nomodel version (user 2026-12-01)
            a.plot(gpsK['near'].index, gpsK['near'][col], '-', color=SKY, lw=0.6, zorder=2)
            a.plot(gpsK['far'].index, gpsK['far'][col], ':', color=SKY, lw=0.7, zorder=2)
        lwk = 1.5 if (NOMODEL and col == 'e') else 1.0
        a.plot(gps['far'][0].index, gps['far'][0][col], '-', color=GREY, lw=lwk, zorder=3)
        a.plot(gps['near'][0].index, gps['near'][0][col], '-', color=VER, lw=lwk + 0.2, zorder=4)
        a.axhline(0, color=P.INK, lw=0.4, zorder=1); tsfmt(a, lab)
    hg = [Line2D([], [], color=VER, lw=1.1, label=f'{gps["near"][1]} stations ≤ 45 km from {TXT["from"]}'),
          Line2D([], [], color=GREY, lw=1.0, label=f'{gps["far"][1]} stations > 45 km'),
          *([] if NOMODEL else [Line2D([], [], color=SKY, lw=0.7, label='same, regional common motion kept (solid ≤ 45 km, dotted > 45 km)')])]
    if not ATS:
        ax[1].legend(handles=hg, loc='upper left', ncol=3, fontsize=6, bbox_to_anchor=(0.03, 1.04)); ax[1].set_ylim(*((-1.7, 1.7) if (NOMODEL and EP == '2014') else (-3.0, 3.6) if EP == '2014' else ax[1].get_ylim()))
    if NOMODEL and not ATS:
        if EP == '2014':
            ax[2].set_ylim(-1.9, 3.0)
    d = D['d']; ax[3].bar(d.index, d.values, width=1.0, color=TREMC, lw=0); tsfmt(ax[3], 'Tremor\n(per day)')
    SW = D['SW']
    if ONSET:
        onset_quakes(ax[4], SW, OD)
        onset_gps(axE, OD)
    else:
        ax[4].vlines(SW.t, 1.2, SW.mag, color=SWC, lw=0.7); ax[4].plot(SW.t, SW.mag, 'o', ms=1.6, color=SWC); ax[4].set_ylim(1.2 if EP == '2014' else 1.0, 3.5 if EP not in ('2022', '2021') else max(3.5, float(SW.mag.max()) + 0.3))
        tsfmt(ax[4], TXT['swpanel'])
    if NOMODEL:                      # 10-day backward stacks, 1-day step
        for k, (meth, lab, unit) in enumerate((('IS', 'dv/v (%)\npairs, 0.3-0.6 Hz', 'pairs'), ('SC', 'dv/v (%)\nsingle station, 1-3 Hz', 'stations'))):
            ser = B10[meth][0]; a = ax[5 + k]
            a.plot(ser['far'][0].index, ser['far'][0].values, '-', lw=0.9, color=GREY, label=f'{ser["far"][1]} other {unit}')
            nl = f'{ser["near"][1]} {unit} ≤ 30 km from {TXT["from"]}'
            a.plot(ser['near'][0].index, ser['near'][0].values, '-', lw=1.1, color=VER, label=nl)
            a.axhline(0, color=P.INK, lw=0.4); tsfmt(a, lab, last=(k == 1))
            a.legend(loc='upper right', ncol=2, fontsize=6, title=f'{B10[meth][3]}-day backward stack, 1-day step', title_fontsize=6)
            if meth == 'IS' and EP == '2014':
                a.set_ylim(-0.04, 0.038)                                 # tight around the data, room for the legend
    else:
        bt, S = D['bt'], D['S']; w = (bt >= T1) & (bt <= T2)
        ax[5].plot(bt[w], np.nanmedian(S[~nr], axis=0)[w], '-o', ms=1.8, lw=0.9, color=GREY, label=f'{(~nr).sum()} other pairs')
        ax[5].plot(bt[w], np.nanmedian(S[nr], axis=0)[w], '-o', ms=2.0, lw=1.1, color=VER, label=f'{nr.sum()} pairs ≤ 30 km from swarm')
        ax[5].axhline(0, color=P.INK, lw=0.4); tsfmt(ax[5], 'dv/v (%)\npairs, 0.1-0.2 Hz')
        ax[5].legend(loc='upper right', ncol=2, fontsize=6)
        scn, scf = D['scn'], D['scf']
        ax[6].plot(scf.index, scf.values, '-o', ms=1.8, lw=0.9, color=GREY, label=f'{D["nf_sc"]} stations > 30 km')
        ax[6].plot(scn.index, scn.values, '-o', ms=2.0, lw=1.1, color=VER, label=f'{D["nn_sc"]} stations ≤ 30 km from swarm')
        ax[6].axhline(0, color=P.INK, lw=0.4); tsfmt(ax[6], 'dv/v (%)\nsingle station, 1-3 Hz', last=True)
        ax[6].legend(loc='upper right', ncol=2, fontsize=6)
    tsax = [a_ for a_ in ax if a_ is not None]
    if ONSET:
        tsax.insert(1, axE)                                       # display order: rain, GPS east, areal strain, tremor, quakes, dv/v x 2
    for a, l in zip(tsax, 'defghij'):
        a.yaxis.set_label_coords(-0.045, 0.5)
        a.text(0.004, 0.97, f'({l})', transform=a.transAxes, fontsize=8, fontweight='bold', va='top', ha='left', color=P.INK,
               bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.8), zorder=10)
    P.save(fig, TXT['out'] + ('_onset' if ONSET else '') + ('_nomodel' if NOMODEL else '') + ('_areal' if '--areal' in sys.argv else ''))


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""(2026-12-02, user: replace the GPS arrows of panel (a) in the Fortuna/2016/2022 figures with areal strain)
Areal strain on a Delaunay triangulation of all 'near' GNSS stations (data/sci/gnss/near_clean.csv.gz, CME removed,
scripts/sci_gnss.py), same method as scripts/sci_gnss_areal_strain.py (exact uniform gradient per triangle; triangles with
smallest angle < 20 deg or longest side > 70 km dropped).
episode(ep) returns per-triangle polygons, value and 1-sd noise (random-date null test):
  '2014', '2016': mean(start .. start+60 d) - mean(start-60 d .. start-1 d), start = swarm start (nanostrain);
  '2022'        : areal-strain-rate change 2023-01-19..2024-12-04 vs 2009-01-01..2021-11-30 (nanostrain/yr), as figures/gnss_rate_change_2022.png.
Daily triangle series cached in data/sci/gnss/areal_strain_alltri.csv.gz."""
import os
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

R0 = '/home/seismic/LFE'
OUT = f'{R0}/data/sci/gnss/areal_strain_alltri.csv.gz'
BOX = (-125.35, -122.35, 39.05, 41.45)
KX = 111.195 * np.cos(np.radians(40.25))
START = {'2014': '2014-03-02', '2016': '2015-12-19', '2021': '2021-12-20'}
QD = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20', '2022-12-20', '2024-12-05'])


def _min_angle(p):
    a = [np.linalg.norm(p[(i + 1) % 3] - p[i]) for i in range(3)]
    return min(np.degrees(np.arccos(np.clip((a[(i + 1) % 3] ** 2 + a[(i + 2) % 3] ** 2 - a[i] ** 2) / (2 * a[(i + 1) % 3] * a[(i + 2) % 3]), -1, 1)))
               for i in range(3)), max(a)


def build():
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
    G = G[G.sta.isin(S.index)]
    cnt = G[(G.mjd >= 54832)].groupby('sta').size()                       # >= 1000 days since 2009
    sta = [s for s in cnt[cnt >= 1000].index if BOX[0] <= S.lon[s] <= BOX[1] and BOX[2] <= S.lat[s] <= BOX[3]]
    sta = [s for s in sta if s not in ('CME6', 'P793')]                    # co-located duplicates of CME5 / P327
    xy = np.c_[S.lon[sta] * KX, S.lat[sta] * 111.195]
    E = G.pivot_table(index='mjd', columns='sta', values='e').reindex(columns=sta)
    N = G.pivot_table(index='mjd', columns='sta', values='n').reindex(columns=sta)
    t = pd.to_datetime(E.index.values, unit='D', origin=pd.Timestamp('1858-11-17'))
    cols = {}
    for tr in Delaunay(xy).simplices:
        p = xy[tr]
        ang, lmax = _min_angle(p)
        if ang < 20 or lmax > 70:
            continue
        Ai = np.linalg.inv(np.c_[np.ones(3), p - p.mean(0)] * 1e3)
        v = [sta[i] for i in tr]
        cols['-'.join(v)] = ((E[v].values / 1e3) @ Ai.T)[:, 1] + ((N[v].values / 1e3) @ Ai.T)[:, 2]
    D = pd.DataFrame(cols, index=t) * 1e9
    D.to_csv(OUT)
    return D


def load():
    return pd.read_csv(OUT, index_col=0, parse_dates=True) if os.path.exists(OUT) else build()


def _rate(s, a, b):
    x = s[a:b].dropna()
    if len(x) < max(150, 0.5 * (pd.Timestamp(b) - pd.Timestamp(a)).days):
        return np.nan
    tt = (x.index - x.index[0]).days.values / 365.25; w = 2 * np.pi * tt                          # noqa: E702
    A = np.c_[np.ones_like(tt), tt, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)]
    return np.linalg.lstsq(A, x.values, rcond=None)[0][1]


def _step(s, t0, L=60):
    a = s[t0 - pd.Timedelta(days=L):t0 - pd.Timedelta(days=1)]; b = s[t0:t0 + pd.Timedelta(days=L - 1)]  # noqa: E702
    return b.mean() - a.mean() if a.count() >= 25 and b.count() >= 25 else np.nan


def episode(ep, seed=0):
    D = load()
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    rng = np.random.default_rng(seed)
    rows = []
    for k in D.columns:
        v = k.split('-'); s = D[k]                                                                 # noqa: E702
        if ep == '2022':
            r0 = _rate(s, '2009-01-01', '2021-11-30')
            val = _rate(s, '2023-01-19', '2024-12-04') - r0
            L = pd.Timedelta(days=685); nul = []
            for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-06-01').value, (pd.Timestamp('2021-11-30') - L).value, 80)):
                if not ((QD > t0 - pd.Timedelta(days=30)) & (QD < t0 + L)).any():
                    nul.append(_rate(s, t0, t0 + L) - r0)
        else:
            t0 = pd.Timestamp(START[ep]); val = _step(s, t0); nul = []                                 # noqa: E702
            for tn in pd.to_datetime(rng.uniform(pd.Timestamp('2009-03-01').value, pd.Timestamp('2021-09-01').value, 400)):
                if not ((QD > tn - pd.Timedelta(days=70)) & (QD < tn + pd.Timedelta(days=70))).any():
                    nul.append(_step(s, tn))
                if len(nul) >= 150:
                    break
        rows.append(dict(tri=k, lon=S.lon[v].values, lat=S.lat[v].values, val=val, sd=np.nanstd(nul)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    D = build()
    print(D.shape[1], 'triangles', D.index.min().date(), D.index.max().date())
    for ep in ('2014', '2016', '2022'):
        E = episode(ep)
        z = E.val / E.sd
        print(ep, 'triangles with |z| >= 2:', int((z.abs() >= 2).sum()), 'of', int(z.notna().sum()), '| median |value|', round(E.val.abs().median()))


# ---------------------------------------------------------------------------------------------------------------
# (user 2026-12-02, 'like this'): panel exactly as figures/gnss_rate_change_2022.png — the 13 near-Fortuna stations,
# their triangles (as scripts/sci_gnss_areal_strain.py), triangle value + z, and station arrows (black = > 2.5 sd).
STA13 = ['P157', 'P158', 'P159', 'P160', 'P161', 'P162', 'P163', 'P166', 'P167', 'P168', 'P169', 'P165', 'P326']


def panel13(ep, seed=3):
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta').loc[STA13]
    G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
    G = G[G.sta.isin(STA13)]
    G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
    T = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True) * 1e9
    ser = {(s, c): G[G.sta == s].set_index('t')[c].sort_index() for s in STA13 for c in 'en'}
    ser.update({(k, 'a'): T[k] for k in T.columns})
    rng = np.random.default_rng(seed)
    RW = {'2022': ('2023-01-19', '2024-12-04'), '2017': ('2017-06-15', '2018-09-30'), '2020': ('2020-04-15', '2021-07-15'), '2022pre': ('2022-03-01', '2022-12-19')}   # rate windows (2017: quiet period, user 2026-12-02)
    if ep in RW:
        L = pd.Timestamp(RW[ep][1]) - pd.Timestamp(RW[ep][0])
        starts = [t for t in pd.to_datetime(rng.uniform(pd.Timestamp('2009-06-01').value, (pd.Timestamp('2021-11-30') - L).value, 120))
                  if not ((QD > t - pd.Timedelta(days=30)) & (QD < t + L)).any()]
    else:
        starts = [t for t in pd.to_datetime(rng.uniform(pd.Timestamp('2009-03-01').value, pd.Timestamp('2021-09-01').value, 400))
                  if not ((QD > t - pd.Timedelta(days=70)) & (QD < t + pd.Timedelta(days=70))).any()][:150]
    val, sd = {}, {}
    for key, s in ser.items():
        if ep in RW:
            r0 = _rate(s, '2009-01-01', '2021-11-30')
            val[key] = _rate(s, *RW[ep]) - r0
            sd[key] = np.nanstd([_rate(s, t, t + L) - r0 for t in starts])
        else:
            val[key] = _step(s, pd.Timestamp(START[ep]))
            sd[key] = np.nanstd([_step(s, t) for t in starts])
    tri = pd.DataFrame([dict(tri=k, lon=S.lon[k.split('-')].values, lat=S.lat[k.split('-')].values, val=val[(k, 'a')], sd=sd[(k, 'a')])
                        for k in T.columns])
    st = pd.DataFrame([dict(sta=s, lon=S.lon[s], lat=S.lat[s], dE=val[(s, 'e')], dN=val[(s, 'n')], sE=sd[(s, 'e')], sN=sd[(s, 'n')])
                       for s in STA13])
    return tri, st


# ---------------------------------------------------------------------------------------------------------------
# (user 2026-12-02) time series for the paper figures: the 5 triangles on / next to the 2022 fault and their average,
# exactly as scripts/fig_areal_fault_triangles.py (2009-21 trend removed, 30-day centred mean, random-date noise of the average).
FAULT5 = [('P161-P159-P160', 'W end', '#1b9e77'), ('P168-P161-P160', 'middle (Fortuna)', '#5e3c99'), ('P167-P168-P160', 'E end', '#d95f02'),
          ('P159-P158-P160', 'S side', '#e7298a'), ('P158-P167-P160', 'SE side', '#a6761d')]


def fault_series():
    D = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True)[[t[0] for t in FAULT5]] * 1e9
    X = {}
    for k in D.columns:
        s = D[k].dropna()
        tt = (s.index - pd.Timestamp('2009-01-01')).days.values / 365.25
        m = (s.index >= '2009-01-01') & (s.index <= '2021-11-30')
        X[k] = (s - np.polyval(np.polyfit(tt[m], s.values[m], 1), tt)).asfreq('D').rolling(30, min_periods=15, center=True).mean()  # daily grid (older pandas)
    X['mean'] = pd.concat([X[k] for k in D.columns], axis=1).mean(axis=1, skipna=False)
    Q = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20'])
    rng = np.random.default_rng(5); v = []                                                          # noqa: E702
    for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-09-01').value, pd.Timestamp('2021-06-01').value, 400)).floor('D'):
        if ((Q > t0 - pd.Timedelta(days=240)) & (Q < t0 + pd.Timedelta(days=20))).any():
            continue
        v.append(X['mean'].asof(t0) - X['mean'][t0 - pd.Timedelta(days=240):t0 - pd.Timedelta(days=60)].mean())
    return X, float(np.nanstd(v))

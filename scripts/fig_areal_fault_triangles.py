#!/usr/bin/env python
"""(2026-12-02, user: 'take the triangles closest to the fault and generate a timeseries of areal strain for each of the 3 figures')
Areal strain of the 3 GNSS triangles crossed by the 2022 M6.4 fault line (epicentre 40.525 N 124.423 W, az 74, 44 km, as the
paper figures): P161-P159-P160 (W, 8 km of fault inside), P168-P161-P160 (contains Fortuna, 16 km), P167-P168-P160 (E, 6 km).
Series: data/sci/gnss/areal_strain_triangles.csv.gz (scripts/sci_gnss_areal_strain.py; near_clean = CME, steps, seasonal removed).
Long-term 2009-2021 linear trend removed, 30-day running mean, each referenced to the mean of that figure's reference window
(as fig_paper_fortuna2014.py). Grey band = +-1 sd of the 30-day mean on random dates 2009-2021 (no M>=5.5 quake nearby).
Windows and event lines as figures/paper/fig_{fortuna2014,swarm2016,ferndale2022}_nomodel_areal. Output figures/areal_fault_triangles.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

R0 = '/home/seismic/LFE'
TRI = [('P161-P159-P160', 'W end (near the M6.4)', '#1b9e77'), ('P168-P161-P160', 'middle (contains Fortuna)', '#5e3c99'),
       ('P167-P168-P160', 'E end', '#d95f02'),
       ('P159-P158-P160', 'S side, 9 km (2015-16 swarm side)', '#e7298a'),   # 4th triangle: user 2026-12-02 'add one more'
       # ('P161-P168-P169', 'N side, 9 km', '#1f78b4'),   # 5th, removed (user 2026-12-02 'remove blue')
       ('P158-P167-P160', 'SE side, 11 km', '#a6761d')]   # 6th: user 2026-12-02 '160-167-158'
D = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True)[[t[0] for t in TRI]] * 1e9
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
EP = [dict(T=('2013-09-01', '2015-03-01'), REF=('2013-09-01', '2014-02-27'), L=[('2014-03-02', 'swarm starts', '#5e3c99', ':'),
                                                                           ('2014-03-10 05:18', 'M6.8', '#c0392b', '--')],
           ttl='(b) 2014 Fortuna swarm'),
      dict(T=('2015-05-22', '2016-11-22'), REF=('2015-05-22', '2015-12-16'), L=[('2015-12-19', 'swarm starts', '#5e3c99', ':'),
                                                                           ('2016-02-20', 'main burst', '#c0392b', '--')],
           ttl='(c) 2015-16 swarm'),
      dict(T=('2022-03-20', '2023-09-20'), REF=('2022-03-20', '2022-12-15'), L=[('2022-12-20 10:34', 'M6.4', '#c0392b', '--')],
           ttl='(d) 2022 M6.4')]

# remove the 2009-2021 linear trend, 30-day running mean
X = {}
for k in D.columns:
    s = D[k].dropna()
    tt = (s.index - pd.Timestamp('2009-01-01')).days.values / 365.25
    m = (s.index >= '2009-01-01') & (s.index <= '2021-11-30')
    X[k] = (s - np.polyval(np.polyfit(tt[m], s.values[m], 1), tt)).rolling('30D', min_periods=15, center=True).mean().asfreq('D')   # daily: gaps stay gaps
X['mean'] = pd.concat([X[k] for k in D.columns], axis=1).mean(axis=1, skipna=False)   # user 2026-12-02: 'maybe average them'
# noise of a 30-day mean relative to a reference mean ~6 months earlier, random dates
QD = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20'])
rng = np.random.default_rng(5)
sd = {}
for k in list(D.columns) + ['mean']:
    v = []
    for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-09-01').value, pd.Timestamp('2021-06-01').value, 400)).floor('D'):
        if ((QD > t0 - pd.Timedelta(days=240)) & (QD < t0 + pd.Timedelta(days=20))).any():
            continue
        a = X[k][t0 - pd.Timedelta(days=240):t0 - pd.Timedelta(days=60)].mean()
        v.append(X[k].asof(t0) - a)
    sd[k] = np.nanstd(v)
print('1-sd noise of a 30-day mean vs a reference ~2-8 months earlier (nanostrain):', {k: round(v) for k, v in sd.items()})

fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 2.6], wspace=0.25, hspace=0.32)
am = fig.add_subplot(gs[:, 0])
co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
for _, g in co.groupby('seg'):
    am.plot(g.lon, g.lat, color='k', lw=0.8)
for k, lab, c in TRI:
    v = k.split('-')
    am.fill(S.lon[v], S.lat[v], facecolor=c, alpha=0.35, edgecolor=c, lw=1.5)
    for s in v:
        am.plot(S.lon[s], S.lat[s], '^k', ms=7)
        am.text(S.lon[s] + 0.01, S.lat[s] + 0.012, s, fontsize=9)
E, a = (40.525, -124.423), np.radians(74)
kx = 111.195 * np.cos(np.radians(40.5))
am.plot([E[1], E[1] + 44 * np.sin(a) / kx], [E[0], E[0] + 44 * np.cos(a) / 111.195], color='#E69F00', lw=3, solid_capstyle='round')
am.plot(-124.086, 40.586, '*', color='#5e3c99', ms=15, mec='k'); am.text(-124.08, 40.56, 'Fortuna', color='#5e3c99', fontsize=10)  # noqa: E702
am.plot(-124.30, 40.50, 'o', color='#0072B2', ms=8, mec='k'); am.text(-124.29, 40.475, '2015-16 swarm', color='#0072B2', fontsize=9)  # noqa: E702
am.plot(E[1], E[0], '*', color='#c0392b', ms=15, mec='k'); am.text(E[1] - 0.01, E[0] - 0.03, 'M6.4', color='#c0392b', fontsize=10, ha='right')  # noqa: E702
am.set_xlim(-124.5, -123.8); am.set_ylim(40.4, 40.85); am.set_aspect(1 / np.cos(np.radians(40.6)))  # noqa: E702
am.set_title('(a) The 3 GNSS triangles crossed by the\n2022 fault (orange line) + 2 nearby', loc='left', fontsize=11)
for i, ep in enumerate(EP):
    ax = fig.add_subplot(gs[i, 1])
    T0, T1 = pd.Timestamp(ep['T'][0]), pd.Timestamp(ep['T'][1])
    for k, lab, c in TRI + [('mean', 'average of the 5', 'k')]:
        y = X[k][T0 - pd.Timedelta(days=20):T1 + pd.Timedelta(days=20)]
        y = y - X[k][ep['REF'][0]:ep['REF'][1]].mean()
        ax.plot(y.index, y.values, color=c, lw=2.6 if k == 'mean' else 1.0, alpha=1 if k == 'mean' else 0.45,
                zorder=4 if k == 'mean' else 2, label=f'{k}  {lab}' if k != 'mean' else 'average of the 5 triangles')
    s_ = sd['mean']
    ax.axhspan(-2 * s_, 2 * s_, color='0.95', zorder=0, label=f'± 2 sd ({2 * s_:.0f})')
    ax.axhspan(-s_, s_, color='0.86', zorder=0.5, label=f'± 1 sd of the average on random dates ({s_:.0f})')
    for t, l, c, ls in ep['L']:
        ax.axvline(pd.Timestamp(t), color=c, ls=ls, lw=1.2)
        j = [x[0] for x in ep['L']].index(t)
        ha = 'center' if len(ep['L']) == 1 else ('right' if j == 0 else 'left')
        ax.text(pd.Timestamp(t), 1.01, (l + ' ' if ha == 'right' else ' ' + l if ha == 'left' else l), transform=ax.get_xaxis_transform(),
                color=c, fontsize=9, ha=ha, va='bottom')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlim(T0, T1)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))  # noqa: E702
    ax.set_ylabel('areal strain (nanostrain)\n+ = expansion')
    ax.set_title(ep['ttl'], loc='left', fontsize=11, pad=16)
    ax.grid(color='0.93')
    if i == 0:
        ax.legend(loc='lower left', fontsize=8.5, ncol=2)
fig.suptitle('Areal strain of the GNSS triangles on the 2022 fault, and their average (2009-21 trend removed, 30-day mean, '
             'zero = reference window of each figure)', fontsize=12, fontweight='bold', y=0.97)
fig.savefig(f'{R0}/figures/areal_fault_triangles.png', dpi=170, bbox_inches='tight')

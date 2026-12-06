#!/usr/bin/env python
"""(2026-12-03, user: 'there was a 2016 lull ... the number of LFE repeats dropped' -> 'ok' to the figure) FIRST LOOK, not reviewed.
LFE rate 2009-2026 from the Shelly v2 catalogue (data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv), thin cut meancc >= 0.13
(constant completeness; NSta and meancc checked per year in scripts/checks_2026_12_01_02.py lfe_rate_2016).
 (a) network rate: events per 90 days (centred running sum) and per year, with the 2015-16 swarm, M>=5.5 quakes near the MTJ and the
     Roy & Jackson (2026 GRL) coupling-change dates (decrease 2012/2016/2022, increase 2014/2021) marked;
 (b) each family's 1-yr running rate divided by its 2013-2015 mean (families ordered by longitude, W at top), log colour scale;
 (c) map of families coloured by rate ratio 2016-2020 / 2013-2015;
 (d) how unusual: ratio of the mean rate in any 5-yr window to the mean of the 3 yr before it, for every start date 2012-2021
     (overlapping windows, so few independent values; descriptive, not a formal test).
Outputs data/sci/lfe_lull/{family_yearly.csv,network_daily.csv}, figures/lfe_lull_2016.png."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

R0 = '/home/seismic/LFE'
OUT = f'{R0}/data/sci/lfe_lull'
os.makedirs(OUT, exist_ok=True)
C = pd.read_csv(f'{R0}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv')
C = C[C.meancc >= 0.13].copy()
C['t'] = pd.to_datetime(C.rename(columns={'%year': 'year'})[['year', 'month', 'day']])
C = C[C.t >= '2009-01-01']
LOC = pd.read_csv(f'{R0}/data/families/shelly_family_locations.csv').set_index('idnum')
END = C.t.max()
daily = C.groupby('t').size().asfreq('D', fill_value=0)
daily.to_csv(f'{OUT}/network_daily.csv')
r90 = daily.rolling(90, center=True, min_periods=80).sum()
fam = C.groupby(['t', 'idnum']).size().unstack(fill_value=0).asfreq('D', fill_value=0)
f365 = fam.rolling(365, center=True, min_periods=330).sum()
base = fam['2013-01-01':'2015-12-31'].sum() / 3.0
ratio_t = f365 / base
yr = C.groupby([C.t.dt.year, 'idnum']).size().unstack(fill_value=0)
yr.to_csv(f'{OUT}/family_yearly.csv')
rr = fam['2016-01-01':'2020-12-31'].sum() / 5.0 / base
print('families: ratio 2016-20 / 2013-15 median %.2f, < 0.8: %d of %d' % (rr.median(), (rr < 0.8).sum(), len(rr)))
starts = pd.date_range('2012-01-01', '2021-06-01', freq='MS')
dd = []
for s0 in starts:
    a = daily[s0 - pd.DateOffset(years=3):s0 - pd.Timedelta(days=1)].mean()
    b = daily[s0:s0 + pd.DateOffset(years=5) - pd.Timedelta(days=1)]
    if b.index[-1] < s0 + pd.DateOffset(years=5) - pd.Timedelta(days=40):
        continue
    dd.append((s0, b.mean() / a))
DD = pd.Series(dict(dd))
print('5-yr / previous 3-yr ratio: min %.2f at %s; value for Jan 2016: %.2f; median %.2f' % (DD.min(), DD.idxmin().date(), DD['2016-01-01'], DD.median()))

QK = [('2010-01-10', 'M6.5'), ('2012-02-13', 'M5.6'), ('2014-03-10', 'M6.8'), ('2015-01-28', 'M5.7'), ('2016-12-08', 'M6.6'),
      ('2019-06-23', 'M5.6'), ('2020-03-09', 'M5.8'), ('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]
RJ = {'2012-02-13': 'dec', '2014-03-10': 'inc', '2016-12-08': 'dec', '2021-12-20': 'inc', '2022-12-20': 'dec'}
fig = plt.figure(figsize=(16, 18))
gs = fig.add_gridspec(4, 2, width_ratios=[2.6, 1], height_ratios=[1, 1.4, 1.4, 0.9], hspace=0.32, wspace=0.12)
a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[1, 0], sharex=a1); a4 = fig.add_subplot(gs[3, 0], sharex=a1)   # noqa: E702
a5 = fig.add_subplot(gs[2, 0], sharex=a1)                     # deep (family) dv/v terms (user 2026-12-03)
a3 = fig.add_subplot(gs[0:2, 1])
a1.plot(r90.index, r90.values, color='k', lw=1.0, label='LFEs per 90 days (running)')
yy = daily.groupby(daily.index.year).sum()
yy = yy[yy.index <= END.year - (0 if END.month == 12 else 1)]
a1.step(pd.to_datetime(yy.index.astype(str) + '-07-01'), yy.values / 4, where='mid', color='#d95f02', lw=1.6, label='per year / 4')
a1.axvspan(pd.Timestamp('2016-01-01'), pd.Timestamp('2020-12-31'), color='#fde0c5', alpha=0.5, zorder=0, label='2016-2020')
a1.set_ylabel('LFEs (thin catalogue)'); a1.legend(loc='upper left', fontsize=8.5, ncol=3)                                 # noqa: E702
a1.set_title('(a) LFE rate, all 27 families', loc='left', fontsize=11)
order = LOC.loc[ratio_t.columns].sort_values('lon').index
im = a2.pcolormesh(ratio_t.index.append(pd.DatetimeIndex([ratio_t.index[-1] + pd.Timedelta(days=1)])), np.arange(len(order) + 1), ratio_t[order].T.values, cmap='RdBu', norm=LogNorm(0.25, 4), shading='flat')
a2.set_yticks(np.arange(len(order)) + 0.5); a2.set_yticklabels([f'{f:02d}' for f in order], fontsize=7)                  # noqa: E702
a2.set_ylabel('family (W at top)'); a2.invert_yaxis()                                                                         # noqa: E702
a2.set_title('(b) Each family: 1-yr running rate / its 2013-2015 mean (red = fewer, blue = more)', loc='left', fontsize=11)
cb = fig.colorbar(im, ax=a2, orientation='horizontal', fraction=0.05, pad=0.08, shrink=0.5, ticks=[0.25, 0.5, 1, 2, 4]); cb.set_label('rate ratio')    # noqa: E702
cb.ax.set_xticklabels(['0.25', '0.5', '1', '2', '4']); cb.ax.minorticks_off()
# (e) deep (family) term of the LFE-coda dv/v separation (poster_lfe_dvv_separation.py data), drawn only in bins with data
import glob, re  # noqa: E401,E402
SD = f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200'
S = pd.read_csv(f'{SD}/source_series.csv', parse_dates=['date']).set_index('date')
cnt = {}
for fn in glob.glob(f'{R0}/data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m = re.search(r'shelly(\d+)_.*_tau3-7_([A-Z0-9]+)\.csv$', fn)
    if not m or m.group(1) not in S.columns:
        continue
    q = pd.read_csv(fn, parse_dates=['date'], usecols=['date', 'dvv_joint_pct', 'err_joint_pct'])
    q = q[np.isfinite(q.dvv_joint_pct) & np.isfinite(q.err_joint_pct) & (q.dvv_joint_pct.abs() < 1.9)]
    if len(q) >= 5:
        cnt.setdefault(m.group(1), set()).update(q.date)
MS = pd.DataFrame({c: S.index.isin(sorted(cnt.get(c, ()))) for c in S.columns}, index=S.index)
S = S.where(MS)
Sd = pd.DataFrame({f: (S[f'{f:02d}'] if f'{f:02d}' in S.columns else np.nan) for f in order}, index=S.index)
edges = S.index.append(pd.DatetimeIndex([S.index[-1] + (S.index[-1] - S.index[-2])])) - (S.index[1] - S.index[0]) / 2
im2 = a5.pcolormesh(edges, np.arange(len(order) + 1), Sd.T.values, cmap='RdBu', vmin=-0.08, vmax=0.08, shading='flat')
a5.set_yticks(np.arange(len(order)) + 0.5); a5.set_yticklabels([f'{f:02d}' for f in order], fontsize=7)                   # noqa: E702
a5.set_ylabel('family (W at top)'); a5.invert_yaxis()                                                                          # noqa: E702
a5.set_title('(c) Each family: deep (family) term of the LFE-coda dv/v, 60-day bins (red = slower, blue = faster; white = no data)',
             loc='left', fontsize=11)
cb2 = fig.colorbar(im2, ax=a5, orientation='horizontal', fraction=0.05, pad=0.08, shrink=0.5, extend='both', ticks=[-0.08, -0.04, 0, 0.04, 0.08])
cb2.set_label('deep term dv/v (%)')
a4.plot(DD.index, DD.values, '-o', ms=2.5, color='#5e3c99')
a4.axhline(1, color='k', lw=0.6)
a4.set_ylabel('mean of next 5 yr /\nmean of previous 3 yr')
a4.set_title('(e) How unusual: every 5-yr window against the 3 years before it (plotted at the window start)', loc='left', fontsize=11)
for ax in (a1, a2, a5, a4):
    for t, l in QK:
        c = '#c0392b' if t in RJ else '0.5'
        ax.axvline(pd.Timestamp(t), color=c, ls='--', lw=1.0 if t in RJ else 0.7)
        if ax is a1:
            lab = l + ('\n(R&J ' + RJ[t] + ')' if t in RJ else '')
            ax.text(pd.Timestamp(t), 1.01, lab, transform=ax.get_xaxis_transform(), color=c, fontsize=7.5, ha='center', va='bottom')
    ax.axvline(pd.Timestamp('2015-12-19'), color='#0072B2', lw=1.4, ls=':')
    ax.grid(color='0.93')
a1.text(pd.Timestamp('2015-12-19'), 0.92, '2015-16 swarm ', transform=a1.get_xaxis_transform(), color='#0072B2', fontsize=8.5, ha='right')
a4.set_xlim(pd.Timestamp('2009-01-01'), END)
co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
for _, g in co.groupby('seg'):
    a3.plot(g.lon, g.lat, color='k', lw=0.8)
L = LOC.loc[rr.index]
sc = a3.scatter(L.lon, L.lat, c=rr.values, cmap='RdBu', norm=LogNorm(0.25, 4), s=160, marker='*', edgecolor='k', lw=0.5, zorder=4)
for f, r in L.iterrows():
    a3.annotate(f'{f:02d}', (r.lon, r.lat), xytext=(4, 3), textcoords='offset points', fontsize=6.5)
a3.set_xlim(L.lon.min() - 0.05, L.lon.max() + 0.05); a3.set_ylim(L.lat.min() - 0.03, L.lat.max() + 0.03)                     # noqa: E702
a3.set_aspect(1 / np.cos(np.radians(40.06)))
a3.set_title('(d) Rate 2016-2020 / 2013-2015\nper family (log colour as b)', loc='left', fontsize=11)
fig.suptitle('LFE lull 2016-2020 (Shelly v2 catalogue, meancc >= 0.13; first look)', fontsize=13, fontweight='bold', y=0.95)
fig.savefig(f'{R0}/figures/lfe_lull_2016.png', dpi=160, bbox_inches='tight')

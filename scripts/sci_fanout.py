#!/usr/bin/env python
"""(2026-12-03, user: 'turn fanning out into a number and get a timeseries') FIRST LOOK, not reviewed.
Fanning-out statistic of the GNSS areal strain around Fortuna / the 2022 fault.
Triangles: the 5 fault triangles of panel (e) (user 2026-12-03; first version used all 14) from data/sci/gnss/areal_strain_triangles.csv.gz (13 PBO stations, scripts/sci_gnss_areal_strain.py;
near_clean = CME, steps and seasonal removed).
 1. per triangle k and day t:  D_k(t) = mean(t .. t+59 d) - mean(t-60 .. t-1 d)        (same step measure as panel (a))
 2. z_k(t) = (D_k(t) - m_k) / s_k, m_k = median of D_k on quiet days (removes each triangle's long-term rate),  s_k = robust sd of D_k over quiet days 2009-2021 (no M>=5.5 within 100 km, +-90 d)
 3. F(t) = standard deviation across the 5 triangles of z_k(t)     ('fanning out')
    also C(t) = median_k z_k(t) (common, all triangles together) for comparison.
 4. leave-one-station-out: F_-s(t) without the triangles containing station s.
Reference: percentiles of F on quiet days 2009-2021.  Marked: swarm starts 2014-03-02, 2015-12-19, 2022-12-20 M6.4, and other quakes.
Outputs data/sci/gnss/fanout_daily.csv, figures/fanout_timeseries.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
D = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True) * 1e9
TRI5 = ['P161-P159-P160', 'P168-P161-P160', 'P167-P168-P160', 'P159-P158-P160', 'P158-P167-P160']   # user 2026-12-03: 'use the same 5'
D = D[TRI5]                                                                                        # (the 5 fault triangles of panel e)
D = D.asfreq('D')
L = 60
pre = D.rolling(L, min_periods=25).mean().shift(1)                 # mean of t-60 .. t-1
post = D[::-1].rolling(L, min_periods=25).mean()[::-1]             # mean of t .. t+59
DD = post - pre
QK = pd.to_datetime(['2010-01-10', '2010-02-04', '2012-02-13', '2014-03-10', '2015-01-28', '2016-12-08', '2019-06-23', '2020-03-09',
                     '2020-03-18', '2021-07-18', '2021-12-20', '2022-12-20', '2023-01-01', '2024-12-05'])
far = np.ones(len(DD), bool)
for q in QK:
    far &= ~((DD.index > q - pd.Timedelta(days=90)) & (DD.index < q + pd.Timedelta(days=90)))
quiet = far & (DD.index >= '2009-01-01') & (DD.index <= '2021-11-30')
rs = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x, axis=0)), axis=0)   # noqa: E731
s_k = pd.Series(rs(DD[quiet].values), index=DD.columns)
m_k = DD[quiet].median()                                           # each triangle's typical 60-d change (its long-term rate)
Z = (DD - m_k) / s_k
ok = Z.notna().sum(axis=1) >= 4


def spread(Zm):                                                    # 5 triangles: plain standard deviation across triangles
    return Zm.std(axis=1, ddof=1)


F = spread(Z).where(ok)
Cm = Z.median(axis=1).where(ok)
sta = sorted({s for k in Z.columns for s in k.split('-')})
FLO = {s: spread(Z[[k for k in Z.columns if s not in k.split('-')]]).where(ok) for s in sta}
out = pd.DataFrame({'F': F, 'common': Cm, **{f'F_minus_{s}': FLO[s] for s in sta}})
out.to_csv(f'{R0}/data/sci/gnss/fanout_daily.csv')
qF = F[quiet].dropna()
p95, p99 = np.percentile(qF, 95), np.percentile(qF, 99)
print(f'quiet days {len(qF)}; F median {qF.median():.2f}, 95th {p95:.2f}, 99th {p99:.2f}')
EV = [('2014-03-02', '2014 swarm starts', '#5e3c99'), ('2015-12-19', '2015-16 swarm starts', '#0072B2'), ('2022-12-20', '2022 M6.4', '#c0392b')]
for t, lab, _ in EV:
    w = F[pd.Timestamp(t) - pd.Timedelta(days=10):pd.Timestamp(t) + pd.Timedelta(days=60)]
    tm = w.idxmax()
    pct = (qF < w.max()).mean() * 100
    lo = {s: FLO[s][tm] for s in sta if np.isfinite(FLO[s][tm])}
    drop = sorted(lo.items(), key=lambda kv: kv[1])[:3]
    # random-date version of 'max of F within -10..+60 d of a date'
    rng = np.random.default_rng(0)
    qd = F.index[quiet & F.notna().values]
    mx = []
    for d0 in rng.choice(qd, 400):
        mx.append(F[d0 - pd.Timedelta(days=10):d0 + pd.Timedelta(days=60)].max())
    pmax = (np.array(mx) >= w.max()).mean()
    print(f'{lab}: max F {w.max():.2f} on {tm.date()} (quiet-day percentile {pct:.0f}; P(random 70-d window max >= this) = {pmax:.2f}); '
          f'common {Cm[tm]:+.2f}; leave-one-out lowest: ' + ', '.join(f'-{s} {v:.2f}' for s, v in drop))

fig, axs = plt.subplots(3, 1, figsize=(15, 10), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.0, 1.0], hspace=0.12))
a = axs[0]
a.plot(F.index, F.values, color='k', lw=0.8)
a.axhline(p95, color='0.5', ls='--', lw=0.8); a.axhline(p99, color='0.3', ls=':', lw=0.9)                 # noqa: E702
a.text(F.index[-1], p95, ' 95 %', va='center', fontsize=8, color='0.4'); a.text(F.index[-1], p99, ' 99 %', va='center', fontsize=8)  # noqa: E702
a.set_ylabel('fanning out F\n(spread of triangle z)')
a.set_title('(a) How much the 5 fault triangles disagree: spread (sd) of their 60-day strain changes, each in units of its own noise', loc='left', fontsize=11)
b = axs[1]
b.plot(Cm.index, Cm.values, color='#1b9e77', lw=0.8)
b.axhline(0, color='k', lw=0.5)
b.set_ylabel('common change\n(median triangle z)')
b.set_title('(b) What all triangles do together (median z): + = all expand, - = all contract', loc='left', fontsize=11)
c = axs[2]
for s in sta:
    c.plot(FLO[s].index, (F - FLO[s]).values, lw=0.6, label=s)
c.axhline(0, color='k', lw=0.5)
c.set_ylabel('F minus F without\nstation s')
c.set_title('(c) How much each station adds to F (high = that station alone drives the fanning out)', loc='left', fontsize=11)
c.legend(ncol=7, fontsize=7.5, loc='upper left')
for ax in axs:
    for q in QK:
        ax.axvline(q, color='#c0392b', lw=0.5, alpha=0.5)
    for t, lab, col in EV:
        ax.axvline(pd.Timestamp(t), color=col, lw=1.6, ls='--')
        if ax is axs[0]:
            ax.text(pd.Timestamp(t), 1.01, lab, transform=ax.get_xaxis_transform(), color=col, fontsize=9, va='bottom',
                    ha={'2014-03-02': 'right', '2015-12-19': 'left'}.get(t, 'center'))
    ax.grid(color='0.93')
axs[-1].set_xlim(pd.Timestamp('2008-06-01'), pd.Timestamp('2026-11-15'))
fig.suptitle('Fanning out of GNSS areal strain around Fortuna (first look; thin red = other M>=5 quakes)', fontsize=13, fontweight='bold', y=0.96)
fig.savefig(f'{R0}/figures/fanout_timeseries.png', dpi=160, bbox_inches='tight')

# ---- zoom (user 2026-12-03: 'F > 1.62 is reached a few months before the M6.4 ... plot that window')
ZW = (pd.Timestamp('2021-06-01'), pd.Timestamp('2023-06-30'))
fig, axs = plt.subplots(4, 1, figsize=(14, 12), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.8, 1.2, 1.0], hspace=0.14))
sl = slice(*ZW)
axs[0].plot(F[sl].index, F[sl].values, color='k', lw=1.2)
axs[0].axhline(p95, color='0.5', ls='--', lw=0.8); axs[0].axhline(p99, color='0.3', ls=':', lw=0.9)                 # noqa: E702
axs[0].set_ylabel('fanning out F'); axs[0].set_title('(a) Spread of the 5 fault triangles (dashed 95 %, dotted 99 % of quiet days)', loc='left', fontsize=11)  # noqa: E702
axs[1].plot(Cm[sl].index, Cm[sl].values, color='#1b9e77', lw=1.2); axs[1].axhline(0, color='k', lw=0.5)            # noqa: E702
axs[1].set_ylabel('common change\n(median z)'); axs[1].set_title('(b) All 5 together (+ expand, - contract)', loc='left', fontsize=11)  # noqa: E702
TC = {'P161-P159-P160': '#1b9e77', 'P168-P161-P160': '#5e3c99', 'P167-P168-P160': '#d95f02', 'P159-P158-P160': '#e7298a', 'P158-P167-P160': '#a6761d'}
for k in Z.columns:
    axs[2].plot(Z[sl].index, Z[k][sl].values, color=TC[k], lw=1.1, label=k)
axs[2].axhline(0, color='k', lw=0.5); axs[2].legend(ncol=5, fontsize=8, loc='lower left')                         # noqa: E702
axs[2].set_ylabel('60-day strain change\n(z, each triangle)'); axs[2].set_title('(c) Each triangle: mean of the next 60 d minus the previous 60 d, in units of its noise', loc='left', fontsize=11)  # noqa: E702
for s in sta:
    axs[3].plot(FLO[s][sl].index, (F - FLO[s])[sl].values, lw=1.0, label=s)
axs[3].axhline(0, color='k', lw=0.5); axs[3].legend(ncol=6, fontsize=8, loc='upper right')                          # noqa: E702
axs[3].set_ylabel('F minus F without s'); axs[3].set_title('(d) Contribution of each station (P160 is in all 5 triangles, so it cannot be left out)', loc='left', fontsize=11)  # noqa: E702
for ax in axs:
    for t, lab in [('2021-12-20', 'M6.2 Petrolia doublet'), ('2022-12-20', 'M6.4 Ferndale'), ('2023-01-01', 'M5.4')]:
        ax.axvline(pd.Timestamp(t), color='#c0392b', ls='--', lw=1.1)
        if ax is axs[0]:
            ax.text(pd.Timestamp(t), 1.01, lab, transform=ax.get_xaxis_transform(), color='#c0392b', fontsize=9,
                    ha='left' if t == '2023-01-01' else 'right' if t == '2022-12-20' else 'center', va='bottom')
    ax.grid(color='0.93')
axs[-1].set_xlim(*ZW)
fig.suptitle('Fanning out around the 2022 fault, Jun 2021 - Jun 2023 (value at t = change from the 60 d before t to the 60 d after t)',
             fontsize=12, fontweight='bold', y=0.95)
fig.savefig(f'{R0}/figures/fanout_2021_2023.png', dpi=160, bbox_inches='tight')
pk = F['2021-12-01':'2022-06-30']
print(f'early-2022 peak: F {pk.max():.2f} on {pk.idxmax().date()}; z per triangle:', Z.loc[pk.idxmax()].round(2).to_dict(),
      '; F without each station:', {s: round(float(FLO[s][pk.idxmax()]), 2) for s in sta if np.isfinite(FLO[s][pk.idxmax()])})

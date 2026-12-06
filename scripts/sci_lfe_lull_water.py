#!/usr/bin/env python
"""(2026-12-03, user: 'we do have common dv/v term and S shift that tell u water load') FIRST LOOK, not reviewed.
LFE rate (thin catalogue) against our own water-state proxies, per water year (Oct-Sep):
  - common term C(t) of the LFE-coda dv/v separation (srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/common.csv);
  - S-shift: borehole minus short-period-surface S timing, drift-corrected (data/sci/ducellier/timelapse_Sall/diffs.csv, pair BORE-SP,
    kind lag_dc; wet = surface S later = BORE-SP more negative; NOTES 2026-11-27);
  - water-year rain, Eureka (GHCN USW00024213, as fig_paper_fortuna2014.py).
Correlations over water years 2010-2025 are descriptive (16 values, strongly autocorrelated). Output figures/lfe_lull_water.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
L = pd.read_csv(f'{R0}/data/sci/lfe_lull/network_daily.csv', index_col=0, parse_dates=True).iloc[:, 0]
C = pd.read_csv(f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/common.csv', parse_dates=['date']).set_index('date').C
Sd = pd.read_csv(f'{R0}/data/sci/ducellier/timelapse_Sall/diffs.csv', parse_dates=['date'])
S = Sd[(Sd.pair == 'BORE-SP') & (Sd.kind == 'lag_dc')].set_index('date')['mean']
g = pd.read_csv(f'{R0}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
P = (pd.to_numeric(g.PRCP, errors='coerce') / 10).set_axis(g.DATE)


def wy(s, how='mean'):
    k = s.index.year + (s.index.month >= 10)
    return getattr(s.groupby(k), how)()


W = pd.DataFrame({'lfe': wy(L, 'sum'), 'C': wy(C), 'S': wy(S), 'rain': wy(P, 'sum'),
                  'rain_days': P.groupby(P.index.year + (P.index.month >= 10)).count()})
W = W[(W.index >= 2010) & (W.index <= 2025)]
W.loc[W.rain_days < 330, 'rain'] = np.nan
print(W.round(3).to_string())
for c in ('C', 'S', 'rain'):
    m = W[['lfe', c]].dropna()
    print(f'water-year correlation LFE count vs {c}: r = {np.corrcoef(m.lfe, m[c])[0, 1]:+.2f} (n {len(m)})')

fig, axs = plt.subplots(4, 1, figsize=(14, 12), sharex=True, gridspec_kw=dict(hspace=0.15))
r90 = L.rolling(90, center=True, min_periods=80).sum()
axs[0].plot(r90.index, r90.values, color='k', lw=0.9)
axs[0].set_ylabel('LFEs per 90 d')
axs[0].set_title('(a) LFE rate (thin catalogue)', loc='left', fontsize=11)
axs[1].plot(C.index, C.values, '-o', ms=3, color='#1b9e77')
axs[1].axhline(0, color='k', lw=0.5)
axs[1].set_ylabel('common dv/v C(t) (%)')
axs[1].set_title('(b) Common term of the LFE-coda dv/v (mostly shallow, seasonal: wet = slower)', loc='left', fontsize=11)
axs[2].plot(S.index, S.values, '-o', ms=3, color='#7570b3')
axs[2].axhline(0, color='k', lw=0.5)
axs[2].set_ylabel('borehole - surface\nS timing (ms)')
axs[2].set_title('(c) S-shift: borehole minus short-period surface stations (wet = surface S later = more negative)', loc='left', fontsize=11)
wyr = pd.to_datetime((W.index - 1).astype(str) + '-10-01')
axs[3].bar(wyr + pd.Timedelta(days=182), W.rain.values, width=330, color='#0072B2', alpha=0.8)
axs[3].axhline(W.rain.mean(), color='k', lw=0.6, ls='--')
axs[3].set_ylabel('water-year rain,\nEureka (mm)')
axs[3].set_title('(d) Rain per water year (Oct-Sep); dashed = mean 2010-2025', loc='left', fontsize=11)
for ax in axs:
    ax.axvspan(pd.Timestamp('2016-01-01'), pd.Timestamp('2020-12-31'), color='#fde0c5', alpha=0.5, zorder=0)
    for t in ('2021-12-20', '2022-12-20', '2024-12-05'):
        ax.axvline(pd.Timestamp(t), color='#c0392b', ls='--', lw=0.9)
    ax.axvline(pd.Timestamp('2015-12-19'), color='#0072B2', ls=':', lw=1.3)
    ax.grid(color='0.93')
axs[-1].set_xlim(pd.Timestamp('2009-01-01'), pd.Timestamp('2026-06-30'))
fig.suptitle('LFE lull (shaded 2016-2020) against our water-state proxies (first look)', fontsize=13, fontweight='bold', y=0.93)
fig.savefig(f'{R0}/figures/lfe_lull_water.png', dpi=160, bbox_inches='tight')
for c in ('C', 'S', 'rain'):                                       # before the 2021-24 quakes (C has a damage-related decline after 2021)
    m = W.loc[2010:2021, ['lfe', c]].dropna()
    print(f'water years 2010-2021 only: LFE vs {c}: r = {np.corrcoef(m.lfe, m[c])[0, 1]:+.2f} (n {len(m)})')

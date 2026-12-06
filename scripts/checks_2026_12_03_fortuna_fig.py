#!/usr/bin/env python
"""Quick checks for the --onset version of scripts/fig_paper_fortuna2014.py (2026-12-03).
1. The figure's GNSS east loader (resid = CME removed, seasonal removed; each station relative to its Sep-Oct 2013 mean; daily
   network median) reproduces data/sci/fortuna2014_onset/timing_daily_network_median.csv.
2. Other-year series (same calendar span Sep 1 - Mar 9, the re-check's 10 years) and where 2013-14 sits among them.
3. The swarm-location matched-filter selection reproduces swarm_onset_weekly.csv mf_all; how many MF detections match a
   catalogued event within +-5 s.
Run with the base python: /home/seismic/anaconda3/bin/python scripts/checks_2026_12_03_fortuna_fig.py"""
import sys
import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], '--ep', '2014', '--onset']
sys.path.insert(0, '/home/seismic/LFE/scripts')
import fig_paper_fortuna2014 as F  # noqa: E402

import os, pickle
PK = F.CACHE.replace('.pkl', '_onset.pkl')
O = pickle.load(open(PK, 'rb')) if os.path.exists(PK) else F.load_onset()
pickle.dump(O, open(PK, 'wb'))
E = O['gpsE']
T = pd.read_csv(f'{F.R}/data/sci/fortuna2014_onset/timing_daily_network_median.csv', parse_dates=['date']).set_index('date')
for a, b in (('all', 'resid_all_E'), ('near', 'resid_le45km_E'), ('far', 'resid_gt45km_E')):
    x = E[a].reindex(T.index)
    print(f'{a:5s} vs {b}: max |diff| {np.nanmax(np.abs(x.values - T[b].values)):.2e} (n {np.isfinite(x.values).sum()})')
Y = O['years']
print('other years:', list(Y.columns))
sm = lambda s: s.rolling(15, center=True, min_periods=8).mean()  # noqa: E731
y13 = sm(E['all'])
for d in ('2013-12-01', '2014-01-01', '2014-01-21', '2014-01-27', '2014-02-15', '2014-03-01'):
    oy = sm(Y).loc[d]
    print(f'{d}: 2013-14 {y13[d]:+.2f} mm; other years {oy.min():+.2f}..{oy.max():+.2f} (10-90 % {oy.quantile(.1):+.2f}..{oy.quantile(.9):+.2f}); '
          f'below all: {bool(y13[d] < oy.min())}; near-far {sm(E["near"] - E["far"])[d]:+.2f}')
W = pd.read_csv(f'{F.R}/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')
D = O['mf']
wk = D.set_index('time').assign(n=1).n.resample('W-MON', label='left', closed='left').sum().reindex(W.index, fill_value=0)
print('weekly MF counts reproduce swarm_onset_weekly.mf_all:', bool((wk.values == W.mf_all.values).all()), int(wk.sum()), int(W.mf_all.sum()))
print(f'MF detections {len(D)}; matching a catalogued event (+-5 s): {int(D.cat_match.sum())}; MF-only {int((~D.cat_match).sum())}')
print('MF-only with mag >= 1.5:', int(((~D.cat_match) & (D.mag >= 1.5)).sum()))
nov = D[(D.time >= '2013-11-25') & (D.time < '2013-12-02')]
print('late-Nov week: n', len(nov), 'matched', int(nov.cat_match.sum()), 'mag range', nov.mag.min(), nov.mag.max(), 'NaN mags', int(nov.mag.isna().sum()))
print('NaN mags overall', int(D.mag.isna().sum()), 'by scan', D.groupby('scan').mag.apply(lambda x: int(x.isna().sum())).to_dict())
print('outside 2013-09-02..2015-03-01:', int(((D.time < '2013-09-02') | (D.time >= '2015-03-02')).sum()))
print(nov.groupby(nov.time.dt.date).size())

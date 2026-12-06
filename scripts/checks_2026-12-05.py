# 2026-12-05 user: "not much earthquakes before 2014 Jan 27?" -> weekly unflagged fault detections, early 2014, Fortuna x 25-35 vs rest
import pandas as pd
c = pd.read_csv('data/sci/ferndale_mf/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier', 'x', 'y', 'z', 'tgroup', 'n_sta_day'], parse_dates=['time'])
f = c[c.fault & ~c.flagged]; s = f[f.time < '2014-04-15']; fort = s.x.between(25, 35)
a = s.set_index('time').resample('W-MON', label='left', closed='left').size()
b = s[fort].set_index('time').resample('W-MON', label='left', closed='left').size()
print(pd.concat([a, b, a - b], axis=1, keys=['all', 'fortuna', 'rest']).fillna(0).astype(int).to_string())
# same weeks split by tier, plus median ratio / nsta for the Fortuna patch
import numpy as np
s2 = s.copy(); s2['wk'] = s2.time.dt.to_period('W-SUN').dt.start_time
s2['fort'] = s2.x.between(25, 35)
print(s2[s2.fort].groupby(['wk', 'tier']).size().unstack(fill_value=0).to_string())
print(s2[~s2.fort].groupby(['wk', 'tier']).size().unstack(fill_value=0).to_string())

#!/usr/bin/env python
"""(2026-12-03, user: 'is the Jan 27 start a quality-threshold-based date?') Weekly swarm-location template-matching detections
(data/sci/fortuna2014_tremor/mf_swarm_detections.csv, other agent's output, read only) counted at increasing detection quality
(ratio = meancc / threshold >= 1.0, 1.25, 1.5, 2.0, 3.0) and for templates in the swarm group only; onset rule as in mf_onset.json
(first of >= 5 consecutive weeks >= N) scanned over N. Prints weekly counts Nov 2013 - Mar 2014."""
import pandas as pd

D = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_tremor/mf_swarm_detections.csv', parse_dates=['time'])
print('template groups:', D.tgroup.value_counts().to_dict())
D = D[(D.time >= '2013-09-02') & (D.time < '2014-04-07')]
wk = D.time.dt.to_period('W-SUN').dt.start_time
out = {}
for r in (1.0, 1.25, 1.5, 2.0, 3.0):
    out[f'ratio>={r}'] = D[D.ratio >= r].groupby(wk[D.ratio >= r]).size()
W = pd.DataFrame(out).fillna(0).astype(int)
print(W.loc['2013-10-28':'2014-03-10'].to_string())


def onset(s, n, run=5):
    s = s.asfreq('W-MON', fill_value=0) if s.index.freq is None else s
    ok = (s >= n).astype(int).values
    for i in range(len(ok) - run + 1):
        if ok[i:i + run].all():
            return s.index[i].date()
    return None


for c in W.columns:
    s = W[c]
    pre = s[:'2014-01-26'].max()
    th = [n for n in range(2, 80) if onset(s, n) is not None]
    print(f'{c}: pre-27-Jan max/week {pre}; onset at N = pre max + 1: {onset(s, pre + 1)}; '
          f'week of 27 Jan {s.get(pd.Timestamp("2014-01-27"), 0)}, 3 Feb {s.get(pd.Timestamp("2014-02-03"), 0)}')

# NOTE (2026-12-03): the counts above use ALL fault-box templates (10,603 fault_box + aftershock-group detections), NOT the
# swarm-location selection behind the onset rule. The onset uses data/sci/fortuna2014_tremor/swarm_onset_weekly.csv
# (sci_fortuna_tremor_onset.py: detections at the swarm location). Quality check on that table:
S = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')
print(S.loc['2013-10-28':'2014-03-10'].to_string())
for c in ('mf_all', 'mf_ratio_ge2', 'mf_ratio_ge3'):
    s = S[c]
    pre = s['2013-12-02':'2014-01-20'].max()
    print(f'{c}: max/week 2 Dec-20 Jan {pre}; late-Nov week {s.get(pd.Timestamp("2013-11-25"))}; 27 Jan {s.get(pd.Timestamp("2014-01-27"))}; '
          f'next 4 weeks {s["2014-02-03":"2014-02-24"].tolist()}')

# Daily, swarm-location templates (x 24-34 km, |y| < 6 km, fault_box group; low-FI near-fault scan not included here),
# deduplicated +-3 s, ratio >= 2 and >= 3, 2013-09-01 .. 2014-02-16; plus the full weekly table from Sep 2013.
print(S.loc[:'2013-10-28'].to_string())
T = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_tremor/mf_swarm_templates.csv')
sw = set(T[(T.x.between(24, 34)) & (T.y.abs() < 6) & (T.group == 'fault_box')].id)
A = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_tremor/mf_swarm_detections.csv', parse_dates=['time'])
A = A[A.template.isin(sw) & (A.time >= '2013-09-01') & (A.time < '2014-02-17')].sort_values('time')
A = A[A.time.diff().dt.total_seconds().fillna(99) > 3]
for r in (2.0, 3.0):
    d = A[A.ratio >= r]
    print(f'ratio >= {r}: {len(d)} detections; dates:', ', '.join(f'{t:%Y-%m-%d}' for t in d.time[d.time < '2014-02-03']))

"""Checks for S6/S7 (2026-12-03). end: s1_post end date vs the swarm-location matched-filter weekly counts (other agent's
data/sci/fortuna2014_tremor/swarm_onset_weekly.csv; read only). Same rule as the reviewed onset (>= 30 detections / week):
end = start of the first run of >= 3 consecutive weeks below 30 after the onset."""
import sys
import pandas as pd

if 'end' in sys.argv or len(sys.argv) == 1:
    w = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start'])
    w = w[w.week_start >= '2014-01-27'].reset_index(drop=True); lo = (w.mf_all < 30).values
    end = next(w.week_start[i] for i in range(len(w) - 2) if lo[i] and lo[i + 1] and lo[i + 2])
    print(f'MF weekly counts: last weeks >= 30 before the end: {w[(w.week_start < end)].tail(3)[["week_start", "mf_all"]].values.tolist()}')
    print(f'end (first of >= 3 weeks < 30): {end.date()}; catalogue end used before: 2014-08-29 '
          f'(MF weeks 2014-08-29..{end.date()}: {int(w[(w.week_start >= "2014-08-25") & (w.week_start < end)].mf_all.sum())} detections, '
          f'{int(w[(w.week_start >= "2014-01-27") & (w.week_start < end)].mf_all.sum())} in total)')

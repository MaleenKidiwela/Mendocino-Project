#!/usr/bin/env python3
"""Extra reports for the combined-catalogue cc product (plans/ferndale_combined_cc_review.md, change 6 and recommendations):
events per station without a pre-alignment group (o = 0; associator origins > 3 s off cannot be pre-aligned), per group
(ours / new); close-origin pairs (< 70 s) within 1.5 km; dt.cc rows involving M >= 4.5 events.
Usage: python -I scripts/sci_fd_combined_cc_extra.py [OUT_DIR]"""
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/seismic/LFE/data/sci/ferndale_ccdt_combined'
Pr = pd.read_parquet(f'{OUT}/prealign.parquet')
Pr['src'] = np.where(Pr.evid < 900000000, 'ours', 'new')
g = Pr.groupby('src').agg(event_station=('o_s', 'size'), no_group=('group', lambda x: int((x == 0).sum())))
g['frac_no_group'] = g.no_group / g.event_station
print('== pre-alignment: event x station rows without a group (o = 0)')
print(g.to_string())
pe = Pr.groupby(['src', 'evid']).group.apply(lambda x: (x > 0).sum())
for s in ('ours', 'new'):
    q = pe.loc[s]
    print(f'{s}: events {len(q)}, pre-aligned at no station {int((q == 0).sum())}, at < 3 stations {int((q < 3).sum())}')
big = Pr[(Pr.group > 0) & (Pr.o_s.abs() > 0.5)]
print(f'pre-aligned rows with |o| > 0.5 s: ours {int((big.src == "ours").sum())}, new {int((big.src == "new").sum())}')
miss = Pr[(Pr.group == 0) & (Pr.n_edge >= 2) & (Pr.n_edge >= 0.5 * Pr.n_coarse)]
print(f'event x station possibly > 3 s off (no group, >= half of coarse lags at the edge): {len(miss)} '
      f'({miss.evid.nunique()} events; new {int((miss.src == "new").sum())} rows)')

D = pd.read_parquet(f'{OUT}/measurements.parquet', columns=['evid_i', 'evid_j', 'close_origin'])
print(f'\n== close-origin pairs (< 70 s) measured within 1.5 km: {D[D.close_origin].groupby(["evid_i", "evid_j"]).ngroups}')

Ev = pd.read_parquet(f'{OUT}/events.parquet')
mag = Ev.set_index('evid').mag
rows, a, b = [], None, None
for ln in open(f'{OUT}/dt.cc'):
    p = ln.split()
    if ln.startswith('#'):
        a, b = int(p[1]), int(p[2])
    else:
        rows.append((a, b, p[0], p[3], float(p[2])))
C = pd.DataFrame(rows, columns=['i', 'j', 'sta', 'ph', 'w'])
C['mi'], C['mj'] = mag.reindex(C.i).values, mag.reindex(C.j).values
L = C[(C.mi >= 4.5) | (C.mj >= 4.5)]
print(f'\n== dt.cc rows involving M >= 4.5 events: {len(L)} rows, {L.groupby(["i", "j"]).ngroups} pairs')
if len(L):
    print(L.groupby(['i', 'j']).agg(mi=('mi', 'first'), mj=('mj', 'first'), n=('w', 'size'),
                                    stations=('sta', lambda x: ','.join(sorted(set(x))))).to_string())
print('M >= 4.5 events in the set:', Ev[Ev.mag >= 4.5][['evid', 'mag', 'time']].to_string(index=False))

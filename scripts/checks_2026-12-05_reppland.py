#!/usr/bin/env python3
"""Quick checks for the review of plans/ferndale_mf_repeaters_plan.md (2026-12-05). Read-only, 1 CPU.
1 primary event set size; 2 overlap with the existing fixed_90 repeater catalogue; 3 candidate-pair counts for the full
rule (<= 5 km horiz, |dz| <= 5 km, |dM| <= 0.5) vs the plan's pruned first pass; 4 inter-event distances within existing
fixed_90 families (does a 1-2 km first-pass cut lose them?); 5 short-interval pairs (window overlap)."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = '/home/seismic/LFE'
d = pd.read_csv(f'{R}/data/sci/ferndale_mf/prod_catalog.csv')
p = d[d.fault & ~d.flagged & d.tier.isin(['HIGH', 'MEDIUM'])].reset_index(drop=True)
p['t'] = pd.to_datetime(p.time)
print('1 primary', len(p))
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
cid = pd.to_numeric(p.cat_id.astype(str).str.replace('nc', '', regex=False), errors='coerce')
m = cid.isin(C.EventID)
fam = C.set_index('EventID').fixed_90
print('2 primary with cat_id', int(cid.notna().sum()), 'in repeater cat', int(m.sum()),
      'in a fixed_90 family', int((fam.reindex(cid[m]).values >= 0).sum()))
# all events (any tier) with cat_id in fixed_90 families
cid_all = pd.to_numeric(d.cat_id.astype(str).str.replace('nc', '', regex=False), errors='coerce')
mm = cid_all.isin(C.EventID)
print('  all-tier cat_id in fixed_90 family', int((fam.reindex(cid_all[mm]).values >= 0).sum()),
      'of fixed_90 family events in total', int((C.fixed_90 >= 0).sum()))
fx = C.set_index('EventID')
inbox = fx.reindex(cid_all[mm]).fixed_90
print('  fixed_90 families touched by MF events (any tier)', inbox[inbox >= 0].nunique(),
      '; MF tier of those events', d.tier[mm.values][(fam.reindex(cid_all[mm]).values >= 0)].value_counts().to_dict())
# 3 pair counts
x, y, z = p.x.values, p.y.values, p.z.values
M = p.mag_mf.values
tr = cKDTree(np.c_[x, y])
I = tr.query_pairs(5.0, output_type='ndarray')
i, j = I[:, 0], I[:, 1]
ok = (np.abs(z[i] - z[j]) <= 5) & ~(np.abs(M[i] - M[j]) > 0.5)
i, j = i[ok], j[ok]
print('3 full-rule candidate pairs', len(i))
td = np.hypot(p.tx.values[i] - p.tx.values[j], p.ty.values[i] - p.ty.values[j])
dd = np.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 + (z[i] - z[j]) ** 2)
same = p.tid.values[i] == p.tid.values[j]
first = (td <= 2) | (dd <= 1)
print('  same template', int(same.sum()), '; first pass (tpl<=2 km or loc<=1 km)', int(first.sum()))
dt = np.abs((p.t.values[i] - p.t.values[j]) / np.timedelta64(1, 's'))
print('5 pairs dt<10 s', int((dt < 10).sum()), 'dt<120 s', int((dt < 120).sum()))
yr = p.t.dt.year.values[i]
print('  pairs by year of first event', pd.Series(yr).value_counts().sort_index().to_dict())
# 4 inter-event distances within existing fixed_90 families (NCEDC locations)
c = C[C.fixed_90 >= 0]
xs = (c.Longitude.values + 124) * 111.195 * np.cos(np.radians(40.3))
ys = (c.Latitude.values - 40.3) * 111.195
out = []
for _, g in c.groupby('fixed_90'):
    k = g.index
    xx, yy, zz = xs[c.index.get_indexer(k)], ys[c.index.get_indexer(k)], g.depth.values
    for a in range(len(g)):
        for b in range(a + 1, len(g)):
            out.append((np.hypot(xx[a] - xx[b], yy[a] - yy[b]), abs(zz[a] - zz[b])))
o = np.array(out)
print('4 fixed_90 same-family pairs', len(o), 'horiz dist quantiles 50/90/99',
      np.round(np.quantile(o[:, 0], [.5, .9, .99]), 2), 'frac >1 km', round(float((o[:, 0] > 1).mean()), 3),
      'frac >2 km', round(float((o[:, 0] > 2).mean()), 3))
# 6 breakdown of the pruned first pass (located = loc_ok dt.cc relative location)
lo = p.loc_ok.values.astype(bool)
both = lo[i] & lo[j]
for r in (0.3, 0.5, 1.0):
    print(f'6 both located & 3-D sep <= {r} km', int((both & (dd <= r)).sum()))
print('  pairs with an unlocated event', int((~both).sum()), '; of these template dist <= 2 km', int((~both & (td <= 2)).sum()),
      '<= 0.5 km', int((~both & (td <= 0.5)).sum()))
print('  both located, tpl <= 2 km but sep > 1 km', int((both & (td <= 2) & (dd > 1)).sum()))

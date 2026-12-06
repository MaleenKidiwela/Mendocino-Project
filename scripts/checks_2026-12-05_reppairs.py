"""Candidate-pair counts for the MF repeater search (2026-12-05): HIGH+MEDIUM unflagged fault detections above the
period completeness, pairs within d km (MF location, template location if unlocated) and |dM| <= 0.5."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
D = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_mf/prod_catalog.csv', parse_dates=['time'], low_memory=False)
E = D[D.fault & ~D.flagged & D.tier.isin(['HIGH', 'MEDIUM'])].copy()
print('HIGH+MEDIUM unflagged', len(E), 'mag quantiles', E.mag_mf.quantile([.1, .5, .9]).round(2).to_dict())
for mmin in (None, 0.5, 0.6):
    F = E if mmin is None else E[E.mag_mf >= mmin]
    xyz = F[['x', 'y', 'z']].values
    t = cKDTree(xyz)
    m = F.mag_mf.values
    for d in (0.5, 1.0, 2.0, 5.0):
        pr = t.query_pairs(d, output_type='ndarray')
        ok = np.abs(m[pr[:, 0]] - m[pr[:, 1]]) <= 0.5
        same = F.tid.values[pr[ok, 0]] == F.tid.values[pr[ok, 1]]
        print(f'Mmin {mmin} n {len(F)} d<={d} km: pairs {ok.sum():,} (same template {same.mean():.2f})')

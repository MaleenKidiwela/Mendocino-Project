#!/usr/bin/env python3
"""Held-out injection donors for the dense template set (amendment 1): catalogued events NOT among the template
candidates, M <= 3, cut from their continuous days on disk, up to 10 per year -> BASE/inject_donors.pkl,
data/sci/ferndale_mf/inject_donors.csv.  Usage: python -I scripts/sci_fd_mf_donors.py"""
import sys, pickle; sys.path.insert(0, '/home/seismic/LFE/scripts')
import pandas as pd, numpy as np
import sci_fd_mf_common as C, sci_fd_mf_inject as I
tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
R = I.donors(tp)
on = [all(C.day_status(c, t.floor('D')) in ('ok', 'empty') for c in C.DL_CODES) for t in R.t]
R = R[on]
print('donors available on disk', len(R), 'years', R.t.dt.year.value_counts().sort_index().to_dict())
R = R[R.mag <= 3.0]
R = R.groupby(R.t.dt.year, group_keys=False).apply(lambda g: g.sample(min(10, len(g)), random_state=1))
Dn = [I.cut_donor(r) for r in R.itertuples()]
Dn = [d for d in Dn if len(d['wf']) >= 15]
pickle.dump(Dn, open(f'{C.BASE}/inject_donors.pkl', 'wb'))
pd.DataFrame([{k: v for k, v in d.items() if k != 'wf'} | dict(nchan=len(d['wf'])) for d in Dn]).to_csv(f'{C.OUT}/inject_donors.csv', index=False)
print(len(Dn), 'donors; mag', np.round(np.percentile([d['mag'] for d in Dn], [0, 50, 100]), 2))

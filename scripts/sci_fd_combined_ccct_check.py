#!/usr/bin/env python3
"""Acceptance test of the origin reference (plans/ferndale_combined_cc_review.md, change 1): dt.cc vs dt.ct on common
pair x station x phase rows, per group (ours-ours, mixed, new-new). h = per-event pick shift of the v2 phase file
(t_hypoDD.pha - t_header; 0 for our events). With the right reference, dt.cc - dt.ct has a median of a few ms and no trend
with h_i - h_j; against the v1 dt.ct (unshifted Mohanna picks) the slope should be near +1 (dt.ct_v1 = dt.ct_v2 - (h_i - h_j),
so d_v1 = d_v2 + (h_i - h_j); sign corrected after plans/ferndale_combined_cc_code_review.md).
Usage: python -I scripts/sci_fd_combined_ccct_check.py DT_CC DT_CT_V2 [DT_CT_V1]"""
import sys

import numpy as np
import pandas as pd

B = '/home/seismic/LFE/data/sci/ferndale_hypodd'


def read_dt(fn, cc):
    rows, a, b = [], None, None
    for ln in open(fn):
        p = ln.split()
        if ln.startswith('#'):
            a, b = int(p[1]), int(p[2])
        elif cc:
            rows.append((a, b, p[0], p[3], float(p[1])))
        else:
            rows.append((a, b, p[0], p[4], float(p[1]) - float(p[2])))
    D = pd.DataFrame(rows, columns=['i', 'j', 'sta', 'ph', 'dt'])
    sw = D.i > D.j                                             # canonical order i < j
    D.loc[sw, ['i', 'j']] = D.loc[sw, ['j', 'i']].values
    D.loc[sw, 'dt'] *= -1
    return D


def first_pick(fn):
    out, cur = {}, None
    for ln in open(fn):
        if ln.startswith('#'):
            cur = int(ln.split()[-1])
        elif cur not in out:
            out[cur] = (ln.split()[0], ln.split()[3], float(ln.split()[1]))
    return out


p1, p2 = first_pick(f'{B}/combined_inputs/phase.pha'), first_pick(f'{B}/combined_inputs_v2/phase.pha')
h = pd.Series({e: p2[e][2] - p1[e][2] for e in p2})
C = read_dt(sys.argv[1], True)
for k, fn in enumerate(sys.argv[2:]):
    T = read_dt(fn, False)
    M = C.merge(T, on=['i', 'j', 'sta', 'ph'], suffixes=('_cc', '_ct'))
    M['d'] = M.dt_cc - M.dt_ct
    M['dh'] = h.reindex(M.i).values - h.reindex(M.j).values
    M['grp'] = np.select([(M.i < 9e8) & (M.j < 9e8), (M.i >= 9e8) & (M.j >= 9e8)], ['ours-ours', 'new-new'], 'mixed')
    print(f'\n== {fn}: common rows {len(M)} of {len(C)} dt.cc rows')
    rows = []
    for g, q in M.groupby('grp'):
        for ph, r in q.groupby('ph'):
            big = r.dh.abs() > 0.05
            sl = np.polyfit(r.dh[big], r.d[big], 1)[0] if big.sum() > 20 else np.nan
            rows.append(dict(group=g, phase=ph, n=len(r), med_ms=1e3 * r.d.median(),
                             mad_ms=1e3 * 1.4826 * (r.d - r.d.median()).abs().median(),
                             corr=np.corrcoef(r.dt_cc, r.dt_ct)[0, 1], n_dh_gt50ms=int(big.sum()), slope_vs_dh=sl))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

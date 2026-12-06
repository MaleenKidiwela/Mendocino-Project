#!/usr/bin/env python3
"""Pick bias of the Mohanna et al. ML picks relative to our NCEDC picks, from the cross-correlation data (test of open point 1
of the combined cc run, coordinator 2026-12-02), and phase file combined_inputs_v3 = v2 with the bias removed.

For a mixed pair (i = our event, j = Mohanna event) at a station and phase, d = dt.cc - dt.ct = (tt_i - tt_j)_cc - (tt_i - tt_j)_picks
= tt_j(pick) - tt_j(true) if our picks are the reference: d is the lateness of the Mohanna pick. Rows: dt.cc of
data/sci/ferndale_ccdt_combined (dt relative to the phase-file headers) and dt.ct of run_combined_v2_d400 (v2 picks).
Estimate per station and phase = median of d; uncertainty = bootstrap over Mohanna events (cluster bootstrap, 300 draws).
Rule (set before looking at the result):
  network value = median of all rows of the phase; it is applied when |value| > 3 bootstrap SE, else 0.
  per-station values are used when the station estimates are heterogeneous (chi2 / dof of the station medians about the
  network value, with their bootstrap SE, > 2) for stations with >= 200 rows and SE <= 10 ms; other stations (and stations
  without cc rows) get the network value.
Correction: Mohanna pick tt' = tt - b(station, phase). Our picks and all headers unchanged.
-> data/sci/ferndale_hypodd/combined_inputs_v3/{phase.pha, station.dat, selected.csv}, pick_bias.csv
--rule review (code review plans/ferndale_combined_cc_code_review.md, fix 1): b = median of d per station-phase with >= 100
  rows, else the phase median (all rows of the phase); no significance or heterogeneity test.
--weight W (fix 2): weight of every Mohanna pick (default: unchanged, 1.0); our graded weights unchanged.
--out DIR (default combined_inputs_v3)
The bias is estimated from the v2 dt.ct and the delivered dt.cc in every case (corrections are relative to v2 picks).
Usage: python -I scripts/sci_fd_combined_pickbias.py [--rule v3|review] [--weight W] [--out DIR]"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
B = f'{R0}/data/sci/ferndale_hypodd'
ap = argparse.ArgumentParser()
ap.add_argument('--rule', choices=['v3', 'review'], default='v3')
ap.add_argument('--weight', type=float, default=None)
ap.add_argument('--out', default=f'{B}/combined_inputs_v3')
A = ap.parse_args()
V2, V3 = f'{B}/combined_inputs_v2', A.out
sys.argv = [sys.argv[0], f'{R0}/data/sci/ferndale_ccdt_combined/dt.cc', f'{B}/run_combined_v2_d400/dt.ct']
src = open(f'{R0}/scripts/sci_fd_combined_ccct_check.py').read()
g = {}
exec(src[:src.index('p1, p2 =')], g)                              # read_dt only
C, T = g['read_dt'](sys.argv[1], True), g['read_dt'](sys.argv[2], False)
M = C.merge(T, on=['i', 'j', 'sta', 'ph'], suffixes=('_cc', '_ct'))
M = M[(M.i < 900000000) & (M.j >= 900000000)].copy()               # i = ours, j = Mohanna (ids order = canonical order)
M['d'] = M.dt_cc - M.dt_ct
rng = np.random.default_rng(1)


def boot_median(q, nb=300):
    ev = q.j.values
    u, inv = np.unique(ev, return_inverse=True)
    d = q.d.values
    order = np.argsort(inv)
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    ds = d[order]
    out = []
    for _ in range(nb):
        pick = rng.integers(0, len(u), len(u))
        x = np.concatenate([ds[starts[k]:starts[k + 1]] for k in pick])
        out.append(np.median(x))
    return float(np.median(d)), float(np.std(out)), len(u)


rows = []
net = {}
for ph, q in M.groupby('ph'):
    m, se, ne = boot_median(q)
    net[ph] = (m, se)
    rows.append(dict(ph=ph, sta='ALL', n=len(q), n_ev=ne, med_ms=1e3 * m, se_ms=1e3 * se))
    for s, r in q.groupby('sta'):
        if len(r) >= 30:
            m_, se_, ne_ = boot_median(r)
            rows.append(dict(ph=ph, sta=s, n=len(r), n_ev=ne_, med_ms=1e3 * m_, se_ms=1e3 * se_))
E = pd.DataFrame(rows)
bias = {}
for ph in ('P', 'S') if A.rule == 'review' else ():
    m, se = net[ph]
    st = E[(E.ph == ph) & (E.sta != 'ALL') & (E.n >= 100)]
    bias[ph] = (m, dict(zip(st.sta, st.med_ms / 1e3)))
    print(f'{ph} (review rule): phase median {1e3 * m:+.1f} +- {1e3 * se:.1f} ms; {len(st)} stations with >= 100 rows get their own value')
    E.loc[E.ph == ph, 'applied_ms'] = [1e3 * bias[ph][1].get(s, m) for s in E[E.ph == ph].sta]
for ph in ('P', 'S') if A.rule == 'v3' else ():
    m, se = net[ph]
    nv = m if abs(m) > 3 * se else 0.0
    st = E[(E.ph == ph) & (E.sta != 'ALL') & (E.n >= 200) & (E.se_ms <= 10)]
    chi = float((((st.med_ms - 1e3 * m) / st.se_ms) ** 2).sum() / max(len(st) - 1, 1))
    per = chi > 2
    print(f'{ph}: network {1e3 * m:+.1f} +- {1e3 * se:.1f} ms (applied {1e3 * nv:+.1f}); {len(st)} well-determined stations, '
          f'heterogeneity chi2/dof {chi:.1f} -> {"per-station values" if per else "one network value"}')
    bias[ph] = (nv, dict(zip(st.sta, st.med_ms / 1e3)) if per else {})
    E.loc[E.ph == ph, 'applied_ms'] = [1e3 * bias[ph][1].get(s, nv) for s in E[E.ph == ph].sta]
print(E.round(1).to_string(index=False))

os.makedirs(V3, exist_ok=True)
for f in ('station.dat', 'selected.csv'):
    shutil.copy(f'{V2}/{f}', f'{V3}/{f}')
E.to_csv(f'{V3}/pick_bias.csv', index=False)
n, cur, out = {'P': 0, 'S': 0}, None, []
for ln in open(f'{V2}/phase.pha'):
    if ln.startswith('#'):
        cur = int(ln.split()[-1])
        out.append(ln)
        continue
    p = ln.split()
    if cur >= 900000000 and p[3] in bias:
        nv, per = bias[p[3]]
        b = per.get(p[0], nv)
        w = float(p[2]) if A.weight is None else A.weight
        if b != 0 or A.weight is not None:
            ln = f'{p[0]:<8s} {float(p[1]) - b:8.3f} {w:6.3f} {p[3]}\n'
            n[p[3]] += b != 0
    out.append(ln)
open(f'{V3}/phase.pha', 'w').write(''.join(out))
print('Mohanna picks corrected:', n, '; Mohanna pick weight:', A.weight if A.weight is not None else 'unchanged', '->', V3)

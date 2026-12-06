#!/usr/bin/env python3
"""Open point of plans/ferndale_combined_cc_code_review.md: S-pick bias of the Mohanna et al. picks from the same quakes in both
catalogues (-45 ms) vs from cc - ct on mixed pairs (-12 ms). Duplicates = combined.csv rows whose sources contain 'ours' and a
Mohanna id. For each duplicate quake and station-phase picked in both: d = absolute Mohanna pick time (their hypoDD.pha header
+ tt) - absolute NCEDC pick time (our run/phase.pha header + tt). Split by our NCEDC pick weight (pick class: 1.0, 0.75, 0.5,
<= 0.375) and by M; per-event medians as well (an event-level offset would be an origin issue, not a pick issue).
Station code '1582' (Mohanna) compared with 15820/15821 by date. Prints tables."""
import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
MO = f'{R0}/data/catalogs/mohanna2025_zenodo17860174/extract/repo_v1/Seismicity'
MOF = {'F': f'{MO}/Ferndale/hypoDD_dtct_relocation/hypoDD.pha', 'M': f'{MO}/Mendocino/GrowClust_relocation/Inputs_GrowClust/IN/hypoDD.pha'}


def read_pha(fn):
    ev, hdr, cur = {}, {}, None
    for ln in open(fn):
        p = ln.split()
        if ln.startswith('#'):
            cur = p[-1]
            hdr[cur] = pd.Timestamp(year=int(p[1]), month=int(p[2]), day=int(p[3]), hour=int(p[4]), minute=int(p[5])) + \
                pd.Timedelta(seconds=float(p[6]))
            ev[cur] = []
        elif cur is not None and p:
            ev[cur].append((p[0], float(p[1]), float(p[2]), p[3]))
    return ev, hdr


ours, ohdr = read_pha(f'{R0}/data/sci/ferndale_hypodd/run/phase.pha')
mo = {k: read_pha(v) for k, v in MOF.items()}
C = pd.read_csv(f'{R0}/data/sci/combined_catalog/combined.csv')
C = C[C.sources.str.contains('ours') & C.sources.str.contains('mohanna')]
rows = []
for r in C.itertuples():
    oid = str(int(r.ours_id))
    sid = r.mohanna_id if isinstance(r.mohanna_id, str) and r.mohanna_id else r.mohanna_unreloc_id
    if oid not in ours or not isinstance(sid, str):
        continue
    ev, hd = mo[sid[0]]
    if sid[1:] not in ev:
        continue
    t0o, t0m = ohdr[oid], hd[sid[1:]]
    op = {(s, ph): (tt, w) for s, tt, w, ph in ours[oid]}
    for s, tt, w, ph in ev[sid[1:]]:
        s2 = s
        if s == '1582':
            s2 = '15821' if pd.Timestamp('2018-10-19') <= t0o < pd.Timestamp('2024-12-10') else '15820'
        if (s2, ph) in op:
            tto, wo = op[(s2, ph)]
            d = (t0m - t0o).total_seconds() + tt - tto
            rows.append((oid, sid, r.mag, s2, ph, wo, d))
D = pd.DataFrame(rows, columns=['ours', 'mo', 'mag', 'sta', 'ph', 'w_ncedc', 'd'])
D = D[D.d.abs() < 1.0]                                         # gross mismatches (wrong phase) out
D['wcls'] = pd.cut(D.w_ncedc, [0, 0.4, 0.6, 0.8, 1.01], labels=['<=0.375', '0.5', '0.75', '1.0'])
print(f'{D.ours.nunique()} duplicate quakes, {len(D)} common picks (|d| < 1 s)')
f = lambda x: pd.Series(dict(n=len(x), med_ms=1e3 * x.median(), mad_ms=1e3 * 1.4826 * (x - x.median()).abs().median()))
print('\n== by phase x NCEDC pick weight (d = Mohanna - NCEDC, ms)')
print(D.groupby(['ph', 'wcls'], observed=True).d.apply(f).unstack().round(1).to_string())
print('\n== by phase x magnitude')
D['mcls'] = pd.cut(D.mag, [-1, 2.5, 3.5, 9])
print(D.groupby(['ph', 'mcls'], observed=True).d.apply(f).unstack().round(1).to_string())
print('\n== per-event medians (S - P difference per event removes any origin offset)')
E = D.groupby(['ours', 'ph']).d.median().unstack()
E = E.dropna()
print(f'events with both: {len(E)}; median P {1e3 * E.P.median():.1f} ms, S {1e3 * E.S.median():.1f} ms, S - P {1e3 * (E.S - E.P).median():.1f} ms')
print('\n== S by station (>= 20 picks)')
q = D[D.ph == 'S'].groupby('sta').d.apply(f).unstack()
print(q[q.n >= 20].round(1).to_string())

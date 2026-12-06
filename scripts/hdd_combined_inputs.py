"""hypoDD inputs for the COMBINED catalogue in the Ferndale box (user 2026-12-02: 'if it's quick, do hypoDD on the combined catalog').
Events: data/sci/combined_catalog/combined.csv within x -15..50, y -12..8 km, 0-40 km (same box as scripts/hdd_select.py) that have
phase picks:
  - events in our set (sources contain 'ours'): our NCEDC picks (data/sci/ferndale_hypodd/run/phase.pha), our event id;
  - otherwise events from Mohanna et al. (GrowClust relocated or not): their ML picks (hypoDD.pha of the Ferndale and the Mendocino
    sequence in the Zenodo 17860174 archive), id = 900000000 + n (Ferndale) / 905000000 + n (Mendocino).
  Liu-only and Guo-only events have no picks and are left out (counted).
Start locations: the combined-catalogue position (ours / Mohanna GrowClust / Mohanna associator). Associator events with depth < 1 km
(unconstrained) start at 15 km. Pick weights as given (ours graded by pick class; Mohanna all 1.0).
Stations: our station.dat + any Mohanna station missing from it (coordinates from data/stations/sta_{ncedc,iris}_wide.txt, network
priority NC, BK, PB, NP, others; elevation m).
-> data/sci/ferndale_hypodd/combined_inputs/{phase.pha, station.dat, selected.csv}
--v2 (plan review plans/ferndale_combined_cc_review.md, changes 1 and 5; -> combined_inputs_v2/, the v1 files stay):
  1 Mohanna pick times are relative to the origin of THEIR hypoDD.pha header, while our header carries the combined-catalogue
    origin: write tt' = tt + (t_hypoDD.pha - t_header) so that the header written here is the pick reference (absolute pick
    times unchanged; cc times are referred to the same header).
  5 Mohanna '1582' picks -> '15821' from 2018-10-19 to 2024-12-10 (active site), else '15820' (codes of our station.dat).
Usage: python -I scripts/hdd_combined_inputs.py [--v2]"""
import os, sys, numpy as np, pandas as pd
V2 = '--v2' in sys.argv
R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_hypodd/combined_inputs' + ('_v2' if V2 else ''); os.makedirs(OUT, exist_ok=True)
MO = f'{R0}/data/catalogs/mohanna2025_zenodo17860174/extract/repo_v1/Seismicity'
C = pd.read_csv(f'{R0}/data/sci/combined_catalog/combined.csv', parse_dates=['time'])
C = C[C.x_fault_km.between(-15, 50) & C.y_fault_km.between(-12, 8) & C.depth.between(-1, 40)].copy()


HDR = {}                                                     # (file, id) -> origin time of the hypoDD.pha header


def read_pha(fn):
    ev, cur = {}, None
    for ln in open(fn):
        if ln.startswith('#'):
            cur = ln.split()[-1]; ev[cur] = []
            p = ln.split()
            HDR[(fn, cur)] = pd.Timestamp(year=int(p[1]), month=int(p[2]), day=int(p[3]), hour=int(p[4]), minute=int(p[5])) + \
                pd.Timedelta(seconds=float(p[6]))
        elif cur is not None and ln.strip():
            ev[cur].append(ln.split())
    return ev


ours = read_pha(f'{R0}/data/sci/ferndale_hypodd/run/phase.pha')
MOF = {'F': f'{MO}/Ferndale/hypoDD_dtct_relocation/hypoDD.pha', 'M': f'{MO}/Mendocino/GrowClust_relocation/Inputs_GrowClust/IN/hypoDD.pha'}
mo = {k: read_pha(v) for k, v in MOF.items()}
shifts, n1582 = [], {'15820': 0, '15821': 0}
lines, sel, miss = [], [], {'liu/guo only (no picks)': 0, 'no picks found': 0}
for r in C.itertuples():
    src = str(r.sources)
    if 'ours' in src and str(r.ours_id).split('.')[0] in ours:
        eid = int(float(r.ours_id)); picks = ours[str(eid)]; grp = 'ours'
    elif 'mohanna' in src:
        sid = r.mohanna_id if isinstance(r.mohanna_id, str) and r.mohanna_id else r.mohanna_unreloc_id
        k, n = sid[0], sid[1:]
        picks = mo[k].get(n)
        if not picks:
            miss['no picks found'] += 1; continue
        eid = (900000000 if k == 'F' else 905000000) + int(n); grp = 'mohanna_reloc' if 'mohanna' in src.split('+') else 'mohanna_unreloc'
    else:
        miss['liu/guo only (no picks)'] += 1; continue
    dep = r.depth if not (r.loc_source == 'mohanna_unreloc' and r.depth < 1) else 15.0
    t = pd.Timestamp(r.time); sec = t.second + t.microsecond / 1e6
    mag = r.mag if np.isfinite(r.mag) else 0.0
    if V2 and grp != 'ours':                                  # review change 1: picks relative to the header written below
        th = t.floor('s') + pd.Timedelta(seconds=round(sec, 3) - t.second)      # header time as written (ms)
        sh = (HDR[(MOF[k], n)] - th).total_seconds(); shifts.append(sh)
        picks = [[p[0], f'{float(p[1]) + sh:.3f}', p[2], p[3]] for p in picks]
        for p in picks:                                       # review change 5: NP 1582 site by epoch
            if p[0] == '1582':
                p[0] = '15821' if pd.Timestamp('2018-10-19') <= t < pd.Timestamp('2024-12-10') else '15820'; n1582[p[0]] += 1
    lines.append(f'# {t.year} {t.month:2d} {t.day:2d} {t.hour:2d} {t.minute:2d} {sec:6.3f} {r.lat:9.5f} {r.lon:10.5f} {dep:7.3f} {mag:5.2f} 0.0 0.0 0.0 {eid:10d}')
    lines += [f'{p[0]:<8s} {float(p[1]):8.3f} {float(p[2]):6.3f} {p[3]}' for p in picks]
    sel.append(dict(eid=str(eid), grp=grp, latitude=r.lat, longitude=r.lon, depth=dep, time=t, mag=mag, sources=src, loc_source=r.loc_source))
open(f'{OUT}/phase.pha', 'w').write('\n'.join(lines) + '\n')
S = pd.DataFrame(sel); S.to_csv(f'{OUT}/selected.csv', index=False)
# stations
st = {ln.split()[0]: ln for ln in open(f'{R0}/data/sci/ferndale_hypodd/run/station.dat')}
codes = {ln.split()[0] for ln in lines if not ln.startswith('#')}
W = pd.concat([pd.read_csv(f'{R0}/data/stations/{f}', sep='|', comment='#', header=None) for f in ('sta_ncedc_wide.txt', 'sta_iris_wide.txt')])
W['pri'] = W[0].map({'NC': 0, 'BK': 1, 'PB': 2, 'NP': 3}).fillna(9)
W = W.sort_values('pri').drop_duplicates(1).set_index(1)
added, nocoord = [], []
for c in sorted(codes - set(st)):
    if c in W.index:
        w = W.loc[c]; st[c] = f'{c:<8s} {float(w[2]):9.5f} {float(w[3]):10.5f} {float(w[4]):7.1f}\n'; added.append(c)
    else:
        nocoord.append(c)
open(f'{OUT}/station.dat', 'w').write(''.join(st.values()))
print(f'events written {len(S)} ({S.grp.value_counts().to_dict()}); skipped {miss}; picks {sum(1 for l in lines if not l.startswith("#"))}')
if V2:
    sh = np.array(shifts)
    print(f'v2: Mohanna pick shifts t_hypoDD.pha - t_header (s): n {len(sh)}, |.| > 10 ms {int((np.abs(sh) > 0.01).sum())}, > 0.1 s '
          f'{int((np.abs(sh) > 0.1).sum())}, 90 % {np.quantile(np.abs(sh), .9):.3f}, max {np.abs(sh).max():.3f}; 1582 remapped {n1582}')
print(f'stations: {len(st)} ({len(added)} added from the wide lists: {added[:30]}); without coordinates (picks ignored by hypoDD): {nocoord}')

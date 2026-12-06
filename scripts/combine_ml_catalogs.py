"""Combine the earthquake catalogues the user gave (2026-12-02) with our hypoDD relocations into one event list.
Sources (raw downloads, data/catalogs/, never pushed):
  ours     cc hypoDD relocation, 2014-2026 Ferndale box (data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv)
  guo      Guo, Atterholt, McGuire & Thurber 2024 hypoTD relocations (zenodo 13978434), Ferndale sequence
  mohanna  Mohanna & Meng (with M. Liu) 2025, ML + template matching, GrowClust (zenodo 17860174): Ferndale 2022-12-20..2023-01-20 and
           Mendocino 2024-12-05..2025-01-04; GrowClust-relocated events (nbranch > 1) and unrelocated associator locations (flagged;
           no magnitudes, depths often unconstrained)
  liu      Liu, Liu & Tan 2026 GPU-M&L catalogue of the 2024 sequence (zenodo 18974108, Dataset S1), 2024-11-06..2025-01-04
Duplicates: events within DT s and DH km (epicentre) are one event. Its position comes from the first available source in the
priority order ours > guo > mohanna (relocated) > liu > mohanna (unrelocated); magnitude from ours > guo > liu (Mohanna has none).
Every source's own position is kept in columns <src>_lat/lon/dep (NaN if the event is not in that source).
Different velocity models -> systematic offsets between sources (e.g. Guo vs ours: ~0.9 km ENE, 0.9 km SSE, 0.9 km shallower).
Output data/sci/combined_catalog/combined.csv (+ summary.json). Usage: python -I scripts/combine_ml_catalogs.py"""
import sys, json, os, numpy as np, pandas as pd
R0 = '/home/seismic/LFE'; DT, DH = 2.0, 10.0; OUT = f'{R0}/data/sci/combined_catalog'; os.makedirs(OUT, exist_ok=True)
g = {}; s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); sys.argv = sys.argv[:1]; exec(s[:s.index('Ev = pd.read_csv')], g); xy = g['xy']
C = f'{R0}/data/catalogs'; parts = []
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv')
parts.append(pd.DataFrame(dict(t=pd.to_datetime(R.time.str[:23]), lat=R.lat, lon=R.lon, dep=R.depth, mag=R.mag, src='ours', sid=R.id.astype(str))))
G = pd.read_csv(f'{C}/guo2024_zenodo13978434/Ferndale_hypoTD.csv'); G.columns = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'lat', 'lon', 'dep', 'mag']
G['t'] = pd.to_datetime(dict(year=G.yr, month=G.mo, day=G.dy, hour=G.hr, minute=G.mi)) + pd.to_timedelta(G.sc, unit='s')
parts.append(G.assign(src='guo', sid=G.index.astype(str))[['t', 'lat', 'lon', 'dep', 'mag', 'src', 'sid']])
cols = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'id', 'lat', 'lon', 'dep', 'mag', 'qid', 'cid', 'nbranch', 'npair', 'ndiffP', 'ndiffS', 'rmsP', 'rmsS',
        'eh', 'ez', 'et', 'latC', 'lonC', 'depC']
for k in ('Ferndale', 'Mendocino'):
    M = pd.read_csv(f'{C}/mohanna2025_zenodo17860174/extract/repo_v1/Seismicity/{k}/GrowClust_relocation/out.growclust_cat', sep=r'\s+', header=None, names=cols)
    M['t'] = pd.to_datetime(dict(year=M.yr, month=M.mo, day=M.dy, hour=M.hr, minute=M.mi)) + pd.to_timedelta(M.sc, unit='s')
    M['src'] = np.where(M.nbranch > 1, 'mohanna', 'mohanna_unreloc'); M['sid'] = k[0] + M.id.astype(str); M['mag'] = np.nan
    parts.append(M[['t', 'lat', 'lon', 'dep', 'mag', 'src', 'sid']])
L = pd.read_csv(f'{C}/liu2026_zenodo18974108/Dataset S1.dat', sep=r'\s+', skiprows=1, names=['t', 'lat', 'lon', 'dep', 'mag'])
L['t'] = pd.to_datetime(L.t, format='%Y/%m/%dT%H:%M:%S.%f')
parts.append(L.assign(src='liu', sid=L.index.astype(str)))
A = pd.concat(parts, ignore_index=True); A['t'] = A.t.astype('datetime64[ns]')
PRI = {'ours': 0, 'guo': 1, 'mohanna': 2, 'liu': 3, 'mohanna_unreloc': 4}; A['pri'] = A.src.map(PRI)
A = A.sort_values('t').reset_index(drop=True)
# greedy clustering in time order: an event joins the open group if within DT of its first member and DH of its best-located member
ts = A.t.values.astype('int64') / 1e9; la, lo = A.lat.values, A.lon.values; grp = np.full(len(A), -1); g_id = 0
kx = 111.195 * np.cos(np.radians(40.4))
for i in range(len(A)):
    if grp[i] >= 0:
        continue
    grp[i] = g_id; j = i + 1; used = {A.src.iat[i]}
    while j < len(A) and ts[j] - ts[i] <= DT:
        if grp[j] < 0 and A.src.iat[j] not in used and np.hypot((lo[j] - lo[i]) * kx, (la[j] - la[i]) * 111.195) <= DH:
            grp[j] = g_id; used.add(A.src.iat[j])
        j += 1
    g_id += 1
A['grp'] = grp
rows = []
for gi, q in A.groupby('grp', sort=False):
    b = q.sort_values('pri').iloc[0]; m = q[q.mag.notna()].sort_values('pri')
    r = dict(time=b.t, lat=b.lat, lon=b.lon, depth=b.dep, mag=m.mag.iloc[0] if len(m) else np.nan, loc_source=b.src,
             sources='+'.join(sorted(q.src)), n_sources=len(q))
    for src in PRI:
        z = q[q.src == src]
        r[f'{src}_id'] = z.sid.iloc[0] if len(z) else ''
        for c in ('lat', 'lon', 'dep'):
            r[f'{src}_{c}'] = z[c].iloc[0] if len(z) else np.nan
    rows.append(r)
O = pd.DataFrame(rows).sort_values('time').reset_index(drop=True)
O['x_fault_km'], O['y_fault_km'] = xy(O.lat.values, O.lon.values)
O.to_csv(f'{OUT}/combined.csv', index=False)
box = O.x_fault_km.between(-15, 50) & O.y_fault_km.between(-12, 8)
S = dict(n_events=len(O), n_input=len(A), by_loc_source=O.loc_source.value_counts().to_dict(), by_sources=O.sources.value_counts().head(15).to_dict(),
         ferndale_box=int(box.sum()), ferndale_box_by_loc_source=O[box].loc_source.value_counts().to_dict(), DT_s=DT, DH_km=DH)
json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, default=str); print(json.dumps(S, indent=1, default=str))

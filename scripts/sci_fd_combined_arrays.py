#!/usr/bin/env python3
"""Waveform arrays, SNR and event table for the combined Ferndale catalogue (plans/ferndale_combined_cc_plan.md, steps 1-2),
in the layout of data/sci/repeaters_2008_2026/ (so scripts/sci_fd_ccdt.py --base DIR can use it).

Events  data/sci/ferndale_hypodd/run_combined_v2_d400/reloc.csv (4,225 relocated: 1,154 ours = NCEDC ids, ~3,055 Mohanna et al.
        ids 900000000 + n / 905000000 + n).
        Array origin time (time axis of every trace, origin - 10 s .. + 60 s):
          ours    = NCEDC catalogue time of data/sci/repeaters_2008_2026/ncedc_events.txt (rows COPIED from those arrays;
                    2 events of 2026-11 not in those arrays are downloaded with the new events, phase.pha time)
          Mohanna = start origin time of data/sci/ferndale_hypodd/combined_inputs/phase.pha (associator time)
        Position (for the 3-D predicted times, tt3d.npz) = run_combined_v2_d400 relocation for every event.
Stages
  events  -> DIR/ncedc_events.txt (EventID|Time|Latitude|Longitude|Depth/km|Magnitude + grp, start position), sorted by time;
             DIR/dl/ncedc_events.txt is the download list of the new events (written before, see below)
  load    -> DIR/arrays/{NET.STA}.npy + meta.npz: ours copied row by row from the repeater arrays (same band/loc/scale),
             new events loaded from DIR/dl/wf56/{evid}.mseed with sci_repeaters_2008_2026.load_one (same processing)
  snr     -> DIR/snr.npz (sci_repeaters_2008_2026.stage_snr per station, in parallel; needs DIR/tt3d.npz)
  reloc   -> DIR/reloc_common_xy.csv: copy of the reloc.csv with x, y (m) recomputed in ONE frame from lat/lon (hypoDD x, y are
             relative to each cluster's centroid; run_combined_d400 has 2 clusters; plan review change 3c) for the pair
             separations of sci_fd_ccdt.py (--reloc); original hypoDD x, y kept as x_hdd, y_hdd
  (tt3d.npz: REP2_OUT=DIR python -I scripts/sci_repeaters_tt3d.py 28, Furlong 3-D model as for the repeater set)
Download (not here): REP_ALL=1 REP_OUT=DIR/dl REP_WF=wf56 REP_STATIONS=data/sci/repeater_stations/final_stations.csv
        python -I scripts/sci_dvv_deep_shallow_repdl.py 20   (one bulk request per event window; PB from EarthScope)
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_combined_arrays.py {events,load,snr} [--procs 30]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
DIR = f'{ROOT}/data/sci/ferndale_combined_arrays'
REP = f'{ROOT}/data/sci/repeaters_2008_2026'
RELOC = f'{ROOT}/data/sci/ferndale_hypodd/run_combined_v2_d400/reloc.csv'   # review change 1 (corrected Mohanna pick reference)
PHASE = f'{ROOT}/data/sci/ferndale_hypodd/combined_inputs_v2/phase.pha'   # headers = v1 headers
sys.path.insert(0, f'{ROOT}/scripts')
os.environ['REP2_OUT'] = DIR                                    # before the import: R.OUT / R.ARR -> combined set
import sci_repeaters_2008_2026 as R                             # noqa: E402
assert R.OUT == DIR


def read_cat(f):
    d = pd.read_csv(f, sep='|')
    d.columns = [c.strip().lstrip('#') for c in d.columns]
    return d


def phase_headers():
    rows = []
    for ln in open(PHASE):
        if ln.startswith('#'):
            p = ln.split()
            t = pd.Timestamp(year=int(p[1]), month=int(p[2]), day=int(p[3]), hour=int(p[4]), minute=int(p[5])) + \
                pd.Timedelta(seconds=float(p[6]))
            rows.append((int(p[-1]), t, float(p[7]), float(p[8]), float(p[9]), float(p[10])))
    return pd.DataFrame(rows, columns=['eid', 't_start', 'lat0', 'lon0', 'dep0', 'mag0'])


def stage_events(a):
    rl = pd.read_csv(RELOC)
    assert not rl.id.duplicated().any()
    ph = phase_headers().set_index('eid')
    rep = read_cat(f'{REP}/ncedc_events.txt').set_index('EventID')
    ours = rl.id < 900000000
    miss = sorted(set(rl.id[ours]) - set(rep.index))
    print('our events not in the repeater arrays (downloaded like the new events, phase.pha = catalogue time):', miss)
    ours = ours & rl.id.isin(rep.index)
    E = pd.DataFrame(dict(EventID=rl.id.values, Latitude=rl.lat.values, Longitude=rl.lon.values, depth=rl.depth.values,
                          grp=rl.grp.values))
    E['Time'] = np.where(ours, rep.Time.reindex(rl.id).values,
                         ph.t_start.reindex(rl.id).dt.strftime('%Y-%m-%dT%H:%M:%S.%f').values)
    E['Magnitude'] = np.where(ours, rep.Magnitude.reindex(rl.id).values, ph.mag0.reindex(rl.id).values)
    E['lat0'], E['lon0'], E['dep0'] = (ph[c].reindex(rl.id).values for c in ('lat0', 'lon0', 'dep0'))
    E['t'] = pd.to_datetime(E.Time)
    E = E.sort_values(['t', 'EventID'], kind='mergesort').reset_index(drop=True)
    assert not E.t.duplicated().any(), 'identical origin times'
    # near-duplicates (same quake twice?): origins < 2 s and < 5 km apart
    x, y = (E.Longitude - (-124.2)) * 85.0, (E.Latitude - 40.4) * 111.2
    dt = np.diff(E.t.values) / np.timedelta64(1, 's')
    k = np.where(dt < 2.0)[0]
    near = [(E.EventID[i], E.EventID[i + 1], dt[i], np.hypot(x[i] - x[i + 1], y[i] - y[i + 1])) for i in k]
    near = [n for n in near if n[3] < 5]
    print(f'{len(E)} events ({int((E.EventID < 900000000).sum())} ours); consecutive origins < 2 s and < 5 km apart: '
          f'{len(near)}', near[:20])
    # start origin (phase.pha) vs array origin: 0 for Mohanna by construction, catalogue rounding for ours
    d_ot = (E.t - ph.t_start.reindex(E.EventID).values).dt.total_seconds()
    print('array origin - phase.pha origin (s): max |.|', round(float(d_ot.abs().max()), 4), '; > 10 ms:',
          int((d_ot.abs() > 0.01).sum()))
    with open(f'{DIR}/ncedc_events.txt', 'w') as f:
        f.write('#EventID|Time|Latitude|Longitude|Depth/km|Magnitude|grp|lat0|lon0|dep0\n')
        for r in E.itertuples():
            f.write(f'{r.EventID}|{r.Time}|{r.Latitude:.6f}|{r.Longitude:.6f}|{r.depth:.3f}|{r.Magnitude:.2f}|{r.grp}|'
                    f'{r.lat0:.5f}|{r.lon0:.5f}|{r.dep0:.3f}\n')
    print('->', f'{DIR}/ncedc_events.txt')


def stage_load(a):
    c = R.catalog()
    Mr = np.load(f'{REP}/arrays/meta.npz')
    sta = list(Mr['sta'])
    zonly = set(Mr['zonly'])
    R._G.update(sta=sta, zonly=zonly)
    os.makedirs(R.ARR, exist_ok=True)
    rk = pd.Series(np.arange(len(Mr['evid'])), index=Mr['evid'])
    ours = c.EventID.isin(rk.index).values                    # copied rows; the rest from DIR/dl/wf56
    n = len(c)
    scale = np.full((n, len(sta)), np.nan, np.float32)
    band = np.full((n, len(sta)), '', 'U2')
    loc = np.full((n, len(sta)), '', 'U2')
    mm = {}
    ko, kr = np.where(ours)[0], rk.reindex(c.EventID[ours]).values.astype(int)
    for j, s in enumerate(sta):
        src = np.load(f'{REP}/arrays/{s}.npy', mmap_mode='r')
        mm[s] = np.lib.format.open_memmap(f'{R.ARR}/{s}.npy', 'w+', np.float16, (n, src.shape[1], R.NS))
        mm[s][:] = np.nan
        mm[s][ko] = src[kr]                                    # our events: rows copied unchanged
    scale[ko], band[ko], loc[ko] = Mr['scale'][kr], Mr['band'][kr], Mr['loc'][kr]
    print(f'copied {len(ko)} rows of our events', flush=True)
    R.OUT = f'{DIR}/dl'                                        # load_one reads R.OUT/wf56/{evid}.mseed
    kn = np.where(~ours)[0]
    jobs = list(zip(kn, c.EventID.values[kn], c.Time.values[kn]))
    nf = sum(os.path.exists(f'{DIR}/dl/wf56/{e}.mseed') for e in c.EventID.values[kn])
    print(f'{len(kn)} new events, {nf} with a waveform file', flush=True)
    with Pool(a.procs) as p:
        for m_, (k, out) in enumerate(p.imap_unordered(R.load_one, jobs, chunksize=4)):
            for s, (b, l, A) in out.items():
                j = sta.index(s)
                sc = np.nanmax(np.abs(A))
                if not np.isfinite(sc) or sc == 0:
                    continue
                mm[s][k] = (A / sc).astype(np.float16)
                scale[k, j], band[k, j], loc[k, j] = sc, b, l
            if m_ % 500 == 0:
                print(f'load {m_}/{len(kn)}', flush=True)
    R.OUT = DIR
    for s in mm.values():
        s.flush()
    np.savez(f'{R.ARR}/meta.npz', sta=np.array(sta), zonly=Mr['zonly'], evid=c.EventID.values, scale=scale, band=band,
             loc=loc)
    have = band != ''
    print('events with data at >= 1 station: copied', int(have[ours].any(1).sum()), 'of', int(ours.sum()), '; loaded',
          int(have[~ours].any(1).sum()), 'of', int((~ours).sum()))
    print('stations per new event: median', np.median(have[~ours].sum(1)))
    print(pd.DataFrame(dict(ours=have[ours].sum(0), new=have[~ours].sum(0)), index=sta).to_string(), flush=True)


def snr_station(j):
    """R.stage_snr for one station (identical code path)."""
    c, M = _S['c'], _S['M']
    s = M['sta'][j]
    Y = R.load_station(s)
    P, S, _, _, r = R.times(c, s)
    out = np.full(len(c), np.nan, np.float32)
    for k in np.where(M['band'][:, j] != '')[0]:
        if not (np.isfinite(P[k]) and np.isfinite(S[k])):
            continue
        s0, s1 = int((S[k] - 1) * R.SR), int((S[k] + 4) * R.SR)
        n0, n1 = int(0.5 * R.SR), int((P[k] - 1.5) * R.SR)
        if s1 > R.NS or n1 - n0 < 200:
            continue
        x = Y[k]
        okc = np.isfinite(x[:, s0:s1]).all(axis=1)
        if not okc.any():
            continue
        sig = x[okc, s0:s1]
        nz = x[okc, n0:n1]
        subs = [np.sqrt(np.nanmean(nz[:, m:m + 100] ** 2)) for m in range(0, nz.shape[1] - 99, 50)
                if np.isfinite(nz[:, m:m + 100]).all()]
        if len(subs) < 3:
            continue
        out[k] = np.sqrt(np.mean(sig ** 2)) / max(np.median(subs), 1e-20)
    return j, out


_S = {}


def stage_snr(a):
    c = R.catalog()
    M = dict(R.check_align(c))
    R._G['sta'] = list(M['sta'])                               # R.sta_xy / times use stations(); fine
    _S.update(c=c, M=M)
    SNR = np.full((len(c), len(M['sta'])), np.nan, np.float32)
    with Pool(a.procs) as p:
        for j, out in p.imap_unordered(snr_station, range(len(M['sta']))):
            SNR[:, j] = out
            print('snr', M['sta'][j], f'median {np.nanmedian(out):.1f}', flush=True)
    np.savez(f'{DIR}/snr.npz', snr=SNR, sta=M['sta'])
    # check: our rows against the repeater snr.npz
    rs = np.load(f'{REP}/snr.npz')
    Mr = np.load(f'{REP}/arrays/meta.npz')
    rk = pd.Series(np.arange(len(Mr['evid'])), index=Mr['evid'])
    ours = c.EventID.isin(rk.index).values
    A, B = SNR[ours], rs['snr'][rk.reindex(c.EventID[ours]).values]
    both = np.isfinite(A) & np.isfinite(B)
    print(f'our events: SNR here / repeater snr.npz: median {np.median(A[both] / B[both]):.3f} (differs where tt3d moved '
          f'with the relocation), finite here {int(np.isfinite(A).sum())} vs {int(np.isfinite(B).sum())}')


def stage_reloc(a):
    rl = pd.read_csv(RELOC)
    la0, lo0 = rl.lat.mean(), rl.lon.mean()
    rl['x_hdd'], rl['y_hdd'] = rl.x, rl.y
    rl['x'] = (rl.lon - lo0) * 111195.0 * np.cos(np.radians(la0))
    rl['y'] = (rl.lat - la0) * 111195.0
    print('clusters:', rl.cid.value_counts().to_dict(), '; frame origin', la0, lo0)
    for c_ in rl.cid.unique():                               # within a cluster: offsets of the two frames are a constant
        q = rl[rl.cid == c_]
        d = np.hypot((q.x - q.x_hdd) - (q.x - q.x_hdd).median(), (q.y - q.y_hdd) - (q.y - q.y_hdd).median())
        print(f'cluster {c_}: {len(q)} events, common frame vs hypoDD frame after a constant shift: max {d.max():.1f} m, '
              f'median {d.median():.1f} m')
    rl.to_csv(f'{DIR}/reloc_common_xy.csv', index=False)
    print('->', f'{DIR}/reloc_common_xy.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['events', 'load', 'snr', 'reloc'])
    ap.add_argument('--procs', type=int, default=30)
    a = ap.parse_args()
    os.makedirs(DIR, exist_ok=True)
    {'events': stage_events, 'load': stage_load, 'snr': stage_snr, 'reloc': stage_reloc}[a.stage](a)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Shared configuration for the fault-wide Ferndale template-matching catalogue 2014-2026
(plans/ferndale_fault_mf_plan.md; review plans/ferndale_fault_mf_review.md).

Fixed station set (whole span, NCEDC metadata checked 2026-12-03, sci_fd_mf_stations.py): the 13 stations of the
Fortuna 2014 fixed set that run 2014-2026 (NC.KSM: no data 2020-11 .. 2023-01; NC.KCS ends 2020-11 -> not used):
  NC/BK broadband HH (3 comp):  NC.KCT, NC.KMPB, BK.JCC, NC.KHMB, NC.KMR
  NC short period EHZ:          NC.KCO, NC.KCR (location 02 until 2020-09, 03 from 2020-11)
  PB boreholes EH (3 comp):     PB.B045, PB.B046, PB.B047, PB.B049, PB.B932, PB.B935 (on-disk 20-sps archive)
Data:
  NC/BK streamed from NCEDC per station-day -> 40 sps int32 STEIM2 (sci_fortuna_tremor_download.to40) in
  BASE/d40/NET.STA/NET.STA.YYYY-MM-DD.mseed, deleted after the scan of that day (raw data never kept / never in the repo);
  days 2013-09-01 .. 2015-02-28 are read (read only) from the Fortuna 2014 d40 archive.
  PB from /data/wsd02/maleen_data/MTJ_20Hz (20 sps).
Templates: waveforms of data/sci/ferndale_combined_arrays (100 Hz, origin - 10 .. + 60 s, ours + Mohanna events).
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fortuna_tremor_common as FT  # noqa: E402

BASE = '/data/wsd03/maleen_data/ferndale_mf'
D40 = f'{BASE}/d40'
FT_D40 = FT.D40
PB20 = FT.PB20
OUT = f'{ROOT}/data/sci/ferndale_mf'
FIG = f'{ROOT}/figures'
ARRDIR = f'{ROOT}/data/sci/ferndale_combined_arrays'

T0 = pd.Timestamp('2014-01-01')
T1 = pd.Timestamp('2026-12-01')            # exclusive
DAYS = pd.date_range(T0, T1 - pd.Timedelta(days=1), freq='D')

# (net, sta, locations tried in order, band, kind)
STATIONS = [
    ('NC', 'KCT', [''], 'HH', 'hh'), ('NC', 'KMPB', [''], 'HH', 'hh'), ('BK', 'JCC', ['00'], 'HH', 'hh'),
    ('NC', 'KHMB', [''], 'HH', 'hh'), ('NC', 'KMR', [''], 'HH', 'hh'),
    ('NC', 'KCO', [''], 'EH', 'ez'), ('NC', 'KCR', ['02', '03'], 'EH', 'ez'),
    ('PB', 'B045', [''], 'EH', 'pb'), ('PB', 'B046', [''], 'EH', 'pb'), ('PB', 'B047', [''], 'EH', 'pb'),
    ('PB', 'B049', [''], 'EH', 'pb'), ('PB', 'B932', [''], 'EH', 'pb'), ('PB', 'B935', [''], 'EH', 'pb'),
]
CODES = [f'{n}.{s}' for n, s, *_ in STATIONS]
KIND = {f'{n}.{s}': k for n, s, _, _, k in STATIONS}
DL_CODES = [c for c in CODES if KIND[c] != 'pb']

# fault box (plan): fault coordinates x -15..50 km, y -12..8 km, depth 0..40 km
BOX = dict(x=(-15.0, 50.0), y=(-12.0, 8.0), z=(0.0, 40.0))
fault_frame = FT.fault_frame
log = FT.log


def d40_path(code, day, base=D40):
    return f'{base}/{code}/{code}.{day:%Y-%m-%d}.mseed'


def day_file(code, day):
    """path of the station-day file to read (PB archive / Fortuna archive / our stream), or None."""
    if KIND[code] == 'pb':
        f = FT.pb20_path(code, day)
        return f if os.path.exists(f) else None
    for base in (FT_D40, D40):
        f = d40_path(code, day, base)
        if os.path.exists(f):
            return f
    return None


def day_status(code, day):
    """'ok' (file), 'empty' (NCEDC returned nothing), 'deleted' (scanned, windows saved, day file removed), 'pending'."""
    if KIND[code] == 'pb':
        return 'ok' if day_file(code, day) else 'empty'
    if day_file(code, day):
        return 'ok'
    for base in (FT_D40, D40):
        if os.path.exists(d40_path(code, day, base).replace('.mseed', '.empty')):
            return 'empty'
    if os.path.exists(d40_path(code, day).replace('.mseed', '.deleted')):
        return 'deleted'
    return 'pending'


def load_day(code, day, sr=20.0):
    """-> dict chan -> (x float64 counts, mask bool) on the full-day grid at `sr` (20 sps; 40 for NC/BK if sr=40).
    As sci_fortuna_tremor_common.load_day but from day_file(); every location code mapped to one channel set
    (NC.KCR changed location 02 -> 03 in 2020; if both are present the longer one is used)."""
    from obspy import read, UTCDateTime
    fn = day_file(code, day)
    if fn is None:
        return None
    try:
        st = read(fn)
    except Exception:
        return None
    fs = 20.0 if KIND[code] == 'pb' else 40.0
    locs = {}
    for tr in st:
        locs[tr.stats.location] = locs.get(tr.stats.location, 0) + tr.stats.npts
    if len(locs) > 1:
        best = max(locs, key=locs.get)
        st = st.select(location=best)
    n = int(round(86400 * fs))
    u0 = UTCDateTime(day.to_pydatetime())
    out = {}
    for tr in st:
        if abs(tr.stats.sampling_rate - fs) > 1e-3 or np.ma.isMaskedArray(tr.data):
            continue
        ch = tr.stats.channel
        if ch not in out:
            out[ch] = (np.zeros(n), np.zeros(n, bool))
        x, m = out[ch]
        k0 = int(round(float(tr.stats.starttime - u0) * fs))
        d = np.asarray(tr.data, float)
        d = d - np.median(d)
        a, b = max(k0, 0), min(k0 + len(d), n)
        if b <= a:
            continue
        x[a:b] = d[a - k0:b - k0]
        m[a:b] = True
    if sr < fs:
        from scipy.signal import resample_poly
        q = int(round(fs / sr))
        for ch in list(out):
            x, m = out[ch]
            out[ch] = (resample_poly(x, 1, q), m.reshape(-1, q).all(1))
    return out


def free_procs(maxp=40, ncpu=48, headroom=2):
    """processes we may use now (user 2026-12-05: scale with free cores): 48 - 1-min load - 2, clamped to 1..maxp."""
    try:
        load = float(open('/proc/loadavg').read().split()[0])
    except Exception:
        return 4
    return int(max(1, min(maxp, ncpu - load - headroom)))


def elastic_threads(func, jobs, maxp=40, poll=3.0, max_launch=4, log_every=50, lazy=False):
    """for jobs that spend their time in a subprocess (hypoDD): func(job) runs in a thread; new jobs start whenever
    free_procs() allows (re-read every poll seconds, at most max_launch starts per poll since the load average lags),
    without the batch barrier of elastic_map (one slow job does not idle the other cores). Yields results in completion
    order; exceptions are re-raised."""
    import queue
    import threading
    import time
    q = queue.Queue()

    def wrap(j):
        try:
            q.put(('ok', func(j)))
        except Exception as e:          # pass to the caller
            q.put(('err', e))
    # lazy: jobs is an iterator that yields the next job only when it is about to start (None / exhausted = stop)
    it = iter(jobs) if lazy else None
    todo = [] if lazy else list(jobs)
    exhausted = False
    running = done = 0
    while todo or running or (lazy and not exhausted):
        n_new = min(max_launch, max(0, min(maxp, free_procs(maxp))), maxp - running)
        if not lazy:
            n_new = min(n_new, len(todo))
        if running == 0 and n_new == 0 and (todo or (lazy and not exhausted)):
            n_new = 1
        for _ in range(n_new):
            if lazy:
                j = next(it, None)
                if j is None:
                    exhausted = True
                    break
            else:
                j = todo.pop(0)
            threading.Thread(target=wrap, args=(j,), daemon=True).start()
            running += 1
        if lazy and exhausted and not running:
            break
        t_end = time.time() + poll
        while time.time() < t_end:
            try:
                st, r = q.get(timeout=max(0.05, t_end - time.time()))
            except queue.Empty:
                break
            running -= 1
            done += 1
            if st == 'err':
                raise r
            if log_every and done % log_every == 0:
                log(f'elastic_threads: {done} done, {running} running, {len(todo)} waiting')
            yield r


def elastic_map(func, jobs, maxp=40, per_worker=4, log_every=0):
    """map func over jobs in batches; each batch uses a fresh Pool sized by free_procs() (re-read every batch), so the
    worker count follows the machine load. Yields results in completion order."""
    from multiprocessing import Pool
    i = 0
    nb = 0
    while i < len(jobs):
        n = free_procs(maxp)
        batch = jobs[i:i + n * per_worker]
        with Pool(n) as p:
            for r in p.imap_unordered(func, batch):
                yield r
        i += len(batch)
        nb += 1
        if log_every and nb % log_every == 0:
            log(f'elastic_map: {i}/{len(jobs)} done, {n} workers')

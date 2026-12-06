#!/usr/bin/env python3
"""Fortuna 2014 tremor search, step 1: continuous NC/BK data 2013-09-01 .. 2015-02-28 (review change 13).

Per station-day: one NCEDC bulk request (HH? or EHZ, all location codes of the station's set), merged per channel
segment, resampled 100 -> 40 sps with scipy resample_poly(up=2, down=5) (Kaiser-windowed FIR, zero phase; flat to
~16 Hz so the 10-15 Hz band of the Krauss frequency ratio survives), rounded to int32 counts and written as
STEIM2 miniSEED to BASE/d40/NET.STA/NET.STA.YYYY-MM-DD.mseed.  Before resampling, every contiguous segment is cut to
a whole number of 0.025-s samples from the day start (segment start rounded to the nearest 40-sps sample, < 5 ms shift,
irrelevant for 2-15 Hz envelopes).
Also cuts native 100-sps event windows (-10 .. +60 s around the origin) for catalogued events within 100 km of
40.6 N 124.1 W (ComCat, meta/local_150km_all.csv) into BASE/evwin/<evid>/NET.STA.mseed (frequency index).
The 100-sps day file is never written.  PB boreholes are not downloaded (on-disk 20-sps archive).
<= 6 workers (machine shared; review: <= 8).  Marker NET.STA.YYYY-MM-DD.empty when NCEDC returns nothing.
Usage: python -I scripts/sci_fortuna_tremor_download.py [--workers 6] [--days N]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

CHANS = {'hh': 'HH?', 'ez': 'EHZ'}


def fetch(n, s, loc, cha, day):
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    t0 = UTCDateTime(day.to_pydatetime())
    cl = Client('NCEDC', timeout=600)
    last = None
    for attempt in range(6):
        try:
            return cl.get_waveforms(n, s, loc or '--', cha, t0, t0 + 86400)
        except Exception as e:
            last = e
            if 'No data' in str(e) or '204' in str(e):
                return None
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f'{n}.{s} {day:%F}: {last}')


def to40(st, day):
    """100-sps segments -> 40-sps int32 traces on the 0.025-s day grid."""
    from obspy import Stream, Trace, UTCDateTime
    from scipy.signal import resample_poly
    u0 = UTCDateTime(day.to_pydatetime())
    out = Stream()
    for tr in st:
        if abs(tr.stats.sampling_rate - 100.0) > 1e-3 or tr.stats.npts < 400:
            continue
        x = tr.data.astype(float)
        off = float(tr.stats.starttime - u0)
        k40 = int(np.ceil(off * 40 - 1e-6))                      # first 40-sps grid sample at/after the start
        i100 = int(round((k40 / 40.0 - off) * 100))               # matching 100-sps sample (5 ms rounding)
        x = x[max(i100, 0):]
        nkeep = (len(x) // 5) * 5
        if nkeep < 400:
            continue
        x = x[:nkeep]
        mu = np.median(x)
        y = resample_poly(x - mu, 2, 5) + mu
        t = Trace(np.round(y).astype(np.int32))
        t.stats.network, t.stats.station = tr.stats.network, tr.stats.station
        t.stats.location, t.stats.channel = tr.stats.location, tr.stats.channel
        t.stats.sampling_rate = 40.0
        t.stats.starttime = u0 + k40 / 40.0
        out += t
    # drop parts outside the day
    out.trim(u0, u0 + 86400 - 0.025)
    return out


def job(args):
    code, day, evs = args
    n, s, loc, band, kind = next(x for x in C.STATIONS if f'{x[0]}.{x[1]}' == code)
    fn = C.d40_path(code, day)
    if os.path.exists(fn) or os.path.exists(fn.replace('.mseed', '.empty')):
        return code, day, 'skip', 0.0
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    t = time.time()
    st = fetch(n, s, loc, CHANS[kind], day)
    if st is None or len(st) == 0:
        open(fn.replace('.mseed', '.empty'), 'w').close()
        return code, day, 'empty', time.time() - t
    st = st.select(location=loc or '')
    st.merge(method=0)                    # keep gaps as separate segments
    st = st.split()
    # event windows at native rate
    from obspy import UTCDateTime
    for evid, tor in evs:
        w = st.slice(UTCDateTime(tor) - 10, UTCDateTime(tor) + 60)
        if len(w) == 0:
            continue
        od = f'{C.EVW}/{evid}'
        os.makedirs(od, exist_ok=True)
        w = w.copy()
        for tr in w:
            tr.data = tr.data.astype(np.int32)
        w.write(f'{od}/{code}.mseed', format='MSEED', encoding='STEIM2')
    s40 = to40(st, day)
    tmp = fn + '.tmp'
    s40.write(tmp, format='MSEED', encoding='STEIM2', reclen=4096)
    os.replace(tmp, fn)
    return code, day, f'ok {len(s40)} tr', time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--days', type=int, default=0, help='only the first N days (test)')
    ap.add_argument('--stations', default='')
    a = ap.parse_args()
    cat = C.load_catalog()
    d = np.hypot((cat.longitude + 124.1) * 84.4, (cat.latitude - 40.6) * 111.2)
    cat = cat[d < 100]
    days = C.DAYS[:a.days] if a.days else C.DAYS
    codes = [c for c in C.CODES if C.KIND[c] != 'pb']
    if a.stations:
        codes = [c for c in codes if c in a.stations.split(',')]
    jobs = []
    for day in days:
        e = cat[(cat.t >= day) & (cat.t < day + pd.Timedelta(days=1))]
        evs = list(zip(e.id, e.t.dt.strftime('%Y-%m-%dT%H:%M:%S.%f')))
        for c in codes:
            jobs.append((c, day, evs))
    C.log(f'{len(jobs)} station-days, {a.workers} workers')
    nd, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for f in as_completed(futs):
            try:
                code, day, msg, dt = f.result()
            except Exception as e:
                C.log('FAIL', e)
                continue
            nd += 1
            if nd % 50 == 0 or not msg.startswith(('skip', 'ok')):
                C.log(f'{nd}/{len(jobs)} {code} {day:%F} {msg} {dt:.1f}s  elapsed {time.time() - t0:.0f}s')
    C.log('done')


if __name__ == '__main__':
    main()

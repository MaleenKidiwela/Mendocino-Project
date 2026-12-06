#!/usr/bin/env python3
"""Ferndale fault-wide template matching, step 1: stream continuous NC/BK data of the fixed stations from NCEDC.

Per station-day: one NCEDC request (HH? or EHZ, the station's location codes), merged per channel, resampled 100 -> 40 sps
(sci_fortuna_tremor_download.to40: resample_poly 2/5, int32 STEIM2) -> BASE/d40/NET.STA/NET.STA.YYYY-MM-DD.mseed.
Days already in the Fortuna 2014 archive (2013-09-01 .. 2015-02-28) are not downloaded.  Empty answers -> .empty marker.
Rolling buffer (user decision 2026-12-03): the scan (sci_fd_mf_day.py) processes one day at a time and deletes the
day's continuous files after cutting the detection / event windows; the download pauses while BASE/d40 holds more than
--max-gb (default 30 GB, ~150-300 days ahead of the scan).  Order: the days listed in
BASE/priority_days.txt (pilot days with neighbours, template days), then chronological.  A second pass retries failures; BASE/download.done marks the end.
Disk guard: pauses while BASE/d40 holds more than --max-gb.
Usage: python -I scripts/sci_fd_mf_download.py [--workers 8] [--max-gb 30]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fortuna_tremor_download as FTD  # noqa: E402

CHANS = {'hh': 'HH?', 'ez': 'EHZ'}


def job(args):
    code, day = args
    n, s, locs, band, kind = next(x for x in C.STATIONS if f'{x[0]}.{x[1]}' == code)
    if C.day_status(code, day) != 'pending':
        return code, day, 'skip', 0.0
    fn = C.d40_path(code, day)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    t = time.time()
    st = FTD.fetch(n, s, ','.join(x or '--' for x in locs), CHANS[kind], day)
    if st is None or len(st) == 0:
        open(fn.replace('.mseed', '.empty'), 'w').close()
        return code, day, 'empty', time.time() - t
    st = st.select(channel=CHANS[kind])
    st.merge(method=0)
    st = st.split()
    s40 = FTD.to40(st, day)
    if len(s40) == 0:
        open(fn.replace('.mseed', '.empty'), 'w').close()
        return code, day, 'empty', time.time() - t
    tmp = fn + '.tmp'
    s40.write(tmp, format='MSEED', encoding='STEIM2', reclen=4096)
    os.replace(tmp, fn)
    return code, day, f'ok {len(s40)} tr', time.time() - t


def waiting_gb():
    r = subprocess.run(['du', '-s', '--block-size=1G', C.D40], capture_output=True, text=True)
    try:
        return float(r.stdout.split()[0])
    except Exception:
        return 0.0


def run(jobs, workers, max_gb):
    nd, t0, fails = 0, time.time(), []
    it = iter(jobs)
    with ProcessPoolExecutor(workers) as ex:
        pend = set()
        while True:
            while len(pend) < 2 * workers:
                j = next(it, None)
                if j is None:
                    break
                pend.add(ex.submit(job, j))
            if not pend:
                break
            done, pend = wait(pend, return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    code, day, msg, dt = f.result()
                except Exception as e:
                    C.log('FAIL', e)
                    fails.append(str(e))
                    continue
                nd += 1
                if nd % 200 == 0 or not msg.startswith(('skip', 'ok')):
                    C.log(f'{nd}/{len(jobs)} {code} {day:%F} {msg} {dt:.1f}s  elapsed {time.time() - t0:.0f}s')
                if nd % 50 == 0:
                    while waiting_gb() > max_gb:
                        C.log('disk guard: d40 above --max-gb, paused')
                        time.sleep(300)
    return fails



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-gb', type=float, default=30)
    a = ap.parse_args()
    os.makedirs(C.D40, exist_ok=True)
    pf = f'{C.BASE}/priority_days.txt'
    pri = list(pd.to_datetime(open(pf).read().split())) if os.path.exists(pf) else []
    pri = list(dict.fromkeys(d for d in pri if C.DAYS[0] - pd.Timedelta(days=1) <= d <= C.DAYS[-1] + pd.Timedelta(days=1)))
    days = pri + [d for d in C.DAYS if d not in set(pri)]
    jobs = [(c, d) for d in days for c in C.DL_CODES if C.day_status(c, d) == 'pending']
    C.log(f'{len(jobs)} station-days to fetch, {a.workers} workers, free {shutil.disk_usage(C.BASE).free / 1e12:.2f} TB')
    run(jobs, a.workers, a.max_gb)
    jobs = [(c, d) for d in days for c in C.DL_CODES if C.day_status(c, d) == 'pending']
    C.log(f'second pass: {len(jobs)} station-days')
    run(jobs, max(2, a.workers // 2), a.max_gb)
    left = [(c, d) for d in days for c in C.DL_CODES if C.day_status(c, d) == 'pending']
    pd.DataFrame(left, columns=['code', 'day']).to_csv(f'{C.BASE}/download_failed.csv', index=False)
    open(f'{C.BASE}/download.done', 'w').write(f'{len(left)} failed\n')
    C.log('done; failed', len(left))


if __name__ == '__main__':
    main()

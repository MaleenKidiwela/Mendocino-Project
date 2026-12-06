#!/usr/bin/env python3
"""Fortuna 2014 tremor search, step 4: synthetic-tremor recovery test (plan 'calibration', review change 6).

Station amplitudes scaled from the swarm's own earthquakes:
  For catalogued fault-box events (M >= 1.8, x 20-35 km = the swarm) the peak 1-s RMS (2-8 Hz, classification channel,
  m/s, from the feature files) in [origin + tS - 2 s, origin + tS + 6 s] is measured at every station;
  log10 A = a_event + s_sta - log10(r) - k r with k = pi f / (Q v ln10), f 5 Hz, Q 200 (Krauss/Azimi value), v 3.5 km/s
  (land); the station terms s_sta (mean 0) are the empirical site/path factors.  A synthetic source of strength A0 gives
  A_sta = A0 * (20 km / r) * exp(-pi f (r - 20)/(Q v)) * 10^s_sta  (A0 = RMS velocity at 20 km hypocentral distance).
  The fit also gives A at B045 vs magnitude for the swarm (swarm_amplitudes.csv) to compare thresholds with
  earthquakes.
Synthetic tremor: a common smooth envelope (log-normal, 5-s correlation, unit RMS, 10 % cosine ends) times
independent 2-8 Hz Gaussian noise per station and component (tremor waveforms are incoherent at 20-50 km station
spacing; envelopes are coherent), delayed by the Furlong S time to each station; horizontals at A_sta, Z at 0.6 A_sta.
Sources at x = 0, 15, 30, 45 km on the fault trace (y = 0), 20 km depth (+ 15 and 25 km at x = 30);
durations 2, 10, 40 min; A0 ladder 1, 2, 4, 8, 16, 32, 64, 128 nm/s.  Four injections per day (6 h apart, random
offset), injected into real data of random days of each period (before / swarm / after); features recomputed
for the injected day (sci_fortuna_tremor_features.compute), then the same triggering (short and long LTA, with the
previous real day as LTA history), coincidence, features and location (sci_fortuna_tremor_detect).
Output: data/sci/fortuna2014_tremor/calib_injections.csv (one row per injection x run with detection, features,
location error), calib_station_terms.csv, swarm_amplitudes.csv.
Usage: python -I scripts/sci_fortuna_tremor_calib.py [--workers 6] [--reps 2]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
import sci_fortuna_tremor_detect as D  # noqa: E402
import sci_fortuna_tremor_features as FE  # noqa: E402
from sci_fortuna_tremor_mf import travel  # noqa: E402

F0, Q, VS = 5.0, 200.0, 3.5
# v2 (code review fixes 2-4, 8b): finer ladder, x = 42 instead of 45 (45 is the edge of the counting box), more repeats,
# 6-h injections; every hit event keeps its station list, location-window check and A0_est so that the summary applies
# exactly the real-event rules and units
AMPS = [8, 16, 24, 32, 45, 64, 90, 128]        # nm/s RMS at 20 km
DURS = [120, 600, 2400]
SOURCES = [(0, 20), (15, 20), (30, 20), (42, 20), (30, 15), (30, 25)]
LONG = dict(x=30, dep=20, dur=21600, amps=[32, 64, 128], reps=4)


def hypo_dist(lat, lon, dep, code):
    st = C.station_coords().loc[code]
    h = np.hypot((lon - st.lon) * 111.195 * np.cos(np.radians(40.5)), (lat - st.lat) * 111.195)
    return float(np.hypot(h, dep + st.elev / 1000.0 - st.depth / 1000.0))


def station_terms():
    """Fit log10 A = a_ev + s_sta - log10 r - k r on swarm events -> station terms, swarm amplitude table."""
    cat = C.load_catalog()
    ev = cat[(cat.t >= C.T0) & (cat.t < C.T1) & (cat.mag >= 1.8) & C.near_fault(cat.x, cat.y, cat.depth)
             & (cat.x >= 20) & (cat.x <= 35)].sort_values('t')
    rows = []
    for day, g in ev.groupby(ev.t.dt.floor('D')):
        F = D.load_feats([day], C.CODES)
        for r in g.itertuples():
            s = (r.t - day).total_seconds()
            for c in C.CODES:
                ts = travel(r.latitude, r.longitude, r.depth, c, 'S')
                a, b = int(s + ts - 2), int(s + ts + 6)
                if a < 0 or b > 86400:
                    continue
                x = F[c]['rmsA'][a:b]
                if not np.isfinite(x).all():
                    continue
                rows.append(dict(id=r.id, mag=r.mag, code=c, A=float(x.max()),
                                 r=hypo_dist(r.latitude, r.longitude, r.depth, c)))
    A = pd.DataFrame(rows)
    A = A[A.A > 0].copy()                                    # dead / zero channels
    k = np.pi * F0 / (Q * VS * np.log(10))
    A['y'] = np.log10(A.A) + np.log10(A.r) + k * A.r
    for _ in range(10):                                      # alternating means (event, station)
        A['ev'] = A.groupby('id').y.transform('mean') if 'st' not in A else (A.y - A.st).groupby(A.id).transform('mean')
        A['st'] = (A.y - A.ev).groupby(A.code).transform('mean')
        A['st'] -= A.drop_duplicates('code').st.mean()
    S = A.drop_duplicates('code').set_index('code').st
    return S, A


def synth(code, fs, n, src, A0, dur, t_inj, rng, env):
    lat, lon = src['lat'], src['lon']
    ts = travel(lat, lon, src['dep'], code, 'S')
    r = hypo_dist(lat, lon, src['dep'], code)
    amp = A0 * 1e-9 * (20.0 / r) * np.exp(-np.pi * F0 * (r - 20.0) / (Q * VS)) * 10 ** src['st'].get(code, 0.0)
    i0 = int(round((t_inj + ts) * fs))
    m = int(round(dur * fs))
    e = np.interp(np.arange(m) / fs, np.arange(len(env)), env)
    sos = butter(4, [2.0, 8.0], btype='band', fs=fs, output='sos')
    out = {}
    for comp, g in (('H1', 1.0), ('H2', 1.0), ('Z', 0.6)):
        w = sosfilt(sos, rng.standard_normal(m + int(20 * fs)))[int(20 * fs):]
        w = w / np.sqrt((w ** 2).mean()) * e * amp * g
        y = np.zeros(n)
        a, b = max(i0, 0), min(i0 + m, n)
        if b > a:
            y[a:b] = w[a - i0:b - i0]
        out[comp] = y
    return out, amp


def envelope(dur, rng):
    nt = int(dur) + 1
    g = rng.standard_normal(nt + 40)
    from scipy.ndimage import gaussian_filter1d
    g = gaussian_filter1d(g, 5.0)[20:20 + nt]
    g = g / g.std()
    e = np.exp(0.7 * g)
    tap = np.ones(nt)
    k = max(int(0.1 * nt), 1)
    tap[:k] = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
    tap[-k:] = tap[:k][::-1]
    e = e * tap
    return e / np.sqrt((e ** 2).mean())


def day_job(args):
    day, injs, seed, st_terms = args
    rng = np.random.default_rng(seed)
    prev = day - pd.Timedelta(days=1)
    feats = {}
    medA_prev, medA_day = {}, {}
    for code in C.CODES:
        d = C.load_day(code, day)
        fp = FE.feat_path(code, prev)
        if d is None or not os.path.exists(fp):
            continue
        fs = C.FS[C.KIND[code]]
        n = int(round(86400 * fs))
        add = {}
        for inj in injs:
            env = envelope(inj['dur'], np.random.default_rng(inj['eseed']))
            s, _ = synth(code, fs, n, dict(inj, st=st_terms), inj['A0'], inj['dur'], inj['t'], rng, env)
            for k, v in s.items():
                add[k] = add.get(k, 0) + v
        chans = list(d)

        def inject(ch, add=add, zonly=(C.KIND[code] == 'ez')):
            if ch[-1] == 'Z':
                return add['H1'] if zonly else add['Z']      # Z-only stations: station term fitted on Z
            return add['H1'] if ch[-1] in 'N1' else add['H2']
        o = FE.compute(d, code, day, fs, inject=inject)
        if o is None:
            continue
        feats[code] = o
        medA_prev[code] = np.load(fp)['medA']
        medA_day[code] = o['medA']
    if len(feats) < 6:
        return []
    ser = np.full((len(C.CODES), 2 * 8640), np.nan, np.float32)
    for i, c in enumerate(C.CODES):
        if c in feats:
            ser[i, :8640] = medA_prev[c]
            ser[i, 8640:] = medA_day[c]
    # day-local versions of the detect functions (NCH differs)
    out = []
    F = {c: dict(rmsA=np.r_[np.full(86400, np.nan, np.float32), feats[c]['rmsA']],
                 envA=np.r_[np.full(86400, np.nan, np.float32), feats[c]['envA']],
                 psd=(np.r_[np.full((8640, 101), np.nan, np.float16), feats[c]['psd']] if 'psd' in feats[c] else None))
         for c in feats}
    for run, par in D.RUNS.items():
        tr = []
        for i, c in enumerate(C.CODES):
            r = D.stalta(ser[i], par['nlta'])
            for a, b in D.trigger_onset(r):
                if (b - a) * 10.0 >= par['mindur'] and b >= 8640:
                    tr.append((c, a, b))
        act = np.zeros((len(C.CODES), 2 * 8640), bool)
        for c, a, b in tr:
            act[C.CODES.index(c), max(a - D.DIL, 0):b + D.DIL + 1] = True
        cnt = act.sum(0)
        on = cnt >= D.NCOIN
        dd = np.diff(np.r_[0, on.astype(np.int8), 0])
        evs = list(zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)))
        for inj in injs:
            s_a = 86400 + inj['t'] + inj['tmin']
            s_b = 86400 + inj['t'] + inj['tmax'] + inj['dur']
            hit = [(a, b) for a, b in evs if a * 10 < s_b + 30 and b * 10 > s_a - 30]
            base = {k: v for k, v in inj.items() if k != 'eseed'}
            if not hit:
                out.append(dict(base, run=run, detected=False, nev=0, hit_rank=-1))
                continue
            # one row per overlapping coincidence event: the summary counts an injection as recovered if ANY of them
            # passes every real-event rule and locates in the counting box
            for rank, (a, b) in enumerate(sorted(hit, key=lambda ab: -cnt[ab[0]:ab[1]].max())):
                stas = [C.CODES[k] for k in np.flatnonzero(act[:, a:b].any(1))]
                row = dict(base, run=run, detected=True, nev=len(hit), hit_rank=rank, nsta=int(cnt[a:b].max()),
                           ev_dur=(b - a) * 10.0, stations=' '.join(stas), ev_s0=a * 10.0 - 86400, ev_s1=b * 10.0 - 86400)
                row.update(D.window_feats(F, a * 10.0, b * 10.0, stas))
                mid = 0.5 * (a + b) * 10.0
                half = min(max(150.0, 0.5 * (b - a) * 10.0 + 30), 900.0)
                L = D.locate({c: F[c]['envA'][int(mid - half):int(mid + half)] for c in F}, list(F))
                if L:
                    row.update(L)
                    row['A0_est'] = D.a0_estimate(F, a * 10.0, b * 10.0, stas, L)
                off, rat = D.locwin_check(F, a * 10.0, b * 10.0)
                row.update(locwin_peak_offset_s=off, locwin_inside_ratio=rat)
                out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--reps', type=int, default=6)
    ap.add_argument('--seed', type=int, default=20261203)
    a = ap.parse_args()
    S, A = station_terms()
    S.rename('site_log10').to_csv(f'{C.OUT}/calib_station_terms.csv')
    A.to_csv(f'{C.OUT}/swarm_amplitudes.csv', index=False)
    C.log('station terms', S.round(2).to_dict(), 'events', A.id.nunique())
    xy, ll = C.fault_frame()
    rng = np.random.default_rng(a.seed)
    combos = [(sx, sz, A0, du) for sx, sz in SOURCES for A0 in AMPS for du in DURS]
    injs = []
    for rep in range(a.reps):
        for sx, sz, A0, du in combos:
            lat, lon = ll(sx, 0.0)
            injs.append(dict(x=sx, y=0.0, dep=float(sz), lat=float(lat), lon=float(lon), A0=A0, dur=du,
                             eseed=int(rng.integers(1 << 30))))
    rng.shuffle(injs)
    # 4 per day in 6-h slots, days drawn uniformly from the whole window (not the first day: LTA history)
    days = pd.date_range(C.T0 + pd.Timedelta(days=1), C.T1 - pd.Timedelta(days=1), freq='D')
    jobs = []
    for i in range(0, len(injs), 4):
        day = days[rng.integers(len(days))]
        grp = injs[i:i + 4]
        for k, inj in enumerate(grp):
            inj['t'] = float(k * 21600 + rng.uniform(600, 21600 - 2400 - 900))
            inj['day'] = day
            inj['period'] = str(C.period_of([day])[0])
            tt = [travel(inj['lat'], inj['lon'], inj['dep'], c, 'S') for c in C.CODES]
            inj['tmin'], inj['tmax'] = min(tt), max(tt)
        jobs.append((day, grp, int(rng.integers(1 << 30)), S.to_dict()))
    # 6-h injections, one per day (code review fix 8b)
    lat, lon = ll(LONG['x'], 0.0)
    tt = [travel(float(lat), float(lon), float(LONG['dep']), c, 'S') for c in C.CODES]
    for A0 in LONG['amps']:
        for rep in range(LONG['reps']):
            day = days[rng.integers(len(days))]
            inj = dict(x=LONG['x'], y=0.0, dep=float(LONG['dep']), lat=float(lat), lon=float(lon), A0=A0, dur=LONG['dur'],
                       eseed=int(rng.integers(1 << 30)), t=float(rng.uniform(1800, 86400 - LONG['dur'] - 1800)), day=day,
                       period=str(C.period_of([day])[0]), tmin=min(tt), tmax=max(tt))
            injs.append(inj)
            jobs.append((day, [inj], int(rng.integers(1 << 30)), S.to_dict()))
    import pickle      # own file: the job list, to regenerate injected waveforms for the blind record sections
    pickle.dump(jobs, open(f'{C.BASE}/calib_jobs.pkl', 'wb'))
    C.log(len(injs), 'injections on', len(jobs), 'injection-days')
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for rr in ex.map(day_job, jobs) for r in rr]
    R = pd.DataFrame(res)
    M = pd.read_csv(f'{C.OUT}/masks.csv')       # final masks are re-applied in the summary
    s0 = (R.day - C.T0).dt.total_seconds() + R.t
    s1 = s0 + R.dur + R.tmax
    for k in ('catalog', 'matched_filter', 'teleseism', 'post_mainshock_24h'):
        R[f'mask_{k}'] = D.masked(s0.values, s1.values, M, k)
    R.to_csv(f'{C.OUT}/calib_injections.csv', index=False)
    C.log('done', len(R), R.groupby(['run', 'A0']).detected.mean().round(2).to_dict())


if __name__ == '__main__' and not {'--blind', '--blind-rejects'} & set(sys.argv):
    main()


# ------------------------------------------------------------------ blind record sections (code review fix 3c)
def injected_day(job):
    """Re-create the injected day of a calibration job (same random draws as day_job) -> dict code -> (x m/s of the
    classification channel incl. synthetic, fs)."""
    day, injs, seed, st_terms = job
    rng = np.random.default_rng(seed)
    prev = day - pd.Timedelta(days=1)
    out = {}
    for code in C.CODES:
        d = C.load_day(code, day)
        fp = FE.feat_path(code, prev)
        if d is None or not os.path.exists(fp):
            continue
        fs = C.FS[C.KIND[code]]
        n = int(round(86400 * fs))
        add = {}
        for inj in injs:
            env = envelope(inj['dur'], np.random.default_rng(inj['eseed']))
            s_, _ = synth(code, fs, n, dict(inj, st=st_terms), inj['A0'], inj['dur'], inj['t'], rng, env)
            for k, v in s_.items():
                add[k] = add.get(k, 0) + v
        ch = next((c for c in d if c[-1] in 'N1'), list(d)[0])
        x, ok = d[ch]
        sens = C.sensitivity(code, ch, day)
        comp = 'Z' if ch[-1] == 'Z' else 'H1'
        if C.KIND[code] == 'ez':
            comp = 'H1'
        out[code] = (x / sens + add[comp] * ok, fs)
    return out


def blind_sections(n=15, seed=5, real=None, od_name='review_blind'):
    """Record sections of n recovered injections (A0 32-64 nm/s, 2-40 min) in the format of the real candidates'
    review plots, mixed with the real near-fault candidates under random names (BASE/review_blind/); the key is
    written to BASE/review_blind_key.csv (open only after labelling)."""
    import pickle      # own file written by main()
    import shutil
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    jobs = pickle.load(open(f'{C.BASE}/calib_jobs.pkl', 'rb'))
    R = pd.read_csv(f'{C.OUT}/calib_injections.csv', parse_dates=['day'])
    import sci_fortuna_tremor_summary as SU
    TH = json.load(open(f'{C.OUT}/calib_thresholds.json'))
    R['passes'] = SU.inj_pass(R, TH['IMP_MAX'])
    cand = R[R.passes & (R.run == 'short') & R.A0.isin([32, 45, 64]) & (R.dur < 21600)].drop_duplicates(['day', 't'])
    cand = cand.sample(min(n, len(cand)), random_state=seed)
    od = f'{C.BASE}/{od_name}'
    shutil.rmtree(od, ignore_errors=True)
    os.makedirs(od)
    rng = np.random.default_rng(seed)
    key = []
    st = C.station_coords()
    xy, _ = C.fault_frame()
    sx, _ = xy(st.lat.values, st.lon.values)
    order = [st.index[i] for i in np.argsort(sx)]

    def plot(data, a, b, dur, name):
        fig, ax = plt.subplots(figsize=(10, 7))
        for k, code in enumerate(order):
            if code not in data:
                continue
            x, fs = data[code]
            y = sosfilt(butter(4, [2, 8], btype='band', fs=fs, output='sos'), x)
            w = y[int(max(a, 0) * fs):int(min(b, 86400) * fs)]
            if len(w) == 0 or np.std(w) == 0:
                continue
            tt = np.arange(len(w)) / fs - 120
            ax.plot(tt, k + 0.4 * w / np.percentile(np.abs(w), 99), lw=0.3, color='k')
            ax.text(tt[0], k + 0.3, code, fontsize=7, color='b')
        ax.axvspan(0, dur, color='orange', alpha=0.15)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel('s after event start (stations ordered by along-fault x)')
        fig.savefig(f'{od}/{name}.png', dpi=90)
        plt.close(fig)

    for r in cand.itertuples():
        job = next(j for j in jobs if j[0] == r.day and any(abs(i['t'] - r.t) < 1e-6 for i in j[1]))
        name = f'{rng.integers(1e9):09d}'
        plot(injected_day(job), r.ev_s0 - 120, r.ev_s1 + 120, r.ev_s1 - r.ev_s0, name)
        key.append(dict(file=name, kind='injection', day=r.day, t=r.t, A0=r.A0, dur=r.dur, x=r.x))
    if real is None:
        real = pd.read_csv(f'{C.OUT}/candidates_near_fault.csv', parse_dates=['t0', 't1'])
    for r in real.itertuples():
        day = r.t0.floor('D')
        data = {}
        for code in C.CODES:
            d = C.load_day(code, day)
            if not d:
                continue
            ch = next((c for c in d if c[-1] in 'N1'), list(d)[0])
            data[code] = (d[ch][0] / C.sensitivity(code, ch, day), C.FS[C.KIND[code]])
        s0 = (r.t0 - day).total_seconds()
        name = f'{rng.integers(1e9):09d}'
        plot(data, s0 - 120, (r.t1 - day).total_seconds() + 120, r.dur, name)
        key.append(dict(file=name, kind='real', t0=r.t0, cls=getattr(r, 'cls', 'candidate')))
    pd.DataFrame(key).to_csv(f'{C.BASE}/{od_name}_key.csv', index=False)
    C.log(len(key), 'blind record sections in', od)


def blind_rejects():
    """Code review re-check R1: record sections of ALL near-fault events rejected by a rule (impulsive, too_short,
    loc_by_outside_signal, telemetry), mixed with 15 recovered injections, under random names (BASE/review_rejects/)."""
    E = pd.read_csv(f'{C.OUT}/events_classified.csv.gz', parse_dates=['t0', 't1'])
    r = E[E.near & E.cls.isin(['impulsive', 'too_short', 'loc_by_outside_signal', 'telemetry/EH-only'])]
    blind_sections(n=15, seed=9, real=r, od_name='review_rejects')


if __name__ == '__main__' and '--blind' in sys.argv:
    blind_sections()
if __name__ == '__main__' and '--blind-rejects' in sys.argv:
    blind_rejects()

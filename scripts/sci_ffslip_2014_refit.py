#!/usr/bin/env python3
"""2014-15 separation tests (plans/ferndale_2014_separation_plan.md + review): window velocities for T1 / T5 from the S1
trajectory model refitted with CUSTOM windows (S1 imported, not modified). 2026-12-03. NOT REVIEWED.

Windows: 6-month (20 Jun / 20 Dec) 2008-06-20..2013-12-20 (W0 = the 10 half-year windows of 2008-06-20..2013-06-20), then
  2013-12-20 | 2014-03-10 (M6.8; 2014 Fortuna swarm from ~2014-03-02) | 2014-06-10 (3-month window right after the M6.8) |
  2014-12-20 | 2015-06-20 | 2015-11-01 (the 2015-16 swarm, from 2015-12-19, lies inside 2015-11-01..2016-06-20) | 2016-06-20 |
  2016-12-08 (M6.6) | 2017-06-20 | 6-month to 2021-12-20 | 2022-06-20 | 2022-12-20 | 2023-02-20 | 2023-12-20 | 2024-12-05.
  Windows that start / end at a modelled quake begin / end on the first full post-quake day (as S1).
Trajectory model: as S1 (raw NGL, far-station common mode 'mixed', seasonal, NGL steps, free 2010/2014/2021/2022 steps, network
  terms fixed at the S1 tau-300 amplitudes incl. the 2015-01-28 M5.7 and 2016-12-08 M6.6 step patterns) EXCEPT:
  - the 2014 M6.8 postseismic network term is NOT removed (amplitude 0): the window velocities keep it, so T1 / T5 fit it with
    a free amplitude and decay time (tau <= 1000 d);
  - ETS (code review 2026-12-03): MAIN run --ets none (free mid-window steps correlate ~0.87 with that window's rate and the Lu
    episodes cluster in the tested windows); SENSITIVITY --ets free = free per-station steps at the episode midpoints (Lu 2026
    tremor catalogue, box 39.9-41.0 N, 123.7-122.6 W, >= ETS_MIN_EVENTS events) for stations east of ETS_LON_MIN = 123.6 W only,
    written with the suffix _etsfree. (A one-amplitude-per-episode modelled pattern is not implemented.)
Outputs (data/sci/ferndale_slip/s2014_*, smoke: .../smoke/): s2014_windows.csv, s2014_window_velocities[_etsfree].csv (S1
  layout, set 'near'), s2014_ets_episodes.csv.
Usage: nice -n 10 python -I scripts/sci_ffslip_2014_refit.py [--smoke] [--procs 4] [--ets none|free]
"""
import os
import sys
import json
import time
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s1_velocities as S1                                    # noqa: E402  (imported, not modified)

OUT0 = f'{R0}/data/sci/ferndale_slip'
ETS_BOX = dict(lat=(39.9, 41.0), lon=(-123.7, -122.6))
ETS_MIN_EVENTS, ETS_LON_MIN = 150, -123.6
SPECIAL = ['2013-12-20', '2014-03-10', '2014-06-10', '2014-12-20', '2015-06-20', '2015-11-01', '2016-06-20', '2016-12-08', '2017-06-20']


SPECIAL_ANNUAL = ['2014-03-10', '2014-06-10', '2015-06-10', '2016-06-10', '2016-12-08', '2017-06-20']


def windows(layout='half'):
    """layout 'half' (superseded for T1: 6-month windows treated as independent overstate the noise ~2x, review 2026-12-03);
    'annual' (T1 main): 1-yr windows anchored at 03-10 before the M6.8 and at 06-10 after it, the 3-month window 2014-03-10..06-10
    (its own term in T1), 2016-06-10..12-08 to the M6.6, then 1-yr windows from 2017-06-20 - the S1 noise table and window
    independence (lag-1 -0.28 vs -0.25 expected) are measured for 1-yr windows"""
    if layout == 'annual':
        e = [pd.Timestamp('2008-06-20')] + [pd.Timestamp(f'{y}-03-10') for y in range(2009, 2014)] + [pd.Timestamp(d) for d in SPECIAL_ANNUAL]
        e += [pd.Timestamp(f'{y}-06-20') for y in range(2018, 2022)]
    else:
        e = [pd.Timestamp(f'{y}-{md}') for y in range(2008, 2014) for md in ('06-20', '12-20')]
        e += [pd.Timestamp(d) for d in SPECIAL]
        e += [pd.Timestamp(f'{y}-{md}') for y in range(2017, 2022) for md in ('06-20', '12-20')]
    e += [pd.Timestamp(d) for d in ('2021-12-20', '2022-06-20', '2022-12-20', '2023-02-20', '2023-12-20')] + [S1.D1]
    e = sorted({d for d in e if S1.D0 <= d <= S1.D1})
    W = pd.DataFrame(dict(t0=e[:-1], t1=e[1:])); W['mjd0'] = [S1.mjd(t) for t in W.t0]; W['mjd1'] = [S1.mjd(t) for t in W.t1]
    for k, (d, fr, _, _) in S1.QK.items():
        W.loc[W.t0 == pd.Timestamp(d), 'mjd0'] += 1; W.loc[W.t1 == pd.Timestamp(d), 'mjd1'] += 1
    W['L_yr'] = (W.mjd1 - W.mjd0) / 365.25; W['label'] = [f'{a:%Y-%m-%d}..{b:%Y-%m-%d}' for a, b in zip(W.t0, W.t1)]
    W['epoch'] = np.where(W.t0 >= pd.Timestamp('2022-12-20'), 'II', 'I')
    W['touches_tested'] = [any(a - pd.Timedelta('30D') <= pd.Timestamp(d) <= b + pd.Timedelta('30D') for d in S1.TESTED_NULL) for a, b in zip(W.t0, W.t1)]
    return W


def ets_episodes():
    lu = pd.read_csv(f'{R0}/data/catalogs/lu2026_tremor_zenodo18449398/california_tremor_2000_2025.csv')
    lu['t'] = pd.to_datetime(dict(year=lu.year, month=lu.month, day=lu.day))
    b = lu[lu.lat.between(*ETS_BOX['lat']) & lu.lon.between(*ETS_BOX['lon'])]
    d = b.groupby('t').size().reindex(pd.date_range('2008-01-01', '2024-12-31'), fill_value=0); eps = []
    for t in d.index[d >= 10]:
        if eps and (t - eps[-1][1]).days <= 5:
            eps[-1][1] = t
        else:
            eps.append([t, t])
    E = pd.DataFrame([dict(start=a, end=b_, n_events=int(d[a:b_].sum())) for a, b_ in eps])
    E = E[E.n_events >= ETS_MIN_EVENTS].reset_index(drop=True); E['mid'] = E.start + (E.end - E.start) / 2
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--ets', default='none', choices=['none', 'free'])
    ap.add_argument('--layout', default='annual', choices=['annual', 'half'])
    a = ap.parse_args(); a.procs = min(a.procs, 4); out = f'{OUT0}/smoke' if a.smoke else OUT0; os.makedirs(out, exist_ok=True)
    sfx = ('' if a.ets == 'none' else '_etsfree'); lsx = '_annual' if a.layout == 'annual' else ''
    W = windows(a.layout); E = ets_episodes(); W.to_csv(f'{out}/s2014_windows{lsx}.csv', index=False); E.to_csv(f'{out}/s2014_ets_episodes.csv', index=False)
    print(W[['label', 'L_yr', 'epoch']].to_string(), flush=True); print(f'ETS episodes (>= {ETS_MIN_EVENTS} events):\n' + E.to_string(), flush=True)
    opt = S1.options((['--smoke'] if a.smoke else []) + ['--tau', '300', '--procs', str(a.procs)])
    near, far = S1.station_lists(a.smoke); meta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    P = pd.read_csv(f'{OUT0}/smoke/s0_quake_patterns.csv' if a.smoke else f'{OUT0}/s0_quake_patterns.csv')
    t0 = time.time(); cmes, used = S1.common_mode(far, meta, None, a.procs); cme = S1.cme_choice(cmes, opt.cme)
    AM = json.load(open(f'{OUT0}/s1_network_amplitudes.json'))['amp_by_tau']['300']
    cols = S1.net_columns(opt); amp = np.array([0.0 if c[0] == 'post_q2014' else AM.get(c[0], 0.0) for c in cols])
    D = S1.prepare(near, W, cme, opt, meta)
    for s, d in D.items():                                                 # ETS steps (sensitivity only), stations east of 123.6 W
        if a.ets == 'free' and meta.loc[s, 'lon'] > ETS_LON_MIN:
            for e in E.itertuples():
                m = S1.mjd(e.mid)
                if d['m'].min() < m - 30 and d['m'].max() > m + 30:
                    d['G'] = np.c_[d['G'], (d['m'] >= m).astype(float)]; d['names'] = d['names'] + [f'step_ets_{e.mid:%Y%m%d}']
    res, _, _ = S1.fit_network(D, P, cols, 300.0, fixed_amp=amp)
    T = S1.window_table(res, W, 'near')
    Tm = pd.read_csv(f'{OUT0}/s1_window_velocities.csv', usecols=['sta', 'comp', 'station_factor']).drop_duplicates(['sta', 'comp'])
    T = T.merge(Tm, on=['sta', 'comp'], how='left'); T['station_factor'] = T.station_factor.fillna(1.0); T['tau_d'] = 0.0
    T.to_csv(f'{out}/s2014_window_velocities{lsx}{sfx}.csv', index=False)
    print(f'refit: {len(D)} near stations, {len(W)} windows, {time.time() - t0:.0f} s; saved {out}', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Fortuna 2014 search: hourly 2-8 Hz noise LEVELS as a detector for steady (hours-days) tremor (code review fix 8;
the user approved noise-amplitude modelling for detection only - this is not dv/v).

Input: data/sci/fortuna2014_tremor/env_hourly.csv (log10 hourly median of the 10-s 2-8 Hz medians per station, NDBC Hs,
wind, Eureka rain, storm flag; sci_fortuna_tremor_env.py), PNSN tremor windows (data/sci/ducellier/pnsn_tremor_south.csv,
lon > 123.4 W, lat 40-41.6 N).

(a) Positive control: per station, OLS over all non-storm hours 2013-09..2015-02
      log10 A_h = PNSN term + Hs + Hs^2 + rain + hour-of-day (24) + weekday (7) + 30-day blocks (seasonal control)
    PNSN term = indicator of hours with >= 6 PNSN windows ('tremor hours').  Standard errors from residuals with a
    48-h block bootstrap (200 draws).  Expected: positive at the eastern stations if the PNSN tremor raises their level.
(b) Steady tremor near the fault: N - F = mean residual (same model without the PNSN term) of the near stations
    (PB.B045, NC.KMPB, NC.KCT, BK.JCC) minus the far stations (NC.KHMB, NC.KMR, NC.KCS, PB.B935, PB.B049), daily and
    weekly means; period means (before / preswarm / swarm / after).  Sensitivity: a steady source at x 30 km, 20 km depth
    with strength A0 (same amplitude model and station terms as the injections) raises each station's median level by
    0.5 log10(1 + (A_sta / N_sta)^2), N_sta = the station's median noise (RMS ~ 1.25 x median |x|); the A0 that shifts
    the weekly N - F by 2 x its weekly scatter is the steady-tremor threshold.
Output: data/sci/fortuna2014_tremor/levels_pnsn_control.csv, levels_near_far_daily.csv, levels_summary.json.
Usage: python -I scripts/sci_fortuna_tremor_levels.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

NEAR = ['PB.B045', 'NC.KMPB', 'NC.KCT', 'BK.JCC']
FAR = ['NC.KHMB', 'NC.KMR', 'NC.KCS', 'PB.B935', 'PB.B049']


def design(H, pn=None, blocks=True):
    loc = H.index - pd.Timedelta(hours=8)
    X = pd.DataFrame({'c': 1.0, 'Hs': H.Hs, 'Hs2': H.Hs ** 2, 'rain': H.rain}, index=H.index)
    if pn is not None:
        X['pnsn'] = pn
    blk = ((H.index - C.T0).days // 30).astype(int)
    parts = [X, pd.get_dummies(loc.hour, prefix='h', drop_first=True).set_index(H.index).astype(float),
             pd.get_dummies(loc.dayofweek, prefix='d', drop_first=True).set_index(H.index).astype(float)]
    if blocks:
        parts.append(pd.get_dummies(blk, prefix='b', drop_first=True).set_index(H.index).astype(float))
    X = pd.concat(parts, axis=1)
    return X


def main():
    H = pd.read_csv(f'{C.OUT}/env_hourly.csv', parse_dates=['hour']).set_index('hour')
    H = H[(H.index >= C.T0) & (H.index < C.T1)]
    pn = pd.read_csv(f'{C.ROOT}/data/sci/ducellier/pnsn_tremor_south.csv', parse_dates=['time'])
    pn = pn[(pn.lon > -123.4) & pn.lat.between(40.0, 41.6)]
    cnt = pn.time.dt.floor('h').value_counts().reindex(H.index, fill_value=0)
    trem = (cnt >= 6).astype(float)
    ok = ~H.storm_flag.astype(bool) & H.Hs.notna() & H.rain.notna()
    rng = np.random.default_rng(0)
    rows = []
    X = design(H, trem)
    for c in C.CODES:
        y = H[c]
        m = ok & y.notna()
        Xm, ym = X[m].values, y[m].values
        b, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        res = ym - Xm @ b
        k = list(X.columns).index('pnsn')
        # 48-h block bootstrap of residuals
        nb = len(ym) // 48
        bs = []
        for _ in range(200):
            idx = np.concatenate([np.arange(j * 48, j * 48 + 48) for j in rng.integers(0, nb, nb)])
            yb = ym[idx]
            bb, *_ = np.linalg.lstsq(Xm[idx], yb, rcond=None)
            bs.append(bb[k])
        rows.append(dict(code=c, pnsn_coef_log10=b[k], se_block_boot=float(np.std(bs)), n_hours=int(m.sum()),
                         n_tremor_hours=int(trem[m].sum())))
    P = pd.DataFrame(rows)
    P.to_csv(f'{C.OUT}/levels_pnsn_control.csv', index=False)
    C.log('\n' + P.round(3).to_string())
    # (b) steady tremor: residuals of the environment model WITHOUT seasonal blocks (blocks would absorb weeks-long tremor)
    X0 = design(H, blocks=False)
    R = pd.DataFrame(index=H.index)
    for c in NEAR + FAR:
        y = H[c]
        m = ok & y.notna()
        b, *_ = np.linalg.lstsq(X0[m].values, y[m].values, rcond=None)
        R[c] = np.where(m, y - X0.values @ b, np.nan)
    nf = R[NEAR].median(1) - R[FAR].median(1)
    daily = nf.resample('D').median()
    weekly = nf.resample('W').median()
    b45w = R['PB.B045'].resample('W').median()
    out = pd.DataFrame({'near_minus_far': daily, 'B045': R['PB.B045'].resample('D').median()})
    out['period'] = C.period_of(out.index)
    out.to_csv(f'{C.OUT}/levels_near_far_daily.csv', index_label='day')
    per = out.groupby('period')[['near_minus_far', 'B045']].median().round(4)
    C.log('\n' + per.to_string())
    rsd = lambda v: float(1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))))  # noqa: E731
    sd_w, sd_b = rsd(weekly.values), rsd(b45w.values)
    # sensitivity to a steady source at x 30 km, 20 km depth (same amplitude model and station terms as the injections)
    from sci_fortuna_tremor_calib import hypo_dist
    xy, ll = C.fault_frame()
    lat, lon = ll(30.0, 0.0)
    site = pd.read_csv(f'{C.OUT}/calib_station_terms.csv', index_col=0).iloc[:, 0].to_dict()
    medA = H[NEAR + FAR].median()                                  # log10 median |x| (m/s)
    def rise(A0):
        d = {}
        for c in NEAR + FAR:
            r = hypo_dist(float(lat), float(lon), 20.0, c)
            a = A0 * 1e-9 * (20 / r) * np.exp(-np.pi * 5 * (r - 20) / (200 * 3.5)) * 10 ** site.get(c, 0.0)
            n = 1.25 * 10 ** medA[c]
            d[c] = 0.5 * np.log10(1 + (a / n) ** 2)
        return d
    grid = np.geomspace(0.5, 1000, 300)
    nfs = np.array([np.median([rise(a)[c] for c in NEAR]) - np.median([rise(a)[c] for c in FAR]) for a in grid])
    b45 = np.array([rise(a)['PB.B045'] for a in grid])
    thr_nf = float(grid[np.argmax(nfs >= 2 * sd_w)]) if (nfs >= 2 * sd_w).any() else np.nan
    thr_b = float(grid[np.argmax(b45 >= 2 * sd_b)]) if (b45 >= 2 * sd_b).any() else np.nan
    S = dict(pnsn_tremor_hours=int(trem.sum()), weekly_near_minus_far_robust_sd=sd_w, weekly_B045_robust_sd=sd_b,
             steady_A0_threshold_near_minus_far_nm_s=thr_nf, steady_A0_threshold_B045_nm_s=thr_b,
             max_near_minus_far_shift=float(nfs.max()), period_medians=per.to_dict())
    json.dump(S, open(f'{C.OUT}/levels_summary.json', 'w'), indent=1)
    C.log(S)


if __name__ == '__main__':
    main()

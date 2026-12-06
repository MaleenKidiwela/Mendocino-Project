#!/usr/bin/env python3
"""Fortuna 2014 tremor search: environmental background of the detector (review change 8; Krauss et al.
environmental_modeling adapted to land stations).  NOTE: this uses continuous noise AMPLITUDES (hourly medians of the
detector band) to model detection conditions; it is not ambient-noise dv/v work.

Hourly median of the 10-s 2-8 Hz medians (medA, classification channel) per station, log10; for the 40-sps stations
also the 10-20 Hz PSD level (hourly median of the 10-s Welch blocks).  Linear model per station:
  log10 A_h = c + b1 Hs + b2 Hs^2 + b3 WSPD + b4 WSPD^2 + b5 rain(day, mm) + hour-of-day (24, local PST) + weekday (7)
Hs, WSPD: NDBC 46022 (Eel River buoy; 46213 fills gaps), hourly; rain: Eureka GHCN USW00024213 (daily).
(ERA5 wind is not available on this machine; the buoy wind is used instead; it covers ~40 % of the hours, gaps
filled with the median plus a missing-wind indicator.)
Storm / surf flag per hour: Hs >= 4 m or WSPD >= 12 m/s or rain >= 20 mm/day, or model-predicted level >= the station's
90th percentile.
Output: data/sci/fortuna2014_tremor/env_hourly.csv (hourly levels + drivers + flag), env_fit.csv (per-station R^2,
coefficients).
Usage: python -I scripts/sci_fortuna_tremor_env.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
from sci_fortuna_tremor_detect import load_series  # noqa: E402


def ndbc():
    fr = []
    for b in ('46022', '46213'):
        for y in (2013, 2014, 2015):
            fn = f'{C.META}/ndbc/{b}h{y}.txt.gz'
            if not os.path.exists(fn) or os.path.getsize(fn) < 1000:
                continue
            d = pd.read_csv(fn, sep=r'\s+', skiprows=[1], compression=None)   # view_text_file serves plain text
            d = d.rename(columns={'#YY': 'YY'})
            d['t'] = pd.to_datetime(dict(year=d.YY, month=d.MM, day=d.DD, hour=d.hh, minute=d.mm))
            d['buoy'] = b
            fr.append(d[['t', 'buoy', 'WVHT', 'WSPD']])
    d = pd.concat(fr)
    d.loc[d.WVHT >= 99, 'WVHT'] = np.nan
    d.loc[d.WSPD >= 99, 'WSPD'] = np.nan
    d['h'] = d.t.dt.floor('h')
    g = d.groupby(['h', 'buoy'])[['WVHT', 'WSPD']].mean().unstack('buoy')
    hs = g['WVHT']['46022'].fillna(g['WVHT'].get('46213'))
    ws = g['WSPD']['46022'].fillna(g['WSPD'].get('46213')) if '46022' in g['WSPD'] else g['WSPD'].iloc[:, 0]
    return pd.DataFrame({'Hs': hs, 'WSPD': ws})


def main():
    medA = load_series('medA')
    t = C.T0 + pd.to_timedelta(np.arange(medA.shape[1]) * 10, unit='s')
    A = medA.T.astype(float)
    A[~(A > 0)] = np.nan                                   # zero = dead / flat channel chunks
    H = pd.DataFrame(np.log10(A), index=t, columns=C.CODES).resample('h').median()
    N = ndbc().reindex(H.index)
    N = N.interpolate(limit=6)
    rain = pd.read_csv(f'{C.ROOT}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
    rain['PRCP'] = pd.to_numeric(rain.PRCP, errors='coerce') / 10.0     # tenths of mm -> mm
    rain = rain.set_index('DATE').PRCP
    H['rain'] = rain.reindex(H.index.floor('D')).values
    H['Hs'], H['WSPD'] = N.Hs.values, N.WSPD.values
    loc = H.index - pd.Timedelta(hours=8)
    rows, pred = [], {}
    for c in C.CODES:
        y = H[c]
        # buoy wind covers only ~40 % of the hours (46022 gaps; 46213 has no anemometer) -> filled with its median and
        # an indicator, so the wave / rain / cultural terms use every hour
        wmiss = H.WSPD.isna().astype(float)
        wf = H.WSPD.fillna(H.WSPD.median())
        X = pd.DataFrame({'Hs': H.Hs, 'Hs2': H.Hs ** 2, 'W': wf, 'W2': wf ** 2, 'rain': H.rain, 'Wmiss': wmiss}, index=H.index)
        X = pd.concat([X, pd.get_dummies(loc.hour, prefix='h', drop_first=True).set_index(H.index).astype(float),
                       pd.get_dummies(loc.dayofweek, prefix='d', drop_first=True).set_index(H.index).astype(float)], axis=1)
        X.insert(0, 'c', 1.0)
        m = y.notna() & X.notna().all(1)
        if m.sum() < 500:
            continue
        b, *_ = np.linalg.lstsq(X[m].values, y[m].values, rcond=None)
        p = X.values @ b
        r2 = 1 - np.var(y[m] - p[m]) / np.var(y[m])
        # partial R^2 of the weather terms (drop them)
        Xc = X.drop(columns=['Hs', 'Hs2', 'W', 'W2', 'rain', 'Wmiss'])
        b2, *_ = np.linalg.lstsq(Xc[m].values, y[m].values, rcond=None)
        r2_cult = 1 - np.var(y[m] - Xc[m].values @ b2) / np.var(y[m])
        dn = X[m].assign(h=loc[m].hour)
        rows.append(dict(code=c, n=int(m.sum()), r2=r2, r2_hour_weekday_only=r2_cult, b_Hs=b[1], b_Hs2=b[2], b_W=b[3],
                         b_W2=b[4], b_rain=b[5],
                         day_night_log10=float(np.nanmedian(y[m][(loc[m].hour >= 9) & (loc[m].hour <= 17)]) - np.nanmedian(y[m][(loc[m].hour <= 4)]))))
        pred[c] = pd.Series(p, index=H.index)
    F = pd.DataFrame(rows)
    F.to_csv(f'{C.OUT}/env_fit.csv', index=False)
    P = pd.DataFrame(pred)
    hi = (P > P.quantile(0.9)).mean(1) >= 0.5
    H['storm_flag'] = (H.Hs >= 4) | (H.WSPD >= 12) | (H.rain >= 20) | hi
    H.to_csv(f'{C.OUT}/env_hourly.csv', index_label='hour')
    C.log(F.round(3).to_string())
    C.log('storm-flagged hours', int(H.storm_flag.sum()), 'of', len(H))


if __name__ == '__main__':
    main()

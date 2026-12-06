#!/usr/bin/env python3
"""Ferndale fault-wide template matching: the fixed station table with epochs and the daily availability matrix
(review plans/ferndale_fault_mf_review.md change 3).
  epochs  NCEDC channel epochs (HH/EH Z,N,E,1,2) of the fixed stations 2014-2026 with sensor descriptions and
          sensitivities -> data/sci/ferndale_mf/station_epochs.csv; sensor/location changes (new sensor description,
          location code or sensitivity change > 1 %) -> data/sci/ferndale_mf/station_changes.csv
  avail   daily availability (1 = day file present, 0 = NCEDC empty / archive missing, -1 = pending) per fixed station
          -> data/sci/ferndale_mf/availability_daily.csv (+ per-year summary printed)
Usage: python -I scripts/sci_fd_mf_stations.py epochs|avail
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402


def epochs():
    from obspy.clients.fdsn import Client
    from obspy import UTCDateTime
    cl = Client('NCEDC', timeout=300)
    rows = []
    for n, s, locs, band, kind in C.STATIONS:
        inv = cl.get_stations(network=n, station=s, starttime=UTCDateTime(2013, 12, 1), level='response')
        for net in inv:
            for sta in net:
                for ch in sta:
                    if ch.code[:2] != band or ch.location_code not in locs:
                        continue
                    try:
                        sens = float(ch.response.instrument_sensitivity.value)
                    except Exception:
                        sens = np.nan
                    rows.append(dict(code=f'{n}.{s}', loc=ch.location_code, chan=ch.code, sr=ch.sample_rate,
                                     start=str(ch.start_date)[:19], end=str(ch.end_date)[:19] if ch.end_date else '',
                                     sensor=(ch.sensor.description if ch.sensor else '') or '', sens=sens,
                                     dip=ch.dip, azimuth=ch.azimuth))
    E = pd.DataFrame(rows).sort_values(['code', 'chan', 'start'])
    E = E[(E.end == '') | (E.end >= '2014-01-01')]
    E.to_csv(f'{C.OUT}/station_epochs.csv', index=False)
    ch = []
    for (code, chan), g in E.groupby(['code', 'chan']):
        g = g.sort_values('start')
        for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            why = []
            if a.sensor != b.sensor:
                why.append(f'sensor {a.sensor} -> {b.sensor}')
            if a.loc != b.loc:
                why.append(f'loc {a.loc} -> {b.loc}')
            if np.isfinite(a.sens) and np.isfinite(b.sens) and abs(b.sens / a.sens - 1) > 0.01:
                why.append(f'sensitivity x{b.sens / a.sens:.3f}')
            if a.azimuth != b.azimuth or a.dip != b.dip:
                why.append(f'orientation az {a.azimuth}->{b.azimuth} dip {a.dip}->{b.dip}')
            if a.end and b.start > a.end:
                why.append(f'gap {a.end[:10]} .. {b.start[:10]}')
            if why:
                ch.append(dict(code=code, chan=chan, time=b.start, change='; '.join(why)))
    D = pd.DataFrame(ch)
    D.to_csv(f'{C.OUT}/station_changes.csv', index=False)
    print(D.to_string())


def _ts(x):
    x = x.replace('/', '-')
    if ':60' in x:                                     # leap second
        return pd.Timestamp(x.replace(':60', ':59')) + pd.Timedelta(seconds=1)
    return pd.Timestamp(x)


def avail():
    """daily data fraction of the vertical channel of every fixed station, 2014-2026: NC/BK from the NCEDC fdsnws
    availability service (all location codes, quality D/Q/M/R), PB from the 20-sps archive (file present = 1)."""
    import json
    import urllib.request
    A = pd.DataFrame(0.0, index=C.DAYS, columns=C.CODES)
    day_s = 86400.0
    for n, s, locs, band, kind in C.STATIONS:
        code = f'{n}.{s}'
        if kind == 'pb':
            A[code] = [1.0 if C.FT.pb20_path(code, d) and os.path.exists(C.FT.pb20_path(code, d)) else 0.0 for d in C.DAYS]
            continue
        url = (f'https://service.ncedc.org/fdsnws/availability/1/query?network={n}&station={s}&channel={band}Z'
               f'&starttime={C.T0:%Y-%m-%d}&endtime={C.T1:%Y-%m-%d}&merge=overlap,quality&mergegaps=1')
        js = json.load(urllib.request.urlopen(url, timeout=300))
        cov = np.zeros(len(C.DAYS))
        for dsrc in js.get('datasources', []):
            if dsrc.get('location', '--').replace('--', '') not in locs:
                continue
            for a, b in dsrc['timespans']:
                t0, t1 = _ts(a), _ts(b)
                d = t0.floor('D')
                while d < t1:
                    k = (d - C.T0).days
                    if 0 <= k < len(cov):
                        cov[k] += (min(t1, d + pd.Timedelta(days=1)) - max(t0, d)).total_seconds() / day_s
                    d += pd.Timedelta(days=1)
        A[code] = np.minimum(cov, 1.0)
        C.log(code, f'{(A[code] >= 0.5).mean():.2f} of days with >= 50 % data')
    A.index.name = 'day'
    A.to_csv(f'{C.OUT}/availability_daily.csv')
    n = (A >= 0.5).sum(1)
    print((A >= 0.5).groupby(A.index.year).mean().round(2).to_string())
    print(n.groupby(n.index.year).describe()[['mean', 'min', '50%', 'max']].round(1).to_string())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    ax[0].plot(n.index, n.values, lw=0.5, c='k')
    ax[0].plot(n.rolling(30, center=True).mean(), lw=1.2, c='tab:red', label='30-day mean')
    for v in (10, 12):
        ax[0].axhline(v, ls=':', c='0.5')
    ax[0].set_ylabel('fixed stations with data')
    ax[0].set_ylim(0, 13.5)
    ax[0].legend(fontsize=7)
    ax[1].imshow((A.T.values >= 0.5), aspect='auto', interpolation='nearest', cmap='Greys',
                 extent=[matplotlib.dates.date2num(C.DAYS[0]), matplotlib.dates.date2num(C.DAYS[-1]), len(C.CODES) - 0.5, -0.5])
    ax[1].set_yticks(range(len(C.CODES)))
    ax[1].set_yticklabels(C.CODES, fontsize=7)
    ax[1].xaxis_date()
    ax[0].set_title('Fixed-station availability (vertical channel, >= 50 % of the day; NCEDC availability / PB archive)', fontsize=9)
    fig.savefig(f'{C.FIG}/ferndale_mf_stations_per_day.png', dpi=130, bbox_inches='tight')


if __name__ == '__main__':
    os.makedirs(C.OUT, exist_ok=True)
    {'epochs': epochs, 'avail': avail}[sys.argv[1]]()

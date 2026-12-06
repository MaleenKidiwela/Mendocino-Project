#!/usr/bin/env python3
"""Shared configuration and I/O for the Fortuna 2014 tremor / LFE / VLFE search
(plans/fortuna_tremor_lfe_vlfe_plan.md, review plans/fortuna_tremor_lfe_vlfe_review.md).

Window 2013-09-01 .. 2015-03-01 (exclusive).  Fixed station set (review change 2): stations that run through the whole
window.  Data:
  NC/BK (HH 3-comp, EH Z-only): downloaded from NCEDC per station-day, resampled 100 -> 40 sps (resample_poly 2/5,
      Kaiser anti-alias; passband to ~16 Hz), stored as int32 counts:  BASE/d40/NET.STA/NET.STA.YYYY-MM-DD.mseed
  PB boreholes (EH 3-comp): the on-disk 20-sps archive /data/wsd02/maleen_data/MTJ_20Hz (review: use it).
  Event windows at the native 100 sps (for the frequency index): BASE/evwin/<evid>/NET.STA.mseed (-10 .. +60 s).
  LH (1 sps, response removed) for the VLFE search: /data/wsd02/maleen_data/MTJ_LH/raw via sci_noise_lp.load_station_day.
Raw data never go into the repo; products of the search are in data/sci/fortuna2014_tremor/.
"""
import os
import json

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
BASE = '/data/wsd03/maleen_data/fortuna2014_tremor'
META = f'{BASE}/meta'
D40 = f'{BASE}/d40'
EVW = f'{BASE}/evwin'
FEAT = f'{BASE}/feat'
PB20 = '/data/wsd02/maleen_data/MTJ_20Hz'
OUT = f'{ROOT}/data/sci/fortuna2014_tremor'
FIG = f'{ROOT}/figures'

T0 = pd.Timestamp('2013-09-01')
T1 = pd.Timestamp('2015-03-01')          # exclusive
DAYS = pd.date_range(T0, T1 - pd.Timedelta(days=1), freq='D')
SWARM = (pd.Timestamp('2014-03-02'), pd.Timestamp('2014-07-31'))
M68 = pd.Timestamp('2014-03-10 05:18:13')
M57 = pd.Timestamp('2015-01-28 21:08:54')
# code review fix 6 (2026-12-03): matched-filter detections at the swarm location rise from ~2014-01-27, five weeks before
# the first catalogued swarm event (2014-03-02) -> separate 'preswarm' period (verified by eye, sci_fortuna_tremor_onset.py)
PRESWARM = pd.Timestamp('2014-01-27')
PERIODS = {'before': (T0, PRESWARM), 'preswarm': (PRESWARM, SWARM[0]), 'swarm': SWARM, 'after': (SWARM[1], T1)}


def period_of(t):
    """period label for a datetime-like Series / array (works for any datetime unit)."""
    t = pd.to_datetime(pd.Series(np.asarray(t)))
    return np.select([t < PRESWARM, t < SWARM[0], t < SWARM[1]], ['before', 'preswarm', 'swarm'], 'after')

# fixed station set (review change 2).  kind: 'hh' = 3-comp broadband 100 sps (NCEDC) -> 40 sps;
# 'ez' = Z-only short period 100 sps (NCEDC) -> 40 sps; 'pb' = borehole 3-comp, 20 sps archive
STATIONS = [
    ('NC', 'KMPB', '', 'HH', 'hh'), ('NC', 'KCT', '', 'HH', 'hh'), ('BK', 'JCC', '00', 'HH', 'hh'),
    ('NC', 'KHMB', '', 'HH', 'hh'), ('NC', 'KMR', '', 'HH', 'hh'),
    ('NC', 'KCR', '02', 'EH', 'ez'), ('NC', 'KCO', '', 'EH', 'ez'), ('NC', 'KSM', '02', 'EH', 'ez'),
    ('NC', 'KCS', '', 'EH', 'ez'),
    ('PB', 'B045', '', 'EH', 'pb'), ('PB', 'B046', '', 'EH', 'pb'), ('PB', 'B047', '', 'EH', 'pb'),
    ('PB', 'B049', '', 'EH', 'pb'), ('PB', 'B932', '', 'EH', 'pb'), ('PB', 'B935', '', 'EH', 'pb'),
]
CODES = [f'{n}.{s}' for n, s, *_ in STATIONS]
KIND = {f'{n}.{s}': k for n, s, _, _, k in STATIONS}
FS = {'hh': 40.0, 'ez': 40.0, 'pb': 20.0}


def station_coords():
    """lat, lon, elev (m), depth (m) per NET.STA from the NCEDC channel listing (meta/cha_ncedc.txt)."""
    d = pd.read_csv(f'{META}/cha_ncedc.txt', sep='|')
    d.columns = [c.strip('# ').strip() for c in d.columns]
    d['code'] = d.Network + '.' + d.Station
    g = d.groupby('code').agg(lat=('Latitude', 'first'), lon=('Longitude', 'first'),
                              elev=('Elevation', 'first'), depth=('Depth', 'max'))
    return g.loc[[c for c in CODES if c in g.index]]


# fault frame (exactly as scripts/poster_ferndale_fault_slip.py, via sci_fd_static3d.fault_frame logic, but without
# importing the poster module's plotting dependencies: the frame constants are cached once in meta/fault_frame.json)
def fault_frame():
    fn = f'{META}/fault_frame.json'
    if not os.path.exists(fn):
        import sys
        sys.path.insert(0, f'{ROOT}/scripts')
        src = open(f'{ROOT}/scripts/poster_ferndale_fault_slip.py').read()
        g = {}
        argv = sys.argv
        sys.argv = sys.argv[:1]
        exec(src[:src.index('Ev = pd.read_csv')], g)
        sys.argv = argv
        json.dump({k: np.asarray(g[k]).tolist() for k in ('U', 'V', 'O', 'EPI', 'KX', 'KY', 'AZF')}, open(fn, 'w'))
    F = json.load(open(fn))
    U, V, O, EPI, KX, KY = (np.asarray(F[k]) for k in ('U', 'V', 'O', 'EPI', 'KX', 'KY'))

    def xy(lat, lon):
        e = (np.asarray(lon) - EPI[1]) * KX - O[0]
        n = (np.asarray(lat) - EPI[0]) * KY - O[1]
        return e * U[0] + n * U[1], e * V[0] + n * V[1]

    def ll(x, y):
        e = np.asarray(x) * U[0] + np.asarray(y) * V[0] + O[0]
        n = np.asarray(x) * U[1] + np.asarray(y) * V[1] + O[1]
        return n / KY + EPI[0], e / KX + EPI[1]
    return xy, ll


def near_fault(x, y, z=None, ylim=10.0):
    """'Near the fault' = along-strike x -15..45 km and |y| <= ylim km (and 5-45 km depth if z given)."""
    m = (np.asarray(x) >= -15) & (np.asarray(x) <= 45) & (np.abs(np.asarray(y)) <= ylim)
    if z is not None:
        m &= (np.asarray(z) >= 5) & (np.asarray(z) <= 45)
    return m


def segment(x):
    """Fault segment for reporting (review change 12): offshore x < 10, onshore 15..45, transition 10..15."""
    x = np.asarray(x)
    return np.where(x < 10, 'offshore', np.where(x >= 15, 'onshore', 'transition'))


def d40_path(code, day):
    return f'{D40}/{code}/{code}.{day:%Y-%m-%d}.mseed'


def pb20_path(code, day):
    return f'{PB20}/{code}/{day:%Y}/{code}.{day:%Y}.{day.dayofyear:03d}.mseed'


def load_day(code, day, fs_out=None):
    """-> dict chan -> (x float64 counts, mask bool) on a full-day grid at the stored rate (40 or 20 sps), or None.
    Gaps are zero and masked.  Each trace segment is demeaned (median) before placing, so gaps do not make steps.
    fs_out: optionally downsample 40 -> 20 sps (factor 2, FIR, zero phase) for common-rate processing."""
    from obspy import read, UTCDateTime
    kind = KIND[code]
    fn = pb20_path(code, day) if kind == 'pb' else d40_path(code, day)
    if not os.path.exists(fn):
        return None
    try:
        st = read(fn)
    except Exception:
        return None
    fs = FS[kind]
    n = int(round(86400 * fs))
    u0 = UTCDateTime(day.to_pydatetime())
    out = {}
    for tr in st:
        if abs(tr.stats.sampling_rate - fs) > 1e-3:
            continue
        ch = tr.stats.channel
        if ch not in out:
            out[ch] = (np.zeros(n), np.zeros(n, bool))
        x, m = out[ch]
        k0 = int(round(float(tr.stats.starttime - u0) * fs))
        d = np.asarray(tr.data, float)
        if np.ma.isMaskedArray(tr.data):
            continue
        d = d - np.median(d)
        a, b = max(k0, 0), min(k0 + len(d), n)
        if b <= a:
            continue
        x[a:b] = d[a - k0:b - k0]
        m[a:b] = True
    if fs_out is not None and fs_out < fs:
        from scipy.signal import resample_poly
        q = int(round(fs / fs_out))
        for ch in list(out):
            x, m = out[ch]
            xd = resample_poly(x, 1, q)
            md = m.reshape(-1, q).all(1)
            out[ch] = (xd, md)
    return out


_SENS = {}


def sensitivity(code, chan, day):
    """Overall sensitivity (counts per m/s) of NET.STA..CHAN at noon of day (meta/resp/NET.STA.xml, PB: same)."""
    key = (code, chan, day.strftime('%Y-%m-%d'))
    if key in _SENS:
        return _SENS[key]
    from obspy import read_inventory, UTCDateTime
    inv = _inv(code)
    t = UTCDateTime(day.to_pydatetime()) + 43200
    v = np.nan
    for net in inv:
        for sta in net:
            for ch in sta:
                if ch.code == chan and ch.start_date <= t and (ch.end_date is None or ch.end_date > t):
                    try:
                        v = float(ch.response.instrument_sensitivity.value)
                    except Exception:
                        pass
    _SENS[key] = v
    return v


_INV = {}


def _inv(code):
    if code not in _INV:
        from obspy import read_inventory
        _INV[code] = read_inventory(f'{META}/resp/{code}.xml')
    return _INV[code]


def load_catalog():
    """Local catalogue (ComCat, 150 km of 40.6 N 124.1 W, all M) with fault coordinates."""
    c = pd.read_csv(f'{META}/local_150km_all.csv')
    c['t'] = pd.to_datetime(c.time.str[:23])
    xy, _ = fault_frame()
    c['x'], c['y'] = xy(c.latitude.values, c.longitude.values)
    return c


def log(*a):
    import time
    print(time.strftime('%H:%M:%S'), *a, flush=True)

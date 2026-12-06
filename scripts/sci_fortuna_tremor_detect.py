#!/usr/bin/env python3
"""Fortuna 2014 tremor search, step 3: Krauss-type STA/LTA detection -> multi-station coincidence -> masks ->
classification -> envelope cross-correlation location (plan + review changes 4, 5, 12; user 2026-12-03: Krauss,
Wilcock & Creager detector as the primary method).

KRAUSS ET AL. PARAMETERS (obs_tremor, commit c03c2be, tremor_detection/parallel_stalta_triggering.ipynb and
parallel_classification.ipynb) - kept / changed:
  band 3-10 Hz                         -> CHANGED: 2-8 Hz on every station (PB archive is 20 sps); 3-10 Hz run kept
                                          on the 40-sps NC/BK stations as a cross-check (review change 4)
  |x|, 10-s chunk medians              -> kept
  STA = median of the NEXT 10 s        -> kept (one chunk)
  LTA = median of the PREVIOUS 1000 s  -> kept ('short' run); ADDED a second run with an 8-h LTA ('long', review
                                          change 4) for tremor longer than ~10 min
  trigger on 2 / off 1                 -> kept
  duration >= 30 s                     -> kept (short); >= 300 s for the long-LTA run
  one channel (HHN / EH1)              -> kept per station (N or 1; Z for Z-only stations); CHANGED: a detection needs
                                          triggers on >= NCOIN = 4 of the 15 fixed stations at the same time (+-20 s
                                          for moveout) (review change 4)
  classification: Welch spectral peaks (ship noise) -> kept as a TONAL (cultural) noise flag: 1-Hz-averaged PSD,
                                          3-20 Hz, prominence >= 10 dB (their 'threshold = median*5' is inactive for
                                          negative dB values, so prominence is the working criterion)
                  15-s Gaussian-smoothed squared waveform, peaks with prominence 0.1 (1 peak = T-phase, > 1 = tremor)
                                       -> computed (npk) but NOT used as tremor evidence (review change 5c: a burst of
                                          small earthquakes also gives several peaks); 1 peak + offshore = T-phase class
                  frequency ratio 5-10 / 10-15 Hz > 100 (Welch, 5-s segments, +-30 s padding)
                                       -> computed only on 40-sps stations; threshold RE-CALIBRATED against catalogued
                                          local earthquakes at the same stations (fr_calibration.csv), not 100
  manual validation                    -> record sections of every near-fault candidate (figures in BASE/review/)
  ADDED: masks for catalogued and matched-filter earthquakes (duration 10^((M+0.87)/2) s + 30 s), teleseisms
         (M >= 6.5 global, M >= 5.5 within 1000 km: P - 30 s .. surface waves at 3 km/s + duration + 600 s), 24-h flag
         after the M6.8 and the M5.7, a separate class for the surface-wave windows of M >= 7 teleseisms
         (triggered tremor), an impulsiveness test (peak / median of 1-s RMS), envelope-CC location (Wech & Creager
         2008 style: 1-Hz 2-8 Hz horizontal envelopes, all station pairs, lag at each grid node from the Furlong S
         tables; score = mean pair CC at the predicted lags).
Outputs (data/sci/fortuna2014_tremor/): triggers_{run}.csv (per station), events_{run}.csv (coincidence events with
masks, features, locations, class), fr_calibration.csv.
Usage: python -I scripts/sci_fortuna_tremor_detect.py [--workers 6]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
from sci_fortuna_tremor_features import feat_path  # noqa: E402

NCH = len(C.DAYS) * 8640
NCOIN = 4
DIL = 2                      # chunks (+-20 s) of moveout tolerance
RUNS = {'short': dict(nlta=100, mindur=30.0), 'long': dict(nlta=2880, mindur=300.0)}
LAGMAX = 60
COASTAL = ['NC.KMPB', 'NC.KCT', 'PB.B045', 'NC.KCO', 'PB.B046', 'PB.B932']
LOC_STATIONS = C.CODES


# ------------------------------------------------------------------ feature loading
def load_series(key='medA'):
    """-> array (nsta, NCH) of 10-s chunk medians (NaN where missing)."""
    out = np.full((len(C.CODES), NCH), np.nan, np.float32)
    for i, c in enumerate(C.CODES):
        for k, d in enumerate(C.DAYS):
            f = feat_path(c, d)
            if os.path.exists(f):
                out[i, k * 8640:(k + 1) * 8640] = np.load(f)[key]
    return out


def chunk_time(i):
    return C.T0 + pd.to_timedelta(np.asarray(i) * 10, unit='s')


# ------------------------------------------------------------------ Krauss STA/LTA
def stalta(c, nlta):
    s = pd.Series(c.astype(float))
    lta = s.rolling(nlta, min_periods=max(nlta // 2, 10)).median().shift(1).values
    r = c / lta
    return np.where(np.isfinite(r), r, 0.0)


def trigger_onset(r, on=2.0, off=1.0):
    """obspy.signal.trigger.trigger_onset semantics (on when r > on, off when r < off)."""
    n = len(r)
    up = np.flatnonzero(r > on)
    dn = np.flatnonzero(r < off)
    out = []
    i = 0
    while i < len(up):
        a = up[i]
        j = np.searchsorted(dn, a)
        b = dn[j] if j < len(dn) else n - 1
        out.append((int(a), int(b)))
        i = np.searchsorted(up, b, side='right')
    return out


def station_triggers(series, nlta, mindur):
    rows = []
    for i, c in enumerate(C.CODES):
        r = stalta(series[i], nlta)
        for a, b in trigger_onset(r):
            if (b - a) * 10.0 >= mindur:
                rows.append((c, a, b, float(r[a:b + 1].max())))
    return pd.DataFrame(rows, columns=['code', 'on', 'off', 'peak_ratio'])


def coincidence(trig, series, ncoin=NCOIN, dil=DIL):
    act = np.zeros((len(C.CODES), NCH), bool)
    ci = {c: i for i, c in enumerate(C.CODES)}
    for r in trig.itertuples():
        act[ci[r.code], max(r.on - dil, 0):min(r.off + dil + 1, NCH)] = True
    cnt = act.sum(0)
    on = cnt >= ncoin
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    nop = np.isfinite(series).sum(0)
    ev = []
    for a, b in zip(st, en):
        stas = [C.CODES[k] for k in np.flatnonzero(act[:, a:b].any(1))]
        ev.append(dict(c0=a, c1=b, t0=chunk_time(a), t1=chunk_time(b), dur=(b - a) * 10.0, nsta=int(cnt[a:b].max()),
                       noper=int(np.median(nop[a:b])), stations=' '.join(stas)))
    return pd.DataFrame(ev)


# ------------------------------------------------------------------ masks
def mag_dur(m):
    return 10 ** ((np.asarray(m, float) + 0.87) / 2)


def build_masks(mf=None):
    """-> DataFrame of intervals (s0, s1 in s since T0, kind, mag)."""
    rows = []
    loc = C.load_catalog()
    reg = pd.read_csv(f'{C.META}/regional_300km_m25.csv')
    reg['t'] = pd.to_datetime(reg.time.str[:23])
    cat = pd.concat([loc[['t', 'latitude', 'longitude', 'mag', 'id']], reg[['t', 'latitude', 'longitude', 'mag', 'id']]]).drop_duplicates('id')
    cat = cat[(cat.t > C.T0 - pd.Timedelta(days=1)) & (cat.t < C.T1 + pd.Timedelta(days=1))]
    dist = np.hypot((cat.longitude + 124.1) * 84.4, (cat.latitude - 40.6) * 111.2)
    s0 = (cat.t - C.T0).dt.total_seconds().values
    m = cat.mag.fillna(1.0).values
    rows.append(pd.DataFrame(dict(s0=s0 - 10, s1=s0 + dist / 3.0 + mag_dur(m) + 30, kind='catalog', mag=m)))
    if isinstance(mf, (list, tuple)):
        mf = pd.concat([m for m in mf if m is not None and len(m)], ignore_index=True) if any(m is not None and len(m) for m in mf) else None
    if mf is not None and len(mf):
        s = (pd.to_datetime(mf.time, format='mixed') - C.T0).dt.total_seconds().values
        mm = mf.mag.fillna(2.0).clip(upper=5).values
        rows.append(pd.DataFrame(dict(s0=s - 5, s1=s + mag_dur(mm) + 30, kind='matched_filter', mag=mm)))
    g = pd.read_csv(f'{C.META}/global_m55.csv')
    g['t'] = pd.to_datetime(g.time.str[:23])
    from obspy.geodetics import locations2degrees
    deg = np.array([locations2degrees(40.6, -124.1, a, b) for a, b in zip(g.latitude, g.longitude)])
    sel = (g.mag >= 6.5) | ((g.mag >= 5.5) & (deg * 111.2 <= 1000))
    g = g[sel].copy()
    deg = deg[sel.values]
    from obspy.taup import TauPyModel
    tm = TauPyModel('iasp91')
    tp = []
    for dd, z in zip(deg, g.depth.clip(0, 700)):
        a = tm.get_travel_times(source_depth_in_km=float(z), distance_in_degree=float(dd))
        tp.append(min([x.time for x in a]) if a else dd * 111.2 / 8.0)
    s = (g.t - C.T0).dt.total_seconds().values
    rows.append(pd.DataFrame(dict(s0=s + np.array(tp) - 30, s1=s + deg * 111.2 / 3.0 + mag_dur(g.mag) + 600,
                                  kind='teleseism', mag=g.mag.values)))
    big = g.mag.values >= 7.0
    rows.append(pd.DataFrame(dict(s0=s[big] + deg[big] * 111.2 / 4.5, s1=s[big] + deg[big] * 111.2 / 2.5 + 1800,
                                  kind='teleseism_surface', mag=g.mag.values[big])))
    for tm_, mm in ((C.M68, 6.8), (C.M57, 5.7)):
        s = (tm_ - C.T0).total_seconds()
        rows.append(pd.DataFrame(dict(s0=[s], s1=[s + 86400], kind=['post_mainshock_24h'], mag=[mm])))
    M = pd.concat(rows, ignore_index=True)
    return M[(M.s1 > 0) & (M.s0 < (C.T1 - C.T0).total_seconds())].sort_values('s0').reset_index(drop=True)


def merged(M, kind):
    m = M[M.kind == kind].sort_values('s0')
    out = []
    for a, b in zip(m.s0.values, m.s1.values):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.array(out).reshape(-1, 2)


def cover_frac(ev_s0, ev_s1, M, kind):
    """fraction of each [s0, s1] covered by the union of the mask intervals of this kind."""
    I = merged(M, kind)
    out = np.zeros(len(ev_s0))
    if not len(I):
        return out
    cs = np.r_[0, np.cumsum(I[:, 1] - I[:, 0])]
    for i, (x0, x1) in enumerate(zip(ev_s0, ev_s1)):
        k0 = np.searchsorted(I[:, 1], x0)          # first interval ending after x0
        k1 = np.searchsorted(I[:, 0], x1)          # intervals starting before x1
        if k1 <= k0:
            continue
        tot = cs[k1] - cs[k0]
        tot -= max(0.0, x0 - I[k0, 0])
        tot -= max(0.0, I[k1 - 1, 1] - x1)
        out[i] = tot / max(x1 - x0, 1e-9)
    return out


def masked(ev_s0, ev_s1, M, kind):
    """Event masked if any overlap for events < 10 min, or >= 30 % of its duration covered for longer events."""
    f = cover_frac(ev_s0, ev_s1, M, kind)
    dur = np.asarray(ev_s1) - np.asarray(ev_s0)
    return np.where(dur < 600, f > 0, f >= 0.3)


def overlaps(ev_s0, ev_s1, M, kind):
    m = M[M.kind == kind]
    a, b = m.s0.values, m.s1.values
    order = np.argsort(a)
    a, b = a[order], b[order]
    bmax = np.maximum.accumulate(b) if len(b) else b
    out = np.zeros(len(ev_s0), bool)
    for i, (x0, x1) in enumerate(zip(ev_s0, ev_s1)):
        k = np.searchsorted(a, x1)          # intervals starting before the event end
        if k > 0 and bmax[k - 1] > x0:
            out[i] = True
    return out


# ------------------------------------------------------------------ location grid
_G = {}


def grid():
    if not _G:
        from pyproj import Transformer
        z = np.load(f'{C.BASE}/tt/tables.npz')
        gx, gy, gz = z['gx'], z['gy'], z['gz']
        kz = gz >= 5
        X, Y, Z = np.meshgrid(gx, gy, gz[kz], indexing='ij')
        inv = Transformer.from_crs(str(z['proj']), 'EPSG:4326', always_xy=True)
        lon, lat = inv.transform(X.ravel(), Y.ravel())
        xy, _ = C.fault_frame()
        fx, fy = xy(lat, lon)
        codes = list(z['codes'])
        _G.update(codes=codes, tS=z['tS'][:, :, :, kz].reshape(len(codes), -1), lat=lat, lon=lon, z=Z.ravel(),
                  fx=fx, fy=fy, X=X.ravel(), Y=Y.ravel())
    return _G


_LAGIDX = {}


def lag_index(p, q):
    """integer-second predicted S lag tS_p - tS_q at every grid node, as an index into lags -LAGMAX..LAGMAX."""
    key = (p, q)
    if key not in _LAGIDX:
        G = grid()
        dt = G['tS'][p] - G['tS'][q]
        _LAGIDX[key] = (np.clip(np.round(dt), -LAGMAX, LAGMAX) + LAGMAX).astype(np.int16)
    return _LAGIDX[key]


def locate(env, codes, minsta=5):
    """env: dict code -> 1-Hz envelope array (same window).  -> dict(best node fields, score, nsta, unc_km).
    Score at a node = mean over station pairs of the normalised envelope CC at the predicted S lag (rounded to 1 s)."""
    G = grid()
    use = [c for c in codes if c in env and c in G['codes'] and np.isfinite(env[c]).mean() > 0.9]
    if len(use) < minsta:
        return None
    a = {}
    for c in use:
        x = np.nan_to_num(env[c] - np.nanmean(env[c]))
        n = np.linalg.norm(x)
        if n <= 0:
            return None
        a[c] = x / n
    idx = [G['codes'].index(c) for c in use]
    sc = np.zeros(G['tS'].shape[1])
    npair = 0
    maxcc = []
    n = len(a[use[0]])
    lags = np.arange(-LAGMAX, LAGMAX + 1)
    for p in range(len(use)):
        for q in range(p + 1, len(use)):
            full = np.correlate(a[use[p]], a[use[q]], mode='full')   # full[k]: lag k-(n-1), sum xi[t+lag] xj[t]
            kk = np.clip(lags + n - 1, 0, 2 * n - 2)
            cc = np.where((lags + n - 1 >= 0) & (lags + n - 1 <= 2 * n - 2), full[kk], 0.0)
            sc += cc[lag_index(idx[p], idx[q])]              # i later than j by dt -> xi(t) ~ xj(t - dt)
            npair += 1
            maxcc.append(cc.max())
    sc /= npair
    k = int(np.argmax(sc))
    near = sc >= sc[k] - 0.02
    unc = float(np.max(np.hypot(G['X'][near] - G['X'][k], G['Y'][near] - G['Y'][k])))
    return dict(lat=G['lat'][k], lon=G['lon'][k], depth=G['z'][k], fx=G['fx'][k], fy=G['fy'][k], score=sc[k],
                nloc=len(use), unc_km=unc, mean_maxcc=float(np.mean(maxcc)))


# ------------------------------------------------------------------ per-event features
def window_feats(F, s0, s1, codes):
    """F: dict code -> dict of day-concatenated arrays covering the event (key 'rmsA','envA' at 1 Hz from second 0 of
    F['_t0'], 'psd' at 10 s).  s0, s1: seconds from F['_t0']."""
    out = {}
    imp, npk, lfr, ton, amp, kur = [], [], [], [], [], []
    for c in codes:
        f = F.get(c)
        if f is None:
            continue
        r = f['rmsA'][int(s0):int(s1)]
        if np.isfinite(r).mean() < 0.8 or len(r) < 10:
            continue
        r = r[np.isfinite(r)]
        imp.append(r.max() / np.median(r))
        x = r ** 2
        kur.append(((x - x.mean()) ** 4).mean() / max(x.var() ** 2, 1e-300))
        sm = gaussian_filter1d(x, 1.875, truncate=2.0)
        sm = sm / sm.max()
        npk.append(len(find_peaks(sm, prominence=0.1)[0]))
        amp.append(np.median(r))
        if f.get('psd') is not None:
            b0, b1 = int(max(s0 - 30, 0) // 10), int((s1 + 30) // 10) + 1
            P = f['psd'][b0:b1].astype(float)
            P = P[np.isfinite(P).all(1)]
            if len(P):
                pl = np.log10((10 ** P).mean(0))
                lfr.append(np.median(pl[25:50]) - np.median(pl[50:75]))
                db1 = 10 * np.log10((10 ** pl[:100]).reshape(20, 5).mean(1))[3:]
                ton.append(len(find_peaks(db1, prominence=10)[0]) > 0)
    out['nfeat'] = len(imp)
    out['imp'] = float(np.median(imp)) if imp else np.nan
    out['kurt'] = float(np.median(kur)) if kur else np.nan
    out['npk'] = float(np.median(npk)) if npk else np.nan
    out['log10_fr'] = float(np.median(lfr)) if lfr else np.nan
    out['n_fr'] = len(lfr)
    out['tonal_frac'] = float(np.mean(ton)) if ton else np.nan
    out['amp_med'] = float(np.median(amp)) if amp else np.nan
    return out


def load_feats(days, codes):
    F = {}
    for c in codes:
        parts = {'rmsA': [], 'envA': [], 'psd': []}
        okd = True
        haspsd = C.FS[C.KIND[c]] >= 40
        for d in days:
            f = feat_path(c, d)
            if os.path.exists(f):
                z = np.load(f)
                parts['rmsA'].append(z['rmsA'])
                parts['envA'].append(z['envA'])
                if haspsd:
                    parts['psd'].append(z['psd'])
            else:
                parts['rmsA'].append(np.full(86400, np.nan, np.float32))
                parts['envA'].append(np.full(86400, np.nan, np.float32))
                if haspsd:
                    parts['psd'].append(np.full((8640, 101), np.nan, np.float16))
        F[c] = dict(rmsA=np.concatenate(parts['rmsA']), envA=np.concatenate(parts['envA']),
                    psd=np.concatenate(parts['psd']) if haspsd else None)
    return F


def locwin_check(F, s0, s1):
    """Location-window rule (summary 'loc_by_outside_signal'): the locator uses >= 300 s centred on the event; returns
    (offset s of the network-median normalised envelope peak from the event window [s0-15, s1+15] (0 = inside),
    inside/whole peak ratio).  F: dict code -> {'envA': 1-Hz array}, s0/s1 in seconds of that array."""
    mid = 0.5 * (s0 + s1)
    half = min(max(150.0, 0.5 * (s1 - s0) + 30), 900.0)
    a, b = int(mid - half), int(mid + half)
    env = []
    for c in C.CODES:
        if c not in F:
            continue
        e = F[c]['envA'][max(a, 0):b]
        if len(e) == b - max(a, 0) and np.isfinite(e).mean() > 0.9:
            med = np.nanmedian(e)
            env.append(e / med if med > 0 else e)
    if len(env) < 5:
        return np.nan, np.nan
    a = max(a, 0)
    st = np.nanmedian(np.array(env), 0)
    k = int(np.nanargmax(st))
    tk = a + k
    off = 0.0 if s0 - 15 <= tk <= s1 + 15 else float(min(abs(tk - s0), abs(tk - s1)))
    i0, i1 = int(max(s0 - 15 - a, 0)), int(min(s1 + 15 - a, len(st)))
    inside = np.nanmax(st[i0:i1]) if i1 > i0 else np.nan
    return off, float(inside / np.nanmax(st))


_SITE = {}


def a0_estimate(F, s0, s1, codes, L):
    """Source strength A0 (m/s RMS at 20 km, as the injections) from the median 1-s RMS at the triggered stations,
    corrected for distance (1/r and Q 200 at 5 Hz, v 3.5 km/s) and the swarm station terms (calib_station_terms.csv)."""
    if not _SITE:
        fn = f'{C.OUT}/calib_station_terms.csv'
        _SITE.update(pd.read_csv(fn, index_col=0).iloc[:, 0].to_dict() if os.path.exists(fn) else {'none': 0.0})
    st = C.station_coords()
    v = []
    for c in codes:
        f = F.get(c)
        if f is None or c not in st.index:
            continue
        a = np.nanmedian(f['rmsA'][int(s0):int(s1)])
        h = np.hypot((L['lon'] - st.loc[c].lon) * 111.195 * np.cos(np.radians(40.5)), (L['lat'] - st.loc[c].lat) * 111.195)
        r = np.hypot(h, L['depth'])
        v.append(a * (r / 20.0) * np.exp(np.pi * 5.0 * (r - 20.0) / (200.0 * 3.5)) / 10 ** _SITE.get(c, 0.0))
    return float(np.nanmedian(v)) if v else np.nan


def event_job(g):
    """g: events of one day (DataFrame).  -> list of dicts with features + location."""
    day = g.t0.iloc[0].floor('D')
    days = [day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)]
    F = load_feats(days, C.CODES)
    out = []
    for r in g.itertuples():
        s0 = (r.t0 - days[0]).total_seconds()
        s1 = (r.t1 - days[0]).total_seconds()
        o = dict(eid=r.eid)
        o.update(window_feats(F, s0, s1, r.stations.split()))
        # location window: >= 300 s centred on the event, <= 1800 s
        mid = 0.5 * (s0 + s1)
        half = min(max(150.0, 0.5 * (s1 - s0) + 30), 900.0)
        a, b = int(mid - half), int(mid + half)
        env = {c: F[c]['envA'][a:b] for c in C.CODES}
        L = locate(env, C.CODES)
        if L:
            o.update(L)
            o['A0_est'] = a0_estimate(F, s0, s1, r.stations.split(), L)
        out.append(o)
    return out


def fr_calibration(workers):
    """Frequency ratio (Krauss 5-10/10-15 Hz) of catalogued local earthquakes at the 40-sps stations:
    M >= 1.5 within 60 km, window origin .. +40 s, no other catalogued event within 2 min."""
    cat = C.load_catalog()
    cat = cat[(cat.t >= C.T0) & (cat.t < C.T1) & (cat.mag >= 1.5)]
    d = np.hypot((cat.longitude + 124.1) * 84.4, (cat.latitude - 40.6) * 111.2)
    cat = cat[d < 60].sort_values('t')
    gap = cat.t.diff().dt.total_seconds().fillna(1e9).values
    gap2 = np.r_[gap[1:], 1e9]
    cat = cat[(gap > 120) & (gap2 > 120)]
    rows = []
    codes = [c for c in C.CODES if C.FS[C.KIND[c]] >= 40]
    for day, g in cat.groupby(cat.t.dt.floor('D')):
        F = load_feats([day], codes)
        for r in g.itertuples():
            s0 = (r.t - day).total_seconds()
            if s0 + 60 > 86400:
                continue
            for c in codes:
                P = F[c]['psd'][int(s0 // 10):int(s0 // 10) + 4].astype(float)
                if not np.isfinite(P).all():
                    continue
                pl = np.log10((10 ** P).mean(0))
                rows.append(dict(id=r.id, t=r.t, mag=r.mag, x=r.x, y=r.y, depth=r.depth, code=c,
                                 log10_fr=np.median(pl[25:50]) - np.median(pl[50:75])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--wc-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(C.OUT, exist_ok=True)
    W = run_wc(a.workers)
    C.log('envelope-CC windows', len(W), 'located', int(W.score.notna().sum()) if 'score' in W else 0)
    if a.wc_only:
        return
    medA = load_series('medA')
    medK = load_series('medK')
    C.log('series loaded; coverage per station', dict(zip(C.CODES, np.isfinite(medA).mean(1).round(3))))
    mffn = f'{C.OUT}/mf_swarm_detections.csv'
    mf = pd.read_csv(mffn) if os.path.exists(mffn) and os.path.getsize(mffn) > 1 else None
    M = build_masks(mf)
    M.to_csv(f'{C.OUT}/masks.csv', index=False)
    C.log('masks', M.kind.value_counts().to_dict())
    frc = fr_calibration(a.workers)
    frc.to_csv(f'{C.OUT}/fr_calibration.csv', index=False)
    C.log('FR calibration rows', len(frc), 'median log10 FR of local earthquakes per station',
          frc.groupby('code').log10_fr.median().round(2).to_dict() if len(frc) else {})
    allev = []
    for run, par in RUNS.items():
        for band, ser in (('A', medA), ('K', medK)):
            if band == 'K' and run == 'long':
                continue
            tr = station_triggers(ser, par['nlta'], par['mindur'])
            tr['t_on'] = chunk_time(tr.on)
            tr.to_csv(f'{C.OUT}/triggers_{run}_{band}.csv.gz', index=False)
            ncoin = NCOIN if band == 'A' else 3        # 3-10 Hz run: only 9 stations have it
            ev = coincidence(tr, ser, ncoin)
            ev['run'] = run
            ev['band'] = band
            C.log(run, band, 'station triggers', len(tr), 'coincidence events', len(ev))
            allev.append(ev)
    E = pd.concat(allev, ignore_index=True)
    E['eid'] = np.arange(len(E))
    s0 = (E.t0 - C.T0).dt.total_seconds().values
    s1 = (E.t1 - C.T0).dt.total_seconds().values
    for k in ('catalog', 'matched_filter', 'teleseism', 'teleseism_surface', 'post_mainshock_24h'):
        E[f'mask_{k}'] = masked(s0, s1, M, k)
        E[f'cover_{k}'] = cover_frac(s0, s1, M, k)
    groups = [g for _, g in E.groupby(E.t0.dt.floor('D'))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [o for r in ex.map(event_job, groups) for o in r]
    E = E.merge(pd.DataFrame(res), on='eid', how='left')
    E.to_csv(f'{C.OUT}/events_raw.csv.gz', index=False)
    C.log('events', len(E))



# ------------------------------------------------------------------ continuous envelope-CC scan (comparison method)
WC_WIN, WC_STEP, WC_PRE = 300, 150, 0.5


def wc_day(envs, minsta=8):
    """Wech & Creager / Krauss envelope_cc style scan of one day: 300-s windows, 50 % overlap, all station pairs of
    1-Hz 2-8 Hz envelopes.  Pre-screen: mean over pairs of the max |lag| <= LAGMAX CC >= WC_PRE; those windows are
    located (grid score = mean pair CC at the predicted S lags).  envs: dict code -> (86400,) array.
    -> DataFrame (k0 s, mean_maxcc, nsta, [location fields])."""
    import scipy.fft as sf
    rows = []
    codes = [c for c in C.CODES if c in envs]
    for k0 in range(0, 86400 - WC_WIN + 1, WC_STEP):
        seg = {c: envs[c][k0:k0 + WC_WIN] for c in codes}
        use = [c for c in codes if np.isfinite(seg[c]).all()]
        if len(use) < minsta:
            continue
        X = np.array([seg[c] - seg[c].mean() for c in use])
        nrm = np.linalg.norm(X, axis=1)
        if (nrm <= 0).any():
            continue
        X = X / nrm[:, None]
        F = sf.rfft(X, 2 * WC_WIN, axis=1)
        i, j = np.triu_indices(len(use), 1)
        cc = sf.irfft(F[i] * np.conj(F[j]), 2 * WC_WIN, axis=1)
        cc = np.concatenate([cc[:, -LAGMAX:], cc[:, :LAGMAX + 1]], axis=1)
        mm = float(cc.max(1).mean())
        row = dict(k0=k0, mean_maxcc=mm, nsta=len(use))
        if mm >= WC_PRE:
            L = locate({c: seg[c] for c in use}, use, minsta=minsta)
            if L:
                row.update(L)
        rows.append(row)
    return pd.DataFrame(rows)


def wc_job(day):
    fn = f'{C.BASE}/wc/{day:%Y-%m-%d}.csv'
    if os.path.exists(fn):
        return pd.read_csv(fn)
    F = load_feats([day], C.CODES)
    df = wc_day({c: F[c]['envA'] for c in C.CODES})
    df['day'] = day
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    df.to_csv(fn, index=False)
    return df


def run_wc(workers):
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(wc_job, list(C.DAYS)))
    W = pd.concat([r for r in res if len(r)], ignore_index=True)
    W['t0'] = pd.to_datetime(W.day) + pd.to_timedelta(W.k0, unit='s')
    W.to_csv(f'{C.OUT}/wc_windows.csv.gz', index=False)
    return W


if __name__ == '__main__':
    main()

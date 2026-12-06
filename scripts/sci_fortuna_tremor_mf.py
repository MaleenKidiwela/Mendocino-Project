#!/usr/bin/env python3
"""Fortuna 2014 tremor search: matched-filter scans (review change 5a: swarm/aftershock templates run BEFORE the tremor
search and masked; plan step 2b: LFE templates with the same code).

Data: the fixed stations nearest the fault (MF_STATIONS), all components, common 20 sps (40-sps NC/BK data
downsampled x2 with a zero-phase FIR; PB archive as is), 2-8 Hz 4-pole zero-phase Butterworth, gaps zero and masked.
Template per channel: 10 s from P - 1 s (predicted P time of the catalogue hypocentre from the Furlong 3-D tables of
sci_fortuna_tremor_tt.py; contains S for every station used, S-P <= 6 s), cut from the continuous data of the
template's day.  Channel kept if RMS(window) / RMS(20 s before P - 1 s) >= 3; template kept with >= 6 channels.
Scan: normalised CC per channel (overlap-save FFT, data FFT reused by every template), shifted to origin time,
mean over valid channels; detection = mean CC > K x MAD of that day's mean-CC trace (K = 9) with >= 6 channels,
peaks >= 4 s apart; across templates the best within +-3 s is kept.  Relative magnitude
M = M_template + median over channels of log10(rms_data / rms_template) at the detection lag.
Template sets:
  swarm: ComCat events in the fault box (x -15..45 km, |y| <= 10 km, 5-40 km depth) in the window, M >= 1.5, spatially distinct (see template_events)
         (M >= 1.5); + the 8 largest M6.8 aftershocks (2014-03-10..13, within 40 km of the M6.8) and the 5 largest
         2015 M5.7 aftershocks (2015-01-28..31, within 30 km).
  lfe:   events listed in data/sci/fortuna2014_tremor/lfe_templates.csv (from sci_fortuna_tremor_lfe.py), if any.
Output: data/sci/fortuna2014_tremor/mf_{set}_templates.csv, mf_{set}_detections.csv (+ per-day files in BASE/mf_{set}).
Usage: python -I scripts/sci_fortuna_tremor_mf.py --set swarm [--workers 6] [--days N]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

SR = 20.0
NDAY = int(86400 * SR)
MF_STATIONS = ['PB.B045', 'NC.KMPB', 'NC.KCT', 'BK.JCC', 'NC.KCR', 'PB.B046', 'PB.B932', 'PB.B047', 'NC.KCO',
               'NC.KHMB', 'PB.B935']
PRE, WIN = 1.0, 10.0
NT = int(WIN * SR)
K = 9.0
L = 8192
STEP = L - NT + 1
_TT = {}


def tt_interp():
    if not _TT:
        from scipy.interpolate import RegularGridInterpolator
        from pyproj import Transformer
        z = np.load(f'{C.BASE}/tt/tables.npz')
        _TT['codes'] = list(z['codes'])
        _TT['P'] = {c: RegularGridInterpolator((z['gx'], z['gy'], z['gz']), z['tP'][i], bounds_error=False, fill_value=None)
                    for i, c in enumerate(_TT['codes'])}
        _TT['S'] = {c: RegularGridInterpolator((z['gx'], z['gy'], z['gz']), z['tS'][i], bounds_error=False, fill_value=None)
                    for i, c in enumerate(_TT['codes'])}
        _TT['tr'] = Transformer.from_crs('EPSG:4326', str(z['proj']), always_xy=True)
    return _TT


def travel(lat, lon, dep, code, ph='P'):
    T = tt_interp()
    x, y = T['tr'].transform(lon, lat)
    return float(T[ph][code]([[x, y, min(max(dep, 0.0), 45.0)]])[0])


def load20(code, day):
    """-> dict chan -> (filtered x, ok) at 20 sps, or {}."""
    d = C.load_day(code, day, fs_out=20.0 if C.FS[C.KIND[code]] > 20 else None)
    if d is None:
        return {}
    sos = butter(4, [2.0, 8.0], btype='band', fs=SR, output='sos')
    out = {}
    for ch, (x, ok) in d.items():
        if len(x) != NDAY or ok.mean() < 0.5:
            continue
        y = sosfiltfilt(sos, x)
        bad = ~ok
        if bad.any():
            c = np.convolve(bad.astype(np.int8), np.ones(81, np.int8), mode='same') > 0
            y[c] = 0.0
            ok = ~c
        out[f'{code}.{ch}'] = (y, ok)
    return out


def load_net(day, stations=MF_STATIONS):
    out = {}
    for c in stations:
        out.update(load20(c, day))
    return out


def template_events(kind):
    cat = C.load_catalog()
    cat = cat[(cat.t >= C.T0) & (cat.t < C.T1)]
    if kind == 'swarm':
        box = cat[C.near_fault(cat.x, cat.y, cat.depth) & (cat.mag >= 1.5)].copy()
        # spatially distinct templates (co-located swarm events give near-identical templates): the largest event
        # per 5 km (x) x 5 km (depth) x 10 km (y) cell, plus the next largest of the busiest cells, 50 in total
        box['cell'] = (box.x // 5).astype(int).astype(str) + '_' + (box.depth // 5).astype(int).astype(str) + '_' + (box.y // 10).astype(int).astype(str)
        box = box.sort_values('mag', ascending=False)
        box['rank'] = box.groupby('cell').cumcount()
        box = box.sort_values(['rank', 'mag'], ascending=[True, False]).head(50)
        d68 = np.hypot((cat.longitude + 125.134) * 84.4, (cat.latitude - 40.829) * 111.2)
        a68 = cat[(cat.t > C.M68 + pd.Timedelta(minutes=2)) & (cat.t < C.M68 + pd.Timedelta(days=3)) & (d68 < 40)].nlargest(8, 'mag')
        m57 = cat[(cat.t > C.M57 - pd.Timedelta(minutes=1)) & (cat.t < C.M57 + pd.Timedelta(seconds=30))].nlargest(1, 'mag')
        if len(m57):
            r = m57.iloc[0]
            d57 = np.hypot((cat.longitude - r.longitude) * 84.4, (cat.latitude - r.latitude) * 111.2)
            a57 = cat[(cat.t > C.M57 + pd.Timedelta(minutes=2)) & (cat.t < C.M57 + pd.Timedelta(days=3)) & (d57 < 30)].nlargest(5, 'mag')
        else:
            a57 = cat.iloc[:0]
        ev = pd.concat([box.assign(group='fault_box'), a68.assign(group='M6.8_aftershock'), a57.assign(group='M5.7_aftershock')])
    else:
        fn = f'{C.OUT}/lfe_templates.csv'
        if not os.path.exists(fn):
            return cat.iloc[:0]
        ids = pd.read_csv(fn).id
        ev = cat[cat.id.isin(ids)].assign(group='low_FI')
    return ev.drop_duplicates('id').sort_values('t')


def build_templates(ev, workers=6):
    """Cut templates from the continuous data.  -> list of dict(id, mag, chans {cid: (tpl unit-norm, w0 s, rms)})."""
    groups = [g for _, g in ev.groupby(ev.t.dt.floor('D'))]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_build_day, groups))
    return sorted([t for r in res for t in r], key=lambda T: T['t'])


def _build_day(g):
    out = []
    day = g.t.iloc[0].floor('D')
    if True:
        net = load_net(day)
        for _, r in g.iterrows():
            t_or = (r.t - day).total_seconds()
            ch = {}
            for cid, (x, ok) in net.items():
                code = '.'.join(cid.split('.')[:2])
                tp = travel(r.latitude, r.longitude, r.depth, code, 'P')
                w0 = tp - PRE
                i0 = int(round((t_or + w0) * SR))
                if i0 - int(20 * SR) < 0 or i0 + NT > NDAY or not ok[i0 - int(20 * SR):i0 + NT].all():
                    continue
                w = x[i0:i0 + NT]
                nz = x[i0 - int(20 * SR):i0]
                rms, rn = np.sqrt((w ** 2).mean()), np.sqrt((nz ** 2).mean())
                if rn <= 0 or rms / rn < 3:
                    continue
                tpl = w - w.mean()
                tpl = tpl / np.linalg.norm(tpl)
                ch[cid] = (tpl, w0, rms)
            if len(ch) >= 6:
                out.append(dict(id=r.id, t=r.t, mag=r.mag, lat=r.latitude, lon=r.longitude, dep=r.depth,
                                x=r.x, y=r.y, group=r.group, chans=ch))
    return out


def block_fft(x):
    import scipy.fft as sf
    n = len(x)
    nb = int(np.ceil((n - NT + 1) / STEP))
    pad = np.zeros(nb * STEP + NT - 1 + (L - STEP - NT + 1), np.float32)
    pad[:n] = x
    idx = np.arange(nb)[:, None] * STEP + np.arange(L)[None, :]
    return sf.rfft(pad[idx], axis=1), nb


def corr(Xf, nb, tpl, n):
    """valid correlation num[k] = sum_j x[k+j] tpl[j], k = 0..n-NT (float32 FFTs, overlap-save)."""
    import scipy.fft as sf
    tf = sf.rfft(tpl[::-1].astype(np.float32), L)
    y = sf.irfft(Xf * tf[None, :], L, axis=1)[:, NT - 1:NT - 1 + STEP]
    return y.ravel()[:n - NT + 1].astype(np.float64)


def dedupe(df, win):
    """Best (highest ratio) row per +-win s, kept BY ROW (code review fix 1: the earlier time.isin(keep) kept every
    template row that shared a kept time)."""
    if not len(df):
        return df
    df = df.sort_values('ratio', ascending=False)
    keep_idx, keep_t = [], []
    for i, t in zip(df.index, df.time):
        if all(abs((t - k).total_seconds()) > win for k in keep_t):
            keep_idx.append(i)
            keep_t.append(t)
    return df.loc[keep_idx].sort_values('time')


def scan_day(args):
    day, tpls, outdir = args
    fn = f'{outdir}/{day:%Y-%m-%d}.csv'
    if os.path.exists(fn):
        return pd.read_csv(fn) if os.path.getsize(fn) > 1 else pd.DataFrame()
    net = load_net(day)
    rows = []
    pre = {}
    for cid, (x, ok) in net.items():
        Xf, nb = block_fft(x)
        cs = np.cumsum(np.r_[0.0, x])
        cs2 = np.cumsum(np.r_[0.0, x * x])
        s1 = cs[NT:] - cs[:-NT]
        var = (cs2[NT:] - cs2[:-NT]) - s1 * s1 / NT
        cb = np.cumsum(np.r_[0, (~ok).astype(np.int32)])
        okw = (cb[NT:] - cb[:-NT]) == 0
        good = okw & (var > 1e-6 * np.median(var[okw])) if okw.any() else okw
        pre[cid] = (Xf, nb, np.sqrt(np.maximum(var, 1e-30)), good)
    for T in tpls:
        ccsum = np.zeros(NDAY)
        nch = np.zeros(NDAY)
        used = [c for c in T['chans'] if c in pre]
        if len(used) < 6:
            continue
        sh = {}
        for cid in used:
            tpl, w0, rms = T['chans'][cid]
            Xf, nb, sd, good = pre[cid]
            cc = corr(Xf, nb, tpl, NDAY) / sd
            cc = np.where(good, np.clip(cc, -1, 1), 0.0)
            s = int(round(w0 * SR))
            # cc index j (window start) -> origin-time index j - s
            j0 = max(s, 0)
            j1 = min(len(cc), NDAY + s)
            ccsum[j0 - s:j1 - s] += cc[j0:j1]
            nch[j0 - s:j1 - s] += good[j0:j1]
            sh[cid] = s
        mean = np.where(nch >= 6, ccsum / np.maximum(nch, 1), 0.0)
        v = mean[nch >= 6]
        if len(v) < 1000:
            continue
        mad = np.median(np.abs(v - np.median(v)))
        pk, _ = find_peaks(mean, height=K * mad, distance=int(4 * SR))
        for p in pk:
            lr = []
            for cid in used:
                q = p + sh[cid]
                if 0 <= q < NDAY - NT and pre[cid][3][q]:
                    lr.append(np.log10(pre[cid][2][q] / np.sqrt(NT) / T['chans'][cid][2]))
            rows.append(dict(time=day + pd.Timedelta(seconds=p / SR), template=T['id'], tgroup=T['group'],
                             meancc=mean[p], thr=K * mad, ratio=mean[p] / (K * mad), nchan=int(nch[p]),
                             mag=T['mag'] + (np.median(lr) if lr else np.nan)))
    df = pd.DataFrame(rows)
    if len(df):
        df = dedupe(df, 3.0)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(fn, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='swarm', choices=['swarm', 'lfe'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--days', default='')
    a = ap.parse_args()
    import pickle      # our own cache file (written below by this script), not external data
    pk = f'{C.BASE}/mf_{a.set}_templates.pkl'
    if os.path.exists(pk):
        tpls = pickle.load(open(pk, 'rb'))
    else:
        ev = template_events(a.set)
        C.log(f'{len(ev)} template events')
        tpls = build_templates(ev, a.workers)
        pickle.dump(tpls, open(pk, 'wb'))
    C.log(f'{len(tpls)} templates kept')
    pd.DataFrame([{k: v for k, v in T.items() if k != 'chans'} | {'nchan': len(T['chans'])} for T in tpls]).to_csv(
        f'{C.OUT}/mf_{a.set}_templates.csv', index=False)
    if not tpls:
        return
    days = C.DAYS if not a.days else pd.to_datetime(a.days.split(','))
    outdir = f'{C.BASE}/mf_{a.set}'
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, df in enumerate(ex.map(scan_day, [(d, tpls, outdir) for d in days])):
            res.append(df)
            if i % 20 == 0:
                C.log(i, len(df))
    D = pd.concat([r for r in res if len(r)], ignore_index=True) if any(len(r) for r in res) else pd.DataFrame()
    D.to_csv(f'{C.OUT}/mf_{a.set}_detections.csv', index=False)
    C.log('detections', len(D))


if __name__ == '__main__':
    main()

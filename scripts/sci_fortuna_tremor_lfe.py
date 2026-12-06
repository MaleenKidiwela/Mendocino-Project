#!/usr/bin/env python3
"""Fortuna 2014 search, LFE part (plan step 2, review change 9): frequency index (FI) of catalogued events.

Data: native 100-sps event windows (-10 .. +60 s) of the NC/BK stations (BASE/evwin, cut by the downloader),
counts / overall sensitivity.  Per event x station x component: window [P - 0.5 s, S + 6 s] (Furlong 3-D times of
the catalogue hypocentre), noise [P - 9.5, P - 0.5 s].  Amplitude spectra (Hann-tapered, 0.1-Hz smoothing);
FI = log10( mean |A| 10-20 Hz / mean |A| 1-3 Hz )  (Buurman & West 2010), mean of components; kept where the signal /
noise spectral ratio is >= 3 in both bands.
Residual FI (review change 9): FI = c + a M + b log10(r) + s_sta (least squares, events within 100 km, M >= 1) ->
residual per event x station; event FI_res = median over >= 3 stations.  Low-FI event = FI_res <= -0.5 and residual
<= -0.3 at >= 3 stations (LFEs are typically ~0.5-1 log units lower than earthquakes of the same size;
the threshold is fixed here, before looking at the data).  If none: 'none' is reported and the LFE matched filter uses
tremor-derived templates only (review: do not lower the bar).
Output: data/sci/fortuna2014_tremor/fi_station.csv, fi_events.csv, lfe_templates.csv (low-FI events, may be empty).
Usage: python -I scripts/sci_fortuna_tremor_lfe.py [--workers 6]
       python -I scripts/sci_fortuna_tremor_lfe.py --mf-post   (after sci_fortuna_tremor_mf.py --set lfe: compare with the swarm scan)
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
from sci_fortuna_tremor_mf import travel  # noqa: E402
from sci_fortuna_tremor_calib import hypo_dist  # noqa: E402


def spec(x, fs):
    x = x - x.mean()
    w = np.hanning(len(x))
    A = np.abs(np.fft.rfft(x * w)) / fs
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return f, A


def ev_job(r):
    from obspy import read, UTCDateTime
    r = r.copy()
    r['id'] = r['id']
    rows = []
    d = f'{C.EVW}/{r.id}'
    t_or = UTCDateTime(r.t.to_pydatetime())
    for fn in glob.glob(f'{d}/*.mseed'):
        code = os.path.basename(fn)[:-6]
        if code not in C.CODES:
            continue
        try:
            st = read(fn)
            st.merge(method=1, fill_value=None)
        except Exception:
            continue
        tp = travel(r.latitude, r.longitude, r.depth, code, 'P')
        ts = travel(r.latitude, r.longitude, r.depth, code, 'S')
        fis, snr_ok, uls = [], [], []
        for tr in st:
            if np.ma.isMaskedArray(tr.data) or tr.stats.sampling_rate < 99:
                continue
            s = C.sensitivity(code, tr.stats.channel, r.t.floor('D'))
            fs = tr.stats.sampling_rate
            x = tr.data.astype(float) / s
            i0 = int(round((t_or + tp - 0.5 - tr.stats.starttime) * fs))
            i1 = int(round((t_or + ts + 6 - tr.stats.starttime) * fs))
            n0 = int(round((t_or + tp - 9.5 - tr.stats.starttime) * fs))
            if n0 < 0 or i1 > len(x):
                continue
            sig, noi = x[i0:i1], x[n0:n0 + (i1 - i0)] if (n0 + (i1 - i0)) <= i0 else x[n0:i0]
            f, A = spec(sig, fs)
            fN, AN = spec(noi, fs)
            AN = np.interp(f, fN, AN) * np.sqrt(len(sig) / max(len(noi), 1))
            hi, lo = (f >= 10) & (f <= 20), (f >= 1) & (f <= 3)
            snr_hi, snr_lo = A[hi].mean() / AN[hi].mean(), A[lo].mean() / AN[lo].mean()
            if snr_hi >= 3 and snr_lo >= 3:
                fis.append(np.log10(A[hi].mean() / A[lo].mean()))
            elif snr_lo >= 3:
                # code review fix 9: 1-3 Hz signal but no 10-20 Hz signal = what an LFE looks like -> upper limit
                uls.append(np.log10(3 * AN[hi].mean() / A[lo].mean()))
        if fis:
            rows.append(dict(id=r.id, t=r.t, mag=r.mag, lat=r.latitude, lon=r.longitude, depth=r.depth, x=r.x, y=r.y,
                             code=code, FI=float(np.mean(fis)), ncomp=len(fis), censored=False,
                             r=hypo_dist(r.latitude, r.longitude, r.depth, code)))
        elif uls:
            rows.append(dict(id=r.id, t=r.t, mag=r.mag, lat=r.latitude, lon=r.longitude, depth=r.depth, x=r.x, y=r.y,
                             code=code, FI=float(np.min(uls)), ncomp=len(uls), censored=True,
                             r=hypo_dist(r.latitude, r.longitude, r.depth, code)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    cat = C.load_catalog()
    cat = cat[(cat.t >= C.T0) & (cat.t < C.T1) & cat.id.isin(os.listdir(C.EVW)) & (cat.mag >= 1.0)]
    C.log(len(cat), 'events with windows')
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [x for r in ex.map(ev_job, [r for _, r in cat.iterrows()], chunksize=8) for x in r]
    S = pd.DataFrame(rows)
    codes = sorted(S.code.unique())
    X = np.c_[np.ones(len(S)), S.mag, np.log10(S.r), (S.code.to_numpy(dtype=str)[:, None] == np.array(codes[1:])[None, :]).astype(float)]
    U = ~S.censored.values
    beta, *_ = np.linalg.lstsq(X[U], S.FI.values[U], rcond=None)          # fit on measured traces only
    S['FI_res'] = S.FI - X @ beta                                           # for censored rows: an UPPER LIMIT
    C.log('FI model: c %.2f, a(M) %.3f, b(log r) %.3f' % tuple(beta[:3]), 'rms res %.3f' % S.FI_res[U].std(),
          f'censored traces {int((~U).sum())} of {len(S)}')
    S.to_csv(f'{C.OUT}/fi_station.csv', index=False)
    Sm = S[~S.censored]
    E = Sm.groupby('id').agg(t=('t', 'first'), mag=('mag', 'first'), lat=('lat', 'first'), lon=('lon', 'first'),
                             depth=('depth', 'first'), x=('x', 'first'), y=('y', 'first'), nsta=('code', 'size'),
                             FI=('FI', 'median'), FI_res=('FI_res', 'median'),
                             n_low=('FI_res', lambda v: int((v <= -0.3).sum()))).reset_index()
    # censored view: per station the measured residual or the upper limit; the median of these is an upper limit of the
    # event median whenever >= half of its stations are censored
    Sa = S.groupby('id').agg(t=('t', 'first'), mag=('mag', 'first'), lat=('lat', 'first'), lon=('lon', 'first'),
                             depth=('depth', 'first'), x=('x', 'first'), y=('y', 'first'), nsta_all=('code', 'size'),
                             n_cens=('censored', 'sum'), FI_res_or_ul=('FI_res', 'median'),
                             n_low_or_ul=('FI_res', lambda v: int((v <= -0.3).sum()))).reset_index()
    E = Sa.merge(E[['id', 'nsta', 'FI', 'FI_res', 'n_low']], on='id', how='left')
    E['nsta'] = E.nsta.fillna(0).astype(int)
    E['near_fault'] = C.near_fault(E.x, E.y, E.depth)
    E['low_FI'] = (E.nsta >= 3) & (E.FI_res <= -0.5) & (E.n_low >= 3)
    E['possible_low_FI_censored'] = (E.nsta_all >= 3) & (E.n_cens >= 1) & (E.FI_res_or_ul <= -0.5) & (E.n_low_or_ul >= 3) & ~E.low_FI
    E.to_csv(f'{C.OUT}/fi_events.csv', index=False)
    L = E[E.low_FI]
    L.to_csv(f'{C.OUT}/lfe_templates.csv', index=False)
    E[E.possible_low_FI_censored].to_csv(f'{C.OUT}/fi_possible_low_censored.csv', index=False)
    C.log(f'censored-only possible low-FI events: {int(E.possible_low_FI_censored.sum())} '
          f'(near fault {int((E.possible_low_FI_censored & E.near_fault).sum())})')
    q = E[E.nsta >= 3]
    C.log(f'events with FI at >= 3 stations: {len(q)} (near fault {q.near_fault.sum()}); FI_res percentiles 1/5/50: '
          f'{np.percentile(q.FI_res, [1, 5, 50]).round(2)}; low-FI events: {len(L)} (near fault {L.near_fault.sum()})')


if __name__ == '__main__' and '--mf-post' not in sys.argv:
    main()


def mf_post():
    """LFE matched filter (sci_fortuna_tremor_mf.py --set lfe, low-FI templates) compared with the swarm/aftershock
    template scan: detections with no swarm-template detection within +-3 s are 'LFE-template only'.  Counts per
    period and per template group (near-fault low-FI = the Fortuna swarm events; offshore low-FI)."""
    import glob
    fs = sorted(glob.glob(f'{C.BASE}/mf_lfe/*.csv'))
    L = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 1], ignore_index=True)
    L['time'] = pd.to_datetime(L.time, format='mixed')
    S = pd.read_csv(f'{C.OUT}/mf_swarm_detections.csv')
    S['time'] = pd.to_datetime(S.time, format='mixed')
    st = np.sort(S.time.values.astype('datetime64[ns]').astype(np.int64))
    lt = L.time.values.astype('datetime64[ns]').astype(np.int64)
    k = np.searchsorted(st, lt)
    d = np.minimum(np.abs(lt - st[np.clip(k - 1, 0, len(st) - 1)]), np.abs(lt - st[np.clip(k, 0, len(st) - 1)])) / 1e9
    L['dt_swarm_s'] = d
    L['lfe_only'] = d > 3
    T = pd.read_csv(f'{C.OUT}/mf_lfe_templates.csv')
    nf = C.near_fault(T.x, T.y, T.dep)
    L['template_near_fault'] = L.template.isin(T[nf].id)
    L['period'] = C.period_of(L.time)
    cat = C.load_catalog()
    ct = np.sort(cat.t.values.astype('datetime64[ns]').astype(np.int64))
    k = np.searchsorted(ct, lt)
    dc = np.minimum(np.abs(lt - ct[np.clip(k - 1, 0, len(ct) - 1)]), np.abs(lt - ct[np.clip(k, 0, len(ct) - 1)])) / 1e9
    L['catalogued'] = dc <= 3
    L.to_csv(f'{C.OUT}/mf_lfe_detections.csv', index=False)
    days = {p: (b - a).days for p, (a, b) in C.PERIODS.items()}
    tab = L.groupby(['template_near_fault', 'period']).agg(n=('time', 'size'), lfe_only=('lfe_only', 'sum'),
                                                          catalogued=('catalogued', 'sum'),
                                                          median_ratio=('ratio', 'median')).reset_index()
    tab['lfe_only_per30d'] = tab.lfe_only / tab.period.map(days) * 30
    tab.to_csv(f'{C.OUT}/mf_lfe_summary.csv', index=False)
    C.log('\n' + tab.round(2).to_string())
    return L, tab


if __name__ == '__main__' and '--mf-post' in sys.argv:
    mf_post()

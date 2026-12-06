#!/usr/bin/env python3
"""Fortuna 2014 search, VLFE part (plan step 3, review change 10).

Data: 1-sps 3-component velocity of the broadband stations only (BK.JCC, NC.KMR STS-2; NC.KMPB, KCT, KHMB, KHBB,
KCPB CMG-3ESPC), from the on-disk LH archive (sci_noise_lp.load_station_day: response removed, 0.02-0.40 Hz pre-filter,
rotated to ZNE, gap edges masked by 300 s).  Band 0.02-0.05 Hz, 4-pole zero-phase Butterworth.
Templates: point sources on the Ferndale plane (vertical, strike 72.3 deg = the fitted 2022 trace, rake 0 = left-lateral,
the 2022 sense) at x = 0, 15, 30, 45 km, depths 15, 20, 25 km, and an interface thrust (strike 345, dip 12, rake 90)
at the same x, 20 km depth; Mw 3.5, 20-s triangular source time function.  Green's functions: COMPLETE homogeneous
full-space solution (Aki & Richards eq. 4.29: near-field, intermediate-field and far-field P and S terms; Vp 6.3,
Vs 3.6 km/s, rho 2.8 g/cc ~ Furlong 1-D at 15-25 km) times 2 for the free surface.  DEVIATION from review change 10
(wavenumber integration in the layered model): no fk / Axitra / pyrocko code is installed in the lfe env; the
full-space solution keeps the near and intermediate fields the review asked for, but has no surface waves or layering,
so template shapes and the Mw scale are approximate (the injection threshold uses the same templates, so it is
self-consistent but not an absolute Mw).
Matched filter: per template, normalised CC per channel over 200-s windows, weighted mean (Z weight 1, horizontals
0.5: tilt-prone), >= 3 stations; detection where |mean CC| > 8 x MAD of the day (both signs: opposite slip);
LP magnitude Mw = 3.5 + 2/3 log10 |a|, a = weighted least-squares amplitude of the data on the template.
Amplitude-coherence detector: Z envelope (|analytic|, 0.02-0.05 Hz, 60-s smoothing) / day median >= 4 at >= 4 stations
within +-60 s.
Masks: global M >= 6 for 3 h (M >= 7: 10 h) after origin; M >= 5 within 30 deg: origin .. surface waves at 3 km/s + 1 h;
M >= 2.5 within 300 km: origin - 60 s .. + dist/3 + 600 s (catalogue complete to ~M2.5 regionally).  Every unmasked
detection is compared with the catalogue and swarm matched-filter magnitudes within +-60 s (VLFE-like = no 2-8 Hz event
or Mw_LP - M >= 0.5).
Injection: templates scaled to Mw 3.0 / 3.5 / 4.0 / 4.5 into the real 1-sps data at random times of each period.
Output: data/sci/fortuna2014_tremor/vlfe_detections.csv, vlfe_coherence.csv, vlfe_injections.csv, vlfe_daily.csv.
Null: python -I scripts/sci_fortuna_tremor_vlfe.py --null 3  (every 2nd day, stations circularly shifted by random
1-23 h offsets -> false-detection rate of the scan; vlfe_null_detections.csv)
Usage: python -I scripts/sci_fortuna_tremor_vlfe.py [--workers 6]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks, hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

BB = ['BK.JCC', 'NC.KMR', 'NC.KMPB', 'NC.KCT', 'NC.KHMB', 'NC.KHBB', 'NC.KCPB']
VP, VS, RHO = 6.3e3, 3.6e3, 2.8e3
MW0 = 3.5
TW = 200
K = 8.0
W = {'Z': 1.0, 'N': 0.5, 'E': 0.5}
SOS = butter(4, [0.02, 0.05], btype='band', fs=1.0, output='sos')
NDAY = 86400


def bb_coords():
    rows = {'NC.KHBB': (40.660, -123.220), 'NC.KCPB': (39.686, -123.582)}
    st = C.station_coords()
    out = {c: (st.loc[c].lat, st.loc[c].lon) for c in BB if c in st.index}
    out.update({k: v for k, v in rows.items() if k not in out})
    return out


def mt(strike, dip, rake, m0):
    """Aki & Richards moment tensor, x = North, y = East, z = Down."""
    f, d, l = np.radians([strike, dip, rake])
    M = np.zeros((3, 3))
    M[0, 0] = -(np.sin(d) * np.cos(l) * np.sin(2 * f) + np.sin(2 * d) * np.sin(l) * np.sin(f) ** 2)
    M[0, 1] = np.sin(d) * np.cos(l) * np.cos(2 * f) + 0.5 * np.sin(2 * d) * np.sin(l) * np.sin(2 * f)
    M[0, 2] = -(np.cos(d) * np.cos(l) * np.cos(f) + np.cos(2 * d) * np.sin(l) * np.sin(f))
    M[1, 1] = np.sin(d) * np.cos(l) * np.sin(2 * f) - np.sin(2 * d) * np.sin(l) * np.cos(f) ** 2
    M[1, 2] = -(np.cos(d) * np.cos(l) * np.sin(f) - np.cos(2 * d) * np.sin(l) * np.cos(f))
    M[2, 2] = np.sin(2 * d) * np.sin(l)
    M[1, 0], M[2, 0], M[2, 1] = M[0, 1], M[0, 2], M[1, 2]
    return M * m0


def fullspace_vel(M, src_ned, sta_ned, dt=0.1, T=TW, dur=20.0):
    """Velocity (m/s) N, E, Z(up) at the station for moment tensor M (N m), triangle STF of duration dur (s),
    complete full-space solution (A&R 4.29) x 2 (free surface).  Returns array (3, T) at 1 sps from origin - 20 s."""
    r_vec = (np.asarray(sta_ned) - np.asarray(src_ned)) * 1e3
    r = np.linalg.norm(r_vec)
    g = r_vec / r
    t = np.arange(-20.0, T - 20.0, dt)
    # moment function m(t) normalised (M0 at the end), and its rate
    tt = np.arange(0, dur + dt, dt)
    rate = np.clip(np.minimum(tt, dur - tt), 0, None)
    rate = rate / (rate.sum() * dt)
    mom = np.cumsum(rate) * dt

    def m_of(tau):
        return np.interp(tau, tt, mom, left=0.0, right=1.0)

    def md_of(tau):
        return np.interp(tau, tt, rate, left=0.0, right=0.0)
    ta, tb = r / VP, r / VS
    # near-field integral  I(t) = int_{r/a}^{r/b} tau m(t - tau) dtau
    taus = np.linspace(ta, tb, 200)
    dtau = taus[1] - taus[0]
    I = np.array([np.sum(taus * m_of(ti - taus)) * dtau for ti in t])
    d = np.eye(3)
    u = np.zeros((3, len(t)))
    for n in range(3):
        for p in range(3):
            for q in range(3):
                Mpq = M[p, q]
                if Mpq == 0:
                    continue
                nf = (15 * g[n] * g[p] * g[q] - 3 * g[n] * d[p, q] - 3 * g[p] * d[n, q] - 3 * g[q] * d[n, p]) / r ** 4
                ip = (6 * g[n] * g[p] * g[q] - g[n] * d[p, q] - g[p] * d[n, q] - g[q] * d[n, p]) / r ** 2
                is_ = (6 * g[n] * g[p] * g[q] - g[n] * d[p, q] - g[p] * d[n, q] - 2 * g[q] * d[n, p]) / r ** 2
                fp = g[n] * g[p] * g[q] / r
                fs = (g[n] * g[p] - d[n, p]) * g[q] / r
                u[n] += Mpq * (nf * I / (4 * np.pi * RHO)
                               + ip * m_of(t - ta) / (4 * np.pi * RHO * VP ** 2)
                               - is_ * m_of(t - tb) / (4 * np.pi * RHO * VS ** 2)
                               + fp * md_of(t - ta) / (4 * np.pi * RHO * VP ** 3)
                               - fs * md_of(t - tb) / (4 * np.pi * RHO * VS ** 3))
    u *= 2.0
    v = np.gradient(u, dt, axis=1)
    k = int(round(1 / dt))
    v = v[:, ::k]
    return np.array([v[0], v[1], -v[2]])        # N, E, Z up


def templates():
    xy, ll = C.fault_frame()
    coords = bb_coords()
    m0 = 10 ** (1.5 * MW0 + 9.1)
    srcs = []
    for x in (0, 15, 30, 45):
        for z in (15, 20, 25):
            srcs.append(('ferndale_LL', x, z, mt(72.3, 90, 0, m0)))
        srcs.append(('interface_thrust', x, 20, mt(345, 12, 90, m0)))
    T = []
    for name, x, z, M in srcs:
        lat, lon = ll(x, 0.0)
        ch = {}
        for c, (sl, so) in coords.items():
            ned_s = ((sl - lat) * 111.195, (so - lon) * 111.195 * np.cos(np.radians(40.5)), 0.0)
            v = fullspace_vel(M, (0.0, 0.0, z), ned_s)
            for i, comp in enumerate('NEZ'):
                y = sosfiltfilt(SOS, np.r_[np.zeros(300), v[i], np.zeros(300)])[300:300 + TW]
                ch[f'{c}.{comp}'] = y
        T.append(dict(name=f'{name}_x{x}_z{z}', mech=name, x=x, z=z, lat=lat, lon=lon, chans=ch))
    return T


def load_bb(day):
    import sci_noise_lp as N
    out = {}
    for c in BB:
        n, s = c.split('.')
        try:
            r = N.load_station_day(n, s, day)
        except Exception:
            r = None
        if r is None:
            continue
        for comp, (v, m) in r.items():
            if m.mean() < 0.5:
                continue
            y = sosfiltfilt(SOS, np.where(m, v, 0.0))
            out[f'{c}.{comp}'] = (np.where(m, y, 0.0), m)
    return out


def nxcorr(x, ok, tpl):
    from scipy.signal import fftconvolve
    n = len(tpl)
    t = tpl - tpl.mean()
    tn = np.linalg.norm(t)
    if tn <= 0:
        return None, None, None
    num = fftconvolve(x, t[::-1] / tn, mode='valid')
    cs = np.cumsum(np.r_[0.0, x])
    cs2 = np.cumsum(np.r_[0.0, x * x])
    s1 = cs[n:] - cs[:-n]
    var = (cs2[n:] - cs2[:-n]) - s1 * s1 / n
    good = (np.convolve((~ok).astype(np.int8), np.ones(n, np.int8), mode='valid') == 0) & (var > 0)
    cc = np.zeros_like(num)
    cc[good] = num[good] / np.sqrt(var[good])
    return np.clip(cc, -1, 1), good, num * tn            # num * |t| = <d, t>  (a = <d,t>/<t,t>)


def scan(D, T, inject=None):
    """-> list of detections (dicts) for one day of filtered data D, templates T."""
    rows = []
    for tp in T:
        ccs = np.zeros(NDAY - TW + 1)
        wsum = np.zeros(NDAY - TW + 1)
        dt_num = np.zeros(NDAY - TW + 1)
        tt_den = np.zeros(NDAY - TW + 1)
        stas = {}
        for cid, (x, ok) in D.items():
            if cid not in tp['chans']:
                continue
            tpl = tp['chans'][cid]
            cc, good, nb = nxcorr(x, ok, tpl)
            if cc is None:
                continue
            w = W[cid[-1]]
            ccs += w * cc * good
            wsum += w * good
            t0 = tpl - tpl.mean()
            dt_num += w * nb * good
            tt_den += w * (t0 @ t0) * good
            stas.setdefault(cid.rsplit('.', 1)[0], np.zeros(NDAY - TW + 1, bool))
            stas[cid.rsplit('.', 1)[0]] |= good
        if not stas:
            continue
        nst = np.sum([v for v in stas.values()], 0)
        mean = np.where((nst >= 3) & (wsum > 0), ccs / np.maximum(wsum, 1e-9), 0.0)
        v = mean[nst >= 3]
        if len(v) < 3600:
            continue
        mad = np.median(np.abs(v - np.median(v)))
        for sgn in (1, -1):
            pk, _ = find_peaks(sgn * mean, height=K * mad, distance=120)
            for p in pk:
                a = dt_num[p] / tt_den[p] if tt_den[p] > 0 else np.nan
                rows.append(dict(template=tp['name'], mech=tp['mech'], tx=tp['x'], tz=tp['z'], k=int(p + 20),
                                 sign=sgn, meancc=mean[p], thr=K * mad, ratio=abs(mean[p]) / (K * mad),
                                 nsta=int(nst[p]), amp=a, Mw_lp=MW0 + 2 / 3 * np.log10(abs(a)) if a and np.isfinite(a) and a != 0 else np.nan))
    return rows


def coherence(D):
    rows = []
    z = {c: v for c, v in D.items() if c.endswith('.Z')}
    if len(z) < 4:
        return rows
    hits = []
    for cid, (x, ok) in z.items():
        e = np.abs(hilbert(x))
        e = np.convolve(e, np.ones(60) / 60, mode='same')
        med = np.median(e[ok])
        h = (e / med >= 4) & ok
        h = np.convolve(h.astype(np.int8), np.ones(121, np.int8), mode='same') > 0
        hits.append(h)
    cnt = np.sum(hits, 0)
    on = cnt >= 4
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        rows.append(dict(k0=int(a), k1=int(b), nsta=int(cnt[a:b].max())))
    return rows


def day_job(args):
    day, T, injs, seed = args
    D = load_bb(day)
    if len({c.rsplit('.', 1)[0] for c in D}) < 3:
        return day, [], [], []
    det = scan(D, T)
    coh = coherence(D)
    inj_rows = []
    rng = np.random.default_rng(seed)
    for inj in injs:
        tp = next(t for t in T if t['name'] == inj['template'])
        k0 = int(rng.integers(3600, NDAY - 3600))
        a = 10 ** (1.5 * (inj['Mw'] - MW0))
        D2 = {}
        for cid, (x, ok) in D.items():
            y = x.copy()
            if cid in tp['chans']:
                y[k0 - 20:k0 - 20 + TW] += a * tp['chans'][cid] * ok[k0 - 20:k0 - 20 + TW]
            D2[cid] = (y, ok)
        r = scan(D2, [tp])
        hit = [q for q in r if abs(q['k'] - k0) <= 10 and q['sign'] == 1]
        inj_rows.append(dict(day=day, template=tp['name'], Mw=inj['Mw'], k0=k0, detected=bool(hit),
                             Mw_rec=hit[0]['Mw_lp'] if hit else np.nan, ratio=hit[0]['ratio'] if hit else np.nan))
    return day, det, coh, inj_rows


def masks():
    rows = []
    g = pd.read_csv(f'{C.META}/global_m55.csv')
    g5 = pd.read_csv(f'{C.META}/m5_30deg.csv')
    reg = pd.read_csv(f'{C.META}/regional_300km_m25.csv')
    from obspy.geodetics import locations2degrees
    for df, kind in ((g, 'global'), (g5, 'm5_30deg'), (reg, 'regional')):
        df = df.copy()
        df['t'] = pd.to_datetime(df.time.str[:23])
        deg = np.array([locations2degrees(40.6, -124.1, a, b) for a, b in zip(df.latitude, df.longitude)])
        s = (df.t - C.T0).dt.total_seconds().values
        if kind == 'global':
            sel = df.mag.values >= 6.0
            e = np.where(df.mag.values >= 7.0, 10 * 3600, 3 * 3600)
            rows.append(pd.DataFrame(dict(s0=s[sel], s1=(s + e)[sel], kind=kind, mag=df.mag.values[sel])))
        elif kind == 'm5_30deg':
            rows.append(pd.DataFrame(dict(s0=s, s1=s + deg * 111.2 / 3.0 + 3600, kind=kind, mag=df.mag.values)))
        else:
            rows.append(pd.DataFrame(dict(s0=s - 60, s1=s + deg * 111.2 / 3.0 + 600, kind=kind, mag=df.mag.values)))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--ninj', type=int, default=4, help='injections per day on a subset of days')
    ap.add_argument('--days', type=int, default=0)
    a = ap.parse_args()
    import pickle      # own cache file written below, not external data
    pk = f'{C.BASE}/vlfe_templates.pkl'
    if os.path.exists(pk):
        T = pickle.load(open(pk, 'rb'))
    else:
        T = templates()
        pickle.dump(T, open(pk, 'wb'))
    C.log(len(T), 'templates')
    rng = np.random.default_rng(7)
    days = C.DAYS[:a.days] if a.days else C.DAYS
    jobs = []
    for i, d in enumerate(days):
        injs = []
        if i % 3 == 0:                       # injections on every third day
            for _ in range(a.ninj):
                injs.append(dict(template=T[int(rng.integers(len(T)))]['name'], Mw=float(rng.choice([3.0, 3.5, 4.0, 4.5]))))
        jobs.append((d, T, injs, int(rng.integers(1 << 30))))
    det, coh, inj, daily = [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (day, dd, cc, ii) in enumerate(ex.map(day_job, jobs)):
            for r in dd:
                r['time'] = day + pd.Timedelta(seconds=r['k'])
            for r in cc:
                r['t0'] = day + pd.Timedelta(seconds=r['k0'])
            det += dd
            coh += cc
            inj += ii
            daily.append(dict(day=day, ndet=len(dd), ncoh=len(cc)))
            if i % 50 == 0:
                C.log(i, day.date(), len(dd), len(cc))
    Dt = pd.DataFrame(det)
    M = masks()
    from sci_fortuna_tremor_detect import overlaps
    if len(Dt):
        # keep the best template per +-60 s
        from sci_fortuna_tremor_mf import dedupe
        Dt = dedupe(Dt, 60.0).reset_index(drop=True)
        s = (Dt.time - C.T0).dt.total_seconds().values
        for k in ('global', 'm5_30deg', 'regional'):
            Dt[f'mask_{k}'] = overlaps(s - 100, s + 100, M, k)
        cat = C.load_catalog()
        mf = pd.read_csv(f'{C.OUT}/mf_swarm_detections.csv', parse_dates=['time']) if os.path.exists(f'{C.OUT}/mf_swarm_detections.csv') else pd.DataFrame(columns=['time', 'mag'])
        ev = pd.concat([cat[['t', 'mag']].rename(columns={'t': 'time'}), mf[['time', 'mag']]])
        ev = ev.sort_values('time')
        Mloc = []
        for t in Dt.time:
            q = ev[(ev.time > t - pd.Timedelta(seconds=60)) & (ev.time < t + pd.Timedelta(seconds=60))]
            Mloc.append(q.mag.max() if len(q) else np.nan)
        Dt['M_2to8'] = Mloc
        # (the earlier 'vlfe_like' label - no 2-8 Hz event or Mw_LP - M >= 0.5 - separated nothing: dropped, review fix 10)
    Dt.to_csv(f'{C.OUT}/vlfe_detections.csv', index=False)
    Co = pd.DataFrame(coh)
    if len(Co):
        s0 = (Co.t0 - C.T0).dt.total_seconds().values
        Co['masked'] = overlaps(s0, s0 + (Co.k1 - Co.k0).values, M, 'global') | overlaps(s0, s0 + (Co.k1 - Co.k0).values, M, 'm5_30deg') | overlaps(s0, s0 + (Co.k1 - Co.k0).values, M, 'regional')
    Co.to_csv(f'{C.OUT}/vlfe_coherence.csv', index=False)
    I = pd.DataFrame(inj)
    I.to_csv(f'{C.OUT}/vlfe_injections.csv', index=False)
    pd.DataFrame(daily).to_csv(f'{C.OUT}/vlfe_daily.csv', index=False)
    C.log('VLFE detections', len(Dt), 'coherence', len(Co), 'injection recovery', I.groupby('Mw').detected.mean().round(2).to_dict() if len(I) else {})


if __name__ == '__main__' and not {'--null', '--post', '--realistic'} & set(sys.argv):
    main()


# ------------------------------------------------------------------ null (station-shift) and earthquake control
def null_job(args):
    """Same scan with every station's three components circularly shifted by its own random offset (1-23 h):
    keeps each station's noise, destroys the inter-station moveout -> false-detection count of the scan."""
    day, T, seed = args
    D = load_bb(day)
    if len({c.rsplit('.', 1)[0] for c in D}) < 3:
        return day, None
    rng = np.random.default_rng(seed)
    sh = {s: int(rng.integers(3600, NDAY - 3600)) for s in {c.rsplit('.', 1)[0] for c in D}}
    D2 = {c: (np.roll(x, sh[c.rsplit('.', 1)[0]]), np.roll(ok, sh[c.rsplit('.', 1)[0]])) for c, (x, ok) in D.items()}
    return day, scan(D2, T)


def run_null(workers, every=2):
    import pickle      # own cache file
    T = pickle.load(open(f'{C.BASE}/vlfe_templates.pkl', 'rb'))
    days = list(C.DAYS[::every])
    rows, nd = [], 0
    with ProcessPoolExecutor(workers) as ex:
        for day, r in ex.map(null_job, [(d, T, i) for i, d in enumerate(days)]):
            if r is None:
                continue
            nd += 1
            for q in r:
                q['time'] = day + pd.Timedelta(seconds=q['k'])
            rows += r
    N = pd.DataFrame(rows)
    if len(N):
        from sci_fortuna_tremor_mf import dedupe
        N = dedupe(N, 60.0)
    N.to_csv(f'{C.OUT}/vlfe_null_detections.csv', index=False)
    C.log('null days', nd, 'null detections', len(N), 'per day', len(N) / max(nd, 1))
    return N, nd


if __name__ == '__main__' and '--null' in sys.argv:
    run_null(int(sys.argv[sys.argv.index('--null') + 1]) if len(sys.argv) > sys.argv.index('--null') + 1 else 3)


def post():
    """Post-processing (added after the first run): also mask the surface-wave windows (4.5 .. 2.5 km/s + 30 min) of
    global M >= 5.0 (USGS, meta/global_m50.csv) - 23 % / 14 % of the first-pass unmasked detections fell in M5-5.5 /
    M5.5-6 windows against 13 % / 3 % of random times; summarise per period with the station-shift null and the
    injection recovery; LP control on regional M >= 3.5 earthquakes (masked detections within 120 s)."""
    from obspy.geodetics import locations2degrees
    from sci_fortuna_tremor_detect import overlaps
    d = pd.read_csv(f'{C.OUT}/vlfe_detections.csv', parse_dates=['time'])
    g = pd.read_csv(f'{C.META}/global_m50.csv')
    g['t'] = pd.to_datetime(g.time.str[:23])
    deg = np.array([locations2degrees(40.6, -124.1, a, b) for a, b in zip(g.latitude, g.longitude)])
    s = (g.t - C.T0).dt.total_seconds().values
    M = pd.DataFrame(dict(s0=s + deg * 111.2 / 4.5, s1=s + deg * 111.2 / 2.5 + 1800, kind='m5_global_sw'))
    # 2-8 Hz magnitude within +-60 s: catalogue + swarm and low-FI matched-filter detections (review fix 5)
    cat = C.load_catalog()
    ev = [cat[['t', 'mag']].rename(columns={'t': 'time'})]
    for fn in ('mf_swarm_detections.csv', 'mf_lfe_detections.csv'):
        if os.path.exists(f'{C.OUT}/{fn}'):
            m_ = pd.read_csv(f'{C.OUT}/{fn}')
            m_['time'] = pd.to_datetime(m_.time, format='mixed')
            ev.append(m_[['time', 'mag']])
    ev = pd.concat(ev).sort_values('time')
    d['M_2to8'] = [ev[(ev.time > t - pd.Timedelta(seconds=60)) & (ev.time < t + pd.Timedelta(seconds=60))].mag.max() for t in d.time]
    d = d.drop(columns=[c for c in ('vlfe_like',) if c in d])
    sd = (d.time - C.T0).dt.total_seconds().values
    d['mask_m5_global_sw'] = overlaps(sd - 100, sd + 100, M, 'm5_global_sw')
    d['masked_any'] = d.mask_global | d.mask_m5_30deg | d.mask_regional | d.mask_m5_global_sw
    d['period'] = C.period_of(d.time)
    d.to_csv(f'{C.OUT}/vlfe_detections.csv', index=False)
    # fraction of time masked per period (1-min grid)
    Mall = pd.concat([masks(), M], ignore_index=True)
    grid = np.arange(0, (C.T1 - C.T0).total_seconds(), 60.0)
    mk = np.zeros(len(grid), bool)
    for k in Mall.kind.unique():
        mk |= overlaps(grid, grid + 60, Mall, k)
    tg = C.T0 + pd.to_timedelta(grid, unit='s')
    out = {}
    I = pd.read_csv(f'{C.OUT}/vlfe_injections.csv', parse_dates=['day'])
    I['period'] = C.period_of(I.day)
    N = pd.read_csv(f'{C.OUT}/vlfe_null_detections.csv') if os.path.exists(f'{C.OUT}/vlfe_null_detections.csv') else pd.DataFrame()
    for per, (a, b) in C.PERIODS.items():
        sel = (tg >= a) & (tg < b)
        free_days = float((~mk[sel]).sum() / 1440)
        q = d[(d.period == per) & ~d.masked_any]
        r = I[I.period == per].groupby('Mw').detected.mean()
        out[per] = dict(unmasked_days=free_days, n_unmasked=len(q), per_day=len(q) / max(free_days, 1e-9),
                        n_near_templates_LL=int((q.mech == 'ferndale_LL').sum()), frac_positive=float((q.sign == 1).mean()) if len(q) else np.nan,
                        median_Mw_lp=float(q.Mw_lp.median()) if len(q) else np.nan,
                        n_Mw_lp_ge_4=int((q.Mw_lp >= 4.0).sum()),
                        n_with_2to8_event=int(q.M_2to8.notna().sum()),
                        recovery=r.round(2).to_dict())
    out['null_station_shift_per_day'] = len(N) / (len(C.DAYS) / 2) if len(N) else 0.0
    reg = pd.read_csv(f'{C.META}/regional_300km_m25.csv')
    reg['t'] = pd.to_datetime(reg.time.str[:23])
    big = reg[(reg.mag >= 3.5) & (reg.t >= C.T0) & (reg.t < C.T1)]
    ctl = []
    for r in big.itertuples():
        q = d[(d.time - r.t).abs() <= pd.Timedelta(seconds=120)]
        ctl.append(dict(t=r.t, mag=r.mag, lat=r.latitude, lon=r.longitude, detected=len(q) > 0,
                        Mw_lp=q.Mw_lp.max() if len(q) else np.nan))
    ctl = pd.DataFrame(ctl)
    ctl.to_csv(f'{C.OUT}/vlfe_eq_control.csv', index=False)
    xy, _ = C.fault_frame()
    ctl['x'], ctl['y'] = xy(ctl.lat.values, ctl.lon.values)
    ctl['dist_km'] = np.hypot((ctl.lon + 124.1) * 84.4, (ctl.lat - 40.6) * 111.2)
    ctl.to_csv(f'{C.OUT}/vlfe_eq_control.csv', index=False)
    out['regional_M35_control_by_distance'] = {f'{a}-{b} km': dict(n=int(((ctl.dist_km >= a) & (ctl.dist_km < b)).sum()),
                                                                  detected=int((ctl.detected & (ctl.dist_km >= a) & (ctl.dist_km < b)).sum()))
                                               for a, b in ((0, 45), (45, 55), (55, 300))}
    out['M57_2015_note'] = ('2015-01-28 Mw 5.72 at x -22, y -16 km (16 km off the fault line, 22 km west of the template grid): '
                            'best |mean CC| 0.24 vs 8xMAD 0.36 that day (template mismatch: position, mechanism, no surface '
                            'waves in the full-space templates); KMR and KCT LH horizontals 30-100x their verticals (tilt or '
                            'clipping); KMPB LH missing that day')
    out['coherence_detector'] = 'dropped: 6,547 events, dominated by storm noise; not used'
    out['m5_global_sw_mask_note'] = 'the M>=5 global surface-wave mask was added after looking at the first-pass detections'
    out['regional_M35_control'] = dict(n=len(ctl), frac_detected=float(ctl.detected.mean()) if len(ctl) else np.nan,
                                       by_mag=ctl.assign(mb=(ctl.mag * 2).round() / 2).groupby('mb').detected.mean().round(2).to_dict() if len(ctl) else {})
    import json
    json.dump(out, open(f'{C.OUT}/vlfe_summary.json', 'w'), indent=1, default=str)
    C.log(json.dumps(out, indent=1, default=str))


if __name__ == '__main__' and '--post' in sys.argv:
    post()


# ------------------------------------------------------------------ realistic injections (code review fix 10)
def inj_templates():
    """Injection sources that are NOT in the scanned template grid: a source between nodes (x 22, z 18), the 30-km source
    with Vs -/+ 15 % (Vp/Vs +/- ~15 %), an oblique mechanism (dip 80, rake 30) and an interface thrust between nodes
    (x 8, z 22).  Mw 3.5 reference amplitude, same full-space code."""
    global VS
    xy, ll = C.fault_frame()
    coords = bb_coords()
    m0 = 10 ** (1.5 * MW0 + 9.1)
    vs0 = VS
    srcs = [('offgrid_LL_x22_z18', 22, 18, mt(72.3, 90, 0, m0), 1.0), ('LL_x30_z20_vs-15', 30, 20, mt(72.3, 90, 0, m0), 0.85),
            ('LL_x30_z20_vs+15', 30, 20, mt(72.3, 90, 0, m0), 1.15), ('oblique_x30_z20', 30, 20, mt(72.3, 80, 30, m0), 1.0),
            ('thrust_x8_z22', 8, 22, mt(345, 12, 90, m0), 1.0)]
    T = []
    for name, x, z, M, f in srcs:
        VS = vs0 * f
        lat, lon = ll(x, 0.0)
        ch = {}
        for c, (sl, so) in coords.items():
            ned_s = ((sl - lat) * 111.195, (so - lon) * 111.195 * np.cos(np.radians(40.5)), 0.0)
            v = fullspace_vel(M, (0.0, 0.0, z), ned_s)
            for i, comp in enumerate('NEZ'):
                ch[f'{c}.{comp}'] = sosfiltfilt(SOS, np.r_[np.zeros(300), v[i], np.zeros(300)])[300:300 + TW]
        T.append(dict(name=name, x=x, z=z, chans=ch))
    VS = vs0
    return T


def realistic_job(args):
    day, T, TI, injs, seed = args
    D = load_bb(day)
    if len({c.rsplit('.', 1)[0] for c in D}) < 3:
        return []
    rng = np.random.default_rng(seed)
    rows = []
    for inj in injs:
        ti = next(t for t in TI if t['name'] == inj['src'])
        k0 = int(rng.integers(3600, NDAY - 3600))
        a = 10 ** (1.5 * (inj['Mw'] - MW0))
        D2 = {}
        for cid, (x, ok) in D.items():
            y = x.copy()
            if cid in ti['chans']:
                y[k0 - 20:k0 - 20 + TW] += a * ti['chans'][cid] * ok[k0 - 20:k0 - 20 + TW]
            D2[cid] = (y, ok)
        r = scan(D2, T)
        hit = [q for q in r if abs(q['k'] - k0) <= 20]
        best = max(hit, key=lambda q: q['ratio']) if hit else None
        rows.append(dict(day=day, src=inj['src'], Mw=inj['Mw'], k0=k0, detected=bool(hit),
                         template=best['template'] if best else None, sign=best['sign'] if best else 0,
                         Mw_rec=best['Mw_lp'] if best else np.nan, ratio=best['ratio'] if best else np.nan))
    return rows


def run_realistic(workers, every=4, per_day=4):
    import pickle      # own cache file
    T = pickle.load(open(f'{C.BASE}/vlfe_templates.pkl', 'rb'))
    TI = inj_templates()
    rng = np.random.default_rng(11)
    jobs = []
    for d in C.DAYS[::every]:
        injs = [dict(src=TI[int(rng.integers(len(TI)))]['name'], Mw=float(rng.choice([3.5, 4.0, 4.5, 5.0]))) for _ in range(per_day)]
        jobs.append((d, T, TI, injs, int(rng.integers(1 << 30))))
    with ProcessPoolExecutor(workers) as ex:
        R = pd.DataFrame([r for rr in ex.map(realistic_job, jobs) for r in rr])
    R['period'] = C.period_of(R.day)
    R.to_csv(f'{C.OUT}/vlfe_injections_realistic.csv', index=False)
    C.log('\n' + R.pivot_table(index='src', columns='Mw', values='detected', aggfunc='mean').round(2).to_string())
    C.log('\n' + R.pivot_table(index='period', columns='Mw', values='detected', aggfunc='mean').round(2).to_string())
    return R


if __name__ == '__main__' and '--realistic' in sys.argv:
    run_realistic(int(sys.argv[sys.argv.index('--realistic') + 1]))

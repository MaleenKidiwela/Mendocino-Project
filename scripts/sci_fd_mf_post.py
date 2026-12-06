#!/usr/bin/env python3
"""Ferndale fault-wide template matching, step 4: catalogue assembly, labels, flags, relative location, magnitudes and the
catalogue-recall check (plans/ferndale_fault_mf_plan.md; review plans/ferndale_fault_mf_review.md changes 3, 5-9, 11, 12).

Input: BASE/scan/<tag>/*_det.parquet, *_win.parquet, *_mad.npy, *_qc.json; BASE/templates_final.pkl.
Steps
  1 gather; final threshold K (amendment 1 rule, data/sci/ferndale_mf/dense_threshold_rule.json: 9.5 x MAD) applied to
    every day from _detcand (all template peaks passing 9 x MAD + station rule) and re-deduped (exact for any K >= 9;
    the >= 6 x MAD top-3 store is only approximate below 9); cross-day dedupe (within 3 s of midnight, same rule).
    Detections that win only at K > 9 (none at K = 9) have no _win extras -> no relative location / magnitude.
  2 template info; detections won by a guard template are labelled 'guard' and leave the fault catalogue (review 5).
  3 labels: 'self' = the template's own event (|dt| <= 2 s); 'outside_event' = within +-5 s of a ComCat event outside
    the box; cat_id/cat_mag = ComCat event inside the box with |dt| <= 2 s and <= 5 km from the detection location.
  4 flags (review 11; flagged detections stay out of rate and completeness statements; secondary / secondary_own added by
    the post-production review change 2, see step 8):
      post_mainshock_24h  first 24 h after M >= 5.5 within 100 km (2014-03-10 M6.8, 2021-12-20 M6.2, 2022-12-20 M6.4,
                          2024-12-05 M7.0, ...; from the regional catalogue)
      teleseism           global M >= 6.5, or M >= 5.5 within 1000 km: P - 30 s .. dist/3 km/s + duration + 600 s
                          (as sci_fortuna_tremor_detect.build_masks); M >= 7 surface-wave window dist/4.5 .. dist/2.5 + 1800 s
      regional            M >= 3.0 within 300 km, outside the box: origin - 10 s .. dist/3 + duration + 30 s
      low_station_day     fewer than NSTA_DAY = 10 of the 13 fixed stations with data that day (fixed before looking at rates)
  5 relative location (QC / first look only, review 8): per window lag of the CC maximum (parabolic sub-sample) =
    g_w . (dx, dy, dz) + dt0, g_w = travel-time gradient of the window's phase at the template (fault x, y, z; s/km);
    windows with ccmax >= 0.5 and |lag| < 0.45 s, weights ccmax^2, >= 6 windows at >= 4 stations; formal errors from the
    weighted residual variance (floor 0.02 s); flag 'far' if |d| > 3 km from the template (not counted, review 5).
  6 magnitude (review 7): log10 of the median projection amplitude a_w = (d.t)/(t.t) over the windows with CC >= 0.4 (else all
    windows, mag_q 'low') (NC/BK corrected for
    the sensitivity of the channel epoch at template and detection time, data/sci/ferndale_mf/station_epochs.csv);
    M = M_tpl + c log10 a with c fitted on detections of catalogued NON-template events (ComCat Md/ML scale);
    Mohanna templates (no magnitude on the ComCat scale) get M_tpl from template-template projection amplitudes against
    the nearest (<= 3 km, >= 4 shared windows) ComCat-scale templates (median over up to 5).
  7 recall of catalogued non-template ComCat events inside the box, per year and magnitude bin (review 9a).
  8 quality tiers (amendment 1, fixed before results): HIGH = MAD ratio >= 12, >= 6 stations incl. >= 3 non-PB with
    CC >= 0.3, relative location <= 3 km from the template, not low_station_day; MEDIUM = detection rule and >= 5 stations;
    LOW = the rest.  Footprint class = distance of the detection to the nearest box template (< 0.5, 0.5-1, 1-2, > 2 km).
Output: data/sci/ferndale_mf/<tag>_catalog.csv (all detections with labels/flags/location/magnitude),
        <tag>_daily_qc.csv (per day: stations, channels, median MAD, detections), <tag>_recall.csv, <tag>_magcal.json
Usage: python -I scripts/sci_fd_mf_post.py --tag TAG
"""
import argparse
import glob
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402
import sci_fd_mf_templates as TP  # noqa: E402

NSTA_DAY = 10
META = f'{C.BASE}/meta'


def gather(tag, kf=None):
    """per day: detections at the final threshold kf (code review 2026-12-04 change 1: filter every template peak that
    passes 9 x MAD and the station rule (_detcand.parquet, undeduped) to ratio >= kf / 9, then dedupe; days without
    _detcand use the deduped 9 x MAD _det subset)."""
    d = f'{C.BASE}/scan/{tag}'
    dets, wins, qc, mads = [], [], [], {}
    for f in sorted(glob.glob(f'{d}/*_det.parquet')):
        day = os.path.basename(f)[:10]
        x = pd.read_parquet(f)
        fc = f.replace('_det.parquet', '_detcand.parquet')
        if kf is not None and os.path.exists(fc):
            c = pd.read_parquet(fc)
            c = c[c.ratio * S.K >= kf - 1e-9]
            x = S.dedupe_fast(c, S.DEDUP) if len(c) else c
        elif kf is not None and len(x):
            x = x[x.ratio * S.K >= kf - 1e-9]
        if len(x):
            x['day'] = day
            dets.append(x)
        w = pd.read_parquet(f.replace('_det', '_win'))
        if len(w):
            wins.append(w)
        q = json.load(open(f.replace('_det.parquet', '_qc.json')))
        m = np.load(f.replace('_det.parquet', '_mad.npy'))
        mads[day] = m
        stas = sorted({'.'.join(c.split('.')[:2]) for c in q['channels']})
        qc.append(dict(day=day, n_sta=len(stas), n_chan=len(q['channels']), stations=' '.join(stas),
                       mad_median=float(np.nanmedian(m[:, 0])) if np.isfinite(m[:, 0]).any() else np.nan,
                       n_det=len(x)))
    D = pd.concat(dets, ignore_index=True) if dets else pd.DataFrame()
    W = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()
    return D, W, pd.DataFrame(qc), mads


def extras_from_windows(tag, rows, tpls, lagmax=10):
    """per-window cc0 / sub-sample lag / projection amplitude (as sci_fd_mf_scan.extras) from BASE/windows/*_proc.npz."""
    from sci_fd_mf_day import WIN_DIR
    out = []
    for day, g in rows.groupby(rows.time.dt.strftime('%Y-%m-%d')):
        fn = f'{WIN_DIR}/{day[:4]}/{day}_proc.npz'
        if not os.path.exists(fn):
            continue
        z = np.load(fn)
        t0, nseg = z['seg_t0'], z['seg_n']
        for r in g.itertuples():
            tv = pd.Timestamp(r.time).value
            k = int(np.searchsorted(t0, tv, 'right') - 1)
            if k < 0:
                continue
            T = tpls[int(r.tid)]
            for wi, w in enumerate(T['windows']):
                key = f'{k}|{w["cid"]}'
                if key not in z.files:
                    continue
                x, ok = z[key].astype(np.float64), z[key + '|ok']
                n = w['n']
                k0 = int(round((tv - t0[k]) / 1e9 * S.SR)) + int(round(w['w0'] * S.SR))
                if k0 - lagmax < 0 or k0 + n + lagmax > nseg[k] or not ok[k0 - lagmax:k0 + n + lagmax].all():
                    continue
                seg = x[k0 - lagmax:k0 + n + lagmax]
                t = w['tpl'].astype(np.float64)
                ccs = np.empty(2 * lagmax + 1)
                for j in range(2 * lagmax + 1):
                    d = seg[j:j + n] - seg[j:j + n].mean()
                    nd = np.linalg.norm(d)
                    ccs[j] = d @ t / nd if nd > 0 else 0.0
                d0 = seg[lagmax:lagmax + n] - seg[lagmax:lagmax + n].mean()
                amp = (d0 @ t) / (w['rms'] * np.sqrt(n))
                j = int(np.argmax(ccs))
                dl = 0.0
                if 0 < j < 2 * lagmax:
                    a_, b_, c_ = ccs[j - 1], ccs[j], ccs[j + 1]
                    den = a_ - 2 * b_ + c_
                    dl = 0.5 * (a_ - c_) / den if den < 0 else 0.0
                out.append(dict(time=r.time, tid=int(r.tid), w=wi, cid=w['cid'], phase=w['phase'], cc0=ccs[lagmax],
                                ccmax=ccs[j], lag=((j - lagmax) + dl) / S.SR, amp=amp))
    return pd.DataFrame(out)


def cross_day_dedupe(D):
    tod = (D.time - D.time.dt.floor('D')).dt.total_seconds()
    edge = (tod < S.DEDUP) | (tod > 86400 - S.DEDUP)
    if not edge.any():
        return D
    E = S.dedupe_fast(D[edge], S.DEDUP)
    return pd.concat([D[~edge], E]).sort_values('time').reset_index(drop=True)


def regional():
    r = pd.read_csv(f'{META}/regional_300km_m30.csv')
    r['t'] = pd.to_datetime(r.time.str[:23])
    return r


def mag_dur(m):
    return 10 ** ((np.asarray(m, float) + 0.87) / 2)


def flag_windows():
    """-> list of (start, end, kind) as numpy datetime64 arrays."""
    from obspy.geodetics import locations2degrees
    from obspy.taup import TauPyModel
    out = []
    r = regional()
    dist = np.hypot((r.longitude + 124.2) * 84.5, (r.latitude - 40.55) * 111.2)
    xy, _ = C.fault_frame()
    x, y = xy(r.latitude.values, r.longitude.values)
    inb = TP.in_box(x, y, r.depth.values)
    big = (r.mag >= 5.5) & (dist <= 100)
    for t in r.t[big]:
        out.append((t, t + pd.Timedelta(hours=24), 'post_mainshock_24h'))
    sel = ~inb
    for t, dd, m in zip(r.t[sel], dist[sel], r.mag[sel]):
        out.append((t - pd.Timedelta(seconds=10), t + pd.Timedelta(seconds=dd / 3.0 + mag_dur(m) + 30), 'regional'))
    g = pd.read_csv(f'{META}/global_m55.csv')
    g['t'] = pd.to_datetime(g.time.str[:23])
    deg = np.array([locations2degrees(40.55, -124.2, a, b) for a, b in zip(g.latitude, g.longitude)])
    s = (g.mag >= 6.5) | ((g.mag >= 5.5) & (deg * 111.2 <= 1000))
    tm = TauPyModel('iasp91')
    for t, dd, z, m in zip(g.t[s], deg[s], g.depth[s].clip(0, 700), g.mag[s]):
        a = tm.get_travel_times(source_depth_in_km=float(z), distance_in_degree=float(dd), phase_list=['ttp'])
        tp = min([x.time for x in a]) if a else dd * 111.2 / 8.0
        out.append((t + pd.Timedelta(seconds=tp - 30), t + pd.Timedelta(seconds=dd * 111.2 / 3.0 + mag_dur(m) + 600), 'teleseism'))
        if m >= 7.0:
            out.append((t + pd.Timedelta(seconds=dd * 111.2 / 4.5), t + pd.Timedelta(seconds=dd * 111.2 / 2.5 + 1800), 'teleseism'))
    F = pd.DataFrame(out, columns=['t0', 't1', 'kind'])
    return F


def in_windows(t, F, kind):
    f = F[F.kind == kind].sort_values('t0')
    if not len(f):
        return np.zeros(len(t), bool)
    t0 = f.t0.values.astype('datetime64[ns]')
    t1 = np.maximum.accumulate(f.t1.values.astype('datetime64[ns]'))
    tv = t.values.astype('datetime64[ns]')
    i = np.searchsorted(t0, tv, 'right') - 1
    return (i >= 0) & (tv <= t1[np.maximum(i, 0)])


_ST = {}


def sens_table():
    if 'E' in _ST:
        return _ST['E']
    _ST['E'] = _sens_table()
    return _ST['E']


def _sens_table():
    fn = f'{C.OUT}/station_epochs.csv'
    if not os.path.exists(fn):
        return None
    E = pd.read_csv(fn)
    E['start'] = pd.to_datetime(E.start)
    E['end'] = pd.to_datetime(E.end.fillna('2100-01-01').replace('', '2100-01-01'))
    return E


_SENS = {}


def sens_at(E, cid, t):
    """sensitivity of the channel epoch containing t (cached per channel and day)."""
    if E is None:
        return np.nan
    key = (cid, pd.Timestamp(t).strftime('%Y-%m-%d'))
    if key not in _SENS:
        code, ch = '.'.join(cid.split('.')[:2]), cid.split('.')[-1]
        tt = pd.Timestamp(key[1]) + pd.Timedelta(hours=12)
        e = E[(E.code == code) & (E.chan == ch) & (E.start <= tt) & (E.end > tt)]
        _SENS[key] = float(e.sens.iloc[0]) if len(e) else np.nan
    return _SENS[key]


def relloc(W, tpls):
    """per-detection relative location from the window lags."""
    rows = []
    for (t, tid), g in W.groupby(['time', 'tid']):
        T = tpls[tid]
        g = g[(g.ccmax >= 0.5) & (g.lag.abs() < 0.45)]
        if len(g) < 6 or len({c.rsplit('.', 1)[0] for c in g.cid}) < 4:
            rows.append(dict(time=t, tid=tid, nloc=len(g)))
            continue
        G = np.array([np.r_[T['windows'][w]['grad'], 1.0] for w in g.w])
        wt = g.ccmax.values ** 2
        A = G * wt[:, None]
        b = g.lag.values * wt
        try:
            m, *_ = np.linalg.lstsq(A, b, rcond=None)
            res = g.lag.values - G @ m
            s2 = max(np.sum(wt * res ** 2) / max(np.sum(wt) * (len(g) - 4) / len(g), 1e-9), 0.02 ** 2)
            cov = s2 * np.linalg.inv(G.T @ (G * wt[:, None]) / np.mean(wt))
            e = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            rows.append(dict(time=t, tid=tid, nloc=len(g)))
            continue
        rows.append(dict(time=t, tid=tid, nloc=len(g), dx=m[0], dy=m[1], dz=m[2], dt0=m[3], ex=e[0], ey=e[1], ez=e[2],
                         rms_lag=float(np.sqrt(np.mean(res ** 2)))))
    return pd.DataFrame(rows)


def log_amp(W, tpls, E, ccmin=0.4):
    """log10 of the median projection amplitude over the windows with CC >= ccmin at the template lag (>= 3 windows;
    pilot 2026-12-03: windows without signal pull the all-window median down and flatten the magnitude scale, slope 0.32
    -> 0.61, scatter 0.33 -> 0.20 magnitude units); fewer than 3 such windows: median over all windows, mag_q = 'low'."""
    rows = []
    for (t, tid), g in W.groupby(['time', 'tid']):
        T = tpls[tid]
        a = g.amp.values.astype(float)
        if E is not None:
            corr = []
            for cid in g.cid:
                if C.KIND['.'.join(cid.split('.')[:2])] == 'pb':
                    corr.append(1.0)
                    continue
                s0, s1 = sens_at(E, cid, T['t']), sens_at(E, cid, t)
                corr.append(s0 / s1 if np.isfinite(s0) and np.isfinite(s1) and s1 > 0 else 1.0)
            a = a * np.array(corr)
        m = g.cc0.values >= ccmin
        q = 'ok' if m.sum() >= 3 else 'low'
        med = np.median(a[m]) if q == 'ok' else np.median(a)
        rows.append(dict(time=t, tid=tid, loga=np.log10(med) if med > 0 else np.nan, namp=int(m.sum()), mag_q=q))
    return pd.DataFrame(rows)


def template_rms_ratio(A, B):
    """log10 of the median ratio rms_A / rms_B over shared (cid, phase) windows of equal length (>= 4), 2-8 Hz template
    window RMS (post-production review change 1: the projection amplitude carried the pair CC and ran -0.62 low)."""
    wa = {(w['cid'], w['phase']): w for w in A['windows']}
    wb = {(w['cid'], w['phase']): w for w in B['windows']}
    keys = [k for k in wa if k in wb and wa[k]['n'] == wb[k]['n']]
    if len(keys) < 4:
        return np.nan
    E = sens_table()
    r = []
    for k in keys:
        cid = k[0]
        corr = 1.0
        if C.KIND['.'.join(cid.split('.')[:2])] != 'pb':
            s0, s1 = sens_at(E, cid, A['t']), sens_at(E, cid, B['t'])
            corr = s1 / s0 if np.isfinite(s0) and np.isfinite(s1) and s0 > 0 else 1.0
        r.append(wa[k]['rms'] / wb[k]['rms'] * corr)
    m = np.median(r)
    return np.log10(m) if m > 0 else np.nan


def template_pair_amp(A, B, maxlag=20):
    """log10 of the median projection amplitude of template A's raw windows on B's (shared windows, common lag)."""
    wa = {(w['cid'], w['phase']): w for w in A['windows']}
    wb = {(w['cid'], w['phase']): w for w in B['windows']}
    keys = [k for k in wa if k in wb and wa[k]['n'] == wb[k]['n']]
    if len(keys) < 4:
        return np.nan
    acc = np.zeros(2 * maxlag + 1)
    for k in keys:
        a, b = wa[k]['tpl'].astype(float), wb[k]['tpl'].astype(float)
        acc += np.correlate(np.r_[np.zeros(maxlag), a, np.zeros(maxlag)], b, 'valid')[:2 * maxlag + 1]
    j = int(np.argmax(acc))
    amps = []
    for k in keys:
        a = wa[k]['tpl'].astype(float) * wa[k]['rms'] * np.sqrt(wa[k]['n'])
        b = wb[k]['tpl'].astype(float) * wb[k]['rms'] * np.sqrt(wb[k]['n'])
        ap = np.r_[np.zeros(maxlag), a, np.zeros(maxlag)][j:j + len(b)]
        amps.append(ap @ b / (b @ b))
    m = np.median(amps)
    return np.log10(m) if m > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--templates', default='templates_final.pkl')
    ap.add_argument('--c', type=float, default=None, help='magnitude slope (default: fitted)')
    ap.add_argument('--K', type=float, default=None, help='final threshold in MAD (default: dense_threshold_rule.json, else 9)')
    a = ap.parse_args()
    tpls = pickle.load(open(f'{C.BASE}/{a.templates}', 'rb'))
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tpls])
    kf = a.K
    if kf is None and os.path.exists(f'{C.OUT}/dense_threshold_rule.json'):
        kf = float(json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final'])
    kf = kf or S.K
    D, W, Q, mads = gather(a.tag, kf)
    C.log(f'final threshold K = {kf:g} x MAD (from _detcand, re-deduped)')
    Q.to_csv(f'{C.OUT}/{a.tag}_daily_qc.csv', index=False)
    np.savez_compressed(f'{C.OUT}/{a.tag}_mad.npz', days=np.array(sorted(mads)), mad=np.stack([mads[d] for d in sorted(mads)]))
    if not len(D):
        C.log('no detections')
        return
    n0 = len(D)
    D = cross_day_dedupe(D)
    C.log(f'{n0} detections, {len(D)} after cross-day dedupe')
    W = W.merge(D[['time', 'tid']], on=['time', 'tid'])
    # code review change 1: winners at K > 9 that were not 9 x MAD winners have no _win rows; compute their extras from
    # the saved processed windows (they lie within 3 s of a saved 9 x MAD detection, so the windows exist)
    have = set(zip(W.time, W.tid))
    miss = D[[(t, k) not in have for t, k in zip(D.time, D.tid)]]
    if len(miss):
        X = extras_from_windows(a.tag, miss, tpls)
        C.log(f'{len(miss)} K-final winners without 9 x MAD extras: {X[["time", "tid"]].drop_duplicates().shape[0]} computed from windows')
        W = pd.concat([W, X], ignore_index=True)
    D = D.merge(TI[['tid', 'id', 'group', 'epoch', 'grp', 'x', 'y', 'z', 'mag', 't']].rename(
        columns=dict(id='tpl_id', group='tgroup', epoch='tepoch', grp='tcat', x='tx', y='ty', z='tz', mag='tmag', t='tpl_time')),
        on='tid', how='left')
    # 5 relative location
    R = relloc(W, tpls)
    D = D.merge(R, on=['time', 'tid'], how='left')
    for k in ('x', 'y', 'z'):
        D[k] = D[f't{k}'] + D[f'd{k}'].fillna(0.0)
    D['loc_ok'] = D.dx.notna()
    D['far'] = np.sqrt(D.dx.fillna(0) ** 2 + D.dy.fillna(0) ** 2 + D.dz.fillna(0) ** 2) > 3.0
    # 3 labels
    cat = TP.comcat()
    cat_in = cat[TP.in_box(cat.x, cat.y, cat.z)]
    cat_out = cat[~TP.in_box(cat.x, cat.y, cat.z)]
    tv = D.time.values.astype('datetime64[ns]').astype(np.int64)
    co = np.sort(cat_out.t.values.astype('datetime64[ns]').astype(np.int64))
    D['outside_event'] = (np.searchsorted(co, tv + 5_000_000_000, 'right') - np.searchsorted(co, tv - 5_000_000_000, 'left')) > 0
    D['self'] = (D.time - D.tpl_time).abs().dt.total_seconds() <= 2.0
    ci = cat_in.sort_values('t').reset_index(drop=True)
    ct = ci.t.values.astype('datetime64[ns]').astype(np.int64)
    lo = np.searchsorted(ct, tv - 2_000_000_000, 'left')
    hi = np.searchsorted(ct, tv + 2_000_000_000, 'right')
    cid, cmag = [None] * len(D), np.full(len(D), np.nan)
    for i, (l, h) in enumerate(zip(lo, hi)):
        best = None
        for j in range(l, h):
            dd = np.sqrt((ci.x[j] - D.x.iloc[i]) ** 2 + (ci.y[j] - D.y.iloc[i]) ** 2)
            if dd <= 5 and (best is None or abs(ct[j] - tv[i]) < abs(ct[best] - tv[i])):
                best = j
        if best is not None:
            cid[i], cmag[i] = ci.id[best], ci.mag[best]
    D['cat_id'], D['cat_mag'] = cid, cmag
    # 4 flags
    F = flag_windows()
    for k in ('post_mainshock_24h', 'teleseism', 'regional'):
        D[k] = in_windows(D.time, F, k)
    nsd = Q.set_index('day').n_sta
    D['n_sta_day'] = D.day.map(nsd).values
    D['low_station_day'] = D.n_sta_day < NSTA_DAY
    # 6 magnitudes
    E = sens_table()
    LA = log_amp(W, tpls, E)
    D = D.merge(LA, on=['time', 'tid'], how='left')
    tmag0 = TI.set_index('tid').mag.astype(float).copy()
    comcat_scale = TI.set_index('tid').grp.isin(['ours', 'comcat', 'comcat_box'])     # code review O3

    def fit_c(anchor):
        cal = D[D.cat_id.notna() & ~D.self & D.tid.map(comcat_scale) & D.loga.notna() & (D.mag_q == 'ok')].copy()
        cal['tm'] = cal.tid.map(anchor)
        cal = cal[np.isfinite(cal.cat_mag.astype(float) - cal.tm.astype(float)) & np.isfinite(cal.loga)]
        if (~cal.post_mainshock_24h).sum() >= 30:              # avoid the clipped / overlapping first 24 h if possible
            cal = cal[~cal.post_mainshock_24h]
        if a.c is not None:
            return a.c, cal
        if len(cal) < 20:
            return 1.0, cal
        y, x = cal.cat_mag - cal.tm, cal.loga
        c_ = float(np.sum(x * y) / np.sum(x * x))
        for _ in range(3):                                    # robust: drop > 3 MAD residuals
            r = y - c_ * x
            k = np.abs(r - np.median(r)) <= 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            c_ = float(np.sum(x[k] * y[k]) / np.sum(x[k] * x[k]))
        return c_, cal

    def neighbour_mag(T, anchor, c_, maxd, nmax=5, exclude_self=True):
        """RMS-ratio magnitude of template T from catalogue-scale neighbours (post-production review change 1):
        M_T = median over neighbours U (<= maxd km, >= 4 shared windows) of M_U + c log10(median_w rms_T / rms_U)."""
        nb = sorted([U for U in tpls if comcat_scale[U['tid']] and not (exclude_self and U['tid'] == T['tid'])],
                    key=lambda U: (U['x'] - T['x']) ** 2 + (U['y'] - T['y']) ** 2 + (U['z'] - T['z']) ** 2)
        est = []
        for U in nb[:20]:
            if np.sqrt((U['x'] - T['x']) ** 2 + (U['y'] - T['y']) ** 2 + (U['z'] - T['z']) ** 2) > maxd or len(est) >= nmax:
                break
            lr = template_rms_ratio(T, U)
            if np.isfinite(lr) and np.isfinite(anchor[U['tid']]):
                est.append(anchor[U['tid']] + c_ * lr)
        return (float(np.median(est)), len(est)) if est else (np.nan, 0)

    c0, _ = fit_c(tmag0)
    # review change 3: catalogue anchors checked against their catalogue-scale neighbours; |d| > 0.3 -> neighbour estimate
    anchor = tmag0.copy()
    arow = []
    for T in tpls:
        if not comcat_scale[T['tid']]:
            continue
        est, nn = neighbour_mag(T, tmag0, c0, 6.0)
        d = tmag0[T['tid']] - est if np.isfinite(est) else np.nan
        rep = bool(np.isfinite(d) and abs(d) > 0.3)
        if rep:
            anchor[T['tid']] = est
        arow.append(dict(tid=T['tid'], id=T['id'], grp=T['grp'], cat_mag=tmag0[T['tid']], neighbour_mag=est, n_neighbours=nn,
                         d=d, replaced=rep))
    pd.DataFrame(arow).to_csv(f'{C.OUT}/{a.tag}_template_anchors.csv', index=False)
    c, cal = fit_c(anchor)
    tmag = anchor.copy()
    # review change 1: Mohanna (non-catalogue-scale) template magnitudes from RMS ratios to catalogue-scale neighbours
    for T in tpls:
        if comcat_scale[T['tid']]:
            continue
        tmag[T['tid']] = neighbour_mag(T, anchor, c, 3.0)[0]
    D['tmag_used'] = D.tid.map(tmag)
    D['mag_mf'] = D.tmag_used + c * D.loga
    json.dump(dict(c=c, c_before_anchor_fix=c0, n_cal=int(len(cal)),
                   resid_sd=float(np.std(cal.cat_mag - cal.tm - c * cal.loga)) if len(cal) else None,
                   anchors_replaced=int(sum(r['replaced'] for r in arow)), anchors_checked=len(arow),
                   mohanna_tpl_mag=int(np.isfinite(tmag[~comcat_scale]).sum()), mohanna_tpl=int((~comcat_scale).sum())),
              open(f'{C.OUT}/{a.tag}_magcal.json', 'w'), indent=1)
    C.log(f'magnitude slope c = {c:.3f} from {len(cal)} catalogued non-template detections')
    D['fault'] = (D.tgroup == 'box') & ~D.outside_event & ~D.far
    # amendment 1 item 4: quality tiers (fixed before results)
    nonpb = [f'cc_{c}' for c in C.CODES if C.KIND[c] != 'pb']
    if all(c in D for c in nonpb):
        n3 = (D[nonpb] >= S.CCSTA).sum(1)
    else:
        n3 = D.nnonpb
    hi = (D.ratio * S.K >= 12) & (D.nsta >= 6) & (n3 >= 3) & D.loc_ok & ~D.far & ~D.low_station_day  # review 3
    D['tier'] = np.where(hi, 'HIGH', np.where(D.nsta >= 5, 'MEDIUM', 'LOW'))
    # distance of the detection location to the nearest box template (footprint class)
    bx = TI[TI.group == 'box'][['x', 'y', 'z']].values
    P3 = D[['x', 'y', 'z']].values
    dmin = np.full(len(D), np.nan)
    for i0 in range(0, len(D), 2000):
        dmin[i0:i0 + 2000] = np.sqrt(((P3[i0:i0 + 2000, None, :] - bx[None]) ** 2).sum(2)).min(1)
    D['d_tpl_near'] = dmin
    D['footprint'] = pd.cut(D.d_tpl_near, [-1, 0.5, 1, 2, 1e9], labels=['<0.5', '0.5-1', '1-2', '>2'])
    # post-production review change 2: secondary-phase re-detections of a larger earlier event
    #   secondary     : 3-30 s after a ComCat event <= 150 km away with M >= the detection's
    #   secondary_own : 3-30 s after one of our detections (any group) >= 1 magnitude unit larger
    cc_ = cat.sort_values('t').reset_index(drop=True)
    ctv = cc_.t.values.astype('datetime64[ns]').astype(np.int64)
    tv = D.time.values.astype('datetime64[ns]').astype(np.int64)
    lo, hi = np.searchsorted(ctv, tv - 30_000_000_000, 'left'), np.searchsorted(ctv, tv - 3_000_000_000, 'right')
    sec = np.zeros(len(D), bool)
    dx, dy, dm = D.x.values, D.y.values, D.mag_mf.values
    for i in np.where(hi > lo)[0]:
        g = slice(lo[i], hi[i])
        dist = np.hypot(cc_.x.values[g] - dx[i], cc_.y.values[g] - dy[i])
        sec[i] = bool(((dist <= 150) & (cc_.mag.values[g] >= (dm[i] if np.isfinite(dm[i]) else -9))).any())
    D['secondary'] = sec
    o = np.argsort(tv)
    ts, ms = tv[o], dm[o]
    lo, hi = np.searchsorted(ts, tv - 30_000_000_000, 'left'), np.searchsorted(ts, tv - 3_000_000_000, 'right')
    so = np.zeros(len(D), bool)
    for i in np.where(hi > lo)[0]:
        if np.isfinite(dm[i]):
            so[i] = bool((ms[lo[i]:hi[i]] >= dm[i] + 1.0).any())
    D['secondary_own'] = so
    C.log(f'secondary-phase flags: ComCat parent {int(sec.sum())}, own parent {int(so.sum())}')
    D['flagged'] = D.post_mainshock_24h | D.teleseism | D.regional | D.low_station_day | D.secondary | D.secondary_own
    keep = ['time', 'day', 'tid', 'tpl_id', 'tgroup', 'tepoch', 'tcat', 'meancc', 'mad', 'thr', 'ratio', 'nwin', 'nsta',
            'nnonpb', 'x', 'y', 'z', 'tx', 'ty', 'tz', 'dx', 'dy', 'dz', 'dt0', 'ex', 'ey', 'ez', 'nloc', 'rms_lag', 'loc_ok', 'far',
            'loga', 'namp', 'mag_q', 'tmag', 'tmag_used', 'mag_mf', 'self', 'cat_id', 'cat_mag', 'outside_event', 'post_mainshock_24h',
            'teleseism', 'regional', 'n_sta_day', 'low_station_day', 'secondary', 'secondary_own', 'fault', 'flagged', 'tier',
            'd_tpl_near', 'footprint']
    keep += [c for c in D.columns if c.startswith('cc_')]
    D[keep].to_csv(f'{C.OUT}/{a.tag}_catalog.csv', index=False)
    # 7 recall of catalogued non-template events
    days = set(Q.day)
    tpl_ids = set(TI.id.astype(str))
    ev = cat_in[cat_in.t.dt.strftime('%Y-%m-%d').isin(days) & ~cat_in.id.isin(tpl_ids)
                & ~cat_in.id.str.replace('nc', '').isin(tpl_ids)].copy()
    got = set(D.cat_id.dropna())
    ev['found'] = ev.id.isin(got)
    ev['year'] = ev.t.dt.year
    ev['mbin'] = pd.cut(ev.mag, [-1, 1, 1.5, 2, 2.5, 3, 9])
    rc = ev.groupby(['year', 'mbin'], observed=True).found.agg(['size', 'mean']).reset_index()
    rc.to_csv(f'{C.OUT}/{a.tag}_recall.csv', index=False)
    C.log(f'recall of {len(ev)} catalogued non-template in-box events: {ev.found.mean():.2f}')
    C.log(f'fault catalogue: {D.fault.sum()} (unflagged {(D.fault & ~D.flagged).sum()}); guard-won {(D.tgroup == "guard").sum()}, '
          f'outside_event {D.outside_event.sum()}, far {D.far.sum()}, self {D.self.sum()}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Independent review checks of the Ferndale MF post-production (plans/ferndale_fault_mf_code_review.md, section
'Post-production review', 2026-12-05).  Read-only: reads data/sci/ferndale_mf/*, BASE/scan/prod, BASE/windows, the
pipeline's own pickles; prints only.
  counts   catalogue counts, tiers re-derived from the columns (amendment 1 + loc_ok), flags
  moh      Mohanna leave-out recall per day (production, K final) with stations of the day; pilot days vs the rest; 24 h
  assoc    precision against Mohanna's full phase-association catalogue (35 k events) instead of the relocated subset
  gr       yearly counts vs ComCat in the box by magnitude (G-R consistency), ComCat-match fraction of our M >= 2
  nulltier production shifted-CC null detections by tier proxy, overall and on the Mohanna days
  coda     inter-detection times: fraction within 3-30 s after another detection vs a Poisson expectation
  busy     the most productive templates: per-year counts, ComCat match, magnitudes, LFE (Shelly v2) coincidence
  snr      waveform SNR from the saved processed windows (template windows vs pre-P noise) for random samples of
           classes, and the same at a time-shifted (noise) position
  injoff   off-template injections: days used, donor / remaining-template waveform similarity (leakage via
           near-duplicate templates beyond r km)
  calib    magnitude calibration: residual vs ComCat per year and per station count
  rates    cluster x template-group annual rates with a common magnitude cut, per 100 usable days
  cont     KMR.HHN CC step at 2025-09-17 against random-date steps of the same channel
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_mfpostreview.py <what>
"""
import glob
import json
import os
import pickle      # only the pipeline's own cache files (BASE/*.pkl)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402

PROD = f'{C.BASE}/scan/prod'
WIN = f'{C.BASE}/windows'
KF = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
MOHW = (pd.Timestamp('2022-12-20'), pd.Timestamp('2023-01-21'))
M64 = pd.Timestamp('2022-12-20 10:34:24')


def cat():
    return pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)


def tpls():
    return pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))


def tinfo():
    return pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tpls()]).set_index('tid')


def near(t, ref, win):
    """True where some ref time lies within +-win s of t (int64 ns arrays)."""
    ref = np.sort(ref)
    return (np.searchsorted(ref, t + int(win * 1e9), 'right') - np.searchsorted(ref, t - int(win * 1e9), 'left')) > 0


def ns(x):
    return pd.to_datetime(x).values.astype('datetime64[ns]').astype(np.int64)


def counts():
    D = cat()
    nonpb = [f'cc_{c}' for c in C.CODES if C.KIND[c] != 'pb']
    n3 = (D[nonpb] >= S.CCSTA).sum(1)
    hi = (D.ratio * S.K >= 12 - 1e-9) & (D.nsta >= 6) & (n3 >= 3) & D.loc_ok & ~D.far & ~D.low_station_day
    tier = np.where(hi, 'HIGH', np.where(D.nsta >= 5, 'MEDIUM', 'LOW'))
    print('total', len(D), 'guard-won', int((D.tgroup == 'guard').sum()), 'fault', int(D.fault.sum()),
          'unflagged fault', int((D.fault & ~D.flagged).sum()))
    print('tier re-derived == stored:', bool((tier == D.tier).all()), '; mismatches', int((tier != D.tier).sum()))
    print('rule check: ratio*9 >= 9.5 all:', bool((D.ratio * S.K >= KF - 1e-9).all()), '; nsta>=4 all:', bool((D.nsta >= 4).all()),
          '; nnonpb>=2 all:', bool((D.nnonpb >= 2).all()))
    fz = D.fault == ((D.tgroup == 'box') & ~D.outside_event & ~D.far)
    print('fault definition consistent:', bool(fz.all()), '; flagged definition consistent:',
          bool((D.flagged == (D.post_mainshock_24h | D.teleseism | D.regional | D.low_station_day)).all()))
    U = D[D.fault & ~D.flagged]
    print('unflagged by tier', U.tier.value_counts().to_dict(), '; MEDIUM with ratio*9>=12 & nsta>=6 & n3>=3 but no location:',
          int(((U.tier == 'MEDIUM') & ~U.loc_ok & (U.ratio * 9 >= 12) & (U.nsta >= 6)).sum()))
    print('fault not-flagged but far/outside: none by definition; far (all):', int(D.far.sum()), 'outside_event:', int(D.outside_event.sum()))
    # flag windows: which mainshocks, how much time is flagged
    import sci_fd_mf_post as P
    F = P.flag_windows()
    big = F[F.kind == 'post_mainshock_24h']
    print('post_mainshock_24h windows start:', [str(t)[:16] for t in big.t0])
    tot = (C.T1 - C.T0).total_seconds()
    for k in ('teleseism', 'regional'):
        f = F[F.kind == k].sort_values('t0')
        # union length
        s, e, L = None, None, 0.0
        for a, b in zip(f.t0, f.t1):
            if s is None or a > e:
                if s is not None:
                    L += (e - s).total_seconds()
                s, e = a, b
            else:
                e = max(e, b)
        if s is not None:
            L += (e - s).total_seconds()
        print(f'{k}: {len(f)} windows, flagged time fraction {L / tot:.3f}; fault detections flagged {int((D.fault & D[k]).sum())}')
    print('fault-detection fraction flagged teleseism', round(float(D[D.fault].teleseism.mean()), 4))
    print('low_station_day days per year (scan qc):')
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv')
    print(Q.assign(y=Q.day.str[:4], low=Q.n_sta < 10).groupby('y').low.sum().to_dict())


def moh():
    import sci_fd_mf_validate as V
    TI = tinfo()
    moh = set(TI.index[TI.grp == 'mohanna_reloc'])
    B = V.bench_sets()['mohanna_ferndale']
    rem = [T for T in tpls() if T['tid'] not in moh]
    B = B[V.not_template_event(B.t, V.template_times(rem))].reset_index(drop=True)
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv').set_index('day')
    res = {}
    for mode, ex in (('all', None), ('nomoh', moh)):
        D = V.dets_at_k('prod', exclude_tids=ex)
        D = D[(D.time >= MOHW[0] - pd.Timedelta(days=1)) & (D.time < MOHW[1] + pd.Timedelta(days=1))]
        D = D[D.tid.map(TI.group) == 'box'].copy()
        D['x'], D['y'] = D.tid.map(TI.x), D.tid.map(TI.y)
        m, _ = V.match(B, D)
        res[mode] = m >= 0
    B['all'], B['nomoh'] = res['all'], res['nomoh']
    B['day'] = B.t.dt.strftime('%Y-%m-%d')
    B['first24'] = B.t <= M64 + pd.Timedelta(hours=24)
    g = B.groupby('day').agg(n=('nomoh', 'size'), rec_nomoh=('nomoh', 'mean'), rec_all=('all', 'mean'))
    g['n_sta'] = Q.n_sta.reindex(g.index).values
    g['stations'] = Q.stations.reindex(g.index).values
    print(g.round(3).drop(columns='stations').to_string())
    pil = ['2022-12-20', '2022-12-21', '2022-12-28']
    for lab, sel in (('pilot days', B.day.isin(pil)), ('other days', ~B.day.isin(pil)), ('first 24 h', B.first24),
                     ('after 24 h', ~B.first24), ('after 24 h, pilot days', ~B.first24 & B.day.isin(pil)),
                     ('after 24 h, other days', ~B.first24 & ~B.day.isin(pil)), ('all', B.first24 | ~B.first24)):
        print(f'{lab}: n {int(sel.sum())}  no-Mohanna recall {B.nomoh[sel].mean():.3f}  all-template {B["all"][sel].mean():.3f}')
    # station sets of the window
    print('station sets:', Q.loc[[d for d in sorted(set(B.day)) if d in Q.index], 'stations'].value_counts().to_dict())
    # recall vs n_sta (days)
    B['n_sta'] = B.day.map(Q.n_sta)
    print('recall by n_sta of the day:', B[~B.first24].groupby('n_sta').nomoh.agg(['size', 'mean']).round(3).to_dict('index'))
    # recall vs Mohanna magnitude (Magnitude/hypoDD.pha) if available
    fn = f'{V.MO}/Ferndale/Magnitude/hypoDD.pha'
    rows = []
    for ln in open(fn):
        if ln.startswith('#'):
            p = ln.split()
            t = pd.Timestamp(f'{p[1]}-{int(p[2]):02d}-{int(p[3]):02d} {int(p[4]):02d}:{int(p[5]):02d}:00') + pd.to_timedelta(float(p[6]), 's')
            rows.append((t, float(p[10])))
    Mg = pd.DataFrame(rows, columns=['t', 'mag']).sort_values('t')
    j = np.searchsorted(ns(Mg.t), ns(B.t))
    j = np.clip(j, 1, len(Mg) - 1)
    a, b = ns(Mg.t)[j - 1], ns(Mg.t)[j]
    bt = ns(B.t)
    k = np.where(np.abs(a - bt) <= np.abs(b - bt), j - 1, j)
    ok = np.abs(ns(Mg.t)[k] - bt) <= 0.5e9
    B['mag'] = np.where(ok, Mg.mag.values[k], np.nan)
    print('Mohanna magnitudes matched', int(ok.sum()), 'of', len(B))
    B['mbin'] = pd.cut(B.mag, [-2, 0, 0.5, 1, 1.5, 2, 9])
    print('no-Mohanna recall by Mohanna M, after 24 h, pilot vs other days:')
    x = B[~B.first24].assign(pil=B.day.isin(pil)).groupby(['pil', 'mbin'], observed=True).nomoh.agg(['size', 'mean']).round(3)
    print(x.to_string())


def assoc():
    """our unflagged box detections on the Mohanna days matched (+-2 s, any location within 30 km of the box centre) to
    Mohanna's full associated catalogue vs the relocated subset."""
    import sci_fd_mf_validate as V
    D = cat()
    D = D[(D.time >= MOHW[0]) & (D.time < MOHW[1]) & D.fault & ~D.flagged].copy()
    rows = []
    for f in sorted(glob.glob(f'{V.MO}/Ferndale/Phase_association/*.catalog_sel.txt')):
        for ln in open(f):
            p = ln.split()
            if len(p) < 10:
                continue
            t = pd.Timestamp(f'{p[1]}-{p[2]}-{p[3]} {p[4]}')
            rows.append((t, float(p[7]), float(p[8]), float(p[9])))
    A = pd.DataFrame(rows, columns=['t', 'lat', 'lon', 'depth'])
    xy, _ = C.fault_frame()
    A['x'], A['y'] = xy(A.lat.values, A.lon.values)
    print('Mohanna associated events', len(A), '; within the box x/y (any depth)',
          int(((A.x.between(-15, 50)) & (A.y.between(-12, 8))).sum()))
    G = V.bench_sets()['mohanna_ferndale']
    tD = ns(D.time)
    nearA = near(tD, ns(A.t), 2.0)
    nearAb = near(tD, ns(A[(A.x.between(-25, 60)) & (A.y.between(-22, 18))].t), 2.0)
    nearG = near(tD, ns(G.t), 2.0)
    print(f'our unflagged fault detections {len(D)}: within 2 s of a relocated (GrowClust, box) event {nearG.mean():.3f}; '
          f'of any associated event {nearA.mean():.3f}; of an associated event within 10 km of the box {nearAb.mean():.3f}')
    for t in ('HIGH', 'MEDIUM', 'LOW'):
        s = (D.tier == t).values
        print(f'  {t}: n {s.sum()}  GrowClust {nearG[s].mean():.3f}  associated(near box) {nearAb[s].mean():.3f}')
    D['mb'] = pd.cut(D.mag_mf, [-3, 0, 0.5, 1, 1.5, 2, 9])
    print('by our magnitude:', pd.DataFrame(dict(mb=D.mb, g=nearG, a=nearAb)).groupby('mb', observed=True).agg(['size', 'mean']).round(3).to_dict())
    # Liu
    L = V.bench_sets()['liu_s1']
    D2 = cat()
    D2 = D2[(D2.time >= L.t.min().floor('D')) & (D2.time < L.t.max().ceil('D')) & D2.fault & ~D2.flagged]
    s = near(ns(D2.time), ns(L.t), 2.0)
    D2 = D2.assign(m=s, mb=pd.cut(D2.mag_mf, [-3, 0, 0.5, 1, 1.5, 2, 9]))
    print('Liu window: ours', len(D2), 'matched', round(s.mean(), 3), D2.groupby('mb', observed=True).m.agg(['size', 'mean']).round(3).to_dict())


def gr():
    import sci_fd_mf_templates as TP
    D = cat()
    U = D[D.fault & ~D.flagged]
    cc = TP.comcat()
    cc = cc[TP.in_box(cc.x, cc.y, cc.z)]
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv')
    usable = set(Q[Q.n_sta >= 10].day)
    cc = cc[cc.t.dt.strftime('%Y-%m-%d').isin(usable)]
    rows = []
    for y in range(2014, 2027):
        u, c = U[U.time.dt.year == y], cc[cc.t.dt.year == y]
        rows.append(dict(year=y, ours_all=len(u), ours_M1=int((u.mag_mf >= 1).sum()), ours_M15=int((u.mag_mf >= 1.5).sum()),
                         ours_M2=int((u.mag_mf >= 2).sum()), comcat_M1=int((c.mag >= 1).sum()), comcat_M15=int((c.mag >= 1.5).sum()),
                         comcat_M2=int((c.mag >= 2).sum()), mag_nan=int(u.mag_mf.isna().sum())))
    R = pd.DataFrame(rows)
    print(R.to_string())
    u2 = U[U.mag_mf >= 2]
    print('our M>=2 unflagged matched to a ComCat in-box event:', round(float(u2.cat_id.notna().mean()), 3), 'n', len(u2))
    u2 = U[(U.mag_mf >= 1.5) & (U.mag_mf < 2)]
    print('our 1.5<=M<2 matched:', round(float(u2.cat_id.notna().mean()), 3), 'n', len(u2))
    # b-value (Aki, above Mc 0.6) of ours per period
    for lab, s in (('2014-2021', U.time.dt.year <= 2021), ('2022-2023', U.time.dt.year.between(2022, 2023)), ('2024-2026', U.time.dt.year >= 2024)):
        m = U[s].mag_mf.dropna()
        m = m[m >= 0.6]
        print(f'{lab}: n(M>=0.6) {len(m)}  b(Aki, dM 0) {np.log10(np.e) / (m.mean() - 0.6):.2f}')


def nulltier():
    TI = tinfo()
    grp = TI.group.to_dict()
    nonpb = [f'cc_{c}' for c in C.CODES if C.KIND[c] != 'pb']
    rows = []
    ndays = 0
    for f in sorted(glob.glob(f'{PROD}/*_nullcand.parquet')):
        x = pd.read_parquet(f)
        if np.isfinite(np.load(f.replace('_nullcand.parquet', '_nullmad.npy'))[:, 0]).any():
            ndays += 1
        if not len(x) or 'is_det' not in x:
            continue
        x = x[x.is_det & (x.ratio * S.K >= KF - 1e-9)]
        if not len(x):
            continue
        x = S.dedupe_fast(x, S.DEDUP)
        x = x[x.tid.map(grp) == 'box']
        if len(x):
            n3 = (x[[c for c in nonpb if c in x]] >= S.CCSTA).sum(1)
            x = x.assign(day=os.path.basename(f)[:10], n3=n3)
            rows.append(x[['time', 'day', 'tid', 'ratio', 'nsta', 'n3', 'nwin']])
    N = pd.concat(rows, ignore_index=True)
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv').set_index('day')
    N['n_sta_day'] = N.day.map(Q.n_sta)
    N['tier'] = np.where((N.ratio * 9 >= 12) & (N.nsta >= 6) & (N.n3 >= 3) & (N.n_sta_day >= 10), 'HIGH*',
                         np.where(N.nsta >= 5, 'MEDIUM', 'LOW'))
    D = cat()
    U = D[D.fault & ~D.flagged]
    usable = N.n_sta_day >= 10
    print(f'null days {ndays}; null box detections at K {KF}: {len(N)} (on usable days {int(usable.sum())})')
    for t in ('HIGH*', 'MEDIUM', 'LOW'):
        nr = int(((N.tier == t) & usable).sum())
        rr = int((U.tier == t.strip('*')).sum())
        print(f'  {t}: null {nr}  real unflagged {rr}  null/real {nr / max(rr, 1):.4f}')
    mw = N.time.between(MOHW[0], MOHW[1])
    um = U.time.between(MOHW[0], MOHW[1])
    print('Mohanna window: null', int(mw.sum()), 'real unflagged', int(um.sum()), '; by tier null',
          N[mw].tier.value_counts().to_dict(), 'real', U[um].tier.value_counts().to_dict())
    print('null per year', N.groupby(N.time.dt.year).size().to_dict())
    print('null top templates', N.tid.value_counts().head(8).to_dict())


def coda():
    D = cat()
    U = D[D.fault & ~D.flagged].sort_values('time').reset_index(drop=True)
    t = ns(U.time) / 1e9
    dtp = np.r_[np.inf, np.diff(t)]
    for lab, s in (('all', np.ones(len(U), bool)), ('Mohanna window', U.time.between(MOHW[0], MOHW[1]).values),
                   ('2016-2019', U.time.dt.year.between(2016, 2019).values)):
        tt = t[s]
        d = np.r_[np.inf, np.diff(tt)]
        # Poisson expectation with the local (1-h) rate
        hr = pd.Series(1, index=pd.to_datetime(tt, unit='s')).resample('1h').size()
        lam = hr.reindex(pd.to_datetime(tt, unit='s').floor('1h')).values / 3600.0
        p_exp = 1 - np.exp(-lam * 27) - (1 - np.exp(-lam * 3)) * 0       # P(prev within 3..30 s) ~ exp(-3l)-exp(-30l)
        p_exp = np.exp(-lam * 3) - np.exp(-lam * 30)
        obs = (d > 3) & (d <= 30)
        print(f'{lab}: n {s.sum()}  observed fraction with previous detection 3-30 s earlier {obs.mean():.3f}  '
              f'Poisson (local hourly rate) {np.mean(p_exp):.3f}')
    # same template re-triggering: previous detection of the SAME template within 30 s
    U['dt_same'] = U.groupby('tid').time.diff().dt.total_seconds()
    print('same-template re-trigger within 4-30 s:', int(U.dt_same.between(4, 30).sum()), 'of', len(U))


def busy():
    D = cat()
    U = D[D.fault & ~D.flagged]
    top = U.tid.value_counts().head(10)
    L = pd.read_csv(f'{C.ROOT}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv')
    L.columns = [c.strip('%') for c in L.columns]
    L['t'] = pd.to_datetime(dict(year=L.year, month=L.month, day=L.day, hour=L.hr, minute=L['min'])) + pd.to_timedelta(L.sec, 's')
    lt = ns(L.t)
    xy, _ = C.fault_frame()
    FL = pd.read_csv(f'{C.ROOT}/data/families/shelly_family_locations.csv')
    FL['x'], FL['y'] = xy(FL.lat.values, FL.lon.values)
    print('Shelly LFE families in fault coordinates: x', FL.x.round(0).min(), '..', FL.x.round(0).max(), ' y', FL.y.round(0).min(),
          '..', FL.y.round(0).max(), ' depth', FL.depth_km.min().round(0), '..', FL.depth_km.max().round(0))
    allt = ns(U.time)
    base = near(allt, lt, 5.0).mean()
    print(f'all unflagged detections within +-5 s of a Shelly LFE: {base:.3f}')
    for tid, n in top.items():
        g = U[U.tid == tid]
        yr = g.groupby(g.time.dt.year).size()
        print(f'tid {tid} n {n}  tpl x {g.tx.iloc[0]:.1f} y {g.ty.iloc[0]:.1f} z {g.tz.iloc[0]:.1f} M_tpl {g.tmag.iloc[0]}  '
              f'ComCat-matched {g.cat_id.notna().mean():.3f}  median M {g.mag_mf.median():.2f}  HIGH {(g.tier == "HIGH").mean():.2f}  '
              f'LFE+-5s {near(ns(g.time), lt, 5.0).mean():.3f}  ratio median {(g.ratio * 9).median():.1f}  per year {yr.to_dict()}')
    # do the busy templates' detections cluster in time (bursts) or run steadily
    for tid in top.index[:3]:
        g = U[U.tid == tid].sort_values('time')
        d = g.time.diff().dt.total_seconds().dropna()
        print(f'tid {tid}: inter-detection time median {d.median() / 3600:.1f} h, fraction < 1 h {np.mean(d < 3600):.2f}, '
              f'max detections in one day {g.time.dt.date.value_counts().max()}')


def _proc(day):
    fn = f'{WIN}/{day[:4]}/{day}_proc.npz'
    return np.load(fn) if os.path.exists(fn) else None


def snr_one(z, t, T, shift=0.0):
    """median over the template windows of log10(rms(window) / rms(noise)) with noise = 10 s ending 1 s before the
    template's earliest window on that channel; also the number of stations with window SNR >= 2."""
    tv = pd.Timestamp(t).value + int(shift * 1e9)
    t0, nseg = z['seg_t0'], z['seg_n']
    k = int(np.searchsorted(t0, tv, 'right') - 1)
    if k < 0:
        return np.nan, 0
    first = {}
    for w in T['windows']:
        first[w['cid']] = min(first.get(w['cid'], 99), w['w0'])
    vals, sta = [], {}
    for w in T['windows']:
        key = f'{k}|{w["cid"]}'
        if key not in z.files:
            continue
        x, ok = z[key], z[key + '|ok']
        i0 = int(round((tv - t0[k]) / 1e9 * S.SR + w['w0'] * S.SR))
        j1 = int(round((tv - t0[k]) / 1e9 * S.SR + (first[w['cid']] - 1.0) * S.SR))
        j0 = j1 - int(10 * S.SR)
        if j0 < 0 or i0 + w['n'] > nseg[k] or not ok[j0:i0 + w['n']].all():
            continue
        rn = np.sqrt(np.mean(x[j0:j1].astype(float) ** 2))
        rs = np.sqrt(np.mean(x[i0:i0 + w['n']].astype(float) ** 2))
        if rn > 0:
            v = np.log10(rs / rn)
            vals.append(v)
            sta[w['code']] = max(sta.get(w['code'], -9), v)
    if not vals:
        return np.nan, 0
    return float(np.median(vals)), int(sum(v >= np.log10(2) for v in sta.values()))


def snr():
    import sci_fd_mf_validate as V
    D = cat()
    U = D[D.fault & ~D.flagged].copy()
    tp = tpls()
    rng = np.random.default_rng(5)
    G = V.bench_sets()['mohanna_ferndale']
    U['g'] = near(ns(U.time), ns(G.t), 2.0)
    after = (U.time > M64 + pd.Timedelta(hours=24)) & (U.time < MOHW[1])
    classes = {
        'ComCat-matched (all years)': U[U.cat_id.notna() & ~U.self],
        'Mohanna window, matched GrowClust': U[after & U.g],
        'Mohanna window, unmatched': U[after & ~U.g],
        'quiet 2016-2019, HIGH': U[U.time.dt.year.between(2016, 2019) & (U.tier == 'HIGH')],
        'quiet 2016-2019, MEDIUM': U[U.time.dt.year.between(2016, 2019) & (U.tier == 'MEDIUM')],
        'quiet 2016-2019, LOW': U[U.time.dt.year.between(2016, 2019) & (U.tier == 'LOW')],
        'tid 119': U[U.tid == 119], 'tid 235': U[U.tid == 235], 'tid 14': U[U.tid == 14],
    }
    out = []
    for lab, g in classes.items():
        g = g.sample(min(150, len(g)), random_state=1) if len(g) else g
        for r in g.itertuples():
            z = _proc(r.day if isinstance(r.day, str) else pd.Timestamp(r.time).strftime('%Y-%m-%d'))
            if z is None:
                continue
            a, na = snr_one(z, r.time, tp[int(r.tid)])
            b, nb = snr_one(z, r.time, tp[int(r.tid)], shift=-15.0)
            out.append(dict(cls=lab, snr=a, nsta2=na, snr_shift=b, nsta2_shift=nb, mag=r.mag_mf))
    O = pd.DataFrame(out)
    thr = np.nanpercentile(O.snr_shift, 95)
    print(f'95th percentile of the time-shifted (-15 s) median log10 SNR: {thr:.3f}')
    s = O.groupby('cls', sort=False).agg(n=('snr', 'size'), med_logsnr=('snr', 'median'), frac_above_noise95=('snr', lambda v: np.mean(v > thr)),
                                        med_nsta_snr2=('nsta2', 'median'), shift_med=('snr_shift', 'median'), med_mag=('mag', 'median'))
    print(s.round(3).to_string())
    O.to_csv('/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/snr_samples.csv', index=False)


def injoff():
    I = pd.read_csv(f'{C.OUT}/inject_off.csv', parse_dates=['day', 't'])
    print('rows', len(I), 'days', I.day.nunique(), 'years', I.day.dt.year.value_counts().sort_index().to_dict())
    dn = pickle.load(open(f'{C.BASE}/inject_donors.pkl', 'rb'))
    R = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_hypodd/run_combined_cc_v4_w03_d400_600/reloc.csv')
    R['t'] = pd.to_datetime(dict(year=R.yr, month=R.mo, day=R.dy, hour=R.hr, minute=R.mi)) + pd.to_timedelta(R.sc, 's')
    dt = dict(zip(R.id.astype(str), R.t))
    own = [(r.day.normalize() == dt.get(str(r.donor), pd.NaT).normalize()) for r in I[I.r_excl == 0].itertuples()]
    print('injections on the donor\'s own origin day:', int(np.sum(own)))
    tp = tpls()
    box = [T for T in tp if T['group'] == 'box']
    bx = np.array([[T['x'], T['y'], T['z']] for T in box])
    rows = []
    for d in dn:
        dd = np.sqrt(((bx - np.array([d['x'], d['y'], d['z']])) ** 2).sum(1))
        for i in np.where(dd <= 3.0)[0]:
            T = box[i]
            ccl = []
            for w in T['windows']:
                if w['cid'] not in d['wf']:
                    continue
                x = d['wf'][w['cid']].astype(float)
                i0 = int(round((d['off'] + w['w0']) * S.SR))
                if i0 - 40 < 0 or i0 + w['n'] + 40 > len(x):
                    continue
                seg = x[i0 - 40:i0 + w['n'] + 40]
                t = w['tpl'].astype(float)
                c = np.correlate(seg, t, 'valid')
                n2 = np.sqrt(np.convolve(seg ** 2, np.ones(w['n']), 'valid') - np.convolve(seg, np.ones(w['n']), 'valid') ** 2 / w['n'])
                ccl.append(c / np.maximum(n2, 1e-12))
            if len(ccl) < 6:
                continue
            m = np.mean(ccl, 0)
            rows.append(dict(donor=d['id'], tid=T['tid'], dist=dd[i], sim=float(m.max()), lag=(int(np.argmax(m)) - 40) / S.SR))
    P = pd.DataFrame(rows)
    print('donor-template pairs within 3 km', len(P), '; noise-free mean CC (common lag +-2 s) by distance:')
    print(P.groupby(pd.cut(P.dist, [0, 0.25, 0.5, 1, 2, 3])).sim.describe()[['count', '25%', '50%', '75%', 'max']].round(2).to_string())
    for thr in (0.6, 0.7):
        x = P[(P.dist > 1) & (P.sim >= thr)]
        print(f'donors with a template at > 1 km and noise-free CC >= {thr}: {x.donor.nunique()} of {P.donor.nunique()}')
    # join with found at r_excl = 1, 2: does recovery at 1-2 km come from high-similarity remaining templates?
    best = {}
    for r in (1.0, 2.0):
        q = P[P.dist > r].groupby('donor').sim.max()
        best[r] = q
    I['donor'] = I.donor.astype(str)
    J = I[(I.r_excl.isin([1.0, 2.0])) & (I.m_target > 1) & I.d_nearest.between(1, 2)].copy()
    J['best_sim'] = [best[r].get(dnr, np.nan) for r, dnr in zip(J.r_excl, J.donor)]
    J['simcls'] = pd.cut(J.best_sim, [-1, 0.3, 0.5, 0.7, 1])
    print('M>1 injections with nearest remaining template at 1-2 km: found by best remaining-template similarity:')
    print(J.groupby('simcls', observed=True).found.agg(['size', 'mean']).round(3).to_string())
    print('found 1-2 km M>1 overall', round(J.found.mean(), 3), 'n', len(J))
    # same for r = 0 (nearest within 0.25 km): reference
    # location-error check: pairs with sim >= 0.8 (merge-level duplicates) and their distance
    hd = P[P.sim >= 0.8]
    print('pairs with noise-free CC >= 0.8: n', len(hd), 'distance quartiles', np.percentile(hd.dist, [25, 50, 75, 100]).round(2) if len(hd) else '')


def calib():
    D = cat()
    TI = tinfo()
    cs = TI.grp.isin(['ours', 'comcat', 'comcat_box'])
    x = D[D.cat_id.notna() & ~D.self & D.tid.map(cs) & D.mag_mf.notna() & D.fault]
    x = x.assign(res=x.mag_mf - x.cat_mag)
    print('catalogued non-self detections with mag_mf:', len(x), '; residual mag_mf - ComCat median by year:')
    print(x.groupby(x.time.dt.year).res.agg(['size', 'median', 'std']).round(2).to_string())
    print('by n_sta_day:', x.groupby('n_sta_day').res.agg(['size', 'median']).round(2).to_dict('index'))
    print('by ComCat M:', x.groupby(pd.cut(x.cat_mag, [0, 1.5, 2, 2.5, 3, 5])).res.agg(['size', 'median']).round(2).to_dict('index'))
    print('post 24 h flagged share of calibration-type rows:', round(float(x.post_mainshock_24h.mean()), 3))
    mj = json.load(open(f'{C.OUT}/prod_magcal.json'))
    print('magcal', mj)
    print('mag_mf NaN fraction unflagged fault:', round(float(D[D.fault & ~D.flagged].mag_mf.isna().mean()), 3),
          '; Mohanna-template detections with NaN tmag:', int(D[D.fault & D.tmag_used.isna()].shape[0]))


def rates():
    import sci_fd_mf_rates as RT
    D = cat()
    _, ll = C.fault_frame()
    lat, lon = ll(D.x.values, D.y.values)
    D['lat'], D['lon'] = lat, lon
    x, y, z = D.x, D.y, D.z
    cl = {'fortuna': x.between(22, 34) & (y.abs() <= 4) & z.between(10, 30),
          'interseismic': RT.in_patch_xy(D.lat, D.lon, D.z) & (y < -4),
          'east_end': (x > 34) & (y.abs() <= 6) & z.between(10, 30),
          'm64_rupture': x.between(-10, 22) & (y.abs() <= 3) & z.between(12, 28)}
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv')
    Q['y'] = Q.day.str[:4].astype(int)
    usable = Q[Q.n_sta >= 10].groupby('y').size()
    use12 = Q[Q.n_sta >= 12].groupby('y').size()
    print('usable days (>=10 stations) per year', usable.to_dict())
    print('days with >=12 stations per year', use12.to_dict())
    U = D[D.fault & ~D.flagged]
    for mc in (None, 1.0, 1.3):
        print(f'\n=== per 100 usable days, M cut {mc} (all tiers; unflagged fault; NaN magnitudes excluded when cut) ===')
        rows = []
        for name, m in cl.items():
            g = U[m[U.index]]
            if mc is not None:
                g = g[g.mag_mf >= mc]
            for ep in ('pre', 'post'):
                h = g[g.tepoch == ep]
                cnt = h.groupby(h.time.dt.year).size().reindex(range(2014, 2027), fill_value=0)
                rows.append(pd.Series((100 * cnt / usable.reindex(range(2014, 2027))).round(1), name=f'{name}/{ep}'))
        print(pd.DataFrame(rows).to_string())
    # restricted to days with >= 12 stations (comparable network), M >= 1.0
    print('\n=== M >= 1.0, days with >= 12 stations only, per 100 such days ===')
    d12 = set(Q[Q.n_sta >= 12].day)
    rows = []
    for name, m in cl.items():
        g = U[m[U.index] & U.day.isin(d12) & (U.mag_mf >= 1.0)]
        for ep in ('pre', 'post'):
            h = g[g.tepoch == ep]
            cnt = h.groupby(h.time.dt.year).size().reindex(range(2014, 2027), fill_value=0)
            rows.append(pd.Series((100 * cnt / use12.reindex(range(2014, 2027))).round(1), name=f'{name}/{ep}'))
    print(pd.DataFrame(rows).to_string())


def cont():
    """median per-template CC step of NC.KMR.HHN (and HHE, HHZ) at the change vs at random dates (random-date null test)."""
    code = 'NC.KMR'
    W = []
    for f in sorted(glob.glob(f'{PROD}/202[3-6]-*_win.parquet')):
        if os.path.getsize(f) == 0:
            continue
        w = pd.read_parquet(f)
        if len(w) and 'cid' in w:
            W.append(w.loc[w.cid.str.startswith(code + '.'), ['time', 'tid', 'cid', 'cc0']])
    W = pd.concat(W, ignore_index=True)
    W['time'] = pd.to_datetime(W.time)

    def step(cid, t):
        h = W[(W.cid == cid) & (W.time >= t - pd.Timedelta(days=60)) & (W.time < t + pd.Timedelta(days=60))]
        st = []
        for tid, q in h.groupby('tid'):
            b, a = q[q.time < t].cc0, q[q.time >= t].cc0
            if len(b) >= 3 and len(a) >= 3:
                st.append(a.median() - b.median())
        return (float(np.median(st)) if st else np.nan), len(st)
    tc = pd.Timestamp('2025-09-17 23:18')
    rng = np.random.default_rng(3)
    dates = pd.to_datetime(rng.integers(pd.Timestamp('2023-03-01').value, pd.Timestamp('2025-07-01').value, 40))
    for ch in ('HHN', 'HHE', 'HHZ'):
        cid = f'{code}.{ch}'
        s0, n0 = step(cid, tc)
        rs = [step(cid, d) for d in dates]
        rv = np.array([r[0] for r in rs if r[1] >= 8])
        print(f'{cid}: step at change {s0:.3f} (n_tpl {n0}); random dates (n_tpl >= 8): n {len(rv)}, |step| 95th pct '
              f'{np.nanpercentile(np.abs(rv), 95):.3f}, fraction with step <= {s0:.3f}: {np.mean(rv <= s0):.3f}')
    E = pd.read_csv(f'{C.OUT}/station_epochs.csv')
    print(E[E.code == code][['chan', 'loc', 'start', 'end', 'sensor', 'azimuth', 'dip']].tail(9).to_string())
    # after the change: how often is KMR.HHN the only window above 0.3 at KMR (station value depends on it)?
    D = cat()
    a = D[(D.time >= tc) & D.fault]
    print('fault detections after the change', len(a), '; low_station_day share', round(float(a.low_station_day.mean()), 3))




def big():
    """our M >= 2 unflagged fault detections without a ComCat in-box match: by template, period, location; and the
    busy templates' relative locations."""
    import sci_fd_mf_templates as TP
    D = cat()
    U = D[D.fault & ~D.flagged]
    u = U[(U.mag_mf >= 2)]
    um = u[u.cat_id.isna()]
    print('M>=2:', len(u), 'unmatched', len(um), '; unmatched by year', um.groupby(um.time.dt.year).size().to_dict())
    print('unmatched M>=2 top templates', um.tid.value_counts().head(10).to_dict())
    print('unmatched M>=2 tier', um.tier.value_counts().to_dict(), 'mag_q', um.mag_q.value_counts().to_dict(),
          'tcat', um.tcat.value_counts().to_dict())
    cc = TP.comcat()
    t_any = ns(cc.t)
    for w in (5, 10, 30):
        print(f'  unmatched M>=2 within +-{w} s of ANY ComCat event: {near(ns(um.time), t_any, w).mean():.3f}')
    # magnitude of the ComCat event near them (any location) and its distance
    for tid in (235, 274, 119, 478, 14):
        g = U[U.tid == tid]
        print(f'tid {tid}: n {len(g)} loc_ok {g.loc_ok.mean():.2f} median dx/dy/dz {g.dx.median():.2f}/{g.dy.median():.2f}/{g.dz.median():.2f} '
              f'IQR dy {g.dy.quantile(.25):.2f}..{g.dy.quantile(.75):.2f}  M>=1.5 {(g.mag_mf >= 1.5).sum()} M>=2 {(g.mag_mf >= 2).sum()} '
              f'max M {g.mag_mf.max():.2f}  near any ComCat +-10 s {near(ns(g.time), t_any, 10).mean():.3f}')
    TI = tinfo()
    for tid in (235, 274, 119):
        T = tpls()[tid]
        print(tid, TI.loc[tid, ['id', 'grp', 'epoch', 'mag', 'x', 'y', 'z', 't']].to_dict(),
              'windows', sorted({(w['code'], w['phase']) for w in T['windows']}))


def mohsta():
    """Mohanna picks per day: number of distinct stations and the share of picks at our fixed stations."""
    import sci_fd_mf_validate as V
    ours = {c.split('.')[1] for c in C.CODES}
    rows = []
    for f in sorted(glob.glob(f'{V.MO}/Ferndale/Phase_association/*.phase_sel.txt')):
        day = os.path.basename(f)[:8]
        st, nev = [], 0
        for ln in open(f):
            p = ln.split()
            if len(p) >= 3 and p[2] in ('P', 'S'):
                st.append(f'{p[0]}.{p[1]}')
            elif len(p) > 5:
                nev += 1
        u = set(st)
        rows.append(dict(day=day, n_events=nev, n_sta=len(u), n_np=sum(x.startswith('NP.') for x in u),
                         picks_per_event=len(st) / max(nev, 1), share_ours=np.mean([x.split('.')[1] in ours for x in st])))
    print(pd.DataFrame(rows).round(2).to_string())
    G = V.bench_sets()['mohanna_ferndale']
    print('GrowClust events per day (box):', G.groupby(G.t.dt.strftime('%m%d')).size().to_dict())


def fig_chk():
    RC = pd.read_csv(f'{C.OUT}/rates_cluster_year.csv')
    print(RC[RC.cluster == 'm64_rupture'].pivot_table(index='template_group', columns='year', values='n_high').to_string())
    print(RC[RC.cluster == 'm64_rupture'].pivot_table(index='template_group', columns='year', values='n_all').to_string())


def offsets():
    """time offset of each unflagged fault detection to the nearest ComCat event (any location, within 70 km of the
    box centre) within +-40 s: secondary-phase re-detections of a catalogued event at a shifted origin time show up as
    an excess at |dt| > 3 s; by our magnitude and by ComCat magnitude."""
    import sci_fd_mf_templates as TP
    D = cat()
    U = D[D.fault & ~D.flagged].copy()
    cc = TP.comcat()
    cx, cy = np.mean(C.BOX['x']), np.mean(C.BOX['y'])
    cc = cc[np.hypot(cc.x - cx, cc.y - cy) <= 150].sort_values('t').reset_index(drop=True)
    ct = ns(cc.t)
    tv = ns(U.time)
    j = np.searchsorted(ct, tv)
    best = np.full(len(U), np.nan)
    bm = np.full(len(U), np.nan)
    for off in (-1, 0):
        jj = np.clip(j + off, 0, len(ct) - 1)
        d = (tv - ct[jj]) / 1e9
        upd = np.isnan(best) | (np.abs(d) < np.abs(best))
        best = np.where(upd, d, best)
        bm = np.where(upd, cc.mag.values[jj], bm)
    U['dt_cc'], U['m_cc'] = best, bm
    w = U[U.dt_cc.abs() <= 40]
    h = np.histogram(w.dt_cc, bins=np.arange(-40, 41, 2))[0]
    print('detections within +-40 s of a ComCat event (any location <= 150 km):', len(w), 'of', len(U))
    print('2-s bins -40..40:', h.tolist())
    sec = (U.dt_cc > 3) & (U.dt_cc <= 30) & (U.m_cc >= U.mag_mf.fillna(-9))
    pre = (U.dt_cc < -3) & (U.dt_cc >= -30) & (U.m_cc >= U.mag_mf.fillna(-9))
    print(f'3-30 s AFTER a ComCat event at least as large: {int(sec.sum())}; 3-30 s BEFORE (control): {int(pre.sum())}')
    for lab, s in (('all', np.ones(len(U), bool)), ('M>=1.5', U.mag_mf >= 1.5), ('M>=2', U.mag_mf >= 2), ('tid 235', U.tid == 235),
                   ('HIGH', U.tier == 'HIGH'), ('MEDIUM', U.tier == 'MEDIUM'), ('LOW', U.tier == 'LOW')):
        s = np.asarray(s)
        print(f'  {lab}: n {s.sum()}  after 3-30 s {sec[s].mean():.4f}  before 3-30 s {pre[s].mean():.4f}')
    x = U[sec & (U.mag_mf >= 2)]
    print('M>=2 secondary: our M - ComCat M median', round(float((x.mag_mf - x.m_cc).median()), 2), 'dt median', round(float(x.dt_cc.median()), 1),
          'ComCat event in box share', round(float(x.cat_id.isna().mean()), 2))


def fi():
    """frequency index of S windows at the NC/BK broadband stations from the saved raw windows: log10 of the mean
    spectral amplitude 10-16 Hz over 2-5 Hz, for the busy templates vs ComCat-matched detections of similar magnitude."""
    from obspy import read, UTCDateTime
    D = cat()
    U = D[D.fault & ~D.flagged]
    tp = tpls()
    rng = np.random.default_rng(2)
    sets = {'ComCat-matched M1-2': U[U.cat_id.notna() & ~U.self & U.mag_mf.between(1, 2.2)],
            'HIGH other templates M0.8-1.6': U[(U.tier == 'HIGH') & U.mag_mf.between(0.8, 1.6) & ~U.tid.isin([235, 274, 119, 478, 14])],
            'tid 235': U[U.tid == 235], 'tid 274': U[U.tid == 274], 'tid 119': U[U.tid == 119], 'tid 14': U[U.tid == 14]}
    out = []
    for lab, g in sets.items():
        g = g.sample(min(80, len(g)), random_state=3)
        for r in g.itertuples():
            day = pd.Timestamp(r.time).strftime('%Y-%m-%d')
            fn = f'{WIN}/{day[:4]}/{day}_raw.mseed'
            if not os.path.exists(fn):
                continue
            T = tp[int(r.tid)]
            vals = []
            for w in T['windows']:
                if w['phase'] != 'S' or C.KIND[w['code']] != 'hh':
                    continue
                t0 = UTCDateTime(pd.Timestamp(r.time).to_pydatetime()) + w['w0']
                try:
                    st = read(fn, starttime=t0 - 1, endtime=t0 + 6)
                except Exception:
                    continue
                st = st.select(station=w['code'].split('.')[1], channel=w['cid'].split('.')[-1])
                if not len(st) or st[0].stats.sampling_rate < 39:
                    continue
                st.trim(t0, t0 + 5.12)
                if not len(st):
                    continue
                x = st[0].data.astype(float)
                if len(x) < 150:
                    continue
                x = (x - x.mean()) * np.hanning(len(x))
                A = np.abs(np.fft.rfft(x))
                f = np.fft.rfftfreq(len(x), 1 / st[0].stats.sampling_rate)
                hi_, lo_ = A[(f >= 10) & (f <= 16)].mean(), A[(f >= 2) & (f <= 5)].mean()
                if lo_ > 0:
                    vals.append(np.log10(hi_ / lo_))
            if vals:
                out.append(dict(set=lab, fi=np.median(vals), mag=r.mag_mf))
    O = pd.DataFrame(out)
    print(O.groupby('set', sort=False).agg(n=('fi', 'size'), fi_med=('fi', 'median'), fi_q25=('fi', lambda v: v.quantile(.25)),
                                           fi_q75=('fi', lambda v: v.quantile(.75)), mag_med=('mag', 'median')).round(2).to_string())


def mohpicks():
    """Mohanna leave-out recall vs the number of picks of the Mohanna event (a size proxy; magnitudes in the released
    hypoDD.pha are 0.00), early vs late in the window."""
    import sci_fd_mf_validate as V
    rows = []
    for f in sorted(glob.glob(f'{V.MO}/Ferndale/Phase_association/*.phase_sel.txt')):
        cur, n = None, 0
        for ln in open(f):
            p = ln.split()
            if len(p) >= 3 and p[2] in ('P', 'S'):
                n += 1
            elif len(p) > 5:
                if cur is not None:
                    rows.append((cur, n))
                cur, n = pd.Timestamp(f'{p[1]}-{p[2]}-{p[3]} {p[4]}'), 0
        if cur is not None:
            rows.append((cur, n))
    A = pd.DataFrame(rows, columns=['t', 'npick']).sort_values('t').reset_index(drop=True)
    TI = tinfo()
    moh = set(TI.index[TI.grp == 'mohanna_reloc'])
    B = V.bench_sets()['mohanna_ferndale']
    rem = [T for T in tpls() if T['tid'] not in moh]
    B = B[V.not_template_event(B.t, V.template_times(rem))].reset_index(drop=True)
    D = V.dets_at_k('prod', exclude_tids=moh)
    D = D[(D.time >= MOHW[0] - pd.Timedelta(days=1)) & (D.time < MOHW[1] + pd.Timedelta(days=1))]
    D = D[D.tid.map(TI.group) == 'box'].copy()
    D['x'], D['y'] = D.tid.map(TI.x), D.tid.map(TI.y)
    m, _ = V.match(B, D)
    B['found'] = m >= 0
    at = ns(A.t)
    bt = ns(B.t)
    j = np.clip(np.searchsorted(at, bt), 1, len(A) - 1)
    k = np.where(np.abs(at[j - 1] - bt) <= np.abs(at[j] - bt), j - 1, j)
    ok = np.abs(at[k] - bt) <= 1.5e9
    B['npick'] = np.where(ok, A.npick.values[k], np.nan)
    B['late'] = B.t >= '2022-12-27'
    B = B[B.t > M64 + pd.Timedelta(hours=24)]
    print('matched to association', int(ok.sum()), 'of', len(ok))
    print(B.groupby(['late', pd.cut(B.npick, [0, 6, 9, 12, 20, 99])], observed=True).found.agg(['size', 'mean']).round(3).to_string())
    print('median picks: early', B[~B.late].npick.median(), 'late', B[B.late].npick.median())


def rates2():
    """Poisson test of the 2024-26 rate against the 2014-21 (Fortuna: 2017-21) rate per cluster and template group,
    M >= cut, unflagged, per usable day."""
    from scipy.stats import poisson
    import sci_fd_mf_rates as RT
    D = cat()
    _, ll = C.fault_frame()
    lat, lon = ll(D.x.values, D.y.values)
    x, y, z = D.x, D.y, D.z
    cl = {'fortuna': x.between(22, 34) & (y.abs() <= 4) & z.between(10, 30),
          'interseismic': pd.Series(RT.in_patch_xy(lat, lon, D.z.values), index=D.index) & (y < -4),
          'm64_rupture': x.between(-10, 22) & (y.abs() <= 3) & z.between(12, 28)}
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv')
    Q['y'] = Q.day.str[:4].astype(int)
    use = Q[Q.n_sta >= 10].groupby('y').size()
    U = D[D.fault & ~D.flagged]
    for mc in (1.0, 1.3):
        for name, msk in cl.items():
            for ep in ('pre', 'post'):
                g = U[msk[U.index] & (U.tepoch == ep) & (U.mag_mf >= mc)]
                n = g.groupby(g.time.dt.year).size().reindex(range(2014, 2027), fill_value=0)
                y0 = 2017 if name == 'fortuna' else 2014
                base = n.loc[y0:2021].sum() / use.loc[y0:2021].sum()
                obs = int(n.loc[2024:2026].sum())
                exp = base * use.loc[2024:2026].sum()
                print(f'M>={mc} {name}/{ep}: baseline {y0}-21 {1e2 * base:.2f}/100 d; 2024-26 observed {obs}, expected {exp:.1f}, '
                      f'P(<=obs) {poisson.cdf(obs, exp):.2g}, P(>=obs) {poisson.sf(obs - 1, exp):.2g}')


def tplmag():
    """template magnitude consistency: magnitude of selected templates re-estimated from neighbouring 'ours' templates
    (template-template projection amplitudes, as post.py does for Mohanna templates); ComCat-match of M >= 1.5
    detections by template catalogue group."""
    import sci_fd_mf_post as P
    import sci_fd_mf_templates as TP
    tp = tpls()
    c = json.load(open(f'{C.OUT}/prod_magcal.json'))['c']
    ours = [U for U in tp if U['grp'] == 'ours' and U['group'] == 'box']
    cc = TP.comcat()
    for tid in (235, 274, 1, 246, 1295, 119, 14):
        T = tp[tid]
        nb = sorted(ours, key=lambda U: (U['x'] - T['x']) ** 2 + (U['y'] - T['y']) ** 2 + (U['z'] - T['z']) ** 2)
        est = []
        for U in nb[:25]:
            if U['tid'] == tid:
                continue
            d = np.sqrt((U['x'] - T['x']) ** 2 + (U['y'] - T['y']) ** 2 + (U['z'] - T['z']) ** 2)
            if d > 6 or len(est) >= 7:
                break
            la = P.template_pair_amp(T, U)
            if np.isfinite(la):
                est.append((round(d, 1), round(U['mag'] + c * la, 2)))
        row = cc[(cc.t - pd.Timestamp(T['t'])).abs() < pd.Timedelta(seconds=2)]
        mt = row.magType.iloc[0] if len(row) and 'magType' in row else '?'
        print(f'tid {tid} {T["grp"]} M {T["mag"]} ({mt}) at x {T["x"]:.1f} y {T["y"]:.1f} z {T["z"]:.1f}; from neighbours (dist km, M): {est} '
              f'-> median {np.median([e[1] for e in est]) if est else np.nan:.2f}')
    D = cat()
    U = D[D.fault & ~D.flagged & (D.mag_mf >= 1.5)]
    print('M>=1.5 unflagged: ComCat-matched share by template group:', U.groupby('tcat').cat_id.apply(lambda s: round(s.notna().mean(), 3)).to_dict(),
          'n', U.tcat.value_counts().to_dict())


def tplmag2():
    """the post.py neighbour estimator of template magnitudes (used for the Mohanna templates) tested on the 'ours'
    templates with catalogue magnitudes: projection-amplitude version (post.py) and an RMS-ratio version."""
    import sci_fd_mf_post as P
    tp = tpls()
    c = json.load(open(f'{C.OUT}/prod_magcal.json'))['c']
    cs = [U for U in tp if U['grp'] in ('ours', 'comcat', 'comcat_box') and U['group'] == 'box']
    xyz = np.array([[U['x'], U['y'], U['z']] for U in cs])

    def rms_ratio(A, B):
        wa = {(w['cid'], w['phase']): w for w in A['windows']}
        wb = {(w['cid'], w['phase']): w for w in B['windows']}
        keys = [k for k in wa if k in wb]
        if len(keys) < 4:
            return np.nan
        return float(np.log10(np.median([wa[k]['rms'] / wb[k]['rms'] for k in keys])))
    rows = []
    for T in cs:
        if T['grp'] != 'ours':
            continue
        d = np.sqrt(((xyz - [T['x'], T['y'], T['z']]) ** 2).sum(1))
        e1, e2 = [], []
        for i in np.argsort(d)[:15]:
            U = cs[i]
            if U['tid'] == T['tid']:
                continue
            if d[i] > 3 or len(e1) >= 5:
                break
            la = P.template_pair_amp(T, U)
            if np.isfinite(la):
                e1.append(U['mag'] + c * la)
                lr = rms_ratio(T, U)
                if np.isfinite(lr):
                    e2.append(U['mag'] + c * lr)
        if e1:
            rows.append(dict(tid=T['tid'], mag=T['mag'], est_proj=np.median(e1), est_rms=np.median(e2) if e2 else np.nan, n=len(e1)))
    R = pd.DataFrame(rows)
    R['b1'], R['b2'] = R.est_proj - R.mag, R.est_rms - R.mag
    print(f'ours templates with an estimate: {len(R)}; projection estimator bias median {R.b1.median():.2f} (IQR {R.b1.quantile(.25):.2f}..{R.b1.quantile(.75):.2f}); '
          f'RMS-ratio estimator bias median {R.b2.median():.2f} (IQR {R.b2.quantile(.25):.2f}..{R.b2.quantile(.75):.2f})')
    TI = tinfo()
    for tid in (235, 274, 1, 14, 119):
        T = tp[tid]
        d = np.sqrt(((xyz - [T['x'], T['y'], T['z']]) ** 2).sum(1))
        e2 = []
        for i in np.argsort(d)[:15]:
            U = cs[i]
            if U['tid'] == tid or d[i] > 6:
                continue
            lr = rms_ratio(T, U)
            if np.isfinite(lr):
                e2.append(U['mag'] + c * lr)
        print(f'tid {tid} catalogue M {T["mag"]}: RMS-ratio estimate from neighbours <= 6 km {np.median(e2) if e2 else np.nan:.2f} (n {len(e2)})')
    D = cat()
    U = D[D.fault & ~D.flagged]
    for g in ('ours', 'mohanna_reloc', 'comcat_box'):
        x = U[U.tcat == g]
        print(g, 'detections', len(x), 'median mag_mf', round(float(x.mag_mf.median()), 2), 'median tmag_used', round(float(x.tmag_used.median()), 2))


def tploutl():
    """per-template magnitude anchor check: catalogue M vs the RMS-ratio estimate from catalogue-scale neighbours
    <= 3 km (median of <= 5); outliers |d| > 0.3 by template group and their share of detections."""
    tp = tpls()
    c = json.load(open(f'{C.OUT}/prod_magcal.json'))['c']
    cs = [U for U in tp if U['grp'] in ('ours', 'comcat_box') and U['group'] == 'box']
    xyz = np.array([[U['x'], U['y'], U['z']] for U in cs])
    rows = []
    for T in cs:
        d = np.sqrt(((xyz - [T['x'], T['y'], T['z']]) ** 2).sum(1))
        wa = {(w['cid'], w['phase']): w['rms'] for w in T['windows']}
        e = []
        for i in np.argsort(d)[1:15]:
            if d[i] > 3 or len(e) >= 5:
                break
            U = cs[i]
            wb = {(w['cid'], w['phase']): w['rms'] for w in U['windows']}
            k = [x for x in wa if x in wb]
            if len(k) >= 4:
                e.append(U['mag'] + c * np.log10(np.median([wa[x] / wb[x] for x in k])))
        if e:
            rows.append(dict(tid=T['tid'], grp=T['grp'], mag=T['mag'], est=np.median(e)))
    R = pd.DataFrame(rows)
    R['d'] = R.est - R.mag
    D = cat()
    U = D[D.fault & ~D.flagged]
    n = U.tid.value_counts()
    R['ndet'] = R.tid.map(n).fillna(0)
    for g, x in R.groupby('grp'):
        o = x[x.d.abs() > 0.3]
        print(f'{g}: templates {len(x)}, median d {x.d.median():.2f}, |d| > 0.3: {len(o)} ({len(o) / len(x):.2f}); their detections {int(o.ndet.sum())} '
              f'of {int(x.ndet.sum())}; |d| > 0.5: {int((x.d.abs() > 0.5).sum())}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

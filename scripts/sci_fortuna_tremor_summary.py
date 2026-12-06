#!/usr/bin/env python3
"""Fortuna 2014 tremor / LFE / VLFE search, step 5: classification rules, rates, controls and the figure.

Classes of the STA/LTA coincidence events (events_raw.csv of sci_fortuna_tremor_detect.py), applied in this order:
  earthquake        overlaps a catalogue or swarm matched-filter mask (magnitude-dependent duration)
  teleseism         overlaps a teleseism mask; 'teleseism_surface' = surface-wave window of an M >= 7 (triggered-tremor
                    class, kept separately, review change 5e)
  post_mainshock    within 24 h after the M6.8 / M5.7 (flagged, not counted)
  unlocated         no envelope-CC location or score < SCORE_MIN (0.5); 'well_located' flag: width of the score
                    maximum (nodes within 0.02 of the best) <= UNC_MAX km
  impulsive         network median peak/median 1-s RMS > IMP_MAX (= 90th percentile of the synthetic tremor
                    detected and located near the fault, A0 >= 16 nm/s)
  (tonal flag, not a class: >= half of the 40-sps stations show a >= 10 dB peak in the 1-Hz-averaged PSD at 3-15 Hz
   (Krauss ship-noise test adapted to cultural noise; computed for candidates only, tonal_315 column).  The detector's
   tonal_frac (3-20 Hz) is not used: the 40-sps anti-alias roll-off above 16 Hz makes spurious 'peaks'.)
  telemetry/EH-only fewer than 3 triggered stations outside the four NC analog EH stations (shared-telemetry
                    noise boxcars and spikes appear on all four at once)
  too_short         coincidence (>= 4 stations at once) shorter than 30 s (short LTA) / 300 s (long LTA): the
                    Krauss duration rule applied to the network event
  T-phase/offshore  one smoothed peak (Krauss npk == 1) and located west of 124.5 W
  loc_by_outside_signal  (candidates only) the envelope peak of the >= 300-s location window lies outside the
                    event window (+-15 s): the location belongs to another signal (e.g. a swarm earthquake just after
                    a weak trigger); not applied to the injections (their location windows rarely hold an earthquake)
  candidate         everything else ('tremor-like'); 'strict' if also the Krauss frequency ratio exceeds the local
                    earthquakes' median at the same stations by >= FR_EXCESS log10 units.
Near the fault: located in x -15..45 km, |y| <= 10 km, 5-45 km depth; by segment (offshore x < 10, onshore 15-45).
Rates: per period (before / swarm / after), per 30 days of operating time, only for events with A0_est >= the common
threshold A0_common = max over periods of the 50 % recovery amplitude of the synthetic tremor (short run, x = 30 km,
10-min duration; recovered = detected, score >= 0.5, located <= 15 km from the injection point, not impulsive).  Envelope-CC windows (wc_windows.csv) are classified with the same masks and score threshold.
Positive controls: PNSN (data/sci/ducellier/pnsn_tremor_south.csv) and Lu (2026) tremor 2013-12-24..2014-01-20 east
of 123.4 W: located candidates / windows east of 123.4 W in that burst vs the 27 days before.
Output: data/sci/fortuna2014_tremor/events_classified.csv, summary.json, candidates_near_fault.csv,
figures/fortuna2014_tremor_lfe_vlfe.png; record sections of near-fault candidates in BASE/review/.
Usage: python -I scripts/sci_fortuna_tremor_summary.py [--no-review]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402
import sci_fortuna_tremor_detect as D  # noqa: E402

SCORE_MIN = 0.5
UNC_MAX = 30.0          # only for the 'well_located' flag (score-surface width; offshore sources are elongated)
FR_EXCESS = 0.3
BURST = (pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-21'))
PRE_BURST = (pd.Timestamp('2013-11-26'), pd.Timestamp('2013-12-24'))


def inj_pass(cal, imp_max):
    """Per hit row of the injections: does this coincidence event pass EVERY rule applied to the real events and
    locate in the counting box (code review fix 3)?"""
    ez = {c for c in C.CODES if C.KIND[c] == 'ez'}
    n_non_ez = cal.stations.fillna('').str.split().apply(lambda L: sum(c not in ez for c in L))
    mindur = np.where(cal.run == 'long', 300.0, 30.0)
    return (cal.detected & (n_non_ez >= 3) & (cal.ev_dur >= mindur) & ~((cal.npk == 1) & (cal.lon < -124.5))
            & (cal.imp <= imp_max) & (cal.score >= SCORE_MIN) & (cal.locwin_peak_offset_s.fillna(1) == 0)
            & C.near_fault(cal.fx.fillna(-999), cal.fy.fillna(-999), cal.depth.fillna(-999)))


def logistic_fit(a, y, nboot=300, seed=0):
    """p = 1/(1+exp(-(b0 + b1 log10 A0))) by maximum likelihood; A50 and 75/90 % amplitudes with bootstrap 68 % CI."""
    from scipy.optimize import minimize
    la = np.log10(np.asarray(a, float))
    y = np.asarray(y, float)

    def fit(la, y):
        def nll(b):
            z = b[0] + b[1] * la
            return np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))
        return minimize(nll, [-5.0, 3.0], method='Nelder-Mead').x
    b = fit(la, y)
    q = lambda b, p: 10 ** ((np.log(p / (1 - p)) - b[0]) / b[1]) if b[1] > 0 else np.nan  # noqa: E731
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(y), len(y))
        bs.append(fit(la[i], y[i]))
    out = {}
    for p in (0.5, 0.75, 0.9):
        v = np.array([q(bb, p) for bb in bs])
        out[f'A{int(p * 100)}'] = float(q(b, p))
        out[f'A{int(p * 100)}_ci68'] = [float(np.nanpercentile(v, 16)), float(np.nanpercentile(v, 84))]
    out['n'] = int(len(y))
    return out


def thresholds(cal):
    """IMP_MAX from the synthetic tremor, then per injection (short-LTA run and either run) 'recovered' = any of its
    coincidence events passes all real-event rules and locates in the counting box.  Injections overlapping a real
    earthquake / teleseism mask are left out (reported as masked fraction).  Logistic fit in log10 A0 (pooled, per
    period, per source) with bootstrap CIs; A0_est (the real-event amplitude estimate) of the recovered injections
    gives the threshold in the units used for real events (code review fix 4)."""
    box = C.near_fault(cal.fx.fillna(-999), cal.fy.fillna(-999), cal.depth.fillna(-999))
    ref = cal[(cal.run == 'short') & cal.detected & (cal.A0 >= 24) & (cal.dur < 21600) & (cal.score >= SCORE_MIN) & box
              & ~cal.mask_catalog & ~cal.mask_matched_filter]
    imp_max = float(np.nanpercentile(ref.imp, 90)) if len(ref) else 11.0
    cal = cal.assign(passes=inj_pass(cal, imp_max))
    key = ['day', 't', 'x', 'dep', 'A0', 'dur']
    masked = (cal.mask_catalog | cal.mask_matched_filter | cal.mask_teleseism)
    per_inj = cal.groupby(key + ['run']).agg(rec=('passes', 'any'), masked=('mask_catalog', 'first'),
                                             period=('period', 'first'), A0_est=('A0_est', lambda v: np.nan)).reset_index()
    mk = cal.groupby(key).apply(lambda g: bool((g.mask_catalog | g.mask_matched_filter | g.mask_teleseism).any())).rename('masked_any').reset_index()
    per_inj = per_inj.drop(columns='masked').merge(mk, on=key)
    a0e = cal[cal.passes].groupby(key + ['run']).A0_est.median().rename('A0_est_rec').reset_index()
    per_inj = per_inj.merge(a0e, on=key + ['run'], how='left')
    either = per_inj.groupby(key).agg(rec=('rec', 'any'), period=('period', 'first'), masked_any=('masked_any', 'first')).reset_index().assign(run='either')
    P = pd.concat([per_inj, either], ignore_index=True)
    P.to_csv(f'{C.OUT}/calib_recovery_per_injection.csv', index=False)
    short = P[(P.run == 'short') & ~P.masked_any & (P.dur < 21600)]
    res = {'IMP_MAX': imp_max, 'masked_fraction': float(P[P.run == 'short'].masked_any.mean()),
           'pooled_short': logistic_fit(short.A0, short.rec),
           'pooled_either': logistic_fit(*[P[(P.run == 'either') & ~P.masked_any & (P.dur < 21600)][c] for c in ('A0', 'rec')]),
           'recovery_table_short': short.groupby('A0').rec.agg(['mean', 'size']).round(3).to_dict('index'),
           'per_period_short': {p: logistic_fit(g.A0, g.rec, nboot=200) for p, g in short.groupby('period') if len(g) >= 40},
           'per_source_short': {f'x{int(x)}_z{int(z)}': short[(short.x == x) & (short.dep == z)].groupby('A0').rec.mean().round(2).to_dict()
                                for x, z in short[['x', 'dep']].drop_duplicates().values},
           'per_duration_short': {int(d): short[short.dur == d].groupby('A0').rec.mean().round(2).to_dict() for d in sorted(short.dur.unique())},
           'long_6h': {run: P[(P.run == run) & (P.dur >= 21600)].groupby('A0').rec.agg(['mean', 'size']).round(2).to_dict('index')
                       for run in ('short', 'long', 'either')}}
    # threshold in A0_est units: median A0_est of recovered injections at the A0 nearest the pooled A50
    a50 = res['pooled_short']['A50']
    rec = per_inj[(per_inj.run == 'short') & per_inj.rec & (per_inj.dur < 21600)]
    lev = min(rec.A0.unique(), key=lambda v: abs(np.log(v / a50))) if len(rec) else np.nan
    res['A0_est_at_A50_level'] = dict(injected_A0=float(lev), median_A0_est_nm_s=float(rec[rec.A0 == lev].A0_est_rec.median() * 1e9))
    res['A0_est_by_injected_A0'] = (rec.groupby('A0').A0_est_rec.median() * 1e9).round(1).to_dict()
    return imp_max, res, P


def classify(E, imp_max, frc):
    E = E.copy()
    eqmed = frc.groupby('code').log10_fr.median() if len(frc) else pd.Series(dtype=float)
    ref = float(eqmed.median()) if len(eqmed) else 0.0
    E['fr_excess'] = E.log10_fr - ref
    cls = np.full(len(E), 'candidate', object)
    loc_ok = E.score.notna() & (E.score >= SCORE_MIN)
    E['well_located'] = loc_ok & (E.unc_km <= UNC_MAX)
    ez = {c for c in C.CODES if C.KIND[c] == 'ez'}
    n_non_ez = E.stations.fillna('').str.split().apply(lambda L: sum(c not in ez for c in L))
    E['n_trig_non_ez'] = n_non_ez
    rules = [
        # NC analog short-period stations (KCR, KCO, KSM, KCS) share telemetry: simultaneous noise boxcars / spikes
        # on all four (seen in record sections) -> an event must trigger >= 3 broadband or borehole stations
        ('telemetry/EH-only', n_non_ez < 3),
        # Krauss et al. keep detections >= 30 s; the network coincidence of >= 4 station triggers can be shorter
        ('too_short', E.dur < np.where(E.run == 'long', 300.0, 30.0)),
        ('T-phase/offshore', (E.npk == 1) & (E.lon < -124.5)),
        ('impulsive', E.imp > imp_max),
        ('unlocated', ~loc_ok),
        ('post_mainshock', E.mask_post_mainshock_24h),
        ('teleseism', E.mask_teleseism),
        ('teleseism_surface', E.mask_teleseism_surface),
        ('earthquake', E.mask_catalog | E.mask_matched_filter),
    ]
    for name, m in rules:                    # later rules override earlier ones -> earthquake masks win
        cls[m.fillna(False).values] = name
    E['cls'] = cls
    E['strict'] = (E.cls == 'candidate') & (E.fr_excess >= FR_EXCESS)
    E['near'] = D_near(E)
    E['segment'] = np.where(E.near, C.segment(E.fx.fillna(-99)), '')
    E['period'] = C.period_of(E.t0)
    return E


def tonal_315(E):
    """Fraction of 40-sps stations with a >= 10 dB peak at 3-15 Hz (1-Hz bins) in the event window +-30 s."""
    from scipy.signal import find_peaks
    from sci_fortuna_tremor_features import feat_path
    codes = [c for c in C.CODES if C.FS[C.KIND[c]] >= 40]
    out = {}
    for day, g in E.groupby(E.t0.dt.floor('D')):
        P = {}
        for c in codes:
            f = feat_path(c, day)
            if os.path.exists(f):
                P[c] = np.load(f)['psd']
        for r in g.itertuples():
            a = int(max((r.t0 - day).total_seconds() - 30, 0) // 10)
            b = int(min((r.t1 - day).total_seconds() + 30, 86399) // 10) + 1
            fl = []
            for c, ps in P.items():
                q = ps[a:b].astype(float)
                q = q[np.isfinite(q).all(1)]
                if not len(q):
                    continue
                pl = np.log10((10 ** q).mean(0))
                db1 = 10 * np.log10((10 ** pl[:80]).reshape(16, 5).mean(1))[3:]
                fl.append(len(find_peaks(db1, prominence=10)[0]) > 0)
            out[r.eid] = float(np.mean(fl)) if fl else np.nan
    return pd.Series(out)


def loc_window_check(E):
    """Per eid: (peak offset s, inside ratio) from sci_fortuna_tremor_detect.locwin_check on the day's features."""
    from sci_fortuna_tremor_detect import load_feats, locwin_check
    out = {}
    for day, g in E.groupby(E.t0.dt.floor('D')):
        days = [day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)]
        F = load_feats(days, C.CODES)
        for r in g.itertuples():
            out[r.eid] = locwin_check(F, (r.t0 - days[0]).total_seconds(), (r.t1 - days[0]).total_seconds())
    return out


def D_near(E):
    return C.near_fault(E.fx.fillna(-999), E.fy.fillna(-999), E.depth.fillna(-999)) & E.score.notna()


def operating_days(medA):
    """days per period with >= NCOIN (4) stations operating (10-s chunks counted)."""
    nop = np.isfinite(medA).sum(0)
    t = C.T0 + pd.to_timedelta(np.arange(medA.shape[1]) * 10, unit='s')
    s = pd.Series(nop >= D.NCOIN, index=t)          # same station count as the coincidence rule (review fix 11)
    return {p: float(s[(s.index >= a) & (s.index < b)].sum() * 10 / 86400) for p, (a, b) in C.PERIODS.items()}


def review_plots(E, outdir, nmax=60):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import butter, sosfilt
    os.makedirs(outdir, exist_ok=True)
    st = C.station_coords()
    xy, _ = C.fault_frame()
    sx, _ = xy(st.lat.values, st.lon.values)
    order = np.argsort(sx)
    for r in E.head(nmax).itertuples():
        day = r.t0.floor('D')
        a = (r.t0 - day).total_seconds() - 120
        b = (r.t1 - day).total_seconds() + 120
        fig, ax = plt.subplots(figsize=(10, 7))
        for k, i in enumerate(order):
            code = st.index[i]
            d = C.load_day(code, day)
            if not d:
                continue
            ch = next((c for c in d if c[-1] in 'N1'), list(d)[0])
            x, ok = d[ch]
            fs = C.FS[C.KIND[code]]
            y = sosfilt(butter(4, [2, 8], btype='band', fs=fs, output='sos'), x)
            i0, i1 = int(max(a, 0) * fs), int(min(b, 86400) * fs)
            w = y[i0:i1]
            if len(w) == 0 or np.std(w) == 0:
                continue
            tt = np.arange(i0, i1) / fs - (r.t0 - day).total_seconds()
            ax.plot(tt, k + 0.4 * w / np.percentile(np.abs(w), 99), lw=0.3, color='k')
            ax.text(tt[0], k + 0.3, code, fontsize=7, color='b')
        ax.axvspan(0, r.dur, color='orange', alpha=0.15)
        ax.set_title(f'{r.t0} run {r.run} cls {r.cls} near {r.near} x {r.fx:.0f} y {r.fy:.0f} z {r.depth:.0f} '
                     f'score {r.score:.2f} imp {r.imp:.1f} frx {r.fr_excess:.2f}', fontsize=8)
        ax.set_xlabel('s after event start (stations ordered by along-fault x)')
        fig.savefig(f'{outdir}/{r.t0:%Y%m%dT%H%M%S}_{r.run}.png', dpi=90)
        plt.close(fig)


def main():
    E = pd.read_csv(f'{C.OUT}/events_raw.csv.gz', parse_dates=['t0', 't1'])
    cal = pd.read_csv(f'{C.OUT}/calib_injections.csv', parse_dates=['day'])
    frc = pd.read_csv(f'{C.OUT}/fr_calibration.csv')
    # final masks (incl. the swarm matched-filter detections, which may finish after the detection run)
    mffn = f'{C.OUT}/mf_swarm_detections.csv'
    mf = pd.read_csv(mffn) if os.path.exists(mffn) and os.path.getsize(mffn) > 1 else None
    lfn = f'{C.OUT}/mf_lfe_detections.csv'
    mfl = pd.read_csv(lfn) if os.path.exists(lfn) else None      # code review fix 5: low-FI-template detections too
    Mk = D.build_masks([mf, mfl])
    Mk.to_csv(f'{C.OUT}/masks.csv', index=False)
    S_mf = dict(n_mf_detections=0 if mf is None else len(mf), n_mf_lfe_detections=0 if mfl is None else len(mfl))
    e0 = (E.t0 - C.T0).dt.total_seconds().values
    e1 = (E.t1 - C.T0).dt.total_seconds().values
    for k in ('catalog', 'matched_filter', 'teleseism', 'teleseism_surface', 'post_mainshock_24h'):
        E[f'mask_{k}'] = D.masked(e0, e1, Mk, k)
        E[f'cover_{k}'] = D.cover_frac(e0, e1, Mk, k)
    # injections
    c0 = ((cal.day - C.T0).dt.total_seconds() + cal.t).values
    c1 = c0 + (cal.dur + cal.tmax).values
    for k in ('catalog', 'matched_filter', 'teleseism', 'post_mainshock_24h'):
        cal[f'mask_{k}'] = D.masked(c0, c1, Mk, k)
    imp_max, TH, P = thresholds(cal)
    A0c = TH['A0_est_at_A50_level']['median_A0_est_nm_s'] * 1e-9      # common cut in A0_est units (review fix 4)
    json.dump(TH, open(f'{C.OUT}/calib_thresholds.json', 'w'), indent=1, default=str)
    C.log('IMP_MAX', round(imp_max, 2), 'pooled short-run A50/A75/A90 (nm/s at 20 km):',
          {k: TH['pooled_short'][k] for k in ('A50', 'A50_ci68', 'A75', 'A90')}, 'A0_est cut', A0c)
    nK = int((E.band == 'K').sum()) if 'band' in E else 0      # Krauss 3-10 Hz cross-check run: counted, not classified
    E = E[E.band == 'A'].copy() if 'band' in E else E
    E = classify(E, imp_max, frc)
    env = pd.read_csv(f'{C.OUT}/env_hourly.csv', parse_dates=['hour']).set_index('hour')
    cmask = E.cls == 'candidate'
    # location-window check (added after the visual check: weak triggers just before a swarm earthquake were located
    # by the earthquake inside the >= 300-s location window): candidate kept only if the envelope peak of the location
    # window lies inside the event window (+-15 s)
    lw = loc_window_check(E[cmask])
    E['locwin_peak_offset_s'] = E.eid.map({k: v[0] for k, v in lw.items()})
    E['locwin_inside_ratio'] = E.eid.map({k: v[1] for k, v in lw.items()})
    bad = cmask & (E.locwin_peak_offset_s > 0)
    E.loc[bad, 'cls'] = 'loc_by_outside_signal'
    E.loc[bad, 'strict'] = False
    cmask = E.cls == 'candidate'
    E['tonal_315'] = np.nan
    if cmask.any():
        E.loc[cmask, 'tonal_315'] = E[cmask].eid.map(tonal_315(E[cmask])).values
    E['storm'] = env.storm_flag.reindex(E.t0.dt.floor('h')).fillna(False).values
    E['above_common'] = E.A0_est >= A0c
    E.to_csv(f'{C.OUT}/events_classified.csv.gz', index=False)
    medA = D.load_series('medA')
    opd = operating_days(medA)
    # gain / station-change check (review change 2): 2-8 Hz noise level (median of the 10-s medians, 02-05 h local)
    # in the 30 days before and after the KCT/KMR (2014-08-11/12) and KHMB (2014-11-20) metadata epoch changes
    tt = C.T0 + pd.to_timedelta(np.arange(medA.shape[1]) * 10, unit='s')
    night = ((tt - pd.Timedelta(hours=8)).hour >= 2) & ((tt - pd.Timedelta(hours=8)).hour < 5)
    gc = {}
    for code, d0 in (('NC.KCT', '2014-08-12'), ('NC.KMR', '2014-08-11'), ('NC.KHMB', '2014-11-20')):
        i = C.CODES.index(code)
        d0 = pd.Timestamp(d0)
        b = night & (tt >= d0 - pd.Timedelta(days=30)) & (tt < d0)
        a_ = night & (tt >= d0) & (tt < d0 + pd.Timedelta(days=30))
        gc[code] = float(np.log10(np.nanmedian(medA[i, a_]) / np.nanmedian(medA[i, b])))
    S_gain = gc
    S = {**S_mf, 'threshold_pooled_short_run': TH['pooled_short'], 'A0_est_cut_nm_s': A0c * 1e9, 'IMP_MAX': imp_max,
         'operating_days_ge_NCOIN_stations': opd, 'K_run_3_10Hz_coincidence_events_not_classified': nK,
         'epoch_change_log10_level_step_after_minus_before': S_gain}
    C.log('epoch-change level steps (log10)', S_gain)
    tab = []
    for run in ('short', 'long'):
        q = E[E.run == run]
        for per in C.PERIODS:
            g = q[q.period == per]
            row = dict(run=run, period=per, n_events=len(g), **{f'n_{k}': int((g.cls == k).sum()) for k in
                       ('earthquake', 'teleseism', 'teleseism_surface', 'post_mainshock', 'unlocated', 'impulsive', 'T-phase/offshore', 'telemetry/EH-only', 'too_short', 'loc_by_outside_signal', 'candidate')})
            c = g[g.cls == 'candidate']
            row.update(cand_near=int(c.near.sum()), cand_near_onshore=int((c.segment == 'onshore').sum()),
                       cand_near_offshore=int((c.segment == 'offshore').sum()), cand_elsewhere=int((~c.near).sum()),
                       strict_near=int((c.strict & c.near).sum()), strict_elsewhere=int((c.strict & ~c.near).sum()),
                       cand_near_above_common=int((c.near & c.above_common).sum()),
                       cand_else_above_common=int((~c.near & c.above_common).sum()),
                       cand_near_storm=int((c.near & c.storm).sum()))
            row['near_per30d_above_common'] = row['cand_near_above_common'] / max(opd[per], 1e-9) * 30
            row['else_per30d_above_common'] = row['cand_else_above_common'] / max(opd[per], 1e-9) * 30
            tab.append(row)
    T = pd.DataFrame(tab)
    T.to_csv(f'{C.OUT}/rates_by_period.csv', index=False)
    C.log('\n' + T.to_string())
    # envelope-CC windows
    W = pd.read_csv(f'{C.OUT}/wc_windows.csv.gz', parse_dates=['t0'])
    M = pd.read_csv(f'{C.OUT}/masks.csv')
    s0 = (W.t0 - C.T0).dt.total_seconds().values
    W['masked'] = False
    for k in ('catalog', 'matched_filter', 'teleseism', 'post_mainshock_24h'):
        W['masked'] |= D.overlaps(s0, s0 + D.WC_WIN, M, k)
    W['located'] = W.score.notna() & (W.score >= SCORE_MIN) if 'score' in W else False
    W['well_located'] = W.located & (W.unc_km <= UNC_MAX)
    W['near'] = W.located & C.near_fault(W.fx.fillna(-999), W.fy.fillna(-999), W.depth.fillna(-999))
    W['period'] = C.period_of(W.t0)
    W.to_csv(f'{C.OUT}/wc_windows_classified.csv.gz', index=False)
    wt = W[~W.masked & W.located].groupby(['period', 'near']).size().unstack(fill_value=0)
    S['wc_unmasked_located'] = wt.to_dict()
    C.log('envelope-CC unmasked located windows by period / near:\n' + wt.to_string())
    # positive controls
    pn = pd.read_csv(f'{C.ROOT}/data/sci/ducellier/pnsn_tremor_south.csv', parse_dates=['time'])
    lu = pd.read_csv(f'{C.ROOT}/data/catalogs/lu2026_tremor_zenodo18449398/california_tremor_2000_2025.csv')
    lu['time'] = pd.to_datetime(dict(year=lu.year, month=lu.month, day=lu.day, hour=lu.hour, minute=lu['min'])) + pd.to_timedelta(lu.sec, unit='s')
    pc = {}
    for nm, (a, b) in (('burst', BURST), ('pre_burst', PRE_BURST)):
        e = E[(E.t0 >= a) & (E.t0 < b) & E.cls.isin(['candidate'])]
        w = W[(W.t0 >= a) & (W.t0 < b) & ~W.masked & W.located]
        pc[nm] = dict(pnsn_windows=int(((pn.time >= a) & (pn.time < b) & (pn.lon > -123.4)).sum()),
                      lu_events=int(((lu.time >= a) & (lu.time < b) & (lu.lon > -123.4) & (lu.lat.between(40.0, 41.6))).sum()),
                      our_candidates_east=int((e.lon > -123.4).sum()), our_candidates_all=len(e),
                      our_wc_east=int((w.lon > -123.4).sum()), our_wc_all=len(w))
    S['positive_control_PNSN_Lu_burst'] = pc
    C.log('positive control', pc)
    # positive control (b): Shelly LFE families (63-67 km SE): hours with the most LFEs (top 1 %, meancc >= 0.13) vs
    # all other hours - fraction with an unmasked located envelope-CC window or STA/LTA event within 25 km of the families
    sh = pd.read_csv(f'{C.ROOT}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv')
    sh = sh[sh.meancc >= 0.13].rename(columns={'%year': 'year', 'hr': 'hour', 'min': 'minute'})
    sh['t'] = pd.to_datetime(sh[['year', 'month', 'day', 'hour', 'minute']])
    hrs = pd.date_range(C.T0, C.T1, freq='h', inclusive='left')
    hc = sh.t.dt.floor('h').value_counts().reindex(hrs, fill_value=0)
    top = hc >= hc.quantile(0.99)
    def near_lfe(lat, lon):
        return np.hypot((lon + 123.6) * 84.4, (lat - 40.07) * 111.2) <= 25
    wl = W[~W.masked & W.located & near_lfe(W.lat, W.lon)].t0.dt.floor('h').unique()
    el = E[(E.cls.isin(['candidate', 'impulsive'])) & near_lfe(E.lat, E.lon)].t0.dt.floor('h').unique()
    hit = pd.Series(False, index=hrs)
    hit[hit.index.isin(wl) | hit.index.isin(el)] = True
    S['positive_control_Shelly_LFE'] = dict(top_hours=int(top.sum()), lfe_per_top_hour=float(hc[top].mean()),
                                            frac_top_hours_with_detection=float(hit[top].mean()),
                                            frac_other_hours_with_detection=float(hit[~top].mean()))
    C.log('Shelly LFE control', S['positive_control_Shelly_LFE'])
    # level-based positive control and steady-tremor test (sci_fortuna_tremor_levels.py, review fix 8)
    if os.path.exists(f'{C.OUT}/levels_summary.json'):
        S['levels_steady_tremor'] = json.load(open(f'{C.OUT}/levels_summary.json'))
        S['levels_pnsn_coef'] = pd.read_csv(f'{C.OUT}/levels_pnsn_control.csv').set_index('code')[['pnsn_coef_log10', 'se_block_boot']].round(3).to_dict('index')
    if os.path.exists(f'{C.OUT}/wc_near_fault_visual.csv'):
        v = pd.read_csv(f'{C.OUT}/wc_near_fault_visual.csv')
        S['wc_visual_check'] = dict(n_checked=len(v), labels=v.visual_label.value_counts().to_dict(),
                                    n_tremor=int(v.visual_tremor.sum()), n_grid_floor_45km=int(v.grid_floor_45km.sum()))
    S['wc_near_grid_floor_45km'] = int((W[~W.masked & W.near].depth >= 45).sum())
    cn = E[(E.cls == 'candidate') & E.near].sort_values('t0')
    cn.to_csv(f'{C.OUT}/candidates_near_fault.csv', index=False)
    S['n_candidates_near'] = len(cn)
    json.dump(S, open(f'{C.OUT}/summary.json', 'w'), indent=1, default=str)
    if '--no-review' not in sys.argv:
        review_plots(cn, f'{C.BASE}/review')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Ferndale fault-wide template matching: benchmark against independent catalogues (review
plans/ferndale_fault_mf_review.md change 9a, 9c).

  bench   recall of Mohanna et al. (Ferndale GrowClust 2022-12-20 .. 2023-01-20; Mendocino set Dec 2024) and Liu et al.
          S1 (2024-11-06 .. 2025-01-04) events inside the fault box by our fault detections (any flag), match
          |dt| <= 2 s and <= 5 km (our relative location, else the template location); precision = fraction of our
          unflagged fault detections on the benchmark days matched to a benchmark event.  Run on the LEAVE-OUT scan
          (--tag mohanna_leaveout: every Mohanna-derived template removed) for the Mohanna recall, and on the production
          scan for all three.  -> data/sci/ferndale_mf/bench_<tag>.csv
  leaveout  writes BASE/templates_nomohanna.pkl (templates_final without the Mohanna-derived ones, tid renumbered)
  regress Fortuna 2014 regression (9c): weekly counts 2013-11-01 .. 2014-04-30 of detections by templates at the swarm
          location (template x 24-34 km, |y| < 6 km), compared with data/sci/fortuna2014_tremor/swarm_onset_weekly.csv
          -> data/sci/ferndale_mf/regress_fortuna_weekly.csv
  leaveout_bench  the Mohanna recall with all Mohanna-derived templates removed, rebuilt from the saved 6 x MAD candidates
          of the production scan (no re-scan needed) -> data/sci/ferndale_mf/bench_mohanna_leaveout.csv
Usage: python -I scripts/sci_fd_mf_validate.py bench --tag prod | leaveout_bench --tag prod | regress --tag regress
"""
import argparse
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_templates as TP  # noqa: E402

MO = f'{C.ROOT}/data/catalogs/mohanna2025_zenodo17860174/extract/repo_v1/Seismicity'
LIU = f'{C.ROOT}/data/catalogs/liu2026_zenodo18974108/Dataset S1.dat'


def k_final():
    import json
    f = f'{C.OUT}/dense_threshold_rule.json'
    return float(json.load(open(f))['K_final']) if os.path.exists(f) else 9.0


def dets_at_k(tag, days=None, exclude_tids=None):
    """detections at the final K (code review change 1/4): _detcand filtered to ratio >= K/9, optional templates removed,
    deduped across templates (box + guard)."""
    import glob
    import sci_fd_mf_scan as S
    kf = k_final()
    out = []
    for f in sorted(glob.glob(f'{C.BASE}/scan/{tag}/*_detcand.parquet')):
        d = os.path.basename(f)[:10]
        if days is not None and d not in days:
            continue
        c = pd.read_parquet(f)
        if not len(c):
            continue
        c = c[c.ratio * S.K >= kf - 1e-9]
        if exclude_tids is not None:
            c = c[~c.tid.isin(exclude_tids)]
        if len(c):
            out.append(S.dedupe_fast(c, S.DEDUP))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def template_times(tpls):
    return np.sort(np.array([pd.Timestamp(T['t']).value for T in tpls], np.int64))


def not_template_event(t, tt, win=2.0):
    """True where no template origin lies within +-win s (benchmark events that are template events self-detect)."""
    tv = t.values.astype('datetime64[ns]').astype(np.int64)
    return (np.searchsorted(tt, tv + int(win * 1e9), 'right') - np.searchsorted(tt, tv - int(win * 1e9), 'left')) == 0


def growclust(fn):
    d = pd.read_csv(fn, sep=r'\s+', header=None, usecols=range(10))
    d.columns = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'evid', 'lat', 'lon', 'depth']
    d['t'] = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi)) + pd.to_timedelta(d.sc, 's')
    return d[['t', 'lat', 'lon', 'depth']]


def liu():
    d = pd.read_csv(LIU, sep=r'\s+', skiprows=1, header=None, names=['t', 'lat', 'lon', 'depth', 'mag'])
    d['t'] = pd.to_datetime(d.t, format='%Y/%m/%dT%H:%M:%S.%f')
    return d


def bench_sets():
    out = {'mohanna_ferndale': growclust(f'{MO}/Ferndale/GrowClust_relocation/out.growclust_cat'), 'liu_s1': liu()}
    fn = f'{MO}/Mendocino/GrowClust_relocation/out.growclust_cat'
    if os.path.exists(fn):
        out['mohanna_mendocino'] = growclust(fn)
    xy, _ = C.fault_frame()
    for k, d in out.items():
        d['x'], d['y'] = xy(d.lat.values, d.lon.values)
        out[k] = d[TP.in_box(d.x, d.y, d.depth)].reset_index(drop=True)
    return out


def match(B, D):
    """index of the matched detection per benchmark event (-1 if none): |dt| <= 2 s, <= 5 km."""
    D = D.sort_values('time').reset_index(drop=True)
    dt = D.time.values.astype('datetime64[ns]').astype(np.int64)
    bt = B.t.values.astype('datetime64[ns]').astype(np.int64)
    lo, hi = np.searchsorted(dt, bt - 2_000_000_000), np.searchsorted(dt, bt + 2_000_000_000, 'right')
    out = np.full(len(B), -1)
    for i, (a, b) in enumerate(zip(lo, hi)):
        best = None
        for j in range(a, b):
            if np.hypot(D.x[j] - B.x[i], D.y[j] - B.y[i]) <= 5 and (best is None or abs(dt[j] - bt[i]) < abs(dt[best] - bt[i])):
                best = j
        if best is not None:
            out[i] = best
    return out, D


def bench(a):
    D = pd.read_csv(f'{C.OUT}/{a.tag}_catalog.csv', parse_dates=['time'])          # post.py output: already at the final K
    days = set(pd.read_csv(f'{C.OUT}/{a.tag}_daily_qc.csv').day)
    F = D[(D.tgroup == 'box') & ~D.outside_event & ~D.far]
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    tt = template_times(tp)
    rows = []
    for k, B in bench_sets().items():
        B = B[B.t.dt.strftime('%Y-%m-%d').isin(days)].reset_index(drop=True)
        B = B[not_template_event(B.t, tt)].reset_index(drop=True)      # code review 4: no self-detections
        if not len(B):
            continue
        m, Ds = match(B, F)
        bd = set(B.t.dt.strftime('%Y-%m-%d'))
        ours = Ds[Ds.time.dt.strftime('%Y-%m-%d').isin(bd)]
        matched = set(m[m >= 0])
        un = ours[~ours.flagged]
        rows.append(dict(bench=k, days=len(bd), n_bench=len(B), recall=float((m >= 0).mean()),
                         n_ours=len(ours), n_ours_unflagged=len(un),
                         precision_unflagged=float(np.mean([i in matched for i in un.index])) if len(un) else np.nan,
                         recall_post24h=float((m[B.t > pd.Timestamp('2022-12-21 10:35')] >= 0).mean()) if k == 'mohanna_ferndale' else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(f'{C.OUT}/bench_{a.tag}.csv', index=False)
    print(R.to_string())


def leaveout(a):
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    keep = [dict(T) for T in tp if T['grp'] != 'mohanna_reloc']
    for k, T in enumerate(keep):
        T['tid'] = k
    pickle.dump(keep, open(f'{C.BASE}/templates_nomohanna.pkl', 'wb'))
    print(f'{len(tp)} -> {len(keep)} templates')


def leaveout_bench(a):
    """Mohanna recall with every Mohanna-derived template removed (review A5), at the final K from _detcand (code
    review 4); benchmark events within +-2 s of a REMAINING template's origin are also dropped (non-circular).  The
    all-template value is a self-consistency check only.  Note (code review O5): 'ours' templates merged away in favour
    of a Mohanna near-duplicate are not restored, so the leave-out recall is slightly conservative."""
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp]).set_index('tid')
    moh = set(TI.index[TI.grp == 'mohanna_reloc'])
    B = bench_sets()['mohanna_ferndale']
    out = []
    for mode, ex in (('all_templates', None), ('no_mohanna_templates', moh)):
        D = dets_at_k(a.tag, exclude_tids=ex)
        D = D[(D.time >= '2022-12-19') & (D.time < '2023-01-22')]
        D = D[D.tid.map(TI.group) == 'box'].copy()
        D['x'], D['y'] = D.tid.map(TI.x), D.tid.map(TI.y)
        days = set(D.time.dt.strftime('%Y-%m-%d'))
        Bd = B[B.t.dt.strftime('%Y-%m-%d').isin(days)].reset_index(drop=True)
        remaining = [T for T in tp if T['tid'] not in (ex or set())]
        keep = not_template_event(Bd.t, template_times(remaining))
        m, _ = match(Bd, D)
        for lab, sel in (('all', np.ones(len(Bd), bool)), ('after first 24 h', (Bd.t > pd.Timestamp('2022-12-21 10:35')).values)):
            out.append(dict(mode=mode, period=lab, K=k_final(), n_bench=int(sel.sum()), recall=float((m[sel] >= 0).mean()),
                            n_bench_nontemplate=int((sel & keep).sum()), recall_nontemplate=float((m[sel & keep] >= 0).mean()),
                            n_ours=len(D)))
    R = pd.DataFrame(out)
    R.to_csv(f'{C.OUT}/bench_mohanna_leaveout.csv', index=False)
    print(R.to_string())


def regress(a):
    """weekly counts of detections won by templates at the swarm location (x 24-34 km, |y| < 6 km), from the saved
    candidates with (1) the production rule and (2) the 2014 rule (9 x MAD, >= 6 windows, no station rule), against the
    reviewed 2014 scan (data/sci/fortuna2014_tremor/swarm_onset_weekly.csv)."""
    import glob
    import sci_fd_mf_scan as S
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp]).set_index('tid')
    sw = set(TI.index[(TI.x >= 24) & (TI.x <= 34) & (TI.y.abs() < 6) & (TI.group == 'box')])
    out = {}
    for f in sorted(glob.glob(f'{C.BASE}/scan/{a.tag}/*_cand.parquet')):
        c = pd.read_parquet(f)
        if not len(c):
            continue
        for rule, keep in (('new_rule', c.is_det), ('rule_2014', (c.ratio >= 1) & (c.nwin >= 6))):
            d = S.dedupe_fast(c[keep], S.DEDUP)
            d = d[d.tid.isin(sw)]
            out.setdefault(rule, []).append(d.time)
    w = pd.DataFrame({k: pd.concat(v).dt.to_period('W-SUN').dt.start_time.value_counts() for k, v in out.items()}).fillna(0)
    ref = pd.read_csv(f'{C.ROOT}/data/sci/fortuna2014_tremor/swarm_onset_weekly.csv', parse_dates=['week_start']).set_index('week_start')
    R = ref.join(w, how='outer').fillna(0).loc['2013-11-01':'2014-04-30']
    R.to_csv(f'{C.OUT}/regress_fortuna_weekly.csv')
    print(f'{len(sw)} swarm-location templates')
    print(R.astype(int).to_string())


AFTERSHOCK_DAYS = ['2021-12-20', '2022-12-20', '2022-12-21', '2022-12-28', '2024-12-05', '2024-12-06']


def false_rates(a):
    """review A2: shifted-CC and time-reversed-template false detections (9 x MAD + station rule, deduped, won by a box
    template) on the pilot days, aftershock days separately; threshold rule of the amendment criteria; per quality tier
    (HIGH without the relative-location criterion, which needs the window lags of the null runs: an upper bound)."""
    import glob
    import json
    import sci_fd_mf_scan as S
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    grp = {T['tid']: T['group'] for T in tp}
    pil = open(f'{C.BASE}/pilot_days.txt').read().split()
    rows = []
    for d in pil:
        r = dict(day=d, aftershock=d in AFTERSHOCK_DAYS)
        for kind in ('cand', 'nullcand', 'revcand'):
            f = f'{C.BASE}/scan/{a.tag}/{d}_{kind}.parquet'
            c = pd.read_parquet(f) if os.path.exists(f) else pd.DataFrame()
            for K in np.arange(9.0, 14.01, 0.5):
                if len(c):
                    m = c.is_det & (c.ratio * S.K >= K - 1e-9)
                    dd = S.dedupe_fast(c[m], S.DEDUP)
                    r[f'{kind}_K{K:g}'] = int((dd.tid.map(grp) == 'box').sum())
                else:
                    r[f'{kind}_K{K:g}'] = 0
            if len(c):
                dd = S.dedupe_fast(c[c.is_det], S.DEDUP)
                dd = dd[dd.tid.map(grp) == 'box']
                nonpb = [f'cc_{x}' for x in C.CODES if C.KIND[x] != 'pb' and f'cc_{x}' in dd]
                n3 = (dd[nonpb] >= S.CCSTA).sum(axis=1)
                nst_day = len({'.'.join(ch.split('.')[:2]) for ch in json.load(open(f'{C.BASE}/scan/{a.tag}/{d}_qc.json'))['channels']})
                # HIGH without the relative-location criterion (not computed for null runs): an upper bound
                hi = (dd.ratio * S.K >= 12) & (dd.nsta >= 6) & (n3 >= 3) & (nst_day >= 10)
                tier = np.where(hi, 'HIGH', np.where(dd.nsta >= 5, 'MEDIUM', 'LOW'))
                for t in ('HIGH', 'MEDIUM', 'LOW'):
                    r[f'{kind}_{t}'] = int((tier == t).sum())
            else:
                for t in ('HIGH', 'MEDIUM', 'LOW'):
                    r[f'{kind}_{t}'] = 0
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(f'{C.OUT}/dense_false_rates.csv', index=False)
    tiers = R.groupby('aftershock')[[f'{k}_{t}' for k in ('cand', 'nullcand', 'revcand') for t in ('HIGH', 'MEDIUM', 'LOW')]].sum()
    tiers.index = ['quiet days' if not x else 'aftershock days' for x in tiers.index]
    tiers.to_csv(f'{C.OUT}/dense_false_by_tier.csv')
    print(tiers.T.to_string())
    K_final = 9.0
    pooled = R['nullcand_K9'].sum() / len(R)
    if pooled > 0.63:
        for K in np.arange(9.5, 14.01, 0.5):
            if R[f'nullcand_K{K:g}'].sum() / len(R) <= 0.32:
                K_final = K
                break
    out = dict(pooled_shift_per_day=pooled, K_final=K_final,
               shift_aftershock=int(R[R.aftershock].nullcand_K9.sum()), shift_other=int(R[~R.aftershock].nullcand_K9.sum()),
               rev_aftershock=int(R[R.aftershock].revcand_K9.sum()), rev_other=int(R[~R.aftershock].revcand_K9.sum()),
               real_aftershock=int(R[R.aftershock].cand_K9.sum()), real_other=int(R[~R.aftershock].cand_K9.sum()),
               n_aftershock_days=int(R.aftershock.sum()), n_other_days=int((~R.aftershock).sum()))
    import json
    json.dump(out, open(f'{C.OUT}/dense_threshold_rule.json', 'w'), indent=1)
    print(R[['day', 'aftershock', 'cand_K9', 'nullcand_K9', 'revcand_K9']].to_string())
    print(out)


def fortuna_onebyone(a):
    """review A4: one-by-one (+-2 s) recall of the reviewed 2014 swarm-location detections by any new box-template
    detection; by old ratio class; onset week of the new swarm-location detections."""
    import glob
    import sci_fortuna_tremor_common as FT
    from sci_fortuna_tremor_mf import dedupe as old_dedupe
    O = f'{C.ROOT}/data/sci/fortuna2014_tremor'
    T = pd.read_csv(f'{O}/mf_swarm_templates.csv', parse_dates=['t'])
    TL = pd.read_csv(f'{O}/mf_lfe_templates.csv', parse_dates=['t'])
    sw_ids = set(T[(T.group == 'fault_box') & T.x.between(24, 34) & (T.y.abs() < 6)].id)
    lf_ids = set(TL[FT.near_fault(TL.x, TL.y, TL.dep)].id)
    Sd = pd.read_csv(f'{O}/mf_swarm_detections.csv')
    Ld = pd.read_csv(f'{O}/mf_lfe_detections.csv')
    Dold = pd.concat([Sd[Sd.template.isin(sw_ids)], Ld[Ld.template.isin(lf_ids)]], ignore_index=True)
    Dold['time'] = pd.to_datetime(Dold.time, format='mixed')
    Dold = old_dedupe(Dold, 3.0)
    Dold = Dold[(Dold.time >= '2013-11-01') & (Dold.time < '2014-05-01')].reset_index(drop=True)
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    TI = pd.DataFrame([{k: v for k, v in T_.items() if k != 'windows'} for T_ in tp]).set_index('tid')
    N = dets_at_k(a.tag)
    N = N[N.tid.map(TI.group) == 'box'].sort_values('time').reset_index(drop=True)
    print(f'final threshold K = {k_final()} x MAD (from _detcand)')
    nt = N.time.values.astype('datetime64[ns]').astype(np.int64)
    ot = Dold.time.values.astype('datetime64[ns]').astype(np.int64)
    lo, hi = np.searchsorted(nt, ot - 2_000_000_000), np.searchsorted(nt, ot + 2_000_000_000, 'right')
    Dold['matched'] = hi > lo
    Dold['rclass'] = pd.cut(Dold.ratio, [1, 2, 3, 1e9], right=False, labels=['1-2', '2-3', '>=3'])
    rec = Dold.groupby('rclass', observed=True).matched.agg(['size', 'mean'])
    r2 = Dold[Dold.ratio >= 2].matched.mean()
    sw = (N.tid.map(TI.x).between(24, 34)) & (N.tid.map(TI.y).abs() < 6)
    wk = N[sw].time.dt.to_period('W-SUN').dt.start_time.value_counts().sort_index()
    onset = next((w for w, n in wk.items() if n >= 5 and w >= pd.Timestamp('2013-11-01')), None)
    # operational onset (code review 5, defined 2026-12-04 before use on production): first of >= 3 consecutive weeks
    # with >= 20 swarm-location detections
    wkf = wk.reindex(pd.date_range('2013-11-04', '2014-04-28', freq='W-MON'), fill_value=0)
    big = (wkf >= 20).astype(int)
    run3 = big.rolling(3).sum().shift(-2) == 3
    onset_op = run3[run3].index.min() if run3.any() else None
    print(f'operational onset (first of >= 3 consecutive weeks with >= 20): {onset_op}')
    miss = Dold[(Dold.ratio >= 2) & ~Dold.matched][['time', 'template', 'ratio', 'meancc']]
    qc = {}
    for f in glob.glob(f'{C.BASE}/scan/{a.tag}/*_qc.json'):
        import json
        qc[os.path.basename(f)[:10]] = len({'.'.join(c.split('.')[:2]) for c in json.load(open(f))['channels']})
    miss = miss.assign(n_sta_new=miss.time.dt.strftime('%Y-%m-%d').map(qc))
    Dold.to_csv(f'{C.OUT}/dense_fortuna_onebyone.csv', index=False)
    miss.to_csv(f'{C.OUT}/dense_fortuna_missed_ratio2.csv', index=False)
    wk.rename('new_swarm_location').to_csv(f'{C.OUT}/dense_fortuna_weekly.csv')
    print(rec)
    print(f'recall ratio>=2: {r2:.3f} (target >= 0.70); onset week (first >= 5 swarm-location): {onset}')
    print(wk['2013-12-23':'2014-03-31'].to_string())
    print('missed ratio>=2 by old template:', miss.template.value_counts().head(10).to_dict())


def footprint(a):
    """review A4: seismogenic area (0.5 x 0.5 km x-depth cells with any catalogued event) within 0.5 km of a box template;
    fraction of catalogued events (not templates) within 0.5 km of a template."""
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    bx = np.array([[T['x'], T['y'], T['z']] for T in tp if T['group'] == 'box'])
    tid = {str(T['id']).replace('nc', '') for T in tp}          # code review O4: ComCat ids without 'nc'
    cat = TP.comcat()
    cat = cat[TP.in_box(cat.x, cat.y, cat.z)]
    R0 = pd.read_csv(TP.RELOC)
    xy, _ = C.fault_frame()
    R0['x'], R0['y'] = xy(R0.lat.values, R0.lon.values)
    R0['z'] = R0.depth
    R0 = R0[TP.in_box(R0.x, R0.y, R0.z)]
    E = pd.concat([cat[['id', 'x', 'y', 'z']].assign(id=cat.id.str.replace('nc', '')), R0[['id', 'x', 'y', 'z']].assign(id=R0.id.astype(str))])
    E = E.drop_duplicates('id')
    E = E[~E.id.isin(tid)]
    d = np.sqrt(((E[['x', 'y', 'z']].values[:, None, :] - bx[None]) ** 2).sum(2)).min(1)
    E['dmin'] = d
    E['cell'] = (E.x // 0.5).astype(int).astype(str) + '_' + (E.z // 0.5).astype(int).astype(str)
    cells = E.groupby('cell').agg(x=('x', 'mean'), y=('y', 'mean'), z=('z', 'mean'))
    cd = np.sqrt(((cells[['x', 'y', 'z']].values[:, None, :] - bx[None]) ** 2).sum(2)).min(1)
    out = dict(n_events=len(E), frac_events_within_0p5=float((E.dmin <= 0.5).mean()), frac_events_within_1=float((E.dmin <= 1).mean()),
               n_cells=len(cells), frac_cells_within_0p5=float((cd <= 0.5).mean()), frac_cells_within_1=float((cd <= 1).mean()),
               n_box_templates=len(bx))
    import json
    json.dump(out, open(f'{C.OUT}/dense_footprint.json', 'w'), indent=1)
    print(out)


def inj_distance(a):
    """review A4: injection recovery by distance of the donor to the nearest box template."""
    import glob
    import json
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    bx = np.array([[T['x'], T['y'], T['z']] for T in tp if T['group'] == 'box'])
    I = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{C.BASE}/scan/{a.tag}/*_inj.parquet'))], ignore_index=True)
    dn = pd.read_csv(f'{C.OUT}/inject_donors.csv', dtype={'id': str}).set_index('id')
    P3 = dn.loc[I.donor.astype(str), ['x', 'y', 'z']].values
    I['dmin'] = np.sqrt(((P3[:, None, :] - bx[None]) ** 2).sum(2)).min(1)
    nst = {}
    for f in glob.glob(f'{C.BASE}/scan/{a.tag}/*_qc.json'):
        nst[os.path.basename(f)[:10]] = len({'.'.join(c.split('.')[:2]) for c in json.load(open(f))['channels']})
    I['n_sta'] = I.day.dt.strftime('%Y-%m-%d').map(nst)
    import sci_fd_mf_scan as S
    grp = {T['tid']: T['group'] for T in tp}
    I['found_9'] = I.found
    # code review 4 / O2: final K from the stored ratio, box-won matches only
    I['found'] = I.found & (I.ratio * S.K >= k_final() - 1e-9) & (I.tid.map(grp) == 'box')
    I['dbin'] = pd.cut(I.dmin, [0, 0.25, 0.5, 1, 2, 99])
    I['aftershock'] = I.day.dt.strftime('%Y-%m-%d').isin(AFTERSHOCK_DAYS)
    out = []
    for lab, g in (('M>1, not aftershock', I[(I.m_target > 1) & ~I.aftershock]), ('all M, not aftershock', I[~I.aftershock]),
                   ('M>1, aftershock days', I[(I.m_target > 1) & I.aftershock])):
        x = g.groupby('dbin', observed=False).found.agg(['size', 'mean']).reset_index().assign(set=lab)
        out.append(x)
    O = pd.concat(out)
    O.to_csv(f'{C.OUT}/dense_inj_distance.csv', index=False)
    I.to_csv(f'{C.OUT}/dense_injections_pilot.csv', index=False)
    print(O.to_string())
    print(I[(I.m_target > 1) & ~I.aftershock].groupby(pd.cut(I.n_sta, [0, 9, 11, 13])).found.agg(['size', 'mean']))


def continuity(a):
    """review change 3 / A1: per sensor / location / orientation change (data/sci/ferndale_mf/station_changes.csv) and
    channel: per template with >= 3 detections in each of the 60 days before and after, the median window CC at the
    template lag before vs after; channel step = median over templates; |step| > 0.1 -> split the channel at the change."""
    import glob
    ch = pd.read_csv(f'{C.OUT}/station_changes.csv', parse_dates=['time'])
    ch = ch[ch.change.str.contains('sensor|loc|orientation|gap') & (ch.time >= C.T0)]
    rows = []
    for (code, t), g in ch.groupby(['code', 'time']):
        days = pd.date_range((t - pd.Timedelta(days=60)).floor('D'), (t + pd.Timedelta(days=60)).floor('D'))
        fs = [f'{C.BASE}/scan/{a.tag}/{d:%Y-%m-%d}_win.parquet' for d in days]
        W = pd.concat([pd.read_parquet(f) for f in fs if os.path.exists(f) and os.path.getsize(f) > 0], ignore_index=True) if any(os.path.exists(f) for f in fs) else pd.DataFrame()
        if not len(W):
            rows.append(dict(code=code, time=t, chan='', n_tpl=0, step=np.nan))
            continue
        W = W[W.cid.str.startswith(code + '.')]
        W['after'] = W.time >= t
        for cid, h in W.groupby('cid'):
            st = []
            for tid, q in h.groupby('tid'):
                b, af = q[~q.after].cc0, q[q.after].cc0
                if len(b) >= 3 and len(af) >= 3:
                    st.append(af.median() - b.median())
            rows.append(dict(code=code, time=t, chan=cid, n_tpl=len(st), step=float(np.median(st)) if st else np.nan,
                             split=bool(st and abs(np.median(st)) > 0.1)))
    R = pd.DataFrame(rows)
    R.to_csv(f'{C.OUT}/channel_continuity.csv', index=False)
    print(R.to_string())


def precision_mag(a):
    """post-production review change 7: fraction of our unflagged fault detections on the Mohanna-window days matched to a
    Mohanna (Ferndale GrowClust) event (+-2 s, <= 5 km), by our magnitude and tier."""
    D = pd.read_csv(f'{C.OUT}/{a.tag}_catalog.csv', parse_dates=['time'], low_memory=False)
    B = bench_sets()['mohanna_ferndale']
    days = set(B.t.dt.strftime('%Y-%m-%d'))
    F = D[D.fault & ~D.flagged & D.time.dt.strftime('%Y-%m-%d').isin(days)].reset_index(drop=True)
    F = F.sort_values('time').reset_index(drop=True)
    bt = np.sort(B.t.values.astype('datetime64[ns]').astype(np.int64))
    Bs = B.sort_values('t').reset_index(drop=True)
    ft = F.time.values.astype('datetime64[ns]').astype(np.int64)
    lo, hi = np.searchsorted(bt, ft - 2_000_000_000), np.searchsorted(bt, ft + 2_000_000_000, 'right')
    F['matched'] = [bool(((np.hypot(Bs.x.values[l:h] - x, Bs.y.values[l:h] - y)) <= 5).any()) if h > l else False
                    for l, h, x, y in zip(lo, hi, F.x.values, F.y.values)]
    F['mbin'] = pd.cut(F.mag_mf, [-9, 0, 0.5, 1, 1.5, 2, 9])
    T = F.groupby('mbin', observed=True).matched.agg(['size', 'mean']).reset_index()
    T2 = F.groupby('tier').matched.agg(['size', 'mean']).reset_index()
    T.to_csv(f'{C.OUT}/bench_mohanna_precision_by_mag.csv', index=False)
    print(T.round(3).to_string())
    print(T2.round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['bench', 'leaveout', 'leaveout_bench', 'regress', 'false_rates', 'fortuna_onebyone',
                                     'footprint', 'inj_distance', 'continuity', 'precision_mag'])
    ap.add_argument('--tag', default='prod')
    a = ap.parse_args()
    {'bench': bench, 'leaveout': leaveout, 'leaveout_bench': leaveout_bench, 'regress': regress, 'false_rates': false_rates,
     'fortuna_onebyone': fortuna_onebyone, 'footprint': footprint, 'inj_distance': inj_distance,
     'continuity': continuity, 'precision_mag': precision_mag}[a.what](a)

#!/usr/bin/env python3
"""Final Ferndale fault-wide catalogues (coordinator 2026-12-05; revised after the final catalogues review,
plans/ferndale_fault_mf_code_review.md 'Final catalogues review') -> data/sci/ferndale_mf/final/ + README.md.

A  ferndale_mf_catalog.csv         every unflagged fault detection (data/sci/ferndale_mf/prod_catalog.csv: fault & ~flagged)
   ferndale_mf_catalog_robust.csv  the HIGH tier of it
B  ferndale_hypodd_reloc.csv       final fault-wide hypoDD (run 4: merged dt.cc, 100 sps where it passed, 40 sps otherwise;
                                   chunks / parameters of run 2 except the absolute cc cutoff in iteration sets 4-5)
                                   for HIGH + repeater-set events
C  ferndale_repeaters.csv / ferndale_repeater_families.csv   fixed_90 at 100 sps, STRICT variant (>= 3 votes and >= 4
                                   eligible stations, base rule), ALL families. Episodes = members separated by <= 1 day;
                                   per event in_burst / episode_id / window_overlap / window_contaminated; per family
                                   rep_type burst (one episode) / burst+repeater (a burst episode and repeats outside it) /
                                   repeater (no burst episode); rep_subtype (repeaters, on events) and episode_subtype
                                   (burst+repeater, on episodes): quasi-periodic (>= 5 events or episodes, CV (ddof 1) < 1,
                                   span >= 1 yr) / recurring (3-4, span >= 1 yr) / irregular / pair (two-episode);
                                   Poisson regularity p-values
   ferndale_colocated_all_fixed90.csv  the full fixed_90 family set (657) with the same labels, for reference
Inputs: prod_catalog.csv, repeaters/events_families.csv, repeaters/families_f100_90.csv, repeaters/f100_pairs_90.csv,
hypodd/reloc.csv (run 4), hypodd/run_stats.json, hypodd/rms_allcc.csv, hypodd/abs_cutoff_*.csv,
hypodd/family_pair_overlap_svd_f100.csv (+ _wrcc.csv: the earlier WRCC runs, for the error change),
completeness / visual-check tables.
Usage: python -I scripts/sci_fd_mf_final.py [--overlap-only]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402

FIN = f'{C.OUT}/final'
REP = f'{C.OUT}/repeaters'
REL = f'{C.OUT}/hypodd'
CONV = ('M', 'MM2018', 'R2016')
# --overlap-only (empirical-error review 2026-12-06): rebuild C family tables / counts / README only; A, B and the events
# file are computed in memory for the counts but not rewritten
WRITE_AB = '--overlap-only' not in sys.argv
# production shifted-CC null on every scanned day (scripts/checks_2026-12-05_final2.py nulltiers, 2026-12-05)
NULL = dict(days=4717, box_won=312, per_day=0.066, high_noloc=0, medium=154, low=139, low_station_days=19)


def episodes(g):
    """members sorted in time; episode = members separated by <= 1 day; in_burst = within 1 day of another member."""
    g = g.sort_values('time')
    ti = g.time.values.astype('datetime64[s]').astype(np.int64)
    gap = np.r_[np.inf, np.diff(ti)]
    ep = np.cumsum(gap > 86400) - 1
    nb = np.minimum(gap, np.r_[np.diff(ti), np.inf]) <= 86400
    return g.index.values, ep, nb


_POI = {}


def poisson_p(d):
    """p-value that the intervals d are more regular than random: P(CV_Poisson <= CV_obs) for the same number of intervals
    (CV with ddof 1; 20,000 simulated sets of exponential intervals; the CV does not depend on the rate)."""
    d = np.asarray(d, float)
    if len(d) < 2 or d.mean() <= 0:
        return np.nan
    n = len(d)
    if n not in _POI:
        x = np.random.default_rng(1000 + n).exponential(size=(20000, n))
        _POI[n] = np.sort(x.std(1, ddof=1) / x.mean(1))
    return float(np.searchsorted(_POI[n], d.std(ddof=1) / d.mean(), 'right') / len(_POI[n]))


def rec_stats(t):
    """times -> (mean interval d, CV with ddof 1, span d, Poisson regularity p)."""
    t = np.sort(np.asarray(t, 'datetime64[ns]').astype(np.int64)) / 86400e9
    d = np.diff(t)
    span = float(t[-1] - t[0]) if len(t) else np.nan
    cv = float(np.std(d, ddof=1) / np.mean(d)) if len(d) >= 2 and np.mean(d) > 0 else np.nan
    return (float(np.mean(d)) if len(d) else np.nan), cv, span, poisson_p(d)


def subtype(n, cv, span):
    """review item 2: quasi-periodic needs >= 5 events (or episodes); 3-4 recurring over >= 1 yr = recurring."""
    if n == 2:
        return 'pair'
    if n >= 5 and cv < 1.0 and span >= 365:
        return 'quasi-periodic'
    if 3 <= n <= 4 and span >= 365:
        return 'recurring'
    return 'irregular'


def family_labels(E, col):
    """episodes, rep_type, subtypes and recurrence statistics of every family in column col of E (in place: in_burst,
    episode_id) -> DataFrame indexed by family."""
    E['in_burst'] = False
    E['episode_id'] = -1
    rows = []
    for f, g in E[E[col] >= 0].groupby(col):
        idx, ep, nb = episodes(g)
        E.loc[idx, 'episode_id'] = ep
        E.loc[idx, 'in_burst'] = nb
        g = E.loc[idx]
        sizes = np.bincount(ep)
        n_ep, n_bep, n_iso = len(sizes), int((sizes >= 2).sum()), int((sizes == 1).sum())
        rtype = 'repeater' if n_bep == 0 else 'burst' if n_ep == 1 else 'burst+repeater'
        mrec, cv, span, pp = rec_stats(g.time.values)
        t_ep = g.groupby(ep).time.min().values              # first event of each episode
        emrec, ecv, espan, epp = rec_stats(t_ep)
        rows.append(dict(family=f, rep_type=rtype,
                         rep_subtype=subtype(len(g), cv, span) if rtype == 'repeater' else '',
                         episode_subtype=('pair' if n_ep == 2 else subtype(n_ep, ecv, espan)) if rtype == 'burst+repeater' else '',
                         n=len(g), n_episodes=n_ep, n_burst_episodes=n_bep, n_isolated=n_iso, first=g.time.min(),
                         last=g.time.max(), span_d=span, mean_recurrence_d=mrec, cv=cv,
                         poisson_p=pp if rtype == 'repeater' else np.nan,
                         episode_mean_recurrence_d=emrec if rtype == 'burst+repeater' else np.nan,
                         episode_cv=ecv if rtype == 'burst+repeater' else np.nan,
                         episode_span_d=espan if rtype == 'burst+repeater' else np.nan,
                         episode_poisson_p=epp if rtype == 'burst+repeater' else np.nan,
                         burst_frac=float(nb.mean())))
    return pd.DataFrame(rows).set_index('family')


def contaminated(R, D):
    """window_contaminated: a detection of the MF catalogue (any tier / template / flag) at least as large as the event,
    with origin 2-25 s after it (inside the long CC window: P - 1 s .. S + >= 5 s)."""
    t = D.time.values.astype('datetime64[ns]').astype(np.int64)
    o = np.argsort(t)
    t, m = t[o], np.nan_to_num(D.mag_mf.values[o], nan=-9)
    tv = R.time.values.astype('datetime64[ns]').astype(np.int64)
    a, b = np.searchsorted(t, tv + 2_000_000_000), np.searchsorted(t, tv + 25_000_000_000, 'right')
    mv = R.mag_mf.values
    return np.array([bool((m[i:j] >= mv[k]).any()) if j > i else False for k, (i, j) in enumerate(zip(a, b))])


def main():
    os.makedirs(FIN, exist_ok=True)
    _, ll = C.fault_frame()
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    E = pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'], low_memory=False)
    X = pd.read_csv(f'{REL}/reloc.csv', parse_dates=['time'])
    # ------------------------------------------------------------------ A
    A = D[D.fault & ~D.flagged].copy()
    A['lat'], A['lon'] = ll(A.x.values, A.y.values)
    A['depth'] = A.z
    key = lambda d: d.time.astype(str) + '_' + d.tid.astype(int).astype(str)      # noqa: E731
    A['key'], X['key'], E['key'] = key(A), key(X), key(E)
    Xr = X[X.relocated].drop_duplicates('key').set_index('key')
    A['hdd_lat'], A['hdd_lon'], A['hdd_depth'] = A.key.map(Xr.lat), A.key.map(Xr.lon), A.key.map(Xr.depth)
    A['reloc'] = A.hdd_lat.notna()
    Ek = E.drop_duplicates('key').set_index('key')
    for c_, src in (('family_fixed90', 'f100_90_primary'), ('family_strict', 'f100_90s_primary')):
        A[c_] = A.key.map(Ek[src]).fillna(-1).astype(int)
    # review item 6: post_mainshock_24h is always False here (those detections are flagged and excluded) -> dropped
    colsA = ['time', 'tier', 'x', 'y', 'z', 'lat', 'lon', 'depth', 'hdd_lat', 'hdd_lon', 'hdd_depth', 'reloc', 'mag_mf',
             'nsta', 'nwin', 'meancc', 'ratio', 'cat_id', 'cat_mag', 'tpl_id', 'tepoch', 'footprint', 'd_tpl_near',
             'family_fixed90', 'family_strict']
    A = A.sort_values('time')
    if WRITE_AB:
        A[colsA].rename(columns={'nsta': 'n_sta', 'nwin': 'n_windows'}).to_csv(f'{FIN}/ferndale_mf_catalog.csv', index=False)
    AR = A[A.tier == 'HIGH']
    if WRITE_AB:
        AR[colsA].rename(columns={'nsta': 'n_sta', 'nwin': 'n_windows'}).to_csv(f'{FIN}/ferndale_mf_catalog_robust.csv', index=False)
    # ------------------------------------------------------------------ B
    xy, _ = C.fault_frame()
    B = X[X.relocated].copy()
    B['x_fault'], B['y_fault'] = xy(B.lat.values, B.lon.values)
    B = B[['hid', 'time', 'tid', 'tier', 'mag_mf', 'x', 'y', 'z', 'lat', 'lon', 'depth', 'x_fault', 'y_fault', 'chunk']].rename(
        columns={'x': 'x_mf', 'y': 'y_mf', 'z': 'z_mf'})
    if WRITE_AB:
        B.to_csv(f'{FIN}/ferndale_hypodd_reloc.csv', index=False)
    # ------------------------------------------------------------------ C
    P = pd.read_csv(f'{REP}/f100_pairs_90.csv')
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')
    # empirical-error pass (stage famemp; final catalogues re-check): replaces the provisional SVD-only classes when present
    EMP = f'{REL}/family_pair_overlap_emp_f100.csv'
    Oe = pd.read_csv(EMP) if os.path.exists(EMP) else None
    Ff_emp = pd.read_csv(f'{REL}/family_overlap_emp_f100.csv') if os.path.exists(f'{REL}/family_overlap_emp_f100.csv') else None
    Ff = pd.read_csv(f'{REP}/families_f100_90.csv', index_col=0)
    col = 'f100_90s_primary'
    hloc = X[X.relocated & (X.rep_k >= 0)].set_index('rep_k')          # rep_k = -1: not in the repeater event set
    E['window_contaminated'] = False
    m_rep = (E[col] >= 0).values
    E.loc[m_rep, 'window_contaminated'] = contaminated(E[m_rep], D)
    # the 657-family set: same labels (computed first; the strict call below sets in_burst / episode_id for the strict set)
    Lall = family_labels(E, 'f100_90_primary')
    L = family_labels(E, col)
    rows = []
    for f, g in E[E[col] >= 0].groupby(col):
        ks = set(g.k)
        pa = P[P.strict & P.ki.isin(ks) & P.kj.isin(ks)]
        pall = P[P.ki.isin(ks) & P.kj.isin(ks)]                # every accepted fixed_90 pair among the members
        op = O[O.i.isin(ks) & O.j.isin(ks)]
        h = hloc.reindex(g.k)
        row = dict(family=f, mag_min=g.mag_mf.min(), mag_median=g.mag_mf.median(), mag_max=g.mag_mf.max(),
                   x_mf=g.x.median(), y_mf=g.y.median(), z_mf=g.z.median(),
                   hdd_lat=h.lat.mean(), hdd_lon=h.lon.mean(), hdd_depth=h.depth.mean(), n_relocated=int(h.lat.notna().sum()),
                   edge=bool(g.x.median() < -10 or (g.x < -15).any()),
                   extends_fixed90=','.join(str(v) for v in sorted(set(g.old_fixed_90[g.old_fixed_90 >= 0]))),
                   parent_fixed90_family=int(g.f100_90_primary.mode().iloc[0]),
                   pairs=len(pa), n_eligible_median=float(pa.n_eligible.median()) if len(pa) else np.nan,
                   n_eligible_min=int(pa.n_eligible.min()) if len(pa) else np.nan,
                   n_all_f90_pairs=len(pall), frac_all_f90_pairs_2of2=float(pall.two_of_two.mean()) if len(pall) else np.nan,
                   n_window_overlap=int(g.overlap.sum()), n_window_contaminated=int(g.window_contaminated.sum()),
                   pairs_relocated_svd=len(op), median_sep_m=float(op.sep_m.median()) if len(op) else np.nan,
                   median_err2s_m=float(2 * op.sig1_m.median()) if len(op) else np.nan)
        sfx = '_svd_only' if Oe is not None else ''
        for cn in CONV:
            for sc in ('1x', '2x'):
                c_ = f'class_{cn}_3MPa_{sc}'
                row[f'overlap_{cn}_3MPa_{sc}{sfx}'] = op[c_].value_counts().idxmax() if (len(op) and c_ in op) else 'unclassified'
        if Oe is not None:
            oe = Oe[Oe.i.isin(ks) & Oe.j.isin(ks)]
            row.update(pairs_relocated_emp=len(oe), median_sep_emp_m=float(oe.sep_m.median()) if len(oe) else np.nan,
                       median_e_emp_m=float(oe.e_m.median()) if len(oe) else np.nan)
            for cn in CONV:
                c_ = f'class_{cn}_3MPa_emp2x'
                row[f'overlap_{cn}_3MPa_2x'] = oe[c_].value_counts().idxmax() if len(oe) else 'unclassified'
                c_ = f'class_{cn}_3MPa_emp2x_x1sigma'                 # not conservative (sigma of the x 1 run only)
                row[f'overlap_{cn}_3MPa_2x_x1sigma'] = oe[c_].value_counts().idxmax() if len(oe) else 'unclassified'
        rows.append(row)
    S = L.join(pd.DataFrame(rows).set_index('family')).reset_index()
    # final catalogues re-check: the overlap classes rest on per-family formal SVD errors, which are unstable -> provisional
    if Oe is None:
        S['overlap_provisional'] = True
    S.to_csv(f'{FIN}/ferndale_repeater_families.csv', index=False)
    for old in ('ferndale_colocated_bursts.csv',):
        if os.path.exists(f'{FIN}/{old}'):
            os.remove(f'{FIN}/{old}')
    ev_cols = ['k', 'time', 'tid', 'tier', 'mag_mf', 'x', 'y', 'z', 'cat_id', 'old_fixed_90', 'f100_90_primary', col,
               'in_burst', 'episode_id', 'overlap', 'window_contaminated']
    R = E[E[col] >= 0][ev_cols].rename(columns={col: 'family', 'f100_90_primary': 'family_fixed90_all',
                                                'overlap': 'window_overlap'})
    R['hdd_lat'], R['hdd_lon'], R['hdd_depth'] = R.k.map(hloc.lat), R.k.map(hloc.lon), R.k.map(hloc.depth)
    for c_ in ('rep_type', 'rep_subtype', 'episode_subtype'):
        R[c_] = R.family.map(S.set_index('family')[c_])
    if WRITE_AB:
        R.drop(columns=['k']).sort_values(['family', 'time']).to_csv(f'{FIN}/ferndale_repeaters.csv', index=False)
    # the 657-family set with the same labels (stale event-level recurrence columns of final_tables replaced)
    Ff = Ff.drop(columns=[c for c in ('recurrence_class', 'cv', 'span_d', 'burst_frac') if c in Ff.columns]).join(Lall.drop(
        columns=['n', 'first', 'last']))
    if os.path.exists(f'{REL}/family_overlap_emp_f100.csv'):
        Fe = pd.read_csv(f'{REL}/family_overlap_emp_f100.csv').set_index('fam')
        Ff = Ff.join(Fe[[c_ for c_ in Fe.columns if c_.startswith('class_')] + ['median_e_m']].rename(columns={'median_e_m': 'median_e_emp_m'}))
    Ff.to_csv(f'{FIN}/ferndale_colocated_all_fixed90.csv')
    # ------------------------------------------------------------------ counts
    rep, br, bu = S[S.rep_type == 'repeater'], S[S.rep_type == 'burst+repeater'], S[S.rep_type == 'burst']
    only_wo = S[S.n_window_overlap == S.n]
    clean2 = S[(S.n - S.n_window_contaminated) >= 2]
    counts = dict(A_all=len(A), A_by_tier=A.tier.value_counts().to_dict(), A_relocated=int(A.reloc.sum()), A_robust=len(AR),
                  B_relocated=len(B), C_families=len(S), C_events=len(R),
                  C_by_rep_type=S.rep_type.value_counts().to_dict(),
                  C_events_by_rep_type=R.rep_type.value_counts().to_dict(),
                  C_repeater_subtypes=rep.rep_subtype.value_counts().to_dict(),
                  C_repeater_subtype_events=R[R.rep_type == 'repeater'].rep_subtype.value_counts().to_dict(),
                  C_burst_repeater_episode_subtypes=br.episode_subtype.value_counts().to_dict(),
                  C_quasi_periodic_poisson_p_lt_0p05=int(((rep.rep_subtype == 'quasi-periodic') & (rep.poisson_p < 0.05)).sum()),
                  C_episode_quasi_periodic_poisson_p_lt_0p05=int(((br.episode_subtype == 'quasi-periodic') & (br.episode_poisson_p < 0.05)).sum()),
                  C_burst_doublets=int((bu.n == 2).sum()), C_burst_families=len(bu),
                  C_isolated_events=int((~R.in_burst).sum()), C_burst_events=int(R.in_burst.sum()),
                  C_episodes=int(S.n_episodes.sum()), C_burst_episodes=int(S.n_burst_episodes.sum()),
                  C_edge_families=int(S.edge.sum()), C_extend_existing=int((S.extends_fixed90.fillna('') != '').sum()),
                  C_frac_all_f90_pairs_2of2=float((S.frac_all_f90_pairs_2of2 * S.n_all_f90_pairs).sum() / S.n_all_f90_pairs.sum()),
                  C_window_overlap_events=int(R.window_overlap.sum()), C_window_contaminated_events=int(R.window_contaminated.sum()),
                  C_families_only_window_overlap=only_wo.family.tolist(),
                  C_families_with_contaminated=int((S.n_window_contaminated > 0).sum()),
                  C_families_ge2_clean_members=len(clean2),
                  all_fixed90_families=len(Ff), all_fixed90_by_rep_type=Ff.rep_type.value_counts().to_dict(),
                  all_fixed90_repeater_subtypes=Ff[Ff.rep_type == 'repeater'].rep_subtype.value_counts().to_dict())
    if Oe is None:
        for cn in CONV:
            for sc in ('1x', '2x'):
                counts[f'C_overlap_{cn}_3MPa_{sc}'] = S[f'overlap_{cn}_3MPa_{sc}'].value_counts().to_dict()
    else:
        counts['overlap_mode'] = 'empirical'
        for cn in CONV:
            counts[f'C_overlap_{cn}_3MPa_2x'] = S[f'overlap_{cn}_3MPa_2x'].value_counts().to_dict()
            counts[f'C_overlap_{cn}_3MPa_2x_x1sigma'] = S[f'overlap_{cn}_3MPa_2x_x1sigma'].value_counts().to_dict()
            counts[f'all657_demonstrated_{cn}'] = int((Ff_emp[f'class_{cn}_3MPa_emp2x'] == 'demonstrated').sum()) if Ff_emp is not None else None
            counts[f'pairs_demonstrated_{cn}'] = int((Oe[f'class_{cn}_3MPa_emp2x'] == 'demonstrated').sum())
            counts[f'pairs_demonstrated_{cn}_x1sigma'] = int((Oe[f'class_{cn}_3MPa_emp2x_x1sigma'] == 'demonstrated').sum())
            for sc in ('1x', '2x'):
                counts[f'C_overlap_{cn}_3MPa_{sc}_svd_only'] = S[f'overlap_{cn}_3MPa_{sc}_svd_only'].value_counts().to_dict()
            ch = S[f'overlap_{cn}_3MPa_2x'] != S[f'overlap_{cn}_3MPa_2x_svd_only']
            counts[f'C_class_change_{cn}'] = int(ch.sum())
            counts[f'C_class_transitions_{cn}'] = {f'{a_} -> {b_}': int(n) for (a_, b_), n in
                                                   S[ch].groupby([f'overlap_{cn}_3MPa_2x_svd_only', f'overlap_{cn}_3MPa_2x']).size().items()}
        CT = pd.read_csv(f'{REL}/famemp_cutoffs.csv')
        counts['emp_stats'] = dict(pairs=len(Oe), median_sep_m=float(Oe.sep_m.median()), median_2sigma_svd_m=float(2 * Oe.sig1_m.median()),
                                   median_cutoff_spread_m=float(Oe.sep_spread_m.median()),
                                   p90_cutoff_spread_m=float(Oe.sep_spread_m.quantile(.9)), median_e_m=float(Oe.e_m.median()),
                                   frac_spread_gt_2sigma=float((Oe.sep_spread_m > 2 * Oe.sig1_m).mean()),
                                   median_2sigma_max_m=float(2 * Oe.sig_max_m.median()),
                                   frac_sigma_varies_gt_2x=float((Oe[['sig_080', 'sig1_m', 'sig_125']].max(1) >
                                                                  2 * Oe[['sig_080', 'sig1_m', 'sig_125']].min(1)).mean()),
                                   c0_median_ms=float(1000 * CT.c0_s.median()), c0_p10_ms=float(1000 * CT.c0_s.quantile(.1)),
                                   c0_p90_ms=float(1000 * CT.c0_s.quantile(.9)),
                                   chunk_cutoff_binding=float((CT.chunk_cutoff_s >= CT.fam_cutoff_s).mean()))
    # SVD error / separation change: absolute cutoff (now) vs the earlier WRCC 6 / 4 runs
    if os.path.exists(f'{REL}/family_pair_overlap_svd_f100_wrcc.csv'):
        Ow = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100_wrcc.csv')
        m = O.merge(Ow, on=['i', 'j'], suffixes=('', '_w'))
        counts['svd_change_vs_wrcc'] = dict(
            pairs_now=len(O), pairs_before=len(Ow), pairs_both=len(m),
            median_err2s_now_m=float(2 * O.sig1_m.median()), median_err2s_before_m=float(2 * Ow.sig1_m.median()),
            median_err_ratio=float((m.sig1_m / m.sig1_m_w).median()),
            median_sep_now_m=float(O.sep_m.median()), median_sep_before_m=float(Ow.sep_m.median()),
            median_sep_ratio=float((m.sep_m / m.sep_m_w).median()),
            pairs_sep_change_gt_100m=float((np.abs(m.sep_m - m.sep_m_w) > 100).mean()),
            class_change_M_2x=float((m.class_M_3MPa_2x != m.class_M_3MPa_2x_w).mean()))
    json.dump(counts, open(f'{FIN}/counts.json', 'w'), indent=1, default=str)
    print(json.dumps(counts, indent=1, default=str))


def write_readme():
    c = json.load(open(f'{FIN}/counts.json'))
    rs = json.load(open(f'{REL}/run_stats.json'))
    st = pd.read_csv(f'{REL}/run_stats.csv')
    ra = pd.read_csv(f'{REL}/rms_allcc.csv').set_index('chunk')
    cut = pd.read_csv(f'{REL}/abs_cutoff_chunks.csv').set_index('chunk')
    cutf = pd.read_csv(f'{REL}/abs_cutoff_families.csv')
    cr = pd.read_csv(f'{C.OUT}/completeness_regime.csv')
    m90 = {r.regime: r.M90 for r in cr[~cr.aftershock_day & ~cr.regime.str.startswith('year')].itertuples()}
    vis = pd.read_csv(f'{C.OUT}/visual_check_summary.csv', index_col=0)
    fr = lambda k: (vis.loc[k, 'earthquake'] / vis.loc[k].sum()) if k in vis.index else np.nan      # noqa: E731
    sv = c.get('svd_change_vs_wrcc', {})
    emp = c.get('overlap_mode') == 'empirical'
    ov = lambda cn, sc: c[f'C_overlap_{cn}_3MPa_{sc}' + ('_svd_only' if emp else '')]      # noqa: E731
    ove = lambda cn: c.get(f'C_overlap_{cn}_3MPa_2x', {})                                    # noqa: E731
    dem = lambda cn, sc: ov(cn, sc).get('demonstrated', 0)                # noqa: E731
    L = []
    w = L.append
    w('# Ferndale fault-wide template-matching catalogues, 2014-01-01 .. 2026-11-30')
    w('')
    w('Release of 2026-12-05, built by scripts/sci_fd_mf_final.py after the final catalogues review '
      '(plans/ferndale_fault_mf_code_review.md). Raw waveforms are not here.')
    w('')
    w('Coordinates: x = along the Ferndale fault (azimuth 72.3 deg), y = across, z = depth (km); fault frame of '
      'scripts/poster_ferndale_fault_slip.py. Times are UTC. mag_mf = template-relative magnitude on the NCSN Md/ML scale '
      '(M = M_template + 0.710 log10 amplitude ratio; Mohanna-derived templates anchored by RMS ratios to catalogue templates).')
    w('')
    w('## A. Earthquake catalogue')
    w('')
    w(f'- **ferndale_mf_catalog.csv**: every unflagged fault detection ({c["A_all"]:,}; HIGH {c["A_by_tier"].get("HIGH", 0):,}, '
      f'MEDIUM {c["A_by_tier"].get("MEDIUM", 0):,}, LOW {c["A_by_tier"].get("LOW", 0):,}).')
    w('  - Detection: 1,260 box templates and 248 guard templates; 9.5 x MAD of the daily network-mean CC; >= 4 stations with '
      'CC >= 0.3, >= 2 of them non-PB; the best template within +-3 s wins.')
    w('  - Fault: won by a box template, not within +-5 s of a ComCat event outside the box, and not relocated > 3 km from its '
      'template.')
    w('  - Unflagged means none of these:')
    w('    - a teleseism window (global M >= 6.5, or M >= 5.5 within 1000 km);')
    w('    - a regional window (M >= 3 within 300 km, outside the box);')
    w('    - a day with < 10 of the 13 fixed stations;')
    w('    - a secondary-phase re-detection 3-30 s after a larger event;')
    w('    - the first 24 h after M >= 5.5 within 100 km.')
    w(f'  - {c["A_relocated"]:,} detections have a final hypoDD location (B covers HIGH plus the repeater event set).')
    w(f'- **ferndale_mf_catalog_robust.csv**: the HIGH tier ({c["A_robust"]:,}).')
    w('  - HIGH: peak >= 12 x MAD (ratio >= 1.333); >= 6 stations, incl. >= 3 non-PB, with CC >= 0.3; a relative location '
      '<= 3 km from the template; a day with >= 10 stations.')
    w(f'  - **False detections (production null).** The shifted-CC null (each window\'s CC trace shifted by a random 30-300 s '
      f'before stacking) ran on every scanned day ({NULL["days"]:,} days):')
    w(f'    - {NULL["box_won"]} box-won detections at 9.5 x MAD, i.e. {NULL["per_day"]:.2f} per day;')
    w(f'    - {NULL["high_noloc"]} meet the HIGH criteria. This is an upper bound: the null runs have no relative location;')
    w(f'    - on days with >= 10 stations: {NULL["medium"]} MEDIUM ({NULL["medium"] / c["A_by_tier"]["MEDIUM"]:.1%} of the real '
      f'MEDIUM) and {NULL["low"]} LOW ({NULL["low"] / c["A_by_tier"]["LOW"]:.1%} of the real LOW);')
    w(f'    - the other {NULL["low_station_days"]} fall on < 10-station days, which are flagged.')
    w('  - Note: in the earlier 19-day dense pilot (9 x MAD, HIGH without the location criterion), the shifted-CC null and '
      'time-reversed templates also gave 0 HIGH against 4,954 HIGH detections. Time-reversed templates ran only on the pilot '
      'days and on every 100th day.')
    w(f'  - Completeness inside the template footprint (held-out event injections): M90 = {m90.get(">=12", np.nan):.2f} on '
      f'days with >= 12 stations and {m90.get("10-11", np.nan):.2f} with 10-11 stations.')
    w(f'  - **MEDIUM is a candidate tier.** In a blind visual check, {fr("detection_MEDIUM"):.0%} of MEDIUM and '
      f'{fr("detection_LOW"):.0%} of LOW detections were judged earthquakes. All 15 injections were judged earthquakes, and '
      '0 of 15 shifted-CC triggers.')
    w('- Columns:')
    w('  - time; tier; x, y, z and lat, lon, depth (template location + relative location);')
    w('  - hdd_lat, hdd_lon, hdd_depth: final hypoDD location; reloc: True if relocated;')
    w('  - mag_mf; n_sta (stations with CC >= 0.3); n_windows; meancc;')
    w('  - ratio = mean CC / (9 x MAD), so 9.5 x MAD = 1.056;')
    w('  - cat_id, cat_mag: matched ComCat event (|dt| <= 2 s, <= 5 km);')
    w('  - tpl_id; tepoch: template before / after the 2022 M6.4;')
    w('  - footprint, d_tpl_near (km): distance to the nearest template;')
    w('  - family_fixed90: 100-sps co-located family; family_strict: strict repeater family (-1 = none).')
    w('  - post_mainshock_24h is dropped: those detections are excluded, so it was always False.')
    w('- Caveats:')
    w('  - Template matching finds events only near templates. Recovery (M > 1, held-out events) is 98 / 94 / 86 / 73 / 40 % '
      'at 0-0.25 / 0.25-0.5 / 0.5-1 / 1-2 / > 2 km from the nearest template.')
    w('  - The fixed-station count falls after 2022-03 (KCO EHZ ends; gaps at KCT, KMPB, KHMB). 2025-26 have many flagged '
      '< 10-station days, so use rates per usable day.')
    w('  - b-values are not given: they depend on Mc and are not robust.')
    w('')
    w('## B. Final hypoDD catalogue')
    w('')
    w(f'- **ferndale_hypodd_reloc.csv**: {c["B_relocated"]:,} relocated events of the HIGH tier plus the repeater event set '
      f'({rs["events"]:,} input).')
    w('  - Run 4 of hypoDD 2.1b (tools/HypoDD_big5): 11 x-chunks of <= 4,000 core events with 1-km halos; start = template '
      '+ relative locations; LSQR; 5 iteration sets.')
    w('  - dt.ct: template picks shifted by the detection lags.')
    w('  - dt.cc: short P/S windows; CC >= 0.80; lag +-0.3 s; edge peaks dropped; outlier test against the predicted dt; '
      'weight CC^2. 100 sps where the top-up data passed, 40 sps otherwise.')
    w('  - Sets 1-3 are catalogue-led: cc weight 0.01, so the cc data are not yet fitted.')
    w('  - Sets 4-5 are cc-led, with an **absolute** cc residual cutoff:')
    w('    - cutoff = 3 x the robust spread (MAD / 0.6745) of the cc residuals at the iteration-13 solution, set per chunk;')
    w(f'    - values: {", ".join(f"{k[-2:]}: {1000 * v:.0f}" for k, v in cut.abs_cutoff_s.items())} ms;')
    w('    - the spreads are read from the 3-decimal log value, so they have 1-ms steps.')
    w('  - Earlier runs used WRCC 3, which hypoDD recomputes from the MAD at every iteration. That cutoff shrank as the fit '
      'improved and never converged; it kept only 56-69 % of the cc data.')
    w('- Statistics, largest cluster per chunk, chunks 00-10:')
    w('  - cc data kept at the end: ' + ', '.join(f'{v:.0f}' for v in st.cc_data_kept_pct_largest) + ' %.')
    dd = (st.cc_kept_pct_it13_largest - st.cc_data_kept_pct_largest)
    w('    - Most of the cut happens at iteration 13, the first cc-led iteration, applied to the catalogue-led model (cc RMS '
      f'16-30 ms): {st.cc_kept_pct_it13_largest.min():.0f}-{st.cc_kept_pct_it13_largest.max():.0f} % kept.')
    w(f'    - Afterwards the kept share falls by only {dd.min():.0f}-{dd.max():.0f} points over 7 iterations.')
    w(f'    - Converged (kept share unchanged in the last iteration): {int(st.converged_largest.sum())} of {len(st)} largest '
      f'clusters, {rs["clusters_converged"]} of {rs["clusters"]} clusters in all.')
    w('  - RMSCC over the kept data: ' + ', '.join(f'{v:.0f}' for v in st.rmscc_largest_ms) + ' ms. RMSCT: ' +
      ', '.join(f'{v:.0f}' for v in st.rmsct_largest_ms) + ' ms.')
    w('  - Residuals of ALL cc data at the final model (one untrimmed pass from the final locations, origin-time shifts '
      'applied):')
    w('    - median |res|: ' + ', '.join(f'{ra.res_median_abs_ms[k]:.0f}' for k in st.chunk) + ' ms;')
    w('    - RMS of all data: ' + ', '.join(f'{ra.rms_allcc_cluster1_ms[k]:.0f}' for k in st.chunk) + ' ms;')
    w('    - share within the cutoff: ' + ', '.join(f'{100 * ra.frac_within_cutoff[k]:.0f}' for k in st.chunk) + ' %;')
    w('    - share > 100 ms: ' + ', '.join(f'{100 * ra.frac_gt_100ms[k]:.1f}' for k in st.chunk) + ' %.')
    w(f'  - **The kept-data RMSCC is not a location precision.** About {100 * (1 - ra.frac_within_cutoff.median()):.0f} % of the '
      'cc data lie outside the cutoff at the final model.')
    w(f'- Relocated {rs["relocated"]:,} (run 3: {rs["relocated_ref"]:,}). Shift vs run 3 (WRCC 3): median '
      f'{rs["shift_vs_ref_median_m"]:.0f} m, 90th percentile {rs["shift_vs_ref_p90_m"]:.0f} m.')
    w(f'- Not relocated: {rs["not_relocated"]:,}.')
    w(f'  - {rs["not_relocated_no_picks"]:,} have no picks.')
    w(f'  - {rs["not_relocated_other"]:,} had no links to a cluster in their core chunk, or were dropped from their cluster.')
    w(f'  - Summed over the chunk runs, with halo events counted once per chunk, {rs["isolated_in_chunks"]:,} events were '
      'isolated.')
    w('- Columns: hid (hypoDD id); time; tid (template); tier; mag_mf; x_mf, y_mf, z_mf (MF location); lat, lon, depth '
      '(hypoDD); x_fault, y_fault; chunk.')
    w('- LSQR errors are not given (not meaningful). Per-family SVD errors are used in C.')
    w('')
    w('## C. Repeater catalogue (co-located repeating earthquake families)')
    w('')
    w(f'- **ferndale_repeater_families.csv**: {c["C_families"]} families. **ferndale_repeaters.csv**: {c["C_events"]:,} events.')
    w('  - Rule: fixed_90 at 100 sps, the exact rule of results/repeaters_2008_2026: 28 stations; 1-12 Hz; SNR >= 5; long '
      'window from P to after S; CC >= 0.90 on >= 2 stations and >= 50 % of eligible.')
    w('  - STRICT variant: >= 3 votes and >= 4 eligible stations.')
    w('  - Event set: HIGH and MEDIUM fault detections, mag_mf >= M90 of the day\'s station regime. Excluded:')
    w('    - teleseism and regional windows, and < 10-station days;')
    w('    - secondary re-detections, and the first 24 h after M >= 5.5 within 100 km;')
    w('    - pairs < 30 s apart (not tested).')
    w('  - Families = connected components of the accepted strict pairs.')
    w('- **Episodes and types.**')
    w('  - Episode: family members separated by <= 1 day.')
    w('  - Per event: in_burst = True if another member lies within 1 day; episode_id.')
    w('  - Per family, rep_type:')
    w('    - **burst**: a single episode;')
    w('    - **burst+repeater**: a burst episode plus repeats outside it (>= 1 isolated member or >= 2 burst episodes);')
    w('    - **repeater**: no burst episode.')
    w(f'  - "burst" includes {c["C_burst_doublets"]} two-event doublets out of {c["C_burst_families"]}.')
    w('- **Recurrence subtypes.**')
    w('  - rep_subtype is set for repeaters, on events. episode_subtype is set for burst+repeater, on episodes (first event of '
      'each):')
    w('    - **quasi-periodic**: >= 5 events (episodes), CV of the intervals (ddof = 1) < 1, span >= 1 yr;')
    w('    - **recurring**: 3-4 events (episodes) spanning >= 1 yr;')
    w('    - **irregular**: the rest with >= 3;')
    w('    - **pair**: 2 events. For burst+repeater, 2 episodes = one interval, with no CV.')
    w('  - poisson_p (episode_poisson_p): probability that a Poisson process with the same number of intervals is at least as '
      'regular (CV no larger). Small = more regular than random.')
    w('  - Counts:')
    w(f'    - families by type: {json.dumps(c["C_by_rep_type"])};')
    w(f'    - repeater subtypes: {json.dumps(c["C_repeater_subtypes"])};')
    w(f'    - burst+repeater episode subtypes: {json.dumps(c["C_burst_repeater_episode_subtypes"])};')
    w(f'    - more regular than random at p < 0.05: {c["C_quasi_periodic_poisson_p_lt_0p05"]} of the quasi-periodic repeaters and '
      f'{c["C_episode_quasi_periodic_poisson_p_lt_0p05"]} of the episode-quasi-periodic burst+repeater families;')
    w(f'    - events: {c["C_isolated_events"]:,} isolated and {c["C_burst_events"]:,} in burst episodes '
      f'({c["C_episodes"]:,} episodes, of which {c["C_burst_episodes"]} are bursts).')
    w('  - Statistics columns:')
    w('    - mean_recurrence_d, cv: on events;')
    w('    - episode_mean_recurrence_d, episode_cv, episode_span_d: on episodes, burst+repeater only.')
    w('  - **Only quasi-periodic repeaters, and burst+repeater families that are quasi-periodic on episodes, are suitable for '
      'slip-rate or recurrence-based estimates.** Recurring families are too short for a CV.')
    w('- **Overlap (same patch).**')
    w('  - Method: each family plus up to 20 neighbours is relocated on its own in hypoDD SVD mode, with the same absolute cc '
      'cutoff rule as B in sets 4-5.')
    w(f'    - Per-run cutoff: median {1000 * cutf.abs_cutoff_s[cutf.ok_before].median():.0f} ms, 10-90 % '
      f'{1000 * cutf.abs_cutoff_s[cutf.ok_before].quantile(.1):.0f}-{1000 * cutf.abs_cutoff_s[cutf.ok_before].quantile(.9):.0f} ms.')
    w('    - Families with > 195 members, or whose single run failed, use 6 rounds of random subsets of <= 90 members.')
    if os.path.exists(f'{REL}/family_runs_trimming.csv'):
        T = pd.read_csv(f'{REL}/family_runs_trimming.csv')
        w(f'    - cc data kept at the end of the runs: median {T.kept_now.median():.0f} % (10th percentile {T.kept_now.quantile(.1):.0f} %), '
          f'against {T.kept_before.median():.0f} % with WRCC 6/4. The tighter fixed cutoff converges in {100 * T.conv_now.mean():.0f} % of '
          f'the runs, against {100 * T.conv_before.mean():.0f} % before.')
    w('  - Classes per pair (s = separation, e = combined 2-sigma SVD error x scale, r1 + r2 = summed circular rupture radii '
      'at 3 MPa):')
    w('    - **demonstrated**: s + e <= r1 + r2;')
    w('    - **consistent** (undetermined): neither of the other two;')
    w('    - **separated**: s - e > r1 + r2.')
    w('  - Family class = majority of its pairs; unclassified = no relocated accepted pair.')
    w('  - **Baseline = 2x the formal SVD errors.** Formal errors depend on the trimming choice: x1.8 for a fixed 10 ms cutoff '
      'in the review test (40 runs); per pair x' + f'{sv.get("median_err_ratio", np.nan):.2f}' + ' for the cutoff used here.')
    w('  - Magnitude conversions (columns overlap_<conv>_3MPa_<1x|2x>):')
    w('    - **M**: mag_mf taken as Mw;')
    w('    - **R2016**: Mw = 0.754 ML + 0.88 (Ross et al. 2016, GJI 207, 1158-1164; San Jacinto fault zone, SCSN ML, '
      '0 < ML < 4);')
    w('    - **MM2018**: Mw = 2/3 ML + 1.14 (Malagnini & Munafo 2018, BSSA 108; central-northern Apennines, Italian ML).')
    w('    - Both relations come from other regions and magnitude types. Their coefficients were not independently checked in '
      'the review. A northern-California Md/ML -> Mw relation would be the right choice.')
    if emp:
        es = c['emp_stats']
        w('  - **Final classes: empirical pair errors (columns overlap_<conv>_3MPa_2x).**')
        w(f'    - Family cutoff c0 = max(3 x the family spread, the cutoff of the family\'s chunk): median {es["c0_median_ms"]:.0f} ms '
          f'(10-90 % {es["c0_p10_ms"]:.0f}-{es["c0_p90_ms"]:.0f} ms); the chunk cutoff is binding in {100 * es["chunk_cutoff_binding"]:.0f} % '
          'of the runs. So no family is trimmed below the fault-wide data noise, and B and C use one rule.')
        w('    - Every family run is repeated at c0 x 0.8, x 1 and x 1.25.')
        w('    - **Conservative pair error** e = max(2 x the largest SVD sigma of the three cutoff runs, range of the separation '
          'over the three cutoffs). The separation s is the x 1 value (median over the runs holding both events). Pairs with '
          'only one cutoff use 2 sigma of that run.')
        w(f'    - Why the largest sigma: sigma_SVD varies by more than 2x across the three cutoffs in '
          f'{100 * es["frac_sigma_varies_gt_2x"]:.0f} % of pairs, while the separations are stable. Median 2 sigma: '
          f'{es["median_2sigma_svd_m"]:.0f} m at x 1, {es["median_2sigma_max_m"]:.0f} m as the maximum over the cutoffs.')
        w('    - Classes at 2e: demonstrated s + 2e <= r1 + r2; separated s - 2e > r1 + r2; consistent otherwise.')
        w(f'    - {es["pairs"]:,} pairs: median separation {es["median_sep_m"]:.0f} m, 2 sigma_SVD {es["median_2sigma_svd_m"]:.0f} m, '
          f'cutoff range {es["median_cutoff_spread_m"]:.0f} m (90th percentile {es["p90_cutoff_spread_m"]:.0f} m), e {es["median_e_m"]:.0f} m.')
        w(f'    - The cutoff range exceeds 2 sigma_SVD in {100 * es["frac_spread_gt_2sigma"]:.0f} % of pairs.')
        for cn, lab in (('M', 'M as Mw'), ('R2016', 'R2016'), ('MM2018', 'MM2018')):
            o_ = ove(cn)
            w(f'    - {lab}: demonstrated {o_.get("demonstrated", 0)} (all 657: {c[f"all657_demonstrated_{cn}"]}; pairs '
              f'{c[f"pairs_demonstrated_{cn}"]}), consistent {o_.get("consistent", 0)}, separated '
              f'{o_.get("separated", 0)}, unclassified {o_.get("unclassified", 0)}; {c[f"C_class_change_{cn}"]} families differ '
              'from the SVD-only class at 2x.')
        x1 = lambda cn: c[f'C_overlap_{cn}_3MPa_2x_x1sigma'].get('demonstrated', 0)      # noqa: E731
        w(f'    - **Not conservative** (columns overlap_<conv>_3MPa_2x_x1sigma): with the sigma of the x 1 run only, demonstrated '
          f'is {x1("M")} / {x1("R2016")} / {x1("MM2018")} (M as Mw / R2016 / MM2018; pairs {c["pairs_demonstrated_M_x1sigma"]} / '
          f'{c["pairs_demonstrated_R2016_x1sigma"]} / {c["pairs_demonstrated_MM2018_x1sigma"]}). These counts rest on runs whose formal '
          'error happens to be small; kept for reference only.')
        w('    - All 657 families, per conversion and stress drop (both error definitions): '
          'data/sci/ferndale_mf/hypodd/family_overlap_class_counts_emp_f100.csv.')
        w('    - Same-patch overlap is still not claimed for any single family without looking at its pairs.')
    w('  - **SVD-only classes, PROVISIONAL' + (' (columns *_svd_only, kept for reference)' if emp else ' (column overlap_provisional = True)')
      + '.** The per-family SVD errors depend on the cutoff and are unstable:')
    w('    - median per-pair error ratio (absolute cutoff / WRCC 6/4) is 1.03 for family cutoffs <= 8 ms and 2.3 for >= 12 ms;')
    w('    - a 10 % change of the cutoff changes the error by more than x1.5 in 55 % of families (30-family test, review re-check);')
    w('    - separations are robust to the same change: median shift 5 m, 90th percentile 41 m.')
    w('    - So use the classes only as a range over all families, never for a single family.')
    w(f'  - **Demonstrated at 2x (provisional): {dem("M", "2x")} (M as Mw) / {dem("R2016", "2x")} (R2016) / {dem("MM2018", "2x")} '
      f'(MM2018) families.** At 1x: {dem("M", "1x")} / {dem("R2016", "1x")} / {dem("MM2018", "1x")}.')
    w(f'    - Separated at 2x: {ov("M", "2x").get("separated", 0)} / {ov("R2016", "2x").get("separated", 0)} / '
      f'{ov("MM2018", "2x").get("separated", 0)}.')
    w(f'    - Unclassified: {ov("M", "2x").get("unclassified", 0)}.')
    w(f'    - **Most families are undetermined** (consistent: {ov("M", "2x").get("consistent", 0)} / '
      f'{ov("R2016", "2x").get("consistent", 0)} / {ov("MM2018", "2x").get("consistent", 0)}).')
    w('    - The full table per conversion, stress drop and error scale for all 657 families: '
      'data/sci/ferndale_mf/hypodd/family_overlap_class_counts_f100.csv.')
    if sv:
        w(f'  - Change from the earlier WRCC 6/4 trimming: median 2-sigma error {sv["median_err2s_before_m"]:.0f} -> '
          f'{sv["median_err2s_now_m"]:.0f} m (per pair x{sv["median_err_ratio"]:.2f}). Median separation over all pairs '
          f'{sv["median_sep_before_m"]:.0f} -> {sv["median_sep_now_m"]:.0f} m ({sv["pairs_now"] - sv["pairs_both"]} newly relocated '
          f'pairs; per pair the median ratio is {sv["median_sep_ratio"]:.2f}).')
        w(f'    - {100 * sv["pairs_sep_change_gt_100m"]:.0f} % of pairs change separation by > 100 m.')
        w(f'    - {100 * sv["class_change_M_2x"]:.0f} % change class (M, 2x).')
    w('- **"Repeating"** means waveform-repeating co-located events: CC >= 0.9 at <= 12 Hz, which requires closely spaced '
      'sources. Same-patch rupture overlap is claimed only where the overlap class says so.')
    w('- Family file columns:')
    w('  - family; rep_type; rep_subtype; episode_subtype;')
    w('  - n; n_episodes, n_burst_episodes, n_isolated; first, last, span_d;')
    w('  - mean_recurrence_d, cv, poisson_p; episode_mean_recurrence_d, episode_cv, episode_span_d, episode_poisson_p;')
    w('  - burst_frac; mag_min, mag_median, mag_max;')
    w('  - x_mf, y_mf, z_mf (median MF location); hdd_lat, hdd_lon, hdd_depth, n_relocated;')
    w(f'  - edge: median x < -10 km or a member at x < -15 km ({c["C_edge_families"]} families). All stations lie SE, so '
      'offshore locations have a large azimuthal gap;')
    w(f'  - extends_fixed90: existing results/repeaters_2008_2026 families it extends ({c["C_extend_existing"]} families); '
      'parent_fixed90_family;')
    w('  - pairs (strict pairs; strict links are never 2-of-2), n_eligible_median, n_eligible_min;')
    w('  - n_all_f90_pairs and frac_all_f90_pairs_2of2: all accepted fixed_90 pairs among the members, incl. non-linking weak '
      'ones, and the share of those voted 2-of-2;')
    w('  - n_window_overlap, n_window_contaminated;')
    w('  - pairs_relocated_svd, median_sep_m, median_err2s_m (SVD-only pass);')
    if emp:
        w('  - pairs_relocated_emp, median_sep_emp_m, median_e_emp_m; overlap_{M,MM2018,R2016}_3MPa_2x (empirical, conservative '
          'errors); overlap_{M,MM2018,R2016}_3MPa_2x_x1sigma (x 1 sigma only, not conservative); '
          'overlap_{M,MM2018,R2016}_3MPa_{1x,2x}_svd_only (provisional, reference).')
    else:
        w('  - overlap_{M,MM2018,R2016}_3MPa_{1x,2x}; overlap_provisional.')
    w('- Event file columns:')
    w('  - family; time; tid; tier; mag_mf; x, y, z (MF location); hdd_lat, hdd_lon, hdd_depth; cat_id;')
    w('  - old_fixed_90 (existing family, -1 = none); family_fixed90_all;')
    w('  - in_burst; episode_id; window_overlap; window_contaminated; rep_type; rep_subtype; episode_subtype.')
    w('- **ferndale_colocated_all_fixed90.csv**: the full fixed_90 family set (657 families, 6,081 events), with the same '
      'type / subtype / episode labels, overlap classes, edge and eligibility, for reference.')
    w('- Caveats:')
    w('  - **Station loss**: re-voting the pre-2022 pairs with the stations available after 2023 retains 71 %, so family counts '
      'and rates across 2022 are not directly comparable.')
    w('  - **Top-up magnitude bias**: 100-sps data were fetched for candidate events, mostly M >= 1, so the catalogue is '
      'effectively M >= 1. 9 % of family members have an untested high-CC partner outside the top-up, so families may be '
      'incomplete.')
    w('  - **Eligibility**: MF events clear SNR >= 5 at only a few stations (median 4 eligible).')
    w(f'    - Of the 22,627 accepted pairs of the 657-family set, 18 % are 2-of-2 votes and 38 % have only 2 votes; the strict '
      f'variant keeps 52 %.')
    w(f'    - Within the strict families, {100 * c["C_frac_all_f90_pairs_2of2"]:.1f} % of all accepted member pairs are 2-of-2.')
    w(f'  - **window_overlap** ({c["C_window_overlap_events"]:,} events): another detection or ComCat event lies within origin '
      '-15 .. +30 s. The neighbour is usually small, and contamination usually lowers CC rather than creating false accepts.')
    w(f'    - **window_contaminated** ({c["C_window_contaminated_events"]} events, '
      f'{c["C_window_contaminated_events"] / c["C_window_overlap_events"]:.0%} of the window_overlap events, '
      f'{c["C_window_contaminated_events"] / c["C_events"]:.1%} of all): a detection at least as large lies 2-25 s after the origin, '
      'inside the CC window. Distrust these.')
    w(f'    - {c["C_families_with_contaminated"]} families contain one; {c["C_families_ge2_clean_members"]} families keep >= 2 '
      'members without them.')
    w(f'    - {len(c["C_families_only_window_overlap"])} families consist only of window_overlap events: '
      + ', '.join(str(v) for v in c['C_families_only_window_overlap']) + '.')
    w('')
    open(f'{FIN}/README.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
    write_readme()

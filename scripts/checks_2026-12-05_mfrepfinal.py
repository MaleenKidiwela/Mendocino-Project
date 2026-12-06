#!/usr/bin/env python3
"""Review checks of the final Ferndale MF repeater catalogue (100-sps top-up, f100_90) and the per-family SVD relocation
(plans/ferndale_fault_mf_code_review.md, section 'Final repeater + relocation review', 2026-12-05). Read-only; prints only.
  votes    f100_90 accepted pairs: eligible / vote counts (2-of-2 share), vs the existing catalogue's fixed_90 pairs;
           status of each accepted pair in the 40-sps pipeline (not a candidate / prescreen-rejected / measured but not
           accepted, and why / accepted)
  subset   top-up selection: share of the repeater event set; members of f100 families with 40-sps candidate partners
           outside the top-up set
  swarm    family recurrence: share of short intervals, burst membership, regularity (CV), proposed classes
  skipped  the families > 195 members (size, time span, location, burst share)
  edge     families near the western box edge (x < -10): templates, relative-location offsets, relocations vs the box
  dtcc     the 100-sps dt.cc merge: duplicates per pair/station/phase, 100- vs 40-sps dt for the same key (sign / time base)
  classes  overlap classes at 1x and 2x the SVD errors; without pairs < 30 s apart; by burst class
  cat      catalogue items after the fixes: M90 / Mc per regime, rates_poisson_2024_26.csv, M >= 2 vs ComCat, b-values
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_mfrepfinal.py <what>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402

REP = f'{C.OUT}/repeaters'
REL = f'{C.OUT}/hypodd'
T100 = f'{C.BASE}/rep100'
ID0 = 800000000
M64 = pd.Timestamp('2022-12-20 10:34:24')


def ev():
    return pd.read_csv(f'{REP}/events_families.csv', parse_dates=['time'], low_memory=False)


def row2k():
    X = pd.read_csv(f'{T100}/ncedc_events.txt', sep='|')
    X.columns = [c.strip().lstrip('#') for c in X.columns]
    X['t'] = pd.to_datetime(X.Time)
    return (X.sort_values('t').reset_index(drop=True).EventID - ID0).values


def votes():
    V = pd.read_csv(f'{REP}/f100_votes_90.csv')
    r2k = row2k()
    A = V[V.accepted].copy()
    A['ki'], A['kj'] = r2k[A.i.values], r2k[A.j.values]
    E = ev()
    fam = E.f100_90_primary.values
    A = A[(fam[A.ki] >= 0) & (fam[A.ki] == fam[A.kj])]
    print(f'f100_90 accepted pairs inside primary families: {len(A)}; n_el distribution: '
          f'{A.n_el.value_counts().sort_index().head(8).to_dict()}; 2-of-2 share {np.mean(A.n_el == 2):.3f}; '
          f'<= 3 eligible {np.mean(A.n_el <= 3):.3f}; median n_el {A.n_el.median():.0f}')
    # existing catalogue
    os.environ['REP2_OUT'] = f'{C.ROOT}/data/sci/repeaters_2008_2026'
    import importlib
    RR = importlib.import_module('sci_repeaters_2008_2026')
    Pp = pd.read_parquet(f'{C.ROOT}/data/sci/repeaters_2008_2026/pairs_cc.parquet')
    F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv')
    base = list(F.station[F.stage.str.startswith('base')])
    g, ok = RR.votes(Pp, 0.90, base, 5.0, 0.5, True, 'cc')
    ga = g[ok.values]
    print(f'existing fixed_90 accepted pairs {len(ga)}: 2-of-2 share {np.mean(ga.n_el == 2):.3f}; <= 3 eligible '
          f'{np.mean(ga.n_el <= 3):.3f}; median n_el {ga.n_el.median():.0f}')
    # which stations vote in the 100-sps accepted pairs: MF stations vs others
    P1 = pd.read_parquet(f'{T100}/pairs_cc.parquet')
    sel = P1.merge(A[['i', 'j']], on=['i', 'j'])
    sel = sel[(sel.band_i == sel.band_j) & (sel.snr_i >= 5) & (sel.snr_j >= 5) & sel.sta.isin(base)]
    mf = set(C.CODES)
    sel['mf'] = sel.sta.isin(mf)
    vv = sel[sel.cc >= 0.9]
    print(f'eligible station values in accepted pairs: {len(sel)} ({sel.mf.mean():.2f} at MF stations); votes >= 0.9: {len(vv)} '
          f'({vv.mf.mean():.2f} at MF stations)')
    n_mf_votes = vv.groupby(['i', 'j']).mf.sum().reindex(pd.MultiIndex.from_frame(A[['i', 'j']]), fill_value=0)
    print('accepted pairs by number of votes at MF stations:', n_mf_votes.value_counts().sort_index().to_dict())
    # status in the 40-sps pipeline
    z = np.load(f'{C.BASE}/repeaters/prescreen.npz')
    cand = pd.Series(z['keep'], index=pd.MultiIndex.from_arrays([z['I'], z['J']]))
    D = pd.read_parquet(f'{REP}/pairs.parquet')
    CB = np.stack(D.ccB.values).astype(np.float32)
    nelB = np.isfinite(CB).sum(1)
    nvB = (CB >= 0.9).sum(1)
    okB = (nvB >= 2) & (nvB >= 0.5 * nelB)
    meas = pd.DataFrame(dict(nel=nelB, nv=nvB, ok=okB, mx=np.nanmax(np.where(np.isfinite(CB), CB, -1), 1)),
                        index=pd.MultiIndex.from_arrays([D.i.values, D.j.values]))
    key = pd.MultiIndex.from_arrays([A.ki.values, A.kj.values])
    isc = key.isin(cand.index)
    kept = np.zeros(len(A), bool)
    kept[isc] = cand.reindex(key[isc]).values
    inm = key.isin(meas.index)
    m = meas.reindex(key)
    st = np.where(~isc, 'not a 40-sps candidate', np.where(~kept, 'prescreen rejected',
                  np.where(~inm, 'measured, no station CC >= 0.8 (not stored)',
                           np.where(m.ok.values, 'accepted band B',
                                    np.where(m.nel.values < 2, 'band B < 2 eligible stations',
                                             np.where(m.nv.values < 2, 'band B < 2 votes', 'band B < 50 % votes'))))))
    print('40-sps status of the f100_90 accepted pairs:', pd.Series(st).value_counts().to_dict())
    E40 = pd.read_csv(f'{REP}/events.csv', usecols=['k', 'mag_mf'])
    t = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
    dtp = np.abs(t[A.kj.values] - t[A.ki.values])
    print('not-a-candidate reasons (MF rules): |dM| > 0.5', int(((np.abs(E.mag_mf.values[A.ki] - E.mag_mf.values[A.kj]) > 0.5) & ~isc).sum()),
          '; < 3 s apart', int(((dtp < 3) & ~isc).sum()))


def subset():
    E = ev()
    print(f'repeater event set {len(E)}; top-up set {len(row2k())} ({len(row2k()) / len(E):.2f})')
    top = np.zeros(len(E), bool)
    top[row2k()] = True
    z = np.load(f'{C.BASE}/repeaters/prescreen.npz')
    I, J = z['I'], z['J']
    fam = E.f100_90_primary.values
    mem = np.where(fam >= 0)[0]
    # for family members: their 40-sps candidate partners (same rule) outside the top-up set
    part_out = np.zeros(len(E), int)
    np.add.at(part_out, I[~top[J]], 1)
    np.add.at(part_out, J[~top[I]], 1)
    print(f'family members {len(mem)}; with >= 1 40-sps candidate partner outside the top-up set: {np.mean(part_out[mem] > 0):.2f}; '
          f'median such partners {np.median(part_out[mem]):.0f}')
    # of those outside partners, how many had high 40-sps prescreen CC (>= 0.8 in band B)?
    bb = z['bestB'].astype(np.float32)
    hi = bb >= 0.8
    po = np.zeros(len(E), int)
    np.add.at(po, I[hi & ~top[J]], 1)
    np.add.at(po, J[hi & ~top[I]], 1)
    print(f'family members with a partner outside the top-up set whose 40-sps S-window CC (band B, best of 3 stations) >= 0.8: '
          f'{np.mean(po[mem] > 0):.2f}')
    print('top-up share by tier / magnitude:', E.assign(top=top).groupby(pd.cut(E.mag_mf, [-1, 0.6, 1, 1.5, 2, 5])).top.mean().round(2).to_dict())


def fam_stats(E, col='f100_90_primary'):
    rows = []
    for f, g in E[E[col] >= 0].groupby(col):
        t = g.time.sort_values()
        d = t.diff().dt.total_seconds().dropna().values
        # burst membership: a member is 'in a burst' if another member lies within 1 day
        tt = t.values.astype('datetime64[s]').astype(np.int64)
        nb = np.minimum(np.r_[np.inf, np.diff(tt)], np.r_[np.diff(tt), np.inf]) <= 86400
        span = (t.max() - t.min()).total_seconds() / 86400
        cv = float(np.std(d) / np.mean(d)) if len(d) >= 2 and np.mean(d) > 0 else np.nan
        rows.append(dict(fam=f, n=len(g), span_d=span, min_dt_s=d.min() if len(d) else np.nan, med_dt_d=np.median(d) / 86400 if len(d) else np.nan,
                         frac_dt_lt_1d=float(np.mean(d < 86400)) if len(d) else np.nan, burst_frac=float(nb.mean()), cv=cv,
                         x=g.x.median(), z=g.z.median(), mag=g.mag_mf.median(), y0=t.min().year))
    F = pd.DataFrame(rows)
    F['cls'] = np.where(F.burst_frac >= 0.5, 'burst (swarm-like)',
                        np.where((F.n >= 3) & (F.cv < 1.0) & (F.span_d >= 365), 'quasi-periodic (CV < 1, span >= 1 yr)',
                                 np.where(F.n == 2, 'pair', 'irregular / sparse')))
    return F


def swarm():
    E = ev()
    F = fam_stats(E)
    print(f'families {len(F)}; events {int(F.n.sum())}')
    print('classes:', F.groupby('cls').agg(families=('fam', 'size'), events=('n', 'sum')).to_dict('index'))
    print('min recurrence < 60 s:', int((F.min_dt_s < 60).sum()), '; < 1 h:', int((F.min_dt_s < 3600).sum()))
    fz = F[F.x.between(27, 32) & (F.y0 == 2014)]
    print(f'Fortuna 2014 (x 27-32, starting 2014): {len(fz)} families, {int(fz.n.sum())} events, burst share {fz.burst_frac.mean():.2f}')
    pm = E[(E.f100_90_primary >= 0)]
    after = pm.time.between(M64, M64 + pd.Timedelta(days=60))
    print(f'family events within 60 days after the M6.4: {int(after.sum())} of {len(pm)}')
    F.to_csv('/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/fam_stats.csv', index=False)


def skipped():
    E = ev()
    F = fam_stats(E)
    big = F[F.n > 195].sort_values('n', ascending=False)
    print(big[['fam', 'n', 'span_d', 'min_dt_s', 'med_dt_d', 'burst_frac', 'cv', 'x', 'z', 'mag', 'y0']].round(2).to_string())
    print('events in the skipped families', int(big.n.sum()), 'of', int(F.n.sum()))
    for f in big.fam:
        g = E[E.f100_90_primary == f]
        print(f, 'per year', g.groupby(g.time.dt.year).size().to_dict(), 'templates', g.tid.nunique(), 'top tid', g.tid.value_counts().head(3).to_dict())


def edge():
    E = ev()
    F = fam_stats(E)
    w = F[F.x < -10]
    print(f'families with median x < -10 km: {len(w)} ({int(w.n.sum())} events) of {len(F)}; x < -14: {int((F.x < -14).sum())}')
    g = E[(E.f100_90_primary.isin(w.fam))]
    print('templates (top):', g.tid.value_counts().head(6).to_dict(), '; template x of members min/median', round(g.tx.min(), 2), round(g.tx.median(), 2))
    print('relative location dx: located share', round(float(g.loc_ok.mean()), 2), '; members with x < -15 (outside the box):', int((g.x < -15).sum()),
          '; dx median', round(float(g.dx.median()), 2))
    R = pd.read_csv(f'{REL}/family_reloc_svd_f100.csv')
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'rep_k'])
    R['rep_k'] = R.k.map(U.set_index('k').rep_k)
    # all events: share of family events whose template is at x < -14 (edge templates)
    print('all family events with template x < -14:', int((E[E.f100_90_primary >= 0].tx < -14).sum()))
    X = pd.read_csv(f'{REL}/reloc.csv')
    xr = X[X.rep_k.isin(g.k)]
    print('HIGH-tier relocation (run 2) of these members: relocated', int(xr.relocated.sum()), 'of', len(xr), '; xr < -15:', int((xr.xr < -15).sum()),
          '; median shift x', round(float((xr.xr - xr.x).median()), 2))
    allf = E[E.f100_90_primary >= 0]
    print('box edge context: share of ALL HIGH-tier events with x < -10:',
          round(float((pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['x', 'tier', 'fault', 'flagged']).query('tier == "HIGH" and fault and not flagged').x < -10).mean()), 3),
          '; share of family events:', round(float((allf.x < -10).mean()), 3))


def dtcc():
    D = pd.read_parquet(f'{REL}/dtcc.parquet')
    D40 = pd.read_parquet(f'{REL}/dtcc40.parquet')
    k = ['i', 'j', 'sta', 'phase']
    print(f'dtcc rows {len(D):,} (100 sps {int((D.sps == 100).sum()):,}, 40 sps {int((D.sps == 40).sum()):,}); duplicates per {k}: {int(D.duplicated(k).sum())}; '
          f'i < j everywhere: {bool((D.i < D.j).all())}')
    M = D[D.sps == 100].merge(D40, on=k, suffixes=('_100', '_40'))
    d = (M.dt_100 - M.dt_40) * 1000
    print(f'keys measured at both rates: {len(M):,}; dt100 - dt40: median {d.median():.2f} ms, robust SD {1.4826 * np.median(np.abs(d - d.median())):.2f} ms, '
          f'share |d| > 20 ms {np.mean(np.abs(d) > 20):.3f}; correlation {np.corrcoef(M.dt_100, M.dt_40)[0, 1]:.4f}')
    for ph in ('P', 'S'):
        x = d[M.phase == ph]
        print(f'  {ph}: n {len(x):,} median {x.median():.2f} ms robust SD {1.4826 * np.median(np.abs(x - x.median())):.2f} ms')
    print('by station (median ms, n):', {s: (round(float(g.median()), 1), len(g)) for s, g in d.groupby(M.sta)})
    print('weight column: 100 sps w == cc^2:', bool(np.allclose(D[D.sps == 100].w, D[D.sps == 100].cc ** 2)), '; 40 sps:',
          bool(np.allclose(D[D.sps == 40].w, D[D.sps == 40].cc ** 2)) if 'w' in D else None)


def classes():
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')
    E = ev()
    t = E.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
    O['dt_s'] = np.abs(t[O.j.values] - t[O.i.values])
    F = fam_stats(E).set_index('fam')
    for lab, s in (('all pairs', np.ones(len(O), bool)), ('pairs >= 30 s apart', O.dt_s >= 30)):
        o = O[s]
        for sc in (1, 2, 3):
            e = o.err2s_m * sc
            r = o.r_sum_3MPa
            c = np.where(o.sep_m + e <= r, 'demonstrated', np.where(o.sep_m - e <= r, 'consistent', 'separated'))
            fc = pd.Series(c).groupby(o.fam.values).agg(lambda x: x.value_counts().idxmax())
            print(f'{lab}, errors x{sc}: pairs {pd.Series(c).value_counts().to_dict()}; families {fc.value_counts().to_dict()}')
    print('median sep', round(O.sep_m.median()), 'm; median 2-sigma', round(O.err2s_m.median()), 'm; median r_sum 3 MPa', round(O.r_sum_3MPa.median()), 'm')
    Fo = pd.read_csv(f'{REL}/family_overlap_svd_f100.csv').set_index('fam')
    Fo['cls'] = F.cls.reindex(Fo.index)
    print('family class x recurrence class:')
    print(pd.crosstab(Fo.cls, Fo.class_3MPa).to_string())
    # pair separation vs error: is the error estimate the limiting factor?
    print('share of pairs with 2-sigma error > r_sum (3 MPa): ', round(float((O.err2s_m > O.r_sum_3MPa).mean()), 3))
    R = pd.read_csv(f'{REL}/family_reloc_svd_f100.csv')
    print('SVD runs collected', R.fam.nunique(), '; events with NaN errors', int(R[['ex', 'ey', 'ez']].isna().any(axis=1).sum()))


def cat():
    print(pd.read_csv(f'{C.OUT}/completeness_regime.csv').round(2).head(6).to_string())
    print(pd.read_csv(f'{C.OUT}/mc_regime_tier.csv').round(2).to_string())
    print(pd.read_csv(f'{C.OUT}/rates_poisson_2024_26.csv').round(4).to_string())
    import sci_fd_mf_templates as TP
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    U = D[D.fault & ~D.flagged]
    cc = TP.comcat()
    cc = cc[TP.in_box(cc.x, cc.y, cc.z)]
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv')
    cc = cc[cc.t.dt.strftime('%Y-%m-%d').isin(set(Q[Q.n_sta >= 10].day))]
    y = pd.DataFrame(dict(ours_M2=U[U.mag_mf >= 2].groupby(U.time.dt.year).size(), comcat_M2=cc[cc.mag >= 2].groupby(cc.t.dt.year).size(),
                          ours_M15=U[U.mag_mf >= 1.5].groupby(U.time.dt.year).size(), comcat_M15=cc[cc.mag >= 1.5].groupby(cc.t.dt.year).size())).fillna(0).astype(int)
    print(y.to_string())
    u2 = U[U.mag_mf >= 2]
    print('our M >= 2 matched to ComCat:', round(float(u2.cat_id.notna().mean()), 3), 'n', len(u2), '; tid 235 among them', int((u2.tid == 235).sum()))
    for lab, s in (('2014-2021', U.time.dt.year <= 2021), ('2022-2023', U.time.dt.year.between(2022, 2023)), ('2024-2026', U.time.dt.year >= 2024)):
        for mc in (0.6, 1.0):
            m = U[s].mag_mf.dropna()
            m = m[m >= mc]
            print(f'{lab} Mc {mc}: n {len(m)} b (Aki, binned dM 0.01) {np.log10(np.e) / (m.mean() - (mc - 0.005)):.2f}')
    for g in ('ours', 'mohanna_reloc', 'comcat_box'):
        x = U[U.tcat == g]
        print(g, 'median mag_mf', round(float(x.mag_mf.median()), 2))




def strict_loss():
    """f100_90 under the strict variant (>= 3 votes, >= 4 eligible, and the base rule) and the station-loss re-vote:
    pre-2022 accepted pairs re-voted with only the stations present after 2022-12."""
    import sci_fd_mf_repeaters as RP
    P1 = pd.read_parquet(f'{T100}/pairs_cc.parquet')
    F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv')
    base = set(F.station[F.stage.str.startswith('base')])
    r2k = row2k()
    E = ev()
    t = E.time.values
    P1 = P1[P1.sta.isin(base) & (P1.band_i == P1.band_j) & (P1.snr_i >= 5) & (P1.snr_j >= 5) & P1.cc.notna()].copy()
    P1['ki'], P1['kj'] = r2k[P1.i.values], r2k[P1.j.values]
    nosec = ~E.secondary.fillna(False).values.astype(bool) & ~E.secondary_own.fillna(False).values.astype(bool) & ~E.pm24.values.astype(bool)
    tt = t.astype('datetime64[ns]').astype(np.int64) / 1e9

    def fams(Pv, strict=False):
        g = Pv.assign(v=Pv.cc >= 0.9).groupby(['ki', 'kj']).agg(n_el=('v', 'size'), n_v=('v', 'sum'))
        ok = (g.n_v >= 2) & (g.n_v >= 0.5 * g.n_el)
        if strict:
            ok &= (g.n_v >= 3) & (g.n_el >= 4)
        ki, kj = np.array([a for a, b in g.index[ok]]), np.array([b for a, b in g.index[ok]])
        m = nosec[ki] & nosec[kj] & (np.abs(tt[ki] - tt[kj]) >= 30)
        lab = RP.components(len(E), ki[m], kj[m])
        return int(m.sum()), int(len(set(lab[lab >= 0]))), int((lab >= 0).sum()), g, ok
    # note: co-located site de-duplication of the existing votes() is skipped here (MF-relevant sites are not co-located)
    for strict in (False, True):
        n, nf, ne, g, ok = fams(P1, strict)
        print(f'strict={strict}: pairs {n}, families {nf}, events {ne}')
    # station-loss re-vote
    post = P1[(t[P1.ki.values] >= np.datetime64('2023-01-01'))]
    pres = post.groupby('sta').size() / post.groupby(['ki', 'kj']).ngroups
    post_set = set(pres.index[pres >= 0.3])
    print('stations eligible in >= 30 % of post-2023 pairs:', sorted(post_set))
    pre = P1[t[P1.kj.values] < np.datetime64('2022-01-01')]
    _, _, _, g0, ok0 = fams(pre)
    _, _, _, g1, ok1 = fams(pre[pre.sta.isin(post_set)])
    acc0 = set(g0.index[ok0])
    acc1 = set(g1.index[ok1])
    print(f'pre-2022 accepted pairs {len(acc0)}; retained with the post-2023 station set {len(acc0 & acc1)} ({len(acc0 & acc1) / max(len(acc0), 1):.2f}); '
          f'new under the reduced set {len(acc1 - acc0)}')


if __name__ == '__main__':
    globals()[sys.argv[1]]()

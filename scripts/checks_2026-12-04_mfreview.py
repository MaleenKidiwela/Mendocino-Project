#!/usr/bin/env python3
"""Independent code-review checks of the Ferndale fault-wide matched-filter pipeline (review 2026-12-04,
plans/ferndale_fault_mf_code_review.md).  Read-only: reads BASE/scan/prod and the pickles; writes only to --outdir
(scratch) and prints.
  cpu      CPU (numpy reference) Engine scan of one protected pilot day with the production templates, a subset of
           templates (--part i --nparts n); --mode real | shift (shift: the rng is advanced for skipped templates exactly as
           the full scan would, so the shifts are identical to the production GPU null)
  compare  CPU parts vs the production GPU _cand/_nullcand/_mad of the same day
  align    template window offsets: is round(w0*20) consistent across the windows of each template (same sub-sample
           remainder)?  Inconsistent rounding = 1-sample (0.05 s) misalignment of some windows
  thresh   post.py applies K_final as a filter of the K=9-deduped _det; compare with re-deduping _detcand at K_final
  leak     Mohanna leave-out: non-Mohanna templates that are Mohanna catalogue events (+-2 s), Mohanna date range vs the
           full-candidate-store window
  top3     how well the deduped top-3 candidate store reproduces re-thresholded detections (pilot days, full store)
  tiers    HIGH-tier composition in prod_catalog (loc_ok, far)
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-04_mfreview.py <what> [...]
"""
import argparse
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
SCR = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad'


def tpls():
    return pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))


def cpu(a):
    import time
    day = pd.Timestamp(a.day)
    tp = tpls()
    sub = set(range(a.part, len(tp), a.nparts))
    t0 = time.time()
    net = S.load_day_net(day)
    E = S.Engine(tp, 'cpu')
    orig = E.template_stack

    def ts(k, rng=None):
        T = E.T[k]
        use = [i for i, c in enumerate(T['cid']) if c in E.ci]
        if len(use) < S.NWMIN:
            return None
        if k not in sub:
            if rng is not None:
                rng.integers(int(30 * S.SR), int(300 * S.SR), size=len(use))     # advance exactly as the full scan
            return None
        return orig(k, rng)
    E.template_stack = ts
    seed = int(day.strftime('%Y%m%d'))
    E.prep(net)
    cand, mads = E.scan(day, net, seed, null=None if a.mode == 'real' else 'shift', kpre=6.0, prepped=True)
    os.makedirs(a.outdir, exist_ok=True)
    fn = f'{a.outdir}/cpu_{a.day}_{a.mode}_{a.part}of{a.nparts}'
    cand.to_parquet(fn + '.parquet')
    np.save(fn + '_mad.npy', mads)
    print(f'{a.mode} part {a.part}/{a.nparts}: {len(sub)} templates, {len(cand)} cand, {time.time() - t0:.0f} s')


def compare(a):
    for mode, gk, mk in (('real', 'cand', 'mad'), ('shift', 'nullcand', 'nullmad')):
        fs = sorted(glob.glob(f'{a.outdir}/cpu_{a.day}_{mode}_*of*.parquet'))
        if not fs:
            continue
        A = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        tids = set()
        Ma = None
        for f in fs:
            p, n = [int(x) for x in f.split('_')[-1].replace('.parquet', '').split('of')]
            m = np.load(f.replace('.parquet', '_mad.npy'))
            Ma = m if Ma is None else np.where(np.isfinite(m), m, Ma)
            tids |= set(range(p, m.shape[0], n))
        B = pd.read_parquet(f'{PROD}/{a.day}_{gk}.parquet')
        B = B[B.tid.isin(tids)]
        Mb = np.load(f'{PROD}/{a.day}_{mk}.npy')
        ka, kb = set(zip(A.tid, A.p)), set(zip(B.tid, B.p))
        m = A.merge(B, on=['tid', 'p'], suffixes=('_c', '_g'))
        sel = np.array(sorted(tids))
        ok = np.isfinite(Ma[sel, 0]) & np.isfinite(Mb[sel, 0])
        dm = np.abs(Ma[sel, 0][ok] - Mb[sel, 0][ok]) / Mb[sel, 0][ok]
        print(f'{mode}: templates {len(tids)}; CPU cand {len(ka)}, GPU cand {len(kb)}, common {len(ka & kb)}, '
              f'only CPU {len(ka - kb)}, only GPU {len(kb - ka)}')
        if len(m):
            print(f'   max |d meancc| {np.abs(m.meancc_c - m.meancc_g).max():.2e}; nsta differ {int((m.nsta_c != m.nsta_g).sum())}; '
                  f'nnonpb differ {int((m.nnonpb_c != m.nnonpb_g).sum())}; is_det differ {int((m.is_det_c != m.is_det_g).sum())}')
            cc = [c for c in A.columns if c.startswith('cc_')]
            d = np.nanmax(np.abs(m[[c + '_c' for c in cc]].values - m[[c + '_g' for c in cc]].values))
            print(f'   max |d station cc| {d:.2e}')
        print(f'   MAD: finite CPU {np.isfinite(Ma[sel, 0]).sum()} GPU {np.isfinite(Mb[sel, 0]).sum()}; max rel diff {dm.max():.2e}')
        for nm, ks in (('only CPU', ka - kb), ('only GPU', kb - ka)):
            X = (A if nm == 'only CPU' else B).set_index(['tid', 'p']).loc[sorted(ks)] if ks else pd.DataFrame()
            if len(X):
                print(f'   {nm}: ratio range {X.ratio.min():.4f}..{X.ratio.max():.4f}, is_det {int(X.is_det.sum())}')


def align(a):
    tp = tpls()
    rows = []
    for T in tp:
        r = np.array([w['w0'] * S.SR - round(w['w0'] * S.SR) for w in T['windows']])
        rows.append(dict(tid=T['tid'], group=T['group'], nwin=len(r), rmin=r.min(), rmax=r.max(), spread=r.max() - r.min()))
    D = pd.DataFrame(rows)
    bad = D[D.spread > 0.5]
    print(f'{len(D)} templates; sub-sample remainder spread > 0.5 sample (inconsistent rounding): {len(bad)}')
    print('remainder |r| distribution (first window):', np.percentile(np.abs(D.rmin), [0, 50, 90, 100]).round(3))
    if len(bad):
        print(bad.head(20).to_string())


def thresh(a):
    tp = tpls()
    grp = {T['tid']: T['group'] for T in tp}
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    tot = dict(post=0, redo=0, lost=0, gained=0, changed_tid=0)
    for f in sorted(glob.glob(f'{PROD}/*_detcand.parquet')):
        c = pd.read_parquet(f)
        d = pd.read_parquet(f.replace('_detcand', '_det'))
        a1 = d[d.ratio * S.K >= kf - 1e-9]
        a2 = S.dedupe_fast(c[c.ratio * S.K >= kf - 1e-9], S.DEDUP)
        a1 = a1[a1.tid.map(grp) == 'box']
        a2 = a2[a2.tid.map(grp) == 'box']
        t1 = a1.time.values.astype('datetime64[ns]').astype(np.int64)
        t2 = a2.time.values.astype('datetime64[ns]').astype(np.int64)
        def near(x, y):
            y = np.sort(y)
            if not len(y):
                return np.zeros(len(x), bool)
            j = np.clip(np.searchsorted(y, x), 1, max(len(y) - 1, 1))
            return np.minimum(np.abs(y[j - 1] - x), np.abs(y[np.minimum(j, len(y) - 1)] - x)) <= 3e9
        tot['post'] += len(a1)
        tot['redo'] += len(a2)
        tot['lost'] += int((~near(t2, t1)).sum())
        tot['gained'] += int((~near(t1, t2)).sum())
        m = a1.merge(a2, on=['time'], suffixes=('_a', '_b'))
        tot['changed_tid'] += int((m.tid_a != m.tid_b).sum())
    print(f'K_final {kf}: box detections post.py-style {tot["post"]}, re-deduped from _detcand {tot["redo"]}; '
          f'events in re-dedupe with no post.py detection within 3 s: {tot["lost"]}; post.py events not in re-dedupe: {tot["gained"]}')


def leak(a):
    import sci_fd_mf_validate as V
    tp = tpls()
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp])
    B = V.bench_sets()['mohanna_ferndale']
    print('Mohanna Ferndale in box:', len(B), B.t.min(), B.t.max())
    print('per-day counts after 2023-01-20:', int((B.t >= '2023-01-21').sum()))
    nm = TI[(TI.grp != 'mohanna_reloc') & (TI.group == 'box')]
    bt = np.sort(B.t.values.astype('datetime64[ns]').astype(np.int64))
    tt = pd.to_datetime(nm.t).values.astype('datetime64[ns]').astype(np.int64)
    n = np.searchsorted(bt, tt + 2_000_000_000, 'right') - np.searchsorted(bt, tt - 2_000_000_000, 'left')
    print(f'non-Mohanna box templates {len(nm)}; that are a Mohanna catalogue event (+-2 s): {int((n > 0).sum())} '
          f'({nm[n > 0].grp.value_counts().to_dict()})')
    win = (pd.to_datetime(nm.t) >= '2022-12-20') & (pd.to_datetime(nm.t) < '2023-02-01')
    print('non-Mohanna box templates with origin in 2022-12-20 .. 2023-01-31:', int(win.sum()), nm[win].grp.value_counts().to_dict())
    S2 = pd.read_csv(f'{C.OUT}/template_similarity.csv', dtype={'i': str, 'j': str})
    mo = set(TI[TI.grp == 'mohanna_reloc'].id.astype(str))
    kept = set(TI.id.astype(str))
    x = S2[(S2.cc > 0.8) & ((S2.i.isin(mo) & ~S2.j.isin(mo)) | (S2.j.isin(mo) & ~S2.i.isin(mo)))
           & S2.i.isin(kept) & S2.j.isin(kept)]
    print('kept non-Mohanna templates with CC > 0.8 to a kept Mohanna template:', len(set(x.i) | set(x.j) - mo))
    allmo = set(pd.read_csv(f'{C.OUT}/templates.csv', dtype={'id': str}).query('grp == "mohanna_reloc"').id)
    y = S2[(S2.cc > 0.8) & ((S2.i.isin(allmo) & S2.j.isin(kept - allmo)) | (S2.j.isin(allmo) & S2.i.isin(kept - allmo)))]
    print('kept non-Mohanna templates with CC > 0.8 to any (incl. merged-away) Mohanna template:',
          len((set(y.i) | set(y.j)) - allmo))


def top3(a):
    import sci_fd_mf_day as DY
    tp = tpls()
    grp = {T['tid']: T['group'] for T in tp}
    for d in open(f'{C.BASE}/pilot_days.txt').read().split():
        c = pd.read_parquet(f'{PROD}/{d}_cand.parquet')
        if not len(c):
            continue
        k3 = DY.dedupe_top3(c)
        out = []
        for K in (7.0, 8.0, 9.0, 9.5):
            full = S.dedupe_fast(c[c.is_det | ((c.ratio * S.K >= K - 1e-9) & (c.nsta >= S.NSTA) & (c.nnonpb >= S.NNONPB))]
                                 [lambda q: (q.ratio * S.K >= K - 1e-9) & (q.nsta >= S.NSTA) & (q.nnonpb >= S.NNONPB)], S.DEDUP)
            full = full[full.tid.map(grp) == 'box']
            # from the top-3 store: any of the 3 passing
            ok = np.zeros(len(k3), bool)
            for sfx in ('', '2', '3'):
                tcol = 'tid' if sfx == '' else f'tid{sfx}'
                pas = (k3[f'ratio{sfx}'] * S.K >= K - 1e-9) & (k3[f'nsta{sfx}'] >= S.NSTA) & (k3[f'nnonpb{sfx}'] >= S.NNONPB)
                pas &= k3[tcol].map(grp).eq('box')
                ok |= pas.fillna(False).values
            out.append(f'K{K:g}: full {len(full)} top3 {int(ok.sum())}')
        print(d, len(c), 'cand ->', len(k3), 'rows;', '; '.join(out))


def donors(a):
    """injection donors: distance to the nearest kept box template, and whether a donor is the same physical event
    (+-2 s) as any template (kept or merged-away; the combined catalogue can hold one event under two ids)."""
    import sci_fd_mf_templates as TP
    tp = tpls()
    Dn = pd.read_csv(f'{C.OUT}/inject_donors.csv', dtype={'id': str})
    R = pd.read_csv(TP.RELOC)
    R['t'] = pd.to_datetime(dict(year=R.yr, month=R.mo, day=R.dy, hour=R.hr, minute=R.mi)) + pd.to_timedelta(R.sc, 's')
    R['id'] = R.id.astype(str)
    Dn = Dn.merge(R[['id', 't']], on='id', how='left')
    bx = np.array([[T['x'], T['y'], T['z']] for T in tp if T['group'] == 'box'])
    Dn['dmin'] = np.sqrt(((Dn[['x', 'y', 'z']].values[:, None, :] - bx[None]) ** 2).sum(2)).min(1)
    allt = pd.read_csv(f'{C.OUT}/templates.csv', dtype={'id': str})
    for lab, X in (('kept templates', allt[allt.kept]), ('all built templates', allt)):
        tt = np.sort(pd.to_datetime(X.t).values.astype('datetime64[ns]').astype(np.int64))
        dt = Dn.t.values.astype('datetime64[ns]').astype(np.int64)
        n = np.searchsorted(tt, dt + 2_000_000_000, 'right') - np.searchsorted(tt, dt - 2_000_000_000, 'left')
        print(f'donors that are a {lab} event (+-2 s): {int((n > 0).sum())} of {len(Dn)}')
    print('donor dmin to nearest kept box template (km) bins:',
          pd.cut(Dn.dmin, [0, 0.25, 0.5, 1, 2, 99]).value_counts().sort_index().to_dict())
    print('donor mag percentiles', np.percentile(Dn.mag, [0, 25, 50, 75, 100]).round(2))
    I = pd.read_csv(f'{C.OUT}/dense_injections_pilot.csv')
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    I['found95'] = I.found & (I.ratio * S.K >= kf - 1e-9)
    g = I[(I.m_target > 1) & ~I.aftershock]
    print('M>1 not-aftershock injections by dbin: found at K=9 / at K_final (from stored ratio):')
    print(g.groupby('dbin').agg(n=('found', 'size'), k9=('found', 'mean'), kf=('found95', 'mean')).round(3).to_string())


def tdomain(a):
    """FFT engine vs independent time-domain CC: meancc of each detection vs the mean of the per-window time-domain
    CC at the template lag (_win.cc0, sci_fd_mf_scan.extras), station value cc_NET.STA vs max cc0 over its windows."""
    out = []
    for f in sorted(glob.glob(f'{PROD}/*_det.parquet')):
        d = pd.read_parquet(f)
        w = pd.read_parquet(f.replace('_det', '_win'))
        if not len(d) or not len(w):
            continue
        tp = tpls() if not out else tp
        nw = {T['tid']: len(T['windows']) for T in tp}
        g = w.groupby(['time', 'tid']).agg(m=('cc0', 'mean'), n=('cc0', 'size')).reset_index()
        m = d.merge(g, on=['time', 'tid'])
        full = m[(m.n == m.nwin) & (m.n == m.tid.map(nw))]
        w['code'] = w.cid.str.rsplit('.', n=1).str[0]
        s = w.groupby(['time', 'tid', 'code']).cc0.max().reset_index()
        s = s.merge(d, on=['time', 'tid'])
        s['eng'] = [r[f"cc_{r['code']}"] for _, r in s.iterrows()]
        out.append(dict(day=os.path.basename(f)[:10], n=len(full), dmean=float(np.abs(full.meancc - full.m).max()) if len(full) else np.nan,
                        dsta=float(np.nanmax(np.abs(s.eng - s.cc0))) if len(s) else np.nan))
    print(pd.DataFrame(out).describe().to_string())


def midnight(a):
    """origin times of >= 6 x MAD candidates (top of each deduped group) and detections near the day edges."""
    rows = []
    for f in sorted(glob.glob(f'{PROD}/*_cand.parquet')):
        c = pd.read_parquet(f, columns=['time', 'is_det', 'ratio'])
        tod = (c.time - c.time.dt.floor('D')).dt.total_seconds().values
        rows.append(pd.DataFrame(dict(tod=tod, det=c.is_det.values)))
    D = pd.concat(rows)
    n = len(D)
    for lab, lo, hi in (('first 60 s', 0, 60), ('last 60 s', 86340, 86400), ('last 20 s', 86380, 86400), ('mid-day 60 s x 10', 43200, 43800)):
        k = ((D.tod >= lo) & (D.tod < hi))
        exp = n * (hi - lo) / 86400
        print(f'{lab}: candidates {int(k.sum())} (uniform expectation {exp:.1f}); detections {int((k & D.det).sum())} '
              f'(expect {D.det.sum() * (hi - lo) / 86400:.1f})')
    h = np.histogram(D.tod[D.tod >= 86280], bins=np.arange(86280, 86401, 10))[0]
    print('last 2 min, 10-s bins:', h.tolist(), ' first 2 min:', np.histogram(D.tod[D.tod < 120], bins=np.arange(0, 121, 10))[0].tolist())


def recall_box(a):
    """post.py recall counts any detection (incl. guard-won) with cat_id; recall restricted to box-won / fault."""
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', low_memory=False)
    for lab, X in (('all D', D), ('box-won', D[D.tgroup == 'box']), ('fault', D[D.fault])):
        print(lab, 'catalogued matches', X.cat_id.nunique())
    print('guard-won with cat_id:', int(D[(D.tgroup == 'guard')].cat_id.notna().sum()))


def tiers(a):
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', low_memory=False)
    h = D[D.tier == 'HIGH']
    print('HIGH', len(h), 'loc_ok False:', int((~h.loc_ok).sum()), 'far:', int(h.far.sum()), 'low_station_day:', int(h.low_station_day.sum()),
          'ratio*9 min', round(float((h.ratio * 9).min()), 3), 'nsta min', int(h.nsta.min()))
    print('tier counts', D.tier.value_counts().to_dict(), 'fault', int(D.fault.sum()))


def moh95(a):
    """Mohanna leave-out recall at K = 9 and K_final, with and without the benchmark events that are template events."""
    import sci_fd_mf_validate as V
    tp = tpls()
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp]).set_index('tid')
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    days = ['2022-12-20', '2022-12-21', '2022-12-28']
    B = V.bench_sets()['mohanna_ferndale']
    B = B[B.t.dt.strftime('%Y-%m-%d').isin(days)].reset_index(drop=True)
    kb = TI[TI.group == 'box']
    tt = np.sort(pd.to_datetime(kb.t).values.astype('datetime64[ns]').astype(np.int64))
    bt = B.t.values.astype('datetime64[ns]').astype(np.int64)
    istpl = (np.searchsorted(tt, bt + 2_000_000_000, 'right') - np.searchsorted(tt, bt - 2_000_000_000, 'left')) > 0
    for K in (9.0, kf):
        for mode in ('all', 'no_mohanna'):
            rows = []
            for d in days:
                c = pd.read_parquet(f'{PROD}/{d}_cand.parquet')
                m = c.is_det & (c.ratio * S.K >= K - 1e-9)
                if mode == 'no_mohanna':
                    m &= c.tid.map(TI.grp) != 'mohanna_reloc'
                x = S.dedupe_fast(c[m], S.DEDUP)
                x = x[x.tid.map(TI.group) == 'box'].copy()
                x['x'], x['y'] = x.tid.map(TI.x), x.tid.map(TI.y)
                rows.append(x)
            mt, _ = V.match(B, pd.concat(rows, ignore_index=True))
            print(f'K {K:g} {mode}: recall {np.mean(mt >= 0):.3f} (n {len(B)}); excluding template events {np.mean(mt[~istpl] >= 0):.3f} (n {int((~istpl).sum())})')



if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what')
    ap.add_argument('--day', default='2016-06-15')
    ap.add_argument('--mode', default='real')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=3)
    ap.add_argument('--outdir', default=f'{SCR}/mfreview')
    a = ap.parse_args()
    globals()[a.what](a)

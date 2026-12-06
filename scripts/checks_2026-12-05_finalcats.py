#!/usr/bin/env python3
"""Review checks of the final Ferndale catalogues (data/sci/ferndale_mf/final/; plans/ferndale_fault_mf_code_review.md,
section 'Final catalogues review', 2026-12-05). Read-only on the data; scratch files only in the session scratchpad.
  trim      hypoDD WRCC 3 (sets 4-5): per chunk and cluster the cc-data share and RMSCC per iteration (is the share still
            falling at the end?), location change from iteration 12 (end of set 3) and 13 (first cc-led, mild trimming)
            to the final, for all events and for the separations of accepted repeater pairs; the family SVD runs (WRCC
            6 / 4); residual distribution of ALL cc data at the final model (hypoDD.res) vs the kept data
  wrcctest  rerun a sample of family SVD runs in the scratchpad with a fixed absolute cc cutoff (WRCC = 0.010 s in sets 4-5)
            and compare separations, errors and overlap classes with the production runs (cost / effect estimate)
  episodes  rep_type / episode logic: recomputed from the events file; edge cases; quasi-periodic definition with 3 events
  conv      overlap conversions: radii recomputed (MM2018, R2016), 1x vs 2x consistency, family counts at 1x for all
  twooftwo  two_of_two_share definitions
  winov     window_overlap events: neighbour magnitudes, their share in accepted pairs and votes
  readme    README numbers and column lists against the files
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_finalcats.py <what>
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402

FIN = f'{C.OUT}/final'
REL = f'{C.OUT}/hypodd'
REP = f'{C.OUT}/repeaters'
HB = f'{C.BASE}/hypodd'
FAMD = f'{C.BASE}/hypodd_fam'
SCR = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/finalcats'
BIN = f'{C.ROOT}/tools/HypoDD_big5/src/hypoDD/hypoDD'
ITRE = re.compile(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)', re.M)


def it_tables(txt):
    out = []
    for bl in re.split(r'RELOCATION OF CLUSTER:\s*\d+', txt)[1:]:
        its = ITRE.findall(bl)
        if its:
            out.append(np.array([[float(v) for v in r] for r in its]))
    return out


def read_reloc(f):
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        return pd.DataFrame()
    R = pd.read_csv(f, sep=r'\s+', header=None, usecols=range(10))
    R.columns = ['hid', 'lat', 'lon', 'depth', 'xm', 'ym', 'zm', 'ex', 'ey', 'ez']
    return R.apply(pd.to_numeric, errors='coerce').dropna(subset=['hid'])


def xyz(R):
    k = np.cos(np.radians(40.5))
    return np.c_[R.lon.values * 111195 * k, R.lat.values * 111195, R.depth.values * 1000]


def trim():
    rows = []
    for d in sorted(glob.glob(f'{HB}/chunk_*')):
        T = it_tables(open(f'{d}/hypoDD.stdout', errors='replace').read())
        if not T:
            continue
        big = max(range(len(T)), key=lambda i: T[i].shape[0] and 0 or 0)
        for ci, t in enumerate(T[:3]):
            if t.shape[0] < 20:
                continue
            ccp = t[:, 4]
            rows.append(dict(chunk=os.path.basename(d), cluster=ci + 1, cc_pct_it12=ccp[11], cc_pct_it13=ccp[12], cc_pct_it19=ccp[18],
                             cc_pct_final=ccp[-1], still_falling=bool(ccp[-1] < ccp[-2]), rmscc_it12=t[11, 7], rmscc_it13=t[12, 7],
                             rmscc_final=t[-1, 7]))
    T = pd.DataFrame(rows)
    print(T.to_string())
    # location change it12 -> final and it13 -> final (cluster 1 = largest of each chunk)
    sh = []
    for d in sorted(glob.glob(f'{HB}/chunk_*')):
        for c in (1, 2, 3):
            a12, a13, a20 = (read_reloc(f'{d}/hypoDD.reloc.{c:03d}.{i:03d}') for i in (12, 13, 20))
            if not len(a20) or not len(a12):
                continue
            m = a12.merge(a20, on='hid', suffixes=('_12', '_20')).merge(a13.add_suffix('_13').rename(columns={'hid_13': 'hid'}), on='hid')
            p12 = xyz(m[['lat_12', 'lon_12', 'depth_12']].set_axis(['lat', 'lon', 'depth'], axis=1))
            p13 = xyz(m[['lat_13', 'lon_13', 'depth_13']].set_axis(['lat', 'lon', 'depth'], axis=1))
            p20 = xyz(m[['lat_20', 'lon_20', 'depth_20']].set_axis(['lat', 'lon', 'depth'], axis=1))
            # remove the common (centroid) shift: relative structure is what matters
            d12 = (p20 - p20.mean(0)) - (p12 - p12.mean(0))
            d13 = (p20 - p20.mean(0)) - (p13 - p13.mean(0))
            sh.append(pd.DataFrame(dict(hid=m.hid, s12=np.linalg.norm(d12, axis=1), s13=np.linalg.norm(d13, axis=1),
                                        x12=p12[:, 0], y12=p12[:, 1], z12=p12[:, 2], x13=p13[:, 0], y13=p13[:, 1], z13=p13[:, 2],
                                        x20=p20[:, 0], y20=p20[:, 1], z20=p20[:, 2], chunk=os.path.basename(d), cl=c)))
    S = pd.concat(sh, ignore_index=True)
    print(f'events in clusters 1-3 of the chunks: {len(S)}; relative shift (centroid removed) it12 -> final: median {S.s12.median():.1f} m, '
          f'p90 {S.s12.quantile(.9):.1f} m; it13 -> final (progressive trimming only): median {S.s13.median():.1f} m, p90 {S.s13.quantile(.9):.1f} m')
    # repeater pair separations at it13 vs final
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'hid', 'rep_k'])
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv', usecols=['fam', 'i', 'j', 'sep_m'])
    rk2hid = dict(zip(U.rep_k, U.hid))
    O['hi'], O['hj'] = O.i.map(rk2hid), O.j.map(rk2hid)
    Sx = S.drop_duplicates('hid').set_index('hid')
    m = O.hi.isin(Sx.index) & O.hj.isin(Sx.index)
    o = O[m]
    a, b = Sx.loc[o.hi], Sx.loc[o.hj]
    same = (a.chunk.values == b.chunk.values) & (a.cl.values == b.cl.values)
    s13 = np.sqrt((a.x13.values - b.x13.values) ** 2 + (a.y13.values - b.y13.values) ** 2 + (a.z13.values - b.z13.values) ** 2)[same]
    s20 = np.sqrt((a.x20.values - b.x20.values) ** 2 + (a.y20.values - b.y20.values) ** 2 + (a.z20.values - b.z20.values) ** 2)[same]
    s12 = np.sqrt((a.x12.values - b.x12.values) ** 2 + (a.y12.values - b.y12.values) ** 2 + (a.z12.values - b.z12.values) ** 2)[same]
    print(f'accepted repeater pairs inside one chunk cluster: {same.sum()}; separation median it12 {np.median(s12):.0f} m, it13 {np.median(s13):.0f} m, '
          f'final {np.median(s20):.0f} m; final/it13 ratio median {np.median(s20 / np.maximum(s13, 1)):.2f}; '
          f'share of pairs closer at the final than at it13: {np.mean(s20 < s13):.2f}')
    # residuals of ALL cc data at the final model
    for d in sorted(glob.glob(f'{HB}/chunk_*'))[:3]:
        R = pd.read_csv(f'{d}/hypoDD.res', sep=r'\s+', header=None, skiprows=1, usecols=range(9), low_memory=False)
        R.columns = ['sta', 'dt', 'c1', 'c2', 'idx', 'qual', 'res', 'wt', 'offs']
        R = R.apply(pd.to_numeric, errors='coerce')
        cc = R[R.idx <= 2]
        kept = cc.wt > 1e-6
        print(f'{os.path.basename(d)}: cc rows {len(cc):,}; kept (wt > 0) {kept.mean():.2f}; |res| ms all: median {cc.res.abs().median():.1f}, '
              f'p75 {cc.res.abs().quantile(.75):.1f}, p90 {cc.res.abs().quantile(.9):.1f}; kept: median {cc[kept].res.abs().median():.1f}, '
              f'max {cc[kept].res.abs().max():.1f}; rejected: median {cc[~kept].res.abs().median():.1f}')
    # family SVD runs
    fr = []
    for d in sorted(glob.glob(f'{FAMD}/fam_*'))[:400]:
        f = f'{d}/hypoDD.stdout'
        if not os.path.exists(f):
            continue
        T = it_tables(open(f, errors='replace').read())
        if T and T[0].shape[0] >= 20:
            fr.append((T[0][11, 4], T[0][12, 4], T[0][-1, 4], T[0][-1, 4] < T[0][-2, 4]))
    fr = np.array(fr)
    print(f'family SVD runs (first 400, WRCC 6 / 4): cc share it12 {np.median(fr[:, 0]):.0f} %, it13 {np.median(fr[:, 1]):.0f} %, final '
          f'{np.median(fr[:, 2]):.0f} % (p10 {np.percentile(fr[:, 2], 10):.0f} %); still falling at the end {fr[:, 3].mean():.2f}')


def wrcctest():
    """rerun a sample of single-family SVD runs with a fixed absolute cutoff (sets 4-5 WRCC = 0.010 s); compare."""
    import random
    os.makedirs(SCR, exist_ok=True)
    dirs = [d for d in sorted(glob.glob(f'{FAMD}/fam_?????')) if os.path.exists(f'{d}/hypoDD.reloc') and os.path.getsize(f'{d}/hypoDD.reloc') > 0]
    random.seed(4)
    dirs = random.sample(dirs, min(int(os.environ.get('NFAM', 40)), len(dirs)))
    jobs = []
    for d in dirs:
        o = f'{SCR}/{os.path.basename(d)}'
        shutil.rmtree(o, ignore_errors=True)
        os.makedirs(o)
        for fn in ('dt.cc', 'dt.ct', 'event.sel', 'station.sel'):
            shutil.copy(f'{d}/{fn}', o)
        inp = open(f'{d}/hypoDD.inp').read()
        inp = inp.replace('   4  1  0.5  6  2  0.01  0.005  4  6  300', '   4  1  0.5  0.010  2  0.01  0.005  4  6  300')
        inp = inp.replace('   4  1  0.5  4  1.5  0.01  0.005  4  6  300', '   4  1  0.5  0.010  1.5  0.01  0.005  4  6  300')
        open(f'{o}/hypoDD.inp', 'w').write(inp)
        jobs.append((d, o))
    from multiprocessing import Pool
    with Pool(max(1, min(4, C.free_procs(4)))) as p:
        p.map(_run1, [o for _, o in jobs])
    rows = []
    for d, o in jobs:
        a, b = read_reloc(f'{d}/hypoDD.reloc'), read_reloc(f'{o}/hypoDD.reloc')
        if not len(a) or not len(b):
            continue
        m = a.merge(b, on='hid', suffixes=('_p', '_f'))
        pa, pb = m[['xm_p', 'ym_p', 'zm_p']].values, m[['xm_f', 'ym_f', 'zm_f']].values
        ea = np.sqrt(m.ex_p ** 2 + m.ey_p ** 2 + m.ez_p ** 2)
        eb = np.sqrt(m.ex_f ** 2 + m.ey_f ** 2 + m.ez_f ** 2)
        n = len(m)
        ii, jj = np.triu_indices(n, 1)
        sa = np.linalg.norm(pa[ii] - pa[jj], axis=1)
        sb = np.linalg.norm(pb[ii] - pb[jj], axis=1)
        T1 = it_tables(open(f'{d}/hypoDD.stdout', errors='replace').read())
        T2 = it_tables(open(f'{o}/hypoDD.stdout', errors='replace').read())
        rows.append(dict(fam=os.path.basename(d), n=n, med_err_prod=float(np.median(ea)), med_err_fixed=float(np.median(eb)),
                         med_sep_prod=float(np.median(sa)), med_sep_fixed=float(np.median(sb)),
                         med_abs_dsep=float(np.median(np.abs(sa - sb))), cc_pct_prod=T1[0][-1, 4] if T1 else np.nan,
                         cc_pct_fixed=T2[0][-1, 4] if T2 else np.nan))
    R = pd.DataFrame(rows)
    print(R.round(1).to_string())
    print(f'families compared {len(R)}; error ratio fixed/prod median {np.median(R.med_err_fixed / R.med_err_prod):.2f}; '
          f'separation ratio median {np.median(R.med_sep_fixed / R.med_sep_prod):.2f}; cc share prod {R.cc_pct_prod.median():.0f} % vs fixed {R.cc_pct_fixed.median():.0f} %')


def _run1(o):
    import time
    t = time.time()
    with open(f'{o}/hypoDD.stdout', 'w') as fo:
        subprocess.run([BIN, 'hypoDD.inp'], cwd=o, stdout=fo, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1'))
    open(f'{o}/runtime.txt', 'w').write(f'{time.time() - t:.1f}\n')


def episodes():
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    R = pd.read_csv(f'{FIN}/ferndale_repeaters.csv', parse_dates=['time'])
    bad = 0
    for f, g in R.groupby('family'):
        t = g.time.sort_values().values.astype('datetime64[s]').astype(np.int64)
        gap = np.r_[np.inf, np.diff(t)]
        ep = np.cumsum(gap > 86400) - 1
        sizes = np.bincount(ep)
        rt = 'repeater' if (sizes >= 2).sum() == 0 else 'burst' if len(sizes) == 1 else 'burst+repeater'
        if rt != F.set_index('family').rep_type[f]:
            bad += 1
    print('rep_type recomputed mismatches:', bad)
    print('n by rep_type:', F.groupby('rep_type').n.describe()[['count', 'min', '50%', 'max']].to_dict('index'))
    print('2-member burst families (both within 1 day):', int(((F.rep_type == 'burst') & (F.n == 2)).sum()), '; burst families n<=3:', int(((F.rep_type == 'burst') & (F.n <= 3)).sum()))
    br = F[F.rep_type == 'burst+repeater']
    print('burst+repeater: n_episodes distribution', br.n_episodes.value_counts().sort_index().head(6).to_dict(),
          '; with exactly 2 episodes (one episode interval only):', int((br.n_episodes == 2).sum()),
          '; one burst episode + only isolated members:', int(((br.n_burst_episodes == 1)).sum()))
    print('episode_cv NaN in burst+repeater:', int(br.episode_cv.isna().sum()), '; episode_cv < 1 with 3 episodes:',
          int(((br.n_episodes == 3) & (br.episode_cv < 1)).sum()), 'of', int((br.n_episodes == 3).sum()))
    q = F[F.rep_subtype == 'quasi-periodic']
    print('quasi-periodic repeaters by n:', q.n.value_counts().sort_index().to_dict(),
          '(with 3 events the CV of 2 intervals, population std, is < 1 by construction)')
    rep = F[(F.rep_type == 'repeater') & (F.n >= 3) & (F.span_d >= 365)]
    print('repeater families n >= 3, span >= 1 yr:', len(rep), '; CV < 1:', int((rep.cv < 1).sum()), '; with n >= 5:', int((rep.n >= 5).sum()),
          '; n >= 5 and CV < 0.5:', int(((rep.n >= 5) & (rep.cv < 0.5)).sum()))
    # in_burst consistency with episodes
    sz = R.groupby(['family', 'episode_id']).size()
    R['ep_size'] = [sz[(a, b)] for a, b in zip(R.family, R.episode_id)]
    print('in_burst == (episode size >= 2):', bool((R.in_burst == (R.ep_size >= 2)).all()))


def conv():
    from sci_fd_mf_repeaters import rupture_radius_m as rr
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')
    f = {'MM2018': lambda m: np.where(m < 4.3, 2 / 3 * m + 1.14, m), 'R2016': lambda m: np.where(m < 4.0, 0.754 * m + 0.88, m), 'M': lambda m: m}
    for cn, fc in f.items():
        r = rr(fc(O.mi.values), 3e6) + rr(fc(O.mj.values), 3e6)
        print(f'{cn}: rsum 3 MPa recomputed max |d| {np.nanmax(np.abs(r - O[f"rsum_{cn}_3MPa"])):.2e} m; median r_sum {np.median(r):.0f} m')
        a, b = O[f'class_{cn}_3MPa_1x'], O[f'class_{cn}_3MPa_2x']
        print(f'   1x->2x: demonstrated at 2x but not at 1x {int(((b == "demonstrated") & (a != "demonstrated")).sum())}; separated at 2x but not 1x '
              f'{int(((b == "separated") & (a != "separated")).sum())}')
    m = np.r_[O.mi, O.mj]
    print('pair magnitudes (MF): range', round(np.nanmin(m), 2), '..', round(np.nanmax(m), 2), '; median', round(np.nanmedian(m), 2),
          '; share < 0 (outside R2016 0 < ML < 4):', round(float(np.mean(m < 0)), 3))
    print('Mw for M 0.5 / 1 / 2: M', [0.5, 1, 2], 'MM2018', [round(2 / 3 * x + 1.14, 2) for x in (0.5, 1, 2)], 'R2016', [round(0.754 * x + 0.88, 2) for x in (0.5, 1, 2)])
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    for cn in ('M', 'MM2018', 'R2016'):
        print(cn, '1x', F[f'overlap_{cn}_3MPa_1x'].value_counts().to_dict(), '| 2x', F[f'overlap_{cn}_3MPa_2x'].value_counts().to_dict())
    print('pairs: median separation', round(O.sep_m.median()), 'm; median 2-sigma', round(2 * O.sig1_m.median()), 'm; multi-run pairs',
          int((O.n_runs > 1).sum()), 'median spread', round(O[O.n_runs > 1].sep_spread_m.median(), 1), 'm vs their median 2-sigma',
          round(2 * O[O.n_runs > 1].sig1_m.median(), 1), 'm')


def twooftwo():
    P = pd.read_csv(f'{REP}/f100_pairs_90.csv')
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    print('all accepted fixed_90 pairs: 2-of-2 share', round(P.two_of_two.mean(), 3), '; strict pairs 2-of-2 share', round(P[P.strict].two_of_two.mean(), 3))
    print('strict families: two_of_two_share (all accepted pairs among members) median', F.two_of_two_share.median(), 'mean', round(F.two_of_two_share.mean(), 3),
          '; families with share > 0:', int((F.two_of_two_share > 0).sum()))


def winov():
    R = pd.read_csv(f'{FIN}/ferndale_repeaters.csv', parse_dates=['time'])
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'mag_mf'], parse_dates=['time'])
    t = D.time.values.astype('datetime64[ns]').astype(np.int64)
    o = np.argsort(t)
    t, m = t[o], D.mag_mf.values[o]
    W = R[R.window_overlap].copy()
    dm, dts = [], []
    for r in W.itertuples():
        tv = pd.Timestamp(r.time).value
        a, b = np.searchsorted(t, tv - 15e9), np.searchsorted(t, tv + 30e9)
        idx = [i for i in range(a, b) if abs(t[i] - tv) > 0.5e9]
        if idx:
            k = max(idx, key=lambda i: np.nan_to_num(m[i], nan=-9))
            dm.append(m[k] - r.mag_mf)
            dts.append((t[k] - tv) / 1e9)
        else:
            dm.append(np.nan)
            dts.append(np.nan)
    W['dm'], W['dt'] = dm, dts
    print(f'window_overlap events {len(W)} of {len(R)}; in_burst share {W.in_burst.mean():.2f} (all events {R.in_burst.mean():.2f}); '
          f'neighbour from MF catalogue found {W.dm.notna().mean():.2f}; neighbour >= 0.5 larger: {np.mean(W.dm >= 0.5):.2f}; '
          f'neighbour larger and inside +2..+25 s: {np.mean((W.dm >= 0) & W.dt.between(2, 25)):.2f}')
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    fam_w = W.groupby('family').size()
    print('families with a window_overlap member:', len(fam_w), 'of', len(F), '; families where all members are window_overlap:',
          int(sum(fam_w.get(f, 0) == n for f, n in zip(F.family, F.n))))
    print('by rep_type, share of window_overlap events:', R.groupby('rep_type').window_overlap.mean().round(2).to_dict())


def readme():
    c = json.load(open(f'{FIN}/counts.json'))
    A = pd.read_csv(f'{FIN}/ferndale_mf_catalog.csv', low_memory=False)
    AR = pd.read_csv(f'{FIN}/ferndale_mf_catalog_robust.csv', low_memory=False)
    B = pd.read_csv(f'{FIN}/ferndale_hypodd_reloc.csv')
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    R = pd.read_csv(f'{FIN}/ferndale_repeaters.csv')
    Fa = pd.read_csv(f'{FIN}/ferndale_colocated_all_fixed90.csv')
    print('A rows', len(A), A.tier.value_counts().to_dict(), 'reloc', int(A.reloc.sum()), '| robust', len(AR), set(AR.tier))
    print('A post_mainshock_24h any True:', bool(A.post_mainshock_24h.any()))
    print('A family_fixed90 >= 0', int((A.family_fixed90 >= 0).sum()), 'family_strict >= 0', int((A.family_strict >= 0).sum()))
    print('B rows', len(B), 'unique hid', B.hid.nunique())
    print('C families', len(F), 'events', len(R), 'sum n', int(F.n.sum()), '| all-fixed90 file rows', len(Fa), 'events', int(Fa.n.sum()))
    print('rep_type', F.rep_type.value_counts().to_dict(), 'edge', int(F.edge.sum()), 'extends', int(F.extends_fixed90.notna().sum()))
    print('A columns', list(A.columns))
    print('R columns', list(R.columns))
    # null tests: production null over every day (from the scan store) vs the README statement
    Q = pd.read_csv(f'{C.OUT}/dense_false_by_tier.csv', index_col=0)
    print('pilot (19 days) tier table:\n', Q.to_string())
    vis = pd.read_csv(f'{C.OUT}/visual_check_summary.csv', index_col=0)
    print('visual check:', {k: f'{r.earthquake}/{r.sum()}' for k, r in vis.iterrows()})
    txt = open(f'{FIN}/README.md').read()
    for s in ('19 test days', '4,954', '0 HIGH', 'M90 0.55', '0.63', '98 / 94 / 86 / 73 / 40', '71 %', '52 %', '18 %'):
        print(f'README contains {s!r}:', s in txt)


if __name__ == '__main__':
    globals()[sys.argv[1]]()

#!/usr/bin/env python3
"""Review checks of the empirical-error overlap pass (stage famemp, sci_fd_mf_hypodd.py; plans/ferndale_fault_mf_code_review.md,
section 'Empirical-error overlap review', 2026-12-06). Read-only on the data; reruns only in the session scratchpad.
  why      old (SVD-only 2x, abs-cutoff family runs) vs new (emp) per pair and per family: separation, sigma, e, cutoff;
           decomposition of the families that became demonstrated
  runs     completeness of the 3 x 821 runs (finished, reloc ids within event.sel), pairs per number of cutoffs, unclassified
           families and why
  dup      determinism / double-run check: a sample of run directories (smallest-first = helper domain, and others) rerun in the
           scratchpad from copies of their inputs; hypoDD.reloc must be byte-identical
  agree    counts.json, README, family CSVs, class-count CSV, figure legend text
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-06_famemp.py <what>
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402

REL = f'{C.OUT}/hypodd'
FIN = f'{C.OUT}/final'
EMPD = f'{C.BASE}/hypodd_famemp'
SCR = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/famemp'
BIN = f'{C.ROOT}/tools/HypoDD_big5/src/hypoDD/hypoDD'


def md5(f):
    return hashlib.md5(open(f, 'rb').read()).hexdigest()


def why():
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')
    N = pd.read_csv(f'{REL}/family_pair_overlap_emp_f100.csv')
    m = O.merge(N, on=['fam', 'i', 'j'], suffixes=('_o', '_n'))
    print(f'pairs old {len(O)}, new {len(N)}, both {len(m)}; only old {len(O) - len(m)}, only new {len(N) - len(m)}')
    eo = 2 * 2 * m.sig1_m_o                     # provisional: s +- 2 x (2 sigma)
    en = 2 * m.e_m                              # new: s +- 2 x max(2 sigma, spread)
    print(f'median: sep old {m.sep_m_o.median():.0f} new {m.sep_m_n.median():.0f} m; 2 sigma old {2 * m.sig1_m_o.median():.0f} new '
          f'{2 * m.sig1_m_n.median():.0f} m; half-width old {eo.median():.0f} new {en.median():.0f} m; new half-width < old in '
          f'{np.mean(en < eo):.2f} of pairs; sigma_new < sigma_old in {np.mean(m.sig1_m_n < m.sig1_m_o):.2f}; '
          f'sep_new < sep_old in {np.mean(m.sep_m_n < m.sep_m_o):.2f}')
    Cf = pd.read_csv(f'{REL}/abs_cutoff_families.csv').set_index('run')
    CT = pd.read_csv(f'{REL}/famemp_cutoffs.csv').set_index('run')
    print(f'cutoff: old (3 x spread) median {1000 * Cf.abs_cutoff_s[Cf.ok_before].median():.1f} ms; new c0 median {1000 * CT.c0_s.median():.1f} ms; '
          f'c0 raised by the chunk floor in {np.mean(CT.chunk_cutoff_s > CT.fam_cutoff_s):.2f} of runs')
    for cn in ('M', 'R2016', 'MM2018'):
        a, b = m[f'class_{cn}_3MPa_2x'], m[f'class_{cn}_3MPa_emp2x']
        up = (b == 'demonstrated') & (a != 'demonstrated')
        dn = (a == 'demonstrated') & (b != 'demonstrated')
        x = m[up]
        print(f'{cn}: pairs demonstrated old {int((a == "demonstrated").sum())} new {int((b == "demonstrated").sum())}; became demonstrated {int(up.sum())} '
              f'(their sep old->new median {x.sep_m_o.median():.0f}->{x.sep_m_n.median():.0f} m, 2sigma {2 * x.sig1_m_o.median():.0f}->{2 * x.sig1_m_n.median():.0f} m, '
              f'half-width {(4 * x.sig1_m_o).median():.0f}->{(2 * x.e_m).median():.0f} m); lost {int(dn.sum())}')
        # strict families (final CSV) that changed to demonstrated: driven by which change?
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    S = pd.read_csv(f'{REL}/family_overlap_svd_f100.csv').set_index('fam')
    for cn in ('M', 'R2016', 'MM2018'):
        new = F[f'overlap_{cn}_3MPa_2x']
        old_col = f'overlap_{cn}_3MPa_2x_svd_only' if f'overlap_{cn}_3MPa_2x_svd_only' in F else None
        if old_col:
            old = F[old_col]
            ch = (new != old)
            print(f'{cn} strict families: changed {int(ch.sum())}; old->new transitions {pd.crosstab(old, new).to_dict()}')
    # simulate: new runs' sep and sigma with the OLD rule (4 sigma) -> isolates the effect of the runs vs the effect of e
    from sci_fd_mf_repeaters import rupture_radius_m as rr
    conv = {'M': lambda q: q, 'R2016': lambda q: np.where(q < 4, 0.754 * q + 0.88, q), 'MM2018': lambda q: np.where(q < 4.3, 2 / 3 * q + 1.14, q)}
    for cn, fc in conv.items():
        r = rr(fc(N.mi.values), 3e6) + rr(fc(N.mj.values), 3e6)
        dem_sigonly = N.sep_m + 4 * N.sig1_m <= r
        dem_emp = N.sep_m + 2 * N.e_m <= r
        print(f'{cn}: new runs, pairs demonstrated with the SVD-only 2x rule {int(dem_sigonly.sum())}, with e {int(dem_emp.sum())}')


def runs():
    CT = pd.read_csv(f'{REL}/famemp_cutoffs.csv')
    bad, nf = [], 0
    for run in CT.run:
        for s in ('s080', 's100', 's125'):
            d = f'{EMPD}/{s}/{run}'
            st = f'{d}/hypoDD.stdout'
            ok = os.path.exists(st) and 'Program hypoDD finished' in open(st, errors='replace').read() and os.path.exists(f'{d}/hypoDD.reloc')
            if not ok:
                bad.append(f'{s}/{run}')
                continue
            nf += 1
    print(f'runs {3 * len(CT)}; finished with reloc {nf}; not finished {len(bad)} {bad[:10]}')
    # banners: a run executed twice into the same directory would show two 'starting hypoDD' banners only if appended;
    # hypoDD.log is rewritten, so instead count runs whose log is older than their stdout start (not reliable) -> see dup()
    N = pd.read_csv(f'{REL}/family_pair_overlap_emp_f100.csv')
    print('pairs by number of cutoffs available:', N.n_scales.value_counts().to_dict(), '; spread NaN:', int(N.sep_spread_m.isna().sum()))
    print(f'spread > 2 sigma in {np.mean(N.sep_spread_m > 2 * N.sig1_m):.3f} of pairs; e = spread in {np.mean(N.e_m > 2 * N.sig1_m + 1e-9):.3f}')
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    un_new = F[F.overlap_M_3MPa_2x == 'unclassified']
    un_old = F[F.overlap_M_3MPa_2x_svd_only == 'unclassified'] if 'overlap_M_3MPa_2x_svd_only' in F else un_new
    print(f'strict families unclassified: new {len(un_new)}, old {len(un_old)}, both {len(set(un_new.family) & set(un_old.family))}; '
          f'their size n: {un_new.n.describe()[["min", "50%", "max"]].to_dict()}; pairs_relocated_emp {un_new.get("pairs_relocated_emp", pd.Series(dtype=float)).describe()[["max"]].to_dict()}')
    # why unclassified: are the accepted (filtered) pairs present at all?
    import sci_fd_mf_hypodd as H
    E = pd.read_csv(f'{C.OUT}/repeaters/events_families.csv')
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'rep_k'])
    A = H._family_pairs('f100', E, dict(zip(U.rep_k, U.k)), 'f100_90_primary')
    Es = E.set_index('k')
    for f in un_new.family.head(40):
        pass
    strict_mem = {f: set(g.k) for f, g in E[E.f100_90s_primary >= 0].groupby('f100_90s_primary')}
    reasons = {}
    for f in un_new.family:
        ks = strict_mem.get(f, set())
        a = A[A.i.isin(ks) & A.j.isin(ks)]
        reasons.setdefault('no accepted pair after the >= 30 s / secondary filters' if not len(a) else 'pairs exist but not relocated', []).append(f)
    print('unclassified reasons:', {k: len(v) for k, v in reasons.items()})


def _run1(o):
    with open(f'{o}/hypoDD.stdout', 'w') as fo:
        subprocess.run([BIN, 'hypoDD.inp'], cwd=o, stdout=fo, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1'))


def dup():
    from multiprocessing import Pool
    os.makedirs(SCR, exist_ok=True)
    CT = pd.read_csv(f'{REL}/famemp_cutoffs.csv')
    allj = [f'{EMPD}/{s}/{run}' for run in CT.run for s in ('s080', 's100', 's125')]
    size = {d: os.path.getsize(f'{d}/dt.cc') * os.path.getsize(f'{d}/event.sel') for d in allj}
    allj.sort(key=lambda d: size[d])
    rng = np.random.default_rng(3)
    n_small = int(os.environ.get('NSMALL', 60))
    n_mid = int(os.environ.get('NMID', 20))
    cut = int(0.9 * len(allj))                     # the helper stopped before the last ~80 of the main runner's list
    sample = list(rng.choice(allj[:cut], n_small, replace=False)) + list(rng.choice(allj[cut:cut + 300], n_mid, replace=False))
    jobs = []
    for d in sample:
        o = f'{SCR}/{d.split("/")[-2]}_{d.split("/")[-1]}'
        shutil.rmtree(o, ignore_errors=True)
        os.makedirs(o)
        for fn in ('dt.cc', 'dt.ct', 'event.sel', 'station.sel', 'hypoDD.inp'):
            shutil.copy(f'{d}/{fn}', o)
        jobs.append((d, o))
    with Pool(max(1, min(8, C.free_procs(8)))) as p:
        p.map(_run1, [o for _, o in jobs])
    same, diff = 0, []
    for d, o in jobs:
        if md5(f'{d}/hypoDD.reloc') == md5(f'{o}/hypoDD.reloc'):
            same += 1
        else:
            diff.append(d)
    print(f'rerun sample {len(jobs)} (smallest 90 % domain {n_small}, near the meeting point {n_mid}): hypoDD.reloc identical {same}; '
          f'different {len(diff)} {diff[:10]}')
    # inputs read-only and hard-linked to the WRCC runs
    ro = sum(1 for d in allj[:300] if not (os.stat(f'{d}/dt.cc').st_mode & 0o222))
    print('first 300 runs: dt.cc read-only', ro)


def agree():
    c = json.load(open(f'{FIN}/counts.json'))
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    A = pd.read_csv(f'{FIN}/ferndale_colocated_all_fixed90.csv')
    K = pd.read_csv(f'{REL}/family_overlap_class_counts_emp_f100.csv')
    for cn in ('M', 'R2016', 'MM2018'):
        fc = F[f'overlap_{cn}_3MPa_2x'].value_counts().to_dict()
        ac_col = f'class_{cn}_3MPa_emp2x'
        acnt = A[ac_col].value_counts().to_dict() if ac_col in A else None
        kc = K[(K.magnitude_as_Mw == cn) & (K.stress_drop == '3MPa')].iloc[0].to_dict()
        print(f'{cn}: counts.json {c.get(f"C_overlap_{cn}_3MPa_2x")}; family CSV {fc}; all-657 CSV {acnt}; class-count CSV {kc}')
    txt = open(f'{FIN}/README.md').read()
    for s in ('4 / 22 / 26', '4 / 24 / 32', '3 / 13 / 15', 'max(2', 'provisional', 'empirical', '0.8', '1.25', '34', '56'):
        print(f'README contains {s!r}:', s in txt)
    import re
    for ln in txt.split('\n'):
        if re.search(r'demonstrated|unclassified', ln, re.I):
            print('  README:', ln.strip()[:220])


def robust():
    """classes with sigma taken as the MAX over the three cutoff runs (and also including the earlier abs-cutoff run), the
    separation of the x1 run and the cutoff spread as in famemp; family class = majority (strict families and all 657)."""
    import sci_fd_mf_hypodd as H
    from sci_fd_mf_repeaters import rupture_radius_m as rr
    CT = pd.read_csv(f'{REL}/famemp_cutoffs.csv')
    E = pd.read_csv(f'{C.OUT}/repeaters/events_families.csv')
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'rep_k'])
    A = H._family_pairs('f100', E, dict(zip(U.rep_k, U.k)), 'f100_90_primary')
    res = {}
    for s in ('s080', 's100', 's125'):
        Rk, ro = {}, {}
        for run in CT.run:
            R_ = H._read_fam_reloc(f'{EMPD}/{s}/{run}')
            if R_ is None:
                continue
            Rk[run] = R_
            for k in R_.index:
                ro.setdefault(k, set()).add(run)
        res[s] = (Rk, ro)
    rows = []
    for r in A.itertuples():
        out = {}
        for s, (Rk, ro) in res.items():
            ss, gg = [], []
            for run in ro.get(r.ki, set()) & ro.get(r.kj, set()):
                p, q = Rk[run].loc[r.ki], Rk[run].loc[r.kj]
                if not np.isfinite([p.ex, p.ey, p.ez, q.ex, q.ey, q.ez, p.xm, q.xm]).all():
                    continue
                ss.append(np.sqrt((p.xm - q.xm) ** 2 + (p.ym - q.ym) ** 2 + (p.zm - q.zm) ** 2))
                gg.append(np.sqrt(p.ex ** 2 + p.ey ** 2 + p.ez ** 2 + q.ex ** 2 + q.ey ** 2 + q.ez ** 2))
            if ss:
                out[s] = (np.median(ss), np.median(gg))
        if 's100' not in out:
            continue
        sv = np.array([v[0] for v in out.values()])
        gv = np.array([v[1] for v in out.values()])
        rows.append(dict(fam=r.fi, i=r.i, j=r.j, sep=out['s100'][0], sig100=out['s100'][1], sigmax=gv.max(), sigmin=gv.min(),
                         spread=np.ptp(sv) if len(sv) > 1 else np.nan, mi=E.mag_mf.values[r.i], mj=E.mag_mf.values[r.j]))
    P = pd.DataFrame(rows)
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')[['fam', 'i', 'j', 'sig1_m']].rename(columns={'sig1_m': 'sigold'})
    P = P.merge(O, on=['fam', 'i', 'j'], how='left')
    P['sigmax4'] = np.fmax(P.sigmax, P.sigold)
    print(f'pairs {len(P)}; sigma max/min over the 3 cutoffs: median ratio {np.median(P.sigmax / P.sigmin):.2f}, p90 {np.percentile(P.sigmax / P.sigmin, 90):.1f}; '
          f'share with ratio > 2: {np.mean(P.sigmax / P.sigmin > 2):.2f}')
    strict = {f: set(g.k) for f, g in E[E.f100_90s_primary >= 0].groupby('f100_90s_primary')}
    conv = {'M': lambda q: q, 'R2016': lambda q: np.where(q < 4, 0.754 * q + 0.88, q), 'MM2018': lambda q: np.where(q < 4.3, 2 / 3 * q + 1.14, q)}
    for lab, sig in (('sigma x1 run (as released)', P.sig100), ('sigma max of 3 cutoffs', P.sigmax), ('sigma max of 4 runs (+ earlier abs run)', P.sigmax4)):
        e = np.fmax(2 * sig, P.spread.fillna(0))
        out = []
        for cn, fc in conv.items():
            r = rr(fc(P.mi.values), 3e6) + rr(fc(P.mj.values), 3e6)
            cls = np.where(P.sep + 2 * e <= r, 'demonstrated', np.where(P.sep - 2 * e <= r, 'consistent', 'separated'))
            s = pd.Series(cls, index=P.index)
            fam_all = s.groupby(P.fam).agg(lambda c: c.value_counts().idxmax())
            ns = 0
            for f, ks in strict.items():
                m = P.i.isin(ks) & P.j.isin(ks)
                if m.any() and s[m].value_counts().idxmax() == 'demonstrated':
                    ns += 1
            out.append(f'{cn}: pairs {int((cls == "demonstrated").sum())}, families 657-set {int((fam_all == "demonstrated").sum())}, strict {ns}')
        print(f'{lab}: ' + ' | '.join(out))


if __name__ == '__main__':
    globals()[sys.argv[1]]()

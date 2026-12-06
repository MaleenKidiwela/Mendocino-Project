#!/usr/bin/env python3
"""Re-check of the final Ferndale catalogues after the fixes (plans/ferndale_fault_mf_code_review.md, section 'Final
catalogues re-check', 2026-12-05). Read-only on data; test reruns only in the session scratchpad.
  files     dt.cc accident: per chunk, the data counts read by hypoDD (log) in run 3 and run 4 vs the current input files;
            inode / checksum identity of run-3 and run-4 inputs; hypoDD.inp differences; family runs (sample)
  fam       family runs: absolute cutoff vs WRCC 6/4: per-pair error ratio, separation change, class change; trimming and
            convergence; dependence on the cutoff value
  famtest   rerun a sample of family runs in the scratchpad with cutoff = max(family cutoff, chunk cutoff) and with a 15 ms
            floor; errors / separations / stability vs the production abs-cutoff runs
  final     README / counts.json / CSVs consistency and the quasi-periodic definition
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_finalcats2.py <what>
"""
import glob
import hashlib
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
B = C.BASE
SCR = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/finalcats2'
BIN = f'{C.ROOT}/tools/HypoDD_big5/src/hypoDD/hypoDD'


def md5(f):
    h = hashlib.md5()
    with open(f, 'rb') as fi:
        for b in iter(lambda: fi.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def log_counts(f):
    """first data-read block of a hypoDD log: cc P, cc S, ct P, ct S, events."""
    txt = open(f, errors='replace').read()
    g = lambda p: int(re.search(p, txt).group(1)) if re.search(p, txt) else -1   # noqa: E731
    return dict(ccP=g(r'# cross corr P dtimes =\s*(\d+)'), ccS=g(r'# cross corr S dtimes =\s*(\d+)'),
                ctP=g(r'# catalog P dtimes =\s*(\d+)'), ctS=g(r'# catalog S dtimes =\s*(\d+)'),
                ev=g(r'# events =\s*(\d+)'))


def file_counts(d):
    out = dict(ccP=0, ccS=0, ctP=0, ctS=0)
    for fn, pre in (('dt.cc', 'cc'), ('dt.ct', 'ct')):
        with open(f'{d}/{fn}') as fi:
            for ln in fi:
                if ln.startswith('#'):
                    continue
                ph = ln.split()[-1]
                out[pre + ph] += 1
    out['ev'] = sum(1 for _ in open(f'{d}/event.sel'))
    return out


def files():
    rows = []
    for d4 in sorted(glob.glob(f'{B}/hypodd/chunk_*')):
        name = os.path.basename(d4)
        d3 = f'{B}/hypodd_run3/{name}'
        L3, L4, F = log_counts(f'{d3}/hypoDD.log'), log_counts(f'{d4}/hypoDD.log'), file_counts(d4)
        same_inode = {fn: os.stat(f'{d3}/{fn}').st_ino == os.stat(f'{d4}/{fn}').st_ino for fn in ('dt.cc', 'dt.ct', 'event.sel', 'station.sel')}
        same_md5 = {fn: md5(f'{d3}/{fn}') == md5(f'{d4}/{fn}') for fn in ('dt.ct', 'event.sel', 'station.sel', 'core_hid.npy')}
        i3, i4 = open(f'{d3}/hypoDD.inp').read().split('\n'), open(f'{d4}/hypoDD.inp').read().split('\n')
        diff = [(a, b) for a, b in zip(i3, i4) if a != b]
        t_out = os.path.getmtime(f'{d4}/hypoDD.reloc')
        t_in = max(os.path.getmtime(f'{d4}/{fn}') for fn in ('dt.cc', 'dt.ct', 'event.sel', 'hypoDD.inp'))
        rows.append(dict(chunk=name, log3_eq_log4=all(L3[k] == L4[k] for k in ('ccP', 'ccS', 'ctP', 'ctS')),
                         files_eq_log4=all(F[k] == L4[k] for k in ('ccP', 'ccS', 'ctP', 'ctS')),
                         ccP=F['ccP'], ccS=F['ccS'], ctP=F['ctP'], ctS=F['ctS'], log_ccP=L4['ccP'], log_ctS=L4['ctS'],
                         ev_file=F['ev'], ev_log=L4['ev'], inodes_shared=','.join(k for k, v in same_inode.items() if v),
                         md5_equal=all(same_md5.values()), inp_diff_lines=len(diff),
                         inputs_newer_than_outputs_min=round((t_in - t_out) / 60, 1)))
        if diff and name == 'chunk_00':
            print('hypoDD.inp differences run 3 -> run 4:', diff)
    R = pd.DataFrame(rows)
    print(R.to_string())
    # family runs: inputs vs logs (all runs)
    bad, n = [], 0
    for d in sorted(glob.glob(f'{B}/hypodd_fam/fam_*')):
        if not os.path.exists(f'{d}/hypoDD.log') or not os.path.exists(f'{d}/dt.cc'):
            continue
        n += 1
        L, F = log_counts(f'{d}/hypoDD.log'), file_counts(d)
        if any(F[k] != L[k] for k in ('ccP', 'ccS', 'ctP', 'ctS')):
            bad.append(os.path.basename(d))
    print(f'family runs checked {n}; input files vs log counts mismatching: {len(bad)} {bad[:10]}')
    # family inputs shared with the WRCC runs
    sh = 0
    for d in sorted(glob.glob(f'{B}/hypodd_fam/fam_*'))[:200]:
        o = d.replace('/hypodd_fam/', '/hypodd_fam_wrcc/')
        if os.path.exists(f'{d}/dt.cc') and os.path.exists(f'{o}/dt.cc'):
            sh += os.stat(f'{d}/dt.cc').st_ino == os.stat(f'{o}/dt.cc').st_ino
    print('first 200 family runs: dt.cc hard-linked to the WRCC run:', sh)


def fam():
    N = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100.csv')
    O = pd.read_csv(f'{REL}/family_pair_overlap_svd_f100_wrcc.csv')
    m = N.merge(O, on=['fam', 'i', 'j'], suffixes=('_n', '_o'))
    r = m.sig1_m_n / m.sig1_m_o
    ds = (m.sep_m_n - m.sep_m_o).abs()
    print(f'pairs in both: {len(m)}; error ratio new/old median {r.median():.2f} (IQR {r.quantile(.25):.2f}..{r.quantile(.75):.2f}); '
          f'median 2-sigma old {2 * m.sig1_m_o.median():.0f} m new {2 * m.sig1_m_n.median():.0f} m; |d sep| > 100 m {np.mean(ds > 100):.2f}; '
          f'|d sep| / (2-sigma new) > 1: {np.mean(ds > 2 * m.sig1_m_n):.2f}')
    for cn in ('M', 'R2016', 'MM2018'):
        a, b = m[f'class_{cn}_3MPa_2x_o'], m[f'class_{cn}_3MPa_2x_n']
        print(f'  {cn} 3 MPa 2x: class changed {np.mean(a != b):.2f}; old {a.value_counts().to_dict()} new {b.value_counts().to_dict()}')
    T = pd.read_csv(f'{REL}/family_runs_trimming.csv')
    print('family runs: kept now median', T.kept_now.median(), 'p10', T.kept_now.quantile(.1), '| before', T.kept_before.median(),
          '; converged now', round(T.conv_now.mean(), 2), 'before', round(T.conv_before.mean(), 2), '; rmscc now', T.rmscc_now.median())
    Cf = pd.read_csv(f'{REL}/abs_cutoff_families.csv')
    ch = pd.read_csv(f'{REL}/abs_cutoff_chunks.csv')
    print('family cutoff ms: median', round(1000 * Cf.abs_cutoff_s.median(), 1), 'p10', round(1000 * Cf.abs_cutoff_s.quantile(.1), 1),
          'p90', round(1000 * Cf.abs_cutoff_s.quantile(.9), 1), '; chunk cutoffs', (1000 * ch.abs_cutoff_s).round(0).tolist())
    # does the error ratio / instability depend on the cutoff?
    Rf = pd.read_csv(f'{REL}/family_reloc_svd_f100.csv', usecols=['fam', 'run']).drop_duplicates()
    cut = Cf.set_index('run').abs_cutoff_s
    fc = Rf.assign(cut=Rf.run.map(cut)).groupby('fam').cut.median()
    m['cut'] = m.fam.map(fc)
    m['ds'] = ds
    m['r'] = r
    print('by family cutoff (ms): ', m.groupby(pd.cut(1000 * m.cut, [0, 8, 10, 12, 15, 30])).agg(
        n=('r', 'size'), err_ratio=('r', 'median'), frac_ds_gt100=('ds', lambda x: np.mean(x > 100))).round(2).to_dict('index'))
    # the cutoff vs the robust spread of all cc data in the chunk runs
    S = pd.read_csv(f'{REL}/rms_allcc.csv')
    print('chunk runs, all cc data at the final model: median |res|', S.res_median_abs_ms.round(1).tolist(), 'ms; robust spread',
          S.res_mad_spread_ms.round(1).tolist(), 'ms; within cutoff', (100 * S.frac_within_cutoff).round(0).tolist(), '%')


def _run1(o):
    with open(f'{o}/hypoDD.stdout', 'w') as fo:
        subprocess.run([BIN, 'hypoDD.inp'], cwd=o, stdout=fo, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1'))


def read_reloc(f):
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        return pd.DataFrame()
    R = pd.read_csv(f, sep=r'\s+', header=None, usecols=range(10))
    R.columns = ['hid', 'lat', 'lon', 'depth', 'xm', 'ym', 'zm', 'ex', 'ey', 'ez']
    return R.apply(pd.to_numeric, errors='coerce').dropna(subset=['hid'])


def famtest():
    """sample of single family runs: production (abs cutoff = 3 x spread) vs floor 15 ms; members' pair errors and
    separations; run-to-run stability measured by repeating the production setting with a 10 % perturbed cutoff."""
    import random
    from multiprocessing import Pool
    os.makedirs(SCR, exist_ok=True)
    Cf = pd.read_csv(f'{REL}/abs_cutoff_families.csv').set_index('run')
    dirs = [d for d in sorted(glob.glob(f'{B}/hypodd_fam/fam_?????')) if os.path.exists(f'{d}/hypoDD.reloc') and os.path.getsize(f'{d}/hypoDD.reloc') > 0]
    random.seed(7)
    dirs = random.sample(dirs, min(int(os.environ.get('NFAM', 40)), len(dirs)))
    jobs = []
    for d in dirs:
        name = os.path.basename(d)
        cut = float(Cf.abs_cutoff_s[name])
        for lab, c in (('floor15', max(cut, 0.015)), ('pert', cut * 1.1)):
            o = f'{SCR}/{name}_{lab}'
            shutil.rmtree(o, ignore_errors=True)
            os.makedirs(o)
            for fn in ('dt.cc', 'dt.ct', 'event.sel', 'station.sel'):
                shutil.copy(f'{d}/{fn}', o)
            inp = open(f'{d}/hypoDD.inp').read()
            inp = re.sub(r'(   4  1  0\.5  )([\d.]+)(  (?:2|1\.5)  )', lambda mm: f'{mm.group(1)}{c:.4f}{mm.group(3)}', inp)
            open(f'{o}/hypoDD.inp', 'w').write(inp)
            jobs.append(o)
    with Pool(max(1, min(4, C.free_procs(4)))) as p:
        p.map(_run1, jobs)
    E = pd.read_csv(f'{C.OUT}/repeaters/events_families.csv', usecols=['k', 'f100_90_primary'])
    U = pd.read_csv(f'{REL}/events.csv', usecols=['k', 'rep_k'])
    fam_of = dict(zip(U.k + 1, U.rep_k.map(dict(zip(E.k, E.f100_90_primary)))))
    rows = []
    for d in dirs:
        name = os.path.basename(d)
        f = int(name.split('_')[1])
        P = read_reloc(f'{d}/hypoDD.reloc')
        for lab in ('floor15', 'pert'):
            Q = read_reloc(f'{SCR}/{name}_{lab}/hypoDD.reloc')
            if not len(P) or not len(Q):
                continue
            m = P.merge(Q, on='hid', suffixes=('_p', '_q'))
            m = m[m.hid.map(fam_of) == f]                             # family members only
            if len(m) < 2:
                continue
            ii, jj = np.triu_indices(len(m), 1)
            pp, qq = m[['xm_p', 'ym_p', 'zm_p']].values, m[['xm_q', 'ym_q', 'zm_q']].values
            ep = np.sqrt(m.ex_p ** 2 + m.ey_p ** 2 + m.ez_p ** 2).values
            eq = np.sqrt(m.ex_q ** 2 + m.ey_q ** 2 + m.ez_q ** 2).values
            sp = np.linalg.norm(pp[ii] - pp[jj], axis=1)
            sq = np.linalg.norm(qq[ii] - qq[jj], axis=1)
            sgp = np.sqrt(ep[ii] ** 2 + ep[jj] ** 2)
            sgq = np.sqrt(eq[ii] ** 2 + eq[jj] ** 2)
            rows.append(dict(fam=name, setting=lab, cut_prod_ms=1000 * float(Cf.abs_cutoff_s[name]), n=len(m),
                             err_ratio=float(np.median(sgq / sgp)), dsep_med=float(np.median(np.abs(sq - sp))),
                             dsep_gt_2sig=float(np.mean(np.abs(sq - sp) > 2 * sgp))))
    R = pd.DataFrame(rows)
    print(R.round(2).to_string())
    for lab, g in R.groupby('setting'):
        print(f'{lab}: families {len(g)}; member-pair error ratio vs production median {g.err_ratio.median():.2f}; '
              f'median |d sep| {g.dsep_med.median():.0f} m; share of pairs moving > 2 sigma(prod) median {g.dsep_gt_2sig.median():.2f}')


def final():
    c = json.load(open(f'{FIN}/counts.json'))
    print(json.dumps(c, indent=0)[:3000])
    F = pd.read_csv(f'{FIN}/ferndale_repeater_families.csv')
    R = pd.read_csv(f'{FIN}/ferndale_repeaters.csv')
    A = pd.read_csv(f'{FIN}/ferndale_mf_catalog.csv', nrows=5)
    Bc = pd.read_csv(f'{FIN}/ferndale_hypodd_reloc.csv')
    print('A columns', list(A.columns))
    print('B rows', len(Bc), 'unique', Bc.hid.nunique())
    print('families', len(F), 'events', len(R), 'columns F', list(F.columns))
    print('R columns', list(R.columns))
    print('rep_type', F.rep_type.value_counts().to_dict(), '| subtype', F.rep_subtype.value_counts().to_dict())
    q = F[F.rep_subtype.astype(str).str.contains('quasi')]
    print('quasi-periodic rows:', len(q), 'n min', q.n.min() if len(q) else None)
    for col in [c_ for c_ in F.columns if 'quasi' in c_ or 'poisson' in c_ or c_.startswith('episode_')]:
        print(col, F[col].describe().round(3).to_dict() if pd.api.types.is_numeric_dtype(F[col]) else F[col].value_counts().head(6).to_dict())
    for cn in ('M', 'MM2018', 'R2016'):
        print(cn, '1x', F[f'overlap_{cn}_3MPa_1x'].value_counts().to_dict(), '2x', F[f'overlap_{cn}_3MPa_2x'].value_counts().to_dict())
    if 'window_contaminated' in R:
        print('window_contaminated', int(R.window_contaminated.sum()), 'window_overlap', int(R.window_overlap.sum()))
    txt = open(f'{FIN}/README.md').read()
    for s in ('4,717', '312', '0.07', 'quasi', 'Poisson', 'frac_all_f90_pairs_2of2', 'window_contaminated', 'post_mainshock_24h',
              'iteration 13', 'all cc data', '17', '29', '3 / 13 / 15', 'run 4'):
        print(f'README contains {s!r}:', s in txt)




def regen():
    """byte check: dt.cc of chunks 00, 05, 10 regenerated in memory from hypodd/dtcc.parquet with stage_inputs' writer
    and compared with the files on disk (md5)."""
    import io
    import sci_fd_mf_hypodd as H
    U = pd.read_csv(f'{REL}/events.csv', parse_dates=['time'])
    D = pd.read_parquet(f'{REL}/dtcc.parquet')
    ch = H.chunks_of(U)
    for ci in (0, 5, 10):
        core, allk = ch[ci]
        Dc = D[np.isin(D.i, allk) & np.isin(D.j, allk)]
        f = io.StringIO()
        for (i, j), g in Dc.groupby(['i', 'j'], sort=False):
            f.write(f'# {U.hid.values[i]:9d} {U.hid.values[j]:9d} 0.0\n')
            f.write(''.join(f'{s_:<6s} {d_:9.5f} {c_:6.4f} {p_}\n' for s_, d_, c_, p_ in zip(g.sta, g.dt, g.w, g.phase)))
        h = hashlib.md5(f.getvalue().encode()).hexdigest()
        print(f'chunk_{ci:02d}: regenerated dt.cc md5 == file: {h == md5(f"{B}/hypodd/chunk_{ci:02d}/dt.cc")}; core hid equal: '
              f'{np.array_equal(np.load(f"{B}/hypodd/chunk_{ci:02d}/core_hid.npy"), U.hid.values[core])}')
    # run-4 relocated ids are a subset of event.sel ids, per chunk
    for d in sorted(glob.glob(f'{B}/hypodd/chunk_*')):
        ev = set(pd.read_csv(f'{d}/event.sel', sep=r'\s+', header=None)[9])
        rl = set(read_reloc(f'{d}/hypoDD.reloc').hid.astype(int))
        print(os.path.basename(d), 'reloc ids subset of event.sel:', rl <= ev, len(rl), len(ev))


if __name__ == '__main__':
    globals()[sys.argv[1]]()

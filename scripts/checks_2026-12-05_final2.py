"""checks for the final catalogues revision (2026-12-05, after the final catalogues review):
  nulltiers  production shifted-CC null (every scanned day): box-won detections at the final K, split by the tier rules
             without the relative-location criterion (HIGH = upper bound) and by low-station days
  famconv    family SVD runs, absolute cutoff (BASE/hypodd_fam) vs the earlier WRCC 6 / 4 runs (BASE/hypodd_fam_wrcc):
             cc share kept at the end of cluster 1, converged (share unchanged in the last iteration), median 2-sigma error
  famcost    CPU time of the family runs
Usage: OMP_NUM_THREADS=1 python -I scripts/checks_2026-12-05_final2.py {nulltiers,famconv,famcost}"""
import glob
import os
import json
import pickle      # our own template cache
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402


def nulltiers():
    SD = f'{C.BASE}/scan/prod'
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    grp = {T['tid']: T['group'] for T in tp}
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    Q = pd.read_csv(f'{C.OUT}/prod_daily_qc.csv').set_index('day').n_sta
    nn = []
    for f in sorted(glob.glob(f'{SD}/*_nullcand.parquet')):
        x = pd.read_parquet(f)
        if len(x) and 'is_det' in x:
            x = x[x.is_det & (x.ratio * S.K >= kf - 1e-9)]
            if len(x):
                x = S.dedupe_fast(x, S.DEDUP)
                x = x[x.tid.map(grp) == 'box'].copy()
                x['day'] = f.split('/')[-1][:10]
                nn.append(x)
    N = pd.concat(nn, ignore_index=True)
    N['low_station_day'] = N.day.map(Q).fillna(0) < 10
    hi = (N.ratio * S.K >= 12) & (N.nsta >= 6) & (N.nnonpb >= 3) & ~N.low_station_day
    N['tier'] = np.where(hi, 'HIGH(no loc)', np.where(N.nsta >= 5, 'MEDIUM', 'LOW'))
    ndays = sum(1 for f in glob.glob(f'{SD}/*_nullmad.npy') if np.isfinite(np.load(f)[:, 0]).any())
    print('null days', ndays, 'box-won null detections', len(N), 'per day', round(len(N) / ndays, 3))
    print(pd.crosstab(N.tier, N.low_station_day))


def _table(f):
    import re
    if not os.path.exists(f):
        return None
    txt = open(f, errors='replace').read()
    bl = re.split(r'RELOCATION OF CLUSTER:\s*\d+', txt)
    if len(bl) < 2:
        return None
    its = re.findall(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)\s+(-?[\d.]+)\s+(\d+)', bl[1], re.M)
    return np.array([[float(v) for v in r] for r in its]) if its else None


def famconv():
    rows = []
    for d in sorted(glob.glob(f'{C.BASE}/hypodd_fam/fam_*')):
        n = os.path.basename(d)
        a, b = _table(f'{d}/hypoDD.log'), _table(f'{C.BASE}/hypodd_fam_wrcc/{n}/hypoDD.log')
        if a is None or b is None or len(a) < 14 or len(b) < 14:
            continue
        rows.append(dict(run=n, kept_now=a[-1, 4], kept_before=b[-1, 4], conv_now=a[-1, 4] == a[-2, 4],
                         conv_before=b[-1, 4] == b[-2, 4], rmscc_now=a[-1, 7], rmscc_before=b[-1, 7]))
    T = pd.DataFrame(rows)
    T.to_csv(f'{C.OUT}/hypodd/family_runs_trimming.csv', index=False)
    print(len(T), 'runs; cc kept at the end, median (p10): now', T.kept_now.median(), f'({T.kept_now.quantile(.1):.0f})',
          'before', T.kept_before.median(), f'({T.kept_before.quantile(.1):.0f})')
    print('converged: now', round(T.conv_now.mean(), 3), 'before', round(T.conv_before.mean(), 3))
    print('final RMSCC (kept data) median ms: now', T.rmscc_now.median(), 'before', T.rmscc_before.median())



def famcost():
    """CPU time of the family SVD runs (hypoDD.stdout start / finish stamps) in BASE/hypodd_fam and hypodd_famemp."""
    import re
    for root in (f'{C.BASE}/hypodd_fam', f'{C.BASE}/hypodd_famemp/s100', f'{C.BASE}/hypodd_famemp/s080', f'{C.BASE}/hypodd_famemp/s125'):
        dur, nd = [], 0
        for d in glob.glob(f'{root}/fam_*'):
            f = f'{d}/hypoDD.stdout'
            if not os.path.exists(f):
                continue
            t = open(f, errors='replace').read()
            a = re.search(r'starting hypoDD.*?\.\.\.\s+(\w{3} \w{3}\s+\d+ [\d:]+ \d{4})', t)
            b = re.search(r'Program hypoDD finished\. (\w{3} \w{3}\s+\d+ [\d:]+ \d{4})', t)
            if a and b:
                dur.append((pd.to_datetime(b.group(1)) - pd.to_datetime(a.group(1))).total_seconds())
            else:
                nd += 1
        dur = np.array(dur)
        if len(dur):
            print(root, 'finished', len(dur), 'not finished', nd, 'CPU-h', round(dur.sum() / 3600, 1), 'median s', np.median(dur), 'max s', dur.max())


if __name__ == '__main__':
    globals()[sys.argv[1]]()

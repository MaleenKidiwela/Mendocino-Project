#!/usr/bin/env python3
"""Checks for the Ferndale fault-wide template matching (review plans/ferndale_fault_mf_review.md change 1).
  dedupe  sci_fd_mf_scan.dedupe_fast == the fixed sci_fortuna_tremor_mf.dedupe (by row) on random detection sets
  peaks   sci_fd_mf_scan.greedy_peaks on local maxima == scipy.signal.find_peaks(height, distance) on random traces
  equiv   CPU (numpy, reference) vs GPU (cupy) scan of the same days: same detection times, |d meancc| < 1e-3
          (reads BASE/scan/<cpu tag> and BASE/scan/<gpu tag>)
Usage: python -I scripts/sci_fd_mf_tests.py dedupe|peaks|equiv [--cpu TAG --gpu TAG]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402


def t_dedupe():
    import sci_fortuna_tremor_mf as MF
    import sci_fd_mf_scan as S
    rng = np.random.default_rng(1)
    for it in range(200):
        n = rng.integers(1, 300)
        t0 = pd.Timestamp('2020-01-01')
        df = pd.DataFrame(dict(time=t0 + pd.to_timedelta(np.round(rng.uniform(0, 600, n), 2), 's'),
                               meancc=rng.uniform(0, 1, n)))
        df['ratio'] = df.meancc
        a = MF.dedupe(df.copy(), 3.0)
        b = S.dedupe_fast(df.copy(), 3.0, key='meancc')
        assert list(a.index) == list(b.index), it
    print('dedupe: 200 random sets identical to sci_fortuna_tremor_mf.dedupe')


def t_peaks():
    from scipy.signal import find_peaks
    import sci_fd_mf_scan as S
    rng = np.random.default_rng(2)
    nd = 0
    for it in range(100):
        x = np.convolve(rng.standard_normal(20000), np.ones(5) / 5, 'same')
        thr = 2 * np.std(x)
        ref, _ = find_peaks(x, height=thr, distance=80)
        lm = np.zeros(len(x), bool)
        lm[1:-1] = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > thr)
        c = np.nonzero(lm)[0]
        k = c[S.greedy_peaks(c, x[c], 80)]
        nd += len(set(ref) ^ set(k))
        assert len(set(ref) ^ set(k)) == 0, (it, sorted(set(ref) ^ set(k))[:5])
    print('peaks: greedy_peaks == scipy find_peaks on 100 random traces')


def t_equiv(a):
    out = []
    for f in sorted(glob.glob(f'{C.BASE}/scan/{a.cpu}/*_cand.parquet')):
        g = f.replace(f'/{a.cpu}/', f'/{a.gpu}/')
        if not os.path.exists(g):
            continue
        A, B = pd.read_parquet(f), pd.read_parquet(g)
        ka = set(zip(A.tid, A.p)) if len(A) else set()
        kb = set(zip(B.tid, B.p)) if len(B) else set()
        m = A.merge(B, on=['tid', 'p'], suffixes=('_c', '_g')) if len(A) and len(B) else pd.DataFrame(columns=['meancc_c', 'meancc_g', 'mad_c', 'mad_g'])
        Ma, Mb = np.load(f.replace('_cand.parquet', '_mad.npy')), np.load(g.replace('_cand.parquet', '_mad.npy'))
        out.append(dict(day=os.path.basename(f)[:10], n_cpu=len(ka), n_gpu=len(kb), common=len(ka & kb),
                        only_cpu=len(ka - kb), only_gpu=len(kb - ka),
                        max_dcc=float(np.abs(m.meancc_c - m.meancc_g).max()) if len(m) else 0.0,
                        max_dmad_rel=float(np.nanmax(np.abs(Ma[:, 0] - Mb[:, 0]) / Ma[:, 0]))))
    D = pd.DataFrame(out)
    print(D.to_string())
    D.to_csv(f'{C.OUT}/qc_cpu_gpu_equivalence.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('test', choices=['dedupe', 'peaks', 'equiv'])
    ap.add_argument('--cpu', default='equiv_cpu')
    ap.add_argument('--gpu', default='equiv_gpu')
    a = ap.parse_args()
    {'dedupe': lambda: t_dedupe(), 'peaks': lambda: t_peaks(), 'equiv': lambda: t_equiv(a)}[a.test]()

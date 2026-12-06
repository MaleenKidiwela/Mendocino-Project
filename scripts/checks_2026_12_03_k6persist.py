"""Check (2026-12-03): S5-k6 slip-pattern persistence from the real T1 stage - inverse-variance means of the per-window k6-pattern
amplitude before the M6.8, in the S5 k6 span (2014-06..2015-06) and after 2015-06 (windows treated as independent: approximate)."""
import numpy as np
import pandas as pd

D = '/home/seismic/LFE/data/sci/ferndale_slip'
GROUPS_HALF = {'pre (2013-06..2014-03)': [10, 11], 'k6 span (2014-06..2015-06)': [13, 14], 'after (2015-06..2016-12)': [15, 16, 17]}
GROUPS_ANNUAL = {'pre (2013-03..2014-03)': [5], 'k6 span (2014-06..2015-06)': [7], 'after (2015-06..2016-12)': [8, 9]}
for tag in ('_annual', '_etsfree_annual', '_annual_viscoM17.5', 'superseded_noisemodel__'):
    GROUPS = GROUPS_HALF if tag.startswith('superseded') else GROUPS_ANNUAL
    for uf in (3, 1):
        fn = (f'{D}/superseded_noisemodel__s2014_k6pattern_persistence_u{uf}.csv' if tag.startswith('superseded')
              else f'{D}/s2014_k6pattern_persistence{tag}_u{uf}.csv')
        try:
            K = pd.read_csv(fn)
        except FileNotFoundError:
            continue
        out = []
        for g, ks in GROUPS.items():
            x = K[K.k.isin(ks)]; w = 1 / x.sig ** 2; m = (w * x.amp_k6pattern).sum() / w.sum(); out.append(f'{g}: {m:+.2f} +- {1 / np.sqrt(w.sum()):.2f}')
        print(f'{tag or "main"} U x{uf}: ' + '; '.join(out))

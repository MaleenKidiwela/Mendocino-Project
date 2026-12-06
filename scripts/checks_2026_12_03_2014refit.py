"""Check (2026-12-03): the 2014 custom-window refit (sci_ffslip_2014_refit.py, ETS off main and --ets free) against S1 in the
pre-2014 windows. The S1 yearly windows 2008-06..2013-06 are compared with the length-weighted mean of the two refit 6-month
windows they contain (no M6.8 postseismic before 2014-03-10, so the two should agree up to the window split)."""
import numpy as np
import pandas as pd

D = '/home/seismic/LFE/data/sci/ferndale_slip'
S1 = pd.read_csv(f'{D}/s1_window_velocities.csv'); S1 = S1[(S1.set == 'near') & (S1.coverage == 'ok')]
PAIRS = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}
for sfx in ('', '_etsfree'):
    R = pd.read_csv(f'{D}/s2014_window_velocities{sfx}.csv'); R = R[R.coverage == 'ok']
    rows = []
    for k1, (a, b) in PAIRS.items():
        r = R[R.k.isin([a, b])].copy(); r['w'] = r.L_yr
        g = r.groupby(['sta', 'comp']).filter(lambda x: len(x) == 2).groupby(['sta', 'comp'])
        m = g.apply(lambda x: pd.Series(dict(v_refit=np.average(x.v, weights=x.w), vraw_refit=np.average(x.v_raw, weights=x.w)))).reset_index()
        s = S1[S1.k == k1][['sta', 'comp', 'v', 'v_raw', 'sig_v']].rename(columns={'v': 'v_s1', 'v_raw': 'vraw_s1'})
        rows.append(m.merge(s, on=['sta', 'comp']).assign(k_s1=k1))
    C = pd.concat(rows, ignore_index=True); C['d'] = C.v_refit - C.v_s1; C['draw'] = C.vraw_refit - C.vraw_s1; C['z'] = C.d / C.sig_v
    print(f'refit{sfx or " (ETS off, main)"} vs S1, pre-2014 windows: {C.sta.nunique()} stations, {len(C)} station-window-components')
    print(C.groupby('comp').agg(n=('d', 'size'), median_d=('d', 'median'), mad_d=('d', lambda x: np.median(np.abs(x - np.median(x)))),
                                rms_d=('d', lambda x: np.sqrt(np.mean(x ** 2))), p95_abs=('d', lambda x: np.quantile(np.abs(x), 0.95)),
                                median_abs_z=('z', lambda x: np.median(np.abs(x))), rms_draw=('draw', lambda x: np.sqrt(np.mean(x ** 2))),
                                corr=('v_s1', lambda x: np.corrcoef(x, C.loc[x.index, 'v_refit'])[0, 1])).round(3).to_string())
    big = C[np.abs(C.d) > 2.0].sort_values('d', key=np.abs, ascending=False)
    print(f'|d| > 2 mm/yr: {len(big)}\n' + big.head(12)[['sta', 'comp', 'k_s1', 'v_s1', 'v_refit', 'd', 'sig_v']].round(2).to_string(index=False))

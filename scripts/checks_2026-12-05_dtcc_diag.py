"""Diagnose the high dt.cc RMS (~67 ms) of the HIGH-tier hypoDD run (coordinator 2026-12-05).
(a) dt.cc vs dt.ct at the same pair / station / phase: regression slope (~1 expected; ~-1 = sign problem)
(b) histogram of final dt.cc residuals (hypoDD.res, cc rows) - side lobes at +-1 period = cycle skips
(c) residuals by CC bin, phase, station
(d) event-order convention: dt.cc '# id_i id_j' rows vs dt.ct rows for the same pair (sign of the median difference)
(e) weights actually used: hypoDD.inp OBSCC / WTCCP / WTCCS and the cc weight written
Reads BASE/hypodd/chunk_*/ (dt.cc, dt.ct, hypoDD.res, hypoDD.inp)."""
import glob
import re
import numpy as np
import pandas as pd

HB = '/data/wsd03/maleen_data/ferndale_mf/hypodd'


def read_dt(fn, kind):
    rows = []
    i = j = None
    for ln in open(fn):
        if ln.startswith('#'):
            p = ln.split()
            i, j = int(p[1]), int(p[2])
            continue
        p = ln.split()
        if kind == 'cc':
            rows.append((i, j, p[0], p[3], float(p[1]), float(p[2])))
        else:
            rows.append((i, j, p[0], p[4], float(p[1]) - float(p[2]), float(p[3])))
    return pd.DataFrame(rows, columns=['i', 'j', 'sta', 'phase', 'dt', 'w'])


out = []
for d in sorted(glob.glob(f'{HB}/chunk_0[2-5]')):
    cc = read_dt(f'{d}/dt.cc', 'cc')
    ct = read_dt(f'{d}/dt.ct', 'ct')
    m = cc.merge(ct, on=['i', 'j', 'sta', 'phase'], suffixes=('_cc', '_ct'))
    a = np.polyfit(m.dt_ct, m.dt_cc, 1)
    print(f'{d[-8:]}: (a) {len(m):,} matched rows; dt_cc = {a[0]:.3f} dt_ct + {a[1] * 1000:.1f} ms; '
          f'median |dt_cc - dt_ct| {np.median(np.abs(m.dt_cc - m.dt_ct)) * 1000:.1f} ms; '
          f'corr {np.corrcoef(m.dt_cc, m.dt_ct)[0, 1]:.3f}')
    for ph, g in m.groupby('phase'):
        b = np.polyfit(g.dt_ct, g.dt_cc, 1)
        print(f'     phase {ph}: slope {b[0]:.3f}, n {len(g):,}, rms(dt_cc - dt_ct) {np.sqrt(np.mean((g.dt_cc - g.dt_ct) ** 2)) * 1000:.1f} ms')
    # (b)/(c) residuals: hypoDD.res columns STA DT C1 C2 IDX QUAL RES WT OFFS; IDX 1/2 = cc P/S, 3/4 = ct P/S
    R = pd.read_csv(f'{d}/hypoDD.res', sep=r'\s+', skiprows=1, header=None,
                    names=['sta', 'dt', 'c1', 'c2', 'idx', 'qual', 'res', 'wt', 'offs'])
    rc = R[R.idx.isin([1, 2])].copy()
    rc['ph'] = np.where(rc.idx == 1, 'P', 'S')
    h, e = np.histogram(rc.res, bins=np.arange(-500, 501, 25))
    print('     (b) cc residual histogram (ms, 25-ms bins, -500..500):', ' '.join(str(x) for x in h))
    print(f'     cc residual rms {np.sqrt(np.mean(rc.res ** 2)):.0f} ms; |res| > 100 ms: {(rc.res.abs() > 100).mean():.2f}; '
          f'> 200 ms: {(rc.res.abs() > 200).mean():.2f}')
    rc['qbin'] = pd.cut(rc.qual, [0, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01])
    print('     (c) rms by CC (qual) bin:', rc.groupby('qbin', observed=True).res.apply(lambda r: round(float(np.sqrt(np.mean(r ** 2))), 1)).to_dict())
    print('         rms by phase:', rc.groupby('ph').res.apply(lambda r: round(float(np.sqrt(np.mean(r ** 2))), 1)).to_dict())
    print('         rms by station:', rc.groupby('sta').res.apply(lambda r: round(float(np.sqrt(np.mean(r ** 2))), 1)).to_dict())
    rt = R[R.idx.isin([3, 4])]
    print(f'         ct residual rms {np.sqrt(np.mean(rt.res ** 2)):.0f} ms')
    # (e) weights
    txt = open(f'{d}/hypoDD.inp').read()
    print('     (e) cc weight written = CC (min/median of the file):', round(cc.w.min(), 3), round(cc.w.median(), 3))
    out.append(m)
print('(e) hypoDD.inp (chunk_02):')
print(''.join(l for l in open(f'{HB}/chunk_02/hypoDD.inp') if re.match(r'\s*[\d*-]', l))[:900])

# ---- (b') hypoDD.res holds only the last cluster's residuals -> use d = dt_cc - dt_ct instead, split by template
U = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_mf/hypodd/events.csv').set_index('hid')
M = pd.concat(out, ignore_index=True)
M['d_ms'] = (M.dt_cc - M.dt_ct) * 1000
M['same_tpl'] = U.tid.reindex(M.i).values == U.tid.reindex(M.j).values
M['ccbin'] = pd.cut(M.w_cc, [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
h, e = np.histogram(M.d_ms, bins=np.arange(-400, 401, 25))
print("(b') histogram of dt_cc - dt_ct (ms), 25-ms bins from -400:", ' '.join(str(x) for x in h))
for k, g in M.groupby('same_tpl'):
    print(f'   same template={k}: n {len(g):,}, median |d| {g.d_ms.abs().median():.1f} ms, rms {np.sqrt(np.mean(g.d_ms ** 2)):.0f} ms, '
          f'|d|>60 ms {(g.d_ms.abs() > 60).mean():.3f}, |d|>100 ms {(g.d_ms.abs() > 100).mean():.3f}')
print('   by CC bin (median |d|, frac |d| > 60 ms):',
      {str(k): (round(float(g.d_ms.abs().median()), 1), round(float((g.d_ms.abs() > 60).mean()), 3)) for k, g in M.groupby('ccbin', observed=True)})
print('   by phase:', {k: (round(float(g.d_ms.abs().median()), 1), round(float((g.d_ms.abs() > 60).mean()), 3)) for k, g in M.groupby('phase')})
print('   by station:', {k: (round(float(g.d_ms.abs().median()), 1), round(float((g.d_ms.abs() > 60).mean()), 3)) for k, g in M.groupby('sta')})
# side lobes: fraction of |d| within 100-160 ms vs 60-100 ms (1-8 Hz: period ~125-250 ms; S dominant ~4-5 Hz -> ~200-250 ms)
for lo, hi in ((20, 60), (60, 100), (100, 160), (160, 260), (260, 500)):
    print(f'   |d| in {lo}-{hi} ms: {((M.d_ms.abs() >= lo) & (M.d_ms.abs() < hi)).mean():.3f}')

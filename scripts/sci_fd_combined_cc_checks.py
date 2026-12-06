#!/usr/bin/env python3
"""Checks of the combined-catalogue hypoDD runs with cross-correlation data (plans/ferndale_combined_cc_plan.md, step 5;
updated for plans/ferndale_combined_cc_code_review.md fixes 3 and 4).

Reporting rule (code review fix 3), printed with the results:
  - our 1,154 events: run_cc_v2_main stays the reference. Combined positions of our events are a check, not a product.
  - the combined runs are used only for the ADDED (Mohanna et al.) events; an added event counts as cc-supported only if
    hypoDD used cc data for it (nccp + nccs > 0), otherwise its position is catalogue-located (ct picks only).

Per run pair CC:CT (cc run and its ct-only run on the same inputs):
  0 hypoDD fit: CND range of the catalogue-led sets and of the cc sets; RMS ct and share of ct data kept (CT %) at the last
    iteration BEFORE the cc-weighted sets (first iteration with wt_ccp >= 0.5 in hypoDD.log; log iterations and table rows
    correspond one to one) and at the end; final RMS cc,
    CC %; number relocated. For the ct run: final RMS ct, CND.
  1 our events vs run_cc_v2_main: bulk (median) shift, per-event shift after removing the median (all; and per run_main
    group), 90th percentile, events > 1 km; per-event median of the M6.4-aftershock group.
  2 aftershock plane (fault coordinates of scripts/poster_ferndale_fault_slip.py, x 0..30 km, |y| <= 4 km), robust width
    1.4826 MAD of y, on the SAME events in every run compared (inner join on id over all runs listed; an event enters a set
    only if it is in the box in every run): ours 'M6.4 + aftershocks' (run_main groups, all runs incl. main / cc_v2_main);
    all events and added events only between the M6.4 (2022-12-20 10:34) and the M7.0 (2024-12-05 18:44) (combined runs).
  3 cc links of the added events (nccp + nccs > 0)
  4 above the Bloch et al. (2023) interface (t_depth grid; region x -30..60, y -30..25 km): dz < -2 km and -2..0 km;
    added events split cc-supported / catalogue-only; our events reported from run_cc_v2_main (fix 3).
Usage: python -I scripts/sci_fd_combined_cc_checks.py CC_TAG:CT_TAG [CC_TAG:CT_TAG ...] [--out FILE.csv]
       (tags without run_, e.g. combined_cc_v4_w05_d400_600:combined_v4_w05_d400)"""
import argparse
import re
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

R0 = '/home/seismic/LFE'
B = f'{R0}/data/sci/ferndale_hypodd'
ap = argparse.ArgumentParser()
ap.add_argument('pairs', nargs='+')
ap.add_argument('--out', default=None, help='csv with one row per run pair')
A = ap.parse_args()
PAIRS = [p.split(':') for p in A.pairs]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
_argv = sys.argv
sys.argv = sys.argv[:1]
exec(src[:src.index('Ev = pd.read_csv')], globals())          # fitted trace, xy()
sys.argv = _argv
T64, T70 = pd.Timestamp('2022-12-20 10:34'), pd.Timestamp('2024-12-05 18:44')
sel = pd.read_csv(f'{B}/selected.csv', usecols=['eid', 'grp']).rename(columns={'eid': 'id', 'grp': 'grp0'})
sel['id'] = pd.to_numeric(sel.id, errors='coerce')
sel = sel.dropna(subset=['id']).astype({'id': 'int64'})
f = h5py.File(f'{R0}/data/slab/bloch2023/grids_unmasked/t_depth.nc', 'r')
lon_, lat_, z_ = f['lon'][:], f['lat'][:], f['z'][:]
BL = RegularGridInterpolator((lat_, np.where(lon_ > 180, lon_ - 360, lon_)), np.abs(z_), bounds_error=False, fill_value=np.nan)


def load(tag):
    d = pd.read_csv(f'{B}/run_{tag}/reloc.csv')
    d['t'] = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hr, minute=d.mi)) + pd.to_timedelta(d.sc, unit='s')
    d['fx'], d['fy'] = xy(d.lat.values, d.lon.values)
    d['dzb'] = d.depth - BL(np.c_[d.lat, d.lon])
    d = d.merge(sel, on='id', how='left')
    d['src'] = np.where(d.id < 900000000, 'ours', 'new')
    return d


def fit_stats(tag, cc):
    """iteration table of hypoDD.stdout (columns read from the end) and the cc-set start from hypoDD.log."""
    rows = []
    for ln in open(f'{B}/run_{tag}/hypoDD.stdout', errors='replace'):
        p = ln.split()
        if len(p) >= (14 if cc else 11) and re.fullmatch(r'\d+', p[0]) and all(re.fullmatch(r'-?[\d.]+', x) for x in p):
            if cc:
                rows.append(dict(it=int(p[0]), ct=float(p[-14]), ccp=float(p[-13]), rmsct=float(p[-12]), rmscc=float(p[-10]),
                                 cnd=float(p[-1])))
            else:
                rows.append(dict(it=int(p[0]), ct=float(p[-11]), rmsct=float(p[-10]), cnd=float(p[-1])))
    T = pd.DataFrame(rows)
    out = dict(cnd_final=T.cnd.iloc[-1], rmsct_final=T.rmsct.iloc[-1], ct_pct_final=T.ct.iloc[-1])
    if cc:
        log = open(f'{B}/run_{tag}/hypoDD.log', errors='replace').read()
        w = [float(m.group(1)) for m in re.finditer(r'===ITERATION.*?wt_ccp=\s*([\d.]+)', log, re.S)]
        assert len(w) == len(T), f'{tag}: {len(w)} iterations in hypoDD.log, {len(T)} table rows'   # one row per iteration
        first_cc = min(k for k, x in enumerate(w) if x >= 0.5)
        pre, post = T.iloc[:first_cc], T.iloc[first_cc:]
        out.update(cnd_ct_sets=f'{pre.cnd.min():.0f}-{pre.cnd.max():.0f}', cnd_cc_sets=f'{post.cnd.min():.0f}-{post.cnd.max():.0f}',
                   rmsct_before_cc=pre.rmsct.iloc[-1], ct_pct_before_cc=pre.ct.iloc[-1], rmscc_final=T.rmscc.iloc[-1],
                   cc_pct_final=T.ccp.iloc[-1])
    return out


def shifts(A_, Bd, by_grp):
    J = A_.merge(Bd[['id', 'lat', 'lon', 'depth']], on='id', suffixes=('', '_0'))
    dx = (J.lon - J.lon_0) * 111.195 * np.cos(np.radians(J.lat))
    dy = (J.lat - J.lat_0) * 111.195
    dz = J.depth - J.depth_0
    g = J.grp0.fillna('?') if by_grp else pd.Series('all', index=J.index)
    r3 = np.sqrt(sum((v - v.groupby(g).transform('median')) ** 2 for v in (dx, dy, dz)))
    return dict(dy_bulk=dy.median(), dz_bulk=dz.median(), rel_med=r3.median(), rel_p90=r3.quantile(.9), n_gt1=int((r3 > 1).sum()),
                rel_med_M64=r3[(J.grp0 == 'M6.4 + aftershocks').values].median()), J.assign(r=r3.values)


def width(d, ids):
    q = d[d.id.isin(ids)]
    return 1.4826 * np.median(np.abs(q.fy - q.fy.median())) if len(q) else np.nan


ref, main = load('cc_v2_main'), load('main')
R = {t: load(t) for p in PAIRS for t in p}
inbox = lambda d: set(d.id[d.fx.between(0, 30) & (d.fy.abs() <= 4)])
S_ours = set(sel.id[sel.grp0 == 'M6.4 + aftershocks']) & inbox(ref) & inbox(main)
S_all = None
for d in R.values():
    S_ours &= inbox(d)
    a = inbox(d) & set(d.id[(d.t >= T64) & (d.t < T70)])
    S_all = a if S_all is None else S_all & a
S_new = {i for i in S_all if i >= 900000000}

print('Reporting rule (code review fix 3): run_cc_v2_main stays the reference for our 1,154 events; the combined runs are '
      'used only for the added (Mohanna et al.) events; an added event is cc-supported only if hypoDD used cc data for it '
      '(nccp + nccs > 0), else it is catalogue-located.\n')
print(f'plane-width sets (same events in every run): ours M6.4 aftershocks {len(S_ours)}, all M6.4..M7.0 {len(S_all)}, '
      f'added only {len(S_new)}; reference widths: run_main {width(main, S_ours):.2f}, run_cc_v2_main {width(ref, S_ours):.2f} km')
nb = lambda d: d[d.fx.between(-30, 60) & d.fy.between(-30, 25)]
r_ = nb(ref)
print(f'our events above Bloch (reference run_cc_v2_main): > 2 km {int((r_.dzb < -2).sum())}, 0-2 km '
      f'{int(((r_.dzb >= -2) & (r_.dzb < 0)).sum())}\n')
rows, grp_rows = [], []
for cc, ct in PAIRS:
    C, T_ = R[cc], R[ct]
    fs, ft = fit_stats(cc, True), fit_stats(ct, False)
    s_all, J = shifts(C[C.src == 'ours'], ref, False)
    s_grp, _ = shifts(C[C.src == 'ours'], ref, True)
    s_ct, _ = shifts(T_[T_.src == 'ours'], main, False)
    for g, q in J.groupby(J.grp0.fillna('?')):
        grp_rows.append(dict(run=cc, group=g, n=len(q), rel_med=q.r.median(), n_gt1=int((q.r > 1).sum())))
    row = dict(cc_run=cc, ct_run=ct, n_reloc_cc=len(C), n_reloc_ct=len(T_), **fs, ct_cnd_final=ft['cnd_final'],
               ct_rmsct_final=ft['rmsct_final'],
               ours_dy_bulk=s_all['dy_bulk'], ours_dz_bulk=s_all['dz_bulk'], ours_rel_med=s_all['rel_med'],
               ours_rel_med_pergroup=s_grp['rel_med'], ours_rel_p90=s_all['rel_p90'], ours_n_gt1km=s_all['n_gt1'],
               ours_rel_med_M64=s_all['rel_med_M64'], ct_ours_rel_med_vs_main=s_ct['rel_med'],
               width_ours_cc=width(C, S_ours), width_ours_ct=width(T_, S_ours), width_all_cc=width(C, S_all),
               width_all_ct=width(T_, S_all), width_new_cc=width(C, S_new), width_new_ct=width(T_, S_new),
               ymed_new_minus_ours_cc=C[C.id.isin(S_new)].fy.median() - C[C.id.isin(S_ours)].fy.median())
    N = C[C.src == 'new']
    row.update(new_reloc=len(N), new_cc=int(((N.nccp + N.nccs) > 0).sum()))
    for k, d in (('cc', nb(C)), ('ct', nb(T_))):
        n_ = d[d.src == 'new']
        ab = n_.dzb < -2
        row[f'new_above2_{k}'] = int(ab.sum())
        row[f'new_above0_2_{k}'] = int(((n_.dzb >= -2) & (n_.dzb < 0)).sum())
        if k == 'cc':
            ccs = (n_.nccp + n_.nccs) > 0
            row['new_above2_cc_supported'] = int((ab & ccs).sum())
            row['new_above2_catalogue_only'] = int((ab & ~ccs).sum())
            row['new_above0_2_cc_supported'] = int((((n_.dzb >= -2) & (n_.dzb < 0)) & ccs).sum())
    rows.append(row)
    if cc.startswith('combined_cc'):                       # never overwrite other runs' files
        nb(C)[['id', 'grp', 'src', 'lat', 'lon', 'depth', 'fx', 'fy', 'dzb', 'nccp', 'nccs']].assign(
            cc_supported=lambda x: (x.nccp + x.nccs) > 0).to_csv(f'{B}/run_{cc}/reloc_with_interface.csv', index=False)
O = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(O.set_index('cc_run').T.to_string(float_format=lambda v: f'{v:.3f}'))
print('\nour events vs run_cc_v2_main per run_main group (median per-event shift km, events > 1 km):')
print(pd.DataFrame(grp_rows).pivot(index='group', columns='run', values='rel_med').round(2).to_string())
if A.out:
    O.to_csv(A.out, index=False)
    print('->', A.out)

#!/usr/bin/env python3
"""Ferndale fault-wide template matching: pilot report (review plans/ferndale_fault_mf_review.md change 10).
Per pilot day: detections (fault / guard-won / outside-event / far / flagged), catalogued in-box events and recall, false
triggers from the shifted-CC null run (--null shift, same days, same templates), median MAD and stations present.
Record sections (2-8 Hz, 20 sps, stations ordered by distance from the template; data black, the template windows red at
the matched position, scaled by the projection amplitude) for the strongest and one random fault detection per pilot day:
figures/ferndale_mf_pilot/*.png (local, not for the pages).
Usage: python -I scripts/sci_fd_mf_pilot.py --tag prod [--nsec 12]
"""
import argparse
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402

FIGD = f'{C.FIG}/ferndale_mf_pilot'


def section(r, tpls, fn, pre=5.0, post=30.0):
    T = tpls[int(r.tid)]
    t = pd.Timestamp(r.time)
    net = S.load_net_span(t - pd.Timedelta(seconds=pre), t + pd.Timedelta(seconds=post))
    t0 = (t - pd.Timedelta(seconds=pre)).floor('50ms')
    off = (t - t0).total_seconds()
    ws = {(w['cid']): w for w in T['windows']}
    order = sorted(net, key=lambda c: min([w['w0'] for w in T['windows'] if w['code'] == '.'.join(c.split('.')[:2])] or [99]))
    order = [c for c in order if c.endswith(('Z', 'E', '1'))]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(order) + 1.5))
    for k, c in enumerate(order):
        x, ok = net[c]
        tt = np.arange(len(x)) / S.SR - off
        sc = np.max(np.abs(x[ok])) if ok.any() and np.max(np.abs(x[ok])) > 0 else 1.0
        ax.plot(tt, k + 0.45 * x / sc, 'k', lw=0.5)
        for w in T['windows']:
            if w['cid'] == c:
                tw = w['w0'] + np.arange(w['n']) / S.SR
                i0 = int(round((off + w['w0']) * S.SR))
                seg = x[i0:i0 + w['n']]
                amp = (seg - seg.mean()) @ w['tpl'] if len(seg) == w['n'] else 0
                ax.plot(tw, k + 0.45 * amp * w['tpl'] / sc, 'r', lw=0.8)
        ax.text(-pre, k + 0.2, c, fontsize=6)
    ax.set_yticks([])
    ax.set_xlabel('s after detection origin time')
    ax.set_title(f'{t:%Y-%m-%d %H:%M:%S.%f}'[:-4] + f'  template {T["id"]} ({T["group"]}, {T["epoch"]}, M{T["mag"]:.1f})  '
                 f'meanCC {r.meancc:.2f}, ratio {r.ratio:.2f}, nsta {r.nsta}, M {r.mag_mf:.1f}', fontsize=7)
    ax.set_xlim(-pre, post)
    fig.tight_layout()
    fig.savefig(fn, dpi=110)
    plt.close(fig)


def null_count(fn, grp):
    """detections of a null run (9 x MAD + station rule, deduped) won by a box template."""
    if not os.path.exists(fn):
        return np.nan
    c = pd.read_parquet(fn)
    if not len(c):
        return 0
    d = S.dedupe_fast(c[c.is_det], S.DEDUP)
    return int((d.tid.map(grp) == 'box').sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='prod')
    ap.add_argument('--null', default='pilot_null')
    ap.add_argument('--nsec', type=int, default=12)
    a = ap.parse_args()
    tpls = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    D = pd.read_csv(f'{C.OUT}/{a.tag}_catalog.csv', parse_dates=['time'])
    Q = pd.read_csv(f'{C.OUT}/{a.tag}_daily_qc.csv')
    grp = {T['tid']: T['group'] for T in tpls}
    sd = f'{C.BASE}/scan/{a.tag}'
    rows = []
    for day, g in D.groupby('day'):
        q = Q[Q.day == day].iloc[0]
        f = g[g.fault]
        rows.append(dict(day=day, n_sta=q.n_sta, mad_med=round(q.mad_median, 4), det_all=len(g), fault=len(f),
                         fault_unflagged=int((f & ~g.flagged).sum()) if False else int((~f.flagged).sum()),
                         guard_won=int((g.tgroup == 'guard').sum()), outside_event=int(g.outside_event.sum()),
                         far=int(g.far.sum()), catalogued=int(f.cat_id.notna().sum()),
                         null_box=null_count(f'{sd}/{day}_nullcand.parquet', grp),
                         rev_box=null_count(f'{sd}/{day}_revcand.parquet', grp)))
    R = pd.DataFrame(rows)
    pil = set(open(f'{C.BASE}/pilot_days.txt').read().split())
    R = R[R.day.isin(pil)]
    R.to_csv(f'{C.OUT}/pilot_summary.csv', index=False)
    print(R.to_string())
    import glob
    I = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{sd}/*_inj.parquet'))], ignore_index=True)
    I['mbin'] = pd.cut(I.m_target, np.arange(-0.5, 2.51, 0.5))
    IR = I.groupby('mbin', observed=True).found.agg(['size', 'mean']).reset_index()
    IR.to_csv(f'{C.OUT}/pilot_injections.csv', index=False)
    print('injections (held-out donors, all pilot days):')
    print(IR.to_string())
    os.makedirs(FIGD, exist_ok=True)
    F = D[D.fault & D.day.isin(pil)].copy()
    top = F.sort_values('ratio', ascending=False).groupby('day').head(1)               # strongest per day
    rnd = F.drop(top.index).groupby('day', group_keys=False).apply(lambda g: g.sample(1, random_state=0))
    for f in os.listdir(FIGD):
        os.remove(f'{FIGD}/{f}')
    for kind, X in (('top', top), ('random', rnd)):
        for r in X.itertuples():
            section(r, tpls, f'{FIGD}/{kind}_{pd.Timestamp(r.time):%Y%m%dT%H%M%S}_t{r.tid}.png')
    C.log('sections in', FIGD)


if __name__ == '__main__':
    main()

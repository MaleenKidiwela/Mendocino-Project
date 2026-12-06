#!/usr/bin/env python3
"""Blind visual check of MEDIUM / LOW detections (review 9d; post-production review change 5).

Items (shuffled, anonymous file names vc_NNN.png, key kept in BASE/visual/visual_key.csv, not shown to the judge):
  ~100 unflagged MEDIUM / LOW fault detections, stratified by year (8 per year) and tier (70 % MEDIUM, 30 % LOW);
  ~15 injections of held-out catalogued events found by the scan (production injections on protected days, re-injected
      into the same continuous day exactly as sci_fd_mf_day.inject did);
  ~15 shifted-CC null detections (box-won, final K) on protected days (continuous data on disk).
Record section per item: 2-8 Hz 20-sps data, origin - 5 .. + 30 s, all channels of the fixed stations ordered by the
template's P time, each trace normalised to its own maximum, the template windows in red at the matched position (scaled
by the projection amplitude). Titles carry only the item number.
Data: detections from the saved processed windows (BASE/windows/YYYY/*_proc.npz); injections / nulls from the continuous
day files of protected days.
Output: figures/ferndale_mf_visual/vc_NNN.png (local), BASE/visual/visual_key.csv; after judging:
data/sci/ferndale_mf/visual_check.csv (judge labels joined with the key).
Usage: python -I scripts/sci_fd_mf_visual.py make | score --labels FILE
"""
import argparse
import glob
import json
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

FIGD = f'{C.FIG}/ferndale_mf_visual'
VD = f'{C.BASE}/visual'
SD = f'{C.BASE}/scan/prod'


def net_from_proc(t):
    day = pd.Timestamp(t).strftime('%Y-%m-%d')
    fn = f'{C.BASE}/windows/{day[:4]}/{day}_proc.npz'
    if not os.path.exists(fn):
        return None, None
    z = np.load(fn)
    tv = pd.Timestamp(t).value
    k = int(np.searchsorted(z['seg_t0'], tv, 'right') - 1)
    if k < 0:
        return None, None
    net = {}
    for key in z.files:
        p = key.split('|')
        if len(p) == 2 and p[0] == str(k):
            net[p[1]] = (z[key].astype(np.float64), z[key + '|ok'])
    return net, pd.Timestamp(int(z['seg_t0'][k]))


def section(T, t, net, t0, fn, title, pre=5.0, post=30.0):
    off = (pd.Timestamp(t) - t0).total_seconds()
    order = sorted(net, key=lambda c: min([w['w0'] for w in T['windows'] if w['code'] == '.'.join(c.split('.')[:2])] or [99]))
    order = [c for c in order if c.endswith(('Z', 'E', '1'))]
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(order) + 1.4))
    for k, c in enumerate(order):
        x, ok = net[c]
        i0, i1 = int(round((off - pre) * S.SR)), int(round((off + post) * S.SR))
        if i0 < 0 or i1 > len(x):
            continue
        seg = x[i0:i1]
        tt = np.arange(len(seg)) / S.SR - pre
        sc = np.max(np.abs(seg)) if np.max(np.abs(seg)) > 0 else 1.0
        ax.plot(tt, k + 0.45 * seg / sc, 'k', lw=0.5)
        for w in T['windows']:
            if w['cid'] == c:
                j0 = int(round((off + w['w0']) * S.SR))
                d = x[j0:j0 + w['n']]
                if len(d) == w['n']:
                    amp = (d - d.mean()) @ w['tpl']
                    ax.plot(w['w0'] + np.arange(w['n']) / S.SR, k + 0.45 * amp * w['tpl'] / sc, 'r', lw=0.8)
        ax.text(-pre, k + 0.2, c, fontsize=6)
    ax.set_yticks([])
    ax.set_xlim(-pre, post)
    ax.set_xlabel('s after the detection origin time')
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(fn, dpi=100)
    plt.close(fig)


def make(a):
    rng = np.random.default_rng(23)
    tpls = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    grp = {T['tid']: T['group'] for T in tpls}
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
    U = D[D.fault & ~D.flagged & D.tier.isin(['MEDIUM', 'LOW'])]
    items = []
    for y, g in U.groupby(U.time.dt.year):
        m = g[g.tier == 'MEDIUM'].sample(min(6, (g.tier == 'MEDIUM').sum()), random_state=int(y))
        l_ = g[g.tier == 'LOW'].sample(min(2, (g.tier == 'LOW').sum()), random_state=int(y))
        for r in pd.concat([m, l_]).itertuples():
            items.append(dict(kind=f'detection_{r.tier}', t=r.time, tid=int(r.tid), year=int(y), ratio=r.ratio, mag=r.mag_mf))
    prot = sorted(pd.to_datetime(open(f'{C.BASE}/protected_days.txt').read().split()))
    I = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{SD}/*_inj.parquet') if pd.Timestamp(os.path.basename(f)[:10]) in set(prot)])
    I = I[I.found & (I.tid >= 0) & (I.ratio * S.K >= kf - 1e-9)]
    I = I[I.tid.map(grp) == 'box'].sample(min(15, len(I)), random_state=1)
    for r in I.itertuples():
        items.append(dict(kind='injection', t=r.t, tid=int(r.tid), year=r.t.year, donor=r.donor, alpha=r.alpha, day=r.day))
    nl = []
    for d in prot:
        f = f'{SD}/{d:%Y-%m-%d}_nullcand.parquet'
        if os.path.exists(f):
            c = pd.read_parquet(f)
            if len(c) and 'is_det' in c:
                c = c[c.is_det & (c.ratio * S.K >= kf - 1e-9)]
                c = S.dedupe_fast(c, S.DEDUP) if len(c) else c
                nl.append(c[c.tid.map(grp) == 'box'])
    N = pd.concat(nl)
    N = N.sample(min(15, len(N)), random_state=2)
    for r in N.itertuples():
        items.append(dict(kind='shifted_cc_null', t=r.time, tid=int(r.tid), year=r.time.year))
    K = pd.DataFrame(items).sample(frac=1, random_state=5).reset_index(drop=True)
    K['item'] = [f'vc_{i + 1:03d}' for i in range(len(K))]
    os.makedirs(FIGD, exist_ok=True)
    os.makedirs(VD, exist_ok=True)
    for f in glob.glob(f'{FIGD}/*.png'):
        os.remove(f)
    donors = {d['id']: d for d in pickle.load(open(f'{C.BASE}/inject_donors.pkl', 'rb'))}
    ok = []
    for r in K.itertuples():
        T = tpls[r.tid]
        t = pd.Timestamp(r.t)
        if r.kind.startswith('detection'):
            net, t0 = net_from_proc(t)
        else:
            t0 = (t - pd.Timedelta(seconds=40)).floor('50ms')
            net = S.load_net_span(t0, t + pd.Timedelta(seconds=60))
            if r.kind == 'injection':
                dn = donors[str(r.donor)]
                for ch, w in dn['wf'].items():
                    if ch in net:
                        i0 = int(round(((t - t0).total_seconds() - dn['off']) * S.SR))
                        x, okm = net[ch]
                        x[i0:i0 + len(w)] += r.alpha * w
        if not net:
            ok.append(False)
            continue
        section(T, t, net, t0, f'{FIGD}/{r.item}.png', f'{r.item}')
        ok.append(True)
    K['plotted'] = ok
    K.to_csv(f'{VD}/visual_key.csv', index=False)
    C.log(f'{int(K.plotted.sum())} items plotted in {FIGD}; kinds {K.kind.value_counts().to_dict()}')


def score(a):
    K = pd.read_csv(f'{VD}/visual_key.csv')
    L = pd.read_csv(a.labels)
    M = K.merge(L, on='item')
    M.to_csv(f'{C.OUT}/visual_check.csv', index=False)
    T = M.groupby(['kind', 'label']).size().unstack(fill_value=0)
    print(T.to_string())
    T.to_csv(f'{C.OUT}/visual_check_summary.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['make', 'score'])
    ap.add_argument('--labels', default='')
    a = ap.parse_args()
    {'make': make, 'score': score}[a.what](a)

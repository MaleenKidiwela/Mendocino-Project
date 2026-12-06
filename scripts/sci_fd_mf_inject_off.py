#!/usr/bin/env python3
"""Ferndale fault-wide template matching: off-template injections (code review 2026-12-04 change 2; review A4).

The production injections sit inside the template footprint (61 of 64 donors within 0.5 km of a box template). Here the
distance to the nearest template is CONTROLLED: each injected held-out donor (BASE/inject_donors.pkl) is evaluated with
every box template within r km of the donor removed (r = 0, 0.5, 1, 2 km).  Template peaks are per template, so one scan
of the injected day with all templates gives every case: drop the excluded templates' candidates, apply the final K and
the station rule, dedupe the rest (box + guard), and call the injection found if a box template wins within +-2 s (and
no real detection of the production day lies within +-2 s).
Days: the protected production injection days (day-of-year % 36 == 7, and % 12 == 7 with < 11 stations) whose day files
are still on disk; 24 injections per day, M uniform -0.5 .. 2.5 (amplitude scaled with the production magnitude slope c).
Output: data/sci/ferndale_mf/inject_off.csv (one row per injection x r, with the actual nearest remaining template
distance), inject_off_summary.csv (recovery by actual distance bin 0-0.25 / 0.25-0.5 / 0.5-1 / 1-2 / > 2 km, M > 1 and
all M, by station count).
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfegpu/bin/python -I scripts/sci_fd_mf_inject_off.py [--max-days 200]
"""
import argparse
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402

RADII = (0.0, 0.5, 1.0, 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='prod')
    ap.add_argument('--max-days', type=int, default=200)
    a = ap.parse_args()
    tpls = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    donors = pickle.load(open(f'{C.BASE}/inject_donors.pkl', 'rb'))
    kf = json.load(open(f'{C.OUT}/dense_threshold_rule.json'))['K_final']
    mc = f'{C.OUT}/{a.tag}_magcal.json'
    c_mag = json.load(open(mc))['c'] if os.path.exists(mc) else 1.0
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tpls]).set_index('tid')
    box = TI[TI.group == 'box']
    bxyz = box[['x', 'y', 'z']].values
    A = pd.read_csv(f'{C.OUT}/availability_daily.csv', index_col=0, parse_dates=True)
    nsta = (A >= 0.5).sum(axis=1)
    days = [d for d in C.DAYS if (d.dayofyear % 36 == 7 or (nsta.get(d, 13) < 11 and d.dayofyear % 12 == 7))
            and all(C.day_status(c, x) in ('ok', 'empty') for c in C.DL_CODES
                    for x in (d - pd.Timedelta(days=1), d, d + pd.Timedelta(days=1)) if C.T0 <= x < C.T1)]
    days = days[:a.max_days]
    C.log(f'{len(days)} injection days on disk, {len(donors)} donors, K = {kf}, c = {c_mag:.2f}')
    E = S.Engine(tpls, 'gpu')
    rows = []
    for k, day in enumerate(days):
        rng = np.random.default_rng(int(day.strftime('%Y%m%d')) + 99)
        net = S.load_day_net(day)
        if len(net) < S.NWMIN:
            continue
        fdet = f'{C.BASE}/scan/{a.tag}/{day:%Y-%m-%d}_det.parquet'
        real = pd.read_parquet(fdet).time.values.astype('datetime64[ns]') if os.path.exists(fdet) else np.array([], 'datetime64[ns]')
        inj = []
        for h in range(24):
            ti = day + pd.Timedelta(hours=h, seconds=float(rng.uniform(120, 3480)))
            dn = donors[rng.integers(len(donors))]
            mt = float(rng.uniform(-0.5, 2.5))
            al = 10 ** ((mt - dn['mag']) / c_mag)
            i0 = int(round(((ti - day).total_seconds() + S.PAD - dn['off']) * S.SR))
            for ch, w in dn['wf'].items():
                if ch in net:
                    net[ch][0][i0:i0 + len(w)] += (al * w).astype(np.float32)
            inj.append((ti, dn, mt, al))
        cand, _ = E.scan(day, net, 0, null=None)
        cand = cand[cand.is_det & (cand.ratio * S.K >= kf - 1e-9)] if len(cand) else cand
        for ti, dn, mt, al in inj:
            dd = np.sqrt(((bxyz - np.array([dn['x'], dn['y'], dn['z']])) ** 2).sum(1))
            near_real = len(real) and np.min(np.abs(real - np.datetime64(ti))) <= np.timedelta64(2, 's')
            w = cand[(cand.time - ti).abs() <= pd.Timedelta(seconds=5)] if len(cand) else cand
            for r in RADII:
                excl = set(box.index[dd <= r]) if r > 0 else set()
                rem = dd[dd > r] if r > 0 else dd
                dmin = float(rem.min()) if len(rem) else np.nan
                ww = w[~w.tid.isin(excl)] if len(w) else w
                found = False
                if len(ww):
                    win = S.dedupe_fast(ww, S.DEDUP)
                    win = win[(win.time - ti).abs() <= pd.Timedelta(seconds=2)]
                    found = bool(len(win) and (TI.group.reindex(win.tid).values == 'box').any()) and not near_real
                rows.append(dict(day=day, t=ti, donor=dn['id'], donor_mag=dn['mag'], m_target=mt, alpha=al, r_excl=r,
                                 d_nearest=dmin, n_sta=len({'.'.join(c.split('.')[:2]) for c in net}), found=found))
        C.log(f'{day:%F} ({k + 1}/{len(days)})')
    R = pd.DataFrame(rows)
    R.to_csv(f'{C.OUT}/inject_off.csv', index=False)
    R['dbin'] = pd.cut(R.d_nearest, [0, 0.25, 0.5, 1, 2, 99])
    out = []
    for lab, g in (('M>1', R[R.m_target > 1]), ('all M', R)):
        out.append(g.groupby('dbin', observed=False).found.agg(['size', 'mean']).reset_index().assign(set=lab))
        x = g.groupby([pd.cut(g.n_sta, [0, 9, 11, 13]), 'dbin'], observed=False).found.agg(['size', 'mean']).reset_index()
        out.append(x.assign(set=lab + ' by n_sta'))
    O = pd.concat(out, ignore_index=True)
    O.to_csv(f'{C.OUT}/inject_off_summary.csv', index=False)
    print(O.to_string())


if __name__ == '__main__':
    main()

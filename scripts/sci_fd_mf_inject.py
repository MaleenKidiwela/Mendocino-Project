#!/usr/bin/env python3
"""Ferndale fault-wide template matching: completeness from injections of HELD-OUT events (review
plans/ferndale_fault_mf_review.md change 9b).

Donors: catalogued NCEDC/ComCat-scale events of the combined relocation set inside the box that are NOT templates (and not
merged-away template candidates), isolated (+-30 s), SNR >= 3 at >= 8 fixed stations, within 2.5 km of a box template
(so a template could find them); the donor record (origin - 20 .. + 45 s, 2-8 Hz 20 sps, all fixed channels, cosine
tapers of 2 s) is cut from its own continuous day.
Injection days: per year 10 days drawn from the scanned days, stratified by the day's median template MAD (3 low,
4 middle, 3 high terciles of that year); fixed seed.
Per day: 24 injections, one per hour at a random minute (>= 120 s from any catalogued event and from the day edges),
random donor, target magnitude uniform in [-0.5, 2.5]; scale alpha = 10^((M_target - M_donor) / c), c = magnitude slope
from <tag>_magcal.json (default 1).  The scaled donor is ADDED to the filtered day data of every channel the donor has.
The day is scanned with the production chain (sci_fd_mf_scan.Engine, all templates, same thresholds, dedupe).
Recovered = a detection within +-2 s of the injected origin that is not guard-won.  The real detections of the same
day (production run) within +-2 s of an injection are excluded from the recovery count by requiring the detection to
be absent from the production catalogue.
Output: data/sci/ferndale_mf/injections.csv; completeness per year (M50, M90 of a logistic fit) in
data/sci/ferndale_mf/completeness_injections.csv.
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_mf_inject.py --tag prod [--backend gpu] [--per-year 10]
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
import sci_fd_mf_templates as TP  # noqa: E402

PRE, POST = 20.0, 45.0


def donors(tpls):
    R = pd.read_csv(TP.RELOC)
    R = R[R.grp == 'ours'].copy()
    R['t'] = pd.to_datetime(dict(year=R.yr, month=R.mo, day=R.dy, hour=R.hr, minute=R.mi)) + pd.to_timedelta(R.sc, 's')
    xy, _ = C.fault_frame()
    R['x'], R['y'] = xy(R.lat.values, R.lon.values)
    R['z'] = R.depth
    R = R[TP.in_box(R.x, R.y, R.z) & (R.t >= C.T0) & (R.t < C.T1)]
    cand = pd.read_csv(f'{C.OUT}/template_candidates.csv', dtype={'id': str})
    R = R[~R.id.astype(str).isin(set(cand.id))]
    Sn = np.load(f'{C.ARRDIR}/snr.npz')
    E = pd.read_csv(f'{C.ARRDIR}/ncedc_events.txt', sep='|')
    k = pd.Series(np.arange(len(E)), index=E['#EventID'].values)
    js = [list(Sn['sta']).index(c) for c in C.CODES if c in list(Sn['sta'])]
    R = R[R.id.isin(k.index)].copy()
    R['n_snr3'] = (Sn['snr'][k[R.id].values][:, js] >= 3).sum(1)
    cat = TP.comcat()
    R0 = pd.read_csv(TP.RELOC)
    R0['t'] = pd.to_datetime(dict(year=R0.yr, month=R0.mo, day=R0.dy, hour=R0.hr, minute=R0.mi)) + pd.to_timedelta(R0.sc, 's')
    R['iso'] = TP.isolated(R.t, pd.concat([cat.t, R0.t]))
    bx = np.array([[T['x'], T['y'], T['z']] for T in tpls if T['group'] == 'box'])
    d = np.sqrt(((R[['x', 'y', 'z']].values[:, None, :] - bx[None]) ** 2).sum(2)).min(1)
    R = R[(R.n_snr3 >= 8) & R.iso & (d <= 2.5)]
    return R


def cut_donor(r):
    t = pd.Timestamp(r.t)
    t0 = (t - pd.Timedelta(seconds=PRE)).floor('50ms')
    net = S.load_net_span(t0, t + pd.Timedelta(seconds=POST))
    off = (t - t0).total_seconds()
    n = int(2 * S.SR)
    tap = np.ones(int((PRE + POST) * S.SR))
    tap[:n] = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    tap[-n:] = tap[:n][::-1]
    out = {}
    for c, (x, ok) in net.items():
        if len(x) >= len(tap) and ok[:len(tap)].all():
            out[c] = (x[:len(tap)] * tap).astype(np.float32)
    return dict(id=str(r.id), mag=float(r.mag), x=r.x, y=r.y, z=r.z, off=off, wf=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='prod')
    ap.add_argument('--backend', default='gpu')
    ap.add_argument('--per-year', type=int, default=10)
    ap.add_argument('--ndonor', type=int, default=60)
    ap.add_argument('--out', default='injections')
    a = ap.parse_args()
    tpls = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    mc = f'{C.OUT}/{a.tag}_magcal.json'
    c = json.load(open(mc))['c'] if os.path.exists(mc) else 1.0
    rng = np.random.default_rng(7)
    R = donors(tpls)
    R = R.sample(min(a.ndonor, len(R)), random_state=1)
    dpk = f'{C.BASE}/inject_donors.pkl'
    if os.path.exists(dpk):
        Dn = pickle.load(open(dpk, 'rb'))
    else:
        Dn = [cut_donor(r) for r in R.itertuples()]
        Dn = [d for d in Dn if len(d['wf']) >= 15]
        pickle.dump(Dn, open(dpk, 'wb'))
    C.log(f'{len(Dn)} donors (c = {c:.2f})')
    Q = pd.read_csv(f'{C.OUT}/{a.tag}_daily_qc.csv')
    Q['year'] = Q.day.str[:4].astype(int)
    days = []
    for y, g in Q[Q.n_sta >= 10].groupby('year'):
        g = g.sort_values('mad_median')
        terc = np.array_split(g.day.values, 3)
        for part, n in zip(terc, (3, 4, 3)):
            n = round(n * a.per_year / 10)
            if len(part):
                days += list(rng.choice(part, min(n, len(part)), replace=False))
    cat = TP.comcat()
    prod = pd.read_csv(f'{C.OUT}/{a.tag}_catalog.csv', parse_dates=['time'])
    E = S.Engine(tpls, a.backend)
    rows = []
    for k, day in enumerate(sorted(days)):
        day = pd.Timestamp(day)
        net = S.load_day_net(day)
        ct = cat.t[(cat.t >= day - pd.Timedelta(minutes=5)) & (cat.t < day + pd.Timedelta(days=1, minutes=5))]
        inj = []
        for h in range(24):
            for _ in range(20):
                ti = day + pd.Timedelta(hours=h, seconds=float(rng.uniform(120, 3480)))
                if not len(ct) or (ct - ti).abs().min() > pd.Timedelta(seconds=120):
                    break
            dn = Dn[rng.integers(len(Dn))]
            mt = float(rng.uniform(-0.5, 2.5))
            al = 10 ** ((mt - dn['mag']) / c)
            i0 = int(round(((ti - day).total_seconds() + S.PAD - dn['off']) * S.SR))
            for ch, w in dn['wf'].items():
                if ch in net:
                    x, ok = net[ch]
                    x[i0:i0 + len(w)] += al * w
            inj.append(dict(day=day, t=ti, donor=dn['id'], donor_mag=dn['mag'], dx=dn['x'], dz=dn['z'], m_target=mt, alpha=al))
        cand, _ = E.scan(day, net, 0)
        det = S.dedupe_fast(cand, S.DEDUP) if len(cand) else cand
        tid_group = {T['tid']: T['group'] for T in tpls}
        pt = prod.time[(prod.time >= day) & (prod.time < day + pd.Timedelta(days=1))].values.astype('datetime64[ns]')
        for r in inj:
            if len(det):
                m = det[(det.time - r['t']).abs() <= pd.Timedelta(seconds=2)]
                m = m[m.tid.map(tid_group) == 'box']
                if len(pt):
                    m = m[[np.min(np.abs(pt - np.datetime64(x))) > np.timedelta64(2, 's') for x in m.time]]
            else:
                m = det
            r.update(found=len(m) > 0, meancc=float(m.meancc.max()) if len(m) else np.nan,
                     ratio=float(m.ratio.max()) if len(m) else np.nan)
            rows.append(r)
        C.log(f'{day:%F} ({k + 1}/{len(days)}) recovered {sum(r["found"] for r in inj)}/{len(inj)}')
    I = pd.DataFrame(rows)
    I['year'] = I.day.dt.year
    I.to_csv(f'{C.OUT}/{a.out}.csv', index=False)
    from scipy.optimize import curve_fit
    out = []
    for y, g in list(I.groupby('year')) + [('all', I)]:
        f = lambda m, m50, w: 1 / (1 + np.exp(-(m - m50) / w))       # noqa: E731
        try:
            p, _ = curve_fit(f, g.m_target, g.found.astype(float), p0=[0.8, 0.2], bounds=([-2, 0.01], [4, 2]))
            out.append(dict(year=y, n=len(g), m50=p[0], m90=p[0] + p[1] * np.log(9), frac_found=g.found.mean()))
        except Exception:
            out.append(dict(year=y, n=len(g), m50=np.nan, m90=np.nan, frac_found=g.found.mean()))
    O = pd.DataFrame(out)
    O.to_csv(f'{C.OUT}/completeness_{a.out}.csv', index=False)
    print(O.to_string())


if __name__ == '__main__':
    main()

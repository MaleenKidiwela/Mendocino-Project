#!/usr/bin/env python3
"""Ferndale fault-wide template matching: ONE-DAY-AT-A-TIME production pipeline (user decision 2026-12-03; plan
plans/ferndale_fault_mf_plan.md, review plans/ferndale_fault_mf_review.md).

Per day d (scanned when d - 1, d, d + 1 are downloaded; chronological):
  1 load the fixed stations (sci_fd_mf_scan.load_day_net: span d - 60 s .. d + 1 d + 60 s, 20 sps, 2-8 Hz)
  2 scan with all templates (GPU engine, CPU-equivalent: data/sci/ferndale_mf/qc_cpu_gpu_equivalence.csv); every template
    peak above KPRE = 6 x MAD is saved with its station CC values (columns cc_NET.STA) so the threshold (9 x MAD) and the
    station rule (>= 4 stations with CC >= 0.3, >= 2 non-PB) can be changed later without re-scanning (EXACT only for K >= 9, via _detcand; below
    9 x MAD the top-3 store is approximate, code review 2026-12-04) -> _cand.parquet;
    daily MAD per template -> _mad.npy; detections (9 x MAD + station rule, deduped across templates) -> _det.parquet;
    their per-window CC / sub-sample lag / projection amplitude -> _win.parquet
  3 empirical false detections (review 6): the same scan with every window's CC trace circularly shifted by an independent
    random 30-300 s before stacking -> _nullcand.parquet, _nullmad.npy (every day; ~2 s GPU)
  4 time-reversed templates (secondary null) on every REV_EVERY-th day and on the pilot days -> _revcand.parquet
  5 injections of held-out events (review 9b) on days with day-of-year % 36 == 7 (~10 per year), the pilot days, and
    days with < 11 stations and day-of-year % 12 == 7 (station-count regimes, review A1):
    24 per day, target M uniform -0.5 .. 2.5 (sci_fd_mf_inject donors, BASE/inject_donors.pkl) -> _inj.parquet
  6 windows: union of [t - 30 s, t + 90 s] around every detection (incl. guard-won) and every ComCat event within 70 km of
    the box centre (box + guard areas), merged per day; processed data (the scan chain, float32, gap mask) ->
    BASE/windows/YYYY/YYYY-MM-DD_proc.npz; raw counts (native rate, +-20 s extra margin for re-filtering) ->
    BASE/windows/YYYY/YYYY-MM-DD_raw.mseed (STEIM2)
  7 verification: the per-window CC at the template lag of up to 10 detections is recomputed from the saved processed
    windows and must equal _win.cc0 (|d| < 1e-4) -> _qc.json windows_ok
  8 deletion: our NCEDC day file of day x (BASE/d40 only; never the Fortuna 2014 archive or the PB archive) is deleted when
    x - 1, x, x + 1 are all done and x is not in BASE/protected_days.txt (pilot days, CPU-GPU equivalence days, kept until
    the user has seen the pilot).
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfegpu/bin/python -I scripts/sci_fd_mf_day.py --tag prod [--days a,b | --daysfile F]
       [--loaders 3] [--no-delete]
"""
import argparse
import json
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_scan as S  # noqa: E402

KPRE = 6.0
MOH = (pd.Timestamp('2022-12-20'), pd.Timestamp('2023-01-20'))
REV_EVERY = 100
WPRE, WPOST, RAWPAD = 30.0, 90.0, 20.0
WIN_DIR = f'{C.BASE}/windows'


def protected():
    f = f'{C.BASE}/protected_days.txt'
    return set(pd.to_datetime(open(f).read().split())) if os.path.exists(f) else set()


def comcat_near():
    import sci_fd_mf_templates as TP
    c = TP.comcat()
    cx, cy = np.mean(C.BOX['x']), np.mean(C.BOX['y'])
    return c[np.hypot(c.x - cx, c.y - cy) <= 70].reset_index(drop=True)


def intervals(day, det, cat):
    t = list(det.time) if len(det) else []
    t += list(cat.t[(cat.t >= day - pd.Timedelta(seconds=WPOST)) & (cat.t < day + pd.Timedelta(days=1, seconds=WPRE))])
    lo, hi = day - pd.Timedelta(seconds=S.PAD), day + pd.Timedelta(days=1, seconds=S.PAD)
    iv = sorted((max(x - pd.Timedelta(seconds=WPRE), lo), min(x + pd.Timedelta(seconds=WPOST), hi)) for x in t)
    out = []
    for a, b in iv:
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def save_proc(day, net, iv):
    """processed windows -> npz (keys: seg_t0 (ns), seg_n, and per segment k / channel: 'k|cid' data, 'k|cid|ok' mask)."""
    t_span = day - pd.Timedelta(seconds=S.PAD)
    d = {}
    t0s, ns = [], []
    for k, (a, b) in enumerate(iv):
        i0 = int(round((a - t_span).total_seconds() * S.SR))
        i1 = int(round((b - t_span).total_seconds() * S.SR))
        t0s.append((t_span + pd.Timedelta(seconds=i0 / S.SR)).value)
        ns.append(i1 - i0)
        for c, (x, ok) in net.items():
            d[f'{k}|{c}'] = x[i0:i1].astype(np.float32)
            d[f'{k}|{c}|ok'] = ok[i0:i1]
    os.makedirs(f'{WIN_DIR}/{day:%Y}', exist_ok=True)
    fn = f'{WIN_DIR}/{day:%Y}/{day:%Y-%m-%d}_proc.npz'
    np.savez_compressed(fn, seg_t0=np.array(t0s, np.int64), seg_n=np.array(ns, np.int64), **d)
    return fn


def verify(fn, win, tpls, nmax=10):
    """recompute cc0 of up to nmax detections from the saved windows; -> max |d cc0| (nan if nothing to check)."""
    if not len(win):
        return np.nan, 0
    z = np.load(fn)
    t0 = z['seg_t0']
    n = z['seg_n']
    dmax, nchk = 0.0, 0
    for (t, tid), g in list(win.groupby(['time', 'tid']))[:nmax]:
        tv = pd.Timestamp(t).value
        k = int(np.searchsorted(t0, tv, 'right') - 1)
        if k < 0:
            continue
        T = tpls[tid]
        for r in g.itertuples():
            w = T['windows'][r.w]
            i0 = int(round((tv - t0[k]) / 1e9 * S.SR)) + int(round(w['w0'] * S.SR))
            key = f'{k}|{r.cid}'
            if key not in z.files or i0 < 0 or i0 + w['n'] > n[k]:
                continue
            d = z[key][i0:i0 + w['n']].astype(np.float64)
            d = d - d.mean()
            nd = np.linalg.norm(d)
            cc = d @ w['tpl'].astype(np.float64) / nd if nd > 0 else 0.0
            dmax = max(dmax, abs(cc - r.cc0))
            nchk += 1
    return dmax, nchk


def dedupe_top3(c):
    """review A3: >= 6 x MAD candidates deduped across templates (best mean CC per +-3 s, same rule as the detections)
    keeping the ids, mean CC, ratio and station counts of the 2nd and 3rd best other candidates assigned to each kept
    peak (assignment = nearest kept peak within +-3 s)."""
    if not len(c):
        return c
    k = S.dedupe_fast(c, S.DEDUP).sort_values('time').reset_index(drop=True)
    kt = k.time.values.astype('datetime64[ns]').astype(np.int64)
    c = c.reset_index(drop=True)
    ct = c.time.values.astype('datetime64[ns]').astype(np.int64)
    if len(kt) > 1:
        j = np.clip(np.searchsorted(kt, ct), 1, len(kt) - 1)
        j = np.where(np.abs(kt[j - 1] - ct) <= np.abs(kt[j] - ct), j - 1, j)
    else:
        j = np.zeros(len(ct), int)
    c = c.assign(_k=j)
    c = c[(np.abs(kt[j] - ct) <= S.DEDUP * 1e9)]
    kk = set(zip(k.tid, k.p))
    c = c[[(a, b) not in kk for a, b in zip(c.tid, c.p)]]
    c = c.sort_values(['_k', 'meancc'], ascending=[True, False])
    c['_r'] = c.groupby('_k').cumcount()
    for r in (2, 3):
        x = c[c._r == r - 2].set_index('_k')
        k[f'tid{r}'] = x.tid.reindex(k.index).fillna(-1).astype(int)
        for col in ('meancc', 'ratio', 'nsta', 'nnonpb'):
            k[f'{col}{r}'] = x[col].reindex(k.index)
    return k


def raw_cut(args):
    """raw counts of the intervals (+-RAWPAD) from the day files -> miniSEED (STEIM2)."""
    from obspy import read, Stream, UTCDateTime
    day, iv = args
    out = Stream()
    for code in C.CODES:
        for dd in (day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)):
            fn = C.day_file(code, dd)
            if fn is None:
                continue
            for a, b in iv:
                a2, b2 = a - pd.Timedelta(seconds=RAWPAD), b + pd.Timedelta(seconds=RAWPAD)
                if b2 < dd or a2 >= dd + pd.Timedelta(days=1):
                    continue
                try:
                    st = read(fn, starttime=UTCDateTime(a2.to_pydatetime()), endtime=UTCDateTime(b2.to_pydatetime()))
                except Exception:
                    continue
                st.trim(UTCDateTime(a2.to_pydatetime()), UTCDateTime(b2.to_pydatetime()))
                for tr in st:
                    if tr.stats.npts and not np.ma.isMaskedArray(tr.data):
                        tr.data = tr.data.astype(np.int32)
                        out += tr
    os.makedirs(f'{WIN_DIR}/{day:%Y}', exist_ok=True)
    fn = f'{WIN_DIR}/{day:%Y}/{day:%Y-%m-%d}_raw.mseed'
    if len(out):
        out.write(fn + '.tmp', format='MSEED', encoding='STEIM2')
        os.replace(fn + '.tmp', fn)
    return day, len(out)


def _load(day):
    t = time.time()
    return day, S.load_day_net(day), time.time() - t


def inject(E, day, net, det, donors, rng, c_mag=1.0):
    """24 held-out-event injections; -> DataFrame (one row per injection)."""
    net2 = {k: (v[0].copy(), v[1]) for k, v in net.items()}
    rows = []
    for h in range(24):
        ti = day + pd.Timedelta(hours=h, seconds=float(rng.uniform(120, 3480)))
        dn = donors[rng.integers(len(donors))]
        mt = float(rng.uniform(-0.5, 2.5))
        al = 10 ** ((mt - dn['mag']) / c_mag)
        i0 = int(round(((ti - day).total_seconds() + S.PAD - dn['off']) * S.SR))
        for ch, w in dn['wf'].items():
            if ch in net2:
                net2[ch][0][i0:i0 + len(w)] += (al * w).astype(np.float32)
        rows.append(dict(day=day, t=ti, donor=dn['id'], donor_mag=dn['mag'], donor_x=dn['x'], donor_z=dn['z'],
                         m_target=mt, alpha=al))
    cand, _ = E.scan(day, net2, 0, null=None)
    E.prep(net)                                            # restore the real day for anything after
    dd = S.dedupe_fast(cand[cand.is_det], S.DEDUP) if len(cand) else cand
    real = det.time.values.astype('datetime64[ns]') if len(det) else np.array([], 'datetime64[ns]')
    for r in rows:
        m = dd[(dd.time - r['t']).abs() <= pd.Timedelta(seconds=2)] if len(dd) else dd
        if len(m) and len(real):
            m = m[[np.min(np.abs(real - np.datetime64(x))) > np.timedelta64(2, 's') for x in m.time]]
        r.update(found=bool(len(m)), tid=int(m.sort_values('meancc').tid.iloc[-1]) if len(m) else -1,
                 meancc=float(m.meancc.max()) if len(m) else np.nan, ratio=float(m.ratio.max()) if len(m) else np.nan)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='prod')
    ap.add_argument('--days', default='')
    ap.add_argument('--daysfile', default='')
    ap.add_argument('--loaders', type=int, default=3)
    ap.add_argument('--no-delete', action='store_true')
    ap.add_argument('--null-every', type=int, default=1, help='shifted-CC null on every N-th day (and pilot/injection days)')
    ap.add_argument('--templates', default='templates_final.pkl')
    a = ap.parse_args()
    tpls = pickle.load(open(f'{C.BASE}/{a.templates}', 'rb'))
    assert all(T['tid'] == i for i, T in enumerate(tpls))
    out = f'{C.BASE}/scan/{a.tag}'
    os.makedirs(out, exist_ok=True)
    if a.days:
        days = list(pd.to_datetime(a.days.split(',')))
    elif a.daysfile:
        days = list(pd.to_datetime(open(a.daysfile).read().split()))
    else:
        days = list(C.DAYS)
    pilot = set(pd.to_datetime(open(f'{C.BASE}/pilot_days.txt').read().split()))
    done = lambda d: os.path.exists(f'{out}/{d:%Y-%m-%d}_done')          # noqa: E731
    todo = [d for d in days if not done(d)]
    E = S.Engine(tpls, 'gpu')
    Er = S.Engine(tpls, 'gpu', null='reverse')
    donors = pickle.load(open(f'{C.BASE}/inject_donors.pkl', 'rb'))
    mc = f'{C.OUT}/{a.tag}_magcal.json'
    c_mag = json.load(open(mc))['c'] if os.path.exists(mc) else 1.0
    cat = comcat_near()
    C.log(f'{len(tpls)} templates, {len(todo)} days, {len(donors)} injection donors -> {out}')
    t_start, ndone = time.time(), 0
    with ProcessPoolExecutor(a.loaders) as ex:
        pend, rawf = {}, {}
        while todo or pend or rawf:
            dl_done = os.path.exists(f'{C.BASE}/download.done')
            while len(pend) < a.loaders:
                ready = [d for d in todo if S.day_ready(d, dl_done)]
                if not ready:
                    break
                d = ready[0]
                todo.remove(d)
                pend[d] = ex.submit(_load, d)
            for d in [d for d, f in rawf.items() if f.done()]:
                f = rawf.pop(d)
                f.result()
                q = json.load(open(f'{out}/{d:%Y-%m-%d}_qc.json'))
                q['raw_written'] = True
                json.dump(q, open(f'{out}/{d:%Y-%m-%d}_qc.json', 'w'))
                open(f'{out}/{d:%Y-%m-%d}_done', 'w').close()
                if not a.no_delete:
                    cleanup(out, d)
            if not pend:
                if rawf:
                    time.sleep(2)
                    continue
                if todo:
                    time.sleep(60)
                continue
            d = min(pend)
            day, net, tload = pend.pop(d).result()
            t = time.time()
            fn = f'{out}/{day:%Y-%m-%d}'
            seed = int(day.strftime('%Y%m%d'))
            qc = dict(channels=sorted(net), tload=tload)
            if len(net) >= S.NWMIN:
                E.prep(net)
                cand, mads = E.scan(day, net, seed, null=None, kpre=KPRE, prepped=True)
                det = S.dedupe_fast(cand[cand.is_det], S.DEDUP) if len(cand) else cand
                win = S.extras(det, net, tpls, day) if len(det) else pd.DataFrame()
                if day in pilot or day.dayofyear % a.null_every == 0 or day.dayofyear % 36 == 7:
                    ncand, nmads = E.scan(day, net, seed, null='shift', kpre=KPRE, prepped=True)
                else:
                    ncand, nmads = pd.DataFrame(), np.full((len(tpls), 2), np.nan, np.float32)
                E.null = None
                if day.dayofyear % REV_EVERY == 0 or day in pilot:
                    Er.__dict__.update({k: E.__dict__[k] for k in ('cids', 'ci', 'Xf', 'INV', 'nb') if k in E.__dict__})
                    rc, _ = Er.scan(day, net, seed, null='keep', kpre=KPRE, prepped=True)
                    rc.to_parquet(f'{fn}_revcand.parquet')
                nsta = len({'.'.join(c.split('.')[:2]) for c in net})
                if day.dayofyear % 36 == 7 or day in pilot or (nsta < 11 and day.dayofyear % 12 == 7):
                    inj = inject(E, day, net, det, donors, np.random.default_rng(seed + 1), c_mag)
                    inj.to_parquet(f'{fn}_inj.parquet')
            else:
                cand = det = win = ncand = pd.DataFrame()
                mads = nmads = np.full((len(tpls), 2), np.nan, np.float32)
            iv = intervals(day, det, cat)
            pf = save_proc(day, net, iv)
            dmax, nchk = verify(pf, win, tpls)
            qc.update(tscan=time.time() - t, n_intervals=len(iv), verify_max_dcc=dmax, verify_n=nchk,
                      windows_ok=bool(nchk == 0 or dmax < 1e-4))
            np.save(f'{fn}_mad.npy', mads)
            np.save(f'{fn}_nullmad.npy', nmads)
            full = day in pilot or (MOH[0] <= day <= MOH[1])         # full candidate store: pilot + Mohanna window
            (cand if full else dedupe_top3(cand)).to_parquet(f'{fn}_cand.parquet')
            if len(cand):
                cand[cand.is_det].to_parquet(f'{fn}_detcand.parquet')  # all template peaks passing the rule (any K >= 9)
            (ncand if full else dedupe_top3(ncand)).to_parquet(f'{fn}_nullcand.parquet')
            win.to_parquet(f'{fn}_win.parquet')
            det.to_parquet(f'{fn}_det.parquet')
            json.dump(qc, open(f'{fn}_qc.json', 'w'))
            rawf[day] = ex.submit(raw_cut, (day, iv))
            ndone += 1
            el = time.time() - t_start
            left = len(todo) + len(pend)
            nn = int(ncand.is_det.sum()) if len(ncand) else 0
            C.log(f'{day:%F} ch {len(net)} cand {len(cand)} det {len(det)} null-det {nn} iv {len(iv)} verify {dmax:.1e} '
                  f'load {tload:.0f}s proc {time.time() - t:.1f}s; {ndone} done, {left} left, ETA {el / ndone * left / 3600:.1f} h')
    C.log('done')


def cleanup(out, d):
    """delete our day files of d - 1 and d when they and their neighbours are done (not protected days)."""
    prot = protected()
    for x in (d - pd.Timedelta(days=1), d):
        if x in prot:
            continue
        nb = [x - pd.Timedelta(days=1), x, x + pd.Timedelta(days=1)]
        if all(os.path.exists(f'{out}/{y:%Y-%m-%d}_done') or not (C.T0 <= y < C.T1) for y in nb):
            for code in C.DL_CODES:
                f = C.d40_path(code, x)
                if os.path.exists(f) and f.startswith(C.D40 + '/'):
                    open(f.replace('.mseed', '.deleted'), 'w').close()       # marker: downloader must not refetch
                    os.remove(f)


if __name__ == '__main__':
    main()

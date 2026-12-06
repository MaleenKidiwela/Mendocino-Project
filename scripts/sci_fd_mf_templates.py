#!/usr/bin/env python3
"""Ferndale fault-wide template matching, step 2: template selection and template cutting
(plans/ferndale_fault_mf_plan.md + review plans/ferndale_fault_mf_review.md changes 4, 5, 8, 12).

Stages
  select  candidate templates -> data/sci/ferndale_mf/template_candidates.csv and the template days (appended to
          BASE/priority_days.txt so the downloader fetches them first).
    box events: data/sci/ferndale_hypodd/run_combined_cc_v4_w03_d400_600/reloc.csv, groups 'ours' (NCEDC, M >= 1.5) and
          'mohanna_reloc' (relocated Mohanna et al. events; their magnitudes are on another scale / missing -> no magnitude
          cut, SNR rule instead, review 4); inside the fault box x -15..50, y -12..8, z 0..40 km (fault coordinates).
          Pre-selection: S-window SNR >= 3 (data/sci/ferndale_combined_arrays/snr.npz, 100 Hz) at >= 5 fixed stations.
          Template days: no other event (ComCat or the combined catalogue) within +-30 s; not in the first 24 h after
          the M6.4 (2022-12-20 10:34:24 UTC; clipping, overlapping waves, review 11).
          Cells along the fault: CELL km in x and z, 4 km in y.  Two epochs (review 4): 'pre' (before the M6.4) and
          'post'.  In every cell the best event of each epoch (most fixed stations with SNR >= 3, then median SNR).
    guard events (review 5): ComCat 2014-2026, M >= 2.0, outside the box, within 70 km of the box centre
          (MFZ, Cape Mendocino, offshore Gorda, Petrolia, M7.0 2024 zone), same day rule; the largest event per 6 km x 6 km
          x 10 km cell (fault coordinates), up to NGUARD cells nearest the box.
  build   cut templates from the CONTINUOUS data of the fixed stations exactly as the scan sees it (sci_fd_mf_scan.load_net,
          20 sps, 2-8 Hz) -> BASE/templates.pkl + data/sci/ferndale_mf/templates.csv (+ template_windows.csv).
    Phase times per station: observed pick (combined phase.pha for box events, NCEDC picks for guards) if present and
          consistent (> 0.5 s after origin, within 1.5 s of the corrected prediction), else predicted (Furlong 3-D tables, BASE of the Fortuna search, at the relocated hypocentre and origin) plus the
          station's median pick residual.
    Windows (review 8): P on Z: tP - 0.5 s, length 2..5 s (whole seconds, ending before tS - 0.3 s);
          S on the horizontals (Z at the Z-only EH stations): tS - 0.5 s, 5 s.
          Window kept if RMS(window) / RMS(tP - 10.5 .. tP - 0.5 s) >= 3.  Template kept with >= 5 stations, >= 2 of them
          non-PB, and >= 6 windows.
    Travel-time gradients (s/km, fault x/y/z) of each window's phase at the template hypocentre are stored for the
          relative location (QC only, review 8).
  similar inter-template similarity (review 4): for template pairs within 3 km, mean over the shared windows of the window
          CC maximum within +-0.3 s (per-window lag) -> data/sci/ferndale_mf/template_similarity.csv; near-duplicates (> 0.8) of the
          SAME epoch are merged (lower score dropped); pre/post pairs are kept (needed for the before/after comparison).
          -> BASE/templates_final.pkl, templates.csv column 'kept'.
Usage: python -I scripts/sci_fd_mf_templates.py {select,build,similar} [--workers 4]
"""
import argparse
import glob
import os
import pickle      # only our own cache files written by this pipeline (BASE/*.pkl), never external data
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402

SR = 20.0
M64 = pd.Timestamp('2022-12-20 10:34:24')
CELL = float(os.environ.get("FDMF_CELL", 2.5))
CELLY = float(os.environ.get("FDMF_CELLY", 4.0))
GCELL = float(os.environ.get("FDMF_GCELL", 6.0))
NGUARD = int(os.environ.get('FDMF_NGUARD', 80))
MERGE_DIST = float(os.environ.get('FDMF_MERGE_DIST', 3.0))
DENSE = os.environ.get('FDMF_DENSE', '0') == '1'
NSNR = int(os.environ.get('FDMF_NSNR', 5))
PERCELL = int(os.environ.get('FDMF_PERCELL', 1))
RELOC = f'{C.ROOT}/data/sci/ferndale_hypodd/run_combined_cc_v4_w03_d400_600/reloc.csv'
PHA = f'{C.ROOT}/data/sci/ferndale_hypodd/run_combined_cc_v4_w03_d400_600/phase.pha'
NCPICKS = f'{C.ROOT}/data/catalogs/ncedc_picks_studybox.csv'
TT = '/data/wsd03/maleen_data/fortuna2014_tremor/tt/tables.npz'
PB_SET = {c for c in C.CODES if C.KIND[c] == 'pb'}


def comcat():
    c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{C.ROOT}/data/faults/cat/comcat_nc_20*.csv'))])
    c['t'] = pd.to_datetime(c.time.str[:23])
    c = c[(c.t >= C.T0 - pd.Timedelta(days=1)) & (c.t < C.T1)].drop_duplicates('id')
    xy, _ = C.fault_frame()
    c['x'], c['y'] = xy(c.latitude.values, c.longitude.values)
    c['z'] = c.depth
    return c.reset_index(drop=True)


def in_box(x, y, z):
    b = C.BOX
    return (x >= b['x'][0]) & (x <= b['x'][1]) & (y >= b['y'][0]) & (y <= b['y'][1]) & (z >= b['z'][0]) & (z <= b['z'][1])


def isolated(t, others, win=30.0, self_win=2.0):
    """True where no event of `others` lies within win s of t, ignoring those within self_win s (the event itself)."""
    ot = np.sort(others.values.astype('datetime64[ns]').astype(np.int64))
    tt = t.values.astype('datetime64[ns]').astype(np.int64)
    n_all = np.searchsorted(ot, tt + int(win * 1e9), 'right') - np.searchsorted(ot, tt - int(win * 1e9), 'left')
    n_self = np.searchsorted(ot, tt + int(self_win * 1e9), 'right') - np.searchsorted(ot, tt - int(self_win * 1e9), 'left')
    return (n_all - n_self) == 0


def stage_select(a):
    xy, _ = C.fault_frame()
    R0 = pd.read_csv(RELOC)
    R0['t'] = pd.to_datetime(dict(year=R0.yr, month=R0.mo, day=R0.dy, hour=R0.hr, minute=R0.mi)) + pd.to_timedelta(R0.sc, 's')
    R = R0[R0.grp.isin(['ours', 'mohanna_reloc'])].copy()
    R['x'], R['y'] = xy(R.lat.values, R.lon.values)
    R['z'] = R.depth
    R = R[in_box(R.x, R.y, R.z) & (R.t >= C.T0) & (R.t < C.T1)]
    # SNR at the fixed stations (combined arrays, S window)
    S = np.load(f'{C.ARRDIR}/snr.npz')
    E = pd.read_csv(f'{C.ARRDIR}/ncedc_events.txt', sep='|')
    k = pd.Series(np.arange(len(E)), index=E['#EventID'].values)
    js = [list(S['sta']).index(c) for c in C.CODES if c in list(S['sta'])]
    snr = S['snr'][:, js]
    R = R[R.id.isin(k.index)].copy()
    sn = snr[k[R.id].values]
    R['n_snr3'] = (sn >= 3).sum(1)
    R['med_snr'] = np.nanmedian(np.where(sn >= 0, sn, np.nan), axis=1)
    cat = comcat()
    if DENSE:
        # amendment 1: ComCat events in the box that are not in the combined relocation set (time match +-2 s), at their
        # ComCat location; no array SNR (the build QC decides)
        cb = cat[in_box(cat.x, cat.y, cat.z)]
        rt = np.sort(R0.t.values.astype('datetime64[ns]').astype(np.int64))
        ct = cb.t.values.astype('datetime64[ns]').astype(np.int64)
        new = (np.searchsorted(rt, ct + 2_000_000_000, 'right') - np.searchsorted(rt, ct - 2_000_000_000, 'left')) == 0
        X = cb[new]
        X = pd.DataFrame(dict(id=X.id.values, t=X.t.values, lat=X.latitude.values, lon=X.longitude.values,
                              depth=X.depth.values, x=X.x.values, y=X.y.values, z=X.z.values, mag=X.mag.values,
                              grp='comcat_box', n_snr3=99, med_snr=0.0))
        R = pd.concat([R, X], ignore_index=True)
    # isolation: no other event within +-30 s (events within +-2 s = the candidate itself).  First set: ComCat and the
    # combined catalogue; dense set (amendment 1): ComCat only, as the review rule (review change 4)
    R['iso'] = isolated(R.t, cat.t if DENSE else pd.concat([cat.t, R0.t]))
    R['clip24'] = (R.t >= M64) & (R.t < M64 + pd.Timedelta(hours=24))
    R['epoch'] = np.where(R.t < M64, 'pre', 'post')
    ok = (R.n_snr3 >= NSNR) & R.iso & ~R.clip24
    C.log(f'box events {len(R)}; SNR>=3 at >={NSNR} fixed stations {(R.n_snr3 >= NSNR).sum()}; isolated {R.iso.sum()}; usable {ok.sum()}')
    Q = R[ok].copy()
    Q['cell'] = ((Q.x // CELL).astype(int).astype(str) + '_' + (Q.z // CELL).astype(int).astype(str) + '_'
                 + (Q.y // CELLY).astype(int).astype(str))
    Q = Q.sort_values(['n_snr3', 'med_snr'], ascending=False)
    sel = Q.groupby(['cell', 'epoch']).head(PERCELL).copy()
    sel['group'] = 'box'
    C.log(f'cells {Q.cell.nunique()}, templates {len(sel)} (pre {(sel.epoch == "pre").sum()}, post {(sel.epoch == "post").sum()}; '
          f'ours {(sel.grp == "ours").sum()}, mohanna {(sel.grp != "ours").sum()})')
    # guards
    g = cat[~in_box(cat.x, cat.y, cat.z) & (cat.mag >= 2.0)].copy()
    cx, cy = np.mean(C.BOX['x']), np.mean(C.BOX['y'])
    dx = np.maximum(0, np.maximum(C.BOX['x'][0] - g.x, g.x - C.BOX['x'][1]))
    dy = np.maximum(0, np.maximum(C.BOX['y'][0] - g.y, g.y - C.BOX['y'][1]))
    g['dbox'] = np.hypot(dx, dy)
    g = g[(np.hypot(g.x - cx, g.y - cy) <= 70) & (g.dbox > 0) & (g.mag <= 4.5)]
    g = g[isolated(g.t, cat.t) & ~((g.t >= M64) & (g.t < M64 + pd.Timedelta(hours=24)))].copy()
    g['cell'] = ((g.x // GCELL).astype(int).astype(str) + '_' + (g.y // GCELL).astype(int).astype(str) + '_' + (g.z // 10).astype(int).astype(str))
    g = g.sort_values('mag', ascending=False).groupby('cell').head(1)
    g = g.sort_values('dbox').head(NGUARD)
    G = pd.DataFrame(dict(id=g.id, t=g.t, lat=g.latitude, lon=g.longitude, depth=g.depth, x=g.x, y=g.y, z=g.z, mag=g.mag,
                          grp='comcat', group='guard', epoch=np.where(g.t < M64, 'pre', 'post'), cell=g.cell, dbox=g.dbox))
    C.log(f'guard templates {len(G)}; distance to box median {G.dbox.median():.1f} km')
    cols = ['id', 't', 'lat', 'lon', 'depth', 'x', 'y', 'z', 'mag', 'grp', 'group', 'epoch', 'cell']
    T = pd.concat([sel[cols + ['n_snr3', 'med_snr']], G[cols + ['dbox']]], ignore_index=True)
    T['id'] = T.id.astype(str)
    os.makedirs(C.OUT, exist_ok=True)
    T.to_csv(f'{C.OUT}/template_candidates.csv', index=False)
    days = sorted({d for t in T.t for d in (t.floor('D'),)})
    with open(f'{C.BASE}/priority_days.txt', 'a') as f:
        f.write('\n'.join(f'{d:%Y-%m-%d}' for d in days) + '\n')
    C.log(f'{len(T)} candidates on {len(days)} days -> priority_days.txt')


# ----------------------------------------------------------------------------------------------------------- build
_TT = {}


def tt_tables():
    if not _TT:
        from scipy.interpolate import RegularGridInterpolator
        from pyproj import Transformer
        z = np.load(TT)
        _TT['codes'] = [str(c) for c in z['codes']]
        for ph, key in (('P', 'tP'), ('S', 'tS')):
            _TT[ph] = {c: RegularGridInterpolator((z['gx'], z['gy'], z['gz']), z[key][i], bounds_error=False, fill_value=None)
                       for i, c in enumerate(_TT['codes'])}
        _TT['tr'] = Transformer.from_crs('EPSG:4326', str(z['proj']), always_xy=True)
    return _TT


def travel(lat, lon, dep, code, ph):
    T = tt_tables()
    x, y = T['tr'].transform(lon, lat)
    return float(T[ph][code]([[x, y, min(max(dep, 0.0), 45.0)]])[0])


def grad_fault(lat, lon, dep, code, ph, h=1.0):
    """dT/d(fault x, fault y, depth) in s/km by central differences of the table (tables are in a TM frame)."""
    _, ll = C.fault_frame()
    xy, _ = C.fault_frame()
    fx, fy = xy(lat, lon)
    g = []
    for d in ((h, 0), (0, h)):
        la1, lo1 = ll(fx + d[0], fy + d[1])
        la0, lo0 = ll(fx - d[0], fy - d[1])
        g.append((travel(la1, lo1, dep, code, ph) - travel(la0, lo0, dep, code, ph)) / (2 * h))
    z1, z0 = min(dep + h, 45.0), max(dep - h, 0.0)
    g.append((travel(lat, lon, z1, code, ph) - travel(lat, lon, z0, code, ph)) / (z1 - z0))
    return np.array(g)


def read_pha():
    """combined phase.pha -> dict id -> {(STA, P/S): absolute pick time}."""
    out, cur, t0 = {}, None, None
    for ln in open(PHA):
        if ln.startswith('#'):
            p = ln.split()
            t0 = pd.Timestamp(f'{p[1]}-{int(p[2]):02d}-{int(p[3]):02d} {int(p[4]):02d}:{int(p[5]):02d}:00') + pd.to_timedelta(float(p[6]), 's')
            cur = str(p[-1])
            out[cur] = {}
        else:
            p = ln.split()
            out[cur][(p[0], p[3])] = t0 + pd.to_timedelta(float(p[1]), 's')
    return out


def read_ncpicks(ids):
    d = pd.read_csv(NCPICKS, usecols=['event_id', 'sta', 'phase', 'pick_time'])
    d = d[d.event_id.astype(str).isin(ids)]
    out = {}
    for r in d.itertuples():
        out.setdefault(str(r.event_id), {})[(r.sta, r.phase)] = pd.Timestamp(r.pick_time)
    return out


def station_corr(T, picks):
    """median (observed - predicted) per (station, phase) over the candidates with picks."""
    res = {}
    for r in T.itertuples():
        pk = picks.get(r.id, {})
        for code in C.CODES:
            sta = code.split('.')[1]
            for ph in ('P', 'S'):
                if (sta, ph) in pk:
                    pred = r.t + pd.to_timedelta(travel(r.lat, r.lon, r.depth, code, ph), 's')
                    res.setdefault((code, ph), []).append((pk[(sta, ph)] - pred).total_seconds())
    return {k: float(np.median([v for v in vs if abs(v) < 2])) if len([v for v in vs if abs(v) < 2]) >= 5 else 0.0
            for k, vs in res.items()}


def _build_one(args):
    import sci_fd_mf_scan as S
    rows, corr, picks = args
    out = []
    for r in rows:
        t = pd.Timestamp(r['t'])
        t0f = (t - pd.Timedelta(seconds=60)).floor('50ms')       # span start on the 20-sps grid (as load_net_span)
        net = S.load_net_span(t0f, t + pd.Timedelta(seconds=90))
        if not net:
            continue
        off = (t - t0f).total_seconds()                           # origin time in seconds after the span start
        pk = picks.get(r['id'], {})
        wins = []
        for cid, (x, ok) in net.items():
            code = '.'.join(cid.split('.')[:2])
            sta, ch = code.split('.')[1], cid.split('.')[-1]
            tim = {}
            for ph in ('P', 'S'):
                pred = travel(r['lat'], r['lon'], r['depth'], code, ph) + corr.get((code, ph), 0.0)
                tim[ph] = (pred, 'pred')
                if (sta, ph) in pk:
                    obs = (pk[(sta, ph)] - t).total_seconds()
                    if obs > 0.5 and abs(obs - pred) <= 1.5:     # picks inconsistent with the hypocentre are not used
                        tim[ph] = (obs, 'pick')
            tP, tS = tim['P'][0], tim['S'][0]
            zonly = C.KIND[code] == 'ez'
            todo = []
            if ch.endswith('Z'):
                nP = int(np.clip(np.floor(tS - 0.3 - (tP - 0.5)), 2, 5))
                todo.append(('P', tP - 0.5, nP))
                if zonly:
                    todo.append(('S', tS - 0.5, 5))
            else:
                todo.append(('S', tS - 0.5, 5))
            n0 = int(round((off + tP - 10.5) * SR))
            n1 = int(round((off + tP - 0.5) * SR))
            for ph, w0, nsec in todo:
                i0 = int(round((off + w0) * SR))
                n = int(nsec * SR)
                if n0 < 0 or i0 + n > len(x) or not ok[n0:i0 + n].all():
                    continue
                w = x[i0:i0 + n]
                rn = np.sqrt(np.mean(x[n0:n1] ** 2))
                rms = np.sqrt(np.mean((w - w.mean()) ** 2))
                if rn <= 0 or rms / rn < 3:
                    continue
                tpl = w - w.mean()
                tpl = (tpl / np.linalg.norm(tpl)).astype(np.float32)
                wins.append(dict(cid=cid, code=code, phase=ph, w0=i0 / SR - off, n=n, tpl=tpl, rms=float(rms),
                                 snr=float(rms / rn), tsrc=tim[ph][1],
                                 grad=grad_fault(r['lat'], r['lon'], r['depth'], code, ph)))
        stas = {w['code'] for w in wins}
        if len(stas) >= 5 and len(stas - PB_SET) >= 2 and len(wins) >= 6:
            out.append(dict(r, t=t, windows=wins, nsta=len(stas), nwin=len(wins)))
    return out


def stage_build(a):
    T = pd.read_csv(f'{C.OUT}/template_candidates.csv', dtype={'id': str})
    T['t'] = pd.to_datetime(T.t)
    pha = read_pha()
    picks = {i: pha[i] for i in T.id if i in pha}
    gid = [i for i in T[T.group == 'guard'].id]
    gp = read_ncpicks({i.replace('nc', '') for i in gid})
    for i in gid:
        if i.replace('nc', '') in gp:
            picks[i] = gp[i.replace('nc', '')]
    corr = station_corr(T, picks)
    C.log('station corrections', {f'{k[0]}.{k[1]}': round(v, 2) for k, v in corr.items()})
    tt_tables()
    rows = T.to_dict('records')
    missing = [r['id'] for r in rows if any(C.day_status(c, pd.Timestamp(r['t']).floor('D')) == 'pending' for c in C.DL_CODES)]
    if missing:
        C.log(f'WARNING {len(missing)} candidates still have pending station-days; they are built with what is there')
    chunks = [rows[i::a.workers * 4] for i in range(a.workers * 4)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_build_one, [(ch, corr, picks) for ch in chunks]))
    tpls = sorted([t for r in res for t in r], key=lambda d: d['t'])
    pickle.dump(tpls, open(f'{C.BASE}/templates.pkl', 'wb'))
    W = pd.DataFrame([dict(id=t['id'], cid=w['cid'], phase=w['phase'], w0=w['w0'], n=w['n'], snr=w['snr'], rms=w['rms'],
                           tsrc=w['tsrc']) for t in tpls for w in t['windows']])
    W.to_csv(f'{C.OUT}/template_windows.csv', index=False)
    D = pd.DataFrame([{k: v for k, v in t.items() if k != 'windows'} for t in tpls])
    D.to_csv(f'{C.OUT}/templates_built.csv', index=False)
    C.log(f'built {len(tpls)} of {len(T)} candidates (box {(D.group == "box").sum()}, guard {(D.group == "guard").sum()}); '
          f'windows per template median {D.nwin.median():.0f}')


# --------------------------------------------------------------------------------------------------------- similar
def pair_cc(A, B, maxlag=6):
    """mean over shared (cid, phase) windows of the window CC maximum within +-maxlag samples (+-0.3 s; each window
    lag free, because window starts come from picks or predictions with ~0.1-0.3 s errors)."""
    wa = {(w['cid'], w['phase']): w for w in A['windows']}
    wb = {(w['cid'], w['phase']): w for w in B['windows']}
    keys = [k for k in wa if k in wb and wa[k]['n'] == wb[k]['n']]
    if len(keys) < 4:
        return np.nan, len(keys)
    v = []
    for k in keys:
        a, b = wa[k]['tpl'].astype(float), wb[k]['tpl'].astype(float)
        v.append(np.correlate(np.r_[np.zeros(maxlag), b, np.zeros(maxlag)], a, 'valid').max())
    return float(np.mean(v)), len(keys)


def stage_similar(a):
    tpls = pickle.load(open(f'{C.BASE}/templates.pkl', 'rb'))
    rows = []
    for i in range(len(tpls)):
        for j in range(i + 1, len(tpls)):
            A, B = tpls[i], tpls[j]
            d = np.sqrt((A['x'] - B['x']) ** 2 + (A['y'] - B['y']) ** 2 + (A['z'] - B['z']) ** 2)
            if d > MERGE_DIST:
                continue
            cc, nk = pair_cc(A, B)
            rows.append(dict(i=A['id'], j=B['id'], dist=d, cc=cc, nshared=nk, same_epoch=A['epoch'] == B['epoch']))
    S = pd.DataFrame(rows)
    S.to_csv(f'{C.OUT}/template_similarity.csv', index=False)
    score = {t['id']: (t['nsta'], np.median([w['snr'] for w in t['windows']])) for t in tpls}
    drop = set()
    for r in S[(S.cc > 0.8) & S.same_epoch].sort_values('cc', ascending=False).itertuples():
        if r.i in drop or r.j in drop:
            continue
        drop.add(r.i if score[r.i] < score[r.j] else r.j)
    fin = [t for t in tpls if t['id'] not in drop]
    for k, t in enumerate(fin):
        t['tid'] = k
    pickle.dump(fin, open(f'{C.BASE}/templates_final.pkl', 'wb'))
    D = pd.DataFrame([{k: v for k, v in t.items() if k != 'windows'} | dict(kept=True) for t in fin]
                     + [{k: v for k, v in t.items() if k != 'windows'} | dict(kept=False) for t in tpls if t['id'] in drop])
    D.to_csv(f'{C.OUT}/templates.csv', index=False)
    C.log(f'pairs within 3 km {len(S)}, CC > 0.8: {(S.cc > 0.8).sum()} (same epoch {((S.cc > 0.8) & S.same_epoch).sum()}); '
          f'dropped {len(drop)}; final {len(fin)} (box {sum(t["group"] == "box" for t in fin)}, '
          f'guard {sum(t["group"] == "guard" for t in fin)})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['select', 'build', 'similar'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    {'select': stage_select, 'build': stage_build, 'similar': stage_similar}[a.stage](a)

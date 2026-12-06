#!/usr/bin/env python3
"""Threshold calibration for the MF repeater rule (plans/ferndale_mf_repeaters_review.md required change 1):
what the MF data's band / sample rate does to the fixed_90 rule, measured on the EXISTING repeater catalogue's 100-Hz arrays.

Data: data/sci/repeaters_2008_2026 (8000 NCEDC events, arrays/{NET.STA}.npy 100 Hz origin - 10 .. + 60 s, tt3d.npz Furlong
P/S, pairs_cc.parquet = the existing candidate pairs and their 100-Hz 1-12 Hz CC, clusters.csv fixed_90 / fixed_95).
Stations: the 13 MF fixed stations (all in the existing 'base 2008-now' set).
Variants (same window P - max(1, 0.03 r) .. S + max(5, 0.08 r) from event i, lag +-1 s, CC per component, station CC = mean
over components, same band, SNR >= 5 in the variant's band (S-1 .. S+4 vs median 1-s RMS of 0.5 s .. P-1.5 s), votes >= 2 and
>= 50 % of eligible):
  ref13   the existing 100-Hz 1-12 Hz CC and SNR, restricted to the 13 MF stations (station-set effect only)
  A       1-8 Hz at all 13 stations, NC/BK decimated 100 -> 40 sps, PB 100 -> 20 sps (resample_poly), as the MF data
  B       1-12 Hz at the 7 NC/BK stations only (40 sps); PB do not vote
  A and B with a sub-sample (parabolic) CC peak, and *_nosub without (effect of the 25 / 50 ms sampling on the CC of known
  fixed_90 pairs vs the 100-Hz CC -> calib_subsample.csv)
Thresholds 0.90, 0.92, 0.95.  Reported against fixed_90 / fixed_95 pairs (accepted pairs of the existing rule, 28 stations):
recovered pairs, new pairs, and families.
Output: data/sci/ferndale_mf/repeaters/calib_band.csv, calib_pairs.parquet
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_mf_rep_calib.py [--procs 10]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
from sci_fd_mf_repeaters import cc_lag  # noqa: E402

R0 = f'{C.ROOT}/data/sci/repeaters_2008_2026'
OUTD = f'{C.OUT}/repeaters'
STA13 = C.CODES
PRE = 10.0
_G = {}


def prep(code, band, fs):
    A = np.load(f'{R0}/arrays/{code}.npy', mmap_mode='r')
    M = np.load(f'{R0}/arrays/meta.npz')
    j = list(M['sta']).index(code)
    sc = M['scale'][:, j]
    X = np.asarray(A, np.float64) * sc[:, None, None]
    nan = ~np.isfinite(X)
    X = np.where(nan, 0.0, X)
    q = {40: (2, 5), 20: (1, 5)}[fs]
    Y = resample_poly(X, q[0], q[1], axis=-1)
    bad = resample_poly(nan.astype(float), q[0], q[1], axis=-1) > 1e-3
    sos = butter(4, list(band), btype='band', fs=fs, output='sos')
    Y = sosfiltfilt(sos, Y, axis=-1)
    from scipy.ndimage import binary_dilation
    st = np.zeros((1, 1, int(4 * fs) + 1), bool)
    st[0, 0, :] = True
    Y[binary_dilation(bad, structure=st)] = np.nan
    return Y


def snr(Y, P, S, fs):
    out = np.full(len(Y), np.nan)
    for k in range(len(Y)):
        if not (np.isfinite(P[k]) and np.isfinite(S[k])):
            continue
        s0, s1 = int((S[k] - 1) * fs), int((S[k] + 4) * fs)
        n0, n1 = int(0.5 * fs), int((P[k] - 1.5) * fs)
        if s1 > Y.shape[-1] or n1 - n0 < 2 * fs:
            continue
        x = Y[k]
        okc = np.isfinite(x[:, s0:s1]).all(axis=1)
        if not okc.any():
            continue
        sig, nz = x[okc, s0:s1], x[okc, n0:n1]
        w = int(fs)
        subs = [np.sqrt(np.nanmean(nz[:, m:m + w] ** 2)) for m in range(0, nz.shape[1] - w + 1, w // 2)
                if np.isfinite(nz[:, m:m + w]).all()]
        if len(subs) >= 3:
            out[k] = np.sqrt(np.mean(sig ** 2)) / max(np.median(subs), 1e-20)
    return out


def station_job(args):
    code, variant, band, fs = args
    E = pd.read_csv(f'{R0}/ncedc_events.txt', sep='|')
    T = np.load(f'{R0}/tt3d.npz', allow_pickle=True)
    k = list(T['sta']).index(code)
    P, S = PRE + T['tp'][:, k].astype(float), PRE + T['ts'][:, k].astype(float)
    F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv').set_index('station')
    la, lo = F.loc[code, 'lat'], F.loc[code, 'lon']
    E.columns = [c.strip('# ').strip() for c in E.columns]
    h = np.hypot((E.Latitude.values - la) * 111.195, (E.Longitude.values - lo) * 111.195 * np.cos(np.radians(40.3)))
    r = np.hypot(h, E['Depth/km'].values)
    Y = prep(code, band, fs)
    sn = snr(Y, P, S, fs)
    Pp = pd.read_parquet(f'{R0}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'band_i', 'band_j'])
    Pp = Pp[(Pp.sta == code) & (Pp.band_i == Pp.band_j)]
    ml = int(fs)
    rows = []
    for i, j in zip(Pp.i.values, Pp.j.values):
        if not (sn[i] >= 5 and sn[j] >= 5):
            continue
        w0 = int((P[i] - max(1.0, 0.03 * r[i])) * fs)
        w1 = int((S[i] + max(5.0, 0.08 * r[i])) * fs)
        if w0 - ml < 0 or w1 + ml > Y.shape[-1]:
            continue
        cc, ccs = [], []
        for ci in range(Y.shape[1]):
            a, b = Y[i, ci, w0 - ml:w1 + ml], Y[j, ci, w0 - ml:w1 + ml]
            if np.isfinite(a).all() and np.isfinite(b).all() and a.any() and b.any():
                cc.append(cc_lag(a, b, ml, sub=False)[0])
                ccs.append(cc_lag(a, b, ml, sub=True)[0])
        if cc:
            rows.append((i, j, code, variant + '_nosub', float(np.mean(cc))))
            rows.append((i, j, code, variant, float(np.mean(ccs))))
    return rows


def vote(D, thr):
    g = D.assign(v=D.cc >= thr).groupby(['i', 'j']).agg(n_el=('v', 'size'), n_v=('v', 'sum'))
    ok = (g.n_v >= 2) & (g.n_v >= 0.5 * g.n_el)
    return set(g.index[ok.values])


def families(pairs, n=8000):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if not pairs:
        return 0, 0
    i, j = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    _, lab = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    sz = np.bincount(lab)
    return int((sz >= 2).sum()), int((sz[lab] >= 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    jobs = [(c, 'A', (1.0, 8.0), 20 if C.KIND[c] == 'pb' else 40) for c in STA13]
    jobs += [(c, 'B', (1.0, 12.0), 40) for c in STA13 if C.KIND[c] != 'pb']
    with Pool(a.procs) as p:
        rows = [x for r in p.imap_unordered(station_job, jobs) for x in r]
    D = pd.DataFrame(rows, columns=['i', 'j', 'sta', 'variant', 'cc'])
    # ref13: the existing 100-Hz CC / SNR / band rule at the 13 MF stations
    R = pd.read_parquet(f'{R0}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'cc', 'band_i', 'band_j', 'snr_i', 'snr_j'])
    R = R[R.sta.isin(STA13) & (R.band_i == R.band_j) & (R.snr_i >= 5) & (R.snr_j >= 5) & R.cc.notna()]
    D = pd.concat([D, R[['i', 'j', 'sta', 'cc']].assign(variant='ref13')], ignore_index=True)
    D.to_parquet(f'{OUTD}/calib_pairs.parquet', index=False)
    Cl = pd.read_csv(f'{R0}/clusters.csv')
    out = []
    old = {}
    for thr0, col in ((0.90, 'fixed_90'), (0.95, 'fixed_95')):
        lab = Cl[col].values
        acc = pd.read_parquet(f'{R0}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'cc', 'band_i', 'band_j', 'snr_i', 'snr_j'])
        F = pd.read_csv(f'{C.ROOT}/data/sci/repeater_stations/final_stations.csv')
        base = set(F.station[F.stage.str.startswith('base')])
        acc = acc[acc.sta.isin(base) & (acc.band_i == acc.band_j) & (acc.snr_i >= 5) & (acc.snr_j >= 5) & acc.cc.notna()]
        old[col] = {p for p in vote(acc, thr0) if lab[p[0]] >= 0 and lab[p[0]] == lab[p[1]]}
    # sub-sample effect on known fixed_90 pairs: station CC at 100 sps (existing) vs decimated with / without interpolation
    fx = pd.DataFrame(sorted(old['fixed_90']), columns=['i', 'j'])
    sub = []
    for v in ('A', 'B'):
        X = D[D.variant.isin([v, v + '_nosub', 'ref13'])].merge(fx, on=['i', 'j'])
        P_ = X.pivot_table(index=['i', 'j', 'sta'], columns='variant', values='cc').dropna()
        if len(P_):
            sub.append(dict(band=v, station_values=len(P_), median_cc_100Hz=float(P_['ref13'].median()),
                            median_cc_dec_nosub=float(P_[v + '_nosub'].median()), median_cc_dec_sub=float(P_[v].median()),
                            median_diff_sub_minus_nosub=float((P_[v] - P_[v + '_nosub']).median()),
                            p90_diff_sub_minus_nosub=float((P_[v] - P_[v + '_nosub']).quantile(0.9)),
                            frac_ge90_100Hz=float((P_['ref13'] >= 0.9).mean()), frac_ge90_nosub=float((P_[v + '_nosub'] >= 0.9).mean()),
                            frac_ge90_sub=float((P_[v] >= 0.9).mean())))
    pd.DataFrame(sub).to_csv(f'{OUTD}/calib_subsample.csv', index=False)
    print(pd.DataFrame(sub).round(3).to_string())
    for v in ('ref13', 'A', 'A_nosub', 'B', 'B_nosub'):
        Dv = D[D.variant == v]
        for thr in (0.90, 0.92, 0.95):
            pr = vote(Dv, thr)
            nf, ne = families(sorted(pr))
            for col, op in old.items():
                out.append(dict(variant=v, thr=thr, reference=col, ref_pairs=len(op), pairs=len(pr), recovered=len(pr & op),
                                recovery=len(pr & op) / max(len(op), 1), new_pairs=len(pr - op), families=nf, events=ne))
    O = pd.DataFrame(out)
    O.to_csv(f'{OUTD}/calib_band.csv', index=False)
    print(O.round(3).to_string())


if __name__ == '__main__':
    main()

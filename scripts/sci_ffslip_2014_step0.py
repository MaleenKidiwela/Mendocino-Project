#!/usr/bin/env python3
"""2014-15 separation, step 0 (plans/ferndale_2014_separation_review.md (b) 0; descriptive, existing S1 window velocities).
2026-12-03. NOT REVIEWED.
- Velocity changes of the FAR stations (S1 'far' set, raw window velocities minus the S1 common-mode window rates) and of the
  100-150 km RING (S1 near set, CME removed) in the 1-yr windows 2013-06..2017-06 (k5-k8) relative to each station's own W0
  (2008-06..2013-06) mean; maps per window.
- Far stations north of 38.9 N only (code review: Napa / Bay Area excluded). Fits per window set k5-k8 (station-windows beyond 5 x
  MAD of the far set removed; also one amplitude PER WINDOW at tau 100 d: a log-like postseismic gives a constant; E, N; diagonal sigma = S1 sig_dv(1 yr) / sqrt 2 x sqrt(1 + 1/5) for the W0 reference;
  reported with chi2/dof and scaled sigma): a quadratic regional field per window (1, e, n, e^2, e n, n^2 per component; the
  window velocities already carry the S1 seasonal terms) plus either
    (a) the S0 M6.8 postseismic pattern x log(1 + t/tau) window rate, tau = 10, 30, 100, 300, 1000 d (one amplitude), or
    (b) a Roy & Jackson / Materna-type coupling change: uniform slip-rate change on Roy & Jackson's onshore (40.3-40.4 N,
        123.2 W, 28-30 km) and offshore (41.0 N, 124.7 W, ~10 km) patches, constant 2014-03-10..2016-12-08 then reversed (one
        amplitude, forward slip + = coupling decrease), or (c) the regional field alone.
- One M6.8 amplitude for near and far? z = (A_far - A_near) / sqrt(s_far^2 + s_near^2) per tau, with A_near the free total
  amplitude of the S5 joint check (s5_q2014_joint.csv); delta-chi2 of forcing one amplitude = z^2.
Outputs: data/sci/ferndale_slip/s2014_step0_dv.csv, s2014_step0_fits.csv, s2014_step0_amplitudes.csv; figures/ffslip_2014_step0.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_2014_step0.py
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s0_geometry as S0                                      # noqa: E402
import sci_ffslip_s1_velocities as S1                                    # noqa: E402
import sci_ffslip_s5_history as S5                                       # noqa: E402

OUT = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
KS = (5, 6, 7, 8)
TAUS = (10.0, 30.0, 100.0, 300.0, 1000.0)
TQ = S1.mjd('2014-03-10') + 0.221
RAMP = ('2014-03-10', '2016-12-08')
FAR_LAT_MIN = 38.9                 # code review: exclude Napa / Bay Area (2014 Napa M6.0; P261 outlier)
ROY_PATCHES = {'onshore': dict(lat=40.35, lon=-123.2, z=(24.0, 34.0), r=15.0), 'offshore': dict(lat=41.0, lon=-124.7, z=(5.0, 15.0), r=15.0)}


def roy_masks(P):
    out = {}
    for nm, p in ROY_PATCHES.items():
        x0, y0 = S0.to_xy(p['lat'], p['lon']); out[nm] = (np.hypot(P.fx - x0, P.fy - y0) <= p['r']) & (P.fz >= p['z'][0]) & (P.fz <= p['z'][1])
    return out


def changes(I):
    """per station and window: velocity change vs own W0 mean (far: minus CME window rates)"""
    T = pd.read_csv(f'{OUT}/s1_window_velocities.csv'); T = T[T.coverage == 'ok']
    CR = pd.read_csv(f'{OUT}/s1_cme_window_rates.csv'); CR = CR[CR.cme == 'used'].pivot_table(index='k', columns='comp', values='rate')
    W = I['W']; L = W.L_yr.values; ks0 = I['span_k']['W0']; meta = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
    piv = T.pivot_table(index=['set', 'sta', 'k'], columns='comp', values='v'); rows = []
    for (st, s), g in piv.groupby(level=[0, 1]):
        g = g.droplevel([0, 1]); kk = [k for k in ks0 if k in g.index and np.all(np.isfinite(g.loc[k, ['E', 'N']]))]
        if len(kk) < 3 or s not in I['pos']:
            continue
        d = I['dtr'][I['pos'][s]]; ring = 'far' if st == 'far' else ('ring 100-150 km' if 100 < d <= 150 else ('near <= 100 km' if d <= 100 else 'near > 150 km'))
        ref = (g.loc[kk, ['E', 'N']].mul(L[kk], axis=0)).sum() / L[kk].sum()
        cref = (CR.loc[kk, ['E', 'N']].mul(L[kk], axis=0)).sum() / L[kk].sum()
        for k in KS:
            if k in g.index and np.all(np.isfinite(g.loc[k, ['E', 'N']])):
                dv = g.loc[k, ['E', 'N']] - ref
                if st == 'far':
                    dv = dv - (CR.loc[k, ['E', 'N']] - cref)
                rows.append(dict(set=st, group=ring, sta=s, k=k, window=W.label[k], lat=meta.loc[s, 'lat'], lon=meta.loc[s, 'lon'], dtr=d,
                                 n_ref=len(kk), dE=float(dv.E), dN=float(dv.N)))
    return pd.DataFrame(rows)


def fit_far(I, D, mode, tau=None):
    """GLS (diagonal) fit of the far changes: quadratic field per window + one amplitude ('post', 'roy') or none ('field')"""
    gr = I['gr']; F = D[(D.set == 'far') & (D.lat >= FAR_LAT_MIN)].reset_index(drop=True); W = I['W']; L = W.L_yr.values
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))                    # noqa: E731
    F = F[(np.abs(F.dE - F.dE.median()) <= 5 * mad(F.dE)) & (np.abs(F.dN - F.dN.median()) <= 5 * mad(F.dN))].reset_index(drop=True)  # robust cut
    sig = np.array([float(S1.sig_dv(1.0, c, I['table'])) / np.sqrt(2) * np.sqrt(1 + 1 / 5) for c in ('E', 'N')])
    ii = np.array([I['pos'][s] for s in F.sta]); e, n = gr['sta_e'][ii] / 100.0, gr['sta_n'][ii] / 100.0
    y = np.r_[F.dE.values, F.dN.values]; w = np.r_[np.full(len(F), 1 / sig[0]), np.full(len(F), 1 / sig[1])]
    cols, names = [], []
    for k in KS:
        sel = (F.k == k).values.astype(float)
        for c in range(2):
            for nm, base in (('1', np.ones(len(F))), ('e', e), ('n', n), ('ee', e * e), ('en', e * n), ('nn', n * n)):
                v = np.zeros(2 * len(F)); v[c * len(F):(c + 1) * len(F)] = base * sel; cols.append(v); names.append(f'field_k{k}_{"EN"[c]}_{nm}')
    if mode in ('post', 'post_window'):
        Pq = pd.read_csv(f'{OUT}/s0_quake_patterns.csv'); Pq = Pq[Pq.quake == 'q2014'].set_index('sta')
        f = lambda m: np.log1p(np.clip(m - TQ, 0, None) / tau)               # noqa: E731
        r = np.array([(f(W.mjd1[k]) - f(W.mjd0[k])) / L[k] for k in F.k])
        if mode == 'post':
            cols.append(np.r_[Pq.loc[F.sta, 'pe'].values * r, Pq.loc[F.sta, 'pn'].values * r]); names.append('amp')
        else:                                                              # one amplitude per window: is it log-like (constant)?
            for k in KS:
                sel = (F.k == k).values * r
                cols.append(np.r_[Pq.loc[F.sta, 'pe'].values * sel, Pq.loc[F.sta, 'pn'].values * sel]); names.append(f'amp_k{k}')
    elif mode == 'roy':
        P = I['P']; m = roy_masks(P); msk = (m['onshore'] | m['offshore']).astype(np.float32)
        Gv = np.einsum('nkf,f->nk', gr['G_int'][ii][:, :, :, 0], msk).astype(float)
        a0, a1 = map(pd.Timestamp, RAMP)
        ov = np.array([max(0.0, (min(W.t1[k], a1) - max(W.t0[k], a0)).days) / (W.t1[k] - W.t0[k]).days for k in F.k])
        cols.append(np.r_[Gv[:, 0] * ov, Gv[:, 1] * ov]); names.append('amp')
    X = np.array(cols).T; Xw = X * w[:, None]; yw = y * w
    x, *_ = np.linalg.lstsq(Xw, yw, rcond=None); r = yw - Xw @ x; chi2 = float(r @ r); dof = len(y) - X.shape[1]
    C = np.linalg.pinv(Xw.T @ Xw); out = dict(mode=mode, tau=tau, n_data=len(y), n_par=X.shape[1], chi2=chi2, chi2_dof=chi2 / dof)
    if 'amp' in names:
        j = names.index('amp'); out.update(amp=float(x[j]), amp_sig=float(np.sqrt(C[j, j])), amp_sig_scaled=float(np.sqrt(C[j, j] * max(chi2 / dof, 1))))
    for k in KS:
        if f'amp_k{k}' in names:
            j = names.index(f'amp_k{k}'); out[f'amp_k{k}'] = float(x[j]); out[f'amp_k{k}_sig_scaled'] = float(np.sqrt(C[j, j] * max(chi2 / dof, 1)))
    out['n_far_stations'] = int(F.sta.nunique())
    return out


def main():
    I = S5.load(S5.A(False)); D = changes(I); D.to_csv(f'{OUT}/s2014_step0_dv.csv', index=False)
    rows = [fit_far(I, D, 'field')] + [fit_far(I, D, 'post', t) for t in TAUS] + [fit_far(I, D, 'post_window', 100.0)] + [fit_far(I, D, 'roy')]
    Fi = pd.DataFrame(rows); base = Fi[Fi['mode'] == 'field'].chi2.values[0]; Fi['dchi2_vs_field'] = base - Fi.chi2
    Fi['dAIC_vs_field'] = Fi.dchi2_vs_field - 2 * (Fi.n_par - Fi[Fi['mode'] == 'field'].n_par.values[0])
    Fi.to_csv(f'{OUT}/s2014_step0_fits.csv', index=False)
    J = pd.read_csv(f'{OUT}/s5_q2014_joint.csv'); Jn = J[J.variant == 'free'].set_index('tau')
    A = []
    for r in Fi[Fi['mode'] == 'post'].itertuples():  # noqa: E501
        if r.tau in Jn.index:
            an, sn = Jn.loc[r.tau, 'total_amp'], Jn.loc[r.tau, 'd_amp_sig']; z = (r.amp - an) / np.hypot(r.amp_sig_scaled, sn)
            A.append(dict(tau=r.tau, amp_far=r.amp, amp_far_sig_scaled=r.amp_sig_scaled, amp_near_free=an, amp_near_sig=sn, z_far_minus_near=z,
                          dchi2_one_amplitude=z ** 2))
    A = pd.DataFrame(A); A.to_csv(f'{OUT}/s2014_step0_amplitudes.csv', index=False)
    pd.set_option('display.width', 220)
    print('step 0: median velocity change vs own W0 (mm/yr) by group and window:\n' +
          D.groupby(['group', 'k'])[['dE', 'dN']].median().unstack('k').round(2).to_string())
    print(f'far-station fits (stations north of {FAR_LAT_MIN} N; quadratic regional field per window + one amplitude; per-window '
          'amplitudes at tau 100 d; the Roy & Jackson ramp is UNRESOLVED at the far stations, amplitude +- scaled sigma):\n' + Fi.round(3).to_string(index=False))
    print('one M6.8 amplitude for near and far? (near = S5 joint, free amplitude):\n' + A.round(3).to_string(index=False))
    figure(I, D, Fi, A)


def figure(I, D, Fi, A):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(2, 4, height_ratios=[1.3, 1])
    coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    for j, k in enumerate(KS):
        a = fig.add_subplot(gs[0, j]); g = D[D.k == k]
        for _, h in coast.groupby('seg'):
            a.plot(h.lon, h.lat, color='0.4', lw=0.6)
        for grp, col in (('far', '#0072B2'), ('ring 100-150 km', '#D55E00'), ('near <= 100 km', '0.6')):
            h = g[g.group == grp]
            a.quiver(h.lon, h.lat, h.dE.clip(-6, 6), h.dN.clip(-6, 6), color=col, scale=40, width=0.004, label=grp)
        a.plot(-124.2, 40.3, 'r*', ms=10); a.set_aspect(1 / np.cos(np.radians(40))); a.set_xlim(-127, -118.5); a.set_ylim(36.5, 44.5)
        a.set_title(f'k{k}: {I["W"].label[k]}', fontsize=8); a.tick_params(labelsize=6)
        if j == 0:
            a.legend(fontsize=6, loc='lower left'); a.text(-126.8, 43.8, 'clipped at 6 mm/yr\neast (+) = coupling increase (Materna)', fontsize=6)
    a = fig.add_subplot(gs[1, :2]); p = Fi[Fi['mode'] == 'post']
    a.errorbar(p.tau, p.amp, yerr=p.amp_sig_scaled, fmt='o-', label='far stations (quadratic field per window)')
    if len(A):
        a.errorbar(A.tau * 1.05, A.amp_near_free, yerr=A.amp_near_sig, fmt='s-', label='near stations (S5 joint, free)')
    a.set_xscale('log'); a.set_xlabel('M6.8 postseismic decay time tau (d)'); a.set_ylabel('total network amplitude'); a.legend(fontsize=8)
    a.set_title('One M6.8 postseismic amplitude for near and far?', fontsize=9)
    a = fig.add_subplot(gs[1, 2:]); Fb = Fi[Fi['mode'] != 'post_window']
    a.bar(range(len(Fb)), Fb.dchi2_vs_field, color=['0.6'] + ['#0072B2'] * (len(Fb) - 2) + ['#D55E00'])
    a.set_xticks(range(len(Fb))); a.set_xticklabels([m if m != 'post' else f'post tau {t:g}' for m, t in zip(Fb['mode'], Fb.tau)], rotation=30, fontsize=7)
    a.set_ylabel('chi2 improvement over the regional field alone')
    a.set_title('Far stations: M6.8 postseismic vs Roy & Jackson ramp (the ramp is unresolved there)', fontsize=9)
    fig.suptitle('2014-15 step 0: far-station and 100-150 km ring velocity changes vs W0 (2013-2017)', fontsize=11)
    fig.tight_layout(); fig.savefig(f'{FIG}/ffslip_2014_step0.png', dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()

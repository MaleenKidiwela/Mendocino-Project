#!/usr/bin/env python3
"""S5 post-processing after the review of the real results (2026-12-03): annotate the existing production tables and redraw the
figures without re-running the history inversions (except one main solve to recover the 0-2-month slip-rate field for the map).
- s5_*.csv: 'reference' column; s5_history.csv: season-corrected k16 (value minus the mean of the quiet same-season windows of
  the identical inversion, sigma combined), k6 note 'trades off with the M6.8 postseismic', z scaled by the rms z of the real
  quiet windows (sci_ffslip_s5_history.annotate).
- figures/ffslip_s5_timeseries.png redrawn (W0 label, season-corrected k16, k6 shading).
- figures/ffslip_s5_summary.png: (a) north / south interface slip-rate change 2008-2024 (W0 reference) with 1-sigma bands, the
  season-corrected 0-2-month value and the 2014-15 window shaded; (b) map of the 0-2-month slip-rate change with stations,
  coast, Ferndale trace and the outline of Shelly's afterslip model; (c) along-strike station velocity change in the 0-2 months
  vs distance from the trace (model-free).
Usage: nice -n 10 python -I scripts/sci_ffslip_s5_post.py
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
import sci_ffslip_s2_resolution as S2                                    # noqa: E402
import sci_ffslip_s3_state as S3                                         # noqa: E402
import sci_ffslip_s5_history as S5                                       # noqa: E402

OUT = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'


def main():
    I = S5.load(S5.A(False)); S5.CTX['I'] = I
    R = pd.read_csv(f'{OUT}/s5_history.csv'); SN = pd.read_csv(f'{OUT}/s5_season_null.csv')
    QZ = S5.quiet_rms_z(I, R); R = S5.annotate(R, SN, QZ, 'W0'); R.to_csv(f'{OUT}/s5_history.csv', index=False)
    for f in ('s5_time_smoothing', 's5_windowed_vs_smoothed', 's5_triangles', 's5_station_changes', 's5_tests', 's5_blocks',
              's5_season_null', 's5_shift6_history', 's5_variants'):
        fn = f'{OUT}/{f}.csv'
        if os.path.exists(fn):
            D = pd.read_csv(fn)
            if 'reference' not in D:
                D['reference'] = np.where(D.variant.str.startswith('reference secular'), 'secular', 'W0') if 'variant' in D else 'W0'
                D.to_csv(fn, index=False)
    K = pd.read_csv(f'{OUT}/s5_time_smoothing.csv'); SH = pd.read_csv(f'{OUT}/s5_shift6_history.csv')
    W6 = pd.read_csv(f'{OUT}/variant_shift6/s1_windows.csv', parse_dates=['t0', 't1'])
    S5.fig_timeseries(I, R, K, f'{FIG}/ffslip_s5_timeseries.png', SH, dict(W=W6))
    # one main solve (W0, tau 300, 100 km) for the 0-2-month field; and the model-free station changes out to 150 km
    wins, data, aux = S5.build(I, S5.TAU_MAIN, 'W0'); X, gn, gp = S5.nuisance(I, wins, S5.TAU_MAIN, aux['wref']); S5.CTX['X'] = X
    B, sol, _ = S5.solve(I, wins, data, X, gp, cross=aux['cross'], ref='W0')
    np.savez_compressed(f'{OUT}/s5_fields.npz', **{f'm{k}': sol['m'][k] for k in range(len(wins))}, g=sol['g'],
                        epoch=np.array([w['epoch'] for w in wins]), reference='W0')
    S5.COV_CACHE.clear(); w150, d150, _ = S5.build(I, S5.TAU_MAIN, 'W0', radius=150.0)
    k = 16; w = w150[k]; U3 = np.r_[S0.U, 0.0]
    st = pd.DataFrame(dict(sta=w['sta'], dtr=[I['dtr'][i] for i in w['sta_idx']], along=d150[k] @ U3,
                           sig=[float(np.sqrt(U3 @ w['cov_full'][3 * j:3 * j + 3, 3 * j:3 * j + 3] @ U3)) for j in range(len(w['sta']))]))
    st['ring'] = pd.cut(st.dtr, [0, 30, 100, 125, 150], labels=['<=30 km', '30-100 km', '100-125 km', '125-150 km'])
    st.to_csv(f'{OUT}/s5_k16_station_along.csv', index=False)
    print('k16 along-strike station velocity change vs W0 (median by distance from the trace, mm/yr):\n' +
          st.groupby('ring', observed=True).along.agg(['median', 'count']).round(2).to_string())
    print('season-corrected k16:\n' + R[R.k == 16][['surface', 'value', 'sig', 'season_corrected_value', 'season_corrected_sig']].dropna().round(2).to_string(index=False))
    print('rms z of the real quiet windows:\n' + QZ.round(2).to_string())
    summary_figure(I, R, wins, sol, st)


def summary_figure(I, R, wins, sol, st):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W = I['W']; fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.15, 1])
    a = fig.add_subplot(gs[0, :])
    for surf, col, lab in (('b_near', '#0072B2', 'north interface (b, onshore near-fault)'), ('c_near', '#D55E00', 'south interface (c, onshore near-fault)')):
        g = R[R.surface == surf].sort_values('k')
        for i, r in enumerate(g.itertuples()):
            a.fill_between([W.t0[r.k], W.t1[r.k]], r.value - r.sig, r.value + r.sig, color=col, alpha=0.18, lw=0)
            a.plot([W.t0[r.k], W.t1[r.k]], [r.value, r.value], color=col, lw=2, label=lab if i == 0 else None)
        h = g[(g.k == 16)]
        if 'season_corrected_value' in g and h.season_corrected_value.notna().any():
            r = h.iloc[0]; mid = W.t0[16] + (W.t1[16] - W.t0[16]) / 2
            a.errorbar(mid, r.season_corrected_value, yerr=r.season_corrected_sig, fmt='D', color=col, mec='k', ms=7,
                       label=f'{surf}: 0-2 months, season-corrected')
    a.axvspan(W.t0[6], W.t1[6], color='0.88', zorder=0); a.text(W.t0[6], a.get_ylim()[1] * 0.85, ' 2014-15: trades off with\n the M6.8 postseismic', fontsize=8)
    for d, nm in S5.EVENTS.items():
        a.axvline(pd.Timestamp(d), color='0.55', lw=0.7, ls='--'); a.text(pd.Timestamp(d), a.get_ylim()[0], nm, fontsize=6, rotation=90, va='bottom')
    a.axhline(0, color='0.5', lw=0.6); a.set_ylabel('slip-rate change (mm/yr)\n+ forward = less coupling'); a.legend(fontsize=7, ncol=2, loc='upper left')
    a.set_title('(a) Interface slip-rate change relative to 2008-06..2013-06 (W0), 1-sigma bands', fontsize=10, loc='left')
    b = fig.add_subplot(gs[1, 0]); P2 = I['Ps'][2]; c1 = P2.c1_fine(sol['m'][16]); vmax = np.percentile(np.abs(c1[~P2.f_off]), 99)
    im = b.scatter(P2.fx, P2.fy, c=np.where(P2.f_off, np.nan, c1), s=1.5, cmap='RdBu_r', vmin=-vmax, vmax=vmax, rasterized=True)
    for cx, cy in S3.coast_xy():
        b.plot(cx, cy, color='0.3', lw=0.7)
    sh = S2.shelly_on_mesh(P2); b.tricontour(P2.fx, P2.fy, sh, levels=[0.25 * sh.max()], colors='k', linewidths=1.2, linestyles='--')
    b.plot([], [], 'k--', label="Shelly et al. afterslip (25 % of peak)"); b.plot([S0.FX0, S0.FX1], [0, 0], color='#E69F00', lw=3, label='Ferndale trace')
    w = wins[16]; b.plot(I['gr']['sta_x'][w['sta_idx']], I['gr']['sta_y'][w['sta_idx']], 'k^', ms=4, mfc='w', label='GNSS stations')
    b.set_xlim(-40, 100); b.set_ylim(-80, 60); b.set_aspect('equal'); b.set_xlabel('x along strike (km)'); b.set_ylabel('y (km, + NNW)')
    fig.colorbar(im, ax=b, shrink=0.8, label='slip-rate change, 0-2 months after the M6.4 (mm/yr)'); b.legend(fontsize=7, loc='lower left')
    b.set_title('(b) 0-2 months after the M6.4: interface slip-rate change (offshore blank)', fontsize=10, loc='left')
    c = fig.add_subplot(gs[1, 1]); c.errorbar(st.dtr, st.along, yerr=st.sig, fmt='o', color='0.4', ms=4, lw=0.6, alpha=0.8)
    for (lo, hi), grp in zip(((0, 30), (30, 100), (100, 125), (125, 150)), st.groupby('ring', observed=False)):
        g = grp[1]
        if len(g):
            c.plot([lo, hi], [g.along.median()] * 2, 'r-', lw=2.5); c.text(lo + 2, g.along.median() + 1.5, f'{g.along.median():+.1f}', color='r', fontsize=8)
    c.axhline(0, color='0.5', lw=0.6); c.axvline(100, color='0.6', ls=':', lw=0.8); c.set_xlabel('distance from the Ferndale trace (km)')
    c.set_ylabel('along-strike velocity change vs W0 (mm/yr; + = ENE)'); c.set_title('(c) Station velocity change, 0-2 months (model-free; red: medians)', fontsize=10, loc='left')
    fig.suptitle('Ferndale slow-slip history 2008-2024: south-interface transient after the 2022 M6.4', fontsize=12)
    fig.tight_layout(); fig.savefig(f'{FIG}/ffslip_s5_summary.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    main()

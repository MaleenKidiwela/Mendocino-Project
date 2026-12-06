#!/usr/bin/env python
"""(2026-12-03, user: 'roy was able to get changes in the interface slip rate over time, so why cant we') FIRST LOOK, not reviewed.
GNSS velocity change at the Roy & Jackson (2026 GRL) dates, for each assumed postseismic decay time (tau) of the distant quakes.
Message: the 2014 and 2016 changes depend on tau (they coincide with the offshore M6.8 / M6.6 and their postseismic drift);
the 2022 change does not.
Rows = R&J dates, columns = tau 10, 30, 100, 300 d. Arrows = horizontal dV (velocity in the R&J segment after minus before), black if
> 2.5 sigma (sig_emp incl. station factor). Right column: dV E at selected stations vs tau.
Input data/sci/ferndale_slip/s1_rj_dv.csv (scripts/sci_ffslip_s1_velocities.py, tau-resolved, 2026-12-03 rerun).
Output figures/ffslip_rj_bytau.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
D = f'{R0}/data/sci/ferndale_slip'
RJ = pd.read_csv(f'{D}/s1_rj_dv.csv')
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
G = np.load(f'{D}/s0_geometry.npz')                     # own S0 output, numeric arrays only
la0, lo0, KX, KY, Oe, On = G['frame'][:6]
fa = G['fa_tris'] / 1000.0                              # e, n, z (m -> km), NOT rotated frame
flon, flat = (fa[..., 0] + Oe) / KX + lo0, (fa[..., 1] + On) / KY + la0
co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
DATES = [('2014-03-10', 'Mar 2014 (offshore M6.8)'), ('2016-12-08', 'Dec 2016 (offshore M6.6)'), ('2022-12-20', 'Dec 2022 (Ferndale M6.4)')]
TAUS = [10.0, 30.0, 100.0, 300.0]
PICK = {'P161': '#d95f02', 'P159': '#1b9e77', 'P160': '#7570b3', 'P168': '#e7298a', 'P158': '#66a61e'}
XL, YL = (-124.5, -123.45), (40.1, 41.0)
fig = plt.figure(figsize=(22, 14.5))
gs = fig.add_gridspec(len(DATES), len(TAUS) + 1, width_ratios=[1] * len(TAUS) + [1.15], hspace=0.22, wspace=0.12)
for i, (d, lab) in enumerate(DATES):
    for j, tau in enumerate(TAUS):
        ax = fig.add_subplot(gs[i, j])
        for _, g in co.groupby('seg'):
            ax.plot(g.lon, g.lat, color='0.35', lw=0.7)
        for a, b in zip(flon, flat):
            ax.plot(np.r_[a, a[0]], np.r_[b, b[0]], color='#d6604d', lw=1.3, alpha=0.6)
        R = RJ[(RJ.date == d) & (RJ.tau_d == tau)].set_index('sta')
        R = R[R.index.isin(S.index)]
        z = np.maximum(np.abs(R.dV_E) / R.sig_emp_E, np.abs(R.dV_N) / R.sig_emp_N)
        lon, lat = S.loc[R.index, 'lon'].values, S.loc[R.index, 'lat'].values
        ax.scatter(lon, lat, s=10, color='0.3', zorder=3)
        for sig, col in ((False, '0.65'), (True, 'k')):
            m = (z > 2.5).values == sig
            ax.quiver(lon[m], lat[m], R.dV_E.values[m], R.dV_N.values[m], angles='xy', scale_units='xy', scale=25, width=0.007,
                      color=col, zorder=4)
        for s, c in PICK.items():
            if s in R.index:
                ax.annotate(s, (S.loc[s, 'lon'], S.loc[s, 'lat']), xytext=(3, -9), textcoords='offset points', fontsize=7.5, color=c,
                            fontweight='bold')
        ax.quiver(-124.45, 40.93, 3, 0, angles='xy', scale_units='xy', scale=25, width=0.007, color='k')
        ax.text(-124.45, 40.955, '3 mm/yr', fontsize=8)
        ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1 / np.cos(np.radians(40.55))); ax.tick_params(labelsize=7)   # noqa: E702
        if i == 0:
            ax.set_title(f'decay time {tau:g} d', fontsize=12, fontweight='bold')
        if j == 0:
            ax.set_ylabel(lab, fontsize=11.5, fontweight='bold')
        ax.text(0.98, 0.02, f'{int((z > 2.5).sum())} of {len(z)} > 2.5 sigma', transform=ax.transAxes, ha='right', fontsize=8.5)
    ax = fig.add_subplot(gs[i, -1])
    for s, c in PICK.items():
        g = RJ[(RJ.date == d) & (RJ.sta == s)].sort_values('tau_d')
        if len(g):
            ax.errorbar(g.tau_d * (1 + 0.04 * list(PICK).index(s)), g.dV_E, yerr=g.sig_emp_E, fmt='-o', ms=4, color=c, lw=1.3,
                        capsize=0, label=s)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xscale('log'); ax.set_xticks(TAUS); ax.set_xticklabels([f'{t:g}' for t in TAUS])     # noqa: E702
    ax.set_ylabel('east velocity change (mm/yr)')
    ax.set_ylim(-6, 6)
    ax.grid(color='0.92')
    if i == 0:
        ax.set_title('East change at 5 stations vs decay time', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8.5, ncol=3, loc='lower left')
    if i == len(DATES) - 1:
        ax.set_xlabel('assumed postseismic decay time of the distant quakes (days)')
fig.suptitle('Velocity change at the Roy & Jackson dates depends on the assumed postseismic decay time in 2014 and 2016, not in 2022\n'
             '(arrows: velocity after minus before; black > 2.5 sigma, grey within noise; red line: 2022 Ferndale fault)',
             fontsize=14, fontweight='bold', y=0.955)
fig.savefig(f'{R0}/figures/ffslip_rj_bytau.png', dpi=130, bbox_inches='tight')
for d, _ in DATES:
    P = RJ[RJ.date == d].pivot_table(index='sta', columns='tau_d', values='dV_E')
    print(d, 'E dV, median over stations of (max - min over tau): %.2f mm/yr; P161: ' % (P.max(1) - P.min(1)).median()
          + ', '.join(f'{t:g} d {P.loc["P161", t]:+.2f}' for t in TAUS))

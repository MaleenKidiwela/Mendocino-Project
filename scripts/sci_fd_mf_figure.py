#!/usr/bin/env python3
"""Ferndale fault-wide template-matching catalogue: overview figure (plans/ferndale_fault_mf_plan.md outputs).
  a  time vs along-fault x of the unflagged fault detections (colour = depth), M >= 5.5 earthquakes within 100 km marked
  b  template footprint along the fault (x vs depth, true scale): templates pre / post M6.4 epoch, guard templates
     outside the box; grey = fault detections (relative locations)
  c  fixed stations with data per day (30-day mean)
  d  annual HIGH-tier rates per cluster (sci_fd_mf_rates.py) for the pre- and post-M6.4 template groups (review A6)
  e  completeness per year (M50 / M90 from held-out injections inside the template footprint)
Output: figures/ferndale_mf_overview.png
Usage: python -I scripts/sci_fd_mf_figure.py --tag prod [--null null_shift] [--inj injections]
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
import sci_fd_mf_post as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='prod')
    ap.add_argument('--null', default='null_shift')
    ap.add_argument('--inj', default='injections')
    ap.add_argument('--out', default=f'{C.FIG}/ferndale_mf_overview.png')
    a = ap.parse_args()
    D = pd.read_csv(f'{C.OUT}/{a.tag}_catalog.csv', parse_dates=['time'])
    tp = pickle.load(open(f'{C.BASE}/templates_final.pkl', 'rb'))
    TI = pd.DataFrame([{k: v for k, v in T.items() if k != 'windows'} for T in tp])
    F = D[D.fault & ~D.flagged & D.tier.isin(['HIGH', 'MEDIUM'])].copy()
    r = P.regional()
    dist = np.hypot((r.longitude + 124.2) * 84.5, (r.latitude - 40.55) * 111.2)
    big = r[(r.mag >= 5.5) & (dist <= 100)]
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 1], hspace=0.35, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    sc = ax.scatter(F.time, F.x, c=F.z, s=1.5, cmap='viridis_r', vmin=0, vmax=35, rasterized=True)
    for t, m in zip(big.t, big.mag):
        ax.axvline(t, color='r', lw=0.6, alpha=0.6)
        ax.text(t, 51, f'M{m:.1f}', color='r', fontsize=7, rotation=90, va='bottom')
    ax.set_ylim(-15, 50)
    ax.set_ylabel('along-fault x (km)')
    ax.set_title(f'(a) {len(F):,} unflagged HIGH + MEDIUM fault detections, 2014-2026 (K = 9.5 x MAD); colour = depth (km)',
                 fontsize=9, loc='left')
    plt.colorbar(sc, ax=ax, pad=0.01, fraction=0.02)
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(F.x, F.z, s=0.5, c='0.7', rasterized=True, label='detections')
    for g, mk, col in (('pre', 'o', 'tab:blue'), ('post', 's', 'tab:orange')):
        t = TI[(TI.group == 'box') & (TI.epoch == g)]
        ax.scatter(t.x, t.z, s=10, marker=mk, facecolor='none', edgecolor=col, lw=0.8, label=f'templates {g} M6.4 ({len(t)})')
    t = TI[TI.group == 'guard']
    ax.scatter(t.x, t.z, s=10, marker='^', c='k', label=f'guard templates ({len(t)})')
    ax.set_xlim(-25, 60)
    ax.set_ylim(40, 0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (km)')
    ax.set_ylabel('depth (km)')
    ax.legend(fontsize=6, loc='lower left')
    ax.set_title('(b) template footprint (true scale)', fontsize=9, loc='left')
    ax = fig.add_subplot(gs[1, 1])
    A = pd.read_csv(f'{C.OUT}/availability_daily.csv', index_col=0, parse_dates=True)
    nst = (A >= 0.5).sum(axis=1)
    ax.plot(nst.index, nst.rolling(30, center=True).mean(), c='k', lw=1)
    ax.axhline(10, ls=':', c='0.5')
    ax.set_ylabel('fixed stations with data (30-day mean)')
    ax.set_ylim(5, 13.5)
    ax.set_title('(c) station count; days with < 10 stations are flagged (2025-26)', fontsize=9, loc='left')
    ax = fig.add_subplot(gs[2, 0])
    RC = pd.read_csv(f'{C.OUT}/rates_cluster_year.csv')
    cols = {'fortuna': '#009E73', 'interseismic': '#0072B2', 'm64_rupture': '#D55E00', 'east_end': '#CC79A7',
            'above_interface': '#E69F00'}
    for cl, col in cols.items():
        for ep, ls in (('pre', '-'), ('post', '--')):
            g = RC[(RC.cluster == cl) & (RC.template_group == ep)]
            ax.plot(g.year + 0.5, g.m10_per_100_usable_days + 0.1, ls, c=col, lw=1.2, marker='o', ms=2.5,
                    label=f'{cl} ({ep}-M6.4 templates)' if ep == 'pre' else None)
    ax.plot([], [], 'k-', label='pre-M6.4 templates')
    ax.plot([], [], 'k--', label='post-M6.4 templates')
    for t in big.t:
        ax.axvline(t.year + t.dayofyear / 365.25, color='r', lw=0.5, alpha=0.5)
    ax.set_yscale('log')
    ax.set_ylabel('M >= 1.0 detections (all tiers) / 100 usable days (+0.1)')
    ax.legend(fontsize=6, ncol=2)
    ax.set_title('(d) annual M >= 1.0 rates per cluster, by template group (review A6)', fontsize=9, loc='left')
    ax = fig.add_subplot(gs[2, 1])
    cr = pd.read_csv(f'{C.OUT}/completeness_regime.csv')
    cy = cr[cr.regime.str.startswith('year')].copy()
    cy['year'] = cy.regime.str[5:].astype(int)
    ax.plot(cy.year + 0.5, cy.M50, 'o-', label='M50 (held-out injections, < 0.5 km from a template)')
    ax.plot(cy.year + 0.5, cy.M90, 's-', label='M90')
    mc = pd.read_csv(f'{C.OUT}/mc_regime_tier.csv')
    ax.set_ylabel('magnitude')
    ax.legend(fontsize=6, loc='upper left')
    for rg, ls_ in (('>=12', ':'), ('10-11', '-.')):
        r_ = cr[(cr.regime == rg) & ~cr.aftershock_day]
        if len(r_):
            ax.axhline(r_.M90.iloc[0], ls=ls_, c='0.4', lw=0.8, label=f'M90, usable days with {rg} stations')
    ax.legend(fontsize=6, loc='upper left')
    ax.set_title('(e) completeness inside the template footprint; 2025-26 years include flagged <= 9-station days',
                 fontsize=8, loc='left')
    fig.savefig(a.out, dpi=130, bbox_inches='tight')
    C.log('saved', a.out)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Figure for the Fortuna 2014 tremor / LFE / VLFE search -> figures/fortuna2014_tremor_lfe_vlfe.png
One message (code review fix 11): near the Ferndale fault no tremor, LFE or VLFE was found before, during or after the
2014 Fortuna swarm - every near-fault detection is an earthquake - and these are the detection limits.
(a) time line: weekly matched-filter detections at the swarm location (the swarm, incl. its uncatalogued start from
    27 Jan 2014), near-fault tremor-like STA/LTA candidates and envelope-CC windows (all earthquakes or glitches on the
    record sections);
(b) synthetic tremor recovery on the fault (pooled over periods and sources, 2-40 min; and 6-h injections) with the
    logistic fit;
(c) LFE search: residual frequency index of catalogued events (near the fault in colour), low-FI threshold;
(d) VLFE search: weekly unmasked LP matched-filter detections (flat), with the injection recovery in the title.
Usage: python -I scripts/sci_fortuna_tremor_fig.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

RED, GREY, PURP = '#d62728', '#7f7f7f', '#6a3d9a'


def shade(ax, text=False):
    ax.axvspan(C.PRESWARM, C.SWARM[0], color=PURP, alpha=0.05, lw=0)
    ax.axvspan(*C.SWARM, color=PURP, alpha=0.11, lw=0)
    for t in (C.M68, C.M57):
        ax.axvline(t, color='r', lw=0.8, ls='--')
    ax.set_xlim(C.T0, C.T1)
    if text:
        y = ax.get_ylim()[1]
        ax.text(C.PRESWARM, y * 0.97, 'uncatalogued\nstart', fontsize=7, va='top', color=PURP)
        ax.text(C.SWARM[0] + pd.Timedelta(days=30), y * 0.97, 'Fortuna swarm (catalogued)', fontsize=7, va='top', color=PURP)
        ax.text(C.M68, y * 0.55, ' M6.8', fontsize=7, color='r')
        ax.text(C.M57, y * 0.55, ' M5.7', fontsize=7, color='r', ha='right')


def main():
    S = json.load(open(f'{C.OUT}/summary.json'))
    TH = json.load(open(f'{C.OUT}/calib_thresholds.json'))
    P = pd.read_csv(f'{C.OUT}/calib_recovery_per_injection.csv')
    W = pd.read_csv(f'{C.OUT}/swarm_onset_weekly.csv', parse_dates=['week_start'])
    cn = pd.read_csv(f'{C.OUT}/candidates_near_fault.csv', parse_dates=['t0'])
    wc = pd.read_csv(f'{C.OUT}/wc_windows_classified.csv.gz', parse_dates=['t0'])
    wc = wc[~wc.masked & wc.located & wc.near]
    fi = pd.read_csv(f'{C.OUT}/fi_events.csv', parse_dates=['t'])
    vd = pd.read_csv(f'{C.OUT}/vlfe_detections.csv', parse_dates=['time'])
    vs = json.load(open(f'{C.OUT}/vlfe_summary.json'))
    vr = pd.read_csv(f'{C.OUT}/vlfe_injections_realistic.csv') if os.path.exists(f'{C.OUT}/vlfe_injections_realistic.csv') else None

    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1], hspace=0.45, wspace=0.3)
    # (a)
    ax = fig.add_subplot(gs[0, :])
    ax.bar(W.week_start + pd.Timedelta(days=3.5), W.mf_all, width=6, color='0.75',
           label='matched-filter earthquakes at the swarm location (per week)')
    ax.set_ylabel('earthquakes per week')
    ax2 = ax.twinx()
    ax2.plot(wc.t0, np.full(len(wc), 1.0), '|', color='k', ms=10, label=f'envelope-CC windows located near the fault ({len(wc)})')
    vis = pd.read_csv(f'{C.OUT}/candidates_near_fault_visual.csv', parse_dates=['t0'])
    west = set(vis[vis.blind_check == 'tremor-like'].t0)
    w_ = cn.t0.isin(west)
    ax2.plot(cn[~w_].t0, np.full((~w_).sum(), 2.0), 'v', color=RED, ms=7, label=f'STA/LTA candidates near the fault: earthquakes ({(~w_).sum()})')
    ax2.plot(cn[w_].t0, np.full(w_.sum(), 2.0), 'v', mfc='none', color=RED, ms=9,
             label=f'... emergent, tremor-like but arriving from the west, not from the fault ({w_.sum()})')
    ax2.set_ylim(0, 3.2)
    ax2.set_yticks([1, 2])
    ax2.set_yticklabels(['env-CC', 'STA/LTA'], fontsize=8)
    shade(ax, text=True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc='upper right')
    ax.set_title('(a) No tremor from the Ferndale fault in any period: the near-fault detections are earthquakes (record sections: '
                 'all STA/LTA candidates, 60 env-CC windows)', loc='left', fontsize=9)
    # (b)
    ax = fig.add_subplot(gs[1, 0])
    sr = P[(P.run == 'short') & ~P.masked_any & (P.dur < 21600)].groupby('A0').rec.mean()
    ax.semilogx(sr.index, sr.values, 'o', color='k', label='2-40 min, short-LTA run')
    e = P[(P.run == 'either') & ~P.masked_any & (P.dur < 21600)].groupby('A0').rec.mean()
    ax.semilogx(e.index, e.values, 's', mfc='none', color='k', label='2-40 min, either LTA run')
    lg = P[(P.run == 'either') & (P.dur >= 21600)].groupby('A0').rec.mean()
    ax.semilogx(lg.index, lg.values, '^', color=RED, label='6-h injections, either run')
    pr = TH['pooled_short']
    aa = np.geomspace(5, 200, 100)
    b1 = np.log(3) / np.log10(pr['A75'] / pr['A50'])
    ax.semilogx(aa, 1 / (1 + np.exp(-b1 * np.log10(aa / pr['A50']))), '-', color='k', lw=0.8)
    ax.axvspan(*pr['A50_ci68'], color='k', alpha=0.1)
    ax.set_xlabel('synthetic tremor strength A0 (nm/s RMS at 20 km)')
    ax.set_ylabel('fraction recovered near the fault')
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=6.5, loc='upper left')
    ax.set_title(f"(b) tremor detection: 50 % at {pr['A50']:.0f} nm/s", loc='left', fontsize=9)
    # (c)
    ax = fig.add_subplot(gs[1, 1:])
    q = fi[fi.nsta >= 3]
    ax.scatter(q[~q.near_fault].t, q[~q.near_fault].FI_res, s=4, c=GREY, alpha=0.5, label='catalogued events <= 100 km')
    ax.scatter(q[q.near_fault].t, q[q.near_fault].FI_res, s=9, c=RED, label='near the fault')
    lo = q[q.low_FI]
    ax.scatter(lo.t, lo.FI_res, s=40, facecolor='none', edgecolor='b', label=f'low-FI ({len(lo)}; near-fault ones = swarm earthquakes)')
    ax.axhline(-0.5, color='b', lw=0.8, ls='--')
    shade(ax)
    ax.set_ylabel('residual frequency index')
    ax.legend(fontsize=7, loc='lower left')
    ax.set_title('(c) LFE search: no population of low-frequency events (swarm events are 0.25 lower as a group)', loc='left', fontsize=9)
    # (d)
    ax = fig.add_subplot(gs[2, :])
    m = ~vd.masked_any
    wk = pd.Series(1, index=vd[m].time).resample('W').sum()
    ax.bar(wk.index, wk.values, width=6, color='0.5', label='unmasked LP (0.02-0.05 Hz) matched-filter detections per week')
    shade(ax)
    rate = ', '.join(f"{p} {vs[p]['per_day']:.2f}" for p in C.PERIODS if p in vs)
    rr = ''
    if vr is not None and len(vr):
        r = vr.groupby('Mw').detected.mean()
        rr = '; off-grid injections recovered: ' + ', '.join(f'Mw {k:.1f} {v:.0%}' for k, v in r.items())
    ax.set_ylabel('per week')
    ax.legend(fontsize=7, loc='upper right')
    ax.set_title(f'(d) VLFE search, 7 broadband stations: flat rate per day ({rate}), random polarity\n'
                 f'{rr[2:]}; real M~4 within 45 km: 4 of 4 detected', loc='left', fontsize=8.5)
    fig.savefig(f'{C.FIG}/fortuna2014_tremor_lfe_vlfe.png', dpi=130, bbox_inches='tight')
    C.log('saved figure')


if __name__ == '__main__':
    main()

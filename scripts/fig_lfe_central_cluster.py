#!/usr/bin/env python
"""(2026-12-02, user: 'make a zoom in of the central cluster') Zoom of panel (e) of poster/lfe_dvv_separation*: the central group of
LFE families (Shelly locations from source_terms.csv), coloured by the trend of their deep (family) term / its error (red = slowing),
labelled with family number and trend/error. (a) map, (b) east-west depth section, true scale.
Data data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/source_terms.csv. Output poster/lfe_central_cluster.{pdf,png}."""
import sys
import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

PF.style()
T = pd.read_csv(f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/source_terms.csv', dtype={'fam': str})
T['z'] = T.trend / T.trend_err
BOX = (-123.645, -123.585, 40.058, 40.078)
C = T[T.lon.between(*BOX[:2]) & T.lat.between(*BOX[2:])].copy()
print(len(C), 'families in the central cluster:', list(C.fam))
kx = 111.195 * np.cos(np.radians(40.07))
C['x'] = (C.lon - C.lon.mean()) * kx; C['y'] = (C.lat - C.lat.mean()) * 111.195   # noqa: E702  km


def _unused_spread(px, py, r):
    """label offsets: points closer than r share a ring of labels around their centre"""
    off = np.zeros((len(px), 2)); done = np.zeros(len(px), bool)                     # noqa: E702
    for i in range(len(px)):
        if done[i]:
            continue
        g = np.flatnonzero(~done & (np.hypot(px - px[i], py - py[i]) < r))
        done[g] = True
        for k, j in enumerate(g):
            a = 2 * np.pi * k / len(g) + 0.4
            off[j] = (np.cos(a), np.sin(a)) if len(g) > 1 else (0.7, 0.7)
    return off


cmap = plt.get_cmap('RdBu'); norm = plt.Normalize(-3, 3)                              # noqa: E702
fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 11.5), gridspec_kw=dict(hspace=0.55))
for ax, X, Y, ttl, yl, inv in ((a1, C.x, C.y, '(a) Map', 'north (km)', False),
                               (a2, C.x, C.depth, '(b) East-west depth section (true scale)', 'depth (km)', True)):
    ax.scatter(X, Y, c=C.z, cmap=cmap, norm=norm, marker='*', s=520, edgecolor=PF.INK, lw=0.9, zorder=4)
    o = np.argsort(X.values)
    lo, hi = Y.min(), Y.max(); pad = 0.6
    lx = np.linspace(X.min() - 0.2, X.max() + 0.2, len(o))
    for k, j in enumerate(o):
        top = (k % 2 == 0)
        ly = (lo - pad if inv else hi + pad) if top else (hi + pad if inv else lo - pad)
        ax.annotate(f'{C.fam.values[j]}\n({C.z.values[j]:+.1f})', (X.values[j], Y.values[j]), xytext=(lx[k], ly), textcoords='data',
                    ha='center', va='center', fontsize=11.5, color='#b2182b' if C.z.values[j] <= -2 else '#2166ac' if C.z.values[j] >= 2 else PF.INK,
                    fontweight='bold' if abs(C.z.values[j]) >= 2 else 'normal',
                    arrowprops=dict(arrowstyle='-', color='0.6', lw=0.7, shrinkA=6, shrinkB=10), zorder=5)
    ax.set_xlim(X.min() - 0.6, X.max() + 0.6)
    ax.set_ylim((hi + pad + 0.25, lo - pad - 0.25) if inv else (lo - pad - 0.25, hi + pad + 0.25))
    ax.set_aspect('equal')
    ax.set_title(ttl, loc='left', fontsize=16, fontweight='bold', pad=8)
    ax.set_xlabel('east (km, from the cluster centre)'); ax.set_ylabel(yl)              # noqa: E702
    ax.grid(color='#eeeeee')
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=[a1, a2], orientation='horizontal', fraction=0.04, pad=0.09,
                  aspect=40, extend='both', shrink=0.6)
cb.set_label('trend of the deep (family) term / its error   (red = slowing);  label = family (trend/error), bold = beyond 2', fontsize=13)
fig.suptitle(f'Central LFE cluster: {len(C)} families ({C.lat.mean():.3f}° N, {-C.lon.mean():.3f}° W, depth {C.depth.min():.1f}-{C.depth.max():.1f} km)',
             fontsize=18, fontweight='bold', y=0.97)
PF.save(fig, 'lfe_central_cluster')
print(C[['fam', 'x', 'y', 'depth', 'z']].round(2).sort_values('x').to_string(index=False))

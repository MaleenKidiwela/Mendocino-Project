#!/usr/bin/env python
"""(2026-12-03) S1 window velocities as small-multiple maps: velocity CHANGE in each window relative to the mean of the 5 yearly windows
2016-06-20 .. 2021-06-20 (quiet reference before the 2021 Petrolia doublet). FIRST LOOK of S1 output, not reviewed.
Arrows = horizontal dv (black if |dv| > 2.5 sigma in E or N, grey otherwise); circles = vertical dv (colour).
sigma = sqrt(sig_v(window)^2 + sig_v(ref)^2 / n_ref)  (sig_v = empirical noise from s1_noise_table, x station factor).
Input data/sci/ferndale_slip/s1_window_velocities.csv (scripts/sci_ffslip_s1_velocities.py), s0_geometry.npz (Ferndale fault 'a').
Output figures/ffslip_s1_maps.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
D = f'{R0}/data/sci/ferndale_slip'
T = pd.read_csv(f'{D}/s1_window_velocities.csv')
T = T[(T.set == 'near')].copy()
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
G = np.load(f'{D}/s0_geometry.npz')                 # our own S0 output; numeric arrays only (no pickle)
REF = ('2016-06-20', '2021-06-20')
SHOW = [('2019-06-20', '2020-06-20', 'Quiet year 2019-20\n(for comparison)'),
        ('2021-06-20', '2021-12-20', 'Jun-Dec 2021'),
        ('2021-12-20', '2022-06-20', 'Dec 2021-Jun 2022\n(after Petrolia M6.2)'),
        ('2022-06-20', '2022-12-20', 'Jun-Dec 2022\n(before M6.4)'),
        ('2022-12-20', '2023-02-20', '0-2 months after M6.4\n(not robust)'),
        ('2023-02-20', '2023-12-20', '2-12 months after M6.4'),
        ('2023-12-20', '2024-12-05', 'Dec 2023-Dec 2024\n(before M7.0)')]
ok = T.coverage.ne('no_data') & T.v.notna()
T = T[ok]
ref = T[(T.t0 >= REF[0]) & (T.t1 <= REF[1])].groupby(['sta', 'comp']).agg(v=('v', 'mean'), s=('sig_v', 'mean'), n=('v', 'size'))
ref = ref[ref.n >= 3]
co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
fa = G['fa_tris'] / 1000.0                            # Ferndale slab fault triangles: e, n, z in m (east/north, NOT the rotated frame;
la0, lo0, KX, KY, Oe, On = G['frame'][:6]              # see sci_ffslip_s0_geometry.run_tests, which applies en2xy to them) -> km
fe, fn = fa[..., 0], fa[..., 1]
fa = np.stack([(fe + Oe) / KX + lo0, (fn + On) / KY + la0], axis=-1)
XL, YL = (-124.75, -123.35), (39.95, 41.15)
fig, axs = plt.subplots(2, 4, figsize=(20, 11.5))
axs = axs.ravel()
rows = []
for ax, (t0, t1, lab) in zip(axs, SHOW):
    w = T[(T.t0 == t0) & (T.t1 == t1)].set_index(['sta', 'comp'])
    for _, g in co.groupby('seg'):
        ax.plot(g.lon, g.lat, color='0.3', lw=0.7)
    if fa.ndim == 3 and np.nanmax(np.abs(fa[..., 0])) < 200:       # lon/lat vertices
        for tr in fa:
            ax.plot(np.r_[tr[:, 0], tr[0, 0]], np.r_[tr[:, 1], tr[0, 1]], color='#d6604d', lw=1.5, alpha=0.6, zorder=2)   # near-vertical fault: map view is a line
    sts = sorted({s for s, _ in w.index} & {s for s, _ in ref.index})
    for s in sts:
        d, sg = {}, {}
        for c in 'ENU':
            if (s, c) in w.index and (s, c) in ref.index:
                d[c] = w.loc[(s, c), 'v'] - ref.loc[(s, c), 'v']
                sg[c] = np.hypot(w.loc[(s, c), 'sig_v'], ref.loc[(s, c), 's'] / np.sqrt(ref.loc[(s, c), 'n']))
        if 'E' not in d or 'N' not in d:
            continue
        lon, lat = S.loc[s, 'lon'], S.loc[s, 'lat']
        sig = max(abs(d['E']) / sg['E'], abs(d['N']) / sg['N'])
        rows.append(dict(win=f'{t0}..{t1}', sta=s, dE=d['E'], dN=d['N'], dU=d.get('U', np.nan), sE=sg['E'], sN=sg['N'],
                         sU=sg.get('U', np.nan), zmax=sig))
        if 'U' in d:
            ax.scatter(lon, lat, c=[d['U']], cmap='RdBu_r', vmin=-6, vmax=6, s=55, edgecolor='k', lw=0.4, zorder=3)
        ax.quiver(lon, lat, d['E'], d['N'], angles='xy', scale_units='xy', scale=40, width=0.006,
                  color='k' if sig > 2.5 else '0.6', zorder=4)
    ax.quiver(-124.6, 41.07, 4, 0, angles='xy', scale_units='xy', scale=40, width=0.006, color='k')
    ax.text(-124.6, 41.1, '4 mm/yr', fontsize=8)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1 / np.cos(np.radians(40.5)))         # noqa: E702
    ax.set_title(lab, fontsize=10.5, loc='left')
    ax.tick_params(labelsize=7)
ax = axs[-1]
ax.axis('off')
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-6, 6))
cb = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.08, pad=0.0, shrink=0.8)
cb.set_label('vertical velocity change (mm/yr)')
ax.text(0.0, 0.75, 'Velocity change in each window\nminus the 2016-2021 mean velocity.\n\nBlack arrow: horizontal change > 2.5 sigma.\nGrey arrow: within noise.\nRed line: 2022 Ferndale fault (slab part).\n0-2 month panel: noise is many mm/yr,\nso its arrows are not meaningful.',
        fontsize=10.5, va='top', transform=ax.transAxes)
fig.suptitle('GNSS velocity changes around the Ferndale fault (S1 window velocities; first look)', fontsize=14, fontweight='bold', y=0.97)
fig.savefig(f'{R0}/figures/ffslip_s1_maps.png', dpi=140, bbox_inches='tight')
R = pd.DataFrame(rows)
R.to_csv(f'{D}/s1_map_changes.csv', index=False)
print(R.groupby('win').apply(lambda g: pd.Series({'n': len(g), 'n_gt2.5': (g.zmax > 2.5).sum(),
                                                   'med_dE': g.dE.median(), 'med_dN': g.dN.median()})).round(2).to_string())
print('fault lon/lat range:', fa[..., 0].min().round(3), fa[..., 0].max().round(3), fa[..., 1].min().round(3), fa[..., 1].max().round(3))

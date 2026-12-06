#!/usr/bin/env python
"""(2026-12-03, user on Materna et al. 2019 GRL: 'there's a lot more changes here') FIRST LOOK, not reviewed.
Materna-style epoch velocity differences from OUR S1 window velocities (near set, far-station common mode removed):
  T2 = 2010-06-20..2013-06-20 (windows k2-k4), T3 = 2014-06-20..2016-06-20 (k6-k7), T4 = 2017-06-20..2019-06-20 (k9-k10)
  (Materna: T2 2010-01..2014-03, T3 2014-03..2016-12, T4 2016-12..2019-01; our yearly windows straddle the quake dates, so the
   straddling windows k5 and k8 are left out).
Two versions:
  'as Materna'  = S1 velocities with the S1 distant-quake postseismic terms ADDED BACK (Materna fit no postseismic terms);
  'our S1'      = S1 velocities as used in S2-S5 (log postseismic of the 2010/2014/2016 quakes removed, tau 300 d, S1 amplitudes).
Also the S1 2014 M6.8 postseismic rate itself in T3 (what our correction removes).
sigma per epoch mean = sqrt(mean(sig_v^2)/n) (windows treated as independent; noise is red, so this is optimistic).
Inputs data/sci/ferndale_slip/s1_window_velocities.csv, s1_post_unit_rates.csv.gz (tau 300, S1 amplitudes).
Output figures/materna_epochs_ours.png, data/sci/ferndale_slip/materna_epochs_ours.csv."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
D = f'{R0}/data/sci/ferndale_slip'
T = pd.read_csv(f'{D}/s1_window_velocities.csv')
T = T[(T.set == 'near') & T.coverage.eq('ok') & T.v.notna()]
P = pd.read_csv(f'{D}/s1_post_unit_rates.csv.gz')
P = P[P.tau_d == 300.0]
P['E'] = P.amp * P.unit_E; P['N'] = P.amp * P.unit_N                                     # noqa: E702
post = P.groupby(['sta', 'k'])[['E', 'N']].sum()                                         # all distant-quake postseismic, mm/yr
post14 = P[P.quake == 'q2014'].set_index(['sta', 'k'])[['E', 'N']]
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
EP = {'T2': [2, 3, 4], 'T3': [6, 7], 'T4': [9, 10]}


def epoch_means(add_back):
    rows = []
    for (s, c), g in T[T.comp.isin(['E', 'N'])].groupby(['sta', 'comp']):
        g = g.set_index('k')
        d = dict(sta=s, comp=c)
        for e, ks in EP.items():
            ks = [k for k in ks if k in g.index]
            if len(ks) < len(EP[e]):
                d[e] = np.nan; d[e + '_sig'] = np.nan                                          # noqa: E702
                continue
            v = g.loc[ks, 'v'].values.copy()
            if add_back:
                v = v + np.array([post.loc[(s, k), c] if (s, k) in post.index else 0.0 for k in ks])
            d[e] = v.mean(); d[e + '_sig'] = np.sqrt(np.mean(g.loc[ks, 'sig_v'].values ** 2) / len(ks))   # noqa: E702
        rows.append(d)
    M = pd.DataFrame(rows).pivot(index='sta', columns='comp')
    M.columns = [f'{a}_{b}' for a, b in M.columns]
    return M


A = epoch_means(True)
B = epoch_means(False)
out = []
for nm, M in (('as_materna', A), ('our_s1', B)):
    for d1, d0 in (('T3', 'T2'), ('T4', 'T3')):
        for s in M.index:
            r = dict(version=nm, diff=f'{d1}-{d0}', sta=s, lon=S.loc[s, 'lon'], lat=S.loc[s, 'lat'])
            for c in 'EN':
                r[f'd{c}'] = M.loc[s, f'{d1}_{c}'] - M.loc[s, f'{d0}_{c}']
                r[f's{c}'] = np.hypot(M.loc[s, f'{d1}_sig_{c}'], M.loc[s, f'{d0}_sig_{c}'])
            out.append(r)
O = pd.DataFrame(out).dropna(subset=['dE', 'dN'])
O['z'] = np.maximum(np.abs(O.dE / O.sE), np.abs(O.dN / O.sN))
O.to_csv(f'{D}/materna_epochs_ours.csv', index=False)
p14 = post14.reset_index()
p14 = p14[p14.k.isin(EP['T3'])].groupby('sta')[['E', 'N']].mean()

co = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
G = np.load(f'{D}/s0_geometry.npz')
la0, lo0, KX, KY, Oe, On = G['frame'][:6]
fa = G['fa_tris'] / 1000.0
flon, flat = (fa[..., 0] + Oe) / KX + lo0, (fa[..., 1] + On) / KY + la0
XL, YL = (-124.65, -122.6), (39.55, 41.45)
fig, axs = plt.subplots(1, 4, figsize=(24, 7.6))
panels = [('as_materna', 'T3-T2', '(a) 2014-16 minus 2010-13, as Materna\n(no postseismic correction)'),
          ('our_s1', 'T3-T2', '(b) Same, our S1 velocities\n(2014 M6.8 postseismic removed, tau 300 d)'),
          (None, None, '(c) What our correction removes:\nS1 M6.8 postseismic rate in 2014-16'),
          ('as_materna', 'T4-T3', '(d) 2017-19 minus 2014-16, as Materna\n(the reversal after the 2016 M6.6)')]
for ax, (ver, dif, ttl) in zip(axs, panels):
    for _, g in co.groupby('seg'):
        ax.plot(g.lon, g.lat, color='0.35', lw=0.7)
    for a, b in zip(flon, flat):
        ax.plot(np.r_[a, a[0]], np.r_[b, b[0]], color='#d6604d', lw=1.3, alpha=0.6)
    if ver is None:
        q = p14.join(S[['lon', 'lat']], how='inner')
        ax.quiver(q.lon, q.lat, q.E, q.N, angles='xy', scale_units='xy', scale=8, width=0.006, color='#7570b3')
        n = len(q)
    else:
        q = O[(O.version == ver) & (O['diff'] == dif)]
        for sig, col in ((False, '0.6'), (True, 'k')):
            m = (q.z > 2).values == sig
            ax.quiver(q.lon[m], q.lat[m], q.dE[m], q.dN[m], angles='xy', scale_units='xy', scale=8, width=0.006, color=col)
        n = int((q.z > 2).sum())
        ax.text(0.98, 0.02, f'{n} of {len(q)} stations > 2 sigma\nmedian E {q.dE.median():+.1f}, N {q.dN.median():+.1f} mm/yr',
                transform=ax.transAxes, ha='right', fontsize=9)
    ax.quiver(-124.55, 41.35, 2, 0, angles='xy', scale_units='xy', scale=8, width=0.006, color='k')
    ax.text(-124.55, 41.39, '2 mm/yr', fontsize=8.5)
    ax.plot(-123.2, 40.35, marker='o', ms=16, mfc='none', mec='#1b9e77', mew=2)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(1 / np.cos(np.radians(40.5))); ax.tick_params(labelsize=7.5)  # noqa: E702
    ax.set_title(ttl, loc='left', fontsize=10.5)
axs[0].text(-123.2, 40.18, 'Materna / Roy\ncoupling patch', color='#1b9e77', fontsize=8, ha='center', va='top')
fig.suptitle('Materna et al. 2019 velocity changes reproduced with our GNSS velocities: black > 2 sigma, grey within noise '
             '(first look)', fontsize=13, fontweight='bold', y=0.99)
fig.savefig(f'{R0}/figures/materna_epochs_ours.png', dpi=130, bbox_inches='tight')
for (ver, dif), q in O.groupby(['version', 'diff']):
    print(f'{ver:11s} {dif}: n {len(q)}, > 2 sigma {int((q.z > 2).sum())}, median dE {q.dE.median():+.2f} dN {q.dN.median():+.2f} mm/yr')
print('S1 M6.8 postseismic rate in T3 (median over stations) E %+.2f N %+.2f mm/yr' % (p14.E.median(), p14.N.median()))

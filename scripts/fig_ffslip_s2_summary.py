#!/usr/bin/env python
"""(2026-12-03) S2 in one picture for the user: for each kind of slow slip we want to see, how often the inversion detects it
(2-yr window, real noise level, correlated noise model) and what fraction of its size comes back. Synthetic recovery tests,
20-km nodal model, lam 0.1, damping 0.3 x lam (provisional). Input data/sci/ferndale_slip/s2_tests_summary.csv
(scripts/sci_ffslip_s2_resolution.py, production 2026-12-03). Output figures/ffslip_s2_summary.png."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
T = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s2_tests_summary.csv')
T = T[T.variant == 'x1']
# (test, window set, plain label, group colour)
ROWS = [('3s_d0.5_sharp', 'sec', 'North more locked than south, 2009-21\n(coupling 0.5 lower in the south)', '#1b9e77'),
        ('3s_d0.25_sharp', 'sec', 'Same, coupling 0.25 lower in the south', '#1b9e77'),
        ('3_d0.5_sharp', 'w2', 'South unlocks by 0.5 within 2 yr (2018-20)', '#1b9e77'),
        ('3_d0.25_sharp', 'w2', 'South unlocks by 0.25 within 2 yr (2018-20)', '#1b9e77'),
        ('3_south_post', 'w2', 'South interface slips 7.5 mm/yr faster\nafter the 2022 M6.4', '#1b9e77'),
        ('2', 'w2', 'Shelly-type afterslip after the 2022 M6.4', '#d95f02'),
        ('4_u10', 'w2', 'Ferndale fault above the interface\nslips 10 mm/yr after 2022', '#7570b3'),
        ('4_u5', 'w2', 'Same, 5 mm/yr', '#7570b3'),
        ('1b', 'w2', 'Roy-type change, one 20 x 20 km patch,\n17.5 mm/yr from Dec 2016', '#e7298a'),
        ('1a', 'w2', 'Same, from Mar 2014 (offshore M6.8 date)', '#e7298a'),
        ('5_s2_100d_M5.9', 'w1', '2015-16 swarm patch, slow slip = Mw 5.9', '#66a61e'),
        ('5_s2_100d_M5.5', 'w1', 'Same, Mw 5.5', '#66a61e'),
        ('5_s1_180d_M6.2', 'w1', '2014 Fortuna swarm patch, slow slip = Mw 6.2', '#66a61e'),
        ('5_s1_180d_M5.9', 'w1', 'Same, Mw 5.9', '#66a61e')]
D = []
for t, w, lab, col in ROWS:
    r = T[(T.test == t) & (T.wset == w)]
    if len(r):
        D.append((lab, col, float(r.det_frac_peak.iloc[0]), float(r.amp_ratio_noisy.iloc[0])))
fig, ax = plt.subplots(1, 2, figsize=(15, 9), sharey=True, gridspec_kw=dict(wspace=0.05))
y = range(len(D))[::-1]
for a, j, xl, ttl in ((ax[0], 2, 'how often detected (> 2 sigma), 200 noise realisations', 'Can we see it?'),
                      (ax[1], 3, 'recovered size / true size', 'How much of its size comes back?')):
    a.barh(list(y), [d[j] for d in D], color=[d[1] for d in D], height=0.65)
    for yy, d in zip(y, D):
        a.text(d[j] + 0.01, yy, f'{d[j] * 100:.0f} %', va='center', fontsize=9)
    a.set_xlim(0, 1.12); a.set_xlabel(xl); a.set_title(ttl, fontsize=13, fontweight='bold', loc='left')      # noqa: E702
    a.axvline(1, color='k', lw=0.6); a.grid(axis='x', color='0.92')                                               # noqa: E702
ax[0].set_yticks(list(y)); ax[0].set_yticklabels([d[0] for d in D], fontsize=9.5)                                # noqa: E702
ax[0].axvline(0.9, color='0.4', ls='--', lw=0.8)
fig.suptitle('What the GNSS slip model can see (synthetic recovery tests, real noise; 2-yr windows,\n'
             'swarms in 1-yr windows, the 2009-21 locking state from the whole period)', fontsize=13.5, fontweight='bold', y=0.99)
fig.savefig(f'{R0}/figures/ffslip_s2_summary.png', dpi=140, bbox_inches='tight')
for d in D:
    print(f'{d[0].splitlines()[0]:60s} detected {d[2]:.2f}  size {d[3]:.2f}')

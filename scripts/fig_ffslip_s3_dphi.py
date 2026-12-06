#!/usr/bin/env python
"""(2026-12-03) S3 result for the user's hypothesis H1 (north of the Ferndale line more locked than south before 2022), one picture:
coupling difference north minus south (depth-profile model + dphi_N-S at the Ferndale line, near network, quadratic regional field
removed) for every variant, with 1-sigma error bars, and the size of the H1 contrasts tested in S2/S3 synthetics (+0.25, +0.5).
Right: along-strike random-line null on the real data. Input data/sci/ferndale_slip/s3_fits.csv, s3_alongstrike_null.csv
(scripts/sci_ffslip_s3_state.py --stage real, 2026-12-03 v2 run). Output figures/ffslip_s3_dphi.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
F = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s3_fits.csv')
if 'model' in F.columns:
    F = F[~F.model.astype(str).str.contains('NOT_H1')]
F = F[F.dphi_NS.notna()]
main = dict(span='secular', tau=300.0, rho=0.5, radius=100.0, dpsi=0.0, drop='none', swarm='prior', coverage='all', q2014='prior')


def pick(**kw):
    q = F.copy()
    for k, v in {**main, **kw}.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


rows = [('main (secular 2008-21, <= 100 km)', pick())]
rows += [(f'decay time {t:g} d', pick(tau=t)) for t in (10.0, 30.0, 100.0)]
rows += [(f'common-mode rho {r}', pick(rho=r)) for r in (0.35, 0.7)]
rows += [('stations <= 75 km', pick(radius=75.0)), ('stations <= 125 km', pick(radius=125.0)),
         ('full-coverage stations only', pick(coverage='full')), ('2008-13 only (W0)', pick(span='W0')),
         ('swarm terms zero', pick(swarm='zero')), ('2014 postseismic fixed', pick(q2014='fixed')),
         ('convergence az -5 deg', pick(dpsi=-5.0)), ('convergence az +5 deg', pick(dpsi=5.0))]
loo = F[(F.span == 'secular') & (F.tau == 300.0) & (F.rho == 0.5) & (F.radius == 100.0) & (F.dpsi == 0.0) & (F['drop'] != 'none')
        & (F.swarm == 'prior') & (F.coverage == 'all') & (F.q2014 == 'prior')]
rows = [r for r in rows if r[1] is not None]
fig, ax = plt.subplots(1, 2, figsize=(16, 8.5), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.3))
a = ax[0]
y = np.arange(len(rows))[::-1]
for yy, (lab, r) in zip(y, rows):
    c = 'k' if lab.startswith('main') else '#555555'
    a.errorbar(r.dphi_NS, yy, xerr=r.dphi_NS_sig, fmt='o', color=c, ms=7 if c == 'k' else 5, capsize=3, lw=1.4)
if len(loo):
    a.plot([loo.dphi_NS.min(), loo.dphi_NS.max()], [-1, -1], color='#1b9e77', lw=5, solid_capstyle='butt')
    a.text(loo.dphi_NS.max() + 0.02, -1, f'leave one station out ({len(loo)} stations within 30 km): range', va='center', fontsize=8.5)
a.axvspan(0.25, 0.75, color='#fde0c5', alpha=0.6, zorder=0)
a.text(0.5, len(rows) - 0.3, 'H1 size tested\n(north more locked\nby 0.25 - 0.5)', ha='center', va='top', fontsize=9.5, color='#a6501a')
a.axvline(0, color='k', lw=0.8)
a.set_yticks(list(y) + [-1]); a.set_yticklabels([r[0] for r in rows] + ['']); a.set_xlim(-0.8, 0.8)              # noqa: E702
a.set_xlabel('coupling north minus south of the Ferndale line, 2008-2021  (+ = north more locked)')
a.set_title('Coupling difference across the Ferndale line, every variant (1 sigma)', loc='left', fontsize=11.5, fontweight='bold')
a.grid(axis='x', color='0.92')
b = ax[1]
Rb = pd.read_csv(f'{R0}/data/sci/ferndale_slip/s3_alongstrike_null.csv')   # v2 along-strike null (lines <= 20 deg)
col = 'dchi2'
sel = Rb
if 'angle_deg' in Rb.columns:
    sel = Rb[Rb.angle_deg.abs() <= 20]
b.hist(sel[col], bins=30, color='0.6')
fd = rows[0][1].dchi2_H1
b.axvline(fd, color='#c0392b', lw=2)
p = (1 + (sel[col] >= fd).sum()) / (1 + len(sel))
b.text(fd, b.get_ylim()[1] * 0.92, f'  Ferndale line\n  p = {p:.2f}', color='#c0392b', fontsize=10, va='top')
b.set_xlabel('fit improvement from a north/south step (delta chi2)')
b.set_ylabel('number of random lines')
b.set_title(f'Ferndale line vs {len(sel)} random lines along the margin', loc='left', fontsize=11.5, fontweight='bold')
fig.suptitle('Before 2022: no coupling step at the Ferndale line resolved; a north-more-locked contrast of 0.5 is not supported',
             fontsize=13.5, fontweight='bold', y=0.99)
fig.savefig(f'{R0}/figures/ffslip_s3_dphi.png', dpi=140, bbox_inches='tight')
m = rows[0][1]
print(f'main dphi {m.dphi_NS:+.3f} +- {m.dphi_NS_sig:.3f}; 95% upper bound {m.dphi_NS + 1.96 * m.dphi_NS_sig:+.2f}; '
      f'z of +0.25: {(0.25 - m.dphi_NS) / m.dphi_NS_sig:.1f}, of +0.5: {(0.5 - m.dphi_NS) / m.dphi_NS_sig:.1f}')
ub = [r.dphi_NS + 1.96 * r.dphi_NS_sig for _, r in rows]
print(f'95% upper bound across variants: {min(ub):+.2f} .. {max(ub):+.2f}; along-strike p (from file) {p:.2f}')

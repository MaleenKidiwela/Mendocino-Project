"""Do the earlier earthquake increases (2014 Fortuna swarm, 2015-16 swarm at the patch south of the M6.4 plane, 2022) show in
the new MF catalogue? (user 2026-12-05: "previously we found earthquakes increase in 2014, 2015 [2016], 2022 - do we still see
a difference on those dates?")
Regions (fault coordinates):
  Fortuna  = x 24-34 km, |y| < 6 km (pipeline's swarm-location definition; operational onset 2014-01-27)
  Patch16  = within 4 km (map) of 40.50 N 124.30 W, 12-26 km, > 4 km south of the plane (y <= -4) (NOTES 2026-12-01; swarm 2015-12-19 .. 2016-03-11,
             main burst 2016-02-20..25; 2021-22 families F4725.. at the same spot before the M6.4)
  Fault    = whole box
Catalogue: unflagged fault detections, HIGH+MEDIUM, per usable (>= 10 station) day; ComCat (same region, M >= 1.0) for reference.
Rates before vs after with a two-sample Poisson (conditional binomial) test. Figure: figures/ferndale_mf_episodes.png."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_rates as R  # noqa: E402
import sci_fd_mf_templates as TP  # noqa: E402

D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier', 'mag_mf', 'x', 'y', 'z'],
                parse_dates=['time'], low_memory=False)
F = D[D.fault & ~D.flagged & D.tier.isin(['HIGH', 'MEDIUM'])].copy()
ns = R.n_sta_days(); ns.index = pd.to_datetime(ns.index)
days = pd.date_range(C.T0, C.T1 - pd.Timedelta(days=1)); ns = ns.reindex(days, fill_value=0); usable = ns >= 10
xy, _ = C.fault_frame()
px, py = xy(np.array([40.50]), np.array([-124.30])); px, py = float(px[0]), float(py[0])
print(f'Patch16 centre in fault coords: x {px:.1f} y {py:.1f}')
def reg(d, name):
    if name == 'Fortuna': return d.x.between(24, 34) & (d.y.abs() < 6)
    if name == 'Patch16': return (np.hypot(d.x - px, d.y - py) <= 4) & d.z.between(12, 26) & (d.y <= -4)   # > 4 km south of the plane
    return pd.Series(True, index=d.index)
c = TP.comcat(); c = c[TP.in_box(c.x, c.y, c.z) & (c.mag >= 1.0)].drop(columns=['time']).rename(columns={'t': 'time'})

def rate(d, t0, t1):
    m = (d.time >= t0) & (d.time < t1); u = usable[(days >= t0) & (days < t1)].sum()
    return int(m.sum()), int(u)
def compare(name, mcut, a, b):
    d = F[reg(F, name) & (F.mag_mf >= mcut)]
    n1, u1 = rate(d, *a); n2, u2 = rate(d, *b)
    p = binomtest(n2, n1 + n2, u2 / (u1 + u2), alternative='greater').pvalue if n1 + n2 else np.nan
    return dict(region=name, M=f'>={mcut}', before=f'{a[0]}..{a[1]}', after=f'{b[0]}..{b[1]}', n_before=n1, days_before=u1,
                n_after=n2, days_after=u2, rate_before_100d=round(n1 / max(u1, 1) * 100, 1),
                rate_after_100d=round(n2 / max(u2, 1) * 100, 1), ratio=round((n2 / max(u2, 1)) / max(n1 / max(u1, 1), 1e-9), 1), p_increase=p)
tests = [
    ('Fortuna', ('2013-09-01', '2014-01-27'), ('2014-01-27', '2014-03-10')),    # precursory phase, before the M6.8
    ('Fortuna', ('2013-09-01', '2014-01-27'), ('2014-03-10', '2014-12-31')),
    ('Patch16', ('2014-09-01', '2015-12-19'), ('2015-12-19', '2016-03-12')),    # 2015-16 swarm
    ('Patch16', ('2016-04-01', '2021-12-20'), ('2021-12-20', '2022-12-20')),    # year before the M6.4 (after the doublet)
    ('Patch16', ('2016-04-01', '2021-01-01'), ('2021-01-01', '2021-12-20')),    # 2021 before the doublet
    ('Patch16', ('2016-04-01', '2021-12-20'), ('2022-01-20', '2022-12-20')),    # year before the M6.4 minus the doublet's first month
    ('Fault', ('2016-04-01', '2021-12-20'), ('2021-12-20', '2022-12-20')),
    ('Fault', ('2016-04-01', '2021-12-20'), ('2022-12-21', '2023-12-21')),    # aftershock year
]
rows = [compare(n, m, a, b) for n, a, b in tests for m in (0.0, 1.0)]
T = pd.DataFrame(rows); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(T.drop(columns=['before', 'after']).assign(p_increase=lambda t: t.p_increase.map(lambda v: f'{v:.1e}')))
T.to_csv(f'{C.OUT}/episodes_rate_tests.csv', index=False)

fig, axs = plt.subplots(3, 1, figsize=(13, 10.5), gridspec_kw=dict(hspace=0.45))
wins = [('Fortuna', '2013-09-01', '2015-03-01', [('2014-01-27', 'swarm onset (MF)'), ('2014-03-10', 'M6.8')], '(a) Fortuna swarm area, x 24-34 km'),
        ('Patch16', '2015-01-01', '2017-01-01', [('2015-12-19', 'swarm start'), ('2016-02-20', 'main burst')], '(b) 2015-16 swarm patch (4 km around 40.50 N 124.30 W, 12-26 km)'),
        ('Patch16', '2020-06-01', '2023-06-01', [('2021-12-20', 'M6.2 doublet'), ('2022-12-20', 'M6.4')], '(c) same patch, 2021-22 before the M6.4')]
for ax, (name, t0, t1, marks, title) in zip(axs, wins):
    d = F[reg(F, name) & (F.time >= t0) & (F.time < t1)]
    w = d.set_index('time').resample('W-MON').size()
    w1 = d[d.mag_mf >= 1.0].set_index('time').resample('W-MON').size()
    uw = usable[(days >= t0) & (days < t1)].resample('W-MON').sum().reindex(w.index, fill_value=7)
    ax.bar(w.index, w.values, width=6, color='0.35', label='HIGH+MEDIUM, all M')
    ax.bar(w1.index, w1.values, width=6, color='tab:orange', label='M >= 1.0')
    cc = c[reg(c, name) & (c.time >= t0) & (c.time < t1)].set_index('time').resample('W-MON').size()
    ax.step(cc.index, cc.values, where='post', color='tab:blue', lw=1.2, label='ComCat M >= 1.0')
    for tm, lab in marks:
        ax.axvline(pd.Timestamp(tm), color='r', lw=0.8); ax.text(pd.Timestamp(tm), ax.get_ylim()[1], ' ' + lab, color='r', fontsize=8, va='top')
    bad = uw[uw < 7]
    for t, v in bad.items():
        if v < 4: ax.axvspan(t - pd.Timedelta(days=3), t + pd.Timedelta(days=4), color='0.9', zorder=0)
    ax.set_yscale('symlog', linthresh=2); ax.set_ylabel('events per week'); ax.set_title(title, loc='left', fontsize=11)
    ax.set_xlim(pd.Timestamp(t0), pd.Timestamp(t1))
axs[0].legend(fontsize=8.5, frameon=False, loc='upper right')
out = f'{C.FIG}/ferndale_mf_episodes.png'; fig.savefig(out, dpi=150, bbox_inches='tight'); print(out)

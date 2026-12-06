"""Monthly counts of HIGH-quality Ferndale-fault detections, 2014-2026 (user 2026-12-05: "lets do monthly", after the
daily version scripts/fig_fd_mf_high_daily.py). Same HIGH definition and usable-day rule (pipeline QC station count >= 10;
HIGH is impossible on < 10-station days). Because months have different numbers of usable days, counts are also given
per 30 usable days; months with < 15 usable days are marked and left out of the distribution.
(a) monthly counts (bars) and per-30-usable-day rate; (b) distribution of monthly rates, 2014-2021 vs 2022-2026."""
import os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_post as P  # noqa: E402
import sci_fd_mf_rates as R  # noqa: E402
# usage: python fig_fd_mf_high_monthly.py [HM]  -> HM = HIGH+MEDIUM (user 2026-12-05: "medium+high counts should be better"),
# with an M >= 1.3 series (above completeness 0.55-0.63 on usable days). Low-station days are flagged in the catalogue, so all
# rates are per usable (>= 10 station) day.
HMMODE = len(sys.argv) > 1 and sys.argv[1] == 'HM'
TIERS = ['HIGH', 'MEDIUM'] if HMMODE else ['HIGH']
TL = 'HIGH+MEDIUM' if HMMODE else 'HIGH'

D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier'], parse_dates=['time'])
D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier', 'mag_mf'], parse_dates=['time'])
H = D[D.fault & ~D.flagged & D.tier.isin(TIERS)]
nsta = R.n_sta_days(); nsta.index = pd.to_datetime(nsta.index); nsta = nsta.sort_index()
days = pd.date_range(nsta.index[0], nsta.index[-1], freq='D'); nsta = nsta.reindex(days, fill_value=0)
usable = (nsta >= 10).astype(int)
cnt = H.set_index('time').resample('MS').size()
nus = usable.resample('MS').sum()
M = pd.DataFrame({'n': cnt, 'usable_days': nus, 'n13': H[H.mag_mf >= 1.3].set_index('time').resample('MS').size()}).fillna(0)
M['rate30'] = np.where(M.usable_days > 0, M.n / M.usable_days.clip(lower=1) * 30, np.nan)
M['rate30_m13'] = np.where(M.usable_days > 0, M.n13 / M.usable_days.clip(lower=1) * 30, np.nan)
ok = M.usable_days >= 15
M.to_csv(f'{C.OUT}/' + ('highmed' if HMMODE else 'high') + '_monthly_counts.csv')
r = P.regional()
dist = np.hypot((r.longitude + 124.2) * 84.5, (r.latitude - 40.55) * 111.2)
big = r[(r.mag >= 5.5) & (dist <= 100)].sort_values('t')

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.35))
ax.bar(M.index[ok], M.n[ok], width=27, align='edge', color='0.3', lw=0, label=f'{TL} detections in the month')
ax.bar(M.index[~ok], M.n[~ok], width=27, align='edge', color='0.8', lw=0, label='month with < 15 usable days')
ax.step(M.index[ok] + pd.Timedelta(days=14), M.rate30[ok], where='mid', color='tab:blue', lw=0, marker='_', ms=7,
        label='per 30 usable days')
if HMMODE:
    ax.step(M.index[ok] + pd.Timedelta(days=14), M.rate30_m13[ok], where='mid', color='tab:orange', lw=1.4, label='M >= 1.3, per 30 usable days')
ax.set_yscale('log'); ax.set_ylim(1, M.n.max() * 2)
lab = []
for t, m in zip(big.t, big.mag):
    ax.axvline(t, color='r', lw=0.6, alpha=0.6)
for t, m in sorted(zip(big.t, big.mag), key=lambda z: -z[1]):   # label the largest event within 60 days
    if all(abs((t - u).days) > 60 for u in lab):
        ax.text(t, M.n.max() * 2.1, f'M{m:.1f}', color='r', fontsize=8, rotation=90, va='bottom', ha='center')
        lab.append(t)
ax.set_xlim(M.index[0], M.index[-1] + pd.Timedelta(days=31))
ax.set_ylabel(f'{TL} detections per month')
ax.legend(fontsize=8.5, frameon=False, loc='upper left', ncol=3)
ax.set_title(f'(a) monthly counts, whole fault ({len(H):,} {TL} detections)', loc='left', fontsize=11, pad=30)

if HMMODE:
    # (b) yearly rates above completeness: ours (HIGH+MEDIUM, M >= 1.3, per 100 usable days) vs ComCat in the same box (M >= 1.5)
    import sci_fd_mf_templates as TP  # noqa: E402
    yu = usable.groupby(usable.index.year).sum()
    ours = H[H.mag_mf >= 1.3].groupby(H.time.dt.year).size() / yu * 100
    cc = TP.comcat(); cc = cc[TP.in_box(cc.x, cc.y, cc.z) & (cc.mag >= 1.5)]
    cd = usable.index.year.value_counts().sort_index()
    com = cc.groupby(cc.t.dt.year).size() / cd * 100
    yrs = ours.index.values
    ax2.bar(yrs - 0.2, ours.values, width=0.4, color='tab:orange', label='ours: HIGH+MEDIUM M >= 1.3, per 100 usable days')
    ax3 = ax2.twinx()
    ax3.bar(yrs + 0.2, com.reindex(yrs).values, width=0.4, color='0.45', label='ComCat, same box, M >= 1.5, per 100 days')
    ax2.set_yscale('log'); ax3.set_yscale('log')
    ax2.set_ylim(10, 600); ax3.set_ylim(10 / 4.5, 600 / 4.5)    # same log range, offset by the 2015-2020 ratio (~4.5)
    ax2.set_ylabel('ours per 100 usable days', color='tab:orange'); ax3.set_ylabel('ComCat per 100 days', color='0.35')
    ax2.set_xticks(yrs); ax2.set_xlim(yrs[0] - 0.6, yrs[-1] + 0.6)
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=9, frameon=False, loc='upper left', bbox_to_anchor=(0.18, 1.0))
    ax2.set_title('(b) yearly rates above completeness: ours vs ComCat (axes offset so 2015-2020 levels line up)', loc='left', fontsize=11)
    print(pd.DataFrame({'ours_M1.3_per100usable': ours.round(1), 'comcat_M1.5_per100': com.round(1)}))
    per = []
else:
    per = [('2014-2021', M[ok & (M.index < '2022-01-01')], '0.25'), ('2022-2026', M[ok & (M.index >= '2022-01-01')], 'tab:red')]
    bins = np.logspace(np.log10(10), np.log10(np.nanmax(M.rate30[ok]) * 1.1), 25)
    for lab, mm, col in per:
        ax2.hist(mm.rate30, bins=bins, histtype='step', color=col, lw=1.8,
                 label=f'{lab}: {len(mm)} months, median {mm.rate30.median():.0f} per 30 usable days')
    ax2.set_xscale('log')
    ax2.set_xlabel(f'{TL} detections per 30 usable days (one month)'); ax2.set_ylabel('number of months')
    ax2.legend(fontsize=9, frameon=False)
    ax2.set_title('(b) distribution of monthly rates (months with >= 15 usable days)', loc='left', fontsize=11)
out = f'{C.FIG}/ferndale_mf_' + ('highmed' if HMMODE else 'high') + '_monthly.png'
fig.savefig(out, dpi=150, bbox_inches='tight'); print(out)
for lab, mm, _ in per:
    print(lab, len(mm), mm.rate30.describe().round(1).to_dict())
print(M[ok].sort_values('rate30', ascending=False).head(8))
print('excluded months', (~ok).sum(), list(M.index[~ok].strftime('%Y-%m')))

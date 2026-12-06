"""Daily counts of HIGH-quality Ferndale-fault detections, 2014-2026 (user 2026-12-05: "across the entire fault, could you
create a histogram of daily earthquake counts high quality").
HIGH tier = unflagged, box-won, MAD ratio >= 12, >= 6 stations incl >= 3 non-PB, template <= 3 km, relative location ok,
not a low-station day (< 10 stations). Low-station days therefore cannot have HIGH events: they are shaded and left out
of the distribution. Station count per day = the pipeline's QC station count (sci_fd_mf_rates.n_sta_days, same as low_station_day).
(a) daily counts vs time; (b) distribution of daily counts on usable days (log bins; zero days shown separately).
Catalogue: reviewed production catalogue (data/sci/ferndale_mf/prod_catalog.csv)."""
import os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_post as P  # noqa: E402

D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier'], parse_dates=['time'])
H = D[D.fault & ~D.flagged & (D.tier == 'HIGH')]
import sci_fd_mf_rates as R  # noqa: E402
nsta = R.n_sta_days(); nsta.index = pd.to_datetime(nsta.index); nsta = nsta.sort_index()   # pipeline's per-day QC station count
days = pd.date_range(nsta.index[0], nsta.index[-1], freq='D'); nsta = nsta.reindex(days, fill_value=0)
cnt = H.time.dt.floor('D').value_counts().reindex(days, fill_value=0)
usable = nsta >= 10
print('days', len(days), 'usable', usable.sum(), 'HIGH', len(H), 'HIGH on unusable days', cnt[~usable].sum())
r = P.regional()
dist = np.hypot((r.longitude + 124.2) * 84.5, (r.latitude - 40.55) * 111.2)
big = r[(r.mag >= 5.5) & (dist <= 100)]

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.32))
ax.bar(days[usable], cnt[usable], width=1.0, color='0.2', lw=0)
starts = days[(~usable) & ((~usable).shift(1, fill_value=False) == False)]  # noqa: E712
ends = days[(~usable) & ((~usable).shift(-1, fill_value=False) == False)]  # noqa: E712
for s, e in zip(starts, ends):
    ax.axvspan(s, e + pd.Timedelta(days=1), color='0.85', lw=0, zorder=0)
ax.set_yscale('symlog', linthresh=1); ax.set_ylim(0, cnt.max() * 1.5)
for t, m in zip(big.t, big.mag):
    ax.axvline(t, color='r', lw=0.6, alpha=0.6)
    ax.text(t, cnt.max() * 1.6, f'M{m:.1f}', color='r', fontsize=8, rotation=90, va='bottom', ha='center')
ax.set_xlim(days[0], days[-1] + pd.Timedelta(days=1))
ax.set_ylabel('HIGH-quality detections per day')
ax.set_title(f'(a) daily counts, whole fault ({len(H):,} HIGH detections; grey = < 10 stations, no HIGH possible)',
             loc='left', fontsize=11, pad=30)

c = cnt[usable]
bins = np.unique(np.round(np.logspace(0, np.log10(c.max() + 1), 30)).astype(int))
per = [('2014-2021', c[c.index < '2022-01-01'], '0.25'), ('2022-2026', c[c.index >= '2022-01-01'], 'tab:red')]
for lab, cc, col in per:
    h, _ = np.histogram(cc[cc > 0], bins=bins)
    ax2.stairs(h / np.diff(bins), bins, color=col, lw=1.6,
               label=f'{lab}: {len(cc):,} usable days, median {cc.median():.0f}/day, zero-count days {(cc == 0).mean():.0%}')
ax2.set_xscale('log'); ax2.set_yscale('log')
ax2.set_xlabel('HIGH-quality detections in one day'); ax2.set_ylabel('number of days per unit count')
ax2.legend(fontsize=9, frameon=False)
ax2.set_title('(b) distribution of daily counts on usable days (log bins, normalised by bin width)', loc='left', fontsize=11)
out = f'{C.FIG}/ferndale_mf_high_daily.png'
fig.savefig(out, dpi=150, bbox_inches='tight'); print(out)
print(c.describe()); print('top days:'); print(cnt.sort_values(ascending=False).head(8))

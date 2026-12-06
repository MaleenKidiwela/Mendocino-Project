"""HIGH-tier Ferndale fault catalogue 2014-2026 (user 2026-12-05: "plot entire catalog with just high quality").
Unflagged, on-fault (box-won) detections of the HIGH tier (MAD ratio >= 12, >= 6 stations incl >= 3 non-PB, template within 3 km,
relative location, not a low-station day) from data/sci/ferndale_mf/prod_catalog.csv; positions = template + relative location.
(a) time vs along-fault x, colour depth; (b) monthly counts; (c) along-fault section x vs depth (true scale), colour time.
M >= 5.5 within 100 km marked. First look (catalogue under review)."""
import os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_post as P  # noqa: E402

D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', parse_dates=['time'], low_memory=False)
H = D[D.fault & ~D.flagged & (D.tier == 'HIGH')].copy()
r = P.regional()
dist = np.hypot((r.longitude + 124.2) * 84.5, (r.latitude - 40.55) * 111.2)
big = r[(r.mag >= 5.5) & (dist <= 100)]
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], width_ratios=[1, 1.15], hspace=0.28, wspace=0.18)
ax = fig.add_subplot(gs[0, :])
sc = ax.scatter(H.time, H.x, c=H.z, s=1.2, cmap='viridis_r', vmin=5, vmax=32, rasterized=True)
for t, m in zip(big.t, big.mag):
    ax.axvline(t, color='r', lw=0.6, alpha=0.6)
    ax.text(t, 50.5, f'M{m:.1f}', color='r', fontsize=8, rotation=90, va='bottom')
ax.set_ylim(-15, 50); ax.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2026-12-01'))
ax.set_ylabel('along-fault x from M6.4 epicentre (km, +ENE)')
fig.colorbar(sc, ax=ax, pad=0.01, label='depth (km)')
ax.set_title(f'(a) {len(H):,} HIGH-quality detections on the Ferndale fault, 2014-2026', loc='left', fontsize=11, pad=28)
ax2 = fig.add_subplot(gs[1, 0])
m = H.set_index('time').resample('MS').size()
ax2.bar(m.index, m.values, width=25, color='0.3')
ax2.set_yscale('log'); ax2.set_ylabel('HIGH detections per month')
for t in big.t:
    ax2.axvline(t, color='r', lw=0.6, alpha=0.6)
ax2.set_title('(b) monthly counts', loc='left', fontsize=11)
ax3 = fig.add_subplot(gs[1, 1])
yr = H.time.dt.year + H.time.dt.dayofyear / 365.25
o = np.argsort(yr.values)
s3 = ax3.scatter(H.x.values[o], H.z.values[o], c=yr.values[o], s=0.8, cmap='plasma', vmin=2014, vmax=2027, rasterized=True)
ax3.set_xlim(-15, 50); ax3.set_ylim(35, 0); ax3.set_aspect('equal')
ax3.set_xlabel('along-fault x (km)'); ax3.set_ylabel('depth (km)')
fig.colorbar(s3, ax=ax3, pad=0.01, shrink=0.8, label='year')
ax3.set_title('(c) along-fault section (true scale)', loc='left', fontsize=11)
out = f'{C.FIG}/ferndale_mf_high.png'
fig.savefig(out, dpi=150, bbox_inches='tight'); print(out, len(H))

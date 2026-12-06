"""Quick checks on the production MF catalogue (2026-12-05): detections per template (persistent streaks in the x-t plot)
and coda clustering (fraction of detections within 20 s after a larger one)."""
import pandas as pd, numpy as np
D = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_mf/prod_catalog.csv', parse_dates=['time'], low_memory=False)
F = D[D.fault & ~D.flagged & D.tier.isin(['HIGH', 'MEDIUM'])].sort_values('time')
vc = F.groupby('tid').agg(n=('time', 'size'), x=('tx', 'first'), z=('tz', 'first'), y=('ty', 'first'),
                          span_yr=('time', lambda t: (t.max() - t.min()).days / 365.25), med_cc=('meancc', 'median'))
print('templates with detections', len(vc), '; top 10 by count:')
print(vc.sort_values('n', ascending=False).head(10).round(2).to_string())
print('share of detections from the top 10 templates:', round(vc.n.nlargest(10).sum() / vc.n.sum(), 3))
t = F.time.values.astype('datetime64[ns]').astype(np.int64) / 1e9
m = F.mag_mf.values
prev_big = np.zeros(len(F), bool)
j0 = 0
for i in range(len(F)):
    while t[i] - t[j0] > 20:
        j0 += 1
    if i > j0 and np.nanmax(m[j0:i]) >= m[i] + 1:
        prev_big[i] = True
print('fraction within 20 s after a detection >= 1 magnitude unit larger:', round(prev_big.mean(), 3),
      '; on 2022-12-21..2023-01-20:', round(prev_big[(F.time >= '2022-12-21') & (F.time < '2023-01-21')].mean(), 3))
# time-of-day (local PST = UTC-8) and stations of the most productive templates (cultural noise would peak in daytime)
for tid in (119, 235, 14, 478, 274):
    g = F[F.tid == tid]
    h = ((g.time.dt.hour - 8) % 24)
    day = ((h >= 8) & (h < 18)).mean()
    cc = g[[c for c in g.columns if c.startswith('cc_')]].median().round(2)
    print(tid, f'n {len(g)}  daytime(08-18 local) fraction {day:.2f} (uniform 0.42)  tier HIGH {(g.tier == "HIGH").mean():.2f}',
          'median station CC:', cc[cc > 0.25].to_dict())
# headline counts
U = D[D.fault & ~D.flagged]
print('fault detections', int(D.fault.sum()), 'unflagged', len(U), 'by tier', U.tier.value_counts().to_dict())
print('flag counts (fault):', {k: int((D.fault & D[k]).sum()) for k in ('post_mainshock_24h', 'teleseism', 'regional', 'low_station_day')})
print('unflagged per year (all / HIGH):', U.groupby(U.time.dt.year).size().to_dict(), U[U.tier == 'HIGH'].groupby(U.time.dt.year).size().to_dict())
print('located (loc_ok) fraction', round(U.loc_ok.mean(), 3), '; median formal error x/y/z km', U[['ex', 'ey', 'ez']].median().round(2).to_dict())
# post-production review changes 1/3 check: anchor table (catalogue minus RMS-ratio neighbour estimate)
A = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_mf/prod_template_anchors.csv')
print(A.groupby('grp').d.describe().round(2).to_string())
print(A[A.tid.isin([235, 274])].round(2).to_string())
D2 = pd.read_csv('/home/seismic/LFE/data/sci/ferndale_mf/prod_catalog.csv', low_memory=False)
U2 = D2[D2.fault & ~D2.flagged]
print('unflagged by tcat: median mag', U2.groupby('tcat').mag_mf.median().round(2).to_dict())

"""Why do HIGH-quality monthly counts drop in 2025-26? (user 2026-12-05: "why did the counts go down is it detection issue?")
Per year (rates per 100 usable days, usable = pipeline QC station count >= 10; rates on ALL scanned days for the all-tier rows):
 - stations per day; HIGH fraction of unflagged fault detections
 - HIGH all M; HIGH M>=1.3; all-tier unflagged fault M>=1.0 / 1.3 / 1.6 (above completeness M90 0.55-0.63)
 - ComCat events in the same box (independent network, many more stations) M>=1.5 / 2.0
Also by template group (pre-M6.4 vs post-M6.4 templates) to separate the aftershock decay."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_rates as R  # noqa: E402
import sci_fd_mf_validate as V  # noqa: E402
import sci_fd_mf_templates as TP  # noqa: E402

D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier', 'mag_mf', 'tgroup', 'post_mainshock_24h'],
                parse_dates=['time'], low_memory=False)
F = D[D.fault & ~D.flagged].copy(); F['yr'] = F.time.dt.year
nsta = R.n_sta_days(); nsta.index = pd.to_datetime(nsta.index); nsta = nsta.sort_index()
days = pd.date_range(nsta.index[0], nsta.index[-1], freq='D'); nsta = nsta.reindex(days, fill_value=0)
yrs = nsta.groupby(days.year)
out = pd.DataFrame({'scanned_days': yrs.size(), 'usable_days': (nsta >= 10).groupby(days.year).sum(),
                    'median_sta': yrs.median(), 'days_ge12': (nsta >= 12).groupby(days.year).sum()})
H = F[F.tier == 'HIGH']
out['high_frac_%'] = (H.groupby('yr').size() / F.groupby('yr').size() * 100).round(1)
out['HIGH_all'] = (H.groupby('yr').size() / out.usable_days * 100).round(1)
out['HIGH_M1.3'] = (H[H.mag_mf >= 1.3].groupby('yr').size() / out.usable_days * 100).round(1)
for m in (1.0, 1.3, 1.6):
    out[f'all_M{m}'] = (F[F.mag_mf >= m].groupby('yr').size() / out.scanned_days * 100).round(1)
c = TP.comcat(); c = c[TP.in_box(c.x, c.y, c.z)]; c['yr'] = c.t.dt.year
for m in (1.5, 2.0):
    out[f'comcat_M{m}'] = (c[c.mag >= m].groupby('yr').size() / out.scanned_days * 100).round(1)
pd.set_option('display.width', 250)
print('rates per 100 days (HIGH per usable day; all-tier and ComCat per scanned day)')
print(out)
g = F[F.mag_mf >= 1.3].copy(); g['pre'] = ~g.tgroup.astype(str).str.contains('post')
print('\nall-tier M>=1.3 per 100 scanned days by template group:'); print(g.groupby(['yr', 'pre']).size().unstack().div(out.scanned_days, axis=0).mul(100).round(1))
print('\ntgroup values:', F.tgroup.value_counts().to_dict())
out.to_csv(f'{C.OUT}/high_drop_check_yearly.csv')

print('\nHIGH columns:'); print(out[['HIGH_all', 'HIGH_M1.3', 'high_frac_%']])
# recall of ComCat box events (M >= 1.5) per year: any unflagged-or-flagged fault detection within +-3 s; HIGH within +-3 s
A = D[D.fault].sort_values('time'); tA = A.time.values.astype('datetime64[ms]').astype(np.int64) / 1e3
Hs = A[A.tier == 'HIGH']; tH = Hs.time.values.astype('datetime64[ms]').astype(np.int64) / 1e3
cc = c[(c.mag >= 1.5)].copy(); tc = cc.t.values.astype('datetime64[ms]').astype(np.int64) / 1e3
def hit(tq, tr):
    i = np.clip(np.searchsorted(tr, tq), 1, len(tr) - 1)
    return np.minimum(abs(tr[i] - tq), abs(tr[i - 1] - tq)) <= 3
cc['det'] = hit(tc, tA); cc['high'] = hit(tc, tH)
cc['usable'] = cc.t.dt.floor('D').map(nsta).fillna(0).values >= 10
rec = cc.groupby('yr').agg(n=('det', 'size'), recall_any=('det', 'mean'), recall_high=('high', 'mean'))
rec2 = cc[cc.mag >= 2].groupby('yr').agg(n2=('det', 'size'), recall_any_M2=('det', 'mean'), recall_high_M2=('high', 'mean'))
print('\nComCat-box recall per year (M>=1.5 and M>=2, +-3 s):'); print(pd.concat([rec, rec2], axis=1).round(2))

# magnitude scale drift: our mag_mf - ComCat mag for matched events, per year
i = np.clip(np.searchsorted(tA, tc), 1, len(tA) - 1)
j = np.where(abs(tA[i] - tc) < abs(tA[i - 1] - tc), i, i - 1)
cc['dm'] = A.mag_mf.values[j] - cc.mag.values
print('\nour mag - ComCat mag, matched M>=1.5 events, per year (median, n):')
print(cc[cc.det].groupby('yr').dm.agg(['median', 'count']).round(2).T)
# share of ComCat box events among our M>=1.6 unflagged detections per year

"""HIGH+MEDIUM vs HIGH counts per year (user 2026-12-05: "so medium+high counts should be better than counting high").
MEDIUM = passes the detection rule with >= 5 stations, no >= 10-station-day requirement. Rates per 100 scanned days.
Also ComCat-box (M>=1.5) recall by HIGH+MEDIUM per year and HM rates above magnitude cuts."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fd_mf_common as C  # noqa: E402
import sci_fd_mf_templates as TP  # noqa: E402
D = pd.read_csv(f'{C.OUT}/prod_catalog.csv', usecols=['time', 'fault', 'flagged', 'tier', 'mag_mf', 'low_station_day'],
                parse_dates=['time'], low_memory=False)
F = D[D.fault & ~D.flagged].copy(); F['yr'] = F.time.dt.year
nd = pd.Series(pd.date_range(C.T0, C.T1 - pd.Timedelta(days=1)).year).value_counts().sort_index()
HM = F[F.tier.isin(['HIGH', 'MEDIUM'])]
o = pd.DataFrame({'HIGH': F[F.tier == 'HIGH'].groupby('yr').size(), 'HIGH+MED': HM.groupby('yr').size(),
                  'ALL': F.groupby('yr').size()}).div(nd, axis=0).mul(100).round(0)
for m in (1.0, 1.3, 1.6):
    o[f'HM_M{m}'] = (HM[HM.mag_mf >= m].groupby('yr').size() / nd * 100).round(1)
o['MED_on_lowsta_days_%'] = (HM[HM.low_station_day].groupby('yr').size() / HM.groupby('yr').size() * 100).round(0)
c = TP.comcat(); c = c[TP.in_box(c.x, c.y, c.z) & (c.mag >= 1.5)]; c['yr'] = c.t.dt.year
o['comcat_M1.5'] = (c.groupby('yr').size() / nd * 100).round(1)
t = HM.sort_values('time').time.values.astype('datetime64[ms]').astype(np.int64) / 1e3
tc = c.t.values.astype('datetime64[ms]').astype(np.int64) / 1e3
i = np.clip(np.searchsorted(t, tc), 1, len(t) - 1)
c['hm'] = np.minimum(abs(t[i] - tc), abs(t[i - 1] - tc)) <= 3
o['comcat_recall_HM'] = c.groupby('yr').hm.mean().round(2)
pd.set_option('display.width', 250); print(o)
o.to_csv(f'{C.OUT}/highmed_yearly_check.csv')

# low_station_day is part of 'flagged' -> rates must be per usable (>= 10 station) day, or include low-station days explicitly
import sci_fd_mf_rates as R  # noqa: E402
ns = R.n_sta_days(); ns.index = pd.to_datetime(ns.index)
ud = (ns >= 10).groupby(ns.index.year).sum()
print('\nusable days', ud.to_dict())
o2 = pd.DataFrame({f'HM_M{m}_per_usable': (HM[HM.mag_mf >= m].groupby('yr').size() / ud * 100).round(1) for m in (1.0, 1.3, 1.6)})
o2['HIGH_per_usable'] = (F[F.tier == 'HIGH'].groupby('yr').size() / ud * 100).round(0)
o2['HM_per_usable'] = (HM.groupby('yr').size() / ud * 100).round(0)
# all fault detections incl low-station days (other flags still applied) per scanned day, tier >= MEDIUM-like (>= 5 stations)
G = D[D.fault].copy(); G['yr'] = G.time.dt.year
print(o2)
c['usable'] = c.t.dt.floor('D').map(ns).fillna(0).values >= 10
print('\nComCat M>=1.5 recall by unflagged HIGH+MEDIUM on usable days only:'); print(c[c.usable].groupby('yr').hm.mean().round(2).to_dict())

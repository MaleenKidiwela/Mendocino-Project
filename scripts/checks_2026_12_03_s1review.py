#!/usr/bin/env python3
"""Read-only review checks of S1 production outputs (2026-12-03, Fable S1 review). Reads data/sci/ferndale_slip/s1_*; writes nothing."""
import numpy as np
import pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
D = '/home/seismic/LFE/data/sci/ferndale_slip'
T = pd.read_csv(f'{D}/s1_window_velocities.csv')
W = pd.read_csv(f'{D}/s1_windows.csv')
N = T[T.set == 'near'].copy()
ok = N[N.coverage == 'ok']

print('=== 1. sys_tau (max-min over tau 10..1000 d), near stations, ok windows: median / p90 / max per window (E, N) ===')
for c in ('E', 'N', 'U'):
    g = ok[ok.comp == c].groupby('k').sys_tau
    print(c); print(pd.DataFrame(dict(t0=W.t0, med=g.median(), p90=g.quantile(0.9), mx=g.max())).round(2).to_string())
print('largest sys_tau rows (E/N):')
print(ok[ok.comp != 'U'].nlargest(12, 'sys_tau')[['sta', 'comp', 'k', 't0', 'v', 'sys_tau', 'sig_v']].round(2).to_string())

print('\n=== 2. noise: per-station quiet scatter ===')
Q = pd.read_csv(f'{D}/s1_quiet_scatter.csv')
for c in 'ENU':
    q = Q[Q.comp == c].sort_values('sd2')
    print(c, 'n stations with sd2:', q.sd2.notna().sum(), ' median n2', q.n2.median(), ' median sd1', round(q.sd1.median(), 2),
          ' median sd2', round(q.sd2.median(), 2), ' sd2/sd1 median', round((q.sd2 / q.sd1).median(), 2))
    print(q[['sta', 'n1', 'sd1', 'n2', 'sd2', 'n1_clean', 'sd1_clean', 'n2_clean', 'sd2_clean']].round(2).to_string(index=False))
z = np.load(f'{D}/s1_quiet_dv.npz')
print('quiet dv dates (all):', z['all_dates'])
for c in 'EN':
    A = z[f'all_{c}']
    print(c, 'network median dv per date:', np.round(np.nanmedian(A, 1), 2), ' robust sd per date:',
          np.round(1.4826 * np.nanmedian(np.abs(A - np.nanmedian(A, 1)[:, None]), 1), 2))
    # common-mode part of the 1-yr rate changes: median-removed scatter
    R = A - np.nanmedian(A, 1)[:, None]
    print(c, ' station rms dv1 raw vs after removing per-date network median:', round(np.nanmedian(np.sqrt(np.nanmean(A ** 2, 0))), 2),
          round(np.nanmedian(np.sqrt(np.nanmean(R ** 2, 0))), 2))

print('\n=== 2b. sig_v used in key windows (median near) ===')
print(N.groupby(['k', 'comp']).sig_v.median().unstack().round(2).join(W[['t0', 'L_yr']]).to_string())

print('\n=== 4. coverage flags / station factor ===')
print(N.coverage.value_counts().to_string())
print(N[N.coverage != 'ok'].groupby(['sta', 'coverage']).k.apply(lambda s: sorted(set(s))).to_string())
sf = N.groupby(['sta', 'comp']).station_factor.first().unstack().round(2)
print(sf.to_string())
# window-to-window jumps beyond 4 sig_dv (ok windows, E/N)
J = []
for (s, c), g in ok[ok.comp != 'U'].groupby(['sta', 'comp']):
    g = g.sort_values('k')
    dv = np.diff(g.v.values); sd = np.sqrt(g.sig_v.values[1:] ** 2 + g.sig_v.values[:-1] ** 2)
    for i in np.where(np.abs(dv) > 4 * sd)[0]:
        J.append(dict(sta=s, comp=c, k_after=g.k.values[i + 1], t0=g.t0.values[i + 1], dv=dv[i], z=dv[i] / sd[i]))
J = pd.DataFrame(J)
print('jumps > 4 sigma (E/N):'); print(J.round(2).to_string() if len(J) else 'none')
print('station-component with window v deviating > 5 mm/yr from station median (E/N, ok):')
ok2 = ok[ok.comp != 'U'].copy(); ok2['dev'] = ok2.v - ok2.groupby(['sta', 'comp']).v.transform('median')
print(ok2[np.abs(ok2.dev) > 5][['sta', 'comp', 'k', 't0', 'v', 'dev', 'sig_v']].round(2).to_string())
print('sig_formal / sig_v median per station (E):')
print((ok[ok.comp == 'E'].groupby('sta').apply(lambda g: (g.sig_formal / g.sig_v).median())).round(2).to_string())

print('\n=== 5. CME window rates ===')
CR = pd.read_csv(f'{D}/s1_cme_window_rates.csv')
P = CR.pivot_table(index='k', columns=['cme', 'comp'], values='rate').round(2)
P['t0'] = W.t0.values[P.index]
print(P.to_string())

print('\n=== 6. R&J dV ===')
RJ = pd.read_csv(f'{D}/s1_rj_dv.csv')
G = pd.read_csv(f'{D}/s1_window_velocities.csv', usecols=['sta']).sta.unique()
import sys
sys.path.insert(0, '/home/seismic/LFE/scripts')
S0 = np.load(f'{D}/s0_greens.npz', allow_pickle=True)
keys = list(S0.keys())
print('s0_greens keys:', keys[:30])
if 'sta' in keys and 'sta_x' in keys:
    xy = pd.DataFrame(dict(sta=S0['sta'], x=S0['sta_x'], y=S0['sta_y'])).set_index('sta')
    RJ = RJ.join(xy, on='sta')
    # along-strike (az 72.3) and across components
    az = np.radians(72.3)
    RJ['dV_par'] = RJ.dV_E * np.sin(az) + RJ.dV_N * np.cos(az)
    RJ['dV_perp'] = -RJ.dV_E * np.cos(az) + RJ.dV_N * np.sin(az)
    near = RJ[(np.abs(RJ.x) < 80) & (np.abs(RJ.y) < 80)]
    for d, g in near.groupby('date'):
        n_ = g[g.y > 0]; s_ = g[g.y < 0]
        print(d, f'n={len(g)}  mean dE {g.dV_E.mean():+.2f} dN {g.dV_N.mean():+.2f} | north(y>0) n={len(n_)} par {n_.dV_par.mean():+.2f} '
              f'perp {n_.dV_perp.mean():+.2f} | south n={len(s_)} par {s_.dV_par.mean():+.2f} perp {s_.dV_perp.mean():+.2f} | '
              f'N-S par {n_.dV_par.mean() - s_.dV_par.mean():+.2f}  sig_emp_E {g.sig_emp_E.median():.2f}')
    print(near[near.sta.isin(['P158', 'P159', 'P160', 'P161', 'P162', 'P167', 'P168', 'P166', 'P163', 'P157'])]
          .sort_values(['date', 'y'])[['sta', 'date', 'y', 'dV_E', 'dV_N', 'dV_par', 'dV_perp', 'dV_U']].round(2).to_string(index=False))

print('\n=== 2c. noise median over the core near-fault stations (dist <= 60 km in stations.csv) ===')
St = pd.read_csv('/home/seismic/LFE/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
core = [s for s in Q.sta.unique() if s in St.index and St.loc[s, 'dist'] <= 60]
print('core:', core)
for c in 'ENU':
    q = Q[(Q.comp == c) & Q.sta.isin(core)]
    print(c, 'n', q.sd2.notna().sum(), ' median sd1', round(q.sd1.median(), 2), ' median sd2', round(q.sd2.median(), 2))

print('\n=== 1b/6b. q2014 postseismic correction: average rate removed per window, by tau (approx = (f(t1)-f(t0))/L) ===')
import json
scan = pd.read_csv(f'{D}/s1_tau_scan.csv')
Pq = pd.read_csv(f'{D}/s0_quake_patterns.csv')
t14 = pd.Timestamp('2014-03-10') + pd.Timedelta(0.221, 'D')
def corr_rate(sta, comp, a, b, tau, amp):
    p = Pq[(Pq.quake == 'q2014') & (Pq.sta == sta)][{'E': 'pe', 'N': 'pn', 'U': 'pu'}[comp]].values[0]
    f = lambda t: np.log1p(max((pd.Timestamp(t) - t14).days, 0) / tau)
    L = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
    return amp * p * (f(b) - f(a)) / L
RJW = [('2012-02-13', '2014-03-10'), ('2014-03-10', '2016-12-08'), ('2016-12-08', '2021-12-20')]
for sta in ('P161', 'P162', 'P168', 'P159', 'P158'):
    rows = []
    for r in scan.itertuples():
        c = [corr_rate(sta, 'E', a, b, r.tau_d, r.amp_post_q2014) for a, b in RJW]
        w6 = corr_rate(sta, 'E', '2014-06-20', '2015-06-20', r.tau_d, r.amp_post_q2014)
        w18 = corr_rate(sta, 'E', '2023-12-20', '2024-12-05', r.tau_d, r.amp_post_q2014)
        rows.append(dict(tau=r.tau_d, amp=r.amp_post_q2014, rm_2014_15=w6, rm_2023_24=w18, dCorr_2014=c[1] - c[0], dCorr_2016=c[2] - c[1],
                         cum_by_2024_over_coseis=r.amp_post_q2014 * np.log1p((pd.Timestamp('2024-12-05') - t14).days / r.tau_d)))
    print(sta, 'E coseismic pattern', round(Pq[(Pq.quake == 'q2014') & (Pq.sta == sta)].pe.values[0], 2))
    print(pd.DataFrame(rows).round(2).to_string(index=False))

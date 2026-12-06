#!/usr/bin/env python
"""(2026-12-03) quick checks for test T2 (scripts/sci_ffslip_2014_visco.py). check 1: PSCMP coseismic vs S0 Okada q2014 pattern;
relaxed-limit postseismic bound at near stations."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_ffslip_2014_visco as V  # noqa: E402

def bound():
    """check 1"""
    S = V.stations()
    P0 = pd.read_csv(f'{V.D}/s0_quake_patterns.csv'); P0 = P0[P0.quake == 'q2014'].set_index('sta')
    for m in ('M', 'W'):
        t, U, _ = V.read_ts(f'{V.RUNS}/cmp_{m}_relaxed/', len(S))
        co = U[0] * 1e3; post = (U[1] - U[0]) * 1e3
        S[f'coE_{m}'], S[f'coN_{m}'] = co[:, 0], co[:, 1]
        S[f'postE_{m}'], S[f'postN_{m}'], S[f'postU_{m}'] = post[:, 0], post[:, 1], post[:, 2]
        S[f'posth_{m}'] = np.hypot(post[:, 0], post[:, 1])
    j = S.join(P0[['pe', 'pn']], on='sta')
    ok = j.pe.notna()
    print('coseismic PSCMP(M) vs S0 Okada (S0 Mw6.8, M0 2.0e19; ours M0 3.1e19): ratio median E %.2f, corr E %.3f N %.3f' % (
        np.median(j.coE_M[ok] / j.pe[ok]), np.corrcoef(j.coE_M[ok], j.pe[ok])[0, 1], np.corrcoef(j.coN_M[ok], j.pn[ok])[0, 1]))
    near30 = S[(S.dtr <= 30) & (S.set == 'near')]
    cols = ['sta', 'd_epi', 'dtr', 'coE_M', 'coN_M', 'postE_M', 'postN_M', 'posth_M', 'postE_W', 'postN_W', 'posth_W']
    print(near30[cols].round(2).sort_values('dtr').to_string())
    print('near (dtr<=30) relaxed postseismic horizontal: M median %.2f max %.2f mm; W median %.2f max %.2f mm' % (
        near30.posth_M.median(), near30.posth_M.max(), near30.posth_W.median(), near30.posth_W.max()))
    nr = S[S.set == 'near']
    print('all near set: M median %.2f max %.2f; W median %.2f max %.2f; far set M median %.2f' % (
        nr.posth_M.median(), nr.posth_M.max(), nr.posth_W.median(), nr.posth_W.max(), S[S.set == 'far'].posth_M.median()))
    S[['sta', 'set', 'lat', 'lon', 'd_epi', 'dtr'] + [c for c in S.columns if c.startswith(('co', 'post'))]].to_csv(
        f'{V.D}/s2014_visco_bound.csv', index=False)


def spatial(model='M', le=17.5, A=None):
    """check 2: predicted vs observed near-station T3-T2 E by distance from the Ferndale trace and by longitude"""
    SP = pd.read_csv(f'{V.D}/s2014_visco_station_pred.csv')
    FT = pd.read_csv(f'{V.D}/s2014_visco_fits.csv')
    if A is None:
        A = FT[(FT.model == model) & (FT.log10_eta == le) & (FT.fitset == 'a_near')].A.iloc[0]
    g = SP[(SP.model == model) & (SP.log10_eta == le) & (SP.set == 'near')].copy()
    g['bin'] = pd.cut(g.dtr, [0, 30, 60, 100, 300])
    for dif, h in g.groupby('diff'):
        t = h.groupby('bin', observed=True).agg(n=('sta', 'size'), obs_E=('obs_E', 'median'), pred_E=('pred_E', 'median'),
                                                obs_N=('obs_N', 'median'), pred_N=('pred_N', 'median'), pred_E_nocme=('pred_E_nocme', 'median'))
        t[['pred_E', 'pred_N', 'pred_E_nocme']] *= A
        print(f'{model} 10^{le} A {A:.3f} {dif}:'); print(t.round(2).to_string())
    h = g[g['diff'] == 'T3-T2'].assign(predA=lambda x: A * x.pred_E).sort_values('obs_E', ascending=False)
    print(h[['sta', 'lon', 'lat', 'dtr', 'obs_E', 'sig_E', 'predA', 'obs_N', 'pred_N']].head(12).round(2).to_string())
    print('station with largest predicted E:', h.loc[h.predA.idxmax(), ['sta', 'lon', 'dtr', 'predA']].to_dict())


if __name__ == '__main__' and len(sys.argv) == 1:
    bound()
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'spatial':
    for m_, le_ in (('M', 17.5), ('M', 19.0)):
        spatial(m_, le_)


def coseismic():
    """check 3: S1 estimated 2014 coseismic steps (step_56727_q2014, mm; these absorb the first days of postseismic too) vs the
    PSCMP coseismic at the USGS moment (layered elastic, model M t = 0)"""
    T = pd.read_csv(f'{V.D}/s1_station_terms.csv')[['sta', 'comp', 'step_56727_q2014']].dropna()
    T = T.pivot(index='sta', columns='comp', values='step_56727_q2014')
    S = V.stations(); t, U, _ = V.read_ts(f'{V.RUNS}/cmp_M_e19.5/', len(S))
    co = pd.DataFrame(U[0] * 1e3, columns=['pE', 'pN', 'pU'], index=S.sta)
    j = T.join(co, how='inner').join(S.set_index('sta')[['dtr', 'd_epi']])
    j = j[j.d_epi < 200]
    print(j[['E', 'pE', 'N', 'pN', 'd_epi']].round(2).sort_values('d_epi').head(25).to_string())
    w = j.pE.abs() > 2
    print('ratio obs/pred E (|pred| > 2 mm): median %.2f, LS %.2f, n %d' % (np.median(j.E[w] / j.pE[w]),
          np.sum(j.E[w] * j.pE[w]) / np.sum(j.pE[w] ** 2), w.sum()))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'coseismic':
    coseismic()


def lowpass_check():
    """check 4: B 10^17.5 (PSGRN hit nfmax=1024 and low-passed): its t = 0 (coseismic) and early samples vs model M (same elastic
    structure: identical coseismic expected)"""
    S = V.stations()
    for r in ('B_e17.5', 'B_e18.0', 'K_e18.0'):
        d = f'{V.RUNS}/cmp_{r}/'
        try:
            t, U, _ = V.read_ts(d, len(S))
        except Exception as e:  # noqa: BLE001
            print(r, 'not available', e); continue
        t2, U2, _ = V.read_ts(f'{V.RUNS}/cmp_M_e17.5/', len(S))
        nr = (S.set == 'near').values
        print(r, 'coseismic max |B - M| / max |M| (near, E/N): %.3f' % (np.abs(U[0, nr, :2] - U2[0, nr, :2]).max() / np.abs(U2[0, nr, :2]).max()),
              '; u(20 d)-u(0) at P162 E: %.2f mm, u(100 d)-u(0): %.2f mm' % ((U[1, 11, 0] - U[0, 11, 0]) * 1e3, (U[5, 11, 0] - U[0, 11, 0]) * 1e3))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'lowpass':
    lowpass_check()

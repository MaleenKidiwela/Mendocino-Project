#!/usr/bin/env python3
"""Fable code review of S6 / S7 (2026-12-03): numeric checks. Read-only use of the reviewed scripts; smoke inputs only.
1. episode / swarm date arithmetic
2. episode null dates (history): counts, how many inside the W0 reference span, effect of the asymmetric tested-date exclusion
3. slip <-> Mw on the swarm patches
4. T2-variant transform on ZERO synthetic velocities: the systematic episode slip that hist_synth / fake runs inherit
   (data + amp1 x S0-log column - At x T2 column, no relaxation in the synthetic)
5. posterior correlation of s1_pre / s1_post episode slips (1-yr windows)
6. reference-window episode column: used f_k vs correct f_k - sum wref f_l
"""
import os
import sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_ffslip_s1_velocities as S1
import sci_ffslip_s5_history as S5
import sci_ffslip_s6_swarms as S6

# 1
for lab, (nm, a, b) in S6.EPISODES.items():
    print(f'episode {lab}: {a}..{b} = {(pd.Timestamp(b) - pd.Timestamp(a)).days} d')
print('2014-03-02 + 180 d =', (pd.Timestamp('2014-03-02') + pd.Timedelta(days=180)).date(),
      '| 2014-01-27 + 214 d =', (pd.Timestamp('2014-01-27') + pd.Timedelta(days=214)).date())

# 2
ref0, ref1 = pd.Timestamp('2008-06-20'), pd.Timestamp('2013-06-20')
for lab in S6.EPISODES:
    rnd, ss = S6.null_dates(lab, 16)
    st = lambda L: [pd.Timestamp(list(e.values())[0][1]) for e in L]           # noqa: E731
    r, s = st(rnd), st(ss)
    nm, t0, t1 = S6.EPISODES[lab]; dur = (pd.Timestamp(t1) - pd.Timestamp(t0)).days; o = pd.Timestamp(t0)
    ok_sym = lambda t: any(t >= a0 and t + pd.Timedelta(days=dur) <= b0 for a0, b0 in S1.QUIET) and \
        not any(-30 <= (pd.Timestamp(d) - t).days <= dur + 30 for d in S1.TESTED_NULL)                     # noqa: E731
    ss_sym = [t for t in (o.replace(year=y) for y in range(2008, 2022)) if ok_sym(t)]
    print(f'{lab}: random {len(r)} ({sum(t < ref1 for t in r)} in W0 span); same-season {len(s)} {[t.year for t in s]} '
          f'({sum(t < ref1 for t in s)} in W0 span); symmetric exclusion -> {len(ss_sym)} {[t.year for t in ss_sym]}')

# 3
I = S6.load(S6.A(True)); S6.CTX['I'] = I
for nm in ('s1', 's2'):
    print(f'{nm}: area {I["area"][nm]:.0f} km2; slip Mw5.5/5.8/6.0/6.2 = ' + ' / '.join(f'{S6.slip_of_mw(I, nm, m):.0f}' for m in (5.5, 5.8, 6.0, 6.2))
          + f' mm; Mw of 1000 mm = {float(S6.mw_of(I, nm, 1000.0)):.2f}')
print('T2 amplitude used', I['t2_amp'], '| S1 amp (S0 log, tau 300)', I['amp_tau'][S6.TAU])

# 4 + 5
wins0, _, aux0 = S5.build(I, S6.TAU, 'W0'); S5.CTX['keep'] = aux0['keep']
nW, ns = len(I['W']), len(I['sta_all'])
V0 = np.zeros((nW, ns, 3))
for var in S6.hist_variants(I):
    wins, data, aux, X, names, gp = S6.hist_inputs(I, var, vel=V0)
    for pr in ('moment', 'free'):
        B = S6.episode_bordered(I, wins, X, gp, aux, S6.EPISODES, pr); sol = B.solve(data)
        ev = S6.episode_values(I, B, wins, S6.EPISODES, sol, len(gp))
        print(f'ZERO synthetic, variant {var}, prior {pr}: ' + '; '.join(f'{e["episode"]} {e["slip_mm"]:+.0f} +- {e["sig_mm"]:.0f} mm' for e in ev)
              + f'; nuisance g0 {sol["g"][0]:+.3f}')
        if var == 'T2' and pr == 'free':
            C = B.Sinv[len(gp):, len(gp):]; d = np.sqrt(np.diag(C)); print('  posterior corr (g block, episodes s1_pre/s1_post/s2):\n', np.round(C / np.outer(d, d), 2))
            sig_sum = np.sqrt(C[0, 0] + C[1, 1] + 2 * C[0, 1]); print(f'  posterior sd s1_pre {d[0]:.0f}, s1_post {d[1]:.0f}, sum {sig_sum:.0f} mm')

# 6
W = I['W']; ks = I['span_k']['W0']
ex = [w for w in wins0 if w['sta']][0]; s = ex['sta'][0]
print('W0 reference windows', ks, '| example station', s, 'wref E', {k: round(v, 3) for k, v in aux0['wref'][(s, 'E')].items()})
print('-> an episode wholly inside reference window k contributes f_k (1 - wref_k) to d_k and -wref_k f_k to every other window; '
      'episode_cols uses f_k only')

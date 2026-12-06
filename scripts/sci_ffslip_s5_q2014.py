#!/usr/bin/env python3
"""S5 sensitivity (2026-12-03, review of the S4/S5 real results): the 2014-15 south-interface slip-rate change (windows k5-k7)
against the 2014 M6.8 postseismic correction. Uses the reviewed S5 machinery (sci_ffslip_s5_history: W0 reference, 100 km,
exact reference covariance, Bordered solve), changing only the q2014 amplitude treatment:
- tau = 10, 30, 100, 300 d (the S1 tau set; 1000 d was dropped in S1 and has no window velocities) as an outer loop;
- per tau: the change of the q2014 amplitude FREE (no prior), with the production prior N(0, 0.5 x S1 amplitude), and constrained
  by the far stations; the profile of the total misfit over tau (indicative: the window velocities themselves differ by tau);
- joint uncertainty of c_near in k5-k7 and its correlation with the q2014 amplitude (noise covariance of the joint estimate);
- separability: cosine between the M6.8 postseismic unit pattern and the c_near response at the near stations (raw horizontal
  and whitened with the k6 covariance);
- far stations (S1 'far' window velocities, raw, minus the S1 common-mode window rates, change vs their own W0 mean): weighted
  least-squares amplitude of the M6.8 postseismic (S0 pattern x log(1 + t/tau) rate), with and without a per-window E/N
  translation; stations south of 38.9 N (Napa / Bay Area) excluded (code review). The far velocities carry no network terms, so this is the TOTAL amplitude, compared with S1 + the near change;
  variants 'far' (prior from the far stations) and 'far_fixed' (amplitude fixed at the far-station value, with translation).
Outputs: data/sci/ferndale_slip/s5_q2014_joint.csv, s5_q2014_far.csv, s5_q2014_pattern.json; figures/ffslip_s5_q2014.png.
Usage: nice -n 10 python -I scripts/sci_ffslip_s5_q2014.py [--smoke]
"""
import os
import sys
import json
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_ffslip_s1_velocities as S1                                    # noqa: E402
import sci_ffslip_s5_history as S5                                       # noqa: E402

OUT0 = f'{R0}/data/sci/ferndale_slip'
FIG = f'{R0}/figures'
KS = (5, 6, 7)
FAR_KS = (5, 6, 7, 8, 9)
TQ = S1.mjd('2014-03-10') + 0.221


def far_amplitude(I, tau, translation):
    """weighted LS total amplitude of the M6.8 postseismic from the far stations' window-velocity changes vs their W0 mean"""
    T = pd.read_csv(f'{OUT0}/s1_window_velocities.csv'); T = T[(T.set == 'far') & (T.coverage == 'ok')]
    CR = pd.read_csv(f'{OUT0}/s1_cme_window_rates.csv'); CR = CR[CR.cme == 'used'].pivot_table(index='k', columns='comp', values='rate')
    Pq = pd.read_csv(f'{OUT0}/s0_quake_patterns.csv'); Pq = Pq[Pq.quake == 'q2014'].set_index('sta')
    W = I['W']; L = W.L_yr.values; ks0 = I['span_k']['W0']
    f = lambda m: np.log1p(np.clip(m - TQ, 0, None) / tau)                     # noqa: E731
    rate = np.array([(f(W.mjd1[k]) - f(W.mjd0[k])) / L[k] for k in range(len(W))]); rref = 0.0     # W0 is before 2014
    piv = T.pivot_table(index=['sta', 'k'], columns='comp', values='v')
    rows_A, rows_b, rows_w, rows_k, used = [], [], [], [], set()
    lat = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta').lat
    for s, g in piv.groupby(level=0):
        g = g.droplevel(0)
        if s not in Pq.index or not all(k in g.index for k in ks0) or lat.get(s, 0.0) < 38.9:     # code review: no Napa / Bay Area
            continue
        ref = (g.loc[ks0].mul(L[ks0], axis=0)).sum() / L[ks0].sum(); cref = (CR.loc[ks0].mul(L[ks0], axis=0)).sum() / L[ks0].sum()
        for k in FAR_KS:
            if k not in g.index:
                continue
            for c, pn in (('E', 'pe'), ('N', 'pn')):
                dv = (g.loc[k, c] - ref[c]) - (CR.loc[k, c] - cref[c]); sig = float(S1.sig_dv(1.0, c, I['table']))
                rows_A.append(Pq.loc[s, pn] * (rate[k] - rref)); rows_b.append(dv); rows_w.append(1 / sig); rows_k.append((k, c)); used.add(s)
    A = np.array(rows_A)[:, None]; b = np.array(rows_b); w = np.array(rows_w)
    if translation:
        cols = sorted(set(rows_k)); Tm = np.zeros((len(b), len(cols)))
        for i, kc in enumerate(rows_k):
            Tm[i, cols.index(kc)] = 1.0
        A = np.c_[A, Tm]
    Aw = A * w[:, None]; bw = b * w; x, *_ = np.linalg.lstsq(Aw, bw, rcond=None); C = np.linalg.inv(Aw.T @ Aw)
    r = bw - Aw @ x; s2 = float(r @ r / max(len(b) - A.shape[1], 1))
    return dict(tau=tau, translation=translation, n_data=len(b), n_stations=len(used), amp=float(x[0]), sig_formal=float(np.sqrt(C[0, 0])),
                sig_scaled=float(np.sqrt(C[0, 0] * max(s2, 1.0))), chi2_dof=s2)


def joint(I, tau, variant, far=None):
    wins, data, aux = S5.build(I, tau, 'W0'); X, gn, gp = S5.nuisance(I, wins, tau, aux['wref']); S5.CTX['X'] = X
    a1 = I['amp_tau'][tau]; shift = 0.0; gp = gp.copy()
    if variant == 'free':
        gp[0] = 1e6
    elif variant in ('far', 'far_fixed') and far is not None:          # prior N(a_far - a_S1, sig_far) / fixed: shift the data, zero-mean prior
        shift = far['amp'] - a1; gp[0] = far['sig_scaled'] if variant == 'far' else 1e-6
        data = [d - shift * X[k][w['sta_idx'], :, 0] for k, (d, w) in enumerate(zip(data, wins))]
    B, sol, R = S5.solve(I, wins, data, X, gp, cross=aux['cross'], ref='W0')
    g = float(sol['g'][0]) + shift; eg = np.zeros((1, B.ng)); eg[0, 0] = 1.0; sg = float(B.fsig_multi([], eg)[0])
    chi = float(sum(B.chi2(data, sol)))
    out = dict(tau=tau, variant=variant, S1_amp=a1, d_amp=g, total_amp=a1 + g, d_amp_sig=sg, chi2_total=chi)
    jc = S5.SURF.index('c_near')
    for k in KS:
        F = I['F'][1][jc]; v = float(F @ sol['m'][k]); sv = float(B.fsig(k, F, np.zeros((1, B.ng)))[0])
        ssum = float(B.fsig_multi([(k, F)], eg)[0]); cov = 0.5 * (ssum ** 2 - sv ** 2 - sg ** 2)
        out.update({f'c_near_k{k}': v, f'c_near_k{k}_sig': sv, f'corr_c_near_k{k}_amp': cov / (sv * sg) if sv * sg > 0 else np.nan})
    return out, (B, wins, X)


def pattern(I, B, wins, X, k=6):
    """cosine between the q2014 unit-pattern column and the c_near uniform-slip response at the window-k stations"""
    P = I['P']; w = wins[k]; ii = w['sta_idx']; msk = P.f_near & (P.f_surf == 'c') & ~P.f_off
    Gc = np.einsum('nkf,f->nk', I['gr']['G_int'][ii][:, :, :, 0], msk.astype(np.float32)).astype(float) / float(msk.sum())
    q = X[k][ii, :, 0]; pt = B.parts[k]
    ch = lambda a, b: float(np.sum(a[:, :2] * b[:, :2]) / np.sqrt(np.sum(a[:, :2] ** 2) * np.sum(b[:, :2] ** 2)))      # noqa: E731
    qa = pt['W'] @ q[pt['sel']]; ga = pt['W'] @ Gc[pt['sel']]
    return dict(window=w['label'], cos_horizontal_raw=ch(q, Gc), cos_whitened=float(qa @ ga / np.sqrt((qa @ qa) * (ga @ ga))), n_stations=len(ii))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    I = S5.load(S5.A(a.smoke)); S5.CTX['I'] = I; out = f'{OUT0}/smoke' if a.smoke else OUT0
    taus = (300.0,) if a.smoke else S5.TAUS; rows, fars, pat = [], [], None
    for tau in taus:
        fa = far_amplitude(I, tau, False); ft = far_amplitude(I, tau, True); fars += [fa, ft]
        for v in ('free', 'prior', 'far', 'far_fixed'):
            o, (B, wins, X) = joint(I, tau, v, ft); rows.append(o)
            if v == 'free' and tau == S5.TAU_MAIN:
                pat = pattern(I, B, wins, X)
    J = pd.DataFrame(rows); F = pd.DataFrame(fars)
    J['dchi2_vs_best_tau_free'] = J.chi2_total - J[J.variant == 'free'].chi2_total.min()
    J.to_csv(f'{out}/s5_q2014_joint.csv', index=False); F.to_csv(f'{out}/s5_q2014_far.csv', index=False)
    json.dump(pat, open(f'{out}/s5_q2014_pattern.json', 'w'), indent=1)
    fig(J, F, f'{FIG}/ffslip_s5_q2014' + ('_smoke' if a.smoke else '') + '.png')
    pd.set_option('display.width', 250)
    print('far-station total amplitude of the M6.8 postseismic (S0 pattern x log rate), k5-k9:\n' + F.round(4).to_string(index=False))
    print('joint near fit (W0, 100 km): q2014 amplitude and c_near (mm/yr) in k5-k7 with sigma and correlation with the amplitude:\n' +
          J.round(3).to_string(index=False))
    print(f'separability (k6): {pat}')


def fig(J, F, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for v, mk in (('free', 'o'), ('prior', 's'), ('far', '^'), ('far_fixed', 'v')):
        g = J[J.variant == v]
        ax[0].errorbar(g.tau, g.total_amp, yerr=g.d_amp_sig, fmt=mk + '-', label=f'near joint, amplitude {v}')
        ax[1].errorbar(g.tau * (1 + 0.04 * ['free', 'prior', 'far', 'far_fixed'].index(v)), g.c_near_k6, yerr=g.c_near_k6_sig, fmt=mk + '-', label=f'amplitude {v}')
    ax[0].plot(J[J.variant == 'free'].tau, J[J.variant == 'free'].S1_amp, 'k--', label='S1 fitted amplitude')
    h = F[F.translation]; ax[0].errorbar(h.tau, h.amp, yerr=h.sig_scaled, fmt='D:', color='0.4', label='far stations')
    for a in ax:
        a.set_xscale('log'); a.set_xlabel('postseismic decay time tau (d)'); a.legend(fontsize=7)
    ax[0].set_ylabel('M6.8 postseismic network amplitude'); ax[1].set_ylabel('c_near slip-rate change, 2014-06..2015-06 (mm/yr)')
    ax[1].axhline(0, color='0.6', lw=0.6)
    fig.suptitle('S5 check: the 2014-15 south-interface change vs the M6.8 postseismic correction', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()

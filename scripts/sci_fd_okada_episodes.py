"""Ballpark slip on the Ferndale fault for the three spans of the areal-strain panels (user 2026-12-02: 'just invert for it,
ballpark, for these three time spans, use the stations we already used'). FIRST LOOK, not reviewed.
Data = exactly panel (a) of the Fortuna/2016/2022 figures (scripts/sci_areal_panel.panel13): the 13 stations STA13,
  2014 / 2016: E, N displacement change, mean(start..start+60 d) - mean(start-60 d..start-1 d) (start 2014-03-02 / 2015-12-19), mm;
  2022       : E, N velocity change 2023-01-19..2024-12-04 vs 2009-01..2021-11, mm/yr;
  1-sd from the random-date null of panel13. The 14 triangle areal strains are derived from the same displacements (not
  independent), so they are used as a check: observed vs predicted.
Model: vertical Ferndale plane (az 72.3 deg through the M6.4 epicentre), rectangles = two cutde triangles (= Okada), half-space nu 0.25,
  right-lateral strike slip only (>= 0), plus a uniform translation (E, N) of the network as nuisance.
  (1) one-parameter sources (uniform slip on a box + translation, linear LS, 1-sigma from the data errors):
      R  2022 rupture         x 0..30,  z 10..25
      F  Fortuna patch        x 25..31, z 15..21
      U  shallow above fault  x 0..40,  z 3..12   (forearc column; tests 'slip above the interface')
      D  deep west            x -15..0, z 15..30
  (2) distributed slip, 5 x 3 km patches (x -20..50, z 0..30), Laplacian smoothing chosen so that chi2 ~ number of data
      (discrepancy principle), RL >= 0.
Moments with mu = 30 GPa. Data 1-sd scaled up so that the translation-only model has chi2/dof = 1 (the random-date sd underestimates
the scatter about a translation by a factor printed as err_inflation); slip uncertainties use the scaled errors. Outputs data/sci/ferndale_okada/episodes_*.csv, figures/fd_okada_episodes.png."""
import sys, os, json, numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import sci_areal_panel as AP  # noqa: E402
sys.path.append('/home/seismic/pylib')
import cutde.halfspace as HS  # noqa: E402
R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_okada'; os.makedirs(OUT, exist_ok=True); sys.argv = sys.argv[:1]
g = {}; s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(s[:s.index('Ev = pd.read_csv')], g)
AZF, EPI, KX, KY = g['AZF'], g['EPI'], g['KX'], g['KY']
NU, MU = 0.25, 3e10; ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)])
BOXES = {'R 2022 rupture (x 0-30, z 10-25)': (0, 30, 10, 25), 'F Fortuna patch (x 25-31, z 15-21)': (25, 31, 15, 21),
         'U shallow above fault (x 0-40, z 3-12)': (0, 40, 3, 12), 'D deep west (x -15-0, z 15-30)': (-15, 0, 15, 30)}
DX, DZ = 5.0, 3.0; XS = np.arange(-20, 50, DX); ZS = np.arange(0, 30, DZ); PAT = [(x0, z0) for z0 in ZS for x0 in XS]


def rect_disp(E, N, x0, x1, z0, z1):
    obs = np.ascontiguousarray(np.c_[E, N, np.zeros(len(E))] * 1e3)
    p = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    c = np.array([[px * u[0], px * u[1], -pz] for px, pz in p]) * 1e3
    tris = np.ascontiguousarray(np.array([c[[0, 1, 2]], c[[0, 2, 3]]]))
    return HS.disp_free(obs, tris, np.ascontiguousarray(np.array([[1.0, 0, 0], [1.0, 0, 0]])), NU)[:, :2] * 1e3   # mm per m slip


def rl(E, N):  # sign so that + = right-lateral: a station north of the fault moves toward -x (WSW)
    d = rect_disp(np.array([10 * u[0] - 5 * u[1]]), np.array([10 * u[1] + 5 * u[0]]), 0, 30, 10, 25)
    return -1.0 if d[0] @ u > 0 else 1.0


def tri_areal(E, N, de, dn, tri, ix):
    out = []
    for t in tri:
        k = [ix[s_] for s_ in t.split('-')]; X = np.c_[np.ones(3), E[k] * 1e3, N[k] * 1e3]
        ce = np.linalg.solve(X, de[k]); cn = np.linalg.solve(X, dn[k]); out.append((ce[1] + cn[2]) * 1e6)   # mm/m -> nanostrain
    return np.array(out)


res, figs = [], {}
for ep, unit in (('2014', 'mm'), ('2016', 'mm'), ('2022', 'mm/yr')):
    tri, st = AP.panel13(ep)
    st = st.dropna(subset=['dE', 'dN', 'sE', 'sN']).reset_index(drop=True)
    E = (st.lon.values - EPI[1]) * KX; N = (st.lat.values - EPI[0]) * KY; ix = {s_: i for i, s_ in enumerate(st.sta)}
    sgn = rl(E, N)
    d = np.r_[st.dE.values, st.dN.values]; sig = np.r_[st.sE.values, st.sN.values]; nd = len(d); w = 1 / sig
    T = np.zeros((nd, 2)); T[:len(st), 0] = 1; T[len(st):, 1] = 1
    chi0 = float((((T @ np.linalg.lstsq(T * w[:, None], d * w, rcond=None)[0]) - d) * w) ** 2 @ np.ones(nd))
    infl = max(1.0, np.sqrt(chi0 / (nd - 2))); sig = sig * infl; w = 1 / sig; chi0 = chi0 / infl ** 2   # errors scaled: translation-only chi2/dof = 1
    for lab, (x0, x1, z0, z1) in BOXES.items():
        gd = sgn * rect_disp(E, N, x0, x1, z0, z1); A = np.c_[np.r_[gd[:, 0], gd[:, 1]], T]
        cf, *_ = np.linalg.lstsq(A * w[:, None], d * w, rcond=None); cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
        chi = float(((A @ cf - d) * w) ** 2 @ np.ones(nd)); area = (x1 - x0) * (z1 - z0) * 1e6
        m0 = MU * area * cf[0]; sm0 = MU * area * np.sqrt(cov[0, 0])     # cf = slip in m (data mm, G mm per m)
        res.append(dict(span=ep, unit=unit.replace('mm', 'm'), source=lab, slip_mm=cf[0] * 1e3 / 1e3 * 1e3 / 1e3 * 1e3 if False else cf[0] * 1e3,
                        slip_sd_mm=np.sqrt(cov[0, 0]) * 1e3, z=cf[0] / np.sqrt(cov[0, 0]), M0=m0, M0_sd=sm0,
                        Mw=(np.log10(abs(m0)) - 9.1) / 1.5 if m0 > 0 else np.nan, chi2=chi, chi2_translation_only=chi0, n_data=nd,
                        transl_E=cf[1], transl_N=cf[2], err_inflation=infl))
    # distributed
    Gm = np.zeros((nd, len(PAT)))
    for k, (x0, z0) in enumerate(PAT):
        gd = sgn * rect_disp(E, N, x0, x0 + DX, z0, z0 + DZ); Gm[:, k] = np.r_[gd[:, 0], gd[:, 1]]
    Gm = np.c_[Gm, T]; idx = {p: k for k, p in enumerate(PAT)}; L = []
    for k, (x0, z0) in enumerate(PAT):
        row = np.zeros(Gm.shape[1]); nb = [(x0 + a, z0 + b) for a, b in ((DX, 0), (-DX, 0), (0, DZ), (0, -DZ)) if (x0 + a, z0 + b) in idx]
        row[k] = -len(nb)
        for q in nb:
            row[idx[q]] = 1
        L.append(row)
    L = np.array(L); lb = np.r_[np.zeros(len(PAT)), -np.inf, -np.inf]; best = None
    for lam in np.logspace(-3, 2, 26):
        r = lsq_linear(np.r_[Gm * w[:, None], lam * L * 1e3], np.r_[d * w, np.zeros(len(L))], bounds=(lb, np.inf), lsmr_tol='auto', max_iter=5000)
        chi = float(((Gm @ r.x - d) * w) ** 2 @ np.ones(nd))
        if chi <= max(nd, 1.05 * chi0 if chi0 < nd else nd):        # discrepancy: smoothest model with chi2 <= N
            best = (lam, r.x, chi)
    if best is None:
        best = (lam, r.x, chi)
    lam, x, chi = best; m0 = MU * DX * DZ * 1e6 * x[:len(PAT)].sum()
    figs[ep] = dict(slip=x[:len(PAT)].reshape(len(ZS), len(XS)), st=st, E=E, N=N, pred=Gm @ x, unit=unit, lam=lam, chi=chi, chi0=chi0, nd=nd, M0=m0,
                    tri=tri, tri_pred=tri_areal(E, N, (Gm @ x)[:len(st)], (Gm @ x)[len(st):], tri.tri, ix))
    res.append(dict(span=ep, unit=unit.replace('mm', 'm'), source='distributed (smoothest with chi2 <= N)', slip_mm=x[:len(PAT)].max() * 1e3,
                    slip_sd_mm=np.nan, z=np.nan, M0=m0, M0_sd=np.nan, Mw=(np.log10(m0) - 9.1) / 1.5 if m0 > 0 else np.nan, chi2=chi,
                    chi2_translation_only=chi0, n_data=nd, transl_E=x[-2], transl_N=x[-1]))
R = pd.DataFrame(res); R.to_csv(f'{OUT}/episodes_summary.csv', index=False)
pd.set_option('display.width', 250); print(R[['span', 'unit', 'source', 'slip_mm', 'slip_sd_mm', 'z', 'Mw', 'chi2', 'chi2_translation_only', 'n_data']].round(2).to_string())
PF.style(); fig, AX = plt.subplots(3, 3, figsize=(24, 17), gridspec_kw=dict(width_ratios=[1.3, 1, 0.8], hspace=0.35, wspace=0.25))
for i, (ep, F) in enumerate(figs.items()):
    a = AX[i, 0]; sc = 1000.0
    im = a.imshow(F['slip'] * sc, extent=(XS[0], XS[-1] + DX, ZS[-1] + DZ, ZS[0]), cmap='Reds', aspect='auto', vmin=0)
    fig.colorbar(im, ax=a, label=f'right-lateral slip ({F["unit"]})'); a.plot(0, 17.6, '*', ms=16, mfc=PF.STAR, mec='k')
    for lab, (x0, x1, z0, z1) in BOXES.items():
        a.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec='k', lw=0.8, ls='--')); a.text(x0 + 0.3, z0 + 1.2, lab[0], fontsize=10)
    a.set_title(f'{ep}: distributed slip (Mw {((np.log10(F["M0"]) - 9.1) / 1.5) if F["M0"] > 0 else float("nan"):.1f}; chi2 {F["chi"]:.0f} vs {F["chi0"]:.0f} translation-only, N {F["nd"]})',
                loc='left', fontsize=12, fontweight='bold'); a.set_xlabel('along fault (km)'); a.set_ylabel('depth (km)')
    b = AX[i, 1]; st = F['st']; n = len(st); scale = {'2014': 25, '2016': 25, '2022': 25}[ep]
    b.quiver(F['E'], F['N'], st.dE, st.dN, scale=scale, color='k', width=0.004, label='observed')
    b.quiver(F['E'], F['N'], F['pred'][:n], F['pred'][n:], scale=scale, color='r', width=0.004, label='model (incl. translation)')
    for k, s_ in enumerate(st.sta):
        b.text(F['E'][k], F['N'][k], s_, fontsize=8)
    b.plot([-20 * u[0], 50 * u[0]], [-20 * u[1], 50 * u[1]], color='#E69F00', lw=3); b.set_aspect('equal'); b.legend(fontsize=9)
    b.set_title(f'{ep}: GNSS ({F["unit"]})', loc='left', fontsize=12, fontweight='bold'); b.set_xlabel('east (km)'); b.set_ylabel('north (km)')
    c = AX[i, 2]; tr = F['tri']; c.errorbar(tr.val, F['tri_pred'], xerr=tr.sd, fmt='o', color='k'); lim = np.nanmax(np.abs(np.r_[tr.val, F['tri_pred']])) * 1.1
    c.plot([-lim, lim], [-lim, lim], 'k:'); c.set_xlabel('observed areal strain'); c.set_ylabel('predicted'); c.set_title(f'{ep}: 14 triangles', loc='left', fontsize=12)
fig.suptitle('Ballpark Okada-type slip on the Ferndale fault for the three spans of the areal-strain panels (13 stations; first look)', fontsize=18, fontweight='bold')
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_okada_episodes')

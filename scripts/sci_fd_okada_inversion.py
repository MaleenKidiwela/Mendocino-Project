"""Slip inversion on the 2022 M6.4 Ferndale fault from GNSS (user 2026-12-02: 'invert for slip on a strike-slip fault with Okada';
FIRST LOOK, not reviewed).
Fault: vertical plane through the M6.4 epicentre along the aftershock trace (az 72.3 deg; scripts/poster_ferndale_fault_slip.py),
x -20..50 km along strike, 0..30 km depth, 5 km x 3 km rectangles. Green's functions: rectangular dislocations in an elastic
half-space (nu 0.25), each rectangle as two triangles with cutde (identical to Okada 1992 for a rectangle). Unknowns: strike-slip
(right-lateral >= 0) and dip-slip per patch (+ for case B a rigid translation E, N of the network).
Regularisation: Laplacian smoothing (weight chosen by generalised cross-validation over a grid) + small damping; bounded least
squares (scipy lsq_linear). Data weighted by their 1-sigma.
A  COSEISMIC check: Shelly et al. (2024) GNSS offsets (data/faults/ffm/shelly2024/gps_data_coseismic.txt; E, N, U with sigma).
B  POSTSEISMIC (M6.4 -> M7.0): displacement accumulated from 2022-12-22..2023-01-05 (mean) to 2024-11-05..2024-12-04 (mean)
   at the GNSS stations within 80 km of the epicentre (near_clean.csv.gz, common mode removed), after removing each station's
   2009-01..2021-11 offset + trend + annual + semiannual terms; E, N only. Sigma = 1-sd of the same statistic for windows of the
   same lengths/spacing at 200 random dates 2009-2021 (no quake within 30 d), plus 1 mm.
Outputs data/sci/ferndale_okada/{A,B}_{slip,fit}.csv, summary.json; figures/fd_okada_slip.png."""
import sys, os, json, numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
sys.path.append('/home/seismic/pylib')
import cutde.halfspace as HS  # noqa: E402
R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_okada'; os.makedirs(OUT, exist_ok=True); sys.argv = sys.argv[:1]
g = {}; s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(s[:s.index('Ev = pd.read_csv')], g)
AZF, EPI, KX, KY = g['AZF'], g['EPI'], g['KX'], g['KY']
NU, MU = 0.25, 3e10
ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)])
DX, DZ = 5.0, 3.0; XS = np.arange(-20, 50, DX); ZS = np.arange(0, 30, DZ)
PAT = [(x0, z0) for z0 in ZS for x0 in XS]; NP_ = len(PAT)


def en(lat, lon):
    return (np.asarray(lon) - EPI[1]) * KX, (np.asarray(lat) - EPI[0]) * KY


def greens(E, N):
    obs = np.ascontiguousarray(np.c_[E, N, np.zeros(len(E))] * 1e3); G = np.zeros((len(E), 3, NP_, 2))
    for k, (x0, z0) in enumerate(PAT):
        p = [(x0, z0), (x0 + DX, z0), (x0 + DX, z0 + DZ), (x0, z0 + DZ)]
        c = np.array([[px * u[0], px * u[1], -pz] for px, pz in p]) * 1e3
        tris = np.ascontiguousarray(np.array([c[[0, 1, 2]], c[[0, 2, 3]]]))
        for j in range(2):
            sl = np.zeros((2, 3)); sl[:, j] = 1.0
            G[:, :, k, j] = HS.disp_free(obs, tris, np.ascontiguousarray(sl), NU)
    return G


# sign: strike-slip component 0 of cutde with vertices ordered along +x (ENE) at the top -> check right-lateral with a station north of the fault
def rl_sign(G, E, N):
    i = np.argmax(N - E * u[1] / u[0] if u[0] else N)  # roughly the most 'north-of-fault' station
    d = G[i, :2, :, 0].sum(1); along = d @ u                      # displacement of a north-side station along +x
    return -1.0 if along > 0 else 1.0                             # right-lateral: north side moves toward -x (WSW)


def laplacian():
    L = []
    idx = {p: k for k, p in enumerate(PAT)}
    for k, (x0, z0) in enumerate(PAT):
        for comp in range(2):
            row = np.zeros(2 * NP_); nb = [(x0 + dx, z0 + dz) for dx, dz in ((DX, 0), (-DX, 0), (0, DZ), (0, -DZ)) if (x0 + dx, z0 + dz) in idx]
            row[2 * k + comp] = -len(nb)
            for q in nb:
                row[2 * idx[q] + comp] = 1.0
            L.append(row)
    return np.array(L)


def invert(G, d, sig, sgn, ncomp, extra=None, lams=np.logspace(-2.5, 1.5, 17)):
    nobs = G.shape[0]; A = (G[:, :ncomp] * sgn[None, None, None, :]).reshape(nobs, ncomp, NP_ * 2) if False else None
    Gm = np.zeros((nobs * ncomp, 2 * NP_))
    for c in range(ncomp):
        for k in range(NP_):
            Gm[c::ncomp, 2 * k] = G[:, c, k, 0] * sgn; Gm[c::ncomp, 2 * k + 1] = G[:, c, k, 1]
    if extra is not None:
        Gm = np.c_[Gm, extra]
    dv = d.reshape(-1); sv = sig.reshape(-1); W = 1 / sv
    L = laplacian(); L = np.c_[L, np.zeros((L.shape[0], Gm.shape[1] - 2 * NP_))]
    lb = np.full(Gm.shape[1], -np.inf); ub = np.full(Gm.shape[1], np.inf); lb[0:2 * NP_:2] = 0.0   # right-lateral >= 0
    best = None; scan = []
    for lam in lams:
        A = np.r_[Gm * W[:, None], lam * L * 1e3]; b = np.r_[dv * W, np.zeros(L.shape[0])]
        r = lsq_linear(A, b, bounds=(lb, ub), lsmr_tol='auto', max_iter=5000)
        res = (Gm @ r.x - dv) * W; chi2 = float(res @ res)
        # effective dof via the unconstrained hat-matrix trace (approximation)
        H = np.linalg.pinv(A.T @ A) @ (Gm * W[:, None]).T @ (Gm * W[:, None]); tr = float(np.trace(H))
        gcv = len(dv) * chi2 / (len(dv) - tr) ** 2 if len(dv) > tr else np.inf
        scan.append(dict(lam=lam, chi2=chi2, tr=tr, gcv=gcv, M0=moment(r.x)))
        if best is None or gcv < best['gcv']:
            best = dict(lam=lam, x=r.x, chi2=chi2, gcv=gcv, tr=tr, pred=Gm @ r.x, Gm=Gm)
    best['scan'] = pd.DataFrame(scan); print(best['scan'].round(3).to_string())
    return best


def moment(x):
    ss = x[0:2 * NP_:2]; ds = x[1:2 * NP_:2]; return MU * DX * DZ * 1e6 * np.hypot(ss, ds).sum()


summ = {}
# ---------- A coseismic
C = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gps_data_coseismic.txt', sep=r'\s+', skiprows=2, header=None,
                names=['sta', 'lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su'])
E, N = en(C.lat.values, C.lon.values); GA = greens(E, N); sgn = rl_sign(GA, E, N)
dA = C[['de', 'dn', 'du']].values; sA = np.c_[np.hypot(C.se, 0.0015), np.hypot(C.sn, 0.0015), np.hypot(C.su, 0.004)]   # floors 1.5 mm H / 4 mm U (model error)
bA = invert(GA, dA, sA, sgn, 3)
M0 = moment(bA['x']); summ['A'] = dict(n_sta=len(C), lam=bA['lam'], chi2=bA['chi2'], n_data=dA.size, eff_par=bA['tr'], M0=M0,
                                     Mw=(np.log10(M0) - 9.1) / 1.5, max_ss_m=float(bA['x'][0:2 * NP_:2].max()))
pd.DataFrame(dict(x0=[p[0] for p in PAT], z0=[p[1] for p in PAT], ss_m=bA['x'][0:2 * NP_:2], ds_m=bA['x'][1:2 * NP_:2])).to_csv(f'{OUT}/A_slip.csv', index=False)
pd.DataFrame(dict(sta=C.sta, E=E, N=N, de=dA[:, 0], dn=dA[:, 1], du=dA[:, 2], pe=bA['pred'][0::3], pn=bA['pred'][1::3], pu=bA['pred'][2::3])).to_csv(f'{OUT}/A_fit.csv', index=False)
print('A coseismic:', json.dumps(summ['A'], default=float))
# ---------- B postseismic M6.4 -> M7.0
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
Gn = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz'); Gn['t'] = pd.to_datetime(Gn.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
QD = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20', '2022-12-20', '2024-12-05'])
W1 = (pd.Timestamp('2022-12-22'), pd.Timestamp('2023-01-05')); W2 = (pd.Timestamp('2024-11-05'), pd.Timestamp('2024-12-04'))
rows = []; rng = np.random.default_rng(2)
_e, _n = en(S.lat.values, S.lon.values); S['d_epi'] = np.hypot(_e, _n)   # S.dist is from the LFE centroid, not the epicentre
sta_near = [s_ for s_ in S.index if S.loc[s_, 'd_epi'] <= 80 and s_ in set(Gn.sta)]
scale = 1000.0 if Gn.e.abs().median() < 5 else 1.0                       # -> mm
for s_ in sta_near:
    q = Gn[Gn.sta == s_].set_index('t').sort_index()
    tt = (q.index - pd.Timestamp('2015-01-01')).days.values / 365.25
    base = (q.index >= '2009-01-01') & (q.index < '2021-11-30')
    if base.sum() < 1500 or ((q.index >= W2[0]) & (q.index < W2[1])).sum() < 10 or ((q.index >= W1[0]) & (q.index < W1[1])).sum() < 5:
        continue
    r = {'sta': s_}
    for c in 'en':
        y = q[c].values * scale
        A = np.c_[np.ones(len(tt)), tt, np.sin(2 * np.pi * tt), np.cos(2 * np.pi * tt), np.sin(4 * np.pi * tt), np.cos(4 * np.pi * tt)]
        ok = base & np.isfinite(y)
        cf = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]; res = pd.Series(y - A @ cf, index=q.index).dropna()
        mw = lambda a, b: res[(res.index >= a) & (res.index < b)].mean()
        r['d' + c] = mw(*W2) - mw(*W1)
        L = W2[0] - W1[0]; d = []
        for _ in range(400):
            t0 = pd.Timestamp('2009-06-01') + pd.Timedelta(days=int(rng.uniform(0, (pd.Timestamp('2021-06-01') - pd.Timestamp('2009-06-01')).days - L.days - 40)))
            ends = [t0, t0 + L]   # 2-yr windows cannot avoid all quakes: only the two averaging windows must be >= 30 d from a quake
            if any(((QD > e_ - pd.Timedelta(days=30)) & (QD < e_ + pd.Timedelta(days=60))).any() for e_ in ends):
                continue
            v = mw(t0 + pd.Timedelta(days=0), t0 + (W1[1] - W1[0])), mw(t0 + L, t0 + L + (W2[1] - W2[0]))
            if np.isfinite(v).all():
                d.append(v[1] - v[0])
            if len(d) >= 150:
                break
        r['s' + c] = np.hypot(np.std(d), 1.0)
    rows.append(r)
P = pd.DataFrame(rows).set_index('sta'); P = P[np.isfinite(P[['de', 'dn', 'se', 'sn']]).all(1)]; E, N = en(S.loc[P.index, 'lat'].values, S.loc[P.index, 'lon'].values)
GB = greens(E, N)[:, :2] / 1e-3 * 1e-3 * 1e3                                  # m per m -> mm per m slip
dB = P[['de', 'dn']].values; sB = P[['se', 'sn']].values
ext = np.zeros((2 * len(P), 2)); ext[0::2, 0] = 1.0; ext[1::2, 1] = 1.0        # rigid translation (mm)
bB = invert(GB, dB, sB, sgn, 2, extra=ext)
# translation-only fit for comparison
At = ext / sB.reshape(-1)[:, None]; xt = np.linalg.lstsq(At, dB.reshape(-1) / sB.reshape(-1), rcond=None)[0]
chi2_t = float((((ext @ xt) - dB.reshape(-1)) / sB.reshape(-1)) ** 2 @ np.ones(2 * len(P)))
M0B = moment(bB['x']); summ['B'] = dict(n_sta=len(P), stations=list(P.index), lam=bB['lam'], chi2=bB['chi2'], chi2_translation_only=chi2_t,
                                       n_data=dB.size, eff_par=bB['tr'], M0=M0B, Mw=(np.log10(M0B) - 9.1) / 1.5 if M0B > 0 else None,
                                       max_ss_m=float(bB['x'][0:2 * NP_:2].max()), translation_mm=bB['x'][-2:].tolist())
pd.DataFrame(dict(x0=[p[0] for p in PAT], z0=[p[1] for p in PAT], ss_m=bB['x'][0:2 * NP_:2], ds_m=bB['x'][1:2 * NP_:2])).to_csv(f'{OUT}/B_slip.csv', index=False)
P.assign(E=E, N=N, pe=bB['pred'][0::2], pn=bB['pred'][1::2]).to_csv(f'{OUT}/B_fit.csv')
print('B postseismic:', json.dumps(summ['B'], default=float))
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
# ---------- figure
PF.style(); fig, AX = plt.subplots(2, 2, figsize=(20, 12), gridspec_kw=dict(width_ratios=[1.3, 1]))
for i, (lab, b, F, sc) in enumerate((('A  coseismic M6.4 (Shelly et al. GNSS offsets)', bA, pd.read_csv(f'{OUT}/A_fit.csv'), 200),
                                     ('B  M6.4 -> M7.0 (Jan 2023 - Dec 2024), trend and seasonal removed', bB, pd.read_csv(f'{OUT}/B_fit.csv'), 2000))):
    a = AX[i, 0]; ss = b['x'][0:2 * NP_:2].reshape(len(ZS), len(XS))
    im = a.imshow(ss * (100 if i == 0 else 1000), extent=(XS[0], XS[-1] + DX, ZS[-1] + DZ, ZS[0]), cmap='Reds', aspect='auto')
    fig.colorbar(im, ax=a, label='right-lateral slip (' + ('cm' if i == 0 else 'mm') + ')'); a.plot(0, 17.6, '*', ms=16, mfc=PF.STAR, mec='k')
    a.set_xlabel('along fault (km)'); a.set_ylabel('depth (km)'); a.set_title(lab, loc='left', fontsize=13, fontweight='bold')
    a2 = AX[i, 1]; de = F['de'] if 'de' in F else F['de']; scl = sc if i == 0 else 3
    if i == 0:
        a2.quiver(F.E, F.N, F.de * 1000, F.dn * 1000, scale=scl, color='k', width=0.004, label='observed')
        a2.quiver(F.E, F.N, F.pe * 1000, F.pn * 1000, scale=scl, color='r', width=0.004, label='model')
    else:
        a2.quiver(F.E, F.N, F.de, F.dn, scale=60, color='k', width=0.004, label='observed (mm)')
        a2.quiver(F.E, F.N, F.pe, F.pn, scale=60, color='r', width=0.004, label='model')
    a2.plot([-20 * u[0], 50 * u[0]], [-20 * u[1], 50 * u[1]], color='#E69F00', lw=3); a2.set_aspect('equal'); a2.legend(fontsize=10)
    a2.set_xlabel('east (km)'); a2.set_ylabel('north (km)')
fig.suptitle('Okada-type slip inversion on the Ferndale fault (first look, not reviewed)', fontsize=18, fontweight='bold')
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_okada_slip')

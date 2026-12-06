"""Feasibility of modelling slip on the 2022 M6.4 Ferndale fault from the GNSS-triangle areal strain series (user 2026-12-02).
Green's functions: 10 cm right-lateral strike slip on 5 x 5 km rectangular patches of the vertical Ferndale fault (trace fitted
to the aftershocks, az 72.3 deg, x -15..45 km along strike from the M6.4 epicentre, depth 5-30 km), each split into two triangles,
half-space (cutde, nu 0.25). Station displacements at the 13 PBO stations -> areal strain of the same 14 Delaunay triangles as
data/sci/gnss/areal_strain_triangles.csv.gz (linear strain from the three vertex displacements, as scripts/sci_gnss_areal_strain.py).
Noise: 1-sd change of each triangle series over windows of 60 d, 1 yr and 2 yr at random dates 2009-2021 (trend and seasonal
cycle of 2009-2021 removed first).
Outputs: data/sci/ferndale_areal_sensitivity/{G.csv, noise.csv, svd.csv}, figures/fd_areal_sensitivity.png."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
sys.path.append('/home/seismic/pylib')
import cutde.halfspace as HS  # noqa: E402
R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_areal_sensitivity'; os.makedirs(OUT, exist_ok=True); sys.argv = sys.argv[:1]
g = {}; s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(s[:s.index('Ev = pd.read_csv')], g)
xy, AZF, EPI, KX, KY = g['xy'], g['AZF'], g['EPI'], g['KX'], g['KY']
NU, SLIP = 0.25, 0.10
st = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
T = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True)
tri = [c.split('-') for c in T.columns]; STA = sorted({s for t in tri for s in t})
E = (st.loc[STA, 'lon'].values - EPI[1]) * KX; N = (st.loc[STA, 'lat'].values - EPI[0]) * KY   # km east / north of the epicentre
ua = np.radians(AZF); u = np.array([np.sin(ua), np.cos(ua)])                                     # along-strike unit vector (E, N)
patches = [(x0, z0) for x0 in range(-15, 45, 5) for z0 in range(5, 30, 5)]


def corners(x0, z0, dx=5, dz=5):
    p = [(x0, z0), (x0 + dx, z0), (x0 + dx, z0 + dz), (x0, z0 + dz)]
    return np.array([[px * u[0], px * u[1], -pz] for px, pz in p]) * 1e3      # m, z up


obs = np.ascontiguousarray(np.c_[E, N, np.zeros(len(E))] * 1e3)
Gd = []
for x0, z0 in patches:
    c = corners(x0, z0); tris = np.ascontiguousarray(np.array([c[[0, 1, 2]], c[[0, 2, 3]]]))
    sl = np.ascontiguousarray(np.array([[SLIP, 0, 0], [SLIP, 0, 0]]))           # strike-slip component (cutde sign: along v1)
    d = HS.disp_free(obs, tris, sl, NU)                                          # (nsta, 3) m
    Gd.append(d[:, :2])
Gd = np.array(Gd)                                                                # (npatch, nsta, 2)
# sign convention check: right-lateral = north side moves WSW relative to south side (strike az 72 -> ENE); verify with a far station
ix = {s_: i for i, s_ in enumerate(STA)}


def tri_areal(D):
    out = []
    for a, b, c_ in tri:
        X = np.array([[E[ix[k]], N[ix[k]]] for k in (a, b, c_)]) * 1e3; U = np.array([D[ix[k]] for k in (a, b, c_)])
        A = np.c_[np.ones(3), X]; ce = np.linalg.solve(A, U[:, 0]); cn = np.linalg.solve(A, U[:, 1])
        out.append((ce[1] + cn[2]) * 1e9)                                         # du_e/de + du_n/dn, nanostrain
    return np.array(out)


G = np.array([tri_areal(Gd[k]) for k in range(len(patches))]).T                    # (ntri, npatch) nstrain per 10 cm
pd.DataFrame(G, index=T.columns, columns=[f'x{x0}_z{z0}' for x0, z0 in patches]).to_csv(f'{OUT}/G.csv')
# noise from the data
Td = T['2009':'2021'].dropna(how='all'); t = (Td.index - Td.index[0]).days.values / 365.25
rng = np.random.default_rng(1); NZ = {}
for col in T.columns:
    y = Td[col].values * 1e9 if np.nanmax(np.abs(Td[col].values)) < 1 else Td[col].values
    m = np.isfinite(y); A = np.c_[np.ones(m.sum()), t[m], np.sin(2 * np.pi * t[m]), np.cos(2 * np.pi * t[m]), np.sin(4 * np.pi * t[m]), np.cos(4 * np.pi * t[m])]
    r = np.full(len(y), np.nan); r[m] = y[m] - A @ np.linalg.lstsq(A, y[m], rcond=None)[0]
    rs = pd.Series(r, index=Td.index).rolling('15D', center=True).median()
    NZ[col] = {}
    for L in (60, 365, 730):
        d = []
        for _ in range(300):
            t0 = Td.index[0] + pd.Timedelta(days=int(rng.uniform(0, (Td.index[-1] - Td.index[0]).days - L)))
            a, b = rs.asof(t0), rs.asof(t0 + pd.Timedelta(days=L))
            if np.isfinite(a) and np.isfinite(b):
                d.append(b - a)
        NZ[col][L] = np.std(d)
NZ = pd.DataFrame(NZ).T; NZ.columns = ['sd_60d', 'sd_1yr', 'sd_2yr']; NZ.to_csv(f'{OUT}/noise.csv')
W = G / NZ.sd_1yr.values[:, None]                                                   # SNR per 10 cm over 1 yr
sv = np.linalg.svd(W, compute_uv=False); pd.Series(sv).to_csv(f'{OUT}/svd.csv')
P = pd.DataFrame(patches, columns=['x0', 'z0']); P['max_abs_nstrain'] = np.abs(G).max(0); P['snr_1yr_best'] = np.abs(W).max(0)
P['snr_1yr_rss'] = np.sqrt((W ** 2).sum(0))
print('noise (nstrain):'); print(NZ.round(0).to_string())
print('\nper 10 cm slip on a 5x5 km patch: max |areal strain| (nstrain) and combined SNR over 1 yr (rss over triangles):')
print(P.pivot(index='z0', columns='x0', values='max_abs_nstrain').round(1).to_string())
print(P.pivot(index='z0', columns='x0', values='snr_1yr_rss').round(2).to_string())
print('\nsingular values of the noise-weighted G (per 10 cm per patch):', np.round(sv[:8], 2))
# uniform slip needed for 3-sigma detection over 1 yr on the whole 2022 rupture area (x 0-30, z 10-25) and on the Fortuna patch
for lab, sel in (('2022 rupture x 0-30, z 10-25', (P.x0 >= 0) & (P.x0 < 30) & (P.z0 >= 10) & (P.z0 < 25)),
                 ('Fortuna x 25-30, z 15-20', (P.x0 == 25) & (P.z0 == 15)), ('deep west x -15..0, z 15-30', (P.x0 < 0) & (P.z0 >= 15))):
    w = W[:, sel.values].sum(1); snr = np.sqrt((w ** 2).sum())
    print(f'{lab}: combined SNR per 10 cm (1 yr) {snr:.2f} -> 3-sigma detection needs ~{3 / snr * 10:.0f} cm in a year '
          f'(Mw ~{(np.log10(3e10 * sel.sum() * 25e6 * 0.3 / snr) - 9.1) / 1.5:.1f})')
fig, AX = plt.subplots(1, 2, figsize=(16, 5.5)); PF.style()
for a, col, lab in ((AX[0], 'max_abs_nstrain', 'max |areal strain| per 10 cm (nstrain)'), (AX[1], 'snr_1yr_rss', 'combined SNR per 10 cm, 1-yr changes')):
    M = P.pivot(index='z0', columns='x0', values=col); im = a.imshow(M.values, extent=(-15, 45, 30, 5), aspect='auto', cmap='viridis')
    fig.colorbar(im, ax=a, label=lab); a.set_xlabel('along fault (km)'); a.set_ylabel('depth (km)'); a.set_title(lab, loc='left', fontsize=12)
fig.suptitle('Can the GNSS-triangle areal strain see slip on the Ferndale fault? (10 cm right-lateral slip per 5 x 5 km patch)', fontsize=14, fontweight='bold')
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_areal_sensitivity')

#!/usr/bin/env python3
"""Code-review checks (Fable, 2026-12-03) for scripts/sci_fortuna2014_sse.py. Read-only use of the script's functions; writes nothing
except stdout. Does NOT run the real stage."""
import os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fortuna2014_sse as S
import sci_gnss as G
A, DR, S0 = S.A, S.DR, S.S0
z = np.load(f'{S.OUT}/offsets_cache.npz', allow_pickle=True); D = {k: z[k] for k in z.files}; D['sta'] = D['sta'].astype(str)  # cache holds an object array (script bug: real stage np.load will fail)
mjd2 = lambda m: (pd.Timestamp('1858-11-17') + pd.to_timedelta(m, 'D')).date()

print('== (1) template years (must exclude 2013-14) ==')
for c in D['year_cfg']:
    print('  ref', mjd2(c[0]), mjd2(c[1]), 'tgt', mjd2(c[2]), mjd2(c[3]))
e0, e1 = S.mj(S.EXCL[0]), S.mj(S.EXCL[1])
print('  any year cfg overlapping 2013-09-01..2014-03-10:', any(c[3] >= e0 and c[0] <= e1 for c in D['year_cfg']))
print('  template_n per comp: min/median', D['template_n'].min(0), np.median(D['template_n'], 0))
nc = D['null_cfg']; print('  null configs', len(nc), 'overlapping EXCL:', int(np.sum((nc[:, 3] >= e0) & (nc[:, 0] <= e1))))

print('== (2) obs vs onset re-check DecJan offsets ==')
R = pd.read_csv('/home/seismic/LFE/data/sci/fortuna2014_onset/gnss_offsets.csv')
print('  configs in re-check file:', R.config.unique())
for v in S.VARIANTS:
    r = R[(R.config == 'DecJan') & (R.variant == v)].set_index('sta')
    o = pd.DataFrame(D[f'obs_{v}'], index=D['sta'], columns=['e', 'n', 'u'])
    j = o.index.intersection(r.index)
    print(f'  {v}: stations script {np.isfinite(o.e).sum()} / re-check {r.dE.notna().sum()} / common {len(j)}; '
          f'max|diff| E {np.nanmax(np.abs(o.loc[j, "e"] - r.loc[j, "dE"])):.4f} U {np.nanmax(np.abs(o.loc[j, "u"] - r.loc[j, "dU"])):.4f}; '
          f'sd ratio E (script/re-check) median {np.nanmedian(np.nanstd(D[f"null_{v}"], 0)[:, 0][np.isin(D["sta"], j)] / r.loc[D["sta"][np.isin(D["sta"], j)], "sdE"].values):.3f}')

print('== (3) Green functions: sign / direction ==')
M, RG, LG, sgn = S.greens(D)
print('  M5 sign check:', sgn)
near = (np.hypot((M.lon - A.FORT[1]) * 111.195 * np.cos(np.radians(40.6)), (M.lat - A.FORT[0]) * 111.195) <= S.NEAR_KM).values
for r in S.REGIONS:
    for d_ in S.DIRS:
        g = RG[r][d_]; print(f'  {r:7s} {d_:4s} netE {np.median(g[:, 0]):+.4f} netN {np.median(g[:, 1]):+.4f} netU {np.median(g[:, 2]):+.4f} '
                             f'nearE {np.median(g[near, 0]):+.4f} nearU {np.median(g[near, 2]):+.4f} per mm')
geo, gr = S.H.load_s0(); F = geo['ftris']; (c1, nv), (c2, _) = S0.interface_comps(F)[0]
az = np.degrees(np.arctan2(c1[:, 0], c1[:, 1])) % 360
print(f'  S0 c1 azimuth median {np.median(az):.1f}, c1_z>0 frac {np.mean(c1[:, 2] > 0):.2f}, nv_z>0 frac {np.mean(nv[:, 2] > 0):.2f}, |c1.c2| max {np.abs(np.sum(c1 * c2, 1)).max():.1e}')
# is G_int built with the same comps? recompute a few columns
idx = np.array([list(gr['sta']).index(s) for s in M.sta]); obs = np.c_[gr['sta_e'][idx], gr['sta_n'][idx]]
k = np.arange(0, len(F), max(1, len(F) // 15))
Gk = S0.greens(obs, F[k], [(c1[k], nv[k]), (c2[k], nv[k])])
print('  G_int vs recomputed (c1,c2) max rel diff:', float(np.abs(gr['G_int'][idx][:, :, k, :] - Gk).max() / np.abs(Gk).max()))
# tremor: stations above / near the patch must move up-dip (west) and up for thrust
g = RG['tremor']['geom']; ok = A.rect_green(M, g.lat, g.lon, g.dep, g.strike, g.dip, g.L, g.W, [90.0])[0]
dpat = np.hypot((M.lon - g.lon) * 111.195 * np.cos(np.radians(40.5)), (M.lat - g.lat) * 111.195).values
for lo_, hi_ in ((0, 30), (30, 60), (60, 200)):
    m = (dpat >= lo_) & (dpat < hi_)
    if m.any():
        print(f'  tremor thrust rake 90, stations {lo_}-{hi_} km from patch centre (n {m.sum()}): E {np.median(ok[m, 0]):+.2f} U {np.median(ok[m, 2]):+.2f} mm/m')
print(f'  tremor geometry: strike {g.strike:.0f} dip {g.dip:.0f} dep {g.dep:.1f} L {g.L} W {g.W}; rake_conv {RG["tremor"]["rake_conv"]:.1f}')

print('== (4) load leakage into the CME (far-station median) ==')
Mall = pd.read_csv(f'{G.OUT}/station_meta.csv'); Mf = Mall[Mall.set == 'far'].reset_index(drop=True)
LGf = A.green_load(Mf); fmed = np.median(LGf, 0)
print(f'  LG per m unloading: near median E {np.median(LG[:, 0]):+.2f} N {np.median(LG[:, 1]):+.2f} U {np.median(LG[:, 2]):+.2f}; '
      f'far ({len(Mf)}) median E {fmed[0]:+.2f} N {fmed[1]:+.2f} U {fmed[2]:+.2f} mm')
LGc = LG - fmed
for nm, L_ in (('full LG (script)', LG), ('CME-removed LG', LGc)):
    wU, wE = S.OBS_U_ANOM / np.median(L_[:, 2]), S.OBS_E_ANOM / np.median(L_[:, 0])
    print(f'  {nm}: water for U +0.8 = {1e3 * wU:.0f} mm (E {np.median(wU * L_[:, 0]):+.2f}); water for E -0.71 = {1e3 * wE:.0f} mm (U {np.median(wE * L_[:, 2]):+.2f})')

print('== (5) Coulomb sign tests (script resolve / stress_tensor; DR.Rect source; positive = towards failure) ==')
a = np.radians(72.3); st = np.array([np.sin(a), np.cos(a), 0.0])
src = DR.Rect(0.0, 0.0, 18.0, 72.3, 89.9, 0.0, 10.0, 6.0, 1.0)                    # rake 0 = left-lateral (Aki-Richards)
p = np.array([[8.0 * st[0], 8.0 * st[1], -18.0]])                                  # on strike, 3 km beyond the tip
sig = S.stress_tensor(DR.strain_fd([src], p)[0]); tau, sn = S.resolve(sig, None, 'vertical_LL', 72.3)
print(f'  LL source, receiver beyond tip on same plane: dtau {tau / 1e3:+.1f} kPa (expect +)')
p2 = np.array([[0.0 - 3 * np.cos(a) * 0, 0.0, -18.0]]) + np.array([[-np.cos(a) * 1.5, np.sin(a) * 1.5, 0]])     # 1.5 km to the north side, mid-fault
sig = S.stress_tensor(DR.strain_fd([src], p2)[0]); print(f'  LL source, receiver 1.5 km off-fault mid-patch: dtau {S.resolve(sig, None, "vertical_LL", 72.3)[0] / 1e3:+.1f} kPa (expect -, stress shadow)')
recs = S.receivers(); r0 = recs[len(recs) // 2]
nv0, sl0 = r0['slab_nv'], r0['slab_slip']
strike_s = (np.degrees(np.arctan2(-nv0[1], -nv0[0])) + 90) % 360                # dip direction = horizontal of -nv ... strike = dipdir - 90
dipdir = np.degrees(np.arctan2(nv0[0], nv0[1])) % 360                            # upward normal tilts towards the dip direction
dip = np.degrees(np.arccos(nv0[2]))
print(f'  receiver slab plane: nv {np.round(nv0, 3)}, dip dir {dipdir:.0f}, dip {dip:.1f}; slab_slip az {np.degrees(np.arctan2(sl0[0], sl0[1])) % 360:.0f} z {sl0[2]:+.3f}; sl.nv {sl0 @ nv0:.1e}')
stk = (dipdir - 90) % 360
th = DR.Rect(0.0, 0.0, 30.0, stk, dip, 90.0, 20.0, 10.0, 1.0)                    # thrust, rake 90
ddv = np.array([np.sin(np.radians(dipdir)) * np.cos(np.radians(dip)), np.cos(np.radians(dipdir)) * np.cos(np.radians(dip)), -np.sin(np.radians(dip))])
pu = (np.array([0, 0, -30.0]) - 8.0 * ddv)[None]                                  # 3 km up-dip of the upper tip, on the plane
sig = S.stress_tensor(DR.strain_fd([th], pu)[0]); print(f'  thrust source, receiver up-dip beyond tip: slab-top dtau {S.resolve(sig, r0, "slab", 72.3)[0] / 1e3:+.1f} kPa (expect +)')
# unclamping sign: tensile opening source perpendicular to the vertical plane should give dsn > 0 on a parallel receiver? use simple check: uniaxial tension
sig = np.diag([1e3, 1e3, 0.0]); print(f'  pure horizontal tension 1 kPa: dsn vertical {S.resolve(sig, None, "vertical_LL")[1]:+.0f} Pa (expect +1000)')

print('== (6) drought injection with a CME-consistent load (resid, primary base; null subset) ==')
ns = len(M); rng = np.random.default_rng(7)
C = pd.read_csv(f'{G.OUT}/cme.csv.gz').set_index('mjd').reindex(np.arange(A.SPAN[0], A.SPAN[1] + 1))
days = C.index.values; cme = C[['cme_e', 'cme_n', 'cme_u']].values
cme_off = np.nanmean(np.array([S.offs(days, np.repeat(cme[:, None, :], ns, 1), c) for c in D['year_cfg']]), 0)
for v in S.VARIANTS:
    Nl = D[f'null_{v}']; s = np.nanstd(Nl, 0).ravel(); sel = rng.choice(len(Nl), 200, replace=False)
    tm = D['template'] if v == 'resid' else D['template'] + cme_off
    base_s = S.cols_base(ns, D['template'], LG, 'primary'); base_c = S.cols_base(ns, tm, LG, 'primary')
    mx_s = np.array([S.sse_scan(Nl[i].ravel(), s, base_s, RG)['max'] for i in sel]); T_s = np.percentile(mx_s, 95)
    mx_c = np.array([S.sse_scan(Nl[i].ravel(), s, base_c, RG)['max'] for i in sel]); T_c = np.percentile(mx_c, 95)
    Linj = LGc if v == 'resid' else LG
    for which in ('U', 'E'):
        w = (S.OBS_U_ANOM / np.median(Linj[:, 2])) if which == 'U' else (S.OBS_E_ANOM / np.median(Linj[:, 0]))
        h_script = np.mean([S.sse_scan((Nl[i] + S.drought_scale(LG, which) * LG).ravel(), s, base_s, RG)['max'] > T_s for i in sel])
        h_fix = np.mean([S.sse_scan((Nl[i] + w * Linj).ravel(), s, base_c, RG)['max'] > T_c for i in sel])
        print(f'  {v:9s} sized to {which}: T95 script {T_s:.1f} / fixed {T_c:.1f}; false SSE: script-like {h_script:.2f}, CME-consistent load+template {h_fix:.2f} (water {1e3 * w:.0f} mm)')
    # what does the template look like vs the uniform-land load? correlation after translation
    def detr(x):
        x = x.copy(); x[:, :2] -= np.nanmedian(x[:, :2], 0); return x
    tt, ll = detr(tm), detr(Linj)
    ok = np.isfinite(tt) & np.isfinite(ll)
    print(f'  {v}: corr(template, load) after horizontal translation: {np.corrcoef(tt[ok], ll[ok])[0, 1]:+.2f}; template median E {np.nanmedian(tm[:, 0]):+.2f} U {np.nanmedian(tm[:, 2]):+.2f}')

print('== (7) observed network U vs null, and the load amplitude the data pick with BOTH load shapes free ==')
print('  stations with template_n < 5 (E):', int(np.sum(D['template_n'][:, 0] < 5)), 'of', len(D['sta']))
for v in S.VARIANTS:
    o = D[f'obs_{v}']; Nl = D[f'null_{v}']; s = np.nanstd(Nl, 0).ravel()
    nu = np.nanmedian(Nl[:, :, 2], 1); ne = np.nanmedian(Nl[:, :, 0], 1)
    print(f'  {v}: obs netE {np.nanmedian(o[:, 0]):+.2f} (null sd {np.nanstd(ne):.2f}); obs netU {np.nanmedian(o[:, 2]):+.2f} (null sd {np.nanstd(nu):.2f})')
    tm = D['template'] if v == 'resid' else D['template'] + cme_off; Lx = LGc if v == 'resid' else LG
    T = [np.kron(np.ones(ns), np.eye(3)[k]) for k in range(3)]
    for nm, cols in (('T_EN+tmpl+LG', [T[0], T[1], np.nan_to_num(tm).ravel(), Lx.ravel()]),):
        x, chi, Cv = S.fit(o.ravel(), s, cols)
        print(f'    {nm}: template amp {x[2]:+.3f}+-{np.sqrt(Cv[2, 2]):.3f}, water deficit {1e3 * x[3]:+.0f}+-{1e3 * np.sqrt(Cv[3, 3]):.0f} mm; chi2 {chi:.1f}')
        sc = S.sse_scan(o.ravel(), s, cols, RG); print(f'    region-max dchi2 with both loads free: {sc["max"]:.1f}  (real-data peek of the statistic only, no p computed)')
print('done')

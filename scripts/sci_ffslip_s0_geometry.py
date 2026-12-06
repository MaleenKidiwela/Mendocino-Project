#!/usr/bin/env python3
"""Ferndale slip history, stage S0: geometry and Green's functions (2026-12-03; plans/ferndale_slowslip_final_plan.md S0,
check plans/ferndale_slowslip_final_check.md must-fixes 1-3). NOT REVIEWED (Fable code review next).

Purpose
- ONE coordinate frame for everything (must-fix 1): local east/north km with the origin at O = foot of the 2022 M6.4 epicentre
  on the aftershock trace line (fault frame of scripts/poster_ferndale_fault_slip.py: az 72.3 deg, x along strike +ENE,
  y across strike +NNW; equirectangular projection about EPI with KX = 111.195 cos 40.55). Stations, meshes, fault panels and
  distant-quake sources all go through en()/to_xy() below; a test checks that to_xy() equals the poster's xy().
- Sign convention (must-fix 2): LL = left-lateral = 2022 coseismic sense = the NORTH side (+y) moves WSW (-x) relative to the
  south side. (scripts/sci_fd_okada_inversion.py calls this sense 'RL'; not reused.) Tests run before anything else.
- Surfaces (plan 1.1):
  b, c  interface north / south of the Ferndale line (y = 0 extended across the whole interface). Smooth Slab2 (Gaussian
        sigma 3 km), extended updip to the deformation front with McCrory et al. 2012 (offset to match Slab2 at its western
        edge, which is at ~124.85 W), south limit = Slab2 slab edge (and lat >= 40.40 N in the offshore extension), north to
        41.3 N, east to 123.0 W, down to 35 km. Variants --surface mccrory | bloch (Bloch 2023 top of the low-velocity layer
        where defined) for sensitivity runs.
        Node grid in the fault frame: 5 km spacing for x -30..60 and |y| <= 10 km, 10 km elsewhere; two triangles per quad;
        the row y = 0 is a mesh line, so no triangle crosses the trace. Each coarse triangle is subdivided (nsub^2 fine
        triangles, depth from the curved surface) for the Green's functions; slip on the coarse nodes is linear inside a
        coarse triangle (hat functions evaluated at fine-triangle centroids).
        Epoch I (to 2022-12-20): b + c share the nodes on y = 0 (one continuous surface, smoothing across the trace).
        Epoch II: the y = 0 nodes are duplicated (b copy, c copy) and edges crossing the trace are dropped.
  a     Ferndale fault in the slab: vertical, az 72.3, x -20..45 km, from the interface down to A_BOT = 30 km (plan table;
        the stage brief said ~25 km: the bottom row spans 25-30 km where the interface is deep, so rows can be dropped later),
        5-km columns x 3 rows (equal thirds of interface..A_BOT).
  u     upper-plate extension: vertical, same trace, 2 km -> interface, 5-km columns x 3 rows. Top of a = bottom of u = the
        interface nodes on y = 0 (same vertices).
  s1    Fortuna 2014 swarm patch: vertical fault-parallel, y 0, x 26-32 km, 17-19 km.
  s2    2015-16 swarm patch: vertical fault-parallel, y -4, x 6-12 km, 15-20 km.
        NOTE (code review should-fix i): s1 lies in the plane of the a/u panels at the junction; in Epoch II its columns nearly
        duplicate a/u columns there -> never free s1 and the a/u panels at x 25-35 together (S5).
- Slip components (unit slip = 1 m, displacement in m -> G is dimensionless; mm/yr slip -> mm/yr velocity):
  interface 'c1' = hanging wall (NA) moves relative to the slab along the in-plane projection of az CONV_AZ+180 (235: forward /
             thrust sense; backslip = -c1), 'c2' = in-plane perpendicular, hanging wall toward ~az 145.
  a, u, s1, s2: 'll' = north side moves -x (left-lateral), 'nup' = north side moves up.
- Green's functions: cutde half-space TDE (nu 0.25), at every GNSS site in data/sci/gnss/stations.csv (near + far) and at the
  Shelly et al. (2024) coseismic and 2-month GNSS sites.
- Distant-quake patterns for S1 (must-fix 3 of the check): rectangular sources at the USGS ComCat hypocentres with the USGS W-phase
  (Mww) nodal plane (fetched 2026-12-03): 2010-01-10 M6.5 nc71338066 (53/84/-1), 2014-03-10 M6.8 nc72182046 (228/82/-14),
  2016-12-08 M6.6 us20007z6r (95/81/-158); Wells & Coppersmith (1994) strike-slip length/width, uniform slip = M0/(mu L W),
  mu 30 GPa. Pattern = E/N/U displacement (mm) for that coseismic-equivalent slip; S1 multiplies it by one network amplitude
  and log(1 + dt/tau).
Inputs: data/slab/cas_slab2_dep_02.24.18.xyz; data/slab/mccrory/.../Modeled_slab_XYZ_Grid_GCS_WGS84.txt;
  data/slab/bloch2023/grids_masked/t_depth_masked.nc (variant); data/sci/gnss/stations.csv;
  data/faults/ffm/shelly2024/{gps_data_coseismic.txt,gnss_displacements_122122_022823.txt}; data/maps/coast_ne10m_mtj.csv.
Outputs (data/sci/ferndale_slip/, or .../smoke/ with --smoke):
  s0_geometry.npz   nodes, coarse triangles, fine triangles + parent + barycentric weights, Epoch I/II node maps and edges,
                    fault/swarm panels, frame constants;
  s0_greens.npz     station table + G arrays [station, E/N/U, element, component];
  s0_quake_patterns.csv, s0_checks.json; figures/ffslip_s0_mesh[_smoke].png (quick look).
  load_geometry() / load_greens() / laplacian() helpers for later stages (import this module).
Usage: nice -n 10 python -I scripts/sci_ffslip_s0_geometry.py [--smoke] [--surface slab2|mccrory|bloch] [--nsub 4]
       (--smoke: 10 stations, nsub 2 and 4, writes to .../smoke/).
"""
import os
import sys
import json
import argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator   # noqa: E402
from scipy.ndimage import gaussian_filter                                # noqa: E402
# cutde location (code review must-fix 6): ONE constant, overridable by the environment variable CUTDE_PATH. Currently another
# session's /tmp copy; since 2026-12-03 installed permanently in /home/seismic/pylib (cutde 26.3.6 + mako, markupsafe; uses the lfe numpy 2.4.6).
CUTDE_PATH = os.environ.get('CUTDE_PATH', '/home/seismic/pylib')
if os.path.isdir(CUTDE_PATH):
    sys.path.append(CUTDE_PATH)
try:
    import cutde.halfspace as HS                                         # noqa: E402
except ImportError as _e:
    raise SystemExit(f'cutde not importable ({_e}). Expected it in CUTDE_PATH = {CUTDE_PATH} '
                     f'({"exists" if os.path.isdir(CUTDE_PATH) else "MISSING"}). Install the wheel cutde==26.3.6 (cp311, needs mako) '
                     f'there or into the lfe env, or set CUTDE_PATH.')

R0 = '/home/seismic/LFE'
OUT0 = f'{R0}/data/sci/ferndale_slip'
NU = 0.25
CONV_AZ = 55.0                     # Gorda-NA convergence azimuth (deg), fixed (plan 1.3)
A_BOT, U_TOP = 30.0, 2.0           # slab-fault bottom, upper-plate extension top (km)
FX0, FX1, FDX = -20.0, 45.0, 5.0   # fault columns along x
ZMAX, LATMAX, LONMAX = 35.0, 41.3, -123.0
EXT_LATMIN = 40.40                 # south limit of the McCrory updip extension (Mendocino FZ offshore)

# ---------------- one coordinate frame (must-fix 1) ----------------
_g = {}
_src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(_src[:_src.index('Ev = pd.read_csv')], _g)                         # EPI, KX, KY, U, V, O, AZF, xy()
EPI, KX, KY, U, V, O, AZF = (_g[k] for k in ('EPI', 'KX', 'KY', 'U', 'V', 'O', 'AZF'))
U = np.asarray(U, float); V = np.asarray(V, float); O = np.asarray(O, float)
# frame guard (code review should-fix j): the frame comes from exec of the poster script; stop if it moved
O_EXPECTED = np.array([0.4218792674690537, -1.3221795215457184])        # km, value of 2026-12-03
assert abs(AZF - 72.3) <= 0.05 and np.abs(O - O_EXPECTED).max() < 1e-3, f'fault frame changed: AZF {AZF}, O {O}'


def en(lat, lon):
    """km east, north of the on-trace origin O (the only origin used in this project stage)."""
    return (np.asarray(lon, float) - EPI[1]) * KX - O[0], (np.asarray(lat, float) - EPI[0]) * KY - O[1]


def ll_of_en(e, n):
    return EPI[0] + (np.asarray(n) + O[1]) / KY, EPI[1] + (np.asarray(e) + O[0]) / KX       # lat, lon


def en2xy(e, n):
    return e * U[0] + n * U[1], e * V[0] + n * V[1]


def xy2en(x, y):
    return x * U[0] + y * V[0], x * U[1] + y * V[1]


def to_xy(lat, lon):
    return en2xy(*en(lat, lon))


def ll_of_xy(x, y):
    return ll_of_en(*xy2en(np.asarray(x, float), np.asarray(y, float)))


def p3(x, y, z):
    """fault-frame (x, y km; depth z km, positive down) -> cutde ENU metres"""
    e, n = xy2en(np.asarray(x, float), np.asarray(y, float))
    return np.stack([e * 1e3, n * 1e3, -np.asarray(z, float) * 1e3], -1)


# ---------------- cutde slip convention, calibrated numerically ----------------
def _tde_basis(tris):
    nv = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); nv /= np.linalg.norm(nv, axis=1)[:, None]
    s = np.cross([0, 0, 1.], nv); ns = np.linalg.norm(s, axis=1)
    if np.any(ns < 1e-6):
        raise ValueError('horizontal triangle: strike vector undefined in this helper')
    s /= ns[:, None]; d = np.cross(nv, s)
    return nv, s, d


def _calibrate():
    """jump = u(side the TDE normal points to) - u(other side) for local strike-slip 1: returns +1 if jump = +s, -1 if -s"""
    tri = np.array([[[0, 0, -2000.], [3000, 0, -2000.], [1000, 2000, -3500.]]])
    nv, s, d = _tde_basis(tri); c = tri[0].mean(0); eps = 0.5
    ob = np.ascontiguousarray(np.array([c + eps * nv[0], c - eps * nv[0]]))
    u = HS.disp_free(ob, tri, np.array([[1., 0, 0]]), NU); jump = u[0] - u[1]
    sg = float(np.sign(jump @ s[0]))
    assert abs(abs(jump @ s[0]) - 1) < 1e-3 and abs(jump @ d[0]) < 1e-3, f'cutde calibration failed: jump {jump}'
    return sg


CUTDE_SIGN = _calibrate()


def local_slip(tris, b, side):
    """cutde TDCS components (strike, dip, tensile) such that the block on the side 'side' (vector(s) pointing into that block)
    moves by b (global ENU) relative to the block on the other side."""
    tris = np.asarray(tris, float); nv, s, d = _tde_basis(tris)
    b = np.broadcast_to(np.asarray(b, float), nv.shape); side = np.broadcast_to(np.asarray(side, float), nv.shape)
    sg = np.sign(np.sum(nv * side, 1)); assert np.all(sg != 0)
    bl = b * (sg * CUTDE_SIGN)[:, None]
    return np.ascontiguousarray(np.c_[np.sum(bl * s, 1), np.sum(bl * d, 1), np.sum(bl * nv, 1)])


def greens(obs_en, tris, comps):
    """obs_en (n, 2) km; tris (m, 3, 3) m; comps = list of (b (m,3), side (m,3)) -> G (n, 3, m, ncomp), dimensionless (m/m)"""
    obs = np.ascontiguousarray(np.c_[obs_en[:, 0] * 1e3, obs_en[:, 1] * 1e3, np.zeros(len(obs_en))])
    tris = np.ascontiguousarray(tris, dtype=float)
    G = np.zeros((len(obs), 3, len(tris), len(comps)))
    for a0 in range(0, len(tris), 2000):                                  # chunks keep the matrix small
        sl = slice(a0, a0 + 2000); D = HS.disp_matrix(obs, tris[sl], NU)  # (n, 3, m, 3)
        for k, (b, side) in enumerate(comps):
            G[:, :, sl, k] = np.einsum('nkmj,mj->nkm', D, local_slip(tris[sl], b[sl], side[sl]))
    return G


# ---------------- interface surface ----------------
def _interp_xy(lat, lon, z, maxd):
    """linear interpolation in the fault frame, limited to the model's own footprint (nearest model node within maxd km;
    LinearNDInterpolator alone would fill the convex hull across the slab edge)"""
    from scipy.spatial import cKDTree
    m = (lat > 39.3) & (lat < 42.0) & (lon > -126.5) & (lon < -122.0) & np.isfinite(z)
    x, y = to_xy(lat[m], lon[m]); f = LinearNDInterpolator(np.c_[x, y], z[m]); kd = cKDTree(np.c_[x, y])

    def g(X, Y):
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float)); v = f(X, Y)
        d = kd.query(np.c_[X.ravel(), Y.ravel()])[0].reshape(X.shape); return np.where(d <= maxd, v, np.nan)
    return g


def interface_surface(kind='slab2', h=1.0, sigma=3.0):
    """returns zf(x, y) -> depth km (NaN outside), plus the grid used and flags"""
    S2 = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'z'])
    S2['lon'] -= 360; S2 = S2[np.isfinite(S2.z)]
    M = pd.read_csv(f'{R0}/data/slab/mccrory/DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt')
    M = M[np.isfinite(M.Depth_km)]
    fs2 = _interp_xy(S2.lat.values, S2.lon.values, -S2.z.values, 4.0)          # 0.05 deg grid
    fmc = _interp_xy(M.Latitude.values, M.Longitude.values, -M.Depth_km.values, 6.5)   # 0.083 deg grid
    gx = np.arange(-140, 220 + h / 2, h); gy = np.arange(-90, 170 + h / 2, h); GX, GY = np.meshgrid(gx, gy)
    glat, glon = ll_of_xy(GX, GY)
    z2 = fs2(GX, GY); zm = fmc(GX, GY)
    # Slab2 western edge per latitude row (0.05 deg rows) and the McCrory - Slab2 offset there
    sb = S2[(S2.lat > 39.8) & (S2.lat < 41.6)]
    rows = sb.groupby(sb.lat.round(3)).lon.min(); wlat, wlon = rows.index.values, rows.values
    zedge2 = fs2(*to_xy(wlat, wlon)); zedgem = fmc(*to_xy(wlat, wlon)); off = zedge2 - zedgem
    okd = np.isfinite(off); off_f = lambda la: np.interp(la, wlat[okd], off[okd])          # noqa: E731
    west = glon < np.interp(glat, wlat, wlon)
    ext = ~np.isfinite(z2) & np.isfinite(zm) & west & (glat >= EXT_LATMIN)
    z = np.where(np.isfinite(z2), z2, np.where(ext, zm + off_f(glat), np.nan))
    if kind == 'mccrory':
        z = np.where(np.isfinite(z) & np.isfinite(zm), zm, z)               # same domain, McCrory depths
    elif kind == 'bloch':
        import h5py
        hf = h5py.File(f'{R0}/data/slab/bloch2023/grids_masked/t_depth_masked.nc', 'r')
        lo, la = np.meshgrid(hf['lon'][:], hf['lat'][:]); zb = np.abs(np.array(hf['z'][:], float))
        fb = _interp_xy(la.ravel(), lo.ravel(), zb.ravel(), 6.0); zbl = fb(GX, GY)
        z = np.where(np.isfinite(z) & np.isfinite(zbl), zbl, z)
    dom = np.isfinite(z)
    w = gaussian_filter(dom.astype(float), sigma / h); zs = gaussian_filter(np.where(dom, z, 0.0), sigma / h)
    zs = np.where(dom, zs / np.maximum(w, 1e-6), np.nan)                 # normalised convolution, domain unchanged
    f = RegularGridInterpolator((gy, gx), zs, bounds_error=False, fill_value=np.nan)
    fext = RegularGridInterpolator((gy, gx), ext.astype(float), bounds_error=False, fill_value=0.0, method='nearest')
    zf = lambda x, y: f(np.c_[np.ravel(y), np.ravel(x)]).reshape(np.shape(x))        # noqa: E731
    isext = lambda x, y: fext(np.c_[np.ravel(y), np.ravel(x)]).reshape(np.shape(x)) > 0.5   # noqa: E731
    return zf, isext


# ---------------- meshes ----------------
def node_axes():
    xs = np.unique(np.r_[np.arange(-140, -30, 10.), np.arange(-30, 60.1, 5.), np.arange(70, 221, 10.)])
    ys = np.unique(np.r_[np.arange(-90, -10, 10.), np.arange(-10, 10.1, 5.), np.arange(20, 171, 10.)])
    return xs, ys


def coast_west_lon():
    c = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    return lambda lat: np.array([c.lon[np.abs(c.lat - la) < 0.03].min() if (np.abs(c.lat - la) < 0.03).any() else np.nan
                                 for la in np.ravel(lat)])


def build_interface(zf, isext, nsub=4, node_axes_=node_axes):
    xs, ys = node_axes_(); NX, NY = len(xs), len(ys)
    GX, GY = np.meshgrid(xs, ys); Z = zf(GX, GY); la, lo = ll_of_xy(GX, GY)
    inside = np.isfinite(Z) & (Z <= ZMAX) & (la <= LATMAX) & (lo <= LONMAX)
    quads = [(j, i) for j in range(NY - 1) for i in range(NX - 1)
             if inside[j, i] and inside[j, i + 1] and inside[j + 1, i] and inside[j + 1, i + 1]]
    used = np.zeros_like(inside)
    for j, i in quads:
        used[j:j + 2, i:i + 2] = True
    nid = -np.ones((NY, NX), int); nid[used] = np.arange(used.sum())
    nodes = np.c_[GX[used], GY[used], Z[used]]
    tri = []
    for j, i in quads:
        a, b, c, d = nid[j, i], nid[j, i + 1], nid[j + 1, i + 1], nid[j + 1, i]
        tri += [[a, b, c], [a, c, d]]
    tri = np.array(tri)
    cy = nodes[tri, 1].mean(1); surf = np.where(cy > 0, 'b', 'c')
    assert np.all((nodes[tri, 1] >= -1e-9).all(1) | (nodes[tri, 1] <= 1e-9).all(1)), 'a coarse triangle crosses y = 0'
    # fine subdivision (barycentric grid), depth from the curved surface
    bary, ftri_b = [], []
    for p in range(nsub + 1):
        for q in range(nsub + 1 - p):
            bary.append((p, q, nsub - p - q))
    bary = np.array(bary, float) / nsub; idx = {tuple(np.round(b_ * nsub).astype(int)): k for k, b_ in enumerate(bary)}
    for p in range(nsub):
        for q in range(nsub - p):
            r = nsub - p - q
            ftri_b.append([idx[(p, q, r)], idx[(p + 1, q, r - 1)], idx[(p, q + 1, r - 1)]])
            if p + q < nsub - 1:
                ftri_b.append([idx[(p + 1, q, r - 1)], idx[(p + 1, q + 1, r - 2)], idx[(p, q + 1, r - 1)]])
    ftri_b = np.array(ftri_b)
    F, parent, fbary = [], [], []
    for t, (a, b, c) in enumerate(tri):
        P = nodes[[a, b, c], :2]; xyv = bary @ P; zv = zf(xyv[:, 0], xyv[:, 1])
        for n, o in ((a, 0), (b, 1), (c, 2)):                            # exact node depths at the corners
            zv[np.argmax(bary[:, o])] = nodes[n, 2]
        assert np.all(np.isfinite(zv)), 'NaN depth inside a kept triangle'
        for ft in ftri_b:
            F.append(p3(xyv[ft, 0], xyv[ft, 1], zv[ft])); parent.append(t); fbary.append(bary[ft].mean(0))
    F = np.array(F); parent = np.array(parent); fbary = np.array(fbary)
    # orientation: all fine triangles with upward normals (needed by nothing in cutde, but keeps 'side' tests simple)
    nv = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]); flip = nv[:, 2] < 0; F[flip] = F[flip][:, [0, 2, 1]]
    # Epoch I / II node sets
    on0 = np.isclose(nodes[:, 1], 0.0)
    n1 = len(nodes); copy_c = -np.ones(n1, int); copy_c[on0] = n1 + np.arange(on0.sum())
    tri2 = tri.copy()
    for t in np.where(surf == 'c')[0]:
        for k in range(3):
            if on0[tri[t, k]]:
                tri2[t, k] = copy_c[tri[t, k]]
    nodes2_src = np.r_[np.arange(n1), np.where(on0)[0]]                  # Epoch II node -> source node
    nsurf1 = np.where(on0, 'bc', np.where(nodes[:, 1] > 0, 'b', 'c'))
    nsurf2 = np.r_[np.where(on0, 'b', np.where(nodes[:, 1] > 0, 'b', 'c')), np.full(on0.sum(), 'c')]
    # drop orphan Epoch II nodes (code review should-fix h: a trace node used by no c triangle gave a zero column)
    used2 = np.zeros(len(nodes2_src), bool); used2[np.unique(tri2)] = True
    new = -np.ones(len(nodes2_src), int); new[used2] = np.arange(used2.sum())
    n_orphan = int((~used2).sum()); tri2 = new[tri2]; nodes2_src = nodes2_src[used2]; nsurf2 = nsurf2[used2]
    lat, lon = ll_of_xy(nodes[:, 0], nodes[:, 1])
    wcoast = coast_west_lon()(lat)
    offshore = np.where(np.isfinite(wcoast), lon < wcoast, lon < -124.4)
    return dict(nodes=nodes, tri=tri, tri2=tri2, surf=surf, ftris=F, parent=parent, fbary=fbary, nsub=nsub,
                nodes2_src=nodes2_src, nsurf1=nsurf1, nsurf2=nsurf2, node_lat=lat, node_lon=lon, n_orphan_epoch2=n_orphan,
                node_offshore=offshore, node_updip_ext=isext(nodes[:, 0], nodes[:, 1]), xs=xs, ys=ys)


def edges_of(tri, nodes_xyz):
    e = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]], 1); e = np.unique(e, axis=0)
    L = np.linalg.norm(nodes_xyz[e[:, 0]] - nodes_xyz[e[:, 1]], axis=1); return e, L


def vertical_panels(x0s, dx, ztop_f, zbot_f, nrow, y=0.0):
    """vertical fault-parallel panels: columns [x0, x0+dx], rows = equal fractions between ztop(x) and zbot(x); returns
    tris (2 per panel, metres), panel table"""
    T, rows = [], []
    for x0 in x0s:
        xa, xb = x0, x0 + dx
        za0, zb0 = ztop_f(xa), ztop_f(xb); za1, zb1 = zbot_f(xa), zbot_f(xb)
        for r in range(nrow):
            fa, fb = r / nrow, (r + 1) / nrow
            A = (xa, za0 + fa * (za1 - za0)); B = (xb, zb0 + fa * (zb1 - zb0)); C = (xb, zb0 + fb * (zb1 - zb0)); D = (xa, za0 + fb * (za1 - za0))
            P = p3([A[0], B[0], C[0], D[0]], [y] * 4, [A[1], B[1], C[1], D[1]])
            T += [P[[0, 1, 2]], P[[0, 2, 3]]]
            rows.append(dict(x0=xa, x1=xb, row=r, ztop=0.5 * (A[1] + B[1]), zbot=0.5 * (C[1] + D[1]), y=y))
    return np.array(T), pd.DataFrame(rows)


def fault_comps(n):
    nside = np.tile(np.r_[V, 0.0], (n, 1))                               # +y = north side
    ll = np.tile(np.r_[-U, 0.0], (n, 1))                                 # north side moves -x (WSW): left-lateral
    up = np.tile([0, 0, 1.0], (n, 1))
    return [(ll, nside), (up, nside)], ['ll', 'nup']


def interface_comps(F):
    nv = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]); nv /= np.linalg.norm(nv, axis=1)[:, None]
    nv *= np.sign(nv[:, 2])[:, None]                                    # upward normal = hanging-wall side
    a = np.radians(CONV_AZ + 180.0); h = np.array([np.sin(a), np.cos(a), 0.0])
    c1 = h - (nv @ h)[:, None] * nv; c1 /= np.linalg.norm(c1, axis=1)[:, None]
    c2 = np.cross(nv, c1)
    return [(c1, nv), (c2, nv)], ['c1', 'c2'], nv


# ---------------- distant quakes (S1 postseismic patterns) ----------------
QUAKES = {   # USGS ComCat preferred hypocentre, W-phase Mww nodal plane (strike, dip, rake), Mw  (fetched 2026-12-03)
    'q2010': dict(date='2010-01-10', id='nc71338066', lat=40.652, lon=-124.6925, z=28.737, mw=6.5, sdr=(53, 84, -1)),
    'q2014': dict(date='2014-03-10', id='nc72182046', lat=40.8286667, lon=-125.1338333, z=16.441, mw=6.8, sdr=(228, 82, -14)),
    'q2016': dict(date='2016-12-08', id='us20007z6r', lat=40.4535, lon=-126.1936, z=8.45, mw=6.6, sdr=(95, 81, -158)),
    # smaller quakes with NGL steps (code review must-fix 1): coseismic pattern x one network amplitude in S1. Planes: USGS
    # moment tensor with the highest ComCat preference (either nodal plane gives nearly the same far-field pattern).
    'q2010b': dict(date='2010-02-04', id='nc71348851', lat=40.4123333, lon=-124.9613333, z=23.048, mw=5.88, sdr=(39, 86, 32)),
    'q2012': dict(date='2012-02-13', id='nc71734741', lat=41.1431667, lon=-123.7903333, z=27.358, mw=5.6, sdr=(226, 71, -76)),
    'q2015': dict(date='2015-01-28', id='nc72387946', lat=40.3178333, lon=-124.6066667, z=16.881, mw=5.72, sdr=(105, 89, -173)),
    'q2019': dict(date='2019-06-23', id='nc73201181', lat=40.2735, lon=-124.3003333, z=9.44, mw=5.58, sdr=(205, 74, -2)),
    'q2020': dict(date='2020-03-09', id='nc73351710', lat=40.3916667, lon=-125.0936667, z=3.19, mw=5.77, sdr=(94, 89, -170)),
}   # source size: Wells & Coppersmith (1994) strike-slip relations for all (the M5.6 2012 is normal; point-like at these distances)
MU_Q = 30e9


def quake_rect(q):
    st, di, rk = np.radians(q['sdr']); L = 10 ** (-2.57 + 0.62 * q['mw']); W = 10 ** (-0.76 + 0.27 * q['mw'])
    e0, n0 = en(q['lat'], q['lon']); c = np.array([e0, n0, -q['z']]) * 1e3
    us = np.array([np.sin(st), np.cos(st), 0.0]); hd = np.array([np.sin(st + np.pi / 2), np.cos(st + np.pi / 2), 0.0])
    ud = np.cos(di) * hd + np.array([0, 0, -np.sin(di)])                 # down-dip
    top = c[2] + W / 2 * 1e3 * np.sin(di)
    if top > -500.0:
        c[2] -= top + 500.0                                              # keep the top >= 0.5 km deep
    P = np.array([c + sa * L / 2 * 1e3 * us + sb * W / 2 * 1e3 * ud for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    tris = np.array([P[[0, 1, 2]], P[[0, 2, 3]]])
    nhw = np.sin(di) * hd + np.array([0, 0, np.cos(di)])                 # normal into the hanging wall
    b = np.cos(rk) * us - np.sin(rk) * ud                               # hanging-wall slip (rake 90 = up-dip)
    M0 = 10 ** (1.5 * q['mw'] + 9.1); slip = M0 / (MU_Q * L * 1e3 * W * 1e3)
    return tris, b * slip, nhw, dict(L_km=L, W_km=W, slip_m=slip, top_km=-(c[2] + W / 2 * 1e3 * np.sin(di)) / 1e3)


def quake_patterns(sta):
    obs = np.c_[sta.e.values, sta.n.values]; rows = []
    for k, q in QUAKES.items():
        tris, b, nhw, info = quake_rect(q)
        G = greens(obs, tris, [(np.tile(b, (2, 1)), np.tile(nhw, (2, 1)))])[:, :, :, 0].sum(2) * 1e3      # mm
        for i, s in enumerate(sta.sta):
            rows.append(dict(quake=k, sta=s, pe=G[i, 0], pn=G[i, 1], pu=G[i, 2], **{f'src_{kk}': v for kk, v in info.items()}))
    return pd.DataFrame(rows)


# ---------------- stations ----------------
def stations():
    S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta')[['sta', 'lat', 'lon', 'set']]
    C = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gps_data_coseismic.txt', sep=r'\s+', skiprows=2, header=None,
                    names=['sta', 'lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su'])[['sta', 'lat', 'lon']]
    P = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gnss_displacements_122122_022823.txt', sep=r'\s+', comment='#', header=None,
                    names=['lon', 'lat', 'de', 'dn', 'du', 'se', 'sn', 'su', 'sta'])[['sta', 'lat', 'lon']]
    extra = pd.concat([C, P]).drop_duplicates('sta'); extra = extra[~extra.sta.isin(S.sta)].assign(set='shelly')
    S = pd.concat([S, extra], ignore_index=True)
    S['e'], S['n'] = en(S.lat.values, S.lon.values); S['x'], S['y'] = en2xy(S.e.values, S.n.values)
    return S.reset_index(drop=True)


# ---------------- tests ----------------
def run_tests(S, zf, mesh, fa_tris, chk):
    """must-fix 1 (one origin) and 2 (LL sign) before anything else; raises on failure"""
    # (1) origin: our to_xy == poster xy for every station and the epicentre; panel vertices map back to y = 0
    px, py = _g['xy'](S.lat.values, S.lon.values); d = max(np.abs(px - S.x).max(), np.abs(py - S.y).max())
    ex, ey = to_xy(EPI[0], EPI[1]); vx = fa_tris.reshape(-1, 3)[:, :2] / 1e3; vxy = en2xy(vx[:, 0], vx[:, 1])
    chk['origin'] = dict(max_diff_vs_poster_xy_km=float(d), epicentre_xy_km=[float(ex), float(ey)], O_en_km=O.tolist(),
                         fault_vertices_max_abs_y_km=float(np.abs(vxy[1]).max()))
    assert d < 1e-9 and np.abs(vxy[1]).max() < 1e-9 and abs(float(ex)) < 1e-9, chk['origin']
    # (2a) single vertical rectangle x 0..30, z 10..25: near-plane jump and surface points 5 km either side
    P = p3([0, 30, 30, 0], [0] * 4, [10, 10, 25, 25]); T = np.array([P[[0, 1, 2]], P[[0, 2, 3]]])
    bl, side = fault_comps(2)[0][0]
    sl = local_slip(T, bl, side)
    ob = np.ascontiguousarray(np.r_[p3([15, 15], [1e-4, -1e-4], [17.5, 17.5]), p3([15, 15], [5, -5], [0, 0])])
    u = HS.disp_free(ob, T, sl, NU); along = u[:, :2] @ U
    jump = u[0] - u[1]; jump_ll = jump.copy()
    chk['LL_rectangle'] = dict(jump_north_minus_south=jump.tolist(), surface_north_along_x_m=float(along[2]),
                               surface_south_along_x_m=float(along[3]))
    assert np.allclose(jump, np.r_[-U, 0.0], atol=2e-3), chk['LL_rectangle']
    assert along[2] < 0 < along[3], chk['LL_rectangle']
    # (2b) a GNSS station north of the trace (P161, y ~ +7.9) moves WSW (-x) for unit LL on the whole slab fault a
    comps, _ = fault_comps(len(fa_tris))
    i = int(np.where(S.sta == 'P161')[0][0]); Gs = greens(np.c_[S.e.values[[i]], S.n.values[[i]]], fa_tris, comps)
    ax = float(Gs[0, :2, :, 0].sum(1) @ U); chk['LL_P161'] = dict(y_km=float(S.y[i]), along_x_m_per_m=ax)
    assert S.y[i] > 0 and ax < 0, chk['LL_P161']
    # (2c) interface: forward slip c1 -> hanging wall moves along c1 (jump test) and a station above moves seaward
    F = mesh['ftris']; k = int(np.argmin(np.hypot(F[:, :, 0].mean(1) / 1e3 - S.e[i], F[:, :, 1].mean(1) / 1e3 - S.n[i])))
    c1c, nv = interface_comps(F[[k]])[0][0]
    cen = F[k].mean(0); ob = np.ascontiguousarray(np.array([cen + 0.5 * nv[0], cen - 0.5 * nv[0]]))
    u = HS.disp_free(ob, F[[k]], local_slip(F[[k]], c1c, nv), NU); jump = u[0] - u[1]
    sel = np.hypot(F[:, :, 0].mean(1) / 1e3 - S.e[i], F[:, :, 1].mean(1) / 1e3 - S.n[i]) < 15
    comps_i, _, _ = interface_comps(F[sel]); Gi = greens(np.c_[S.e.values[[i]], S.n.values[[i]]], F[sel], comps_i)
    uh = Gi[0, :2, :, 0].sum(1); az = np.radians(CONV_AZ); dot = float(uh @ np.array([np.sin(az), np.cos(az)]))
    chk['interface_c1'] = dict(jump_minus_c1=(jump - c1c[0]).tolist(), c1=c1c[0].tolist(), station_above='P161',
                               forward_slip_motion_along_convergence=dot)
    assert np.allclose(jump, c1c[0], atol=2e-3) and dot < 0, chk['interface_c1']
    print('TESTS PASSED: one origin (max |dxy| %.1e km, epicentre y %+.2f km), LL jump %s, P161 along x %+.4f m/m, '
          'interface forward slip moves P161 seaward (%+.4f; jump - c1 %s)' % (d, ey, np.round(jump_ll, 3), ax, dot, np.round(jump - c1c[0], 4)),
          flush=True)


# ---------------- loaders for later stages ----------------
def laplacian(edges, lengths, n):
    """graph Laplacian with 1/L^2 weights (rows = nodes); scale-free use: multiply by a weight in the inversion"""
    from scipy.sparse import coo_matrix
    w = 1.0 / lengths ** 2; i, j = edges[:, 0], edges[:, 1]
    A = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    return (A - coo_matrix((np.asarray(A.sum(1)).ravel(), (np.arange(n), np.arange(n))), shape=(n, n))).tocsr()


def node_map(geom, epoch=1):
    """(nfine x nnodes) hat-function matrix: slip on fine triangles = M @ nodal slip"""
    from scipy.sparse import coo_matrix
    tri = geom['tri'] if epoch == 1 else geom['tri2']; n = len(geom['nodes']) if epoch == 1 else len(geom['nodes2_src'])
    par = geom['parent']; rows = np.repeat(np.arange(len(par)), 3); cols = tri[par].ravel(); vals = geom['fbary'].ravel()
    return coo_matrix((vals, (rows, cols)), shape=(len(par), n)).tocsr()


def load_geometry(out=OUT0):
    return dict(np.load(f'{out}/s0_geometry.npz'))


def load_greens(out=OUT0):
    z = np.load(f'{out}/s0_greens.npz'); return {k: z[k] for k in z.files}


# ---------------- figure ----------------
def quick_figure(S, mesh, ftab, fu_tab, zf, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nd, tri = mesh['nodes'], mesh['tri']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for s_, col in (('b', '#4575b4'), ('c', '#d73027')):
        t = tri[mesh['surf'] == s_]
        a1.triplot(nd[:, 0], nd[:, 1], t, color=col, lw=0.5)
    gx, gy = np.meshgrid(np.arange(-140, 220, 2.), np.arange(-90, 170, 2.)); cs = a1.contour(gx, gy, zf(gx, gy), levels=[5, 10, 15, 20, 25, 30, 35],
                                                                                    colors='k', linewidths=0.6)
    a1.clabel(cs, fmt='%d km', fontsize=7)
    c = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
    for _, gg in c.groupby('seg'):
        cx, cy = to_xy(gg.lat.values, gg.lon.values); a1.plot(cx, cy, color='0.4', lw=0.8)
    a1.plot([FX0, FX1], [0, 0], color='#E69F00', lw=3, label='Ferndale trace (a, u)')
    for nm, (x0, x1, y0) in dict(s1=(26, 32, 0), s2=(6, 12, -4)).items():
        a1.plot([x0, x1], [y0, y0], color='m', lw=4); a1.text(x0, y0 - 4, nm, color='m')
    nr = S[S.set != 'far']; a1.plot(nr.x, nr.y, 'k^', ms=5)
    for _, r in nr.iterrows():
        if -80 < r.x < 200 and -80 < r.y < 160:
            a1.text(r.x + 1, r.y + 1, r.sta, fontsize=6)
    a1.set_xlim(-140, 200); a1.set_ylim(-90, 165); a1.set_aspect('equal'); a1.set_xlabel('x along strike (km, az %.1f)' % AZF)
    a1.set_ylabel('y across strike (km, + NNW)'); a1.set_title('S0 interface mesh: b (blue, north), c (red, south); quick look')
    a1.legend(loc='lower right', fontsize=8)
    xx = np.linspace(-40, 60, 200); a2.plot(xx, zf(xx, 0 * xx), 'k', lw=2, label='interface at y = 0')
    for tab, col, nm in ((ftab, '#E69F00', 'a (slab fault, LL)'), (fu_tab, '#1b9e77', 'u (upper-plate extension)')):
        for _, r in tab.iterrows():
            a2.add_patch(plt.Rectangle((r.x0, r.ztop), r.x1 - r.x0, r.zbot - r.ztop, fc=col, ec='w', alpha=0.6))
        a2.plot([], [], 's', color=col, label=nm)
    a2.add_patch(plt.Rectangle((26, 17), 6, 2, fc='m', alpha=0.8)); a2.add_patch(plt.Rectangle((6, 15), 6, 5, fc='m', alpha=0.4))
    a2.text(26, 16.5, 's1', color='m'); a2.text(6, 14.5, 's2 (y -4)', color='m')
    a2.set_xlim(-30, 55); a2.set_ylim(36, 0); a2.set_aspect('equal'); a2.set_xlabel('x (km)'); a2.set_ylabel('depth (km)')
    a2.legend(loc='lower left', fontsize=8); a2.set_title('Section along the trace (true scale)')
    fig.tight_layout(); fig.savefig(fn, dpi=110); plt.close(fig)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--surface', default='slab2')
    ap.add_argument('--nsub', type=int, default=4); a = ap.parse_args()
    out = f'{OUT0}/smoke' if a.smoke else OUT0
    if a.surface != 'slab2':
        out = f'{out}/surface_{a.surface}'
    os.makedirs(out, exist_ok=True); chk = dict(cutde_sign=CUTDE_SIGN, surface=a.surface, nsub=a.nsub)
    S = stations()
    zf, isext = interface_surface(a.surface)
    zint = lambda x: float(zf(np.array([x]), np.array([0.0]))[0])          # noqa: E731
    xs0 = np.arange(FX0, FX1, FDX)
    fa_tris, fa_tab = vertical_panels(xs0, FDX, zint, lambda x: A_BOT, 3)
    fu_tris, fu_tab = vertical_panels(xs0, FDX, lambda x: U_TOP, zint, 3)
    s1_tris, s1_tab = vertical_panels([26.0], 6.0, lambda x: 17.0, lambda x: 19.0, 1, y=0.0)
    s2_tris, s2_tab = vertical_panels([6.0], 6.0, lambda x: 15.0, lambda x: 20.0, 1, y=-4.0)
    mesh = build_interface(zf, isext, nsub=a.nsub)
    run_tests(S, zf, mesh, fa_tris, chk)                                  # before any Green's function is stored
    nd = mesh['nodes']; e1, L1 = edges_of(mesh['tri'], nd)
    nd2 = nd[mesh['nodes2_src']]; e2, L2 = edges_of(mesh['tri2'], nd2)
    ns2 = mesh['nsurf2']; bc2 = int(np.sum(ns2[e2[:, 0]] != ns2[e2[:, 1]]))      # Epoch II edges joining b and c
    ns1 = mesh['nsurf1']; tr1 = int(np.sum((ns1[e1[:, 0]] == 'bc') != (ns1[e1[:, 1]] == 'bc')))   # Epoch I edges b/c <-> trace
    chk['epoch2_edges_joining_b_c'] = bc2; chk['epoch1_edges_to_trace_nodes'] = tr1; chk['epoch2_orphans_dropped'] = mesh['n_orphan_epoch2']
    assert bc2 == 0, 'Epoch II edge joins b and c'
    print('Epoch II: %d edges join b and c (must be 0), %d orphan copy node(s) dropped; Epoch I: %d edges link b/c to the trace nodes'
          % (bc2, mesh['n_orphan_epoch2'], tr1), flush=True)
    # junction consistency: top of a == interface node depth on y = 0 at the column edges
    on0 = np.isclose(nd[:, 1], 0); jx = nd[on0, 0]; jz = nd[on0, 2]
    dj = [abs(np.interp(x, jx, jz) - zint(x)) for x in np.r_[xs0, FX1] if jx.min() <= x <= jx.max()]
    chk['junction_max_depth_mismatch_km'] = float(max(dj)) if dj else None
    print('interface: %d nodes (%d on the trace), %d coarse triangles (b %d, c %d), %d fine triangles; depth %.1f-%.1f km; '
          'updip-extension nodes %d, offshore nodes %d; junction mismatch %.2e km' %
          (len(nd), on0.sum(), len(mesh['tri']), (mesh['surf'] == 'b').sum(), (mesh['surf'] == 'c').sum(), len(mesh['ftris']),
           nd[:, 2].min(), nd[:, 2].max(), mesh['node_updip_ext'].sum(), mesh['node_offshore'].sum(), chk['junction_max_depth_mismatch_km']), flush=True)
    print('interface depth on the trace x -20/0/20/45: ' + ' '.join('%.1f' % zint(x) for x in (-20, 0, 20, 45)) + ' km', flush=True)
    if a.smoke:
        keep = ['P161', 'P162', 'P159', 'P160', 'P158', 'P167', 'P168', 'P326', 'P170', 'P157']
        S = S[S.sta.isin(keep)].reset_index(drop=True)
    obs = np.c_[S.e.values, S.n.values]
    ic, inames, _ = interface_comps(mesh['ftris'])
    G_int = greens(obs, mesh['ftris'], ic)
    fc, fnames = fault_comps(len(fa_tris)); G_a = greens(obs, fa_tris, fc).reshape(len(S), 3, -1, 2, len(fc)).sum(3)
    fc, _ = fault_comps(len(fu_tris)); G_u = greens(obs, fu_tris, fc).reshape(len(S), 3, -1, 2, len(fc)).sum(3)
    fc, _ = fault_comps(2); G_s1 = greens(obs, s1_tris, fc).sum(2, keepdims=True); G_s2 = greens(obs, s2_tris, fc).sum(2, keepdims=True)
    Q = quake_patterns(S)
    # ---- checks on real geometry (no data): H1 sign / P1 numbers vs the final check, subdivision convergence
    V_CONV = 30.0
    sb = (mesh['surf'][mesh['parent']] == 'b')
    def backslip(phi_f):
        return -V_CONV * np.einsum('nkm,m->nk', G_int[:, :, :, 0], phi_f)  # mm/yr
    vu = backslip(np.full(len(sb), 0.75)); vh = backslip(np.where(sb, 1.0, 0.5))
    cy = np.einsum('mj,j->m', mesh['ftris'][:, :, :2].mean(1) / 1e3, V)          # fine centroid y (km)
    vs = backslip(np.clip(0.75 + 0.25 * cy / 5.0, 0.5, 1.0))                     # 10-km smooth transition
    p1 = {s: dict(sharp=float((vh[i, :2] - vu[i, :2]) @ U), smooth10=float((vs[i, :2] - vu[i, :2]) @ U), y_km=float(S.y[i]))
          for i, s in enumerate(S.sta) if s in ('P162', 'P161', 'P168', 'P160', 'P159', 'P167', 'P158')}
    chk['P1_alongstrike_vs_uniform075_mm_yr'] = p1
    # code review should-fix k: why the south side is ~1.7x the check. The check's backslip mesh (scratchpad fin/c_shear.py)
    # covered x -100..100, y -40..70 with coupling full to 20 km depth tapered to 0 at 30 km; ours is uniform to 35 km.
    fz = -mesh['ftris'][:, :, 2].mean(1) / 1e3; cx = np.einsum('mj,j->m', mesh['ftris'][:, :, :2].mean(1) / 1e3, U)
    taper = np.clip((30.0 - fz) / 10.0, 0, 1); box = (cx >= -100) & (cx <= 100) & (cy >= -40) & (cy <= 70)
    p1v = {}
    for nm, w_ in (('uniform_to_35km', np.ones_like(fz)), ('taper_20_30km', taper), ('box_check_extent', box * 1.0),
                   ('box_and_taper_as_check', box * taper)):
        d_ = backslip(np.where(sb, 1.0, 0.5) * w_) - backslip(0.75 * w_)
        p1v[nm] = {s: round(float(d_[i, :2] @ U), 2) for i, s in enumerate(S.sta) if s in p1}
    chk['P1_variants_sharp'] = p1v
    print('P1 sharp, mesh/coupling variants (along +x, mm/yr):', flush=True)
    for nm, v in p1v.items():
        print('   %-24s' % nm + ' '.join('%s %+5.2f' % (k, vv) for k, vv in v.items()), flush=True)
    print('P1 check (north phi 1.0 / south 0.5 minus uniform 0.75, along +x, mm/yr; final check: P162 +2.7..3.1, P161 +1.9..2.2, '
          'P168 +0.6, P160/P159 ~0, P167 -0.5..-0.7, P158 -1.0..-1.2):', flush=True)
    for s, v in p1.items():
        print('   %s y %+5.1f  sharp %+5.2f  smooth %+5.2f' % (s, v['y_km'], v['sharp'], v['smooth10']), flush=True)
    chk['uniform_backslip_075_ENU_mm_yr'] = {s: vu[i].round(2).tolist() for i, s in enumerate(S.sta)}
    if a.smoke:                                                           # subdivision convergence (nsub 2 vs this)
        m2 = build_interface(zf, isext, nsub=2); ic2, _, _ = interface_comps(m2['ftris']); G2 = greens(obs, m2['ftris'], ic2)
        u4 = np.einsum('nkm->nk', G_int[:, :, :, 0]); u2 = np.einsum('nkm->nk', G2[:, :, :, 0])
        chk['nsub2_vs_nsub%d_uniform_c1_maxreldiff' % a.nsub] = float(np.abs(u4 - u2).max() / np.abs(u4).max())
        print('subdivision check: uniform unit c1 slip, max |nsub2 - nsub%d| / max = %.4f' % (a.nsub, chk['nsub2_vs_nsub%d_uniform_c1_maxreldiff' % a.nsub]), flush=True)
    print('distant-quake sources:', {k: {kk: round(v, 2) for kk, v in g.iloc[0].items() if kk.startswith('src_')} for k, g in Q.groupby('quake')}, flush=True)
    print('pattern at P161 (mm, coseismic-equivalent):', Q[Q.sta == 'P161'][['quake', 'pe', 'pn', 'pu']].round(2).to_dict('records'), flush=True)
    # ---- save
    np.savez(f'{out}/s0_geometry.npz', nodes=nd, tri=mesh['tri'], tri2=mesh['tri2'], surf=mesh['surf'], ftris=mesh['ftris'],
             parent=mesh['parent'], fbary=mesh['fbary'], nodes2_src=mesh['nodes2_src'], nsurf1=mesh['nsurf1'], nsurf2=mesh['nsurf2'],
             node_lat=mesh['node_lat'], node_lon=mesh['node_lon'], node_offshore=mesh['node_offshore'],
             node_updip_ext=mesh['node_updip_ext'], edges1=e1, len1=L1, edges2=e2, len2=L2,
             fa_tris=fa_tris, fa_tab=fa_tab.to_records(index=False), fu_tris=fu_tris, fu_tab=fu_tab.to_records(index=False),
             s1_tris=s1_tris, s2_tris=s2_tris, frame=np.array([EPI[0], EPI[1], KX, KY, O[0], O[1], U[0], U[1], V[0], V[1], AZF]),
             frame_doc='EPI_lat EPI_lon KX KY O_e O_n U_e U_n V_e V_n AZF; e,n km = (lon-EPI_lon)*KX-O_e, (lat-EPI_lat)*KY-O_n; '
                       'x = e*U_e+n*U_n, y = e*V_e+n*V_n', conv_az=CONV_AZ, nsub=a.nsub, surface=a.surface)
    np.savez(f'{out}/s0_greens.npz', sta=S.sta.values.astype(str), sta_set=S.set.values.astype(str), sta_lat=S.lat.values, sta_lon=S.lon.values,
             sta_e=S.e.values, sta_n=S.n.values, sta_x=S.x.values, sta_y=S.y.values,
             G_int=G_int.astype(np.float32), int_comps=np.array(inames), G_a=G_a, G_u=G_u, G_s1=G_s1, G_s2=G_s2,
             fault_comps=np.array(fnames), units='displacement (m) per 1 m slip; axis order [station, E/N/U, element, component]')
    Q.to_csv(f'{out}/s0_quake_patterns.csv', index=False)
    json.dump(chk, open(f'{out}/s0_checks.json', 'w'), indent=1, default=float)
    fn = f'{R0}/figures/ffslip_s0_mesh' + ('_smoke' if a.smoke else '') + ('' if a.surface == 'slab2' else f'_{a.surface}') + '.png'
    quick_figure(S if not a.smoke else stations(), mesh, fa_tab, fu_tab, zf, fn)
    print('saved', out, fn, flush=True)


if __name__ == '__main__':
    main()

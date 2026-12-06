#!/usr/bin/env python3
"""Fortuna 2014 tremor search: P and S travel-time tables (review change 3) for the fixed station set.

Eikonal (PyKonal PointSourceSolver, source at the station = reciprocity) in the Furlong et al. (2024) 3-D Vp and Vs
models (data/velocity/furlong2024/{pm,sm}.llzv.gz), as scripts/traveltimes_3d.py.  Frame: transverse Mercator
lon_0 -122.7, lat_0 40.4 (km), the model's own frame.  Solver grid 1 km, TM x -250..+10 km, y -95..+125 km,
z -3..47 km: covers the Ferndale fault, the Gorda/Mendocino offshore zone (to 125.6 W), the Shelly LFE zone and the
PNSN tremor zone (41.0 N 122.9 W).  West of the model edge (124.81 W) the velocities of the westernmost model column
are used (coordinates clipped to the model box) - travel times there are approximate.
Saved: BASE/tt/tables.npz with axes gx, gy, gz (2-km horizontal, 2.5-km depth sub-sampling of the eikonal grid,
z 0..45 km) and tS[sta], tP[sta] (float32), station order; station z = -elev + sensor depth.
Usage: python -I scripts/sci_fortuna_tremor_tt.py [--procs 6]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_fortuna_tremor_common as C  # noqa: E402

np.infty = np.inf                         # pykonal 0.4.1 uses np.infty
TM = "+proj=tmerc +lon_0=-122.7 +lat_0=40.4 +k=1 +units=km +ellps=WGS84"
D = 1.0
GX = np.arange(-250.0, 10.0 + D / 2, D)
GY = np.arange(-95.0, 125.0 + D / 2, D)
GZ = np.arange(-3.0, 47.0 + D / 2, D)
_V = {}


def velocity():
    from pyproj import Transformer
    from scipy.interpolate import RegularGridInterpolator
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    vel = {}
    X, Y, Z = np.meshgrid(GX, GY, GZ, indexing='ij')
    for ph, fn in [('p', 'pm.llzv.gz'), ('s', 'sm.llzv.gz')]:
        d = pd.read_csv(f'{C.ROOT}/data/velocity/furlong2024/{fn}', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
        x, y = tr.transform(d.lon.values, d.lat.values)
        d['x'], d['y'] = np.round(x, 1), np.round(y, 1)
        xs, ys, zs = np.unique(d.x), np.unique(d.y), np.unique(d.z)
        cube = d.set_index(['x', 'y', 'z']).v.unstack('z').reindex(
            pd.MultiIndex.from_product([xs, ys])).values.reshape(len(xs), len(ys), len(zs))
        assert np.isfinite(cube).all(), 'model cube has holes (TM rounding)'
        f = RegularGridInterpolator((xs, ys, zs), cube)
        pts = np.c_[np.clip(X.ravel(), xs[0], xs[-1]), np.clip(Y.ravel(), ys[0], ys[-1]), np.clip(Z.ravel(), zs[0], zs[-1])]
        vel[ph] = f(pts).reshape(X.shape)
        assert vel[ph].min() > 0.5
    return vel


def init(vel):
    _V['vel'] = vel


def solve(args):
    import pykonal
    code, src = args
    res = {}
    for ph in ('p', 's'):
        s = pykonal.solver.PointSourceSolver(coord_sys='cartesian')
        s.velocity.min_coords = GX[0], GY[0], GZ[0]
        s.velocity.node_intervals = D, D, D
        s.velocity.npts = len(GX), len(GY), len(GZ)
        s.velocity.values = _V['vel'][ph]
        s.src_loc = np.array(src)
        s.solve()
        tt = s.tt.values
        res[ph] = tt[::2, ::2, 3::1][:, :, ::1]
    return code, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    from pyproj import Transformer
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    st = C.station_coords()
    vel = velocity()
    C.log('velocity grid', vel['s'].shape)
    jobs = []
    for code, r in st.iterrows():
        sx, sy = tr.transform(r.lon, r.lat)
        jobs.append((code, (sx, sy, -r.elev / 1000.0 + r.depth / 1000.0)))
    out = {}
    with Pool(a.procs, initializer=init, initargs=(vel,)) as p:
        for code, res in p.imap_unordered(solve, jobs):
            out[code] = res
            C.log('done', code)
    gz_full = GZ[3:]                                   # z 0..47
    keep = np.where((np.round(gz_full / 2.5, 6) % 1 == 0) & (gz_full <= 45))[0]
    gx, gy, gz = GX[::2], GY[::2], gz_full[keep]
    os.makedirs(f'{C.BASE}/tt', exist_ok=True)
    codes = list(st.index)
    np.savez(f'{C.BASE}/tt/tables.npz', gx=gx, gy=gy, gz=gz, codes=np.array(codes), proj=TM,
             tS=np.stack([out[c]['s'][:, :, keep] for c in codes]).astype(np.float32),
             tP=np.stack([out[c]['p'][:, :, keep] for c in codes]).astype(np.float32),
             stx=np.array([j[1][0] for j in jobs]), sty=np.array([j[1][1] for j in jobs]))
    C.log('saved', f'{C.BASE}/tt/tables.npz', len(gx), len(gy), len(gz))


if __name__ == '__main__':
    main()

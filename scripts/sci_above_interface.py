"""Earthquakes above the Gorda plate interface around the Ferndale fault (user 2026-12-02: 'we are looking for earthquakes above the
interface'). Input: combined catalogue (scripts/combine_ml_catalogs.py -> data/sci/combined_catalog/combined.csv).
Interface depth at each epicentre from two models: Bloch, Bostock & Audet (2023) top of the subducted oceanic crust (t_depth, GFZ
doi:10.5880/FIDGEO.2023.033; data/slab/bloch2023/grids_unmasked/t_depth.nc) and Slab2 (Hayes et al. 2018; cas_slab2_dep_02.24.18.xyz).
dz = event depth - interface depth (negative = above the interface, in the overriding plate).
'Above' = dz < -MARGIN for the model in use (MARGIN 2 km covers ~1 km location / model-to-model offsets).
Region: x -30..60, y -30..25 km of the fault coordinates (scripts/poster_ferndale_fault_slip.py).
-> data/sci/combined_catalog/above_interface.csv, printed tables."""
import sys, numpy as np, pandas as pd, h5py
from scipy.interpolate import RegularGridInterpolator, griddata
R0 = '/home/seismic/LFE'; MARGIN = 2.0
O = pd.read_csv(f'{R0}/data/sci/combined_catalog/combined.csv', parse_dates=['time'])
O = O[O.x_fault_km.between(-30, 60) & O.y_fault_km.between(-30, 25)].copy()
f = h5py.File(f'{R0}/data/slab/bloch2023/grids_unmasked/t_depth.nc', 'r')
lon, lat, z = f['lon'][:], f['lat'][:], f['z'][:]
lon = np.where(lon > 180, lon - 360, lon)
bl = RegularGridInterpolator((lat, lon), np.abs(z), bounds_error=False, fill_value=np.nan)
O['iface_bloch'] = bl(np.c_[O.lat, O.lon])
S2 = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
S2 = S2[S2.lat.between(39.5, 41.8) & (S2.lon - 360).between(-126, -122.5)]
O['iface_slab2'] = griddata(np.c_[S2.lon - 360, S2.lat], -S2.dep, np.c_[O.lon, O.lat], method='linear')
for m in ('bloch', 'slab2'):
    O[f'dz_{m}'] = O.depth - O[f'iface_{m}']
    O[f'above_{m}'] = O[f'dz_{m}'] < -MARGIN
O['above_both'] = O.above_bloch & O.above_slab2
O.to_csv(f'{R0}/data/sci/combined_catalog/above_interface.csv', index=False)
good = O.loc_source.isin(['ours', 'guo', 'mohanna', 'liu'])
print(f'region events {len(O)}; with interface (bloch/slab2): {O.iface_bloch.notna().sum()}/{O.iface_slab2.notna().sum()}')
print('interface depth along the fault (y=0, x bins), Bloch / Slab2:')
for xb in range(-20, 60, 10):
    q = O[O.x_fault_km.between(xb, xb + 10) & (O.y_fault_km.abs() <= 3)]
    print(f'  x {xb:+d}..{xb + 10:+d}: {q.iface_bloch.median():.1f} / {q.iface_slab2.median():.1f} km (n {len(q)})')
print('\nabove the interface (dz < -2 km), by location source (well-located = ours, guo, mohanna relocated, liu):')
print(pd.crosstab(O.loc_source, [O.above_bloch.rename('above_bloch'), O.above_slab2.rename('above_slab2')]))
A = O[good & O.above_both]
print(f'\nwell-located AND above both interfaces: {len(A)}')
print(A.groupby([pd.cut(A.x_fault_km, [-30, 0, 15, 30, 45, 60]), pd.cut(A.y_fault_km, [-30, -10, -3, 3, 10, 25])], observed=True).size().to_string())
print(A.groupby(A.time.dt.year).size().to_dict())
print(A.sort_values('time')[['time', 'lat', 'lon', 'depth', 'mag', 'loc_source', 'sources', 'x_fault_km', 'y_fault_km', 'iface_bloch', 'iface_slab2']].round(2).to_string(max_rows=80))

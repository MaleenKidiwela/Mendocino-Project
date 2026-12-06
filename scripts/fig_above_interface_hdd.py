"""Figure: earthquakes above the Gorda plate interface around the Ferndale fault, from the combined catalogue
(scripts/combine_ml_catalogs.py, scripts/sci_above_interface.py). Well-located events only (ours, Guo, Mohanna GrowClust-relocated,
Liu). (a) map in fault coordinates: events above both interfaces (Bloch 2023 top of oceanic crust and Slab2, by > 2 km) coloured by
source, all other events grey; Bloch interface depth contours. (b) along-fault section of events within +-5 km of the fault with the
Bloch and Slab2 interface along y = 0. (c) across-fault section x 0..40 km with both interfaces at x = 20 km.
-> figures/above_interface.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style()
CAT = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_combined_d400/reloc_with_interface.csv')
CAT = CAT.rename(columns={'x': 'x_fault_km', 'y': 'y_fault_km', 'iface': 'iface_bloch', 'grp': 'loc_source'})
from scipy.interpolate import griddata as _gd
_S2 = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
_S2 = _S2[_S2.lat.between(39.5, 41.8) & (_S2.lon - 360).between(-126, -122.5)]
CAT['iface_slab2'] = _gd(np.c_[_S2.lon - 360, _S2.lat], -_S2.dep, np.c_[CAT.lon, CAT.lat], method='linear')
A = CAT[CAT.dz_bloch < -2]; A2 = CAT[(CAT.dz_bloch >= -2) & (CAT.dz_bloch < 0)]; B = CAT[~(CAT.dz_bloch < 0)]   # user: anything above Bloch is coloured
CS = {'ours': '#000000', 'mohanna_reloc': '#D55E00', 'mohanna_unreloc': '#0072B2'}
LAB = {'ours': 'our events (2014–26)', 'mohanna_reloc': 'Mohanna events (GrowClust-relocated)', 'mohanna_unreloc': 'Mohanna events (newly relocated here)'}
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
fig = plt.figure(figsize=(20, 15)); gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[1.6, 1], hspace=0.25, wspace=0.18)
am = fig.add_subplot(gs[0, :])
gx, gy = np.meshgrid(np.arange(-30, 60.1, 1), np.arange(-30, 25.1, 1))
from scipy.interpolate import griddata  # noqa: E402
Z = griddata(np.c_[CAT.x_fault_km, CAT.y_fault_km], CAT.iface_bloch, (gx, gy), method='linear')
cs = am.contour(gx, gy, Z, levels=np.arange(6, 24, 2), colors='#999999', linewidths=0.8); am.clabel(cs, fmt='%d km', fontsize=9)
for _, g in coast.groupby('seg'):
    cx, cy = xy(g.lat.values, g.lon.values); am.plot(cx, cy, color=PF.COAST, lw=1)
am.scatter(B.x_fault_km, B.y_fault_km, s=3, c='#cccccc', lw=0, label='below / at the interface')
for k, c in CS.items():
    q = A[A.loc_source == k]
    if len(q):
        am.scatter(q.x_fault_km, q.y_fault_km, s=40, c=c, edgecolor='k', lw=0.4, label=f'> 2 km above: {LAB[k]} ({len(q)})', zorder=4)
am.scatter(A2.x_fault_km, A2.y_fault_km, s=22, facecolor='none', edgecolor='#D55E00', lw=0.9, label=f'0–2 km above Bloch, all sources ({len(A2)})', zorder=3)
am.axhline(0, color='#E69F00', lw=2.5, alpha=.5); am.plot(0, 0, '*', ms=18, mfc=PF.STAR, mec='k')
am.set_xlim(-30, 60); am.set_ylim(-30, 25); am.set_aspect('equal'); am.legend(loc='lower right', fontsize=10, markerscale=1.2)
am.set_xlabel('along fault (km, ENE →)'); am.set_ylabel('across fault (km, NNW →)')
am.set_title(f'(a) Earthquakes above the Bloch et al. (2023) interface: {len(A)} more than 2 km above (filled), {len(A2)} within 2 km (open); grey contours = interface depth',
             loc='left', fontsize=14, fontweight='bold')
ax = fig.add_subplot(gs[1, 0]); s5 = CAT[CAT.y_fault_km.abs() <= 5]; a5 = s5[s5.dz_bloch < -2]; o5 = s5[(s5.dz_bloch >= -2) & (s5.dz_bloch < 0)]
ax.scatter(s5.x_fault_km, s5.depth, s=3, c='#bbbbbb', lw=0)
for k, c in CS.items():
    q = a5[a5.loc_source == k]; ax.scatter(q.x_fault_km, q.depth, s=40, c=c, edgecolor='k', lw=0.4, zorder=4)
ax.scatter(o5.x_fault_km, o5.depth, s=22, facecolor='none', edgecolor='#D55E00', lw=0.9, zorder=3)
on = CAT[CAT.y_fault_km.abs() <= 1.5].sort_values('x_fault_km')
xb = np.arange(-30, 61, 2); bi = pd.cut(on.x_fault_km, xb)
for m, ls, lab in (('iface_bloch', '-', 'interface, Bloch 2023'), ('iface_slab2', '--', 'interface, Slab2')):
    p = on.groupby(bi, observed=True)[m].median(); ax.plot([i.mid for i in p.index], p.values, ls, color='k', lw=2, label=lab)
ax.set_xlim(-30, 60); ax.set_ylim(32, 0); ax.set_xlabel('along fault (km)'); ax.set_ylabel('depth (km)'); ax.legend(loc='lower left', fontsize=10)
ax.set_title('(b) Along the fault (events within ±5 km)', loc='left', fontsize=14, fontweight='bold')
ac = fig.add_subplot(gs[1, 1]); sx = CAT[CAT.x_fault_km.between(0, 40)]; ax_ = sx[sx.dz_bloch < -2]; ox = sx[(sx.dz_bloch >= -2) & (sx.dz_bloch < 0)]
ac.scatter(sx.y_fault_km, sx.depth, s=3, c='#bbbbbb', lw=0)
for k, c in CS.items():
    q = ax_[ax_.loc_source == k]; ac.scatter(q.y_fault_km, q.depth, s=40, c=c, edgecolor='k', lw=0.4, zorder=4)
ac.scatter(ox.y_fault_km, ox.depth, s=22, facecolor='none', edgecolor='#D55E00', lw=0.9, zorder=3)
mid = CAT[CAT.x_fault_km.between(15, 25)]; yb = np.arange(-30, 26, 2); bi = pd.cut(mid.y_fault_km, yb)
for m, ls in (('iface_bloch', '-'), ('iface_slab2', '--')):
    p = mid.groupby(bi, observed=True)[m].median(); ac.plot([i.mid for i in p.index], p.values, ls, color='k', lw=2)
ac.axvline(0, color='#E69F00', lw=2, alpha=.6); ac.set_xlim(-30, 25); ac.set_ylim(32, 0); ac.set_xlabel('across fault (km, NNW →)')
ac.set_title('(c) Across the fault (x 0–40 km; interface at x 15–25)', loc='left', fontsize=14, fontweight='bold')
fig.suptitle('Earthquakes above the Gorda plate interface: combined catalogue relocated together with hypoDD', fontsize=20, fontweight='bold', y=0.955)
fig.text(0.5, 0.905, 'hypoDD (catalogue differential times, damping 400, CND 60) of our 1,154 events + 5,305 Mohanna et al. events with their ML picks: 4,209 relocated; Liu-only events have no picks. '
         'Above/below is judged against the interface depth AT each epicentre; the lines in (b, c) are profiles along y = 0 and x = 15–25 km, so a grey dot can sit above a line yet below its local interface.\n'
         'Events outside the Bloch grid (offshore west) are not classified. Near-surface events (< 1 km) are likely poorly located.', ha='center', fontsize=12, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'above_interface_hypodd_combined')

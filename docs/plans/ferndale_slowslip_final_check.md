# Final check: plans/ferndale_slowslip_final_plan.md

Fable, 2026-12-03. Quick forward and resolution calculations with throw-away scripts (session scratchpad, folder fin/:
noise.py, a_res.py, b_up.py, b2.py, c_shear.py, c2.py, p1.py; not project code). Set-up: cutde half-space, nu 0.25, smooth
Slab2 (extended updip by linear extrapolation, see 1), convergence N55E, 30 mm/yr, 31 GNSS stations within 110 km (stations.csv,
set 'near'; CME5/6 excluded), fault frame of poster_ferndale_fault_slip.py (az 72.3).

## Verdict: GO-with-changes
The plan is self-consistent and matches the user's goal and the revision R1-R6. The main hypothesis H1 has the right physical
signs (checked). Multi-year slip-rate histories are resolvable onshore; the upper-plate extension is resolvable and separable;
a north/south coupling contrast is large in the secular field. The changes below are small and are already written into the
plan, except the must-fix items at the end, which belong in the code.

## Numbers

### Noise (empirical, near_clean, quiet years 2009-13 and 2016-21; rate change between adjacent windows, median of 17 stations)
| window | E | N | U (mm/yr) |
|---|---|---|---|
| 6 months | 2.4 | 1.8 | 5.5 |
| 1 yr | 0.9 | 0.6 | 2.0 |
| 2 yr | 0.45 | 0.2-0.3 | 0.6 |
P168, P170, P156 are 2-3x worse. These include flicker and seasonal residuals but come from CME-cleaned data, and the 2-yr value
rests on ~4 pairs per station: use x1 and x1.5. The user's 0.3-0.5 mm/yr for 1-2 yr is right for 2-yr windows.

### (a) Interface slip-rate resolution, 20 x 20 km patches (1-sigma of the slip-rate change, mm/yr, E/N/U used)
| patch (x, y km; depth) | 1-yr alone | 1-yr joint | 2-yr alone | 2-yr joint |
|---|---|---|---|---|
| S (10, -10; 15 km) | 4.7 | 10.8 | 2.2 | 4.7 |
| S (30, -10; 18 km) | 4.8 | 8.5 | 2.2 | 3.5 |
| N (10, 10; 14 km) | 4.5 | 18.7 | 2.1 | 8.3 |
| N (30, 10; 17 km) | 4.1 | 8.1 | 1.8 | 3.6 |
| N (30, 30; 16 km) | 5.6 | 12.8 | 2.6 | 5.5 |
| coast/offshore (x <= -10) | 6-32 | 30-7000 | 3-16 | 14-2800 |
- 'Joint' = all 22 patches free, no smoothing, plus a translation (changes < 10 %). Offshore and coastal patches are not
  resolved without smoothing; onshore near-fault patches are.
- Roy & Jackson-like 17.5 mm/yr change on one onshore 20x20 patch: 2-yr window SNR 6-10 alone, ~4-5 joint -> recoverable;
  1-yr window SNR 3-4 alone, ~2 joint -> marginal without time smoothing. Offshore (their 'even offshore'): not from these
  stations alone.
- Whole near-fault north / south interface: 1.2 / 2.1 mm/yr (1-yr), 0.6 / 1.0 mm/yr (2-yr), correlation -0.6.

### (b) Upper-plate extension (vertical, 2 km -> interface, x -20..45)
- Resolution, 10-km panels, LL slip rate: 1-yr 5-6 mm/yr alone, 9-16 joint with the interface (x 5-45); 2-yr 2.5-3 alone,
  4.6-8 joint; whole extension 1.5 (1-yr) / 0.7 (2-yr) mm/yr. Best |r| with any interface patch 0.3-0.5, with the whole north
  interface 0.27 -> separable (unlike the slab part, |r| 0.7-0.8 with the south interface). West of x 0: poorly resolved.
  2-month offset (sigma 1.5 mm): panels 8-10 mm alone, 3-sigma Mw ~5.3. R3's 'shallow is best resolved' holds.
- P161's 2022 offset: P161 sits 7.9 km north of the trace (x 20.7). Observed -16.0 E / -25.4 N mm; Shelly depth-constrained
  model predicts -4.7 / -6.6 (residual -11 / -19); the unconstrained model -12.3 / -16.8 (residual -4 / -9). Fitting the
  depth-constrained residual with upper-plate slip needs Mw 5.9-6.2 of alternating-sign slip (unphysical); interface patches fit
  it as well or better. With P161 left out, neither source predicts more than -3..-5 mm at P161. So the P161 offset is not
  evidence for upper-plate slip: it is model-dependent (Shelly model choice) and single-station. Keep the R3 test, but decide it
  only with leave-P161-out. (NOTES 2026-12-02: the first-look Okada inversion of 2023-24 on a 0-30 km vertical plane found no
  slip beyond a uniform translation; the new test must not include that free translation.)

### (c) Differential locking and shear across the trace
- Triangles crossing the trace: P161-P159-P160, P168-P161-P160, P167-P168-P160, P168-P167-P326. South-only controls:
  P159-P158-P160, P158-P167-P160.
- 1-sigma fault-parallel shear rate: 54-69 (1-yr), 27-34 (2-yr), ~11-14 (5-yr) and ~4-5 nstrain/yr (13-yr, 2009-21, flicker
  scaling; optimistic: with a realistic 0.15-0.2 mm/yr secular velocity error ~10-15). Areal noise ~2x the shear noise.
- Changes (per window): a contrast of Delta phi 0.25 (7.5 mm/yr) gives 24-54 nstrain/yr shear on the crossing triangles: z 0.8-1.6
  per triangle in 2-yr windows, 0.4-0.8 in 1-yr. A 0.5 contrast change: z ~2-3 (2-yr). The south unlocking by 0.25 after 2022:
  +35 nstrain/yr on the two P161 triangles (z ~1 per 2-yr window). Strain is a combination of the same velocities, so the
  station-velocity inversion carries the same information; triangles are the display.

### C2. Main hypothesis H1 (north locked more than south), signs and P1 numbers
- Signs (cutde backslip, north phi 1.0, south 0.5): upper plate, north side moves ENE relative to the south (RL sense across the
  trace), e_xy +34..+144 nstrain/yr at 5-10 km depth on the plane; slab 3-7 km below the interface e_xy -40..-178 nstrain/yr,
  i.e. LL loading (2022 coseismic sense), -5..-10 kPa/yr. Reverse contrast flips every sign. The user's physical reading is right.
- P1, velocity contrast relative to uniform phi 0.75: P162 +2.7..+3.1, P161 +1.9..+2.2, P168 +0.6, P160/P159 ~0, P167 -0.5..-0.7,
  P158 -1.0..-1.2 mm/yr along-strike (smooth / sharp transition). Network contrast norm 6.8-7.6 mm/yr, 5.3-6.1 after removing a
  translation + uniform velocity gradient -> SNR ~12-14 with 2-yr noise, ~35-40 for 13-yr secular velocities.
- P1, shear: crossing triangles +65..+89 nstrain/yr above uniform locking (z 13-18 with 13-yr flicker noise; ~4-8 with 0.2 mm/yr
  secular errors); south controls +29..+38. North 1.0 vs south 0.75: +39..+54 on crossing triangles, but after the uniform
  nuisance most of that network signal goes (norm 9.4 -> 3.6) because a mean-coupling change mimics it.
- Main confound is the model, not the noise: uniform locking already gives +24..+56 nstrain/yr RL-sense shear on these triangles
  (from the southern end of locking at the slab edge and the obliquity), and the Mendocino / San Andreas shear and forearc rotation
  add to it. The discriminating signature of H1 is localization at the Ferndale line (crossing triangles ~2x the south controls),
  hence the boundary-position scan in the plan.
- P3 order of magnitude: Delta phi 0.5 at 30 mm/yr -> ~14 mm/yr differential deficit along strike -> the mean 2022 slip
  (~0.3-0.5 m) in ~25-35 yr. Plausible, not a test (depends on Delta phi and the start of loading).

## What changed in the plan because of this check (already applied)
1. Section 0: H1 as the main hypothesis with P1-P4, alternatives A1-A5, verified signs.
2. Window edges at 20 June (+ edges at the 2021 and 2022 quakes): with 20 Dec edges the 2015-16 swarm start (2015-12-19) fell on
   an edge (review must-fix 1). No time smoothing across 2022-12-20; 0-2 and 2-12 month sub-windows after the M6.4.
3. Slab2 ends at 124.85 W: updip extension to the trench needed (McCrory or extrapolation).
4. Slab-fault part a reported only jointly with c or as a bound; between-station noise covariance included.
5. Boundary-position scan added for P1.

## Remaining must-fix items (for the code and the code review)
1. One coordinate origin: the review's scripts placed stations in the on-trace frame (origin O) and patches in the epicentre
   frame (1.4 km shift). Small effect here, but test it in the new code.
2. LL sign test (north-side station moves WSW for LL) before any inversion; do not reuse the 'RL' label of
   sci_fd_okada_inversion.py.
3. Distant-quake postseismic patterns (2010, 2014, 2016) must be computed before S1 (forward afterslip or far-station
   calibrated), one amplitude each; no per-station log terms at swarm dates or for 2021/2022.
4. Inputs from raw NGL series, common mode from the far stations only; near_clean only for noise estimates.
5. Write the pre-registered expectations (Section 4 numbers above, H1 predictions P1-P4 and their signs) into NOTES before
   touching real data; keep the stop rule for short episodes.
6. The secular-state comparison (H1 vs A1) must include the slab-edge end of locking, forearc rotation and a far-field shear
   term in BOTH models; otherwise A1 is a straw man.
7. Use x1.5 noise as a sensitivity everywhere; quote the attainable p (~0.05-0.07) for random-date null tests.

## Stage list (from the plan)
S0 geometry and Green's functions 1.5 d; S1 trajectory model and window velocities (+ Roy comparison) 2 d; S2 resolution and
synthetic recovery tests 2 d; S3 secular state, H1 vs uniform coupling, boundary scan (P1, P3) 1.5 d; S4 2022 calibration vs
Shelly 1 d; S5 windowed history + Kalman check (P2, P4) 2 d; S6 swarms inside the history, nulls 1.5 d; S7 upper-plate extension
with leave-P161-out 1 d; S8 repeater overlay 0.5 d (parallel); S9 figures, NOTES, code review 2 d. Total ~15 agent days.

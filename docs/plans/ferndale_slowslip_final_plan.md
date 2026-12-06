# Final plan: how the plate interface and the Ferndale fault slipped, 2009 - 2024-12-05

2026-12-03. Consolidates plans/ferndale_slowslip_roy_plan.md (body + Decisions box + Revision R1-R6, user) and the valid
must-fixes of plans/ferndale_slowslip_roy_review.md. Where they differ, the user revision wins. Numbers quoted from the
final check (plans/ferndale_slowslip_final_check.md) are marked [check]. Workflow: this plan -> code -> Fable code review ->
production. No code yet.

**Goal (user).** See how the plate interface slips over time, and how the Ferndale strike-slip fault slips below AND above the
interface. Include the elastic response of the forearc: where the interface is locked, the overriding plate is dragged with
the slab and springs back when that part unlocks, so different locking north and south of the Ferndale line loads the forearc
in shear across the line and releases it later. The product is a slip-rate history with uncertainties, not a yes/no test.

## 0. Main working hypothesis (user), predictions and alternatives
**Hypothesis H1.** Before the 2022 M6.4 (Ferndale fault not yet broken through), the interface NORTH of the Ferndale line is
more strongly locked; the interface SOUTH of it is only partly locked. On the south side the slab creeps aseismically below the
interface; the upper plate above it is dragged inland and then slips back seaward along the interface (episodic slip on the
south interface). Because the two sides behave differently, the strike-slip behaviour along the Ferndale line changes over
time: locked and loading before 2022, rupture in 2022, afterslip and possible relocking after.

**Signs, checked with cutde backslip forward models** [check, Section C2]: NA fixed, convergence N55E, north phi 1.0 vs south
0.5 (sharp or 10-km transition):
- Upper plate: the north forearc is dragged landward more than the south -> across the trace the north side moves ENE relative
  to the south (RL sense in the upper plate). Fault-parallel shear rate +65..+89 nstrain/yr more on the crossing triangles than
  for uniform locking; stations: P161/P162 +1.9..+3.1 mm/yr along-strike, P158/P167 -0.5..-1.2 mm/yr (relative to uniform 0.75).
- Slab below the interface: the north slab is held back while the south slab advances -> LL shear loading on the Ferndale slab
  fault (the 2022 coseismic sense), -5..-10 kPa/yr at 3 km below the interface. Opposite senses above and below the interface.

**Predictions and how each is tested**
- **P1 (state, 2009-2021):** north stations more landward than south relative to uniform locking -> RL-sense shear-rate excess
  on the triangles crossing the trace, localized at the line (crossing triangles ~2x the south-only control triangles), plus
  a smaller areal signal. Tests: secular 2009-2021 velocities, two-region coupling inversion (N vs S, fault locked) vs uniform
  coupling; boundary-position scan (move the N/S coupling boundary in 5-km steps from y -30 to +30 km; the fit should be best
  at the Ferndale line, not at the slab edge); leave-P161-out; with and without a uniform strain + rotation nuisance.
- **P2 (episodes, 2009-2022):** the south interface shows transient seaward slip (rate increases on c, not on b) in the
  slip-rate history, possibly at the 2014 and 2015-16 swarm times. Tests: windowed history + Kalman check, random-date and
  same-season null tests, synthetic recovery tests (Section 4); bounds if not detected.
- **P3 (loading):** cumulative LL loading of the slab fault before 2022 matches the 2022 slip in sense and order of magnitude.
  Kinematic check: differential slip deficit (phi_N - phi_S) x V x cos(17 deg) x years vs mean coseismic slip (~0.3-0.5 m
  for Mw 6.4); e.g. Delta phi 0.5 at 30 mm/yr -> ~14 mm/yr -> ~25-35 yr. Forward model only (not an inversion).
- **P4 (after 2022):** N and S decouple; Shelly-type afterslip south; the 2023-24 westward speed-up (1-2.5 mm/yr, NOTES
  2026-12-01) is fitted as reduced south (and possibly north) coupling; the crossing-triangle shear rate moves further in the RL
  sense if the south unlocks (+35 nstrain/yr for south -0.25 [check]); relocking would reverse it. Tests: Epoch II windows,
  same nulls, leave-P161-out, far-station check.

**Alternatives kept in every comparison:** A1 uniform coupling (incl. the slab-edge end of locking, which by itself gives
+24..+56 nstrain/yr RL-sense shear on the crossing triangles [check]); A2 coupling contrast elsewhere (boundary-position scan);
A3 regional / common-mode or frame change (far stations, 150-400 km); A4 hydrology / seasonal (same-season null, U pattern);
A5 single-station or site effects (P161 at the Eel River basin edge, P168 noisy; leave-one-out). H1 is preferred only if it
beats A1-A5 on the same data with the same nulls.

## 1. Model setup

### 1.1 Surfaces (block picture: NA overriding plate carries all GNSS; GN, GS = Gorda slab north / south of the Ferndale fault)
| id | surface | geometry | role |
|---|---|---|---|
| b | north interface NA/GN | smooth Slab2, ~10 km triangles (finer near the trace), north to 41.3 N, east to 123.0 W, down to 35 km | main unknown |
| c | south interface NA/GS | same, south to the slab edge (~40.28 N onshore) | main unknown |
| a | Ferndale fault in the slab GN/GS | vertical, az 72.3 (fault frame of poster_ferndale_fault_slip.py), x -20..45 km, interface -> 30 km | free after 2022-12-20 only |
| u | upper-plate extension of the Ferndale fault | vertical, same trace, ~2 km -> interface (11-20 km along x) | free after 2022-12-20 only (R3) |
| s1, s2 | swarm patches | Fortuna 2014 (x 26-32, 17-19 km, on the junction); 2015-16 (x ~9, y ~-4, 15-20 km) | small free patches, always |

- Updip: Slab2 stops at 124.85 W [check]; extend the interface to the trench (McCrory 2012 surface, or linear updip
  extrapolation of Slab2 as in the check) and keep the offshore part as a heavily smoothed nuisance (no stations above it).
- Not in the model (R5, Decisions 4): slab edge / LFE plane, damage zone (forward bounds only). The stepped interface (Furlong)
  is a geometry sensitivity run only.
- Optional, after the main run: mapped upper-plate faults (Russ, Little Salmon / Eel River; data/faults/qf_*) as extra u-type
  panels, one at a time.
- Sign convention (one for all code): LL = coseismic sense = north side moves WSW (-x). One-line test with a station north of
  the trace. (scripts/sci_fd_okada_inversion.py labels this sense 'RL'; do not copy that.) One coordinate origin everywhere:
  the review's throw-away scripts mixed the epicentre origin and the on-trace origin (1.4 km shift) [check].

### 1.2 Time-dependent fault coupling (R1)
- **Epoch I, 2009-01 to 2022-12-20 (fault not broken through).** b and c are one continuous surface: the triangles share
  nodes across the trace and the spatial smoothing runs across it, so interface slip can vary smoothly across the Ferndale
  line but cannot jump there. a and u are locked (zero), except the two swarm patches s1, s2.
- **Epoch II, 2022-12-20 to 2024-12-05.** Nodes split along the trace: b and c are independent (no smoothing across), a and u
  free. The M6.4 coseismic step is a per-station step (not inverted here; Shelly et al. 2024 model used for checks).
- Sensitivity: (i) u free in Epoch I too (tests the 'locked' assumption); (ii) b/c split in Epoch I.

### 1.3 Locking state and its changes (R4)
- Interseismic state = backslip (slip deficit) on b+c: coupling phi(x,y) in [0, 1] times the Gorda-NA convergence (~N55E,
  ~30 mm/yr; from a published plate model, value and uncertainty fixed in advance), plus a rigid forearc rotation (Euler
  vector, 3 parameters) and a uniform far-field strain-rate nuisance (Pacific-NA / Mendocino shear). Estimated once from the
  reference window W0 (2009-01 to 2013-12, quiet, no tested event inside); for P1 also from the secular 2009-2021 velocities
  (Epoch I, episode terms included), with W0 alone as the sensitivity.
- The history = changes relative to W0: slip-rate deviation ds_k(patch) in each window k. Cumulative coupling at window k =
  phi0 - (sum of changes)/V; reported as both slip rate and coupling, kept within [0, 1] by soft bounds.
- Differential N/S locking is read from phi0 (state) and from ds_k on b vs c (changes). Its surface signature is shear across
  the trace (Section 2). Signs [check]: north more locked than south -> RL-sense shear in the upper plate across the trace and
  LL-sense loading of the slab fault below the interface; the south unlocking further moves the upper-plate shear rate in the
  RL sense (Section 0).

### 1.4 Time windows
- Main: consecutive 1-yr windows with edges at 20 June, plus extra edges at 2021-12-20 and 2022-12-20 (steps there); last
  window ends 2024-12-05. The 2015-16 swarm (starts 2015-12-19) and Roy's 2016-12-08 date then sit inside windows (an edge at
  20 Dec would put the 2015-16 swarm start on an edge: review must-fix 1). The 2014 swarm spans the June-2014 edge, so it is
  carried by the explicit episode term s1 (Section 7). No time smoothing across 2022-12-20. Afterslip just after 2022:
  sub-windows 0-2 months and 2-12 months (log-shaped motion inside a 1-yr window is otherwise averaged away).
- Display and interpretation: 2-yr windows (pairs). 6-month windows only with time smoothing (rate-change noise 2.4 E /
  1.8 N mm/yr vs 0.9 / 0.6 for 1 yr [check]). Sensitivity: window edges shifted by 6 months.

## 2. Observables
- **Station velocities per window.** Raw NGL tenv3 E/N/U daily (scripts/sci_gnss.py), not near_clean (its residual-based
  common mode and seasonal removal absorb year-long signals; used only for noise estimates). One trajectory model per station,
  fitted jointly: continuous position with piecewise-constant velocity per window; annual + semiannual constant over the record
  (sensitivity: free per epoch); steps (NGL equipment list, coseismic, manual list); distant-quake postseismic (2010 M6.5,
  2014 M6.8, 2016 M6.6) with a FIXED spatial pattern and one network amplitude each (must-fix 2); no per-station log terms for
  2021/2022 (that motion is the slip history we want); common mode from the far stations (168-479 km) only; no free
  translation + gradient per window (must-fix 3; a gradient only from stations > 80-100 km, reported with and without).
  Vertical at low weight; results must not depend on U.
- **Velocity uncertainty.** Empirical rate-change scatter between adjacent quiet windows (2009-13, 2016-21) [check]: 1-yr
  0.9 E / 0.6 N / 2.0 U mm/yr; 2-yr 0.45 / 0.2-0.3 / 0.6 mm/yr (median, 17 near stations; P168, P170, P156 2-3x worse). These
  include flicker and seasonal residuals but come from CME-cleaned data: run x1 and x1.5.
- **Strain on triangles crossing the trace.** Areal AND shear strain rate (fault-parallel shear e_xy in the az-72 frame, and
  maximum shear) per window on P161-P159-P160, P168-P161-P160, P167-P168-P160, P168-P167-P326 (all cross the trace [check]), with
  P159-P158-P160 and P158-P167-P160 as south-side controls. Strain is a linear combination of the same velocities, so it is a
  display and consistency check, not extra data: observed vs predicted for every model. 1-sigma noise [check]: shear 27-34,
  areal 55-68 nstrain/yr (2-yr windows); 1-yr twice that.

## 3. Inversion
- **Windowed history (main).** One linear least-squares problem for all windows: unknowns = phi0 (W0), ds_k on b+c (10-km
  nodes, 2 rake components within +-30 deg of convergence), a and u slip rates in Epoch II, s1/s2 episode slip, forearc Euler
  vector and far-field strain (shared by all windows). Regularisation: Laplacian in space (per surface), first difference in
  time between windows; weights by ABIC or L-curve, chosen on synthetic recovery tests, not on the data alone. Bounded least
  squares (scipy lsq_linear); slip-rate changes may be either sign.
- The slab-fault part a correlates with the south interface at 0.7-0.8 (review): report a only jointly with c or as a bound.
  Data covariance: include the empirical between-station correlation of window velocities from the quiet windows.
- **Kalman-type check.** Extend the existing network inversion filter (NIF, NOTES 2026-12-02) to b+c (+a, u in Epoch II):
  slip rate as a random walk, daily data, same Green's functions and noise model. The windowed and Kalman histories must agree
  within errors wherever either claims a change.
- **Fixed:** geometry, convergence direction and rate, Epoch I/II rules, mu 30-40 GPa (moment only), nu 0.25, distant-quake
  patterns, far-station common mode, window edges. **Free:** phi0, ds_k, a/u (Epoch II), s1/s2, Euler vector, far-field strain,
  smoothing weights, one amplitude per distant quake.
- **Green's functions.** cutde half-space triangles (as scripts/sci_fd_stress.py). Layered 1-D (Furlong average; EDGRN/PSGRN,
  ask before compiling) as a sensitivity on the final model only; expect ~10-20 % depth/moment trade-off.
- Dropped (review): rigid-block closure as a constraint (R1 replaces it physically), stress-driven model for 2014/2015-16,
  onset-time scans.

## 4. Resolution and detection (written into NOTES before any real-data inversion)
- Pre-registered expectations [check]: onshore near-fault 20x20 km interface patches 1-sigma 8-13 mm/yr (1-yr window) and
  3.5-6 mm/yr (2-yr); coastal and offshore patches unresolved without smoothing; whole north / south interface near the fault
  1.2 / 2.1 mm/yr (1-yr), 0.6 / 1.0 mm/yr (2-yr), correlation -0.6. Upper-plate extension: 10-km panels 9-16 mm/yr (1-yr) and
  5-8 mm/yr (2-yr) jointly with the interface, |r| with any interface patch <= 0.5; whole extension 1.5 / 0.7 mm/yr. Short
  episodes: >= Mw ~5.9-6.0 on b or c (review), so 2014 and 2015-16 are expected to end as bounds.
- Synthetic recovery tests, each injected into the RAW series and run through the full pipeline (trajectory -> windows ->
  inversion), reporting recovered pattern, amplitude, timing and leakage onto the other surfaces:
  1. Roy & Jackson-like: 15-20 mm/yr change on one 20x20 km onshore patch, starting at their dates (2014-03-10, 2016-12-08),
     lasting >= 2 yr; also offshore (expected: not recovered without smoothing).
  2. Shelly-like 2022 afterslip (ps_slip_dist_outfile.txt on Slab2, convergence rake, 2-month + log decay).
  3. Differential N/S locking: Delta phi 0.25 and 0.5, sharp and smooth (10 km) across the trace, as a state and as a change.
  4. Upper-plate extension slip after 2022 (e.g. 5-10 mm/yr over x 10-40) with and without interface afterslip.
  5. Swarm episodes on s1/s2 (60-180 d, Mw 5.5-6.2) inside the history.
  6. A null injection (nothing) at each window: false-positive rate per surface.
- Leave-one-station-out for every station (P160, P161, P168 named in advance), leave-north-out, leave-south-out. Drop-P160 is
  included in the synthetic recovery tests, so a loss of resolution without P160 is expected, not a surprise. P161's 2022
  coseismic offset is not predicted by any smooth source when P161 is left out [check]: results must survive without P161.

## 5. Calibration
- **2022 vs Shelly.** (i) Invert Shelly's 2-month offsets (gnss_displacements_122122_022823.txt) with our surfaces -> compare
  with ps_slip_dist (south of the rupture, peak ~4 cm, Mw ~6.2). (ii) Our trajectory-model offsets / first-window rates: same?
  (iii) Same-season random-date null on the Dec 21 - Feb 28 window first (must-fix 7). **Stop rule (must-fix 6):** if the
  Shelly-like synthetic at Mw 6.2 is not recovered above the same-season null, stop the short-episode part and report bounds;
  the multi-year history continues (its resolution does not depend on this case).
- **Roy & Jackson.** Compare station velocity changes at their four dates (direction within ~30 deg, amplitude within x1.5) on
  common stations; then check that our windowed history shows them as rate changes in the windows around their dates. At most
  one day; if it fails, record why (frame NAM20/PANGA, common mode) and move on.

## 6. Null tests
- **Random-date null test:** the window-to-window change in quiet years (2009-13, 2016-20) is the null distribution for any
  claimed change (per surface, per patch group, per triangle shear). For episodes: the same time function at random dates in
  quiet windows. **Same-season null** (dates within +-30 d of the event's calendar date in other years) is the main one for
  anything in the wet season. Say in advance: only ~15-20 independent quiet windows exist, so the smallest attainable p is
  ~0.05-0.07.
- Hydrology: horizontal/vertical ratio and pattern vs a surface load; seasonal-per-epoch sensitivity.
- Far stations (150-400 km): a change also seen there is regional / frame, not local slip.

## 7. Swarms (inside the history)
- 2014 Fortuna (Mar-Sep 2014) and 2015-16 (Dec 2015-Mar 2016): tested as (i) rate changes in the windows containing them and
  (ii) episode slip on s1/s2 with duration fixed from the seismicity (180 d, 100 d), both against the null and the synthetic
  recovery tests. 2014: the M6.8 postseismic has a fixed pattern, separated in space only. 2015-16 vs the 2016-12 M6.6 (Roy's
  date): two pre-specified hypotheses, each with its own random-date null (their ramps correlate at 0.93; no onset scan).
- Outcome: detection with location, or a per-surface Mw bound.

## 8. Repeaters (descriptive)
- Use the existing 53-family timeline (figures/fd_repeater_timeline type: one row per family >= 3 events, x along the fault).
  No lifetime cut, no p-value (pattern found by looking). Overlay family burst onsets on the slip-rate history (windows, x)
  and convert repeater slip (Nadeau-Johnson) to a slip rate per x bin, compared with the GNSS bound at the same place. Name the
  catalogue exactly (creep_events_fixed_90_uniform, Ferndale box as in NOTES 2026-12-01).

## 9. Stages, go/no-go, effort (agent days; runs minutes on <= 8 cores, nice, OMP_NUM_THREADS=1)
| stage | content | go / no-go | effort |
|---|---|---|---|
| S0 | meshes b+c (shared/split nodes), a, u, s1/s2, updip extension; Green's functions; LL sign test; block-diagram figure | geometry agreed with user | 1.5 |
| S1 | raw-data trajectory model, window velocities, empirical noise; Roy & Jackson velocity-change comparison | quiet-window scatter ~0.9 / 0.45 mm/yr; Roy dV recovered or reason noted | 2 |
| S2 | resolution maps + synthetic recovery tests 1-6, leakage matrix, leave-one-out; expectations into NOTES | tests 1-2 recovered at 2-yr; else coarsen surfaces | 2 |
| S3 | reference state 2009-21: coupling phi0, forearc rotation, two-region N/S coupling vs uniform (H1 vs A1), boundary-position scan, triangle shear observed vs predicted (P1); P3 loading forward model | phi0 stable to Euler/far-field choices; contrast localized at the line or not | 1.5 |
| S4 | 2022 calibration vs Shelly, same-season null | stop rule (short episodes only) | 1 |
| S5 | full windowed history 2009-2024.12 + Kalman check; P2 (south episodes), P4 (post-2022 decoupling / relocking) | the two agree within errors | 2 |
| S6 | swarms inside the history, random-date and same-season nulls, leave-one-out | detection or bound | 1.5 |
| S7 | upper-plate extension on 2022-24 (P161 with and without), mapped upper-plate faults optional | survives leave-P161-out | 1 |
| S8 | repeater overlay (descriptive) | - | 0.5 |
| S9 | figures, NOTES, Fable code review before production runs | - | 2 |
Total ~15 agent days. S8 can run in parallel with S1-S2.

## 10. Deliverables
- Scripts: scripts/sci_mtj_mesh.py (S0), sci_mtj_traj.py (S1), sci_mtj_hist.py (windowed + Kalman inversion, S2-S7),
  sci_mtj_synth.py (synthetic recovery and null tests) -> data/sci/mtj_slowslip/ (no raw data in the repo).
- Figures (one message each, true-scale geometry): block diagram with the Epoch I/II rules; resolution per surface for 1-yr and
  2-yr windows; small-multiple maps of slip-rate change per window (b+c, and a/u after 2022); time series of north, south and
  upper-plate slip rate with error bands and event lines; triangle shear and areal strain rate per window, observed vs
  predicted; synthetic recovery and null distributions; detection / bound table per surface and event; repeater overlay.
- NOTES entries at each go/no-go point (pre-registered expectations first).

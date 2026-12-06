# Plan: slow slip on the surfaces around the 2022 Ferndale fault (adapting Roy & Jackson 2026)

> **Decisions (user, 2026-12-03), override the plan where they differ:**
> 1. Geometry: SMOOTH interface (Slab2 / Bloch / McCrory) is the primary geometry, split into a NORTH and a SOUTH piece along the
>    Ferndale fault that may slip differently. The stepped interface is a sensitivity test only. Reason (NOTES 2026-12-03 'INTERFACE NORTH
>    vs SOUTH'): the slab models put the south interface only 0.2-1.4 km deeper 5 km either side (smooth tilt), the Furlong 4-5 km offset is
>    in the fast slab-mantle layer at 15-25 km (below the interface), and the seismicity floor is ~2 km deeper south (few northern events).
> 2. Stop at the 2024-12-05 M7.0 (defaults accepted).
> 3. Repeaters (user 2026-12-03): many families fire years apart, a little at a time (figures/fd_repeater_timeline-type plot: 53 families
>    >= 3 events, one row per family, x along the fault); a 'lifetime' cutoff is not meaningful. Use that existing figure / the per-family
>    burst onsets as the descriptive basis (as the review suggests: descriptive, permuted by cluster).
> 4. Slab edge / LFE plane: follow Roy & Jackson (interface only) - not in the model; at most a forward-model bound.
> 5. Framing (user 2026-12-03): the goal is to MODEL the slow slip; do not frame anything as testing a 'no deep change' claim.
> 6. Review (plans/ferndale_slowslip_roy_review.md): full plan NO-GO; run the lean first stage A1-A4 with its must-fixes.

2026-12-03. Science plan only (no code yet). Workflow: this plan -> Fable plan review -> code -> Fable code review -> production.

## Question
Did slow (aseismic) slip happen on the faults around the 2022 Mw 6.4 Ferndale rupture during the 2014 Fortuna swarm
(Mar-Sep 2014), the 2015-16 swarm (Dec 2015-Mar 2016), after the Dec 2021 Petrolia doublet and after the Dec 2022 M6.4?
Use the 2022 afterslip (Shelly et al. 2024: up to ~4 cm on the interface, mostly SOUTH of the rupture, in 2 months) as the
calibration case, then apply the identical framework to the earlier events.

## What we already know (do not redo; cite)
- NIF (NOTES 2026-12-02, re-check GO): no time-variable slip resolved ON the Ferndale plane; 2023-24 afterslip there <= ~Mw 6.0;
  50 % detection ~Mw 5.75 for a 60-day slow-slip event at Fortuna; 60-day spans unconstrained. Vertical strike-slip at 15-25 km
  is a weak GNSS source (areal sensitivity, NOTES 2026-12-02). => the fault plane alone is near the limit; the interface (dip slip
  under the stations) is the more visible surface. This plan adds the interfaces and ties them to the fault kinematically.
- Jan-Dec 2022 westward drift is wider than 400 km (frame / large-scale loading), withdrawn as local (NOTES 2026-11-30). A residual-
  based common mode absorbed year-long ramps. => common mode from far stations only, plus a regional gradient nuisance (NIF variant c).
- 2023-24: all near stations ~1-2.5 mm/yr faster west, decaying from the coast (NOTES 2026-12-01).
- Common contraction of the 5 fault triangles: 2014 swarm below every quiet day, 2022 likewise; 2015-16 not (NOTES 2026-12-03).
  P160 sits in all 5 triangles; P161 anomalous at quakes (Eel River basin edge); P168 noisy.
- Roy & Jackson's event dates coincide with or sit near ours: 10 Mar 2014 M6.8 (= Fortuna swarm start), 8 Dec 2016 M6.6
  (one year after the 2015-16 swarm), 20 Dec 2021, 20 Dec 2022. Their onshore patches are ~80 km east (123.2 W, 23-30 km).

## 1. Model setup (do this first; everything else is built on it)

### 1.1 Blocks and surfaces (block diagram in words)
Four blocks: **NA** (North America, overriding plate, carries every GNSS station); **GN** (Gorda slab north of the Ferndale
fault); **GS** (Gorda slab south of the Ferndale fault, north of the slab edge); **P** (Pacific / slab-edge material south of
the Mendocino structure, under the LFE zone). Surfaces = boundaries between pairs:
- (b) **North interface** NA|GN. (c) **South interface** NA|GS. Dip ~10-20 deg ENE, from Slab2/Bloch.
- (a) **Ferndale fault** GN|GS: vertical, az 72.3 deg (trace from the M6.4 aftershocks, fault frame of
  scripts/poster_ferndale_fault_slip.py; x + ENE, y + NNW), x -20..45 km. Coseismic sense = left-lateral (north side moves WSW).
- (d) **South damage zone**: deformation INSIDE GS, y -10..-2 km, x 0..25 km, 15-22 km depth (interseismic clusters at y -5.7,
  18-20 km; 2015-16 swarm y -4.2; Shelly's N-striking left-lateral + normal aftershocks). Not a block boundary.
- (e) **Slab edge / Mendocino structure** GS|P: right-lateral, strike ~293, dip 40-45 NE, ~25-32 km (LFE plane). Optional.
Junction lines: the top edge of (a) is a triple line NA/GN/GS; the south edge of (c) meets (e) on a triple line NA/GS/P.
Beyond the fault's lateral ends GN and GS are one block, so (b) and (c) join continuously there.

### 1.2 How the fault meets the interfaces: two geometries, both carried to the resolution test
- **G-step (Furlong)**: the north slab top is 4-5 km shallower (NOTES 2026-12-02). Then the vertical Ferndale plane has two parts:
  between z_N and z_S it has NA on the south side and GN on the north side, i.e. it is a **lateral ramp of the north interface**
  (part of surface b); below z_S it is the Ferndale fault proper (GN|GS). The M6.4 slip at 15-25 km and the Fortuna repeaters at
  Slab2 depth (17.6-18.7 km) and 1.5-2 km above it (post-2022) put the fault's top at or through the interface. Check: plot
  hypoDD seismicity in the fault frame against z_N(x), z_S(x) before fixing the mesh.
- **G-smooth (Slab2/McCrory/Bloch)**: one continuous interface cut along the fault trace line into b and c, fault top at the
  interface. Caveat: the Furlong step may be partly slab-crust thickness, not interface offset; the model is smoothed over 10-20 km.
- Surface ends: interfaces north to 41.3 N, south to the slab edge (~40.25-40.35 N onshore), east to 123.0 W (to include Roy's
  patches), down to 35 km; offshore updip parts kept as a heavily damped nuisance (no stations above them). Fault: x -20..45 km,
  from the interface down to 30 km; lateral and bottom edges tapered to zero (sensitivity: free bottom edge).
- Damage zone (d), two representations: (d1) a discrete set of 3-4 parallel N-striking vertical left-lateral planes (strike and
  rake from Shelly DS2 mechanisms, median); (d2) distributed strain: 3-4 volume cells with a free potency (moment) tensor each.
  Choose by resolution (likely: indistinguishable at the surface -> keep d2, one cell, or merge with a).
- Mesh: triangles ~3 km on the fault and near the junction, coarsening to ~8-10 km far east and offshore.

### 1.3 Kinematics
- Rigid-block closure at the NA/GN/GS triple line: (slip of NA rel. GS on c) - (slip of NA rel. GN on b) = (slip of GN rel. GS on a),
  all as 3-D vectors at matching points of the junction. Consequences:
  1. The fault-normal horizontal component of the two interface slips must be equal (no opening / overlap on a vertical fault).
  2. The along-strike difference = strike-slip on (a); the vertical difference = dip slip on (a) (growth of the slab step).
  3. Gorda-NA convergence (~N50-60E) is within ~15-20 deg of the fault strike (72 deg). So **extra slip on the SOUTH interface
     (GS moves more ENE under NA) requires LEFT-lateral (coseismic-sense) slip on the fault**; extra slip on the north interface
     requires right-lateral. Shelly's south-side afterslip + left-lateral is therefore the kinematically consistent pair.
  4. The ~17 deg fault-normal part of convergence-parallel slip cannot close on a vertical fault: either the interface rakes
     differ from convergence (allowed: rake window +-30 deg) or GS deforms internally near the fault = the damage zone (d).
     This gives (d) a kinematic role, not only a seismicity one.
- At the fault's lateral ends the interface slip difference must go to zero (continuity of b and c beyond the ends); same at the
  bottom edge if the fault ends inside the slab.
- At the NA/GS/P line: if NA-P does not change, the change on (c) near the edge = the change on (e).
- Implementation: closure as a soft penalty with weight lambda_c in {0 (free), moderate, hard}; compare fits (BIC). Rigid blocks
  are an approximation only near the junction (transients are local), so closure is applied on the junction strip (~10 km), not
  block-wide. Free parameters per event: slip-rate change on each patch of each kept surface (2 rake components within the window),
  one translation + regional planar gradient (nuisance), the time-function parameter(s) (Section 1.5).

### 1.4 Reference state
Unknowns are CHANGES in slip rate (or transient slip) relative to the preceding period, as in Roy & Jackson; the secular locking
is not inverted. Periods: P0 2009-01..2014-03-10; P1 ..2015-12 (2015-16 swarm start); P2 ..2016-12-08; P3 ..2021-12-20;
P4 ..2022-12-20; P5 ..2024-12-05 (stop before the M7.0, or model it as a nuisance in a sensitivity run). Velocities are piecewise
constant between events, each ramp is relative to the previous period, cumulative coupling state = sum of ramps. Ramps are fitted
jointly in one trajectory model (not sequentially) so that a 2014 change cannot leak into 2016. Roy & Jackson found the full
record unstable and split it into three spans; we test the same split as a sensitivity.

### 1.5 Time functions (one family, chosen with a parameter penalty)
- **Ramp** (Roy & Jackson): dV * H(t-t0) * (t-t0) = permanent rate (coupling) change.
- **Finite slow-slip episode**: ramp on at t0, off at t0+D -> net offset with no lasting rate change. D fixed from the seismicity
  BEFORE fitting (2014: Mar-Sep, ~180 d; 2015-16: Dec-Mar, ~100 d); fitted D on a coarse grid (30, 60, 120, 240 d) as sensitivity.
- **Afterslip**: C * log(1 + (t-t0)/T), T on a grid shared by all stations (2021, 2022; distant quakes as nuisance).
- Choice by network-level BIC with honest parameter counts (smoothed inversions: effective parameters = trace of the resolution
  matrix). Per-station delta-AIC (Roy) only for display. Onset-time scan: AIC vs t0 over 2015-06..2017-06 decides whether the
  2015-16 change goes with the swarm (Dec 2015) or the Dec 2016 M6.6 (Roy's date).

### 1.6 Resolution decides the minimum model (Stage 1, before any event inversion)
Stations: north of the fault P161, P162, P058, CAEU, P169, P168, P170 (P168 noisy, P161 basin); south P159, P160, P158, P157, P163,
P165, P166, P167, P156, P164, CME5/6 (to 2019), plus the NIF near set to 110 km and the far set for the common mode.
- Unit slip on coarse patches (3-6 per surface) -> E, N, U at stations; noise-weighted (random-date scatter, inflated x2-3 as in
  the NIF) column correlations between surfaces, SVD, model resolution matrix, checkerboard and 'one surface only' tests.
- Expected (to be checked): b vs c separable near the fault (stations on both sides at 5-30 km, depth ~15-25 km); a, d and the
  junction strip of b/c strongly correlated (all 15-22 km, within ~5 km); e weakly resolved (few stations above 28 km at 40.2-40.4 N).
- Rule: surfaces whose noise-weighted correlation > ~0.8 are merged or reported only as a joint bound. The minimum model is fixed
  and written into NOTES before any event is inverted. Closure is what keeps a/d meaningful when they are not independently resolved.

### 1.7 Stress-driven (mechanical) version
- Per event, a SOURCE with fixed slip: 2022 = Shelly coseismic model; 2021 = USGS FFMs of the two doublet events; 2014 = the
  offshore M6.8 static field (small) and, alternatively, a slow-slip source on one surface taken from the kinematic solution;
  2015-16 = same alternative. Swarm moments are far too small to drive cm-scale slip, so for 2014/2015-16 the test is internal
  consistency: does slip on one surface load the others where the kinematic model puts slip?
- RECEIVERS = the other kept surfaces, rate-strengthening. Steady-state relaxation K s = -dtau_shear (rake free along the stress
  direction) on a receiver mask; time history log(1 + t/T).
- Fixed: mu 30-58 GPa (as sci_fd_stress), nu 0.25, mu' 0.4 for Coulomb on (a)/(d). Fitted: one amplitude (a*sigma), T, and the mask
  from 3 pre-defined options (all receivers / south interface only / below 20 km). 2-3 parameters vs hundreds in the kinematic model
  -> a good fit of the stress-driven model is strong evidence; compare by BIC and by rake (stress-predicted vs convergence).

## 2. Data and trajectory model
- Raw NGL tenv3 E/N/U (as the NIF), daily, 2009-2024-12-04 (2005 M7.2 postseismic largely past; include a log term if early data used).
- Per station and component: x0 + v t + annual + semiannual (KEPT IN THE MODEL; sensitivity: amplitudes free per period P0-P3/P4-P5,
  since seasonal wobble grew after 2022) + Heaviside steps (NGL steps.txt antennas, quakes within the NGL radius, manual list)
  + log postseismic (2014 M6.8, 2016 M6.6, 2010 M6.5 if needed, 2021, 2022; T grid-searched, shared across stations per quake)
  + event time functions (1.5).
- Common mode = mean of the far stations (168-479 km, NIF set), not residual-based; regional planar gradient per period as nuisance.
- 2014 special case: the M6.8 (80 km offshore, 10 Mar) and the swarm start coincide in time, so they are separated in SPACE only:
  the M6.8 step and postseismic are broad and smooth across the network; slow slip near Fortuna is localized. Leakage tested by a
  synthetic recovery test with both injected.
- Weights: per-station noise from random-date residual scatter at the event's window length (white + flicker check).

## 3. Inversion
Weighted, Laplacian-smoothed bounded least squares (scipy lsq_linear) of the per-event dV (or offset) vectors, E/N (+U at low
weight). Smoothing weight per surface (L-curve / ABIC), not one global value. Sign relaxed: each surface has its own sign per event
(tested both ways, BIC), not Roy's one sign for all subfaults. Rake window +-30 deg about convergence on interfaces; LL or RL on (a);
Shelly mechanism rake on (d1). Options in order of complexity: M1 = b+c (smooth geometry); M2 = M1 + closure + a; M3 = M2 with
G-step; M4 = + d; M5 = + e. Keep the simplest model the BIC and the resolution test support.
Green's functions: cutde half-space triangles (as sci_fd_stress). Sensitivity: layered 1-D (Furlong 1-D average) via PSGRN/PSCMP or
EDGRN if it can be built (ask before compiling); report how slip location/moment move (expect depth/moment trade-off ~10-20 %).

## 4. Tests
1. **Calibration on 2022**: invert Shelly's own 2-month offsets (gnss_displacements_122122_022823.txt) with our surfaces -> compare to
   ps_slip_dist_outfile.txt (location south of the rupture, peak ~4 cm, moment). Then our trajectory-model 2-month offsets: same?
2. **Reproduce Roy & Jackson** dV at their four dates on common stations (direction within ~30 deg, amplitude within ~x1.5).
3. **Synthetic recovery tests per event**: inject the 2022-calibrated slip pattern (and a Fortuna-patch pattern on each surface),
   with that event's time function, scaled Mw 5.0-6.2, into the raw series at the event date AND at 50 quiet dates; run the full
   pipeline; report 50 %/90 % detection Mw and location recovery per surface per event. Include the M6.8 + Fortuna joint injection.
4. **Random-date null tests**: the same time function at >= 200 random dates in quiet windows (2009-2013 minus +-90 d around M>=5.5
   within 100 km; 2017-2020); statistic = network delta-BIC and inverted moment per surface; p = rank of the event date.
   Also a same-season version (random dates within +-30 d of the event's calendar date in other years).
5. **Hydrology**: same-season null (4); horizontal/vertical ratio and pattern vs a load (load = vertical, broad; slip = horizontal,
   localized, predicted sign pattern of U); Eureka rain vs onset; seasonal-per-period sensitivity.
6. **Single-station artefacts**: leave-one-station-out for every station (P160, P161, P168 named in advance); leave-north-out and
   leave-south-out (tests the b/c separation); a result must survive every single-station removal.
7. **Distant-quake postseismic**: far-station check (a regional ramp seen at 150-400 km is not local slip); M6.8/M6.6 log terms on/off.
8. **Areal strain**: forward-predict the 5 and 14 triangles for every accepted scenario and for the bound; compare with measured
   triangles, especially the common contraction in 2014 and 2022 (not independent data: a consistency check).
9. **Closure test**: BIC free vs closed; if closure is strongly rejected, the block picture (rigid GS) is wrong -> damage zone (d) needed.

## 5. Repeater migration test (user observation: short-lived repeaters start at the east end and move west before 2022)
- Sample fixed in advance: repeater families (creep_events_fixed_90_uniform.parquet, hypoDD where relocated) with |y| <= 8 km,
  x -15..45 km, life (first to last event) < 2 yr (sensitivity 1 and 3 yr), first event 2014-01-01..2022-12-20. Show the x-t plot first.
- Statistic: Theil-Sen slope of x_first vs t_first (westward = negative), and a diffusion fit x = x0 - sqrt(4 pi D t).
- Null tests: permute t_first among families (1e4); block permutation by year so one swarm cannot dominate; the same slope for
  long-lived families and for all relocated non-repeating events (if they show it too, it is a detection/network effect); check the
  completeness magnitude along x through time.
- Physical consistency: ~30 km in ~8 yr ~ 4 km/yr, D ~ 1 m^2/s (fluid-diffusion-like; much slower than ETS fronts). Which surface:
  compare family depths and y with the junction line (z_N, z_S) - the Fortuna repeaters sit at Slab2 depth, i.e. on the junction.
  Convert repeater slip (Nadeau-Johnson) along the front to moment and forward-model the GNSS: is it below the Stage-3 detection
  limit (then 'consistent but undetectable by GNSS') or should GNSS see it (then GNSS can confirm or reject the front)?

## 6. Staged order and go/no-go points (rough effort, agent days; compute light)
| Stage | Content | Go/no-go | Effort |
|---|---|---|---|
| 0 | Geometry: meshes G-step, G-smooth; hypoDD vs junction depths; block-diagram figure | geometry agreed with user | 1-2 d |
| 1 | Resolution (1.6): correlations, SVD, checkerboards | minimum model fixed in NOTES | 1 d |
| 2 | Trajectory model; reproduce Roy & Jackson | their dV recovered (else find why: CME, frame) | 2 d |
| 3 | 2022 calibration vs Shelly; synthetic recovery 2022 | Shelly-like slip recovered, else stop and fix | 2 d |
| 4 | 2014, 2015-16, 2021: random-date null + synthetic recovery, then inversion only if above null | p < 0.05 and above detection; else report a bound (Mw) | 3 d |
| 5 | Closure, stress-driven version, areal-strain prediction | - | 2 d |
| 6 | Repeater migration (independent of GNSS; can run in parallel with 2-3) | - | 1 d |
| 7 | Figures, NOTES, review | - | 2 d |
Total ~2-3 weeks agent time; each run minutes on <= 8 cores (nice, OMP_NUM_THREADS=1).
Proposed outputs: scripts/sci_mtj_surfaces.py, sci_mtj_traj.py, sci_mtj_inv.py, sci_mtj_stress.py, sci_rep_migration.py ->
data/sci/mtj_slowslip/. Figures: block diagram; resolution; per-event observed vs predicted vectors + slip on each surface; null
distributions with the event marked; detection-limit table; key station time series with model; repeater x-t with null band;
areal strain predicted vs measured.

## 7. What the outcomes would mean
- **2014 and 2015-16 slip on the south interface + left-lateral on the fault, closure accepted, above null and detection, and the
  2022-calibrated stress-driven model works**: the swarms were the seismic expression of slow slip by the same mechanism as the 2022
  afterslip; the fault and south interface moved together repeatedly before the M6.4. Strongest result.
- **Only network-wide ramps (also at far stations or at random dates)**: Roy-type regional/coupling or frame signal, not local slow
  slip around the Ferndale fault.
- **Nothing above detection**: report per-event, per-surface upper bounds (Mw); slow slip, if any, was smaller than ~Mw 5.5-5.8.
- **Slip only at <= 25 km, nothing on the slab edge / LFE plane (e)**: consistent with the central claim (no measurable deep change).
  A resolved change on (e) would contradict it and must be reported.
- **Repeater migration significant and GNSS-consistent**: supports a slow front along the fault-interface junction toward the
  M6.4 hypocentre. Significant but GNSS-invisible: a seismic-only result with a moment bound. Not significant vs nulls: report as
  such, with the x-t data shown.

## Choices for the user (before coding)
1. Geometry primary: G-step (Furlong) or G-smooth, with the other as sensitivity? (suggest: carry both through Stage 1.)
2. Stop at the M7.0 (suggested) or model through 2026?
3. Short-lived repeater definition (life < 2 yr suggested).
4. Include the slab edge (e) in the main model, or only as a bound?

## Revision 2026-12-03 (user) - overrides the body and the first review where they differ

**Goal, in the user's words:** see how the plate interface slips over time, and how the strike-slip (Ferndale) fault slips below AND above
the interface. Even if no fault slips above the interface, the forearc must respond elastically: where the interface is locked, one side
of the forearc is dragged along with the subducting plate, and it springs back when that part of the interface slips (unlocks). A
difference in locking north vs south of the Ferndale line therefore loads the forearc across the line (shear across the fault trace)
and releases it later. The model and the observables must capture this.

R1. **Time-dependent fault coupling.** Before the 2022-12-20 M6.4 the Ferndale fault was not broken through: north and south slab
    pieces move together; the fault is locked except small swarm patches (2014 Fortuna patch at x ~28-30 km; the 2015-16 patch ~4 km
    south of the fault, x ~9). Interface slip may vary smoothly across the fault line but not jump there. After the M6.4 the fault is free
    and the north and south interface pieces are independent (Shelly-type afterslip mostly south).
R2. **Continuous slip-rate history (main product).** Piecewise-constant slip rate on interface patches in consecutive windows (e.g. 6 or
    12 months) over 2009 - 2024-12-05 (Roy's ramp idea applied to every window, not only at quake dates), with smoothing in space and
    time; a Kalman-type time-dependent network inversion as an independent check. Resolution assessed for multi-year windows (velocity
    precision ~0.3-0.5 mm/yr over 1-2 yr), which is what Roy & Jackson resolve (15-20 mm/yr changes, even offshore) - not only for short
    episodes. Short swarm episodes are tested inside this history (rate changes in the windows around them) and reported as detection or bound.
R3. **Fault above the interface.** Add an upper-plate extension of the Ferndale fault: near-vertical, from the interface (~13-17 km)
    up to ~2-5 km, separate from the slab part (different material, may slip differently); locked before 2022, free after. Optional:
    mapped upper-plate faults (Russ fault, Little Salmon / Eel River system; data/faults/qf_*). Test first on 2022: does it explain P161's
    offset and the 2023-24 velocity changes better than interface slip alone (random-date null, leave-P161-out)? Shallow slip is the
    best-resolved case, so either it is detected or tightly bounded.
R4. **Elastic forearc response (backslip).** Include the interseismic locking state (backslip / slip deficit on the interface), not only its
    changes, so that differential N/S locking predicts shear and areal strain across the Ferndale line in the upper plate, and its release.
    Compare with the GNSS triangles that cross the fault trace using SHEAR strain as well as areal strain.
R5. Slab edge / LFE plane: not in the model (as Roy & Jackson). Repeaters: descriptive, using the existing 53-family timeline.
R6. Framing: the goal is to model slip; no 'no deep change' framing anywhere.

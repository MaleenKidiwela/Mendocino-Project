# Review: plans/ferndale_slowslip_roy_plan.md (Ferndale slow slip, adapting Roy & Jackson 2026)

Reviewer: Fable, 2026-12-03. Independent plan review (no code yet). The "Decisions" box (smooth interface primary, stop at
the M7.0, life < 2 yr, slab edge bounded only) was taken as overriding the body.

Quick numbers were computed for this review with throw-away scripts in the session scratchpad (res.py, nuis.py, shelly.py,
tf.py, rep.py). They are not project code. Set-up: cutde half-space, Slab2 depth, 31 GNSS stations within 110 km (stations.csv,
set 'near'), fault frame from poster_ferndale_fault_slip.py (az 72.3), 10 x 10 km interface patches, convergence N55E.

## Verdict: GO-with-changes, but only for a leaner first stage (below). The full plan as written: NO-GO.

The question is good and the 2022 calibration idea is the right anchor. But three parts of the set-up stop the plan from
answering its own question: (1) the trajectory model removes most of the swarm signal before the inversion sees it, (2) the
per-event translation + gradient nuisance removes about half of any interface signal, and (3) the closure constraint is
not a physical requirement for transient slip. Also, the detection levels (about Mw 5.9-6.0 per surface) mean the 2014 and
2015-16 tests will almost certainly end as bounds. The plan should say that in advance and be sized for it.

## What I checked, with numbers

### A. Kinematics (Sections 1.1, 1.3)
- The closure algebra is right. b = v(GN) - v(NA), c = v(GS) - v(NA), so c - b = v(GS) - v(GN) = slip on (a). The sign
  statement is also right: on a fault striking 72 deg, if GS moves more ENE than GN, then a viewer on the south side sees the
  north side move WSW, to their left. That is left-lateral, the coseismic sense.
- **Physically wrong as a constraint:** closure only holds if GN and GS are rigid blocks. A transient slip patch on c
  (afterslip, a coupling change) can end at the fault line like any other patch edge. That edge is a dislocation line with a
  stress concentration in an elastic slab, and nothing requires slip on (a). Rigid-block closure holds for long-term
  motion, not for a 20-km transient. The plan's own words ("transients are local") are the reason it does not apply. So closure
  is one hypothesis ("the fault takes up the difference"), not a constraint, and should not be used to make (a) or (d)
  "meaningful when they are not independently resolved" (1.6). That would put the answer in by assumption.
- **Not testable at our signal level:** after the translation + gradient nuisance, the slip difference (c - b) on the junction
  strip (x -10..40, 10 km on each side) has 1 sigma = 18 mm (offset, sigma_h 1.5 mm) and 14 mm (2-yr rate). So a differential of
  about 5-6 cm is needed for 3 sigma. Shelly's 2022 afterslip peaks at about 3.3 cm. The closure-vs-free BIC test (4.9) will
  not decide anything.
- The 17-deg fault-normal argument (1.3 item 4) is right only for the DIFFERENCE between b and c: 0.29 x (difference in slip)
  must vanish, not 0.29 x the slip itself. With a +-30 deg rake window on each interface it is always satisfied by small rake
  changes, so it does not make (d) kinematically necessary. Delete "this gives (d) a kinematic role".
- Smooth-interface decision: fine. Slab2 depth along the trace runs from about 13-14 km (x -10..0) to 18-20 km (x 30), so the
  junction line plunges ENE. The fault top at the interface agrees with the M6.4 at 15-25 km.

### B. Resolution with the real stations (1.6, 5)
Station noise: sigma_h 1.5 mm, sigma_u 5 mm for a swarm-window offset. This is optimistic: the NIF needed x2.2-2.9 inflation.
Values are 3-sigma uniform slip and Mw (mu 40 GPa) for x -10..40, b/c out to |y| 25 km, with no CME5/6 (for 2021, 2022).

| surface (area) | alone, no nuisance | alone + translation/gradient | jointly with the others + nuisance |
|---|---|---|---|
| b north interface (1150 km2) | 9 mm, Mw 5.69 | 18 mm, Mw 5.88 | 23 mm, Mw 5.95 |
| c south interface (1150 km2) | 10 mm, Mw 5.71 | 17 mm, Mw 5.86 | 34 mm, Mw 6.06 |
| a fault, interface to 30 km (730 km2) | 29 mm, Mw 5.88 | 39 mm, Mw 5.97 | 102 mm, Mw 6.25 |
| d damage zone, one N-striking plane (140 km2) | 117 mm, Mw 5.81 | 172 mm, Mw 5.92 | 245 mm, Mw 6.02 |

- Single 10 x 10 km patches need 5.5-10 cm (b, c), 15-35 cm (a) and about 20 cm (d) for 3 sigma. So only a few patterns are
  resolved. The SVD falls by about 5x within the first 10 values.
- Correlations after the nuisance: c-a 0.68-0.78 (above or at the plan's own 0.8 merge rule once noise is realistic), a-d
  0.5-0.7, b-c 0.3-0.5 (whole surfaces) and 0.56-0.75 for neighbouring strips across the fault (no nuisance). Reading: b vs c
  can be told apart only at the whole-surface level. (a) and (d) cannot be resolved from GNSS. (e) is weaker still.
- Calibration: a forward model of Shelly's 2-month afterslip (ps_slip_dist_outfile.txt, placed on Slab2, convergence rake)
  gives potency 7.3e7 m3, i.e. Mw 6.16-6.25 (mu 30-40 GPa). It predicts 2-4 mm W at P159, P160, P167, P158, P161, P168, close
  to Shelly's observed 2.7-5 mm. Its network SNR is 6.3 raw, 3.4 after a free translation and **2.9 after translation +
  gradient**. Shelly's own offsets are <= 5 mm with sigma 2.4-3.3 mm (each <= 2 sigma), in Dec-Feb (wet season). The
  calibration case is itself marginal.
- So 2014 and 2015-16 slow slip would have to be about Mw 5.9-6.0 or larger (about half the moment of the 2022 2-month
  afterslip) to be seen. This agrees with the NIF (60-d Fortuna, 50 % at Mw 5.75; NOTES 2026-12-02).

### C. Trajectory model (2, 1.4, 1.5)
Fraction of the episode waveform left after the other terms are fitted (one station, white noise, daily 2009-2022):

| model | 2014 180 d | 2014 60 d | 2015-16 100 d |
|---|---|---|---|
| single velocity + annual/semiannual (no break at the date) | 0.60 | 0.58 | - |
| + free per-station log term for the M6.8 (same day) | 0.14 | - | - |
| plan as written: velocity breaks at P0/P1 (= 2014-03-10) and P1/P2 (= 2015-12) | 0.15 | 0.18 | 0.13 |
| plan + free M6.8 and M6.6 log terms | 0.03 | 0.05 | 0.11 |

- The period breaks fall on the swarm dates, so the "ramp" and the "episode" are fitted at the same t0. In practice the free
  rate change absorbs the episode.
- A free log amplitude per station at 10 Mar 2014 absorbs any local transient that starts that day. The plan's "separated in
  space only" works only if the M6.8 postseismic is given a FIXED spatial pattern (a forward model, one network amplitude), not
  a free amplitude per station.
- For 2021 and 2022 the plan has afterslip twice: once as per-station log terms (Section 2) and once as the event time function
  (1.5). If both stay in, nothing is left for the inversion.
- Ramps at Dec 2015 and Dec 2016 correlate at 0.93 after the nuisance terms. The AIC onset scan cannot choose between the swarm
  and Roy's date with ~1-2 mm/yr signals (onset uncertainty of order sigma/dV ~ 1 yr).
- Roy & Jackson's per-station delta-AIC assumes white noise and fits many free terms. With flicker noise it overstates
  significance. The plan is right to decide with random-date null tests. But the quiet windows (2009-13 minus +-90 d of
  M>=5.5, and 2017-20) hold only about 15-20 independent 180-d windows. So ">= 200 random dates" are strongly overlapping, and
  the attainable p is about 0.05-0.07. Say so and use the same-season version as the main null.
- Seasonal: a 180-d episode starting in March has the shape of half an annual cycle. Seasonal amplitudes free per period
  (sensitivity) remove more of it. Keep seasonal fixed across the tested date in the main run.

### D. Repeater migration (5)
I ran the stated selection on data/sci/continuous_creep/creep_events_fixed_90_uniform.parquet: |y| <= 8, x -15..45, first
event 2014-01-01 to the M6.4, events before the M6.4 only.
- 17 families qualify, and the SAME 17 for life < 1, 2 and 3 yr. The long-lived control group is EMPTY (0 families), so the
  life cut does nothing and the planned control cannot be run.
- The 17 form 3 groups: Fortuna 2014 (5 families, x ~29, y ~0, 17-18 km), the 2015-16 swarm (2, x ~9, y -5), and the
  interseismic clusters 2020-22 (8, x ~7, y -6), plus 2 strays (2017-18). Naive Kendall tau -0.51 (p 0.003) and Theil-Sen
  -2.8 km/yr. The effective N is about 3 episodes, so this is one comparison: "east cluster earlier than west cluster".
- The "front" also moves 5-6 km OFF the fault (y 0 -> -6) into the southern damage-zone clusters. It does not move along the
  fault-interface junction, which contradicts the plan's physical reading.
- The pattern was found by looking at these data, so a p-value is post hoc.
- The box here holds 39 families, while NOTES 2026-12-01 has 53 fixed_90 families in the Ferndale box. The catalogue must be
  named exactly.
- D: with x^2 = 4 pi D t, 30 km in 8 yr gives D ~0.3 m2/s, not ~1 (1 m2/s holds for x^2 = 4Dt). Minor.

## Must-fix (before code)
1. **Trajectory model:** no velocity break at a tested episode date. The null model for an episode is "no change". The
   piecewise velocities P0-P5 are a separate hypothesis (Roy's ramp), tested separately. Numbers: episode retention 0.15 -> 0.60.
2. **Distant-quake postseismic (M6.8 2014, M6.6 2016, 2010):** use a fixed spatial pattern (forward afterslip/viscoelastic
   pattern, or far-station-calibrated) with one network amplitude. No free amplitude per station at the swarm dates (0.60 ->
   0.14 otherwise). For 2021 and 2022, the event time function replaces the per-station log terms. Never fit both.
3. **Nuisance:** do not add a free translation + planar gradient per event on top of the far-station common mode. It removes
   about half of the interface signal (Shelly SNR 6.3 -> 2.9). Estimate any gradient from stations > ~80-100 km or give it a
   prior from the random-date scatter. Report results with and without it.
4. **Closure** is a hypothesis, not a constraint. Remove "closure keeps a/d meaningful". If kept, run it only as one
   alternative model, and only for an event whose b/c difference exceeds ~6 cm (none expected).
5. **Minimum model fixed now:** b + c (smooth, coarse) as the main model. (a) only as a joint bound or as the closure-hypothesis
   variant. (d) and (e) out of the GNSS inversion (bounds only, from forward models). G-step out of the main line (the
   Decisions box already demotes it).
6. **Pre-registered expectation and stop rule:** write in NOTES before running that slow slip is detectable on b or c only if
   it is >= ~Mw 5.9-6.0 (offset windows), and that the 2014 and 2015-16 results are expected to be bounds. Stop rule: if the
   Shelly-pattern synthetic recovery test at Mw 6.2 is not recovered above the same-season random-date null for 2022, stop
   the GNSS part and report bounds only.
7. **2022 calibration must face the same null:** Shelly's offsets are <= 2 sigma per station and fall in the wet season. Run
   the same-season random-date null on the Dec 21-Feb 28 window before comparing with ps_slip_dist.
8. **Replace the onset scan (1.5)** by two pre-specified hypotheses (Dec 2015 swarm, Dec 2016 M6.6), each with its own
   random-date null (ramp correlation 0.93: the scan cannot decide).
9. **Repeater test:** name the catalogue. Compute life from pre-M6.4 events only. Permute at the level of clusters (DBSCAN
   in x-y-t, or episode), not families. Report y as well as x (the front leaves the fault). Since the long-lived control is
   empty, use all relocated non-repeating events in the same box as the control, with the completeness check along x.
   Present the result as descriptive (post hoc).

## Should-fix
1. **Sign labels:** scripts/sci_fd_okada_inversion.py calls "north side moves toward -x (WSW)" right-lateral (lines 47-51,
   77). That is LEFT-lateral, the coseismic sense the plan uses. NOTES 2026-12-02 Okada entries say "RL" for this same
   sense. Use one convention (LL = coseismic) in the new code and add a one-line test with a station north of the fault.
2. Noise: use the random-date scatter at each event's window length with flicker noise (the NIF inflation x2.2-2.9). The Mw
   levels above shift up by about 0.2 with x2 noise.
3. Roy & Jackson reproduction (Stage 2): compare station dV vectors only (their frame is NAM20/PANGA and their Green's
   functions come from PyLith). Do not try to reproduce their inversion. One day at most; if it fails, note it and move on.
4. Stress-driven model (1.7): drop it for 2014 and 2015-16 (no known source, so it is circular). For 2022, keep it only if
   the kinematic result passes the null.
5. Effective parameters from the trace of the resolution matrix are fine for display, but the decision should rest on the
   random-date null and the synthetic recovery test, not on BIC with smoothing.
6. Vertical: keep a low weight. Hydrological loading is mostly vertical, but so is about half of the interface signal's
   distinctive pattern (uplift vs subsidence across the hinge). Check that results do not depend on U.
7. Leave-one-station-out: P160 alone sits above both the swarm patch and c. Drop-P160 recovery should go into the synthetic
   recovery test, so that a "fails without P160" result is expected, not a surprise.

## Leaner first stage (proposed; ~4-5 agent days instead of 2-3 weeks)
- A1 (1 d): data vectors. For each event (2022 first, then 2014, 2015-16, 2021): a window offset or rate change per station
  from a trajectory model with no break at the tested date, fixed-pattern distant-quake terms and the far-station common mode.
  The same code run at random dates (same season and all quiet) gives the null.
- A2 (1 d): Green's functions for b and c (smooth Slab2, 10-km patches, x -20..60, to the slab edge in the south and 41.3 N in
  the north), plus one fault panel set for a bound. Run the synthetic recovery test with the Shelly pattern scaled Mw 5.6-6.4.
- A3 (1 d): 2022 calibration against the same-season null. Stop rule as in must-fix 6.
- A4 (1 d): 2014, 2015-16, 2021 with the identical pipeline, giving a detection or a per-surface Mw bound.
- In parallel (0.5-1 d): repeater x-t figure with y shown, cluster-level null, descriptive wording.
- Deferred, unless A3/A4 detect something: closure, G-step, damage zone, slab edge, stress-driven model, onset scans,
  full Roy reproduction, layered Green's functions.

## Bottom line
The plan is careful about nulls and synthetic recovery tests, which is good. But its model set-up is larger than the data can
support. GNSS can just about see the 2022 afterslip (about 3 sigma after the nuisance terms) and can separate north from
south interface only as whole surfaces. It cannot resolve the fault, the damage zone or the slab edge, and it cannot test
closure. As written, the trajectory model would also remove the swarm signals it is looking for. Fix the trajectory model
and the nuisance, run the lean stage, and expect bounds of about Mw 5.9-6.0 for the swarms.

# Code review: S0 (geometry, Green's functions) and S1 (trajectory model, window velocities)

Fable, 2026-12-03. Scripts reviewed: scripts/sci_ffslip_s0_geometry.py, scripts/sci_ffslip_s1_velocities.py (as of NOTES
2026-12-03 'NOT REVIEWED' entry). Plan: plans/ferndale_slowslip_final_plan.md, check: plans/ferndale_slowslip_final_check.md.
Short tests run on smoke-sized data (10 near stations, 100 far stations for the common mode); throw-away scripts in the session
scratchpad (cr_ffslip/t1-t5.py), not project code. Scripts were not modified.

## Verdict: GO-with-fixes
S0 is correct: frame, signs, cutde use and mesh topology all pass the checks I ran. S1's structure is right, but four of its
modelling choices move window velocities by 0.5-1.5 mm/yr (about the size of the 1-yr noise), exactly in the windows we want to
test (2012, 2014-15, 2016, 2019-20, 2021-23). Fix 1-6 before the production run. Each is small.

## What I checked and found correct
- Frame: en()/to_xy() use the poster frame (az 72.3, origin O on the trace); the fault panels sit at y = 0 (max |y| 2e-15 km);
  the epicentre is at y +1.39 km. Quake sources, stations and meshes all go through en().
- cutde: units are metres, observation points are at z = 0, and the shallowest triangle vertex is at 5.49 km depth (all z < 0).
  Component signs (my test): unit strike-, dip- and tensile-slip each give a jump of +1 along s, d and n on the normal side, so
  one CUTDE_SIGN covers all three. local_slip() gives the requested block motion with either vertex order. The LL rectangle
  jump is exactly -x for the north side. P161 moves -x for LL on the slab fault. The c1 jump equals c1 to within 1e-3.
- Backslip direction: uniform phi 0.75 moves the coastal stations landward at az 53-57 (N55E). Correct.
- quake_rect: the hanging-wall normal (sin(dip) x dip direction + cos(dip) x up) and the slip vector (rake 90 = up-dip) follow
  Aki-Richards. The predicted 2014 coseismic matches the free steps in sign and shape (ratio 0.76-0.87 at all four stations), so
  the 1.25x size does not matter: the network amplitude absorbs it.
- Mesh: the west edge reaches the McCrory deformation-front edge to within 0-15 km at 40.45-41.2 N (depth 5.5-6 km). The junction
  depth mismatch is 0. Epoch II has 0 edges joining b to c (my test); Epoch I joins them through the 24 trace nodes (115 edges).
- S1 design: the integrated window columns give a continuous, piecewise-linear position. Windows outside the record are skipped
  (no collinearity with the offset). Steps sit at the quake day + 1 and the quake day is dropped. Partitioned least squares for
  the network amplitudes is correct (Frisch-Waugh), and so is the bounded solve (min a'Aa - 2a'b with a >= 0).
- Window edges: the code refuses edges within 30 d of a tested date; the windows that end or start at a quake are shifted by +1 d.
- Injection: inject() adds to the raw series after the sigma filter and quake-day removal, before the common mode. It also enters
  the far-station common mode (realistic). The +3 mm/yr ramp test is recovered exactly, as expected for a linear model.
- Runtime and memory are small: common mode from 100 far stations takes 11 s on 6 processes; fit_network takes about 1 s per
  near station (serial); a full S1 run takes about 3-5 min. S0 G arrays are under 100 MB. OMP threads are 1 and the process cap
  is 8.

## Must-fix
1. **Small-quake steps are not sub-mm. S1 lines 15-16 and 135-142 (default off).** With --ngl-small-quake-steps on 9 near
   stations, the free steps are:
   - 2010-02-04 M5.9: +1.1..+1.8 mm E at 7 stations.
   - 2019-06-23 M5.6: P157 -2.0 E / -2.1 N, P158 +2.0 / +1.6. This quake is only 3 d after the 2019-06-20 window edge.
   - 2020-03-09 M5.8: P159 +1.9 E / +4.6 N.
   - 2012-02-13 M5.6 (Roy & Jackson date): +0.35..+0.6 mm E.
   Dropping these steps moves window velocities by up to 0.8 mm/yr in 2009-10, 0.6 E / 0.9-1.4 N in 2011-12, 1.0-1.3 N in
   2014-15 (2015-01-28 quake) and 1.2-1.6 in 2018-20.
   Fix: compute S0 coseismic patterns for these five quakes as well (same quake_rect, ComCat mechanisms). Fit one amplitude each
   as a step: pattern x amplitude, not free per station. This matters most at 2012-02-13, which is a tested date, and at
   2010-02-04, where a free step 25 d after the M6.5 trades off with the 2010 postseismic (that amplitude drops from 0.014 to 0).
   Keep free per-station steps and no steps as sensitivities, and report the window differences.
2. **Free 2016-12-08 steps at a tested date. S1 line 136.** The S0 prediction at the near stations is under 1 mm (E/N 0.3-0.9,
   U -0.1..-0.3). The free steps instead take U +2.2..+4.5 mm and N -2.5 mm at P168. That is wet-season signal or noise,
   absorbed at the Roy & Jackson date.
   Fix: for q2016 use the S0 pattern as a fixed step (or pattern x one network amplitude), not free per-station steps. Keep free
   per-station steps for 2010 and 2014: their signal is 10-15 mm and well determined. P161's 2010 N step is -9.6 observed vs -1.3
   predicted, a site effect, so a pattern-only 2010 step would leave -8 mm in the residuals.
3. **The noise level is taken from the check, but our pipeline is about 2x noisier at 2 yr. S1 lines 66 and 108-112, used in
   add_noise() lines 312-318.** Rate-change scatter in quiet windows, median of 10 stations (P170 excluded by the median):
   | window | E | N | U (mm/yr) |
   |---|---|---|---|
   | 1 yr, ours | 1.08 | 0.75 | 2.94 |
   | 1 yr, check | 0.9 | 0.6 | 2.0 |
   | 2 yr, ours | 0.96 | 0.46 | 1.57 |
   | 2 yr, check | 0.45 | 0.25 | 0.6 |
   Only the per-station factor uses our scatter; the absolute level still comes from the check. The x1.5 run does not cover 2x.
   Fix: sig_dv(L) = max(check, own network median) at L = 1 and 2 yr, keeping the same L scaling outside that range. Then apply
   the x1.5 variant on top. Write the S1 go/no-go against this table in NOTES.
4. **The common mode moves the target windows. S1 common_mode() and far_fit(), lines 182-214.** The far set centres on the
   Sacramento Valley and Sierra (mean 39.95 N, 121.5 W; 73 of 100 east of 122.3 W). Its window rates are E -2.5 mm/yr in
   2021-12..2022-06, E -1.8 / N -2.7 in the 0-2 months after the M6.4, and U +-5-7 every year (-32 in Dec 2022-Feb 2023).
   With only the 27 far stations west of 122.3 W, 1-yr window rates change by up to 0.9 mm/yr (2013-14 N) and the 0-2-month
   window by 1.4 N / 0.8 E. Without a per-window translation term, this goes straight into the slip history.
   Fix:
   - Write the CME window rates: fit the CME series with design(m, W, []).
   - Run the west-only CME (lon < -122.3) as a recorded sensitivity, and carry the per-window |difference| as a systematic.
   - Prefer west-only for U: U scatter drops from 2.94 to 2.24, while E/N barely change (1.21 / 0.68).
   - Also include NGL type-2 steps in far_fit(). It uses equipment steps only, so Bay Area far stations keep the 2014 Napa step.
5. **tau = 30 d decides the 2014-18 windows. S1 --tau, patterns() line 176.** The 2014 amplitude is 0.054 / 0.076 / 0.143 for
   tau 10 / 30 / 100 d. Window E velocities in 2014-15 then shift coherently across stations by +0.2..+0.5 / -0.3..-1.0 mm/yr
   (P162 -1.03), and by up to 0.5 in 2015-16 and 2016-17.
   Fix: grid tau (10, 30, 100, 300 d) by total network misfit. Use the best tau and carry the spread as a systematic on the
   2014-2018 windows. Without this, the 2014 swarm window cannot be read.
6. **cutde from another session's /tmp scratchpad. S0 line 64; also used by sci_fd_okada_episodes.py and
   sci_fd_areal_sensitivity.py.** S2-S7 import S0, so a cleanup of that folder breaks every later stage. The cp311 wheel
   (cutde 26.3.6) can be downloaded (pip download worked).
   Fix, with the user's OK: `pip install cutde==26.3.6` into the lfe env, or `pip install --target /home/seismic/pylib
   cutde==26.3.6 mako` (outside the repo). Read that path from one constant or environment variable, try-import it, and stop with
   a clear message if it is missing.

## Should-fix
a. **Network amplitudes are fitted with equal weights. S1 lines 241-248.** E, N and U, and every station, get the same weight.
   P170 (2019-21 window velocities -37 E / -42 U mm/yr, probably monument or landslide motion) and the noisy U dominate the sums.
   Weight each station and component by 1/s2c from the previous iteration.
b. **The Roy & Jackson fit re-estimates the amplitudes. S1 line 393.** The 2014 amplitude falls from 0.069 to 0.038 because the
   velocity break at 2014-03-10 trades off with the log term. Fix the amplitudes at the main-fit values (add a fixed-amplitude
   argument to fit_network) before computing dV.
c. **The quiet windows include tested dates. S1 QUIET, line 67.** 2009-10 (M6.5), 2011-12 (Roy & Jackson 2012-02-13) and
   2016-17 (2016-12-08) are in the noise sample. Also report the scatter without the windows that contain or touch a tested date,
   and use that sample for the random-date null.
d. **Co-located duplicates in 'near'.** CME5/CME6 and P327/P793 (same coordinates). Keep one of each; the check excluded
   CME5/6.
e. **P170 2019-21 windows.** Flag them as non-tectonic. Its station factor (about 10) inflates every P170 window, including the
   good 2008-18 ones.
f. **Station factor = 1 when there are no quiet windows (S1 line 314).** This applies to CAEU (from 2018) and to partial records
   (GASB, WDCB). Use the network 75th percentile instead of 1.
g. **Injection path.**
   - Pool.starmap needs a module-level inject function; a lambda or closure raises PicklingError (verified).
   - Allow a precomputed CME to be passed when the injection is zero at the far stations.
   - For hundreds of null runs, use linearity: fit the injected signal alone with the stored masks. Keep full runs for
     injections near 2010, 2014 and 2016, where the >= 0 amplitude bound makes the fit nonlinear. A landward 2014 transient can
     be absorbed by the 2014 amplitude.
h. **Two vacuous or degenerate items in the S0 topology.**
   - edges1_cross_trace (S0 line 495) is always False because no edge crosses y = 0 by construction. Replace it with the
     explicit test 'no Epoch II edge joins b and c' (it gives 0 now).
   - One Epoch II copy node (a trace node used by no c triangle) is an orphan with a zero column. Drop it or damp it.
i. **s1 overlaps a/u.** s1 (y 0, x 26-32, 17-19 km) lies in the plane of the a/u panels at the junction. In Epoch II, s1 and a/u
   columns are near duplicates. Do not free both in S5.
j. **The frame comes from exec of the poster script (S0 line 79).** If the poster script or the aftershock file changes, the frame
   moves silently. Assert AZF = 72.3 +- 0.05 and O equal to the saved value. The 'one origin' test compares against the same
   exec'd xy(), so it is circular. The real guard is that later stages read sta_x/sta_y from s0_greens.npz.
k. **P1 forward numbers differ on the south side.** They are about 1.7x the pre-registered check: P158 -1.9 vs -1.0..-1.2, and
   P167 -1.2 vs -0.5..-0.7. North and centre match. I found no bug; this is probably the updip extension or the south edge.
   Record the cause in NOTES before S3, because P1 is pre-registered.
l. **Seasonal residuals in the half-year and 2-month windows (2021-06 to 2023-02).** Year-specific seasonal signal can bias
   them; the CME U rate is -32 mm/yr in the 0-2-month window (the Jan 2023 atmospheric-river winter). Run --seasonal-epoch and
   the same-season null before interpreting these windows.
m. **The first days of the 2021/2022 afterslip go into the free coseismic steps.** Say so in the S4 comparison with Shelly's
   2-month offsets: our step plus the 0-2-month rate is the comparable quantity.

## Vertical-noise excess in the smoke test
It is mostly not a code error:
- The 4-station smoke test includes P168. With 10 stations, the 1-yr U scatter is 2.94.
- The far-station common mode carries Central Valley and Sierra hydrology. A west-only CME gives 2.24, close to the check's 2.0.
- At 2 yr, U is 1.4-1.6 vs 0.6. The check's 2-yr U (a 3.3x drop from 1 yr, on about 4 pairs per station) looks optimistic.
  Use our own value (must-fix 3) and keep U at low weight.

# Code review: scripts/sci_fd_nif.py (NIF, Ferndale fault + joint common mode), 2026-12-02

Reviewed against plans/ferndale_nif_plan.md and plans/ferndale_nif_review.md (14 required changes), using the outputs in
data/sci/ferndale_nif/ and figures/fd_nif.png. Small checks only; nothing was rerun.

## Verdict
**The filter core is correct. The reporting is not.** The Kalman filter, RTS smoother, lagged covariances, sign, Green's
functions, moment units and likelihood all check out (details below). The negative result ("no resolvable Ferndale slip")
stands. Three of the headline numbers are wrong as stated and must not be reported in their current form:
- The 95 % upper bounds (2014 Mw 4.7-5.1, 2016 Mw 4.75-5.2, 2023-24 Mw 5.4-5.84) come from the prior, not the data. At
  alpha_LR the filter recovers about 1 % of a 60-day Mw 5.6 slow slip and 23 % of the 2-yr afterslip.
- The "random-date scatter" thresholds (Mw 5.65-5.8, and z_null up to 4.5) are not valid for the 2022 span. The prior is
  not stationary, and the null rests on about 3-4 independent windows.
- "No slip above ~1.1 formal sigma" is slightly too strong. The real maxima are 1.44 (group), 1.93 (patch) and 2.11
  (2026 run, patch).

## Checks that passed (equations and plumbing)
- **Predict step.** In-place F P F' for [slip, rate] with F = [[I, dt I], [0, I]] is right: rows first, then columns
  using the updated rate columns. The integrated random walk Q is a2 * [[dt^3/3, dt^2/2], [dt^2/2, dt]], with dt in
  years and qs = alpha * 1e16 / (mu * A) * 1e3 in mm/yr/sqrt(yr), so the units are consistent.
- **Other noise states.** Gauss-Markov: phi^2 on the diagonal plus sgm^2 (1 - phi^2), correct. Common mode: reset to 0
  with variance SIG_C^2 each epoch, correct as white noise. Free offsets: SIG_FREE^2 added at the predict step into the
  bin that starts on the quake day, correct.
- **5-day bins and gaps.** dt is taken from bin midpoints, so the uneven bins at quake and span edges are handled. Bins
  with no data are prediction only. The process noise scales with dt, so it is consistent across bins and gaps.
- **Update and likelihood.** Joseph-free update with explicit symmetrisation. Log-likelihood
  -0.5 (log det S + v' S^-1 v + n log 2 pi), using data set 0 only, is correct. The leave-one-out normalised innovations
  are correct.
- **RTS smoother.** C_k = PF_k F' PP_{k+1}^-1, using the DT of k+1. Covariance update
  PF + C (Ps - PP) C' is correct.
- **Increment variances.** slip_cov = C_j ... C_{k-1} Ps_k gives Cov(s_j, s_k | all data), and
  Var(Δ) = V0 + V1 - C01 - C01' is correct. kidx returns the last bin ending at or before t, which is fine.
- **Sign and units.** fern_sign gives +1 = north side moves WSW = 2022 coseismic sense. The Mendocino right-lateral check
  is right. Moment = mu * A * slip_mm / 1e3 in N m, with Mw = (log10 M0 - 9.1) / 1.5. NGL steps columns are 4 =
  distance and 5 = magnitude, correctly parsed.
- **Synthetics.** Smoother(Y + U) - smoother(Y) is valid because the filter is linear with a shared mask.
- **Coseismic check.** A jump on the slip states at 2022-12-20 gives total +3.57e18 ± 0.14e18 N m (Mw 6.30) in the
  coseismic sense. This confirms the sign, the Green's-function amplitude and the data plumbing.
- **Common-mode tests.** The injected 6 E / -4 N mm uniform transient is recovered with 0.23 mm rms error and less than
  3e14 N m of leaked moment. The NIF common mode matches the far-station weighted mean with r = 0.98 (E) and 0.99 (N),
  and an rms difference of 0.28 / 0.15 mm.
- **Innovations.** Median chi2 per observation is 0.80 (near) and 0.87 (far), with ACF at lag 1 of about 0. That meets
  review item 9, apart from outliers P170 (chi2 4.5 / 6.0, ACF1 0.24-0.33) and CABL E (6.5).
- **Leave-one-station-out** (P159, P160, P161, CME5): the 2022 group z values change by ≤ 0.3. The result is stable.

## Required fixes (numbered)
1. **Upper bounds are prior-driven. Replace them.**
   - `M0_ub95 = M0 + 1.96 * sd` from a shrunk smoother is a Bayesian credible bound under that alpha. It rises steadily
     with alpha. For the 2022 span, total Mw_ub95 is 4.53 (ML), 5.40 (LR), 5.64 (x3), 5.84 (x10), 5.94 (x30), 6.01
     (x100). Recovery of the injected 2-yr afterslip is 23 % (LR), 81 % (x10), 100 % (x30) and 110 % (x100). For the
     60-d 2014 Fortuna slow slip it is 0.9 % (LR), 8.5 % (x10), 21 % (x30) and 46 % (x100).
   - So the bounds at LR..x10 measure the prior. They are also lower than the method's own detection threshold: Mw 5.4
     is "excluded" even though Mw 5.8 is not detected.
   - Report data-driven bounds instead, only from runs whose recovery is about 100 % for the signal in question:
     - 2023-01..2024-11 (2-yr, rupture-box afterslip): use LRx30/LRx100, giving total ≤ about Mw 6.0 (≈1.2e18 N m,
       about 25 % of the M6.4 moment).
     - 60-d spans: no run reaches full recovery, so give no bound from this filter. Alternatively run a 60-d dose sweep
       and quote the injected Mw at which the expected recovered z = 2 (my rough de-shrunk estimate is about Mw 5.7).
   - Also: 1.96 sd is the upper end of a two-sided 95 % interval, i.e. one-sided 97.5 %. Either say that, or use 1.645.
2. **The random-date null / z_null is invalid for the 2022 span. Fix it or drop it.**
   - (a) **Non-stationary prior.** The slip-rate random walk starts at 2009 with a tight prior, so the prior variance
     grows with time (see the widening bands in fig (a)). For 682-d windows, the formal sd of the total at the null
     dates (2010-2012, 2017) is 6.1e16 at LR, against 11.3e16 for the 2022 span. The recovery fraction also differs:
     0.14-0.21 at the null and dose dates vs 0.23 for the 2022-12-20 start. When the prior dominates, the ratio
     scatter/formal grows with the prior. So the inflation factor measured early in the record (0.27) understates the
     2022 ratio, and z_null is biased high.
   - (b) **Too few independent windows.** The 120 null windows of 682 d all start in 2010-03..2012 or 2017-02..07,
     because of the quake and 2014-16 exclusions. That is about 3-4 independent samples, so the rms is uncertain by
     roughly a factor of 2.
   - (c) **Poorly resolved groups.** For groups that remain prior-dominated even at high alpha (E/Fortuna:
     infl 0.26-0.43 at x30-x100), z_null mostly amplifies the prior.
   - Consequences: the "stable_null" flags (2022 W at LR/LRx3, 2016 total at LRx3, 2022 E/Fortuna at LRx10, with
     z_null 2.5-4.5), panel (d)'s dotted curves, and the "Mw 5.65-5.8 vs scatter" threshold are not reportable.
   - Options for a fix:
     - make the rate prior stationary (a first-order Gauss-Markov rate instead of a random walk from 2009), or start
       the null windows at matched formal sd;
     - or calibrate with de-shrunk increments (estimate / dose-sweep recovery at the same date, for both the span and
       the null);
     - or use only the near-unbiased runs (x30-x100), where infl for the total is 0.69-0.89 and the formal z is the
       right statistic.
   - For 60-d windows, the null is better sampled (about 60 independent windows) but has the same prior caveat at LR.
3. **State the formal-z maxima correctly.** Main runs: groups up to |z| 1.44 (c_LRx10 2022 shallow), patches up to 1.93
   (a_LRx100 2014 R shallow). to2026 runs: up to 2.11 (c_LRx10 postM7 E shallow). Variants agree within about 0.3 sigma,
   not 0.1. The formal dose-sweep threshold (expected z = 2.5 at Mw ≈ 6.05-6.1) holds at every alpha and is reportable.
   Say that it is the 50 % detection level (expected z), not a 95 %-power level. Say also that it refers to the total
   injected moment, of which about 78 % falls inside the window.
4. **The westward-drift leakage is large at the alphas that matter. Fold it into the bounds.**
   - The leaked total grows with alpha: -0.74e17 (LR), -4.6e17 (x10), -7.0e17 (x30), -8.4e17 (x100). At x30-x100 that
     exceeds the formal sd (5-6e17).
   - The claim "reproduces the 2022 W negative" holds for the W group only:
     - LR: observed W -4.6 vs leak -4.2 (1e16 N m); x10: -33.7 vs -34.4.
     - It does not hold for rupture or E. At x10, rupture is +4.8 observed vs -15.4 leaked, and E is +28 vs +3.7. At
       x100, the total is +11 observed vs -84 leaked.
   - So if the drift has a non-Ferndale origin, the leakage-corrected 2023-24 total is about +9.5e17 (Mw ≈ 5.95, about
     1.5 formal sigma). The coseismic-sense bound then rises to about Mw 6.2.
   - Required: add the drift pattern as an explicit nuisance (variant d: a decaying-with-distance E field with its own
     random-walk rate from 2021-12-20, or a free rate change). Report the 2022 bound with and without it.
   - Panel (f) shows leakage only at LR, where shrinkage hides it. Show it at x30/x100, or as a fraction of the formal sd.
5. **The coseismic check passes on total moment and sign only. Say so, and add the patch-level test.**
   - Per patch: W deep +3.19e18, W shallow -1.68e18 (opposite sense), R deep +0.007e18, R shallow +1.24e18. The
     "rupture" group gets only Mw 6.0 (25 % of the M6.4), against review item 12a's criterion on the rupture patches.
   - This is a resolution trade-off. In my unregularised check at the 2022-12-25 epoch, the correlation of W deep with
     R deep is -0.84 and of W shallow with W deep -0.82 (singular values span 43:1).
   - Required: forward the USGS FFM nc73821036 to the stations, inject it as a step, and compare the recovered patch
     moments with the FFM projected onto the 6 patches. Report patch and group values only for combinations that this
     test recovers. The total is the robust quantity; W/rupture/E splits are not.
6. **Variant c is preferred by about 1000 log-likelihood units. Re-tune it and make it the primary model, or justify
   not doing so.**
   - grid_loglik: c at sgrad 0.3 gives -132022, against a at -133018. The noise hyperparameters and the alpha profile
     were tuned in variant a only, and alpha in c is borrowed from a.
   - Run the alpha (and sgrad, tau, scale) profile in c, refine sgrad (the grid steps 0.1 / 0.3 / 1 are coarse), and
     derive alpha_LR from c.
   - The span numbers will barely move (c ≈ a), but the model choice must follow the likelihood.
   - Also: alpha_LR = 1.0 is a grid value; the true LR edge lies between 1.0 and 1.5. For a hyperparameter at its
     boundary, 95 % corresponds to Δll = 1.35 (a 50:50 mixture of chi2_0 and chi2_1), not 1.92. Either is defensible,
     but state which.
7. **The common-mode "100 % within 1 sigma" is vacuous.**
   - The common-mode sd (1.49 mm) is set by the constant-level degeneracy between the common mode and the mean of the
     65 diffuse benchmark states: 50 mm / sqrt(nb ≈ 1150) ≈ 1.47 mm. That is larger than the common mode's own rms
     (1.34 / 0.89 mm).
   - Compare the demeaned series using the sd of the demeaned common mode (or of its epoch-to-epoch changes). Otherwise
     report only r and the rms difference.
8. **Bug: `*_to2026_cm_vs_farmean.json` has corr = NaN.** The 1-day bin 2024-12-05..06 (quake day dropped) has no far
   data, so the far mean is 0/0. Use nan-aware statistics in cm_compare.
9. **Pre-fit steps (review item 6, partly applied).**
   - fit_station still fits Heaviside steps for ALL NGL steps inside 2009-2021, including quake steps that are not freed
     in the filter. Where the filter frees the same epoch, the pre-fit step does no harm (equivalent). Where it does not,
     a fixed step estimated from 12 years absorbs any long-term offset at that date.
   - Fix: drop the quake steps that are not freed from the pre-fit, or show that the predicted offsets are < 0.3 mm.
   - The point-source criterion M0 / (4 pi mu r^2) instead of Okada with USGS sources is acceptable, because it over-frees
     at a 0.34 mm threshold. But say so.
   - Also state the cost of freeing: 28 of the 29 near stations are freed at 2010-01-10, 2014-03-10, 2016-12-08,
     2021-12-20 and 2022-12-20, and 14-19 of them at 2010-02-04, 2015-01-28 and 2019-06-23. Step-like (triggered) Ferndale
     slip at those epochs is invisible by design, including the 2014-03-10 M6.8 inside the Fortuna span.
10. **P170** (chi2 4.5-6, ACF1 about 0.3) and **CABL E** (chi2 6.5): inflate their sigma or drop them, and rerun the
    leave-one-out for P170.
11. **Figure and text.**
    - Panel (g) caption "random-date scatter is smaller, 0.15-0.5 x formal": this is the expected behaviour of a shrunk
      estimator (Var(estimate) = prior - posterior), not evidence that the formal sigma is too large. Reword.
    - Panel (a) title "largest the likelihood allows": add "(grid value; LR edge 1.0-1.5)".
    - Panel (d): remove the z_null curves, or label them as invalid until fix 2 is done.
    - Panel (e1): add the x30/x100 recovery, so that "not visible at LR" is not read as "excluded".
    - Keep "first look" until fixes 1-5 are done.

## Reportable now (with these exact qualifiers)
- A joint NIF (29 near + 35 far GNSS, 2009-01..2024-11) finds no Ferndale-plane moment change above 1.5 formal sigma in
  any panel span or model variant, at any alpha from ML to 100x alpha_LR. This holds for groups; individual patches reach
  1.9 sigma at most.
- The likelihood prefers no time-variable Ferndale slip: ML alpha is at the lower grid bound, and alpha > ~1-1.5e16
  N m/yr/sqrt(yr) per patch is disfavoured.
- Detection level for 2-yr log afterslip on the 2022 rupture area (Jan 2023 to Nov 2024 window): an expected 2.5 formal
  sigma at injected Mw ≈ 6.05-6.1, the same at every alpha. A near-unbiased (x30-x100) 2023-24 bound on the total is about
  Mw ≤ 6.0. That bound assumes the near-only westward drift is not removed; with the drift treated as non-Ferndale it
  could be about Mw 6.2 (fix 4 pending).
- 60-day spans (2014, 2016): the NIF cannot constrain Fortuna-type 60-d slow slip. A Mw 5.6 event is recovered at only
  ≤ 46 % even at 100x alpha. The earlier ballpark Okada step estimates remain the relevant 60-d constraint.
- Sign, Green's functions and plumbing are verified: the 2022-12-20 coseismic jump gives Mw 6.30 in the coseismic
  (left-lateral) sense. The patch distribution is not resolved (W deep vs R deep trade-off).
- The joint common mode equals a far-station weighted mean to within 0.28 / 0.15 mm rms (r 0.98 / 0.99). A uniform
  transient goes entirely into the common mode (0.23 mm rms error, < 3e14 N m leaked). The NIF's gain is a consistent
  treatment of uncertainty, not a different common mode. The old CME correlates at only 0.68 / 0.88, because it absorbed
  the -3 mm E drop in 2023-24 that the far stations also show.
- The westward near-only drift maps onto apparent negative (right-lateral-sense) W-patch moment of the observed size.
  The 2022 W negative is therefore not evidence of Ferndale slip.

## Not reportable (until fixed)
- The 95 % upper bounds Mw 4.7-5.1 (2014), 4.75-5.2 (2016) and 5.4-5.84 (2023-24): these come from the prior (fix 1).
- Any z_null / "vs random-date scatter" threshold, or the stable_null flags (fix 2). In particular, the E/Fortuna
  2023-24 positive increment (formal z 1.0-1.25, z_null 2.9-4.5) is not a detection.
- Patch-level moment splits (fix 5).

## Re-check (2026-12-02, after the author applied the fixes)
Quick check of the code, the new outputs and figures/fd_nif.png. I recomputed the headline numbers independently from
spans_all_runs.csv, spans_to2026.csv, dose_sweep.csv, coseismic_check.csv, grid_loglik.csv and the *_cm_vs_farmean_ts.json files.

**Verdict: GO.** All 11 fixes are in and correct. The headline numbers match the outputs. Three small follow-ups remain;
none is blocking.

### Fixes verified
1. **Bounds** are computed only for x30/x100 runs and the 2-yr spans (2022 and postM7), as one-sided 95 %:
   M0 + 1.645 sd. For example, c_LRx30 gives -6.04e16 + 1.645 x 4.96e17 = 7.55e17 (Mw 5.85). The 2014/2016 spans and the
   alpha_LR runs carry a "no bound" note.
2. **Random-date null** is renamed to a diagnostic. z_null and stable_null are gone from the reported tables and the
   figure.
3. **Formal-z maxima** match my independent recomputation:
   - main model c: 1.57 (groups) / 2.07 (patches);
   - all variants: 1.78 / 2.12;
   - d: 1.53 / 2.07;
   - to-2026, c: 1.95 / 2.43 (d: 1.82 / 2.20);
   - variants agree within dz ≤ 1.30.
   The duplicate-index fix (reset_index) is in the code. However, formal_z_maxima.json was written by hand in a structure
   the code does not produce (follow-up a).
4. **Drift nuisance (variant d)** is correct: E-only pattern, 1 at ≤ 12 km tapering to 0 at 80 km, integrated random
   walk from 2021-12-20, qdrift = 10 (interior of the grid). The likelihood gain over c is +5.0. The drift no longer
   leaks into Ferndale slip in d (panel f). The dose-sweep recovery in d equals that in c (1.07 at x30), so the nuisance
   does not absorb rupture-box afterslip.
5. **USGS FFM injection** works as a resolution test:
   - Recovered: total 2.94e18 against 2.60e18 projected into the patches (113 %); rupture group 3.10 against 2.51e18.
   - Spurious: W -0.64e18 and E +0.48e18. "Total and roughly the rupture group" is the right wording.
   - Open point to note, not to report: the real coseismic data put +1.49e18 into W (W deep +3.1e18). The FFM injection
     does not produce this (it gives W negative), so the real coseismic pattern differs from the FFM's, or the 5-day bin
     includes early postseismic deformation. Patch splits stay non-reportable.
6. **Variant c is the main model.**
   - Re-tuned; it is preferred over a by 1185 log-likelihood units.
   - alpha_LR is now interpolated to the Δll = 1.92 edge (1.43e16). The Δll = 1.35 edge (1.14e16) is also stored.
   - ML alpha remains at the lower grid bound.
7. **Common-mode comparison.** "Within 1 sigma" is removed. The like-for-like comparison is the common mode plus the
   gradient, evaluated at the far-station centroid: r 0.988 / 0.989, rms difference 0.23 / 0.13 mm. The translation at
   the epicentre alone gives r 0.90 / 0.86 and an rms difference of 0.6 / 0.7 mm. With the gradient, the regional field
   at Ferndale differs from the far mean by about 0.6 mm rms; worth one sentence.
8. **The NaN in the to-2026 comparison** is fixed: the comparison skips bins with no far-station data (ws > 0).
9. **Pre-fit** now uses only the freed steps (the provisional far mean still uses all steps, which is harmless). The
   "invisible by design" dates are stated in design_notes.json and in panel (a).
10. **Down-weighting.** P170 E/N, CABL E and P388 are down-weighted by sqrt(chi2). A drop-P170 run has been added.
11. **Figure** wording is fixed in panels (a), (d), (e1), (f) and (g).

### Follow-ups (non-blocking)
- (a) Regenerate formal_z_maxima.json from the fixed code (the summary stage only), or change the code to write the
  hand-made structure, so that the file can be reproduced. The values are correct.
- (b) "60-d spans not constrained by this filter" is right for a moment **bound**, since recovery is 28-56 % at x30-x100.
  But the 60-d dose sweep gives a valid **detection level**: a 60-day Fortuna-patch slow slip reaches an expected formal
  z of 2.5 at about Mw 5.75 (x30-x100), and at about Mw 6.05 at alpha_LR. Panel (d) already shows this. Say it in the
  text, so that "not constrained" is not read as "anything allowed".
- (c) Mention the open point on the coseismic W moment (item 5) in the notes.

### Final reportable statements
- **Model.** A Network Inversion Filter: 29 near + 35 far NGL GNSS stations, E and N components, 2009-01..2024-11.
  Ferndale-plane slip, the common mode and a network-wide gradient are estimated jointly (main model c, preferred by
  the likelihood).
- **No transient Ferndale slip.** No time-variable Ferndale-plane moment is resolved. The maximum likelihood puts the
  moment-rate random-walk scale at its lower bound, and scales above about 1.1-1.4e16 N m/yr/sqrt(yr) per patch are
  disfavoured. No moment change in any panel span, model variant or prior strength exceeds 1.6 formal sigma for patch
  groups. Single patches reach 2.1 sigma, and the to-2026 run reaches 2.4; these are expected among this many
  combinations and are not stable across priors.
- **2023-01-19..2024-11-30.** Total moment change, coseismic sense, from runs that recover 2-yr afterslip without
  shrinkage (30x/100x the likelihood edge):
  - c: -0.6 ± 5.0 / -0.1 ± 5.7 e17 N m, one-sided 95 % ≤ Mw 5.85 / 5.91;
  - with the near-only westward-drift nuisance (d): +2.3 ± 5.3 / +3.1 ± 6.1 e17 N m, ≤ Mw 5.96 / 6.01.
  
  So the 2023-24 afterslip on the Ferndale plane was below about Mw 6.0 (about 1.0-1.3e18 N m, roughly 25-35 % of the
  M6.4 moment).
- **Detection levels** (expected formal z = 2.5, i.e. 50 % detection, total injected moment):
  - 2-yr log afterslip on the 2022 rupture area: Mw 6.04-6.06 at every prior strength;
  - 60-day slow slip on the Fortuna patch: about Mw 5.75 (x30-x100).
  
  No moment bound is given for the 60-day spans (2014, 2016), because the estimator recovers only 28-56 % of such
  events.
- **Coseismic check.** Freeing the slip states at 2022-12-20 recovers Mw 6.31 in the coseismic (left-lateral) sense. An
  injected USGS FFM is recovered at 113 % in total moment. Splits by patch (W / rupture / E, shallow / deep) are not
  resolved; only the total is.
- **Common mode.** The joint common mode, evaluated at the far-station centroid, equals the far-station weighted mean
  (r 0.99, rms difference 0.13-0.23 mm). A uniform 6 / -4 mm transient goes into the common mode with 0.23 mm error and
  essentially no leakage into slip. What the NIF adds is consistent uncertainties and explicit nuisance terms, not a
  different common mode.
- **Westward drift.** The near-only westward drift seen in 2023-24 would map onto apparent negative (opposite to
  coseismic) W-patch moment if not modelled. With the drift as an explicit nuisance (d), the 2023-24 total moves by
  +2.9-3.2e17 N m, well within 1 sigma. The 2022 W negative is not evidence of Ferndale slip.
- **Step dates.** Sudden slip at the dates where nearly all near stations get free offsets is invisible by design:
  2010-01-10, 2014-03-10, 2016-12-08, 2021-12-20, 2022-12-20, and partly 2010-02-04, 2015-01-28 and 2019-06-23.

Do not report: z values against the random-date scatter, any upper bound from runs at or below 10x the likelihood edge,
or patch-level moment splits.

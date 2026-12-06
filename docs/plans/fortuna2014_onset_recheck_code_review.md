# Code review: scripts/sci_fortuna2014_onset_recheck.py (Fable, 2026-12-03)

Reviewed against plans/fortuna2014_onset_recheck_plan.md and plans/fortuna2014_onset_recheck_review.md (changes 1-7, 9, 10;
repeater part dropped by the user; optional BSM skipped). Outputs in data/sci/fortuna2014_onset/, the figure and the logs.

## Verdict: GO. The code is correct; some claims need rewording.

I found no bug that changes a number in the headline. Fixes 1-3 below are bookkeeping (stale or missing logs, one
null-set choice, duplicate sites). Fixes 4-9 correct how the results are stated: the p values, what is new in P1, the
load model and the onset definition.

## What I checked (small read-only checks)

**Reuse of the reviewed code**
- The T_old configuration reproduces data/sci/fortuna2014/gps_offsets.csv exactly for resid, resid+cme and noseas:
  - The maximum per-station offset difference is 1e-16 mm (5e-7 for noseas N).
  - No NaN mismatches.
  - Null sd ratio 0.98-1.02. The small differences come from the new null set (start 2008-09, the 2013-09..2014-03
    exclusion).
- The T_old detection limits match the reviewed run: fault and T+fault Mw 5.6; deep, deepT and T+deep Mw 6.4.
- wls, design_cols, the null-fit sigma and the injection recipe (rake index 0, 150 null windows, threshold at the null
  95th percentile) are the same as in sci_fortuna2014_gps.py.
- broad_geom is a faithful copy of the broad script.

**Windows and references**
- CONFIGS match the review's timeline: P0 is now Sep-Oct; P1 is 01-27..03-01; P2 is 03-02..03-09.
- offs() uses mean(target) - mean(ref) with a 36 % coverage rule (the old rule was 25/60 and 10/28 days). This makes no
  difference for T_old.

**Null construction**
- bad_span() rejects any shifted configuration whose [ref start - 6 d, target end + 5 d] touches A.QK or overlaps
  2013-09-01..2014-03-10. The whole span is checked, reference included (review item 4).
- The whole-year configurations follow the years exactly. For P1:
  - Target years 2009, 2011-2013, 2015, 2016 and 2018-2021: n = 10.
  - 2010 and 2017 are dropped by the quake rule.
  - So "0/10" means p ≲ 1/11 ≈ 0.09.

**Rain**
- The GHCN Eureka record has no missing days in 2008-2021.
- The API array is indexed by MJD and the 60-d recursion is correct.
- The covariate is mean API(target) - mean API(ref).
- The regression is fitted on the all-season null, and the residuals are compared on the same scale for the null and
  for the years.

**Timing (A2)**
- The ramp bank, the einsum fits, the 30-d moving-block residual bootstrap and the station bootstrap are correct.
- Workers inherit _S['timing'] and the cached bank by fork, which is correct here.
- The other-year fits search the same (ts, te) space, so the amplitude null is fair.

**LFE coda (B1)**
- Steps are built from the raw per-(family, station) files.
- The target pair 2013-12-09 → 2014-02-07 survives the straddle rule (c1 + 30 d = 03-09 < 03-10). Pairs that touch the
  M6.8 are excluded.
- BJES and all BK/NC stations have no 2013-14 bins (their 4-25 families come from later years). So "near" is in
  practice B045 (13 families) and KMPB (4 families).
- The monthly bins come from LFE-coda wire pairs (sci_decline_monthly.py), not ambient noise, and the month index is
  contiguous. The no-noise rule is respected.

**MF timeline**
- swarm_onset_weekly.csv is contiguous weekly, so `first5 - 4 weeks` is the start of the run.
- The ComCat check is correct:
  - The M1.88 on 11-27 is 5.1 km from the swarm centroid.
  - The M1.77 on 12-01 is 7.3 km away.
  - The M1.87 on 11-04 is 0.7 km away.

## Fixes

### A. Bookkeeping (code, minutes)

1. **The logs do not match the outputs.**
   - logs/fortuna2014_onset_gnss.log ends in a traceback. The CSVs were written before report_gnss crashed. The fixed
     report is in _gnssreport.log.
   - logs/fortuna2014_onset_timing.log contains areal output from an older, un-detrended version: "P1 2 of 14", P160
     E z -10. areal13.csv now gives 4/14 and P160 E z -1.75.
   - There are no logs at all for the mf, lfe and fig stages.
   - Re-run `--stage mf,areal,lfe,fig` with one log per stage. This is a few minutes; the gnss and timing CSVs do not
     need re-running.
2. **noseas network-median null (line 218).**
   - `Nla` is always the all-season set. For noseas (seasonal terms kept), frac_le_all/frac_ge_all and the rain
     regression therefore include the seasonal cycle.
   - Either use NSs there, or report only the k-of-n-years numbers for noseas.
   - This does not affect the headline (resid), but noseas "E frac 0.43" must not be quoted as a test.
3. **Duplicate sites.**
   - CME5/CME6 and P327/P793 are co-located and both enter the network medians: 55 series = 53 sites. sci_areal_panel
     drops CME6 and P793.
   - Keep this for consistency with the reviewed test, but write "55 series (53 sites)". The figure legend's "all 56
     stations" should read 55 with data.
   - Cosmetic in the same pass:
     - lfe_coda_monthly_feb2014.csv gives frac_le = 0.0 for NaN values (BJES, RBOW); set it to NaN.
     - Timing years_amp labels use the start year (2008 = Sep 2008-Mar 2009), but network-median years_values use the
       target year. State this in the column docs.
     - The figure annotation "own events of an M1.9" is hard-coded and not computed here. Cite its source (tremor
       review) or say "coincides with the M1.88 of 27 Nov, 5.1 km from the centroid".
     - Shade or label the second tremor burst (~02-25..03-02, review item 10).
     - Drop "FIRST LOOK, unreviewed" once fixes 1-9 are done.

### B. How the results are stated (NOTES, figure text, any page)

4. **The P1 offset is the Dec-Jan excursion persisting, not a P1 signal. Give the p values honestly.**
   - E -0.67 mm (P1 vs Sep-Oct, resid, 55 series):
     - all-season one-sided 4.5 % (556 overlapping configurations ≈ 13 independent years);
     - 0/10 other years (p ≲ 0.09);
     - rain-adjusted -0.71 mm, 2.2 %, 0/10.
   - That is ≈ 1.7-2.0 σ, below the project's 2.5 σ bar.
   - It is not stable across variants: resid+cme -0.75 mm is 20 % with 2/10 years.
   - The value was already seen in the review's quick look before it was declared primary, so the test is not blind.
   - DecJan (-0.54) and T_old (-0.60) carry the same excursion; P1 is not independent of the reviewed Dec-Jan result.
   - U +0.71 mm (13.7 %, 0/10 years) comes from stations > 45 km (+1.37 mm). At ≤ 45 km it is +0.06 mm. "Regional"
     is right.
5. **"Partly reverses in P1 as rain arrives".**
   - The window means do not change: P1 vs the 60 d before is E -0.04, N -0.12, U -0.15 mm.
   - The reversal is relative to the late-Jan peak: the ramp-slope fit gives +0.34 mm/30 d after te, and the 14-d means
     go from -0.94 (Jan 19) to -0.56 (Feb 2).
   - "As rain arrives" is a timing coincidence (first rain 29 Jan). The load model does not show reloading:
     - P1_vs_60d T+load gives water -83 mm (unloading sign, the opposite of what review item 3 expected).
     - load alone gives +1.4 mm, p 0.91.
   - Write "coinciding with the return of rain" and report the load-sign result.
6. **"Only load helps in P1 (p < 0.002)".**
   - T+load vs T is 0/556 in P1, but equally in DecJan (0/576), WA_vs_60d (0.002), T_old (0.013 resid; 0.003 resid+cme).
     It is the drought-period pattern relative to the mean seasonal model, not something specific to P1.
   - It vanishes with noseas and the same-season null (p 1.0).
   - The water amplitude is degenerate with the translation's vertical:
     - P1: T_U -7.7 mm against water -191 mm;
     - load alone: -27 mm.
     Do not quote water amplitudes.
   - The p bound is 0/10 years (p ≲ 0.09), not < 0.002. The 556 nulls overlap.
   - 364 model tests in resid/resid+cme give 27 at p ≤ 0.05.
   - Fault p 0.37 and deep p 0.46 are the useful P1 statements: there is no slip signal.
7. **Timing (primary ii).**
   - The result is robust to the post-hoc model choice. Flat-ramp-flat gives te 8 Jan with the same P(te < 27 Jan) of
     0.89, and both models put ts at 22-23 Nov.
   - The onset week itself is set by a threshold the week barely passes: mf_all is 31 against the threshold of 30; any
     threshold ≥ 32 moves the onset to 3 Feb. ratio ≥ 3 gives 6 at 01-27 vs 5 at 11-25.
   - So also quote P(te ≤ onset + 7 d) = 1.00 (block bootstrap).
   - Say "the ramp ends before or within the onset week".
   - Add that the motion is measured relative to the far-station common mode. In Nov and Dec-Jan the CME itself was
     unusually far east (+1.9 and +1.2 mm, 0/12 and 0/10 years).
   - A CME-free check that I ran (near ≤ 45 km minus far > 45 km E) agrees with the ramp:
     - 14-d means within ±0.15 mm until late Nov;
     - -0.35 to -0.46 mm in Dec-Jan;
     - back to -0.1 by mid-Feb.
   - The ramp start (23 Nov, 95 % 12 Nov-18 Dec) coincides with the late-Nov MF burst and the M1.88 of 27 Nov. Describe
     this only, with no p value (review item 6).
8. **Detection limit (primary iii).**
   - Mw 5.6 (T+fault, resid; resid+cme 5.8; deep 6.4) is right for a step present through the whole P1 window and absent
     in Sep-Oct. That is slip completed before or at 27 Jan.
   - For slip spread evenly through P1, the window mean sees about half of it, so the limit is ≈ Mw 5.8.
   - Both are ≫ the swarm's summed Mw ~3.5.
9. **Descriptive items: keep them out of the result list.**
   - North at ≤ 45 km:
     - P1 vs Sep-Oct +0.40 mm, 4.0 %, 0/10;
     - vs 60 d before +0.37 mm, 2.8 %;
     - 16/19 stations positive, but median per-station z is only 0.6;
     - > 45 km: -0.38 mm.
     This comes from about 36 unplanned looks (3 components × 3 station sets × 4 windows), so 1-2 hits at this level are
     expected. Also qualify "no new motion inside P1" as "no new network-median E/U motion".
   - Areal: 4/14 triangles with z ≥ 2 (all expansion, 0-1/10 years each) in P1, against 0-2 in the other windows. The
     triangles share stations, z is against the all-season sd, and 7 windows were scanned. Keep it as an observation for
     the user, not a test.
   - LFE coda, 60-d raw bins:
     - noise sd 0.24 % (B045) and 0.43 % (KMPB);
     - near-weighted +0.15 % (z +0.7);
     - KMPB +0.71 % (z +1.6; above all 12 other-year Dec→Feb steps, but 4 families and 1 of 10 stations);
     - the "P1 bin" covers 01-08..03-08, i.e. 19 d before the onset plus P2; 54-84 % of the isolated LFEs in it fall
       after 01-27.
   - LFE coda, unregularised monthly bins (LFE-coda wire pairs), Feb minus mean(Dec, Jan):
     - B045 -0.02 % (z -0.3);
     - KMPB +0.04 % (z +0.5);
     - noise sd 0.06-0.07 %.
     This is the tighter bound: |Δ| ≲ 0.13 % (2 σ), at the upper end of the expected ≤ 0.06 %. Quote it alongside "noise
     0.12-0.8 %", which is for the 60-d raw bins.

## Reportable statements (after fix 1 re-runs the logs; numbers from the current CSVs)

- **Timing.**
  - Relative to the far-station common mode, the median of 55 GNSS series moved west by 0.83 mm along a ramp from
    23 Nov 2013 (95 % 12 Nov-18 Dec) to 21 Jan 2014 (95 % 23 Dec-29 Jan).
  - No other year (0/10) shows a ramp as large on the same calendar span.
  - The ramp ends before the swarm onset week (27 Jan) with probability 0.89, and before 3 Feb with probability 1.00.
    The motion therefore preceded the precursory swarm phase rather than accompanying it.
  - A ramp with no free slope after it gives the same answer (end 8 Jan).
- **P1 offset.**
  - During P1 (27 Jan-1 Mar) the network stays west of its Sep-Oct position by 0.67 mm: 4.5 % of random windows, 0 of
    10 other years; after the rain adjustment -0.71 mm, 2.2 %.
  - This is the Dec-Jan excursion persisting at a marginal ~2 σ level. It is not a new P1 signal.
  - The P1 mean equals the mean of the preceding 60 days to within 0.04 mm E / 0.15 mm U.
  - The partial recovery from the late-January peak coincides with the return of rain (first rain 29 Jan). A load model
    does not reproduce it as reloading.
- **Fault slip.**
  - No fault- or interface-slip model improves the P1 fit beyond the null: p 0.37 (Fortuna/Ferndale fault) and 0.46
    (deep interface).
  - Fault slip of Mw 5.6 completed by 27 Jan (≈ Mw 5.8 if spread over P1) would have been detected 90 % of the time.
  - The swarm's summed moment, ~Mw 3.5, is far below this. The GNSS null is the expected outcome and is a bound.
- **Load pattern.**
  - Through Dec-Mar, the offset field (after removing a uniform translation) is better fitted by a regional surface-load
    pattern than by chance (0/10 other years in every window from Dec to P1), consistent with the 2013-14 drought.
  - Its amplitude cannot be separated from the translation.
- **LFE coda.**
  - LFE-coda dv/v at the receivers nearest the swarm (B045, KMPB; sources 64-77 km S) shows no change from Dec-Jan to
    Feb 2014: monthly bins -0.02 % and +0.04 %, noise 0.06-0.07 %.
  - The expected swarm-volume signal (≤ 0.06 %) is at or below this noise. The test bounds regional and near-receiver
    changes to ≲ 0.1 %.
- **Onset.**
  - The swarm onset is the week of 27 Jan: the first of ≥ 5 consecutive weeks with ≥ 30 swarm-location detections (31,
    51, 164, ...).
  - The onset falls 2 days before the first rain after a 17-day dry spell, and the MF peak week (164) coincides with
    the 95-mm rain week.
  - The onset definition was set after the data were seen. The single-week late-Nov burst (22; an M1.88 5 km from the
    centroid) does not meet it.

Not reportable as results:
- the north offset at ≤ 45 km;
- the 4/14 areal triangles;
- KMPB's 60-d step;
- the water amplitudes;
- any noseas all-season fraction.

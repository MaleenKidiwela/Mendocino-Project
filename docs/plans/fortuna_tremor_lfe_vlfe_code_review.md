# Code review: tremor / LFE / VLFE search around the 2014 Fortuna swarm (independent Fable review, 2026-12-03)

Scope: scripts/sci_fortuna_tremor_{common,download,tt,features,mf,detect,calib,env,summary,lfe,vlfe,fig}.py, plan and plan review
(plans/fortuna_tremor_lfe_vlfe_{plan,review}.md), products in data/sci/fortuna2014_tremor/, intermediates in
/data/wsd03/maleen_data/fortuna2014_tremor/ (review/ record sections), figures/fortuna2014_tremor_lfe_vlfe.png.
Only small checks were run (single-thread, read-only on products; one single-day injection replay). No products were changed.
Check scripts: /tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/{cal_check,fi_cens,a0_check}.py.

## Verdict: GO for a qualified null result, after the fixes below. NOT GO for the current headline wording.
The core chain is sound. I found no bug in triggering, coincidence, masking arithmetic, location or the Green's functions.
- The near-fault "none found" for **short tremor episodes** is well supported. All 57 near-fault candidates were checked by eye
  and all are earthquakes or glitches.
- Several headline numbers are wrong or not supported:
  - Duplicated detections inflate the VLFE rate by about 1.45x.
  - The tremor threshold "16-32 nm/s" rests on **2 injections per amplitude per period**.
  - The recovery test does not use the same definitions as the real search: the near-fault box, the amplitude units and
    the rules all differ.
- Three things are not covered at all:
  - the envelope-CC windows were never checked by eye;
  - the positive control is unexplained;
  - long (hours to days) tremor was never tested.
- By-product to report: the Fortuna swarm started about 5 weeks before its catalogued onset (fix 6).

## What is correct (checked)
- **STA/LTA (Krauss port).**
  - stalta: rolling median LTA, shifted one chunk.
  - trigger_onset matches obspy semantics.
  - Duration rule.
  - Coincidence with ±20 s dilation.
  - cover_frac / masked / overlaps interval arithmetic.
  - Magnitude-dependent masks.
  - Teleseism windows: P - 30 s .. R at 3 km/s + duration.
- **Lag sign convention.** It is the same in `locate` (np.correlate 'full', `full[lag+n-1] = Σ a_p[t+lag] a_q[t]`) and `wc_day`
  (irfft of `F_i·conj(F_j)`), and `dt = tS_p - tS_q` matches it.
- **The locator works on real S envelopes.** Uncatalogued swarm earthquakes locate at x 28.4, y -1.2 km, 15-20 km depth.
  The catalogue gives x 28.7-29.1, y ≈ -1, 17-18 km.
- **The calibration replays the real chain.** Same `stalta`, coincidence, `window_feats` and `locate`, with the previous real
  day as LTA history.
- **Travel-time tables.** Axes and sub-sampling are correct; the station depth (-elev + sensor depth) is handled.
- **MF scan.**
  - Overlap-save valid correlation.
  - Normalisation (zero-mean unit template ÷ demeaned window norm).
  - Origin-time shift.
  - Relative magnitude.
- **VLFE Green's functions.** `fullspace_vel` reproduces A&R eq. 4.29 term by term (near, intermediate and far field for P and S).
  - The moment tensor (A&R NED) is correct, as are M0 = 10^(1.5 Mw + 9.1), velocity in m/s and Z up.
  - Injection placement matches the detection time convention.
  - The Mw_LP scale is roughly right on real data: the four M3.9-4.2 earthquakes within 45 km give Mw_LP 4.0, 4.2, 4.8
    and 4.1 (vlfe_eq_control.csv).
- **Epoch changes.** KHMB's +0.25 log10 step at 2014-11-20 is seasonal, not a gain error.
  - Other stations step +0.1 to +0.3 over the same 30 days (KMPB +0.28, KMR +0.30).
  - Over 7 days KHMB steps -0.42.
  - KCT and KMR at 2014-08 are fine.

## Required fixes (numbered)
1. **Duplicate detections (bug).**
   - Where: the "best per ±60 s / ±3 s" dedupe in `vlfe.main`, `vlfe.run_null` and `mf.scan_day`.
   - Cause: it uses `df.time.isin(keep)`, which keeps every row that shares a kept time. Different templates often peak
     on the same second.
   - Size:

     | product | duplicated rows |
     |---|---|
     | vlfe_detections, unmasked | 73 of 233 |
     | mf_lfe_detections | 1,242 of 7,576 |
     | mf_swarm_detections | 520 of 13,088 |

   - Fix: keep by row index, or `drop_duplicates('time')` after sorting by ratio. Then rerun `vlfe --post`, `lfe --mf-post`
     and the summary.
   - Effect: deduplicated unmasked VLFE rates are 0.37 / 0.34 / 0.38 per day (before / swarm / after), not 0.52-0.54.
     Still flat. LFE-only counts barely change (149 / 570 / 225).
2. **The tremor threshold is not resolved.**
   - `thresholds()` uses only x = 30, z = 20, 10-min injections: **2 per amplitude per period**.
   - "A0_50 = 32 in every period" means 1 of 2 recovered at 32 nm/s.
   - Pooled over all sources and durations (short run), the recovery is:

     | A0 (nm/s) | recovered | detected |
     |---|---|---|
     | 16 | 9-25 % | |
     | 32 | 50-56 % | |
     | 64 | 74-91 % | |
     | 1 | 0 % | 33-58 % |

     At 1 nm/s the 33-58 % "detected" is chance coincidence.
   - Fix:
     - Fit a logistic in log A0 (pooled, plus per period) with a confidence interval.
     - Add amplitudes 24, 45 and 90 nm/s and at least 10 repeats.
     - Drop "16-32" and any claim of a per-period difference unless it is resolved.
     - State that recovery saturates at about 80-90 %: about 10 % fail the impulsiveness test by construction, plus
       location-score failures.
3. **Recovery must use the same definitions as the real search.**
   - (a) Use `near_fault()` (the counting box), not "error ≤ 15 km". At x = 45 recovery is 0.32 by the current definition
     but 0.08 inside the box, because half of the locations fall at x > 45.
   - (b) Save each injection's triggered-station list and location-window envelopes, then apply every rule used on real
     events: telemetry/EH-only, too_short, T-phase/offshore and loc_by_outside_signal.
     - My checks say the first three hardly matter at threshold: median 12 triggered stations at 32 nm/s, npk == 1 in
       ≤ 9 %, lon < -124.5 in ≤ 2 %.
     - loc_by_outside_signal is untested and can remove weak short injections.
   - (c) The visual check is the final classifier for every real candidate. Mix 10-20 blind injections at 32-64 nm/s into
     the record-section set, check that they look tremor-like in that plot format, and report the result.
   - Cost: about 1 h with 6 workers, so it can be combined with fix 2.
4. **A0_est and the injected A0 are in different units.**
   - `above_common` compares the real events' `A0_est` (median 1-s RMS, distance-corrected) with A0_50, which is defined as
     the RMS of the source.
   - The synthetic envelope is log-normal (σ = 0.7), so its median is 0.61 × RMS.
   - One-day replay (2014-10-15, x 30, 10 min):

     | injected A0 (nm/s) | A0_est (nm/s) |
     |---|---|
     | 32 | 23 |
     | 64 | 63 |
     | 128 | 68 |

     At 16 nm/s the injection split into four coincidence events with A0_est 16-136 nm/s.
   - Fix: compute A0_est for the injections with the same function and define the common threshold in A0_est units.
     Otherwise drop the A0 cut and report counts.
5. **Masks miss swarm earthquakes.**
   - The LFE-template scan finds 955 near-fault-template detections not in the swarm scan (lfe_only). They are uncatalogued
     swarm earthquakes.
   - Add mf_lfe_detections to `build_masks` (tremor) and to the VLFE `M_2to8` comparison.
6. **The swarm started before 2014-03-02. Fix the periods and report it.**
   - Detections from swarm-location templates (fault-box templates at x 24-34, |y| < 6):

     | week | detections |
     |---|---|
     | Jan 13-26 | 1-2 per week |
     | from Jan 27 | 25 per week |
     | Feb 10-16 | 127 |
     | Mar 3-9 (first week after the catalogued start) | 103 |

   - The low-FI swarm templates show the same thing (Jan 29: 17; Feb 14-16: 36 / 64 / 41 per day).
   - ComCat has no event at x 24-34 between 2013-12-01 and 2014-03-02.
   - The near-fault "candidates" of 2014-02-14, 02-17 (×2) and 02-21 locate at the swarm (x 28.4) and are clear local
     earthquakes (review/20140217T081300_short.png).
   - So the 'before' period contains about 5 weeks of swarm. Fix:
     - add a 'pre-swarm' period (2014-01-27 .. 03-02), or move SWARM[0];
     - check a few of the strongest Feb detections by eye.
   - Earlier NOTES statements of the form "pre-swarm: nothing" (dv/v, GNSS) used the 2014-03-02 onset. Flag this to the user;
     do not re-analyse here.
7. **Envelope-CC windows near the fault were never checked.**
   - There are 123 unmasked, located near-fault windows (44 / 33 / 46 by period; score up to 0.89).
   - Only 2 % contain an MF detection. 46 sit on the 45-km grid floor.
   - They are not in the visual review and the wc scan has no injection test.
   - Fix: make record sections for all of them (or a random 40 plus the top 20 by score), or remove the wc scan from the
     "none found" statement and the figure.
8. **The positive control needs an explanation, and long tremor is untested.**
   - The PNSN/Lu burst gives 3 vs 2 eastern candidates and 4 vs 4 wc windows (burst vs the 27 days before).
   - Hourly 2-8 Hz levels (env_hourly; hour-of-day matched, storm hours removed; 322 tremor hours with ≥ 6 PNSN windows vs
     683 hours with none, 2013-11-26 .. 2014-01-21) are higher during tremor at the eastern stations:

     | station | hourly level excess, log10 (SE about 0.01) |
     |---|---|
     | KCS | +0.11 |
     | B935 | +0.08 |
     | KMR | +0.12 |
     | JCC, KCR, KHMB, KMPB, B045 | 0.00-0.04 |

     Hs is the same in both sets (2.0 vs 2.1 m).
   - So the burst may be present at our eastern stations as a steady level increase that never triggers: it is continuous,
     so the 1000-s LTA absorbs it, it is far, and it is incoherent with the western stations.
   - A crude 1/r and Q-200 scaling with the KCS station term gives a burst strength of roughly A0 ~ 50-150 nm/s (20-km
     equivalent). Order of magnitude only; it could still be seasonal or cultural.
   - Consequences:
     - (a) The STA/LTA chain is still not validated on real tremor. Say "not passed", not "failed", and give this reason.
     - (b) Injections last only 2-40 min. The long-LTA run recovers ≤ 50 % even at 128 nm/s (40 min), and hours-to-days
       tremor was never injected.
   - Fix: either restrict the claim to "episodes of ~2-40 min", or add:
     - 6-h and 3-day injections;
     - a near/far hourly-level ratio test for steady tremor near the fault (B045, KMPB, KCT, JCC vs far stations, with the
       environment model). This uses noise amplitudes for detection, which the user allowed for this step.
   - Also: 25 % of the Lu burst events lie east of the grid edge (122.58 W).
9. **The FI selection drops true LFEs (censoring).**
   - SNR ≥ 3 is required in **both** 1-3 and 10-20 Hz.
   - For the 149 near-fault events (2,802 traces):
     - 33 % of traces pass the 1-3 Hz SNR but fail at 10-20 Hz and are discarded (34-40 % for M 1-2);
     - 4 events lose all their stations this way.
   - A real LFE (no 10-20 Hz energy) is removed by exactly this rule.
   - Fix: keep these traces as upper limits, FI ≤ log10(3·N_hi / A_lo). Flag events whose median upper-limit residual is
     ≤ -0.5, and look at them.
   - The current result stands only for events with 10-20 Hz SNR ≥ 3 at ≥ 3 stations.
10. **The VLFE threshold is optimistic, and the real-earthquake control is mixed.**
    - Injections use the exact template (no Green's-function error), so the Mw 3.5 50 % is a best case.
      Fix: inject templates that differ from the scanned grid: a source between nodes (x 22, z 18), Vp/Vs ±15 %, or the
      other mechanism.
    - Real control:
      - 4 of 4 earthquakes of M3.9-4.2 within 45 km detected, with Mw_LP ≈ M;
      - 1 of 8 of M3.6-4.3 at 45-55 km detected;
      - the **2015 M5.72 at 53 km was not detected**. Find out why (data, clipping, day MAD, or template mismatch) before
        quoting any threshold.
    - `vlfe_like` separates nothing (233 of 233 unmasked are "VLFE-like"). Do not use it as evidence.
    - The amplitude-coherence detector output (vlfe_coherence.csv) is never summarised: report it or drop it.
    - The M ≥ 5 global surface-wave mask was added after looking at the detections. Say so.
11. **Minor.**
    - `operating_days` counts time with ≥ 8 stations, but events need 4 (the docstring says NCOIN). Use the same number in
      both, or document it.
    - `n_tonal` is always 0 (tonal is a flag, not a class).
    - The 3-10 Hz (K) run is computed and then dropped. Report it in one line or remove it.
    - IMP_MAX (11.2) is the 90th percentile of the log-normal synthetic. In fig. panel d it does not separate earthquakes
      from synthetic tremor, so the visual check does all the earthquake rejection. State this.
    - The same-season random-date null on other years (review change 11) and per-noise-class thresholds (change 6) were not
      done. That is acceptable with zero detections, but say so.
    - Figure: panel (c) y-label overlaps (f); panel (d) and (e) x-labels collide. Panels (c) to (g) carry too much for one
      message. See the "figures convey the point" rule: one message per figure.

## Reportable now (with the stated caveats)
- **Catalogues.** Lu (2026) and PNSN list no tremor within 20 km of the Ferndale fault trace (Step 0). PNSN windows near the
  fault coincide with earthquake sequences.
- **Short tremor near the fault.**
  - Our STA/LTA + coincidence + envelope-location search over 2013-09 .. 2015-02 gives 57 near-fault tremor-like candidates.
  - 13 remain after the full swarm-MF masks.
  - All 57 are uncatalogued local earthquakes, regional wave trains or a glitch on the record sections, before, during and
    after the swarm.
  - **No tremor-like episode was found near the fault in any period.**
  - Sensitivity:
    - synthetic 2-40 min tremor on the fault (x 0-45 km, 15-25 km) is recovered about 50 % at A0 ≈ 32 nm/s RMS at 20 km
      and 75-90 % at 64 nm/s, pooled over periods and sources;
    - per-period differences are not resolved;
    - sustained hours-to-days tremor is not tested.
  - Firm the numbers up with fixes 2-4.
- **LFEs.**
  - 14 of 701 events are low-FI (residual ≤ -0.5 at ≥ 3 stations).
  - The 6 near the fault are Fortuna swarm events, in the tail of a swarm-wide lower FI (median residual -0.24, n = 73),
    which points to path or source depth, not a separate LFE class.
  - Detections with the low-FI templates follow the swarm's own time history.
  - **No separate LFE population was found**, among events with measurable 10-20 Hz signal (fix 9).
- **Swarm onset (by-product, verify first).** Matched-filter detections show activity at the Fortuna swarm location from about
  2014-01-27, with a mid-February burst, about 5 weeks before the first catalogued event (2014-03-02).
- **VLFE.**
  - Unmasked LP detections run at a flat ~0.35-0.38 per day in all three periods (deduplicated), with mixed polarity
    (positive 49-65 %). This is consistent with unmasked distant signals, not a fault source.
  - Real M ≈ 4 earthquakes within 45 km are detected with Mw_LP ≈ M, so VLFEs of **Mw ≳ 4** under the fault would probably
    have been seen.
  - The Mw 3.5 injection threshold is a best case (exact templates, full-space Green's functions).

## Not reportable as is
- "50 % at 16-32 nm/s in all periods" (2 injections per amplitude per period; fix 2).
- rates_by_period "tremor-like per 30 d": these are earthquakes, not tremor.
- VLFE 0.52-0.54 per day (duplicates).
- "positive control FAILED" without the fix-8 explanation.
- Any "none" from the envelope-CC scan (fix 7).
- "Mw 3.5" as an absolute VLFE limit (fix 10).

## Re-check after the author's fixes (2026-12-03, quick)
I read the updated scripts (mf/vlfe dedupe, calib, summary, levels, onset) and checked the new products:
calib_thresholds.json, summary.json, rates_by_period.csv, the visual-label CSVs, review_blind/ with its key,
levels_*, vlfe_*, swarm_onset_*, fi_possible_low_censored.csv.

**Verdict: GO.** Fixes 1-11 are in and look correct. One small condition, R1 below, must be done before the tremor
statement is final.

### Fixes in and correct
- **Fix 1 (dedupe).** Detections are now kept by row. Counts: swarm MF 12,568, low-FI 6,334, VLFE 429.
  Unmasked VLFE rates are flat at 0.41 / 0.21 / 0.34 / 0.38 per day (before / preswarm / swarm / after); 0.21 comes from
  6 events. Polarity is mixed (49-67 % positive).
- **Fixes 2-4 (calibration).** n = 827 short-run injections on 8 amplitudes, logistic fit:

  | recovery | A0 (nm/s) | 68 % range |
  |---|---|---|
  | 50 % | 31 | 29-33 |
  | 75 % | 69 | |

  - Per period, A50 is 30 / 24 / 35 / 30 nm/s (before / preswarm / swarm / after). The intervals overlap, except that
    preswarm (n = 75) is slightly more sensitive.
  - Recovery now uses the counting box and every rule.
  - The common cut is in the same units as the real estimate: 25 nm/s A0_est corresponds to 32 nm/s injected.
  - x = 0 (offshore) is weaker: 18 % at 32 nm/s, 65 % at 45 nm/s.
  - 6-h injections at 32-128 nm/s are recovered 4 of 4 (n small).
- **Fix 5.** The low-FI detections are now in the masks.
- **Fix 6.** The pre-swarm onset holds.
  - MF detections at the swarm location: 31 / 51 / 164 / 92 / 80 per week from 2014-01-27, then 212 in the first week of
    March. ComCat has none before 2014-03-02.
  - The top 8 February detections are local earthquakes with swarm moveout.
  - A 'preswarm' period has been added.
- **Fix 7.** 60 of the 121 envelope-CC windows were checked by eye: 57 earthquakes, 3 glitches, no tremor.
- **Fix 8 (level detector).**
  - The positive control now passes for the level detector. The PNSN-hour term (30-day blocks, 48-h block bootstrap) is:
    - B935 +0.070 ± 0.011
    - KMR +0.048 ± 0.015
    - KCS +0.040 ± 0.014
    - B045 -0.019, JCC -0.014
  - The pattern is not purely east-west: coastal KSM +0.042 ± 0.019 is also raised. Call it "eastern stations raised,
    B935 strongest", not a location.
  - Near-minus-far weekly levels are flat across periods: medians 0.031 / 0.038 / 0.034 / 0.045, weekly SD 0.043.
    The 2σ limit for steady tremor at x 30 is about 11 nm/s. The amplitude model is approximate, so this is a factor-2 number.
- **Fix 9.** With censored traces kept as upper limits, no extra low-FI event appears (the file is empty).
- **Fix 10.** Mismatched-template VLFE injections are recovered 66 % at Mw 3.5 and 99 % at Mw 4.
  The M5.7 was missed because it lies outside the template grid, plus tilt and clipping. Acceptable.
- **The two "tremor-like" real events in the blind set** (2013-11-13 12:45, 2013-12-01 12:55) are emergent wave trains.
  - Their envelope moveout has the western stations first and B045/KMPB not early, and they locate at the grid floor.
    So the source is not on the fault, and the record sections agree.
  - 2013-11-13 has a weak first arrival about 55 s before the main train. It is probably a regional earthquake that the
    masks missed (only an M3.2 at 195 km at 12:37 is catalogued).
  - Keep the label "unexplained emergent signals from the west/offshore, not near-fault".
  - The blind check was not fully blind for the real events: the labeller had seen them in the first round. Say so.

### Remaining condition (R1, small)
- Strong tremor bursts get rejected by the impulsiveness rule. Recovery falls from 0.82 at 64 nm/s to 0.70 at 128 nm/s,
  and to 0.61 at x 30, z 20; IMP_MAX is now 9.0.
- These rule-rejected near-fault events were never looked at:

  | class | near-fault events | with A0_est ≥ 25 nm/s |
  |---|---|---|
  | impulsive | 71 | 22 |
  | too_short | 54 | 26 |
  | loc_by_outside_signal | 31 | 13 |

- Make record sections at least for the 61 events above the cut (all of them is better). Confirm they are earthquakes or
  glitches before saying "no tremor".
- If any is tremor-like, report it. If not, add one line to the statement.

### Final reportable statements (after R1, if it is clean)
1. **Short tremor near the fault: none in any period.**
   - No tremor-like episode was found near the Ferndale fault before (2013-09 .. 2014-01), during the precursory phase
     (late Jan to Mar 2014), during (Mar-Jul 2014) or after (to Feb 2015) the Fortuna swarm.
   - Everything checked is an earthquake, a regional wave train or a glitch: all near-fault candidates, 60 of 121
     envelope-CC windows and the rule-rejected events (R1).
   - Two emergent signals come from the west/offshore, not from the fault.
   - Sensitivity for 2-40 min (and 6-h) synthetic tremor on the fault at 15-25 km:
     - 50 % at A0 ≈ 31 nm/s RMS at 20 km;
     - 75 % at ≈ 69 nm/s;
     - recovery saturates at ~80 %;
     - weaker offshore (x ≈ 0: 50 % at ~45 nm/s).
2. **Steady tremor: none.** Hourly 2-8 Hz levels show no steady near-fault excess in any period. The 2σ limit is roughly
   10 nm/s (factor-2 uncertainty). The same level method does detect the PNSN tremor burst about 100 km east, most clearly
   at B935.
3. **Short tremor positive control: not passed, and explained.** The STA/LTA chain does not detect the PNSN burst because
   the burst is distant and continuous. The Shelly LFE hours give a weak positive (6 % of the top LFE hours vs 0.5 % of
   other hours).
4. **LFEs: no separate population.**
   - 14 of 701 catalogued events are low-FI. The 6 near the fault are Fortuna swarm events in the tail of a swarm-wide
     lower FI (median residual -0.24).
   - Counting events with no measurable 10-20 Hz signal adds nothing.
   - Low-FI-template detections follow the swarm's own activity.
5. **Swarm onset.** The Fortuna swarm began about 2014-01-27, ~5 weeks before its first catalogued event. Matched-filter
   detections at the swarm location were verified on record sections, with a mid-February burst. Earlier "pre-swarm"
   analyses that used 2014-03-02 should be flagged.
6. **VLFE.**
   - The rate of unmasked LP (0.02-0.05 Hz) detections is flat across periods (~0.3-0.4 per day), with mixed polarity.
     This is consistent with unmasked distant signals.
   - Synthetic Mw ≥ 4 events on the fault are recovered 99 %, and real M ≈ 4 earthquakes within 45 km are detected with
     Mw_LP ≈ M.
   - So no VLFE of Mw ≳ 4 occurred under the fault. At Mw 3.5 recovery is about two-thirds. Mw is approximate
     (full-space Green's functions).

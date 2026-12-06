# Amendment 1 to plans/ferndale_fault_mf_plan.md (2026-12-04) — user: "ok do that"

Pilot (19 days) showed a sharp template footprint: held-out injections recovered 97 % within 0.5 km of a template, 29-48 % at
0.5-2 km; Mohanna recall 30 % without Mohanna-derived templates; Fortuna 2014 regression found only 25-30 % of the swarm-focused
2014 scan (same onset week). With one-day-at-a-time deletion the scan is one pass, so templates are densified before the full run.

1. Templates: ~1,500-2,500 box templates, target spacing 0.5-1 km on/near the fault planes and in each cluster (Fortuna, interseismic/
   south clusters, east end, forearc events above the interface), from run_cc_v2_main + run_combined_cc_v4_w03_d400_600 (+ well-recorded
   catalogued events with picks); keep the time balance rule (best per cell per epoch, pre/post M6.4) but with the finer cells; merge
   near-duplicates (mean window CC > 0.8 within 1 km, same epoch) ; same template QC (SNR >= 3, >= 5 stations incl. >= 2 non-PB,
   >= 6 windows); guard templates scaled up in proportion (~200-300).
2. Threshold: keep 9 x MAD; report the daily shifted-CC false rate; if the pooled false rate per day exceeds the pilot rate
   (6 per 19 days) by more than a factor 2 on the first 60 production days, raise the threshold to restore it (decided by rule, logged).
   Low-threshold candidates (>= 6 x MAD) are saved so the final threshold can be set later without re-scanning (exact for K >= 9 only; see the notes after the code review).
3. Stations: unchanged fixed set; KMPB/KMR downloaded from NCEDC for all years (one processing chain), not taken from MTJ_20Hz.
4. Quality tiers (fixed now, before results): HIGH = MAD ratio >= 12 and >= 6 stations incl. >= 3 non-PB and template distance
   <= 3 km and not low_station_day; MEDIUM = passes the detection rule and >= 5 stations; LOW = the rest. The HIGH tier is relocated
   with dt.cc (GrowClust/hypoDD); rates/completeness reported per tier and per template-footprint distance class.
5. Re-validate on the pilot days and the Fortuna regression window with the dense set before the full run (expected: higher recall;
   onset week unchanged); report recovery vs distance to the nearest template again.
6. Run time: GPU scales with templates (~7 s/day for 505 -> ~25-35 s/day for ~2,000): ~1.5-2 days with the download overlapping.

## Re-validation success criteria and threshold rule (fixed 2026-12-04, before the dense-set validation; review A2, A4)
Dense set = templates_final.pkl after amendment 1 (pool-limited: ~1,478 box candidates + 250 guard, before QC/merge).
- False rate (A2), measured on the 19 pilot days with the dense set, before production:
  - shifted-CC null (every window's CC trace circularly shifted by an independent random 30-300 s) and time-reversed
    templates; count = null detections (9 x MAD + station rule, deduped across templates) won by a box template;
  - reported separately for aftershock days (2021-12-20, 2022-12-20, 2022-12-21, 2022-12-28, 2024-12-05, 2024-12-06) and
    the other 13 days;
  - rule: reference = pilot (505 templates) shifted-CC rate, 6 per 19 days = 0.32 per day. If the dense-set shifted-CC rate
    pooled over all 19 days exceeds 0.63 per day, K is raised in steps of 0.5 x MAD (from the saved >= 6 x MAD
    candidates) until the pooled rate is <= 0.32 per day; that K is used for ALL production days (applied afterwards from
    the saved candidates, never from a later day onward). The rule is applied once, here; a production re-check only
    reports.
- Fortuna regression (A4): window 2013-11-01 .. 2014-04-30.
  - old detections = the reviewed 2014 swarm scan detections at the swarm location (as counted in
    data/sci/fortuna2014_tremor/swarm_onset_weekly.csv); each is matched one by one to any new box-template detection
    within +-2 s;
  - recall reported by old ratio class 1-2, 2-3, >= 3;
  - success = recall >= 70 % of the old ratio >= 2 detections AND the onset week unchanged (first week with >= 5
    swarm-location detections = week of 2014-01-27, swarm-location = winning template at x 24-34 km, |y| < 6 km);
  - missed old ratio >= 2 detections listed with their old template and the new day's stations.
- Recovery vs distance (A4): injections of held-out catalogued events (not template candidates) on the pilot days, by
  distance to the nearest box template in bins 0-0.25, 0.25-0.5, 0.5-1, 1-2 km, for M > 1 and for all M; reported with
  the station count of the day.
- Footprint (A4): fraction of seismogenic fault area within 0.5 km of a template, where seismogenic area = 0.5 km x 0.5 km
  (x, depth) cells of the box containing any catalogued event (ComCat 2014-2026 + combined relocations); also the
  fraction of catalogued events within 0.5 km of a template.
- Mohanna benchmark (A5): recall quoted from the dense set minus every Mohanna-derived template; all-template recall
  only as a self-consistency check.
- Station loss (A1): channels are not dropped for sensor / orientation changes (the scan never did); a CC-continuity test
  (median per-channel window CC of one template's detections 60 days before vs after each change, step > 0.1 -> split)
  runs on the saved per-window CC after production; n_sta per day 2014-2026 is plotted and completeness (injections) is
  given per station-count regime (>= 12, 10-11, 7-9 stations); extra injection days where n_sta < 11.

## Notes after the code review (2026-12-04, plans/ferndale_fault_mf_code_review.md)
- Fortuna onset criterion MIS-SPECIFIED (code review 5): "first week with >= 5 swarm-location detections" dates the onset
  to 2013-11-25 for BOTH the old 2014 scan (22) and the dense set (6), not 2014-01-27 as the criterion text assumed. So the
  dense set agrees with the old scan under the criterion as written, but the criterion does not capture the swarm onset.
  Operational onset, defined now (before any use on production data): the first of >= 3 consecutive weeks with >= 20
  swarm-location detections (winning template at x 24-34 km, |y| < 6 km). Pre-onset background (Nov 2013 - Jan 2014)
  is reported separately.
- Re-thresholding wording (code review 6): the saved candidates allow the final threshold to be re-set EXACTLY only for
  K >= 9 with the fixed station rule (_detcand.parquet: every template peak passing 9 x MAD and the station rule, before
  dedupe). Below 9 x MAD the >= 6 x MAD store is deduped to the top-3 templates per +-3 s and re-thresholding is
  approximate (52-94 % of the full re-thresholded detections at 7 x MAD on the pilot days). Item 2 above ("Low-threshold
  candidates (>= 6 x MAD) are saved so the final threshold can be set later without re-scanning") holds only in this sense.
- All validation numbers are quoted at the final K = 9.5 (from _detcand, re-deduped), with template events removed from
  the benchmarks; injection matches count only box-won detections.
- Stations (code review O10): NC.KCO EHZ ends 2022-03-16 at NCEDC (HN accelerometers only afterwards), so the
  13-station regime ends 2022-03; BK.JCC has no NCEDC data for most of 2022-11 .. 2023-02 (Mohanna window: 11 stations);
  KCT none 2025-05 .. 07-16. These are archive gaps (fdsnws availability), not download failures.

## Post-production review notes (2026-12-05, plans/ferndale_fault_mf_code_review.md 'Post-production review')
- Change 1 applied: Mohanna-template magnitudes from the median RMS ratio to catalogue-scale neighbours (<= 3 km, >= 4 shared
  windows, sensitivity-corrected), M_T = M_U + c log10(rms_T / rms_U); tested on catalogue-scale templates: median
  catalogue - estimate 0.00 (ours, sd 0.19), +0.01 (ComCat), -0.04 (ComCat-box). data/sci/ferndale_mf/prod_template_anchors.csv.
- Change 3 applied: catalogue anchors checked against catalogue-scale neighbours within 6 km; |d| > 0.3 -> neighbour estimate
  (136 of 967; template 235: 2.24 -> 1.69; template 274: d = 0.27, kept). c refitted with the corrected anchors: 0.710
  (n = 265, residual sd 0.175; 0.723 before).
- Change 2 applied: flags secondary (3-30 s after a ComCat event <= 150 km with M >= the detection's; 628) and secondary_own
  (3-30 s after one of our detections >= 1 unit larger; 391); both are part of 'flagged'.
- Change 4: rates quoted as all-tier M >= 1.0 / 1.3 per 100 usable days with Poisson tests (rates_poisson_2024_26.csv).
- Change 5: until the blind visual check is done, HIGH = confirmed catalogue, MEDIUM / LOW = candidates.
- Change 6, DEVIATION from the pre-set CC-continuity rule: NC.KMR.HHN steps by -0.121 at the 2025-09-17 sensor change
  (STS-2 -> Trillium Horizon 120; orientation unchanged), beyond the |step| > 0.1 split rule and beyond all 40 random-date
  steps of the same channel (2023-03 .. 2025-07; |step| 95th percentile 0.060); HHZ -0.054 is also beyond the random range,
  HHE -0.014 is not. The channel was NOT split: splitting needs a re-scan of ~14 months; the impact is small (one of ~25-35
  windows -> mean CC ~0.005 lower for the ~13 templates that use KMR.HHN; the station value is the maximum over KMR's
  channels; it only affects 2025-09-17 onward, when 48 % of fault detections are already on flagged low-station days).
  2025-26 rates keep their station caveat.
- Change 7, Mohanna benchmark wording: leave-out recall (every Mohanna-derived template removed, non-template events)
  41.1 % (n = 5,433), 38.6 % after the first 24 h (n = 4,463). The pilot's 52 % is the three highest-rate days only. Recall
  falls through January because Mohanna's later events are smaller (picks per event drop from a median of 11 to 7); at a
  fixed pick count recall is the same early and late. Their network has ~26 stations, ours 11 in that window. Precision
  against Mohanna is a completeness difference, not a false rate: matched fraction of our unflagged fault detections on
  the Mohanna days by our (corrected) magnitude: M <= 0: 0 % (n = 328), 0-0.5: 2 % (6,250), 0.5-1: 20 % (5,037),
  1-1.5: 67 % (1,441), 1.5-2: 89 % (329), >= 2: 95 % (82) (bench_mohanna_precision_by_mag.csv).

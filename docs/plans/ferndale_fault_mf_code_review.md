# Code review: Ferndale fault-wide template matching (independent Fable review, 2026-12-04)

Reviewed: scripts/sci_fd_mf_{common,scan,day,templates,download,stations,inject,donors,tests,validate,post,pilot}.py against
plans/ferndale_fault_mf_plan.md, plans/ferndale_fault_mf_plan_amend1.md and plans/ferndale_fault_mf_review.md (A1-A6),
plus the outputs in data/sci/ferndale_mf/ and BASE = /data/wsd03/maleen_data/ferndale_mf (scan/prod, windows/).
Production (sci_fd_mf_day.py --tag prod, 1,508 templates, GPU) was running during the review (2014-01 at 10:17; ~20 s/day,
ETA ~30 h). Nothing was modified or killed. Checks: scripts/checks_2026-12-04_mfreview.py (CPU only, <= 4 processes,
OMP_NUM_THREADS=1, no GPU); scratch output in the session scratchpad.

## PRIORITY 1 (scan core, needs re-scan if wrong): **GO**

Nothing in the scan core or in what is saved per day forces a re-scan. Production can continue.

Checks:
- **CPU reference = GPU production, current code, dense set.**
  - The CPU (numpy) Engine was rerun on protected pilot day 2016-06-15 with all 1,508 templates, kpre = 6, same seed.
    It was compared with the production GPU files (the pilot days have the full candidate store).
  - Real scan: 70,920 candidates on both, 70,920 identical (tid, sample).
    - max |d meancc| 9e-7; max |d station CC| 9e-6; max relative d MAD 3.5e-6.
    - nsta, nnonpb and is_det: 0 differences.
  - Shifted-CC null: 377 templates (every 4th; the rng is advanced for the others exactly as in the full scan).
    - 17,191 candidates on both, all identical; max |d meancc| 8e-7.
  - Why it was rerun: the earlier equivalence test (qc_cpu_gpu_equivalence.csv, 21:20) predates the last edit of
    sci_fd_mf_scan.py (21:21) and used the small test set. This rerun closes that gap.
- **FFT normalised CC = time-domain Pearson CC.**
  - Over all 62 scanned days, the detection meancc equals the mean of the per-window time-domain CC at the template lag
    (_win.cc0) to a median of 1e-7 (max 1e-4).
  - The station values cc_NET.STA equal the max over the station's windows to max 1e-3.
  - The overlap-save indexing (CPU offset n-1; GPU offset NTMAX-1 with the template ending at NTMAX) has no wrap-around:
    STEP = L - NTMAX + 1.
  - The normalisation uses the norm of the demeaned data window, from float64 cumulative sums, against zero-mean,
    unit-norm templates. That is the correct Pearson CC.
- **P/S window alignment and moveout.**
  - Templates are cut from the continuous data through the same loader (load_net_span: 40 -> 20 sps resample_poly on the
    50-ms grid, 4-pole 2-8 Hz sosfiltfilt, ±60 s extra).
  - The window offset s_w = round(w0 × 20) has the same sub-sample remainder for every window of every template:
    0 of 1,508 templates have inconsistent rounding. Origin times are on 10-ms steps, so the remainder is never 0.5.
  - The strongest test: all 153 template self-detections have meancc = 1.000 (min 1.000). Data and template chains are
    sample-identical, so filtering, resampling, phase offsets and moveout are consistent.
- **Daily MAD, threshold and station rule.** They are implemented as fixed:
  - MAD of the stack over the day samples with >= 6 windows;
  - local maxima > kpre × MAD, greedy 4-s separation (tested against scipy);
  - origin inside the day;
  - ratio = meancc / (9 × MAD);
  - is_det = ratio >= 1, >= 4 stations with CC >= 0.3 at the template lag (max over the station's windows), >= 2 of
    them non-PB;
  - dedupe: the highest meancc within ±3 s across box and guard templates (tested against the fixed dedupe).
- **K = 9.5 can be applied exactly without re-scanning.**
  - _detcand.parquet holds every template peak that passes 9 × MAD and the station rule, before dedupe, on every day.
  - The 9.5 × MAD catalogue is therefore filter(_detcand, ratio >= 9.5/9) followed by dedupe. Required change 1 below:
    post.py does not do this yet.
- **What is saved before deletion is enough for the planned products.** Per day:
  - _detcand, _det and _win;
  - _cand (top-3 dedupe of all >= 6 × MAD peaks; full store on the pilot days and on 2022-12-20 .. 2023-01-20, which
    covers the whole Mohanna catalogue, last event 2023-01-20 23:16);
  - _nullcand and _nullmad (every day), _mad, _qc;
  - processed windows (t - 30 .. t + 90 s; verified to 1e-4 against cc0) and native-rate raw windows (±20 s more) around
    every 9 × MAD detection and every ComCat event within 70 km.
  - These cover dt.cc relocation of HIGH and MEDIUM detections, the CC-continuity test (A1), magnitudes, and the
    secondary 3-12 Hz pass around detections.
- **Deletion and protected days are safe.**
  - A day x is deleted only when x - 1, x and x + 1 all have a _done marker. A done marker is written only after that
    day's raw cut has finished, and the raw cut reads x - 1 .. x + 1.
  - Only files under BASE/d40 are deleted. The Fortuna 2014 archive (all of 2014-01 .. 2015-02) and the PB archive are
    never touched.
  - protected_days.txt (pilot days ±1) is re-read on every cleanup.
  - The first deletion will happen at 2015-03-01, about 2.4 h after the start.

Production-relevant items that do NOT need a re-scan (details below):
- **The injections in production all sit inside the template footprint.** Production injects the same 64 donors on
  ~10 days per year.
  - 61 of the 64 donors lie within 0.5 km of a kept box template. None lie at 0.5-1 km and 3 lie > 1 km.
  - The production completeness will therefore describe events within 0.5 km of a template only.
  - Cheap fix now: add the injection days (day-of-year % 36 == 7, and % 12 == 7 when < 11 stations) ±1 to
    BASE/protected_days.txt before 2015-03, so off-template injections (nearby templates left out) can be run later
    without re-downloading. This is required change 2. The alternative is to re-download those ~150-400 days later
    from NCEDC.
- **Midnight artefact (sub-threshold only).**
  - Each day file piece is demeaned by its own median in _raw_span. This makes a step at 00:00 between the day and the
    next day's first ~2 min.
  - Result: an excess of >= 6 × MAD candidates in the last 30 s of each day (2,547 against ~810 expected).
  - There is NO excess among 9 × MAD + station-rule detections (last 20 s: 9 against 10.9 expected).
  - Detections are unaffected. Flag candidates with origin in the last 30 s if K < 9 is ever used (optional change O1).
- **Re-thresholding below 9 × MAD is approximate.** The top-3 store reproduces full re-thresholding only roughly below
  9 × MAD: it loses 10-50 % at 7 × MAD on the pilot days. It is exact at K >= 9 (_detcand). Since K went up (9.5), this
  does not matter for the catalogue. The wording "final threshold can be set later without re-scanning" holds only for
  K >= 9 and must say so.

## Full verdict: GO with changes (none needs a re-scan)

The scan, the null tests and the per-day bookkeeping are correct.

The required changes are in post-processing and in how the validation numbers are quoted:
- several pilot numbers were computed at 9 × MAD, not at the final 9.5;
- two of them contain a small circular part;
- the recovery-versus-distance test does not yet sample 0.5-2 km.

### Claims checked (pilot days, dense set)

| claim | verdict | notes |
|---|---|---|
| Dense set 1,508 = 1,260 box + 248 guard | OK | 656 ours, 541 Mohanna, 63 ComCat-only box events. 186 merged; every merged pair is CC > 0.8 within 1 km and in the same epoch. Box epochs: 421 pre, 839 post. |
| Shifted-CC null: quiet days 1, aftershock days 24, none HIGH | OK at 9 × MAD | At 9.5: 0 quiet, 3 aftershock. HIGH for the null runs omits the location criterion, so it is an upper bound (as labelled). |
| Threshold raised to 9.5 by the pre-set rule | OK | Pooled 25/19 = 1.32 per day > 0.63, so K was raised. At 9.5: 3/19 = 0.16 ≤ 0.32. Applied once and logged. |
| Injection recovery 91 / 83 / 33 % by distance | Partly | At 9 × MAD, M > 1, not aftershock days: n = 119 / 29 / 6. At 9.5 the same except 1-2 km: 0/6. The 0.5-1 km bin is empty; there are no donors there (required 2). |
| Non-template catalogued recall 83-87 % | OK, pilot days only | 197 events, mostly 2022-12-20/21 (aftershock days, any flag). Per year and per tier comes from production. |
| Mohanna recall 55 % without Mohanna-derived templates | Overstated slightly | That value is at 9 × MAD. At 9.5 it is 52.6 %, or 52.2 % without benchmark events that are template events. 13 of the 1,490 benchmark events are events of non-Mohanna ("ours") templates and self-detect. No kept non-Mohanna template derives from a Mohanna event. 26 kept non-Mohanna templates are near-duplicates (CC > 0.8) of merged-away Mohanna templates; that is not leakage, since they are independent catalogued events. |
| Fortuna one-by-one recall 98.9 % of old ratio ≥ 2 | OK | 623 of 630 (7 missed, listed). Ratio 1-2: 65 %. |
| Fortuna onset week unchanged | The criterion as written fails for both scans | "First week with ≥ 5 swarm-location detections from 2013-11-01" gives 2013-11-25 for the new catalogue (6) and for the old scan (22). The amendment's "= week of 2014-01-27" does not follow from its own definition. Both catalogues step at 2014-01-27 (new 7 → 40, old 6 → 31). Required 5. |
| Quality tiers exactly as amendment 1 | One deviation | HIGH lets through detections with no relative location (far defaults to False). 553 of 5,240 HIGH on the pilot days are unlocated (required 3). The other parts match: ratio × 9 ≥ 12, ≥ 6 stations with CC ≥ 0.3, ≥ 3 of them non-PB, not low_station_day (< 10 stations); MEDIUM = rule and ≥ 5 stations; LOW = the rest. |

### Required changes (numbered)

1. **Final threshold from _detcand, not by filtering _det.**
   - The problem: post.py (gather + `D[D.ratio*9 >= K]`), validate.fortuna_onebyone and leaveout_bench apply 9.5 to the
     9 × MAD-deduped detections. The 9 × MAD dedupe winner is chosen by meancc, not by ratio. So an event whose 9 × MAD
     winner has ratio < 9.5/9 is dropped even when another template passes 9.5 within ±3 s.
   - Size: on the 62 scanned days, 62 events (0.7 %) are lost: 9,406 against 9,468 box detections.
   - Fix: take `_detcand` (all rule-passing peaks), filter ratio ≥ K/9, then dedupe_fast (box + guard), then
     cross-day dedupe.
   - For the new winners, compute the extras (cc0, lag, amp) from the saved `_proc.npz` windows. They always lie within
     3 s of a saved 9 × MAD detection, so their windows are on disk (verify() already shows the windows reproduce cc0).
2. **Recovery versus distance needs donors (or leave-out templates) at 0.5-2 km. Protect the injection days now.**
   - The problem: production injects the same 64 donors. 48 are within 0.25 km of a box template, 13 at 0.25-0.5 km,
     0 at 0.5-1 km and 3 beyond 1 km. The production completeness therefore applies to the < 0.5 km footprint class
     only.
   - That class holds 57 % of the catalogued events but only 27 % of the seismogenic 0.5 × 0.5 km cells
     (dense_footprint.json; 50 % within 1 km).
   - Fix:
     - Append the production injection days to BASE/protected_days.txt before the first deletion (2015-03-01, about
       12:40 today). These are the days with day-of-year % 36 == 7, plus those with day-of-year % 12 == 7 that turn out
       to have < 11 stations, about 250 days.
     - Then run off-template injections later with sci_fd_mf_inject-style scans in which the templates within 0.5 / 1 /
       2 km of the donor are removed. That gives each donor a controlled distance to the nearest template.
   - Space: the bare injection days are about 20 GB, which is enough. The ±60-s pads of the neighbouring days are not
     needed, because injections sit ≥ 120 s inside each hour.
   - Note: the downloader's `--max-gb 80` guard counts protected files in `du d40`. Raise it by the protected volume at
     its next restart, or the read-ahead buffer shrinks.
   - If this is not done, the same test needs those days re-downloaded from NCEDC (no re-scan).
3. **HIGH tier requires a relative location.** Use `hi &= D.loc_ok` in post.py. Amendment 1 requires "template
   distance ≤ 3 km", which cannot be checked without a location.
4. **Quote validation numbers at the final K and without circular events.**
   - In leaveout_bench and bench: apply K_final, and drop benchmark events that are within ±2 s of a remaining
     template's origin.
     - Mohanna leave-out: 52.6 % at 9.5 (52.2 % without template events), not 55 %.
     - All-template: 71.3 % (69.0 %).
   - In inj_distance: use the stored ratio (ratio × 9 ≥ K_final) and count box-won matches only. At 9.5 the 1-2 km bin
     is 0/6, not 33 %.
   - Report n with every bin.
   - The production re-check of the null must also use K_final.
5. **Fortuna onset: state the deviation from the pre-set criterion.**
   - As written, the criterion dates the onset to 2013-11-25 for both old and new.
   - Fix:
     - record that the criterion was mis-specified;
     - define the onset operationally, before using it on production data. For example: the first week of ≥ 3
       consecutive weeks with ≥ 20 swarm-location detections, which gives 2014-01-27 for both;
     - report the pre-onset background (Nov 2013 - Jan 2014): new 0-8 per week, old 0-22 per week.
   - Do not report this as "onset unchanged, criterion met" without that note.
6. **Fix the wording on the candidate store.**
   - Plan and NOTES: "Low-threshold candidates (≥ 6 × MAD) are saved so the final threshold can be set later without
     re-scanning" holds exactly only for K ≥ 9 and the fixed station rule (`_detcand`).
   - Below 9 × MAD the top-3 store is approximate. On the pilot days, at 7 × MAD it recovers 52-94 % of the full
     re-thresholded detections.

### Optional
- **O1. Midnight step.**
  - In `_raw_span`, each day-file piece is demeaned by its own median, so the span has a step at 00:00 between the day
    and the next day's first ~2 min.
  - Effect: 3× excess of ≥ 6 × MAD candidates in the last 30 s of every day. There is no excess at 9 × MAD with the
    station rule.
  - Fix for any later rerun: demean once per channel after assembling the span, which leaves the templates unchanged.
    Now: flag candidates with origin in the last 30 s of the day if K < 9 is ever used.
- **O2. Injections in sci_fd_mf_day.inject.** `found` accepts guard-won detections. Filter on the stored tid group in
  post-processing.
- **O3. Magnitude scale of the ComCat-only box templates.** post.py treats the 63 `comcat_box` templates (ComCat
  magnitudes) as off-scale. They get template-pair magnitudes and are left out of the calibration. Add 'comcat_box' to
  `comcat_scale`.
- **O4. validate.footprint id mismatch.** It strips "nc" from ComCat ids but compares them with template ids that keep
  "nc", so the 63 `comcat_box` template events stay in the "non-template" set. This is small.
- **O5. Leave-out set is conservative.** The Mohanna leave-out does not restore "ours" templates that were merged away in
  favour of a Mohanna near-duplicate. The leave-out recall is therefore slightly low. Say so.
- **O6. Store the null's rule-passing peaks.** Like _detcand, keep all null peaks that pass the rule (a few rows per
  day), so the per-day null count at any K ≥ 9 is exact rather than top-3. Do it only if production is restarted for
  another reason.
- **O7. One MAD per day.** The MAD is one value per day, so hours with station gaps (fewer windows) have a noisier
  stack. Report the detection and null rates per nwin class.
- **O8. Equivalence record.** Replace qc_cpu_gpu_equivalence.csv (old code, small template set) with, or point to, this
  review's dense-set result: 70,920/70,920 real and 17,191/17,191 null candidates identical.
- **O9. Magnitude slope.** c = 0.675 comes from 48 events, mostly on aftershock days. Production injections store alpha
  and the donor magnitude, so recompute m_target with the production c.
- **O10. Station facts for A1.**
  - NC.KCO's EHZ ends 2022-03-16 at NCEDC; only HN accelerometers follow. So the 13-station regime ends 2022-03, not
    2022-12.
  - BK.JCC has no data at NCEDC for most of Nov 2022 - Feb 2023, so the Mohanna window has 11 stations.
  - KCT has none for 2025-05 .. 07-16.
  - These are real archive gaps (NCEDC availability checked), not download failures.

### Check script
scripts/checks_2026-12-04_mfreview.py — cpu / compare (CPU vs GPU), align, tdomain, midnight, thresh, leak, top3, donors,
tiers, recall_box, moh95.

## Post-production review (2026-12-05)

Reviewed:
- code: scripts/sci_fd_mf_post.py (with the calibration NaN fix), sci_fd_mf_rates.py, sci_fd_mf_inject_off.py,
  sci_fd_mf_validate.py (bench, leaveout_bench, dets_at_k, continuity), sci_fd_mf_figure.py,
  checks_2026-12-05_mfprod.py;
- outputs: prod_catalog.csv and the other tables in data/sci/ferndale_mf/, and figures/ferndale_mf_overview.png.

Checks are in scripts/checks_2026-12-05_mfpostreview.py (read-only, CPU, ≤ 4 processes, OMP 1).

### Verdict: GO with changes (post-processing only, no re-scan)

The catalogue itself is sound:
- the counts, tiers and flags are exactly as defined;
- the null false rate is low;
- the off-template injections show no leakage;
- the Fortuna decay and the pre-M6.4-group drops survive a common magnitude cut.

Two magnitude problems must be fixed before any magnitude-based number is shown (Mc, M cuts for the post-M6.4 group,
counts at M ≥ 2):
- **Mohanna-template magnitudes are biased low by about 0.6 units.**
- **A few templates carry inflated catalogue anchors.** Template 235 is the main one.

Separately, secondary-phase re-detections of catalogued events inflate the M ≥ 2 counts.

### Claims checked

| claim | verdict | evidence |
|---|---|---|
| 1. Counts: 97,576 total, 17,816 guard-won, 77,294 fault, 67,667 unflagged (HIGH 32,595 / MEDIUM 29,795 / LOW 5,277) | **Correct** | Tiers re-derived from the columns match the stored tier exactly, with 0 mismatches. The rule is amendment 1 + loc_ok. |
| 1. Flags | **Correct** | See the notes below this table. |
| 2. Mohanna leave-out recall 41.1 % against 52 % in the pilot | **Correct and explained; not a pipeline fault** | After the first 24 h the recall is 38.6 % (n = 4,463). See the notes below this table. |
| 3. Excess over the benchmarks: only 14 % match Mohanna and 31 % match Liu | **Mostly small real events; HIGH is safe; MEDIUM/LOW unconfirmed** | Details in "Claim 3" below. |
| 4. Off-template recovery 73 % at 1-2 km (M > 1) | **Correct, no leakage** | Details in "Claim 4" below. |
| 5. Completeness (M50/M90 per regime and year), Mc per tier, c = 0.72 from 265 | **Partly** | Details in "Claim 5" below. |
| 6. Cluster trends (A6) | **Survive, with one rewording** | Details in "Claim 6" below. |
| 7. KMR.HHN step −0.12 left unsplit | **Acceptable only as a documented deviation** | Details in "Claim 7" below. |

Notes on the counts (claim 1):
- Every row passes 9.5 × MAD, ≥ 4 stations and ≥ 2 non-PB.
- fault = box & ~outside_event & ~far.
- flagged = post_mainshock_24h | teleseism | regional | low_station_day.
- 6,411 unflagged MEDIUM detections pass every HIGH criterion except the relative location.

Notes on the flags (claim 1):
- post_mainshock_24h windows: 2014-03-10 M6.8, 2015-01-28, 2019-06-23, 2020-03-09, 2021-12-20 (listed twice, which is
  harmless), 2022-12-20 M6.4 and 2024-12-05 M7.0.
- teleseism: 791 windows, 1.5 % of the time, 1,548 fault detections.
- regional: 0.1 % of the time.
- low_station_day: 2023: 12 days, 2024: 34, 2025: 153, 2026: 142.

Notes on the Mohanna recall (claim 2):
- The first 24 h has the higher recall: 52.8 % against 38.6 % afterwards.
- The pilot days alone give 52.2 % in production, the same as the pilot. The other days give 37.0 %.
- Recall falls through January (10-30 % per day). The all-template recall falls the same way (72 % → 25-45 %).
- Our station count stays at 11 on most days.
- Mohanna's later events are smaller. Their picks per event drop from a median of 11 to 7; 854 of the late events have
  ≤ 6 picks.
- At a fixed pick count, recall is the same early and late:
  - 9-12 picks: 49 % early, 45 % late;
  - 12-20 picks: 67 % early, 62 % late.
- Mohanna's completeness improves as the aftershock rate falls, and their network has ~26 stations, against our 11.
- Their released hypoDD.pha magnitudes are all 0.00, so pick count is the only size measure.

### Claim 3: excess over the benchmarks

- **Random-alignment false rate (shifted-CC null, all 4,717 days, K = 9.5).** 312 box-won null detections, 0.07 per
  day:

  | tier | null detections | share of real unflagged |
  |---|---|---|
  | HIGH | 0 | 0 % |
  | MEDIUM | 154 | 0.5 % |
  | LOW | 139 | 2.6 % |

  In the Mohanna window: 4 null detections against 13,805 real.
- **Benchmark precision rises with our magnitude.**
  - Against Mohanna's full association list (35,293 events) rather than the relocated subset, 30 % of our unflagged
    detections match (HIGH 46 %, MEDIUM 16 %, LOW 11 %).
  - Matched to a GrowClust event, by our magnitude:

    | our M | matched |
    |---|---|
    | ≤ 0 | 8 % |
    | 0-0.5 | 30 % |
    | 0.5-1 | 52 % |
    | 1-1.5 | 77 % |
    | 1.5-2 | 90 % |
    | ≥ 2 | 95 % |

  - 7,763 of the 13,805 detections in the window have M ≤ 0 (before the magnitude fix, required change 1). The excess
    is below Mohanna's completeness.
- **Liu precision is uninformative.** It is flat at 30-38 % from M ≤ 0 to M 1.5, so Liu S1 is selective inside the box
  (it is centred on the M7.0 sequence). It says nothing about our false rate.
- **Waveform SNR.** I compared the RMS in the template windows with the 10 s before P, using the saved processed
  windows, 150 random detections per class. The noise reference is the same measure 15 s earlier.
  - Share of detections above the noise reference's 95th percentile:

    | class | above noise 95th percentile |
    |---|---|
    | ComCat-matched | 100 % |
    | Mohanna-matched | 98 % |
    | HIGH, 2016-19 | 88 % |
    | MEDIUM, 2016-19 | 55 % |
    | LOW, 2016-19 | 51 % |
    | Mohanna-unmatched | 59 % |

  - About half of MEDIUM/LOW show no energy above noise. That is expected for matched-filter detections of M ~ 0.1-0.3
    (CC 0.5 means an RMS ratio of only ~1.2). But it means their reality is not independently confirmed.
  - The shifted-CC null tests only random alignment.
- **Coda re-triggers.**
  - Small overall:
    - 0.26 % of detections fall 3-30 s after a ComCat event (≤ 150 km) at least as large, against 0.14 % before one
      (control);
    - same-template re-triggers within 4-30 s: 1.5 %;
    - 2016-19 pairs at 3-30 s: 5.3 % against 2.5 % Poisson, which includes natural clustering.
  - Large at high magnitude: 9.0 % of our M ≥ 2 detections are such secondary re-detections. The offset histogram
    shows a peak at +4 to +8 s. outside_event (±5 s) does not catch these (required change 2).
- **Busy templates.** None are noise artefacts. Two have wrong magnitude anchors.
  - **Template 235** (comcat_box, Md 2.24, x 30.2, y −4.8, z 31 km).
    - Steady 78-143 per year from 2014 to 2024, unaffected by the M6.4. It falls in 2025-26, when KMPB, KMR and B047,
      which carry its CC, are lost.
    - SNR above noise in 94 % (5 stations at SNR ≥ 2). Frequency index normal (−0.34, against −0.51 for other HIGH
      detections), so it is not a low-frequency source.
    - Relative locations are tight (IQR dy ±0.5 km). Daytime fraction 0.39 (no cultural signal).
    - It is a real, steady, deep source. But its anchor Md 2.24 is ~0.55 too high: neighbours give 1.69 by RMS ratio.
      That is why 75 of the 158 M ≥ 2 detections with no ComCat match are template 235's.
  - **Templates 119 and 478** (the same spot, x 13.6, y 7.0, z 19).
    - A 2015-16 burst (~400 per year), then 25-50 per year.
    - M ~ 0.3, tight relative locations, weak SNR, consistent anchor.
    - Plausibly a real compact cluster at the northern box edge.
  - **Template 274** (comcat_box, Md 2.48, western edge): anchor ~0.4 high.
  - **Template 14** (Fortuna 2014 swarm), and **1303 and 1096** (post-M6.4 rupture): real sequences.
  - The Shelly LFE coincidence test is uninformative: the families lie 60-70 km south of the box (y −73 .. −63 km).
- **M ≥ 2 counts.**
  - In quiet years, our M ≥ 2 counts are 1.3-1.7 times ComCat's in the box.
  - 158 of 599 have no ComCat match. They are explained by template 235's anchor (75) and by secondary re-detections:
    42 % of the unmatched lie within 10 s of a ComCat event, but only 6 % within 5 s.
  - Do not quote M ≥ 2 counts before changes 2 and 3.

### Claim 4: off-template injections

- 167 injection days covering all years; 0 injections on a donor's own origin day.
- Found = K = 9.5, box-won, within ±2 s. A real detection within ±2 s counts as not found, which is conservative.
- Noise-free mean CC of the donors against the templates (common lag), median by distance:

  | distance | median CC |
  |---|---|
  | 0-0.25 km | 0.63 |
  | 0.5-1 km | 0.14 |
  | 1-2 km | 0.11 |

- Only 3 of the 64 donors have a remaining template beyond 1 km with CC ≥ 0.7. Those rows are 94 of the 1,893 M > 1
  injections at 1-2 km; without them the recovery is 74 %.
- Recovery when the best remaining template has CC ≤ 0.3: still 63 %. The threshold (9.5 × MAD ≈ 0.11-0.19 meancc) is
  low enough for 1-2 km neighbours.
- M > 1 recovery:

  | distance | recovery |
  |---|---|
  | 0-0.25 km | 98 % |
  | 0.25-0.5 km | 94 % |
  | 0.5-1 km | 86 % |
  | 1-2 km | 73 % |
  | > 2 km | 40 % |

  Days with ≤ 9 stations are worse (49 % at 1-2 km), but those days are flagged anyway.

### Claim 5: completeness, Mc and the magnitude slope

- **Injection M50/M90 inside the footprint (correct):**

  | stations | M50 | M90 |
  |---|---|---|
  | ≥ 12 | 0.15 | 0.52 |
  | 10-11 | 0.20 | 0.61 |
  | ≤ 9 (flagged) | 0.56 | 1.83 |

  - Per year: M90 0.35-0.70 from 2014 to 2024.
  - 2025 (1.34) and 2026 (1.10) include the flagged ≤ 9-station days. For usable days, use the 10-11 regime value.
  - Injection magnitudes are recomputed with the production c ✓.
- **c = 0.72 (n = 265, residual sd 0.19) is sound.**
  - Median residual per year is −0.19 to +0.07.
  - Per station count: no trend.
- **Mc per tier (0.35-0.65) is not yet valid.** It mixes in the Mohanna-template detections, whose magnitudes are biased
  low (required change 1). The ≤ 9 regime is empty because every such day is flagged; say so.

### Claim 6: cluster trends (A6)

I used all tiers, unflagged, per 100 usable (≥ 10-station) days, and a Poisson test of 2024-26 against 2014-21
(Fortuna: 2017-21).

| cluster / group | M ≥ 1.0: 2024-26 observed vs expected | M ≥ 1.3 | verdict |
|---|---|---|---|
| Fortuna, pre | 1 vs 32.7 (p 2e-13) | 0 vs 16.6 | decay robust (190 → 39 → 7.7 → ~2-4 per 100 d) |
| Interseismic, pre | 9 vs 96 (p 4e-30) | 4 vs 47.5 | ~10× drop, robust; also on ≥ 12-station days only |
| Interseismic, post | 13 vs 4.0 (higher, p 3e-4) | 3 vs 2.0 (n.s.) | falls from its 2022-23 peak (8.5-11.6 per 100 d) to 0 in 2025-26, but **not below its pre-2022 level** |
| Rupture zone, pre | 25 vs 52 (p 2.5e-5) | 13 vs 26.3 (p 0.003) | ~2× drop, robust (per 100 d: ~7 in 2014-21, 3.9 / 2.8 / 3.1 in 2024-26; on ≥ 12-station days 2.3-2.7 in 2023-24) |

- **"Flat at 7-19 per year then 4-6" uses HIGH tier per 100 usable days.** HIGH depends on the station count (ratio,
  nsta ≥ 6, ≥ 3 non-PB) and the station count falls in 2023-26, so quote the all-tier M ≥ 1 version.
- **Pre-group results are unaffected by change 1:** there are no Mohanna templates before the M6.4.
- **Post-group M-cut rates must be recomputed after change 1.** Most post-epoch templates are Mohanna-derived, with
  magnitudes ~0.6 too low.

### Claim 7: KMR.HHN continuity step

- Random-date test of the same channel (40 dates, 2023-03 .. 2025-07): |step| 95th percentile 0.060. None of the
  40 random dates gives a step as negative as −0.121.
- HHZ (−0.054) is also beyond the random range. HHE (−0.014) is not.
- The sensor changed (STS-2 → Trillium Horizon 120) and the orientation did not.
- The pre-set rule (|step| > 0.1 → split) is therefore not followed.
- Impact is small:
  - it is one of ~25-35 windows, so meancc falls by ~0.005 for the ~13 templates that use KMR.HHN;
  - the station value takes the maximum over KMR's channels;
  - it only affects 2025-09-17 onward, when 48 % of fault detections are already on flagged low-station days.
- Splitting would need a re-scan of ~14 months. Leaving it is acceptable only if written down as a deviation with this
  test and impact estimate, and if 2025-26 rates keep their station caveat.

### Required changes (post-production)

1. **Mohanna-template magnitudes.**
   - The problem: post.py estimates a template's magnitude from neighbours with the projection amplitude
     (template_pair_amp = CC × RMS ratio). That carries the pair CC as a bias.
   - Tested on 638 'ours' templates with catalogue magnitudes, the estimator gives −0.62 (IQR −0.83 .. −0.45). An
     RMS-ratio estimate (median of rms_T / rms_U over shared windows, × c) gives +0.01 (IQR ±0.11).
   - Fix: use the RMS ratio, then recompute:
     - mag_mf for the 23,949 unflagged Mohanna-template detections;
     - Mc per tier, M-cut rates (especially the post group) and the overview figure.
2. **Secondary-phase flag.**
   - Flag `secondary` when a detection lies 3-30 s after a ComCat event (≤ 150 km) whose magnitude is ≥ the detection's.
   - Exclude flagged detections from rates and magnitude statistics. This removes 173 detections overall, 9 % of the
     M ≥ 2.
   - Recommended: the same test against our own larger detections (≥ 1 unit larger, 3-30 s earlier) for uncatalogued
     parents.
3. **Template magnitude anchors.**
   - Compare each catalogue-scale template's magnitude with the RMS-ratio estimate from its catalogue-scale neighbours.
   - |d| > 0.3 for 84 of 638 'ours' and 9 of 49 'comcat_box' templates (~8 % of detections); |d| > 0.5 for 12.
   - Template 235 (Md 2.24, estimate ~1.7 from 5-6 km neighbours, 1,344 detections) and 274 (2.48 against 2.10) dominate
     the M ≥ 2 detections with no ComCat match.
   - Fix: use the neighbour estimate, or flag the anchor, where |d| > 0.3.
4. **Rate statements (A6).**
   - Quote all-tier, M ≥ 1.0 (and 1.3) rates per 100 usable days with Poisson tests (table above), after change 1, not
     HIGH-tier rates.
   - Reword the interseismic result: "the pre-M6.4 template group drops ~10× below its 2014-21 rate. The post-M6.4 group
     falls back from its 2022-23 peak to its low pre-2022 level."
   - Figure panel (d): switch to the M-cut all-tier rates.
   - Figure panel (e): say that 2025-26 includes flagged ≤ 9-station days, or plot the usable-day regimes.
5. **MEDIUM/LOW status.**
   - Until a blind visual check is done (review 9d; ~100 MEDIUM/LOW mixed with injections and shifted-CC triggers, from
     the saved windows plus the protected pilot days), present HIGH as the confirmed catalogue and MEDIUM/LOW as
     candidates.
   - The null rate is low (0.5 % / 2.6 %), but half of MEDIUM/LOW show no energy above noise, and 84-89 % have no
     Mohanna association.
6. **KMR.HHN.** Record the deviation from the pre-set split rule, with the random-date test and the impact estimate (claim
   7).
7. **Mohanna benchmark wording.**
   - Report 41.1 % (n = 5,433), 38.6 % after the first 24 h (n = 4,463), with the explanation from the pick counts. The
     pilot's 52 % applies to the three highest-rate days only.
   - Precision against Mohanna (14 %) is a completeness difference, not a false rate; show the precision-by-magnitude
     table instead.

### Optional
- **inject_off edge case.** "found" could be true when a guard and a box detection both lie within ±2 s, which is rare.
  Coincidences with real detections should be removed from the denominator rather than counted as missed.
- **Busy single-template families.** Report them separately: template 235 is a steady deep source; 119/478 a cluster at
  the northern edge. Template 235's 2025-26 drop is station loss, not a rate change.
- **Flag list duplicate.** Drop the duplicate 2021-12-20 post-mainshock window (cosmetic).

### Headline numbers safe to show now
- **Catalogue counts and tier definitions:** 67,667 unflagged fault detections (HIGH 32,595 / MEDIUM 29,795 /
  LOW 5,277), 2014-2026, K = 9.5 × MAD.
- **Null false rate:** 0.07 per day; 0 in HIGH, 0.5 % of MEDIUM, 2.6 % of LOW.
- **Completeness inside the footprint:** M90 0.52 (≥ 12 stations), 0.61 (10-11). Recovery against distance to the
  nearest template, M > 1: 98 / 94 / 86 / 73 / 40 % at 0-0.25 / 0.25-0.5 / 0.5-1 / 1-2 / > 2 km.
- **Benchmarks:** Mohanna leave-out recall 41 % (39 % after 24 h), explained by event size. Benchmark precision rises
  to 90-95 % at our M ≥ 1.5.
- **Trends:**
  - Fortuna decay;
  - interseismic pre-group drop (~10×);
  - rupture-zone pre-group drop (~2×, 2024-26).
  All as all-tier M ≥ 1 rates per usable day, with their p-values.

### Not safe until changes 1-3
- Mc and magnitudes of the post-M6.4 / Mohanna-template detections.
- Any post-group M-cut rate.
- M ≥ 2 counts and b-values.
- MEDIUM/LOW presented as confirmed events.

## Repeaters + relocation code review (2026-12-05)

Reviewed:
- scripts/sci_fd_mf_repeaters.py: all stages;
- sci_fd_mf_rep_calib.py and its outputs calib_band.csv and calib_subsample.csv;
- sci_fd_mf_hypodd.py;
- sci_fd_mf_common.free_procs / elastic_map.

They were checked against plans/ferndale_mf_repeaters_plan.md, plans/ferndale_mf_repeaters_review.md (changes 1-9) and
the reference code scripts/sci_repeaters_2008_2026.py. At review time `repeaters.py extract` was running (CPU, 6 workers,
OMP 1); the GPU was idle.

Checks are in scripts/checks_2026-12-05_mfrepreview.py. They are CPU only; the cupy kernels were run through a numpy
shim.

### PRIORITY (would invalidate the running GPU stages)
- **Repeater stages — extract, prescreen (GPU) and exact (GPU): GO.** The CC, window, SNR and eligibility code is
  correct. The repeater issues below are all fixed at the cluster, validate or synth stage, with no recomputation.
- **`sci_fd_mf_hypodd.py dtcc`: STOP until change H1 is made** (a one-line sign fix). As written, every dt.cc value
  carries a random error of 20 ms rms, up to 46 ms. That is larger than the rupture-overlap test can tolerate. The stage
  has not run yet. dtcc.parquet stores only dt and CC, so a run made before the fix must be repeated.

### Verdict: GO with changes

Checks that pass:
- **GPU = CPU exact rule.** `_gpu_cc_group` (numpy shim) against `cc_lag(sub=True)` on 780 synthetic pairs, including
  21 peaks at the ±1 s lag edge and gaps: max |d| 4e-7, and NaN where the CPU path gives NaN.
  - The prescreen arithmetic (reversed unit-norm S window in a 512 FFT, sliding norm of B) reproduces cc_lag exactly.
  - Windows match: the CPU uses event i's [w0, w1) against event j's [w0 − 1 s, w1 + 1 s); the GPU does the same.
  - The production equivalence test (validate stage, 2,000 pairs) still has to be run and reported.
- **Windows and SNR match fixed_90.**
  - Window: P − max(1, 0.03 r) .. S + max(5, 0.08 r), from event i's Furlong 3-D times at its MF location (template
    location if unlocated).
  - SNR: S − 1 .. S + 4 against the median 1-s RMS (0.5-s steps) of origin − 9.5 .. P − 1.5, with ≥ 3 sub-windows.
  - Candidates: ≤ 5 km horizontal, |dz| ≤ 5 km, |dM| ≤ 0.5, NaN magnitudes excluded, ≥ 3 s apart.
  - The only differences are round() instead of int() for the window start, and cos 40.5° instead of 40.3°. Both are
    negligible.
- **Eligibility and vote.** Both events need SNR ≥ 5, the same sensor or location epoch (`station_changes`), and
  gap-free windows. PB is excluded from band B. The vote is ≥ 2 and ≥ 50 % of eligible, as in `votes()`.
- **Sample grid of the extraction.** Detection origins are on the 50-ms grid, and NC/BK raw samples are on the 25-ms
  grid, so the origin-aligned extraction is exact.
  - PB samples sit at +8.4 ms, a constant offset that cancels between events.
  - On some days B935 sits at +18.4 ms instead, which gives a 15-ms inconsistency at B935 for dt.cc (optional O2).
- **Parabolic peak.**
  - Identical band-limited waveforms with known shifts: lag error median 0.026 samples (max 0.04).
  - CC 0.985 median with interpolation against 0.962 without (min 0.85 without). CC never exceeds 1.
  - Peaks at the ±1 s edge or with den ≥ 0 keep the sampled value, as the reference does.
  - The calibration (calib_subsample.csv) shows the interpolation moves the 40-sps CC towards the 100-Hz CC
    (share ≥ 0.9 in band B: 0.72 → 0.82, against 0.84 at 100 Hz). The parabola does not over-correct.
- **Band B calibration.** At 0.90, band B recovers 83 % of the fixed_90 pairs and adds 717 new pairs (28 %), against
  276 new pairs from the 13-station subset alone (ref13). It is a distinct rule, so the name mf_90_B is right. Say so
  when comparing with fixed_90. At 0.92 it recovers 73 % and adds 317.
- **Template-bias nulls are present.** Same-template pairs > 0.5 km apart (both located), against < 0.25 km.
- **Noise-window null and station-loss re-vote are as required.**
- **Families are connected components of accepted pairs only** (`ok & evmask`). The stored pair table (any station
  CC ≥ 0.8) contains every accepted pair.
- **Events use the post-fix magnitudes.** events.csv (11:41) postdates the RMS-ratio anchor fix in post.py (catalogue
  11:38).
- **hypoDD inputs.**
  - Pseudo picks are template window pick (w0 + 0.5) + the detection's sub-sample lag, relative to the detection's
    catalogue origin. event.sel uses the same origin, and dt.cc writes OTC = 0.0. The origin reference is consistent,
    so the earlier Mohanna-type trap does not occur.
  - dt.ct format (TT1 TT2 WGHT PHA) and dt.cc format (STA DT WGHT PHA, DT = t_i − t_j) are correct.
  - dt.cc weights are CC, as in run_cc_v2_main. The docstring says CC², so fix the docstring.
  - Collect keeps only each chunk's core hids, and the cores are disjoint slices of the x-sorted order, so no event is
    counted twice.
- **Elastic pool.**
  - `free_procs` = 48 − 1-min load − 2, clamped to 1..maxp. It is re-read for each batch, with a fresh Pool per batch
    and no nesting. Workers inherit OMP_NUM_THREADS=1 (checked in the running extract's environment).
  - It cannot run away: it is bounded by maxp, and our own workers raise the load it reads.
  - Because the 1-min load lags, the size oscillates (now 2 at load 44). That is harmless.
  - The hypoDD `run` stage starts one single-threaded process per chunk.

### Required changes

**Repeaters (cluster, validate and synth stages; no recomputation):**
- **R1. `vote_arr(strict=True)` is looser than the base rule, not stricter.**
  - It replaces the 50 % condition: 3 of 10 eligible stations at ≥ 0.90 is rejected by mf_90 but accepted by mf_90s
    (checked).
  - Fix: `ok = base & (nv >= 3) & (nel >= 4)`.
- **R2. Exclude secondary re-detections from family formation.**
  - The problem: 256 `secondary` and 80 `secondary_own` events are in events.csv, and the primary set does not exclude
    them. A re-detection 4-8 s after its parent has nearly the same waveform, so it pairs with the parent as a false
    "repeater".
  - Fix: add `~secondary & ~secondary_own` to `evmask`.
  - Also exclude pairs < 30 s apart from the primary components, keeping them in pairs_lt30s.csv for the visual check.
    Their windows overlap, so the CC measures one event twice.
- **R3. Prescreen recall reference.**
  - The problem: `overlap_old_pairs` takes every pair of members in each fixed_90 family. Families are transitive, so
    those pairs include members that were never directly accepted. A correct prescreen can then fall below 99 %.
  - Fix: use the directly accepted fixed_90 edges (the existing pairs_cc.parquet + votes, 28 stations).
  - Quote the ≥ 99 % target on the mf_90 recall of the random-sample check (validate ii). Give its n and a binomial
    lower bound.
- **R4. Synthetic recovery must re-test SNR.**
  - The problem: `stage_synth` scales event j down but keeps the original eligibility (SNR of the unscaled events). A
    scaled-down event would fail SNR ≥ 5 at many stations and stop voting.
  - Fix: recompute the S-window SNR of `al*y + nn` (and event i's) and apply SNR ≥ 5 before voting.
- **R5. Wording.** At 0.90, band B differs from fixed_90 in both directions: it recovers 83 % of the fixed_90 pairs on
  the same events and adds 28 % new pairs. State this alongside any comparison with the existing catalogue.

**Relocation (sci_fd_mf_hypodd.py):**
- **H1. dt.cc sign error (STOP until fixed).**
  - The problem: line 184 reads `dt = (tt_i − tt_j) − (lag + rj − ri)/SR`. It should be `− (lag + ri − rj)/SR`, or
    directly `dt = (w0i − w0j − lag)/SR`.
  - Synthetic test with known arrivals and non-grid pseudo picks (435 pairs): error 19.7 ms rms (max 46 ms) as written,
    against 0.36 ms with the sign fixed. At Vs 3.5 km/s, 20 ms is about 70 m, larger than the 10-20 m rupture radii
    the overlap test needs.
- **H2. Reject edge-peak lags in dt.cc.**
  - The problem: with ±0.5 s and pseudo picks from different templates (pick errors 0.1-0.3 s, plus up to 2 km of
    separation), true lags can lie outside the range. A peak at k = 0 or k = 2·ML is then not a measured lag, yet it can
    have CC ≥ 0.7.
  - Fix: drop dt.cc rows whose peak is at the edge, or widen the lag to ±1 s and drop the edges.
- **H3. Data volume against MAXDATA = 5,000,000.**
  - Estimate for the current set (43,689 events, 853 k neighbour pairs, 7 x-chunks of ≤ 7,000 core + halo ≤ 8,000):
    upper bounds of 6.9-8.3 M dt rows (ct + cc) in chunks 0-5.
  - hypoDD stops with "Increase MAXDATA" (getdata.f), but gfortran `stop` returns exit code 0. `stage_run` would log
    "exit 0", and `collect` silently skips chunks without hypoDD.reloc.
  - Fix:
    - count rows per chunk in `inputs`, and reduce CHUNK (e.g. 4,000) or the neighbours (30 → 15) if any chunk exceeds
      ~4.5 M;
    - in `run`/`collect`, fail loudly when hypoDD.stdout contains ">>>" or hypoDD.reloc is missing;
    - report the relocated fraction per chunk.
- **H4. Clustering parameters.**
  - The problem: hypoDD.inp from run_cc_v2_main has OBSCC 0 and OBSCT 8. Here dt.ct needs only ≥ 4 common pseudo
    picks from ≤ 13 stations, so many pairs never link. Clusters are formed from ct links only; cc links do not count.
  - With MAXCL = 200, a fragmented run can also stop with ">>> Increase MAXCL", again with exit code 0.
  - Fix: set OBSCC ≥ 4 (cc-linked clustering) or lower OBSCT to 4, and check the number of clusters in hypoDD.stdout.
- **H5. Missing picks for K-final winners.** About 0.7 % of events (winners added at K = 9.5) have no `_win` rows, so
  `stage_picks` gives them no picks and they cannot be relocated. Use the extras that post.py computes from the windows,
  or recompute them here.

### Optional
- **O1.** Report whether repeater families straddle hypoDD chunk boundaries. Halo events relocated in two chunks can
  differ, and the overlap test should use one chunk's solution per family (the chunk holding most members).
- **O2.** Store the per-trace fractional start offset in the extraction (PB +8.4 / +18.4 ms) and add it in dt.cc. This
  only matters at B935 on days with the 18.4-ms offset (~15 ms).
- **O3.** In `stage_cluster`, the "repeating (M ≥ 1)" label uses the family median magnitude. Use the user's wording:
  "repeating" only where dt.cc relocations overlap within rupture radii, or where all members have M ≥ 1.

## Final repeater + relocation review (2026-12-05)

Reviewed:
- code: `sci_fd_mf_repeaters.py` (topup_select, topup_merge, overlap, figure) and `sci_fd_mf_hypodd.py` (dtcc re-run,
  dtcc100, famreloc);
- outputs: repeaters/ (families_f100_90.csv, f100_votes_90.csv, events_families.csv, topup_compare.json),
  hypodd/ (dtcc.parquet, dtcc40.parquet, family_*_svd_f100.csv), rep100/pairs_cc.parquet, and the catalogue tables named
  in item 8.

Checks are in scripts/checks_2026-12-05_mfrepfinal.py (read-only, OMP 1, ≤ 4 processes). An independent re-vote from
rep100/pairs_cc.parquet reproduces 657 families, 6,081 events and 22,627 pairs exactly.

### Verdict: GO with changes

The 100-sps catalogue and the dt.cc merge are computed correctly. Three things must change in how the results are
presented:
- **Families.** Most of the jump to 657 comes from pairs voted on 2-3 eligible stations, and 238 of the families are
  swarm bursts, not repeating ruptures.
- **Overlap classes.** The "demonstrated overlap" class does not survive a 2× error scaling.
- **Skipped families.** The 4 largest families (28 % of family events) are unclassified.

### Findings per question

**1. Why 301 → 657 families: PB eligibility plus low-eligibility votes, not sharper CC and not new candidates.**
- **40-sps status of the 22,632 accepted f100_90 pairs:**

  | status at 40 sps | pairs |
  |---|---|
  | < 2 eligible band-B stations | 16,115 |
  | accepted in band B | 4,858 |
  | < 2 votes | 1,464 |
  | < 50 % votes | 35 |
  | not a candidate (|dM| > 0.5) | 119 |
  | prescreen-rejected | 41 |

  Band B lets only the 7 NC/BK stations vote. At 100 sps the PB boreholes vote at 1-12 Hz: 95 % of the ≥ 0.9 votes in
  accepted pairs are at the 13 MF stations, mostly PB. The 15 other base stations add almost nothing for these small
  events.
- **The eligibility profile differs completely from the existing catalogue:**

  | | 2-of-2 share | ≤ 3 eligible stations | median eligible |
  |---|---|---|---|
  | f100_90 | 18 % | 40 % | 4 |
  | existing fixed_90 | 0.1 % | 0.5 % | 12 |

  The rule is the same, but in practice it is far looser here, because MF events (median M ~ 1.2 in families) clear
  SNR ≥ 5 at only a few stations.
- **Strict variant** (≥ 3 votes, ≥ 4 eligible, plus the base rule): 486 families, 3,836 events, 11,764 pairs.
- **Top-up bias.** The 12,678 events are 42 % of the repeater set, and the share depends on magnitude:

  | M | share topped up |
  |---|---|
  | ≤ 0.6 | 5 % |
  | 0.6-1 | 22 % |
  | 1-1.5 | 73 % |
  | 1.5-2 | 90 % |

  - f100 families are therefore essentially an M ≥ 1 catalogue.
  - The top-up can make families **incomplete**: 9 % of members have a candidate partner outside the top-up with a
    40-sps S-window CC ≥ 0.8. It does not inflate them.
  - The inflation comes from the low-eligibility votes (above).

**2. Swarm bursts.** I classed families by recurrence:

| class | definition | families | events |
|---|---|---|---|
| burst | ≥ 50 % of members within 1 day of another member | 238 | 3,323 (55 %) |
| quasi-periodic | CV of intervals < 1, span ≥ 1 yr, ≥ 3 members | 87 | 584 |
| pair | 2 members | 206 | 412 |
| irregular / sparse | the rest | 126 | 1,762 |

- 22 families have a minimum recurrence < 60 s, and 179 have one < 1 h.
- 1,256 family events fall within 60 days after the M6.4.
- The Fortuna 2014 swarm accounts for 12 families and 706 events (family 124 alone: 540 events, 457 of them in 2014).
- The figure title already says "co-located event families". The overlap classes, however, are reported without this
  split; 12 of the 27 "demonstrated" families are bursts.

**3. Skipped families (> 195 members).** These are the four largest:

| family | events | period | x (km) | burst share |
|---|---|---|---|---|
| 14133 | 636 | 2022-26 | 1.0 | 0.78 |
| 124 | 540 | 2014 Fortuna swarm | 28.6 | 0.87 |
| 3168 | 272 | 2015-24 | 7.6 | 0.43, the most steady-rate |
| 14346 | 270 | 2022-26 | 18.6 | 0.63 |

Together they hold 1,718 of the 6,081 family events. A further 6 runs were not collected. Families with no relocated
accepted pair are unclassified too.

**4. Western box edge.**
- 73 families have median x < −10 km (459 events). That is 7.6 % of family events against 4.3 % of HIGH-tier events,
  an over-representation of 1.8×.
- They are dominated by template 274 (124 events; the steady western-edge source with the corrected anchor) and
  template 1 (69).
- Nothing clamps the locations (x = tx + dx). But 44 members lie outside the box (x < −15) by relative location, and 26
  stay outside after the HIGH-tier relocation.
- Every station is to the SE, so offshore x and y have a large azimuthal gap.
- This is a coverage/location limitation, not a code artefact. Report these families separately as "edge".

**5. dt.cc merge is correct.**
- 1,987,700 rows (539,606 at 100 sps). No duplicate (i, j, station, phase) rows; i < j everywhere.
- Weight = CC² at both rates.
- For the 520,367 keys measured at both rates, dt100 − dt40 has median 0.00 ms, robust SD 1.2 ms (P 1.4, S 1.05), and
  correlation 0.997. Only 0.5 % differ by more than 20 ms. Every station has a median within ±0.1 ms, so the sign
  convention and time base (100-Hz arrays starting at origin − 10 s) agree.
- Replace logic: a 100-sps row replaces the 40-sps row only when it survives its own CC, edge and outlier tests.
  Otherwise the 40-sps row stays. That is defensible, but document it.

**6. Overlap classes are not robust to the error scale.** Family counts at 3 MPa:

| errors | demonstrated | consistent | separated |
|---|---|---|---|
| 1× | 27 | 401 | 149 |
| 2× | 8 | 488 | 81 |
| 3× | 3 | 517 | 57 |

- Pairs at 1×: 396 / 4,234 / 3,489.
- Restricting to pairs ≥ 30 s apart changes nothing.
- Median separation 103 m; median 2σ error 69 m; median r1 + r2 (3 MPa) 50 m.
- 56 % of pairs have a 2σ error larger than r1 + r2, so the data cannot decide.
- SVD errors are formal (data noise only, no model error), so 1× is a lower bound.
- MF magnitudes are used as Mw. At M < 2, Mw is typically larger than ML/Md, so the radii are underestimated.
- Only "separated" (149 → 81 at 2×) is a positive result. "Consistent" is not evidence of overlap.

**7. Station loss for f100.**
- After 2023 only PB.B045, B046, B047 and B932 are eligible in ≥ 30 % of pairs.
- Re-voting the pre-2022 f100 pairs with that set keeps 71 % (6,075 of 8,513) and adds 541.
- This is better than the 54 % for band B, but any family rate across 2022 must carry it.

**8. Catalogue items after the fixes.**
- **M90 per regime (inside the footprint):** 0.55 (≥ 12 stations), 0.63 (10-11).
- **Mc (maximum curvature + 0.2):** 0.35-0.85 by tier and regime (HIGH, 10-11 stations: 0.85).
- **Template-group magnitudes are now consistent:** median 0.50 (ours), 0.50 (Mohanna), 0.57 (ComCat-only box events).
- **rates_poisson_2024_26.csv:**
  - pre-M6.4 groups are lower in 2024-26: Fortuna, interseismic, rupture zone (35 vs 60 at M ≥ 1, p 3e-4; 14 vs 29 at
    M ≥ 1.3, p 0.002) and east end;
  - the post-M6.4 groups are higher or not significant (interseismic post: 14 vs 4.5 at M ≥ 1; 4 vs 2.0 at M ≥ 1.3,
    p 0.15). The rewording I asked for earlier still applies.
- **M ≥ 2:**
  - quiet-year counts are now 1.1-1.5× ComCat's;
  - 81.5 % of our M ≥ 2 match a ComCat event;
  - none are from template 235.
  - At M ≥ 1.5 we have 2-3× ComCat. That fits ComCat being incomplete offshore at 1.5, but no direct test was made.
- **b-values are not robust.** For 2014-21, b is 1.02 at Mc 0.6 and 1.17 at Mc 1.0. The differences between periods
  (1.17 / 1.27 / 1.29 at Mc 1.0) are within that Mc sensitivity.

### Required changes
1. **Report the f100 families with their eligibility.** Give n_eligible and n_votes per pair, and the 2-of-2 share
   (18 %).
   - Show the strict variant (486 families / 3,836 events) next to the 657.
   - Say that the increase over the 40-sps catalogue comes from the PB boreholes voting at 1-12 Hz on few eligible
     stations, not from sharper CC.
   - Say the f100 catalogue is effectively M ≥ 1 (top-up selection), and that families may be incomplete (9 % of members
     have an untested high-CC partner).
2. **Split families by recurrence** before any "repeating" wording: burst / quasi-periodic / pair / irregular, with the
   definitions above.
   - Use "repeating" only for families that are not bursts and that pass the overlap test.
   - Treat the Fortuna 2014 and post-M6.4 burst families as co-located swarm activity.
3. **Overlap classes.**
   - Report the class counts at 1× and 2× the SVD errors (27/401/149 → 8/488/81).
   - Call "demonstrated" robust only if it holds at 2× (8 families). Present "consistent" as undetermined.
   - Add a radius sensitivity using an ML → Mw conversion for M < 2. With MF magnitudes taken as Mw, the radii are too
     small.
4. **Relocate the 4 skipped families or label them clearly as unclassified.** They hold 28 % of family events,
   including the Fortuna swarm.
   - Options: SVD on random member subsets of ≤ 190 (several draws, common anchor events) to get error-scaled
     separations; or LSQR for the whole family with jackknife or bootstrap errors.
   - Also list the 6 uncollected runs and the families with no relocated accepted pair as unclassified.
5. **Flag edge families** (median x < −12 km or any member at x < −15 km): 73 families with median x < −10 km. Report them
   separately, noting the azimuthal gap and template 274.
6. **Station loss.** Any family rate or recurrence comparison across 2022 must carry the re-vote retention: 71 % for f100,
   54 % for band B.
7. **Do not show b-values as a result yet.** First show b against Mc (with Shi-Bolt errors) or use b-positive.

### Optional
- `famreloc` classifies all accepted pairs inside a family, including the 3 pairs < 30 s apart and pairs with
  secondary events. Use the same pair filters as `topup_merge`. The effect is negligible.
- dtcc100: also drop the 40-sps row where the 100-sps measurement of the same key was attempted and rejected, or record
  that rejected row's flag. That makes the merge one-directional.
- The co-located-site de-duplication of the existing `votes()` (KPP/KPPB etc.) does not affect the MF stations, and the
  independent re-vote without it reproduces the counts exactly.

### Safe to show the user now
- **Main catalogue:** counts and tiers; null false rate; M90 per regime (0.55 / 0.63, inside the footprint); recovery
  against distance to the nearest template.
- **Template-group magnitudes** are consistent after the anchor fix.
- **M ≥ 2 counts:** 1.1-1.5× ComCat in quiet years, 81.5 % matched.
- **Rate tests (rates_poisson_2024_26.csv):**
  - lower in 2024-26 for the pre-M6.4 groups: Fortuna, interseismic, rupture zone, east end;
  - the post-M6.4 interseismic group is **not** below its pre-2022 level (higher at M ≥ 1, not significant at M ≥ 1.3).
- **Repeaters, as co-located families:** 657 families / 6,081 events (fixed_90 at 100 sps, MF set rules), together with:
  - the strict count (486 / 3,836);
  - the 2-of-2 share (18 %);
  - the burst / quasi-periodic / pair / irregular split (238 / 87 / 206 / 126);
  - 67 extend existing fixed_90 families, 590 are new;
  - the station-loss retention (71 %).
- **Overlap:** pair separations (median 103 m) against errors (median 2σ 69 m), and the class counts at 1× and 2×,
  worded as above.

### Not safe yet
- "Repeating" or "same-patch" statements: at most 8 families are robust at 2×.
- Any statement about the 4 skipped families.
- b-values.
- Family rate changes across 2022 without the station-loss correction.
- Edge-family locations.

## Final catalogues review (2026-12-05)

Reviewed:
- data/sci/ferndale_mf/final/ (README.md, counts.json and the CSVs);
- scripts/sci_fd_mf_final.py;
- `sci_fd_mf_hypodd.py` (famreloc with subset rounds and conversions; stats);
- the run-3 chunk directories and the family SVD runs on /data/wsd03;
- figures/ferndale_mf_repeaters.png.

Checks are in scripts/checks_2026-12-05_finalcats.py. The data were only read. The fixed-cutoff hypoDD test ran in the
session scratchpad, ≤ 4 processes, OMP 1.

### Verdict: GO for release with changes

Catalogues A and B can be released now, with the README fixes. Catalogue C can be released once the quasi-periodic
definition is fixed and the overlap results are presented as a range.

### 1. WRCC 3 trimming in sets 4-5

**Is it runaway? Yes.**
- hypoDD (weighting.f) recomputes the cutoff every iteration as WRCC × MAD of the residuals of **all** cc data at the
  current model. Each iteration fits the kept data better, the MAD shrinks, and more data are cut. The process settles
  only near the 50 % breakdown point.
- In the largest cluster of every chunk, the cc share falls from 100 % (iteration 12) to 82-88 % (iteration 13, the
  first cc-led iteration) and then to 56-69 % at the end.
- In 29 of 33 clusters (the three largest per chunk) the share was **still falling at the last iteration**: not
  converged.
- RMSCC falls from 4-6 ms at iteration 13 to 1 ms.
- The set-3 RMSCC (16-30 ms) is not a fair "before" value. In sets 1-3 the cc data carry weight 0.01, so they are not
  being fitted. The fair comparison is iteration 13.

**Does it bias the locations? Relative structure moves; repeater separations do not.**
- From iteration 13 to the final, relative locations (centroid removed) move by a median of 19 m (90th percentile
  47 m) over 53,736 events.
- From iteration 12 to the final: median 33 m.
- For 15,695 accepted repeater pairs inside one chunk cluster, the median separation is 127 m at iteration 13 and
  128 m at the final. The median ratio is 1.00, and 48 % of pairs end closer.
- So there is no systematic contraction of pair separations, but individual locations change by about the size of the
  rupture radii.

**The family SVD runs** use WRCC 6 / 4, not 3.
- Their cc share falls from 97 % at iteration 13 to a median of 79 % at the end (10th percentile 53 %), and is still
  falling in 89 % of runs.
- SVD errors scale with the residual variance of the kept data, so the trimming makes them smaller.

**Fixed absolute cutoff test.** I reran 40 random family SVD runs with WRCC = 0.010 s in sets 4-5.
- Median SVD error: 1.78× larger.
- Median separation: unchanged (ratio 0.95).
- The individual families are unstable: in about a third of them the separations or errors change by more than
  100 m, and in several by kilometres. These are ill-conditioned runs.
- So the formal errors depend on the trimming choice by about a factor of 2. **The 2× scenario is realistic, not
  pessimistic.**

**Recommendation.**
- Use an absolute cc cutoff in sets 4-5, about 3 × the iteration-13 robust spread: ~0.015 s in the chunk runs, set per
  family in the family runs. Report RMSCC over all cc data alongside the kept data.
- Until that is done, treat the 2× classes as the baseline. The README must not quote RMSCC 1-2 ms as a precision.

**Rerun cost.**
- Fault-wide: 11 chunks of 41-398 s, about 7 min wall in parallel.
- Families: median 1.4 s per run but a long tail (max 690 s). That is ~6-7 CPU-h for the 827 runs, ~20-30 min wall on
  ~20 free cores.
- Plus re-collecting the classes and re-running sci_fd_mf_final.py: under 1 h in all.

### 2. Episodes and rep_type

**The logic is correct.**
- Recomputing rep_type from the events file gives 0 mismatches.
- in_burst is exactly "episode size ≥ 2".
- Episode = members separated by ≤ 1 day.

**Edge cases.**
- 65 of the 86 "burst" families are two events within one day. They are doublets, not swarms. Label them
  burst-doublet, or require ≥ 3 events for "burst".
- 84 burst+repeater families are one burst episode plus isolated members (handled correctly).
- 35 burst+repeater families have only 2 episodes. Their episode recurrence is a single interval and the CV is NaN.

**Required: the quasi-periodic definition is vacuous at n = 3.**
- With 2 intervals, the population CV |a − b| / (a + b) is always < 1. So 27 of the 49 "quasi-periodic" repeaters
  (3 events, span ≥ 1 yr) pass automatically.
- The same holds for the 27 burst+repeater families with 3 episodes (episode CV < 1 in 27 of 27).
- Only 16 repeater families have ≥ 5 events, and only 1 of them has CV < 0.5.
- Fix: require ≥ 5 events (or episodes), use ddof = 1, and test the CV against a Poisson simulation for the same n.
  Otherwise call these "recurring", not "quasi-periodic".

### 3. Overlap conversions
- **Radii and classes are correct.** Recomputed radii match exactly. No pair is demonstrated or separated at 2× without
  also being so at 1×, so the 1× and 2× classes are consistent.
- **counts.json is missing the 1× counts** for MM2018 and R2016. The values are:

  | conversion | demonstrated (1×) | consistent | separated | unclassified |
  |---|---|---|---|---|
  | MM2018 | 111 | 274 | 56 | 45 |
  | R2016 | 81 | 294 | 66 | 45 |

  These are for the 486 strict families.
- **Magnitude range.** Pair magnitudes are M 0.57-2.77, inside the 0 < ML < 4 range of Ross et al. (2016) and below the
  ML 4.3 limit of MM2018.
- **Regional caveat.** Both relations are from other regions (San Jacinto / Anza; central-northern Apennines) and other
  magnitude types (SCSN ML; Italian ML), while ours are NCSN Md/ML. I did not verify the coefficients against the
  papers in this review.
- **The conversion choice dominates the result.**
  - The median r1 + r2 at 3 MPa is 51 m with M taken as Mw, 97 m with R2016 and 114 m with MM2018.
  - So "demonstrated at 2×" ranges from 6 to 47 to 69 families.
  - Present it as that range, and say that a regional ML/Md → Mw relation for northern California would be the right
    choice.
- **Multi-run pairs** (5,977 pairs in the subset rounds): their median spread across runs (40 m) is within their median
  2σ (84 m).

### 4. two_of_two_share
- In the strict families, every linking pair has ≥ 3 votes, so the share among strict pairs is 0 by construction.
- The column is computed over all accepted fixed_90 pairs among a family's members: median 0, mean 0.006; 39 families
  are above 0.
- As a measure of non-linking weak pairs, that is a legitimate descriptive number. But the README lists it next to
  `pairs` (strict pairs) as "share of pairs voted 2-of-2", which reads as if strict pairs were 2-of-2.
- Fix: rename it two_of_two_share_all_member_pairs, state that strict links are never 2-of-2, and keep the 18 % figure
  for the 657-family set.

### 5. window_overlap (1,062 of 3,836 events)
- The neighbour is usually small:
  - only 6 % have a neighbour ≥ 0.5 units larger;
  - only 5 % have a larger neighbour inside the long window (+2 .. +25 s).
- Contamination usually lowers CC (missed pairs) rather than creating false accepts, so the votes are not generally
  suspect.
- Distrust the ~5 % with a larger neighbour inside the CC window. Flag them (window_contaminated) and report families
  with and without them.
- 70 families consist entirely of window_overlap members. List them.

### 6. README accuracy

Correct against the files:
- A: 67,323 rows (32,500 / 29,605 / 5,218); 33,710 relocated; robust = HIGH only.
- B: 36,238 rows, unique hid.
- C: 486 / 3,836; rep types 253 / 147 / 86; edge 54; extends 67.
- Visual check: MEDIUM 66/78 = 85 %, LOW 15/26 = 58 %, injections 15/15, shifted-CC triggers 0/15.
- M90 0.55 / 0.63; recovery 98/94/86/73/40 %; 71 %, 52 %, 18 %.
- Column lists match the CSVs.

Fixes:
- **Null tests.**
  - The "19 test days … 0 HIGH vs 4,954 HIGH" figure is the dense pilot. It was at 9 × MAD, with HIGH evaluated without
    the location criterion. Say so.
  - Add the stronger production result: the shifted-CC null ran on **every** day (4,717 days). It gave 312 box-won
    detections at 9.5 × MAD, which is 0.07 per day, with 0 meeting the HIGH criteria (an upper bound), 154 MEDIUM
    (0.5 % of real MEDIUM) and 139 LOW (2.6 %).
  - Time-reversed templates ran only on the pilot days and on every 100th day.
- **post_mainshock_24h** in catalogue A is always False, since those events are excluded. Drop the column or say so.
- **Section B.**
  - Replace the RMSCC sentence with the item-1 description: the cutoff is progressive and not converged; give the cc
    share and the RMSCC at iteration 13.
  - The "isolated in chunk runs 11,087" count includes halo duplicates. Keep it, but explain it or drop it.
- **Section C.**
  - Fix the quasi-periodic definition (item 2).
  - State the 1× and 2× counts for all three conversions and present the overlap as a range (item 3).
  - Rename two_of_two_share (item 4).
  - Say that "burst" includes 65 two-event doublets.

### 7. Figure (figures/ferndale_mf_repeaters.png)

The figure is readable and mostly honest. The stars use the most conservative conversion (6 families), and the label
says so.

Changes:
- **The quasi-periodic red lines dominate**, although 27 of 49 are 3-event families that pass by construction. Recolour
  them after the fix in item 2.
- **Label the red vertical lines.** They are the M ≥ 5.5 events: 2014 M6.8, 2021 M6.2, 2022 M6.4, 2024 M7.0.
- **Add a note on station loss after 2022** and on the 2023-24 aftershock bursts in the lower panel.
- **"Repeating earthquake families" in the title** is acceptable with the README definition, but "co-located repeating
  families" is safer.

### Required changes
1. **Quasi-periodic.** Require ≥ 5 events (or episodes) and ddof = 1, or test against Poisson. Otherwise relabel as
   "recurring". This changes the C counts and the figure colours.
2. **Overlap reporting.**
   - Add the 1× counts for MM2018 and R2016 to counts.json.
   - Present "demonstrated at 2×" as the range 6 / 47 / 69 (M, R2016, MM2018), with the regional caveat on the
     conversions.
   - Treat 2× as the baseline (item 1).
3. **README fixes** from item 6: null tests (pilot vs production), section B trimming wording, post_mainshock_24h,
   two_of_two_share naming, burst doublets.
4. **Recommended before any same-patch claim:** rerun the chunk and family hypoDD runs with an absolute cc cutoff, as in
   item 1 (under 1 h), and re-derive the classes.

### Optional
- Flag `window_contaminated` (a larger neighbour inside the CC window, ~5 %) and list the 70 families made entirely of
  window_overlap members.
- Label two-event bursts as "doublet".
- Mark burst+repeater families with only 2 episodes (35) as having no episode recurrence statistic.

### Safe to show the user now
- **Catalogue A** (67,323 unflagged; robust HIGH 32,500).
  - Tiers and their definitions.
  - Production null rate (0.07 per day; 0 HIGH-criteria, 0.5 % MEDIUM, 2.6 % LOW).
  - Visual-check fractions.
  - M90 0.55 / 0.63 inside the footprint, and recovery against distance to the nearest template.
- **Catalogue B** (36,238 relocated) as relative locations.
  - Present RMSCC as "cc data trimmed to ~60 %", not as a precision.
  - Shift against run 2: median 5 m.
- **Catalogue C** as co-located repeating families: 486 strict families / 3,836 events.
  - Rep types: burst 86 (65 of them doublets), burst+repeater 147, repeater 253.
  - Episodes 2,494 (568 burst episodes).
  - Edge families 54; families extending existing ones 67.
  - Eligibility caveats; station-loss retention 71 %.
- **Overlap:** pair separations (median 133 m) against SVD 2σ (median 88 m), and the demonstrated-at-2× range 6-69
  across conversions, worded as undetermined for most families.

### Not safe yet
- The "quasi-periodic" subtype counts (49) and any recurrence-based slip estimate from them, until required change 1.
- "Same patch" for any single family, and any one demonstrated count.
- RMSCC 1-2 ms as a location precision.

## Final catalogues re-check (2026-12-05)

Reviewed:
- code: `sci_fd_mf_hypodd.py` (abscut, famabscut, _eval_run / rmsall), `sci_fd_mf_common.elastic_threads`, and the new
  `sci_fd_mf_final.py` tables (episodes, subtype, poisson_p, contaminated);
- run 4 on /data/wsd03 (hypodd/ and hypodd_run3/), and hypodd_fam/ against hypodd_fam_wrcc/;
- final/README.md, counts.json and the CSVs;
- figures/ferndale_mf_repeaters.png.

Checks are in scripts/checks_2026-12-05_finalcats2.py. The data were only read. The test reruns ran in the session
scratchpad, ≤ 4 processes, OMP 1.

### Release verdicts
- **A (earthquake catalogue): RELEASE.**
- **B (hypoDD relocations): RELEASE.** The dt.cc accident did no damage (item 2). The README states the trimming and the
  all-data residuals honestly.
- **C (repeater catalogue): RELEASE, with the overlap columns labelled provisional.**
  - Families, types and subtypes, recurrence and the Poisson test are correct.
  - The per-family overlap classes rest on SVD errors that are unstable at the single-family level (item 1). Ship them
    as provisional, or first run the empirical-error pass recommended below (~1 h).

### 1. Family cutoff and the SVD errors

**What the files show** (18,211 pairs present in both the WRCC 6/4 and the absolute-cutoff runs):
- Error ratio new/old: median 1.09 (IQR 0.94-1.54). Median 2σ: 88 m → 104 m.
- 23 % of pairs change separation by > 100 m.
- 20 % change separation by more than their **new** 2σ. Pure Gaussian error would give about 5 %.
- Class change at 2× (3 MPa): 14 % of pairs.

**The errors are set by the cutoff, not by the data.** Median per-pair error ratio by family cutoff:

| family cutoff | pairs | error ratio new/old |
|---|---|---|
| ≤ 8 ms | 12,271 (67 %) | 1.03 |
| 8-10 ms | 3,180 | 1.17 |
| 10-12 ms | 1,731 | 1.67 |
| 12-30 ms | 985 | 2.3 |

- Most family cutoffs (median 10.5 ms, 10th percentile 6.5 ms) are tighter than the robust spread of all cc data in the
  chunk runs (8.5-11 ms).
- That explains why the median ratio is only 1.09, against the 1.78 of my fixed 10-ms test. That test also measured
  errors over all events of a run, neighbours included, not member pairs.

**Floor and perturbation test.** I reran 30 random families twice: once with a 15-ms floor, and once with the
production cutoff × 1.1.
- **The 15-ms floor:** member-pair error ratio median 1.00, separations change by a median 2 m. So a floor does not
  change the result systematically.
- **But the per-family errors are unstable:** the ratio has p10 0.13 / p90 2.1 with the floor, and p10 0.21 / p90 2.8
  for a mere 10 % change of the cutoff. In 55 % of families the error changes by more than a factor of 1.5.
- **Separations are stable** to the same perturbation: median 5 m, p90 41 m.

**Conclusion.**
- Family separations are robust. Per-family formal SVD errors are not, and no single cutoff value fixes that.
- The 2× baseline is necessary, but at the single-family level it may still not be enough.

**Recommended single setting.**
- Family cutoff = max(3 × family spread, the cutoff of the family's chunk; 10-18 ms). Then no family is trimmed below
  the fault-wide data noise, and B and C use one consistent rule.
- Add an empirical error per pair: e = max(2σ_SVD, the spread of the separation over three runs at cutoff × 0.8 /
  × 1 / × 1.25). Classify at 2× with that.
- Cost:
  - the floor reruns are ~2/3 of the 821 runs, ~4-5 CPU-h;
  - two perturbation passes are ~13 CPU-h;
  - about 50-60 min wall on ~20 free cores in all, plus minutes to collect and rebuild the final tables.
- If this is not done, keep 3 / 13 / 15 (2×) as provisional, and state the 14 % class change and the error
  instability in the README.

### 2. dt.cc accident: no damage
- **Same data in both runs.** The run-3 and run-4 hypoDD logs read identical counts in all 11 chunks: cc P and S, ct P
  and S.
- **The files on disk match those counts exactly.** For example, chunk_01 has 56,194 / 207,355 / 164,651 / 538,924.
- **dt.cc is byte-identical to a regeneration.** I regenerated dt.cc in memory from hypodd/dtcc.parquet (unchanged
  since 19:24) with stage_inputs' writer. For chunks 00, 05 and 10 the md5 matches the files byte for byte.
- **Other inputs are identical between run 3 and run 4** (md5): dt.ct, event.sel, station.sel and core_hid.npy.
  core_hid matches chunks_of().
- **hypoDD.inp** differs between run 3 and run 4 only in the two set-4/5 lines (WRCC 3 → the absolute cutoff, e.g.
  0.0140 in chunk_00).
- **Run-4 relocated ids** are a subset of event.sel in every chunk.
- **Family runs:** in all 821, the input files match their log counts. Their inputs are hard links to the WRCC runs, and
  they were not affected.
- **The inputs are newer than the outputs** (by 5-11 min) because they were regenerated after the run. Only file times
  differ, not content.
- **Residual risk.** Run-3 and run-4 dt.cc now share one inode. Make the chunk and family input files read-only
  (chmod a-w) after they are created, so that a future write fails instead of truncating a shared file.

### 3. New code
- **abscut is correct.**
  - The cutoff = the run-3 iteration-14 logged cutoff (3 × MAD/0.6745 at the iteration-13 solution) = 3 × spread, giving
    10-18 ms.
  - The cutoff is first applied at iteration 13, against the catalogue-led model.
  - hypoDD resets the weights from the original data weights every iteration (weighting.f). So data rejected at
    iteration 13 come back once they fit; there is no permanent cold-start loss.
  - The logged cutoff has 1-ms resolution, which is fine.
- **famabscut is correct.** It uses spread = logged/6 (WRCC 6 in set 4). Runs that failed before are kept as markers
  so they still go to their subset runs. The spread estimate is the issue discussed in item 1.
- **_eval_run / rmsall are correct.**
  - It writes into a fresh eval/ directory and never opens a linked input for writing.
  - The OTC = s_i − s_j, and hypoDD subtracts OTC (getdata.f line 402), which is the right sign.
  - Origin times do not enter the cc residuals, so the 10-ms rounding of event.sel is harmless.
  - Results: RMS of all cc data 17-29 ms; median |res| 6-7 ms; 66-74 % within the cutoff.
- **elastic_threads is bounded by maxp.** free_procs does not count jobs still starting while the load average lags, so
  up to maxp hypoDD processes can run. With the default --procs 40 that is above the ~30 guideline. Pass --procs 30.
- **sci_fd_mf_final.py is correct.**
  - Quasi-periodic now needs ≥ 5 events (or episodes) with CV (ddof 1) < 1 over ≥ 1 yr; 3-4 events are "recurring".
  - poisson_p = P(CV_Poisson ≤ CV_obs) from 20,000 simulated exponential sets, so a small p means more regular.
  - Episode pairs are labelled "pair".
  - Optional: window_contaminated only looks after the origin (+2 .. +25 s). A larger event 0-15 s before the origin
    also puts coda in the window.

### 4. README and figure

**README matches the files:**
- A, B, C counts; B = 36,243 unique hids.
- Production null: 4,717 days, 312 detections, 0.07 per day.
- Trimming statistics and the all-data residual table.
- Overlap at 1× (8 / 30 / 41) and 2× (3 / 13 / 15).
- Subtypes: repeater pair 146 / irregular 55 / recurring 42 / quasi-periodic 10; burst+repeater episode subtypes 84 / 35 /
  20 / 8. Only 1 family has Poisson p < 0.05.
- window_contaminated 51; column lists.

**Add to the README:**
- The cutoff dependence of the family errors (error ratio 1.03 at ≤ 8 ms against 2.3 at ≥ 12 ms).
- The per-family error instability (item 1).
- "Provisional" on the overlap columns.

**Figure: honest and readable.**
- The title now says co-located.
- The M ≥ 5.5 lines are labelled, and there is a station-loss note.
- Quasi-periodic is limited to the 10 + 8 families that meet the definition.
- The stars carry the conversion caveat.
- Add "provisional" to the star legend.

### Required (before C's overlap columns are final)
1. Either run the recommended family setting with empirical pair errors (~1 h), or label the overlap columns and the
   3 / 13 / 15 counts "provisional", and add the item-1 numbers to the README.
2. Make the hypoDD input files read-only after they are created.
3. Use `--procs 30` for elastic_threads jobs.

### Safe to show the user now
- **A** in full (counts, tiers, null rates, visual check, completeness, recovery).
- **B** relocations, with the README statistics (cutoff 10-18 ms; all-data RMS 17-29 ms; shift against run 3: median
  9 m).
- **C:**
  - 486 families / 3,836 events, types and subtypes;
  - 10 quasi-periodic repeaters (1 more regular than random) and 8 episode-quasi-periodic families;
  - episodes, edge families, station-loss retention;
  - pair separations (median 155 m).
- **The overlap counts only as a provisional range:** 3-15 families demonstrated at 2×, most undetermined.

### Not safe
- Same-patch overlap for any single family.
- Any per-family error bar from the SVD runs.

## Empirical-error overlap review (2026-12-06)

Reviewed:
- code: stage famemp, `_family_pairs`, `_lock_inputs` and `_write_run` (sci_fd_mf_hypodd.py); lazy
  `elastic_threads` (sci_fd_mf_common.py); the overlap part of sci_fd_mf_final.py;
- outputs: hypodd/family_*_emp_f100.csv and famemp_cutoffs.csv, final/ (counts.json, README, family CSVs), and
  figures/ferndale_mf_repeaters.png;
- the run directories hypodd_famemp/s080, s100 and s125.

Checks are in scripts/checks_2026-12-06_famemp.py (≤ 8 processes, OMP 1, reruns only in the session scratchpad).

### Verdict: fix needed (small, no new hypoDD runs)

The runs and the bookkeeping are correct. The released "demonstrated" counts 4 / 22 / 26 are not, as a conservative
statement. The empirical term catches the variability of the **separation** across cutoffs, but not the variability
of **σ_SVD**, and σ_SVD is what drives the change.

### 1. Why "demonstrated" went up although e ≥ 2σ_SVD

**At the pair level the new test is stricter.**

| conversion | demonstrated pairs before → after | became demonstrated | stopped |
|---|---|---|---|
| M | 34 → 23 | 11 | 22 |
| R2016 | 421 → 288 | 124 | 257 |
| MM2018 | 776 → 520 | 210 | 466 |

- The old classes used 2 × (2σ) from the earlier absolute-cutoff runs. The new ones use 2 × max(2σ, spread) from new
  runs at c0 × 0.8 / 1 / 1.25.
- c0 is higher: median 13.0 ms against 10.5 ms. The chunk floor raised it in 63 % of runs.

**What the pairs that became demonstrated look like:**
- Their separation is unchanged (median 31 → 30 m for M).
- Their 2σ_SVD collapsed from 144 m to 26 m: the s100 run of the new cutoff happens to give a much smaller formal error.
- The cutoff spread does not catch this, because the separations are stable. Spread exceeds 2σ in only 9.7 % of pairs.

**The family counts rise through the majority vote.**
- In R2016, 11 families moved consistent → demonstrated while 2 moved demonstrated → consistent.
- With the new runs' σ and the OLD rule (4σ), the pair counts are nearly the same (24 / 292 / 531). So the
  difference comes from the runs (their σ), not from the e definition.

**Is it legitimate?** Only as "demonstrated with the x1-run σ".
- σ_SVD changes by more than a factor of 2 between the three cutoffs in 28 % of pairs, the instability found in the
  re-check.
- A conservative classification should take σ as the maximum over the three cutoff runs. That gives:

  | σ used | M | R2016 | MM2018 | pairs (M / R2016 / MM2018) |
  |---|---|---|---|---|
  | x1 run, as released (strict / all 657) | 4 / 4 | 22 / 24 | 26 / 32 | 23 / 288 / 520 |
  | max over the 3 cutoffs (strict / all 657) | 1 / 1 | 9 / 8 | 8 / 11 | 8 / 130 / 245 |
  | max over the 3 cutoffs and the earlier absolute-cutoff run (strict) | 1 | 7 | 6 | — |

  My recomputation reproduces the released numbers exactly, so the code is correct.
- Fix: e = max(2 · max(σ080, σ100, σ125), spread). This needs only re-collecting from the existing runs and rebuilding
  the final tables, minutes and no hypoDD.

### 2. Which separation and σ are used
- The separation and σ_SVD both come from the **s100 (× 1) runs**: the median over the runs holding both events (subset
  rounds for large families).
- The spread is the range of the per-cutoff median separations. For 81 pairs only 2 cutoffs exist; for 16 pairs only 1,
  so the spread is NaN and e = 2σ.
- The s080 and s125 σ values are never used. That is the gap described in item 1.

### 3. Unclassified families
- 34 strict families are unclassified now, against 33 before; 31 are the same.
- They are small (n = 2-5). Every one of them has accepted pairs, but in no run were both events relocated with finite
  SVD errors (isolated, or *** overflowed fields).
- The set is stable apart from 3 families that move between unclassified and consistent. That is expected for 2-member
  families at the edge of linkage.
- The 657-family set has 56 (was 55).

### 4. Do the files agree? Yes.
- **counts.json and the strict-family CSV:**

  | conversion | demonstrated | consistent | separated | unclassified |
  |---|---|---|---|---|
  | M | 4 | 421 | 27 | 34 |
  | R2016 | 22 | 413 | 17 | 34 |
  | MM2018 | 26 | 412 | 14 | 34 |

- **The 657-family CSV and family_overlap_class_counts_emp_f100.csv:** demonstrated 4 / 24 / 32, unclassified 56.
- **The README** lists the same numbers. It keeps the SVD-only 3 / 13 / 15 clearly labelled provisional and for
  reference.
- **The figure legend** says 4 / 22 / 26, and 4 gold stars are drawn.
- All of these change with the fix in item 1.

### 5. Effect on the released catalogues beyond the overlap columns: none
- A, B and the events file are byte-size identical to the previous release (17,308,452 / 6,909,834 / 752,464 bytes).
- counts.json has the same A, B and C counts (486 / 3,836, types, subtypes, episodes, edge 54, extends 67,
  window_contaminated 51).
- Only the family CSVs (new overlap columns, *_svd_only kept), the README overlap section and the figure stars changed.

### 6. Runs and the helper runner
- **All 2,463 runs finished** with hypoDD.reloc ("Program hypoDD finished"). Inputs are hard links to the WRCC runs and
  are read-only (`_lock_inputs`).
- **The two runners could in principle collide.** The helper takes only runs with no hypoDD.stdout, smallest first, and
  stops while ≥ 80 unstarted runs remain. The main runner's `_run` skips only *finished* runs, so it could in principle
  restart a run the helper is still executing.
  - In practice the helper's runs are the smallest (seconds), and the 80-run buffer separates the two fronts.
  - Determinism check: see the rerun result below. Make `_run` skip runs whose hypoDD.stdout exists and is newer than a
    few minutes, or take a lock file per run directory, before using two runners again.
- **Rerun result: no damage.** 80 run directories were rerun in the scratchpad from copies of their inputs: 60 random
  runs from the smallest 90 % (the helper's domain) and 20 near the point where the two runners met. All 80
  hypoDD.reloc files are byte-identical to the released ones. No run was corrupted by a double run, and the runs are
  deterministic. All 300 sampled run directories have read-only dt.cc.

### Required fix
- Classify with σ = max(σ080, σ100, σ125): e = max(2 σ_max, spread).
- Re-collect from the existing runs and rebuild counts.json, the README overlap section, the family CSVs and the figure
  stars. This takes minutes, with no new hypoDD runs.
- Expected result at 3 MPa, 2 × e, demonstrated families:

  | | M as Mw | R2016 | MM2018 |
  |---|---|---|---|
  | strict (486) | 1 | 9 | 8 |
  | all 657 | 1 | 8 | 11 |
  | pairs | 8 | 130 | 245 |

- State in the README that the x1-run σ gives 4 / 22 / 26 and that σ varies by more than 2× across the cutoffs in
  28 % of pairs.

### Optional
- Lock or skip running directories in `_run` before using two runners again.

### Numbers to quote (after the fix)
- **Repeater families:** 486 strict families / 3,836 events (657 / 6,081 in the full fixed_90 set); unchanged.
- **Same-patch overlap at 3 MPa, conservative empirical errors:** demonstrated in 1 (M as Mw) / 9 (R2016) / 8
  (MM2018) of the 486 families. Most families remain undetermined (consistent ~420). 34 are unclassified.
- **Pair-level:** median separation 146 m; median 2σ_SVD (x1) 118 m; σ varies by more than 2× across cutoffs in 28 %
  of pairs.

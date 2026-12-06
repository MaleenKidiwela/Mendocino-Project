# Plan review: fault-wide template-matching catalogue, Ferndale fault 2014-2026 (independent Fable review, 2026-12-03)

Reviewed: plans/ferndale_fault_mf_plan.md, against scripts/sci_fortuna_tremor_{mf,download,common}.py,
plans/fortuna_tremor_lfe_vlfe_code_review.md, the relocation runs (run_cc_v2_main, run_combined_cc_v4_w03_d400_600),
data/stations/*, the Mohanna and Liu Zenodo catalogues, and NOTES.md (MF, swarm onset, eq_above, silent period).
Only small read-only checks were run (lfe env, -I, OMP 1). There were no downloads and nothing was changed.

## Verdict: GO with changes
The plan is feasible and builds on reviewed code. Five things must change before production:
- **Compute plan.** The GPU is optional; the estimate below shows CPU alone is enough.
- **Station set.** The "fixed" set is not fixed as written; it has gaps and instrument changes over 2014-2026.
- **Template bias.** Template selection is biased toward 2022-23, and the benchmarks are circular.
- **Magnitudes.** The amplitude-ratio magnitude is biased by noise.
- **Contamination.** The plan does nothing about detections from events just outside the box.

## Quick facts checked
- **CPU cost.** The 2014 swarm scan (546 days × 63 templates × ~26 channels, 20 sps, 6 workers) took 93 min, about
  1 core-s per template-day (~40 ms per channel-template-day).
  - Plan as written: 300 templates × ~35 channels × 2 windows (P, S) × ~4,700 days ≈ 1,000 core-h.
  - That is about 3.5 days on 12 workers, and about 7 days with the 3-12 Hz pass added.
  - The GPU is useful but not required.
- **GPU.** The RTX 3090 is idle now (1 MiB used), and the machine's load is ~13 on 48 cores.
  - The existing env `~/anaconda3/envs/lfegpu` already has cupy-cuda12x 14.2 (driver CUDA 12.4), but no obspy.
  - A new env is not needed.
- **Download rate.** The 2014 NCEDC download did 4,914 station-days in 63 min with 6 workers (0.77 s per station-day).
  - ~8 NC/BK stations × 4,700 days ≈ 38k station-days, about 8-10 h.
  - At 40 sps the archive is ~11 MB per day for a 3-component station (d40/NC.KCT: 6.0 GB for 546 days).
  - The full fixed set at 40 sps comes to about 250-350 GB, which fits in /data/wsd03 (1.5 TB free).
  - /data/wsd02 is 96 % full: do not write there.
- **Data already on disk.**
  - fortuna2014 d40, 2013-09 .. 2015-02, 9 NC/BK stations (35 GB).
  - MTJ_20Hz: PB B045/46/47/49/932/934/935 for 2014-2026; NC.KMPB/KMR only from 2016-04; BK.* only from 2019+.
  - B933 is effectively missing in 2023-24 (0 and 14 days). B047 has only 88 days in 2026.
- **PB sample rate.** PB boreholes are **natively 100 sps** (IRIS metadata, EH1/EH2/EHZ). The "PB 20 sps" limit is only a
  property of our local archive, not of the stations.
- **Station gaps and changes (NCEDC metadata).**

  | station | change |
  |---|---|
  | KSM | loc 02 ends 2020-11-05; loc 03 starts 2023-01-13. The gap covers the M6.4 |
  | KCS | ends 2020-11-05 (KCSB, a different site, from 2024-09) |
  | KCR | loc 02 → 03, gap 2020-09-23 .. 11-05 |
  | KCO | 2-day gap in 2016-09 |
  | KMPB | ends 2026-07-01 |
  | KMR | STS-2 → Trillium 2025-09-17, → posthole 2026-03-12 |
  | KCT | sensor swapped 2025-09-15 |
  | KHBB | sensor swapped 2022-08-09 |
  | KHMB | new epoch 2026-01-15 |
  | JCC | HH 100 sps throughout |

  NOTES also records gain problems at B933 (2016.5-2021) and B046 (2018.5-2021).
- **Geometry.** Every long-running station is on land, south or east of the fault. In fault coordinates all of them have
  y < -17 km, and the offshore segment (x < 10) has a large azimuthal gap.
- **Template pool.**
  - run_cc_v2_main has 1,162 events, all M ≥ 1.5 (not 1.2). By year: 2014 124, 2015-21 40-85 per year, 2022 323,
    2023 160, 2024-26 39-84.
  - The combined run has 4,192 events, of which 3,038 are Mohanna events, all from Dec 2022 - Jan 2023.
- **Benchmarks inside the box.**

  | catalogue | window | events in box |
  |---|---|---|
  | Mohanna Ferndale | 2022-12-20 .. 2023-01 | 5,492 |
  | Mohanna "Dec 2024" (the Mendocino set) | Dec 2024 | 53 |
  | Liu S1 | 2024-11-06 .. 2025-01-04 | 332 (median M 0.3) |

- **Lessons from earlier work.**
  - The PB-only MF in eq_above gave 4-7× more detections than G-R allows, so it was mostly false.
  - The MF onset re-check found weak day-boundary artefacts (week of 2013-09-09).
  - Single-event RMS amplitudes are noise-biased (NOTES, 2026-11-21). Use projection amplitudes instead.

## Required changes (numbered)
1. **Compute plan.**
   - Make CPU the reference: the reviewed scan_day code with the fixed dedupe, 12-16 workers. The GPU is an accelerator.
   - If the GPU is used:
     - use the existing `lfegpu` env. Read the data in `lfe`, or add obspy to lfegpu; never install into lfe;
     - port only the correlation and normalisation;
     - show that the CPU and GPU produce the same detections on 5 test days (same times, |Δcc| < 1e-3) before using it.
   - Do not adopt Liu's GPU-M&L code. It would be a second unreviewed pipeline.
   - Check `nvidia-smi` and the load before each run.
2. **Data.**
   - Keep the decimated 40-sps NC/BK day files on /data/wsd03; do not stream and delete. Template rebuilds, rescans after
     review and relocation all need the data again, and the volume is only ~300 GB.
   - Reuse the 2013-2015 d40 files.
   - Use **one** decimation chain for each station over all years. Do not mix MTJ_20Hz-decimated KMPB/KMR (2016+) with
     our FIR (2014-15) for the same station, or the waveforms change between epochs. Either:
     - re-derive 20 sps from d40 for every NC/BK station; or
     - check that the MTJ_20Hz filter equals ours and document it.
   - Correct the plan text: PB is 100 sps at the source.
   - Primary scan: a single common band, 2-8 Hz at 20 sps, on all fixed stations (validated in 2014).
   - The 3-12 Hz pass is secondary and runs only on 40-sps stations. Never mix bands inside one network-mean CC.
   - If a higher band on PB is wanted, first test that EarthScope serves PB at 100 sps (one day).
3. **Define the fixed set explicitly, with epochs.**
   - Fix the set in a table before scanning.
   - Proposed:
     - surface: KCT, KHMB, JCC, KMPB (to 2026-07), KMR, KCO, KCR (02 → 03);
     - boreholes: B045, B046, B047, B049, B932, B934 (77 km; optional), B935;
     - B933 dropped;
     - KSM and KCS excluded (gaps around the M6.4).
     - KHBB: include only after an epoch check (it is not in the reloc station set).
   - For every sensor or location change (KCR 2020-11, KHBB 2022-08, KCT 2025-09, KMR 2025-09 and 2026-03, KHMB 2026-01):
     check polarity and waveform continuity. Take the per-channel CC of detections of one template from 60 days before and
     60 days after the change, and drop or split any channel whose median CC steps by > 0.1.
   - Write a daily availability matrix (fixed-set channels present).
   - Restrict completeness and rate statements to days with ≥ N of the fixed stations, choosing N before looking at rates.
4. **Template selection: control bias and state coverage.**
   - **Time balance.** 2022-23 dominates the pool (483 of 1,162 ours; all 3,038 Mohanna events). Within each spatial cell,
     choose the template by SNR from a *fixed* number of epochs, at least one before the M6.4 when one exists, and record
     each template's epoch.
   - **Same answer for both template groups.** Any rate change across the M6.4 or the Fortuna swarm must be shown to hold
     separately for pre-built and post-built templates.
   - **Pre-scan similarity.** Compute the inter-template CC before scanning. Merge near-duplicates (mean CC > 0.8) so
     dense clusters do not get more chances.
   - **Coverage.** Matched filtering finds events only within ~1-2 km of a template. Make a template-footprint map, and
     state that areas with no catalogued event cannot gain detections. This matters for the parked "new vs reactivated
     patches" idea: the catalogue cannot test it outside the footprint.
   - **Template days.** Cut templates from days without large overlapping events; for 2022-12-20/21 aftershocks, require
     no other ComCat event within ±30 s.
   - **Magnitude cut.** Ours are already M ≥ 1.5. For Mohanna events, require SNR ≥ 3 at ≥ 5 fixed stations at 20 sps
     rather than a magnitude cut, because their magnitudes are on another scale.
5. **Guard templates and labels for events outside the box.**
   - The box borders the Mendocino Fault Zone, Petrolia (M6.2 2021-12-20) and the M7.0 sequence (2024-12-05).
   - Add ~50-100 guard templates just outside the box: MFZ, Cape Mendocino, offshore Gorda, Petrolia. Dedupe across all
     templates, then drop detections won by a guard template.
   - Also label any detection within ±5 s of a ComCat event outside the box.
   - Flag (do not count) detections whose relative location lies > 3 km from their template.
6. **Threshold and false detections.**
   - Keep 9 × daily MAD and ≥ 4 stations with CC ≥ 0.3.
   - Also require ≥ 2 non-PB stations among those ≥ 4 (eq_above lesson).
   - Pad each day by ≥ 60 s from the neighbouring days, then dedupe across day boundaries after concatenation. The current
     dedupe works per day only.
   - Save each template's daily MAD. Aftershock days raise the MAD (lower completeness), so the threshold time series is
     part of the completeness record.
   - **Measure false detections empirically:**
     - Primary: circularly shift each channel's CC trace by an independent random 30-300 s before stacking. This keeps the
       per-channel statistics and destroys moveout.
     - Secondary: time-reversed templates.
     - Run both on ≥ 40 days stratified by year, storm days, aftershock days (2022-12-21..31, 2024-12-06..15) and quiet days.
     - Report false detections per day per year.
     - Treat time-reversed **data** as weak: the earthquakes are still in it.
   - Compare yearly counts with the G-R expectation from ComCat inside the box. Counts far above it (as in eq_above) mean
     a false-detection problem.
7. **Magnitude.**
   - Do not use the window-RMS ratio of sci_fortuna_tremor_mf (pre[cid][2]). It includes noise, so small events get
     magnitudes that are too high near threshold, which distorts completeness and b.
   - Use the least-squares projection amplitude per channel: a = (d·t)/(t·t), which equals cc · σ_d / σ_t. Take the
     median log10 a over channels.
   - Calibrate M = M_tpl + c·log10(a) by fitting c on detections of catalogued, non-template events. Do not assume c = 1.
   - Use one magnitude scale: NCSN Md/ML for ours. Map Mohanna template magnitudes onto it, or exclude them from the
     magnitude anchor.
   - Apply station-epoch amplitude terms for the sensor changes in change 3.
8. **Relative location.**
   - Use separate P (Z) and S (horizontals; Z on EH-only stations) windows, with parabolic sub-sample lags. The 2014 code
     uses a single 10-s P+S window, which mixes the phases.
   - The linearised single-template inversion is valid only within ~1-2 km. Report its formal error and the azimuthal gap:
     offshore (x < 10) is poorly constrained because every station is SE.
   - For the final catalogue: compute dt.cc (detection-template and detection-detection) and relocate with
     GrowClust/hypoDD, using the run_cc_v2_main velocity model with the existing relocations as anchors.
   - The gradient method is for QC and the first look.
9. **Validation design.**
   - **(a) Non-circular recall.**
     - Exclude self-detections of template events.
     - Report recall per year and per magnitude bin for catalogued events that are **not** templates.
     - For Mohanna, run a leave-window-out check: with every Mohanna-derived template removed, report recall of Mohanna
       events in Dec 2022 - Jan 2023 (5,492 in the box).
     - Liu S1 has only 332 in-box events (median M 0.3), and Mohanna Dec 2024 only 53. Quote those two as small checks.
     - Matching rule: |Δt| ≤ 2 s and location within 5 km.
   - **(b) Injections.**
     - Inject a *different* event, not the template itself: a held-out catalogued event near the template, scaled down.
       Injecting the template is a perfect match and overstates recall.
     - Use ≥ 10 days per year, stratified by noise (quiet, storm, aftershock), on the fixed set.
     - Completeness per year comes from this recovery curve, cross-checked with the magnitude-frequency Mc.
   - **(c) Regression check.** Rerun 2013-11 .. 2014-04 with the new pipeline. It must reproduce the reviewed Fortuna
     swarm-location weekly counts (31 / 51 / 164 / 92 / 80, then 212 in the first March week) and the onset of ~2014-01-27.
     Explain any difference.
   - **(d) Visual check.** Do a blind visual check of ~100 new detections stratified by year and ratio, mixed with ~15
     injections and ~15 shifted-CC false triggers. Report the fraction judged real.
10. **Pilot before production.**
    - Run the full chain on ~15 days: 2014-02-14, 2016-xx quiet, 2019-xx storm, 2021-12-20, 2022-12-20/21/28, 2024-12-05/06,
      2025 quiet, plus one day on each side of each sensor change.
    - Show the user the detections, record sections and false-trigger rate before the 4,700-day run (review rule).
    - Make the production run resumable per day, log each day, and record MAD and available channels per day.
11. **Flag hard windows.**
    - The first ~24 h after the M6.4 (2022-12-20 10:34 UTC): clipping and overlapping waves.
    - Teleseism and large-regional windows (reuse the 2014 masks).
    - Days with < N fixed stations.
    - These count as "flagged" and stay out of rate and completeness statements.
12. **Bookkeeping.**
    - Templates (event id, epoch, cell, channels, window SNR, group, guard yes/no), detections and per-day QC go to
      data/sci/ferndale_mf/.
    - Waveform windows stay on /data/wsd03, never in the repo.
    - Before any rate figure, write down which statements the catalogue can and cannot support: footprint, completeness
      per year, and the time balance of the templates.

## Optional (not required)
- Reversed-polarity scan: only if reverse slip is a question.
- All-station second pass (BK 2019+, 5E/7D): flag it separately as the plan says, and never mix it into rate or
  completeness.

## Amendment 1 review (2026-12-04; plans/ferndale_fault_mf_plan_amend1.md)
Checked against data/sci/ferndale_mf/: pilot_summary, pilot_injections, bench_mohanna_leaveout, regress_fortuna_weekly,
prod_daily_qc and station_changes, plus dedupe_fast in sci_fd_mf_scan.py.

**Verdict: GO with the changes below.** Densifying the templates is the right response to what the pilot showed:
- recovery is 97 % within 0.5 km of a template;
- recovery is nearly flat with magnitude (0.19-0.59 for M -0.5 .. 2.5), so distance to the nearest template limits
  recovery, not amplitude;
- Mohanna recall is 30 % without Mohanna templates and 49 % with them.

The quality tiers and the threshold rule are fixed in advance, which is good. The new dedupe is O(n log n), so 2,000
templates are fine. A GPU time of ~35-45 h is realistic.

Required:
- **A1. Decide how to handle the station loss in 2025-26 before results.**
  - The fixed set shrinks from 13 stations (2014-2021) to 11 (2022-25), then 7-9 from 2025-09:
    - KCT and KCO are already absent on 2025-06-10;
    - KCT, KCO, KCR, KHMB and KMR come and go after the 2025-09 sensor swaps;
    - the daily MAD rises from 0.016 to 0.021.
  - Every pilot day after 2025-09 has 0 unflagged fault detections. Without a fix, the consistent catalogue ends around
    mid-2025.
  - Fix:
    - Do not drop a channel because of a sensor or orientation change alone. Normalised CC is gain-free, and an 8°
      rotation (KCT) barely changes it.
    - Apply the CC-continuity test from change 3, and keep the channels that pass. Amplitudes get station-epoch terms.
    - Then plot n_sta per day for 2014-2026 from the availability matrix.
    - State the span over which completeness is consistent, and give it its own completeness estimate (injections) for
      each station-count regime.
- **A2. Measure the false rate of the dense set before production, not on the first 60 production days.**
  - About 4× more templates means about 4× more chances of a false match.
  - Measure the shifted-CC and time-reversed-template rates on the 19 pilot days with the dense set (step 5).
  - Set the final threshold by the rule from that.
  - If the rate is checked again during production, the final threshold must be applied **to all days afterwards** from the
    saved ≥ 6 × MAD candidates, never from day 60 onward only.
  - Report the false fraction on aftershock days separately. In the pilot, reversed templates gave 59 and 19 in-box
    detections on 2022-12-20/21 against 1,755 and 1,883.
- **A3. Size the candidate store.**
  - Dedupe the ≥ 6 × MAD candidates across templates per day before writing (best per ±3 s, keeping the top-3 template
    ids and ratios).
  - Check the size on the aftershock pilot days first. At 2,000 templates the rows grow roughly in proportion.
- **A4. Fix the success criteria for re-validation now.**
  - **Fortuna regression.** Today new_rule and rule_2014 are close (Feb 10: 29 vs 39; Mar 3: 43 vs 48). The new pipeline
    roughly matches the old scan's ratio ≥ 3 counts, so the weak old detections are what is missing. Fix in advance:
    - match old detections one by one (±2 s);
    - report recall by old ratio class (1-2, 2-3, ≥ 3);
    - state the target, for example ≥ 70 % of the old ratio ≥ 2 detections, with the onset week unchanged;
    - list the missed ones by template and stations.
  - **Recovery vs distance.** Report it in bins of 0-0.25, 0.25-0.5, 0.5-1 and 1-2 km. With 0.5-1 km spacing, many events
    still fall 0.35-0.7 km from the nearest template.
  - **Footprint.** Add the predicted fraction of seismogenic fault area (cells with any catalogued event) that lies within
    0.5 km of a template.
- **A5. Keep the Mohanna benchmark non-circular.**
  - Densifying in 2022-23 cells will mostly add Mohanna-derived templates.
  - Rerun the leave-out benchmark with the dense set minus every Mohanna-derived template. Quote that recall, and quote the
    all-template recall only as a self-consistency check.
- **A6. State the footprint limit.**
  - Fine cells exist only where events were catalogued, so the footprint is still the old seismicity's.
  - Keep the per-group check: any rate change across the M6.4 must hold for the pre-M6.4 and the post-M6.4 template groups
    separately.

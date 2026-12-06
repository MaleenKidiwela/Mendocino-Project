# Review: plans/ferndale_mf_repeaters_plan.md (2026-12-05)

Verdict: **GO with changes.** The approach is sound, but the claim "same rule as fixed_90, no new download" does not hold as
written. The saved windows are not at the sample rate the rule needs, and the pruning and nulls need replacing.
Check script: scripts/checks_2026-12-05_reppland.py (1 CPU, read-only).

## What the checks found
- Primary set (fault, unflagged, HIGH + MEDIUM): 62,390 events. Median M_MF is 0.3 and the interquartile range is
  -0.04 to 0.69. The existing catalogue starts at M >= 1.5. 27 % have no relative location (loc_ok False).
- **Sample rates of the saved "raw" windows**: NC/BK are 40 sps, because sci_fd_mf_download resampled 100 -> 40 sps. PB
  boreholes (6 of 13 stations) are 20 sps (from the MTJ_20Hz archive). The existing catalogue used 100-sps waveforms at
  every station, PB included (checked in wf56). A 1-12 Hz CC and SNR cannot be computed at PB (Nyquist 10 Hz). At 40 sps,
  12 Hz is usable.
- The existing code differs from the plan text in three ways. (a) Window: P - max(1, 0.03 r) .. S + max(5, 0.08 r), with
  Furlong 3-D P/S times from event i's location, not template picks. (b) Candidate pairs also need |dz| <= 5 km. (c) The
  fixed set is the 28 'base 2008-now' stations. The MF set has 13, so the station-voting part of the rule changes.
- Overlap with the existing catalogue: cat_id carries an 'nc' prefix, which must be stripped before matching to EventID.
  931 primary events have a cat_id. 290 of them are in fixed_90 families (113 families, almost all HIGH). That is enough
  for an agreement check, but only at M >= 1.5.
- Pair counts under the full rule (<= 5 km horizontal, |dz| <= 5, |dM| <= 0.5): 134 M pairs. The plan's first pass
  keeps 68 M. 76 M pairs come from 2022-2023 and 19 M from 2014.
  - Both events located, 3-D separation <= 1 km: 10.5 M pairs.
  - Pairs with an unlocated event: 66 M.
- Cross-template positions depend on the template catalogue: ours, mohanna_reloc, comcat, comcat_box. ComCat absolute
  errors are about 1-2 km.
  - Within existing fixed_90 families, the median NCEDC horizontal separation is 1.8 km, and 45 % of pairs are more than
    2 km apart. Those are catalogue errors, not true separations.
  - So a 1-2 km location pre-cut across catalogues **will miss repeaters**.
  - The second pass (meancc >= 0.7 to the same template) only catches same-template pairs. Repeaters that two different
    templates detected are lost.
- Short intervals: 536 candidate pairs are < 10 s apart and 6,724 are < 120 s apart.
- Post-mainshock 24 h: all 7,522 such events are `flagged`, so the plan's primary set excludes them. This contradicts
  "kept but flagged".
- Station availability (fraction of primary events with a CC value):
  - KCO: 0 from 2023.
  - JCC: 0.2-0.5 in 2022-23.
  - KMPB: 0.42 in 2023.
  - KCT: 0.24 in 2025.
  - KCR is a single vertical EHZ channel.

## Required changes
1. **Band and sample rate.** Choose and state one option.
   - (a) Use one common band that every station supports, e.g. 1-8 Hz for CC and SNR on all 13 stations. PB EH data are
     20 sps and its anti-alias corner is near 8 Hz. Calibrate the threshold before production, as follows:
     - Take the existing 100-Hz catalogue arrays (data/sci/repeaters_2008_2026/arrays) for the MF stations.
     - Decimate them to 20/40 sps and run the same filter chain.
     - Recompute votes. Report fixed_90 pair recovery and the number of new pairs at CC 0.90 / 0.92 / 0.95.
     - A lower top frequency raises CC for a given separation, so 0.90 at 1-8 Hz is looser than fixed_90.
   - (b) Use 1-12 Hz on NC/BK only (7 stations, 40 sps) and treat PB as non-voting.
   - (c) Fetch 100-sps windows for PB.
   - Whatever the choice, name the variant honestly, e.g. `mf_90`, not fixed_90.
2. **Same window definition as the code.** Use the distance-scaled Furlong 3-D window and SNR windows of
   sci_repeaters_2008_2026.py. Compute times from event i's MF location, or the template location if unlocated. Add
   |dz| <= 5 km. Specify how NaN magnitudes are handled (303 primary events): the existing code excludes them.
3. **Replace the location pruning.** Either:
   - run the full candidate set on GPU, batched (134 M pairs x ~30 traces x ~1,000 samples x 81 lags is about 3e14
     multiply-adds, roughly hours on the GPU); or
   - prescreen with an S-window CC at the 2-3 highest-SNR stations (threshold about 0.7), then run the full rule on the
     survivors.
   Either way, validate before production: >= 99 % of the fixed_90 pairs among the 290 overlap events must survive, and a
   random 1 % of 1-5 km pairs must show a pass-rate-vs-separation curve that reaches ~0 inside the cut.
   Do not write a per-station long table (it would be ~1.7 B rows). Store one row per pair with a float16 station-CC
   array, and keep only pairs where at least one station has CC >= 0.8.
4. **Few eligible stations.** For M ~ 0 events most stations fail SNR >= 5. The ">= 50 % of eligible" vote then becomes
   2 of 2.
   - Store n_eligible per pair and report its distribution by year and magnitude.
   - Add a stricter variant: >= 3 votes with >= 4 eligible stations. Report families under both.
5. **Template-matching bias.** Detections are chosen because they resemble a template at 2-8 Hz. This makes families
   complete near templates and absent away from them, so the repeater fraction cannot be compared with the NCEDC catalogue.
   Guards:
   - (a) Compute CC on the raw windows with a free lag of +-1 s, never on the 2-8 Hz processed windows or at the template
     lag.
   - (b) New null for the bias: the pass rate of **same-template** pairs whose relative locations are > 0.5 km apart
     (both located). It should be about 0. A high rate means the rule echoes the detector.
   - (c) Report what fraction of families span more than one template, and the footprint class of each family.
   - (d) Drop pairs < 3 s apart, which are duplicate detections. List pairs < 30 s apart separately for visual checks,
     because their windows overlap.
6. **Overlapping arrivals.** The relevant test is whether a third event's arrivals fall inside either event's CC or SNR
   window, not just whether the pair is < 120 s apart.
   - Flag an event when any other detection (any tier) or ComCat event lies within origin - 15 s .. origin + 30 s.
   - Report families with and without these events.
   - Resolve the post-24 h contradiction: run a secondary variant that includes post_mainshock_24h events with this flag.
     Early-postseismic repeaters matter for modelling slow slip and afterslip.
7. **Replace the 5-10 km random-pair null.** Every rule passes it trivially. Use instead:
   - (i) the same-template separation null (5b);
   - (ii) a noise-window null: event i's window against a noise window before event j at the same station, giving the
     false-vote rate at SNR >= 5;
   - (iii) a synthetic recovery test: scale accepted pairs into real noise to get the probability that a true repeater
     passes, against magnitude, for each station-availability regime (13, 11-12, 10 stations).
8. **Station loss.** Comparing families before and after 2022-03 mixes real changes in seismicity with station loss.
   Instead, re-vote pre-2022 pairs using only the station set available after 2022-12 and report the fraction retained.
   Also run one fixed-subset variant that keeps only stations present in >= 80 % of events every year.
9. **Wording.** At M < 1, CC >= 0.9 at <= 12 Hz means sources within roughly a quarter S wavelength, about 70-110 m. That
   is much larger than the rupture (about 10-20 m). Treat these as co-located families.
   - Call a family "repeating" (same-patch) only where dt.cc relative locations overlap within the rupture radii, or for
     M >= 1.
   - Show an M >= 1.5 subset for direct comparison with the existing catalogue.

## Optional
- Pre-extract every primary event's window (13 stations, 3 components, about 45 s) into one memory-mapped float16
  array: 62 k events is about 3-6 GB. Do this once from the day files. Do not re-read the mseed for every pair.
- Report family recurrence intervals together with the per-period repeater detection probability from check 7(iii).
  Without that, rate changes after the station loss cannot be read as changes in slip rate.

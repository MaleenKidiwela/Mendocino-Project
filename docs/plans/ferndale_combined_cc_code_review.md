# Code review: combined-catalogue cc differential times + hypoDD (2026-12-02)

Reviewed: plans/ferndale_combined_cc_plan.md, plans/ferndale_combined_cc_review.md (changes 1-6), scripts/hdd_combined_inputs.py
(--v2), scripts/sci_fd_combined_arrays.py, scripts/sci_fd_ccdt.py (--base, --reloc, --hdd-sta, --hdd-ct, --hdd-inc, rays56,
order asserts, MAXDATA exit), scripts/sci_fd4d_rays.py (--reloc, --teik-only), scripts/hdd_run.py (--station/--selected/--bin,
errors='replace'), scripts/sci_fd_combined_ccct_check.py, scripts/sci_fd_combined_cc_checks.py, scripts/sci_fd_combined_cc_extra.py,
tools/HypoDD_big5; outputs in data/sci/ferndale_ccdt_combined/, data/sci/ferndale_combined_arrays/,
data/sci/ferndale_hypodd/combined_inputs_v2/, run_combined_v2_d400, run_combined_cc_* (checks.txt of d400_600).
Small checks and five test hypoDD runs (one core each, in /tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/cr; nothing in
the project changed apart from this file):
cr/dup.py, mixed.py, map.py, corr.py, ana.py, diag.py; runs run_corr (ct only), run_corr_cc, run_corr_ngh, run_corr_w,
run_ours (see C and D).

## Verdict: GO after fixes

The code does what the plan and the plan review asked. I found no bug in time references, signs, id/row mapping,
separations, the physical cut, the era flag, MAXDATA or the hypoDD inputs. dt.cc is a correct product and can be used.
The problem is the science product: the combined hypoDD run (run_combined_cc_d400_600) makes our own 1,154 events worse, not
better. Two things in the INPUTS cause this, and my test runs show both. First, the Mohanna et al. picks carry a real,
systematic P/S bias (A). Second, they enter hypoDD with the top pick weight (1.0), although they scatter about twice as
much as our P picks (D). Fix both before the combined positions are used for anything. Until then, run_cc_v2_main stays the reference for our events.

## What was checked and is fine

1. **Origin reference (plan-review change 1).** v2 writes tt' = tt + (t_hypoDD.pha - t_header) against the header AS WRITTEN
   (ms-rounded), so absolute pick times are kept. Arrays of the new events are centred on that header (stage_events reads
   it from the v2 phase file), so ot_corr = 0 for them. ot_corr is 0 for all events except two of ours (73821116 +0.06 s,
   75091996 -0.64 s). For those two the NCEDC catalogue time (array origin) differs from the phase.pha header, and
   ot_corr refers dt.cc correctly to the header, which is also the dt.ct reference. No header has 60.000 s. The acceptance
   test passes: ours-ours dt.cc - dt.ct = +0.6 ms (P) / +1.1 ms (S); slope against h_i - h_j is about 0 with v2 and
   +0.9..+1.05 with v1. (The docstring of sci_fd_combined_ccct_check.py says -1 for v1. The algebra gives +1:
   d_v1 = d_v2 + (h_i - h_j). This is a docstring slip only.)
2. **Sign of dt.cc.** dt_reloc_s = -delay + ot_i - ot_j = tt_i - tt_j, written as is. The ours-ours median against dt.ct is
   0.6 ms with correlation 0.81, so the sign is right.
3. **Row / id mapping.** meta.npz evid = ncedc_events.txt order = tt3d.npz evid (asserted); the table is time-sorted
   (asserted in stage_measure, plan-review change 4); snr.npz was made from the same catalogue order. reloc_common_xy.csv
   ids and positions = run_combined_v2_d400. The ncedc_events.txt positions = v2 relocations (max difference 0). Our rows
   were copied with the same band/loc/scale; new rows were loaded with the same R.load_one (same resampling and
   normalisation).
4. **Separations.** v2 has a single cluster (cid 1, 4,225 events), so the frame problem of change 3c does not arise. The
   common-frame x, y still agree with a haversine separation to 2.7 m at most for all 148,996 pairs <= 1.5 km.
5. **Physical cut.** rays_summary of data/sci/ferndale_4d_combined56 covers all 4,225 events x 56 stations (dpred_hdd
   missing for 0 rows). T_eik - tt3d: P median -2 ms (MAD 10 ms); S +86 ms (MAD 92 ms), because the rays use Vs = Vp/1.78
   and tt3d uses the Furlong Vs. The v2 product used the same convention (all56: S +102 ms), and the cut uses
   within-pair differences at <= 1.5 km, so this is as reviewed.
6. **Era flag, close-origin gate, DIRECT test.** era_ids works from c.t and meta band/loc and is unchanged (3.0 % cross-era
   rows). close_origin is safe because of the time-order assert (37 pairs < 70 s within 1.5 km, gated). The DIRECT
   reproduction is skipped for --base (DIRECT = '').
7. **MAXDATA / binaries.** HypoDD_big5 differs from HypoDD_big only in MAXDATA (5,000,000) and was built with
   -mcmodel=large (bss 2.67 GB). It reproduces run_combined_d400 exactly (run_combined_big5chk: max difference 0 in
   lat/lon/depth). dt.ct 1,356,034 + dt.cc 784,778 = 2.14 M, under 5 M. hdd_lines now reads the right dt.ct and include
   file and exits on overflow for other sets. ph2dt MEV 12,000 is enough.
8. **hypoDD inputs and damping.** All runs use the v2 phase/station files, the full dt.cc and the same 5-set scheme as v2.
   CND in the cc sets is 51-58 for d400_600, inside 40-80. The station filter in hdd_run is applied to dt.cc. Changing the
   damping does not change any conclusion below (d200, d400, d400_600, d600_800 all give an our-event plane width of
   0.79-0.88 km).
9. **NP 1582.** Remapped by date to 15820/15821; no bare '1582' is left in the phase file. Both codes are in station.dat.

## A. The Mohanna P/S pick bias is real

Two independent tests agree:

| test | data | P (Mohanna - NCEDC) | S |
|---|---|---|---|
| dt.cc - dt.ct, mixed ours-Mohanna rows (author) | 13,095 P / 6,373 S rows | +77 ms | -11 ms |
| same, pairs with both P and S common rows | 2,266 pairs | +78 ms | -12 ms |
| absolute picks of the SAME quake in both catalogues (240 duplicate events in combined.csv; their hypoDD.pha header + tt vs our run/phase.pha header + tt) | 2,675 P / 1,142 S picks | +60 ms (per-event 10-90 %: +30..+110) | -45 ms |

- The P offset has the same sign at every station: +49 (RBOW) to +133 ms (KNEE), and KCR, KPR, KNEE are > +110 ms. It does
  not depend on distance (0-80 km: +57..+85 ms), on the year of our event (2014-2026) or on the Mohanna period
  (2022/2023). It is a property of the picks, not of the cc measurement and not of an origin reference: an origin error
  would shift P and S by the same amount, but here S is negative.
- New-new pairs carry the same bias in both events, so it cancels: P -5 ms, S 0 ms; station medians -19..+7 ms.
- The S offset is uncertain: -12 ms from cc, -45 ms from the duplicate events. The two tests use different event sets;
  the duplicates are the larger, early aftershocks.

Effect: the constant P/S offset that both phases share goes into the origin-time unknowns. What is left is an S-P
difference of about -90 ms and a station pattern of about +-30 ms in P. Together these move the Mohanna events relative to
ours through every mixed ct pair. There are 32,962 mixed ct pairs (337k obs) against 18,055 mixed cc pairs.

## B. Shift of our events (0.33 km S, 0.34 km deeper; 0.39 km per event) does not come from cc

From checks.txt and my re-run of the checks: combined ct-only vs run_main moves our events by -0.31 km (y) and +0.36 km (z),
0.35 km per event after removing the median. Combined cc vs combined ct adds only 0.03 km median and 0.22 km per event, about
the same as cc_v2_main vs main (0.20 km). So the 0.39 km comes from putting our events into the combined ct problem (the
Mohanna data, their bias and their weight; see C and D), not from the cc times. The plan's expectation of 0.1-0.3 km
holds for the cc step on its own.

## C. Test: Mohanna picks corrected for the bias (scratch run_corr, run_corr_cc)

I subtracted the median mixed dt.cc - dt.ct from every Mohanna pick: per station and phase where there are >= 100 rows
(28 station-phases), else +77.5 ms (P) / -11.5 ms (S). Then ph2dt and hypoDD with the d400_600 settings.

| run | our M6.4 aftershocks: width (km) | y_med | our events vs reference: median dy / dz, per-event (km) | RMSCT after the cc sets |
|---|---|---|---|---|
| run_main (ct) / cc_v2_main | 0.74 / 0.59 | 0.13 / 0.14 | - | 46 ms (v2) |
| combined ct v2 | 0.79 | -0.07 | -0.31 / +0.36, 0.35 (vs main) | - |
| combined cc d400_600 | 0.88 | -0.11 | -0.33 / +0.34, 0.39 (vs cc_v2_main) | 65 ms (48 before the cc sets) |
| corrected ct | 0.82 | -0.22 | -0.38 / +0.27, 0.30 (vs main) | - |
| corrected cc | 0.81 | -0.25 | -0.41 / +0.24, 0.33 (vs cc_v2_main) | 61 ms (47 before) |
| ours-ours cc only (author diag) | 0.74 | -0.08 | - | 49 ms |

The correction helps a little: the cc/ct conflict (RMSCT jump), the depth shift and the plane width all improve. But it
does not bring our events back to the v2 quality. The fault-normal offset of the new events against ours stays (new
y_med -0.49..-0.57 km in these runs). D shows that this offset depends on the pick weights, so it is not yet a result.

## D. Where the plane widening comes from (scratch runs)

| run (cc, d400_600 unless stated) | our M6.4 aftershocks: width (km) | our block shift dy / dz vs cc_v2_main (km) | per event (km) | new y_med (M6.4..M7.0) - ours y_med (M6.4 group) |
|---|---|---|---|---|
| cc_v2_main (reference) | 0.59 | - | - | - |
| OUR events only, combined inputs + the ours-ours rows of the combined dt.cc, v2 settings (damp 200/300) | 0.61 | -0.04 / -0.13 | 0.24 | - |
| combined, as delivered | 0.88 | -0.33 / +0.34 | 0.39 | -0.41 |
| bias-corrected (C) | 0.81 | -0.41 / +0.24 | 0.33 | -0.24 |
| bias-corrected, ph2dt MAXNGH 100 instead of 40 | 0.80 | -0.49 / +0.15 | 0.40 | -0.08 |
| bias-corrected, Mohanna pick weight 0.3 | 0.76 | -0.20 / +0.05 | 0.25 | -0.25 |

- The pipeline is not the cause. With only our events, the combined arrays and dt.cc reproduce cc_v2_main (width 0.61 vs
  0.59).
- The widening comes from putting our events into one problem with the Mohanna data. ph2dt MAXNGH = 40 does cut
  ours-ours ct links: only 44 % of the run_main ours-ours pairs survive, and our aftershocks keep a median of 27 links to
  ours (49.5 before) plus 31 to Mohanna events. But raising the limit to 100 does not help (width 0.80, and the CND of the
  ct sets rises to ~104). So the limit is not the main cause.
- Pick weights matter most. Our picks are graded (weights 0.25-1.0; 1.0 for 13k of 44k picks). Every Mohanna pick has
  weight 1.0, although new-new dt.cc - dt.ct scatters 69 ms (P) / 84 ms (S) against 38 / 74 ms for ours-ours. Weight 0.3
  on top of the bias correction removes most of the block shift (dz +0.34 -> +0.05 km), brings the per-event change into
  the plan's 0.1-0.3 km (0.25 km) and narrows our plane to 0.76 km. Some widening remains (0.76 vs 0.59).
- The fault-normal offset of the new events against ours ranges from 0.08 to 0.41 km across these variants, so it
  is not robust.
- With the bias corrected, the cc sets no longer widen our plane against the ct-only run (0.82 -> 0.81). Without the
  correction they did (0.79 -> 0.88). So the extra widening in the delivered run is the cc/ct conflict on mixed pairs.

## Required fixes

1. **Correct the Mohanna picks for the P/S bias (v3 inputs).** In hdd_combined_inputs.py, tt'' = tt' - c(station, phase)
   with c = the median of mixed dt.cc - dt.ct per station-phase (>= 100 rows), else the per-phase median. Write the
   table c to a file and record in the log that the correction comes from cc. Acceptance: mixed dt.cc - dt.ct within a
   few ms for P and S, and no station > 20 ms. Note that this moves the reported origin times of the Mohanna events by
   about -0.08 s (to the NCEDC P-pick convention). Say so wherever those times are used.
2. **Weight the Mohanna picks by their measured precision.** They should not have the top class weight. hypoDD scales
   each row by its weight, so take w ~ sigma_ours / sigma_Mohanna per phase from the cc-ct scatter: about 0.5 for P;
   for S it is closer to 1, but use the same tests. Run 0.3 / 0.5 / 0.7 and choose by the ct residuals and the
   ours-vs-cc_v2_main comparison. Do this together with fix 1 (v3 inputs). Re-tune the damping if CND leaves 40-80.
   The weight 0.3 run had CND 74-80 in the ct sets and 48-58 in the cc sets.
3. **Do not report combined positions of our 1,154 events as an improvement over run_cc_v2_main.** Use run_cc_v2_main for
   our events, also after fixes 1-2: the best variant still leaves our plane at 0.76 km against 0.59. Use the combined run
   (v3) for questions about the added events, such as events above the interface. Before using it, check that our events
   agree with cc_v2_main to <= 0.3 km per event with a block shift < 0.1 km in depth.
4. **Checks script:** compare the plane width on the same events in both runs (inner join on id). Report the RMSCT before
   and after the cc sets, and CT %, for every run. The 65 ms vs 46 ms is the clearest single sign of cc/ct conflict.
   Fix the slope sign (+1) in the ccct-check docstring.

## Reportable statements (after fixes 1-2 unless stated)

- Now: the cc pipeline of the reviewed v2 product was extended to 4,225 events (1,154 ours + 3,071 Mohanna et al.).
  148,996 pairs <= 1.5 km were measured, and dt.cc holds 65,619 pairs / 784,778 observations linking 3,064 events.
  Ours-ours cc agrees with dt.ct to 0.6 ms (P) and 1.1 ms (S) in median.
- Now: the Mohanna et al. ML P picks are later than NCEDC picks of the same quakes by +60 to +78 ms (two independent
  estimates, every station positive, no dependence on distance or date). Their S picks are earlier by 11-45 ms. The S-P
  times of their events are therefore about 90 ms shorter than ours. This must be corrected before their picks are mixed
  with ours.
- Now: adding the Mohanna events to the hypoDD problem moves our events by about 0.3 km S and 0.3 km deeper as a block.
  This is a datum shift of the joint problem (hypoDD absolute positions are weakly constrained), driven by the biased,
  over-weighted Mohanna picks; the test with fixes 1-2 reduces it to 0.20 km S / 0.05 km deeper. It is not a cc result:
  the cc step on its own changes our events by 0.2 km per event, as in v2. The combined arrays and dt.cc reproduce
  cc_v2_main when only our events are relocated (plane width 0.61 vs 0.59 km).
- Not yet: any statement that the combined relocation sharpens or widens the aftershock plane, or that the Mohanna events
  lie off our plane. The 0.59 -> 0.88 km widening is an artefact of the inputs (A, D); it is not a property of the
  fault. The new-vs-ours offset (0.08-0.41 km) changes with the weights.
- Above the interface (66 ct / 63 cc events > 2 km above Bloch): only 11 of the 56 persistent ones have cc data. Report them
  as catalogue-located, not cc-confirmed.

## Open points

- The S bias estimate disagrees (-12 vs -45 ms). The duplicates may carry an NCEDC S convention that differs between
  analyst and automatic picks. Check it on the duplicates, split by NCEDC pick weight.
- 724 Mohanna-unrelocated events: only 77 get cc data. Their combined positions are catalogue-only.
- 514 new events are pre-aligned at no station (associator origins). Their cc rows depend on the station static alone.

## Re-check (2026-12-02, after fixes 1-4): GO

Read: scripts/sci_fd_combined_pickbias.py (--rule review, --weight), combined_inputs_v4_w03, checks_combined_v4.txt,
dup_picks_bias.txt. Re-ran the acceptance test on run_combined_v4_w03_d400/dt.ct.

- **Fix 1 is in and passes.** Mixed dt.cc - dt.ct is now -0.05 ms (P) and -0.10 ms (S), with no trend against h_i - h_j.
  Ours-ours and new-new are unchanged (0.6 / -4.8 ms P). The only stations off by more than 20 ms are three small-n S
  stations (38-45 rows, below the 100-row cut): B935 -52 ms, KHMB +29 ms, KMR -22 ms. That is acceptable.
- **Fix 2 is in.** All 60,574 Mohanna picks have weight 0.300 in v4_w03; our graded weights are unchanged.
- **Fix 4 (checks) is in.** Widths are computed on the same events in every run (333 / 2,173 / 1,883). The checks now
  report RMSCT before and after the cc sets, CT %, CND for every set, and cc-supported vs catalogue-only. They are correct.
- **The choice of w03_d400_600 is sound, with one caveat.** The rule "smallest per-event shift of our events vs
  run_cc_v2_main" favours the weight that lets our picks dominate. That is consistent with fix 3 (ours = reference), but
  it does not test the added events. Weight 0.3 is below the precision ratio for P (about 0.55) and well below it for S
  (about 0.9). w05 is almost as good (0.26 km, 34 events > 1 km) and is the precision-based alternative. Keep w03 and
  report w05 as the sensitivity case.
- **Remaining cc/ct conflict.** RMSCT still rises from 48 to 62 ms across the cc sets (v2 run_cc_v2_main: 35 to 46). This
  conflict sits in the Mohanna data (new-new cc-ct scatter 69 ms in P). It is a caveat for the added events, not a bug.
- **S bias.** It depends on the NCEDC S pick class (class 0.5: +15 ms; class 0.75: -50 ms). P is +60..+70 ms in every class
  with n > 300 (the 39 picks of class <= 0.375 give +160 ms). So the S part reflects NCEDC S-pick quality.
  Correcting S with the cc-based median, as done, is the right choice.

Reportable statements:
- The Mohanna et al. ML P picks are 60-78 ms later than NCEDC picks, for the same quakes (243 duplicates) and from
  cross-correlation (mixed pairs), at every station and in every NCEDC pick class. Corrected per station and phase from
  cc, the mixed cc-ct offset is 0 ms.
- Our events in the combined cc relocation (bias-corrected, Mohanna weight 0.3) agree with run_cc_v2_main to 0.25 km
  per event (p90 0.62 km; 17 events > 1 km), after a block shift of 0.20 km S / 0.05 km deeper. run_cc_v2_main stays the
  reference for our events.
- On the same 333 events, the combined run does not sharpen our M6.4 aftershock plane: 0.80 km against 0.62 km in
  run_cc_v2_main. Report the plane from run_cc_v2_main.
- Added events > 2 km above the Bloch interface with cc data used: 5 (5-6 for every weight from 1.0 to 0.3). The 45-55
  others are catalogue-only. Their number, and the 0-2 km counts (ct 69 -> 117 as the weight drops), depend on the
  Mohanna pick weight, so give them only as catalogue-located and weight-dependent.
- Not reportable as fault structure: the 0.20-0.22 km fault-normal offset of the added events against ours. It is stable
  across the v4 weights, but it was 0.08 km in the MAXNGH-100 test and compares different event populations.

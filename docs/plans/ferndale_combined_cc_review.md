# Review: plans/ferndale_combined_cc_plan.md (cc differential times for the combined Ferndale catalogue) — 2026-12-02

Read: the plan, scripts/sci_fd_ccdt.py (docstring, load_inputs, station_job, stage_measure, selection, dtcc, hdd_lines),
plans/ferndale_ccdt_code_review.md, scripts/hdd_combined_inputs.py, scripts/hdd_run.py, combined_inputs/ and
run_combined_d400/, tools/HypoDD_big/include/hypoDD.inc, and the draft scripts/sci_fd_combined_arrays.py (seen, not reviewed
as code). Small checks only (scratchpad/ccrev/c1-c5.py), no project file changed apart from this review.

## Verdict: GO with changes

The approach is right: same arrays layout, same processing, same reviewed selection, time-sorted event table.
Three things would make the result wrong or make the run fail: the origin-time reference of ~2,400 Mohanna events
(change 1), MAXDATA (change 2), and the set of hard-coded inputs in sci_fd_ccdt.py that must all switch together
(change 3). Changes 1-3 are required before the production run; 4-6 are required but small.

## What was checked and is fine

- Duplicates: no event id twice in selected.csv; no two events with origins < 2 s apart within 15 km (one pair
  < 1 s apart, > 15 km away). No duplicate station-phase pick inside an event; no non-positive travel time.
- Our 1,154 events: combined phase.pha origin = run/phase.pha origin for all (max difference 0), so ot_corr =
  NCEDC array origin - phase.pha origin stays correct for them, as in the reviewed v2 run.
- Station naming for cc: all 56 array codes (NET.STA -> STA) are in combined station.dat, coordinates within
  0.1 km of final_stations.csv, and the codes are unique. No NP station is in the 56, so the 1582 split does not
  touch dt.cc (it does touch dt.ct, change 5).
- Draft arrays script: our rows copied with NCEDC times, new rows by R.load_one, table sorted by time, near-
  duplicate check present. Good.

## Required changes

1. **Origin reference of the Mohanna events (blocking).** In combined phase.pha the event header is the
   combined-catalogue origin (GrowClust time), but the pick travel times were copied unchanged from Mohanna's
   hypoDD.pha, where they are relative to a different origin. Header minus hypoDD.pha origin:
   Ferndale archive 2,366 of 5,255 events > 10 ms, 1,293 > 0.1 s, 90 % level 0.20 s, max 0.96 s; Mendocino 30 of
   50 > 10 ms, max 0.24 s. dt.ct uses travel times relative to the hypoDD.pha origin; the plan (and the draft
   arrays script) would refer cc times to the header. hypoDD would then get cc and ct times for the same event
   pair that disagree by h_i - h_j (up to ~1 s). The cc-weighted sets would pull the origin terms and fight the
   ct data, and residual weighting would throw away one or the other.
   Fix (preferred): in hdd_combined_inputs.py write tt' = tt + (t_hypoDD.pha - t_header) for Mohanna picks, so
   absolute pick times are kept and the header becomes the pick reference. Then re-run the ct relocation (positions
   should barely change, because a per-event constant only moves the origin term). The plan's rule "refer dt_reloc to
   the phase-file origin" is then correct, and ot_corr = 0 for the new events (array origin = header).
   Side effect worth noting: the origin times in run_combined_d400 for these events are currently off by h.
   Acceptance test (as in the v2 review): dt.cc vs dt.ct on common pair x station x phase rows, split by
   ours-ours / ours-new / new-new. Expect a median difference of a few ms and a positive correlation, and
   (dt.cc - dt.ct) must not scale with (h_i - h_j). A slope near +-1 means the reference is wrong.

2. **MAXDATA (blocking).** The combined dt.ct already holds 1,347,257 observations (1,461,983 lines, 114,726
   pairs), and tools/HypoDD_big has MAXDATA = 1,500,000. Pairs within 1.5 km (combined relocations) go from
   11,909 in v2 to 143,998 (12,086 ours-ours, 38,361 mixed, 93,551 new-new). v2 gave 193k cc observations, so
   expect roughly 1-2.5 M here. Recompile into a new directory (e.g. tools/HypoDD_big5 with MAXDATA 5,000,000;
   MAXEVE 8000, MAXSTA 900 and MAXCL 200 are enough; use -mcmodel=medium if static arrays > 2 GB fail to link).
   Point hdd_lines() at the files actually used, HDD_CT = run_combined dt.ct and HDD_INC = the new include, and make it
   exit instead of print when ct + cc > MAXDATA. As written it checks run_main/dt.ct against tools/HypoDD and
   would say "OK".

3. **sci_fd_ccdt.py inputs must switch together.** The new options must cover every hard-coded input:
   RELOC, HDD_STA, HDD_CT, HDD_INC, RAYS56, DIRECT, and R.OUT/R.ARR (tt3d.npz, snr.npz, ncedc_events.txt, meta.npz).
   R is imported at module load, so REP2_OUT must be in the environment before the import (or set it from a
   --base option before `import sci_repeaters_2008_2026`). Assert R.OUT == base. Specifically:
   a. Predictions: the physical cut uses rays_summary T_eik (run_main positions, our events only) where both events
      have it, and tt3d otherwise. That mixes two position sets. Compute tt3d for ALL events at the
      run_combined positions (the draft does this) and switch the rays off explicitly (e.g. `--rays56 none` →
      dpred_hdd_s = dpred_s), not through the missing-file WARNING. Or regenerate the rays for all events.
   b. DIRECT test (test stage) merges direct.parquet on ki/kj = rows of the repeater arrays. In the new arrays the
      rows differ, so the reproduction numbers would be silently meaningless. Map on evid or skip that test.
   c. Pair separation: reloc.csv x, y are relative to each hypoDD cluster's own centroid. run_combined_d400 has
      a second cluster (3 events), whose x, y are in another frame. Compute separations from lat/lon/depth, or
      keep cid == 1 only.

4. **Time order assert.** close_origin = (t[kj] - t[ki]) < 70 s has no abs(). It and "i = earlier event" rely on
   array rows being in time order. The draft sorts by time, which is good. Add `assert np.all(np.diff(c.t) >= 0)` in
   load_inputs so that a future appended-rows table cannot silently flag every reversed pair. Expect many more
   close-origin pairs than before (1,466 pairs of selected events with origins < 70 s apart, against 10 pairs
   in v2). They are dropped by the gate, so report the number within 1.5 km.

5. **NP 1582 in dt.ct.** Mohanna's 1,971 '1582' picks get the 15820 site coordinates (40.69901, -124.20100) from the
   wide station list. From 2018-10-19 to 2024-12-10 the active site was 15821 (40.69765, -124.19183), about 0.8 km
   away (see the v2 review). When phase.pha is regenerated for change 1, rename '1582' to '15821' for picks in that
   epoch.

6. **Event set.** Measure cc only for the events hypoDD can use: the 4,209 relocated (optionally plus the 203
   linked-not-relocated in event.sel). hypoDD drops cc rows of events missing from event.sel. Say this in the log,
   and also count the new events whose pre-alignment term was set to 0 (associator origins off by > 3 s cannot
   be pre-aligned).

## Recommendations (not blocking)

- Speed: v2 measure took about 2 min for 11.9k pairs. 12x the pairs means about 25-40 min, limited by the 56
  station jobs. Each job holds about 1.8 GB (4,209 x 3 x 7,000 float32 x raw + 3 bands + causal). The machine is
  at load about 52 on 48 cores (shared), so --procs 24 rather than 40 (about 45 GB RAM, 260 GB free). Downloads
  dominate anyway.
- Step 5: compare our 1,154 events with run_cc_v2_main after removing the median shift. Also compare with
  run_combined_d400 (ct only), to separate the effect of cc from the effect of the added events.
- Large events (M6.4 and M >= 4 aftershocks) can clip the near broadbands, and the base arrays have no clip flag.
  Their pairs mostly fail cc, but list the cc rows involving M >= 4.5 events.

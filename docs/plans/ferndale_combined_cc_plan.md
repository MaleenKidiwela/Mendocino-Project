# Plan: cross-correlation differential times for the combined Ferndale catalogue, then hypoDD with cc (2026-12-02)

User: "cc for the combined events", "use computing resources to do it as fast as possible".

## Starting point
- Combined hypoDD run (catalogue dt only): data/sci/ferndale_hypodd/run_combined_d400/ (4,209 relocated: 1,154 ours + ~3,055
  Mohanna et al. events with their ML picks; damping 400, CND 60). Inputs: data/sci/ferndale_hypodd/combined_inputs/
  (phase.pha, station.dat, selected.csv; ids: ours = NCEDC ids, Mohanna = 900000000 + n (Ferndale) / 905000000 + n (Mendocino)).
- Existing cc pipeline: scripts/sci_fd_ccdt.py (reviewed v2; plans/ferndale_ccdt_code_review.md) built on
  data/sci/repeaters_2008_2026/arrays/ (56 stations, 100 Hz, origin -10..+60 s, one row per NCEDC catalogue event, meta.npz),
  tt3d.npz (Furlong 3-D predicted tp/ts), rays (data/sci/ferndale_4d_all56) for the physical cut, channel-era files.
  Our 1,154 events already have waveforms there.

## Steps
1. Waveforms for the ~3,055 new events: same 56 stations, channels, window (-10..+60 s about the start origin time from the
   combined run) and processing as the repeater arrays (reuse its download/array code; NCEDC returns one window per channel in a
   bulk request -> one request per event window; run many downloads in parallel, e.g. 16-24 workers; shared machine, OMP 1).
   Write NEW arrays for the combined set (existing rows copied, new rows appended) in a new directory; never modify the
   repeater arrays.
2. Predicted P and S times for the new events at the 56 stations in the Furlong 3-D model, the same way as tt3d.npz / the
   ray summaries (positions = run_combined_d400 relocations), so pre-alignment, window placement and the physical cut work.
3. Run sci_fd_ccdt.py on the combined event set (add options for the event table, arrays dir and prediction files; default
   behaviour unchanged), same parameters as the reviewed v2 product (max-sep 1.5 km, cc >= 0.8, SNR >= 3, physical cut,
   era rule), --procs ~40. Output data/sci/ferndale_ccdt_combined/ (dt.cc, measurements, stations.csv).
   Mohanna origin times are associator times (ML); the per-station pre-alignment and dt_reloc_s use the start origin times of
   the combined phase file consistently.
4. hypoDD with dt.ct + dt.cc (scripts/hdd_run.py --cc, tools/HypoDD_big binaries, combined inputs), damping ladder to CND 40-80.
5. Checks: our 1,154 events vs the reviewed cc relocation run_cc_v2_main (should agree to ~0.1-0.3 km); aftershock plane
   thickness; fraction of new events with cc links; events above the Bloch interface (scripts/sci_above_interface style).

## Risks / review points
- Origin-time reference of Mohanna events (associator) vs catalogue: cc delays are measured from each event's own window
  origin; dt_reloc must be referred to the phase-file origin (as ot_corr in the current code).
- Station naming: Mohanna picks use bare codes; arrays use NET.STA; NP.1582 split (15820/15821) in our files.
- Duplicate events (same quake in ours and Mohanna) were merged in the combined catalogue; check no event appears twice.
- MAXDATA of hypoDD_big (1.5 M) vs number of cc + ct observations.
- Speed: downloads dominate; parallel requests within NCEDC fair-use limits.

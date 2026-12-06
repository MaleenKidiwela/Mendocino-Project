# Plan: fault-wide template-matching catalogue for the Ferndale fault, 2014-2026 (2026-12-03)

User: "can we do an extensive earthquake search for just the fault", defaults agreed ("go ahead"): 2014-2026, ~300 representative
templates, GPU scanning. Existing ML/template catalogues cover only ~3 months (Mohanna Dec 2022-Jan 2023 and Dec 2024; Liu Nov 2024-
Jan 2025); our 2014 scan (data/sci/fortuna2014_tremor, scripts/sci_fortuna_tremor_mf.py) found the Fortuna swarm 5 weeks before its
catalogued onset.

## Box and templates
- Ferndale box in fault coordinates (scripts/poster_ferndale_fault_slip.py): x -15..50 km, y -12..8 km, 0-40 km depth.
- Candidate templates: our cc hypoDD events (data/sci/ferndale_hypodd/run_cc_v2_main, 1,162) + combined-catalogue events with cc
  data (run_combined_cc_v4_w03_d400_600; Mohanna events, bias-corrected picks). Select ~300 representative templates: one per
  ~1 km cell along the plane / swarm clusters, highest SNR, M >= ~1.2, spread in time (avoid templates only from one sequence), plus
  all distinct sub-clusters (Fortuna, south/interseismic clusters, forearc events above the interface, east end). Templates must have
  clean waveforms at >= 5 of the fixed stations.
## Data
- Fixed station set for the whole span (for consistent completeness): permanent NC/BK/PB stations within ~60 km operating 2014-2026
  (check availability; borehole PB at 20 sps -> bands that work at 20 sps for those, 40-100 sps elsewhere). Optional second pass
  with all available stations (incl. post-2019 BK stations, 5E/7D temporaries) flagged separately.
- Continuous data streamed day by day from NCEDC / EarthScope to /data/wsd03 (1.5 TB free), deleted after processing; only
  detection windows kept. Raw data never in the repo.
## Detection
- Band 2-8 Hz (and 3-12 Hz where sample rate allows), P and S windows (~4-6 s) per channel, normalised CC summed over channels;
  threshold 9 x daily MAD of the network-mean CC, >= 4 stations with CC >= 0.3 at the template lag; one detection per time
  (de-duplicated across templates: keep the highest mean CC; NOTE the review bug in sci_fortuna_tremor_mf dedup, use mf.dedupe).
- GPU: RTX 3090 (shared machine; check it is free). Install cupy (or another GPU array library) in a NEW conda env, never in lfe;
  alternatively Liu et al.'s GPU-M&L code if public and suitable. CPU fallback with <= 12 processes.
- Relative location: CC lag differences vs the template at each station -> relative position (least squares, Furlong/PyKonal
  gradients from scripts/sci_fd4d_rays.py style tables); magnitude from median log amplitude ratio to the template (calibrated on
  catalogued events).
## Validation / QC
- Recovery of catalogued events (our relocations, NCEDC/ComCat) per year; completeness magnitude per year with the fixed station set.
- Benchmark windows: compare with Mohanna (Dec 2022-Jan 2023, Dec 2024) and Liu (Nov 2024-Jan 2025) detections (recall/precision).
- False-detection rate: scan time-reversed or channel-shuffled data for a sample of days; visual check of a random sample of new
  detections per year; injection of template-scaled events at low amplitude into quiet days.
- Mask/flag teleseism and large-regional windows.
## Outputs
scripts/sci_fd_mf_*.py; data/sci/ferndale_mf/ (detections with time, template, mean CC, MAD ratio, n stations, relative location,
magnitude, flags; completeness by year; validation tables); figures/ferndale_mf_overview.png (time vs along-strike, rates by
cluster with the quakes, completeness). First look until reviewed; then repeaters and the above-interface analysis on it.

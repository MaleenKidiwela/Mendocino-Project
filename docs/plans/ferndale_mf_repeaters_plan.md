# Plan: repeating earthquakes in the Ferndale fault-wide MF catalogue, 2014-2026 (2026-12-05)

User: "and repeaters?" (after the HIGH-tier figure, figures/ferndale_mf_high.png). The MF plan already listed "then repeaters ... on it".
Catalogue: data/sci/ferndale_mf/prod_catalog.csv (K = 9.5 x MAD; under post-production code review). Waveforms: saved per-day windows
/data/wsd03/maleen_data/ferndale_mf/windows/YYYY/YYYY-MM-DD_raw.mseed (raw counts, native rate, [t - 30 s, t + 90 s] +- 20 s margin
around every detection) - so no new download.

## Rule (same as our existing repeater catalogue, results/repeaters_2008_2026 'fixed_90', so families are comparable)
- Candidate pairs: <= 5 km apart (MF relative locations; template location if no relative location) and |dM| <= 0.5 (MF magnitudes,
  c = 0.72 calibration).
- CC at 1-12 Hz over a long P-to-after-S window (same window definition as the existing catalogue: from 1 s before the P arrival
  to the S arrival + the same post-S length; arrival times from the template picks + relative origin time), lag +-1 s; fixed
  station set (the 13 MF stations; mixed sample rates resampled to a common rate as in the existing code); a station votes only
  if both events have the same band/sensor epoch and SNR >= 5.
- Pair accepted with CC >= 0.90 on >= 2 stations and >= 50 % of eligible stations (fixed_90); also fixed_95 (CC >= 0.95).
- Families = connected components of accepted pairs. Report family size, recurrence intervals, magnitudes, span, location.
## Events
- Primary: unflagged HIGH + MEDIUM fault detections with M >= the period completeness (both tiers so families are not cut by the
  tier boundary; tier stored per event). LOW and flagged events are excluded from the primary set; first-24-h aftershock
  detections kept but flagged (overlapping arrivals).
- Merge with the existing repeater catalogue: MF events matched to catalogued events (cat_id) carry their existing fixed_90 family
  label; report which MF families extend existing families and which are new.
## Cost control
- Pairs within 5 km among ~60k events are many; first pass: pairs whose templates are within 2 km or whose MF locations are within
  1 km (repeaters overlap in source area; location error ~0.1 km), second pass: 1-5 km only for the subset with high template CC
  (meancc >= 0.7) to the same template. GPU (lfegpu env) for the CC; <= 12 CPU processes; OMP 1.
## Checks
- Recover the existing fixed_90 families among the catalogued events that are in the MF catalogue (same rule, different data
  window) -> agreement rate.
- Random-pair null: CC of pairs 5-10 km apart (should essentially never pass) -> false-pair rate.
- Station-loss sensitivity: families before vs after 2022-03 (13 -> 11 -> ~9 stations): >= 50 % rule with fewer stations; report
  the eligible-station count per pair.
- Coda / overlapping arrivals: pairs within 120 s of each other are flagged (same window).
## Outputs
scripts/sci_fd_mf_repeaters.py -> data/sci/ferndale_mf/repeaters/ (pairs.parquet, families_fixed90.csv, families_fixed95.csv,
events_families.csv, checks.json); figures/ferndale_mf_repeaters.png (time vs along-fault x of family events, families connected,
with the HIGH catalogue in grey; recurrence intervals vs time for long-lived families). First look until reviewed.

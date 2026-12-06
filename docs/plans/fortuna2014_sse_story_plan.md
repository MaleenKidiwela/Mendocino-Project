# Plan: was there a small slow-slip event (SSE) on the plate interface in Dec 2013 - Jan 2014, before the Fortuna swarm? (user 2026-12-03)

## Story to test (user)
Westward GNSS shift 23 Nov 2013 - 21 Jan 2014 (network median E -0.8 mm vs Sep-Oct; 0/10 other winters) -> swarm switches on
2014-01-27 at the end of it (high-quality MF detections 0 in 11 Dec - 28 Jan, then from 29 Jan) -> M6.8 2014-03-10 -> relocking
2014-16 -> coupling loss after 2016 -> 2022 rupture and south afterslip. Step 1 (an undetected SSE) is the weakest link.

## What is already known (do not redo; NOTES 2026-11-30 and 2026-12-03, other agent's onset re-check, reviewed)
- Without the seasonal fit: Dec-Jan minus Sep-Oct E +0.15 mm in 2013-14 vs +0.5..+1.2 in 10 other winters (the usual eastward
  winter loading push is missing); U -5.2 vs -4.9..-7.1 (nearly normal). Rain ~0 until 2014-01-29.
- The westward shift is uniform with distance from the swarm (0-120 km); near (<= 45 km) minus far -0.35..-0.46 mm in Dec-Jan,
  back to -0.1 by mid-Feb; far-station common mode restored: near network -0.41 mm relative to 150-400 km stations.
- Tested by the other agent: translation + hydrologic load (p 0.005, ~90 mm unloading; load alone under-predicts west, E/U 0.16
  vs 0.75 observed), + Ferndale/Fortuna fault slip (p 0.63-0.93; detection Mw 5.6), + deep tremor-zone patch 40.40N 122.77W
  (p 0.6-0.8; detection Mw 6.4). Deep tremor burst 2013-12-24..2014-01-20 (~110 km E); 15 other tremor episodes show no shift.
- S6 (ours): no swarm-patch slip in 2013-11-23..01-27 (95 % bound Mw 5.53 on the patch).
NOT yet tested: slow slip on the plate interface itself under the GNSS network (our S0 mesh b+c, 10-35 km, and its down-dip
extension towards the tremor zone), jointly with a seasonal/hydrologic load model; stress from such an SSE on the swarm patch.

## A. Interface SSE in Dec-Jan, with a load term
- Data: per-station offsets for the reviewed windows (data/sci/fortuna2014_onset/gnss_offsets.csv: DecJan config and the
  ramp 23 Nov-21 Jan), E/N/U, both 'resid' (seasonal removed) and 'noseas' (raw minus mean seasonal of other years) variants.
- Models (nested, same noise as the re-check: per-station sigma from same-season null windows, correlated-noise null):
  M0 translation only; M1 M0 + load (reuse the other agent's load Green's functions / sci_fortuna2014_gps.green_load);
  M2 M1 + interface SSE (thrust-sense slip on b+c with one amplitude per region: near-coast 10-35 km N, S; down-dip 35-50 km
  under the tremor band), smooth, non-negative (forward slip); M3 M1 + SSE on the deep tremor patch (as the other agent, for
  comparison).
- Report: delta-chi2 / p vs the correlated-noise null (shift the whole configuration to other dates, as the re-check);
  Mw of the best SSE and its 90 % detection level per region; whether the near-minus-far contrast needs the SSE.
- Synthetic recovery: inject Mw 5.8 / 6.0 / 6.2 SSEs in each region + the observed load into real-noise windows.
## B. Stress on the swarm patch
- From the best-fit (and the 95 % upper-bound) SSE of A: Coulomb stress change on the Fortuna swarm patch (strike/dip from the
  swarm / 2022 fault: az ~72-74, near vertical, LL 2022 sense; plus the slab-top plane) at 17-19 km, mu' 0.4, with cutde.
  Sign and size (kPa); compare with tidal stresses that modulate LFEs (~0.5 kPa) and with the M6.8 static stress at Fortuna.
## Outputs
scripts/sci_fortuna2014_sse.py -> data/sci/fortuna2014_sse/, figures/fortuna2014_sse.png; NOTES entry. Plan -> Fable review ->
code -> Fable code review -> run. Seismology terms; no ambient-noise dv/v; do not edit the other agent's scripts.

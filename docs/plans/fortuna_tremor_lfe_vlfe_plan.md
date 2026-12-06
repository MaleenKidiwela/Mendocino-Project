# Plan: tremor, LFE and VLFE search near the Ferndale fault before and after the 2014 Fortuna swarm (2026-12-03)

User: "check if there's any VLFE or LFE or tremor near the Ferndale fault"; "start with these but before and after the 2014 Fortuna
swarm". Existing catalogues show nothing real near the fault (NOTES 2026-12-03: PNSN tremor windows near the fault coincide with
earthquake sequences; Shelly LFE families 63-67 km SE). Not ambient-noise work (no noise dv/v).

## Window and context
- 2013-09-01 .. 2015-03-01 (as figures/fortuna2014_*): Fortuna swarm 2014-03-02 .. ~July 2014 at x ~28-29 km on the 2022 plane,
  17-20 km; offshore M6.8 2014-03-10 05:18; M5.7 2015-01-28; record-dry Nov 2013-Jan 2014; PNSN tremor burst far east
  2013-12-24 .. 2014-01-20 and ~2014-02-25 .. 03-02.
- Stations operating then within ~60 km of the swarm (check availability first): BK.JCC (BH/HH), NC.KCT, NC.KMPB (HH), PB.B045
  (EH borehole), NC.KCR, other PB boreholes (B046, B047, B049, B932-B935), NC short-period, BK broadband within ~100 km (for VLFE).
  Continuous data from NCEDC / EarthScope, streamed day by day (disk ~325 GB free: download, process, delete; keep only products
  and short windows around detections).
## Methods
1. Tremor: envelope cross-correlation (Wech & Creager 2008 style): 2-8 Hz envelopes, 5-min windows (50 % overlap), station-pair
   lags vs a 3-D grid (Furlong travel times, S) around the fault (x -15..45, y -20..20, 5-45 km) and the PNSN tremor zone;
   detection = coherent envelopes + located inside the grid + duration >= 5 min; mask windows with catalogued earthquakes
   (ComCat/NCEDC + the hypoDD set) +-2 min (+-30 min after M>=4.5 local, teleseism arrivals). Output per-window detections, locations,
   counts per day near the fault vs elsewhere. Calibration: inject synthetic tremor (band-limited noise with S moveout from a
   point on the fault, amplitude ladder) into real quiet days -> detection threshold.
2. LFE: (a) frequency index (FI = log10 of 10-20 Hz / 1-3 Hz spectral amplitude) of all catalogued events near the fault in the
   window, flag low-FI events (low-frequency earthquakes among the swarm); (b) matched filter with those low-FI events (and the
   strongest tremor-window bursts, if any) as templates over the whole window (MAD threshold 8-9, >= 4 channels).
3. VLFE: 0.02-0.05 Hz on the broadband stations; detection by matched filter with synthetic Green's-function templates for a
   point source on the Ferndale plane (left-lateral strike slip, 15-25 km, Mw 3-4) and an interface thrust, plus an
   amplitude-coherence detector; remove teleseism/regional quake windows (global catalogue, M >= 5.5 within 90 deg, M >= 3.5 within
   300 km); compare detection rates before / during / after the swarm.
## Controls / outputs
- Random-date comparison of rates (same season other years if data allow), synthetic recovery for each detector, masking checks.
- Outputs data/sci/fortuna2014_tremor/ (detections, calibration), figures/fortuna2014_tremor_lfe_vlfe.png (time series of detections
  near the fault vs elsewhere, with the swarm, M6.8, rain, PNSN tremor). Scripts scripts/sci_fortuna_tremor*.py. Raw data not kept.

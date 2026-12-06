# Review: plans/fortuna_tremor_lfe_vlfe_plan.md (independent Fable plan review, 2026-12-03)

Includes the user's change of 2026-12-03: the tremor detector is based on Krauss, Wilcock & Creager (Seismica;
repo /data/wsd02/maleen_data/ext_code/obs_tremor, which I read but did not run).

## Verdict: GO with changes
All three searches can be done, and most of the data are already on disk. As written, though, the plan would give
false "tremor near the fault" during the swarm and the M6.8 sequence. It would also compare before and after rates
while the station set changes, and the tremor location grid has no travel-time tables to run on. The 13 changes below are required.

## What I checked (small checks only)
- **Stations for 2013-09..2015-03** (cha_ncedc_2008_2026, cha_iris_PB, sta_*_wide). The nearest stations are 18-53 km
  from the swarm:
  - B045 18 km, borehole, HS-1 2 Hz geophone
  - KMPB 19 km, CMG-3ESPC
  - KCT 25 km, 3ESPC
  - JCC 26 km, STS-2
  - KCR 29 km, L-4C, Z only
  - B046 34, B932 36, B047 38 km (boreholes)
  - KCO 40 km, Z only
  - KHMB 44 km, 3ESPC
  - B049 and B935 45 km
  - KSM and KCS 45-49 km, Z only
  - KMR 53 km, STS-2

  NP and CE stations are HN accelerometers in towns and are no use here. No station lies within ~15 km.
  The western, offshore part of the fault (x < ~10 km) has an azimuthal gap of more than 180 degrees.
- **The network changes inside the window.**
  - 5E CM01A-CM10A: 10 temporary stations 2-35 km from the swarm (Fortuna, Ferndale, Scotia, Cape Mendocino),
    operating from 2014-10-04.
  - 7D Cascadia Initiative OBS: FS42D at 35 km, plus about 12 more within 65 km, from 2014-07/09.
  - Metadata epoch changes: KCT 2014-08-12, KMR 2014-08-11, KHMB 2014-11-20. Check the gains.
  - The IRIS metadata query for 5E/7D timed out from here, so their channels and access are unverified.
- **Data already on disk.**
  - /data/wsd02/maleen_data/MTJ_20Hz holds all 8 PB boreholes at 20 Hz for the whole window (544-546 days each, 15 GB).
  - MTJ_LH/raw holds 1 sps 3-component data for JCC, KCT, KMPB, KHMB, KMR, KHBB, KCPB and TA.O02D for 2013-2015.
    For KCT and KMPB these are decimated HH data, and responses are in MTJ_LH/resp.
  - So the VLFE search needs no download. The tremor search needs only the NC and BK stations
    (about 9 stations x 547 days, about 4,900 station-days, about 100 GB raw). At the 2026-11-22 rate
    (2,000 station-days in 16 min) that is about 1 h.
  - /data/wsd02 has 325 GB free (96 % full) and /home has 75 GB. Write products to /data/wsd03 (1.5 TB free).
- **Travel times.** data/velocity/tt_3d is stored only for a subgrid around the Shelly LFE families:
  - TM x -99..-59 km, y -57.5..-17.5 km. The Fortuna swarm is at x ≈ -117 km, y ≈ +21 km, outside the subgrid.
  - There are no tables for JCC, KCT or KHMB.
  - The plan's "Furlong S times" therefore do not exist for this grid. The PyKonal setup in
    fig_repeater_raypaths_3d.py and sci_fd4d_rays.py can produce them.
- **Catalogued earthquakes in the window** (ComCat cat_ext, M ≥ ~1).
  - 250 within 30 km, 643 within 60 km and 1,068 within 150 km of the fault centre.
  - A ±2 min mask removes only 0.7 % of the time (17 % on 2014-03-10), so masking does not reduce coverage.
  - The real risk is the opposite: events below the catalogue threshold during the swarm and the aftershocks are not masked.
- **Machine load.** The load average was 222 at the first check and 46 at the second (koepflma and mhemmett).
  Use 8 or fewer workers, and check `uptime` before launching.
- **Existing independent catalogue.** Lu (2026), zenodo 10.5281/zenodo.18449398: a statewide envelope-correlation
  tremor catalogue for 2000-2025 (2-8 Hz, 20 sps, with AH/AL features). It is not in data/catalogs yet.

## Does the Krauss et al. approach carry over to land stations near the Ferndale fault?
The core idea carries over: per-station STA/LTA on robust medians, followed by waveform classification.
The settings and classifiers were tuned for OBS and need to change. What their code does:
- **Trigger:** 3-10 Hz at 200 sps; |x| median per 10 s; STA = median of the next 10 s; LTA = median of the previous
  1000 s; on 2 / off 1; durations ≥ 30 s.
- **Classes:**
  - Welch spectral peaks → ship noise.
  - Peaks in the 3-10 Hz envelope after 15 s Gaussian smoothing: one peak → T-phase, more than one → tremor-like.
  - 5-10 / 10-15 Hz power ratio > 100 → tremor.
  - Every candidate is then checked by eye.
- **Environment:** hourly medians at 3-10 and 10-25 Hz, fitted against ERA5 wind and bottom currents with a line or
  hinge ("ribbon").
- **Attenuation:** Azimi relation with Q = 200, f0 = 2 Hz, c0 = 4.5 km/s, x = 30 km. It is only an illustration of
  how a signal decays with distance, not a calibration.

How each part transfers:
1. **Single station, no location.** By itself it cannot say "near the fault". It must feed a multi-station step
   (change 4).
2. **The 1000 s LTA** absorbs tremor lasting longer than about 8-17 min, so only onsets are caught and durations are
   cut short. That suits short, shallow tremor bursts, but not hour-long, ETS-like tremor.
3. **The multi-peak = tremor rule is the main failure mode here.** A burst of small swarm or aftershock earthquakes
   gives several smoothed peaks, so it is classified as tremor exactly when and where we are looking.
4. **The frequency-ratio feature needs data up to 15 Hz.** The 20 Hz PB archive (Nyquist 10 Hz) cannot provide it.
   The threshold of 100 came from OBS sediment sites. On land (Franciscan rocks, Eel River basin, boreholes) it must be
   re-calibrated against earthquakes recorded at the same stations.
5. **Noise sources differ on land.**
   - Ships are replaced by cultural tonal noise (US-101, Fortuna, the Scotia mill), so the peak flag stays useful as a
     tonal-noise flag.
   - Bottom currents are replaced by surf and storm waves at the coastal sites (KMPB, KCT, B045, KCO) and by wind at
     ridge-top sites.
   - Rain noise matters at surface sites, and above 10 Hz it biases the frequency ratio.
   - Weekday and hour-of-day cultural cycles have to be modelled.
   - T-phases are still possible at the coastal stations from Gorda/Blanco events, so keep that class.
6. **Attenuation.** Use land values (Vs ≈ 3.5 km/s, a regional Q). Better: scale empirically with the swarm's own
   catalogued earthquakes, which sit exactly at the target (change 6).

## Required changes
1. **Step 0: check the existing catalogue first.**
   - Download the Lu (2026) Zenodo catalogue (small).
   - List its events within 5/10/30 km of the fault trace in 2013-09..2015-03 and in all years, as was done for PNSN
     on 2026-12-03.
   - Report this before building detectors. It is an independent check and gives a target for the positive control.
2. **Fix the station set for any before/after comparison.**
   - Use only stations that run through the whole window: B045, B046, B047, B049, B932, B935, KMPB, KCT, JCC, KCR,
     KCO, KHMB, KSM, KCS, KMR.
   - Use the 5E and 7D stations only in a separate, labelled high-sensitivity look at 2014-10..2015-03, and only after
     checking their channels and access at IRIS.
   - Check the 2014 epoch changes at KCT, KMR and KHMB for gain or sensor changes before using amplitudes.
3. **Travel times.**
   - Compute new PyKonal S (and P) tables on the Furlong model for every station in change 2, on a grid around the
     fault: x -15..45 km, depth 5-45 km.
   - Make the location grid wide enough to include the Gorda/Mendocino offshore seismic zone, the Shelly LFE zone and
     the PNSN tremor zone, so that distant energy is placed where it belongs and not forced onto the fault.
4. **Detector design (Krauss-based).**
   - Per-station STA/LTA on robust medians at 2-8 Hz. This works on the 20 Hz PB data; use 3-10 Hz only where at
     least 40 sps is available.
   - Run two LTA settings: 1000 s for bursts, and a 6-12 h median for long tremor.
   - Declare an event only if triggers coincide on at least 3-4 of the fixed stations within the S moveout window.
   - Then locate it with envelope cross-correlation (Krauss used this only as a comparison; here it is required) or
     with amplitude ratios.
   - Report per-window detections with locations and "near fault vs elsewhere" counts, as the plan intends.
5. **False-positive control for earthquakes.**
   - (a) Run a matched-filter scan with the 72 or more catalogued swarm events, plus representative M6.8 and 2015 M5.7
     aftershocks, as templates **before** the tremor search. Mask all detections (this gives a fuller swarm catalogue).
   - (b) Make the mask length depend on magnitude: duration ≈ 10^((M+0.87)/2) s, plus margin. That is about 30 s for
     M2, 90 s for M3, 5 min for M4 and about 2 h for M6.8, plus ≥ 1 day of extra masking or flagging after the M6.8
     and the M5.7.
   - (c) Add an impulsiveness check (kurtosis or peak-to-median of 1 s envelopes) to reject bursts of small quakes.
     Do not use the multi-peak rule as evidence for tremor.
   - (d) Mask teleseisms: M ≥ 6.5 global and M ≥ 5.5 within 1000 km, from P to the end of the coda.
   - (e) Keep tremor triggered by surface waves from large teleseisms as a separate class. The April 2014 Iquique M8.2
     and M7.7 and the June 2014 Rat Islands M7.9 fall in the window.
   - (f) Visually check every near-fault candidate, with record sections, as Krauss et al. did.
6. **Calibration.**
   - Inject synthetic tremor into real data, at random times across all seasons and noise levels:
     - band-limited noise or trains of LFE-like pulses,
     - durations of 1-60 min,
     - Furlong S moveout, from points at x = 0, 15, 30, 45 km and depths 15/20/25 km.
   - Scale amplitudes empirically from catalogued swarm earthquakes (station amplitude vs magnitude at the target),
     or with an Azimi-type relation using land values. Express the threshold in µm/s at a reference station, and as
     a fraction of the Lu & Ide typical tremor amplitude (about 0.2 µm/s).
   - Give a detection threshold for each period (before / swarm / after) and each noise class, and compare rates only
     above a threshold common to all periods.
     The winter of 2013-14 was record-dry and 2014-15 was wet, so the noise is not the same before and after.
7. **Positive controls on the same stations.**
   - (a) The PNSN tremor burst of 2013-12-24..2014-01-20, about 110 km east: it must be detected at the eastern
     stations and located east, not near the fault.
   - (b) Shelly LFE family activity, 63-67 km SE: is it seen at B935, B049, KHMB and KCO?
   - If neither is seen, give the near-fault limit from the injections only.
8. **Model the environmental background** (this is noise-level modelling for detection, not dv/v).
   - Hourly medians at 2-8 Hz and 10-20 Hz per station, fitted against:
     - ERA5 10 m wind,
     - NDBC 46022/46213 wave height and period (surf),
     - Eureka GHCN rain,
     - hour-of-day and weekday terms.
   - Flag detections during storms or surf excess.
   - Tell the user that this step uses continuous noise amplitudes, because of the project rule on noise work.
9. **LFE frequency index.**
   - Compute FI from waveforms sampled at 40 sps or more (event windows, cheap to download).
   - Use the residual FI after regressing on magnitude and hypocentral distance, with a term per station, and take the
     multi-station median. Raw low FI mostly reflects magnitude, corner frequency and path.
   - Templates come from events that are low-FI on at least 3 stations.
   - If none exist, report that and run the matched filter only with tremor-derived templates. Do not lower the bar.
   - scan_matched_filter.py assumes 50 sps; adapt it to 20 sps, or resample consistently.
10. **VLFE.**
    - Use the LH data already on disk. Use broadband only (JCC, KMR STS-2; KMPB, KCT, KHMB, KHBB, KCPB 3ESPC). Exclude
      the PB HS-1 geophones (2 Hz) and the L-4C stations.
    - Compute Green's functions by wavenumber integration (fk or Axitra-type) in the Furlong 1-D model. At 20-50 s and
      20-50 km the stations are in the near and intermediate field, so far-field templates are not enough.
    - Weight the vertical components and treat horizontals as tilt-prone in storms.
    - Discriminate from ordinary earthquakes: every LP detection must be compared with the catalogue (or
      matched-filter) magnitude. A VLFE is an LP moment well above the moment predicted from ML, or LP energy with no
      2-8 Hz event.
    - Mask global M ≥ 6 at any distance until the surface waves pass (≥ 3 h; ≥ 6-10 h for M ≥ 7, because of R2/R3),
      M ≥ 5 within 30°, and M ≥ 3 within 300 km.
    - Run injection tests on the LH data to get the Mw threshold for each period. My rough estimate is Mw ~3 in quiet
      times, worse in storms.
11. **Nulls.**
    - The fixed network runs 2011-11..2015-09 (the NC upgrade was in 2015-10). Use same-season windows from
      2011-12, 2012-13 and 2015 for the random-date comparison, and state any extra download (about 2.5x) before
      doing it.
    - Exclude the swarm and the M6.8 periods from the random dates.
12. **Location honesty.**
    - Run a resolution test with the 2013-15 geometry: how well near-fault sources at x < 10 km (offshore, gap > 180°)
      and depths 15-25 km are located.
    - Report the near-fault result by fault segment (onshore x 15-45 vs offshore x < 10), not as a single number.
13. **Logistics.**
    - Download → decimate to 40 sps (keep about 40 GB on /data/wsd03) → delete raw. Keep no raw data in the repo.
    - Use 8 or fewer workers.
    - Order: Step 0 (catalogue) → availability → travel times → swarm matched filter → tremor → LFE → VLFE, each with a
      code review before the production run.

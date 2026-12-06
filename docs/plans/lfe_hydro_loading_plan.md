# Plan: do water-storage (drought / wet years) loads modulate the LFE rate? (user idea, 2026-12-03)

## Observation that started it
- LFE rate (Shelly v2, meancc >= 0.13) is ~30 % lower in 2016-2020 than 2013-2015 (19/27 families < 0.8; minimum 2019-early 2020),
  recovers from late 2020, higher than ever 2022-2026 (figures/lfe_lull_2016.png, scripts/sci_lfe_lull.py; NSta and meancc constant).
- Timing matches California water years: drought 2012-2015 (LFE high), wet 2016-2019 (2017 record; LFE low), drought 2020-2022 (LFE recovers).
- Prior result (NOTES 2026-11-22): annual LFE-rate cycle, amplitude ~5-7 %, peak day ~236-253 (end of dry season, least water), 21/27
  families, phase stable over 17 yr. Same sign as the multi-year pattern: dry = more LFEs.
- LFEs respond to ~0.5 kPa stress (tidal a*sigma 0.46-0.53 kPa; in phase with right-lateral shear on strike 293, dip ~40-45 NE).
- The 2015-16 swarm is ~75 km from the LFEs: not a cause; the shared timing is the first wet winter after the drought.

## Hypothesis
H1: surface water loading (and unloading) changes shear / normal stress on the LFE fault by O(1 kPa) and the LFE rate follows with one
sensitivity at annual and multi-year periods (dry -> unclamping and/or shear in the slip sense -> more LFEs).
H0a: the multi-year change is tectonic (slow-slip / coupling change; Roy & Jackson 2026 patch ~45 km away at the same depth; ETS cycles).
H0b: detection (network, noise, template ageing) -- already argued against (NSta, meancc constant), to be re-checked with noise levels.

## Data
- LFE catalogue (thin), per family daily counts 2009-2026; episodes (data/sci/cascades2) to separate burst size from burst rate.
- Water storage proxies, independent of each other:
  1. GNSS vertical (common-mode-removed near_clean / raw up) at stations within ~60 km of the LFEs: uplift = water loss.
  2. GRACE / GRACE-FO terrestrial water storage (monthly, 2002-2017, 2018-), mascon at ~40 N 123.6 W (public, JPL/CSR); gap 2017-18.
  3. Cumulative precipitation anomaly (GHCN Eureka/Scotia + inland gauges, already on disk) and streamflow (dvv_attr proxy).
- Load model: GNSS-vertical-derived or GRACE-derived surface mass -> stress at 28 km on the LFE plane (half-space Boussinesq/Cerruti
  for a distributed load; reuse sci_fortuna2014_gps.green_load style / SPOTL-like Green's functions), shear in the slip sense + normal.

## Tests
1. Seasonal calibration: annual load amplitude A1 (stress) vs the known annual rate amplitude (5-7 %) -> sensitivity S (rate per kPa),
   both phase and size; check the phase prediction (load minimum ~ Sep) against day ~236-253.
2. Multi-year prediction: with S fixed from step 1, predict the 2016-2020 drop and the 2021-22 rise from the multi-year load; compare
   with the observed ~-30 % / recovery. One sensitivity for both = strong support; needing very different S = against.
3. Correlation over 2009-2026 between the LFE rate (12-month running, seasonally adjusted) and each water proxy; null by circular
   time shifts and by phase-randomised proxies (keep autocorrelation); all three drought/wet cycles must agree (leave-one-cycle-out).
4. Per family: does the drop scale with each family's tidal sensitivity (a*sigma) or depth? H1 predicts tidally sensitive families
   respond more to the same load; a tectonic patch to the east predicts an east-west gradient instead.
5. Alternatives: (a) ETS / tremor-cycle timing (PNSN tremor counts per year); (b) a coupling change at R&J dates (step at Dec 2016,
   Dec 2021) vs a smooth hydrological curve -- compare model fits (AIC) of step model vs load model; (c) detection: noise RMS at the
   main LFE stations per year.
6. Synthetic recovery test: inject a load-driven rate change of the predicted size into a shuffled catalogue; check tests 2-3 recover it.

## Risks
- Only ~3 drought/wet cycles: few independent samples; long-period correlations are easy to get by chance -> phase-randomised nulls.
- Load-to-stress at 28 km from a regional load is small and depends on the load footprint (local vs regional); GRACE resolution ~300 km.
- The annual cycle might be partly detection (noise proxy cycle 1.1 %, day 263, was small) -- recheck.
- The 2022-26 high rate overlaps M6.4 / M7.0 effects; exclude 0-1 yr after each M>=6.

## Outputs
scripts/sci_lfe_hydro.py (stages: data, load, tests, figs) -> data/sci/lfe_hydro/, figures/lfe_hydro_*.png, NOTES.md entry.

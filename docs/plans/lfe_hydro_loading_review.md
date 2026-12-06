# Review: lfe_hydro_loading_plan.md (water-storage loads vs the LFE rate)

Reviewer: Fable plan review, 2026-12-03. Reviewed the plan only (no code yet).

## Verdict: GO-with-changes

Run it as a short falsification test, not as a pipeline build. The quick checks below already show that the
multi-year part of H1 has serious problems: the stress is too small for the stated sensitivity, and the 2010-11 and
2023-25 wet years go the wrong way. Do a one-day "stage 0" with these numbers first. Build the GRACE/GNSS machinery
only if stage 0 survives.

## Quick numbers I computed (scratch only; not saved to the repo)

1. **Load to stress at the LFEs** (Boussinesq half-space, nu 0.25, family centroid 40.06 N 123.63 W, 27 km; the
   load is uniform 10 cm of water on land within radius R, using the coast from sci_fortuna2014_gps.coast_lon; values
   per 10 cm water = 0.98 kPa at the surface; tension positive):

   | R (km) | sigma_zz | sigma_n on 293/40 | tau along strike (RL) | tau down dip | mean stress |
   |---|---|---|---|---|---|
   | 30  | -0.69 | -0.43 | 0.00 | 0.31 | - |
   | 60  | -0.88 | -0.65 | 0.01 | 0.32 | - |
   | 100 | -0.92 | -0.74 | 0.02 | 0.28 | - |
   | 300 | -0.92 | -0.81 | 0.04 | 0.23 | -0.61 |

   - Rule of thumb: **10 cm of water gives about 0.8 kPa of clamping and only about 0.02-0.04 kPa of right-lateral
     shear.** A broad load cannot shear the fault along strike. Only its edges (the coastline, basin edges) can, so the
     strike-slip shear is about 20x smaller than the normal stress.
   - The tidal fits (SPOTL refit, NOTES 2026-11-23 ~12:00) say these LFEs respond to RL shear with mu' about 0.09 and
     a*sigma about 0.63 kPa. On that basis, dCFS is about 0.03 + 0.09 x (-0.8), roughly **-0.04 kPa per 10 cm of
     extra water**.
   - With undrained pore pressure (B 0.7, mean stress -0.6 kPa, so dp is about +0.4 kPa), the effective clamping roughly
     halves. The undrained term matters: the M7 dose-response work found pore pressure was the term that set the M7
     apart, so it must be included.
   - Most of the stress comes from loads within about 60 km. Water further away adds little.
   - Reservoirs are negligible. For example, a 3 km^3 drawdown at about 120 km (Trinity Lake) gives about 0.01 kPa.

2. **Size needed vs size available** (stress-level model, rate ~ exp(dCFS / a*sigma), a*sigma 0.63 kPa):
   - The annual cycle of about 6 % needs about 0.04 kPa, i.e. **about 10 cm of annual water amplitude**. That is
     plausible in the wet north coast.
   - The 2016-20 drop of about 30 % needs about -0.22 kPa, i.e. **about 50 cm of extra stored water held for 4-5
     years**. That is not plausible. Rain falls every winter, so soils and rock moisture refill each year (Eel River
     critical-zone work), and multi-year storage anomalies here are likely about 10 cm or less, smaller than the
     annual cycle.
   - So one sensitivity for both periods is expected to fail by about 5x, and in a predictable direction.

3. **Rate-state (Dieterich) makes it worse.** Our own M7-recovery fit gives t_a about 2-3 days and tau_dot about
   76 kPa/yr.
   - For any period much longer than t_a, the Dieterich rate follows the stressing RATE, not the stress level.
   - Annual: 0.04 kPa amplitude gives 2 pi x 0.04 / 76, about 0.3 %. Multi-year: about 0.1 %.
   - So under the model that fits the M7 restart, neither the annual cycle nor the lull can come from loading.
   - It also changes the predicted phase. A stress-level response peaks at the storage minimum (about Oct-Nov, day
     280-300). A stressing-rate response peaks at the fastest drying (about May-Jun, day 150). The observed peak is day
     236-253, between the two.

4. **Wet years in the record** (Eureka USW00024213 / Scotia USC00048045 water-year totals, mm; LFE water-year counts,
   meancc >= 0.13):
   - WY2010-11: 1143/1122 and 1395/1342 mm (wet). LFE 6,482 / 6,460, rising, no lull.
   - WY2016-19: mean about 1220 mm at Eureka. LFE 5,000-6,300 (the lull).
   - WY2023-25: 1087/1231/1262 and 1451-1525 mm (as wet as 2016-19). LFE 8,200-9,600, **the highest in the record**.
   - On its face the precipitation proxy fails in 2 of the 3 wet periods. The plan's "exclude 0-1 yr after each
     M >= 6" removes most of 2023-25, and 2010 and 2014 too, so it would hide exactly the out-of-sample data.
   - USC00043357 has large gaps (as few as 7 days in some water years). Do not use it.

5. **Detection check of the lull** (2016-20 vs 2013-15 rate ratio):
   - By season: dry season (Jun-Sep) 0.73, wet season (Dec-Mar) 0.68.
   - By meancc cut: 0.70 at >= 0.13, 0.66 at >= 0.16, 0.60 at >= 0.20.
   - The drop is present in the quiet dry season and is deeper for well-correlated events. That argues against loss of
     weak detections in noisy winters (a noise effect would hit near-threshold events most).
   - The 2023-25 / 2013-15 ratio is 1.18-1.41.
   - Open question: the bigger drop at high cc could mean LFEs got smaller or changed waveform. Check amplitudes.

## Must-fix

1. **Add stage 0 before anything else**: the load-to-stress and stress-to-rate numbers above, written into the plan.
   Use the full stress tensor resolved on 293/40. Include RL shear, normal stress and the undrained pore pressure, with
   mu', B and a*sigma fixed from the SPOTL tidal / poroelastic fits and the M7 work. Do not refit them here.
   Re-solving rake or mu' to fit the lull would let the down-dip shear (about 0.25-0.3 kPa per 10 cm, 10x the RL
   shear) carry it. That conflicts with the tides.

2. **State the response model and its period dependence.** Test both models with the same fixed parameters:
   - Stress-level: exp(dCFS / a*sigma).
   - Dieterich: t_a about 2-3 d.

   "One sensitivity at annual and multi-year periods" only means something inside a stated model. Under Dieterich the
   expected annual and multi-year responses differ, and the phase test (day 150 vs day 290 vs observed 236-253) is the
   cleanest discriminator. Do the phase test first; it costs almost nothing.

3. **Use the wet years outside 2016-19 as the main test, and do not exclude them silently.**
   - The idea came from looking at 2013-2020, so that stretch is in-sample. The real tests are 2009-12 and 2021-26
     (WY2010-11 wet; WY2023-25 wet with record LFE rates).
   - Pre-register the prediction for those years from the 2013-20 fit.
   - Show the results with and without the post-quake exclusions. Name the quakes and windows (2010 M6.5, 2014 M6.8,
     Dec 2021 doublet, Dec 2022 M6.4, Dec 2024 M7).
   - If H1 needs post-quake effects to explain 2023-25, it has to say how big they are, independently.

4. **Water proxies: fix the GNSS and GRACE pitfalls.**
   - GNSS: near_clean.csv.gz has seasonal terms, steps AND the common mode removed. The CME removes exactly the
     regional load signal, and the seasonal removal removes the annual calibration. Use raw NGL vertical with only
     equipment steps removed. Check it against the green_load prediction (about 2 mm uplift per 10 cm water lost over a
     100 km disk). Expect multi-year signals of only about 1-3 mm, close to GNSS vertical systematics.
   - GNSS: vertical also carries tectonic uplift, thermoelastic monument motion (annual, unrelated to stress at 28 km)
     and draconitic errors. So GNSS cannot measure annual load on its own; use it to check the multi-year signal only.
   - GRACE: a 300 km footprint mixes Sacramento Valley / Sierra groundwater and coastal ocean leakage. The stress at
     the LFEs comes mostly from within about 60 km. The GRACE gap (Jul 2017-May 2018) falls inside the lull.
   - Make the primary proxy a local storage model (cumulative precipitation minus evapotranspiration, or
     NLDAS/GLDAS soil moisture, checked against Eel River discharge at Scotia, USGS 11477000). Use GRACE only to bound
     the size of the regional load.

5. **Statistical power: treat the lull as about one event.**
   - The record is 17 years and the proxies have about 2-3 year memory, so there are only about 6-8 independent
     samples. For p < 0.05 the correlation would need |r| > about 0.7-0.8.
   - Fix ONE proxy, ONE smoothing and zero lag (elastic loading has no lag) before looking. Report how many proxy and
     lag choices were tried.
   - Nulls: phase-randomised proxies (as planned); a random-date null test for any step model; leave-one-wet-period-out.
   - Circular shifts give only about 17 distinct shifts of a 12-month-smoothed series, which is too few on their own.

6. **Synthetic recovery test on the real catalogue, not a shuffled one.**
   - Shuffling destroys LFE bursts, so the test would claim more power than exists.
   - Instead, inject the load-predicted rate change by thinning or duplicating whole episodes (cascades2) in the real
     catalogue. Then check that tests 1-3 recover both the size and the phase.
   - Use episode counts, not event counts, as the observable (counts are overdispersed; c-hat about 3).

## Should-fix

1. **Annual cycle: model the total seasonal surface load and the seasonal detection change.**
   - Atmospheric pressure has an annual amplitude of about 2-3 hPa, i.e. 0.2-0.3 kPa over a broad area.
   - Non-tidal coastal sea level is about 10 cm higher in winter, and 20 cm higher in the 2015-16 El Nino. The ocean is
     about 40-60 km west.
   - The winter storm and microseism noise cycle matters (Q1 lows every year).
   - Thermoelastic stress at 28 km is negligible (annual thermal skin depth is a few metres). It matters only as a GNSS
     error source.
   - The annual rate amplitude is not a clean water calibration. Fit the water and non-water parts, or at least bound
     them.

2. **Pore-pressure diffusion is ruled out; say so.** Reaching 28 km in about 1 year needs a hydraulic diffusivity c =
   z^2 / t of about 25 m^2/s. Crustal values are 0.01-1 m^2/s, i.e. decades to centuries. Only elastic plus undrained
   poroelastic loading counts.

3. **Tectonic alternative (H0a): use observables that a water load cannot produce.**
   - GNSS horizontal velocity changes 2016-20 near the LFEs. Use clean series with breaks; horizontal motion from a
     load is small.
   - Offshore Cape repeaters were also low in 2016-18 (NOTES 2026-11-29). A land load cannot reach them, so a shared
     drop points to a common tectonic cause.
   - Main-band tremor yearly rates are a regional check only. They are not coupled to these families (NOTES,
     Ducellier/PNSN), and "near" tremor is the same source, so it is not independent.
   - Do not rule out the Dec 2015 swarm just because it is 75 km away. 75 km rules out static stress, not a regional
     aseismic transient.
   - The step model (Roy & Jackson dates Dec 2016 / Dec 2021) already mis-times the start (Q4 2015). Also test a step
     at the swarm date with a random-date null test.

4. **Test 4 (per family) is confounded.**
   - Family mu', lag and a*sigma all vary with longitude (rho about -0.6 to -0.7). The load's edge effect also varies
     with longitude (distance to the coast).
   - So an "east-west gradient" cannot separate H1 from H0a unless you compute each family's predicted dCFS and compare
     the families' residuals.
   - Family a*sigma uncertainties are wide (IQR 0.60-1.32 kPa). Expect little power with 27 families.

5. **Detection (H0b):** keep the meancc-cut and season split above as a standing check. Add yearly noise RMS at the
   main stations and the yearly median LFE amplitude. That tells "fewer LFEs" apart from "smaller LFEs".

6. **Burst rate vs burst size:** say up front which one the load should change. Under rate-state, loading changes
   episode starts. Report both.

## Bottom line

The annual cycle could be water loading at about 10 cm amplitude, if the response follows the stress level. The
multi-year lull would need about 5x more water than the annual cycle and gets the 2010-11 and 2023-25 wet years
wrong, so on these numbers H1 is unlikely to explain the lull. That negative result is still worth writing down, and it
is cheap: do stage 0, the phase test and the out-of-sample wet years (about one day of work) before building GRACE or
GNSS load models.

# Plan: separate a 2014-15 south-interface locking change from the 2014 M6.8 postseismic drift (user 2026-12-03)

## Why
S5 (NOTES 2026-12-03, S4/S5 real-data results) found c_near (south interface near the Ferndale line) -3.8 mm/yr in 2014-06..2015-06
(more locking, z -3.2; -4.0 +- 1.2 with a free M6.8 amplitude), same date and sign as Roy & Jackson's 2014 coupling increase (their
patches ~80 km east, 23-30 km, permanent ramp). It trades ~1:1 with the M6.8 postseismic amplitude: near stations want a small
amplitude (0.03), far stations a large one (0.26-0.71), and with the far value the k6 signal vanishes (+0.4..+2.0) at a cost of
delta-chi2 ~46 on the near stations. Patterns overlap (cosine -0.55 raw / -0.34 whitened). The 1-yr windows hint at decay
(-4.0, -1.1, +0.3 mm/yr in 2014-15, 2015-16, 2016-17).

User picked all four tests (2026-12-03), incl. compiling a layered-Earth code (consent given by choosing the option).

## Hypotheses
- L (locking): a persistent south-interface rate change starting ~2014-03 (step in rate, lasts >= 2 yr), Roy-like.
- P (postseismic): the M6.8 postseismic with a spatial pattern different from our S0 afterslip pattern (e.g. viscoelastic mantle
  relaxation), decaying; no persistent change.
- Both / neither.

## Tests
T1 Time shape (daily GNSS, 2012-06..2017-12, near <= 100 km + far stations):
   per-station trajectory with seasonal, steps, and two competing time functions after 2014-03-10: log decay (tau 10-1000 d, far+near
   share one tau) and a rate step (H(t-t0)(t-t0)); network-level: interface-locking change on c (and b) with the S0/S2 Green's
   functions x ramp, and M6.8 postseismic with FREE spatial pattern constrained by a smooth field (or by T2's model) x log.
   Also 6-month windows 2013-06..2017-06 with the S5 machinery (noise kind 'half').
   Discriminator: persistent ramp vs decaying log; report delta-AIC/BIC and the ramp amplitude with the postseismic free in shape.
   Synthetic recovery: inject L-only and P-only into the real data path, check the test assigns them correctly (confusion matrix).
T2 Viscoelastic M6.8 model: 2014-03-10 M6.8 (USGS MT; offshore Gorda intraplate) in a layered Earth (Furlong/CRUST1-type elastic
   crust over Maxwell/Burgers mantle; viscosity grid 1e18-1e20 Pa s) with PSGRN/PSCMP (download, compile in /home/seismic/pylib or
   a tools dir; untrusted-download rules). Predicted horizontal velocity per window 2014-2018 at all stations; fit viscosity and
   amplitude to the FAR stations first, then test near stations: is the near-station k5-k9 signal predicted?
   If PSGRN does not build in reasonable time, fallback: afterslip on the M6.8 rupture plane downdip extension (cutde) as a second
   pattern.
T3 Independent seismic data: south-interface seismicity and repeating-earthquake rates (existing 53-family timeline, relocated
   catalogue; interface band within ~2 km of Slab2, south of the trace, x 0-60 km) 2012-2018: rate change at 2014-03 vs random-date
   null. More locking predicts lower repeater rates on the south interface; the M6.8 postseismic predicts no change (or a brief
   increase). Also LFE rate (above completeness) as a deep reference (already flat; NOTES 2026-12-03).
T4 Vertical: rerun T1 and the S5 2014-15 windows with U at full weight; report whether U changes the L vs P preference.

## Also
- Read Roy & Jackson 2026 GRL methods: how they handled the 2014 M6.8 postseismic (if at all), and their decay assumptions.

## Outputs
scripts/sci_ffslip_2014_{timeshape,visco,seismic}.py -> data/sci/ferndale_slip/s2014_*, figures/ffslip_2014_*.png; NOTES entry
with a single verdict: L supported / P supported / not separable, with numbers.

## Rules
Synthetic recovery before real-data verdicts; nice -n 10, <= 6 processes; no raw data in repo; seismology terms.

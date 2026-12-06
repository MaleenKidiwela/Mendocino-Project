# Review: Fortuna 2014 interface SSE plan (Fable, 2026-12-03)
**GO with must-fixes M1-M6.**

## (a) SSE vs missing load
**Support.** 2013-14 minus the other-winter mean, without the seasonal fit: E -0.71 mm (-2.7 sd), U +0.80 mm (+1.3 sd). A load deficit removing 0.7 mm of E, at the normal winter E/U of ~0.15, implies U ~+4.5 mm. In the 10 other winters neither E nor U follows Eureka rain (r 0.26, 0.05), so the link "no rain = missing push" is not shown.

**Quick Okada.** Rake 90, Slab2 planes (scratchpad sse_est.py):
- **Matching near-minus-far -0.4 mm:**
  - near-coast N: 3 mm (Mw 5.9);
  - near-coast S: 2 mm (5.6);
  - down-dip 35-50 km: 15 mm (6.2);
  - tremor patch: the wrong sign (forward slip moves the coast east).
- **No source gives the network -0.8 mm.** 81 % of the >45 km stations sit south of the slab edge. Matching it with near-coast slip forces a -3 to -7 mm contrast. An SSE can carry only the ~-0.4 mm contrast (Mw 5.6-6.3, at earlier detection levels).
- **Patterns differ.** After a translation, load and SSE horizontals correlate at abs(r) <= 0.26. abs(E)/abs(U) is 3-4 for near-coast slip and 1.4 for down-dip, against 0.16 for the load.
- **But a free T_U absorbs ~90 % of the load's U.** That load U is nearly uniform: 41 vs 47 mm per m, near vs far.

## (b) Null
Shifting the whole configuration to other dates is right. Gaps:
- **Null winters had normal loads.** A wrongly shaped load in the drought winter leaves residuals an SSE can absorb, and the null cannot see this.
- **Injecting "the observed load" is circular.** It uses the fitted Green's functions.
- **Four regions add trials.** Use the maximum delta-chi2 over regions in every configuration.
- **The comparison is fair only if the inputs match:** same stations, DecJan config, sigma, null set and base (T+load). Report resid and resid+cme.

## (c) Coulomb
- **Receivers:** the swarm (17-19 km) is at the interface depth. Use S0 s1 (vertical, az 72-74, left-lateral) and the slab-top thrust.
- **Friction:** mu' 0.4 and 0.1-0.2. Report delta-tau and delta-sigma_n.
- **Size for the -0.4 mm SSEs:**
  - near-coast: 0.1-7 kPa. The sign depends on where the edge lies, 5-10 km from the swarm; it came out negative in my quick slab-top runs.
  - down-dip and tremor patch: <= 0.7 kPa.
- **Compare with:** tides 0.5 kPa, the triggering threshold ~0.6 kPa, loading of 5-10 kPa/yr.

## (d) Must-fix
- **M1. Load model:** use the per-station E/N/U winter template from the other 10 years, plus an external model (ESMGFZ HYDL/NTOL/NTAL or NLDAS).
- **M2. No free T_U in the primary fit.** Report the predicted U.
- **M3. Slip direction:** test convergence-parallel (az ~235) vs dip-direction slip. Convergence predicts near N of about -0.5 mm; observed +0.05 (sd 0.21).
- **M4. Null and false-detection test:** region-maximum null. Inject a drought load built from a different spatial model into the null windows; require false SSEs <= 10 %.
- **M5. Verify the sign of the tremor-patch Green's function.**
- **M6. Coulomb:** scan the edge distance, exclude cells within 5 km of the swarm, and report a signed range.

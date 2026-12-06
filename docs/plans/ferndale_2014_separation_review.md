# Review: 2014-15 south-interface signal vs M6.8 postseismic (Fable, 2026-12-03)

**GO with changes.** Evidence for locking:
- With the far amplitude, k5 (2013-14) becomes c_near +8.8 mm/yr (z ~8). The S0 pattern cannot carry the far amplitude to the near stations.
- The far fit is poor (chi2/dof 3.8) and its amplitude grows with tau. The far stations want a long-lived ~1-2 mm/yr signal, the size of the Materna et al. (2019) E-W changes. This may be regional coupling.

## (a) Discrimination
**T1 (time shape).**
- Log velocity goes as 1/(t+tau). For tau >= 1000 d it changes < 2x over 0.3-3.5 yr: ~1-2 mm/yr against a 1-yr sigma of ~1.1, so it looks like a ramp. Only tau <~ 300 d separates.
- In Roy & Jackson (R&J) the change is constant 2014-03..2016-12 and reverses at the M6.6. So k7 tests persistence; k8 straddles the reversal (its +0.3 fits R&J).
- k6 -4.0 vs k7 -1.3 +- 1.1 is only ~1.7 sigma of decay.
- Our c_near (x ~20 km, coast) is ~70 km from their patch (x ~92, y ~-49, 28-30 km). This does not contradict their "no decay"; it is probably a different place.
- T1 cannot separate transient locking from postseismic. The best window is the first 3 months: a log with tau = 100 d gives ~2.4x the k6 rate, a ramp gives 1x (~2.4 sigma). The Fortuna swarm overlaps it.

**T2 (viscoelastic).**
- The S0 coseismic offset at the near stations is 10-19 mm. The k6 changes of 1.5-4 mm/yr need 15-30 % relaxation in year 1, i.e. eta ~1e18 Pa s.
- Plausible under the young Gorda plate: the crux.
- PSGRN/PSCMP is right; bound with its fully relaxed limit first (< ~2 mm total excludes it); reproduce Materna's test.

**T3 (seismicity and repeaters).** South band 2012-18 (scratchpad t3count.py):
- ~60 events/yr resolves a ~30 % change over 2 yr.
- Repeaters: 13 in the 26 months before vs 38 in the 26 months after (includes the 2015-16 swarm). Burst-dominated, so low power.

**T4 (vertical).** U sigma is 3.4 mm/yr: ~10 % added weight. A consistency check only.

**T5 (new): R&J onshore patch with our pipeline.**
- It is ~150 km from the M6.8, so there is little postseismic leakage: the cleanest ramp-vs-log test.
- S2 Roy-type recovery: 70 % detection, ~20 % of size. 15-20 mm/yr should give ~3-4 mm/yr.
- Fit a ramp 2014-03..2016-12 (reversing at the M6.6) vs a log.
- Remove the ~14-month ETS events near 123.2 W.

## (b) Order
0. **Cheapest decisive test (hours, existing data):** map the far residuals for k5-k8, then fit the far stations with a regional field + an R&J/Materna coupling term vs the S0 postseismic. Ask whether one amplitude fits near and far.
1. T5.
2. T2 (bound first).
3. T1 with the T2 patterns.
4. T3.
5. T4.

## (c) Must-fix
1. Split L into L-persistent (until 2016-12) and L-transient. L-transient vs P is a spatial question.
2. Replace the free smooth postseismic pattern (it absorbs locking) with physical patterns.
3. Far fit: add the quadratic regional field and seasonal terms (as in S3).
4. T1:
   - end at 2016-12-08 or model the M6.6;
   - add the 2015-01 M5.7;
   - add the 3-month window;
   - cap tau at 1000 d.
5. Synthetic recovery: inject L-transient, regional and R&J-patch cases.
6. Along-strike null (as in S3).
7. T3: decluster and fix the completeness magnitude.
8. Review sci_ffslip_s5_q2014.py first.
9. Verdicts: L-persistent / L-transient-local / regional / P / not separable.

## (d) Go / no-go
- **Step 0:** GO.
- **T5:** GO.
- **T2:** GO (0.5 day build, then VISCO1D).
- **T1:** GO with fixes.
- **T3:** GO, low power.
- **T4:** GO, sensitivity run only.

# Review: plans/fortuna2014_onset_recheck_plan.md (Fable, 2026-12-03)

**Verdict: GO with changes.** The plan reuses reviewed code and keeps ambient noise out, which is right. Five things need
changing before coding:

- The GNSS P1 baseline is contaminated, so the test as written returns ~0.
- The window "ending at the new onset" repeats the old test.
- The swarm onset coincides with the first rain after the record dry spell, and the plan does not mention it.
- The LFE-coda products as named cannot resolve P1.
- The repeater near/far design has almost no data.

## Small checks I ran (read-only)

**GNSS** (near_resid, 55 stations, network median, relative to the mean of 2013-09-01..10-31):

| Window | E (mm) | U (mm) |
|---|---|---|
| Nov 1-27 | +0.03 | +0.54 |
| 60 d before the onset (11-28..01-26) | -0.52 | +0.58 |
| Old tremor window (12-24..01-20) | -0.63 | +1.02 |
| Jan 1-26 | -0.89 | +1.76 |
| P1 | -0.67 | +0.71 |
| P2 | -0.40 | +1.02 |

- 14-day network-median E: about -0.1 until late Nov, -0.28 (Dec 2), -0.49, -0.70, -0.90 (Jan 13; U +2.4), -0.82 (Jan 27),
  -0.35 (Feb 10), -0.61 (Feb 24).
- So the westward motion starts in early December, peaks at the onset, and partly reverses in P1.
- Plan A1 as written gives: P1 minus the 60 d before = E -0.04, N -0.12, U -0.15 mm (the baseline is the excursion itself).
- The window ending at the onset gives E -0.55 vs 60 d before. The old tremor-window result was -0.60, so this is the same
  measurement.

**Rain** (Eureka GHCN):
- 0 mm from 01-12 to 01-28.
- The first rain is **2014-01-29 (13.7 mm), 2 days after the onset**.
- The week of 02-09..02-15 had 95 mm, the same week as the MF peak (164 detections, Feb 10-16).

**MF weekly counts** (swarm_onset_weekly.csv):
- Before 01-27 the counts are not all 0-8: mf_all is 23 (week of 2013-09-09) and **22 (week of 2013-11-25; 9 with ratio ≥ 2,
  5 with ratio ≥ 3, 2 ComCat events in the box)**.
- The NOTES 2026-12-03 line "0-8 before 27 Jan" matches none of the columns.

**LFE-coda geometry**:
- The Shelly families are **64-77 km S of the swarm** (about 40.07 N, 24-28 km depth).
- The nearest receivers are BJES 18 km, B045 18 km and KMPB 19 km from the swarm. B046 is 34 km and KMR is further.

**LFE-coda bins** (bins of 60 days from 2004-01-01; dates are bin centres):
- [2013-11-09, 2014-01-08) and **[2014-01-08, 2014-03-09)**.
- The second bin contains all of P1 and ends 1 day before the M6.8.
- But the srcrcv and pool inversions have **no break at 2014-03-10**: their QUAKES lists only 2021/2022/2024, and the pool
  curves are heavily damped node curves. First-difference smoothing therefore leaks the M6.8 bin into the P1 bin.
- srcrcv receiver-term null sd is 0.04-0.05 %. Bin-to-bin sd of the smoothed series is 0.007-0.012 %, which is over-smoothed
  for a one-bin test.
- The 30-day srcrcv directory is empty.

**Repeater coda**:
- Only **5 pairs** span 01-27 without spanning the M6.8.
- Three of them (1529-1873, 1619-1873, 1851-1873) share the post-onset event 1873 (2014-02-04), in a family at 40.49 N
  124.20 W, **14 km** from the swarm. That is one independent post-onset event.
- The other two are 1225-1876 (46 km) and 1198-1898 (57 km; 1898 is 2014-03-02 18:59, i.e. P2).
- Pairs spanning 03-02 without the M6.8: essentially only 1198-1898.

## Required changes

1. **GNSS reference (A1).**
   - Replace "P1 vs 60 d before" with cumulative offsets from a fixed pre-anomaly reference, 2013-09-01..10-31, for each of
     Nov 1-27, Dec 1-Jan 26, P1 and P2.
   - Build the same-season null exactly the same way (the same calendar windows and the same reference in every other year).
   - Keep "P1 vs 60 d before" only as a secondary result, labelled as measuring the reversal.
2. **The window ending at the onset is not a new test.**
   - It overlaps the old tremor window by 24 of 28 days and gives the same number (-0.55 vs -0.60 mm).
   - Report it as a re-statement. The new GNSS questions are only P1 and the timing (A2).
3. **Rain and the onset.**
   - Put daily Eureka rain on the timeline.
   - State the coincidence plainly: no rain 01-12..01-28, first rain 01-29 (2 d after the onset), and the 95 mm week coincides
     with the MF peak.
   - In P1 the GNSS change is expected to be dominated by reloading. Fit the load model for P1 (expected signs:
     subsidence/eastward reversal) and add window rain as a covariate in the null: regress null-window offsets on window rain
     and report the P1 residual.
   - Do not test a hydrological trigger here. It is a separate science choice for the user (see
     plans/swarm_hydro_trigger_plan.md). Flag it as an observation.
4. **Null bookkeeping.**
   - null_starts() in sci_fortuna2014_gps.py excludes only the old W_DUR ± 60 d. Exclude the whole 2013-09-01..2014-03-10 span
     for every new window length, including the reference.
   - Report same-season p values as k of ~13 years (one window per year at the same calendar offset) as well as k/57. The 57
     overlapping windows are not independent, so "0 of 57" means p ≲ 1/13.
5. **Timing (A2).**
   - Do not bootstrap days (the residuals are strongly autocorrelated).
   - Fit a pre-specified hinge/ramp model (start, end, amplitude) to the daily network-median E and U from 2013-09 to
     2014-03-09.
   - Get the uncertainty and null from the same fit on the same calendar span in every other year, or from a moving-block
     bootstrap with blocks of at least 30 d.
   - Expected answer from the quick look: the motion starts in early Dec and peaks at about 01-20 to 01-27, i.e. before or at
     the onset. Say so if confirmed.
6. **MF timeline.**
   - Say which MF column and threshold defines the onset, and correct the "0-8 per week" statement.
   - Show the late-Nov 2013 burst (week of 11-25) and the week of 09-09 on the timeline.
   - Check whether the 2 ComCat events of the week of 11-25 are at the swarm hypocentre or just inside the 10 × 12 km box.
   - Do not treat late Nov as a second tested onset (no extra p values). Describe it.
   - Redefine P0 as 2013-09-01..10-31. The current P0 (to 12-23) contains the start of the excursion and that burst.
7. **LFE-coda dv/v (B1).**
   - **Geometry and resolution first.**
     - The LFE sources are 64-77 km from the swarm. S+3..S+7 s coda at BJES/B045/KMPB mainly samples the source region and
       the near-receiver crust, not 18 km depth under Fortuna. The test therefore bounds regional or near-receiver changes,
       not the swarm volume.
     - State the expected size: Mw 4.5-5.5 slip at 18-20 km gives strain ~1e-9 to 1e-7, so dv/v ≲ 0.001-0.06 % (η 1e3-1e4).
       This is below the per-station resolution, so a null is expected.
   - **Do not use data/dvv/pool or the smoothed srcrcv series for a one-bin test.** Both are damped and have no 2014-03-10
     break.
   - Use the raw per-(family, station) 60-d measurements: data/sci/ducellier/timelapse/
     swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_joint_*.csv (616 files).
     - Step = bin 2014-02-07 minus bin 2013-12-09, combined per station over families (weighted by err).
     - Null = the same Dec→Feb bin pair in every other year, plus all consecutive bin pairs.
     - Show near (BJES, B045, KMPB) and far stations.
   - Report, per family, the fraction of the LFEs in the 2014-02-07 bin that fall after 01-27. If most are before 01-27, the
     bin does not sample P1.
   - If a smoothed product is still shown, run its injection (QINJ at the 2014-01-08 boundary) and quote the recovery factor.
8. **Repeater coda (B2).**
   - Drop the "pairs spanning 01-27 vs spanning 03-02, near vs far" design. There are 5 pairs, which amounts to 1 independent
     near event, and essentially no pairs span 03-02 cleanly.
   - Replace it with a case study of the 14-km family (1529, 1619, 1851, 1873):
     - 1873 against each earlier event, per station, with the coda8/15/25 lapse-time variants.
     - The pairs among 1529/1619/1851 (none spans the onset) give the scatter.
     - Null: 30-60 d pairs in Dec-Feb of other years from any family within 30 km.
   - Note that 1851-1873 also spans the 01-29 rain. List the 46 and 57 km pairs as far controls and give counts only.
9. **Pre-register the primary results.**
   - Primary results are:
     - (i) the P1 cumulative GNSS offset vs Sep-Oct, with the same-season and rain-adjusted null;
     - (ii) the A2 timing;
     - (iii) the T + fault detection limit for P1.
   - Everything else (A3 model variants, dv/v, repeaters, areal panel) is descriptive.
   - Quote the expected GNSS limit (Fortuna fault ~Mw 5.6 over 60 d; the 34-d P1 is similar or worse) against the swarm's
     summed Mw 3.5, so a null is the expected outcome and is reported as a bound.
10. **Figure.**
    - Leave the ambient-noise dv/v panels (LP pairs, SC 1-3 Hz) out of figures/fortuna2014_onset_recheck.png, per the rule.
    - Add rain, both PNSN tremor bursts (12-24..01-20 and ~02-25..03-02, the latter inside P1), MF counts (all and ratio ≥ 3),
      GNSS E/U network median relative to Sep-Oct, and the near-station LFE-coda bin steps.
    - In NOTES, flag the old noise results (2026-11-30, including the "near-swarm drop at 2014-03-09 below the 5th pct") as
      based on the 03-02 onset. Do not re-analyse them.

## Optional

- B045 borehole strain (data/sci/strain/raw/B045_2014.mseed is cached): P1 areal/shear change vs same-season windows, with
  tides, pressure and rain removed.
- Gauge 2 is dead and rain dominates at weekly scales. The likely bound is only about Mw 5, so this is low priority.

# Review: plans/ferndale_nif_plan.md (NIF, Ferndale fault + joint common mode), 2026-12-02

**Verdict: GO with changes.** The Kalman-filter/RTS design is sound and cheap. Six things must change before coding: the
slip-sense label, which input files to use, the patch layout, how a signal seen only by the near stations is handled, the
station set, and how steps are handled. The rest are smaller fixes.

## Checks run (scratchpad nifrev/ident.py, grad.py, far.py; cutde half-space, nu 0.25, plane az 72.3 through the epicentre)
Patches used: W -15..0, C 0..25, E 25..45 km; shallow 5-15, deep 15-30 km. Numbers are E/N displacement per 10 cm slip.
- **Far stations do not see the fault.** Over the 100 far stations (168-479 km from the epicentre) the median displacement
  is ~0.04 mm per 10 cm on C-deep, against ~1.4 mm rms at the near stations (about 3%). The worst is P154 at 0.30 mm.
  So the joint common mode is pinned by the far stations, and a uniform translation over near + far stations absorbs only
  0-8% of any patch's signal. A translation + planar gradient over the whole network absorbs 1-25%.
  => Separating the common mode from slip is not the problem.
- **The problem is a signal seen only by the near stations.** The ballpark Okada runs (NOTES 2026-12-02) needed a uniform
  translation of the near network: -2.8 mm E, plus deep-west "slip" at 2.8 sigma with the wrong sign. The 2023-24
  westward velocity change decays from about -2.5 mm/yr at 12 km to about 0 at 60-110 km (NOTES 2026-12-01). In a NIF
  whose common mode is pinned by the far stations, such a signal has only three places to go: patch slip, the
  per-station benchmark wobble, or the residuals.
  - If the near stations get a translation of their own (STA13 only), it absorbs 18-42% of the deep patches and 2-33% of
    the shallow ones. With a gradient added it absorbs 32-71%.
  - With all 56 near stations, a translation absorbs only 1-30% and translation + gradient 5-44%.
- **Resolution (sigma 1 mm, noise-weighted SVD).** Singular values in mm per 10 cm:
  - STA13: 21.8 / 14.3 / 4.1 / 3.6 / 2.3 / 0.8.
  - All 56 near stations: 26.7 / 15.7 / 9.5 / 5.5 / 3.1 / 1.5.
  The 3rd-6th patterns gain about 2x with the wider set, so STA13 is the wrong station set for an inversion.
- **Slip sense.** On the ENE plane the 2022 M6.4 is LEFT-lateral:
  - the USGS finite-fault model nc73821036 has strike 254 and a slip-weighted rake of +18;
  - the auxiliary plane of Shelly's mainshock mechanism is 50/87/-21.
  The "right-lateral >= 0" sign in sci_fd_okada_inversion.py and sci_fd_okada_episodes.py moves the north side toward
  -x (WSW). That is left-lateral, i.e. the coseismic sense. The physics in that code is consistent; only the label is
  wrong. The plan's "right-lateral strike slip" inherits the wrong label.
- **Shelly et al.'s 2-month postseismic model is broad slip on the plate interface.** It is a triangular mesh from
  -124.4 to -122.7 E and 39.9 to 40.9 N, with up to 3.3 cm of slip. That is exactly the kind of signal seen only by the
  near stations that a model with only the Ferndale plane would map onto the Ferndale patches.

## Required changes
1. **Slip sense.** Define positive slip as "2022 coseismic sense (left-lateral on the ENE plane)". Check it in code, and
   label it that way in the outputs. Add a one-line NOTES correction: the earlier "RL" Okada results are LL in physical
   terms, and the numbers are unchanged.
2. **Input data.** Both `near_clean.csv.gz` and `near_resid.csv.gz` already have the common mode removed
   (stage_prep: `y = data - cme` before the fit). Use the raw files `data/sci/gnss/raw/tenv3/*.tenv3` with the same
   sigma-outlier cut. Do not use `cme.csv.gz` as the reference for comparison: it was built from base_model residuals that
   have velocity breaks and log terms at 2021-12-20, 2022-12-20 and 2024-12-05 (NOTES 2026-11-30 correction). Compare
   instead with a far-station weighted mean of the NIF's own pre-fit residuals (see test 12c).
3. **Patches.** The proposed x ranges overlap (0..30 and 25..45). Use -15..0, 0..25 and 25..45. Mark the 2022 rupture
   (x 0-30, z 10-25) and the Fortuna patch (x 25-31, z 15-21) on the figure, because they straddle patch edges. Put the
   prior in moment rate (alpha scaled by 1/patch area) so the different patch sizes get comparable priors. The shallow row
   (5-15 km) lies above the slab interface. Treat it as a "shallow / above-interface" test source, not as the same fault,
   and say so.
4. **Signal seen only by the near stations: make it explicit** (this is the main point of the review). Run three model
   variants and report slip only where it is stable across all of them:
   - (a) Ferndale patches only;
   - (b) + 2-4 coarse slab-interface patches (from data/slab/cas_slab2_dep_02.24.18.xyz, as in
     sci_fortuna2014_gps_superpos.py), covering the region of Shelly's postseismic model;
   - (c) + one smooth regional field per epoch for the whole network (translation + planar gradient in E and N,
     random-walk states). This absorbs at most 25% of any patch's signal over near + far stations.
   Do NOT add a translation for the near stations alone: it would absorb up to 70% of the deep patches.
5. **Stations.**
   - Near set: all near stations within about 80-110 km of the epicentre with usable data, not STA13 alone. This
     includes CME5/CME6 (9.5 km, until 2019), P058, P170, CAEU (from 2018), P156, P164, P324, P327 and P793. These
     stations pin any regional field and double the weaker singular values.
   - Far set: thin to about 30-40 stations to keep the state small. Choose them by low WRMS and long records, spread in
     azimuth. Drop sites affected by Central Valley and Santa Clara aquifers (e.g. P265, P267, P268, P275, UCD1, CMOD,
     P309, LUTZ, SLAC). Give the far stations benchmark random-walk states too, so that local signals at far stations do
     not go into the common mode.
6. **Steps and quakes.**
   - Handle ALL steps, equipment and quake, inside the filter as process-noise impulses on one combined state per
     station-component (benchmark wobble + offset), not as separate offset states.
   - Do not pre-fit equipment offsets with post-2021 data: the trajectory model has no transient term, so those offsets
     would be biased.
   - Free offsets only where the predicted coseismic offset (Okada with USGS or W&C sources) is above about 0.5 sigma of
     a binned epoch. NGL lists 11-13 type-2 events per station for 2009-2024, mostly M5.6-6.6 at 40-200 km with
     negligible offsets. Every free offset at the same epoch removes that bin's slip increment network-wide. Note that
     the 2014-03-10 M6.8 lies 8 days after the start of the Fortuna swarm.
7. **Decimation.**
   - Use 5-day means, with bin edges anchored so that each quake date starts a new bin. For a station-specific equipment
     step, drop the bin that straddles the step.
   - Set each bin's sigma from the number of days in it and the station's empirical daily WRMS, times one global scale
     factor (a hyperparameter).
   - Use E and N only in the main run. Leave U out: its noise is 3.3 mm, its hydrology varies between the coast and
     inland, and strike-slip on a vertical plane produces little vertical signal.
8. **Pre-fit.**
   - Velocity and annual/semiannual terms fitted over 2009-01..2021-11 per station is fine, but the stations must be
     treated consistently. Subtract a provisional far-station mean (built the same way) before fitting, so that stations
     with short records (CAEU, P793) do not absorb a different part of the common-mode drift.
   - Start the slip-rate states at 0 with a tight prior, so the filter cannot turn leftover velocity into steady slip.
9. **Noise model.** Random walk + white noise underestimates the flicker-like month-scale wobbles (e.g. P168's 2-3 mm
   excursions). Add one first-order Gauss-Markov state per near station-component (correlation time about 30-90 d, or
   estimated). Check that the normalised innovations per station have chi2 of about 1 and no strong autocorrelation at
   1-10 bins.
10. **Hyperparameters.**
    - A grid maximum-likelihood search over (alpha, tau, sigma scale) is fine. Report the profile likelihood.
    - Expect alpha to go to its lower bound if there is no resolvable slip. That is a valid result, but then slip(t) is
      shrunk to zero.
    - So also report runs at fixed alpha values of 3x and 10x the ML value, and give moment upper bounds from those runs,
      not from the ML run.
11. **M7.0 postseismic and Petrolia.**
    - Main run ends 2024-11-30 (agreed).
    - The variant to 2026-11 should add a Mendocino-fault source (the plane of the USGS finite-fault model nc75095651,
      with a random-walk rate) rather than an empirical "broad pattern". An empirical pattern would be fitted to the same
      data and could absorb Ferndale slip.
    - Use the same Mendocino source after 2021-12-20 in all variants, so that postseismic slip of the Petrolia M6.2
      doublet is not loaded onto the Ferndale patches.
12. **Tests (add to the plan's tests).**
    - (a) **Coseismic check.** Run once with a process-noise jump on the slip states at 2022-12-20 instead of free
      station offsets. The recovered moment and sign on C-deep/C-shallow must give about Mw 6.4 in the coseismic sense.
      This tests the Green's functions, the sign and the data plumbing in one go.
    - (b) **Dose sweep.** Inject log afterslip of Mw 5.4/5.6/5.8/6.0 on the rupture patches, starting at 2022-12-20 and
      at 3 random dates. Report the detection threshold and the leakage into the other patches. Inject the 2014 Fortuna
      synthetic starting 2014-03-02, so that the 2014-03-10 step interacts with it.
    - (c) **Common-mode test.** A uniform injection into near + far stations must go to the common-mode state. The NIF
      common mode must also match a far-station weighted mean of the same pre-fit residuals to within its 1-sigma.
    - (d) **Leakage test of a signal seen only by the near stations** (key). Inject the surface displacements of Shelly's
      postseismic interface model (ps_slip_dist_outfile.txt), and separately a westward field that decays with distance
      (2.5 mm/yr at 12 km falling to 0 at 80 km). Report how much "Ferndale slip" each produces in variants a, b and c.
    - (e) **Random-date null.** Compare smoothed slip increments over 60-d and 1-yr windows at random dates in
      2009-2021 (avoiding 2014-2016) with their formal sigma. The z-values should have sd of about 1; if not, report
      the inflation factor and apply it.
    - (f) **Leave-one-station-out** for P159, P160, P161 and CME5.
13. **Size.** The state is 12 slip + 2-6 regional + about 2-3 per station x (about 25 near + 35 far) = about 200-250
    states, at about 1300 epochs. Storing the filtered and predicted covariances costs about 1 GB at 250 states, which
    is fine. Do not keep 100 far stations with separate offset states: that would push the run to several GB.
14. **Outputs.**
    - Also report smoothed slip/moment increments over the three panel spans (2014, 2016, 2022-24), so the results can be
      compared directly with episodes_summary.csv.
    - Label the run "first look until reviewed" (as planned), and state the expected outcome: the joint common mode
      will be close to a far-station mean. The NIF's added value is consistent uncertainties and the explicit treatment
      of the signal seen only by the near stations (item 4), not a different common mode.

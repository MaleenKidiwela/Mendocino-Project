# Plan: redo the Fortuna 2014 "before the swarm" GNSS and dv/v tests with the new swarm onset (2026-12-03)

User: "Ok" to re-checking the pre-swarm analyses after the reviewed finding that the Fortuna swarm began ~2014-01-27 (template
matching, plans/fortuna_tremor_lfe_vlfe_code_review.md; data/sci/fortuna2014_tremor/swarm_onset_weekly.csv), ~5 weeks before its
first catalogued event (2014-03-02). Earlier tests used 2014-03-02 (and a tremor-chosen GPS window 2013-12-24..2014-01-20).
Rule: no ambient-noise dv/v here (another agent's work). The earlier noise-based Fortuna dv/v (LP 0.1-0.2 Hz pairs, SC 1-3 Hz
single stations; sci_fortuna2014_sc.py, sci_dvv_nearfar_back.py) is NOT redone; it is only flagged as using the old onset.

## Timeline to test
P0 2013-09-01..2013-12-23 (before), T 2013-12-24..2014-01-20 (PNSN deep tremor burst 110 km E; record-dry months),
P1 2014-01-27..2014-03-01 (new precursory swarm phase), P2 2014-03-02..03-09 (catalogued swarm start), M6.8 2014-03-10.

## A. GNSS (reuse reviewed code: scripts/sci_fortuna2014_gps.py, _gps_superpos(_broad).py, sci_areal_panel.py; data/sci/gnss)
1. Station offsets / areal strain: mean(window) - mean(60 d before window) for windows ending at the NEW onset (2014-01-27,
   i.e. 2013-11-28..2014-01-26 vs before) and for P1 (2014-01-27..03-01 vs 60 d before), with the same random-date and
   same-season nulls as before; network median E/N/U and the 13-station areal panel.
2. Is the westward motion (built over ~6 weeks Nov-early Jan, -0.6 mm, top 1 %) BEFORE or DURING the precursory phase? Daily
   network-median E series 2013-10..2014-04 with the onset dates marked; change-point timing with bootstrap.
3. Re-run the model comparison (translation, drought load, Fortuna/Ferndale fault slip, broad deep interface slip) for the window
   ending at the new onset and for P1; detection limits for fault slip in P1.
## B. dv/v without ambient noise
1. LFE-coda dv/v (data/sci/ducellier srcrcv series and data/dvv pool curves): only 60-day bins / monthly resolution -> compare the
   bin covering P1 with neighbours at stations nearest the swarm (B045, B046, KMPB, KMR); report what time resolution allows.
2. Repeater coda dv/v (data/sci/repeater_coda_all station_fit): pairs spanning 2014-01-27 vs pairs spanning 2014-03-02, near
   (<= 30 km of the swarm) vs far stations; small numbers expected -> report counts and limits.
## Outputs
scripts/sci_fortuna2014_onset_recheck.py -> data/sci/fortuna2014_onset/, figures/fortuna2014_onset_recheck.png (timeline with
GNSS E/N/U network median and areal strain, tremor burst, MF swarm counts, rain, dv/v bins). First look until reviewed.

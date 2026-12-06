# Plan: Network Inversion Filter (NIF) for slip on the Ferndale fault, common mode estimated jointly (2026-12-02)

User: "can you do the network inversion filter to remove the common mode in GNSS". Context: ballpark Okada inversions
(scripts/sci_fd_okada_episodes.py, data/sci/ferndale_okada/episodes_summary.csv) found no resolvable slip; a uniform translation
was needed as nuisance; the common-mode correction (CME) applied beforehand in near_clean.csv.gz may leak signal or leave
regional signal. NIF (Segall & Matthews 1997; McGuire & Segall 2003; Fukuda et al. 2004) estimates slip(t) and the common mode
together in one Kalman filter + smoother.

## Data
- Daily GNSS E, N (U optional with lower weight) from scripts/sci_gnss.py products. Use the series BEFORE the common-mode
  correction (check data/sci/gnss/near_resid.csv.gz / cme.csv.gz / raw tenv3 and use the one without CME removed; document).
- Stations: the 13 stations used in the areal panels (STA13 of scripts/sci_areal_panel.py) as the near set, PLUS far stations
  (150-400 km, as used for the CME in scripts/sci_gnss.py) so the common mode is pinned by stations that do not see the fault.
- Span 2009-01 .. 2026-11; decimate to 3- or 5-day means for speed (state noise scaled accordingly). Each station's long-term
  linear velocity (2009-2021) and annual + semiannual terms removed first (fixed), so the filter looks for CHANGES (transients).
  Known equipment offsets (NGL steps file) removed.
## State vector (per epoch)
- Fault: Ferndale vertical plane (az 72.3 deg through the M6.4 epicentre, scripts/poster_ferndale_fault_slip.py), coarse patches
  matched to the resolution test (scripts/sci_fd_areal_sensitivity.py, ~4-5 resolvable patterns): e.g. 3 along strike
  (x -15..0, 0..30, 25..45) x 2 depths (5..15, 15..30 km), right-lateral strike slip; per patch slip and slip rate; slip rate
  random walk (scale alpha, one hyperparameter for all patches) -> smooth slip histories. Green's functions = cutde (Okada-equivalent).
- Common mode: E, N (U) translation per epoch, white noise with large variance (free each epoch).
- Benchmark wobble: random walk per station-component (tau, fixed from the literature ~1-2 mm/sqrt(yr) or estimated).
- Quake steps (2010, 2014, 2019, 2020, 2021, 2022 M6.4, 2024 M7.0 and others in the NGL steps file affecting these stations):
  free per-station offsets at those epochs (large process noise on a per-station offset state), so coseismic jumps do not leak
  into the slip history. Postseismic of the M7.0 (offshore, Mendocino fault) is NOT modelled on the Ferndale plane: either end
  the main run at 2024-11-30 or add one broad nuisance source for it (variant).
## Estimation
- Kalman filter forward + Rauch-Tung-Striebel smoother; hyperparameters (alpha, tau, data sigma scale) by maximising the
  log-likelihood from the innovations over a small grid.
- Outputs: slip(t) and moment(t) per patch with 1-sigma; common-mode series; per-station benchmark terms; residuals;
  predicted triangle areal strain vs observed.
## Tests
- Synthetic recovery: inject a known transient (e.g. Mw 5.8 log afterslip after 2022-12-20 on the rupture patches; a 60-day
  Mw 5.6 slow slip on the Fortuna patch in 2014) into the real data and recover it; and a pure common-mode transient (must go to
  the common-mode state, not to slip).
- Random-date null: the slip history in quiet periods sets the noise level of the slip(t) estimate.
- Compare the common-mode series with the CME of scripts/sci_gnss.py.
## Outputs
scripts/sci_fd_nif.py -> data/sci/ferndale_nif/; figures/fd_nif.png (moment(t) per patch group with the three spans and the
quakes marked; common mode; synthetic recovery). First look until reviewed.

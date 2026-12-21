# E2 protocol (mechanism isolate and shuffle control), declared before any E2 run

Status: written and committed before E2 was run. S8 is frozen by `docs/preregistration_amendment_s8.md`
(SHA-256 `5c682510…b716`); nothing about S8, its forecaster or its constants changes here. No test file is read.

## Sample
Development scenes only (train + validation, from `data/splits/`). **Primary sample: the 21 scenes that are not in
Rung 1's isotonic calibration fold** (11 train fit-fold scenes + 10 validation scenes), so the calibrator never saw them.
Sensitivity: all 31 development scenes. This is a mechanism analysis, not a confirmatory test.

## Arms (each scene; S0 and frozen S8 v2 are run on every arm world, so each gain is paired within an arm)
1. **True history:** the stare capture as is.
2. **Shuffled in-band intercept times:** within each 500 MHz band, the band's pulses keep their count, first and last ToA and
   their multiset of inter-arrival gaps, but the gap order is randomly permuted (burst and period timing destroyed, band rate preserved).
   3 independent draws (seeds 0, 1, 2), averaged within scene.
3. **Rate-matched Poisson surrogate:** per-band pulse counts preserved; every ToA redrawn uniformly on [0, 30 s]
   (`phase3.retime`, fraction 1). 3 draws (seeds 0, 1, 2), averaged within scene.
Scoring (J, POI) uses each arm world's own emitter first-pulse times.

## Quantities
- **Gain** per scene and arm: S8 minus S0, for J and for POI (same arm world).
- **Scene-level Pi_hat (primary):** the locked probe-only estimator applied inside a scene (eps = 2 % and 5 % probe windows, Rung 1 forecasts; 21-37 windows per scene).
  **Sensitivity:** the same index over the scene's pure-probe windows (eps = 100 %, about 330 windows). **Stratum-level:** the locked *pooled* probe-only estimator over the scenes in a stratum.
- **Density terciles:** scene pulse density (pulses per second of the true capture), terciles within the sample.
- **Pi_label** (validation-only scoring quantity, Rung 1) is computed for every sample scene as the estimator check:
  Spearman between scene-level Pi_hat and Pi_label should be positive if Pi_hat tracks predictability.

## E2 conditions (named E2-K1 and E2-K3 here; they are not the K1 and K3 of the pre-registration)
- **E2-K1 (shuffle keeps the gain):** mean gain under shuffled times >= 50 % of mean gain under true history, for J (and separately POI).
  Evaluable only if the true-history mean gain is above 0; otherwise it is reported as "not evaluable: no gain to retain" and no verdict is drawn.
  If met, the claim that timing information produces the gain is not supported.
- **E2-K3 (no dose-response):** Spearman correlation between scene-level Pi_hat and the true-history gain (J, and POI) is <= 0.
  Reported with a bootstrap 95 % CI over scenes (10,000 resamples, seed 0). The verdict uses the point estimate (<= 0 means met), and the CI is reported beside it.

## Reporting
All arms, terciles and both Pi_hat estimators are reported whatever they show. Raw per-scene rows: `results/e2_shuffle.csv`; summary: `results/e2_summary.json`.

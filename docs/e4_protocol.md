# E4 protocol (calibration and exploration budget; Theorems 1-2), declared before the E4 test run

S8 v2 (Rung 1) is frozen by amendment 001 (SHA-256 `5c682510…b716`; isotonic artifact `cfd846eb…11b1`) and is not retuned.
Sample: the 29 non-empty scenes of `results/e1_test_manifest.json` (SHA-256 `8e89524d…53e4`; `config_162` is empty and excluded, as in E1).
These are the scenes E1 and E3 already used, so E4 is a secondary analysis. Primary cell only: 500 MHz, D1 = {0.05, 0.1} s, rho = 0.02 s, K = 1.
Inference: paired bootstrap over scenes, 10,000 resamples, seed 0, 95 % percentile CIs. Monte Carlo ECE null floor: 2,000 draws, 95th percentile, seed 0, 10 equal-width bins.

## Behavior policies
mu = (1 - eps) mu0 + eps pi with **mu0 = frozen S8 v2 (Rung 1)** and pi uniform over the 72 (band, dwell) arms, eps in {0 %, 2 %, 5 %}
(`radar_replay.logger.ProbeMixture`; exact propensity (1 - eps) 1[arm = mu0's arm] + eps/72). A pure-probe reference run (eps = 100 %) gives J(pi) for the budget check.
Seeds: `1000 * scene_index + 10 * eps_index + base_index` (scene_index is the position in the manifest; eps_index 0, 1, 2, 3 for 0 %, 2 %, 5 %, 100 %; base_index 0 for S8, 1-6 for S5a_u, S5a_c, S5b_u, S5b_c, S5c_u, S5c_c).
Forecast of every executed window: Rung 1, i.e. the frozen isotonic map of the Rung 0 hazard, evaluated from the receiver's own history at decision time.

## Measurements for each eps
1. **Calibration** of the executed-dwell binary labels (y = 1[>= 1 pulse]) pooled over scenes: binned ECE with its Monte Carlo null floor, and Brier, for (a) all executed windows and (b) probe windows only (uniform arms).
2. **Window coverage** for S5 coupled and uncoupled (S5a/b/c, `_u` and `_c`, each run as mu0 under the same eps): fraction of forecast-driven dwells with a pulse in the predicted window, against 0.80. **S8 issues no predicted window; its coverage is "not defined".**
3. **Scheduling cost:** J, POI and mean TTFI of the mixture policy; differences from eps = 0 % paired by scene with 95 % CIs.
4. **ESS and IPW stability**, per scene then summarized: importance ratio w = pi / mu = (1/72) / mu clipped at W_max = 1/eps_0 with eps_0 = 2 % (so W_max = 50); the observed maximum ratio (must be <= 1/eps); ESS = (sum w)^2 / sum w^2; raw IPW Pi_hat (all windows, ratio-weighted, Rung 1 forecasts) as median / mean / max over scenes, beside the pooled probe-only Pi_hat (probe windows pooled over scenes). eps = 0 % has no overlap, so IPW is not defined there.

## Labeling and calibration sources (same 29 scenes, 5-fold cross-fitting over scenes: seeded permutation, seed 0)
All sources produce (Rung 0 probability, label) pairs; each is fit by isotonic regression on the training folds and scored on the held-out fold's **probe windows** (eps = 2 % and 5 % runs, pooled), by ECE (with null floor at the same n) and Brier.
- **A: native periodic schedule.** Executed-dwell windows of S0 (eps = 0, no probes), certified binary labels.
- **B: nested sub-window auxiliary labels** from the S0 run's dwells (prefixes, suffixes and shifted windows of each executed dwell). Pulse seen -> 1; resolved lower bound (value 1) -> 1; **silence is censored and unresolved lower bounds (value 0) are excluded, never coded 0.** Forecasts are the Rung 0 hazard for each sub-window from the history before the dwell.
  Because every retained label is 1, this source cannot identify a probability on its own; it is reported as is. **B-naive (contrast only, wrong by design):** censored silence coded 0 and lower bounds coded at their value.
- **C: balanced eps-probe audit set.** Executed-dwell certified labels from the probe windows (eps = 2 % and 5 % runs) of the training folds.
- References: uncalibrated Rung 0, and the frozen Rung 1 artifact.

## Theorem checks (my formalizations: the paper's statements of Theorems 1-2 were not available to me; confirm they match)
**Theorem 1 (finite-sample calibration bound).** For B bins and m windows whose forecasts are calibrated, with probability >= 1 - delta,
ECE_B <= U(m) = sqrt( B ln(2B/delta) / (2m) ). Test (B = 10, delta = 0.05): on probe windows pooled over scenes (arms are drawn uniformly, so windows are as close to i.i.d. as the design allows),
for eps in {2 %, 5 %} and m in {25, 50, 100, 200, 400, 800} (up to the available n), draw 2,000 random subsets of size m, and compute the share with ECE <= U(m).
**Pass** for a forecaster if that share is >= 0.95 at every m. Reported for the frozen Rung 1, for uncalibrated Rung 0, and (to show the assumption failing, not as a pass condition) for S8's own on-policy windows. Also reported: the Monte Carlo null floor next to U(m), and the fitted log-log slope of observed ECE against m (a calibrated forecaster has slope near -0.5).
**Theorem 2 (exploration budget and clipped-IPW variance).** Four clauses, each reported separately:
(a) the maximum importance ratio is <= 1/eps (<= W_max = 50) in every scene; (b) ESS >= (sum w)/W_max in every scene (and ESS <= n);
(c) the relative bootstrap standard deviation of the IPW estimate of the uniform-arm hit rate falls with ESS: Spearman correlation between that SD and 1/sqrt(ESS) across scenes is >= 0.5;
(d) budget: J(mu_eps) >= (1 - eps) J(mu_0) + eps J(pi) - 2 SE, with SE the paired standard error over scenes, i.e. the cost of exploration is no worse than linear in eps. Pass for T2 requires all four clauses.

## Verdict rules
Each clause or theorem is reported "holds" or "fails" exactly as the tests above say. No threshold is changed after seeing results.

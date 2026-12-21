# Diagnostic v2 protocol (branch `diagnostic-v2`), declared before the diagnostics were run

**Status: a separate, post-hoc follow-up study. It is not part of the pre-registered evaluation.** The pre-registration, amendment 001 and every existing result are untouched and S8 is not retuned. Nothing here changes any locked verdict (K1-K5 stay as reported). New outputs go to `results/diagnostic_v2/` and `results/dense_sanity/`. The branch is not merged into `main`.

## 1. Forecaster capability diagnosis on the E5 periodic-comb worlds

**Question:** why does the locked Rung 1 forecaster stay at Pi-hat 1.27-1.36 on worlds whose timing is strongly periodic?
**Worlds:** `radar_replay.e5.make_world` with the four (duty in {0.5, 1.0}) x (jitter in {0, 0.1}) cells, **development seeds 1000-1011** (the E5 evaluation seeds 0-11 are not used; seeds 1000-1004 were used earlier only to look at Pi-hat).
**Windows:** the executed windows of a pure-probe run (eps = 100 %, base S0, rho = 0.02 s, `ProbeMixture` seed = the world seed); every model scores exactly the same windows. Label y = 1[the window intercepts at least one pulse].
**Models** (each forecasts P(y = 1) for window (band, start, tau) using only information available at the window's start):
- **(a) Rung 0:** the renewal-comb hazard from the receiver's *intercepted* pulses only.
- **(b) Rung 1:** (a) followed by the frozen isotonic map (`results/phase3_models/isotonic_rung1.json`).
- **(c) Dense-history Rung 1 (diagnostic, uses ground truth):** the same Rung 0 formula and the same isotonic map, but fed *every true pulse of the band before the window start* instead of only the intercepted ones. It separates observation sparsity from model capacity.
- **(d) Phase-locked baseline (causal):** per band, intercepted pulses are merged into ticks (pulses within 20 ms), the period P in [0.1, 1.0] s (1 ms grid) maximizing the Rayleigh statistic of the tick times is taken with its circular-mean phase and circular spread sigma (at least 4 ticks, else it falls back to the band's Poisson rate 1 - exp(-rate tau)). A window is "predicted" if it overlaps a predicted tick expanded by max(2 sigma P, 5 ms); the probability is the online Laplace-smoothed hit rate of past windows of that band that were predicted (or not predicted), updated after each executed window.
- **Reference:** the clairvoyant forecaster (p = y), Pi-hat by construction.
**Metrics, per cell, pooled over the 12 worlds' windows:** Pi-hat (80 % gain-curve index, `radar_replay.predictability`), Brier score, AUROC (`sklearn.metrics.roc_auc_score`), base hit rate, number of windows; and the median over worlds of Pi-hat. A model "clears the premise" in a cell if its pooled Pi-hat is >= 2.
**Reading:** (a) to (b) isolates the isotonic step; (b) to (c) isolates observation sparsity; (c) versus (d) compares model capacity of the hazard formulation against a period-estimating model.

## 2. Calibrator sensitivity (E3 `loco_w500`)

Calibrators: the frozen Rung 1 artifact and the six leave-one-out fold calibrators in `results/e3_models/` (`loco_w250`, `loco_w500`, `loco_w1000`, `lodo_D1`, `lodo_D2`, `lodo_D3`), plus the uncalibrated Rung 0 as reference. No calibrator is refit.
**Evaluation windows:** the executed windows of the 10 **validation** scenes in `data/phase3_rows.npz` (500 MHz, D1, all five behavior configurations; the calibrators were fit on other data, so these are held out). Reported: Brier score and binned ECE (10 bins) per calibrator, reliability data (10 equal-width bins), the distribution of predictions before and after each map, and the isotonic map itself.
**Effect on S8:** locked S8 v2 is run at the primary cell (500 MHz, D1, rho = 0.02 s) on the 29 non-empty E1 test scenes with each calibrator in place of the frozen artifact and nothing else changed; J(S8) - J(S0) with 95 % paired bootstrap CIs. This reuses the E1 test scenes for a diagnostic and is not a selection step.

## 3. Dense-scene sanity check (`test_stare` files above 30 MiB)

**Selection (fixed here):** from the 182 `stare/test_stare` files above 30 MiB at the pinned revision, five are drawn with `numpy.random.default_rng(0)` from name-sorted strata: one each from (30, 60], (60, 100] and (140, 225] MiB and two from (100, 140] MiB. Their names, sizes and SHA-256 are written to `results/dense_sanity/manifest.json`. Disk budget: stop and report metadata only if the sampled files would exceed 700 MiB.
**Runs:** S0, S5c_c and locked S8 v2 (Rung 1), primary cell, no retuning. **Reported per scene:** file size, emitter count, pulses and pulse density (pulses per second), J, POI, mean TTFI, Pi-hat (Rung 1, pure-probe windows), and wall time and peak resident memory of each run (separate process per run, `psutil`).
Dense scenes are not in the pre-registered sample, so these numbers are exploratory.

## 4. Reporting
`docs/diagnostic_v2_report.md` states what broke in Rung 1, whether dense scenes behave differently, and whether a phase-locked forecaster reaches Pi-hat >= 2, whatever the data show.

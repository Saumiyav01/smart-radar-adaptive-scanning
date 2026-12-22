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

---

## Addendum, 2026-12-22: deviations and a re-run that were not in the original text above
This section was added after the diagnostics were run. The sections above are unchanged and were committed (`2b8aa73`) before any diagnostic ran; this addendum records, in dated form, what then differed from them.

1. **Phase-locked estimator bug fix and re-run (part 1, model d).** The first run of the estimator selected the period at a shoulder of the largest-period Rayleigh peak instead of its top. A unit test (`test_phase_locked_flags_windows_that_hold_a_predicted_tick`, expected period 0.400 s, got 0.4013 s) exposed it, because the estimate fell outside the +-0.5 ms refinement window. The fix groups contiguous near-tie grid points (`R >= R.max() - 0.02`) into runs, takes the arg-max of R inside the last (largest-period) run, then refines. Part 1 was re-run in full on the same development seeds 1000-1011. Result of the re-run against the first run: pooled Pi-hat of model (d) unchanged to two decimals (1.77 / 2.12 / 2.44 / 2.20 for duty/jitter cells 0.5/0, 0.5/0.1, 1/0, 1/0.1); Brier of (d) changed from .0406 to .0405 and from .0500 to .0492 in the first two cells. Models (a), (b), (c) do not use the estimator and were unaffected. The re-run, not the first run, is reported. The first-run values were kept (`forecaster_diagnosis_run1.json` was written to a scratch directory and is not in the repository).
2. **Period grid deviation.** Section 1(d) above specifies a 1 ms grid over [0.1, 1.0] s. The implementation uses a 0.2 ms grid (`numpy.arange(0.1, 1.0, 0.0002)`) followed by a +-0.5 ms refinement on 101 points. The finer grid was needed to resolve periods of a few hundred milliseconds to better than the tick-jitter scale; it can only make the period estimate more accurate than the protocol's grid, and it was not tuned against Pi-hat. This is a deviation from the declared text.
3. **Calibrator comparison (part 2) re-done on validation scenes.** The S8 - S0 column of `calibrator_sensitivity.*` was computed on the 29 E1 test scenes after the E1 and E3 results were known, so it is adaptive. It is retained and relabeled exploratory. The clean version is defined in `docs/k2_and_validation_protocol.md` part B and written to `calibrator_sensitivity_validation.*`.
4. **Dense scenes (part 3).** The 5-scene check above is superseded by the declared n = 20 evaluation in `docs/dense_amendment.md`; the 5 scenes are excluded from that draw.

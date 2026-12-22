# K = 2 evaluation and validation-fold calibrator comparison (branch `diagnostic-v2`), declared before the runs

**Status: post-hoc secondary analyses, not part of the pre-registered evaluation.** Locked files, `main` and existing `results/` are untouched; S8 v2 and Rung 1 are not retuned.

## A. K = 2 dual-channel evaluation
**Scenes:** 15 of the 29 non-empty E1 test scenes, drawn with `numpy.random.default_rng(20260102)` from the name-sorted list: `config_103, 109, 111, 123, 14, 154, 177, 19, 215, 218, 246, 31, 33, 54, 91`. These scenes were already used by E1; K = 2 is therefore a secondary analysis with test-scene reuse, chosen so that K = 1 and K = 2 are compared on identical scenes (the K = 1 numbers are recomputed and must reproduce the E1 values).
**Cell:** 500 MHz, D1, rho = 0.02 s per receiver, retune cost per channel, first tune free. `ReplayEnv(n_channels = 2)`; the environment serves whichever channel frees first.
**Policies (K = 2 adaptations, defined here):**
- **S0:** the native schedule on both receivers; channel 1 uses the same slot times and dwell lengths with its band order rotated by half a cycle, so the two receivers never dwell on the same band in the same slot.
- **S5c (`S5c_c`):** one shared policy instance (shared pulse history and staleness) answers for whichever channel asks; the second receiver therefore sees the first receiver's dwell as already executed. The forecaster is unchanged.
- **Locked S8 v2:** unchanged; its `K = 2` rule multiplies P by the fraction of the window not already covered by the other channel's latest dwell on the same band (already in the frozen code).
No ground truth is used by any policy. The adaptations of S0 and S5c are mine and are not pre-registered.
**Outputs:** `results/k2_eval/` (per scene J, POI, TTFI per policy and K; paired bootstrap 95 % CIs, 10,000 resamples, seed 0, over scenes) for K = 1, K = 2 and the K = 2 minus K = 1 difference per policy, and S8 - S0 at each K. Decision rule: as in the K2 rule, S8 is reported as not beating S0 at a given K if the lower 95 % CI bound of J(S8) - J(S0) is not above 0.

## B. Calibrator sensitivity on validation scenes (replaces the test-scene version as the primary analysis)
The earlier comparison (`results/diagnostic_v2/calibrator_sensitivity.*`) evaluated S8 - S0 for each calibrator on the 29 E1 test scenes, after the test result was known; it stays in the repository, relabeled **exploratory (test scenes, adaptive)**.
**Clean version:** the same seven calibrators (frozen Rung 1, `loco_w250/500/1000`, `lodo_D1/D2/D3`; none is refit), locked S8 v2 otherwise unchanged, on the **10 validation scenes** (`split == val`; none of the calibrators was fit on them) at the primary cell, with S0 on the same scenes; per-calibrator J(S8) - J(S0) with 10,000-resample paired bootstrap 95 % CIs over scenes, plus Brier and ECE on the validation windows. No test scene is opened.
**Caveat declared in advance:** the S8 v2 settings (`eta`, `nu`) were selected on these same 10 validation scenes with the frozen calibrator in place, so the frozen calibrator is favoured and the other six are not; n = 10 gives wide intervals.

## C. Statistical reconciliation
`results/stat_reconciliation.md` explains, from `results/e1_summary.json`, how the K2 interval rule (percentile bootstrap 95 % CI of the S8 - S0 difference), the raw bootstrap p-value and the Holm-adjusted p-value (family of 12 comparisons) relate. No new inference is run.

# E1 protocol (headline evaluation on held-out test scenes), declared before any test file is downloaded

Written and committed before `stare/test_stare` was touched. It fills definitions that `docs/preregistration.md`
(SHA-256 `44e8c81e…10b2`) and amendment 001 (SHA-256 `5c682510…b716`) left open. It changes none of their locked content.
No S0-S8 setting is changed or tuned. E1 is run once. If the runner crashes before writing results, the bug is fixed
without looking at any partial result and the run is repeated; that would be disclosed.

## Test sample
- Source: `stare/test_stare/config_*.h5` at dataset revision `112dd8866f5dff5b015438c26227f7fe152e54d1` (the revision pinned by the pre-registration).
- Pool: test files of at most 30 MiB (the same size scope as development). Sample: 30 files drawn by `numpy.random.default_rng(0).choice`
  over the pool sorted by file name (all of the pool if it has 30 or fewer). The manifest `results/e1_test_manifest.json` records
  names, sizes, per-file SHA-256, pool size, seed and the revision, and is committed before E1 is run.
- `scan/test_scan` is not used. The native schedule for S0 is the one read from the development file `scan/train_scan/config_1.h5` (all development scenes used it).
- The runner refuses to open test files unless `--allow-test` is given and the locked hashes of `docs/preregistration.md` and
  `docs/preregistration_amendment_s8.md` match their `.sha256` files and the isotonic artifact hash appears in the amendment.

## Cell and policies
Primary cell only: 500 MHz bands, D1_native = {0.05, 0.1} s, rho = 0.02 s, K = 1. Other (width, dwell set, rho) cells are not run in E1.
Policies: S0, S1, S2, S3, S4, S4b, S5a/b/c each uncoupled and coupled, S6 (beam oracle), S7 (association oracle),
S8 with Rung 1 (primary) and S8 with Rung 2 (challenger), all as frozen. Seeds: S2 uses seed 0.

## Metrics (per scene, then scene-level)
POI, pulse yield (distinct pulses intercepted), mean TTFI, J, as in the pre-registration. Additionally:
- **Dwell efficiency:** emitters intercepted per second of dwell time (retune and idle excluded).
- **Regret vs S6:** J(S6) - J(policy), per scene (can be negative; S6 is a lower bound on the optimum).
- **Window coverage:** pre-registered for forecast-driven dwells with a predicted window. Only the S5 variants issue one, so it is reported for them
  (pooled fraction of forecast-driven dwells with at least one pulse inside the window, and its deviation from 0.80). **S8 issues no predicted window, so its window coverage is "not defined".**
- **Binned ECE** (10 bins) of per-dwell P(at least one pulse) against the outcome, with the Monte Carlo null floor (2,000 draws, 95th percentile, seed 0), pooled over test scenes, for the policies that forecast (S5 variants, S8 Rung 1, S8 Rung 2).
- **Low-duty tail coverage (definition chosen here):** duty_e = n_pulses_e x mean pulse width_e (microseconds converted to seconds) / 30 s. The tail is the lowest quartile of duty
  pooled over all test emitters. Reported: the POI and mean TTFI of tail emitters, per policy.

## Strata
- **PRI regime** per emitter by `radar_replay.regimes` (constant, stagger, jitter, agile, bursty). The pooled emitter-level POI, mean TTFI and mean utility (1 - L/T) in each regime, with 95 % CIs from bootstrapping scenes.
- **Density tercile:** pulses per second of the true capture, terciles over the test sample.
- Stratified differences vs S0 are paired at the emitter level and bootstrapped over scenes.

## Inference
- Scene-level paired bootstrap, 10,000 resamples, seed 0, percentile 95 % CIs (unadjusted), as pre-registered.
- **Holm correction:** the family is the 12 paired comparisons of S8 (Rung 1) against each of S0, S1, S2, S3, S4, S4b, S5a_u, S5a_c, S5b_u, S5b_c, S5c_u, S5c_c on J.
  The two-sided p-value of a comparison is 2 x min(share of bootstrap resamples with a difference <= 0, share >= 0), floored at 1/10,001; Holm-adjusted p-values are reported.
- **K2 (pre-registered):** met (the claim is falsified) if the lower 95 % CI bound of J(S8, Rung 1) - J(S0) is not above 0.
- **K1 (pre-registered, computed from the same run):** met if the lower 95 % CI bound of J(S6) - J(S0) is not above 0.
- K3 (needs the best-validation baseline), K4 (needs a window coverage S8 does not issue) and K5 (needs the leave-one-out cells) are **not evaluated in E1**.

## Addendum 1 (written after the first E1 run crashed in aggregation, before any E1 result was read)
The first run executed all policies but failed while aggregating, and wrote no summary. The cause is a data property: sampled test scene
`config_162.h5` is an empty capture (0 pulses, 0 emitters), which the aggregation code did not handle. The partial output file was deleted unread.
**Rule (declared before the rerun):** a scene with no emitters carries no emitter-level information (J, POI and TTFI are undefined). It stays in the manifest,
is not run, is excluded from every scene-level statistic and every stratum, and is counted and named in the summary (`n_empty_scenes`, `empty_scenes`).
The rerun is otherwise identical. This is the disclosed repeat the protocol allows.

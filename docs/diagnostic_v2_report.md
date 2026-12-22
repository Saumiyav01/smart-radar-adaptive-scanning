# Diagnostic v2 report

Status: **post-hoc, exploratory follow-up.** It does not change any locked verdict
(K1 not met, K2 met, K3-K5 as reported). It does not modify the pre-registration,
the S8 v2 amendment, the frozen Rung 1 artifact, or any file under the existing
`results/`. The protocol (`docs/diagnostic_v2_protocol.md`) was committed before
the diagnostics were run. Code: `src/radar_replay/diag_v2.py`,
`src/radar_replay/diag_figures.py`; tests: `tests/test_diag_v2.py`.
Outputs: `results/diagnostic_v2/`, `results/dense_sanity/`.

## 1. What broke in Rung 1 on E5 periodic combs

Development seeds 1000-1011 only (12 worlds per cell, 7,601 windows per cell),
pure-probe windows (eps = 100 %, base S0, rho = 0.02 s). Entries are pooled
Pi-hat / Brier / AUROC. "Premise" = Pi-hat >= 2.

| cell | (a) Rung 0 raw | (b) Rung 1 frozen | (c) Rung 1 on dense history | (d) phase-locked | clairvoyant Pi |
|---|---|---|---|---|---|
| duty 0.5, jitter 0 | 1.17 / .0427 / .710 | 1.24 / .0594 / .708 | 15.46 / .0214 / .978 | 1.77 / .0405 / .812 | 18.64 |
| duty 0.5, jitter 0.1 | 1.12 / .0457 / .713 | 1.25 / .0609 / .714 | 7.98 / .0418 / .937 | 2.12 / .0452 / .818 | 17.50 |
| duty 1, jitter 0 | 0.87 / .0542 / .666 | 1.25 / .0719 / .704 | 14.38 / .0168 / .994 | 2.44 / .0492 / .827 | 14.46 |
| duty 1, jitter 0.1 | 0.84 / .0551 / .642 | 1.18 / .0746 / .682 | 9.33 / .0410 / .970 | 2.20 / .0526 / .825 | 14.48 |

Window hit rates are 0.047-0.061.

Findings:

* **The failure is observation sparsity, not model capacity.** The same Rung 1 fed
  every true pulse of the band (an oracle observation bound, not a causal policy)
  reaches Pi-hat 8-15 and AUROC 0.94-0.99. The renewal-comb model class can
  represent these emitters; a policy that only sees what its own dwells intercept
  cannot feed it enough history.
* **The isotonic step is a base-rate mismatch.** It lifts Pi-hat slightly
  (0.84-1.17 to 1.18-1.25) but worsens Brier in all four cells (e.g. .0427 to .0594),
  because the map was fitted on TSRD validation windows (base rate ~0.18) and is
  applied here at a base rate of ~0.05, so it over-predicts.
* **A phase-locked estimator reaches Pi-hat >= 2 in 3 of 4 cells, modestly.**
  Values 2.12-2.44 with AUROC ~0.82; it misses in duty 0.5 / jitter 0 (1.77).
  This is a causal estimator (it sees only intercepted pulses) and is far below the
  clairvoyant 14-19 and the dense bound. So a better forecaster can clear the
  premise on combs, but not by much, and not on every cell.

## 2. Calibrator sensitivity (E3 `loco_w500` question): exploratory, test scenes, **superseded by section 6**

> The S8 - S0 column below was computed on the 29 E1 test scenes after the E1 and E3 results were known (adaptive analysis). It did **not replicate** on the validation scenes (section 6): the ordering of the calibrators changes, and `loco_w500` is the worst there, not the best. Read this section as an exploratory observation only.

Evaluation windows: 18,713 windows from the 10 validation scenes (base rate 0.176),
no test scenes used for calibration. S8-S0 is the E1 primary-cell paired difference on
the 29 test scenes; the frozen calibrator reproduces E1 exactly (max |dJ| = 0.0).
Uncalibrated Rung 0: Brier 0.1209, ECE 0.1017.

| calibrator | knots | Brier | ECE | S8-S0 [95 % CI] |
|---|---|---|---|---|
| frozen Rung 1 | 20 | .1011 | .0099 | -0.036 [-0.071, -0.005] |
| loco_w250 | 16 | .1010 | .0219 | -0.004 [-0.025, +0.016] |
| loco_w500 | 27 | .1009 | .0162 | -0.003 [-0.020, +0.015] |
| loco_w1000 | 29 | .1011 | .0144 | -0.036 [-0.069, -0.007] |
| lodo_D1 | - | .1015 | .0177 | -0.022 [-0.053, +0.005] |
| lodo_D2 | - | .1012 | .0089 | -0.028 [-0.054, -0.001] |
| lodo_D3 | - | .1014 | .0132 | -0.019 [-0.037, -0.002] |

All seven calibrators are essentially equally good calibrators (Brier .1009-.1015),
yet S8-S0 spans -0.036 to -0.003. **Calibration quality does not explain the
S8 deficit; the shape of the map does.** The frozen map has a plateau near 0.51 for
raw p in 0.1-0.35, while several fold maps sit at 0.55-0.65 there. The S8 score
multiplies P by a visit-value term, so the plateau height changes which bands win.
`loco_w500` (and `loco_w250`) bring S8 to statistical parity with S0 on this cell;
that is a sensitivity observation, **not** a new headline: the frozen artifact was
fixed before the test split and the pre-registered verdict stands. Note these
fold-calibrator numbers on the 500 MHz / D1 cell differ from E3's held-out-cell
values for w250 / w1000 / D2 / D3 because the evaluation cell differs.

## 3. Dense-scene sanity check (> 30 MiB)

HF metadata: 250 `test_stare` files, 182 larger than 30 MiB (30.1-221.2 MiB; 55 in
30-60, 56 in 60-100, 71 above 100). None of the 30 manifest scenes exceeded 30 MiB.
Five were sampled by the protocol rule (483.1 MiB total, under the 700 MiB budget),
downloaded at the pinned revision, hashed (`results/dense_sanity/manifest.json`), and
run with S0, S5c (c), and the locked S8 v2 / Rung 1, zero retuning, primary cell.

| scene | MiB | emitters | pulses | pulses/s | Pi-hat | J S0 / S5c / S8 | POI S0 / S5c / S8 | TTFI S0 / S5c / S8 (s) | S8 wall s | peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| config_64 | 41.3 | 62 | 1.19 M | 39.6 k | 1.04 | .879 / .894 / .851 | .903 / .887 / .887 | 3.64 / 3.19 / 4.46 | 7.6 | 227 |
| config_248 | 61.6 | 51 | 1.79 M | 59.7 k | 1.04 | .909 / .900 / .930 | .961 / .941 / .961 | 2.73 / 3.00 / 2.10 | 8.9 | 289 |
| config_156 | 107.6 | 37 | 3.20 M | 106.6 k | 1.06 | .891 / .907 / .891 | .892 / .892 / .946 | 3.26 / 2.78 / 3.26 | 9.5 | 373 |
| config_229 | 118.5 | 65 | 3.46 M | 115.5 k | 1.09 | .920 / .939 / .935 | .938 / .923 / .938 | 2.39 / 1.82 / 1.96 | 9.6 | 380 |
| config_107 | 154.2 | 94 | 4.50 M | 150.0 k | 1.04 | .906 / .902 / .881 | .936 / .915 / .926 | 2.82 / 2.93 / 3.58 | 10.7 | 482 |

Paired differences vs S0 over the five scenes: S5c +0.007 (per scene +0.015, -0.009,
+0.016, +0.019, -0.004); S8 -0.004 (per scene -0.028, +0.021, 0.000, +0.014, -0.026).

* Dense scenes do **not** behave differently in kind: S8 is not better than S0
  (mean -0.004, sign mixed), pure-probe Pi-hat is 1.04-1.09 (below the premise of 2),
  and S0 already reaches J 0.88-0.92. The headline conclusion is not an artifact of
  restricting the evaluation to <= 30 MiB scenes.
* With n = 5 there is no inference here; differences of +-0.03 are within the
  scene-to-scene spread seen in E1. This is a sanity check, not a result.
* Runtime and memory are not a constraint: <= 11 s wall and <= 0.5 GiB peak RSS
  per policy run even at 4.5 M pulses.

## 4. Answers to the three questions

1. **What broke in Rung 1?** Not the model class: with dense history the same
   forecaster is highly predictive. It is starved of observations under causal
   dwelling, and the frozen isotonic map, fitted at a different base rate, degrades
   Brier on E5.
2. **Do dense scenes behave differently?** Not in this 5-scene check.
3. **Can a phase-locked forecaster reach Pi-hat >= 2?** Yes in 3 of 4 comb cells
   (2.12-2.44), no in the fourth (1.77), and always far below clairvoyant.

## 5. Disclosures

* Post-hoc and exploratory; E5 diagnostics use development seeds only. Part 2 reuses
  the 29 E1 test scenes (already consumed by the pre-registered evaluation) to report
  S8-S0 per calibrator, so no calibrator here should be promoted to a headline.
* Dense scenes were not in the pre-registered sample (which was <= 30 MiB).
* The phase-locked estimator ran twice. Run 1 chose a period at a peak shoulder
  (caught by a unit test); run 2 picks the largest-period near-tie peak and refines
  +-0.5 ms. Pi-hat (d) was unchanged to two decimals (1.77 / 2.12 / 2.44 / 2.20);
  Brier (d) changed .0406 to .0405 and .0500 to .0492 in the first two cells. Run 2
  is reported.
* The protocol text says a 1 ms period grid; the implementation uses a 0.2 ms grid
  plus fine refinement.
* Dense-history model (c) uses ground-truth pulses and is an upper bound only.
* The dense-scene Pi-hat is from a pure-probe run per scene; all other numbers use
  the locked configuration, with no retuning.

## 6. Follow-up (second round): clean validation-fold calibrator analysis

Declared in `docs/k2_and_validation_protocol.md` (part B) before the run. The same seven calibrators, locked S8 v2 otherwise unchanged, on the **10 validation scenes** (none was used to fit any calibrator), S0 on the same scenes, 10,000-resample paired bootstrap over scenes. Files: `results/diagnostic_v2/calibrator_sensitivity_validation.{csv,json}`. Mean J(S0) = 0.912. No test scene is opened.

| calibrator | mean J(S8) | S8 - S0 [95 % CI] | scenes S8 > S0 | Brier | ECE |
|---|---|---|---|---|---|
| frozen_rung1 | 0.904 | -0.008 [-0.039, +0.036] | 2/10 | .1011 | .0099 |
| loco_w250 | 0.913 | +0.001 [-0.036, +0.046] | 3/10 | .1010 | .0219 |
| loco_w500 | 0.877 | -0.035 [-0.066, -0.001] | 1/10 | .1009 | .0162 |
| loco_w1000 | 0.887 | -0.025 [-0.063, +0.027] | 1/10 | .1011 | .0144 |
| lodo_D1 | 0.908 | -0.004 [-0.040, +0.049] | 1/10 | .1015 | .0177 |
| lodo_D2 | 0.885 | -0.027 [-0.054, +0.008] | 2/10 | .1012 | .0089 |
| lodo_D3 | 0.889 | -0.024 [-0.057, +0.011] | 2/10 | .1014 | .0132 |

* **The test-scene result does not replicate.** On test scenes `loco_w500` was the best (-0.003) and the frozen map the worst (-0.036). On validation scenes `loco_w500` is the worst (-0.035) and the frozen map is near parity (-0.008). The calibrator ranking is not stable between scene sets, so it is scene-sample noise, not a property of a calibrator. **The statement in section 2 and in the first version of this report that `loco_w500` "brings S8 to parity" should be dropped.**
* No calibrator makes S8 beat S0 on either scene set (no interval is above 0, and S8 beats S0 on only 1-3 of 10 scenes for every calibrator).
* The frozen calibrator's near-parity here is partly selection: S8's `eta` and `nu` were chosen on these 10 scenes with the frozen map in place, which favours it and no other calibrator.
* Brier and ECE remain essentially identical across calibrators (Brier .1009-.1015); calibration quality does not separate them.

## 7. Follow-up (second round): dense scenes, n = 20 (`docs/dense_amendment.md`)

Declared and committed (`2762cba`) before any of the 20 files was downloaded. 20 `test_stare` scenes above 30 MiB, 5 per size stratum, `default_rng(20260101)`, excluding the five sanity-check scenes; 33-200 MiB (the pool's largest file, 221 MiB, was not drawn), 2,071 MiB downloaded. S0, S5c, locked S8 v2, zero retuning, primary cell. 10,000-resample percentile bootstrap over scenes. Files: `results/dense_eval/` (`dense_headline.csv`, `dense_summary.json`, `dense_table.md` per scene, `manifest.json` with SHA-256).

| | S0 | S5c | S8 v2 |
|---|---|---|---|
| J | 0.907 [0.898, 0.916] | 0.915 [0.904, 0.925] | 0.892 [0.876, 0.906] |
| POI | 0.916 [0.902, 0.930] | 0.931 [0.915, 0.947] | 0.924 [0.906, 0.942] |
| mean TTFI, s | 2.79 [2.53, 3.07] | 2.56 [2.26, 2.89] | 3.24 [2.81, 3.71] |
| run time (policy only), s | 0.17 | 2.68 | 2.27 |
| peak RSS, MiB | 363 [313, 416] | 360 [312, 410] | 362 [314, 412] |

Scene properties (mean [95 % CI]): 60.8 emitters [50.6, 70.9], pulse density 101,548 / s [80,408, 123,719]; the longest single run (process wall time including load) was 11.8 s and the largest peak RSS 595 MiB.

| paired difference | mean [95 % CI] | raw bootstrap p | scenes > 0 |
|---|---|---|---|
| J: S8 - S0 | **-0.015 [-0.030, +0.001]** | 0.058 | 5 / 20 |
| POI: S8 - S0 | +0.008 [-0.006, +0.022] | 0.262 | 6 / 20 |
| TTFI: S8 - S0 (s) | +0.45 [-0.01, +0.89] | 0.058 | 15 / 20 worse |
| J: S5c - S0 | +0.008 [-0.000, +0.016] | 0.052 | 12 / 20 |

* **Pi-hat (Rung 1, pure probe) is 1.065 [1.057, 1.076]; 0 of 20 scenes reach 2** (maximum 1.13). Dense scenes do not give Rung 1 usable timing structure.
* **The pre-registered K2 rule, applied to the dense sample, is met** (lower bound -0.030 is not above 0): S8 is not shown to beat S0. The point estimate (-0.015) is smaller in magnitude than in E1 (-0.036) and its interval just includes 0, so the data are compatible with S8 being slightly worse or equal, and not with a gain.
* The five-scene sanity check (mean -0.004) is consistent with this; this n = 20 result supersedes it. Dense scenes do not behave differently from the small scenes in kind: S0 already reaches J 0.91, and S8 does not improve on it.
* Cost is not an obstacle: policy run <= 3 s and peak RSS <= 0.6 GiB on scenes up to 200 MiB.

## 8. Follow-up (second round): K = 2 dual-channel evaluation (`docs/k2_and_validation_protocol.md`, part A)

15 of the 29 E1 test scenes (`default_rng(20260102)`; test-scene reuse, secondary analysis). The K = 1 numbers are recomputed in the same run and reproduce E1 exactly (max |dJ| = 0). `results/k2_eval/` (`k2_scenes.csv`, `k2_summary.json`, `k2_table.md`).

| policy | J, K = 1 | J, K = 2 | K2 - K1 [95 % CI] | POI | TTFI, s |
|---|---|---|---|---|---|
| S0 | 0.906 [0.874, 0.935] | 0.963 [0.951, 0.974] | +0.057 [+0.035, +0.082] | 0.921 -> 0.979 | 2.81 -> 1.10 |
| S5c | 0.890 [0.849, 0.924] | 0.933 [0.904, 0.956] | +0.042 [+0.017, +0.069] | 0.892 -> 0.955 | 3.29 -> 2.02 |
| S8 v2 | 0.837 [0.769, 0.895] | 0.895 [0.832, 0.942] | +0.057 [+0.006, +0.117] | 0.870 -> 0.891 | 4.88 -> 3.16 |

| contrast (J) | K = 1 | K = 2 |
|---|---|---|
| S5c - S0 | -0.016 [-0.064, +0.018] | -0.031 [-0.058, -0.009] |
| S8 - S0 | -0.069 [-0.132, -0.017] | -0.069 [-0.130, -0.026] |

* A second receiver helps every policy by about 0.04-0.06 J, but **S8 does not gain relative to S0** (-0.069 at both K): the K2 rule is met at K = 1 and at K = 2 on this subset.
* On this 15-scene subset S8 - S0 at K = 1 is -0.069, larger than the -0.036 on all 29 scenes; the subset is not representative in that respect, and intervals are wide.
* The K = 2 adaptations of S0 (band order rotated by half a cycle on the second receiver) and S5c (one shared policy) are my own definitions, declared before the run but not pre-registered; the native S0 schedule is a strong K = 2 baseline because it simply covers the band twice as fast. Frozen S8 handles K = 2 through its existing coverage discount.

## 9. Follow-up (second round): statistics and hygiene
* `results/stat_reconciliation.md` reconciles E1's dJ = -0.036, percentile bootstrap 95 % CI [-0.071, -0.005], raw p = 0.015 and Holm-adjusted p = 0.128 and separates the CI-based K2 rule from the familywise-adjusted inference.
* `docs/diagnostic_v2_protocol.md` has a dated addendum on the phase-locked estimator re-run and the 0.2 ms vs 1 ms period grid.
* `.github/workflows/ci.yml` runs `pytest -q` and `python reproduce_all.py --check-hashes` on every push. The raw TSRD captures are gated, so in a clean checkout without them 192 tests pass and 8 skip (marked `skipif`), checked on a fresh clone; locally all 200 pass. `legacy/radar_scheduling.ipynb` holds the early non-causal prototype (`legacy/README.md`).
* `psutil==7.2.2` was added to `requirements.txt` (used for the peak-memory measurement).

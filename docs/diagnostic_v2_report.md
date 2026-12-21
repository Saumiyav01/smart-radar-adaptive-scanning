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

## 2. Calibrator sensitivity (E3 `loco_w500` question)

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

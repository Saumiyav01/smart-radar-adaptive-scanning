# E3 protocol (coupling ablations, retune sweep, generalization, robustness), declared before any E3 run

S8 is frozen (amendment 001, SHA-256 `5c682510…b716`) and is not retuned. The 29 non-empty held-out test scenes of the E1 manifest
(`results/e1_test_manifest.json`, SHA-256 `8e89524d…53e4`; `config_162` is empty and excluded as in E1) are re-used, so **E3 is a set of
secondary analyses on scenes whose E1 result is already known.** Nothing is tuned from E1 or E3 results. No `scan/test_scan` file is used.
Validation scenes appear only in the K5 variance check, as the pre-registration specifies.

## 1. Coupling ablations (primary cell: 500 MHz, D1 = {0.05, 0.1} s, rho = 0.02 s, K = 1)
| Arm | Definition |
|---|---|
| S8 full | frozen S8 v2, Rung 1 |
| Fixed tau | S8 v2 restricted to the shortest dwell, D' = {0.05 s} (no duration adaptation) |
| Point forecast + fixed margin | S5b_u: EWMA point forecast of the next arrival, window of fixed half-width tau_min / 2, no uncertainty, band score ignores rho |
| Uncertainty-sized tau ignoring rho | S8 v2 with tau sized per (band, start offset) as the shortest dwell whose forecast P reaches 0.80 (longest if none does), and **rho dropped from the denominator of G** |
| S8 without rho (single-factor) | S8 v2 with rho dropped from the denominator of G only |
| S5b_c (reference) | residual-quantile-coupled window, band score ignores rho |
| S0 (reference) | native schedule |
The arms differ in more than one factor except "Fixed tau" and "S8 without rho"; the S5 arms also change the band score and the staleness/novelty terms, so they are a ladder, not clean single-factor ablations.
Each arm is compared with S8 full and with S0 (J, POI, mean TTFI), 95 % CIs from the scene bootstrap (10,000, seed 0).

## 2. Retune sweep and break-even rho*
rho in {0, 0.005, 0.02, 0.05, 0.1} s (rho(b, b') = rho for b != b'). Policies: S0, S5c_u, S5c_c, S8 (Rung 1) and S6 (headroom).
For each reference R in {S0, S5c_u, S5c_c}: mean of J(S8) - J(R) over scenes at each rho. **rho* is the point where the mean difference changes sign between two
adjacent swept values, by linear interpolation; if it never changes sign the report says "no crossing in the swept range" and gives the sign at both ends.**
CIs are reported at every grid point, and the crossing is described as statistically supported only if the CIs at the two bracketing points exclude zero on opposite sides.

## 3. Generalization (folds follow `data/splits/loco_channelization.json` and `lodo_dwell_set.json`)
For a held-out cell, S8's forecaster calibrator is refit by isotonic regression on logged executed-dwell outcomes from the **fit cells only**
(the same 10 calibration-fold train scenes and the same five behavior configurations as Phase 3, rho = 0.02 s), then frozen; every other S8 setting is unchanged.
S8 and S0 are then run at the held-out cell on the test scenes. S0 outside the native cell is the uniform cyclic sweep defined in the pre-registration.
- Leave-one-channelization-out at D1: held-out width 250, 500, 1000 MHz (fit on the other two).
- Leave-one-dwell-set-out at 500 MHz: held-out D1 = {0.05, 0.1}, D2 = {0.025, 0.05}, D3 = {0.1, 0.2} (fit on the other two).

## 4. Robustness grid (500 MHz, D1, rho = 0.02 s; S0 and S8 only)
Missed-detection probability m in {0, 0.1, 0.3} x ToA noise sigma in {0, 1 ms, 10 ms}: 9 cells, the 8 non-zero ones perturbed, each with fixed seed 0.
Each pulse is dropped with probability m; Gaussian noise of standard deviation sigma is added to the ToAs of the rest. **The emitter universe and each emitter's first-emission time
come from the unperturbed capture**, so a missed emitter counts as not intercepted rather than disappearing.

## 5. Falsification rules (as in `docs/preregistration.md`)
- **K4:** met if S8's binned ECE exceeds the Monte Carlo null floor **or** its 80 % window coverage lies outside 0.75-0.85. S8 issues no predicted window, so the coverage clause is
  **not evaluable for S8**; the ECE clause is evaluated on the pooled primary-cell forecasts (the same S8 runs as E1, reproduced in this run as a check). If the ECE clause is met, K4 is reported as met via ECE.
- **K5:** met if, in any of the six folds above, the lower 95 % CI bound of J(S8) - J(S0) is not above 0, **or** the validation-variance non-inferiority condition fails:
  the across-scene SD of regret vs S6 for S8 (Rung 1) on the 10 validation scenes must not exceed that of the best causal baseline by more than 20 %
  (best = highest mean validation J among S1, S2, S4, S4b, S5a-c uncoupled and coupled, at the primary cell).
- **K3 (extra, same data):** J(S8) - J(best validation baseline) on the test scenes; met if its lower 95 % CI bound is not above 0.

## 6. Reproduction
`python -m radar_replay.e3 --manifest results/e1_test_manifest.json --allow-test` (a development dry run: `--dry-run N`).

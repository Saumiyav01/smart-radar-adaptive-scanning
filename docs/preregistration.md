# Pre-registration: calibrated dwell scheduling for wideband ESM receivers

Status: **LOCKED at the commit that adds this file.** Its SHA-256 is recorded in `docs/preregistration.sha256`,
committed immediately after this file. The hash cannot sit inside the file it hashes. The file is byte-exact
(`.gitattributes`: `docs/preregistration.md -text`), so the blob in git and the working copy hash identically.

Any change after the lock is an **amendment**: a new commit that adds `docs/amendments/NNN-*.md` stating what changed
and why, with its own hash. This file is never edited in place after the lock.

Code state at writing: commit `1b6ccaa` (harness, baselines S0-S5 and S7, S6 oracle, splits, calibration utilities).
Dataset: `alan-turing-institute/turing-synthetic-radar-dataset`, revision
`112dd8866f5dff5b015438c26227f7fe152e54d1` (tag v1.4.1).

## 0. Items that were not specified by the authors and were proposed by the implementer

These were written to make the protocol complete. They are locked with the rest, but the authors should read them first.
An amendment is the only way to change them after the lock.

| # | Item | Where |
|---|---|---|
| P1 | S8 (proposed method) is **not specified here** (see 5.9). An amendment is required before any test-split evaluation | 5.9 |
| P2 | Falsification conditions K1-K5 (wording and thresholds) | 9 |
| P3 | Binned-ECE settings (10 equal-width bins), null-floor Monte Carlo settings, coverage tolerance 0.75-0.85 | 4, 10 |
| P4 | Validation-variance non-inferiority margin (20 %) | 10 |
| P5 | Dwell sets D2 and D3, retune cost form, retune sweep values | 3 |
| P6 | Bursty regime formula | 6 |
| P7 | Primary analysis cell: 500 MHz, D1, rho = 0.02 s | 8 |
| P8 | Definitions of dwell efficiency and of S1, S2, S4, S4b, S5a-c, S7 internals (constants in 5) | 4, 5 |
| P9 | Train / validation partition (21 / 10, seed 0) and the sampling of the 30 development scenes | 2 |

## 1. Question and claim under test

Whether a scheduler that forecasts the **decision event** (which dwell will change the receiver's picture of the emitter
set) beats periodic and bandit baselines on a joint intercept-latency objective under retune cost and a finite dwell set,
without miscalibrated forecasts. The scheduler is S8 (5.9). The comparison set is S0-S7.

## 2. Data, world and splits

- **World.** One full-band stare capture (ToA-sorted PDWs, 30 s) per scene. Emitter labels are used only post hoc for
  scoring and by the oracles S6 and S7. **Gate 1 fallback (approved):** native scan files cannot be replayed on stare
  files (0 of 17,618 pulses matched in `config_1`; scan and stare are independent realizations of the same transmitter
  library). The experiments therefore run on the stare-only world below, and **S0 is the native periodic schedule
  replayed on that world**.
- **Receiver model.** K = 1 (TSRD native; K = 2 is supported in the harness and reserved for exploratory runs).
  Bands partition [0, 18000] MHz uniformly. A pulse is intercepted iff its ToA (leading edge) lies in
  [s, s + tau) and its frequency lies in the band (half-open; last band closed). Pulse width is ignored.
  No retune or switch field exists in TSRD, so retune cost is a modelling choice (3). The first tune of a channel is free.
  Float tolerance on dwell and horizon boundaries: 1e-12 s. Time unit: seconds.
- **Strict causality.** A scheduler sees only the public receiver description and the PDWs intercepted by its own
  executed dwells. Emitter IDs, true periods and unexecuted pulses never enter a policy. S6 and S7 use ground truth and are
  references, not competitors. Every other scheduler must pass `radar_replay.audit.leakage_audit`.
- **Development scenes.** 31 `train_stare` scenes: `config_1` plus 30 drawn at random (seed 0) from the 687 train files of
  at most 30 MiB (`results/scene_list.json`). **Scope:** these are small scenes (median 15 emitters per scene). Claims are
  limited to scenes of this size until a larger-scene check is run.
- **Splits.** Seeded random partition into 21 train and 10 validation scenes. Manifests with SHA-256 are in
  `data/splits/` (tracked). The SHA-256 of `data/splits/SPLITS_INDEX.json` is
  `b52de0db5881596c476006b0810b5daebdcaeddb7e44afdb490d4976bde04b5a`. It covers the four manifests
  (`scene_split`, `loco_channelization`, `lodo_dwell_set`, `design_grid`). Scene-file hashes are inside `scene_split.json`.
  Validation scenes are used for model selection only after every parameter below is frozen.
- **Leave-one-out structure.** Leave-one-channelization-out (held-out width in {250, 500, 1000} MHz) and
  leave-one-dwell-set-out (held-out set in D1-D3), each fitted on train scenes and evaluated on validation scenes.
- **Test split.** `scan/test_scan` and `stare/test_stare` have **not been downloaded or opened**. Their file counts and total sizes
  appeared in repository listings (metadata only, in the metadata audit), and no test file name or size is used by any code
  here. They are first opened only after this file's hash is committed, and only by the final runner, once.
  No test result may be used to change anything locked here.

## 3. Design factors (paper-defined)

- **Channelizations:** 250, 500 and 1000 MHz (72, 36 and 18 bands). TSRD itself ships 500 MHz only.
- **Dwell sets (seconds):** D1_native = {0.05, 0.1}; D2_short = {0.025, 0.05}; D3_long = {0.1, 0.2}.
- **Retune cost:** rho(b, b') = rho for b != b', 0 for b = b' and for the first tune. Sweep rho in {0, 0.005, 0.02, 0.05} s.
- **S0 outside the native cell.** At 500 MHz with D1, S0 is the native 36-dwell cycle (2.15 s) from t = 0, each dwell
  delayed to the earliest retune-feasible start. In any other (width, D) cell S0 is a uniform cyclic sweep of all bands in
  index order with the dwell in D closest to 2.15 s / n_bands.

## 4. Metrics (per scene, then scene-level paired differences)

Horizon T = 30 s. Emitters: every label with at least one pulse in the capture.

- **POI (emitter level):** mean over emitters of 1[intercepted at least once].
- **Pulse yield:** number of distinct pulses intercepted (de-duplicated across channels by `PostHocScorer`).
- **Latency and mean TTFI:** for emitter e with first pulse at t0_e, L_e = (first intercepted pulse time - t0_e), or
  T - t0_e if never intercepted (censored). Mean TTFI = mean_e L_e.
- **J (objective):** J = mean_e (1 - L_e / T). J is affine in mean TTFI, and J(S6) - J(S0) = TTFI reduction / T.
- **Dwell efficiency:** emitters intercepted per second of dwell time (dwell time excludes retune and idle).
- **Window coverage:** for forecast-driven dwells, the fraction in which at least one pulse arrives inside the predicted
  window [t_hat - w, t_hat + w]. Target **0.80**. Reported with its deviation from 0.80. Accepted band 0.75-0.85.
- **Regret vs S6:** J(S6) - J(policy) per scene (S6 is a lower bound on the optimum, so regret can be negative).
- **Binned ECE:** equal-width bins, 10 bins on [0, 1], over the policy's per-dwell forecasts p_hit (probability that the
  dwell intercepts at least one pulse) against the realized outcome. Always reported with the Monte Carlo null floor (10).

## 5. Scheduler list (S0-S8)

Shared constants: staleness weight v_b(t) = 1 + eta * min(1, (t - L_b) / T_ref) with **eta = 1.0, T_ref = 2.15 s**,
L_b = end of the last dwell on band b. EWMA alpha = 0.3. All policies stop when the next dwell would pass the horizon.
Constants are not tuned.

1. **S0** native periodic schedule replayed on the stare world (3).
2. **S1** round-robin: bands in index order, dwell = min(D).
3. **S2** random: uniform random band each dwell, dwell = min(D), seeded.
4. **S3** (cautionary arm): visit every band once in index order, then argmax of (EWMA pulse rate of band) x v_b(t),
   dwell = min(D). Camping is expected and is not an error.
5. **S4** per-band sliding-window UCB: reward 1 if the dwell intercepts at least one pulse; window 20 rewards per band;
   index = mean + sqrt(2 ln N / n_b); unvisited bands first; dwell = min(D).
6. **S4b** contextual bandit (LinUCB, shared linear model, alpha 0.5, ridge 1) over arms (band, dwell in D), features
   [1, band hit-rate EWMA, log2(tau / tau_min), capped staleness, scaled visit count]; reward = 1[pulse] / (tau / tau_min).
7. **S5a-c** band-level arrival forecasters, with no emitter association (gaps are between consecutive intercepted pulses
   in a band): S5a last gap, S5b EWMA gap, S5c modal gap of a log-gap histogram (71 edges, 1 us to 10 s). Forecast
   t_hat = last pulse + k * gap, k the smallest integer with t_hat >= now. Each has two variants: **uncoupled** (`_u`;
   window half-width = tau_min / 2) and **residual-quantile coupled** (`_c`; half-width = 80 % quantile of the last 50
   absolute arrival errors, misses counted as 2 x half-width, clipped to [tau_min / 2, max(D) / 2], dwell = smallest
   element of D covering the window). Band score = v_b / (tau_min + wait), wait capped at 0.5 s; unvisited bands first.
   Each logs p_hit (hit-rate EWMA, alpha 0.2), the hit, and window coverage.
8. **S6** full-future oracle: beam search (width 5, branch 4, score = gain so far + optimistic remainder) with
   rate-greedy and S0 as embedded candidates, so J(S6) >= J(S0) by construction. It is a lower bound on the optimum.
9. **S7** association-oracle reference: S4's UCB with reward = 1 if the dwell intercepts an emitter ID not seen before,
   using ground-truth IDs. It is a reference for what perfect association buys. **It is not a proven upper bound.**
10. **S8** proposed method (forecast the decision event, calibrated). **Its algorithm, features and hyper-parameters are
    not specified in this file.** An amendment containing them must be committed and hashed before S8 is evaluated on
    any test data. Until then S8 may be developed on train scenes and compared on validation scenes only.

## 6. Regime rule (post-hoc stratification only; never a policy input)

`pri_config.pri_mode`: Fixed -> **constant**, Staggered -> **stagger**, Jittered -> **jitter**, SwitchDwell -> **agile**.
**Bursty** (data-derived, takes precedence): for an emitter with at least 20 pulses, let g be its inter-arrival gaps,
m = median(g) and L = {g_i > 5 m}. The emitter is bursty iff |L| >= 3 and sum(L) >= 0.5 x (last ToA - first ToA).

## 7. Populations

- **Primary (Gate 2, updated rule):** a scene is primary iff the lower 95 % CI (paired bootstrap over emitters) of
  J(S6) - J(S0) is above 0. TTFI is the supporting metric. **Secondary:** all scenes.
- **POI is reported separately** and is not part of the primary rule: S0 already reaches POI = 1.0 in 14-18 of 31 development scenes
  (18, 16, 14, 14 at rho = 0, 0.005, 0.02, 0.05), so POI has no room to improve there.
- Development result (not confirmatory): 30, 28, 28 and 27 of 31 scenes are primary at the four rho values
  (`results/p0_report.md`, `results/p0_multiscene.json`).

## 8. Statistics

- Unit of analysis: the scene. Scene-level paired differences (policy - reference), bootstrapped over scenes
  (10,000 resamples, seed 0, percentile 95 % CI). Within-scene intervals bootstrap emitters the same way.
- **Primary analysis cell:** 500 MHz, D1_native, rho = 0.02 s, K = 1. All other cells are secondary and reported in full.
  No multiplicity correction is applied across secondary cells. They are described, not tested.
- Selecting the primary population on the same scenes that are then summarized is optimistic. Confirmatory
  claims use held-out scenes only.

## 9. Falsification conditions (any one, if met on held-out scenes, is reported as a falsification)

- **K1 (no headroom):** over the primary population at the primary cell, the lower 95 % CI of the S6 - S0 difference in J is not above 0.
- **K2 (no gain over periodic):** the lower 95 % CI of the S8 - S0 difference in J is not above 0 at the primary cell.
- **K3 (no gain over the strongest causal baseline):** the lower 95 % CI of the S8 minus best-causal-baseline difference in J
  is not above 0, where best causal baseline = the member of {S1, S2, S4, S4b, S5a-c (u and c)} with the highest mean J on
  the validation scenes (chosen before test).
- **K4 (miscalibration):** S8's binned ECE exceeds the Monte Carlo null floor (10), or its 80 % window coverage lies outside 0.75-0.85.
- **K5 (no generalization or no stability):** in any leave-one-channelization-out or leave-one-dwell-set-out fold the lower
  95 % CI of the S8 - S0 difference in J is not above 0, or the variance non-inferiority condition (10) fails.

A falsification is reported as such. It is not reinterpreted after the fact.

## 10. Monte Carlo ECE null floor and variance non-inferiority

- **ECE null floor:** for the n forecasts p_i that the policy issued, simulate y_i ~ Bernoulli(p_i) 2,000 times, compute the
  10-bin ECE each time, and take the 95th percentile (seed 0). That is the ECE a perfectly calibrated forecaster would
  exceed only 5 % of the time at this n. Observed ECE at or below the floor is not evidence of miscalibration.
- **Validation-variance non-inferiority:** the across-scene standard deviation of regret vs S6 on validation scenes for S8
  must not exceed that of the best causal baseline (K3) by more than 20 % (margin delta = 0.20).

## 11. Disclosure: what was seen before this lock

- Gates 1-3 and the oracle were run on the 31 development scenes (`results/p0_report.md`). The Gate 3 camping rule was
  fixed in code after a single smoke run of S3 on one scene (`config_1002`) and before the 31-scene run.
- All baselines S0-S5 and S7 were run once on that scene as a smoke test, and on two validation scenes (the first two in the manifest)
  for run-cleanliness and leakage checks only. Their metrics were not used to change any constant. S4b performs poorly on that
  scene (it favours short dwells and busy bands) and is **frozen as written**.
- The first greedy oracle credited a `t0/T` bonus that is not part of the marginal gain. It was fixed before the multi-scene
  results.
- No test file has been downloaded or read. Test file counts and sizes were seen in repository listings (metadata only).

## 12. Reproduction

```
pip install -r requirements.txt
python -m pytest -q
PYTHONPATH=src python -m radar_replay.fidelity --json results/gate1_fidelity.json
PYTHONPATH=src python -m radar_replay.p0 --json results/p0_multiscene.json
PYTHONPATH=src python -m radar_replay.splits          # regenerates and verifies data/splits/
```

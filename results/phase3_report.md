# Phase 3 report: forecaster ladder, predictability index, S8

Everything here uses the 21 train / 10 validation scenes (`data/splits/`). **No test file was touched.** Primary cell:
500 MHz, D1_native = {0.05, 0.1} s, rho = 0.02 s, K = 1. Raw output: `results/phase3.json`
(`PYTHONPATH=src python -m radar_replay.phase3`). Validation numbers are development evidence, not confirmatory.

## 3.1 Logger, nested labels, balanced epsilon-probes

- **Behavior policy** mu = (1 - eps) mu0 + eps pi, pi uniform over the 72 (band, dwell) arms. Five configurations per scene:
  S0 at eps = 0, 2 %, 5 %; S2 (random) at eps = 0; S0 at eps = 100 % (pure probe, reference).
  58,009 executed-dwell rows over 31 scenes.
- **Propensities** are exact: base arm 1 - eps + eps/72, probe arm eps/72. The importance ratio pi/mu never exceeds 1/eps,
  so the clip at W_max = 1/eps_0 = 50 never binds for eps >= 2 %.
- **Certified audit set:** the executed dwell's binary outcome y = 1[>= 1 pulse] (stored separately).
- **Auxiliary nested sub-window labels:** positive 7,139; **censored** 16,951
  (silence is never coded 0); lower-bound 232,036 (of which 38,203 have value 1,
  which resolves the label as positive). The auxiliary labels are logged and tested but **not used to fit any rung**.

## 3.2 Forecaster ladder (validation scenes, executed-dwell windows, 18,713 windows, base rate 0.176)

Target: Y = 1[dwell (b, s, tau) intercepts >= 1 pulse]. Constant base-rate Brier = 0.1452.

| Rung | Brier | binned ECE | MC null floor |
|---|---:|---:|---:|
| 0 renewal-comb hazard | 0.1209 | 0.1017 | 0.0045 |
| 1 + isotonic (fit on independent fold, frozen) | 0.1011 | 0.0099 | 0.0059 |
| 2 gradient-boosted trees (challenger) | 0.0472 | 0.0080 | 0.0054 |

Brier reduction (higher rung better), mean over scenes [95 % CI over 10 validation scenes]:
Rung 0 -> 1 +0.0199 [+0.0106, +0.0295]; Rung 1 -> 2 +0.0539 [+0.0362, +0.0730]; Rung 0 -> 2 +0.0738 [+0.0478, +0.1009].

**Winner: Rung 2** (the only rung rule: a higher rung ships only if its Brier reduction CI excludes 0 against every lower rung).
By configuration (Brier, Rung 0 / 1 / 2): 

| Behavior configuration | R0 | R1 | R2 |
|---|---:|---:|---:|
| S0_eps0.0 | 0.0807 | 0.0696 | 0.0474 |
| S0_eps0.02 | 0.1044 | 0.0843 | 0.0454 |
| S0_eps0.05 | 0.1321 | 0.1073 | 0.0485 |
| S2_eps0.0 | 0.1518 | 0.1278 | 0.0464 |
| S0_eps1.0 | 0.1329 | 0.1144 | 0.0485 |

Caveats, and one that matters:

- **Rung 2's gain is not shown to come from arrival timing.** Ablation on validation (Brier): full Rung 2
  0.0472; trees on persistence features only (tau, rate, hit-rate EWMA, visits, staleness)
  0.0524; trees on timing features only (elapsed time, gap statistics)
  0.0526. Either group alone captures most of the gain, and the two overlap as proxies for "how busy this band has been".
  The raw hit-rate used as a probability gets 0.1021 (ECE 0.1626). So the ladder shows a
  better *calibrated hit-probability* forecast, not that timing is predictable.
- **Rungs 1 and 2 are above the ECE null floor** (0.0099 and 0.0080 vs 0.0059 and 0.0054) although far below Rung 0 (0.102 vs 0.0045).
- Evaluation windows come from the behavior mixture (S0 / S2 / probes), not from S8's own dwells. No on-policy calibration check has been run.
- Rung 2 is a gradient-boosted tree (scikit-learn), not a GRU. No GRU was tried.

## 3.3 Predictability index (my reading of Pi_hat = 0.8 / F_hat; to be confirmed)

Definition: rank windows by forecast p; F_hat = smallest share of window-time that captures 80 % of the hits (interpolated);
Pi_hat = 0.8 / F_hat. Pi = 1 means no better than timing windows blindly. All values use the **shipped Rung 2** forecasts.

| Windows | Train (21 scenes) | Validation (10 scenes) |
|---|---|---|
| Native schedule S0, eps = 0, Pi_hat | 4.52 [2.82, 7.29] | 5.44 [2.90, 9.33] |
| Pure probe pi (eps = 100 %), Pi_hat (reference) | 10.93 [3.50, 23.40] | 7.19 [3.18, 12.82] |
| **Pi_hat_IPW, eps = 2 %** (as specified) | 516 [34, 1357] | 191 [3, 564] |
| **Pi_hat_IPW, eps = 5 %** (as specified) | 306 [5, 859] | 4.6 [2.6, 7.2] |
| Probe windows only, eps = 2 % and 5 %, pooled | 5.57 (n = 564) | 4.04 (n = 293) |
| Pure probe, pooled | 4.62 | 4.81 |
| **Pi_label** (validation only; full band x start grid, outcomes from the complete capture) | n/a | 17.7 [4.5, 38.1] |

- **The IPW estimator as specified fails its reference check.** At eps = 2-5 % it returns Pi in the hundreds on train scenes whose pure-probe
  value is about 10; across the 31 scenes the mean absolute gap to the pure-probe reference is 203. Weights span a 3,600x range
  (1/72 for base arms, 50 for probes), so roughly 10 probe windows per scene carry all the weight. The pooled **probe-only** estimator (probes are uniform
  over arms, so it targets the same distribution) tracks the pure-probe reference (5.6 vs 4.6 on train, 4.0 vs 4.8 on validation).
  I did not substitute it as the primary estimator, because that is your decision.
- **Native-schedule reference check:** the native schedule's own Pi (4.5 train, 5.4 validation) is in the same range as the pure-probe value, so the forecaster is not
  specific to where the native schedule happens to look.
- Pi_label (about 18, wide CI, one scene at 103) comes from a different window population (every band and start, mostly empty windows) and is not comparable with the executed-window values.
- Because of the Rung 2 ablation, a Pi well above 1 should be read as "hits concentrate in predictably busy bands", not as arrival-time predictability.

## 3.3 Scheduler S8 (as specified: G = v_b(t) P_b(s, tau) / (tau + rho(b, b')))

Start offsets {0, 0.05, 0.1, 0.2} s after the earliest feasible start; ties go to the earliest start, shortest dwell, lowest band;
K = 2 multiplies P by the fraction of the window not already covered by the other channel's latest dwell on that band.

**Leakage audit: PASS.** The S8 transcript is identical between the real world and a counterfactual world with every label replaced and every
pulse outside executed windows changed: 3 validation scenes at K = 1 and 1 at K = 2 (4 of 4 invariant), plus the synthetic
audits in `tests/test_forecast_s8.py`. S8's actions never depend on emitter IDs or unexecuted pulses.

**Performance on the 10 validation scenes: S8 as specified is worse than S0, in every scene.**

| Policy | POI | Mean TTFI (s) | J | Top-3 band dwell share |
|---|---:|---:|---:|---:|
| S0 | 0.928 | 2.64 | 0.912 | 0.15 |
| S1 | 0.905 | 3.17 | 0.894 | 0.08 |
| S3 | 0.281 | 15.23 | 0.492 | 0.94 |
| S4 | 0.838 | 3.71 | 0.876 | 0.52 |
| S5b_c | 0.952 | 2.05 | 0.932 | 0.12 |
| S8 | 0.453 | 12.18 | 0.594 | 0.85 |

S8 - S0: dJ = -0.318 [-0.394, -0.234] (S8 below S0 in 10 of 10 scenes).
- **Cause (diagnosed, not tuned):** S8 camps. Across the 10 validation scenes its top-3-band dwell share is 0.85 on average (per scene 0.46-0.94), against 0.15 for S0 and 0.94 for S3. A 3-scene check with Rung 0, 1 and 2 forecasters gave 0.48-0.92, so it is not specific to the shipped rung.
  G rewards the probability that a dwell intercepts *any* pulse, and busy bands always score high, however well the forecast is calibrated.
  Nothing in G values *new* information (a first intercept of an emitter), which is what J scores.
- If this held on test, K2 (no gain over S0) and K3 (no gain over the best causal baseline) in the preregistration would be falsified.
  I did not change G, since it is the specification you gave. This is the main issue for the S8 amendment.

**Fallback toward staleness-weighted rate scheduling: NOT confirmed on real scenes.** I measured how often S8's band equals the staleness-weighted
rate-greedy band as a growing fraction of pulses is re-timed uniformly (keeps band rates, destroys timing). Agreement should rise with the fraction.

| Fraction re-timed | Rung 0 (10 scenes): vs raw-rate / vs saturating-rate | Shipped Rung 2 (3 scenes): vs raw-rate / vs saturating-rate |
|---:|---|---|
| 0.0 | 0.81 / 0.88 | 0.93 / 0.69 |
| 0.25 | 0.55 / 0.44 | 0.15 / 0.13 |
| 0.5 | 0.55 / 0.54 | 0.14 / 0.14 |
| 0.75 | 0.42 / 0.41 | 0.16 / 0.21 |
| 1.0 | 0.45 / 0.40 | 0.23 / 0.17 |

Agreement is highest on the intact scenes and falls when timing is destroyed (the opposite of the intended behaviour). It does pass in the unit
test on a clean synthetic Poisson world with well-separated band rates (agreement above 0.85 with Rung 0). With real scenes, many bands have
similar rates and thin gap histories, and the empirical-survival estimate is noisy, so S8 chases estimation noise. Rung 2 departs further because
its probability is a learned hit-rate, not a Poisson one.

## Open issues and decisions needed

1. **S8's objective (G) does not value new information** and underperforms S0 on validation. The amendment cannot sensibly freeze it as is.
2. **Pi definitions** (F_hat, Pi_hat_IPW target, Pi_label) are my readings. The specified IPW estimator is unusable at eps <= 5 % with about 400 dwells per scene.
3. Rung 2's gain is not attributable to timing (ablation), which bears on the paper's premise.
4. Fallback property fails on real scenes.
5. Rungs 1 and 2 are slightly above the ECE null floor.
6. The S8 preregistration amendment has not been written or committed.

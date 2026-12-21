# Amendment 001 to the pre-registration: frozen definition of S8, and the primary Pi estimator

Status: **LOCKED at the commit that adds this file.** Its SHA-256 is recorded in
`docs/preregistration_amendment_s8.sha256`, committed immediately after. Both files are byte-exact and LF-only
(`.gitattributes`: `-text`). This amendment changes nothing in `docs/preregistration.md`
(SHA-256 `44e8c81e51070b3a237046c039f7731f6aff8556846df3af771195b3115410b2`) except what is stated in section 5. It is not edited in place after the lock.

Code state: commit `a7dcebc`. Dataset revision `112dd8866f5dff5b015438c26227f7fe152e54d1`.
**No test file has been downloaded or opened as of this amendment.**

## 1. What this amendment does

- Resolves item P1 of the pre-registration (section 0): S8 was "not specified". Section 2 specifies it.
- Locks the primary predictability-index estimator (section 3) and demotes the IPW estimator to a diagnostic.
- Discloses that S8's staleness and novelty settings were chosen on the 10 validation scenes after S8 v1 failed there (section 4).

## 2. S8, frozen

**Event and forecast.** For a dwell (band b, start s, length tau): Y = 1[the dwell intercepts at least one pulse].
S8 maximises, over bands b, dwells tau in D and start offsets {0, 0.05, 0.1, 0.2} s after the earliest retune-feasible start,

    G_b(s, tau) = ( v_b(t) * P_b(s, tau) + nu * 1[band b never visited] ) / ( tau + rho(b_current, b) )

- **v_b(t) = 1 + eta * (t - L_b) / T_ref**, unbounded, with **eta = 5.0** and **T_ref = 2.15 s**;
  L_b is the end of the last dwell on band b (0 if never visited); t is the channel's current free time.
- **nu = 1.0** (novelty bonus; there is no separate initial sweep). Ties go to the earliest start, then the shortest dwell, then the lowest band.
- **K = 2:** P_b is multiplied by the fraction of the window not already covered by the other channel's latest dwell on the same band.
- Policy inputs are the public receiver description and S8's own observations only. Leakage audits are in section 4.
- Implementation: `radar_replay.s8.frozen_s8` with `FROZEN_V2 = {eta: 5.0, capped: False, nu: 1.0}`.
- **This replaces the staleness constants (eta = 1, capped) of pre-registration section 5 for S8 only.** S3 (the cautionary arm) and S5 keep eta = 1, capped, T_ref = 2.15 s.

**Primary forecaster: Rung 1.**
- *Rung 0 (renewal-comb hazard):* P = 1 - S_b(e + tau) / S_b(e), e = time since the band's last intercepted pulse, S_b = smoothed empirical survival
  function of the band's intercepted inter-pulse gaps (prior mass 0.5; at least 5 gaps; last 2,000 gaps). With fewer gaps, or e beyond the longest
  gap, P = 1 - exp(-rate_b * tau) with rate_b = (pulses + 0.5) / (dwell seconds + 1).
- *Rung 1:* Rung 0 followed by isotonic regression of the outcome on Rung 0's p, fit once and frozen. Frozen artifact
  `results/phase3_models/isotonic_rung1.json`, SHA-256 `cfd846eb78cff877166a1f98466d5ad4d9f1768ead07326a02c6ec16386911b1`.
- *Fit data:* executed-dwell outcomes from 10 train scenes (calibration fold: 1112, 119, 1601, 1684, 229, 2356, 2399, 587, 755, 821), collected under the behavior mixtures
  S0 at probe dose eps = 0, 2 %, 5 %, 100 %, and S2 at eps = 0 (500 MHz, D1, rho = 0.02 s). Rung 2's fit fold is the other 11 train scenes.

**Challenger: Rung 2 (secondary, always reported beside Rung 1, never primary).** Gradient-boosted trees (scikit-learn HistGradientBoosting,
max depth 3, 120 iterations, learning rate 0.05, min leaf 40, seed 0) on [logit of Rung 1's p, timing and persistence features]. It is described
as a challenger because its Brier gain is not attributable to arrival timing (persistence-only trees reach nearly the same Brier; `results/phase3_report.md`).

## 3. Predictability index

Definition as implemented in `radar_replay.predictability`: windows ranked by forecast p; F_hat is the smallest share of window-time that captures 80 %
of the hits (interpolated); Pi_hat = 0.8 / F_hat. Pi = 1 means no better than timing windows blindly.

- **Primary estimator (locked): the pooled probe-only estimator.** Pi_hat over all probe windows (eps = 2 % and 5 % runs) pooled across scenes. Probes are uniform over
  the 72 (band, dwell) arms, so it targets the balanced-arm distribution without importance weights.
- **Diagnostic only: Pi_hat_IPW** (importance ratio pi / mu, clipped at 1 / eps_0 = 50). It is unstable here and is logged as a variance diagnostic, not an estimate to report as a result.
- **Pi_label** stays validation / scoring only and is never a policy input.

Evidence (Rung 2 forecasts, Phase 3; `results/phase3.json`):

| | Train (21 scenes) | Validation (10 scenes) |
|---|---:|---:|
| Pooled probe-only Pi_hat (n windows) | 5.57 (564) | 4.04 (293) |
| Pure-probe reference (eps = 100 %, pooled) | 4.62 | 4.81 |
| IPW diagnostic, eps = 2 % (scene mean) | 516 | 191 |
| IPW diagnostic, eps = 5 % (scene mean) | 306 | 4.6 |

Over the 31 scenes the IPW estimate is on average 203 away from the pure-probe reference. These Pi values were computed with Rung 2; they must be recomputed with Rung 1
before any Pi is reported for S8, and that recomputation has not been done.

## 4. Disclosure: the validation-driven fix

- **Phase 3 result.** S8 v1 (hard initial sweep, eta = 1 capped, no bonus), run with the Rung 2 forecaster that Phase 3 shipped, scored J = 0.594 on the 10 validation scenes
  against 0.912 for S0, below S0 in every scene, with a top-3 band dwell share of 0.846 (S0: 0.147). It camped on busy bands. With the Rung 1 forecaster the same v1 gives
  J = 0.652 and top-3 share 0.820 (first row of the grid below).
- **Selection rule, written into `radar_replay.phase3b` before any result was seen.** Grid: eta in {1, 2, 5, 10, 20} x staleness {capped at 1, unbounded}, nu = 1.0, Rung 1.
  Eligible: mean top-3 dwell share <= 0.35. Choose the highest mean validation J among eligible settings; within 0.005 of it, the simplest (capped before unbounded, then smaller eta).
- **Grid on the 10 validation scenes (Rung 1):**

| Setting | J | POI | Mean TTFI (s) | Top-3 share | |
|---|---:|---:|---:|---:|---|
| v1 (Phase 3: hard sweep, eta 1, capped, no bonus) | 0.652 | 0.529 | 10.43 | 0.820 |  |
| eta=1,capped,nu=1.0 | 0.668 | 0.549 | 9.96 | 0.790 |  |
| eta=1,unbounded,nu=1.0 | 0.722 | 0.739 | 8.34 | 0.618 |  |
| eta=2,capped,nu=1.0 | 0.613 | 0.502 | 11.60 | 0.797 |  |
| eta=2,unbounded,nu=1.0 | 0.846 | 0.921 | 4.61 | 0.446 |  |
| eta=5,capped,nu=1.0 | 0.630 | 0.492 | 11.11 | 0.764 |  |
| eta=5,unbounded,nu=1.0 | 0.904 | 0.955 | 2.88 | 0.276 | **chosen** |
| eta=10,capped,nu=1.0 | 0.750 | 0.673 | 7.49 | 0.603 |  |
| eta=10,unbounded,nu=1.0 | 0.899 | 0.936 | 3.04 | 0.239 | eligible |
| eta=20,capped,nu=1.0 | 0.743 | 0.693 | 7.72 | 0.471 |  |
| eta=20,unbounded,nu=1.0 | 0.901 | 0.936 | 2.96 | 0.227 | eligible |

- **Chosen: eta=5,unbounded,nu=1.0.** Validation: J 0.904, POI 0.955, mean TTFI 2.88 s, top-3 dwell share 0.276.
  S0: J 0.912, POI 0.928, TTFI 2.64 s, top-3 0.147.
  S5b_c: J 0.932, POI 0.952, TTFI 2.05 s, top-3 0.119.
- **S8 v2 is not shown to beat S0 or S5b_c.** On validation, S8 - S0 in J is -0.008 [-0.039, +0.036] (not distinguishable from zero) and S8 - S5b_c is -0.028 [-0.053, -0.001] (S8 below).
- **Supplementary check on the 21 train scenes**, which were not used to choose the setting: S8 J 0.883 vs S0 0.910; S8 - S0 = -0.028 [-0.050, -0.006]. **On these scenes S8 v2 is significantly worse than S0.**
  The validation scenes were used to choose the setting, so their estimate is optimistic; the train check is the more honest indication.
- **Consequence for falsification.** If these differences carry to test, K2 (no gain over S0) and K3 (no gain over the best causal baseline) would be met. They are not removed or softened by this amendment.
- **No further tuning of S8** (staleness, novelty, offsets, forecaster) is permitted after this lock. The validation scenes are consumed for this choice.
- **Rung 2 challenger** (same S8 settings, validation): J 0.892, POI 0.943, TTFI 3.25 s, top-3 0.380; Rung 2 - Rung 1 in J = -0.012 [-0.036, +0.009].
- **Leakage audits (identical transcripts under label replacement and unexecuted-pulse replacement):** Rung 1: K = 1 3 of 3, K = 2 1 of 1; Rung 2: K = 1 2 of 2, K = 2 1 of 1. Full pytest suite: 147 passed.
- **Fallback (Rung 1, 5 validation scenes):** agreement of S8's band with the staleness-weighted saturating-rate choice rises from 0.38 on intact scenes to 0.55 when all timing is destroyed
  (monotone in the re-timed fraction: 0.0: 0.38, 0.25: 0.46, 0.5: 0.54, 0.75: 0.54, 1.0: 0.55). Agreement with the raw-rate choice stays at 0.13-0.18.
  The direction is as intended, but agreement is low in absolute terms.

## 5. What is and is not changed

- Changed: S8's definition (pre-registration 5.10), which Section 0 flagged as unspecified; the primary Pi estimator.
- Unchanged: metrics, populations, falsification conditions K1-K5, ECE null floor, variance margin, splits, design factors, S0-S7, the test-split protocol.
- Still unspecified by the authors and unchanged from Section 0 of the pre-registration: items P2-P9.

## 6. Reproduction

```
PYTHONPATH=src python -m radar_replay.phase3     # ladder, Pi, v1 S8 (Phase 3)
PYTHONPATH=src python -m radar_replay.phase3b    # sweep, selection, audits, train check
python -m pytest -q
```

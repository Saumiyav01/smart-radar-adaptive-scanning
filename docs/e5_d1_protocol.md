# E5 and D1 protocol, declared before E5 was run on its evaluation seeds

S8 v2 (Rung 1) is frozen (amendment 001, SHA-256 `5c682510…b716`; isotonic artifact `cfd846eb…11b1`) and is not retuned.
Primary cell 500 MHz, D1 = {0.05, 0.1} s, K = 1 unless a retune sweep is stated. Inference: paired bootstrap over worlds (E5) or scenes (D1), 10,000 resamples, seed 0, percentile 95 % CIs.

## E5: synthetic periodic-emitter benchmark

### What was checked before fixing the design (disclosure)
Three generator designs were piloted on **development seeds 1000-1004 only, measuring only Pi_hat of the locked Rung 1 forecaster and basic world statistics; no policy outcome was looked at**:
(1) band activity windows of period 2.5-6 s over a 30 s capture gave Pi_hat (Rung 1) of 1.07-1.24; (2) the same over 120 s gave 1.06-1.07;
(3) the design below gave 1.24-1.47 (Rung 0: 0.84-1.55). **With uniform-arm probing the locked forecaster did not reach Pi >> 1 in any design I could build.** The cause is that it learns timing only from gaps between its own intercepted pulses, and uniform probes give it few of them.
I therefore fixed the generator below, report the locked forecaster's Pi_hat as measured, and add a **diagnostic arm that is not S8**: S8's unchanged scheduler fed by a clairvoyant forecaster (below).

### Generator (`radar_replay.e5.make_world`)
- Horizon T = 60 s, 12 of the 36 bands active (random per world), 4 emitters per active band.
- Each active band carries a shared **pulse comb**: period P ~ U(0.2, 0.8) s, phase ~ U(0, P), per-tick jitter N(0, jitter x P) common to the band.
- Emitter 0 of a band is on from t = 0; the other three switch on at times ~ U(0, 0.8 T). An emitter transmits on each comb tick after its start with probability **duty**, at the tick time plus its own offset ~ U(0, 5 ms).
- **Duty in {0.5, 1.0}; jitter in {0, 0.1}; rho in {0, 0.02, 0.05} s.** 12 worlds (seeds 0-11) per cell.
- **Poisson control:** same start times, offsets and pulse counts per emitter, but pulses placed uniformly at random in [start, T] (no timing structure), duty in {0.5, 1.0}, rho in {0, 0.02, 0.05}, jitter not applicable.
- Pi_hat per (duty, jitter) is computed on a pure-probe run (eps = 100 %, all 72 arms uniform; Rung 1 forecasts), median over the 12 worlds. The clairvoyant forecaster's Pi is computed on the same windows.

### Policies (same `ReplayEnv`, same dwell set and rho)
S0 (native schedule), S5b_c, S5c_c, S6 (beam oracle), **S8 locked (Rung 1)**, and the diagnostic **S8_clairvoyant**:
`frozen_s8` with a forecaster that returns, for each candidate window, the true outcome 1[the band has >= 1 pulse in [s, s + tau)] read from the world (a clairvoyant window forecast; Pi >> 1 by construction).
It is not a deployable policy and not a result about S8; its only purpose is to show whether S8's scheduling logic (G, staleness, novelty, retune handling) can exploit a high-Pi forecast in this harness.

### Theorem 3 (my formalization; the paper's statement was not available to me)
*Decision-event dominance:* when the forecast carries timing information (Pi_hat >= 2) and the retune cost is matched (rho <= 0.02 s), a scheduler maximizing G = v P / (tau + rho) beats the periodic baseline S0 and the best S5 variant on J.
- **Part A (locked S8, Rung 1):** the premise cells are those with Pi_hat (Rung 1) >= 2 and rho <= 0.02. If there are none, the verdict is "not testable with the locked forecaster". If there are, A holds iff in **every** premise cell the lower 95 % CI bounds of J(S8) - J(S0) and J(S8) - max(J(S5b_c), J(S5c_c)) are above 0.
- **Part B (diagnostic, clairvoyant forecaster):** B holds iff in **every** cell with rho <= 0.02 the lower 95 % CI bounds of J(S8_clairvoyant) - J(S0) and J(S8_clairvoyant) - max(J(S5b_c), J(S5c_c)) are above 0.
- Reported for every cell whatever they show: mean J per policy, J differences with CIs, Pi_hat, the Poisson control, and the effect of rho.
- Reading: if B holds and A is "not testable", the TSRD null is attributable to the forecast (Pi_hat about 1), not to the harness or scheduler logic. If B fails, the limit is in S8's objective structure, and that is what will be reported.

## D1: association gap (re-analysis of E1; no new test-split access)
Input: `results/e1_headline.csv` and `results/e1_strata.csv`, produced by the E1 run on the 29 non-empty scenes of `results/e1_test_manifest.json` (SHA-256 `8e89524d…53e4`); the runner checks the manifest hash.
**S7 uses ground-truth emitter IDs and is an analytical diagnostic only: it is not deployable and not a proven upper bound.**
Exact per-scene decomposition:
J(S6) - J(S8) = [J(S6) - J(S7)] (future knowledge) + [J(S7) - J(S4)] (association) + [J(S4) - J(S8)] (scheduling algorithm).
S4 and S7 run the same sliding-window UCB and differ only in the reward (a pulse seen vs. a new emitter ID seen), so J(S7) - J(S4) isolates what perfect association adds within that algorithm. The two-term version asked for is [J(S6) - J(S7)] + [J(S7) - J(S8)], where the second term mixes association and algorithm.
Reported: each term with a paired scene bootstrap CI and as a share of the total regret (ratio of means, bootstrap CI); dwell efficiency and top-3 band dwell share of S0, S4, S6, S7, S8; the same decomposition by PRI regime as point estimates from E1's emitter-pooled utilities.

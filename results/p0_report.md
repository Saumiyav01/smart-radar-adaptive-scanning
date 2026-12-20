# P0 report

Pinned dataset revision: `112dd8866f5dff5b015438c26227f7fe152e54d1` (tag `v1.4.1`).
Background audit: `results/p0_metadata_audit.md`.

## Gate 1 - replay fidelity

**Result: FAIL (0.00 % pulse match vs. the >= 99 % target).**

Procedure: replay the native periodic schedule from `scan/train_scan/config_1.h5` on
`stare/train_stare/config_1.h5` using `ReplayEnv` (K = 1, zero retune cost, 500 MHz bands,
first tune free), then compare every replayed PDW to the native scan file on all five fields
(ToA, frequency, pulse width, AoA, amplitude), exact float64 equality.

| Quantity | Value |
|---|---:|
| Stare pulses (30 s capture) | 706,114 |
| Native schedule | 36 dwells per 2.15 s cycle (7 x 0.1 s, 29 x 0.05 s), 502 dwells executed, last end 30.0 s |
| Pulses in the native scan file | 17,618 |
| Pulses replayed from the stare world | 26,789 |
| **Matched** | **0** |
| **Missed** (in scan, not replayed) | **17,618** |
| **Extra** (replayed, not in scan) | **26,789** |
| **Fidelity** | **0.00 %** |

### Mismatch breakdown

| Candidate cause | Evidence | Explains it? |
|---|---|---|
| Float ties at dwell edges (s or s+tau) | 0 replayed pulses within 1 ns of a dwell edge | no |
| Frequency-bin edge cases | 0 replayed pulses within 1e-6 MHz of a band edge | no |
| Missing PDW fields | 0 NaN values in scan or replayed pulses | no |
| Same pulses with small numeric differences | 0 scan pulses have a stare pulse within 1e-3 us. Nearest-stare-ToA gap quantiles (us), min / 10 % / median / 90 % / max: 0.007 / 3.1 / 11.7 / 56 / 1594, which is what unrelated pulse trains at this density would give | no |
| **Independent realizations of the same scene** | All 21 transmitter configs (frequencies, PRIs, pulse widths, positions) are identical in the two files. Pulse trains differ, e.g. emitter 0 has 1,804 pulses in the scan and 170,150 in the stare file, with different ToAs | **yes** |

Conclusion: the scan files are **not** subsets of the stare files. They are separately generated
captures of the same emitter scene, so exact pulse-level replay of a scan file on a stare file is
not possible. This is not a harness defect:

- **Positive control:** the harness replay equals an independent brute-force numpy
  implementation of the same visibility rule on the same stare world, with 26,789 / 26,789
  matched (100 %) and no missed or extra pulses.
- **Synthetic checks:** in `tests/test_gate1_fidelity.py`, a scan built from the same world passes
  the gate, and a scan built from a different realization scores 0 %.

Distribution-level similarity (informational, not part of the gate):

- Replayed vs. scan pulses per dwell slot: Pearson r = 0.73.
- Occupied dwell slots: 12 in both.
- Replayed pulse count is 1.52x the scan count.

Scope of the claim: Gate 1 was evaluated on one scan/stare pair (`config_1`). The 0 / 17,618 result
with all 21 transmitter configs identical points to a structural property of how TSRD was
generated, but I have not verified it on other configs.

### Gate 1 consequence (per the rule)

Gate 1 failed, so the experiments use a **stare-only world with an explicit receiver model**, and
**S0 is redefined as the native schedule replayed on that world**. Native scan files are not used as
ground truth for fidelity.

**Frozen receiver model for the stare-only world**

| Item | Definition |
|---|---|
| World | One stare capture (full-band PDW stream, ToA-sorted, 30 s). Emitter labels are post-hoc only. |
| Receiver count K | 1 (carried in the action space; K = 2 supported). |
| Channelization | Uniform bands over [0, 18000] MHz. Width 500 MHz for S0; 250 and 1000 MHz are paper-defined sweeps. |
| Visibility | A pulse is intercepted iff its ToA (leading edge) is in [s, s + tau) and its frequency is in the band (half-open, last band closed). Pulse width is not used. |
| Sensitivity / noise | Whatever is already in the stare capture (receiver sensitivity -110 dBm in the file metadata). No extra filtering. |
| Dwell set D | Paper-defined, to be frozen in `docs/preregistration.md`. S0 uses {0.05 s, 0.1 s}, the native values. |
| Retune cost rho(b, b') | Paper-defined and swept. S0 uses 0. First tune of a channel is free. |
| Float tolerance | 1e-12 s on dwell and horizon boundaries. |
| Time unit | Seconds (TSRD ToA is microseconds and is converted on load). |

**S0 (native periodic schedule):** from t = 0, cycle through the 36 native dwells (centres 250, 750,
..., 17750 MHz, native dwell times) until the 30 s horizon. In `config_1`, 502 dwells fit and the
last one ends exactly at 30 s.

## Reproduce

```
pip install -r requirements.txt
python -m pytest -q
PYTHONPATH=src python -m radar_replay.fidelity --json results/gate1_fidelity.json
```

Raw numbers are in `results/gate1_fidelity.json`. The raw `.h5` sample lives in `data/tsrd_raw/`
and is git-ignored.

## Gate 2 - headroom of the full-future oracle (S6) over S0

**Result on the one available scene (`stare/train_stare/config_1`, 19 emitters): headroom is
positive at rho = 0 and rho = 0.05 s, about zero at rho = 0.02 s, and statistically unresolved.
No STOP is triggered. The strict primary-population rule is not met in any setting.**
No scene-level CI can be computed from one scene (see "Limits").

### Definitions (to be copied into `docs/preregistration.md`)

- Emitters: every label with at least one pulse in the capture (19 in `config_1`). Horizon T = 30 s.
- Per emitter e with first pulse at t0_e: latency L_e = first intercepted pulse time - t0_e, or
  T - t0_e if never intercepted (censored at the horizon). Utility u_e = 1 - L_e / T.
- **Objective J = mean_e u_e.** J is affine in mean censored time-to-first-intercept, so maximizing J
  minimizes it and also rewards intercepting more emitters. Emitter-level POI = mean_e 1[intercepted].
- **S0:** the native 36-dwell cycle from t = 0. Each dwell starts at max(nominal time, earliest
  retune-feasible start), so for rho > 0 S0 is delayed, never reordered.
- **S6:** perfect-future oracle (uses labels and future pulses) under the same dwell set
  D = {0.05, 0.1} s, channelization (500 MHz) and retune cost rho(b, b') = rho if b != b', first tune free.
  Rate-greedy over feasible dwells (gain in J per elapsed second, including waiting and retune), with
  **S0 embedded as a candidate**, so J(S6) >= J(S0) by construction.
- **S6 is a lower bound** on the best achievable J, because the exact problem is NP-hard. Measured
  headroom is therefore conservative.
- Paired differences: POI = S6 - S0; time to first intercept is reported as S6 - S0 (negative is
  better) and as the **reduction** S0 - S6 (positive is better). "Lower 95 % CI > 0" is applied to
  POI difference and to the **reduction**.
- CI: paired bootstrap over emitters inside the scene (10,000 resamples, seed 0).

### Numbers (config_1, K = 1, 19 emitters)

| rho (s) | POI S0 | POI S6 | dPOI (S6-S0), 95 % CI | Mean TTFI S0 (s) | Mean TTFI S6 (s) | TTFI S6-S0 (s), 95 % CI | J S0 | J S6 | Primary? |
|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| 0 | 0.842 | 1.000 | +0.158 [0.000, 0.316] | 3.385 | 0.297 | -3.088 [-5.666, -1.100] | 0.887 | 0.990 | no |
| 0.005 | 0.842 | 0.895 | +0.053 [-0.158, 0.263] | 3.640 | 2.280 | -1.360 [-5.246, 3.002] | 0.879 | 0.924 | no |
| 0.02 | 0.895 | 0.842 | -0.053 [-0.263, 0.158] | 2.842 | 2.826 | -0.017 [-3.853, 4.161] | 0.905 | 0.906 | no |
| 0.05 | 0.789 | 0.842 | +0.053 [-0.211, 0.316] | 5.649 | 2.826 | -2.823 [-7.791, 2.217] | 0.812 | 0.906 | no |

Raw output: `results/gate2_headroom.json`.

### Reading the numbers

- **rho = 0:** S6 intercepts all 19 emitters in 16 dwells and cuts mean time to first intercept from 3.39 s
  to 0.30 s. The TTFI CI excludes 0. The POI CI has lower bound exactly 0.000, because only 3 of 19
  emitters differ, so the strict rule (lower CI > 0 for both) fails.
- **rho > 0:** the CIs include 0 for every metric, so headroom is unresolved at this sample size.
- **rho = 0.02:** headroom is about zero (dJ = +0.0006). This is probably the greedy oracle's weakness and not
  evidence that no headroom exists: S6 at rho = 0.05 has the same J as at rho = 0.02, while S0 gets worse.
  A stronger oracle (beam search or dynamic programming) is needed before reading anything into large rho.
- S0 is not monotone in rho (J 0.887, 0.879, 0.905, 0.812), because delays shift S0's phase relative to the bursts.
- **The S0 embedding matters.** On synthetic worlds the greedy oracle alone fell below S0 in 5 of
  18 cases (by up to 0.13 in J), mostly at high rho. On `config_1` the greedy oracle wins at every rho.

### Limits

- **One scene only.** Only `stare/train_stare/config_1` is local. The population-level
  analysis (primary = scenes whose own lower 95 % CI > 0 for both metrics; secondary = all scenes) is
  implemented in `radar_replay.headroom.population_summary`, but with one scene it reports no scene-level CI.
  The CIs above are over 19 emitters inside one scene.
- **Primary population:** with the strict rule, `config_1` is **not** primary at rho = 0 (POI lower bound = 0.000)
  and not primary at any other rho.
- Headroom is measured against the native schedule on the stare-only world, as frozen by Gate 1.
- The objective definition above is my proposal and is not yet preregistered.

## Reproduce Gate 2

```
PYTHONPATH=src python -m radar_replay.headroom --json results/gate2_headroom.json
```

## Status of gates

| Gate | Status |
|---|---|
| 1 - replay fidelity >= 99 % | **FAIL**, fallback applied: stare-only world, S0 = replayed native schedule |
| 2 - headroom of S6 over S0 | **Headroom present but unresolved statistically.** rho = 0: TTFI reduction 3.09 s [1.10, 5.67], dPOI +0.158 [0.000, 0.316]. No STOP. Only one scene, so the primary population is empty under the strict rule. More scenes are needed. |
| Remaining P0 gates | not yet run |

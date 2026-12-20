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

## Multi-scene setup (Gates 2 and 3)

- **Scenes:** 31 `train_stare` captures: `config_1` plus 30 drawn at random (seed 0) from the 687
  train files of at most 30 MiB. The list is `results/scene_list.json` (`scripts/select_and_download_scenes.py`).
  No test file was listed or downloaded. Total emitters: 442 (per scene min / median / max = 1 / 15 / 36).
- **Selection bias:** files of at most 30 MiB are the small scenes, so they have fewer pulses and
  emitters than a typical train scene. Results describe small scenes and may not carry over to large ones.
- **Native schedule:** all scenes use the dwell list read from `scan/train_scan/config_1.h5`. The
  receiver block was identical in the 5 scan files checked, but it was not checked in all 2,500.
- K = 1, 500 MHz bands, D = {0.05 s, 0.1 s}, retune cost rho(b, b') = rho for b != b' with the first tune free,
  swept over rho in {0, 0.005, 0.02, 0.05} s.
- **Statistics:** scene-level paired differences. Scene means are bootstrapped over scenes (10,000
  resamples, seed 0) for the 95 % CIs. "Primary" scenes are those whose own emitter-bootstrap lower 95 %
  CI of J(S6) - J(S0) is above 0 (updated rule, see Gate 2). The secondary population is all 31 scenes.
- Raw per-scene output: `results/p0_multiscene.json`.

## Gate 2 - headroom of the full-future oracle (S6) over S0 (31 scenes)

**Result: PASS on headroom at the population level, with a flag on the primary-population rule.**
Across the 31 scenes, the paired S6 - S0 difference excludes zero in the beneficial direction for POI,
mean time to first intercept and J, at every rho. No STOP.

### Definitions (frozen; copy into `docs/preregistration.md`)

- Emitters: every label with at least one pulse in the capture. Horizon T = 30 s.
- Per emitter e with first pulse at t0_e: latency L_e = first intercepted pulse time - t0_e, or
  T - t0_e if never intercepted (censored). Utility u_e = 1 - L_e / T. **Objective J = mean_e u_e.**
  J is affine in mean censored time to first intercept. POI = mean_e 1[intercepted].
- **S0:** the native 36-dwell cycle from t = 0. Each dwell starts at max(nominal time, earliest
  retune-feasible start), so for rho > 0 S0 is delayed, never reordered.
- **S6:** perfect-future oracle under the same D, channelization and rho. Beam search (width 5,
  branch 4, score = gain so far + optimistic estimate of the remaining emitters) with rate-greedy and
  S0 as embedded candidates, so J(S6) >= J(S0) by construction. S6 is still a lower bound on the optimum.
- **Correction to the earlier greedy oracle:** it credited `1 - (t_first - t0)/T` per new emitter, which
  includes a `t0/T` bonus that is not part of the real marginal gain (`1 - t_first/T`). It is fixed. The
  single-scene numbers in the previous commit (`c5aea6a`) came from the flawed greedy and are
  superseded: for `config_1` at rho = 0, S6 mean TTFI is now 0.09 s (was 0.30 s).

### Scene-level paired differences, S6 - S0 (mean over scenes, 95 % CI over scenes)

| rho (s) | dPOI | d mean TTFI (s) | dJ | scenes with lower CI > 0: POI / TTFI | Primary (J rule) / total scenes |
|---:|---|---|---|---|---|
| 0.0 | +0.049 [+0.027, +0.077] | -1.82 [-2.31, -1.42] | +0.061 [+0.047, +0.077] | 0 / 30 | **30** / 31 |
| 0.005 | +0.045 [+0.022, +0.073] | -1.88 [-2.39, -1.48] | +0.063 [+0.049, +0.080] | 0 / 28 | **28** / 31 |
| 0.02 | +0.058 [+0.031, +0.088] | -2.51 [-3.15, -1.96] | +0.084 [+0.065, +0.105] | 1 / 28 | **28** / 31 |
| 0.05 | +0.053 [+0.026, +0.085] | -2.79 [-3.37, -2.28] | +0.093 [+0.076, +0.112] | 2 / 27 | **27** / 31 |

(TTFI is reported as S6 - S0, so negative is better. "Lower CI > 0" for TTFI is applied to the reduction S0 - S6.)

Mean levels across scenes (S0 / S6 / S3):

| rho (s) | POI | Mean TTFI (s) | J | Unique pulses intercepted |
|---:|---|---|---|---|
| 0.0 | 0.951 / 1.000 / 0.217 | 1.84 / 0.02 / 17.24 | 0.939 / 0.999 / 0.425 | 15,286 / 1,157 / 57,656 |
| 0.005 | 0.950 / 0.995 / 0.225 | 2.03 / 0.15 / 17.05 | 0.932 / 0.995 / 0.432 | 14,270 / 1,145 / 56,342 |
| 0.02 | 0.937 / 0.995 / 0.252 | 2.68 / 0.16 / 16.35 | 0.911 / 0.995 / 0.455 | 11,075 / 1,106 / 78,384 |
| 0.05 | 0.937 / 0.990 / 0.288 | 3.09 / 0.30 / 15.60 | 0.897 / 0.990 / 0.480 | 8,876 / 1,119 / 71,228 |

### Reading the numbers

- **Headroom is real at the population level.** J improves in all 31 scenes at every rho, and the
  population CIs for dPOI, dTTFI and dJ all exclude zero. The oracle used the beam result in 18-19 scenes
  and the greedy result in 12-13, and S0 never won. Neither search fell below S0 in any scene.
- **Primary-population rule (updated, decided by the authors):** a scene is primary iff the lower 95 % CI
  (paired bootstrap over emitters) of J(S6) - J(S0) is above 0, with TTFI as the supporting metric; the
  full set of 31 scenes is the secondary population. Primary scenes: **30, 28, 28
  and 27 of 31** at rho = 0, 0.005, 0.02, 0.05. Because J(S6) - J(S0) is the TTFI reduction divided by T,
  the J rule and the TTFI-lower-CI count coincide.
- **The earlier POI-and-TTFI rule is superseded.** It gave 0, 0, 1, 2 primary scenes. It was degenerate on POI:
  **S0 already reaches POI = 1.0 in 18, 16, 14, 14 of 31 scenes** (rho = 0 ... 0.05), so POI cannot
  improve there, and the within-scene POI lower bound exceeds 0 in only 0, 0, 1, 2 scenes.
  POI is reported separately in the tables above and is not part of the primary rule.
- Primary-population means (rho = 0): dJ +0.062 [+0.049, +0.079],
  dPOI +0.051, dTTFI -1.86 s over 30 scenes.
  Selecting scenes on the same data that is then summarized is optimistic; the confirmatory test is on held-out scenes.
- **Yield is not coverage.** S6 intercepts far fewer pulses than S0 (about 1,100 vs 9,000-15,000 per scene) while
  reaching more emitters sooner.

## Gate 3 - camping check (S3, EWMA-greedy on band rate)

**Result: PASS. Camping signature present at every rho. S3 is recorded as the cautionary arm.**

- **S3 definition (locked, not tuned):** a causal policy that sees only its own observations. It first
  visits every band once in index order, then repeatedly dwells (shortest element of D, 0.05 s) on
  `argmax_b  lambda_hat_b * v_b(t)`, where `lambda_hat_b` is an EWMA (alpha = 0.3) of pulses per second
  on band b, and the **staleness weight is v_b(t) = 1 + eta * min(1, (t - L_b) / T_ref)**,
  with **eta = 1.0, T_ref = 2.15 s** (one native cycle) and L_b the end of the last dwell on band b.
- **Signature, declared before the full run:** camping is present iff the S3 - S0 yield difference has a
  lower 95 % CI above 0 AND the POI difference has an upper 95 % CI below 0. (I had seen one S3 run on one scene,
  `config_1002`, as a smoke test before fixing the rule. The rule was not adjusted afterwards.)

S3 - S0, scene-level mean [95 % CI over 31 scenes]:

| rho (s) | d unique pulses | dPOI | d mean TTFI (s) | dJ | d top-3 band dwell share | Signature |
|---:|---|---|---|---|---|---|
| 0.0 | +42,370 [+16,530, +72,978] | -0.733 [-0.805, -0.653] | +15.40 [+13.61, +17.01] | -0.513 [-0.567, -0.454] | +0.805 [+0.804, +0.805] | yes |
| 0.005 | +42,072 [+17,080, +71,994] | -0.725 [-0.796, -0.646] | +15.02 [+13.25, +16.64] | -0.501 [-0.555, -0.442] | +0.802 [+0.799, +0.804] | yes |
| 0.02 | +67,308 [+32,146, +111,207] | -0.685 [-0.761, -0.604] | +13.68 [+11.96, +15.34] | -0.456 [-0.511, -0.399] | +0.796 [+0.795, +0.797] | yes |
| 0.05 | +62,352 [+35,080, +93,192] | -0.649 [-0.729, -0.568] | +12.51 [+10.84, +14.14] | -0.417 [-0.471, -0.361] | +0.793 [+0.792, +0.794] | yes |

- S3 collects about 4-10x as many pulses as S0 (yield up) while intercepting about 0.65-0.73 fewer of the emitters per
  scene and taking 12-15 s longer to first intercept. It puts about 94 % of its dwell time on three bands (S0: 14 %).
- J(S3) is 0.51-0.57 below J(S6) on average. Maximizing pulse yield and maximizing coverage are different
  objectives, which is the cautionary point.
- **Caveat:** the staleness weight only reaches a factor of 2, so it cannot offset band-rate differences of
  several orders of magnitude. The result shows what this locked weight does, not that no staleness weight
  could prevent camping. A larger eta was not tested.

## Reproduce

```
pip install -r requirements.txt
python scripts/select_and_download_scenes.py      # needs Hugging Face access; train_stare only
python -m pytest -q
PYTHONPATH=src python -m radar_replay.fidelity --json results/gate1_fidelity.json
PYTHONPATH=src python -m radar_replay.p0 --json results/p0_multiscene.json
```

`results/gate2_headroom.json` (single-scene config_1, refreshed with the beam oracle) comes from
`PYTHONPATH=src python -m radar_replay.headroom --json results/gate2_headroom.json`.

## Final P0 pass/fail summary

| Item | Result | Status |
|---|---|---|
| Gate 1 - replay fidelity >= 99 % | 0.00 % (0 / 17,618 pulses matched; scan and stare are independent realizations of the same scene) | **FAIL**, fallback applied: stare-only world, S0 = replayed native schedule |
| Gate 2 - headroom, S6 over S0 | 31 / 31 scenes improve in J. rho = 0: dPOI +0.049 [+0.027, +0.077], dTTFI -1.82 [-2.31, -1.42] s, dJ +0.061 [+0.047, +0.077] | **PASS** (headroom present, no STOP) |
| Gate 2 - primary population (J rule) | 30 / 31 at rho = 0, 28 at 0.005, 28 at 0.02, 27 at 0.05; secondary = all 31 | **PASS** (rule updated; the old POI+TTFI rule is superseded) |
| Gate 3 - camping check (S3) | yield up, coverage down at all rho (see table) | **PASS**: S3 is the cautionary arm |
| Receiver count K | 1 (TSRD native); K = 2 supported in the harness and tested, not used in Gates 2-3 | K = 1 |
| Scenes / emitters | 31 train_stare scenes (small, <= 30 MiB), 442 emitters, 4 rho values | no test split touched |
| Dataset revision | `112dd8866f5dff5b015438c26227f7fe152e54d1` (v1.4.1) | pinned |
| Test suite | 115 tests | all pass |

**Decisions recorded:** primary rule = J-based (above); small-scene cap kept for Phase 2 with the scope stated in
the preregistration; Gate 1 fallback approved; preregistration is written and hashed before any test split is touched.

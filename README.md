<div align="center">

# Why Causal Dwell Forecasting Did Not Beat Periodic Scanning: A Pre-Registered ESM Study

### A pre-registered oracle-gap decomposition on the Turing Synthetic Radar Dataset

**Repository `smart-radar-adaptive-scanning`: a strictly causal replay harness and pre-registered evaluation of dwell scheduling for a wideband ESM receiver, on the Turing Synthetic Radar Dataset**

![Python](https://img.shields.io/badge/Python-3.12-91CDA8?labelColor=20262D&style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-91CDA8?labelColor=20262D&style=flat-square)
![h5py](https://img.shields.io/badge/h5py-3.16.0-91CDA8?labelColor=20262D&style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.1-91CDA8?labelColor=20262D&style=flat-square)
![TSRD](https://img.shields.io/badge/Hugging%20Face-TSRD%20v1.4.1-91CDA8?labelColor=20262D&style=flat-square)
![pytest](https://img.shields.io/badge/pytest-204%20total%20%7C%208%20skip%20without%20raw%20data-91CDA8?labelColor=20262D&style=flat-square)
![SHA-256 locks](https://img.shields.io/badge/pre--registration-SHA--256%20locks%20verified-DDF3E5?labelColor=20262D&style=flat-square)
![K2](https://img.shields.io/badge/K2-met%20%E2%80%A2%20S8%20falsified%20vs%20S0-E9AFC2?labelColor=20262D&style=flat-square)

</div>

> **Reviewer's reading guide.** Start with [Key Finding](#key-finding): the pre-registered E1 result is negative (K2 is met, so S8 does not beat the native periodic schedule). [`docs/errata.md`](docs/errata.md) lists every correction to earlier statements: the CRLF line-ending restoration of two hash-locked files (entry 11), the README corrections (entry 12) and Theorem 2 clause (c), which fails with Spearman 0.416 against a 0.50 threshold (entry 1). [Threats to Validity](#threats-to-validity) covers calibrator dependence, the IPW effective sample size of only 2-5% of windows, the post-hoc rho = 0.1 s point in E3, the K = 1 primary scope and the exploratory n = 20 dense sample. [What Would Change the Verdict](#what-would-change-the-verdict) names what would reopen the question: a fresh pre-registration, a phase-locked forecaster that deliberately revisits bands to gather denser history, and a classical optimized periodic-search baseline. **Evidence status:** E1 is the confirmatory result; E3, E4 and D1 are secondary (same test scenes); E2 is a development-scene mechanism analysis; E5 is synthetic; the [post-hoc follow-ups](#post-hoc-exploratory-follow-ups-not-pre-registered) were run after E1 and are exploratory. What can be verified without gated data is listed under [Results and Verification](#results-and-verification).

<p align="center">
  <a href="#key-finding">Key Finding</a> &nbsp;|&nbsp;
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#working-principle">Working Principle</a> &nbsp;|&nbsp;
  <a href="#software-and-implementation">Software</a> &nbsp;|&nbsp;
  <a href="#features-and-capabilities">Features</a> &nbsp;|&nbsp;
  <a href="#results-and-verification">Results</a> &nbsp;|&nbsp;
  <a href="#post-hoc-exploratory-follow-ups-not-pre-registered">Post-hoc follow-ups</a> &nbsp;|&nbsp;
  <a href="#figures">Figures</a> &nbsp;|&nbsp;
  <a href="#installation-and-quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="#technical-challenges-and-engineering-decisions">Decisions</a> &nbsp;|&nbsp;
  <a href="#limitations-and-disclosures">Limitations</a> &nbsp;|&nbsp;
  <a href="#roadmap">Roadmap</a> &nbsp;|&nbsp;
  <a href="#references-and-acknowledgements">References</a>
</p>

---

## Key Finding

> **Bottom line.** On 29 held-out TSRD test scenes, the pre-registered scheduler **S8 v2 (Rung 1) does not beat the native periodic schedule S0**: its J is lower by 0.036, 95% CI [-0.071, -0.005], so the pre-registered falsification condition **K2 is met**. Headroom exists (the full-future oracle S6 beats S0 by 0.094 [+0.074, +0.116], so K1 is not met), but a causal policy using the locked forecaster does not reach it. The forecaster's predictability index is about 1 (no better than timing windows blindly), and this is reported as a null result.

| Policy (29 scenes, mean over scenes) | J [95% CI] | POI [95% CI] | Mean TTFI, s [95% CI] | Dwell efficiency |
|---|---|---|---|---|
| **S0** native periodic schedule | 0.899 [0.878, 0.919] | 0.910 [0.875, 0.942] | 3.02 [2.43, 3.65] | 0.65 |
| **S8 v2, Rung 1** (locked) | 0.864 [0.826, 0.897] | 0.894 [0.839, 0.941] | 4.08 [3.10, 5.23] | 0.88 |
| **S6** full-future oracle (lower bound on the optimum) | 0.994 [0.988, 0.998] | 0.997 [0.991, 1.000] | 0.19 [0.06, 0.35] | 19.33 |

**K1-K5 are falsification conditions, not goals.** A condition that is *met* means the claim it guards is falsified. K2 is met here, so the claim that timing-based dwell scheduling gains over the native schedule is falsified on this sample; it is a negative result, not a secondary win.

Source: `results/e1_summary.json`, `results/e1_headline.csv`. J is the mean over emitters of `1 - latency / T` (latency to first intercept, censored at the 30 s horizon). S8's higher dwell efficiency (emitters intercepted per dwell-second) does not translate into a better J. Full table: [E1](#e1-held-out-test-sample).

---

## Overview

**Problem.** A wideband ESM receiver can listen to one frequency band at a time. It must choose which band, when, and for how long to dwell, and retuning between bands costs time. The objective used here is how quickly each emitter in the scene is first intercepted.

**Motivation.** The question under test is whether forecasting *when* a dwell will see a pulse (the "decision event") lets a causal scheduler beat the native periodic sweep and bandit baselines under retune cost.

**What the repository contains.**
- A **replay harness** over full-band TSRD stare captures in which a policy sees only the pulses whose leading edge falls inside the dwell it executed. Emitter IDs, true periods and unexecuted pulses never enter a policy.
- **Baselines S0-S7**, a **beam-search oracle S6**, and the proposed scheduler **S8 v2**, built on a three-rung forecaster ladder.
- A **pre-registration** (hash-locked before any test file was fetched), one hash-locked amendment, and per-experiment protocols committed before each test-split run.
- The executed pre-registered experiments **P0 gates, E1-E5 and D1**, with results, tests and a negative headline finding, plus clearly separated **post-hoc exploratory follow-ups** (E5 observation sparsity, validation-fold calibrator analysis, dense n = 20, K = 2).

**Main engineering contribution.** A leakage-audited, reproducible evaluation pipeline: byte-exact SHA-256 locks, fixed seeds, paired bootstrap CIs (10,000 resamples, seed 0), and counterfactual-world audits that show each causal policy behaves identically when every label and every unexecuted pulse is replaced.

---

## Architecture

```mermaid
flowchart LR
  subgraph TRUTH["Ground truth: never visible to a policy"]
    W["StareWorld<br/>ToA-sorted PDWs, private labels"]
  end
  subgraph ENV["ReplayEnv: K = 1 or 2 channels, RetuneCost"]
    X["execute(Action)<br/>checks band, tau in D, start >= free time + rho"]
  end
  subgraph POL["Causal policy: sees only what it intercepted"]
    C["PolicyContext<br/>public receiver state"]
    O["Observation<br/>read-only in-window PDW copy"]
    L["InterceptLogger<br/>nested labels, epsilon-probes"]
    F["Forecaster ladder<br/>Rung 0, 1, 2"]
    A["Action<br/>band, start, tau, channel"]
  end
  subgraph OFF["Offline only"]
    P["PostHocScorer<br/>labels, de-duplication, J, POI, TTFI"]
  end
  W -->|"in-window, in-band pulses"| X
  X --> O
  X --> C
  O --> L
  O --> F
  C --> F
  F --> A
  A --> X
  X -.->|"execution records"| P
  W -.->|"labels"| P

  classDef truth fill:#F9E4EB,stroke:#E9AFC2,color:#20262D;
  classDef env fill:#FFFFFF,stroke:#20262D,color:#20262D;
  classDef pol fill:#DDF3E5,stroke:#91CDA8,color:#20262D;
  classDef off fill:#F9E4EB,stroke:#E9AFC2,color:#20262D;
  class W truth;
  class X env;
  class C,O,L,F,A pol;
  class P off;
```

**Isolation boundary.** `StareWorld` keeps the PDW stream and the emitter labels private. `ReplayEnv.execute` returns an `Observation` that is a read-only copy of only the pulses inside the executed window and band, and `PolicyContext` carries only public receiver state (current band, free time, dwell set, retune cost, horizon, and the other channel's last window when K = 2). Labels are reachable only through `PostHocScorer`, which is built after a run and never passed to a policy. The one exception is S7, an association-oracle diagnostic that receives emitter IDs and is flagged `uses_ground_truth`. `radar_replay.audit.leakage_audit` re-runs a policy in a counterfactual world with every label replaced and every pulse outside the executed windows changed, and requires an identical transcript.

---

## Working Principle

1. **Verify the locks.** Experiment runners recompute the SHA-256 of `docs/preregistration.md`, `docs/preregistration_amendment_s8.md` and the Rung 1 isotonic artifact (`radar_replay.e1.check_locks`) and refuse to open test files without `--allow-test`. The test sample is checked against the SHA-256 in `results/e1_test_manifest.json`.
2. **Replay with retune accounting.** Time is in seconds. An action `(band, start, tau)` is infeasible if `tau` is not in the dwell set D or if `start` is earlier than the channel's free time plus the retune cost `rho(b, b')`. The first tune is free, and no pulse is observed during a retune. Primary cell: 500 MHz bands, D1 = {0.05, 0.1} s, rho = 0.02 s, K = 1.
3. **Forecast the dwell event** `Y = 1[the dwell intercepts at least one pulse]` from the receiver's own history:
   - **Rung 0:** empirical renewal ("comb") hazard, `P = 1 - S(e + tau) / S(e)` over the band's intercepted inter-pulse gaps, falling back to a Poisson rate when history is thin.
   - **Rung 1 (primary):** Rung 0 followed by an isotonic map, fit once on an independent fold and frozen (`results/phase3_models/isotonic_rung1.json`).
   - **Rung 2 (challenger):** gradient-boosted trees on Rung 1 plus timing and persistence features. Reported beside Rung 1, never primary.
4. **Schedule with frozen S8 v2.** Choose the band, dwell and start offset maximizing `G = (v * P + nu * 1[band never visited]) / (tau + rho)`, with staleness `v = 1 + eta * (t - L_b) / T_ref`, **eta = 5 (unbounded), nu = 1.0, T_ref = 2.15 s**. Start offsets are {0, 0.05, 0.1, 0.2} s.
5. **Log with balanced epsilon-probes.** The behavior mixture is `mu = (1 - eps) * mu0 + eps * pi`, with `pi` uniform over the 72 (band, dwell) arms and eps in {0%, 2%, 5%}. The executed arm's propensity is stored exactly, and the importance ratio is at most 1/eps.
6. **Score offline.** J, POI, mean time to first intercept (TTFI), pulse yield, dwell efficiency and regret versus S6 come from `PostHocScorer`. Intervals are paired bootstrap over scenes (10,000 resamples, seed 0), with Holm correction for the S8-versus-baseline family.

---

## Software and Implementation

```text
smart-radar-adaptive-scanning/
|-- README.md
|-- reproduce_all.py            --check-hashes, --regenerate-figures, --paper-numbers (no raw data needed)
|-- requirements.txt            pinned dependencies
|-- pytest.ini                  pythonpath = src
|-- LICENSE                     MIT
|-- .github/workflows/ci.yml    pytest, hash locks and paper-numbers drift check on every push
|-- .gitattributes              byte-exact (-text) locked files
|-- .gitignore                  data/* ignored except data/splits/
|-- legacy/                     early non-causal prototype notebook (see legacy/README.md)
|-- src/radar_replay/
|   |-- world.py                StareWorld: PDW stream, private labels
|   |-- actions.py              Action, Channelization (250/500/1000 MHz), RetuneCost
|   |-- env.py                  ReplayEnv, PolicyContext, Observation, PostHocScorer
|   |-- logger.py               nested sub-window labels, ProbeMixture (epsilon-probes), IPW weights
|   |-- forecast.py             BandHistory, Rung 0, isotonic Rung 1, tree Rung 2
|   |-- s8.py                   S8Policy, FROZEN_V2, frozen_s8
|   |-- baselines.py            S1, S2, S4, S4b, S5a-c, S7, uniform-sweep S0
|   |-- headroom.py             S0 policy, S6 beam oracle, objective J, bootstrap
|   |-- camping.py              S3 (EWMA band-rate policy), camping metrics
|   |-- fidelity.py             Gate 1: scan-versus-stare replay fidelity
|   |-- predictability.py       Pi-hat, IPW Pi-hat
|   |-- calibration.py          binned ECE, Monte Carlo null floor, window coverage
|   |-- regimes.py              PRI regime rule (constant, stagger, jitter, agile, bursty)
|   |-- splits.py               hash-verified train/validation and leave-one-out manifests
|   |-- audit.py                counterfactual-world leakage audit
|   |-- p0.py, phase3.py, phase3b.py     gate runner, forecaster ladder, S8 selection
|   |-- e1.py ... e5.py, e5_analysis.py, d1.py     pre-registered experiment runners
|   |-- diag_v2.py, diag_figures.py, val_calibrators.py, dense_eval.py, k2_eval.py   post-hoc follow-ups
|   |-- figures.py, paper_numbers.py, repro.py     figures, paper-numbers sheet, hash-lock checks
|-- tests/                      17 pytest files (204 tests), including the negative-result guard and a README-versus-results check
|-- docs/
|   |-- preregistration.md, .sha256              locked
|   |-- preregistration_amendment_s8.md, .sha256 locked
|   |-- e1_protocol.md ... e5_d1_protocol.md     written before each run
|   |-- errata.md                                corrections to earlier statements
|   |-- diagnostic_v2_protocol.md, diagnostic_v2_report.md, dense_amendment.md, k2_and_validation_protocol.md   post-hoc follow-ups
|   |-- REPO_LAYOUT.md                           early layout note (partial)
|-- data/splits/                4 split manifests + SPLITS_INDEX.json hash index (tracked)
|-- results/                    JSON, CSV and Markdown outputs of every experiment; paper_numbers.md
|-- figures/                    four figures, PDF and 300-DPI PNG
|-- scripts/                    scene selection/download, E2 exploratory contrasts
```

Raw `.h5` captures are never tracked: `data/*` is ignored except `data/splits/`.

### Pre-Registration Hash Locks

| Artifact | SHA-256 |
|---|---|
| `docs/preregistration.md` | `44e8c81e51070b3a237046c039f7731f6aff8556846df3af771195b3115410b2` |
| `docs/preregistration_amendment_s8.md` | `5c682510ae7eddddf12ff0cd0e30c8a2985f3f3c1993b32acaa8388d7fb3b716` |
| `results/e1_test_manifest.json` | `8e89524d64dbc6b9bdf0eeea423e187f7c2d75314eeccbe3ad680e0eb9e753e4` |
| `data/splits/SPLITS_INDEX.json` | `b52de0db5881596c476006b0810b5daebdcaeddb7e44afdb490d4976bde04b5a` |
| `results/phase3_models/isotonic_rung1.json` (Rung 1) | `cfd846eb78cff877166a1f98466d5ad4d9f1768ead07326a02c6ec16386911b1` |

The first two are recorded in `docs/preregistration.sha256` and `docs/preregistration_amendment_s8.sha256`; the isotonic hash is quoted inside the amendment. `.gitattributes` marks the locked files `-text`, so the committed bytes equal the working-copy bytes on every platform.

---

## Features and Capabilities

| Capability | Status |
|---|---|
| Intercept-only replay harness with K = 1 and K = 2 channels, retune accounting | Implemented, tested |
| Counterfactual leakage audit (labels and unexecuted pulses replaced) | Implemented; passes for the causal baselines S0-S5 and S8 (K = 1 and K = 2). S6 and S7 use ground truth by design |
| Baselines S0-S5, S7; beam oracle S6; cautionary arm S3 | Implemented, run on the test sample (E1) |
| Forecaster ladder (Rung 0, Rung 1 isotonic, Rung 2 trees) | Implemented; Rung 1 frozen as primary |
| Locked scheduler S8 v2 | Implemented; evaluated (K2 met) |
| Balanced epsilon-probe logging, exact propensities, nested sub-window labels | Implemented, tested (E4) |
| Hash-locked pre-registration, amendment and per-experiment protocols | Implemented, verified |
| Hash-verified splits (21 train / 10 validation; leave-one-out folds) | Implemented |
| Experiments P0 Gates 1-3, E1-E5, D1 | Complete; results committed |
| K = 2 in an evaluation | Supported and unit-tested; used only in the post-hoc 15-scene follow-up, not in E1-E5 |
| Cells other than 500 MHz / D1 for the headline run | Only inside E3 folds; not part of E1 |
| GRU forecaster | Not implemented (Rung 2 is a tree model) |
| Figures (PDF + 300-DPI PNG), `results/paper_numbers.md`, `docs/errata.md`, `reproduce_all.py`, negative-result regression test | Implemented, tested |

---

## Results and Verification

**Test suite.** `python -m pytest -q` runs 204 tests. With the raw TSRD files present: **204 passed**. On a fresh clone without them: **196 passed, 8 skipped, 0 failed** (checked on a clone made with `core.autocrlf=false`). The skipped tests are the ones that need the gated raw `.h5` captures and skip cleanly when `data/tsrd_raw/` is absent. The suite includes a guard that fails if `J(S8 Rung 1) < J(S0)` stops holding in `results/e1_headline.csv`, a check that every hash lock verifies, a check that `results/paper_numbers.md` equals a fresh regeneration, and a check that the headline numbers quoted in this README equal the result files.

**Reproducibility checks.** E3 and E4 each re-run S8 at the primary cell and reproduce the E1 per-scene J exactly: `max |dJ| = 0.0` over 29 scenes (`results/e3_summary.json`, `results/e4_summary.json`). The D1 decomposition identity also holds with error 0.0.

**Evidence status of each result.**

| Result | Status | Scenes |
|---|---|---|
| P0 gates, E1 (headline, K2/K1) | **Confirmatory**, pre-registered, hash-locked | 29 held-out test scenes |
| E3, E4, D1 | Secondary (protocols committed before the run, but test scenes already used by E1) | same 29 test scenes |
| E2 | Mechanism analysis, development scenes only | train + validation scenes |
| E5 | Pre-declared protocol, synthetic periodic worlds | none (generated) |
| E3 rho = 0.1 s point and rho* about 0.072 s | **Post-hoc** (not in the pre-registered grid {0, 0.005, 0.02, 0.05} s) | 29 test scenes |
| E5 sparsity diagnosis, validation-fold calibrator analysis, dense n = 20, K = 2 | **Post-hoc exploratory**, see [below](#post-hoc-exploratory-follow-ups-not-pre-registered) | development seeds / validation / 20 dense / 15 test |

**What can be verified with and without gated data.**

| Verified without raw `.h5` data (any fresh clone, also in CI) | Needs gated TSRD access (Hugging Face, pinned revision) |
|---|---|
| 11/11 SHA-256 hash locks (`python reproduce_all.py --check-hashes`) | End-to-end reruns of P0, E1-E4 and D1 from the raw captures |
| Figure regeneration from `results/*.json` (`--regenerate-figures`) | The post-hoc reruns: dense n = 20, K = 2, validation-fold calibrators, E5 diagnosis windows on real scenes |
| `results/paper_numbers.md` regeneration, zero drift (`--paper-numbers`) | Download of the 20 dense scenes (about 2.1 GB) and the 31 development / 30 test scenes |
| Unit and regression tests, the negative-result guard, the README-number check | The 8 tests that open raw captures (they skip without them) |

To run the skipped raw-data tests in CI, grant a Hugging Face token with access to the gated dataset, store it as the repository secret `HF_TOKEN`, run `scripts/select_and_download_scenes.py` before `pytest` and uncomment the marked step in `.github/workflows/ci.yml`. It is off by default so that forks and fresh clones run cleanly.

### P0 Pre-Flight Gates

| Gate | Result | Status |
|---|---|---|
| 1. Replay fidelity of the native scan schedule on a stare capture (target >= 99%) | 0 of 17,618 scan pulses matched; 26,789 replayed. Scan and stare files are independent realizations of the same scene (`results/gate1_fidelity.json`) | FAIL, fallback applied: stare-only world, S0 = native schedule replayed on it |
| 2. Headroom of the full-future oracle over S0, 31 development scenes | rho = 0: dJ +0.061 [+0.047, +0.077], 30 of 31 scenes primary. rho = 0.02: dJ +0.084 [+0.065, +0.105], 28 of 31 primary (`results/p0_multiscene.json`) | PASS (headroom present) |
| 3. Camping check, S3 (EWMA-greedy band-rate) versus S0 | rho = 0: yield +42,370 pulses [+16,530, +72,978], POI -0.733 [-0.805, -0.653], top-3 band dwell share +0.805 | PASS (S3 is the cautionary arm) |

### E1: held-out test sample

29 non-empty scenes of the 30-scene manifest (`config_162` is an empty capture and is excluded). Primary cell, K = 1. Mean over scenes with 95% CIs.

| Policy | POI | Yield (pulses) | Mean TTFI (s) | J | Dwell eff. | Regret vs S6 |
|---|---|---|---|---|---|---|
| S0 | 0.910 [0.875, 0.942] | 7,979 | 3.02 [2.43, 3.65] | 0.899 [0.878, 0.919] | 0.65 | 0.094 [0.074, 0.116] |
| S1 | 0.900 [0.869, 0.931] | 5,450 | 3.23 [2.60, 3.87] | 0.892 [0.871, 0.913] | 0.66 | 0.102 [0.080, 0.124] |
| S2 | 0.872 [0.831, 0.909] | 4,806 | 4.42 [3.52, 5.43] | 0.853 [0.819, 0.883] | 0.65 | 0.141 [0.112, 0.175] |
| S3 | 0.228 [0.159, 0.300] | 59,605 | 16.53 [14.96, 18.01] | 0.449 [0.400, 0.501] | 0.15 | 0.545 [0.492, 0.595] |
| S4 | 0.868 [0.821, 0.910] | 23,638 | 3.35 [2.58, 4.24] | 0.888 [0.859, 0.914] | 0.60 | 0.106 [0.078, 0.136] |
| S4b | 0.436 [0.359, 0.521] | 32,173 | 12.25 [10.39, 13.96] | 0.592 [0.535, 0.654] | 0.20 | 0.402 [0.342, 0.457] |
| S5a_u | 0.912 [0.871, 0.948] | 6,172 | 3.03 [2.39, 3.78] | 0.899 [0.874, 0.920] | 0.68 | 0.095 [0.073, 0.121] |
| S5a_c | 0.900 [0.861, 0.936] | 6,281 | 3.10 [2.45, 3.85] | 0.897 [0.872, 0.918] | 0.68 | 0.097 [0.075, 0.123] |
| S5b_u | 0.905 [0.865, 0.942] | 6,184 | 3.08 [2.42, 3.83] | 0.897 [0.872, 0.919] | 0.68 | 0.096 [0.074, 0.122] |
| S5b_c | 0.900 [0.860, 0.935] | 6,272 | 3.10 [2.45, 3.84] | 0.897 [0.872, 0.918] | 0.67 | 0.097 [0.075, 0.123] |
| S5c_u | 0.912 [0.871, 0.948] | 6,182 | 3.02 [2.38, 3.77] | 0.899 [0.874, 0.921] | 0.68 | 0.094 [0.072, 0.120] |
| S5c_c | 0.902 [0.862, 0.937] | 6,235 | 3.09 [2.44, 3.84] | 0.897 [0.872, 0.919] | 0.68 | 0.097 [0.074, 0.123] |
| S6 (oracle) | 0.997 [0.991, 1.000] | 1,269 | 0.19 [0.06, 0.35] | 0.994 [0.988, 0.998] | 19.33 | 0 |
| S7 (association oracle) | 0.913 [0.873, 0.949] | 7,787 | 2.99 [2.18, 3.91] | 0.900 [0.870, 0.927] | 0.68 | 0.094 [0.066, 0.125] |
| **S8 v2, Rung 1** | 0.894 [0.839, 0.941] | 11,739 | 4.08 [3.10, 5.23] | **0.864 [0.826, 0.897]** | 0.88 | 0.130 [0.097, 0.169] |
| S8 v2, Rung 2 (challenger) | 0.864 [0.810, 0.913] | 19,878 | 5.07 [4.12, 6.16] | 0.831 [0.795, 0.863] | 0.70 | 0.163 [0.131, 0.200] |

- **K1 (no headroom): not met.** J(S6) - J(S0) = +0.094 [+0.074, +0.116].
- **K2 (no gain over S0): MET.** J(S8) - J(S0) = -0.036 [-0.071, -0.005], raw p = 0.015, Holm-adjusted p = 0.128 over the 12 S8-versus-baseline comparisons.
- S8 is significantly better than only S3 and S4b (Holm-adjusted p = 0.0012); against S2 the difference is +0.011 [-0.015, +0.038].
- S8's binned ECE is 0.069 against a Monte Carlo null floor of 0.011. Window coverage is not defined for S8, which issues no predicted window. The S5 variants reach 0.71-0.72 against the 0.80 target.
- Rung 2 is worse than Rung 1 by 0.033 [-0.051, -0.015] on J.

Stratified results by PRI regime, density tercile and low-duty tail are in `results/e1_strata.csv` and `results/e1_summary.json` (the jitter stratum has one emitter).

### E2: mechanism isolate and shuffle control

Primary sample: 21 scenes outside the calibration fold. Gain = S8 minus S0 within each arm's world.

| Arm | dJ [95% CI] | dPOI [95% CI] |
|---|---|---|
| True history | -0.012 [-0.036, +0.015] | +0.005 [-0.019, +0.036] |
| Shuffled in-band gaps | -0.027 [-0.040, -0.016] | -0.005 [-0.021, +0.013] |
| Rate-matched Poisson surrogate | -0.011 [-0.021, -0.0004] | -0.007 [-0.016, +0.001] |

The pooled Rung 1 predictability index is 1.03 (train) and 1.02 (validation). E2-K1 is not evaluable for J (no positive gain to retain). The rank correlation of gain with the per-scene index is not distinguishable from zero (rho = +0.37 locked estimator, -0.035 pure-probe sensitivity; all CIs span zero). Details: `results/e2_summary.json`.

### E3: coupling, retune sweep and generalization

| Arm (rho = 0.02) | J | J minus S8 full | J minus S0 |
|---|---|---|---|
| S8 full | 0.864 | - | -0.036 [-0.071, -0.005] |
| Fixed tau | 0.875 | +0.012 [-0.017, +0.046] | -0.024 [-0.041, -0.006] |
| Uncertainty-sized tau, rho ignored | 0.860 | -0.003 [-0.030, +0.024] | -0.039 [-0.076, -0.009] |
| S8 without rho | 0.851 | -0.013 [-0.030, +0.004] | -0.048 [-0.087, -0.016] |
| S5b_u (point forecast + fixed margin) | 0.897 | +0.034 [+0.006, +0.066] | -0.002 [-0.028, +0.017] |
| S0 | 0.899 | +0.036 [+0.005, +0.071] | - |

- **Break-even retune time rho\*.** (The 0.1 s point was added after E1; the pre-registered grid stops at 0.05 s, so rho\* is exploratory, see [Threats to Validity](#threats-to-validity).) Versus S0 there is no crossing in the swept range {0, 0.005, 0.02, 0.05, 0.1} s: S8 is below S0 at every value (-0.019 [-0.053, +0.014] at 0.1 s). **Versus S5c, rho\* is about 0.072 s** (0.0721 uncoupled, 0.0726 coupled, both statistically supported): S8 passes S5c only where S5c, which ignores retune cost, collapses (S8 minus S5c_c = +0.075 [+0.039, +0.113] at 0.1 s).
- **Leave-one-out folds** (calibrator refit on the other cells), S8 minus S0 in J: 250 MHz +0.000 [-0.025, +0.025]; 500 MHz -0.003 [-0.020, +0.015]; 1000 MHz -0.046 [-0.080, -0.018]; dwell sets D1 -0.022 [-0.053, +0.005], D2 -0.041 [-0.064, -0.021], D3 -0.031 [-0.053, -0.009].
- **Robustness grid** (miss probability {0, 0.1, 0.3} x ToA noise {0, 1, 10 ms}): S8 minus S0 stays between -0.051 and -0.034.
- **K4: met** via the ECE clause (0.069 versus floor 0.011; the coverage clause is not evaluable for S8). **K5: met**: the lower CI bound is not above 0 in all six folds, and the variance non-inferiority check fails (SD ratio 1.216 against the 1.20 margin). **K3** (extra check): S8 minus S5a_c = -0.033 [-0.065, -0.005], met.

### E4: calibration and exploration budget

| eps | ECE, all windows (null floor) | Brier | dJ vs eps = 0 | ESS median | Max importance ratio |
|---|---|---|---|---|---|
| 0% | 0.0694 (0.0114) | 0.1332 | - | - | - |
| 2% | 0.0673 (0.0114) | 0.1349 | -0.004 [-0.020, +0.010] | 6.2 | 50 (= 1/eps) |
| 5% | 0.0611 (0.0111) | 0.1342 | +0.019 [-0.006, +0.046] | 15.5 | 20 (= 1/eps) |
| 100% (reference) | 0.0496 (0.0085) | 0.1196 | - | 319 | 1 |

Labeling and calibration sources, scored on held-out scenes' probe windows (n = 602, 5-fold scene cross-fitting): frozen Rung 1 ECE 0.032 (floor 0.033), Brier 0.099; native-schedule source A ECE 0.120, Brier 0.112; probe audit set C ECE 0.057 (floor 0.034), Brier 0.099 (the probe audit **matches frozen Rung 1 on Brier** (0.0994 versus 0.0989) **but not on ECE**: 0.057 against 0.032, and its floor is 0.034, so its ECE sits above its null floor while frozen Rung 1's does not); censoring-aware nested sub-window labels B cannot calibrate alone (silence is censored, never 0, so only positives remain: ECE 0.872); the naive contrast with silence coded 0 gives ECE 0.063.

- **Theorem 1** (as formalized in `docs/e4_protocol.md`): the finite-sample bound holds in all subsets for Rung 1, but also for uncalibrated Rung 0 and for on-policy windows, so the check does not discriminate. The log-log slope of ECE against sample size is about -0.50 and -0.34 for Rung 1 on the 2% and 5% probe sets, and near zero for Rung 0.
- **Theorem 2:** the max-ratio clause, the ESS clause and the linear-cost clause hold; the clause that the bootstrap SD tracks 1/sqrt(ESS) fails (Spearman 0.42 against the 0.5 threshold), so Theorem 2 as formalized **fails**. The raw IPW index is unstable at 2-5% probing, while the pooled probe-only estimate stays near 1.0-1.1.

### E5: synthetic periodic emitters

Generator and rules: `docs/e5_d1_protocol.md`, `src/radar_replay/e5.py` (12 worlds per cell, 60 s horizon, 12 of 36 bands active).

| Cell (rho = 0.02) | Rung 1 Pi-hat | S0 J | S8 locked J | S8 clairvoyant J | S6 J |
|---|---|---|---|---|---|
| duty 0.5, jitter 0 | 1.32 | 0.594 | 0.609 | 0.974 | 0.999 |
| duty 0.5, jitter 0.1 | 1.36 | 0.614 | 0.596 | 0.977 | 0.999 |
| duty 1.0, jitter 0 | 1.29 | 0.714 | 0.680 | 0.987 | 0.999 |
| duty 1.0, jitter 0.1 | 1.27 | 0.699 | 0.717 | 0.988 | 0.999 |

- **Theorem 3, part A (locked Rung 1): not testable.** No cell reaches Pi-hat >= 2 (maximum 1.36). Locked S8 never beats both S0 and the best S5 variant in any periodic cell.
- **Part B (diagnostic, not S8):** S8's unchanged scheduler fed by a clairvoyant window forecaster (Pi 7.5-13.8 by construction) beats S0 in all 8 matched-rho cells (+0.24 to +0.38). This shows the scheduling logic and harness can exploit a high-Pi forecast; it also wins on the Poisson control, so it does not isolate timing structure.
- The locked forecaster also fails to detect timing structure on these periodic worlds, so the TSRD null cannot be attributed to TSRD alone.

### D1: association gap

Decomposition of the regret J(S6) - J(S8) = 0.130 [0.097, 0.169] on the 29 test scenes. S7 uses ground-truth emitter IDs and is an analytical diagnostic only (not deployable, not a proven upper bound). S4 and S7 run the same UCB and differ only in the reward.

| Term | Mean [95% CI] | Share of total regret |
|---|---|---|
| Future knowledge, J(S6) - J(S7) | 0.094 [0.066, 0.125] | 72% [58%, 87%] |
| Association, J(S7) - J(S4) | 0.012 [-0.012, 0.037] | 9% [-9%, 30%] |
| Algorithm, J(S4) - J(S8) | 0.024 [0.002, 0.045] | 19% [2%, 31%] |
| Two-term form, J(S7) - J(S8) | 0.036 [0.016, 0.062] | 28% [13%, 42%] |

Dwell efficiency and top-3 band dwell share: S0 0.65 / 0.147, S4 0.60 / 0.526, S6 19.33 / 0.650, S7 0.68 / 0.107, S8 0.88 / 0.281 (`results/d1_summary.json`, `results/d1_association_gap.csv`).

### Post-hoc exploratory follow-ups (not pre-registered)

> Everything in this section was run **after** the E1 result was known. It is separate from the confirmatory evaluation above and changes no locked verdict: K2 stays met, K1 stays not met, and the pre-registration, amendment, frozen Rung 1 artifact and E1-E5 results are untouched. The pre-merge state of the pre-registered record is tagged `prereg-main-40d9b82`.

Protocols were committed before each run ([`docs/diagnostic_v2_protocol.md`](docs/diagnostic_v2_protocol.md), [`docs/dense_amendment.md`](docs/dense_amendment.md), [`docs/k2_and_validation_protocol.md`](docs/k2_and_validation_protocol.md)); the full write-up is [`docs/diagnostic_v2_report.md`](docs/diagnostic_v2_report.md); outputs are in `results/diagnostic_v2/`, `results/dense_sanity/`, `results/dense_eval/` and `results/k2_eval/`. A second round added the n = 20 dense evaluation, K = 2, the validation-fold calibrator analysis and CI.

**1. Why Rung 1 failed E5.** Development seeds 1000-1011, pooled Pi-hat / Brier / AUROC, pure-probe windows (premise: Pi-hat >= 2).

| cell | raw Rung 0 | Rung 1 (frozen) | Rung 1 on dense history | phase-locked | clairvoyant Pi |
|---|---|---|---|---|---|
| duty 0.5, jitter 0 | 1.17 / .0427 / .710 | 1.24 / .0594 / .708 | 15.5 / .0214 / .978 | 1.77 / .0405 / .812 | 18.64 |
| duty 0.5, jitter 0.1 | 1.12 / .0457 / .713 | 1.25 / .0609 / .714 | 8.0 / .0418 / .937 | 2.12 / .0452 / .818 | 17.50 |
| duty 1, jitter 0 | 0.87 / .0542 / .666 | 1.25 / .0719 / .704 | 14.4 / .0168 / .994 | 2.44 / .0492 / .827 | 14.46 |
| duty 1, jitter 0.1 | 0.84 / .0551 / .642 | 1.18 / .0746 / .682 | 9.3 / .0410 / .970 | 2.20 / .0526 / .825 | 14.48 |

The bottleneck is observation sparsity, not model capacity: the same Rung 1 fed every true pulse of the band (an oracle bound, not a causal policy) reaches Pi-hat 8-15. The isotonic map, fitted at a TSRD hit rate of about 0.18 and applied at about 0.05, worsens Brier. A causal phase-locked period estimator clears Pi-hat >= 2 in 3 of 4 cells (2.12-2.44) and misses duty 0.5 / jitter 0 (1.77); it stays far below the clairvoyant 14-19.

**2. Calibrator sensitivity.** All seven calibrators (frozen, `loco_w250/500/1000`, `lodo_D1/D2/D3`) are equally good calibrators (Brier .1009-.1015). The first version of this analysis, on the 29 test scenes, suggested that `loco_w500` brings S8 to parity with S0 (-0.003 versus -0.036 for the frozen map); that was adaptive (test scenes, after the result was known) and **did not replicate** in the clean version on the 10 validation scenes, where S8 - S0 is -0.008 [-0.039, +0.036] (frozen), +0.001 (`loco_w250`) and -0.035 [-0.066, -0.001] (`loco_w500`, now the worst). The calibrator ranking is scene-sample noise; no calibrator makes S8 beat S0 on either scene set.

**3. Dense scenes (> 30 MiB), n = 20.** Declared in [`docs/dense_amendment.md`](docs/dense_amendment.md) before download: 20 `test_stare` scenes above 30 MiB (33-200 MiB, 5 per size stratum, 2.1 GB), S0 / S5c / locked S8 v2, no retuning (`results/dense_eval/`). S8 - S0 on J is **-0.015 [-0.030, +0.000]** (J: S0 0.907, S5c 0.915, S8 0.892), so the pre-registered K2 rule is met on dense scenes as well; Rung 1 Pi-hat is 1.065 [1.057, 1.076] with 0 of 20 scenes reaching 2. Policy runs take at most 3 s and 0.6 GiB.

**Runtime and memory per policy** (dense n = 20, one process per run on the development machine, `OMP_NUM_THREADS=1`; mean [min, max] over 20 scenes of 33-200 MiB; source `results/dense_eval/dense_headline.csv`). The per-run phase breakdown (tune, dwell, retune) is **not stored separately**: "policy run" is the closed-loop replay of the whole 30 s capture's decisions, "load" is the HDF5 read, and "process wall" also includes interpreter start and imports. Per-decision latency is therefore not reported.

| Policy | Policy run, s | HDF5 load, s | Process wall, s | Peak RSS, MiB |
|---|---|---|---|---|
| S0 | 0.17 [0.09, 0.30] | 1.86 [0.59, 3.56] | 7.09 [5.57, 8.91] | 363 [205, 595] |
| S5c_c | 2.68 [1.75, 3.59] | 1.85 [0.61, 3.56] | 9.56 [7.59, 11.84] | 360 [202, 575] |
| S8 v2 | 2.27 [1.68, 3.00] | 1.87 [0.62, 3.54] | 9.13 [7.21, 11.40] | 363 [206, 583] |

**4. K = 2 dual-channel receiver** (15 of the E1 test scenes, secondary, `results/k2_eval/`; my own S0 and S5c K = 2 adaptations, declared in [`docs/k2_and_validation_protocol.md`](docs/k2_and_validation_protocol.md)). A second receiver adds 0.04-0.06 J to every policy, but S8 - S0 is -0.069 [-0.132, -0.017] at K = 1 and -0.069 [-0.130, -0.026] at K = 2; S8 does not gain relative to the native schedule.

**5. Statistics.** [`results/stat_reconciliation.md`](results/stat_reconciliation.md) reconciles dJ = -0.036, the percentile bootstrap CI [-0.071, -0.005], raw p = 0.015 and Holm-adjusted p = 0.128: the K2 rule is a one-sided CI condition about superiority, the Holm p is familywise inference about a difference; together they show no evidence of a gain and a loss that is suggestive but not familywise-significant.

![Diagnostic v2: forecaster capability diagnosis on E5 combs](results/diagnostic_v2/fig_forecaster_diagnosis.png)
*Fig. D2a: forecaster diagnosis ([PDF](results/diagnostic_v2/fig_forecaster_diagnosis.pdf)).*

![Diagnostic v2: calibrator sensitivity](results/diagnostic_v2/fig_calibrator_sensitivity.png)
*Fig. D2b: calibrator sensitivity ([PDF](results/diagnostic_v2/fig_calibrator_sensitivity.pdf)).*

Disclosures: post-hoc; the earlier 5-scene dense sanity check (`results/dense_sanity/`) is superseded by the n = 20 evaluation; E5 diagnostics use development seeds only; the calibrator comparison reuses the 29 E1 test scenes; the dense scenes are outside the pre-registered sample (their selection was declared before download); the phase-locked estimator was run twice (a peak-selection bug was fixed after run 1, with Pi-hat unchanged to two decimals); a 0.2 ms period grid was used instead of the protocol's 1 ms. Reproduce with `python -m radar_replay.diag_v2 --forecaster`, `--calibrators`; `python -m radar_replay.val_calibrators`; `python -m radar_replay.dense_eval --select/--download/--run --allow-test`; `python -m radar_replay.k2_eval --allow-test`.

### Figures

Regenerated from `results/*.json` by `python reproduce_all.py --regenerate-figures` (PDF and 300-DPI PNG in `figures/`, no raw data needed). Every number is traced in [`results/paper_numbers.md`](results/paper_numbers.md); corrections to earlier statements are in [`docs/errata.md`](docs/errata.md).

![E1 headline: J, POI, TTFI and dwell efficiency across S0-S8 with 95% CIs](figures/fig1_e1_headline.png)
*Fig. 1: E1 headline ([PDF](figures/fig1_e1_headline.pdf)).*

![E2 shuffle and Poisson controls, and E5 locked Rung 1 versus clairvoyant S8](figures/fig2_e2_e5_predictability.png)
*Fig. 2: E2 and E5 predictability ([PDF](figures/fig2_e2_e5_predictability.pdf)).*

![E3 retune sweep with rho-star, coupling ablation and leave-one-out folds](figures/fig3_e3_retune_ablation.png)
*Fig. 3: E3 retune sweep, ablation and folds ([PDF](figures/fig3_e3_retune_ablation.pdf)).*

![E4 calibration against the null floor and the D1 association-gap waterfall](figures/fig4_e4_d1_calibration_gap.png)
*Fig. 4: E4 calibration and D1 waterfall ([PDF](figures/fig4_e4_d1_calibration_gap.pdf)).*

---

## Installation and Quick Start

```bash
git clone https://github.com/Saumiyav01/smart-radar-adaptive-scanning.git
cd smart-radar-adaptive-scanning
pip install -r requirements.txt

# unit and regression tests (pytest.ini sets pythonpath = src)
python -m pytest -q

# verify every SHA-256 lock, regenerate the figures and the paper-numbers sheet (no raw TSRD data needed)
python reproduce_all.py --check-hashes --regenerate-figures --paper-numbers
git diff --exit-code results/paper_numbers.md     # zero drift

# the two pre-registration locks on their own
sha256sum -c docs/preregistration.sha256 docs/preregistration_amendment_s8.sha256
```

The captures are not in the repository. They come from a gated Hugging Face dataset (access must be granted to your account), pinned at revision `112dd8866f5dff5b015438c26227f7fe152e54d1`:

```bash
python scripts/select_and_download_scenes.py          # 31 development stare scenes into data/tsrd_raw/
python scripts/select_and_download_test_scenes.py     # fixed 30-scene test sample; read docs/e1_protocol.md first
```

Each experiment has a protocol in `docs/` and a runner. For example, E1 runs once on the manifest sample and refuses to start if a lock does not verify:

```bash
PYTHONPATH=src python -m radar_replay.e1 --manifest results/e1_test_manifest.json --allow-test
```

---

## Technical Challenges and Engineering Decisions

| Challenge | Decision |
|---|---|
| **Gate 1: scan and stare files do not correspond** (0 of 17,618 pulses matched) | The files are independent captures of the same transmitter library, so exact scan replay is impossible. The experiments use a stare-only world with an explicit receiver model, and S0 is the native schedule replayed on it. A brute-force implementation of the same visibility rule matches the harness exactly. |
| **Rung 2's gain is confounded with band persistence** | An ablation shows persistence-only trees reach Brier 0.052 and timing-only trees 0.053 against 0.047 for the full model. Rung 1 was locked as primary so that the headline claim stays attributable to arrival timing; Rung 2 is reported as a challenger. |
| **S8 v1 camped on busy bands** (validation J 0.594, top-3 dwell share 0.846) | The staleness weight was made unbounded (eta = 5) and a novelty bonus (nu = 1.0) replaced the hard initial sweep, chosen on validation scenes with a selection rule written into the code first. This fix was disclosed in the amendment, and S8 v2 still did not beat S0 on the train scenes (-0.028 [-0.050, -0.006]). |
| **Raw IPW index is unstable** (200-500 against a reference near 10 at 2-5% probing) | The pooled probe-only estimator was locked as primary; raw IPW is logged as a variance diagnostic. |
| **SHA-256 locks must be byte-exact** (`core.autocrlf` rewrites line endings) | `.gitattributes` marks the locked files `-text`; hashes are computed on the committed blob and the working file, and both must match. |
| **Empty test scene `config_162`** (0 pulses, 0 emitters) crashed the first E1 aggregation | The rule (named, excluded from scene-level statistics) was written into the protocol addendum before the rerun; the partial output was deleted unread. |
| **Legacy notebook is not causal** | `legacy/radar_scheduling.ipynb` groups pulses by true emitter label and draws hits from hand-set probabilities (`results/p0_metadata_audit.md`, section 4b). It is kept for history and is not used by any result here. |

---

## Limitations and Disclosures

- **Small scenes only.** Development and test scenes are capped at 30 MiB per file (68 of the test files qualified). A declared 20-scene evaluation on 33-200 MiB scenes (Diagnostic v2) found no S8 gain (-0.015 [-0.030, +0.000]); it is outside the pre-registered sample.
- **Paper-defined design axes.** TSRD ships one receiver configuration (500 MHz bands, a fixed dwell list, no retune field). The 250 and 1000 MHz channelizations, the dwell sets D2 and D3, and the retune cost rho are modelling choices defined in the pre-registration.
- **Formalizations are mine.** The text of Theorems 1-3, the E2 conditions, the definition of the low-duty tail, and several metric definitions were written into the protocols by the implementer and should be checked against the paper. Theorem 2 clause (c) fails (Spearman 0.416 against a 0.5 threshold) and the raw IPW effective sample size is only about 2-5% of the windows; both are recorded in [`docs/errata.md`](docs/errata.md).
- **Rung 1 predictability limitation.** The locked forecaster has a predictability index of about 1 on TSRD and about 1.3 on the synthetic periodic worlds of E5, so it does not detect timing structure even where it exists. The clairvoyant arm in E5 is a diagnostic, not S8.
- **Calibrator dependence.** In E3, calibrators fit on other cells gave S8 results closer to S0 (500 MHz fold -0.003) than the frozen artifact (-0.036). Diagnostic v2 shows it is not about calibration quality (all calibrators have Brier .1009-.1015) and that the E3 pattern does not replicate on validation scenes, so it is best read as scene-sample noise.
- **Validation was consumed.** S8's staleness and novelty settings were chosen on the 10 validation scenes. E1, E3 and E4 use the same 29 held-out test scenes (so E3 and E4 are secondary analyses); **E2 uses development scenes only** (train and validation, never the test files); **E5 is synthetic** (generated periodic-comb worlds, no TSRD scene), and D1 decomposes the E1 test results.
- **S7 is not a bound.** It is an association-oracle diagnostic, not a proven upper bound.
- **Raw data excluded.** No `.h5` capture, cache or model binary is tracked; the Rung 2 tree and logged windows live under the ignored `data/` directory. How to obtain the gated captures is in [`data/tsrd_raw/README.md`](data/tsrd_raw/README.md).
- **Window coverage** is defined only for forecasters that issue a predicted window (S5); it is not defined for S8.

### Threats to Validity

- **Sample size.** The held-out evidence is 29 non-empty test scenes (30 sampled; `config_162` is empty), so confidence intervals are wide: the K2 interval, [-0.071, -0.005], is close to zero at its upper end and the Holm-adjusted p-value for S8 versus S0 is 0.128.
- **Scene size.** Scenes are capped at 30 MiB per file, so they are small (median 15 emitters per development scene). A declared post-hoc 20-scene evaluation on larger scenes (Diagnostic v2) found no S8 gain.
- **K = 1 primary scope.** Every headline run uses K = 1, the TSRD native configuration. K = 2 was evaluated only post hoc, on 15 scenes (Diagnostic v2), with S0 and S5c adaptations of my own.
- **World change from Gate 1.** Scan files cannot be replayed on stare files (0 of 17,618 pulses matched), so the evaluation uses a stare-only world and S0 is the native schedule replayed on it, not the original scan data.
- **Theorem 2 clause (c).** The clause that the IPW bootstrap SD tracks 1/sqrt(ESS) fails: Spearman 0.416 against a 0.50 threshold chosen by the implementer. Theorem 2 as formalized therefore fails, and the raw IPW estimate is treated as a diagnostic (`docs/errata.md`).
- **Calibrator dependence.** S8 - S0 moves with the isotonic map (E3 folds: -0.003 to -0.046), although every calibrator has the same Brier (.1009-.1015). The clean validation-scene analysis did not reproduce the E3 ordering, so the dependence is real but its direction is scene-sample noise.
- **IPW effective sample size.** The raw importance-weighted estimate has an effective sample size of only about 2-5% of the windows; it is treated as a diagnostic, and the pooled probe-only estimator is the primary Pi-hat (`docs/errata.md`, entry 1).
- **Reuse of the test scenes.** E1, E3 and E4 (and the D1 decomposition of E1) use the same 29 test scenes, so E3 and E4 are secondary analyses. E2 uses development scenes and E5 uses synthetic worlds, so neither reuses a test scene.
- **The rho = 0.1 s point in E3 was added after E1.** The pre-registered retune grid is {0, 0.005, 0.02, 0.05} s (`docs/preregistration.md`). The E3 protocol, committed after the E1 result was known, extended the sweep to {0, 0.005, 0.02, 0.05, 0.1} s. The reported break-even **rho\* of about 0.072 s versus S5c exists only because of that post-hoc 0.1 s point**: within the pre-registered grid S8 never passes S5c or S0. Treat rho\* as exploratory.

### What Would Change the Verdict

S8, its forecaster and the amendment are locked, so any of the following would need a new pre-registered amendment and a fresh run.

- **A forecaster class that reaches Pi-hat >= 2 on the E5 periodic combs** under the locked uniform-probe measurement. Rung 1 reaches only 1.27-1.36 there, so Theorem 3 part A is untestable today. Diagnostic v2 found a causal phase-locked estimator reaches 2.12-2.44 in 3 of 4 comb cells, so a candidate exists; it would need a new pre-registered amendment and fresh run.
- **A fresh pre-registration.** Any reversal needs a new, hash-locked pre-registration with a held-out sample that no earlier analysis has touched; the post-hoc results here (including the validation-fold and K = 2 numbers) cannot serve as that confirmation.
- **A phase-locked forecaster with deliberate revisits.** The E5 diagnosis shows the bottleneck is observation sparsity: with dense history Rung 1 reaches Pi-hat 8-15, but the dwell policy only sees what it dwells on. A policy that revisits bands on purpose to gather a denser period history, feeding a phase-locked estimator, is the untested design most likely to clear Pi-hat >= 2 in practice (the causal phase-locked estimator reaches 2.12-2.44 in 3 of 4 comb cells even without revisits).
- **A classical optimized periodic-search baseline.** S0 is the native schedule. A tuned periodic or scan-rate-optimized search (dwell and revisit intervals chosen per band load) is a stronger classical comparator than S0 and has not been run; if it also beat S8, the negative result would strengthen, and it bounds what any forecaster must beat.
- **Dense scenes above 30 MiB.** A declared post-hoc 20-scene evaluation found no S8 gain (-0.015 [-0.030, +0.000]), so this is unlikely, but it is not a pre-registered test.
- **Other retune regimes.** A post-hoc K = 2 check on 15 scenes found S8 - S0 unchanged (-0.069 at K = 1 and K = 2); other regimes, where the primary cell is no longer the binding setting, remain untested. For reference, in the swept range S8 never crosses S0 (E3); it passes S5c only above rho* of about 0.072 s.

---

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Replay harness, P0 metadata audit, Gates 1-3 | Complete |
| 2 | Hash-verified splits, baselines S1-S5 and S7, pre-registration and hash lock | Complete |
| 3 | Intercept logger and epsilon-probes, forecaster ladder, S8, validation fix, amendment 001 | Complete |
| 4 | E1 (held-out headline), E2, E3, E4, E5, D1 | Complete |
| 5 | Figures, `results/paper_numbers.md`, `docs/errata.md`, `reproduce_all.py`, negative-result regression test | Complete |
| D2 | Post-hoc follow-ups (Diagnostic v2): forecaster capability, calibrator sensitivity (validation folds), dense n = 20, K = 2, statistical reconciliation, CI (post-hoc exploratory, merged from `diagnostic-v2`) | Complete |
| 6 | Reproducibility and submission pass: CRLF lock restoration, skip guards, CI, merge, tags `prereg-main-40d9b82` and `v1.0-i2cwn-submission` | Complete |

---

## References and Acknowledgements

- **Dataset:** Turing Synthetic Radar Dataset (TSRD), Hugging Face dataset `alan-turing-institute/turing-synthetic-radar-dataset`, version v1.4.1, pinned at revision `112dd8866f5dff5b015438c26227f7fe152e54d1`. License per its Hugging Face metadata: apache-2.0.
- **Libraries:** NumPy 2.2.6, h5py 3.16.0, SciPy 1.16.1, scikit-learn 1.7.1, huggingface_hub 1.33.0, pytest 9.2.0 (`requirements.txt`).
- **Protocols and evidence in this repository:** [`docs/preregistration.md`](docs/preregistration.md), [`docs/preregistration_amendment_s8.md`](docs/preregistration_amendment_s8.md), [`docs/e1_protocol.md`](docs/e1_protocol.md), [`docs/e2_protocol.md`](docs/e2_protocol.md), [`docs/e3_protocol.md`](docs/e3_protocol.md), [`docs/e4_protocol.md`](docs/e4_protocol.md), [`docs/e5_d1_protocol.md`](docs/e5_d1_protocol.md), [`docs/errata.md`](docs/errata.md), [`docs/diagnostic_v2_protocol.md`](docs/diagnostic_v2_protocol.md), [`docs/diagnostic_v2_report.md`](docs/diagnostic_v2_report.md), [`results/paper_numbers.md`](results/paper_numbers.md), [`results/p0_report.md`](results/p0_report.md), [`results/phase3_report.md`](results/phase3_report.md), [`results/p0_metadata_audit.md`](results/p0_metadata_audit.md).

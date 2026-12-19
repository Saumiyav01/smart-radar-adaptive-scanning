# P0 Task 1.1b - TSRD metadata audit (complete)

Status: **COMPLETE for scan metadata. One item is deferred: stare replay fidelity (see 6).**

## 1. Pinned revision and downloaded sample

- Repo: `alan-turing-institute/turing-synthetic-radar-dataset` (dataset, gated, apache-2.0).
- **Pinned revision: `112dd8866f5dff5b015438c26227f7fe152e54d1`.** It is the head of `main` and
  the commit behind tag `v1.4.1`, confirmed through `list_repo_refs` (tags: v1.3, v1.4, v1.4.1).
- Everything below was read from that revision, downloaded into `data/tsrd_raw/` (git-ignored via `data/`).

Downloaded:

| File | Size |
|---|---:|
| scan/train_scan/data_stats.csv, data_stats_global.csv | 1.0 MiB, <1 KiB |
| scan/val_scan/data_stats.csv, data_stats_global.csv | 0.1 MiB, <1 KiB |
| scan/train_scan/config_0..4.h5 | 5.5, 0.8, 4.3, 3.8, 3.0 MiB |

Not downloaded: any test file; the stare set; `stare/train_stare/config_0.h5`, which is 112.1 MiB
and exceeds the 100 MiB limit set for this task.

Other stare configs from the same split are smaller: config_1 is 23.8 MiB, config_2 is 67.8 MiB,
config_3 is 74.6 MiB and config_4 is 68.6 MiB.

## 2. Receiver (identical in all 5 files)

| Field | Value |
|---|---|
| Receiver count **K** | **K = 1.** Each file has exactly one `metadata/receiver` group with `scan_mode='Scanning'`. Nothing indicates a second simultaneous receiver. |
| **Band width** | **500 MHz only** (attribute is spelled `bandwith_mhz`). |
| 250 / 1000 MHz bands | **Not present in TSRD scan metadata.** They would have to be synthesized, which needs full-band data (stare). |
| freq_range_mhz | [5, 18000] |
| dwell_centres_mhz | 36 centres, 250, 750, ..., 17750 (spacing 500 MHz, so bands abut with no overlap and no gap) |
| dwell_times_s | 0.1 s x 7 and 0.05 s x 29, in this order: [0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.05 x8, 0.1, 0.1, 0.1, 0.05 x15] |
| Cycle length | 2.15 s (sum of dwell times). The collection time of 30 s gives 13.95 cycles. |
| Other attributes | collection_time_s=30, gain_db=10, sensitivity_dbm=-110, freq_noise_scale_mhz=0.5, toa_noise_scale_us=0.025, pw_noise_scale_us=0.005, pw_res_us=0.0069, speed 0, start position [100,100] km |
| **Retune/switch field** | **None.** There is no retune, switch-time or gap parameter in the receiver metadata, and the dwell times tile the cycle with no gaps. |

So **the admissible dwell set D in TSRD is not a choice**: each band has one fixed dwell time
(0.05 s or 0.1 s), and the order is a fixed round-robin from t = 0. A retune cost, a set of dwell
lengths, and the 250/500/1000 MHz bandwidth set would be modelling assumptions of the paper, not TSRD facts.
They must be defined in `docs/preregistration.md`.

### Scan fidelity check (computed)

- ToA is in microseconds. It is globally non-decreasing in every file and has no duplicate ToA values.
- Assuming a cyclic schedule starting at t = 0, **100.00 % of pulses in all 5 files lie inside the
  band of the dwell active at their ToA**, and no other phase offset does better.
- The scan files are therefore a single realization of a fixed schedule. A policy that picks a different
  (band, s, tau) cannot be replayed from them. Pulses outside the scheduled dwell are not in the file.
- Replaying arbitrary windows needs the stare files, which are the full-band stream.

## 3. Sample counts (`train_scan/config_0..4`)

| Config | Pulses | Emitter labels observed | Transmitter groups |
|---|---:|---:|---:|
| 0 | 138,656 | 71 | 86 |
| 1 | 17,618 | 18 | 21 |
| 2 | 108,470 | 45 | 64 |
| 3 | 94,639 | 52 | 64 |
| 4 | 61,199 | 70 | 92 |
| **Total** | **420,582** | | |

- Label = transmitter index. In every file the label set is a subset of the `transmitters_k` indices.
  Not every transmitter produces pulses.
- Global stats (`data_stats_global.csv`):
  - train_scan: 2500 files, 169,730,572 pulses, mean 67,892 per file (min 7, max 345,552), mean 41.06 emitters per file.
  - val_scan: 250 files, 15,500,828 pulses, mean 62,003 per file (min 112, max 199,535).
- Frequencies observed in the sample are at most about 12.0 GHz, though dwells go to 18 GHz. So dwells 25-36
  (above about 12 GHz) are almost empty in the sample: 1 pulse in config_0, none in cfg1, 2, 4, and 2 in cfg3.
- **Notebook discrepancy.** The old notebook reported `config_0` with 169,617 pulses, 96 transmitters
  and 72 labels. The current v1.4.1 file has 138,656 pulses, 86 transmitters and 71 labels, so the dataset
  was regenerated (`date_created` 2026-11-06) and the old numbers can't be reproduced.

## 4. How `pri_config` encodes regimes

Each transmitter has `pri_config.attrs['pri_mode']`, `pri_group_size`, and `pris_us`.
Counts over the 327 transmitter groups in the 5 files:

| pri_mode | Count | `pris_us` length / group_size seen | Example |
|---|---:|---|---|
| Fixed | 130 | 1 / 1 | [3000.0] |
| Staggered | 91 | n / n for n = 3, 4, 5, 6 | [50, 75, 100, 125] (4/4) |
| SwitchDwell | 65 | 3 / 2, 3, 4, 5 | [50, 100, 150] (3/3) |
| Jittered | 41 | 3 / 1 or 2 | [12.742, 14.585, 13.884] |

- `Jittered` PRI values are not round numbers, which is consistent with 3 values describing a random distribution around a mean. Its exact semantics are not stated in the metadata.
- Frequency (`freq_mode`): FixedSingle 168, HoppingSawtooth 38, RandomRange 32, FixedMultiSimultaneous 44, HoppingLinear 29, RandomFixed 16.
- Pulse width (`pw_mode`): Fixed 159, Seq-Fixed 168.
- Scan type: Circular 320, Omni 7.

### Proposed deterministic rule (needs your approval before preregistration)

| Paper regime | Rule from metadata | Status |
|---|---|---|
| constant | `pri_mode == 'Fixed'` | direct |
| stagger | `pri_mode == 'Staggered'` | direct |
| jitter | `pri_mode == 'Jittered'` | direct |
| agile | `pri_mode == 'SwitchDwell'` (PRI changes between dwells) | **assumption**, since TSRD has no "agile" tag |
| bursty | **no metadata field.** Needs a data-derived definition (e.g. from beam illumination: `scan_type=='Circular'` with a given beam width and scan rate gives on/off pulse trains) | **undefined, needs your decision** |

The SwitchDwell mapping to agile and the bursty definition are my interpretations. I could not verify the
SwitchDwell semantics from the metadata alone.

## 4b. Causality audit of the existing notebook (read-only, nothing modified)

Notebook: `radar_scheduling.ipynb`, 111 cells.

### Summary

- No old component conforms to the strict-causality rule (policy sees only PDWs in executed
  (band, s, s+tau)).
- All classes assume emitter identity is known, there is no band/dwell model, and outcomes are
  synthetic.

### Findings

| # | Location | Flag |
|---|---|---|
| 1 | Cell 33 | `tracks[tx] = data[labels == tx]`. The ground-truth label is used to group pulses into per-emitter tracks, which is oracle association. |
| 2 | Cells 35, 39 | `build_temporal_features` computes `delta_toa` within an oracle track, so the inter-pulse delta only exists because the label grouping is given. |
| 3 | Cell 44 | `create_sequences` takes the target `y` as the next PDW of the same emitter (a future pulse) and keeps `sequence_emitters`. This is acceptable only as a training target. The inputs are oracle tracks. |
| 4 | Cell 40 | The split is a temporal 70/15/15 within each emitter inside a single config file. There is no scene-level split, so train, val and test share the same transmitters. This is not the TSRD `val_scan` / `test_scan` split. |
| 5 | Cell 49 | The test slice of `config_0` was already evaluated, and the validation set was used to tune the gate (cells 64-73). |
| 6 | Cells 70-73 | Gate target `gate_target_val` is derived from the true next delta. `gru_delta_val` and `stat_delta_val` come from oracle tracks. The 5-fold CV used `shuffle=True` on overlapping windows, which leaks across folds. |
| 7 | `BayesianStateTracker` (cell 84) | Clean in isolation, because it only consumes a hit/miss Boolean. Its input is a simulated hit, and it has no (band, dwell, time) state. |
| 8 | `EmitterScorer` (cell 99) | Inputs (`predicted_delta`, `confidence`, `uncertainty`) are hand-set constants in `emitter_configs`. No forecaster output feeds them. |
| 9 | `RendezvousPredictor` (cell 101) | Uses `current_toa + predicted_delta` per emitter, which requires a known emitter identity. It has no band or dwell constraint and no calibrated uncertainty. |
| 10 | `ThompsonSamplingScheduler` (cell 102), `ExplorationThompsonScheduler` (cell 104) | Arms are emitter IDs, so the policy chooses *which emitter* to look at, not a (band, dwell). That presupposes oracle association. |
| 11 | `AdaptiveScanSystem` (cell 103) | Hits are drawn from `true_hit_probability` in `emitter_configs`, labelled "hidden environment truth" in the code. Emitter arms are named by true IDs (TX_29, TX_40, TX_66, TX_81). It is a simulator, not a PDW replay, and the numbers cannot support the paper's claims. |
| 12 | Cell 0 | `hdbscan` is only imported and an install message printed. HDBSCAN clusters are **not** used anywhere. |
| 13 | Cells 22-24 | Per-emitter period estimation uses the labels, which is acceptable for exploration only. |
| 14 | Whole notebook | Hardcoded `/content/...` paths, no pinned dependencies, and no seeds for the TF/GRU training. |

True periods (PRI metadata from `metadata/transmitters`) were used only for exploratory plots in
cells 13-24 and do not enter the five classes directly.

## 5. Honest limits

- This audit used 5 of 2500 train configs and no val h5 files. Receiver values were identical across the 5 files,
  but I haven't verified them for all 2500, and I haven't read any val or test h5.
- The 500 MHz-only band and the lack of a retune field were verified in these 5 files only.

## 6. Open items before Task 1.2

1. **Stare replay fidelity (Task 1.3).** `stare/train_stare/config_0.h5` is 112.1 MiB, above the 100 MiB limit, so
   I didn't download it. `stare/train_stare/config_1.h5` is 23.8 MiB and pairs with scan `config_1`. Please approve
   it as a substitute, or raise the limit.
2. Confirm the regime rule above, especially agile (= SwitchDwell) and a definition for bursty.
3. Confirm that the 250/1000 MHz bands and a retune cost are to be treated as paper-defined modelling choices.

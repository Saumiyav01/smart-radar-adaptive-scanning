# Dense-scene amendment (branch `diagnostic-v2`), declared before any of these files were downloaded or run

**Status: a post-hoc secondary extension of the pre-registered evaluation, not part of it.** `main` (`2cbea68`), `docs/preregistration.md`, `docs/preregistration_amendment_s8.md`, their `.sha256` locks and every existing `results/` file are untouched. S8 v2 and its Rung 1 isotonic artifact are not retuned. This amendment replaces the earlier 5-scene sanity check (`results/dense_sanity/`, exploratory, n = 5) with a declared n = 20 evaluation; the five sanity scenes are **excluded** from the draw so that no scene whose outcome was already seen is selected.

## 1. Sample (fixed here, computed from Hugging Face file metadata only, before any download)
- Pool: the 182 files `stare/test_stare/config_*.h5` above 30 MiB at the pinned revision `112dd8866f5dff5b015438c26227f7fe152e54d1` (177 after excluding `config_64, 248, 156, 229, 107`).
- Strata by size (MiB): (30, 60], (60, 100], (100, 140], (140, 225]; **5 files per stratum**, drawn without replacement from the name-sorted stratum with `numpy.random.default_rng(20260101)` (`radar_replay.dense_eval.select`, output `results/dense_eval/selection.json`).
- Disk budget: 3072 MiB for the whole sample. The sample totals 2071 MiB, within budget, so no size cap is applied. The largest file in the pool (221.2 MiB) was not drawn; the sample spans 32.6 to 200.1 MiB. This is stated so the reader does not assume the full 30-221 MiB range was exercised at its upper end.

| scene | MiB | stratum |
|---|---|---|
| config_115.h5 | 41.9 | (30,60] MiB |
| config_148.h5 | 42.5 | (30,60] MiB |
| config_20.h5 | 50.9 | (30,60] MiB |
| config_232.h5 | 32.6 | (30,60] MiB |
| config_39.h5 | 57.6 | (30,60] MiB |
| config_1.h5 | 82.5 | (60,100] MiB |
| config_117.h5 | 92.9 | (60,100] MiB |
| config_146.h5 | 63.9 | (60,100] MiB |
| config_45.h5 | 70.2 | (60,100] MiB |
| config_74.h5 | 63.9 | (60,100] MiB |
| config_118.h5 | 139.1 | (100,140] MiB |
| config_150.h5 | 102.1 | (100,140] MiB |
| config_35.h5 | 111.4 | (100,140] MiB |
| config_46.h5 | 129.3 | (100,140] MiB |
| config_60.h5 | 122.5 | (100,140] MiB |
| config_158.h5 | 200.1 | (140,225] MiB |
| config_217.h5 | 155.7 | (140,225] MiB |
| config_224.h5 | 185.1 | (140,225] MiB |
| config_235.h5 | 184.4 | (140,225] MiB |
| config_27.h5 | 142.0 | (140,225] MiB |

## 2. Runs
Primary cell (500 MHz bands, dwell set D1, rho = 0.02 s, K = 1). Policies: **S0** (native periodic schedule), **S5c** (`S5c_c`, the best forecast baseline in E1) and **locked S8 v2 / Rung 1** (frozen artifact, `eta = 5`, `nu = 1`, offsets {0, 0.05, 0.1, 0.2}), zero retuning. Plus one pure-probe run per scene (eps = 100 %, base S0) to estimate the Rung 1 predictability index Pi-hat. Each run is a separate process with `psutil` peak resident memory and wall time. The pre-registration, amendment and Rung 1 artifact hashes are verified before the run.

## 3. Outputs and statistics
`results/dense_eval/dense_headline.csv` (per scene and policy: file size, emitter count, pulses, pulse density, J, POI, mean TTFI, Pi-hat, load / run / wall seconds, peak RSS) and `results/dense_eval/dense_summary.json`. Scene-level means with **10,000-resample percentile bootstrap 95 % CIs over scenes** (seed 0, same routine as E1) for J, POI, TTFI, emitter count, pulse density, runtime, peak RAM and Pi-hat, and paired differences S8 - S0 and S5c - S0 for J, POI and TTFI. No multiplicity correction is applied: one primary contrast is declared.

## 4. Decision rule (declared)
**Primary contrast:** J(S8) - J(S0). Following the K2 rule of the pre-registration, S8 is reported as **not beating S0** if the lower 95 % CI bound is not above 0, and as beating S0 only if it is above 0. Whatever the sign, the result is reported as a secondary dense-scene analysis and does not alter any locked verdict. Pi-hat is reported per scene and as a mean; scenes with Pi-hat >= 2 are counted.

## 5. Disclosures
- Dense test scenes were not in the pre-registered 30-scene sample; this is not a confirmatory test.
- Scene selection is stratified and not uniform over the pool, so the CI describes this sample, not the pool.
- If a scene fails to load or is empty it is reported and dropped, and the count is stated.

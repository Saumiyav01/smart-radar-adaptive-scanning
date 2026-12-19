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

## Status of gates

| Gate | Status |
|---|---|
| 1 - replay fidelity >= 99 % | **FAIL**, fallback applied: stare-only world, S0 = replayed native schedule |
| Remaining P0 gates | not yet run |

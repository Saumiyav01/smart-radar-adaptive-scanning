# legacy

`radar_scheduling.ipynb` is an **early, non-causal prototype** (GRU timing model, Bayesian tracking, Thompson sampling). It groups pulses by their true emitter label and draws hits from hand-set probabilities, so it is not a causal receiver policy (`results/p0_metadata_audit.md`, section 4b). It is kept for history only. No result, test or script in this repository uses it, and it must not be cited as evidence for any claim.

The evaluated code is in `src/radar_replay/`.

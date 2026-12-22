# Repository Layout

| Path | Purpose |
|------|---------|
| `legacy/radar_scheduling.ipynb` | Early non-causal prototype notebook: GRU timing model, Bayesian tracking, Thompson Sampling |
| `src/radar_replay/actions.py` | Receiver action space `a = (b, s, tau)` and retune cost `rho(b, b')` |
| `src/radar_replay/world.py` | Full-capture (stare) TSRD world; ground truth never exposed to a policy |
| `src/radar_replay/env.py` | Closed-loop replay environment with strict intercept-only visibility |
| `src/radar_replay/fidelity.py` | Gate 1: replay fidelity of the native scan schedule vs. a stare capture |
| `tests/` | pytest suites for the replay harness and Gate 1 fidelity |
| `results/` | Gate 1 output (`gate1_fidelity.json`) and P0 audit/report (`.md`) |
| `data/` | Raw TSRD data (git-ignored) |

Run the Gate 1 check:

```bash
python -m radar_replay.fidelity --scan <scan.h5> --stare <stare.h5> --json results/gate1_fidelity.json
```

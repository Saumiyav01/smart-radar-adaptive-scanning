"""Gate 3: S3 (EWMA-greedy on band pulse rate) and camping diagnostics.

S3 is a causal policy: it sees only Observations from its own dwells.

Locked parameters (cautionary arm; not tuned):
    staleness weight  v_b(t) = 1 + ETA * min(1, (t - L_b) / T_REF)
    ETA = 1.0, T_REF = 2.15 s (one native 36-dwell cycle), EWMA alpha = 0.3,
    dwell = shortest element of D.  Every band is visited once first (index order);
    afterwards S3 picks argmax_b  lambda_hat_b * v_b(t).
L_b is the end time of the last dwell on band b.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .actions import Action

ETA = 1.0
T_REF_S = 2.15
EWMA_ALPHA = 0.3


class S3Policy:
    uses_ground_truth = False

    def __init__(self, n_bands: int, tau_s: float, alpha: float = EWMA_ALPHA,
                 eta: float = ETA, t_ref_s: float = T_REF_S):
        self.n_bands, self.tau, self.alpha, self.eta, self.t_ref = n_bands, float(tau_s), alpha, eta, t_ref_s
        self.rate = np.zeros(n_bands)          # EWMA pulses / second
        self.visited = np.zeros(n_bands, bool)
        self.last_end = np.zeros(n_bands)      # L_b

    def staleness(self, t: float) -> np.ndarray:
        return 1.0 + self.eta * np.minimum(1.0, (t - self.last_end) / self.t_ref)

    def next_action(self, ctx) -> Optional[Action]:
        if not self.visited.all():
            b = int(np.flatnonzero(~self.visited)[0])
        else:
            b = int(np.argmax(self.rate * self.staleness(ctx.now_s)))
        s = ctx.earliest_start(b)
        if s + self.tau > ctx.horizon_s + 1e-12:
            return None
        return Action(band=b, start_s=s, tau_s=self.tau)

    def observe(self, obs) -> None:
        r = len(obs.pdws) / (obs.end_s - obs.start_s)
        b = obs.band
        self.rate[b] = r if not self.visited[b] else (1 - self.alpha) * self.rate[b] + self.alpha * r
        self.visited[b] = True
        self.last_end[b] = obs.end_s


def camping_metrics(records, n_bands: int) -> dict:
    """Dwell-allocation concentration; uses only the executed schedule (no labels)."""
    if not records:
        return {"n_dwells": 0, "top1_dwell_share": float("nan"), "top3_dwell_share": float("nan"),
                "band_entropy_norm": float("nan"), "bands_visited": 0}
    dur = np.zeros(n_bands)
    for r in records:
        dur[r.band] += r.end_s - r.start_s
    share = dur / dur.sum()
    srt = np.sort(share)[::-1]
    nz = share[share > 0]
    ent = float(-(nz * np.log(nz)).sum() / np.log(n_bands))
    return {"n_dwells": len(records), "top1_dwell_share": float(srt[0]),
            "top3_dwell_share": float(srt[:3].sum()), "band_entropy_norm": ent,
            "bands_visited": int((dur > 0).sum())}

"""S8: retune-aware scheduler on a frozen dwell-event forecaster.

    G_b(s, tau) = v_b(t) * P_b(s, tau) / (tau + rho(b, b'))
with v_b the locked staleness weight and P_b the forecast probability that the dwell intercepts >= 1 pulse.
(s*, tau*) = argmax over b, tau in D and a small set of start offsets (earliest feasible start + offset).
Ties go to the earliest start, then the shortest dwell, then the lowest band. With K = 2, P is multiplied by the
fraction of the window not already covered by the other channel's latest dwell on the same band.

Causal: uses only the PolicyContext and its own Observations. Where timing carries no information the forecast
reduces to 1 - exp(-rate_b * tau), so G_b ~ v_b * rate_b (staleness-weighted rate scheduling).
"""
from __future__ import annotations

import numpy as np

from .actions import Action
from .forecast import BandHistory, Forecaster

START_OFFSETS_S = (0.0, 0.05, 0.1, 0.2)


class S8Policy:
    uses_ground_truth = False

    def __init__(self, n_bands: int, dwell_set, forecaster: Forecaster, start_offsets=START_OFFSETS_S):
        self.nb = n_bands
        self.D = tuple(sorted(float(x) for x in dwell_set))
        self.fc, self.offsets = forecaster, tuple(start_offsets)
        self.h = BandHistory(n_bands)
        self.visited = np.zeros(n_bands, bool)
        self.last_choice: dict = {}
        self.log: list = []

    @staticmethod
    def _uncovered(ctx, b, s, tau) -> float:
        frac = 1.0
        for (ob, os_, oe) in ctx.other_windows:
            if ob == b:
                frac -= max(0.0, min(oe, s + tau) - max(os_, s)) / tau
        return max(frac, 0.0)

    def candidates(self, ctx):
        out = []
        for b in range(self.nb):
            e0 = ctx.earliest_start(b)
            rho = ctx.retune(ctx.current_band, b)
            for tau in self.D:
                for off in self.offsets:
                    s = e0 + off
                    if s + tau <= ctx.horizon_s + 1e-12:
                        out.append((b, s, tau, rho, off))
        return out

    def next_action(self, ctx):
        if not self.visited.all():
            b = int(np.flatnonzero(~self.visited)[0])
            s = ctx.earliest_start(b)
            if s + self.D[0] > ctx.horizon_s + 1e-12:
                return None
            self.last_choice = {"sweep": True}
            return Action(band=b, start_s=float(s), tau_s=self.D[0], channel=ctx.channel)
        cands = self.candidates(ctx)
        if not cands:
            return None
        P = self.fc.predict_many(self.h, [(b, s, t) for b, s, t, _, _ in cands], ctx.now_s)
        best, arg = -np.inf, None
        for (b, s, tau, rho, off), p in zip(cands, P):
            p_eff = p * self._uncovered(ctx, b, s, tau)
            G = self.h.staleness(b, ctx.now_s) * p_eff / (tau + rho)
            key = (G, -off, -tau, -b)
            if arg is None or key > best:
                best, arg = key, (b, s, tau, p, G)
        b, s, tau, p, G = arg
        self.last_choice = {"band": b, "p": float(p), "G": float(G)}
        return Action(band=int(b), start_s=float(s), tau_s=float(tau), channel=ctx.channel)

    def observe(self, obs):
        self.h.update(obs)
        self.visited[obs.band] = True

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
T_REF_S = 2.15
# Frozen S8 v2 hyper-parameters (selected on validation scenes; see docs/preregistration_amendment_s8.md).
# Chosen on the 10 validation scenes by the rule in radar_replay.phase3b. Plain S8Policy(...) keeps v1.
FROZEN_V2: dict = {"eta": 5.0, "capped": False, "nu": 1.0}   # selected by radar_replay.phase3b


class S8Policy:
    uses_ground_truth = False

    def __init__(self, n_bands: int, dwell_set, forecaster: Forecaster, start_offsets=START_OFFSETS_S,
                 eta: float = 1.0, capped: bool = True, t_ref_s: float = T_REF_S, nu: float | None = None,
                 rho_aware: bool = True, tau_rule: str | None = None, cover_q: float = 0.8):
        """eta / capped / t_ref_s: staleness  v_b(t) = 1 + eta * x  with x = (t - L_b) / t_ref_s, clipped to 1 if
        `capped`. nu: novelty bonus added to v * P for a band never visited,  G = (v P + nu * 1[unvisited]) / (tau + rho).
        nu = None is the Phase 3 (v1) behaviour: a hard initial sweep of every band, no bonus.

        Ablation switches (E3 only; the defaults are the frozen S8): rho_aware=False drops rho from the denominator of G;
        tau_rule="coverage" sizes each (band, offset) dwell as the shortest tau in D whose forecast P reaches cover_q
        (the longest if none does), instead of letting G pick tau."""
        self.rho_aware, self.tau_rule, self.cover_q = rho_aware, tau_rule, cover_q
        self.eta, self.capped, self.t_ref, self.nu = eta, capped, t_ref_s, nu
        self.nb = n_bands
        self.D = tuple(sorted(float(x) for x in dwell_set))
        self.fc, self.offsets = forecaster, tuple(start_offsets)
        self.h = BandHistory(n_bands)
        self.visited = np.zeros(n_bands, bool)
        self.last_choice: dict = {}
        self.log: list = []

    def staleness(self, b: int, t: float) -> float:
        x = (t - self.h.last_end[b]) / self.t_ref
        return 1.0 + self.eta * (min(1.0, x) if self.capped else x)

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
        if self.nu is None and not self.visited.all():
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
        items = list(zip(cands, P))
        if self.tau_rule == "coverage":
            groups: dict = {}
            for (b, s, tau, rho, off), p in items:
                groups.setdefault((b, off), []).append((tau, s, rho, float(p)))
            items = []
            for (b, off), lst in groups.items():
                lst.sort()
                tau, s, rho, p = next((x for x in lst if x[3] >= self.cover_q), lst[-1])
                items.append(((b, s, tau, rho, off), p))
        best, arg = -np.inf, None
        for (b, s, tau, rho, off), p in items:
            p_eff = p * self._uncovered(ctx, b, s, tau)
            novelty = self.nu if (self.nu is not None and not self.visited[b]) else 0.0
            G = (self.staleness(b, ctx.now_s) * p_eff + novelty) / (tau + (rho if self.rho_aware else 0.0))
            key = (G, -off, -tau, -b)
            if arg is None or key > best:
                best, arg = key, (b, s, tau, p, G)
        b, s, tau, p, G = arg
        self.last_choice = {"band": b, "p": float(p), "G": float(G)}
        return Action(band=int(b), start_s=float(s), tau_s=float(tau), channel=ctx.channel)

    def observe(self, obs):
        self.h.update(obs)
        self.visited[obs.band] = True


def frozen_s8(n_bands: int, dwell_set, forecaster: Forecaster) -> S8Policy:
    """S8 with the validation-selected hyper-parameters (FROZEN_V2)."""
    assert FROZEN_V2, "FROZEN_V2 not set"
    return S8Policy(n_bands, dwell_set, forecaster, **FROZEN_V2)

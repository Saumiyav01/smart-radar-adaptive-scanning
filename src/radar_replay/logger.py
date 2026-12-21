"""Intercept logger: nested sub-window labels, certified executed-dwell labels, balanced epsilon-probes.

Label semantics for a candidate window w in the executed band, relative to an executed dwell e:
  w inside e, pulse seen in w  -> POSITIVE  (label 1)
  w inside e, silence          -> CENSORED  (label unknown; NEVER 0)
  w partly overlapping e       -> LOWER_BOUND  (value = 1 if a pulse was seen in w & e, else 0;
                                  the true label is >= value, so only value 1 resolves it)
  w disjoint from e            -> no label (not observed)
The executed dwell's own binary outcome y = 1[n >= 1] is the certified calibration/audit label and is stored
separately from these auxiliary labels.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .actions import Action

POSITIVE, CENSORED, LOWER_BOUND = "positive", "censored", "lower_bound"
TOL = 1e-12


def window_labels(exec_band: int, exec_s: float, exec_e: float, toa_in_dwell: np.ndarray, cands) -> list:
    toa = np.asarray(toa_in_dwell, float)
    out = []
    for (b, s, e) in cands:
        if b != exec_band or e <= exec_s + TOL or s >= exec_e - TOL:
            continue
        lo, hi = max(s, exec_s), min(e, exec_e)
        seen = bool(np.any((toa >= lo) & (toa < hi)))
        inside = s >= exec_s - TOL and e <= exec_e + TOL
        if inside:
            out.append({"window": (b, s, e), "status": POSITIVE if seen else CENSORED,
                        "value": 1.0 if seen else float("nan")})
        else:
            out.append({"window": (b, s, e), "status": LOWER_BOUND, "value": 1.0 if seen else 0.0})
    return out


def nested_candidates(band: int, s: float, tau: float, dwell_set) -> list:
    """Sub-windows (prefix, suffix) of the executed dwell and shifted partial-overlap windows."""
    e, c = s + tau, set()
    for t in dwell_set:
        if t < tau - TOL:
            c.add((band, round(s, 12), round(s + t, 12)))
            c.add((band, round(e - t, 12), round(e, 12)))
        c.add((band, round(s - t / 2, 12), round(s + t / 2, 12)))
        c.add((band, round(e - t / 2, 12), round(e + t / 2, 12)))
    return sorted(c)


@dataclass
class ProbeInfo:
    mu: float = 1.0               # propensity of the executed (band, tau) under the mixture
    probe: bool = False
    base_arm: Optional[tuple] = None
    exec_arm: Optional[tuple] = None


class ProbeMixture:
    """Behavior policy  mu = (1 - eps) * mu0 + eps * pi,  pi uniform over (band, tau) arms ("balanced").

    mu0 must be deterministic given its state. Propensity of the executed arm a = (band, tau):
        mu(a | x) = (1 - eps) * 1[a == a0(x)] + eps / |A|.
    The importance ratio pi / mu is at most 1 / eps, so clipped IPW with W_max = 1 / eps_0 is never binding
    for eps >= eps_0.
    """

    uses_ground_truth = False

    def __init__(self, base, eps: float, n_bands: int, dwell_set, seed: int = 0):
        assert 0.0 <= eps <= 1.0
        self.base, self.eps = base, float(eps)
        self.nb, self.D = n_bands, tuple(sorted(float(x) for x in dwell_set))
        self.n_arms = n_bands * len(self.D)
        self.rng = np.random.default_rng(seed)
        self.info = ProbeInfo()

    def propensity(self, arm, base_arm) -> float:
        return (1.0 - self.eps) * float(arm == base_arm) + self.eps / self.n_arms

    def next_action(self, ctx):
        a0 = copy.deepcopy(self.base).next_action(ctx)
        base_arm = None if a0 is None else (a0.band, a0.tau_s)
        probe = self.eps > 0 and self.rng.random() < self.eps
        if probe:
            band = int(self.rng.integers(self.nb))
            tau = self.D[int(self.rng.integers(len(self.D)))]
            if (band, tau) != base_arm:
                s = ctx.earliest_start(band)
                if s + tau <= ctx.horizon_s + 1e-12:
                    self.info = ProbeInfo(self.propensity((band, tau), base_arm), True, base_arm, (band, tau))
                    return Action(band=band, start_s=s, tau_s=tau)
        a = self.base.next_action(ctx)          # advances the base policy
        if a is None:
            return None
        arm = (a.band, a.tau_s)
        self.info = ProbeInfo(self.propensity(arm, arm), False, arm, arm)
        return a

    def observe(self, obs):
        self.base.observe(obs)


def ipw_weights(mu, n_arms: int, eps0: float = 0.02) -> np.ndarray:
    """Importance ratio pi / mu toward the balanced (uniform) arm distribution, clipped at 1 / eps0."""
    w = (1.0 / n_arms) / np.asarray(mu, float)
    return np.minimum(w, 1.0 / eps0)

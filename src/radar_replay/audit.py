"""Leakage audit: a causal policy must behave identically in two worlds that agree on everything
it intercepted but differ in labels and in every pulse outside its executed windows."""
from __future__ import annotations

import numpy as np

from .world import StareWorld


def counterfactual_world(world: StareWorld, records, ch, seed: int = 99, n_extra: int = 4000) -> StareWorld:
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(world), bool)
    for r in records:
        keep[r._idx] = True
    d = world._pdws
    extra = np.column_stack([
        rng.uniform(0, world.duration_s, n_extra),
        rng.uniform(ch.f_min_mhz + 1, ch.f_max_mhz - 1, n_extra),
        rng.uniform(0.1, 50, n_extra), rng.uniform(-180, 180, n_extra), rng.uniform(-110, -20, n_extra)])
    ok = np.ones(n_extra, bool)
    for r in records:
        lo, hi = ch.edges(r.band)
        ok &= ~((extra[:, 0] >= r.start_s) & (extra[:, 0] < r.end_s) & (extra[:, 1] >= lo) & (extra[:, 1] < hi))
    allp = np.vstack([d[keep], extra[ok]])
    order = np.argsort(allp[:, 0], kind="stable")
    allp = allp[order]
    labels = rng.integers(10_000, 20_000, len(allp))          # every label replaced
    return StareWorld(allp, labels, world.duration_s)


def transcript(env):
    return [(r.channel, r.band, r.start_s, r.end_s, r.n_pdws) for r in env.records]


def leakage_audit(factory, world: StareWorld, ch) -> dict:
    """factory(world) -> (env, policy). Returns {'invariant': bool, ...}."""
    env_a, pol_a = factory(world)
    env_a.run(pol_a)
    wb = counterfactual_world(world, env_a.records, ch)
    env_b, pol_b = factory(wb)
    env_b.run(pol_b)
    ta, tb = transcript(env_a), transcript(env_b)
    return {"invariant": ta == tb, "n_dwells": len(ta), "n_dwells_cf": len(tb)}

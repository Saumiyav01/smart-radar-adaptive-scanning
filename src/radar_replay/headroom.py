"""Gate 2: headroom of a full-future oracle (S6) over the native periodic schedule (S0).

Objective (frozen here, to be copied into docs/preregistration.md)
-------------------------------------------------------------------
For each emitter e present in the capture, with first pulse at t0_e and horizon T:
    L_e = (first intercepted pulse time - t0_e)   if intercepted,
    L_e = T - t0_e                                otherwise (censored at the horizon).
    u_e = 1 - L_e / T
Scene objective J = mean_e u_e.  J is affine in mean latency, so maximizing J minimizes the
mean (censored) time to first intercept and, through the censoring term, also rewards
intercepting more emitters.  Emitter-level POI is reported separately as mean_e 1[intercepted].

S0: native 36-dwell cycle from t=0, each dwell delayed to the earliest retune-feasible start.
S6: oracle with perfect future (labels, future pulses). Rate-greedy over feasible dwells under
    the same D and rho, with S0 embedded as a candidate, so J(S6) >= J(S0) by construction.
    S6 is a *lower bound* on the best achievable J (the exact problem is NP-hard), so measured
    headroom is conservative.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .actions import Action, Channelization, RetuneCost
from .env import ReplayEnv
from .fidelity import NativePolicy, NativeSchedule, load_native_schedule
from .world import StareWorld

_EPS = 1e-9
N_BOOT = 10_000
BOOT_SEED = 0


class S0Policy(NativePolicy):
    """Native order and nominal times; delayed to the earliest feasible start under rho."""

    def next_action(self, ctx):
        n = len(self.bands)
        c, j = divmod(self.i, n)
        band = self.bands[j]
        nominal = c * self.sched.cycle_s + self.off[j]
        start = max(nominal, ctx.earliest_start(band))
        tau = float(self.sched.times_s[j])
        if start + tau > ctx.horizon_s + 1e-12:
            return None
        self.i += 1
        return Action(band=band, start_s=start, tau_s=tau)


def make_env(world, sched, ch, retune, k=1):
    return ReplayEnv(world, ch, tuple(sorted(set(float(x) for x in sched.times_s))),
                     retune=retune, n_channels=k)


def run_s0(world, sched, ch, retune, k=1):
    env = make_env(world, sched, ch, retune, k)
    env.run(S0Policy(sched, ch))
    return env


# ---------------------------------------------------------------------------
def emitter_outcomes(env: ReplayEnv, world: StareWorld) -> dict:
    sc = env.post_hoc_scorer()
    t0 = sc.emitter_first_pulse_times()
    hit = sc.first_intercept_times()
    T = world.duration_s
    labs = sorted(t0)
    lat = np.array([(hit[l] - t0[l]) if l in hit else (T - t0[l]) for l in labs])
    return {"labels": np.array(labs), "latency_s": lat,
            "intercepted": np.array([l in hit for l in labs]), "T": T}


def objective(o: dict) -> float:
    return float(np.mean(1.0 - o["latency_s"] / o["T"]))


def summarize(o: dict) -> dict:
    return {"n_emitters": int(len(o["labels"])), "poi": float(o["intercepted"].mean()),
            "mean_ttfi_s": float(o["latency_s"].mean()), "J": objective(o)}


# ---------------------------------------------------------------------------
class OraclePolicyRunner:
    """Rate-greedy oracle. Uses ground truth, so it lives outside the policy interface."""

    def __init__(self, world: StareWorld, ch: Channelization, dwell_set: Sequence[float],
                 retune: RetuneCost, n_lookahead: int = 96):
        self.w, self.ch, self.D, self.rho = world, ch, tuple(sorted(dwell_set)), retune
        self.nla = n_lookahead
        self.T = world.duration_s
        t0 = world._first_pulse_by_label()
        self.t0 = t0
        self.labels = world._labels
        self.toa = world._pdws[:, 0]
        self.freq = world._pdws[:, 1]
        self.by_label = {l: np.flatnonzero(self.labels == l) for l in t0}
        self.width = ch.width_mhz

    def _band_of(self, f):
        b = np.floor((np.asarray(f) - self.ch.f_min_mhz) / self.width).astype(int)
        return np.clip(b, 0, self.ch.n_bands - 1)

    def _gain(self, band, s, tau, covered):
        idx = self.w._window_indices(s, s + tau, lambda f, b=band: self.ch.contains(b, f))
        if len(idx) == 0:
            return 0.0, []
        labs = self.labels[idx]
        ul, first = np.unique(labs, return_index=True)
        g, new = 0.0, []
        for l, fi in zip(ul, first):
            l = int(l)
            if l in covered:
                continue
            g += 1.0 - (self.toa[idx[fi]] - self.t0[l]) / self.T
            new.append(l)
        return g, new

    def run(self, env: ReplayEnv) -> None:
        env.reset()
        covered: set = set()
        remaining = set(self.t0)
        while remaining:
            ctx = env.context(0)
            now = ctx.now_s
            if now >= self.T - 1e-12:
                break
            best = None
            seen = set()
            for l in remaining:
                ids = self.by_label[l]
                lo = int(np.searchsorted(self.toa[ids], now, side="left"))
                cand = ids[lo:lo + self.nla]
                if len(cand) == 0:
                    continue
                bands = self._band_of(self.freq[cand])
                _, first = np.unique(bands, return_index=True)
                for fi in first:
                    p, b = cand[fi], int(bands[fi])
                    earliest = ctx.earliest_start(b)
                    tp = self.toa[p]
                    if tp < earliest:
                        continue
                    for tau in self.D:
                        s = max(earliest, tp - tau + _EPS)
                        if not (s <= tp < s + tau) or s + tau > self.T + 1e-12:
                            continue
                        key = (b, round(s, 9), tau)
                        if key in seen:
                            continue
                        seen.add(key)
                        g, new = self._gain(b, s, tau, covered)
                        if g <= 0:
                            continue
                        rate = g / ((s + tau) - now)
                        if best is None or rate > best[0]:
                            best = (rate, b, s, tau, new)
            if best is None:
                break
            _, b, s, tau, new = best
            env.execute(Action(band=b, start_s=s, tau_s=tau))
            covered.update(new)
            remaining.difference_update(new)


def run_s6(world, sched, ch, retune, k=1):
    """Return (env, info). Best of the rate-greedy oracle and S0 (embedded candidate)."""
    D = sorted(set(float(x) for x in sched.times_s))
    env_g = make_env(world, sched, ch, retune, k)
    OraclePolicyRunner(world, ch, D, retune).run(env_g)
    env_0 = run_s0(world, sched, ch, retune, k)
    jg = objective(emitter_outcomes(env_g, world))
    j0 = objective(emitter_outcomes(env_0, world))
    use_g = jg >= j0
    return (env_g if use_g else env_0), {"J_greedy": jg, "J_s0": j0, "used": "greedy" if use_g else "s0",
                                         "n_dwells": len(env_g.records if use_g else env_0.records)}


# ---------------------------------------------------------------------------
def paired_bootstrap_ci(diff: np.ndarray, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    m = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def scene_headroom(stare_path: str, sched: NativeSchedule, retune: RetuneCost, k: int = 1) -> dict:
    world = StareWorld.from_h5(stare_path)
    ch = Channelization(500.0)
    env0 = run_s0(world, sched, ch, retune, k)
    env6, info = run_s6(world, sched, ch, retune, k)
    o0, o6 = emitter_outcomes(env0, world), emitter_outcomes(env6, world)
    assert np.array_equal(o0["labels"], o6["labels"])
    d_poi = o6["intercepted"].astype(float) - o0["intercepted"].astype(float)
    d_ttfi_s6_minus_s0 = o6["latency_s"] - o0["latency_s"]       # negative = S6 faster
    impr = -d_ttfi_s6_minus_s0                                   # positive = S6 faster
    poi = paired_bootstrap_ci(d_poi)
    ttfi = paired_bootstrap_ci(d_ttfi_s6_minus_s0)
    imp = paired_bootstrap_ci(impr)
    return {
        "stare_file": stare_path, "k": k,
        "rho": {"base_s": retune.base_s, "per_band_s": retune.per_band_s},
        "S0": summarize(o0), "S6": summarize(o6), "oracle_info": info,
        "delta_poi_S6_minus_S0": {"mean": poi[0], "ci95": [poi[1], poi[2]]},
        "delta_mean_ttfi_s_S6_minus_S0": {"mean": ttfi[0], "ci95": [ttfi[1], ttfi[2]]},
        "ttfi_reduction_s_S0_minus_S6": {"mean": imp[0], "ci95": [imp[1], imp[2]]},
        "delta_J": summarize(o6)["J"] - summarize(o0)["J"],
        "primary": bool(poi[1] > 0 and imp[1] > 0),
        "ci_method": "paired bootstrap over emitters within the scene (10000 resamples, seed 0)",
    }


def population_summary(scenes: list) -> dict:
    """Across-scene paired differences. Needs >= 2 scenes for a scene-level CI."""
    n = len(scenes)
    out = {"n_scenes": n, "n_primary": int(sum(s["primary"] for s in scenes))}
    for name, key in (("delta_poi", "delta_poi_S6_minus_S0"), ("ttfi_reduction_s", "ttfi_reduction_s_S0_minus_S6")):
        v = np.array([s[key]["mean"] for s in scenes])
        if n >= 2:
            m, lo, hi = paired_bootstrap_ci(v)
            out[name] = {"mean": m, "ci95": [lo, hi], "level": "across scenes"}
        else:
            out[name] = {"mean": float(v[0]), "ci95": None, "level": "single scene: no scene-level CI"}
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="data/tsrd_raw/scan/train_scan/config_1.h5")
    ap.add_argument("--stare", nargs="+", default=["data/tsrd_raw/stare/train_stare/config_1.h5"])
    ap.add_argument("--rho", nargs="+", type=float, default=[0.0, 0.005, 0.02, 0.05])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sched = load_native_schedule(a.scan)
    res = {}
    for rho in a.rho:
        scenes = [scene_headroom(p, sched, RetuneCost(rho, 0.0)) for p in a.stare]
        res[str(rho)] = {"scenes": scenes, "population": population_summary(scenes)}
    s = json.dumps(res, indent=2)
    print(s)
    if a.json:
        open(a.json, "w").write(s + "\n")


if __name__ == "__main__":
    main()

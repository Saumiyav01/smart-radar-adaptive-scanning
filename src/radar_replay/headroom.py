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
S6: oracle with perfect future (labels, future pulses). Beam search (width 5, branch 4) over feasible dwells under
    the same D and rho; rate-greedy and S0 are embedded candidates, so J(S6) >= J(S0) by construction.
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
    """Oracle search. Uses ground truth, so it lives outside the policy interface.

    Marginal value of first-intercepting emitter e at time t_f is (T - t_f) / T: J equals
    (sum_e t0_e / T + sum_{covered} (1 - t_f / T)) / E, because an uncovered emitter already
    contributes its censored utility t0_e / T.
    """

    def __init__(self, world: StareWorld, ch: Channelization, dwell_set: Sequence[float],
                 retune: RetuneCost, n_lookahead: int = 96):
        self.w, self.ch, self.D, self.rho = world, ch, tuple(sorted(dwell_set)), retune
        self.nla = n_lookahead
        self.T = world.duration_s
        self.t0 = world._first_pulse_by_label()
        self.labels = world._labels
        self.toa = world._pdws[:, 0]
        self.freq = world._pdws[:, 1]
        self.by_label = {l: np.flatnonzero(self.labels == l) for l in self.t0}
        self.ltoa = {l: self.toa[ids] for l, ids in self.by_label.items()}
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
            g += (self.T - self.toa[idx[fi]]) / self.T
            new.append(l)
        return g, new

    def _candidates(self, now, band_now, remaining, covered):
        """All distinct useful dwells from the state, as (rate, g, band, start, tau, new)."""
        out, seen = [], set()
        for l in remaining:
            lt = self.ltoa[l]
            lo = int(np.searchsorted(lt, now, side="left"))
            ids = self.by_label[l][lo:lo + self.nla]
            if len(ids) == 0:
                continue
            bands = self._band_of(self.freq[ids])
            _, first = np.unique(bands, return_index=True)
            for fi in first:
                p, b = ids[fi], int(bands[fi])
                earliest = now + self.rho(band_now, b)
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
                    if g > 0:
                        out.append(((g) / ((s + tau) - now), g, b, s, tau, new))
        return out

    def _optimistic(self, now, remaining):
        """Upper-ish estimate of what remaining emitters could still add (ignores contention)."""
        tot = 0.0
        for l in remaining:
            lt = self.ltoa[l]
            i = int(np.searchsorted(lt, now, side="left"))
            if i < len(lt):
                tot += (self.T - lt[i]) / self.T
        return tot

    def greedy_actions(self):
        now, band, covered, remaining, acts = 0.0, None, set(), set(self.t0), []
        while remaining and now < self.T - 1e-12:
            c = self._candidates(now, band, remaining, covered)
            if not c:
                break
            _, _, b, s, tau, new = max(c, key=lambda x: x[0])
            acts.append((b, s, tau))
            covered.update(new)
            remaining.difference_update(new)
            now, band = s + tau, b
        return acts

    def beam_actions(self, width: int = 5, branch: int = 4):
        """Beam search over action sequences; score = gain so far + optimistic remainder."""
        start = (0.0, None, frozenset(), 0.0, ())
        active, finished = [start], []
        all_labels = frozenset(self.t0)
        while active:
            children = {}
            for now, band, covered, gain, acts in active:
                remaining = all_labels - covered
                c = self._candidates(now, band, remaining, covered) if remaining else []
                if not c:
                    finished.append((gain, acts))
                    continue
                c.sort(key=lambda x: -x[0])
                for rate, g, b, s, tau, new in c[:branch]:
                    cov = covered | frozenset(new)
                    st = (s + tau, b, cov, gain + g, acts + ((b, s, tau),))
                    key = (cov, b, round(s + tau, 6))
                    if key not in children or children[key][3] < st[3]:
                        children[key] = st
            ranked = sorted(children.values(),
                            key=lambda st: -(st[3] + self._optimistic(st[0], all_labels - st[2])))
            active = ranked[:width]
        return max(finished, key=lambda x: x[0])[1] if finished else ()


def _replay_actions(env: ReplayEnv, acts) -> None:
    env.reset()
    for b, s, tau in acts:
        env.execute(Action(band=b, start_s=s, tau_s=tau))


def run_s6(world, sched, ch, retune, k=1, beam_width: int = 5, beam_branch: int = 4):
    """Return (env, info): best of beam search, rate-greedy, and S0 (embedded candidate)."""
    D = sorted(set(float(x) for x in sched.times_s))
    orc = OraclePolicyRunner(world, ch, D, retune)
    envs = {}
    for name, acts in (("beam", orc.beam_actions(beam_width, beam_branch)),
                       ("greedy", orc.greedy_actions())):
        e = make_env(world, sched, ch, retune, k)
        _replay_actions(e, acts)
        envs[name] = e
    envs["s0"] = run_s0(world, sched, ch, retune, k)
    js = {n: objective(emitter_outcomes(e, world)) for n, e in envs.items()}
    # tie-break toward the simpler candidate so S0 wins exact ties
    order = ["s0", "greedy", "beam"]
    best = max(order, key=lambda n: (js[n], -order.index(n)))
    return envs[best], {"J_beam": js["beam"], "J_greedy": js["greedy"], "J_s0": js["s0"],
                        "used": best, "n_dwells": len(envs[best].records)}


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

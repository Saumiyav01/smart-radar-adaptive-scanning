"""K = 2 dual-channel evaluation (docs/k2_and_validation_protocol.md, part A).

    python -m radar_replay.k2_eval --allow-test
Policies S0, S5c_c and locked S8 v2 at K = 1 and K = 2 on a fixed 15-scene subset of the E1 test scenes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import e1
from . import phase3 as P3
from . import s8 as S8mod
from .actions import Action, RetuneCost
from .baselines import make_policy
from .fidelity import NativePolicy, load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, make_env, summarize
from .world import StareWorld

OUT = "results/k2_eval"
SCENES = ("config_103", "config_109", "config_111", "config_123", "config_14", "config_154", "config_177", "config_19",
          "config_215", "config_218", "config_246", "config_31", "config_33", "config_54", "config_91")
POLICIES = ("S0", "S5c_c", "S8")
E1_NAME = {"S0": "S0", "S5c_c": "S5c_c", "S8": "S8_r1"}


class S0TwoReceivers(NativePolicy):
    """Native schedule on every receiver: same slot times and dwell lengths, channel c's band order rotated by c * n/K
    slots so that simultaneous dwells of the two receivers never share a band. Open loop; each dwell is delayed to the
    earliest retune-feasible start, as in S0."""

    def __init__(self, sched, ch, n_channels):
        super().__init__(sched, ch)
        self.K = n_channels
        self.idx = [0] * n_channels

    def next_action(self, ctx):
        n, k = len(self.bands), ctx.channel
        c, j = divmod(self.idx[k], n)
        band = self.bands[(j + k * (n // self.K)) % n]
        nominal = c * self.sched.cycle_s + self.off[j]
        start = max(nominal, ctx.earliest_start(band))
        tau = float(self.sched.times_s[j])
        if start + tau > ctx.horizon_s + 1e-12:
            return None
        self.idx[k] += 1
        return Action(band=band, start_s=start, tau_s=tau, channel=k)

    def observe(self, obs):
        pass


class SharedForChannels:
    """One policy instance (shared pulse history and staleness) answering for whichever channel the environment asks about."""
    uses_ground_truth = False

    def __init__(self, inner):
        self.inner = inner

    def next_action(self, ctx):
        a = self.inner.next_action(ctx)
        return None if a is None else Action(band=a.band, start_s=a.start_s, tau_s=a.tau_s, channel=ctx.channel)

    def observe(self, obs):
        self.inner.observe(obs)


def make(name, K, sched):
    if name == "S8":
        iso = IsotonicCalibrator.from_json(open(e1.ISO_PATH).read())
        return S8mod.frozen_s8(P3.CH.n_bands, P3.D1, Forecaster(1, iso))      # frozen S8 handles K = 2 through other_windows
    if name == "S0":
        return make_policy("S0", P3.CH, P3.D1, sched, 0) if K == 1 else S0TwoReceivers(sched, P3.CH, K)
    inner = make_policy(name, P3.CH, P3.D1, sched, 0)
    return inner if K == 1 else SharedForChannels(inner)


def scene_job(path):
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    out = []
    for K in (1, 2):
        for name in POLICIES:
            env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0), k=K)
            env.run(make(name, K, sched))
            s = summarize(emitter_outcomes(env, w))
            out.append({"scene": os.path.basename(path), "K": K, "policy": name, "J": s["J"], "poi": s["poi"],
                        "mean_ttfi_s": s["mean_ttfi_s"], "n_emitters": s["n_emitters"], "n_dwells": len(env.records)})
    return out


def run(allow_test, workers):
    man = json.load(open("results/e1_test_manifest.json"))
    files = {os.path.basename(s["file"]): s["file"] for s in man["scenes"]}
    paths = [os.path.join(P3.ROOT, files[n + ".h5"]) for n in SCENES]
    e1.guard_paths(paths, allow_test)
    locks = e1.check_locks()
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rr in ex.map(scene_job, paths) for r in rr]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "k2_scenes.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    return summarize_k2(rows, locks)


def _v(rows, K, pol, m):
    d = {r["scene"]: float(r[m]) for r in rows if int(r["K"]) == K and r["policy"] == pol}
    return d


def summarize_k2(rows, locks):
    scenes = sorted({r["scene"] for r in rows})
    e1j = {(r["scene"], r["policy"]): float(r["J"]) for r in csv.DictReader(open("results/e1_headline.csv"))}
    res = {"n_scenes": len(scenes), "scenes": scenes, "locks": locks, "n_boot": e1.N_BOOT, "cells": {}, "paired": {}}
    res["k1_reproduces_e1_max_abs_dJ"] = float(max(abs(_v(rows, 1, p, "J")[s] - e1j[(s, E1_NAME[p])]) for p in POLICIES for s in scenes))
    for K in (1, 2):
        for p in POLICIES:
            res["cells"][f"K{K}_{p}"] = {m: e1.ci_of([_v(rows, K, p, m)[s] for s in scenes]) for m in ("J", "poi", "mean_ttfi_s")}
    for m in ("J", "poi", "mean_ttfi_s"):
        for K in (1, 2):
            for p in ("S5c_c", "S8"):
                d = [_v(rows, K, p, m)[s] - _v(rows, K, "S0", m)[s] for s in scenes]
                res["paired"][f"K{K}_{p}_minus_S0_{m}"] = {**e1.ci_of(d), "p_raw_boot": e1.boot_p(d)}
        for p in POLICIES:
            d = [_v(rows, 2, p, m)[s] - _v(rows, 1, p, m)[s] for s in scenes]
            res["paired"][f"{p}_K2_minus_K1_{m}"] = {**e1.ci_of(d), "p_raw_boot": e1.boot_p(d)}
    for K in (1, 2):
        lo = res["paired"][f"K{K}_S8_minus_S0_J"]["ci95"][0]
        res[f"K2_rule_at_K{K}"] = {"lower_ci": lo, "met_S8_does_not_beat_S0": bool(lo <= 0)}
    res["note"] = ("secondary, post-hoc, test-scene reuse; S0 and S5c K=2 adaptations are defined in docs/k2_and_validation_protocol.md and are "
                   "not pre-registered; frozen S8 v2 unchanged")
    json.dump(res, open(os.path.join(OUT, "k2_summary.json"), "w"), indent=1, default=float)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    run(a.allow_test, a.workers)


if __name__ == "__main__":
    main()

"""E5: synthetic periodic-emitter benchmark for the decision-event claim (docs/e5_d1_protocol.md).

    python -m radar_replay.e5 --out-dir results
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
from .actions import RetuneCost
from .baselines import make_policy
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, make_env, run_s6, summarize
from .logger import ProbeMixture
from .predictability import gain_curve_index
from .world import StareWorld

T_S = 60.0
N_ACTIVE_BANDS = 12
EMITTERS_PER_BAND = 4
PERIOD_RANGE = (0.2, 0.8)           # comb period of a band, seconds (dwells are 0.05 / 0.1 s)
OFFSET_RANGE_S = (0.0, 0.005)       # each emitter's pulse offset inside a comb tick
LATE_START_FRACTION = 0.8           # later emitters switch on uniformly in [0, 0.8 T]
DUTIES = (0.5, 1.0)                 # share of comb ticks an active emitter actually transmits on
JITTERS = (0.0, 0.1)                # per-tick timing jitter, as a fraction of the period (common to the band)
RHOS = (0.0, 0.02, 0.05)
N_SEEDS = 12
PILOT_SEEDS = tuple(range(1000, 1005))
POLICIES = ("S0", "S5b_c", "S5c_c", "S6", "S8", "S8_clairvoyant")
ISO_PATH = e1.ISO_PATH
HIGH_PI = 2.0
MATCHED_RHO_MAX = 0.02


def make_world(duty: float, jitter: float, seed: int, periodic: bool = True) -> StareWorld:
    """Each active band carries a shared pulse comb (period P, phase phi, per-tick jitter jitter * P). Its emitters
    switch on at different times (the first at t = 0, the rest uniformly in [0, 0.8 T]) and then transmit on the
    band's comb ticks with probability `duty`, each with its own small offset inside the tick. A scheduler that has
    learned the comb can dwell on the next tick and catch a newly started emitter at its first pulse; a blind
    sweep catches it with probability about tau / P per visit. periodic=False keeps every emitter's start time and
    pulse count but places its pulses uniformly at random in [start, T] (the Poisson control: no timing structure)."""
    rng = np.random.default_rng(seed)
    rng_ctrl = np.random.default_rng([seed, 99])         # control placement uses its own stream, so both worlds share everything else
    bands = rng.choice(P3.CH.n_bands, N_ACTIVE_BANDS, replace=False)
    rows, labs, lab = [], [], 0
    for b in bands:
        period = rng.uniform(*PERIOD_RANGE)
        phase = rng.uniform(0, period)
        ticks = phase + period * np.arange(0, int(T_S / period) + 2)
        ticks = ticks + rng.normal(0.0, jitter * period, len(ticks))
        for e in range(EMITTERS_PER_BAND):
            start = 0.0 if e == 0 else rng.uniform(0, LATE_START_FRACTION * T_S)
            off = rng.uniform(*OFFSET_RANGE_S)
            use = (ticks >= start) & (rng.random(len(ticks)) < duty)
            toa = ticks[use] + off
            toa = toa[(toa >= 0) & (toa < T_S)]
            if len(toa) == 0:
                continue
            if not periodic:
                toa = rng_ctrl.uniform(start, T_S, len(toa))
            f = rng.uniform(b * P3.CH.width_mhz + 5, (b + 1) * P3.CH.width_mhz - 5, len(toa))
            rows.append(np.column_stack([toa, f, np.full(len(toa), 1.0), np.zeros(len(toa)), np.full(len(toa), -60.0)]))
            labs.append(np.full(len(toa), lab))
            lab += 1
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], T_S)


class ClairvoyantForecaster:
    """DIAGNOSTIC ONLY (not S8): returns the true outcome of each candidate window, 1[the band has >= 1 pulse in
    [s, s + tau)], read from the world. It has Pi >> 1 by construction and is used to test whether S8's scheduler
    logic (G, staleness, novelty, retune handling) can exploit a high-Pi forecast inside the harness."""

    def __init__(self, world, ch=P3.CH):
        self.w, self.ch = world, ch

    def predict_many(self, h, cands, now):
        out = []
        for b, s, tau in cands:
            idx = self.w._window_indices(s, s + tau, lambda f, b=b: self.ch.contains(b, f))
            out.append(1.0 if len(idx) else 0.0)
        return np.array(out)


def _fc1():
    return Forecaster(1, IsotonicCalibrator.from_json(open(ISO_PATH).read()))


def run_policy(world, name, rho, sched):
    rt = RetuneCost(rho, 0.0)
    if name == "S6":
        env, _ = run_s6(world, sched, P3.CH, rt)
    else:
        env = make_env(world, sched, P3.CH, rt)
        if name == "S8":
            pol = S8mod.frozen_s8(P3.CH.n_bands, P3.D1, _fc1())
        elif name == "S8_clairvoyant":
            pol = S8mod.frozen_s8(P3.CH.n_bands, P3.D1, ClairvoyantForecaster(world))
        else:
            pol = make_policy(name, P3.CH, P3.D1, sched, 0)
        env.run(pol)
    return summarize(emitter_outcomes(env, world))


def pi_pure_probe(world, seed, rho=P3.RHO):
    """Pi_hat (Rung 1) over a pure-probe run: windows uniform over the 72 (band, dwell) arms."""
    sched = load_native_schedule(P3.SCAN)
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    env = make_env(world, sched, P3.CH, RetuneCost(rho, 0.0))
    rows = []
    mix = ProbeMixture(make_policy("S0", P3.CH, P3.D1, sched, 0), 1.0, P3.CH.n_bands, P3.D1, seed=seed)
    env.run(P3._Recorder(mix, P3.CH.n_bands, P3.D1, 0, 0, rows))
    d = P3.to_arrays(rows)
    p1 = iso(d["p0"])
    return {"pi_rung1": gain_curve_index(p1, d["y"], d["tau"])["Pi"], "pi_rung0": gain_curve_index(d["p0"], d["y"], d["tau"])["Pi"],
            "pi_clairvoyant": gain_curve_index(d["y"], d["y"], d["tau"])["Pi"],
            "hit_rate": float(d["y"].mean()), "n_windows": int(len(d["y"]))}


def job(args):
    kind, duty, jitter, seed, rho = args
    sched = load_native_schedule(P3.SCAN)
    w = make_world(duty, jitter, seed, periodic=(kind == "periodic"))
    if kind == "pi":
        return {"kind": "pi", "duty": duty, "jitter": jitter, "seed": seed, "n_pulses": len(w), **pi_pure_probe(w, seed)}
    rows = []
    for p in POLICIES:
        s = run_policy(w, p, rho, sched)
        rows.append({"kind": kind, "duty": duty, "jitter": jitter, "seed": seed, "rho": rho, "policy": p, "J": s["J"], "poi": s["poi"],
                     "mean_ttfi_s": s["mean_ttfi_s"], "n_emitters": s["n_emitters"], "n_pulses": len(w)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--pilot", action="store_true", help="Pi on pilot seeds only; no policy is run")
    ap.add_argument("--smoke", action="store_true", help="pipeline check: 1 seed (1000), rho 0.02 only; results are not reportable")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    from . import e5_analysis
    if a.pilot:
        jobs = [("pi", d, j, s, 0.0) for d in DUTIES for j in JITTERS for s in PILOT_SEEDS]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(job, jobs))
        print(json.dumps(e5_analysis.summarize_pi(res), indent=1, default=float))
        return
    e1.check_locks()
    seeds, rhos = (range(1000, 1001), (0.02,)) if a.smoke else (range(N_SEEDS), RHOS)
    jobs = [("pi", d, j, s, 0.0) for d in DUTIES for j in JITTERS for s in seeds]
    jobs += [("periodic", d, j, s, r) for d in DUTIES for j in JITTERS for r in rhos for s in seeds]
    jobs += [("poisson", d, 0.0, s, r) for d in DUTIES for r in rhos for s in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs))
    pis = [r for r in res if isinstance(r, dict)]
    pol = [x for r in res if isinstance(r, list) for x in r]
    os.makedirs(a.out_dir, exist_ok=True)
    keys = []
    for r in pis + pol:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out_dir, "e5_synthetic.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(pis + pol)
    summ = e5_analysis.analyse(pis, pol)
    open(os.path.join(a.out_dir, "e5_summary.json"), "w").write(json.dumps(summ, indent=1, default=float) + "\n")
    print(json.dumps({k: summ[k] for k in ("theorem3",) if k in summ}, indent=1, default=float))


if __name__ == "__main__":
    main()

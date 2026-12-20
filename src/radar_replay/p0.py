"""Multi-scene P0 runner: Gate 2 (S6 vs S0) and Gate 3 (S3 camping) on a list of stare scenes.

    python -m radar_replay.p0 --scenes results/scene_list.json --json results/p0_multiscene.json
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .actions import Channelization, RetuneCost
from .camping import S3Policy, camping_metrics
from .fidelity import load_native_schedule
from .headroom import (
    emitter_outcomes, paired_bootstrap_ci, run_s0, run_s6, summarize, make_env,
)
from .world import StareWorld

RHOS = (0.0, 0.005, 0.02, 0.05)


def _arm(env, world, ch):
    o = emitter_outcomes(env, world)
    sc = env.post_hoc_scorer()
    return o, {**summarize(o), "yield_pulses": sc.n_unique_pulses(),
               **camping_metrics(env.records, ch.n_bands)}


def scene_job(args):
    stare_path, scan_path, rho = args
    sched = load_native_schedule(scan_path)
    world = StareWorld.from_h5(stare_path)
    ch = Channelization(500.0)
    rt = RetuneCost(rho, 0.0)
    env0 = run_s0(world, sched, ch, rt)
    env6, info = run_s6(world, sched, ch, rt)
    env3 = make_env(world, sched, ch, rt)
    env3.run(S3Policy(ch.n_bands, min(float(x) for x in sched.times_s)))
    o0, m0 = _arm(env0, world, ch)
    o6, m6 = _arm(env6, world, ch)
    o3, m3 = _arm(env3, world, ch)
    d_poi = o6["intercepted"].astype(float) - o0["intercepted"].astype(float)
    d_ttfi = o6["latency_s"] - o0["latency_s"]
    ci_poi, ci_red = paired_bootstrap_ci(d_poi), paired_bootstrap_ci(-d_ttfi)
    # J-based headroom: per-emitter utility difference u6 - u0 = (L0 - L6) / T
    d_u = (o0["latency_s"] - o6["latency_s"]) / o0["T"]
    ci_J = paired_bootstrap_ci(d_u)
    return {
        "scene": os.path.basename(stare_path), "rho": rho, "n_pulses": len(world),
        "n_emitters": m0["n_emitters"], "S0": m0, "S6": m6, "S3": m3, "oracle_info": info,
        "within_scene_ci": {"d_poi": list(ci_poi), "ttfi_reduction_s": list(ci_red), "d_J": list(ci_J)},
        # Primary rule (locked in docs/preregistration.md): lower 95 % CI of J(S6) - J(S0) > 0.
        "primary": bool(ci_J[1] > 0),
        # Superseded rule (POI and TTFI both), kept only for the record.
        "primary_strict_superseded": bool(ci_poi[1] > 0 and ci_red[1] > 0),
    }


def _pop(vals):
    v = np.asarray(vals, float)
    m, lo, hi = paired_bootstrap_ci(v)
    return {"mean": m, "ci95": [lo, hi], "n_scenes": int(len(v))}


def _g2(rows):
    """Scene-level S6 - S0 differences (secondary = all scenes; primary = J-rule subset)."""
    if len(rows) < 2:
        return {"n_scenes": len(rows)}
    g = lambda r, a, k: r[a][k]
    return {
        "n_scenes": len(rows),
        "d_poi": _pop([g(r, "S6", "poi") - g(r, "S0", "poi") for r in rows]),
        "d_mean_ttfi_s": _pop([g(r, "S6", "mean_ttfi_s") - g(r, "S0", "mean_ttfi_s") for r in rows]),
        "d_J": _pop([g(r, "S6", "J") - g(r, "S0", "J") for r in rows]),
    }


def aggregate(rows):
    """Scene-level paired differences with bootstrap CIs over scenes."""
    g = lambda r, a, k: r[a][k]
    out = {
        "n_scenes": len(rows), "n_primary": int(sum(r["primary"] for r in rows)),
        "n_primary_strict_superseded": int(sum(r["primary_strict_superseded"] for r in rows)),
        "n_scenes_s0_poi_equals_1": int(sum(r["S0"]["poi"] == 1.0 for r in rows)),
        "n_scenes_ttfi_lower_ci_gt0": int(sum(r["within_scene_ci"]["ttfi_reduction_s"][1] > 0 for r in rows)),
        "n_scenes_poi_lower_ci_gt0": int(sum(r["within_scene_ci"]["d_poi"][1] > 0 for r in rows)),
        "primary_population": _g2([r for r in rows if r["primary"]]),
        "n_emitters_total": int(sum(r["n_emitters"] for r in rows)),
        "G2_S6_minus_S0": _g2(rows),
        "G3_S3_minus_S0": {
            "d_yield_pulses": _pop([g(r, "S3", "yield_pulses") - g(r, "S0", "yield_pulses") for r in rows]),
            "d_yield_rel": _pop([g(r, "S3", "yield_pulses") / max(g(r, "S0", "yield_pulses"), 1) - 1 for r in rows]),
            "d_poi": _pop([g(r, "S3", "poi") - g(r, "S0", "poi") for r in rows]),
            "d_mean_ttfi_s": _pop([g(r, "S3", "mean_ttfi_s") - g(r, "S0", "mean_ttfi_s") for r in rows]),
            "d_J": _pop([g(r, "S3", "J") - g(r, "S0", "J") for r in rows]),
            "d_top3_dwell_share": _pop([g(r, "S3", "top3_dwell_share") - g(r, "S0", "top3_dwell_share") for r in rows]),
            "d_band_entropy_norm": _pop([g(r, "S3", "band_entropy_norm") - g(r, "S0", "band_entropy_norm") for r in rows]),
        },
        "S3_vs_S6_J": _pop([g(r, "S3", "J") - g(r, "S6", "J") for r in rows]),
        "mean_levels": {a: {k: float(np.mean([r[a][k] for r in rows]))
                            for k in ("poi", "mean_ttfi_s", "J", "yield_pulses", "top3_dwell_share", "band_entropy_norm")}
                        for a in ("S0", "S6", "S3")},
        "oracle_used": {k: int(sum(r["oracle_info"]["used"] == k for r in rows)) for k in ("beam", "greedy", "s0")},
        "greedy_or_beam_below_s0": int(sum(max(r["oracle_info"]["J_beam"], r["oracle_info"]["J_greedy"])
                                           < r["oracle_info"]["J_s0"] - 1e-12 for r in rows)),
    }
    # camping signature (declared before looking at results, see results/p0_report.md)
    g3 = out["G3_S3_minus_S0"]
    out["camping_signature"] = bool(g3["d_yield_pulses"]["ci95"][0] > 0 and g3["d_poi"]["ci95"][1] < 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="results/scene_list.json")
    ap.add_argument("--root", default="data/tsrd_raw")
    ap.add_argument("--scan", default="data/tsrd_raw/scan/train_scan/config_1.h5")
    ap.add_argument("--rho", nargs="+", type=float, default=list(RHOS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    scenes = [os.path.join(a.root, s["file"]) for s in json.load(open(a.scenes))["scenes"]]
    jobs = [(p, a.scan, rho) for rho in a.rho for p in scenes]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(scene_job, jobs))
    res = {"rho": {}}
    for rho in a.rho:
        rr = [r for r in rows if r["rho"] == rho]
        res["rho"][str(rho)] = {"aggregate": aggregate(rr), "scenes": rr}
    s = json.dumps(res, indent=1)
    if a.json:
        open(a.json, "w").write(s + "\n")
    print(json.dumps({k: v["aggregate"] for k, v in res["rho"].items()}, indent=1))


if __name__ == "__main__":
    main()

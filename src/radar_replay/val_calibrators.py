"""Calibrator sensitivity on the 10 VALIDATION scenes (docs/k2_and_validation_protocol.md, part B). No test file is opened.

    python -m radar_replay.val_calibrators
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
from . import splits
from .actions import RetuneCost
from .baselines import make_policy
from .calibration import ece_binned
from .diag_v2 import CAL_FILES
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, make_env, summarize
from .world import StareWorld

OUT = "results/diagnostic_v2"


def job(args):
    path, cal = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    if len(w) == 0 or len(np.unique(w._labels)) == 0:
        return {"scene": os.path.basename(path), "empty": True, "cal": cal}
    env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
    if cal == "S0":
        env.run(make_policy("S0", P3.CH, P3.D1, sched, 0))
    else:
        fc = Forecaster(1, IsotonicCalibrator.from_json(open(CAL_FILES[cal]).read()))
        env.run(S8mod.frozen_s8(P3.CH.n_bands, P3.D1, fc))
    return {"scene": os.path.basename(path), "cal": cal, "J": summarize(emitter_outcomes(env, w))["J"]}


def run(workers):
    e1.check_locks()
    scenes = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)
    assert len(scenes) == 10 and not any("test_" in s.replace("\\", "/") for s in scenes), scenes
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(job, [(p, c) for c in ("S0",) + tuple(CAL_FILES) for p in scenes]))
    J = {c: {r["scene"]: r["J"] for r in res if r["cal"] == c and not r.get("empty")} for c in ("S0",) + tuple(CAL_FILES)}
    z = np.load("data/phase3_rows.npz", allow_pickle=False)
    m = z["scene"] >= 21
    p0, y = z["p0"][m], z["y"][m]
    out = {"split": "val", "n_scenes": len(J["S0"]), "scenes": sorted(J["S0"]), "n_boot": e1.N_BOOT, "mean_J_S0": float(np.mean(list(J["S0"].values()))),
           "calibrators": {}, "label": "clean validation-fold analysis; S8 v2 settings were selected on these scenes with the frozen calibrator in place"}
    rows = []
    for c in CAL_FILES:
        iso = IsotonicCalibrator.from_json(open(CAL_FILES[c]).read())
        sc = sorted(set(J[c]) & set(J["S0"]))
        d = np.array([J[c][s] - J["S0"][s] for s in sc])
        ci = e1.ci_of(d)
        p = iso(p0)
        out["calibrators"][c] = {"S8_minus_S0_J": ci, "mean_J_S8": float(np.mean([J[c][s] for s in sc])), "brier": float(np.mean((p - y) ** 2)),
                                 "ece": ece_binned(p, y), "n_scenes_s8_above_s0": int((d > 0).sum()), "per_scene_dJ": dict(zip(sc, d.tolist()))}
        rows.append({"calibrator": c, "mean_J_S8": out["calibrators"][c]["mean_J_S8"], "dJ_vs_S0": ci["mean"], "dJ_lo": ci["ci95"][0],
                     "dJ_hi": ci["ci95"][1], "n_scenes_s8_above_s0": int((d > 0).sum()), "brier": out["calibrators"][c]["brier"],
                     "ece": out["calibrators"][c]["ece"]})
    with open(os.path.join(OUT, "calibrator_sensitivity_validation.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    json.dump(out, open(os.path.join(OUT, "calibrator_sensitivity_validation.json"), "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    run(ap.parse_args().workers)

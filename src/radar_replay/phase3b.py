"""Phase 3b: validation-only fix of S8's camping (stronger staleness + novelty bonus).

    python -m radar_replay.phase3b --out results/phase3b.json

Selection rule (declared before any result was seen):
  grid   : eta in {1, 2, 5, 10, 20} x staleness in {capped at 1, unbounded}, novelty nu = 1.0, Rung 1 forecaster.
  eligible: mean top-3 band dwell share over the 10 validation scenes <= 0.35
            (S0 0.147, S5b_c 0.119, S4 0.519, S3 0.941, S8 v1 0.846).
  choice : highest mean validation J among eligible settings; among settings within 0.005 of that J, the
           simplest (capped before unbounded, then smaller eta).
Validation scenes are then used up for this choice; the 21 train scenes are reported as a supplementary check.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import phase3 as P3
from . import s8 as S8mod
from . import splits
from .audit import leakage_audit
from .camping import camping_metrics
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator, TreeResidual
from .headroom import emitter_outcomes, make_env, paired_bootstrap_ci, summarize
from .actions import RetuneCost
from .s8 import S8Policy
from .world import StareWorld

ETAS = (1.0, 2.0, 5.0, 10.0, 20.0)
CAPS = (True, False)
NU = 1.0
TOP3_MAX = 0.35
J_TIE = 0.005
ISO_PATH = "results/phase3_models/isotonic_rung1.json"
TREE_PATH = "data/phase3_tree.joblib"
SCHED = None


def _fc(rung: int) -> Forecaster:
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    if rung == 1:
        return Forecaster(1, iso)
    import joblib
    return Forecaster(2, iso, joblib.load(TREE_PATH))


def run_job(args):
    path, setting, rung = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
    env.run(S8Policy(P3.CH.n_bands, P3.D1, _fc(rung), **setting))
    return {**summarize(emitter_outcomes(env, w)), **camping_metrics(env.records, P3.CH.n_bands)}


def fallback_job(args):
    path, setting, rung = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    out = {}
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        ww = P3.retime(w, f, 0) if f > 0 else w
        env = make_env(ww, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
        pol = P3._Probe(P3.CH.n_bands, P3.D1, _fc(rung), **setting)
        env.run(pol)
        n = max(pol.total, 1)
        out[str(f)] = {"rate": pol.agree_rate / n, "sat": pol.agree_sat / n}
    return out


def audit_job(args):
    path, setting, rung, k = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)

    def fac(world):
        env = make_env(world, sched, P3.CH, RetuneCost(P3.RHO, 0.0), k)
        return env, S8Policy(P3.CH.n_bands, P3.D1, _fc(rung), **setting)
    return {**leakage_audit(fac, w, P3.CH), "k": k, "rung": rung}


def baseline_job(args):
    path, name = args
    sched = load_native_schedule(P3.SCAN)
    return P3.run_policy(StareWorld.from_h5(path), sched, name, None)


def setting_key(s):
    return f"eta={s['eta']:g},{'capped' if s['capped'] else 'unbounded'},nu={s['nu']}"


def agg(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("poi", "mean_ttfi_s", "J", "top3_dwell_share", "band_entropy_norm")}


def select(table: dict) -> str:
    elig = {k: v for k, v in table.items() if v["mean"]["top3_dwell_share"] <= TOP3_MAX}
    if not elig:
        return ""
    best = max(v["mean"]["J"] for v in elig.values())
    near = {k: v for k, v in elig.items() if v["mean"]["J"] >= best - J_TIE}
    return sorted(near, key=lambda k: (not near[k]["setting"]["capped"], near[k]["setting"]["eta"]))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase3b.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    assert splits.verify(P3.SPLIT_DIR, P3.ROOT) == []
    train = splits.scenes_of(P3.SPLIT_DIR, "train", P3.ROOT)
    val = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)
    assert all("train_stare" in p for p in train + val)
    out = {"rule": {"etas": ETAS, "staleness": ["capped", "unbounded"], "nu": NU, "top3_max": TOP3_MAX,
                    "j_tie": J_TIE, "forecaster": "Rung 1", "scenes": "10 validation"}}

    def save():
        open(a.out, "w").write(json.dumps(out, indent=1, default=float) + "\n")

    import joblib
    if not os.path.exists(TREE_PATH):                                  # Rung 2 challenger, refit deterministically
        z = np.load(P3.SPLIT_DIR.replace("splits", "phase3_rows.npz"), allow_pickle=False)
        D = {k: z[k] for k in z.files if k != "_aux"}
        tr_ids = list(range(len(train)))
        iso, tree, _, _ = P3.fit_ladder(P3.sub(D, np.isin(D["scene"], tr_ids)), tr_ids)
        joblib.dump(tree, TREE_PATH)

    with ProcessPoolExecutor(a.workers) as ex:
        grid = [{"eta": e, "capped": c, "nu": NU} for e in ETAS for c in CAPS]
        legacy = {"eta": 1.0, "capped": True, "nu": None}              # Phase 3 (v1) behaviour, Rung 1
        table = {}
        for s in [legacy] + grid:
            rows = list(ex.map(run_job, [(p, s, 1) for p in val]))
            table["v1_legacy" if s is legacy else setting_key(s)] = {"setting": s, "mean": agg(rows),
                                                                    "per_scene_J": [r["J"] for r in rows],
                                                                    "per_scene_top3": [r["top3_dwell_share"] for r in rows]}
        grid_only = {k: v for k, v in table.items() if k != "v1_legacy"}
        out["grid_validation_rung1"] = table
        chosen = select(grid_only)
        out["chosen"] = chosen
        save()
        print("chosen:", chosen, flush=True)
        if not chosen:
            return
        cs = table[chosen]["setting"]
        base = {n: list(ex.map(baseline_job, [(p, n) for p in val])) for n in ("S0", "S5b_c")}
        out["baselines_validation"] = {n: agg(v) for n, v in base.items()}
        s8j = table[chosen]["per_scene_J"]
        out["chosen_vs_baselines"] = {n: dict(zip(("mean", "lo", "hi"),
                                                  paired_bootstrap_ci(np.array(s8j) - np.array([r["J"] for r in v]))))
                                      for n, v in base.items()}
        out["chosen_vs_baselines_note"] = "S8(Rung 1, chosen) - baseline, J, paired bootstrap over 10 validation scenes"
        r2 = list(ex.map(run_job, [(p, cs, 2) for p in val]))
        out["rung2_challenger_validation"] = {"mean": agg(r2), "per_scene_J": [r["J"] for r in r2]}
        d12 = paired_bootstrap_ci(np.array([r["J"] for r in r2]) - np.array(s8j))
        out["rung2_minus_rung1_J"] = dict(zip(("mean", "lo", "hi"), d12))
        save()
        jobs = [(p, cs, 1, 1) for p in val[:3]] + [(val[0], cs, 1, 2)] + [(p, cs, 2, 1) for p in val[:2]] + [(val[0], cs, 2, 2)]
        out["leakage_audits"] = list(ex.map(audit_job, jobs))
        save()
        fb = list(ex.map(fallback_job, [(p, cs, 1) for p in val[:5]]))
        out["fallback_rung1_5_scenes"] = {f: {r: float(np.mean([x[f][r] for x in fb])) for r in ("rate", "sat")} for f in fb[0]}
        save()
        tr = list(ex.map(run_job, [(p, cs, 1) for p in train]))
        tr0 = list(ex.map(baseline_job, [(p, "S0") for p in train]))
        out["supplementary_train_scenes"] = {
            "note": "21 train scenes; used to fit the forecaster, not to choose S8 hyper-parameters",
            "S8_rung1": agg(tr), "S0": agg(tr0),
            "dJ_S8_minus_S0": dict(zip(("mean", "lo", "hi"), paired_bootstrap_ci(np.array([r["J"] for r in tr]) - np.array([r["J"] for r in tr0]))))}
        save()
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

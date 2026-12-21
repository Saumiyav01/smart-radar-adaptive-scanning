"""D1: association gap. A paired re-analysis of the E1 per-scene results (no new test-split access).

    python -m radar_replay.d1 --in-dir results --out-dir results

S7 uses ground-truth emitter IDs. It is an analytical diagnostic only: a deployable policy cannot use it, and it is
not a proven upper bound for causal policies.

Decomposition, per scene (exact identities):
    J(S6) - J(S8) = [J(S6) - J(S7)]  +  [J(S7) - J(S4)]  +  [J(S4) - J(S8)]
                    future knowledge     association          scheduling algorithm
S4 and S7 run the same sliding-window UCB; they differ only in the reward (a pulse seen vs. a new emitter ID seen),
so J(S7) - J(S4) isolates what perfect association adds inside that algorithm family. J(S4) - J(S8) is the
difference between the two algorithms with association held fixed (neither uses IDs).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import numpy as np

from . import e1

POLS = ("S0", "S4", "S6", "S7", "S8_r1")
TERMS = {"total_regret_S6_minus_S8": ("S6", "S8_r1"),
         "future_knowledge_S6_minus_S7": ("S6", "S7"),
         "association_plus_algorithm_S7_minus_S8": ("S7", "S8_r1"),
         "association_S7_minus_S4": ("S7", "S4"),
         "algorithm_S4_minus_S8": ("S4", "S8_r1"),
         "S6_minus_S0": ("S6", "S0"), "S7_minus_S0": ("S7", "S0"), "S8_minus_S0": ("S8_r1", "S0")}


def load(in_dir):
    rows = list(csv.DictReader(open(os.path.join(in_dir, "e1_headline.csv"))))
    by = {}
    for r in rows:
        by.setdefault(r["policy"], {})[r["scene"]] = r
    return by


def scene_terms(by):
    scenes = sorted(set.intersection(*[set(by[p]) for p in POLS]))
    J = {p: np.array([float(by[p][s]["J"]) for s in scenes]) for p in POLS}
    t = {k: J[a] - J[b] for k, (a, b) in TERMS.items()}
    return scenes, J, t


def share_ci(num, den, n=10_000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return {"mean": float(num.mean() / den.mean()), "ci95": [float(np.quantile(r, .025)), float(np.quantile(r, .975))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="results")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    summ_e1 = json.load(open(os.path.join(a.in_dir, "e1_summary.json")))
    man_hash = hashlib.sha256(open(os.path.join(a.in_dir, "e1_test_manifest.json"), "rb").read()).hexdigest()
    assert summ_e1["manifest"]["manifest_sha256"] == man_hash, "E1 results do not belong to this manifest"
    by = load(a.in_dir)
    scenes, J, t = scene_terms(by)
    ident = max(float(np.max(np.abs(t["total_regret_S6_minus_S8"] - t["future_knowledge_S6_minus_S7"] - t["association_S7_minus_S4"]
                                    - t["algorithm_S4_minus_S8"]))), 0.0)
    summ = {"n_scenes": len(scenes), "manifest_sha256": man_hash, "source": "results/e1_headline.csv (E1 run; no new test access)",
            "S7_note": "S7 uses ground-truth emitter IDs: an analytical diagnostic only, not deployable and not a proven upper bound",
            "identity_max_abs_error": ident, "policies": {}, "terms": {}, "shares_of_total_regret": {}}
    for p in POLS:
        r = by[p]
        summ["policies"][p] = {m: e1.ci_of(np.array([float(r[s][m]) for s in scenes])) for m in ("J", "poi", "mean_ttfi_s", "dwell_eff", "top3_dwell_share", "yield_pulses")}
    for k, v in t.items():
        summ["terms"][k] = e1.ci_of(v)
    tot = t["total_regret_S6_minus_S8"]
    for k in ("future_knowledge_S6_minus_S7", "association_S7_minus_S4", "algorithm_S4_minus_S8", "association_plus_algorithm_S7_minus_S8"):
        summ["shares_of_total_regret"][k] = share_ci(t[k], tot)
    # regime view (emitter-pooled utilities, point estimates from E1's strata)
    st = list(csv.DictReader(open(os.path.join(a.in_dir, "e1_strata.csv"))))
    reg = {}
    for g in ("constant", "stagger", "jitter", "agile", "bursty"):
        u = {p: float(next(x for x in st if x["stratum_type"] == "regime" and x["stratum"] == g and x["policy"] == p)["mean_utility"]) for p in POLS}
        n = int(next(x for x in st if x["stratum_type"] == "regime" and x["stratum"] == g and x["policy"] == "S0")["n_emitters"])
        reg[g] = {"n_emitters": n, "utility": u, "total_regret": u["S6"] - u["S8_r1"], "future_knowledge": u["S6"] - u["S7"],
                  "association": u["S7"] - u["S4"], "algorithm": u["S4"] - u["S8_r1"]}
    summ["by_regime_point_estimates"] = reg
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "d1_association_gap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene"] + [f"J_{p}" for p in POLS] + list(TERMS) + [f"dwell_eff_{p}" for p in POLS] + [f"top3_{p}" for p in POLS])
        for i, s in enumerate(scenes):
            w.writerow([s] + [J[p][i] for p in POLS] + [t[k][i] for k in TERMS] + [by[p][s]["dwell_eff"] for p in POLS] + [by[p][s]["top3_dwell_share"] for p in POLS])
    open(os.path.join(a.out_dir, "d1_summary.json"), "w").write(json.dumps(summ, indent=1, default=float) + "\n")
    print(json.dumps({"identity_max_abs_error": ident, "terms": {k: v["mean"] for k, v in summ["terms"].items()}}, indent=1))


if __name__ == "__main__":
    main()

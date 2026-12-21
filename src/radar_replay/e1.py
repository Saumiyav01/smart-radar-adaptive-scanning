"""E1: headline evaluation, one pass of S0-S8 over a fixed scene sample (protocol: docs/e1_protocol.md).

Development dry run (no test file):
    python -m radar_replay.e1 --dry-run 2 --out-dir <scratch>
Held-out test (needs the locked hashes to verify):
    python -m radar_replay.e1 --manifest results/e1_test_manifest.json --allow-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import phase3 as P3
from . import s8 as S8mod
from . import splits
from .actions import RetuneCost
from .baselines import make_policy
from .calibration import COVERAGE_TARGET, ece_binned, ece_null_floor
from .camping import camping_metrics
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, make_env, run_s6, summarize
from .regimes import emitter_regimes
from .s8 import S8Policy
from .world import StareWorld

ISO_PATH = "results/phase3_models/isotonic_rung1.json"
TREE_PATH = "data/phase3_tree.joblib"
BASELINES = ("S0", "S1", "S2", "S3", "S4", "S4b", "S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c")
POLICIES = BASELINES + ("S6", "S7", "S8_r1", "S8_r2")
FORECASTERS = ("S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c", "S8_r1", "S8_r2")
REGIMES = ("constant", "stagger", "jitter", "agile", "bursty")
N_BOOT = 10_000
TAIL_Q = 0.25


# ------------------------------------------------------------------ locks
def check_locks() -> dict:
    out = {}
    for md, sh in (("docs/preregistration.md", "docs/preregistration.sha256"),
                   ("docs/preregistration_amendment_s8.md", "docs/preregistration_amendment_s8.sha256")):
        h = splits.sha256_file(md)
        rec = open(sh).read().split()[0]
        if h != rec:
            raise SystemExit(f"LOCK VIOLATION: {md} hashes to {h}, recorded {rec}")
        out[md] = h
    iso = splits.sha256_file(ISO_PATH)
    if iso not in open("docs/preregistration_amendment_s8.md").read():
        raise SystemExit("LOCK VIOLATION: isotonic artifact hash is not the one frozen in the amendment")
    out[ISO_PATH] = iso
    if os.path.exists(TREE_PATH):
        out[TREE_PATH] = splits.sha256_file(TREE_PATH)
    return out


def guard_paths(paths, allow_test: bool) -> None:
    if any("test_" in p.replace("\\", "/") for p in paths) and not allow_test:
        raise SystemExit("refusing to open test files without --allow-test")


# ------------------------------------------------------------------ one scene
def _fc(rung):
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    if rung == 1:
        return Forecaster(1, iso)
    import joblib
    return Forecaster(2, iso, joblib.load(TREE_PATH))


class _S8Rec(S8Policy):
    """Frozen S8 that records (forecast P, outcome) for every executed dwell."""

    def __init__(self, rung):
        super().__init__(P3.CH.n_bands, P3.D1, _fc(rung), **S8mod.FROZEN_V2)
        self.flog, self._p = [], None

    def next_action(self, ctx):
        a = super().next_action(ctx)
        self._p = self.last_choice.get("p")
        return a

    def observe(self, obs):
        if self._p is not None:
            self.flog.append((float(self._p), float(len(obs.pdws) > 0)))
        super().observe(obs)


def run_one(name, world, sched):
    rt = RetuneCost(P3.RHO, 0.0)
    if name == "S6":
        env, _ = run_s6(world, sched, P3.CH, rt)
        return env, None
    env = make_env(world, sched, P3.CH, rt)
    if name in ("S8_r1", "S8_r2"):
        pol = _S8Rec(1 if name == "S8_r1" else 2)
    elif name == "S7":
        pol = make_policy("S7", P3.CH, P3.D1, sched, 0, lambda o, e=env: e.post_hoc_scorer().labels_seen(e.records[-1]))
    else:
        pol = make_policy(name, P3.CH, P3.D1, sched, 0)
    env.run(pol)
    return env, pol


def drop_empty(results):
    """Scenes with no emitters carry no emitter-level information (protocol addendum 1)."""
    keep = [r for r in results if not r.get("empty")]
    return keep, [r["scene"] for r in results if r.get("empty")]


def scene_job(args):
    path, policies = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    if len(w) == 0 or len(np.unique(w._labels)) == 0:
        return {"scene": os.path.basename(path), "empty": True}
    T = w.duration_s
    reg = emitter_regimes(path, w)
    labs = w._labels
    pw = w._pdws[:, 2]
    duty = {int(l): float((labs == l).sum() * pw[labs == l].mean() * 1e-6 / T) for l in np.unique(labs)}
    res = {"scene": os.path.basename(path), "density_pps": len(w) / T, "n_pulses": len(w), "policies": {}, "emitters": {}}
    for name in policies:
        env, pol = run_one(name, w, sched)
        o = emitter_outcomes(env, w)
        s = summarize(o)
        recs = env.records
        dwell_s = float(sum(r.end_s - r.start_s for r in recs))
        s.update({"yield_pulses": env.post_hoc_scorer().n_unique_pulses(), "n_dwells": len(recs), "dwell_s": dwell_s,
                  "dwell_eff": float(o["intercepted"].sum() / dwell_s) if dwell_s > 0 else float("nan"),
                  "top3_dwell_share": camping_metrics(recs, P3.CH.n_bands)["top3_dwell_share"]})
        flog = None
        if name.startswith("S5"):
            flog = {"p": [x["p_hit"] for x in pol.log], "y": [float(x["hit"]) for x in pol.log],
                    "covered": [float(x["covered"]) for x in pol.log]}
        elif name.startswith("S8"):
            flog = {"p": [p for p, _ in pol.flog], "y": [y for _, y in pol.flog]}
        res["policies"][name] = {"summary": s, "flog": flog}
        res["emitters"][name] = {"label": o["labels"].tolist(), "latency": o["latency_s"].tolist(),
                                 "hit": o["intercepted"].astype(int).tolist(), "T": float(o["T"])}
    res["regime"] = {str(k): v for k, v in reg.items()}
    res["duty"] = {str(k): v for k, v in duty.items()}
    return res


# ------------------------------------------------------------------ statistics
def boot_means(diff, n=N_BOOT, seed=0):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)


def ci_of(diff):
    d = np.asarray(diff, float)
    m = boot_means(d)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "n": int(len(d))}


def boot_p(diff, n=N_BOOT, seed=0):
    m = boot_means(diff, n, seed)
    return float(max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1.0 / (n + 1)))


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def stratum_boot(per_scene, n=N_BOOT, seed=0):
    """per_scene: array (S, 2) of [numerator sum, emitter count] -> pooled ratio and bootstrap CI over scenes."""
    a = np.asarray(per_scene, float)
    if a[:, 1].sum() == 0:
        return {"mean": None, "ci95": [None, None], "n_emitters": 0}
    est = a[:, 0].sum() / a[:, 1].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    num, den = a[idx, 0].sum(axis=1), a[idx, 1].sum(axis=1)
    ok = den > 0
    r = num[ok] / den[ok]
    return {"mean": float(est), "ci95": [float(np.quantile(r, .025)), float(np.quantile(r, .975))], "n_emitters": int(a[:, 1].sum())}


def aggregate(results, policies, outdir, locks, manifest_info):
    results, empty = drop_empty(results)
    S = len(results)
    scenes = [r["scene"] for r in results]
    met = ("poi", "yield_pulses", "mean_ttfi_s", "J", "dwell_eff")
    M = {p: {m: np.array([r["policies"][p]["summary"][m] for r in results], float) for m in met} for p in policies}
    have6 = "S6" in policies
    # ---- scene-level table
    rows = []
    for si, r in enumerate(results):
        for p in policies:
            s = r["policies"][p]["summary"]
            row = {"scene": r["scene"], "density_pps": r["density_pps"], "n_emitters": s["n_emitters"], "policy": p,
                   "poi": s["poi"], "yield_pulses": s["yield_pulses"], "mean_ttfi_s": s["mean_ttfi_s"], "J": s["J"],
                   "dwell_eff": s["dwell_eff"], "n_dwells": s["n_dwells"], "top3_dwell_share": s["top3_dwell_share"],
                   "regret_vs_S6": (M["S6"]["J"][si] - s["J"]) if have6 else None}
            rows.append(row)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "e1_headline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"n_scenes": S, "n_empty_scenes": len(empty), "empty_scenes": empty, "locks": locks,
            "manifest": manifest_info, "policies": {}}
    for p in policies:
        e = {m: ci_of(M[p][m]) for m in met}
        if have6:
            e["regret_vs_S6"] = ci_of(M["S6"]["J"] - M[p]["J"])
        summ["policies"][p] = e
    # ---- paired comparisons for S8 (Rung 1) with Holm, and K1 / K2
    if "S8_r1" in policies and "S0" in policies:
        pv, cmp = {}, {}
        for b in BASELINES:
            if b in policies:
                d = M["S8_r1"]["J"] - M[b]["J"]
                cmp[b] = ci_of(d)
                pv[b] = boot_p(d)
        hp = holm(pv)
        for b in cmp:
            cmp[b].update({"p_raw": pv[b], "p_holm": hp[b]})
        summ["S8_r1_minus_baseline_J"] = cmp
        for m in ("poi", "mean_ttfi_s", "yield_pulses"):
            summ[f"S8_r1_minus_S0_{m}"] = ci_of(M["S8_r1"][m] - M["S0"][m])
        k2 = cmp["S0"]
        summ["K2"] = {"S8_r1_minus_S0_J": k2, "met": bool(k2["ci95"][0] <= 0),
                      "verdict": "MET: lower 95% CI bound of J(S8) - J(S0) is not above 0 (claim falsified)" if k2["ci95"][0] <= 0
                      else "not met: lower 95% CI bound of J(S8) - J(S0) is above 0"}
        if "S8_r2" in policies:
            summ["S8_r2_minus_r1_J"] = ci_of(M["S8_r2"]["J"] - M["S8_r1"]["J"])
    if have6 and "S0" in policies:
        d = M["S6"]["J"] - M["S0"]["J"]
        k1 = ci_of(d)
        summ["K1"] = {"S6_minus_S0_J": k1, "met": bool(k1["ci95"][0] <= 0),
                      "verdict": "MET (no headroom)" if k1["ci95"][0] <= 0 else "not met (headroom present)"}
    # ---- calibration and window coverage (pooled)
    cal = {}
    for p in policies:
        if p in FORECASTERS:
            P = np.concatenate([r["policies"][p]["flog"]["p"] for r in results])
            Y = np.concatenate([r["policies"][p]["flog"]["y"] for r in results])
            if len(P):
                fl = ece_null_floor(P, n_mc=2000, seed=0)
                cal[p] = {"n_forecasts": int(len(P)), "ece": ece_binned(P, Y), "ece_null_floor": fl["floor"],
                          "brier": float(np.mean((P - Y) ** 2)), "base_rate": float(Y.mean())}
            if p.startswith("S5"):
                C = np.concatenate([r["policies"][p]["flog"]["covered"] for r in results])
                cal[p]["window_coverage"] = float(C.mean()) if len(C) else None
                cal[p]["window_coverage_deviation_from_0.80"] = float(C.mean() - COVERAGE_TARGET) if len(C) else None
            else:
                cal[p]["window_coverage"] = "not defined: S8 issues no predicted window"
    summ["calibration"] = cal
    # ---- strata (emitter-level, bootstrap over scenes)
    dens = np.array([r["density_pps"] for r in results])
    cuts = np.quantile(dens, [1 / 3, 2 / 3])
    terc = np.array([0 if d <= cuts[0] else (1 if d <= cuts[1] else 2) for d in dens])
    allduty = np.concatenate([[v for v in r["duty"].values()] for r in results])
    tail_cut = float(np.quantile(allduty, TAIL_Q))
    summ["density_tercile_cutpoints_pps"] = [float(c) for c in cuts]
    summ["low_duty_tail_cut"] = {"duty_quantile": TAIL_Q, "duty_cut": tail_cut, "n_emitters_total": int(len(allduty))}
    strata_defs = [("regime", g, lambda r, lab, g=g: r["regime"][str(lab)] == g) for g in REGIMES]
    strata_defs += [("density_tercile", str(t), None) for t in range(3)]
    strata_defs += [("duty", "tail", lambda r, lab: r["duty"][str(lab)] <= tail_cut),
                    ("duty", "rest", lambda r, lab: r["duty"][str(lab)] > tail_cut), ("all", "all", lambda r, lab: True)]
    srows = []
    for kind, g, sel in strata_defs:
        per = {p: {"hit": [], "lat": [], "u": []} for p in policies}
        for si, r in enumerate(results):
            for p in policies:
                e = r["emitters"][p]
                lab = np.array(e["label"])
                if kind == "density_tercile":
                    mask = np.full(len(lab), terc[si] == int(g))
                else:
                    mask = np.array([bool(sel(r, int(x))) for x in lab], dtype=bool)
                hit = np.array(e["hit"], float)[mask]
                lat = np.array(e["latency"], float)[mask]
                u = 1.0 - lat / e["T"]
                per[p]["hit"].append([hit.sum(), mask.sum()])
                per[p]["lat"].append([lat.sum(), mask.sum()])
                per[p]["u"].append([u.sum(), mask.sum()])
        for p in policies:
            row = {"stratum_type": kind, "stratum": g, "policy": p,
                   "n_scenes_with_emitters": int(sum(1 for x in per[p]["hit"] if x[1] > 0))}
            for nm, key in (("POI", "hit"), ("mean_TTFI_s", "lat"), ("mean_utility", "u")):
                b = stratum_boot(per[p][key])
                row.update({nm: b["mean"], f"{nm}_lo": b["ci95"][0], f"{nm}_hi": b["ci95"][1]})
            row["n_emitters"] = int(sum(x[1] for x in per[p]["hit"]))
            if "S0" in policies and p != "S0":
                dd = np.array([[per[p]["u"][i][0] - per["S0"]["u"][i][0], per[p]["u"][i][1]] for i in range(S)])
                b = stratum_boot(dd)
                row.update({"dU_vs_S0": b["mean"], "dU_vs_S0_lo": b["ci95"][0], "dU_vs_S0_hi": b["ci95"][1]})
            srows.append(row)
    keys = []
    for r in srows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(outdir, "e1_strata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(srows)
    open(os.path.join(outdir, "e1_summary.json"), "w").write(json.dumps(summ, indent=1, default=float) + "\n")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--dry-run", type=int, default=0, help="run on N development validation scenes")
    ap.add_argument("--policies", nargs="*", default=list(POLICIES))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    locks = check_locks()
    if a.dry_run:
        scenes = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)[: a.dry_run]
        info = {"dry_run": True}
    else:
        man = json.load(open(a.manifest))
        scenes = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
        guard_paths(scenes, a.allow_test)
        for s in man["scenes"]:                                 # files must be exactly the manifested ones
            if splits.sha256_file(os.path.join(P3.ROOT, s["file"])) != s["sha256"]:
                raise SystemExit(f"manifest hash mismatch: {s['file']}")
        info = {"manifest_sha256": splits.sha256_file(a.manifest), "n_scenes": len(scenes)}
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(scene_job, [(p, tuple(a.policies)) for p in scenes]))
    summ = aggregate(results, tuple(a.policies), a.out_dir, locks, info)
    print(json.dumps({k: summ[k] for k in ("n_scenes", "K1", "K2") if k in summ}, indent=1, default=float))


if __name__ == "__main__":
    main()

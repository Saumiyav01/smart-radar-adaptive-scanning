"""E3: coupling ablations, retune sweep, leave-one-out generalization, robustness (docs/e3_protocol.md).

    python -m radar_replay.e3 --dry-run 2 --out-dir <scratch>                       (development scenes)
    python -m radar_replay.e3 --manifest results/e1_test_manifest.json --allow-test (test sample)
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
from .actions import Channelization, RetuneCost
from .baselines import make_policy
from .env import ReplayEnv
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, paired_bootstrap_ci, run_s6, summarize
from .logger import ProbeMixture
from .s8 import S8Policy
from .world import StareWorld

CELLS = {"D1": (0.05, 0.1), "D2": (0.025, 0.05), "D3": (0.1, 0.2)}
ABL = {"S8_full": {}, "S8_fixed_tau": {"dwell": (0.05,)}, "S8_unc_tau_no_rho": {"rho_aware": False, "tau_rule": "coverage"},
       "S8_no_rho": {"rho_aware": False}}
ABL_BASE = ("S5b_u", "S5b_c", "S0")
SWEEP_RHO = (0.0, 0.005, 0.02, 0.05, 0.1)
SWEEP_POL = ("S0", "S5c_u", "S5c_c", "S8", "S6")
ROBUST = [(m, s) for m in (0.0, 0.1, 0.3) for s in (0.0, 0.001, 0.01) if (m, s) != (0.0, 0.0)]
FOLDS = [(f"loco_w{w}", float(w), "D1") for w in (250, 500, 1000)] + [(f"lodo_{d}", 500.0, d) for d in ("D1", "D2", "D3")]
NI_POL = ("S1", "S2", "S4", "S4b", "S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c")
ISO_PATH = e1.ISO_PATH
MODEL_DIR = "results/e3_models"
RHO0 = P3.RHO


def fc_from(path):
    return Forecaster(1, IsotonicCalibrator.from_json(open(path).read()))


# ------------------------------------------------------------------ perturbation
class TruthPreservingWorld(StareWorld):
    """World whose emitter universe and first-emission times come from the unperturbed capture."""

    def __init__(self, pdws, labels, duration_s, truth_first):
        super().__init__(pdws, labels, duration_s)
        self._truth_first = truth_first

    def _first_pulse_by_label(self):
        return self._truth_first


def perturb(world: StareWorld, miss: float, sigma: float, seed: int = 0) -> StareWorld:
    rng = np.random.default_rng(seed)
    d, lab = world._pdws.copy(), world._labels.copy()
    keep = rng.random(len(d)) >= miss
    d, lab = d[keep], lab[keep]
    if sigma > 0:
        d[:, 0] = np.clip(d[:, 0] + rng.normal(0.0, sigma, len(d)), 0.0, world.duration_s - 1e-9)
    o = np.argsort(d[:, 0], kind="stable")
    return TruthPreservingWorld(d[o], lab[o], world.duration_s, world._first_pulse_by_label())


# ------------------------------------------------------------------ one run
def run_cell(world, name, width, dset, rho, sched, fc=None, kw=None):
    ch, D = Channelization(width), CELLS[dset]
    rt = RetuneCost(rho, 0.0)
    if name == "S6":
        from .headroom import make_env
        env, _ = run_s6(world, sched, ch, rt)
    else:
        env = ReplayEnv(world, ch, D, retune=rt)
        if name == "S8":
            kw = dict(kw or {})
            dwell = kw.pop("dwell", D)
            pol = S8Policy(ch.n_bands, dwell, fc, **{**S8mod.FROZEN_V2, **kw})
        else:
            pol = make_policy(name, ch, D, sched, 0)
        env.run(pol)
    o = emitter_outcomes(env, world)
    s = summarize(o)
    dw = float(sum(r.end_s - r.start_s for r in env.records))
    return {"J": s["J"], "poi": s["poi"], "mean_ttfi_s": s["mean_ttfi_s"], "n_emitters": s["n_emitters"],
            "yield_pulses": env.post_hoc_scorer().n_unique_pulses(),
            "dwell_eff": float(o["intercepted"].sum() / dw) if dw > 0 else float("nan")}


def scene_job(args):
    path, which = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    name = os.path.basename(path)
    if len(w) == 0 or len(np.unique(w._labels)) == 0:
        return {"scene": name, "empty": True}
    rows = []

    def add(kind, arm, res, **kw):
        rows.append({"scene": name, "kind": kind, "arm": arm, **res, **{"rho": RHO0, "width": 500.0, "dset": "D1",
                                                                          "miss": 0.0, "sigma": 0.0, **kw}})

    fc = fc_from(ISO_PATH)
    if which == "val":
        for p in NI_POL + ("S6",):
            add("ni", p, run_cell(w, p, 500.0, "D1", RHO0, sched))
        add("ni", "S8", run_cell(w, "S8", 500.0, "D1", RHO0, sched, fc))
        return {"scene": name, "rows": rows}
    for arm, kw in ABL.items():
        add("ablation", arm, run_cell(w, "S8", 500.0, "D1", RHO0, sched, fc, kw))
    for b in ABL_BASE:
        add("ablation", b, run_cell(w, b, 500.0, "D1", RHO0, sched))
    for rho in SWEEP_RHO:
        for p in SWEEP_POL:
            add("sweep", p, run_cell(w, p, 500.0, "D1", rho, sched, fc if p == "S8" else None), rho=rho)
    for fold, width, dset in FOLDS:
        ffc = fc_from(os.path.join(MODEL_DIR, f"iso_{fold}.json"))
        for p in ("S0", "S8"):
            add("fold", p, run_cell(w, p, width, dset, RHO0, sched, ffc if p == "S8" else None), width=width, dset=dset, fold=fold)
    for miss, sig in ROBUST:
        pw = perturb(w, miss, sig, 0)
        for p in ("S0", "S8"):
            add("robust", p, run_cell(pw, p, 500.0, "D1", RHO0, sched, fc if p == "S8" else None), miss=miss, sigma=sig)
    return {"scene": name, "rows": rows}


# ------------------------------------------------------------------ fold calibrators
def collect_cell_job(args):
    path, scene_i, cfg_i, width, dset = args
    sched = load_native_schedule(P3.SCAN)
    ch, D = Channelization(width), CELLS[dset]
    world = StareWorld.from_h5(path)
    env = ReplayEnv(world, ch, D, retune=RetuneCost(RHO0, 0.0))
    base, eps = P3.CONFIGS[cfg_i]
    seed = 1000 * scene_i + cfg_i
    mix = ProbeMixture(make_policy(base, ch, D, sched, seed), eps, ch.n_bands, D, seed)
    rows = []
    env.run(P3._Recorder(mix, ch.n_bands, D, scene_i, cfg_i, rows))
    return rows


def build_fold_calibrators(workers):
    os.makedirs(MODEL_DIR, exist_ok=True)
    ph3 = json.load(open("results/phase3.json"))
    cal = list(ph3["rung1_calibration_scenes"])
    train = splits.scenes_of(P3.SPLIT_DIR, "train", P3.ROOT)
    z = np.load("data/phase3_rows.npz", allow_pickle=False)
    base = {k: z[k] for k in z.files if k != "_aux"}
    keep = np.isin(base["scene"], cal)
    cellrows = {(500.0, "D1"): (base["p0"][keep], base["y"][keep])}
    need = [(250.0, "D1"), (1000.0, "D1"), (500.0, "D2"), (500.0, "D3")]
    with ProcessPoolExecutor(workers) as ex:
        for width, dset in need:
            jobs = [(train[i], i, c, width, dset) for i in cal for c in range(len(P3.CONFIGS))]
            rows = [r for rr in ex.map(collect_cell_job, jobs) for r in rr]
            D = P3.to_arrays(rows)
            cellrows[(width, dset)] = (D["p0"], D["y"])
    info = {}
    for fold, width, dset in FOLDS:
        fit = [c for c in cellrows if ((c[1] == "D1" and c[0] != width and dset == "D1") if fold.startswith("loco")
                                        else (c[0] == 500.0 and c[1] != dset))]
        p = np.concatenate([cellrows[c][0] for c in fit])
        y = np.concatenate([cellrows[c][1] for c in fit])
        iso = IsotonicCalibrator().fit(p, y)
        open(os.path.join(MODEL_DIR, f"iso_{fold}.json"), "w").write(iso.to_json() + "\n")
        info[fold] = {"fit_cells": [f"{int(c[0])}MHz/{c[1]}" for c in fit], "n_rows": int(len(p)), "base_rate": float(y.mean())}
    return info


# ------------------------------------------------------------------ aggregation
def col(rows, **sel):
    return {r["scene"]: r for r in rows if all(r.get(k) == v for k, v in sel.items())}


def diff_ci(a, b, m="J"):
    ra, rb = {s: r[m] for s, r in a.items()}, {s: r[m] for s, r in b.items()}
    sc = sorted(set(ra) & set(rb))
    return e1.ci_of(np.array([ra[s] - rb[s] for s in sc]))


def crossing(rhos, means):
    for i in range(len(rhos) - 1):
        a, b = means[i], means[i + 1]
        if a == 0 or (a < 0) != (b < 0):
            return float(rhos[i] if a == 0 else rhos[i] + (rhos[i + 1] - rhos[i]) * (-a) / (b - a))
    return None


def aggregate(test_rows, val_rows, empty, fold_info, out_dir, locks, minfo):
    summ = {"n_scenes": len({r["scene"] for r in test_rows}), "empty_scenes": empty, "locks": locks, "manifest": minfo,
            "fold_calibrators": fold_info}
    # ---- ablation
    abl = {}
    full = col(test_rows, kind="ablation", arm="S8_full")
    s0 = col(test_rows, kind="ablation", arm="S0")
    for arm in list(ABL) + list(ABL_BASE):
        a = col(test_rows, kind="ablation", arm=arm)
        e = {m: e1.ci_of(np.array([r[m] for r in a.values()])) for m in ("J", "poi", "mean_ttfi_s", "dwell_eff")}
        e["J_minus_S8_full"] = diff_ci(a, full)
        e["J_minus_S0"] = diff_ci(a, s0)
        abl[arm] = e
    summ["ablation"] = abl
    # ---- sweep
    sweep = {}
    for rho in SWEEP_RHO:
        d = {p: col(test_rows, kind="sweep", arm=p, rho=rho) for p in SWEEP_POL}
        sweep[str(rho)] = {"mean_J": {p: float(np.mean([r["J"] for r in v.values()])) for p, v in d.items()},
                           "S8_minus": {ref: diff_ci(d["S8"], d[ref]) for ref in ("S0", "S5c_u", "S5c_c")},
                           "S6_minus_S0": diff_ci(d["S6"], d["S0"])}
    summ["sweep"] = sweep
    summ["rho_star"] = {}
    for ref in ("S0", "S5c_u", "S5c_c"):
        means = [sweep[str(r)]["S8_minus"][ref]["mean"] for r in SWEEP_RHO]
        cis = [sweep[str(r)]["S8_minus"][ref]["ci95"] for r in SWEEP_RHO]
        x = crossing(SWEEP_RHO, means)
        supported = False
        if x is not None:
            i = max(j for j in range(len(SWEEP_RHO) - 1) if SWEEP_RHO[j] <= x)
            lo_side = (cis[i][1] < 0 and cis[i + 1][0] > 0) or (cis[i][0] > 0 and cis[i + 1][1] < 0)
            supported = bool(lo_side)
        summ["rho_star"][ref] = {"mean_dJ_by_rho": dict(zip(map(str, SWEEP_RHO), means)), "crossing_rho_s": x,
                                 "statistically_supported": supported,
                                 "note": "no crossing in the swept range" if x is None else "linear interpolation between adjacent grid points"}
    # ---- folds
    folds = {}
    for fold, width, dset in FOLDS:
        a = col(test_rows, kind="fold", fold=fold, arm="S8")
        b = col(test_rows, kind="fold", fold=fold, arm="S0")
        d = diff_ci(a, b)
        folds[fold] = {"cell": f"{int(width)}MHz/{dset}", "S8_minus_S0_J": d, "mean_J_S8": float(np.mean([r["J"] for r in a.values()])),
                       "mean_J_S0": float(np.mean([r["J"] for r in b.values()])), "met_lower_ci_not_above_0": bool(d["ci95"][0] <= 0)}
    summ["folds"] = folds
    # ---- robustness
    rob = {}
    for m, s in [(0.0, 0.0)] + ROBUST:
        if (m, s) == (0.0, 0.0):
            a, b = col(test_rows, kind="ablation", arm="S8_full"), col(test_rows, kind="ablation", arm="S0")
        else:
            a, b = col(test_rows, kind="robust", arm="S8", miss=m, sigma=s), col(test_rows, kind="robust", arm="S0", miss=m, sigma=s)
        rob[f"miss={m},sigma={s}"] = {"S8_minus_S0_J": diff_ci(a, b),
                                      "mean_J_S8": float(np.mean([r["J"] for r in a.values()])),
                                      "mean_J_S0": float(np.mean([r["J"] for r in b.values()]))}
    summ["robustness"] = rob
    # ---- K5 variance check (validation) and K3
    if val_rows:
        vm = {p: col(val_rows, kind="ni", arm=p) for p in NI_POL + ("S6", "S8")}
        vj = {p: {s: r["J"] for s, r in d.items()} for p, d in vm.items()}
        best = max(NI_POL, key=lambda p: np.mean(list(vj[p].values())))
        sc = sorted(vj["S6"])
        reg = lambda p: np.array([vj["S6"][s] - vj[p][s] for s in sc])
        sd_s8, sd_b = float(np.std(reg("S8"), ddof=1)), float(np.std(reg(best), ddof=1))
        summ["variance_noninferiority"] = {"best_validation_baseline": best, "val_mean_J": {p: float(np.mean(list(vj[p].values()))) for p in vj},
                                           "sd_regret_S8": sd_s8, "sd_regret_best": sd_b, "ratio": sd_s8 / sd_b,
                                           "margin": 0.20, "fails": bool(sd_s8 > 1.20 * sd_b), "n_val_scenes": len(sc)}
        e1rows = {r["scene"]: r for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == "S8_r1"}
        bb = {r["scene"]: r for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == best}
        scs = sorted(set(e1rows) & set(bb))
        if scs:
            k3 = e1.ci_of(np.array([float(e1rows[s]["J"]) - float(bb[s]["J"]) for s in scs]))
            summ["K3"] = {"baseline": best, "S8_minus_best_J": k3, "met": bool(k3["ci95"][0] <= 0)}
    # reproducibility check against E1
    e1j = {r["scene"]: float(r["J"]) for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == "S8_r1"}
    mine = {s: r["J"] for s, r in full.items()}
    common = sorted(set(e1j) & set(mine))
    summ["reproduces_e1_S8_r1"] = {"n": len(common), "max_abs_diff_J": float(max(abs(e1j[s] - mine[s]) for s in common)) if common else None}
    e1s = json.load(open("results/e1_summary.json"))["calibration"]["S8_r1"]
    summ["K4"] = {"S8_r1_ece": e1s["ece"], "ece_null_floor": e1s["ece_null_floor"], "ece_clause_met": bool(e1s["ece"] > e1s["ece_null_floor"]),
                  "window_coverage_clause": "not evaluable: S8 issues no predicted window",
                  "met": bool(e1s["ece"] > e1s["ece_null_floor"]), "source": "E1 pooled primary-cell forecasts (reproduced by the S8_full run above)"}
    k5_folds = [f for f, v in folds.items() if v["met_lower_ci_not_above_0"]]
    summ["K5"] = {"folds_where_lower_ci_not_above_0": k5_folds, "variance_noninferiority_fails": summ.get("variance_noninferiority", {}).get("fails"),
                  "met": bool(k5_folds) or bool(summ.get("variance_noninferiority", {}).get("fails"))}
    os.makedirs(out_dir, exist_ok=True)
    keys = []
    for r in test_rows + val_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out_dir, "e3_coupling.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(test_rows + val_rows)
    open(os.path.join(out_dir, "e3_summary.json"), "w").write(json.dumps(summ, indent=1, default=float) + "\n")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    locks = e1.check_locks()
    fold_info = build_fold_calibrators(a.workers)
    val = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)
    if a.dry_run:
        test = val[: a.dry_run]
        minfo = {"dry_run": True}
        val = val[: a.dry_run]
    else:
        man = json.load(open(a.manifest))
        test = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
        e1.guard_paths(test, a.allow_test)
        for s in man["scenes"]:
            if splits.sha256_file(os.path.join(P3.ROOT, s["file"])) != s["sha256"]:
                raise SystemExit(f"manifest hash mismatch: {s['file']}")
        minfo = {"manifest_sha256": splits.sha256_file(a.manifest)}
    with ProcessPoolExecutor(a.workers) as ex:
        tres = list(ex.map(scene_job, [(p, "test") for p in test]))
        vres = list(ex.map(scene_job, [(p, "val") for p in val]))
    empty = [r["scene"] for r in tres if r.get("empty")]
    trows = [x for r in tres if not r.get("empty") for x in r["rows"]]
    vrows = [x for r in vres if not r.get("empty") for x in r["rows"]]
    summ = aggregate(trows, vrows, empty, fold_info, a.out_dir, locks, minfo)
    print(json.dumps({k: summ[k] for k in ("n_scenes", "K3", "K4", "K5", "reproduces_e1_S8_r1") if k in summ}, indent=1, default=float))


if __name__ == "__main__":
    main()

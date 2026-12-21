"""E2: mechanism isolate and shuffle control (protocol: docs/e2_protocol.md, declared before the run).

    python -m radar_replay.e2 --csv results/e2_shuffle.csv --json results/e2_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from . import phase3 as P3
from . import s8 as S8mod
from . import splits
from .actions import RetuneCost
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator
from .headroom import emitter_outcomes, make_env, paired_bootstrap_ci, summarize
from .predictability import gain_curve_index, pi_hat_ipw
from .world import StareWorld

ISO_PATH = "results/phase3_models/isotonic_rung1.json"
DRAWS = (0, 1, 2)
ARMS = ("true", "shuffle", "poisson")


def shuffle_inband(world: StareWorld, width_mhz: float, seed: int) -> StareWorld:
    """Permute the inter-arrival gaps inside each band: same count, first/last ToA and gap multiset."""
    rng = np.random.default_rng(seed)
    d = world._pdws.copy()
    band = np.clip(np.floor(d[:, 1] / width_mhz).astype(int), 0, int(18000 / width_mhz) - 1)
    for b in np.unique(band):
        idx = np.flatnonzero(band == b)
        if len(idx) < 3:
            continue
        t = d[idx, 0]
        g = rng.permutation(np.diff(t))
        d[idx, 0] = np.concatenate([[t[0]], t[0] + np.cumsum(g)])
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], world._labels[o], world.duration_s)


def _fc1():
    return Forecaster(1, IsotonicCalibrator.from_json(open(ISO_PATH).read()))


def _run(world, sched, which):
    env = make_env(world, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
    if which == "S8":
        pol = S8mod.frozen_s8(P3.CH.n_bands, P3.D1, _fc1())
    else:
        from .baselines import make_policy
        pol = make_policy("S0", P3.CH, P3.D1, sched, 0)
    env.run(pol)
    return summarize(emitter_outcomes(env, world))


def scene_job(args):
    path, name = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    rows = []
    for arm in ARMS:
        for draw in (DRAWS if arm != "true" else (0,)):
            ww = w if arm == "true" else (shuffle_inband(w, P3.CH.width_mhz, draw) if arm == "shuffle"
                                           else P3.retime(w, 1.0, draw))
            s0, s8 = _run(ww, sched, "S0"), _run(ww, sched, "S8")
            rows.append({"scene": name, "arm": arm, "draw": draw, "J_S0": s0["J"], "J_S8": s8["J"],
                         "POI_S0": s0["poi"], "POI_S8": s8["poi"], "TTFI_S0": s0["mean_ttfi_s"],
                         "TTFI_S8": s8["mean_ttfi_s"]})
    pl = P3.pi_label(w, sched, _fc1())["Pi"]
    return {"scene": name, "density": len(w) / w.duration_s, "pi_label": pl, "rows": rows}


def boot_spearman(x, y, n=10_000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": float("nan"), "ci95": [float("nan")] * 2, "n": int(len(x))}
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) and np.ptp(y[i]):
            bs.append(spearmanr(x[i], y[i])[0])
    return {"rho": rho, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "n": int(len(x))}


def mean_ci(v):
    m, lo, hi = paired_bootstrap_ci(np.asarray(v, float))
    return {"mean": m, "ci95": [lo, hi], "n": int(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/e2_shuffle.csv")
    ap.add_argument("--json", default="results/e2_summary.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    assert splits.verify(P3.SPLIT_DIR, P3.ROOT) == []
    train = splits.scenes_of(P3.SPLIT_DIR, "train", P3.ROOT)
    val = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)
    scenes = train + val
    names = [os.path.basename(p) for p in scenes]
    ph3 = json.load(open("results/phase3.json"))
    cal = set(ph3["rung1_calibration_scenes"])
    split_of = ["train_cal" if i in cal else ("train_fit" if i < len(train) else "val") for i in range(len(scenes))]
    primary = [s != "train_cal" for s in split_of]

    # ---- Rung 1 predictability (recomputed; the open item of the amendment)
    z = np.load("data/phase3_rows.npz", allow_pickle=False)
    D = {k: z[k] for k in z.files if k != "_aux"}
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    D["p1"] = iso(D["p0"])
    cfgs = P3.CONFIGS
    eps_of = np.array([e for _, e in cfgs])
    is_probe = D["probe"] == 1
    m_loc = is_probe & np.isin(D["cfg"], [i for i, e in enumerate(eps_of) if 0 < e < 1])     # eps = 2 %, 5 %
    m_pure = D["cfg"] == int(np.flatnonzero(eps_of == 1.0)[0])
    idx = lambda m, s: m & (D["scene"] == s)
    gi = lambda m: gain_curve_index(D["p1"][m], D["y"][m], D["tau"][m])["Pi"]
    pi_probe = np.array([gi(idx(m_loc, s)) for s in range(len(scenes))])
    pi_pure = np.array([gi(idx(m_pure, s)) for s in range(len(scenes))])
    tr_ids, va_ids = list(range(len(train))), list(range(len(train), len(scenes)))
    pooled = lambda ids, m: gain_curve_index(D["p1"][m & np.isin(D["scene"], ids)], D["y"][m & np.isin(D["scene"], ids)],
                                            D["tau"][m & np.isin(D["scene"], ids)])
    ipw_sc = {}
    n_arms = P3.CH.n_bands * len(P3.D1)
    for ci, (b, e) in enumerate(cfgs):
        if 0 < e < 1:
            v = []
            for s in range(len(scenes)):
                m = (D["cfg"] == ci) & (D["scene"] == s)
                r = pi_hat_ipw(D["p1"][m], D["y"][m], D["tau"][m], D["mu"][m], n_arms, P3.EPS0)["Pi"]
                if np.isfinite(r):
                    v.append(r)
            ipw_sc[f"eps={e}"] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "max": float(np.max(v)), "n_scenes": len(v)}
    pi_rung1 = {"rung": 1, "iso_artifact": ISO_PATH,
                "pooled_probe_only": {"train": pooled(tr_ids, m_loc), "val": pooled(va_ids, m_loc)},
                "pure_probe_pooled": {"train": pooled(tr_ids, m_pure), "val": pooled(va_ids, m_pure)},
                "ipw_diagnostic_scene_level": ipw_sc}

    # ---- arms
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(scene_job, list(zip(scenes, names))))
    dens = np.array([r["density"] for r in res])
    pil = np.array([r["pi_label"] for r in res])
    pi_rung1["pi_label_val"] = mean_ci([pil[i] for i in va_ids if np.isfinite(pil[i])])
    # terciles within the primary sample
    pidx = [i for i in range(len(scenes)) if primary[i]]
    q = np.quantile(dens[pidx], [1 / 3, 2 / 3])
    terc = np.array([0 if d <= q[0] else (1 if d <= q[1] else 2) for d in dens])

    sc = {i: {} for i in range(len(scenes))}
    csv_rows = []
    for i, r in enumerate(res):
        for row in r["rows"]:
            row = dict(row)
            row.update({"split": split_of[i], "in_primary": primary[i], "density_pps": dens[i], "tercile": int(terc[i]),
                        "dJ": row["J_S8"] - row["J_S0"], "dPOI": row["POI_S8"] - row["POI_S0"],
                        "pi_probe_rung1": pi_probe[i], "pi_pure_rung1": pi_pure[i], "pi_label_rung1": pil[i]})
            csv_rows.append(row)
        for arm in ARMS:
            rr = [x for x in r["rows"] if x["arm"] == arm]
            sc[i][arm] = {"dJ": float(np.mean([x["J_S8"] - x["J_S0"] for x in rr])),
                          "dPOI": float(np.mean([x["POI_S8"] - x["POI_S0"] for x in rr]))}
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    def analyse(sel):
        S = [i for i in range(len(scenes)) if sel[i]]
        out = {"n_scenes": len(S), "arms": {}, "terciles": {}, "e2_k1": {}, "e2_k3": {}, "estimator_check": {}}
        for arm in ARMS:
            out["arms"][arm] = {m: mean_ci([sc[i][arm][m] for i in S]) for m in ("dJ", "dPOI")}
        for m in ("dJ", "dPOI"):
            g = out["arms"]["true"][m]["mean"]
            for arm in ("shuffle", "poisson"):
                h = out["arms"][arm][m]["mean"]
                out["e2_k1"][f"{m}_{arm}"] = {"true_gain": g, "arm_gain": h, "evaluable": bool(g > 0),
                                              "retention": (h / g if g > 0 else None),
                                              "verdict": ("not evaluable: true-history gain is not positive" if g <= 0
                                                          else ("MET (arm keeps >= 50 % of the gain)" if h >= 0.5 * g else "not met"))}
        for t in range(3):
            St = [i for i in S if terc[i] == t]
            row = {"n_scenes": len(St), "density_pps_mean": float(np.mean(dens[St])) if St else None,
                   "pooled_probe_only_pi_rung1": pooled(St, m_loc)["Pi"] if St else None,
                   "pi_label_mean": float(np.nanmean(pil[St])) if St else None}
            for arm in ARMS:
                for m in ("dJ", "dPOI"):
                    row[f"{m}_{arm}"] = float(np.mean([sc[i][arm][m] for i in St])) if St else None
            out["terciles"][str(t)] = row
        for nm, pi in (("pi_probe_locked_per_scene", pi_probe), ("pi_pure_probe_sensitivity", pi_pure)):
            for m in ("dJ", "dPOI"):
                r = boot_spearman(pi[S], [sc[i]["true"][m] for i in S])
                r["verdict"] = "MET (rank correlation <= 0)" if (np.isfinite(r["rho"]) and r["rho"] <= 0) else "not met"
                out["e2_k3"][f"{nm}__{m}"] = r
            out["estimator_check"][f"spearman({nm}, pi_label)"] = boot_spearman(pi[S], pil[S])
        return out

    out = {"protocol": "docs/e2_protocol.md", "scene_split": dict(zip(names, split_of)), "rung1_predictability": pi_rung1,
           "density_tercile_cutpoints_pps": [float(x) for x in q],
           "primary_sample_21_scenes_not_in_calibration_fold": analyse(primary),
           "sensitivity_all_31_scenes": analyse([True] * len(scenes))}
    open(a.json, "w").write(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["primary_sample_21_scenes_not_in_calibration_fold"], indent=1, default=float))


if __name__ == "__main__":
    main()

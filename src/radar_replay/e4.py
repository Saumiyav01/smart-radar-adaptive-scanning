"""E4: calibration quality and exploration budget under balanced eps-probes (docs/e4_protocol.md).

    python -m radar_replay.e4 --dry-run 2 --out-dir <scratch>
    python -m radar_replay.e4 --manifest results/e1_test_manifest.json --allow-test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from . import e1
from . import phase3 as P3
from . import s8 as S8mod
from . import splits
from .actions import RetuneCost
from .baselines import make_policy
from .calibration import COVERAGE_TARGET, ece_binned, ece_null_floor
from .fidelity import load_native_schedule
from .forecast import Forecaster, IsotonicCalibrator, rung0
from .headroom import emitter_outcomes, make_env, summarize
from .logger import CENSORED, LOWER_BOUND, POSITIVE, ProbeMixture, ipw_weights, nested_candidates, window_labels
from .predictability import gain_curve_index
from .world import StareWorld

EPS = (0.0, 0.02, 0.05)
EPS_ALL = EPS + (1.0,)
S5_NAMES = ("S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c")
EPS0 = 0.02
N_ARMS = P3.CH.n_bands * len(P3.D1)
B_BINS = 10
DELTA = 0.05
T1_SIZES = (25, 50, 100, 200, 400, 800)
N_SUB = 2000
ISO_PATH = e1.ISO_PATH
STATUS = {POSITIVE: 0, CENSORED: 1, LOWER_BOUND: 2}


def t1_bound(m: int, b: int = B_BINS, delta: float = DELTA) -> float:
    """U(m) = sqrt(B ln(2B/delta) / (2m)): Hoeffding per bin, union over bins."""
    return float(np.sqrt(b * np.log(2 * b / delta) / (2.0 * m)))


def ess(w) -> float:
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and (w ** 2).sum() > 0 else 0.0


# ------------------------------------------------------------------ one scene
class AuxRecorder(P3._Recorder):
    """Executed-dwell recorder that also logs (Rung 0 forecast, status, value) for nested sub-windows."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.aux_rows = []

    def observe(self, obs):
        tau = obs.end_s - obs.start_s
        for lab in window_labels(obs.band, obs.start_s, obs.end_s, obs.pdws[:, 0],
                                 nested_candidates(obs.band, obs.start_s, tau, self.D)):
            b, s, e = lab["window"]
            self.aux_rows.append((rung0(self.h, b, s, e - s), STATUS[lab["status"]], lab["value"]))
        super().observe(obs)


def _arrays(rows):
    d = P3.to_arrays(rows)
    return {k: d[k] for k in ("p0", "y", "mu", "probe", "tau", "band", "n")}


def scene_job(args):
    path, si = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    name = os.path.basename(path)
    if len(w) == 0 or len(np.unique(w._labels)) == 0:
        return {"scene": name, "empty": True}
    ch, D = P3.CH, P3.D1
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    out = {"scene": name, "runs": {}, "s5": {}}
    for ei, eps in enumerate(EPS_ALL):
        env = make_env(w, sched, ch, RetuneCost(P3.RHO, 0.0))
        base = S8mod.frozen_s8(ch.n_bands, D, Forecaster(1, iso))
        mix = ProbeMixture(base, eps, ch.n_bands, D, seed=1000 * si + 10 * ei)
        rows = []
        env.run(P3._Recorder(mix, ch.n_bands, D, si, ei, rows))
        out["runs"][eps] = {"summary": summarize(emitter_outcomes(env, w)), **_arrays(rows)}
    for bi, nm in enumerate(S5_NAMES, start=1):
        for ei, eps in enumerate(EPS):
            env = make_env(w, sched, ch, RetuneCost(P3.RHO, 0.0))
            base = make_policy(nm, ch, D, sched, 0)
            env.run(ProbeMixture(base, eps, ch.n_bands, D, seed=1000 * si + 10 * ei + bi))
            out["s5"][(nm, eps)] = [float(x["covered"]) for x in base.log]
    env = make_env(w, sched, ch, RetuneCost(P3.RHO, 0.0))
    mix = ProbeMixture(make_policy("S0", ch, D, sched, 0), 0.0, ch.n_bands, D, seed=1000 * si + 99)
    rows = []
    rec = AuxRecorder(mix, ch.n_bands, D, si, 9, rows)
    env.run(rec)
    out["s0"] = _arrays(rows)
    aux = np.array(rec.aux_rows, float).reshape(-1, 3)
    out["aux"] = {"p0": aux[:, 0], "status": aux[:, 1].astype(int), "value": aux[:, 2]}
    return out


# ------------------------------------------------------------------ calibration helpers
def cal_block(p, y, n_mc=2000, seed=0):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return {"n": 0}
    fl = ece_null_floor(p, n_mc=n_mc, seed=seed)
    return {"n": int(len(p)), "ece": ece_binned(p, y), "ece_null_floor": fl["floor"], "brier": float(np.mean((p - y) ** 2)),
            "base_rate": float(y.mean())}


def t1_check(p, y, rng, sizes=T1_SIZES, n_sub=N_SUB):
    n = len(p)
    rows = []
    for m in sizes:
        if m > n:
            continue
        ok, eces = 0, []
        for _ in range(n_sub):
            i = rng.choice(n, m, replace=False)
            e = ece_binned(p[i], y[i])
            eces.append(e)
            ok += e <= t1_bound(m)
        rows.append({"m": m, "bound": t1_bound(m), "mean_ece": float(np.mean(eces)), "share_within_bound": ok / n_sub})
    slope = None
    if len(rows) >= 3:
        slope = float(np.polyfit(np.log([r["m"] for r in rows]), np.log([max(r["mean_ece"], 1e-9) for r in rows]), 1)[0])
    return {"n_windows": int(n), "by_m": rows, "loglog_slope": slope,
            "holds": bool(rows) and all(r["share_within_bound"] >= 0.95 for r in rows)}


def build_sources(res, folds, scenes_idx):
    """Cross-fit the calibration sources; return pooled held-out probe-window predictions per source."""
    S = len(res)
    names = ["R0_uncalibrated", "R1_frozen_artifact", "A_native_S0", "B_aux_censoring_aware", "B_aux_naive_censored_as_0", "C_probe_audit"]
    preds = {k: [] for k in names}
    ys, ntrain = [], {k: [] for k in names}
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    probe_eps = (0.02, 0.05)

    def probe_rows(r):
        ps, yy = [], []
        for e in probe_eps:
            run = r["runs"][e]
            m = run["probe"] == 1
            ps.append(run["p0"][m]); yy.append(run["y"][m])
        return np.concatenate(ps), np.concatenate(yy)

    for f in range(folds.max() + 1):
        tr = [i for i in range(S) if folds[i] != f]
        te = [i for i in range(S) if folds[i] == f]
        pa = np.concatenate([res[i]["s0"]["p0"] for i in tr]); ya = np.concatenate([res[i]["s0"]["y"] for i in tr])
        pb = np.concatenate([res[i]["aux"]["p0"] for i in tr])
        sb = np.concatenate([res[i]["aux"]["status"] for i in tr]); vb = np.concatenate([res[i]["aux"]["value"] for i in tr])
        aware = ((sb == STATUS[POSITIVE]) | ((sb == STATUS[LOWER_BOUND]) & (vb == 1.0)))
        yb_naive = np.where(sb == STATUS[CENSORED], 0.0, vb)
        pc = np.concatenate([probe_rows(res[i])[0] for i in tr]); yc = np.concatenate([probe_rows(res[i])[1] for i in tr])
        cal = {"A_native_S0": IsotonicCalibrator().fit(pa, ya),
               "B_aux_censoring_aware": IsotonicCalibrator().fit(pb[aware], np.ones(int(aware.sum()))),
               "B_aux_naive_censored_as_0": IsotonicCalibrator().fit(pb, yb_naive),
               "C_probe_audit": IsotonicCalibrator().fit(pc, yc)}
        ntrain_f = {"A_native_S0": len(pa), "B_aux_censoring_aware": int(aware.sum()), "B_aux_naive_censored_as_0": len(pb), "C_probe_audit": len(pc)}
        pe = np.concatenate([probe_rows(res[i])[0] for i in te]); ye = np.concatenate([probe_rows(res[i])[1] for i in te])
        ys.append(ye)
        preds["R0_uncalibrated"].append(pe)
        preds["R1_frozen_artifact"].append(iso(pe))
        for k, c in cal.items():
            preds[k].append(c(pe))
            ntrain[k].append(ntrain_f[k])
    y = np.concatenate(ys)
    return {k: np.concatenate(v) for k, v in preds.items()}, y, {k: float(np.mean(v)) if v else None for k, v in ntrain.items()}


# ------------------------------------------------------------------ aggregation
def aggregate(results, out_dir, locks, minfo, empty):
    S = len(results)
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    summ = {"n_scenes": S, "empty_scenes": empty, "locks": locks, "manifest": minfo}
    csv_rows = []
    P1 = lambda p0: iso(p0)
    # ---- per-eps calibration, cost, coverage, IPW
    J = {e: np.array([r["runs"][e]["summary"]["J"] for r in results]) for e in EPS_ALL}
    POI = {e: np.array([r["runs"][e]["summary"]["poi"] for r in results]) for e in EPS_ALL}
    TT = {e: np.array([r["runs"][e]["summary"]["mean_ttfi_s"] for r in results]) for e in EPS_ALL}
    byeps = {}
    ipw_scene = {}
    for eps in EPS + (1.0,):
        p0 = np.concatenate([r["runs"][eps]["p0"] for r in results]); y = np.concatenate([r["runs"][eps]["y"] for r in results])
        pr = np.concatenate([r["runs"][eps]["probe"] for r in results]) == 1
        p1 = P1(p0)
        e = {"n_windows": int(len(y)), "n_probe_windows": int(pr.sum()), "mean_J": float(J[eps].mean()), "mean_POI": float(POI[eps].mean()),
             "mean_TTFI_s": float(TT[eps].mean()), "calibration_all_windows": cal_block(p1, y),
             "calibration_probe_windows": cal_block(p1[pr], y[pr]) if pr.any() else None,
             "calibration_nonprobe_windows": cal_block(p1[~pr], y[~pr])}
        if eps in (0.02, 0.05):
            e["rung0_probe_windows"] = cal_block(p0[pr], y[pr]) if pr.any() else None
        if eps in EPS:
            e["scheduling_cost_vs_eps0"] = {"dJ": e1.ci_of(J[eps] - J[0.0]), "dPOI": e1.ci_of(POI[eps] - POI[0.0]),
                                            "dTTFI_s": e1.ci_of(TT[eps] - TT[0.0])} if eps > 0 else None
            e["S5_window_coverage"] = {nm: {"coverage": float(np.mean(sum((r["s5"][(nm, eps)] for r in results), []))),
                                            "n": int(len(sum((r["s5"][(nm, eps)] for r in results), []))),
                                            "deviation_from_0.80": float(np.mean(sum((r["s5"][(nm, eps)] for r in results), [])) - COVERAGE_TARGET)}
                                       for nm in S5_NAMES}
            e["S8_window_coverage"] = "not defined: S8 issues no predicted window"
        if eps > 0:
            per = []
            for si, r in enumerate(results):
                run = r["runs"][eps]
                q = P1(run["p0"])
                ratio = (1.0 / N_ARMS) / run["mu"]
                w = ipw_weights(run["mu"], N_ARMS, EPS0)
                rng = np.random.default_rng(si)
                sd = np.std([np.average(run["y"][i], weights=w[i]) for i in (rng.integers(0, len(w), len(w)) for _ in range(200))], ddof=1)
                per.append({"scene": r["scene"], "eps": eps, "n": int(len(w)), "n_probe": int((run["probe"] == 1).sum()), "ess": ess(w),
                            "sum_w": float(w.sum()), "w_max_raw": float(ratio.max()), "w_max_clipped": float(w.max()),
                            "ipw_pi": gain_curve_index(q, run["y"], run["tau"], w)["Pi"],
                            "probe_only_pi": gain_curve_index(q[run["probe"] == 1], run["y"][run["probe"] == 1], run["tau"][run["probe"] == 1])["Pi"],
                            "ipw_mean_hit_sd": float(sd)})
            ipw_scene[eps] = per
            pi_ipw = np.array([x["ipw_pi"] for x in per]); pi_ipw = pi_ipw[np.isfinite(pi_ipw)]
            e["ipw"] = {"eps": eps, "W_max_allowed": 1.0 / EPS0, "max_ratio_observed": float(max(x["w_max_raw"] for x in per)),
                        "max_ratio_bound_1_over_eps": 1.0 / eps, "ess_median": float(np.median([x["ess"] for x in per])),
                        "ess_min": float(min(x["ess"] for x in per)), "ess_max": float(max(x["ess"] for x in per)),
                        "ess_over_n_median": float(np.median([x["ess"] / x["n"] for x in per])),
                        "raw_ipw_pi": {"median": float(np.median(pi_ipw)), "mean": float(pi_ipw.mean()), "max": float(pi_ipw.max()), "n": int(len(pi_ipw))},
                        "pooled_probe_only_pi": gain_curve_index(p1[pr], y[pr], np.concatenate([r["runs"][eps]["tau"] for r in results])[pr])["Pi"]}
            for x in per:
                csv_rows.append({"kind": "scene_eps", **x})
        byeps[str(eps)] = e
    summ["by_eps"] = byeps
    for si, r in enumerate(results):
        for eps in EPS_ALL:
            s = r["runs"][eps]["summary"]
            csv_rows.append({"kind": "scene_run", "scene": r["scene"], "eps": eps, "J": s["J"], "poi": s["poi"], "mean_ttfi_s": s["mean_ttfi_s"]})
    # ---- labeling sources (5-fold cross-fitting over scenes)
    perm = np.random.default_rng(0).permutation(S)
    folds = np.zeros(S, int)
    for k, i in enumerate(perm):
        folds[i] = k % 5
    preds, yev, ntr = build_sources(results, folds, None)
    src = {}
    for k, p in preds.items():
        b = cal_block(p, yev)
        b["mean_train_labels_per_fold"] = ntr.get(k)
        b["mean_prediction"] = float(np.mean(p))
        src[k] = b
        csv_rows.append({"kind": "source", "source": k, **{kk: vv for kk, vv in b.items() if vv is not None}})
    summ["labeling_sources"] = {"eval_set": "held-out scenes' probe windows (eps 2 % and 5 %), 5-fold scene cross-fitting", "base_rate": float(yev.mean()),
                                "n_eval": int(len(yev)), "sources": src,
                                "aux_label_counts": {"positive": int(sum((r["aux"]["status"] == 0).sum() for r in results)),
                                                     "censored": int(sum((r["aux"]["status"] == 1).sum() for r in results)),
                                                     "lower_bound": int(sum((r["aux"]["status"] == 2).sum() for r in results)),
                                                     "lower_bound_resolved": int(sum(((r["aux"]["status"] == 2) & (r["aux"]["value"] == 1.0)).sum() for r in results))}}
    # ---- Theorem 1
    rng = np.random.default_rng(0)
    t1 = {}
    for eps in (0.02, 0.05):
        p0 = np.concatenate([r["runs"][eps]["p0"] for r in results]); y = np.concatenate([r["runs"][eps]["y"] for r in results])
        pr = np.concatenate([r["runs"][eps]["probe"] for r in results]) == 1
        t1[f"eps={eps}"] = {"rung1_probe_windows": t1_check(P1(p0)[pr], y[pr], rng), "rung0_probe_windows": t1_check(p0[pr], y[pr], rng)}
    p0 = np.concatenate([r["runs"][0.0]["p0"] for r in results]); y = np.concatenate([r["runs"][0.0]["y"] for r in results])
    t1["S8_on_policy_windows_eps0"] = {"rung1": t1_check(P1(p0), y, rng)}
    for k, v in t1.items():
        for kk, vv in v.items():
            for r_ in vv["by_m"]:
                csv_rows.append({"kind": "t1", "set": f"{k}/{kk}", **r_})
    summ["theorem1"] = {"statement_tested": "ECE_B <= sqrt(B ln(2B/delta) / (2m)) with prob >= 1 - delta (B = 10, delta = 0.05) for calibrated forecasts on m windows",
                        "checks": t1,
                        "holds_for_frozen_rung1_on_probe_windows": bool(all(t1[f"eps={e}"]["rung1_probe_windows"]["holds"] for e in (0.02, 0.05))),
                        "assumption_check_on_policy": t1["S8_on_policy_windows_eps0"]["rung1"]["holds"]}
    # ---- Theorem 2
    t2 = {"clauses": {}}
    allps = [x for e in (0.02, 0.05) for x in ipw_scene[e]]
    t2["clauses"]["a_max_ratio_le_1_over_eps"] = {"holds": bool(all(x["w_max_raw"] <= 1.0 / x["eps"] + 1e-9 for x in allps)),
                                                   "worst_ratio_x_eps": float(max(x["w_max_raw"] * x["eps"] for x in allps))}
    t2["clauses"]["b_ess_ge_sumw_over_Wmax"] = {"holds": bool(all(x["ess"] >= x["sum_w"] / (1.0 / EPS0) - 1e-9 and x["ess"] <= x["n"] + 1e-9 for x in allps))}
    rho_c, _ = spearmanr([x["ipw_mean_hit_sd"] for x in allps], [1.0 / np.sqrt(x["ess"]) for x in allps])
    t2["clauses"]["c_sd_tracks_inverse_sqrt_ess"] = {"spearman": float(rho_c), "threshold": 0.5, "holds": bool(rho_c >= 0.5), "n": len(allps)}
    d = {}
    for eps in (0.02, 0.05):
        diff = J[eps] - ((1 - eps) * J[0.0] + eps * J[1.0])
        se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        d[str(eps)] = {"mean_J_eps": float(J[eps].mean()), "linear_prediction": float(((1 - eps) * J[0.0] + eps * J[1.0]).mean()),
                       "mean_diff": float(diff.mean()), "se": se, "holds": bool(diff.mean() >= -2 * se)}
    t2["clauses"]["d_cost_no_worse_than_linear"] = {"by_eps": d, "J_pure_probe": float(J[1.0].mean()), "J_eps0": float(J[0.0].mean()),
                                                    "holds": bool(all(v["holds"] for v in d.values()))}
    t2["holds"] = bool(all(c["holds"] for c in t2["clauses"].values()))
    summ["theorem2"] = {"statement_tested": "clipped IPW: w <= 1/eps, ESS >= sum(w)/W_max, SD ~ 1/sqrt(ESS), and exploration cost no worse than linear in eps", **t2}
    # reproducibility: eps = 0 equals E1's S8_r1
    e1j = {r["scene"]: float(r["J"]) for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == "S8_r1"}
    common = [r["scene"] for r in results if r["scene"] in e1j]
    summ["reproduces_e1_S8_r1_at_eps0"] = {"n": len(common), "max_abs_diff_J": float(max((abs(e1j[r["scene"]] - r["runs"][0.0]["summary"]["J"]) for r in results if r["scene"] in e1j), default=float("nan")))}
    os.makedirs(out_dir, exist_ok=True)
    keys = []
    for r in csv_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out_dir, "e4_calibration.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=keys)
        w_.writeheader()
        w_.writerows(csv_rows)
    open(os.path.join(out_dir, "e4_summary.json"), "w").write(json.dumps(summ, indent=1, default=float) + "\n")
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
    if a.dry_run:
        scenes = splits.scenes_of(P3.SPLIT_DIR, "val", P3.ROOT)[: a.dry_run]
        minfo = {"dry_run": True}
    else:
        man = json.load(open(a.manifest))
        scenes = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
        e1.guard_paths(scenes, a.allow_test)
        for s in man["scenes"]:
            if splits.sha256_file(os.path.join(P3.ROOT, s["file"])) != s["sha256"]:
                raise SystemExit(f"manifest hash mismatch: {s['file']}")
        minfo = {"manifest_sha256": splits.sha256_file(a.manifest)}
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(scene_job, [(p, i) for i, p in enumerate(scenes)]))
    empty = [r["scene"] for r in res if r.get("empty")]
    res = [r for r in res if not r.get("empty")]
    summ = aggregate(res, a.out_dir, locks, minfo, empty)
    print(json.dumps({k: summ[k] for k in ("n_scenes", "reproduces_e1_S8_r1_at_eps0") if k in summ}, indent=1, default=float))


if __name__ == "__main__":
    main()

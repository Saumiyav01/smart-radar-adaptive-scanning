"""Phase 3 runner (train / validation scenes only; no test file is touched).

    python -m radar_replay.phase3 --out results/phase3.json
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import splits
from .actions import Channelization, RetuneCost
from .baselines import make_policy
from .fidelity import load_native_schedule
from .forecast import BandHistory, Forecaster, IsotonicCalibrator, TreeResidual, features, rung0
from .headroom import emitter_outcomes, make_env, paired_bootstrap_ci, summarize
from .logger import CENSORED, LOWER_BOUND, POSITIVE, ProbeMixture, nested_candidates, window_labels
from .predictability import gain_curve_index, pi_hat, pi_hat_ipw
from .calibration import ece_binned, ece_null_floor
from .s8 import S8Policy
from .world import StareWorld

RHO = 0.02                      # primary cell: 500 MHz, D1_native, rho = 0.02 s, K = 1
D1 = (0.05, 0.1)
CH = Channelization(500.0)
# (base policy, probe dose eps). eps = 1.0 is the pure balanced probe policy pi (reference for the IPW check).
CONFIGS = (("S0", 0.0), ("S0", 0.02), ("S0", 0.05), ("S2", 0.0), ("S0", 1.0))
EPS0 = 0.02
SCAN = "data/tsrd_raw/scan/train_scan/config_1.h5"
ROOT = "data/tsrd_raw"
SPLIT_DIR = "data/splits"


class _Recorder:
    uses_ground_truth = False

    def __init__(self, inner, nb, D, scene_i, cfg_i, out):
        self.inner, self.nb, self.D, self.si, self.ci, self.out = inner, nb, D, scene_i, cfg_i, out
        self.h = BandHistory(nb)
        self.pend = None
        self.aux = {POSITIVE: 0, CENSORED: 0, LOWER_BOUND: 0, "lower_bound_resolved": 0}

    def next_action(self, ctx):
        a = self.inner.next_action(ctx)
        if a is None:
            return None
        p0 = rung0(self.h, a.band, a.start_s, a.tau_s)
        x = features(self.h, a.band, a.start_s, a.tau_s, ctx.now_s, p0)
        self.pend = (a, p0, x, self.inner.info)
        return a

    def observe(self, obs):
        a, p0, x, info = self.pend
        n = len(obs.pdws)
        for lab in window_labels(obs.band, obs.start_s, obs.end_s, obs.pdws[:, 0],
                                 nested_candidates(obs.band, obs.start_s, obs.end_s - obs.start_s, self.D)):
            self.aux[lab["status"]] += 1
            self.aux["lower_bound_resolved"] += int(lab["status"] == LOWER_BOUND and lab["value"] == 1.0)
        self.out.append((self.si, self.ci, obs.band, obs.start_s, obs.end_s - obs.start_s, n, float(n > 0),
                         p0, info.mu, float(info.probe), x))
        self.h.update(obs)
        self.inner.observe(obs)


def collect_job(args):
    stare_path, scene_i, cfg_i = args
    base, eps = CONFIGS[cfg_i]
    sched = load_native_schedule(SCAN)
    world = StareWorld.from_h5(stare_path)
    env = make_env(world, sched, CH, RetuneCost(RHO, 0.0))
    seed = 1000 * scene_i + cfg_i
    mix = ProbeMixture(make_policy(base, CH, D1, sched, seed), eps, CH.n_bands, D1, seed)
    rows = []
    rec = _Recorder(mix, CH.n_bands, D1, scene_i, cfg_i, rows)
    env.run(rec)
    return rows, rec.aux


def to_arrays(rows):
    return {"scene": np.array([r[0] for r in rows]), "cfg": np.array([r[1] for r in rows]),
            "band": np.array([r[2] for r in rows]), "start": np.array([r[3] for r in rows]),
            "tau": np.array([r[4] for r in rows]), "n": np.array([r[5] for r in rows]),
            "y": np.array([r[6] for r in rows]), "p0": np.array([r[7] for r in rows]),
            "mu": np.array([r[8] for r in rows]), "probe": np.array([r[9] for r in rows]),
            "X": np.array([r[10] for r in rows])}


def sub(d, m):
    return {k: v[m] for k, v in d.items()}


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def scene_cluster_ci(d_scene: np.ndarray):
    return paired_bootstrap_ci(d_scene)


def per_scene_mean(d, vals):
    sc = np.unique(d["scene"])
    return sc, np.array([vals[d["scene"] == s].mean() for s in sc])


def fit_ladder(tr, scene_ids_train, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(scene_ids_train))
    ids = np.array(scene_ids_train)
    cal_ids = set(ids[order[: len(ids) // 2]].tolist())               # fold B: isotonic
    fit_ids = set(ids[order[len(ids) // 2:]].tolist())                # fold A: Rung-2 trees
    mB = np.isin(tr["scene"], list(cal_ids))
    mA = np.isin(tr["scene"], list(fit_ids))
    iso = IsotonicCalibrator().fit(tr["p0"][mB], tr["y"][mB])
    tree = TreeResidual(seed).fit(tr["X"][mA], iso(tr["p0"][mA]), tr["y"][mA])
    return iso, tree, sorted(cal_ids), sorted(fit_ids)


def rung_predictions(d, iso, tree):
    p0 = d["p0"]
    p1 = iso(p0)
    p2 = tree(d["X"], p1)
    return {0: p0, 1: p1, 2: p2}


def choose_rung(pairs: dict) -> int:
    """Lowest winning rung ships. A higher rung displaces a lower one only if its scene-level Brier reduction has
    a 95 % CI above 0. Rung 2 must beat both Rung 1 and Rung 0."""
    w = 0
    if pairs["0->1"]["excludes_zero_in_favor"]:
        w = 1
    if pairs["1->2"]["excludes_zero_in_favor"] and pairs["0->2"]["excludes_zero_in_favor"]:
        w = 2
    return w


def compare_rungs(d, iso, tree):
    P = rung_predictions(d, iso, tree)
    out = {"n_windows": int(len(d["y"])), "base_rate": float(d["y"].mean()), "rungs": {}, "pairs": {}}
    const = brier(np.full(len(d["y"]), d["y"].mean()), d["y"])
    out["brier_constant_base_rate"] = const
    for r in (0, 1, 2):
        sc, bs = per_scene_mean(d, (P[r] - d["y"]) ** 2)
        fl = ece_null_floor(P[r], n_mc=500, seed=r)
        out["rungs"][str(r)] = {"brier": brier(P[r], d["y"]), "brier_scene_mean": float(bs.mean()),
                                "ece": ece_binned(P[r], d["y"]), "ece_null_floor": fl["floor"]}
    for lo, hi in ((0, 1), (1, 2), (0, 2)):
        sc, a = per_scene_mean(d, (P[lo] - d["y"]) ** 2)
        _, b = per_scene_mean(d, (P[hi] - d["y"]) ** 2)
        m, l, u = scene_cluster_ci(a - b)          # positive = higher rung better
        out["pairs"][f"{lo}->{hi}"] = {"brier_reduction_mean": m, "ci95": [l, u], "excludes_zero_in_favor": bool(l > 0),
                                      "n_scenes": int(len(sc))}
    win = choose_rung(out["pairs"])
    out["winner_rung"] = win
    return out


# ------------------------------------------------------------------ Rung-2 ablation (diagnostic, not a ladder rung)
TIMING_COLS = (1, 8, 9, 10, 5)      # elapsed since last pulse, gap mean/std, has-gaps, gap count
PERSIST_COLS = (2, 3, 4, 6, 7)      # tau, rate, hit-rate EWMA, visits, staleness


def _tree_on(cols, Xtr, ytr, Xte, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05, min_samples_leaf=40,
                                       random_state=seed).fit(Xtr[:, cols], ytr.astype(int))
    return m.predict_proba(Xte[:, cols])[:, 1]


def rung2_ablation(D, tr_ids, va_ids, iso, tree, fit_ids):
    """Is Rung 2's gain about arrival *timing* or about band persistence (hit-rate)? Diagnostic only."""
    mA = np.isin(D["scene"], fit_ids)
    mva = np.isin(D["scene"], va_ids)
    A, V = sub(D, mA), sub(D, mva)
    cmp = {"full_rung2": tree(V["X"], iso(V["p0"])),
           "persistence_only_tree": _tree_on(PERSIST_COLS, A["X"], A["y"], V["X"]),
           "timing_only_tree": _tree_on(TIMING_COLS, A["X"], A["y"], V["X"]),
           "hit_ewma_raw": V["X"][:, 4],
           "rung1": iso(V["p0"])}
    out = {}
    for k, p in cmp.items():
        out[k] = {"brier": brier(p, V["y"]), "ece": ece_binned(p, V["y"])}
    sc, full = per_scene_mean(V, (cmp["full_rung2"] - V["y"]) ** 2)
    for k in ("persistence_only_tree", "timing_only_tree", "hit_ewma_raw", "rung1"):
        _, o = per_scene_mean(V, (cmp[k] - V["y"]) ** 2)
        m, lo, hi = paired_bootstrap_ci(o - full)          # positive = full Rung 2 better
        out[k]["full_rung2_brier_advantage"] = {"mean": m, "ci95": [lo, hi]}
    return out


# ------------------------------------------------------------------ predictability
def pi_by_config(d):
    res = {}
    n_arms = CH.n_bands * len(D1)
    for ci, (base, eps) in enumerate(CONFIGS):
        m = d["cfg"] == ci
        if not m.any():
            continue
        p, y, tau, mu = d["p_ship"][m], d["y"][m], d["tau"][m], d["mu"][m]
        res[f"{base}_eps{eps}"] = {"pi_hat": pi_hat(p, y, tau)["Pi"],
                                   "pi_hat_ipw": pi_hat_ipw(p, y, tau, mu, n_arms, EPS0)["Pi"] if eps > 0 else None,
                                   "n": int(m.sum())}
    return res


class _ObsCollector:
    uses_ground_truth = False

    def __init__(self, inner):
        self.inner, self.obs = inner, []

    def next_action(self, ctx):
        return self.inner.next_action(ctx)

    def observe(self, o):
        self.obs.append(o)
        self.inner.observe(o)


def pi_label(world: StareWorld, sched, fc: Forecaster) -> dict:
    """Validation-only: Pi over a full (band x start) grid at tau_min, outcomes from the complete capture."""
    tau = D1[0]
    env = make_env(world, sched, CH, RetuneCost(RHO, 0.0))
    col = _ObsCollector(make_policy("S0", CH, D1, sched))
    env.run(col)
    ncell = int(world.duration_s / tau)
    toa, freq = world._pdws[:, 0], world._pdws[:, 1]
    band = np.clip(np.floor(freq / CH.width_mhz).astype(int), 0, CH.n_bands - 1)
    cell = np.minimum((toa / tau).astype(int), ncell - 1)
    cnt = np.zeros((CH.n_bands, ncell))
    np.add.at(cnt, (band, cell), 1.0)
    h = BandHistory(CH.n_bands)
    k = 0
    P, Y = [], []
    for j in range(ncell):
        s = j * tau
        while k < len(col.obs) and col.obs[k].end_s <= s + 1e-12:
            h.update(col.obs[k]); k += 1
        p = fc.predict_many(h, [(b, s, tau) for b in range(CH.n_bands)], s)
        P.append(p); Y.append(cnt[:, j] > 0)
    P, Y = np.concatenate(P), np.concatenate(Y).astype(float)
    r = gain_curve_index(P, Y, np.full(len(P), tau))
    r["base_rate"] = float(Y.mean())
    return r


# ------------------------------------------------------------------ S8 evaluation
def s8_factory(fc, k=1, rho=RHO, sched=None):
    def f(world):
        env = make_env(world, sched, CH, RetuneCost(rho, 0.0), k)
        return env, S8Policy(CH.n_bands, D1, fc)
    return f


def retime(world: StareWorld, frac: float, seed: int) -> StareWorld:
    """Re-draw ToAs of a fraction of pulses uniformly in [0, T] (keeps band rates, destroys timing)."""
    rng = np.random.default_rng(seed)
    d = world._pdws.copy()
    m = rng.random(len(d)) < frac
    d[m, 0] = rng.uniform(0, world.duration_s, int(m.sum()))
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], world._labels[o], world.duration_s)


class _Probe(S8Policy):
    """S8 that also records how often its band equals two reference choices after the initial sweep:
    `rate`: argmax_b v_b * rate_b / (tau_min + rho)              (staleness-weighted raw pulse rate)
    `sat` : argmax_b v_b * (1 - exp(-rate_b tau_min)) / (tau_min + rho)   (what S8 reduces to with Rung 0 and
            uninformative timing)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agree_rate = self.agree_sat = self.total = 0

    def next_action(self, ctx):
        act = super().next_action(ctx)
        if act is not None and self.visited.all():
            t = self.D[0]
            den = np.array([t + ctx.retune(ctx.current_band, b) for b in range(self.nb)])
            v = np.array([self.h.staleness(b, ctx.now_s) for b in range(self.nb)])
            r = np.array([self.h.rate(b) for b in range(self.nb)])
            self.agree_rate += int(act.band == int(np.argmax(v * r / den)))
            self.agree_sat += int(act.band == int(np.argmax(v * (1 - np.exp(-r * t)) / den)))
            self.total += 1
        return act

    @property
    def agree(self):                      # kept for older callers: raw-rate agreement
        return self.agree_rate


def fallback_curve(world, sched, fc, fracs=(0.0, 0.25, 0.5, 0.75, 1.0), seed=0):
    out = {}
    for f in fracs:
        w = retime(world, f, seed) if f > 0 else world
        env = make_env(w, sched, CH, RetuneCost(RHO, 0.0))
        pol = _Probe(CH.n_bands, D1, fc)
        env.run(pol)
        n = max(pol.total, 1)
        out[str(f)] = {"rate": pol.agree_rate / n, "sat": pol.agree_sat / n}
    return out


def run_policy(world, sched, name, fc=None, rho=RHO):
    env = make_env(world, sched, CH, RetuneCost(rho, 0.0))
    pol = S8Policy(CH.n_bands, D1, fc) if name == "S8" else make_policy(name, CH, D1, sched, 0)
    env.run(pol)
    from .camping import camping_metrics
    return {**summarize(emitter_outcomes(env, world)), **camping_metrics(env.records, CH.n_bands)}


def _log(msg):
    import sys, time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def main():
    from .audit import leakage_audit

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase3.json")
    ap.add_argument("--models", default="results/phase3_models")
    ap.add_argument("--cache", default="data/phase3_rows.npz")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--resume", action="store_true", help="reuse stages already in --out")
    ap.add_argument("--redo", nargs="*", default=[], help="stage keys to recompute when resuming")
    a = ap.parse_args()
    assert splits.verify(SPLIT_DIR, ROOT) == [], "split manifests do not verify"
    train = splits.scenes_of(SPLIT_DIR, "train", ROOT)
    val = splits.scenes_of(SPLIT_DIR, "val", ROOT)
    assert all("train_stare" in p for p in train + val)
    scenes = train + val
    tr_ids, va_ids = list(range(len(train))), list(range(len(train), len(scenes)))
    out = {"cell": {"width_mhz": 500, "dwell_set": list(D1), "rho_s": RHO, "k": 1},
           "n_train_scenes": len(train), "n_val_scenes": len(val)}

    def save():
        open(a.out, "w").write(json.dumps(out, indent=1, default=float) + "\n")

    if a.resume and os.path.exists(a.out):
        out.update(json.load(open(a.out)))

    def todo(key):
        return key not in out or key in a.redo

    if os.path.exists(a.cache):
        z = np.load(a.cache, allow_pickle=False)
        D = {k: z[k] for k in z.files if k != "_aux"}
        aux = json.loads(str(z["_aux"]))
        _log("loaded cached logs")
    else:
        jobs = [(p, i, c) for i, p in enumerate(scenes) for c in range(len(CONFIGS))]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(collect_job, jobs))
        rows = [r for rr, _ in res for r in rr]
        aux = {k: int(sum(x[1][k] for x in res)) for k in res[0][1]}
        D = to_arrays(rows)
        os.makedirs(os.path.dirname(a.cache), exist_ok=True)
        np.savez(a.cache, _aux=json.dumps(aux), **D)
        _log(f"collected {len(rows)} executed-dwell rows")
    mtr, mva = np.isin(D["scene"], tr_ids), np.isin(D["scene"], va_ids)
    iso, tree, cal_ids, fit_ids = fit_ladder(sub(D, mtr), tr_ids)
    val_d = sub(D, mva)
    if todo("ladder_validation_all_configs"):
        cmp_all = compare_rungs(val_d, iso, tree)
        cmp_cfg = {f"{b}_eps{e}": compare_rungs(sub(val_d, val_d["cfg"] == ci), iso, tree)["rungs"]
                   for ci, (b, e) in enumerate(CONFIGS)}
        out.update({"rung1_calibration_scenes": cal_ids, "rung2_fit_scenes": fit_ids, "n_rows": int(len(D["y"])),
                    "aux_label_counts": aux, "ladder_validation_all_configs": cmp_all,
                    "ladder_validation_by_config": cmp_cfg, "shipped_rung": cmp_all["winner_rung"],
                    "rung2_ablation": rung2_ablation(D, tr_ids, va_ids, iso, tree, fit_ids)})
        save(); _log(f"ladder done; shipped rung {out['shipped_rung']}")
    win = out["shipped_rung"]
    fc = Forecaster(win, iso if win >= 1 else None, tree if win == 2 else None)
    os.makedirs(a.models, exist_ok=True)
    open(os.path.join(a.models, "isotonic_rung1.json"), "w").write(iso.to_json() + "\n")
    D["p_ship"] = rung_predictions(D, iso, tree)[win]

    sched = load_native_schedule(SCAN)
    val_worlds = [StareWorld.from_h5(p) for p in val]
    if todo("predictability"):
        pis = {"train": {}, "val": {}}
        for tag, ids in (("train", tr_ids), ("val", va_ids)):
            per = [pi_by_config(sub(D, D["scene"] == i)) for i in ids]
            for k in per[0]:
                for fld in ("pi_hat", "pi_hat_ipw"):
                    v = [x[k][fld] for x in per if x.get(k) and x[k][fld] is not None and np.isfinite(x[k][fld])]
                    if v:
                        m, lo, hi = paired_bootstrap_ci(np.array(v))
                        pis[tag].setdefault(k, {})[fld] = {"mean": m, "ci95": [lo, hi], "n_scenes": len(v)}
        ref = []
        for i in tr_ids + va_ids:                              # IPW consistency: eps=5 % IPW vs pure-pi reference
            pc = pi_by_config(sub(D, D["scene"] == i))
            a_, b_ = pc["S0_eps0.05"]["pi_hat_ipw"], pc["S0_eps1.0"]["pi_hat"]
            if a_ is not None and np.isfinite(a_) and np.isfinite(b_):
                ref.append((a_, b_, pc["S0_eps0.0"]["pi_hat"]))
        ref = np.array(ref)
        ipw_check = {"n_scenes": int(len(ref)), "mean_pi_ipw_eps5": float(ref[:, 0].mean()),
                     "mean_pi_pure_probe": float(ref[:, 1].mean()),
                     "mean_pi_native_schedule": float(np.nanmean(ref[:, 2])),
                     "mean_abs_diff_ipw_vs_pure_probe": float(np.mean(np.abs(ref[:, 0] - ref[:, 1])))}
        pil = [pi_label(w, sched, fc)["Pi"] for w in val_worlds]
        m, lo, hi = paired_bootstrap_ci(np.array([x for x in pil if np.isfinite(x)]))
        # Probe-only pooled estimator: probes are uniform over arms, so the index over probe windows alone
        # targets the same distribution as IPW, without the 3,600x weight range.
        def pooled(mask_cfg, ids, probe_only):
            m = np.isin(D["scene"], ids) & np.isin(D["cfg"], mask_cfg)
            if probe_only:
                m &= D["probe"] == 1
            r = gain_curve_index(D["p_ship"][m], D["y"][m], D["tau"][m])
            return {"Pi": r["Pi"], "n_windows": int(m.sum()), "hits": r["hits"]}
        probe_cfgs = [i for i, (_, e) in enumerate(CONFIGS) if 0 < e < 1.0]
        pure_cfg = [i for i, (_, e) in enumerate(CONFIGS) if e == 1.0]
        probe_only = {tag: {"probe_windows_eps2_5_pooled": pooled(probe_cfgs, ids, True),
                            "pure_probe_eps1_pooled": pooled(pure_cfg, ids, False),
                            "native_schedule_pooled": pooled([0], ids, False)}
                      for tag, ids in (("train", tr_ids), ("val", va_ids))}
        out["predictability"] = {"by_config": pis, "ipw_reference_check": ipw_check, "probe_only_pooled": probe_only,
                                 "pi_label_val": {"per_scene": pil, "mean": m, "ci95": [lo, hi]}}
        save(); _log("predictability done")

    if todo("leakage_audits"):
        audits = [leakage_audit(s8_factory(fc, 1, RHO, sched), w, CH) for w in val_worlds[:3]]
        audits += [leakage_audit(s8_factory(fc, 2, RHO, sched), val_worlds[0], CH)]
        out["leakage_audits"] = audits
        save(); _log(f"leakage audits: {[x['invariant'] for x in audits]}")

    if todo("s8_validation"):
        names = ("S0", "S1", "S3", "S4", "S5b_c", "S8")
        perf = {n: [run_policy(w, sched, n, fc) for w in val_worlds] for n in names}
        perf_s = {n: {k: float(np.mean([x[k] for x in v])) for k in ("poi", "mean_ttfi_s", "J", "top3_dwell_share", "band_entropy_norm")} for n, v in perf.items()}
        dJ = paired_bootstrap_ci(np.array([x["J"] - y["J"] for x, y in zip(perf["S8"], perf["S0"])]))
        out["s8_validation"] = {"mean_levels": perf_s, "dJ_S8_minus_S0": {"mean": dJ[0], "ci95": [dJ[1], dJ[2]]},
                                "per_scene_J": {n: [x["J"] for x in v] for n, v in perf.items()},
                                "per_scene_top3_dwell_share": {n: [x["top3_dwell_share"] for x in v] for n, v in perf.items()},
                                "note": "validation scenes, not confirmatory"}
        save(); _log("S8 validation performance done")

    if todo("fallback_agreement_with_rate_greedy_vs_fraction_retimed"):
        agg = lambda fb: {k: {r: float(np.mean([x[k][r] for x in fb])) for r in ("rate", "sat")} for k in fb[0]}
        fb0 = [fallback_curve(w, sched, Forecaster(0)) for w in val_worlds]               # Rung 0, all 10 scenes
        fbs = [fallback_curve(w, sched, fc) for w in val_worlds[:3]]                      # shipped rung, 3 scenes
        out["fallback_agreement_with_rate_greedy_vs_fraction_retimed"] = {
            "rung0_10_scenes": agg(fb0), f"shipped_rung{win}_3_scenes": agg(fbs)}
        save(); _log("fallback curve done")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

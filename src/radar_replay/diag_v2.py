"""Diagnostic v2 (branch `diagnostic-v2`, post-hoc; docs/diagnostic_v2_protocol.md).

    python -m radar_replay.diag_v2 --forecaster                   # part 1, E5 development seeds only
    python -m radar_replay.diag_v2 --calibrators --allow-test     # part 2
    python -m radar_replay.diag_v2 --dense-download               # part 3: fetch + manifest
    python -m radar_replay.diag_v2 --dense --allow-test           # part 3: run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from . import e1, e5
from . import phase3 as P3
from . import s8 as S8mod
from .actions import RetuneCost
from .baselines import make_policy
from .calibration import ece_binned
from .fidelity import load_native_schedule
from .forecast import BandHistory, IsotonicCalibrator, rung0
from .headroom import emitter_outcomes, make_env, summarize
from .logger import ProbeMixture
from .predictability import gain_curve_index
from .world import StareWorld

OUT = "results/diagnostic_v2"
DENSE_OUT = "results/dense_sanity"
CELLS = [(d, j) for d in (0.5, 1.0) for j in (0.0, 0.1)]
SEEDS = tuple(range(1000, 1012))
MODELS = ("a_rung0", "b_rung1", "c_dense_rung1", "d_phase_locked", "clairvoyant")
ISO_PATH = e1.ISO_PATH
TICK_MERGE_S = 0.02
PERIOD_GRID = np.arange(0.1, 1.0, 0.0002)
MIN_TICKS = 4


# ------------------------------------------------------------------ (d) phase-locked baseline
class PhaseLockedForecaster:
    """Period-estimating baseline, causal: uses only the receiver's intercepted pulses."""

    def __init__(self, n_bands: int):
        self.nb = n_bands
        self.ticks = [[] for _ in range(n_bands)]
        self.last_pulse = np.full(n_bands, -1e9)
        self.est = [None] * n_bands
        self.pred = [[0, 0] for _ in range(n_bands)]      # hits, n for windows predicted to hold a tick
        self.nopred = [[0, 0] for _ in range(n_bands)]
        self.n_pulses = np.zeros(n_bands)
        self.dwell_s = np.zeros(n_bands)
        self._pending = None

    @staticmethod
    def estimate(ticks):
        t = np.asarray(ticks, float)
        if len(t) < MIN_TICKS:
            return None
        ph = np.exp(2j * np.pi * t[None, :] / PERIOD_GRID[:, None])
        R = np.abs(ph.sum(axis=1)) / len(t)
        ok = np.flatnonzero(R >= R.max() - 0.02)
        runs = np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1)          # contiguous near-tie runs = distinct peaks
        last = runs[-1]
        i = last[int(np.argmax(R[last]))]                   # top of the largest-period peak (sub-harmonic peaks tie)
        fine = np.linspace(PERIOD_GRID[i] - 0.0005, PERIOD_GRID[i] + 0.0005, 101)
        Rf = np.abs(np.exp(2j * np.pi * t[None, :] / fine[:, None]).sum(axis=1)) / len(t)
        P = float(fine[int(np.argmax(Rf))])
        z = np.exp(2j * np.pi * t / P).sum() / len(t)
        phi = float((np.angle(z) / (2 * np.pi)) % 1.0 * P)
        sigma = float(np.sqrt(max(-2 * np.log(max(abs(z), 1e-9)), 0.0)) / (2 * np.pi) * P)
        return P, phi, sigma

    def predict(self, b, s, tau):
        est = self.est[b]
        rate = (self.n_pulses[b] + 0.5) / (self.dwell_s[b] + 1.0)
        if est is None:
            self._pending = (b, None)
            return float(1.0 - np.exp(-rate * tau))
        P, phi, sigma = est
        m = max(2 * sigma, 0.005)
        k0 = np.ceil((s - m - phi) / P)
        predicted = bool(phi + k0 * P <= s + tau + m)
        self._pending = (b, predicted)
        h, n = (self.pred if predicted else self.nopred)[b]
        return float((h + 1.0) / (n + 2.0))

    def update(self, obs):
        b = obs.band
        y = len(obs.pdws) > 0
        self.dwell_s[b] += obs.end_s - obs.start_s
        self.n_pulses[b] += len(obs.pdws)
        if self._pending is not None and self._pending[0] == b and self._pending[1] is not None:
            st = (self.pred if self._pending[1] else self.nopred)[b]
            st[0] += int(y)
            st[1] += 1
        self._pending = None
        new = False
        for t in obs.pdws[:, 0]:
            if t - self.last_pulse[b] > TICK_MERGE_S:
                self.ticks[b].append(float(t))
                new = True
            self.last_pulse[b] = t
        if new:
            self.est[b] = self.estimate(self.ticks[b])


# ------------------------------------------------------------------ (c) dense-history Rung 0
class DenseHistory:
    """Rung 0 / Rung 1 fed every true pulse of the band before the window start (diagnostic: uses ground truth)."""

    def __init__(self, world: StareWorld, ch=P3.CH):
        d = world._pdws
        band = np.clip(np.floor(d[:, 1] / ch.width_mhz).astype(int), 0, ch.n_bands - 1)
        self.toa = [d[band == b, 0] for b in range(ch.n_bands)]
        self.h = BandHistory(ch.n_bands)

    def p0(self, b, s, tau):
        t = self.toa[b]
        i = int(np.searchsorted(t, s, side="left"))             # pulses strictly before the window start
        h = self.h
        h.n_pulses[b], h.dwell_s[b] = i, s
        h.last_pulse[b] = t[i - 1] if i > 0 else np.nan
        h._sorted[b] = np.sort(np.diff(t[max(0, i - 2001):i])) if i > 1 else np.empty(0)
        return rung0(h, b, s, tau)


class DiagRecorder:
    uses_ground_truth = True

    def __init__(self, inner, world, nb, iso):
        self.inner, self.nb, self.iso = inner, nb, iso
        self.h = BandHistory(nb)
        self.pl = PhaseLockedForecaster(nb)
        self.dense = DenseHistory(world)
        self.rows, self.pend = [], None

    def next_action(self, ctx):
        a = self.inner.next_action(ctx)
        if a is None:
            return None
        p0 = rung0(self.h, a.band, a.start_s, a.tau_s)
        pc = self.dense.p0(a.band, a.start_s, a.tau_s)
        pd = self.pl.predict(a.band, a.start_s, a.tau_s)
        self.pend = (p0, pc, pd, a.tau_s)
        return a

    def observe(self, obs):
        p0, pc, pd, tau = self.pend
        y = float(len(obs.pdws) > 0)
        self.rows.append((y, tau, p0, float(self.iso(np.array([p0]))[0]), float(self.iso(np.array([pc]))[0]), pd))
        self.h.update(obs)
        self.pl.update(obs)
        self.inner.observe(obs)


def metrics(y, tau, p):
    y, tau, p = np.asarray(y), np.asarray(tau), np.asarray(p)
    return {"pi": gain_curve_index(p, y, tau)["Pi"], "brier": float(np.mean((p - y) ** 2)),
            "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")}


def forecaster_job(args):
    duty, jitter, seed = args
    sched = load_native_schedule(P3.SCAN)
    w = e5.make_world(duty, jitter, seed)
    iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
    env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
    mix = ProbeMixture(make_policy("S0", P3.CH, P3.D1, sched, 0), 1.0, P3.CH.n_bands, P3.D1, seed=seed)
    rec = DiagRecorder(mix, w, P3.CH.n_bands, iso)
    env.run(rec)
    a = np.array(rec.rows, float)
    y, tau = a[:, 0], a[:, 1]
    cols = {"a_rung0": a[:, 2], "b_rung1": a[:, 3], "c_dense_rung1": a[:, 4], "d_phase_locked": a[:, 5], "clairvoyant": y}
    return {"duty": duty, "jitter": jitter, "seed": seed, "y": y, "tau": tau, "p": cols,
            "per_world": {m: metrics(y, tau, p) for m, p in cols.items()}}


def run_forecaster(out_dir, workers):
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(d, j, s) for d, j in CELLS for s in SEEDS]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(forecaster_job, jobs))
    table, rows = {}, []
    for d, j in CELLS:
        rs = [r for r in res if r["duty"] == d and r["jitter"] == j]
        y, tau = np.concatenate([r["y"] for r in rs]), np.concatenate([r["tau"] for r in rs])
        cell = {"n_worlds": len(rs), "n_windows": int(len(y)), "hit_rate": float(y.mean()), "models": {}}
        for m in MODELS:
            p = np.concatenate([r["p"][m] for r in rs])
            met = metrics(y, tau, p)
            pw = [r["per_world"][m]["pi"] for r in rs]
            met["pi_median_over_worlds"] = float(np.nanmedian(pw))
            met["clears_premise_pooled"] = bool(met["pi"] >= 2.0)
            cell["models"][m] = met
            rows.append({"duty": d, "jitter": j, "model": m, **met, "hit_rate": cell["hit_rate"], "n_windows": cell["n_windows"]})
        table[f"duty={d},jitter={j}"] = cell
    with open(os.path.join(out_dir, "forecaster_diagnosis.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    out = {"seeds": [SEEDS[0], SEEDS[-1]], "note": "development seeds only; windows = pure-probe run, S0 base, rho = 0.02",
           "cells": table}
    open(os.path.join(out_dir, "forecaster_diagnosis.json"), "w").write(json.dumps(out, indent=1, default=float) + "\n")
    return out


# ------------------------------------------------------------------ part 2: calibrator sensitivity
CAL_FILES = {"frozen_rung1": ISO_PATH, **{k: f"results/e3_models/iso_{k}.json" for k in
                                           ("loco_w250", "loco_w500", "loco_w1000", "lodo_D1", "lodo_D2", "lodo_D3")}}


def reliability(p, y, bins=10):
    b = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    return [{"bin": k, "n": int((b == k).sum()), "mean_pred": float(np.mean(np.asarray(p)[b == k])) if (b == k).any() else None,
             "mean_obs": float(np.mean(np.asarray(y)[b == k])) if (b == k).any() else None} for k in range(bins)]


def s8_calibrator_job(args):
    path, cal_name = args
    sched = load_native_schedule(P3.SCAN)
    w = StareWorld.from_h5(path)
    if len(w) == 0:
        return {"scene": os.path.basename(path), "empty": True}
    from .forecast import Forecaster
    fc = Forecaster(1, IsotonicCalibrator.from_json(open(CAL_FILES[cal_name]).read()))
    env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
    env.run(S8mod.frozen_s8(P3.CH.n_bands, P3.D1, fc))
    return {"scene": os.path.basename(path), "cal": cal_name, "J": summarize(emitter_outcomes(env, w))["J"]}


def run_calibrators(out_dir, workers, allow_test):
    os.makedirs(out_dir, exist_ok=True)
    z = np.load("data/phase3_rows.npz", allow_pickle=False)
    n_train = 21
    m = z["scene"] >= n_train                                  # the 10 validation scenes
    p0, y = z["p0"][m], z["y"][m]
    grid = np.linspace(0, 1, 101)
    cals = {k: IsotonicCalibrator.from_json(open(f).read()) for k, f in CAL_FILES.items()}
    ev = {"n_windows": int(len(y)), "base_rate": float(y.mean()),
          "uncalibrated_rung0": {"brier": float(np.mean((p0 - y) ** 2)), "ece": ece_binned(p0, y), "reliability": reliability(p0, y),
                                 "pred_hist_20bins": np.histogram(p0, bins=20, range=(0, 1))[0].tolist()}, "calibrators": {}}
    for k, c in cals.items():
        p = c(p0)
        ev["calibrators"][k] = {"brier": float(np.mean((p - y) ** 2)), "ece": ece_binned(p, y), "reliability": reliability(p, y),
                                "pred_hist_20bins": np.histogram(p, bins=20, range=(0, 1))[0].tolist(), "n_knots": int(len(c.x)),
                                "map_on_grid": c(grid).tolist(), "mean_pred": float(p.mean()), "pred_sd": float(p.std())}
    man = json.load(open("results/e1_test_manifest.json"))
    scenes = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
    e1.guard_paths(scenes, allow_test)
    e1.check_locks()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(s8_calibrator_job, [(p, k) for k in CAL_FILES for p in scenes]))
    e1j = {r["scene"]: float(r["J"]) for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == "S0"}
    e1s8 = {r["scene"]: float(r["J"]) for r in csv.DictReader(open("results/e1_headline.csv")) if r["policy"] == "S8_r1"}
    rows = []
    for k in CAL_FILES:
        J = {r["scene"]: r["J"] for r in res if not r.get("empty") and r["cal"] == k}
        sc = sorted(set(J) & set(e1j))
        d = np.array([J[s] - e1j[s] for s in sc])
        ev["calibrators"][k]["S8_minus_S0_J"] = e1.ci_of(d)
        ev["calibrators"][k]["mean_J_S8"] = float(np.mean([J[s] for s in sc]))
        ev["calibrators"][k]["n_scenes"] = len(sc)
        rows.append({"calibrator": k, "n_knots": ev["calibrators"][k]["n_knots"], "brier": ev["calibrators"][k]["brier"], "ece": ev["calibrators"][k]["ece"],
                     "mean_pred": ev["calibrators"][k]["mean_pred"], "pred_sd": ev["calibrators"][k]["pred_sd"], "mean_J_S8": ev["calibrators"][k]["mean_J_S8"],
                     "dJ_vs_S0": ev["calibrators"][k]["S8_minus_S0_J"]["mean"], "dJ_lo": ev["calibrators"][k]["S8_minus_S0_J"]["ci95"][0],
                     "dJ_hi": ev["calibrators"][k]["S8_minus_S0_J"]["ci95"][1]})
    J0 = {r["scene"]: r["J"] for r in res if not r.get("empty") and r["cal"] == "frozen_rung1"}
    ev["frozen_reproduces_e1_S8"] = {"max_abs_diff_J": float(max(abs(J0[s] - e1s8[s]) for s in J0 if s in e1s8))}
    ev["note"] = ("Brier/ECE/reliability on the 10 validation scenes' executed windows (data/phase3_rows.npz); S8 - S0 on the 29 E1 test scenes with each "
                  "calibrator in place of the frozen artifact, nothing else changed. Post-hoc diagnostic, not a selection step.")
    with open(os.path.join(out_dir, "calibrator_sensitivity.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    open(os.path.join(out_dir, "calibrator_sensitivity.json"), "w").write(json.dumps(ev, indent=1, default=float) + "\n")
    return ev


# ------------------------------------------------------------------ part 3: dense scenes
def _child(path, policy):
    sched = load_native_schedule(P3.SCAN)
    t0 = time.time()
    w = StareWorld.from_h5(path)
    load_s = time.time() - t0
    t1 = time.time()
    if policy == "pi":
        iso = IsotonicCalibrator.from_json(open(ISO_PATH).read())
        env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
        rows = []
        env.run(P3._Recorder(ProbeMixture(make_policy("S0", P3.CH, P3.D1, sched, 0), 1.0, P3.CH.n_bands, P3.D1, seed=0), P3.CH.n_bands, P3.D1, 0, 0, rows))
        d = P3.to_arrays(rows)
        res = {"pi_rung1": gain_curve_index(iso(d["p0"]), d["y"], d["tau"])["Pi"], "hit_rate": float(d["y"].mean()), "n_windows": int(len(d["y"]))}
    else:
        env = make_env(w, sched, P3.CH, RetuneCost(P3.RHO, 0.0))
        if policy == "S8":
            from .forecast import Forecaster
            pol = S8mod.frozen_s8(P3.CH.n_bands, P3.D1, Forecaster(1, IsotonicCalibrator.from_json(open(ISO_PATH).read())))
        else:
            pol = make_policy(policy, P3.CH, P3.D1, sched, 0)
        env.run(pol)
        s = summarize(emitter_outcomes(env, w))
        res = {"J": s["J"], "poi": s["poi"], "mean_ttfi_s": s["mean_ttfi_s"], "n_emitters": s["n_emitters"]}
    res.update({"n_pulses": len(w), "pulse_density_pps": len(w) / w.duration_s, "load_s": load_s, "run_s": time.time() - t1})
    return res


def run_child_measured(path, policy):
    import psutil
    p = subprocess.Popen([sys.executable, "-m", "radar_replay.diag_v2", "--child", path, policy], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         env={**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"})
    peak, ps = [0], psutil.Process(p.pid)
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], ps.memory_info().rss)
            except Exception:
                break
            time.sleep(0.05)
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.time()
    out, _ = p.communicate()
    stop.set()
    th.join()
    res = json.loads(out.strip().splitlines()[-1])
    res.update({"wall_s": time.time() - t0, "peak_rss_mib": peak[0] / 2**20})
    return res


def dense_download(out_dir):
    import re
    import hashlib
    from huggingface_hub import HfApi, hf_hub_download
    rev = "112dd8866f5dff5b015438c26227f7fe152e54d1"
    repo = "alan-turing-institute/turing-synthetic-radar-dataset"
    info = HfApi().dataset_info(repo, revision=rev, files_metadata=True)
    pool = sorted((s.rfilename, s.size / 2**20) for s in info.siblings if re.fullmatch(r"stare/test_stare/config_\d+\.h5", s.rfilename) and s.size > 30 * 2**20)
    rng = np.random.default_rng(0)
    strata = [((30, 60), 1), ((60, 100), 1), ((100, 140), 2), ((140, 225), 1)]
    chosen = []
    for (lo, hi), n in strata:
        cand = [x for x in pool if lo < x[1] <= hi]
        chosen += [cand[i] for i in sorted(rng.choice(len(cand), n, replace=False).tolist())]
    total = sum(s for _, s in chosen)
    os.makedirs(out_dir, exist_ok=True)
    man = {"revision": rev, "pool_size_above_30MiB": len(pool), "total_mib": total, "scenes": []}
    if total > 700:
        man["status"] = "metadata only: sampled files exceed the 700 MiB budget"
        man["scenes"] = [{"file": f, "mib": s} for f, s in chosen]
    else:
        for f, s in chosen:
            p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir="data/tsrd_raw")
            man["scenes"].append({"file": f, "mib": s, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()})
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    return man


def run_dense(out_dir, allow_test):
    man = json.load(open(os.path.join(out_dir, "manifest.json")))
    paths = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
    e1.guard_paths(paths, allow_test)
    e1.check_locks()
    rows = []
    for s, p in zip(man["scenes"], paths):
        pi = run_child_measured(p, "pi")
        for pol in ("S0", "S5c_c", "S8"):
            r = run_child_measured(p, pol)
            rows.append({"scene": os.path.basename(p), "file_mib": s["mib"], "policy": pol, "pi_rung1_pure_probe": pi["pi_rung1"], "pi_hit_rate": pi["hit_rate"], **r})
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out_dir, "dense_sanity.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=keys)
        w_.writeheader()
        w_.writerows(rows)
    open(os.path.join(out_dir, "dense_sanity.json"), "w").write(json.dumps({"rows": rows, "note": "exploratory, not in the pre-registered sample; zero retuning"}, indent=1, default=float) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecaster", action="store_true")
    ap.add_argument("--calibrators", action="store_true")
    ap.add_argument("--dense-download", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--child", nargs=2, metavar=("PATH", "POLICY"))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.child:
        print(json.dumps(_child(*a.child)))
    if a.forecaster:
        run_forecaster(OUT, a.workers)
    if a.calibrators:
        run_calibrators(OUT, a.workers, a.allow_test)
    if a.dense_download:
        print(json.dumps(dense_download(DENSE_OUT), indent=1))
    if a.dense:
        run_dense(DENSE_OUT, a.allow_test)


if __name__ == "__main__":
    main()

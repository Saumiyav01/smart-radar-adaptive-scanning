"""Dense-scene evaluation (docs/dense_amendment.md): n = 20 `test_stare` scenes above 30 MiB, S0 / S5c / locked S8 v2.

    python -m radar_replay.dense_eval --select          # metadata only: writes results/dense_eval/selection.json
    python -m radar_replay.dense_eval --download        # downloads exactly the selected files, writes sha256 manifest
    python -m radar_replay.dense_eval --run --allow-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re

import numpy as np

from . import e1
from . import phase3 as P3
from . import diag_v2 as DV

OUT = "results/dense_eval"
REV = "112dd8866f5dff5b015438c26227f7fe152e54d1"
REPO = "alan-turing-institute/turing-synthetic-radar-dataset"
SEED = 20260101
STRATA = ((30, 60), (60, 100), (100, 140), (140, 225))
PER_STRATUM = 5
BUDGET_MIB = 3072
EXCLUDED = ("config_64.h5", "config_248.h5", "config_156.h5", "config_229.h5", "config_107.h5")   # the earlier 5-scene sanity check
POLICIES = ("S0", "S5c_c", "S8")


def select() -> dict:
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
    pool = sorted((s.rfilename, s.size) for s in info.siblings
                  if re.fullmatch(r"stare/test_stare/config_\d+\.h5", s.rfilename) and s.size > 30 * 2**20)
    n_pool = len(pool)
    pool = [x for x in pool if os.path.basename(x[0]) not in EXCLUDED]
    rng = np.random.default_rng(SEED)
    chosen = []
    for lo, hi in STRATA:
        cand = [x for x in pool if lo * 2**20 < x[1] <= hi * 2**20]
        idx = sorted(rng.choice(len(cand), PER_STRATUM, replace=False).tolist())
        chosen += [{"file": cand[i][0], "bytes": cand[i][1], "mib": cand[i][1] / 2**20, "stratum": f"({lo},{hi}] MiB"} for i in idx]
    total = sum(c["mib"] for c in chosen)
    res = {"revision": REV, "seed": SEED, "pool_above_30MiB": n_pool, "pool_after_exclusions": len(pool), "excluded": list(EXCLUDED),
           "strata_MiB": [list(s) for s in STRATA], "per_stratum": PER_STRATUM, "total_mib": total, "budget_mib": BUDGET_MIB,
           "within_budget": total <= BUDGET_MIB, "scenes": chosen}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
    return res


def download() -> dict:
    from huggingface_hub import hf_hub_download
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    if not sel["within_budget"]:
        raise SystemExit("selected files exceed the declared disk budget; see docs/dense_amendment.md")
    for s in sel["scenes"]:
        p = hf_hub_download(REPO, s["file"], repo_type="dataset", revision=REV, local_dir="data/tsrd_raw")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        s["sha256"] = h.hexdigest()
        json.dump(sel, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    return sel


def run(allow_test: bool) -> None:
    man = json.load(open(os.path.join(OUT, "manifest.json")))
    paths = [os.path.join(P3.ROOT, s["file"]) for s in man["scenes"]]
    e1.guard_paths(paths, allow_test)
    locks = e1.check_locks()
    rows = []
    for s, p in zip(man["scenes"], paths):
        pi = DV.run_child_measured(p, "pi")
        for pol in POLICIES:
            r = DV.run_child_measured(p, pol)
            rows.append({"scene": os.path.basename(p), "file_mib": s["mib"], "stratum": s["stratum"], "policy": pol,
                         "pi_rung1_pure_probe": pi["pi_rung1"], "pi_hit_rate": pi["hit_rate"], **r})
        print(os.path.basename(p), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, "dense_headline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, locks, man)


def _col(rows, pol, key):
    return np.array([float(r[key]) for r in rows if r["policy"] == pol], float)


def summarize(rows, locks, man) -> dict:
    out = {"n_scenes": len({r["scene"] for r in rows}), "locks": locks, "revision": man["revision"], "seed": man["seed"],
           "n_boot": e1.N_BOOT, "policies": {}, "paired": {}}
    for pol in POLICIES:
        out["policies"][pol] = {k: e1.ci_of(_col(rows, pol, k)) for k in
                                ("J", "poi", "mean_ttfi_s", "n_emitters", "pulse_density_pps", "run_s", "wall_s", "peak_rss_mib")}
    s0 = {r["scene"]: r for r in rows if r["policy"] == "S0"}
    pi = np.array([float(r["pi_rung1_pure_probe"]) for r in s0.values()])
    out["pi_hat_rung1_pure_probe"] = e1.ci_of(pi)
    out["pi_hat_rung1_pure_probe"]["n_scenes_pi_ge_2"] = int((pi >= 2).sum())
    for pol in ("S5c_c", "S8"):
        for m in ("J", "poi", "mean_ttfi_s"):
            d = _col(rows, pol, m) - _col(rows, "S0", m)
            out["paired"][f"{pol}_minus_S0_{m}"] = {**e1.ci_of(d), "p_raw_boot": e1.boot_p(d), "n_scenes_positive": int((d > 0).sum())}
    d = _col(rows, "S8", "J") - _col(rows, "S0", "J")
    out["K2_rule_dense"] = {"statement": "S8 does not beat S0 if the lower 95% CI bound of J(S8) - J(S0) is not above 0",
                            "lower_ci": out["paired"]["S8_minus_S0_J"]["ci95"][0], "met": bool(out["paired"]["S8_minus_S0_J"]["ci95"][0] <= 0)}
    out["note"] = "secondary, post-hoc extension of the pre-registered evaluation (docs/dense_amendment.md); zero retuning"
    json.dump(out, open(os.path.join(OUT, "dense_summary.json"), "w"), indent=1, default=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args()
    if a.select:
        print(json.dumps(select(), indent=1))
    if a.download:
        download()
    if a.run:
        run(a.allow_test)
    if a.summarize_only:
        rows = list(csv.DictReader(open(os.path.join(OUT, "dense_headline.csv"))))
        summarize(rows, e1.check_locks(), json.load(open(os.path.join(OUT, "manifest.json"))))


if __name__ == "__main__":
    main()

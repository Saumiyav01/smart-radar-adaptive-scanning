"""Frozen, hash-verified data splits (train_stare only; no test file is ever listed here).

    python -m radar_replay.splits --scenes results/scene_list.json --root data/tsrd_raw --out data/splits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

SEED = 0
N_VAL = 10
CHANNELIZATIONS_MHZ = (250.0, 500.0, 1000.0)
# Paper-defined admissible dwell sets (seconds). D1 is the native TSRD set.
DWELL_SETS = {"D1_native": (0.05, 0.1), "D2_short": (0.025, 0.05), "D3_long": (0.1, 0.2)}
RHOS_S = (0.0, 0.005, 0.02, 0.05)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _write(path: str, obj) -> str:
    data = _dump(obj)
    with open(path, "wb") as f:       # binary: no newline translation, hash is stable
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def build(scene_list_path: str, data_root: str) -> dict:
    sl = json.load(open(scene_list_path))
    files = sorted(s["file"] for s in sl["scenes"])
    assert all("test" not in f and "/train_stare/" in f for f in files), "only train_stare scenes allowed"
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(files))
    val_idx = set(order[:N_VAL].tolist())
    scenes = []
    for i, f in enumerate(files):
        p = os.path.join(data_root, f)
        scenes.append({"file": f, "split": "val" if i in val_idx else "train",
                       "sha256": sha256_file(p) if os.path.exists(p) else None})
    train = [s["file"] for s in scenes if s["split"] == "train"]
    val = [s["file"] for s in scenes if s["split"] == "val"]
    base = {"dataset_revision": sl["revision"], "seed": SEED}
    scene_split = {**base, "n_train": len(train), "n_val": len(val), "scenes": scenes,
                   "note": "random partition of the 31 train_stare scenes; val scenes are held out from all "
                           "tuning; no test file is referenced"}
    loco = {**base, "kind": "leave-one-channelization-out", "widths_mhz": list(CHANNELIZATIONS_MHZ),
            "folds": [{"held_out_width_mhz": w,
                       "fit_widths_mhz": [x for x in CHANNELIZATIONS_MHZ if x != w],
                       "fit_scenes": train, "eval_scenes": val} for w in CHANNELIZATIONS_MHZ]}
    lodo = {**base, "kind": "leave-one-dwell-set-out",
            "dwell_sets_s": {k: list(v) for k, v in DWELL_SETS.items()},
            "folds": [{"held_out_dwell_set": k,
                       "fit_dwell_sets": [x for x in DWELL_SETS if x != k],
                       "fit_scenes": train, "eval_scenes": val} for k in DWELL_SETS]}
    grid = {**base, "kind": "evaluation grid", "widths_mhz": list(CHANNELIZATIONS_MHZ),
            "dwell_sets_s": {k: list(v) for k, v in DWELL_SETS.items()}, "rho_s": list(RHOS_S)}
    return {"scene_split.json": scene_split, "loco_channelization.json": loco,
            "lodo_dwell_set.json": lodo, "design_grid.json": grid}


def write_all(manifests: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    index = {name: _write(os.path.join(out_dir, name), body) for name, body in sorted(manifests.items())}
    idx = {"sha256_of_manifest_files": index}
    index_hash = _write(os.path.join(out_dir, "SPLITS_INDEX.json"), idx)
    return {"index": index, "index_sha256": index_hash}


def verify(out_dir: str, data_root: str | None = None) -> list:
    """Return a list of problems (empty = all hashes match)."""
    problems = []
    idx = json.load(open(os.path.join(out_dir, "SPLITS_INDEX.json")))["sha256_of_manifest_files"]
    for name, h in idx.items():
        if sha256_file(os.path.join(out_dir, name)) != h:
            problems.append(f"manifest hash mismatch: {name}")
    if data_root:
        for s in json.load(open(os.path.join(out_dir, "scene_split.json")))["scenes"]:
            p = os.path.join(data_root, s["file"])
            if s["sha256"] and os.path.exists(p) and sha256_file(p) != s["sha256"]:
                problems.append(f"scene file hash mismatch: {s['file']}")
    return problems


def scenes_of(out_dir: str, split: str, data_root: str = "") -> list:
    sp = json.load(open(os.path.join(out_dir, "scene_split.json")))
    return [os.path.join(data_root, s["file"]) for s in sp["scenes"] if s["split"] == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="results/scene_list.json")
    ap.add_argument("--root", default="data/tsrd_raw")
    ap.add_argument("--out", default="data/splits")
    a = ap.parse_args()
    res = write_all(build(a.scenes, a.root), a.out)
    print(json.dumps(res, indent=1))
    print("verify:", verify(a.out, a.root) or "ok")


if __name__ == "__main__":
    main()

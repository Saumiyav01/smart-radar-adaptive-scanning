"""Select and download the fixed E1 test sample (docs/e1_protocol.md). Run only after the protocol is committed.

Pool: stare/test_stare/config_*.h5 of at most 30 MiB at the pinned revision; sample 30 with default_rng(0)
over the name-sorted pool. Writes results/e1_test_manifest.json (names, sizes, SHA-256).
"""
import hashlib
import json
import os
import re

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "alan-turing-institute/turing-synthetic-radar-dataset"
REV = "112dd8866f5dff5b015438c26227f7fe152e54d1"
N, CAP_MIB, SEED = 30, 30.0, 0

info = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
pool = sorted((s.rfilename, s.size) for s in info.siblings
              if re.fullmatch(r"stare/test_stare/config_\d+\.h5", s.rfilename) and s.size <= CAP_MIB * 2**20)
assert pool and all("/test_stare/" in f for f, _ in pool)
rng = np.random.default_rng(SEED)
pick = sorted(rng.choice(len(pool), min(N, len(pool)), replace=False).tolist())
chosen = [pool[i] for i in pick]
scenes = []
for f, size in chosen:
    p = hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir="data/tsrd_raw")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    scenes.append({"file": f, "bytes": size, "sha256": h})
man = {"revision": REV, "seed": SEED, "cap_mib": CAP_MIB, "pool_size": len(pool), "n_scenes": len(scenes), "scenes": scenes}
json.dump(man, open("results/e1_test_manifest.json", "w"), indent=1)
print("pool", len(pool), "downloaded", len(scenes), "MiB", round(sum(s["bytes"] for s in scenes) / 2**20, 1))

"""Select 30 train_stare scenes (<= 30 MiB, seeded, excluding config_1) and download them.

Only train_stare files are ever listed or fetched. Writes results/scene_list.json.
"""
import json
import os
import re

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "alan-turing-institute/turing-synthetic-radar-dataset"
REV = "112dd8866f5dff5b015438c26227f7fe152e54d1"
SEED, N, CAP_MIB = 0, 30, 30.0

info = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
pool = sorted((s.rfilename, s.size) for s in info.siblings
              if re.fullmatch(r"stare/train_stare/config_\d+\.h5", s.rfilename)
              and s.size <= CAP_MIB * 2**20 and s.rfilename != "stare/train_stare/config_1.h5")
assert all("test" not in f for f, _ in pool)
rng = np.random.default_rng(SEED)
pick = sorted(rng.choice(len(pool), N, replace=False).tolist())
chosen = [pool[i] for i in pick]
files = ["stare/train_stare/config_1.h5"] + [f for f, _ in chosen]
out = {"revision": REV, "seed": SEED, "cap_mib": CAP_MIB, "pool_size": len(pool),
       "scenes": [{"file": f, "mib": round(dict(pool).get(f, 23.8 * 2**20) / 2**20, 1)} for f in files]}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/scene_list.json", "w"), indent=1)
print("pool", len(pool), "chosen", len(chosen), "total MiB", round(sum(s for _, s in chosen) / 2**20, 1))
for f in files:
    hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir="data/tsrd_raw")
print("done")

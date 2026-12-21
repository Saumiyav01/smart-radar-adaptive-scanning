"""Post-hoc, exploratory (NOT in docs/e2_protocol.md): paired arm contrasts from results/e2_shuffle.csv."""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from radar_replay.headroom import paired_bootstrap_ci

rows = list(csv.DictReader(open("results/e2_shuffle.csv")))
out = {"note": "post-hoc and exploratory; the pre-declared analysis is results/e2_summary.json"}
for label, keep in (("primary_21", lambda r: r["in_primary"] == "True"), ("all_31", lambda r: True)):
    sc = {}
    for r in rows:
        if keep(r):
            sc.setdefault(r["scene"], {}).setdefault(r["arm"], []).append(float(r["dJ"]))
    m = {s: {a: np.mean(v) for a, v in d.items()} for s, d in sc.items()}
    res = {}
    for a, b in (("true", "shuffle"), ("true", "poisson"), ("shuffle", "poisson")):
        d = np.array([m[s][a] - m[s][b] for s in m])
        mean, lo, hi = paired_bootstrap_ci(d)
        res[f"dJ_{a}_minus_{b}"] = {"mean": mean, "ci95": [lo, hi], "n_scenes": int(len(d)),
                                    "scenes_where_first_is_larger": int((d > 0).sum())}
    out[label] = res
json.dump(out, open("results/e2_exploratory.json", "w"), indent=1)
print(json.dumps(out, indent=1))

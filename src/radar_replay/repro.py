"""Hash-lock verification and figure regeneration. Neither needs raw TSRD .h5 files."""
from __future__ import annotations

import json
import os

from . import splits


def _sha(p):
    return splits.sha256_file(p)


def check_hashes(root: str = ".") -> list:
    """Return [(name, ok, detail)]. All must be ok."""
    j = lambda *p: os.path.join(root, *p)
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    prereg_txt = open(j("docs", "preregistration.md"), encoding="utf-8").read()
    amend_txt = open(j("docs", "preregistration_amendment_s8.md"), encoding="utf-8").read()
    for md, sh in (("preregistration.md", "preregistration.sha256"), ("preregistration_amendment_s8.md", "preregistration_amendment_s8.sha256")):
        h, rec = _sha(j("docs", md)), open(j("docs", sh)).read().split()[0]
        add(f"docs/{md} matches docs/{sh}", h == rec, h[:16])
        add(f"docs/{md} is LF-only (byte-exact)", b"\r" not in open(j("docs", md), "rb").read())
    man = _sha(j("results", "e1_test_manifest.json"))
    for f, key in (("e1_summary.json", lambda d: d["manifest"]["manifest_sha256"]), ("e3_summary.json", lambda d: d["manifest"]["manifest_sha256"]),
                   ("e4_summary.json", lambda d: d["manifest"]["manifest_sha256"]), ("d1_summary.json", lambda d: d["manifest_sha256"])):
        add(f"results/e1_test_manifest.json matches results/{f}", man == key(json.load(open(j("results", f)))), man[:16])
    idx = _sha(j("data", "splits", "SPLITS_INDEX.json"))
    add("data/splits/SPLITS_INDEX.json is quoted in the pre-registration", idx in prereg_txt, idx[:16])
    problems = splits.verify(j("data", "splits"))
    add("data/splits manifests match SPLITS_INDEX.json", not problems, "; ".join(problems))
    iso = _sha(j("results", "phase3_models", "isotonic_rung1.json"))
    add("Rung 1 isotonic artifact is quoted in the amendment", iso in amend_txt, iso[:16])
    return out


def regenerate_figures(root: str = ".", out_dir: str = "figures"):
    from . import figures
    return figures.regenerate(os.path.join(root, "results"), os.path.join(root, out_dir))

#!/usr/bin/env python
"""Verify the SHA-256 locks and regenerate the figures and the paper-numbers sheet.

    python reproduce_all.py --check-hashes --regenerate-figures

Uses only files tracked in the repository (results/*.json, data/splits/, docs/); no raw TSRD .h5 downloads are needed.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-hashes", action="store_true", help="verify every SHA-256 lock")
    ap.add_argument("--regenerate-figures", action="store_true", help="rebuild figures/*.pdf and figures/*.png from results/")
    ap.add_argument("--paper-numbers", action="store_true", help="rebuild results/paper_numbers.md from results/")
    ap.add_argument("--fig-dir", default="figures")
    a = ap.parse_args()
    if not (a.check_hashes or a.regenerate_figures or a.paper_numbers):
        ap.print_help()
        return 2
    status = 0
    if a.check_hashes:
        from radar_replay import repro
        res = repro.check_hashes(ROOT)
        for name, ok, detail in res:
            print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail and ok else ""))
        bad = [r for r in res if not r[1]]
        print(f"hash locks: {len(res) - len(bad)}/{len(res)} verified")
        status |= 1 if bad else 0
    if a.regenerate_figures:
        from radar_replay import repro
        files = repro.regenerate_figures(ROOT, a.fig_dir)
        print("figures written:", *[os.path.relpath(f, ROOT) for f in files], sep="\n  ")
    if a.paper_numbers:
        from radar_replay import paper_numbers
        print("wrote", paper_numbers.write("results", ROOT))
    return status


if __name__ == "__main__":
    sys.exit(main())

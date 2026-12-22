"""The headline numbers quoted in README.md must equal the committed result files (no raw data needed)."""
import json
import os
import re

import pytest

README = open("README.md", encoding="utf-8").read()


def _j(path):
    return json.load(open(path, encoding="utf-8"))


def _ci(d, n=3, signed=False):
    f = f"{{:+.{n}f}}" if signed else f"{{:.{n}f}}"
    return f"{f.format(d['mean'])} [{f.format(d['ci95'][0])}, {f.format(d['ci95'][1])}]"


def test_headline_table_matches_e1_summary():
    e1 = _j("results/e1_summary.json")
    for pol in ("S0", "S8_r1", "S6"):
        assert _ci(e1["policies"][pol]["J"]) in README, f"J of {pol} in README differs from results/e1_summary.json"
    assert _ci(e1["K2"]["S8_r1_minus_S0_J"], 3, True) in README
    assert _ci(e1["K1"]["S6_minus_S0_J"], 3, True) in README
    assert f"{e1['K2']['S8_r1_minus_S0_J']['p_holm']:.3f}" in README and f"{e1['K2']['S8_r1_minus_S0_J']['p_raw']:.3f}" in README


def test_post_hoc_numbers_match_their_result_files():
    de = _j("results/dense_eval/dense_summary.json")
    assert _ci(de["paired"]["S8_minus_S0_J"], 3, True).replace("+0.000]", "+0.000]") in README
    assert f"{de['pi_hat_rung1_pure_probe']['mean']:.3f}" in README
    k2 = _j("results/k2_eval/k2_summary.json")
    assert _ci(k2["paired"]["K1_S8_minus_S0_J"], 3, True) in README and _ci(k2["paired"]["K2_S8_minus_S0_J"], 3, True) in README
    cv = _j("results/diagnostic_v2/calibrator_sensitivity_validation.json")
    assert _ci(cv["calibrators"]["loco_w500"]["S8_minus_S0_J"], 3, True) in README
    e4 = _j("results/e4_summary.json")["labeling_sources"]["sources"]
    assert f"{e4['C_probe_audit']['ece']:.3f}" in README and f"{e4['R1_frozen_artifact']['ece']:.3f}" in README
    assert f"{e4['C_probe_audit']['brier']:.4f}" in README and f"{e4['R1_frozen_artifact']['brier']:.4f}" in README


def test_readme_states_the_reproducibility_scope_and_prereg_grid():
    assert "{0, 0.005, 0.02, 0.05}" in README and "added after E1" in README
    assert "gated" in README and "11/11" in README
    assert re.search(r"E2 uses development scenes", README) and "E5 is synthetic" in README


def test_ci_workflow_runs_the_three_checks():
    ci = open(".github/workflows/ci.yml", encoding="utf-8").read()
    for needle in ("pytest -q", "--check-hashes", "--paper-numbers", "git diff --exit-code results/paper_numbers.md"):
        assert needle in ci

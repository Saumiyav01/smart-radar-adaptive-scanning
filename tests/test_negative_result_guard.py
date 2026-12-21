"""Guards against silent drift of the pre-registered negative result (E1) and of the locked reproduction artifacts."""
import csv
import json
import os

import numpy as np
import pytest

from radar_replay import paper_numbers, repro

pytestmark = pytest.mark.skipif(not os.path.exists("results/e1_headline.csv"), reason="E1 results absent")


def _e1():
    rows = list(csv.DictReader(open("results/e1_headline.csv")))
    J = {}
    for r in rows:
        J.setdefault(r["policy"], {})[r["scene"]] = float(r["J"])
    return J


def test_s8_rung1_is_worse_than_s0_on_the_e1_csv():
    J = _e1()
    scenes = sorted(set(J["S8_r1"]) & set(J["S0"]))
    assert len(scenes) == 29
    d = np.array([J["S8_r1"][s] - J["S0"][s] for s in scenes])
    assert d.mean() < 0                                              # J(S8 Rung 1) < J(S0)
    assert np.mean(list(J["S8_r1"].values())) < np.mean(list(J["S0"].values()))


def test_summary_json_agrees_with_the_csv_and_records_k2_as_met_and_k1_as_not_met():
    J = _e1()
    s = json.load(open("results/e1_summary.json"))
    for pol in ("S0", "S8_r1", "S6"):
        assert s["policies"][pol]["J"]["mean"] == pytest.approx(np.mean(list(J[pol].values())), abs=1e-9)
    assert s["K2"]["met"] is True and s["K2"]["S8_r1_minus_S0_J"]["mean"] < 0
    assert s["K2"]["S8_r1_minus_S0_J"]["ci95"][0] <= 0               # the falsification condition: lower bound not above 0
    assert s["K1"]["met"] is False and s["K1"]["S6_minus_S0_J"]["ci95"][0] > 0
    assert s["n_scenes"] == 29 and s["empty_scenes"] == ["config_162.h5"]


def test_headline_values_have_not_drifted():
    s = json.load(open("results/e1_summary.json"))["policies"]
    assert s["S0"]["J"]["mean"] == pytest.approx(0.899, abs=5e-4)
    assert s["S8_r1"]["J"]["mean"] == pytest.approx(0.864, abs=5e-4)
    assert s["S6"]["J"]["mean"] == pytest.approx(0.994, abs=5e-4)
    assert s["S8_r1"]["dwell_eff"]["mean"] == pytest.approx(0.88, abs=5e-3)


def test_all_hash_locks_verify():
    res = repro.check_hashes(".")
    assert res and all(ok for _, ok, _ in res), [r for r in res if not r[1]]


def test_paper_numbers_sheet_equals_a_fresh_regeneration():
    assert open("results/paper_numbers.md", encoding="utf-8", newline="").read() == paper_numbers.build("results", ".")


def test_figures_regenerate_without_raw_data_and_pngs_are_300_dpi(tmp_path):
    from PIL import Image
    from radar_replay import figures
    files = repro.regenerate_figures(".", str(tmp_path))
    names = {os.path.basename(f) for f in files}
    assert names == {n + e for n in figures.FIGURES for e in (".pdf", ".png")}
    for n in figures.FIGURES:
        assert os.path.getsize(tmp_path / (n + ".pdf")) > 5000
        im = Image.open(tmp_path / (n + ".png"))
        assert round(im.info["dpi"][0]) == 300 and im.size[0] > 2000

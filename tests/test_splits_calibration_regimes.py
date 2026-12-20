import json
import os

import numpy as np
import pytest

from radar_replay import splits
from radar_replay.calibration import COVERAGE_TARGET, ece_binned, ece_null_floor, window_coverage
from radar_replay.regimes import MODE_TO_REGIME, bursty_flag

SPLITS = os.path.join("data", "splits")
SCENES = "results/scene_list.json"


@pytest.mark.skipif(not os.path.exists(SCENES), reason="scene list missing")
def test_build_is_deterministic_and_partitions_scenes():
    a = splits.build(SCENES, "data/tsrd_raw")
    b = splits.build(SCENES, "data/tsrd_raw")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    ss = a["scene_split.json"]
    tr = {s["file"] for s in ss["scenes"] if s["split"] == "train"}
    va = {s["file"] for s in ss["scenes"] if s["split"] == "val"}
    assert len(tr) == 21 and len(va) == 10 and not (tr & va) and len(tr | va) == 31
    assert all("test" not in s["file"] and "/train_stare/" in s["file"] for s in ss["scenes"])


@pytest.mark.skipif(not os.path.exists(SCENES), reason="scene list missing")
def test_fold_structure():
    m = splits.build(SCENES, "data/tsrd_raw")
    loco = m["loco_channelization.json"]["folds"]
    assert [f["held_out_width_mhz"] for f in loco] == [250.0, 500.0, 1000.0]
    for f in loco:
        assert f["held_out_width_mhz"] not in f["fit_widths_mhz"] and len(f["fit_widths_mhz"]) == 2
        assert not set(f["fit_scenes"]) & set(f["eval_scenes"])
    lodo = m["lodo_dwell_set.json"]["folds"]
    assert {f["held_out_dwell_set"] for f in lodo} == set(splits.DWELL_SETS)
    for f in lodo:
        assert f["held_out_dwell_set"] not in f["fit_dwell_sets"] and len(f["fit_dwell_sets"]) == 2


@pytest.mark.skipif(not os.path.exists(os.path.join(SPLITS, "SPLITS_INDEX.json")), reason="splits not generated")
def test_written_manifests_verify_and_detect_tampering(tmp_path):
    assert splits.verify(SPLITS, "data/tsrd_raw") == []
    import shutil
    d = tmp_path / "s"
    shutil.copytree(SPLITS, d)
    p = d / "scene_split.json"
    p.write_bytes(p.read_bytes().replace(b'"val"', b'"train"', 1))
    assert any("scene_split.json" in x for x in splits.verify(str(d)))


def test_splits_module_refuses_non_train_stare_scenes(tmp_path):
    bad = tmp_path / "l.json"
    bad.write_text(json.dumps({"revision": "x", "scenes": [{"file": "stare/test_stare/config_0.h5"}]}))
    with pytest.raises(AssertionError):
        splits.build(str(bad), str(tmp_path))


# ---------------------------------------------------------------- calibration
def test_ece_perfect_and_worst():
    p = np.r_[np.full(500, 0.25), np.full(500, 0.75)]
    y = np.r_[np.arange(500) % 4 == 0, np.arange(500) % 4 != 0]
    assert ece_binned(p, y) == pytest.approx(0.0, abs=1e-9)
    assert ece_binned(np.ones(100), np.zeros(100)) == pytest.approx(1.0)


def test_ece_null_floor_is_above_zero_and_calibrated_forecasts_rarely_exceed_it():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 400)
    fl = ece_null_floor(p, n_mc=500, seed=1)
    assert 0 < fl["floor"] < 0.2 and fl["mean"] < fl["floor"]
    exceed = np.mean([ece_binned(p, rng.random(400) < p) > fl["floor"] for _ in range(200)])
    assert exceed < 0.15                                           # nominal 5 %
    assert ece_binned(p, rng.random(400) < np.clip(p + 0.25, 0, 1)) > fl["floor"]   # miscalibrated -> exceeds


def test_window_coverage():
    c = window_coverage([1, 1, 1, 1, 0])
    assert c["coverage"] == pytest.approx(0.8) and c["deviation_from_target"] == pytest.approx(0.0)
    assert COVERAGE_TARGET == 0.80


# ---------------------------------------------------------------- regimes
def test_regime_mapping_is_the_approved_one():
    assert MODE_TO_REGIME == {"Fixed": "constant", "Staggered": "stagger", "Jittered": "jitter", "SwitchDwell": "agile"}


def test_bursty_rule():
    rng = np.random.default_rng(0)
    steady = np.cumsum(np.full(500, 0.001) + rng.normal(0, 1e-5, 500))
    assert not bursty_flag(steady)
    bursts = np.concatenate([b + np.cumsum(np.full(50, 0.001)) for b in (0.0, 1.0, 2.0, 3.0, 4.0)])
    assert bursty_flag(bursts)                                    # 5 bursts, long gaps > 5 x median, idle > 50 %
    assert not bursty_flag(bursts[:10])                           # fewer than 20 pulses
    two = np.concatenate([b + np.cumsum(np.full(50, 0.001)) for b in (0.0, 1.0)])
    assert not bursty_flag(two)                                   # only 1 long gap (< 3)

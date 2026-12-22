import os

import numpy as np
import pytest

from radar_replay import e1


def test_holm_adjustment():
    adj = e1.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert all(v <= 1.0 for v in e1.holm({"x": 0.9, "y": 0.8}).values())
    one = e1.holm({"only": 0.2})
    assert one["only"] == pytest.approx(0.2)


def test_boot_p_and_ci():
    d = np.full(30, 0.1)
    assert e1.boot_p(d) == pytest.approx(1.0 / 10_001)
    z = np.random.default_rng(0).normal(0, 1, 40)
    assert e1.boot_p(z) > 0.05
    c = e1.ci_of(np.arange(1.0, 21.0))
    assert c["ci95"][0] < c["mean"] < c["ci95"][1]


def test_stratum_bootstrap_pools_emitters_not_scenes():
    per = [[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]]            # scene 2 has no emitters in the stratum
    b = e1.stratum_boot(per)
    assert b["mean"] == pytest.approx(4.0 / 5.0) and b["n_emitters"] == 5
    assert e1.stratum_boot([[0.0, 0.0]])["mean"] is None


def test_guard_blocks_test_paths_without_flag():
    with pytest.raises(SystemExit):
        e1.guard_paths(["data/tsrd_raw/stare/test_stare/config_3.h5"], False)
    e1.guard_paths(["data/tsrd_raw/stare/test_stare/config_3.h5"], True)
    e1.guard_paths(["data/tsrd_raw/stare/train_stare/config_3.h5"], False)


def test_locks_verify_and_detect_tampering(tmp_path, monkeypatch):
    locks = e1.check_locks()
    assert "docs/preregistration.md" in locks and "results/phase3_models/isotonic_rung1.json" in locks
    real = e1.splits.sha256_file

    def fake(p):
        return "0" * 64 if p.endswith("preregistration_amendment_s8.md") else real(p)
    monkeypatch.setattr(e1.splits, "sha256_file", fake)
    with pytest.raises(SystemExit):
        e1.check_locks()


def test_policy_list_matches_protocol():
    assert e1.POLICIES[-4:] == ("S6", "S7", "S8_r1", "S8_r2") and len(e1.BASELINES) == 12


def test_empty_scenes_are_dropped_and_named():
    res = [{"scene": "a.h5"}, {"scene": "b.h5", "empty": True}, {"scene": "c.h5"}]
    keep, empty = e1.drop_empty(res)
    assert [r["scene"] for r in keep] == ["a.h5", "c.h5"] and empty == ["b.h5"]


@pytest.mark.skipif(not os.path.exists("data/tsrd_raw/scan/train_scan/config_1.h5"), reason="TSRD native scan file (gated data) absent")
def test_scene_job_handles_an_empty_capture(tmp_path):
    import h5py
    p = tmp_path / "empty.h5"
    with h5py.File(p, "w") as f:
        f["data"] = np.empty((0, 5))
        f["labels"] = np.empty((0, 1), dtype=np.int8)
        g = f.create_group("metadata/receiver")
        g.attrs["collection_time_s"] = 30.0
    out = e1.scene_job((str(p), ("S0",)))
    assert out == {"scene": "empty.h5", "empty": True}

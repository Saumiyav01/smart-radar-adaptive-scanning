"""Regression tests for the Gate 1 replay-fidelity machinery."""
import os

import numpy as np
import pytest

from radar_replay import Channelization, StareWorld
from radar_replay.fidelity import (
    GATE1_TARGET, NativeSchedule, brute_force_native, gate1, match_counts, replay_native,
)

SCHED = NativeSchedule(np.array([250.0, 750.0, 1250.0, 1750.0]), np.array([0.25, 0.5, 0.25, 0.5]))
DUR = 8.0


def _world(seed=0, n=6000):
    rng = np.random.default_rng(seed)
    d = np.column_stack([np.sort(rng.uniform(0, DUR, n)), rng.uniform(5, 2400, n),
                         rng.uniform(0.1, 9, n), rng.uniform(-180, 180, n), rng.uniform(-100, -30, n)])
    return StareWorld(d, rng.integers(0, 9, n), DUR)


def test_positive_control_replay_equals_independent_bruteforce():
    w = _world()
    _, recs, rep = replay_native(w, SCHED)
    bf = brute_force_native(w, SCHED)
    m = match_counts(bf, rep)
    assert m["fidelity"] == 1.0 and m["missed"] == 0 and m["extra"] == 0
    assert len(recs) > 20 and 0 < len(rep) < len(w)


def test_scan_built_from_the_same_world_passes_gate():
    w = _world()
    _, _, rep = replay_native(w, SCHED)
    m = match_counts(rep, rep)
    assert m["fidelity"] >= GATE1_TARGET


def test_perturbed_scan_fails_and_mismatch_is_counted():
    w = _world()
    _, _, rep = replay_native(w, SCHED)
    scan = rep.copy()
    scan[:50, 0] += 1e-6                        # 50 pulses shifted by 1 us
    scan = np.vstack([scan, rep[:5]])           # 5 unshifted copies of already-shifted pulses
    m = match_counts(scan, rep)
    # 50 shifted scan rows have no replayed counterpart; 5 replayed pulses are matched again
    # by the unshifted copies, so only 45 replayed pulses stay unmatched.
    assert m["missed"] == 50 and m["extra"] == 45
    assert m["matched"] == len(scan) - 50
    assert m["fidelity"] < 1.0


def test_independent_realization_does_not_match():
    a, b = _world(seed=1), _world(seed=2)
    _, _, ra = replay_native(a, SCHED)
    _, _, rb = replay_native(b, SCHED)
    assert match_counts(ra, rb)["fidelity"] == 0.0


def test_truncated_final_dwell_is_not_executed():
    w = _world()
    _, recs, _ = replay_native(w, SCHED)
    assert max(r.end_s for r in recs) <= DUR + 1e-12
    # 8.0 s = 5 cycles of 1.5 s (7.5 s) + dwells 0.25, 0.5 fit (to 8.25?) -> only the first fits
    assert recs[-1].end_s == pytest.approx(7.75)


REAL_SCAN = os.path.join("data", "tsrd_raw", "scan", "train_scan", "config_1.h5")
REAL_STARE = os.path.join("data", "tsrd_raw", "stare", "train_stare", "config_1.h5")


@pytest.mark.skipif(not (os.path.exists(REAL_SCAN) and os.path.exists(REAL_STARE)),
                    reason="TSRD sample not downloaded")
def test_gate1_real_config1_frozen_result():
    """Frozen outcome at revision 112dd886: scan and stare are independent realizations
    of the same scene, so Gate 1 FAILS and S0 must be defined on the stare world."""
    r = gate1(REAL_SCAN, REAL_STARE)
    g = r["gate1"]
    assert (g["scan_pulses"], g["replayed_pulses"]) == (17618, 26789)
    assert (g["matched"], g["missed"], g["extra"]) == (0, 17618, 26789)
    assert g["passed"] is False
    assert r["n_dwells_executed"] == 502
    assert r["positive_control_harness_vs_bruteforce"]["fidelity"] == 1.0  # harness itself is exact
    d = r["diagnosis"]
    assert d["replayed_pulses_within_1ns_of_dwell_edge"] == 0
    assert d["replayed_pulses_within_1e-6_MHz_of_band_edge"] == 0
    assert d["scan_pulses_with_stare_pulse_within_1e-3_us"] == 0
    assert d["nan_fields_scan"] == 0 and d["nan_fields_replayed"] == 0
    assert r["scene"]["tx_with_identical_freq_pri_pw_position"] == r["scene"]["tx_groups_scan"] == 21

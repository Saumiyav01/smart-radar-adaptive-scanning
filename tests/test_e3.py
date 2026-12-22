import json
import os

import numpy as np
import pytest

from radar_replay import StareWorld, e3
from radar_replay import phase3 as P3
from radar_replay.actions import Channelization, RetuneCost
from radar_replay.forecast import Forecaster
from radar_replay.headroom import make_env
from radar_replay.fidelity import NativeSchedule
from radar_replay.s8 import FROZEN_V2, S8Policy

CH = Channelization(500.0)
D = (0.05, 0.1)
SCHED = NativeSchedule(CH.f_min_mhz + CH.width_mhz * (np.arange(36) + 0.5), np.array([0.1] * 7 + [0.05] * 29))


def _world(seed=0, T=14.0):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for e in range(8):
        band = int(rng.integers(0, 30))
        starts = np.arange(rng.uniform(0, 1.0), T, rng.uniform(0.7, 1.6))
        toa = np.concatenate([s + np.cumsum(np.full(30, 0.002)) for s in starts])
        toa = toa[toa < T]
        rows.append(np.column_stack([toa, rng.uniform(band * 500 + 5, band * 500 + 495, len(toa)), np.ones(len(toa)),
                                     np.zeros(len(toa)), np.full(len(toa), -60.0)]))
        labs.append(np.full(len(toa), e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], T)


def test_default_s8_flags_are_the_frozen_s8():
    p = S8Policy(36, D, Forecaster(0), **FROZEN_V2)
    assert p.rho_aware is True and p.tau_rule is None


@pytest.mark.skipif(not os.path.exists("results/phase3b.json") or not os.path.exists("data/splits/scene_split.json")
                    or not os.path.exists("data/tsrd_raw/scan/train_scan/config_1.h5"),
                    reason="needs development results")
def test_frozen_s8_reproduces_stored_validation_result_after_the_ablation_switches():
    from radar_replay import splits
    from radar_replay.fidelity import load_native_schedule
    b = json.load(open("results/phase3b.json"))
    stored = b["grid_validation_rung1"][b["chosen"]]["per_scene_J"][0]
    path = splits.scenes_of("data/splits", "val", "data/tsrd_raw")[0]
    got = e3.run_cell(StareWorld.from_h5(path), "S8", 500.0, "D1", 0.02, load_native_schedule(P3.SCAN), e3.fc_from(e3.ISO_PATH))["J"]
    assert got == pytest.approx(stored, abs=1e-12)


def test_fixed_tau_uses_only_the_shortest_dwell():
    w = _world()
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    env.run(S8Policy(36, (0.05,), Forecaster(0), **FROZEN_V2))
    assert {round(r.end_s - r.start_s, 9) for r in env.records} == {0.05}


def test_ignoring_rho_changes_behaviour_when_retunes_are_expensive():
    w = _world(1)
    sw = lambda kw: (lambda env: (env.run(S8Policy(36, D, Forecaster(0), **{**FROZEN_V2, **kw})),
                                  sum(a.band != b.band for a, b in zip(env.records, env.records[1:])))[1])
    e1_ = make_env(w, SCHED, CH, RetuneCost(0.2, 0.0)); aware = sw({})(e1_)
    e2_ = make_env(w, SCHED, CH, RetuneCost(0.2, 0.0)); blind = sw({"rho_aware": False})(e2_)
    assert blind >= aware                                    # a rho-blind policy switches bands at least as often
    assert len(e2_.records) < len(e1_.records) or blind != aware


def test_coverage_tau_rule_runs_and_picks_valid_dwells():
    w = _world(2)
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    env.run(S8Policy(36, D, Forecaster(0), **{**FROZEN_V2, "rho_aware": False, "tau_rule": "coverage"}))
    assert len(env.records) > 20 and all(any(abs((r.end_s - r.start_s) - d) < 1e-12 for d in D) for r in env.records)


def test_perturbation_preserves_emitter_universe_and_first_emission_times():
    w = _world(3)
    pw = e3.perturb(w, 0.5, 0.01, 0)
    assert len(pw) < len(w) * 0.6 and len(pw) > len(w) * 0.4
    assert pw._first_pulse_by_label() == w._first_pulse_by_label()
    assert np.all(np.diff(pw._pdws[:, 0]) >= 0) and pw._pdws[:, 0].max() < w.duration_s
    same = e3.perturb(w, 0.0, 0.0, 0)
    assert np.array_equal(same._pdws, w._pdws)
    # an emitter whose pulses are all dropped still counts in the universe
    from radar_replay.headroom import emitter_outcomes
    env = make_env(pw, SCHED, CH, RetuneCost(0.0, 0.0))
    env.run(P3.make_policy("S1", CH, D, SCHED, 0))
    assert len(emitter_outcomes(env, pw)["labels"]) == len(set(w._labels.tolist()))


def test_crossing_interpolation():
    assert e3.crossing([0, 1, 2], [-1.0, -0.5, 0.5]) == pytest.approx(1.5)
    assert e3.crossing([0, 1, 2], [-1.0, -0.5, -0.1]) is None
    assert e3.crossing([0, 1, 2], [0.2, 0.1, 0.05]) is None


def test_fold_definitions_match_the_split_manifests():
    folds = {f for f, _, _ in e3.FOLDS}
    assert folds == {"loco_w250", "loco_w500", "loco_w1000", "lodo_D1", "lodo_D2", "lodo_D3"}
    assert len(e3.ROBUST) == 8 and (0.0, 0.0) not in e3.ROBUST

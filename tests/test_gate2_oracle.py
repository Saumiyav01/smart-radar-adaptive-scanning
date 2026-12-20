"""Gate 2: S6 (full-future oracle) must never score below S0 on the shared objective."""
import os

import numpy as np
import pytest

from radar_replay import Channelization, RetuneCost, StareWorld
from radar_replay.fidelity import NativeSchedule
from radar_replay.headroom import (
    emitter_outcomes, objective, paired_bootstrap_ci, run_s0, run_s6, scene_headroom, summarize,
)

SCHED = NativeSchedule(np.array([250.0, 750.0, 1250.0, 1750.0]), np.array([0.25, 0.5, 0.25, 0.5]))
CH = Channelization(500.0)
DUR = 12.0


def _world(seed, n_emit=6, per=400):
    """Emitters with different bands and start times; some appear late or hop."""
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for e in range(n_emit):
        t0 = rng.uniform(0, 8)
        toa = np.sort(rng.uniform(t0, DUR, per))
        centre = rng.choice([250.0, 750.0, 1250.0, 1750.0, 2250.0])
        hop = rng.random() < 0.4
        f = np.where(rng.random(per) < 0.5, centre, centre + 500.0) if hop else np.full(per, centre)
        f = f + rng.uniform(-100, 100, per)
        rows.append(np.column_stack([toa, f, np.full(per, 1.0), np.zeros(per), np.full(per, -60.0)]))
        labs.append(np.full(per, e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], DUR)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rho", [0.0, 0.05, 0.25])
def test_s6_never_scores_below_s0(seed, rho):
    w = _world(seed)
    rt = RetuneCost(rho, 0.0)
    j0 = objective(emitter_outcomes(run_s0(w, SCHED, CH, rt), w))
    env6, info = run_s6(w, SCHED, CH, rt)
    j6 = objective(emitter_outcomes(env6, w))
    assert j6 >= j0 - 1e-12
    assert info["J_s0"] == pytest.approx(j0)
    assert j6 == pytest.approx(max(info["J_beam"], info["J_greedy"], info["J_s0"]))


def test_oracle_beats_s0_on_most_synthetic_worlds_so_the_bound_is_not_vacuous():
    wins = 0
    for seed in range(12):
        w = _world(seed)
        _, info = run_s6(w, SCHED, CH, RetuneCost(0.0, 0.0))
        wins += max(info["J_greedy"], info["J_beam"]) > info["J_s0"] + 1e-9
    assert wins >= 6


def test_s6_actions_obey_dwell_set_and_retune_constraints():
    w = _world(3)
    rt = RetuneCost(0.1, 0.0)
    env, _ = run_s6(w, SCHED, CH, rt)
    D = set(SCHED.times_s.tolist())
    prev = None
    for r in env.records:
        assert (r.end_s - r.start_s) in D or any(abs((r.end_s - r.start_s) - d) < 1e-12 for d in D)
        if prev is not None:
            gap = r.start_s - prev.end_s
            need = 0.1 if r.band != prev.band else 0.0
            assert gap >= need - 1e-12
        assert r.end_s <= DUR + 1e-12
        prev = r


def test_objective_definition_and_censoring():
    d = np.array([[1.0, 250.0, 1, 0, 0], [3.0, 250.0, 1, 0, 0],      # emitter 0: t0 = 1
                  [2.0, 8000.0, 1, 0, 0]])                             # emitter 1: never covered
    # rows are already ToA-sorted (1.0, 3.0, 2.0 is not): reorder together with the labels
    lab = np.array([0, 0, 1])
    o = np.argsort(d[:, 0], kind="stable")
    w = StareWorld(d[o], lab[o], DUR)
    env = run_s0(w, SCHED, CH, RetuneCost())                          # S0 dwell 0: band 0 in [0, 0.25) -> miss
    o = emitter_outcomes(env, w)
    assert o["labels"].tolist() == [0, 1]
    # S0 visits band 0 at t in [0,.25), [1.5,1.75), [3.0,3.25) ... -> first pulse of emitter 0 at 1.0 is missed,
    # the one at 3.0 is caught (latency 2.0). Emitter 1 at 8000 MHz (band 16) is never in S0's 4-band list.
    assert o["intercepted"].tolist() == [True, False]
    assert o["latency_s"].tolist() == pytest.approx([2.0, DUR - 2.0])
    s = summarize(o)
    assert s["J"] == pytest.approx(1 - np.mean([2.0, DUR - 2.0]) / DUR)
    assert s["poi"] == 0.5


def test_paired_bootstrap_ci_behaviour():
    m, lo, hi = paired_bootstrap_ci(np.full(20, 0.5))
    assert m == 0.5 and lo == 0.5 and hi == 0.5
    m, lo, hi = paired_bootstrap_ci(np.zeros(20))
    assert (m, lo, hi) == (0.0, 0.0, 0.0)
    m, lo, hi = paired_bootstrap_ci(np.r_[np.ones(3), np.zeros(16)])   # 3 of 19 improve
    assert lo == 0.0 and hi > 0.2                                       # CI touches zero
    assert paired_bootstrap_ci(np.arange(30.0))[1] > 0


REAL = os.path.join("data", "tsrd_raw", "stare", "train_stare", "config_1.h5")
REAL_SCAN = os.path.join("data", "tsrd_raw", "scan", "train_scan", "config_1.h5")


@pytest.mark.skipif(not (os.path.exists(REAL) and os.path.exists(REAL_SCAN)), reason="TSRD sample not downloaded")
def test_real_config1_s6_ge_s0_at_rho_zero():
    from radar_replay.fidelity import load_native_schedule
    r = scene_headroom(REAL, load_native_schedule(REAL_SCAN), RetuneCost(0.0, 0.0))
    assert r["S6"]["J"] >= r["S0"]["J"]
    assert r["S0"]["n_emitters"] == 19
    assert r["delta_mean_ttfi_s_S6_minus_S0"]["ci95"][1] < 0          # S6 faster, CI excludes 0

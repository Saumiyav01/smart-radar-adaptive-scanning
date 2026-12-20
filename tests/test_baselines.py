"""Baselines S0-S5, S7: feasibility, causality (leakage audit) and a real-scene smoke test."""
import json
import os

import numpy as np
import pytest

from radar_replay import Channelization, ReplayEnv, RetuneCost, StareWorld
from radar_replay.audit import leakage_audit
from radar_replay.baselines import ALL_BASELINES, CAUSAL, make_policy, S5Forecast
from radar_replay.calibration import ece_binned
from radar_replay.fidelity import NativeSchedule
from radar_replay.headroom import emitter_outcomes, make_env, summarize

CH = Channelization(500.0)
D = (0.05, 0.1)
SCHED = NativeSchedule(CH.f_min_mhz + CH.width_mhz * (np.arange(36) + 0.5),
                       np.array([0.1, 0.1] + [0.05] * 4 + [0.1, 0.1] + [0.05] * 9 + [0.1] * 3 + [0.05] * 16))
DUR = 12.0


def _world(seed=0, n_emit=8, per=1500):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for e in range(n_emit):
        t0 = rng.uniform(0, 5)
        # bursty trains: several bursts at the emitter's period so that gaps are informative
        starts = np.arange(t0, DUR, rng.uniform(0.6, 1.5))
        toa = np.concatenate([s + np.cumsum(np.full(40, rng.uniform(1e-3, 4e-3))) for s in starts])
        toa = toa[toa < DUR]
        band = rng.integers(0, 20)
        f = rng.uniform(*CH.edges(band), len(toa)) if rng.random() > 0.3 else rng.uniform(*CH.edges(band), len(toa))
        rows.append(np.column_stack([toa, np.clip(f, 1, 17999), np.ones(len(toa)), np.zeros(len(toa)), np.full(len(toa), -60.0)]))
        labs.append(np.full(len(toa), e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], DUR)


def _factory(name, rho=0.0, seed=0):
    def f(world):
        env = make_env(world, SCHED, CH, RetuneCost(rho, 0.0))
        lf = (lambda o: env.post_hoc_scorer().labels_seen(env.records[-1])) if name == "S7" else None
        return env, make_policy(name, CH, D, SCHED, seed, lf)
    return f


@pytest.mark.parametrize("name", ALL_BASELINES)
@pytest.mark.parametrize("rho", [0.0, 0.05])
def test_every_baseline_runs_and_respects_constraints(name, rho):
    w = _world(1)
    env, pol = _factory(name, rho)(w)
    env.run(pol)
    assert len(env.records) > 10
    prev = None
    for r in env.records:
        assert any(abs((r.end_s - r.start_s) - d) < 1e-12 for d in D)
        assert r.end_s <= DUR + 1e-12
        if prev is not None:
            assert r.start_s - prev.end_s >= (rho if r.band != prev.band else 0.0) - 1e-12
        prev = r
    o = summarize(emitter_outcomes(env, w))
    assert 0.0 <= o["poi"] <= 1.0 and 0.0 <= o["J"] <= 1.0


@pytest.mark.parametrize("name", CAUSAL)
def test_causal_baselines_pass_leakage_audit(name):
    w = _world(2)
    res = leakage_audit(_factory(name), w, CH)
    assert res["invariant"], res
    assert not make_policy(name, CH, D, SCHED, 0, None).uses_ground_truth


def test_audit_has_power_s7_is_detected_as_label_dependent():
    res = leakage_audit(_factory("S7"), _world(2), CH)
    assert res["invariant"] is False
    assert make_policy("S7", CH, D, SCHED, 0, lambda o: []).uses_ground_truth
    with pytest.raises(ValueError):
        make_policy("S7", CH, D, SCHED, 0, None)


def test_s2_is_seeded_and_s1_is_round_robin():
    w = _world(3)
    e1, p1 = _factory("S2", seed=5)(w); e1.run(p1)
    e2, p2 = _factory("S2", seed=5)(w); e2.run(p2)
    e3, p3 = _factory("S2", seed=6)(w); e3.run(p3)
    b = lambda e: [r.band for r in e.records]
    assert b(e1) == b(e2) and b(e1) != b(e3)
    e, p = _factory("S1")(w); e.run(p)
    assert [r.band for r in e.records[:40]] == [i % 36 for i in range(40)]


def test_s0_uses_native_schedule_only_at_native_cell_else_uniform_sweep():
    assert type(make_policy("S0", CH, D, SCHED)).__name__ == "S0Policy"
    assert type(make_policy("S0", Channelization(250.0), D, SCHED)).__name__ == "UniformSweepS0"
    assert type(make_policy("S0", CH, (0.025, 0.05), SCHED)).__name__ == "UniformSweepS0"


def test_s5_variants_log_forecasts_and_coupled_window_adapts():
    w = _world(4)
    out = {}
    for name in ("S5a_u", "S5b_c", "S5c_c"):
        env, pol = _factory(name)(w)
        env.run(pol)
        assert isinstance(pol, S5Forecast) and len(pol.log) > 5
        for rec in pol.log:
            assert 0.0 <= rec["p_hit"] <= 1.0 and isinstance(rec["hit"], bool)
        out[name] = pol
    unc = make_policy("S5a_u", CH, D)
    assert unc._half_width(0) == pytest.approx(0.025)               # uncoupled: tau_min / 2
    cpl = out["S5b_c"]
    hw = [cpl._half_width(b) for b in range(36)]
    assert min(hw) >= 0.025 - 1e-12 and max(hw) <= 0.05 + 1e-12
    p = np.array([r["p_hit"] for r in out["S5a_u"].log]); y = np.array([r["hit"] for r in out["S5a_u"].log])
    assert 0.0 <= ece_binned(p, y) <= 1.0


# ------------------------------------------------------------ real validation scenes (smoke)
SPLIT = os.path.join("data", "splits", "scene_split.json")
SCAN = os.path.join("data", "tsrd_raw", "scan", "train_scan", "config_1.h5")


@pytest.mark.skipif(not (os.path.exists(SPLIT) and os.path.exists(SCAN)), reason="splits or data missing")
def test_smoke_all_baselines_on_two_validation_scenes_with_leakage_audit():
    from radar_replay.fidelity import load_native_schedule
    sched = load_native_schedule(SCAN)
    val = [s["file"] for s in json.load(open(SPLIT))["scenes"] if s["split"] == "val"][:2]
    assert len(val) == 2 and all("train_stare" in v for v in val)
    for v in val:
        w = StareWorld.from_h5(os.path.join("data", "tsrd_raw", v))
        for name in ALL_BASELINES:
            def fac(world, name=name):
                env = make_env(world, sched, CH, RetuneCost(0.02, 0.0))
                lf = (lambda o: env.post_hoc_scorer().labels_seen(env.records[-1])) if name == "S7" else None
                return env, make_policy(name, CH, D, sched, 0, lf)
            env, pol = fac(w)
            env.run(pol)
            assert len(env.records) > 0 and env.records[-1].end_s <= w.duration_s + 1e-12
            if name in CAUSAL:
                assert leakage_audit(fac, w, CH)["invariant"], (v, name)

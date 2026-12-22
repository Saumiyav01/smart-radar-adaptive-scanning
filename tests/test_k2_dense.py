"""K = 2 adaptations, dense-evaluation statistics and the validation-fold analysis (no gated data needed)."""
import numpy as np
import pytest

from radar_replay import dense_eval, e5, k2_eval
from radar_replay import phase3 as P3
from radar_replay.actions import RetuneCost
from radar_replay.baselines import make_policy
from radar_replay.fidelity import NativeSchedule
from radar_replay.headroom import make_env

# native-style schedule over 36 band centres of the 500 MHz channelization, 0.05 / 0.1 s dwells
CENTRES = np.array([250.0 + 500.0 * i for i in range(36)])
SCHED = NativeSchedule(CENTRES, np.array([0.05, 0.1] * 18))


def _world():
    return e5.make_world(0.5, 0.0, 1000)


def test_s0_two_receivers_never_dwell_on_the_same_band_in_the_same_slot():
    w = _world()
    env = make_env(w, SCHED, P3.CH, RetuneCost(P3.RHO, 0.0), k=2)
    env.run(k2_eval.S0TwoReceivers(SCHED, P3.CH, 2))
    r0 = [r for r in env.records if r.channel == 0][:30]
    r1 = [r for r in env.records if r.channel == 1][:30]
    assert len(r0) > 10 and len(r1) > 10
    assert all(a.band != b.band for a, b in zip(r0, r1))
    assert {r.channel for r in env.records} == {0, 1}


def test_shared_policy_acts_on_the_channel_it_is_asked_about_and_both_channels_work():
    w = _world()
    env = make_env(w, SCHED, P3.CH, RetuneCost(P3.RHO, 0.0), k=2)
    env.run(k2_eval.SharedForChannels(make_policy("S5c_c", P3.CH, P3.D1, SCHED, 0)))
    assert {r.channel for r in env.records} == {0, 1}


def test_k1_s0_is_unchanged_by_the_k2_factory():
    assert type(k2_eval.make("S0", 1, SCHED)).__name__ == "S0Policy" or type(k2_eval.make("S0", 1, SCHED)).__name__ == "NativePolicy"


def test_second_receiver_cannot_lower_s0_coverage():
    """With two receivers the native schedule visits at least as many (band, slot) pairs, so POI cannot fall."""
    from radar_replay.headroom import emitter_outcomes, summarize
    w = _world()
    res = {}
    for K in (1, 2):
        env = make_env(w, SCHED, P3.CH, RetuneCost(P3.RHO, 0.0), k=K)
        env.run(k2_eval.make("S0", K, SCHED))
        res[K] = summarize(emitter_outcomes(env, w))["poi"]
    assert res[2] >= res[1]


def test_dense_selection_constants_are_the_declared_ones():
    assert dense_eval.SEED == 20260101 and dense_eval.PER_STRATUM == 5 and len(dense_eval.STRATA) == 4
    assert dense_eval.STRATA[0] == (30, 60) and dense_eval.STRATA[-1] == (140, 225)
    assert len(k2_eval.SCENES) == 15 and len(set(k2_eval.SCENES)) == 15


def test_dense_summary_k2_rule_uses_the_lower_ci_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(dense_eval, "OUT", str(tmp_path))
    rows = []
    for i in range(8):
        for pol, j in (("S0", 0.80), ("S5c_c", 0.81), ("S8", 0.80 + 0.01 * (i % 3) - 0.005)):
            rows.append({"scene": f"c{i}", "policy": pol, "J": j, "poi": 0.9, "mean_ttfi_s": 3.0, "n_emitters": 10, "pulse_density_pps": 1e4,
                         "run_s": 1.0, "wall_s": 2.0, "peak_rss_mib": 300.0, "pi_rung1_pure_probe": 1.05})
    out = dense_eval.summarize(rows, {}, {"revision": "r", "seed": 1})
    lo = out["paired"]["S8_minus_S0_J"]["ci95"][0]
    assert out["K2_rule_dense"]["met"] == (lo <= 0) and out["n_scenes"] == 8
    assert out["pi_hat_rung1_pure_probe"]["n_scenes_pi_ge_2"] == 0

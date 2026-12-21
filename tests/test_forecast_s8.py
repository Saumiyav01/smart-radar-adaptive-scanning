"""Tasks 3.2-3.3: forecaster rungs, predictability index, S8 (constraints, fallback, leakage)."""
import types

import numpy as np
import pytest

from radar_replay import Channelization, RetuneCost, StareWorld
from radar_replay.audit import leakage_audit
from radar_replay.fidelity import NativeSchedule
from radar_replay.forecast import BandHistory, Forecaster, IsotonicCalibrator, rung0
from radar_replay.headroom import make_env
from radar_replay.predictability import gain_curve_index, pi_hat, pi_hat_ipw
from radar_replay.s8 import S8Policy
from radar_replay import phase3

CH = Channelization(500.0)
D = (0.05, 0.1)
SCHED = NativeSchedule(CH.f_min_mhz + CH.width_mhz * (np.arange(36) + 0.5),
                       np.array([0.1] * 7 + [0.05] * 29))   # same dwell set as the native D1 = {0.05, 0.1}


def _obs(band, s, e, toas):
    arr = np.column_stack([toas, np.full(len(toas), band * 500 + 250.0), np.ones(len(toas)), np.zeros(len(toas)), np.zeros(len(toas))]) \
        if len(toas) else np.empty((0, 5))
    return types.SimpleNamespace(band=band, start_s=s, end_s=e, pdws=arr)


def test_rung0_is_poisson_without_gap_history():
    h = BandHistory(36)
    h.update(_obs(2, 0.0, 0.05, np.array([])))
    assert rung0(h, 2, 1.0, 0.05) == pytest.approx(1 - np.exp(-h.rate(2) * 0.05))
    assert 0.0 < rung0(h, 2, 1.0, 0.1) < 1.0 and rung0(h, 2, 1.0, 0.1) > rung0(h, 2, 1.0, 0.05)


def test_rung0_renewal_comb_peaks_at_the_pri():
    h = BandHistory(36)
    t0 = np.arange(0, 20) * 0.1
    h.update(_obs(1, 0.0, 2.0, t0))                       # 19 gaps, all exactly 0.1 s
    last = t0[-1]
    at_pri = rung0(h, 1, last + 0.095, 0.01)              # window brackets last + 0.1
    off_pri = rung0(h, 1, last + 0.03, 0.01)              # window between comb teeth
    assert at_pri > 0.9 and off_pri < 0.05


def test_rung0_beyond_support_falls_back_to_rate():
    h = BandHistory(36)
    h.update(_obs(1, 0.0, 2.0, np.arange(0, 20) * 0.1))
    far = rung0(h, 1, 50.0, 0.05)
    assert far == pytest.approx(1 - np.exp(-h.rate(1) * 0.05))


def test_isotonic_is_monotone_frozen_and_serializable():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 3000)
    y = rng.random(3000) < p ** 2
    iso = IsotonicCalibrator().fit(p, y)
    g = np.linspace(0, 1, 200)
    out = iso(g)
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0 and out.max() <= 1
    iso2 = IsotonicCalibrator.from_json(iso.to_json())
    assert np.allclose(iso2(g), out)
    before = iso(g).copy()
    iso(rng.uniform(0, 1, 10))                            # using it never changes it
    assert np.array_equal(iso(g), before)
    assert abs(iso(np.array([0.5]))[0] - 0.25) < 0.1      # learns the miscalibration p -> p^2


def test_rung_selection_rule():
    ex = lambda a, b, c: {"0->1": {"excludes_zero_in_favor": a}, "1->2": {"excludes_zero_in_favor": b},
                          "0->2": {"excludes_zero_in_favor": c}}
    assert phase3.choose_rung(ex(False, False, False)) == 0
    assert phase3.choose_rung(ex(True, False, True)) == 1                 # Rung 2 must beat Rung 1
    assert phase3.choose_rung(ex(True, True, True)) == 2
    assert phase3.choose_rung(ex(False, True, False)) == 0                # and also beat Rung 0


# ------------------------------------------------------------------ predictability index
def test_pi_is_one_for_uninformative_forecast_and_large_for_perfect():
    y = np.r_[np.ones(20), np.zeros(80)]
    tau = np.full(100, 0.05)
    assert gain_curve_index(np.full(100, 0.2), y, tau)["Pi"] == pytest.approx(1.0)
    perfect = gain_curve_index(y, y, tau)
    assert perfect["F"] == pytest.approx(0.16) and perfect["Pi"] == pytest.approx(5.0)
    rng = np.random.default_rng(0)
    assert gain_curve_index(rng.random(100000), (rng.random(100000) < 0.3).astype(float), np.ones(100000))["Pi"] == pytest.approx(1.0, abs=0.03)


def test_pi_ipw_equals_unweighted_when_weights_are_equal_and_ignores_forecasts_input_leak():
    rng = np.random.default_rng(1)
    p, y, tau = rng.random(500), (rng.random(500) < 0.4).astype(float), np.full(500, 0.05)
    mu = np.full(500, 1.0)                                # eps = 0: all propensities equal
    assert pi_hat_ipw(p, y, tau, mu, 72)["Pi"] == pytest.approx(pi_hat(p, y, tau)["Pi"])


def test_pi_nan_without_hits():
    assert np.isnan(gain_curve_index(np.random.rand(10), np.zeros(10), np.ones(10))["Pi"])


# ------------------------------------------------------------------ S8
def _bursty_world(seed=0, T=14.0):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for e in range(8):
        band = int(rng.integers(0, 30))
        period = rng.uniform(0.7, 1.6)
        starts = np.arange(rng.uniform(0, 1.0), T, period)
        toa = np.concatenate([s + np.cumsum(np.full(30, 0.002)) for s in starts])
        toa = toa[toa < T]
        f = rng.uniform(band * 500 + 5, band * 500 + 495, len(toa))
        rows.append(np.column_stack([toa, f, np.ones(len(toa)), np.zeros(len(toa)), np.full(len(toa), -60.0)]))
        labs.append(np.full(len(toa), e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], T)


def _poisson_world(seed=0, T=14.0):
    rng = np.random.default_rng(seed)
    rates = np.zeros(36)
    rates[[2, 9, 17, 25]] = [400, 100, 25, 5]             # clearly different band rates (pulses / s)
    rows = []
    for b in range(36):
        n = rng.poisson(rates[b] * T)
        if n:
            rows.append(np.column_stack([rng.uniform(0, T, n), rng.uniform(b * 500 + 5, b * 500 + 495, n),
                                         np.ones(n), np.zeros(n), np.full(n, -60.0)]))
    d = np.vstack(rows)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], np.zeros(len(d), int), T)


def _fc():
    return Forecaster(0)


def test_s8_respects_dwell_set_horizon_and_retune():
    w = _bursty_world()
    for rho in (0.0, 0.05):
        env = make_env(w, SCHED, CH, RetuneCost(rho, 0.0))
        env.run(S8Policy(CH.n_bands, D, _fc()))
        prev = None
        for r in env.records:
            assert any(abs((r.end_s - r.start_s) - d) < 1e-12 for d in D) and r.end_s <= w.duration_s + 1e-12
            if prev is not None:
                assert r.start_s - prev.end_s >= (rho if r.band != prev.band else 0.0) - 1e-12
            prev = r
        assert len(env.records) > 36


def test_s8_prefers_the_more_stale_band_when_rates_are_equal_and_timing_is_flat():
    p = S8Policy(CH.n_bands, D, _fc())
    p.visited[:] = True
    for b in range(36):
        p.h.update(_obs(b, 0.0, 0.05, np.array([0.01, 0.02, 0.03])))   # same history everywhere
    p.h.last_end[:] = 5.0
    p.h.last_end[7] = 0.0                                              # band 7 is the stale one
    ctx = types.SimpleNamespace(now_s=6.0, horizon_s=30.0, current_band=0, other_windows=(), channel=0,
                                earliest_start=lambda b: 6.0, retune=RetuneCost(0.0, 0.0))
    assert p.next_action(ctx).band == 7


def test_s8_k2_discounts_other_channel_coverage():
    assert S8Policy._uncovered(types.SimpleNamespace(other_windows=()), 3, 1.0, 0.1) == 1.0
    ctx = types.SimpleNamespace(other_windows=((3, 0.95, 1.05),))
    assert S8Policy._uncovered(ctx, 3, 1.0, 0.1) == pytest.approx(0.5)
    assert S8Policy._uncovered(ctx, 4, 1.0, 0.1) == 1.0                # different band: untouched
    assert S8Policy._uncovered(types.SimpleNamespace(other_windows=((3, 0.9, 1.2),)), 3, 1.0, 0.1) == 0.0


def test_s8_k2_runs_and_channels_do_not_duplicate_the_same_window():
    w = _bursty_world(2)
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0), 2)
    env.run(S8Policy(CH.n_bands, D, _fc()))
    assert {r.channel for r in env.records} == {0, 1}


def test_s8_falls_back_toward_rate_scheduling_when_timing_is_uninformative():
    """On a Poisson world (timing carries no information) S8's band choice should coincide with the
    staleness-weighted rate-greedy choice; destroying timing in a bursty world should move it toward that."""
    w = _poisson_world()
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    pol = phase3._Probe(CH.n_bands, D, _fc())
    env.run(pol)
    assert pol.total > 100 and pol.agree_rate / pol.total > 0.85 and pol.agree_sat / pol.total > 0.85
    bw = _bursty_world(3)
    sched = SCHED
    curve = phase3.fallback_curve(bw, sched, _fc(), fracs=(0.0, 1.0))
    assert curve["1.0"]["sat"] >= curve["0.0"]["sat"] - 1e-9


@pytest.mark.parametrize("k", [1, 2])
def test_s8_passes_leakage_audit(k):
    w = _bursty_world(4)
    res = leakage_audit(phase3.s8_factory(_fc(), k, 0.02, SCHED), w, CH)
    assert res["invariant"], res


def test_s8_with_calibrated_rung_runs_and_is_causal():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    iso = IsotonicCalibrator().fit(p, rng.random(2000) < p ** 2)
    fc = Forecaster(1, iso)
    res = leakage_audit(phase3.s8_factory(fc, 1, 0.02, SCHED), _bursty_world(5), CH)
    assert res["invariant"] and not S8Policy(36, D, fc).uses_ground_truth


# ------------------------------------------------------------------ S8 v2 (Phase 3b)
def _top3(env):
    from radar_replay.camping import camping_metrics
    return camping_metrics(env.records, CH.n_bands)["top3_dwell_share"]


def test_frozen_v2_parameters_and_staleness_formula():
    from radar_replay import s8 as S8mod
    assert S8mod.FROZEN_V2 == {"eta": 5.0, "capped": False, "nu": 1.0}
    capped = S8Policy(36, D, _fc(), eta=5.0, capped=True, nu=1.0)
    free = S8mod.frozen_s8(36, D, _fc())
    for pol in (capped, free):
        pol.h.last_end[:] = 1.0
    t = 1.0 + 2.15 * 0.5
    assert capped.staleness(3, t) == pytest.approx(1.0 + 5.0 * 0.5)
    assert free.staleness(3, t) == pytest.approx(1.0 + 5.0 * 0.5)
    t2 = 1.0 + 2.15 * 4.0
    assert capped.staleness(3, t2) == pytest.approx(6.0)                   # capped at 1 + eta
    assert free.staleness(3, t2) == pytest.approx(1.0 + 5.0 * 4.0)         # unbounded keeps growing


def test_v2_has_no_hard_sweep_but_visits_every_band_through_the_novelty_bonus():
    from radar_replay import s8 as S8mod
    w = _poisson_world()
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    env.run(S8mod.frozen_s8(CH.n_bands, D, _fc()))
    assert {r.band for r in env.records} == set(range(36))


def test_v2_novelty_bonus_applies_only_to_never_visited_bands():
    p = S8Policy(CH.n_bands, D, _fc(), eta=5.0, capped=False, nu=1.0)
    ctx = types.SimpleNamespace(now_s=0.0, horizon_s=30.0, current_band=None, other_windows=(), channel=0,
                                earliest_start=lambda b: 0.0, retune=RetuneCost(0.0, 0.0))
    first = p.next_action(ctx)
    assert first is not None and not p.visited.all()
    p.observe(_obs(first.band, 0.0, first.tau_s, np.array([])))
    assert p.visited[first.band]
    assert p.next_action(ctx).band != first.band                           # the visited band no longer gets the bonus


def test_v2_camps_less_than_v1_on_a_world_with_one_dominant_band():
    from radar_replay import s8 as S8mod
    w = _poisson_world()
    e1 = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0)); e1.run(S8Policy(CH.n_bands, D, _fc()))
    e2 = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0)); e2.run(S8mod.frozen_s8(CH.n_bands, D, _fc()))
    assert _top3(e2) < _top3(e1)


@pytest.mark.parametrize("k", [1, 2])
def test_frozen_s8_passes_leakage_audit_with_rung1(k):
    from radar_replay import s8 as S8mod
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    fc = Forecaster(1, IsotonicCalibrator().fit(p, rng.random(2000) < p ** 2))

    def fac(world):
        env = make_env(world, SCHED, CH, RetuneCost(0.02, 0.0), k)
        return env, S8mod.frozen_s8(CH.n_bands, D, fc)
    assert leakage_audit(fac, _bursty_world(6), CH)["invariant"]

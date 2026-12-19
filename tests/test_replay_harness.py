"""Leakage, K and retune-accounting tests for the replay harness."""
import dataclasses
import gc
import os
import types

import numpy as np
import pytest

from radar_replay import (
    Action, Channelization, InfeasibleAction, Observation, PolicyContext,
    ReplayEnv, RetuneCost, StareWorld,
)

CH = Channelization(width_mhz=500.0)  # 36 bands over [0, 18000]
TAU = (0.25, 0.5)                     # dyadic values: exact float boundaries
DURATION = 8.0


def make_world(seed=0, n=4000, labels=None):
    rng = np.random.default_rng(seed)
    toa = np.sort(rng.uniform(0.0, DURATION, n))
    freq = rng.uniform(5.0, 17999.0, n)
    d = np.column_stack([toa, freq, rng.uniform(0.1, 50, n),
                         rng.uniform(-180, 180, n), rng.uniform(-110, -20, n)])
    lab = rng.integers(0, 40, n) if labels is None else labels
    return StareWorld(d, lab, DURATION)


class ScriptedPolicy:
    """Adaptive, deterministic: next band depends on what it just intercepted."""

    def __init__(self, n_channels=1):
        self.log = []
        self.n_channels = n_channels
        self._next_band = {c: c for c in range(n_channels)}

    def next_action(self, ctx):
        k = ctx.channel
        b = self._next_band[k] % ctx.channelization.n_bands
        start = ctx.earliest_start(b)
        tau = ctx.dwell_set_s[0]
        if start + tau > ctx.horizon_s:
            return None
        return Action(band=b, start_s=start, tau_s=tau, channel=k)

    def observe(self, obs):
        self.log.append(obs)
        # depends only on intercepted data
        step = 1 + int(len(obs.pdws) % 5)
        self._next_band[obs.channel] = obs.band + step


# --------------------------------------------------------------------------
# Visibility
# --------------------------------------------------------------------------
def test_only_pdws_inside_executed_window_and_band_are_returned():
    w = make_world()
    env = ReplayEnv(w, CH, TAU)
    obs = env.execute(Action(band=3, start_s=1.0, tau_s=0.5))
    lo, hi = CH.edges(3)
    assert len(obs.pdws) > 0
    assert np.all(obs.pdws[:, 0] >= 1.0) and np.all(obs.pdws[:, 0] < 1.5)
    assert np.all(obs.pdws[:, 1] >= lo) and np.all(obs.pdws[:, 1] < hi)
    # nothing else in that window/band was dropped
    full = w._pdws
    expect = (full[:, 0] >= 1.0) & (full[:, 0] < 1.5) & (full[:, 1] >= lo) & (full[:, 1] < hi)
    assert len(obs.pdws) == int(expect.sum())


def test_leading_edge_boundaries_half_open():
    d = np.array([
        [1.00, 750.0, 1, 0, 0],    # exactly at s            -> visible
        [1.25, 750.0, 1, 0, 0],    # strictly inside         -> visible
        [1.50, 750.0, 1, 0, 0],    # exactly at s + tau      -> NOT visible (future)
        [1.25, 1000.0, 1, 0, 0],   # upper band edge (excl.) -> NOT visible in band 1
        [1.25, 500.0, 1, 0, 0],    # lower band edge (incl.) -> visible
        [0.99, 750.0, 1, 0, 0],    # before s                -> not visible
    ])
    d = d[np.argsort(d[:, 0], kind="stable")]
    w = StareWorld(d, np.arange(len(d)), DURATION)
    obs = ReplayEnv(w, CH, TAU).execute(Action(band=1, start_s=1.0, tau_s=0.5))
    assert sorted(obs.pdws[:, 0].tolist()) == [1.0, 1.25, 1.25]
    assert 1.5 not in obs.pdws[:, 0]


def test_policy_inputs_expose_no_ground_truth_fields():
    w = make_world()
    env = ReplayEnv(w, CH, TAU)
    obs = env.execute(Action(band=0, start_s=0.0, tau_s=0.5))
    ctx = env.context(0)
    banned = ("label", "emitter", "truth", "period", "idx", "index", "world", "future")
    for o in (obs, ctx):
        for f in dataclasses.fields(o):
            assert not any(b in f.name.lower() for b in banned), f.name
    assert obs.pdws.shape[1] == 5 and len(obs.columns) == 5
    assert not any(any(b in c.lower() for b in banned) for c in obs.columns)


def test_world_or_env_not_reachable_from_policy_objects():
    w = make_world()
    env = ReplayEnv(w, CH, TAU)
    obs = env.execute(Action(band=0, start_s=0.0, tau_s=0.5))
    ctx = env.context(0)
    seen, stack = set(), [obs, ctx]
    while stack:
        o = stack.pop()
        if id(o) in seen or isinstance(o, (type, types.ModuleType, types.FunctionType)):
            continue
        seen.add(id(o))
        assert not isinstance(o, (StareWorld, ReplayEnv)), type(o)
        if isinstance(o, np.ndarray):
            assert o.base is None  # a copy, not a view of the world's memory
            continue
        stack.extend(gc.get_referents(o))


def test_returned_pdws_are_read_only_copies():
    w = make_world()
    before = w._pdws.copy()
    env = ReplayEnv(w, CH, TAU)
    obs = env.execute(Action(band=2, start_s=0.0, tau_s=0.5))
    with pytest.raises(ValueError):
        obs.pdws[:, 0] = -1.0
    assert np.array_equal(w._pdws, before)


def test_counterfactual_invariance_future_pulses_and_labels():
    """Same policy, worlds differing only outside executed windows and in
    every label: the transcript of what the policy sees and does is identical."""
    wa = make_world(seed=1)
    env_a = ReplayEnv(wa, CH, TAU)
    pol_a = ScriptedPolicy()
    recs = env_a.run(pol_a)
    assert len(recs) > 10

    # Build world B: keep every pulse inside an executed window, replace all
    # others with different (random, future-heavy) pulses, scramble all labels.
    rng = np.random.default_rng(99)
    keep = np.zeros(len(wa), bool)
    for r in recs:
        keep[r._idx] = True
    inside = wa._pdws[keep]
    n_extra = 3000
    toa = rng.uniform(0, DURATION, n_extra)
    freq = rng.uniform(5, 17999, n_extra)
    extra = np.column_stack([toa, freq, rng.uniform(0.1, 50, n_extra),
                             rng.uniform(-180, 180, n_extra), rng.uniform(-110, -20, n_extra)])
    # drop extras that would land inside an executed window (would change what is seen)
    ok = np.ones(n_extra, bool)
    for r in recs:
        lo, hi = CH.edges(r.band)
        ok &= ~((extra[:, 0] >= r.start_s) & (extra[:, 0] < r.end_s)
                & (extra[:, 1] >= lo) & (extra[:, 1] < hi))
    allp = np.vstack([inside, extra[ok]])
    allp = allp[np.argsort(allp[:, 0], kind="stable")]
    wb = StareWorld(allp, rng.integers(1000, 2000, len(allp)), DURATION)
    assert len(wb) != len(wa)

    env_b = ReplayEnv(wb, CH, TAU)
    pol_b = ScriptedPolicy()
    recs_b = env_b.run(pol_b)

    assert [(r.channel, r.band, r.start_s, r.end_s) for r in recs] == \
           [(r.channel, r.band, r.start_s, r.end_s) for r in recs_b]
    assert len(pol_a.log) == len(pol_b.log)
    for oa, ob in zip(pol_a.log, pol_b.log):
        assert np.array_equal(oa.pdws, ob.pdws)


def test_infeasible_actions_rejected():
    env = ReplayEnv(make_world(), CH, TAU)
    for bad in (Action(band=-1, start_s=0, tau_s=0.5), Action(band=36, start_s=0, tau_s=0.5),
                Action(band=0, start_s=0, tau_s=0.3),          # tau not in D
                Action(band=0, start_s=7.75, tau_s=0.5),       # past horizon
                Action(band=0, start_s=0, tau_s=0.5, channel=1)):
        with pytest.raises(InfeasibleAction):
            env.execute(bad)
    assert env.records == []


# --------------------------------------------------------------------------
# Channelization
# --------------------------------------------------------------------------
@pytest.mark.parametrize("width,n", [(250.0, 72), (500.0, 36), (1000.0, 18)])
def test_channelizations_tile_the_range(width, n):
    c = Channelization(width)
    assert c.n_bands == n
    assert c.edges(0)[0] == 0.0 and c.edges(n - 1)[1] == 18000.0
    f = np.linspace(0.0, 18000.0, 7001)
    assert np.all(sum(c.contains(b, f).astype(int) for b in range(n)) == 1)


def test_500mhz_centres_match_tsrd_dwell_centres():
    assert [CH.centre(b) for b in (0, 1, 35)] == [250.0, 750.0, 17750.0]
    with pytest.raises(ValueError):
        Channelization(700.0)


# --------------------------------------------------------------------------
# Retune-time accounting
# --------------------------------------------------------------------------
def test_retune_cost_function():
    rho = RetuneCost(base_s=0.125, per_band_s=0.0625)
    assert rho(None, 5) == 0.0           # first tune free
    assert rho(4, 4) == 0.0              # same band free
    assert rho(4, 5) == 0.125 + 0.0625
    assert rho(5, 2) == 0.125 + 3 * 0.0625


def test_retune_blocks_early_start_and_is_accounted():
    rho = RetuneCost(base_s=0.25, per_band_s=0.0)
    env = ReplayEnv(make_world(), CH, TAU, retune=rho)
    env.execute(Action(band=0, start_s=0.0, tau_s=0.5))          # free initial tune
    with pytest.raises(InfeasibleAction):                          # needs 0.5 + 0.25
        env.execute(Action(band=1, start_s=0.5, tau_s=0.5))
    env.execute(Action(band=1, start_s=0.75, tau_s=0.5))          # exactly earliest: ok
    env.execute(Action(band=1, start_s=1.25, tau_s=0.25))         # same band: no retune
    env.execute(Action(band=1, start_s=1.75, tau_s=0.25))         # idle gap 0.25
    acc = env.time_accounting(0)
    assert acc["retune_s"] == 0.25
    assert acc["dwell_s"] == 0.5 + 0.5 + 0.25 + 0.25
    assert acc["idle_s"] == pytest.approx(0.25)                   # only the 1.5 -> 1.75 gap; retune gap is not idle
    assert acc["total_s"] == 2.0
    assert acc["retune_s"] + acc["dwell_s"] + acc["idle_s"] == pytest.approx(acc["total_s"])


def test_no_pulses_observed_during_retune():
    # Pulses placed in the retune gap must never be visible to the policy.
    d = np.array([[0.6, 750.0, 1, 0, 0], [0.8, 750.0, 1, 0, 0], [0.9, 750.0, 1, 0, 0]])
    w = StareWorld(d, [1, 2, 3], DURATION)
    env = ReplayEnv(w, CH, TAU, retune=RetuneCost(base_s=0.25))
    env.execute(Action(band=0, start_s=0.0, tau_s=0.5))
    obs = env.execute(Action(band=1, start_s=0.75, tau_s=0.25))
    assert obs.pdws[:, 0].tolist() == [0.8, 0.9]      # 0.6 fell in the 0.5-0.75 retune gap


def test_policy_context_earliest_start_includes_retune():
    env = ReplayEnv(make_world(), CH, TAU, retune=RetuneCost(0.25, 0.125))
    env.execute(Action(band=2, start_s=0.0, tau_s=0.5))
    ctx = env.context(0)
    assert ctx.now_s == 0.5 and ctx.current_band == 2
    assert ctx.earliest_start(2) == 0.5
    assert ctx.earliest_start(4) == 0.5 + 0.25 + 2 * 0.125


@pytest.mark.parametrize("base", [0.0, 0.0625, 0.125, 0.25])
def test_rho_sweep_reduces_dwell_count_monotonically(base):
    counts = []
    for b in (0.0, base, base * 2):
        env = ReplayEnv(make_world(), CH, TAU, retune=RetuneCost(base_s=b))
        counts.append(len(env.run(ScriptedPolicy())))
    assert counts[0] >= counts[1] >= counts[2]


# --------------------------------------------------------------------------
# Channel count K
# --------------------------------------------------------------------------
def test_default_is_single_receiver():
    env = ReplayEnv(make_world(), CH, TAU)
    assert env.n_channels == 1 and env.context(0).n_channels == 1
    with pytest.raises(InfeasibleAction):
        env.execute(Action(band=0, start_s=0, tau_s=0.5, channel=1))
    with pytest.raises(ValueError):
        ReplayEnv(make_world(), CH, TAU, n_channels=0)


def test_k2_channels_have_independent_clocks_and_retune_state():
    rho = RetuneCost(base_s=0.25)
    env = ReplayEnv(make_world(), CH, TAU, retune=rho, n_channels=2)
    env.execute(Action(band=0, start_s=0.0, tau_s=0.5, channel=0))
    env.execute(Action(band=10, start_s=0.0, tau_s=0.25, channel=1))   # same time, other receiver
    assert env.context(0).now_s == 0.5 and env.context(1).now_s == 0.25
    assert env.context(1).current_band == 10 and env.context(0).current_band == 0
    # retune on ch1 is relative to ch1's band (10), not ch0's
    with pytest.raises(InfeasibleAction):
        env.execute(Action(band=0, start_s=0.25, tau_s=0.25, channel=1))
    env.execute(Action(band=0, start_s=0.5, tau_s=0.25, channel=1))
    assert env.time_accounting(0)["retune_s"] == 0.0
    assert env.time_accounting(1)["retune_s"] == 0.25


def test_k2_closed_loop_serves_earliest_free_channel_and_covers_horizon():
    env = ReplayEnv(make_world(), CH, TAU, n_channels=2)
    pol = ScriptedPolicy(n_channels=2)
    recs = env.run(pol)
    assert {r.channel for r in recs} == {0, 1}
    for k in (0, 1):
        rk = [r for r in recs if r.channel == k]
        assert all(a.end_s <= b.start_s + 1e-12 for a, b in zip(rk, rk[1:]))
    # two receivers see at least as many dwell-seconds as one
    env1 = ReplayEnv(make_world(), CH, TAU)
    recs1 = env1.run(ScriptedPolicy())
    assert sum(r.end_s - r.start_s for r in recs) >= sum(r.end_s - r.start_s for r in recs1)


def test_k2_observation_tagged_with_channel_and_no_cross_channel_leak():
    w = make_world()
    env = ReplayEnv(w, CH, TAU, n_channels=2)
    o0 = env.execute(Action(band=0, start_s=0.0, tau_s=0.5, channel=0))
    o1 = env.execute(Action(band=20, start_s=0.0, tau_s=0.5, channel=1))
    assert (o0.channel, o1.channel) == (0, 1)
    assert np.all(o0.pdws[:, 1] < 500.0) and np.all(o1.pdws[:, 1] >= 10000.0)


def test_policy_acting_on_wrong_channel_is_rejected():
    class Bad:
        def next_action(self, ctx):
            return Action(band=0, start_s=ctx.now_s, tau_s=0.25, channel=1 - ctx.channel)
        def observe(self, obs):
            pass
    with pytest.raises(InfeasibleAction):
        ReplayEnv(make_world(), CH, TAU, n_channels=2).run(Bad())


# --------------------------------------------------------------------------
# Post-hoc scoring is the only door to ground truth
# --------------------------------------------------------------------------
def test_post_hoc_scorer_returns_labels_only_for_intercepted_pulses():
    w = make_world(labels=np.arange(4000) + 10_000)
    env = ReplayEnv(w, CH, TAU)
    obs = env.execute(Action(band=3, start_s=1.0, tau_s=0.5))
    sc = env.post_hoc_scorer()
    labs = sc.labels_seen(env.records[0])
    assert len(labs) == len(obs.pdws) and np.all(labs >= 10_000)
    assert sc.emitters_seen() == set(labs.tolist())


# --------------------------------------------------------------------------
# Real data smoke test (skipped when the sample is not present)
# --------------------------------------------------------------------------
REAL = os.path.join("data", "tsrd_raw", "stare", "train_stare", "config_1.h5")


@pytest.mark.skipif(not os.path.exists(REAL), reason="TSRD stare sample not downloaded")
def test_real_stare_world_conservation_and_visibility():
    w = StareWorld.from_h5(REAL)
    assert w.duration_s == 30.0 and len(w) == 706114
    env = ReplayEnv(w, Channelization(500.0), (0.05, 0.1))

    class Sweep:
        def __init__(self): self.n = 0; self.maxlen = 0
        def next_action(self, ctx):
            b = int(ctx.now_s / 0.05) % ctx.channelization.n_bands
            return Action(band=b, start_s=ctx.now_s, tau_s=0.05) if ctx.now_s + 0.05 <= ctx.horizon_s + 1e-9 else None
        def observe(self, obs):
            self.n += len(obs.pdws)
            lo, hi = Channelization(500.0).edges(obs.band)
            assert np.all((obs.pdws[:, 0] >= obs.start_s) & (obs.pdws[:, 0] < obs.end_s))
            assert np.all((obs.pdws[:, 1] >= lo) & (obs.pdws[:, 1] <= hi))

    pol = Sweep()
    recs = env.run(pol)
    assert pol.n == sum(r.n_pdws for r in recs)
    assert pol.n < len(w)  # a narrowband sweep must not see the whole capture


def test_post_hoc_scorer_deduplicates_pulses_across_channels():
    d = np.array([[0.1, 750.0, 1, 0, 0], [0.2, 750.0, 1, 0, 0], [0.3, 750.0, 1, 0, 0],
                  [0.4, 20.0, 1, 0, 0]])
    w = StareWorld(d, [7, 7, 8, 9], DURATION)
    env = ReplayEnv(w, CH, TAU, n_channels=2)
    o0 = env.execute(Action(band=1, start_s=0.0, tau_s=0.25, channel=0))  # pulses 0, 1
    o1 = env.execute(Action(band=1, start_s=0.0, tau_s=0.5, channel=1))   # pulses 0, 1, 2
    assert len(o0.pdws) == 2 and len(o1.pdws) == 3      # policy-side views stay independent
    sc = env.post_hoc_scorer()
    assert sc.n_unique_pulses() == 3
    assert sc.n_duplicate_intercepts() == 2
    assert sorted(sc.unique_labels().tolist()) == [7, 7, 8]
    assert sc.emitters_seen() == {7, 8}

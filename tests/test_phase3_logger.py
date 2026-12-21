"""Task 3.1: censoring logic, propensity bounds, IPW."""
import numpy as np
import pytest

from radar_replay import Channelization, RetuneCost, StareWorld
from radar_replay.fidelity import NativeSchedule
from radar_replay.baselines import make_policy
from radar_replay.headroom import make_env
from radar_replay.logger import (CENSORED, LOWER_BOUND, POSITIVE, ProbeMixture, ipw_weights, nested_candidates,
                                 window_labels)
from radar_replay import phase3

CH = Channelization(500.0)
D = (0.05, 0.1)
SCHED = NativeSchedule(CH.f_min_mhz + CH.width_mhz * (np.arange(36) + 0.5),
                       np.array([0.1] * 7 + [0.05] * 29))   # same dwell set as the native D1 = {0.05, 0.1}


def _by_window(labels):
    return {tuple(round(x, 9) for x in l["window"]): l for l in labels}


def test_censoring_and_lower_bound_semantics():
    toa = np.array([1.02])                                   # one pulse in the executed dwell [1.0, 1.1) of band 3
    cands = [(3, 1.0, 1.05), (3, 1.05, 1.1),                 # inside: with pulse / silent
             (3, 0.975, 1.025), (3, 1.075, 1.125),           # partial overlap: pulse in overlap / silent overlap
             (3, 1.2, 1.25),                                 # disjoint
             (4, 1.0, 1.05)]                                 # other band
    lab = _by_window(window_labels(3, 1.0, 1.1, toa, cands))
    assert lab[(3, 1.0, 1.05)]["status"] == POSITIVE and lab[(3, 1.0, 1.05)]["value"] == 1.0
    silent = lab[(3, 1.05, 1.1)]
    assert silent["status"] == CENSORED and np.isnan(silent["value"])          # NOT 0
    assert lab[(3, 0.975, 1.025)]["status"] == LOWER_BOUND and lab[(3, 0.975, 1.025)]["value"] == 1.0
    assert lab[(3, 1.075, 1.125)]["status"] == LOWER_BOUND and lab[(3, 1.075, 1.125)]["value"] == 0.0
    assert (3, 1.2, 1.25) not in lab and (4, 1.0, 1.05) not in lab
    # silence never produces an exact zero label anywhere
    assert not any(l["status"] != LOWER_BOUND and l["value"] == 0.0 for l in lab.values())


def test_silent_dwell_yields_no_positive_and_no_exact_zero():
    labs = window_labels(5, 2.0, 2.1, np.array([]), nested_candidates(5, 2.0, 0.1, D))
    assert labs and all(l["status"] in (CENSORED, LOWER_BOUND) for l in labs)
    assert all(np.isnan(l["value"]) for l in labs if l["status"] == CENSORED)
    assert all(l["value"] == 0.0 for l in labs if l["status"] == LOWER_BOUND)


def test_nested_candidates_exclude_the_executed_window_itself():
    c = nested_candidates(2, 1.0, 0.1, D)
    assert (2, 1.0, 1.1) not in c
    assert (2, 1.0, 1.05) in c and (2, 1.05, 1.1) in c


def _world(seed=0):
    rng = np.random.default_rng(seed)
    n = 8000
    t = np.sort(rng.uniform(0, 12, n))
    f = rng.uniform(5, 17999, n)
    return StareWorld(np.column_stack([t, f, np.ones(n), np.zeros(n), np.full(n, -60.0)]), rng.integers(0, 9, n), 12.0)


def _run(world, eps, base="S0", seed=0):
    env = make_env(world, SCHED, CH, RetuneCost(0.0, 0.0))
    rows = []
    mix = ProbeMixture(make_policy(base, CH, D, SCHED, seed), eps, CH.n_bands, D, seed)
    rec = phase3._Recorder(mix, CH.n_bands, D, 0, 0, rows)
    env.run(rec)
    return phase3.to_arrays(rows), rec


def test_executed_dwell_binary_label_is_separate_and_certified():
    d, rec = _run(_world(), 0.05)
    assert np.array_equal(d["y"], (d["n"] > 0).astype(float))                # certified label = 1[n >= 1]
    assert rec.aux[CENSORED] > 0 and rec.aux[POSITIVE] > 0                     # auxiliary labels counted separately
    assert set(np.unique(d["y"])) <= {0.0, 1.0}


@pytest.mark.parametrize("eps", [0.0, 0.02, 0.05])
def test_propensity_bounds_and_probe_rate(eps):
    d, _ = _run(_world(1), eps)
    nA = CH.n_bands * len(D)
    lo, hi = eps / nA, 1.0 - eps + eps / nA
    assert np.all(d["mu"] >= lo - 1e-15) and np.all(d["mu"] <= hi + 1e-15)
    probes = d["probe"] == 1
    if eps == 0:
        assert not probes.any() and np.all(d["mu"] == 1.0)
    else:
        assert np.allclose(d["mu"][probes], eps / nA)                          # exact propensity of a probe arm
        assert np.allclose(d["mu"][~probes], 1.0 - eps + eps / nA)


def test_propensities_sum_to_one_over_arms():
    mix = ProbeMixture(object(), 0.05, 36, D)
    base = (7, 0.05)
    arms = [(b, t) for b in range(36) for t in D]
    assert sum(mix.propensity(a, base) for a in arms) == pytest.approx(1.0)


def test_ipw_weights_bounded_by_inverse_eps0():
    nA = 72
    for eps in (0.02, 0.05, 0.2, 1.0):
        mix = ProbeMixture(object(), eps, 36, D)
        mu = np.array([mix.propensity((0, 0.05), (1, 0.05)), mix.propensity((1, 0.05), (1, 0.05))])
        assert np.all(ipw_weights(mu, nA, 0.02) <= 1.0 / 0.02 + 1e-9)
        assert ipw_weights(mu, nA, 0.02)[0] == pytest.approx(min(1.0 / (nA * mu[0]), 50.0))


def test_ipw_recovers_balanced_target_mean():
    """Behavior over-samples one arm; plain mean is biased, importance-ratio weights are not."""
    rng = np.random.default_rng(0)
    nA, eps = 72, 0.05
    p_true = rng.uniform(0.05, 0.9, nA)                    # success prob per arm; target = uniform over arms
    base = 3
    n = 400_000
    probe = rng.random(n) < eps
    arm = np.where(probe, rng.integers(0, nA, n), base)
    y = rng.random(n) < p_true[arm]
    mu = (1 - eps) * (arm == base) + eps / nA
    w = ipw_weights(mu, nA, 0.02)
    est = np.sum(w * y) / np.sum(w)
    assert est == pytest.approx(p_true.mean(), abs=0.01)
    assert abs(y.mean() - p_true.mean()) > 0.03            # the naive mean is visibly biased

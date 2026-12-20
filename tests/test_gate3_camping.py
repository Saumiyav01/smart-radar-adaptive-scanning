"""Gate 3: S3 (EWMA-greedy band-rate policy) and camping diagnostics."""
import numpy as np
import pytest

from radar_replay import Channelization, ReplayEnv, RetuneCost, StareWorld
from radar_replay.camping import ETA, T_REF_S, S3Policy, camping_metrics

CH = Channelization(500.0)
TAU = (0.05, 0.1)
DUR = 20.0


def _world(seed=0, dense_band=3, n_dense=40000, n_sparse=60):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    # one busy emitter in a single band, plus one rare emitter in each of several other bands
    t = np.sort(rng.uniform(0, DUR, n_dense))
    f = rng.uniform(CH.edges(dense_band)[0], CH.edges(dense_band)[1] - 1, n_dense)
    rows.append(np.column_stack([t, f, np.ones(n_dense), np.zeros(n_dense), np.full(n_dense, -50.0)]))
    labs.append(np.zeros(n_dense, int))
    for e, b in enumerate((10, 15, 20, 25), start=1):
        t = np.sort(rng.uniform(0, DUR, n_sparse))
        f = rng.uniform(CH.edges(b)[0], CH.edges(b)[1] - 1, n_sparse)
        rows.append(np.column_stack([t, f, np.ones(n_sparse), np.zeros(n_sparse), np.full(n_sparse, -50.0)]))
        labs.append(np.full(n_sparse, e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], DUR)


def test_locked_parameters():
    assert (ETA, T_REF_S) == (1.0, 2.15)


def test_staleness_weight_formula():
    p = S3Policy(36, 0.05)
    p.last_end[:] = 5.0
    assert p.staleness(5.0) == pytest.approx(np.ones(36))
    assert p.staleness(5.0 + 2.15 / 2) == pytest.approx(np.full(36, 1.5))
    assert p.staleness(5.0 + 2.15) == pytest.approx(np.full(36, 2.0))
    assert p.staleness(100.0) == pytest.approx(np.full(36, 2.0))      # capped at 1 + eta


def test_initial_sweep_visits_every_band_in_index_order_then_exploits():
    w = _world()
    env = ReplayEnv(w, CH, TAU)
    env.run(S3Policy(CH.n_bands, 0.05))
    first = [r.band for r in env.records[:CH.n_bands]]
    assert first == list(range(CH.n_bands))


def test_s3_camps_on_the_busy_band_and_loses_coverage_vs_native_cycle():
    from radar_replay.fidelity import NativeSchedule
    from radar_replay.headroom import emitter_outcomes, run_s0, summarize
    w = _world()
    env = ReplayEnv(w, CH, TAU)
    env.run(S3Policy(CH.n_bands, 0.05))
    m = camping_metrics(env.records, CH.n_bands)
    assert m["top1_dwell_share"] > 0.4 and m["band_entropy_norm"] < 0.6
    sched = NativeSchedule(CH.f_min_mhz + CH.width_mhz * (np.arange(36) + 0.5), np.full(36, 0.05))
    s0 = run_s0(w, sched, CH, RetuneCost())
    sc3, sc0 = env.post_hoc_scorer(), s0.post_hoc_scorer()
    assert sc3.n_unique_pulses() > sc0.n_unique_pulses()                  # higher yield ...
    assert summarize(emitter_outcomes(env, w))["poi"] <= summarize(emitter_outcomes(s0, w))["poi"]  # ... not more coverage


def test_s3_is_causal_counterfactual_invariance():
    wa = _world(seed=2)
    ea = ReplayEnv(wa, CH, TAU)
    ea.run(S3Policy(CH.n_bands, 0.05))
    recs = ea.records
    keep = np.zeros(len(wa), bool)
    for r in recs:
        keep[r._idx] = True
    rng = np.random.default_rng(7)
    extra = np.column_stack([rng.uniform(0, DUR, 5000), rng.uniform(5, 17999, 5000), np.ones(5000),
                             np.zeros(5000), np.full(5000, -50.0)])
    ok = np.ones(5000, bool)
    for r in recs:
        lo, hi = CH.edges(r.band)
        ok &= ~((extra[:, 0] >= r.start_s) & (extra[:, 0] < r.end_s) & (extra[:, 1] >= lo) & (extra[:, 1] < hi))
    allp = np.vstack([wa._pdws[keep], extra[ok]])
    allp = allp[np.argsort(allp[:, 0], kind="stable")]
    wb = StareWorld(allp, rng.integers(500, 900, len(allp)), DUR)
    eb = ReplayEnv(wb, CH, TAU)
    eb.run(S3Policy(CH.n_bands, 0.05))
    assert [(r.band, r.start_s, r.end_s) for r in recs] == [(r.band, r.start_s, r.end_s) for r in eb.records]


def test_s3_respects_retune_cost_and_horizon():
    w = _world()
    env = ReplayEnv(w, CH, TAU, retune=RetuneCost(0.02, 0.0))
    env.run(S3Policy(CH.n_bands, 0.05))
    prev = None
    for r in env.records:
        if prev is not None:
            assert r.start_s - prev.end_s >= (0.02 if r.band != prev.band else 0.0) - 1e-12
        assert r.end_s <= DUR + 1e-12
        prev = r


def test_camping_metrics_values():
    class R:  # minimal record stand-in
        def __init__(self, b, s, e): self.band, self.start_s, self.end_s = b, s, e
    recs = [R(0, 0, 0.5), R(0, 0.5, 1.0), R(1, 1.0, 1.5), R(2, 1.5, 2.0)]
    m = camping_metrics(recs, 4)
    assert m["top1_dwell_share"] == pytest.approx(0.5)
    assert m["top3_dwell_share"] == pytest.approx(1.0)
    assert m["bands_visited"] == 3
    uniform = camping_metrics([R(b, b, b + 1) for b in range(4)], 4)
    assert uniform["band_entropy_norm"] == pytest.approx(1.0)

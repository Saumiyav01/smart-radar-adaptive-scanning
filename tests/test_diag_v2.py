import os

import numpy as np
import pytest

from radar_replay import diag_v2 as D
from radar_replay import e5


def _obs(band, s, e, toas):
    import types
    arr = np.column_stack([toas, np.full(len(toas), band * 500 + 250.0), np.ones(len(toas)), np.zeros(len(toas)), np.zeros(len(toas))]) if len(toas) else np.empty((0, 5))
    return types.SimpleNamespace(band=band, start_s=s, end_s=e, pdws=arr)


def test_phase_locked_recovers_a_known_period_from_sparse_ticks():
    rng = np.random.default_rng(0)
    P, phi = 0.3317, 0.071
    k = np.sort(rng.choice(np.arange(0, 180), 14, replace=False))
    ticks = phi + k * P + rng.normal(0, 0.002, len(k))
    est = D.PhaseLockedForecaster.estimate(ticks)
    assert est is not None and abs(est[0] - P) < 0.0006
    assert D.PhaseLockedForecaster.estimate(ticks[:3]) is None                    # too few ticks


def test_phase_locked_flags_windows_that_hold_a_predicted_tick():
    pl = D.PhaseLockedForecaster(36)
    P, phi = 0.4, 0.05
    for t in phi + P * np.array([0, 3, 4, 9, 12, 20]):
        pl.update(_obs(2, t - 0.01, t + 0.05, np.array([t])))
    assert pl.est[2] is not None and abs(pl.est[2][0] - P) < 0.001
    pl.predict(2, phi + P * 30 - 0.01, 0.05)
    assert pl._pending == (2, True)
    pl.predict(2, phi + P * 30 + 0.12, 0.05)                                         # between ticks
    assert pl._pending == (2, False)
    pl.predict(7, 5.0, 0.05)                                                         # a band with no estimate
    assert pl._pending == (7, None)


def test_phase_locked_never_uses_pulses_it_did_not_intercept():
    pl = D.PhaseLockedForecaster(36)
    assert pl.est[3] is None and pl.ticks[3] == []
    assert 0.0 < pl.predict(3, 1.0, 0.05) < 1.0


def test_dense_history_is_causal():
    w = e5.make_world(1.0, 0.0, 1000)
    dh = D.DenseHistory(w)
    band = int(np.floor(w._pdws[0, 1] / 500))
    s = 20.0
    p_before = dh.p0(band, s, 0.05)
    d = w._pdws.copy()
    late = d[:, 0] >= s
    d[late, 0] = np.clip(d[late, 0] + 0.37, 0, 59.9)                                 # move every pulse at or after s
    o = np.argsort(d[:, 0], kind="stable")
    from radar_replay import StareWorld
    w2 = StareWorld(d[o], w._labels[o], w.duration_s)
    assert D.DenseHistory(w2).p0(band, s, 0.05) == pytest.approx(p_before)


def test_reliability_bins_partition_the_windows():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    r = D.reliability(p, (rng.random(500) < p).astype(float))
    assert sum(b["n"] for b in r) == 500 and len(r) == 10


@pytest.mark.skipif(not os.path.exists("data/tsrd_raw/scan/train_scan/config_1.h5"), reason="TSRD native scan file (gated data) absent")
def test_key_diagnostic_finding_holds_on_one_development_world():
    r = D.forecaster_job((0.5, 0.0, 1000))
    pw = r["per_world"]
    assert pw["a_rung0"]["pi"] < 2 and pw["b_rung1"]["pi"] < 2          # sparse observation: the locked forecaster stays below the premise
    assert pw["c_dense_rung1"]["pi"] > 2                                # the same model with dense history clears it
    assert pw["c_dense_rung1"]["auroc"] > pw["b_rung1"]["auroc"]
    assert pw["clairvoyant"]["auroc"] == 1.0

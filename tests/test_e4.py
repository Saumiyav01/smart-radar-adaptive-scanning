import numpy as np
import pytest

from radar_replay import StareWorld, e4
from radar_replay import phase3 as P3
from radar_replay.actions import Channelization, RetuneCost
from radar_replay.baselines import make_policy
from radar_replay.calibration import ece_binned
from radar_replay.fidelity import NativeSchedule
from radar_replay.headroom import make_env
from radar_replay.logger import ProbeMixture, ipw_weights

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


def test_t1_bound_values_and_monotonicity():
    assert e4.t1_bound(100) == pytest.approx(np.sqrt(10 * np.log(20 / 0.05) / 200))      # ln(2B/delta) = ln 400
    assert e4.t1_bound(25) > 1.0 and e4.t1_bound(800) < 0.2                            # vacuous for small m, informative later
    assert all(e4.t1_bound(a) > e4.t1_bound(b) for a, b in zip((25, 50, 100), (50, 100, 200)))


def test_t1_check_holds_for_calibrated_and_fails_for_miscalibrated_forecasts():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    good = e4.t1_check(p, (rng.random(20000) < p).astype(float), np.random.default_rng(1), sizes=(100, 400, 800), n_sub=200)
    assert good["holds"] and good["loglog_slope"] < -0.2
    bad = e4.t1_check(p, (rng.random(20000) < np.clip(p + 0.4, 0, 1)).astype(float), np.random.default_rng(1), sizes=(800,), n_sub=200)
    assert not bad["holds"]                                   # a 0.4 shift is far outside the bound at m = 800


def test_ess_properties():
    assert e4.ess(np.ones(50)) == pytest.approx(50.0)
    assert e4.ess(np.r_[np.ones(10), 100.0]) < 11
    assert e4.ess([]) == 0.0
    w = np.r_[np.full(90, 0.5), np.full(10, 50.0)]
    assert e4.ess(w) >= w.sum() / w.max() - 1e-9 and e4.ess(w) <= len(w)


@pytest.mark.parametrize("eps", [0.02, 0.05])
def test_importance_ratio_is_bounded_by_inverse_eps_in_a_real_run(eps):
    w = _world(1)
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    rows = []
    mix = ProbeMixture(make_policy("S1", CH, D, SCHED, 0), eps, CH.n_bands, D, seed=3)
    env.run(P3._Recorder(mix, CH.n_bands, D, 0, 0, rows))
    d = P3.to_arrays(rows)
    ratio = (1.0 / e4.N_ARMS) / d["mu"]
    assert ratio.max() <= 1.0 / eps + 1e-9
    wts = ipw_weights(d["mu"], e4.N_ARMS, 0.02)
    assert wts.max() <= 50.0 + 1e-9 and e4.ess(wts) >= wts.sum() / 50.0 - 1e-9


def test_aux_recorder_never_codes_silence_as_zero():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 14.0, 6000))                       # busy band 1 (750 MHz): S0 dwells there for 0.1 s
    d = np.column_stack([t, rng.uniform(505, 995, len(t)), np.ones(len(t)), np.zeros(len(t)), np.full(len(t), -60.0)])
    w = StareWorld(d, np.zeros(len(t), int), 14.0)
    env = make_env(w, SCHED, CH, RetuneCost(0.02, 0.0))
    rows = []
    rec = e4.AuxRecorder(ProbeMixture(make_policy("S0", CH, D, SCHED, 0), 0.0, CH.n_bands, D, seed=0), CH.n_bands, D, 0, 9, rows)
    env.run(rec)
    aux = np.array(rec.aux_rows, float)
    status, value = aux[:, 1].astype(int), aux[:, 2]
    assert (status == e4.STATUS["positive"]).any() and (status == e4.STATUS["censored"]).any()
    assert np.all(np.isnan(value[status == e4.STATUS["censored"]]))            # censored silence carries no label
    assert np.all(value[status == e4.STATUS["positive"]] == 1.0)
    assert np.all(np.isin(value[status == e4.STATUS["lower_bound"]], [0.0, 1.0]))
    assert np.all((aux[:, 0] >= 0) & (aux[:, 0] <= 1))


def _fake_result(i, rng):
    n = 200
    p0 = rng.uniform(0, 1, n)
    y = (rng.random(n) < p0).astype(float)
    mk = lambda: {"p0": p0, "y": y, "mu": np.full(n, 0.98), "probe": (rng.random(n) < 0.1).astype(int), "tau": np.full(n, 0.05),
                  "band": np.zeros(n, int), "n": y.astype(int)}
    run = {"summary": {"J": 0.9, "poi": 0.9, "mean_ttfi_s": 3.0}, **mk()}
    return {"scene": f"s{i}", "runs": {0.02: run, 0.05: run, 0.0: run, 1.0: run}, "s0": mk(),
            "aux": {"p0": rng.uniform(0, 1, 300), "status": rng.integers(0, 3, 300), "value": rng.choice([0.0, 1.0], 300)}}


def test_cross_fitting_covers_every_scene_once_and_censoring_aware_source_is_degenerate():
    rng = np.random.default_rng(0)
    res = [_fake_result(i, rng) for i in range(10)]
    folds = np.arange(10) % 5
    preds, y, ntr = e4.build_sources(res, folds, None)
    expect = sum(((r["runs"][e]["probe"] == 1).sum() for r in res for e in (0.02, 0.05)))
    assert len(y) == expect and all(len(v) == len(y) for v in preds.values())
    assert np.allclose(preds["B_aux_censoring_aware"], 1.0)                      # only positives -> cannot identify probabilities
    assert ntr["B_aux_censoring_aware"] < ntr["B_aux_naive_censored_as_0"]
    assert ece_binned(preds["C_probe_audit"], y) < ece_binned(preds["B_aux_censoring_aware"], y)

import csv
import json
import os

import numpy as np
import pytest

from radar_replay import d1, e5, e5_analysis
from radar_replay.predictability import gain_curve_index


def test_world_is_deterministic_and_has_the_declared_structure():
    a, b = e5.make_world(1.0, 0.0, 7), e5.make_world(1.0, 0.0, 7)
    assert np.array_equal(a._pdws, b._pdws) and a.duration_s == e5.T_S
    assert not np.array_equal(a._pdws, e5.make_world(1.0, 0.0, 8)._pdws)
    band = np.floor(a._pdws[:, 1] / 500.0).astype(int)
    assert len(np.unique(band)) <= e5.N_ACTIVE_BANDS and np.all(np.diff(a._pdws[:, 0]) >= 0)
    assert len(np.unique(a._labels)) <= e5.N_ACTIVE_BANDS * e5.EMITTERS_PER_BAND


def test_comb_is_periodic_without_jitter_and_poisson_control_keeps_counts_but_not_timing():
    w = e5.make_world(1.0, 0.0, 3)
    c = e5.make_world(1.0, 0.0, 3, periodic=False)
    lab = int(w._labels[0])                                      # an emitter that is on from t = 0 (first of its band)
    gaps = np.diff(w._pdws[w._labels == lab, 0])
    assert gaps.std() < 1e-9 and 0.2 <= gaps[0] <= 0.8            # exact comb, period in range
    assert np.array_equal(np.bincount(w._labels), np.bincount(c._labels))      # same pulse count per emitter
    cg = np.diff(c._pdws[c._labels == lab, 0])
    assert cg.std() > 5 * gaps.std() + 0.01                       # control has no comb
    jit = e5.make_world(1.0, 0.1, 3)
    assert np.diff(jit._pdws[jit._labels == lab, 0]).std() > 1e-4


def test_clairvoyant_forecaster_returns_the_true_window_outcome_and_has_large_pi():
    w = e5.make_world(0.5, 0.0, 5)
    fc = e5.ClairvoyantForecaster(w)
    t = w._pdws[0, 0]
    b = int(w._pdws[0, 1] // 500)
    p = fc.predict_many(None, [(b, t - 1e-9, 0.05), (b, t - 5.0, 1e-9 + 0.0001), (35 if b != 35 else 34, t, 0.05)], 0.0)
    assert p[0] == 1.0 and p[2] in (0.0, 1.0)
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.07).astype(float)
    assert gain_curve_index(y, y, np.full(5000, 0.05))["Pi"] > 10                 # perfect forecast of a rare event


def _cell(duty, jitter, rho, pi, w, wcl):
    ci = lambda lo: {"mean": lo + 0.01, "ci95": [lo, lo + 0.02], "n": 12}
    return {"duty": duty, "jitter": jitter, "rho": rho, "pi_rung1": pi, "high_pi": pi >= 2.0, "matched_rho": rho <= 0.02,
            "s8_wins": w, "s8cl_wins": wcl, "pi_clairvoyant": 14.0}


def test_theorem3_verdict_logic():
    none_high = [_cell(0.5, 0.0, 0.0, 1.3, False, True), _cell(1.0, 0.0, 0.02, 1.2, False, True), _cell(1.0, 0.1, 0.05, 1.2, False, False)]
    v = e5_analysis.verdict(none_high)
    assert v["A_locked_S8_rung1"]["holds"] is None and "not testable" in v["A_locked_S8_rung1"]["verdict"]
    assert v["B_clairvoyant_forecaster_diagnostic"]["holds"] is True            # the rho = 0.05 cell is outside the matched set
    some_high = [_cell(0.5, 0.0, 0.0, 3.0, True, True), _cell(1.0, 0.0, 0.02, 2.5, False, True)]
    assert e5_analysis.verdict(some_high)["A_locked_S8_rung1"]["holds"] is False
    assert e5_analysis.verdict([_cell(0.5, 0.0, 0.0, 3.0, True, False)])["B_clairvoyant_forecaster_diagnostic"]["holds"] is False
    assert e5_analysis.verdict([_cell(0.5, 0.0, 0.0, 3.0, True, True)])["A_locked_S8_rung1"]["holds"] is True


@pytest.mark.skipif(not os.path.exists("data/tsrd_raw/scan/train_scan/config_1.h5"), reason="TSRD native scan file (gated data) absent")
def test_pi_job_runs_on_a_synthetic_world():
    r = e5.job(("pi", 0.5, 0.0, 1000, 0.0))
    assert r["kind"] == "pi" and r["pi_clairvoyant"] > 3 and 0 < r["hit_rate"] < 1 and r["n_windows"] > 500


# ------------------------------------------------------------------ D1
def _write_e1(tmp, J):
    with open(tmp / "e1_headline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "policy", "J", "poi", "mean_ttfi_s", "dwell_eff", "top3_dwell_share", "yield_pulses"])
        w.writeheader()
        for p, vals in J.items():
            for i, v in enumerate(vals):
                w.writerow({"scene": f"s{i}", "policy": p, "J": v, "poi": 0.9, "mean_ttfi_s": 3.0, "dwell_eff": 0.7, "top3_dwell_share": 0.2, "yield_pulses": 100})


def test_d1_terms_sum_to_the_total_exactly(tmp_path):
    rng = np.random.default_rng(0)
    J = {p: list(rng.uniform(0.7, 1.0, 12)) for p in d1.POLS}
    _write_e1(tmp_path, J)
    scenes, Jd, t = d1.scene_terms(d1.load(str(tmp_path)))
    assert len(scenes) == 12
    assert np.allclose(t["total_regret_S6_minus_S8"], t["future_knowledge_S6_minus_S7"] + t["association_S7_minus_S4"] + t["algorithm_S4_minus_S8"], atol=1e-15)
    assert np.allclose(t["total_regret_S6_minus_S8"], t["future_knowledge_S6_minus_S7"] + t["association_plus_algorithm_S7_minus_S8"], atol=1e-15)


def test_d1_share_ci_is_a_share():
    s = d1.share_ci([0.05, 0.06, 0.04], [0.1, 0.12, 0.08])
    assert s["mean"] == pytest.approx(0.5) and s["ci95"][0] <= 0.5 <= s["ci95"][1]


@pytest.mark.skipif(not os.path.exists("results/e1_headline.csv"), reason="E1 results absent")
def test_d1_on_the_real_e1_results_has_exact_identity():
    scenes, J, t = d1.scene_terms(d1.load("results"))
    assert len(scenes) == 29
    err = np.abs(t["total_regret_S6_minus_S8"] - t["future_knowledge_S6_minus_S7"] - t["association_S7_minus_S4"] - t["algorithm_S4_minus_S8"]).max()
    assert err < 1e-12

"""Calibration utilities: binned ECE, Monte Carlo null floor, window coverage."""
from __future__ import annotations

import numpy as np

N_BINS = 10
NULL_MC = 2000
NULL_QUANTILE = 0.95
COVERAGE_TARGET = 0.80


def ece_binned(p, y, n_bins: int = N_BINS) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return float("nan")
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def ece_null_floor(p, n_mc: int = NULL_MC, n_bins: int = N_BINS, q: float = NULL_QUANTILE, seed: int = 0) -> dict:
    """ECE a perfectly calibrated forecaster would exceed only (1 - q) of the time.

    Outcomes are simulated as Bernoulli(p_i) for the same forecasts and the same n, so the
    floor reflects finite-sample binning noise. Observed ECE <= floor is not evidence of miscalibration.
    """
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    sims = np.array([ece_binned(p, rng.random(len(p)) < p, n_bins) for _ in range(n_mc)])
    return {"floor": float(np.quantile(sims, q)), "mean": float(sims.mean()), "n": int(len(p)), "q": q, "n_mc": n_mc}


def window_coverage(covered) -> dict:
    c = np.asarray(covered, float)
    if len(c) == 0:
        return {"coverage": float("nan"), "n": 0, "deviation_from_target": float("nan")}
    return {"coverage": float(c.mean()), "n": int(len(c)),
            "deviation_from_target": float(c.mean() - COVERAGE_TARGET)}

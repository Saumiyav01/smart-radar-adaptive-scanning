"""Forecaster ladder for the dwell-level event  Y = 1[dwell (b, s, tau) intercepts >= 1 pulse].

All state is built from the receiver's own observations (causal). No emitter IDs, no unexecuted pulses.

Rung 0  empirical renewal-comb hazard:  P = 1 - exp(-int lambda_b) = 1 - S_b(e + tau) / S_b(e), where e is the
        time since the band's last intercepted pulse and S_b is the empirical survival function of the band's
        intercepted inter-pulse gaps (its peaks at PRI harmonics are the "comb"). Where the gap history is too
        thin or e lies beyond its support, the hazard falls back to the stationary rate: P = 1 - exp(-rate_b * tau).
Rung 1  Rung 0 followed by isotonic calibration, fit on an independent fold and then frozen.
Rung 2  challenger: gradient-boosted trees on [logit p1, timing features]; shipped only if it beats Rung 1.
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np

RATE_PRIOR_PULSES = 0.5
RATE_PRIOR_SECONDS = 1.0
SURV_PRIOR = 0.5
MIN_GAPS = 5
MAX_GAPS = 2000
HIT_ALPHA = 0.2
NO_PULSE_ELAPSED_S = 1.0e3
FEATURE_NAMES = ("p0", "log1p_elapsed", "log_tau", "log_rate", "hit_ewma", "log1p_n_gaps", "log1p_visits",
                 "staleness_excess", "mean_log10_gap", "std_log10_gap", "has_gaps")


class BandHistory:
    """Per-band summary of what the receiver itself intercepted."""

    def __init__(self, n_bands: int, t_ref_s: float = 2.15, eta: float = 1.0):
        self.nb, self.t_ref, self.eta = n_bands, t_ref_s, eta
        self.last_pulse = np.full(n_bands, np.nan)
        self.n_pulses = np.zeros(n_bands)
        self.dwell_s = np.zeros(n_bands)
        self.visits = np.zeros(n_bands)
        self.hit_ewma = np.full(n_bands, 0.5)
        self.last_end = np.zeros(n_bands)
        self._gaps = [deque(maxlen=MAX_GAPS) for _ in range(n_bands)]
        self._sorted = [None] * n_bands

    def update(self, obs) -> None:
        b = obs.band
        toa = obs.pdws[:, 0]
        self.visits[b] += 1
        self.dwell_s[b] += obs.end_s - obs.start_s
        self.n_pulses[b] += len(toa)
        self.hit_ewma[b] = (1 - HIT_ALPHA) * self.hit_ewma[b] + HIT_ALPHA * (len(toa) > 0)
        self.last_end[b] = obs.end_s
        if len(toa):
            new = []
            if np.isfinite(self.last_pulse[b]):
                new.append(toa[0] - self.last_pulse[b])
            if len(toa) > 1:
                new.extend(np.diff(toa).tolist())
            new = [g for g in new if g > 0]
            if new:
                self._gaps[b].extend(new)
                self._sorted[b] = None
            self.last_pulse[b] = toa[-1]

    def gaps(self, b) -> np.ndarray:
        if self._sorted[b] is None:
            self._sorted[b] = np.sort(np.fromiter(self._gaps[b], float, len(self._gaps[b])))
        return self._sorted[b]

    def rate(self, b) -> float:
        return (self.n_pulses[b] + RATE_PRIOR_PULSES) / (self.dwell_s[b] + RATE_PRIOR_SECONDS)

    def staleness(self, b, t) -> float:
        return 1.0 + self.eta * min(1.0, (t - self.last_end[b]) / self.t_ref)


def rung0(h: BandHistory, b: int, s: float, tau: float) -> float:
    rate = h.rate(b)
    g = h.gaps(b)
    if len(g) < MIN_GAPS or not np.isfinite(h.last_pulse[b]):
        return float(1.0 - np.exp(-rate * tau))
    e = max(s - h.last_pulse[b], 0.0)
    if e >= g[-1]:
        return float(1.0 - np.exp(-rate * tau))
    n = len(g)
    surv = lambda x: (n - np.searchsorted(g, x, side="right") + SURV_PRIOR) / (n + 2 * SURV_PRIOR)
    return float(np.clip(1.0 - surv(e + tau) / surv(e), 0.0, 1.0))


def features(h: BandHistory, b: int, s: float, tau: float, now: float, p0: float) -> np.ndarray:
    g = h.gaps(b)
    e = (s - h.last_pulse[b]) if np.isfinite(h.last_pulse[b]) else NO_PULSE_ELAPSED_S
    lg = np.log10(g) if len(g) else np.empty(0)
    return np.array([p0, np.log1p(max(e, 0.0)), np.log(tau), np.log(h.rate(b)), h.hit_ewma[b],
                     np.log1p(len(g)), np.log1p(h.visits[b]), h.staleness(b, now) - 1.0,
                     lg.mean() if len(lg) else -3.0, lg.std() if len(lg) > 1 else 0.0, float(len(g) >= MIN_GAPS)])


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class IsotonicCalibrator:
    """Rung 1 map p0 -> p1. Fit once on an independent fold, then frozen."""

    def __init__(self):
        self.x = self.y = None

    def fit(self, p, y):
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p, float), np.asarray(y, float))
        self.x, self.y = ir.X_thresholds_.copy(), ir.y_thresholds_.copy()
        return self

    def __call__(self, p):
        return np.interp(np.asarray(p, float), self.x, self.y)

    def to_json(self) -> str:
        return json.dumps({"x": self.x.tolist(), "y": self.y.tolist()})

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        c = cls()
        c.x, c.y = np.array(d["x"]), np.array(d["y"])
        return c


class TreeResidual:
    """Rung 2 challenger."""

    def __init__(self, seed=0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m = HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05,
                                                min_samples_leaf=40, random_state=seed)

    @staticmethod
    def design(X, p1):
        X = np.asarray(X, float)
        return np.column_stack([logit(p1), X[:, 1:]])        # drop raw p0, keep timing features

    def fit(self, X, p1, y):
        self.m.fit(self.design(X, p1), np.asarray(y, int))
        return self

    def __call__(self, X, p1):
        return self.m.predict_proba(self.design(X, p1))[:, 1]


class Forecaster:
    """Frozen forecaster at a chosen rung, usable inside a policy."""

    def __init__(self, rung: int = 0, iso: IsotonicCalibrator | None = None, tree: TreeResidual | None = None):
        assert rung in (0, 1, 2)
        assert rung == 0 or iso is not None
        assert rung < 2 or tree is not None
        self.rung, self.iso, self.tree = rung, iso, tree

    def predict_many(self, h: BandHistory, cands, now: float) -> np.ndarray:
        """cands: iterable of (band, start, tau)."""
        p0 = np.array([rung0(h, b, s, t) for b, s, t in cands])
        if self.rung == 0:
            return p0
        p1 = self.iso(p0)
        if self.rung == 1:
            return p1
        X = np.array([features(h, b, s, t, now, q) for (b, s, t), q in zip(cands, p0)])
        return self.tree(X, p1)

    def predict(self, h, b, s, tau, now) -> float:
        return float(self.predict_many(h, [(b, s, tau)], now)[0])

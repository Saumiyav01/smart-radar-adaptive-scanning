"""Baselines S0-S5 and S7 as ReplayEnv policies.

Every policy except S7 is strictly causal: it sees only the PolicyContext and the Observations of its own
dwells (no emitter IDs, no pulses outside executed windows). S7 additionally receives emitter IDs of the
pulses it intercepts (`uses_ground_truth = True`), as an association-oracle reference for headroom scoring.
S6 (full-future oracle) lives in headroom.py and S8 (proposed method) is Phase 3.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, Optional

import numpy as np

from .actions import Action, Channelization
from .camping import ETA, T_REF_S, S3Policy
from .fidelity import NativeSchedule
from .headroom import S0Policy

ALPHA_EWMA = 0.3
WAIT_CAP_S = 0.5            # S5: never idle longer than this waiting for a forecast
UCB_WINDOW = 20             # S4 / S7: per-band sliding window of rewards
UCB_C = float(np.sqrt(2.0))
LINUCB_ALPHA = 0.5
LINUCB_LAMBDA = 1.0
HIT_EWMA_ALPHA = 0.2
RESID_WINDOW = 50
COUPLED_QUANTILE = 0.80
MIN_RESID_FOR_COUPLING = 5
HIST_BINS = np.linspace(-6.0, 1.0, 71)   # log10 seconds, 1 us .. 10 s


class _Common:
    uses_ground_truth = False

    def __init__(self, n_bands: int, tau_min: float):
        self.n_bands, self.tau_min = n_bands, float(tau_min)
        self.visited = np.zeros(n_bands, bool)
        self.last_end = np.zeros(n_bands)

    def staleness(self, t: float) -> np.ndarray:
        return 1.0 + ETA * np.minimum(1.0, (t - self.last_end) / T_REF_S)

    def _act(self, ctx, band: int, tau: float, start: Optional[float] = None) -> Optional[Action]:
        s = ctx.earliest_start(band) if start is None else max(start, ctx.earliest_start(band))
        if s + tau > ctx.horizon_s + 1e-12:
            return None
        return Action(band=int(band), start_s=float(s), tau_s=float(tau))

    def _mark(self, obs):
        self.visited[obs.band] = True
        self.last_end[obs.band] = obs.end_s


# ---------------------------------------------------------------- S1, S2
class S1RoundRobin(_Common):
    """Cycle bands in index order, shortest dwell."""

    def __init__(self, n_bands, tau_min):
        super().__init__(n_bands, tau_min)
        self.i = 0

    def next_action(self, ctx):
        a = self._act(ctx, self.i % self.n_bands, self.tau_min)
        if a is not None:
            self.i += 1
        return a

    def observe(self, obs):
        self._mark(obs)


class S2Random(_Common):
    """Uniformly random band each dwell, shortest dwell (seeded)."""

    def __init__(self, n_bands, tau_min, seed=0):
        super().__init__(n_bands, tau_min)
        self.rng = np.random.default_rng(seed)

    def next_action(self, ctx):
        return self._act(ctx, int(self.rng.integers(self.n_bands)), self.tau_min)

    def observe(self, obs):
        self._mark(obs)


# ---------------------------------------------------------------- S4 / S7
class S4SlidingUCB(_Common):
    """Per-band sliding-window UCB. Reward = 1 if the dwell intercepted >= 1 pulse."""

    def __init__(self, n_bands, tau_min, window=UCB_WINDOW, c=UCB_C):
        super().__init__(n_bands, tau_min)
        self.win = [deque(maxlen=window) for _ in range(n_bands)]
        self.c = c

    def _score(self):
        n = np.array([len(w) for w in self.win], float)
        mean = np.array([np.mean(w) if len(w) else 0.0 for w in self.win])
        N = max(n.sum(), 2.0)
        bonus = self.c * np.sqrt(np.log(N) / np.maximum(n, 1.0))
        return np.where(n == 0, np.inf, mean + bonus)

    def next_action(self, ctx):
        return self._act(ctx, int(np.argmax(self._score())), self.tau_min)

    def _reward(self, obs) -> float:
        return 1.0 if len(obs.pdws) > 0 else 0.0

    def observe(self, obs):
        self.win[obs.band].append(self._reward(obs))
        self._mark(obs)


class S7AssociationOracle(S4SlidingUCB):
    """Same UCB as S4, but the reward is *a not-yet-seen emitter was intercepted*, computed from ground-truth
    emitter IDs delivered through `label_fn(obs)`. A reference for what perfect association buys; it is not a
    proven upper bound on any causal policy."""

    uses_ground_truth = True

    def __init__(self, n_bands, tau_min, label_fn: Callable, **kw):
        super().__init__(n_bands, tau_min, **kw)
        self.label_fn, self.seen = label_fn, set()

    def _reward(self, obs) -> float:
        labs = set(int(x) for x in self.label_fn(obs))
        new = labs - self.seen
        self.seen |= labs
        return 1.0 if new else 0.0


# ---------------------------------------------------------------- S4b
class S4bLinUCB(_Common):
    """Contextual bandit over (band, dwell). Shared linear model on
    phi = [1, hit-rate EWMA of band, log2(tau/tau_min), capped staleness, dwell-count of band (scaled)];
    reward = 1[>=1 pulse] / (tau / tau_min)."""

    D = 5

    def __init__(self, n_bands, tau_min, dwell_set, alpha=LINUCB_ALPHA):
        super().__init__(n_bands, tau_min)
        self.dwells = tuple(sorted(float(x) for x in dwell_set))
        self.alpha = alpha
        self.A = np.eye(self.D) * LINUCB_LAMBDA
        self.b = np.zeros(self.D)
        self.hit = np.full(n_bands, 0.5)
        self.count = np.zeros(n_bands)
        self._last_phi = None

    def _phi(self, band, tau, now):
        st = min(1.0, (now - self.last_end[band]) / T_REF_S)
        return np.array([1.0, self.hit[band], np.log2(tau / self.tau_min), st, min(1.0, self.count[band] / 50.0)])

    def next_action(self, ctx):
        Ainv = np.linalg.inv(self.A)
        theta = Ainv @ self.b
        best, arm = -np.inf, None
        for band in range(self.n_bands):
            for tau in self.dwells:
                x = self._phi(band, tau, ctx.now_s)
                u = x @ theta + self.alpha * np.sqrt(x @ Ainv @ x)
                if u > best + 1e-12:
                    best, arm = u, (band, tau, x)
        a = self._act(ctx, arm[0], arm[1])
        if a is not None:
            self._last_phi = arm[2]
        return a

    def observe(self, obs):
        r = (1.0 if len(obs.pdws) else 0.0) / ((obs.end_s - obs.start_s) / self.tau_min)
        x = self._last_phi
        self.A += np.outer(x, x)
        self.b += r * x
        self.hit[obs.band] = (1 - HIT_EWMA_ALPHA) * self.hit[obs.band] + HIT_EWMA_ALPHA * (len(obs.pdws) > 0)
        self.count[obs.band] += 1
        self._mark(obs)


# ---------------------------------------------------------------- S5
class S5Forecast(_Common):
    """Band-level arrival forecasters (no association: gaps are between consecutive intercepted pulses in a band).

    kind:    'last' last observed gap; 'ewma' EWMA of gaps; 'comb' modal gap of the log-gap histogram.
    coupled: False -> window = the dwell itself (half-width tau_min / 2).
             True  -> half-width = 80 % quantile of recent |arrival errors| (misses count as 2 x half-width),
                      dwell = smallest element of D covering the window.
    Forecast t_hat = last pulse time + k * gap, k the smallest integer with t_hat >= now.
    Band score = staleness / (tau_min + wait), wait = idle time before the window starts (capped).
    Logs per forecast-driven dwell: p_hit (EWMA hit rate before the dwell), hit, window coverage."""

    def __init__(self, n_bands, tau_min, dwell_set, kind="ewma", coupled=False):
        super().__init__(n_bands, tau_min)
        assert kind in ("last", "ewma", "comb")
        self.kind, self.coupled = kind, coupled
        self.dwells = tuple(sorted(float(x) for x in dwell_set))
        self.last_pulse = np.full(n_bands, np.nan)
        self.gaps = [deque(maxlen=512) for _ in range(n_bands)]
        self.ewma = np.full(n_bands, np.nan)
        self.resid = [deque(maxlen=RESID_WINDOW) for _ in range(n_bands)]
        self.hit_rate = np.full(n_bands, 0.5)
        self.log: list = []
        self._pending = None

    def _gap(self, b):
        g = self.gaps[b]
        if not g:
            return None
        if self.kind == "last":
            return g[-1]
        if self.kind == "ewma":
            return float(self.ewma[b])
        h, _ = np.histogram(np.log10(np.asarray(g)), bins=HIST_BINS)
        k = int(np.argmax(h))
        return float(10 ** (0.5 * (HIST_BINS[k] + HIST_BINS[k + 1])))

    def _forecast(self, b, now):
        gap = self._gap(b)
        if gap is None or not np.isfinite(self.last_pulse[b]) or gap <= 0:
            return None
        k = max(1, int(np.ceil((now - self.last_pulse[b]) / gap)))
        return self.last_pulse[b] + k * gap

    def _half_width(self, b):
        if not self.coupled:
            return self.tau_min / 2.0
        r = self.resid[b]
        if len(r) < MIN_RESID_FOR_COUPLING:
            return self.tau_min / 2.0
        return float(np.clip(np.quantile(np.asarray(r), COUPLED_QUANTILE), self.tau_min / 2.0, self.dwells[-1] / 2.0))

    def _plan(self, ctx, b):
        """(start, tau, t_hat, w) for band b."""
        earliest = ctx.earliest_start(b)
        w = self._half_width(b)
        tau = next((d for d in self.dwells if d >= 2 * w - 1e-12), self.dwells[-1])
        t_hat = self._forecast(b, earliest)
        if t_hat is None:
            return earliest, tau, None, w
        start = min(max(earliest, t_hat - tau / 2.0), earliest + WAIT_CAP_S)
        return start, tau, t_hat, w

    def next_action(self, ctx):
        if not self.visited.all():
            b = int(np.flatnonzero(~self.visited)[0])
            self._pending = None
            return self._act(ctx, b, self.tau_min)
        v = self.staleness(ctx.now_s)
        best, arg = -np.inf, None
        for b in range(self.n_bands):
            start, tau, t_hat, w = self._plan(ctx, b)
            score = v[b] / (self.tau_min + (start - ctx.earliest_start(b)))
            if score > best + 1e-15:
                best, arg = score, (b, start, tau, t_hat, w)
        b, start, tau, t_hat, w = arg
        a = self._act(ctx, b, tau, start)
        self._pending = (b, t_hat, w, self.hit_rate[b]) if a is not None else None
        return a

    def observe(self, obs):
        b = obs.band
        toa = obs.pdws[:, 0]
        if len(toa) > 1:
            g = np.diff(toa)
            g = g[g > 0]
            for x in g:
                self.gaps[b].append(float(x))
                self.ewma[b] = x if not np.isfinite(self.ewma[b]) else (1 - ALPHA_EWMA) * self.ewma[b] + ALPHA_EWMA * x
        if len(toa):
            self.last_pulse[b] = toa[-1]
        hit = len(toa) > 0
        if self._pending is not None and self._pending[0] == b and self._pending[1] is not None:
            _, t_hat, w, p = self._pending
            err = float(np.min(np.abs(toa - t_hat))) if hit else 2.0 * w
            self.resid[b].append(err)
            self.log.append({"band": b, "p_hit": float(p), "hit": bool(hit),
                             "covered": bool(hit and err <= w), "half_width": float(w)})
        self.hit_rate[b] = (1 - HIT_EWMA_ALPHA) * self.hit_rate[b] + HIT_EWMA_ALPHA * hit
        self._pending = None
        self._mark(obs)


# ---------------------------------------------------------------- S0 for non-native cells and registry
class UniformSweepS0(_Common):
    """Periodic reference where the native 500 MHz / D1 schedule does not apply:
    cycle all bands in index order with the dwell in D closest to (2.15 s / n_bands)."""

    def __init__(self, n_bands, dwell_set):
        d = np.array(sorted(dwell_set), float)
        super().__init__(n_bands, float(d.min()))
        self.tau = float(d[np.argmin(np.abs(d - 2.15 / n_bands))])
        self.i = 0

    def next_action(self, ctx):
        a = self._act(ctx, self.i % self.n_bands, self.tau)
        if a is not None:
            self.i += 1
        return a

    def observe(self, obs):
        self._mark(obs)


CAUSAL = ("S0", "S1", "S2", "S3", "S4", "S4b",
          "S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c")
ALL_BASELINES = CAUSAL + ("S7",)
_KIND = {"a": "last", "b": "ewma", "c": "comb"}


def make_policy(name: str, ch: Channelization, dwell_set, sched: Optional[NativeSchedule] = None,
                seed: int = 0, label_fn: Optional[Callable] = None):
    D = tuple(sorted(float(x) for x in dwell_set))
    nb, tmin = ch.n_bands, D[0]
    if name == "S0":
        native = (sched is not None and abs(ch.width_mhz - 500.0) < 1e-9
                  and set(D) == set(float(x) for x in sched.times_s))
        return S0Policy(sched, ch) if native else UniformSweepS0(nb, D)
    if name == "S1":
        return S1RoundRobin(nb, tmin)
    if name == "S2":
        return S2Random(nb, tmin, seed)
    if name == "S3":
        return S3Policy(nb, tmin)
    if name == "S4":
        return S4SlidingUCB(nb, tmin)
    if name == "S4b":
        return S4bLinUCB(nb, tmin, D)
    if name.startswith("S5"):
        letter, mode = name[2], name.split("_")[1]
        return S5Forecast(nb, tmin, D, kind=_KIND[letter], coupled=(mode == "c"))
    if name == "S7":
        if label_fn is None:
            raise ValueError("S7 needs label_fn (ground-truth emitter IDs for intercepted pulses)")
        return S7AssociationOracle(nb, tmin, label_fn)
    raise KeyError(name)

"""Closed-loop replay environment with strict intercept-only visibility.

A policy sees only:
  * the public receiver description (PolicyContext), and
  * Observations: PDWs whose leading edge lies in the executed
    (band, s, s + tau) window of one of its own actions.

Emitter IDs, true periods and pulses outside executed windows are never part
of any object handed to the policy. Ground truth is reachable only through
PostHocScorer, which is built by the experiment runner after the run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np

from .actions import Action, Channelization, RetuneCost
from .world import StareWorld, PDW_COLUMNS

_EPS = 1e-12


class InfeasibleAction(ValueError):
    """Action violates band, dwell set, ordering, retune or horizon constraints."""


@dataclass(frozen=True)
class Observation:
    """What a policy receives after an executed dwell."""

    channel: int
    band: int
    start_s: float
    end_s: float
    pdws: np.ndarray  # (n, 5) read-only, columns = PDW_COLUMNS
    columns: tuple = PDW_COLUMNS


@dataclass(frozen=True)
class PolicyContext:
    """Public receiver state at decision time for one channel."""

    channel: int
    now_s: float                 # channel free time (end of last dwell)
    current_band: Optional[int]  # None before the first tune
    n_channels: int
    channelization: Channelization
    dwell_set_s: tuple
    retune: RetuneCost
    horizon_s: float
    # Most recent executed dwell (band, start_s, end_s) on every *other* channel: receiver state the
    # policy itself produced, never pulses. Empty for K = 1.
    other_windows: tuple = ()

    def earliest_start(self, band: int) -> float:
        return self.now_s + self.retune(self.current_band, band)


@dataclass(frozen=True)
class ExecutionRecord:
    """Bookkeeping of one executed dwell (used for scoring, not given to policy)."""

    channel: int
    band: int
    start_s: float
    end_s: float
    retune_start_s: float
    retune_s: float
    n_pdws: int
    _idx: np.ndarray = field(repr=False, compare=False)


class Policy(Protocol):
    def next_action(self, ctx: PolicyContext) -> Optional[Action]: ...
    def observe(self, obs: Observation) -> None: ...


class ReplayEnv:
    def __init__(
        self,
        world: StareWorld,
        channelization: Channelization,
        dwell_set_s: Sequence[float],
        retune: RetuneCost = RetuneCost(),
        n_channels: int = 1,
        horizon_s: Optional[float] = None,
    ):
        if n_channels < 1:
            raise ValueError("n_channels must be >= 1")
        if not dwell_set_s:
            raise ValueError("dwell set must be non-empty")
        self._world = world
        self.channelization = channelization
        self.dwell_set_s = tuple(float(x) for x in dwell_set_s)
        self.retune = retune
        self.n_channels = int(n_channels)
        self.horizon_s = float(world.duration_s if horizon_s is None else horizon_s)
        if self.horizon_s > world.duration_s + _EPS:
            raise ValueError("horizon exceeds the captured duration")
        self.reset()

    def reset(self) -> None:
        self._free_s = [0.0] * self.n_channels
        self._band: list = [None] * self.n_channels
        self._records: list[ExecutionRecord] = []
        self._last_window: list = [None] * self.n_channels

    # ------------------------------------------------------------------
    def context(self, channel: int = 0) -> PolicyContext:
        return PolicyContext(
            channel=channel,
            now_s=self._free_s[channel],
            current_band=self._band[channel],
            n_channels=self.n_channels,
            channelization=self.channelization,
            dwell_set_s=self.dwell_set_s,
            retune=self.retune,
            horizon_s=self.horizon_s,
            other_windows=tuple(w for c, w in enumerate(self._last_window) if c != channel and w is not None),
        )

    def execute(self, a: Action) -> Observation:
        """Validate and execute one action; returns the only data the policy may see."""
        k = a.channel
        if not (0 <= k < self.n_channels):
            raise InfeasibleAction(f"channel {k} outside 0..{self.n_channels - 1}")
        try:
            self.channelization._check(a.band)
        except ValueError as e:
            raise InfeasibleAction(str(e)) from e
        if not any(abs(a.tau_s - d) <= _EPS for d in self.dwell_set_s):
            raise InfeasibleAction(f"tau {a.tau_s} not in dwell set {self.dwell_set_s}")
        rho = self.retune(self._band[k], a.band)
        earliest = self._free_s[k] + rho
        if a.start_s < earliest - _EPS:
            raise InfeasibleAction(
                f"start {a.start_s} before earliest feasible {earliest} "
                f"(free {self._free_s[k]} + retune {rho})"
            )
        end = a.start_s + a.tau_s
        if end > self.horizon_s + _EPS:
            raise InfeasibleAction(f"dwell ends {end} past horizon {self.horizon_s}")

        ch = self.channelization
        idx = self._world._window_indices(
            a.start_s, end, lambda f, b=a.band: ch.contains(b, f)
        )
        rows = self._world._rows(idx)
        rows.flags.writeable = False

        self._records.append(
            ExecutionRecord(k, a.band, a.start_s, end, self._free_s[k], rho, len(idx), idx)
        )
        self._free_s[k] = end
        self._last_window[k] = (a.band, a.start_s, end)
        self._band[k] = a.band
        return Observation(k, a.band, a.start_s, end, rows)

    def run(self, policy: Policy) -> list[ExecutionRecord]:
        """Closed loop: always serve the channel that frees up first."""
        self.reset()
        done = [False] * self.n_channels
        while not all(done):
            k = min((c for c in range(self.n_channels) if not done[c]),
                    key=lambda c: (self._free_s[c], c))
            if self._free_s[k] >= self.horizon_s - _EPS:
                done[k] = True
                continue
            a = policy.next_action(self.context(k))
            if a is None:
                done[k] = True
                continue
            if a.channel != k:
                raise InfeasibleAction("policy must act on the channel it was asked about")
            policy.observe(self.execute(a))
        return list(self._records)

    # ------------------------------------------------------------------
    @property
    def records(self) -> list[ExecutionRecord]:
        return list(self._records)

    def time_accounting(self, channel: int = 0) -> dict:
        """Seconds spent retuning / dwelling / idle on one channel up to its free time."""
        recs = [r for r in self._records if r.channel == channel]
        retune = sum(r.retune_s for r in recs)
        dwell = sum(r.end_s - r.start_s for r in recs)
        total = self._free_s[channel]
        return {"retune_s": retune, "dwell_s": dwell,
                "idle_s": total - retune - dwell, "total_s": total}

    def post_hoc_scorer(self) -> "PostHocScorer":
        """Ground-truth access for scoring after a run. Never pass this to a policy."""
        return PostHocScorer(self._world, self._records)


class PostHocScorer:
    """Post-hoc scoring only: emitter labels and full-stream counts.

    With K > 1 the same pulse can be intercepted by several channels. Every
    aggregate here counts a pulse once, however many dwells caught it.
    """

    def __init__(self, world: StareWorld, records: list[ExecutionRecord]):
        self._world = world
        self._records = records

    def labels_seen(self, rec: ExecutionRecord) -> np.ndarray:
        """Labels of the pulses of one dwell (per-dwell view, not de-duplicated)."""
        return self._world._labels_for(rec._idx)

    def unique_pulse_indices(self) -> np.ndarray:
        """Sorted world indices of every pulse intercepted at least once."""
        if not self._records:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate([r._idx for r in self._records]))

    def n_unique_pulses(self) -> int:
        return int(len(self.unique_pulse_indices()))

    def n_duplicate_intercepts(self) -> int:
        """Intercepts beyond the first of a pulse (0 when K = 1 or channels never overlap)."""
        total = sum(len(r._idx) for r in self._records)
        return total - self.n_unique_pulses()

    def unique_labels(self) -> np.ndarray:
        """One label per unique intercepted pulse."""
        return self._world._labels_for(self.unique_pulse_indices())

    def emitters_seen(self) -> set:
        return set(self.unique_labels().tolist())

    def first_intercept_times(self) -> dict:
        """label -> ToA (s) of the earliest intercepted pulse of that emitter."""
        out: dict = {}
        for r in self._records:
            if len(r._idx) == 0:
                continue
            labs = self._world._labels_for(r._idx)
            toa = self._world._rows(r._idx)[:, 0]
            for lab in np.unique(labs):
                t = float(toa[labs == lab].min())
                if lab not in out or t < out[lab]:
                    out[lab] = t
        return {int(k): v for k, v in out.items()}

    def emitter_first_pulse_times(self) -> dict:
        """label -> ToA (s) of the emitter's first pulse anywhere in the capture (all emitters)."""
        return self._world._first_pulse_by_label()


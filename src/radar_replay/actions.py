"""Receiver action space a = (b, s, tau) on one of K channels, plus retune cost rho(b, b').

All times are in seconds, all frequencies in MHz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Channelization:
    """Uniform partition of [f_min, f_max) into bands of one fixed width.

    Band b covers [f_min + b*width, f_min + (b+1)*width). The last band also
    includes its upper edge. The 250/500/1000 MHz widths are paper-defined
    modelling choices; TSRD itself only ships 500 MHz.
    """

    width_mhz: float
    f_min_mhz: float = 0.0
    f_max_mhz: float = 18000.0

    def __post_init__(self):
        if self.width_mhz <= 0:
            raise ValueError("width_mhz must be positive")
        n = (self.f_max_mhz - self.f_min_mhz) / self.width_mhz
        if abs(n - round(n)) > 1e-9 or round(n) < 1:
            raise ValueError("width must tile [f_min, f_max] exactly")

    @property
    def n_bands(self) -> int:
        return int(round((self.f_max_mhz - self.f_min_mhz) / self.width_mhz))

    def edges(self, b: int) -> tuple[float, float]:
        self._check(b)
        lo = self.f_min_mhz + b * self.width_mhz
        return lo, lo + self.width_mhz

    def centre(self, b: int) -> float:
        lo, hi = self.edges(b)
        return 0.5 * (lo + hi)

    def contains(self, b: int, freq_mhz: np.ndarray) -> np.ndarray:
        lo, hi = self.edges(b)
        if b == self.n_bands - 1:
            return (freq_mhz >= lo) & (freq_mhz <= hi)
        return (freq_mhz >= lo) & (freq_mhz < hi)

    def _check(self, b: int) -> None:
        if not (0 <= int(b) < self.n_bands):
            raise InvalidBand(f"band {b} outside 0..{self.n_bands - 1}")


class InvalidBand(ValueError):
    pass


@dataclass(frozen=True)
class RetuneCost:
    """rho(b, b') in seconds: 0 if b == b', else base + per_band * |b - b'|.

    The numbers are paper-defined modelling choices to be swept, not TSRD facts.
    """

    base_s: float = 0.0
    per_band_s: float = 0.0

    def __post_init__(self):
        if self.base_s < 0 or self.per_band_s < 0:
            raise ValueError("retune costs must be non-negative")

    def __call__(self, b_from: Optional[int], b_to: int) -> float:
        # First tune of a channel (b_from is None) is free: the receiver is
        # assumed pre-positioned at t = 0.
        if b_from is None or b_from == b_to:
            return 0.0
        return self.base_s + self.per_band_s * abs(int(b_to) - int(b_from))


@dataclass(frozen=True)
class Action:
    """Execute dwell (band, start, tau) on a channel.

    `start_s` is an absolute time. It must not precede the channel's free time
    plus the retune cost; the harness never silently delays an action.
    """

    band: int
    start_s: float
    tau_s: float
    channel: int = 0

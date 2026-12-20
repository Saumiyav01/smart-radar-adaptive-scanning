"""Full-capture world. Ground truth lives here and is never handed to a policy."""
from __future__ import annotations

import numpy as np

# Columns of the PDW arrays a policy may see.
PDW_COLUMNS = ("ToA_s", "Frequency_MHz", "PulseWidth_us", "AoA_deg", "Amplitude_dB")


class StareWorld:
    """Immutable ToA-sorted PDW stream plus private ground-truth labels.

    `pdws` columns: ToA (seconds), frequency, pulse width, AoA, amplitude.
    Labels (emitter IDs) are kept for post-hoc scoring only.
    """

    def __init__(self, pdws: np.ndarray, labels: np.ndarray, duration_s: float):
        pdws = np.asarray(pdws, dtype=np.float64)
        labels = np.asarray(labels).reshape(-1)
        if pdws.ndim != 2 or pdws.shape[1] != 5:
            raise ValueError("pdws must be (N, 5)")
        if len(labels) != len(pdws):
            raise ValueError("labels and pdws differ in length")
        if len(pdws) > 1 and np.any(np.diff(pdws[:, 0]) < 0):
            raise ValueError("pdws must be sorted by ToA")
        self._pdws = pdws.copy()
        self._pdws.flags.writeable = False
        self._labels = labels.copy()
        self._labels.flags.writeable = False
        self.duration_s = float(duration_s)

    def __len__(self) -> int:
        return len(self._pdws)

    @classmethod
    def from_h5(cls, path: str) -> "StareWorld":
        import h5py

        with h5py.File(path, "r") as f:
            d = f["data"][:].astype(np.float64)
            labels = f["labels"][:, 0]
            duration = float(f["metadata/receiver"].attrs["collection_time_s"])
        d[:, 0] *= 1e-6  # ToA: microseconds -> seconds
        return cls(d, labels, duration)

    # --- internal, used by the environment only -------------------------
    def _window_indices(self, t0: float, t1: float, in_band: callable) -> np.ndarray:
        """Indices of pulses with leading edge in [t0, t1) and passing `in_band`."""
        toa = self._pdws[:, 0]
        lo = int(np.searchsorted(toa, t0, side="left"))
        hi = int(np.searchsorted(toa, t1, side="left"))
        idx = np.arange(lo, hi)
        if len(idx) == 0:
            return idx
        return idx[in_band(self._pdws[lo:hi, 1])]

    def _rows(self, idx: np.ndarray) -> np.ndarray:
        return self._pdws[idx].copy()

    def _labels_for(self, idx: np.ndarray) -> np.ndarray:
        return self._labels[idx].copy()

    def _first_pulse_by_label(self) -> dict:
        labs, first = np.unique(self._labels, return_index=True)
        return {int(l): float(self._pdws[i, 0]) for l, i in zip(labs, first)}


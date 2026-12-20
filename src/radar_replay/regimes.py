"""Deterministic PRI-regime labels (post-hoc stratification only; never a policy input).

metadata (pri_config.pri_mode)  ->  regime
    Fixed        constant
    Staggered    stagger
    Jittered     jitter
    SwitchDwell  agile
Bursty (data-derived, takes precedence): for an emitter with >= MIN_PULSES pulses, let g be the
inter-arrival gaps, m = median(g), and L = {g_i > BURST_GAP_FACTOR * m}. The emitter is bursty iff
|L| >= BURST_MIN_GAPS and sum(L) >= BURST_IDLE_FRACTION * (last ToA - first ToA).
"""
from __future__ import annotations

import numpy as np

MODE_TO_REGIME = {"Fixed": "constant", "Staggered": "stagger", "Jittered": "jitter", "SwitchDwell": "agile"}
MIN_PULSES = 20
BURST_GAP_FACTOR = 5.0
BURST_MIN_GAPS = 3
BURST_IDLE_FRACTION = 0.5


def bursty_flag(toa_s: np.ndarray) -> bool:
    toa = np.sort(np.asarray(toa_s, float))
    if len(toa) < MIN_PULSES:
        return False
    g = np.diff(toa)
    g = g[g > 0]
    if len(g) == 0:
        return False
    long = g[g > BURST_GAP_FACTOR * np.median(g)]
    span = toa[-1] - toa[0]
    return bool(len(long) >= BURST_MIN_GAPS and span > 0 and long.sum() >= BURST_IDLE_FRACTION * span)


def pri_modes(h5_path: str) -> dict:
    import h5py

    out = {}
    with h5py.File(h5_path, "r") as f:
        for k in f["metadata/transmitters"]:
            mode = f[f"metadata/transmitters/{k}/pri_config"].attrs["pri_mode"]
            out[int(k.split("_")[1])] = mode.decode() if isinstance(mode, bytes) else str(mode)
    return out


def emitter_regimes(h5_path: str, world) -> dict:
    """label -> regime for every emitter present in the world."""
    modes = pri_modes(h5_path)
    labels, toa = world._labels, world._pdws[:, 0]
    out = {}
    for l in np.unique(labels):
        l = int(l)
        out[l] = "bursty" if bursty_flag(toa[labels == l]) else MODE_TO_REGIME[modes[l]]
    return out

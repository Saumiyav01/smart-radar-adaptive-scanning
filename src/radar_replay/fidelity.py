"""Gate 1: replay fidelity of the native scan schedule against a stare capture.

Run:  python -m radar_replay.fidelity --scan <scan.h5> --stare <stare.h5> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .actions import Action, Channelization, RetuneCost
from .env import ReplayEnv
from .world import StareWorld

GATE1_TARGET = 0.99
_TOL_S = 1e-12


@dataclass(frozen=True)
class NativeSchedule:
    centres_mhz: np.ndarray
    times_s: np.ndarray

    @property
    def cycle_s(self) -> float:
        return float(self.times_s.sum())

    @property
    def offsets_s(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.times_s)[:-1]])


def load_native_schedule(scan_path: str) -> NativeSchedule:
    import h5py

    with h5py.File(scan_path, "r") as f:
        r = f["metadata/receiver"]
        return NativeSchedule(r["dwell_centres_mhz"][:], r["dwell_times_s"][:])


def load_scan_pdws(scan_path: str) -> np.ndarray:
    import h5py

    with h5py.File(scan_path, "r") as f:
        d = f["data"][:].astype(np.float64)
    d[:, 0] *= 1e-6
    return d


class NativePolicy:
    """S0: cycle through the native dwell list from t = 0 (open loop)."""

    uses_ground_truth = False

    def __init__(self, sched: NativeSchedule, ch: Channelization):
        self.sched, self.ch, self.i = sched, ch, 0
        self.bands = [int(round((c - ch.f_min_mhz) / ch.width_mhz - 0.5)) for c in sched.centres_mhz]
        self.off = sched.offsets_s
        self.rows: list[np.ndarray] = []

    def next_action(self, ctx):
        n = len(self.bands)
        c, j = divmod(self.i, n)
        start = c * self.sched.cycle_s + self.off[j]
        tau = float(self.sched.times_s[j])
        if start + tau > ctx.horizon_s + _TOL_S:
            return None
        self.i += 1
        return Action(band=self.bands[j], start_s=start, tau_s=tau)

    def observe(self, obs):
        self.rows.append(obs.pdws)


def replay_native(world: StareWorld, sched: NativeSchedule,
                  ch: Optional[Channelization] = None, k: int = 1):
    ch = ch or Channelization(500.0)
    env = ReplayEnv(world, ch, tuple(sorted(set(float(x) for x in sched.times_s))),
                    retune=RetuneCost(0.0, 0.0), n_channels=k)
    pol = NativePolicy(sched, ch)
    recs = env.run(pol)
    rep = np.vstack(pol.rows) if pol.rows else np.empty((0, 5))
    return env, recs, rep


def brute_force_native(world: StareWorld, sched: NativeSchedule,
                       ch: Optional[Channelization] = None) -> np.ndarray:
    """Independent numpy implementation of the same visibility rule (positive control)."""
    ch = ch or Channelization(500.0)
    d = world._pdws
    keep = np.zeros(len(d), bool)
    cyc, off = sched.cycle_s, sched.offsets_s
    horizon = world.duration_s
    n_cycles = int(np.ceil(horizon / cyc))
    for c in range(n_cycles):
        for j, (ctr, tau) in enumerate(zip(sched.centres_mhz, sched.times_s)):
            s = c * cyc + off[j]
            if s + tau > horizon + _TOL_S:
                continue
            b = int(round((ctr - ch.f_min_mhz) / ch.width_mhz - 0.5))
            m = (d[:, 0] >= s) & (d[:, 0] < s + tau) & ch.contains(b, d[:, 1])
            keep |= m
    return d[keep]


def _rows_view(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a.view([("", a.dtype)] * a.shape[1]).ravel()


def match_counts(scan: np.ndarray, replayed: np.ndarray) -> dict:
    """Exact 5-field value match (set semantics) between scan and replayed pulses.

    `matched`/`missed` count scan rows; `extra` counts replayed rows with no equal scan row.
    TSRD rows are unique (float64 ToA), so set and multiset semantics coincide on real data.
    """
    a, b = _rows_view(scan), _rows_view(replayed)
    common = np.intersect1d(a, b)
    matched = int(np.isin(a, common).sum())
    return {
        "scan_pulses": int(len(scan)),
        "replayed_pulses": int(len(replayed)),
        "matched": matched,
        "missed": int(len(scan)) - matched,
        "extra": int(len(replayed)) - int(np.isin(b, common).sum()),
        "fidelity": matched / len(scan) if len(scan) else float("nan"),
    }


def mismatch_diagnosis(scan: np.ndarray, replayed: np.ndarray, world: StareWorld,
                       sched: NativeSchedule, ch: Channelization) -> dict:
    """Are mismatches float ties, band-edge cases, missing fields, or genuinely different pulses?"""
    toa_all = world._pdws[:, 0]
    i = np.clip(np.searchsorted(toa_all, scan[:, 0]), 1, len(toa_all) - 1)
    nearest_us = np.minimum(np.abs(toa_all[i] - scan[:, 0]), np.abs(toa_all[i - 1] - scan[:, 0])) * 1e6
    # dwell-boundary ties: replayed or scan pulses within 1 ns of a dwell start/end
    edges = []
    for c in range(int(np.ceil(world.duration_s / sched.cycle_s))):
        edges.append(c * sched.cycle_s + sched.offsets_s)
        edges.append(c * sched.cycle_s + sched.offsets_s + sched.times_s)
    edges = np.concatenate(edges)
    near_dwell_edge = int((np.min(np.abs(replayed[:, 0][:, None] - edges[None, :]), axis=1) < 1e-9).sum()) \
        if len(replayed) and len(replayed) * len(edges) < 5e7 else -1
    band_edges = np.arange(ch.f_min_mhz, ch.f_max_mhz + 1e-9, ch.width_mhz)
    near_band_edge = int((np.min(np.abs(replayed[:, 1][:, None] - band_edges[None, :]), axis=1) < 1e-6).sum()) \
        if len(replayed) else 0
    return {
        "scan_pulses_with_stare_pulse_within_1e-3_us": int((nearest_us < 1e-3).sum()),
        "nearest_stare_toa_gap_us_quantiles_0_10_50_90_100": [float(x) for x in np.quantile(nearest_us, [0, .1, .5, .9, 1])],
        "replayed_pulses_within_1ns_of_dwell_edge": near_dwell_edge,
        "replayed_pulses_within_1e-6_MHz_of_band_edge": near_band_edge,
        "nan_fields_scan": int(np.isnan(scan).sum()),
        "nan_fields_replayed": int(np.isnan(replayed).sum()),
    }


def per_dwell_counts(pdws: np.ndarray, sched: NativeSchedule) -> np.ndarray:
    """Pulses per dwell slot (summed over cycles) from ToA alone."""
    t = np.mod(pdws[:, 0], sched.cycle_s)
    slot = np.searchsorted(np.cumsum(sched.times_s), t, side="right")
    return np.bincount(np.clip(slot, 0, len(sched.times_s) - 1), minlength=len(sched.times_s))


def distribution_similarity(scan: np.ndarray, replayed: np.ndarray, sched: NativeSchedule) -> dict:
    a, b = per_dwell_counts(scan, sched).astype(float), per_dwell_counts(replayed, sched).astype(float)
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"per_dwell_count_pearson": corr,
            "occupied_dwells_scan": int((a > 0).sum()), "occupied_dwells_replayed": int((b > 0).sum()),
            "pulse_ratio_replayed_over_scan": float(len(replayed) / len(scan))}


def scene_overlap(scan_path: str, stare_path: str) -> dict:
    """Do the two files describe the same transmitter library (not the same pulses)?"""
    import h5py

    out = {}
    with h5py.File(scan_path, "r") as a, h5py.File(stare_path, "r") as b:
        ta, tb = a["metadata/transmitters"], b["metadata/transmitters"]
        out["tx_groups_scan"], out["tx_groups_stare"] = len(ta), len(tb)
        same = 0
        for k in ta:
            if k in tb:
                eq = all(np.array_equal(ta[k][p][:], tb[k][p][:]) for p in
                         ("frequency_config/freqs_mhz", "pri_config/pris_us", "pulse_width_config/pws_us",
                          "position_config/start_position_km"))
                same += int(eq)
        out["tx_with_identical_freq_pri_pw_position"] = same
        out["labels_scan"] = int(len(np.unique(a["labels"][:, 0])))
        out["labels_stare"] = int(len(np.unique(b["labels"][:, 0])))
    return out


def gate1(scan_path: str, stare_path: str) -> dict:
    world = StareWorld.from_h5(stare_path)
    sched = load_native_schedule(scan_path)
    ch = Channelization(500.0)
    scan = load_scan_pdws(scan_path)
    env, recs, rep = replay_native(world, sched, ch, k=1)
    res = match_counts(scan, rep)
    bf = brute_force_native(world, sched, ch)
    positive_control = match_counts(bf, rep)
    return {
        "scan_file": scan_path, "stare_file": stare_path,
        "stare_pulses": len(world), "duration_s": world.duration_s,
        "n_dwells_executed": len(recs), "last_dwell_end_s": recs[-1].end_s,
        "gate1": {**res, "target": GATE1_TARGET, "passed": bool(res["fidelity"] >= GATE1_TARGET)},
        "positive_control_harness_vs_bruteforce": positive_control,
        "diagnosis": mismatch_diagnosis(scan, rep, world, sched, ch),
        "scene": scene_overlap(scan_path, stare_path),
        "distribution_similarity": distribution_similarity(scan, rep, sched),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="data/tsrd_raw/scan/train_scan/config_1.h5")
    ap.add_argument("--stare", default="data/tsrd_raw/stare/train_stare/config_1.h5")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    r = gate1(a.scan, a.stare)
    s = json.dumps(r, indent=2)
    print(s)
    if a.json:
        with open(a.json, "w") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()

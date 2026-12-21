import numpy as np
import pytest

from radar_replay import StareWorld
from radar_replay.e2 import boot_spearman, shuffle_inband
from radar_replay import phase3 as P3


def _world(seed=0):
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    for e, (band, per) in enumerate([(2, 400), (7, 60), (11, 25), (20, 2)]):
        starts = np.arange(0.5 + e * 0.1, 12.0, 1.3)
        toa = np.sort(np.concatenate([s + np.cumsum(np.full(max(per // 9, 1), 0.003)) for s in starts]))[:per]
        f = rng.uniform(band * 500 + 5, band * 500 + 495, len(toa))
        rows.append(np.column_stack([toa, f, np.ones(len(toa)), np.zeros(len(toa)), np.full(len(toa), -60.0)]))
        labs.append(np.full(len(toa), e))
    d, l = np.vstack(rows), np.concatenate(labs)
    o = np.argsort(d[:, 0], kind="stable")
    return StareWorld(d[o], l[o], 12.0)


def _bands(w):
    return np.clip(np.floor(w._pdws[:, 1] / 500.0).astype(int), 0, 35)


def test_shuffle_preserves_band_counts_first_last_toa_and_gap_multiset():
    w = _world()
    s = shuffle_inband(w, 500.0, 0)
    bw, bs = _bands(w), _bands(s)
    for b in np.unique(bw):
        tw, ts = np.sort(w._pdws[bw == b, 0]), np.sort(s._pdws[bs == b, 0])
        assert len(tw) == len(ts)
        assert tw[0] == pytest.approx(ts[0]) and tw[-1] == pytest.approx(ts[-1])
        assert np.allclose(np.sort(np.diff(tw)), np.sort(np.diff(ts)))
    assert np.all(np.diff(s._pdws[:, 0]) >= 0)


def test_shuffle_actually_changes_timing_and_is_seeded():
    w = _world()
    a, b, c = shuffle_inband(w, 500.0, 0), shuffle_inband(w, 500.0, 0), shuffle_inband(w, 500.0, 1)
    assert np.array_equal(a._pdws, b._pdws) and not np.array_equal(a._pdws, c._pdws)
    assert not np.allclose(np.sort(a._pdws[:, 0]), np.sort(w._pdws[:, 0]))


def test_poisson_surrogate_keeps_band_rates_and_removes_bursts():
    w = _world()
    p = P3.retime(w, 1.0, 0)
    assert np.array_equal(np.bincount(_bands(w), minlength=36), np.bincount(_bands(p), minlength=36))
    big = _bands(p) == 2
    gaps = np.diff(np.sort(p._pdws[big, 0]))
    assert np.median(gaps) > 5 * 0.003                      # the 3 ms burst spacing is gone


def test_boot_spearman_behaviour():
    x = np.arange(30.0)
    r = boot_spearman(x, x, n=300)
    assert r["rho"] == pytest.approx(1.0) and r["ci95"][0] > 0.9
    r = boot_spearman(x, -x, n=300)
    assert r["rho"] == pytest.approx(-1.0)
    assert np.isnan(boot_spearman(x, np.ones(30), n=50)["rho"])
    rng = np.random.default_rng(0)
    r = boot_spearman(rng.random(60), rng.random(60), n=500)
    assert r["ci95"][0] < 0 < r["ci95"][1]

"""Predictability index.

Definition used here (my reading of  Pi_hat = 0.8 / F_hat ; to be confirmed by the authors):
  Rank dwell windows by forecast p (descending). Let F_hat be the smallest fraction of window-time (sum of
  tau, optionally importance-weighted) that captures 80 % of the (weighted) hits, linearly interpolated.
  Pi_hat = 0.8 / F_hat.  Pi = 1: the forecast is no better than timing the windows blindly (uniform);
  Pi > 1: the forecast concentrates hits into a smaller share of window-time.
  Tied forecasts form one group, treated as uniform inside the group.

  Pi_hat      : executed-dwell windows, unweighted.
  Pi_hat_IPW  : same, with importance ratios pi / mu toward the balanced arm distribution (primary
                dose-response estimator over the probe dose eps).
  Pi_label    : validation / scoring only. Same index over a full grid of windows (every band, every start on
                a tau_min grid), with outcomes from the complete stare capture, including windows the
                receiver never executed. It needs unexecuted pulses and is never a policy input.
"""
from __future__ import annotations

import numpy as np

TARGET = 0.8


def gain_curve_index(p, y, tau, w=None, target: float = TARGET) -> dict:
    p, y, tau = (np.asarray(a, float) for a in (p, y, tau))
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    if len(p) == 0:
        return {"F": float("nan"), "Pi": float("nan"), "n": 0, "hits": 0.0}
    t = w * tau                      # window-time mass
    h = w * y                        # hit mass
    if h.sum() <= 0 or t.sum() <= 0:
        return {"F": float("nan"), "Pi": float("nan"), "n": int(len(p)), "hits": float(h.sum())}
    up = np.unique(p)[::-1]
    T, H = t.sum(), h.sum()
    cf, ch = [0.0], [0.0]
    for v in up:
        m = p == v
        cf.append(cf[-1] + t[m].sum() / T)
        ch.append(ch[-1] + h[m].sum() / H)
    cf, ch = np.array(cf), np.array(ch)
    F = float(np.interp(target, ch, cf))     # ch is non-decreasing; ties handled by linear segments
    F = max(F, 1e-12)
    return {"F": F, "Pi": float(target / F), "n": int(len(p)), "hits": float(h.sum())}


def pi_hat(p, y, tau) -> dict:
    return gain_curve_index(p, y, tau)


def pi_hat_ipw(p, y, tau, mu, n_arms: int, eps0: float = 0.02) -> dict:
    from .logger import ipw_weights
    return gain_curve_index(p, y, tau, ipw_weights(mu, n_arms, eps0))

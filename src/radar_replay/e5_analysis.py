"""Aggregation and the Theorem 3 verdict for E5 (kept separate so it can be tested without running policies)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from . import e1


def summarize_pi(pis):
    out = {}
    for d in sorted({r["duty"] for r in pis}):
        for j in sorted({r["jitter"] for r in pis}):
            v = [r for r in pis if r["duty"] == d and r["jitter"] == j]
            out[f"duty={d},jitter={j}"] = {"pi_rung1_median": float(np.median([r["pi_rung1"] for r in v])),
                                           "pi_rung0_median": float(np.median([r["pi_rung0"] for r in v])),
                                           "pi_clairvoyant_median": float(np.median([r["pi_clairvoyant"] for r in v])),
                                           "hit_rate": float(np.mean([r["hit_rate"] for r in v])),
                                           "n_pulses_mean": float(np.mean([r["n_pulses"] for r in v])), "n_worlds": len(v)}
    return out


def _per_seed(pol, **sel):
    d = {}
    for r in pol:
        if all(r[k] == v for k, v in sel.items()):
            d[r["seed"]] = r["J"]
    return d


def diff(a, b):
    s = sorted(set(a) & set(b))
    return e1.ci_of(np.array([a[i] - b[i] for i in s]))


def analyse(pis, pol):
    pi = summarize_pi(pis)
    cells, rows = [], {}
    duties = sorted({r["duty"] for r in pol if r["kind"] == "periodic"})
    jit = sorted({r["jitter"] for r in pol if r["kind"] == "periodic"})
    rhos = sorted({r["rho"] for r in pol})
    for d in duties:
        for j in jit:
            for rho in rhos:
                J = {p: _per_seed(pol, kind="periodic", duty=d, jitter=j, rho=rho, policy=p) for p in ("S0", "S5b_c", "S5c_c", "S6", "S8", "S8_clairvoyant")}
                best5 = {s: max(J["S5b_c"][s], J["S5c_c"][s]) for s in J["S5b_c"]}
                c = {"duty": d, "jitter": j, "rho": rho, "pi_rung1": pi[f"duty={d},jitter={j}"]["pi_rung1_median"],
                     "mean_J": {p: float(np.mean(list(v.values()))) for p, v in J.items()},
                     "S8_minus_S0": diff(J["S8"], J["S0"]), "S8_minus_best_S5": diff(J["S8"], best5),
                     "S6_minus_S0": diff(J["S6"], J["S0"]),
                     "pi_clairvoyant": pi[f"duty={d},jitter={j}"]["pi_clairvoyant_median"],
                     "S8cl_minus_S0": diff(J["S8_clairvoyant"], J["S0"]), "S8cl_minus_best_S5": diff(J["S8_clairvoyant"], best5),
                     "S8cl_minus_S8": diff(J["S8_clairvoyant"], J["S8"])}
                c["high_pi"] = bool(c["pi_rung1"] >= 2.0)
                c["matched_rho"] = bool(rho <= 0.02)
                c["s8_wins"] = bool(c["S8_minus_S0"]["ci95"][0] > 0 and c["S8_minus_best_S5"]["ci95"][0] > 0)
                c["s8cl_wins"] = bool(c["S8cl_minus_S0"]["ci95"][0] > 0 and c["S8cl_minus_best_S5"]["ci95"][0] > 0)
                cells.append(c)
    ctrl = []
    for d in sorted({r["duty"] for r in pol if r["kind"] == "poisson"}):
        for rho in rhos:
            J = {p: _per_seed(pol, kind="poisson", duty=d, rho=rho, policy=p) for p in ("S0", "S5b_c", "S5c_c", "S6", "S8", "S8_clairvoyant")}
            best5 = {s: max(J["S5b_c"][s], J["S5c_c"][s]) for s in J["S5b_c"]}
            ctrl.append({"duty": d, "rho": rho, "mean_J": {p: float(np.mean(list(v.values()))) for p, v in J.items()},
                         "S8_minus_S0": diff(J["S8"], J["S0"]), "S8_minus_best_S5": diff(J["S8"], best5),
                         "S8cl_minus_S0": diff(J["S8_clairvoyant"], J["S0"])})
    return {"pi_by_world_type": pi, "cells": cells, "poisson_control": ctrl, "theorem3": verdict(cells)}


def verdict(cells):
    """Theorem 3, as formalized in docs/e5_d1_protocol.md (two parts)."""
    # part A: locked S8 (Rung 1). The premise is a forecast with Pi_hat >= 2.
    hi = [c for c in cells if c["high_pi"] and c["matched_rho"]]
    A = {"premise": "cells with locked-Rung-1 Pi_hat >= 2 and rho <= 0.02", "n_premise_cells": len(hi),
         "max_pi_rung1_over_cells": float(max(c["pi_rung1"] for c in cells)) if cells else None}
    if not hi:
        A["verdict"] = "not testable: no cell reaches Pi_hat >= 2 with the locked forecaster"
        A["holds"] = None
    else:
        A["cells_where_S8_wins"] = int(sum(c["s8_wins"] for c in hi))
        A["holds"] = bool(A["cells_where_S8_wins"] == len(hi))
        A["verdict"] = "holds" if A["holds"] else "fails"
    A["any_cell_where_locked_S8_beats_S0_and_best_S5"] = bool(any(c["s8_wins"] for c in cells))
    # part B: diagnostic with the clairvoyant forecaster (Pi >> 1 by construction)
    m = [c for c in cells if c["matched_rho"]]
    B = {"premise": "clairvoyant forecaster, rho <= 0.02", "n_cells": len(m),
         "min_pi_clairvoyant": float(min(c["pi_clairvoyant"] for c in m)) if m else None,
         "cells_where_S8_clairvoyant_wins": int(sum(c["s8cl_wins"] for c in m))}
    B["holds"] = bool(m) and B["cells_where_S8_clairvoyant_wins"] == len(m)
    B["verdict"] = "holds" if B["holds"] else "fails"
    return {"A_locked_S8_rung1": A, "B_clairvoyant_forecaster_diagnostic": B}

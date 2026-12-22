"""Figures for diagnostic v2, built from results/diagnostic_v2/*.json (branch `diagnostic-v2`)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import figures as F  # noqa: E402

OUT = "results/diagnostic_v2"


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300, metadata={"Software": None})
    plt.close(fig)


def forecaster_figure(out_dir=OUT):
    F._style()
    d = json.load(open(os.path.join(out_dir, "forecaster_diagnosis.json")))["cells"]
    models = [("a_rung0", "(a) Rung 0", F.GREY), ("b_rung1", "(b) Rung 1", F.PINK), ("c_dense_rung1", "(c) Rung 1, dense history (uses truth)", F.PALE_PINK),
              ("d_phase_locked", "(d) phase-locked (causal)", F.GREEN), ("clairvoyant", "clairvoyant", F.CHARCOAL)]
    cells = list(d)
    x = np.arange(len(cells))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    w = 0.16
    for key, ax, ylab in (("pi", axes[0], "predictability index Pi-hat (log)"), ("auroc", axes[1], "AUROC")):
        for i, (m, lab, c) in enumerate(models):
            ax.bar(x + (i - 2) * w, [d[cl]["models"][m][key] for cl in cells], w, color=c, edgecolor=F.CHARCOAL, linewidth=0.5, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(",", "\n") for c in cells])
        ax.set_ylabel(ylab)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.7, 150)
    axes[0].axhline(2, color=F.CHARCOAL, ls="--", lw=0.9, label="premise: Pi-hat >= 2")
    axes[0].axhline(1, color=F.GREY, lw=0.8)
    axes[0].set_title("E5 combs, development seeds 1000-1011: Pi-hat by forecaster", loc="left")
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("AUROC on the same windows", loc="left")
    axes[0].legend(fontsize=6.5, loc="upper left", ncol=2)
    fig.tight_layout()
    _save(fig, out_dir, "fig_forecaster_diagnosis")


def calibrator_figure(out_dir=OUT):
    F._style()
    d = json.load(open(os.path.join(out_dir, "calibrator_sensitivity.json")))
    cal = d["calibrators"]
    grid = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], color=F.GREY, ls=":", lw=1, label="identity")
    for k, v in cal.items():
        c, lw = (F.CHARCOAL, 2.2) if k == "frozen_rung1" else ((F.PINK, 2.2) if k == "loco_w500" else (F.GREEN, 1.1))
        ax.plot(grid, v["map_on_grid"], color=c, lw=lw, label=k)
    ax.set_xlabel("Rung 0 probability p0")
    ax.set_ylabel("calibrated probability")
    ax.set_title("Isotonic maps (frozen and six LOO folds)", loc="left")
    ax.legend(fontsize=6.5, ncol=2)
    ax = axes[0, 1]
    ax.plot([0, 1], [0, 1], color=F.GREY, ls=":", lw=1)
    for k, v, c, mk in (("uncalibrated Rung 0", d["uncalibrated_rung0"], F.GREY, "s"), ("frozen_rung1", cal["frozen_rung1"], F.CHARCOAL, "o"), ("loco_w500", cal["loco_w500"], F.PINK, "o"),
                        ("lodo_D1", cal["lodo_D1"], F.GREEN, "^")):
        r = [b for b in v["reliability"] if b["n"] > 0]
        ax.plot([b["mean_pred"] for b in r], [b["mean_obs"] for b in r], marker=mk, color=c, mec=F.CHARCOAL, mew=0.4, lw=1.3, ms=4.5, label=f"{k} (Brier {v['brier']:.3f})")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed hit rate")
    ax.set_title("Reliability on 10 validation scenes' windows", loc="left")
    ax.legend(fontsize=6.5)
    ax = axes[1, 0]
    edges = np.linspace(0, 1, 21)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    for lab, h, c, lw in (("before: Rung 0", d["uncalibrated_rung0"]["pred_hist_20bins"], F.GREY, 1.4), ("after: frozen", cal["frozen_rung1"]["pred_hist_20bins"], F.CHARCOAL, 1.6),
                          ("after: loco_w500", cal["loco_w500"]["pred_hist_20bins"], F.PINK, 1.6)):
        ax.step(ctr, np.maximum(h, 0.5), where="mid", color=c, lw=lw, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("windows")
    ax.set_title("Prediction distributions before and after calibration", loc="left")
    ax.legend(fontsize=6.5)
    ax = axes[1, 1]
    keys = list(cal)
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        s = cal[k]["S8_minus_S0_J"]
        c = F.CHARCOAL if k == "frozen_rung1" else (F.PINK if k == "loco_w500" else F.GREEN)
        ax.plot(s["ci95"], [yi, yi], color=c, lw=1.8, solid_capstyle="round")
        ax.plot([s["mean"]], [yi], "o", color=c, mec=F.CHARCOAL, mew=0.5, ms=5)
    ax.axvline(0, color=F.CHARCOAL, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{k}  (Brier {cal[k]['brier']:.3f})" for k in keys])
    ax.set_xlabel("J(S8) - J(S0), 29 test scenes, primary cell")
    ax.set_title("S8 minus S0 with each calibrator in place", loc="left")
    fig.tight_layout()
    _save(fig, out_dir, "fig_calibrator_sensitivity")


def make_all(out_dir=OUT):
    out = []
    if os.path.exists(os.path.join(out_dir, "forecaster_diagnosis.json")):
        forecaster_figure(out_dir)
        out.append("fig_forecaster_diagnosis")
    if os.path.exists(os.path.join(out_dir, "calibrator_sensitivity.json")):
        calibrator_figure(out_dir)
        out.append("fig_calibrator_sensitivity")
    return out


if __name__ == "__main__":
    print(make_all())

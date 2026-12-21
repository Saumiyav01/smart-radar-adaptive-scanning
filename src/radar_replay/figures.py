"""Phase 5 figures, regenerated from results/*.json only (no raw TSRD files needed).

    python reproduce_all.py --regenerate-figures
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WHITE, PALE_GREEN, PALE_PINK = "#FFFFFF", "#DDF3E5", "#F9E4EB"
GREEN, PINK, CHARCOAL, GREY, BORDER = "#91CDA8", "#E9AFC2", "#20262D", "#727C83", "#E8ECE9"
DPI = 300
FIGURES = ("fig1_e1_headline", "fig2_e2_e5_predictability", "fig3_e3_retune_ablation", "fig4_e4_d1_calibration_gap")
E1_POLICIES = ("S0", "S1", "S2", "S3", "S4", "S4b", "S5a_u", "S5a_c", "S5b_u", "S5b_c", "S5c_u", "S5c_c", "S6", "S7", "S8_r1", "S8_r2")
LABEL = {"S8_r1": "S8 v2 (Rung 1)", "S8_r2": "S8 v2 (Rung 2)", "S6": "S6 oracle", "S7": "S7 assoc. oracle"}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": BORDER, "axes.labelcolor": CHARCOAL,
        "xtick.color": GREY, "ytick.color": CHARCOAL, "text.color": CHARCOAL, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.facecolor": WHITE, "figure.facecolor": WHITE, "axes.grid": True, "grid.color": BORDER, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.hashsalt": "radar_replay"})


def _load(res, name):
    return json.load(open(os.path.join(res, name)))


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=DPI, metadata={"Software": None})
    plt.close(fig)


def _forest(ax, labels, means, los, his, colors, xlabel, title, zero=True):
    y = np.arange(len(labels))[::-1]
    for yi, m, lo, hi, c in zip(y, means, los, his, colors):
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.6, solid_capstyle="round")
        ax.plot([m], [yi], "o", color=c, mec=CHARCOAL, mew=0.5, ms=5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    if zero:
        ax.axvline(0, color=CHARCOAL, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")


def fig1(res, out):
    e1 = _load(res, "e1_summary.json")["policies"]
    names = [p for p in E1_POLICIES if p in e1]
    panels = [("J", "J (higher is better)", False), ("poi", "POI", False), ("mean_ttfi_s", "Mean TTFI, s (lower is better)", False),
              ("dwell_eff", "Dwell efficiency, emitters per dwell-second (log)", True)]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.6), sharey=True)
    y = np.arange(len(names))[::-1]
    col = {p: GREY for p in names}
    col.update({"S0": GREEN, "S6": CHARCOAL, "S7": CHARCOAL, "S8_r1": PINK, "S8_r2": PALE_PINK})
    for ax, (key, title, log) in zip(axes, panels):
        for yi, p in zip(y, names):
            d = e1[p][key]
            ax.plot(d["ci95"], [yi, yi], color=col[p], lw=1.8, solid_capstyle="round")
            ax.plot([d["mean"]], [yi], "o", color=col[p], mec=CHARCOAL, mew=0.5, ms=5)
        ax.axvline(e1["S0"][key]["mean"], color=GREEN, ls="--", lw=1)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(title)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL.get(p, p) for p in names])
    k2 = _load(res, "e1_summary.json")["K2"]["S8_r1_minus_S0_J"]
    fig.suptitle("E1: 29 held-out test scenes, mean over scenes with 95% bootstrap CIs. Dashed line: S0.  "
                 f"K2 (falsification condition) is met: J(S8) - J(S0) = {k2['mean']:+.3f} [{k2['ci95'][0]:+.3f}, {k2['ci95'][1]:+.3f}]",
                 x=0.01, ha="left", fontsize=9, color=CHARCOAL)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, FIGURES[0])


def fig2(res, out):
    e2 = _load(res, "e2_summary.json")["primary_sample_21_scenes_not_in_calibration_fold"]["arms"]
    e5 = _load(res, "e5_summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0]})
    arms = [("true", "True history", GREEN), ("shuffle", "Shuffled in-band gaps", GREY), ("poisson", "Rate-matched Poisson", PINK)]
    _forest(axes[0], [a[1] for a in arms], [e2[a[0]]["dJ"]["mean"] for a in arms], [e2[a[0]]["dJ"]["ci95"][0] for a in arms],
            [e2[a[0]]["dJ"]["ci95"][1] for a in arms], [a[2] for a in arms], "J(S8) - J(S0), 21 scenes", "E2: S8 gain over S0 by arm")
    cells = [c for c in e5["cells"] if c["rho"] == 0.02]
    x = np.arange(len(cells))
    series = [("S0", "S0", GREEN), ("S8", "S8 locked (Rung 1)", PINK), ("S8_clairvoyant", "S8 + clairvoyant window forecast (diagnostic)", PALE_PINK), ("S6", "S6 oracle", CHARCOAL)]
    w = 0.2
    for i, (k, lab, c) in enumerate(series):
        axes[1].bar(x + (i - 1.5) * w, [cc["mean_J"][k] for cc in cells], w, color=c, edgecolor=CHARCOAL, linewidth=0.5, label=lab)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"duty {c['duty']}\njitter {c['jitter']}" for c in cells])
    axes[1].set_ylim(0.4, 1.2)
    axes[1].set_ylabel("mean J (12 worlds per cell)")
    axes[1].set_title("E5: synthetic periodic worlds, rho = 0.02 s", loc="left")
    axes[1].legend(fontsize=6.3, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.2)
    w2 = 0.36
    axes[2].bar(x - w2 / 2, [c["pi_rung1"] for c in cells], w2, color=PINK, edgecolor=CHARCOAL, linewidth=0.5, label="locked Rung 1")
    axes[2].bar(x + w2 / 2, [c["pi_clairvoyant"] for c in cells], w2, color=PALE_GREEN, edgecolor=CHARCOAL, linewidth=0.5, label="clairvoyant (by construction)")
    axes[2].axhline(2, color=CHARCOAL, ls="--", lw=0.9)
    axes[2].text(len(cells) - 0.5, 2.15, "premise: Pi-hat >= 2", ha="right", fontsize=7)
    axes[2].axhline(1, color=GREY, lw=0.8)
    axes[2].set_yscale("log")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"duty {c['duty']}\njitter {c['jitter']}" for c in cells])
    axes[2].set_ylabel("predictability index Pi-hat (log)")
    axes[2].set_title("E5: forecast predictability", loc="left")
    axes[2].set_ylim(0.8, 40)
    axes[2].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    _save(fig, out, FIGURES[1])


def fig3(res, out):
    e3 = _load(res, "e3_summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    rhos = sorted(float(r) for r in e3["sweep"])
    ax = axes[0]
    for key, lab, c, off in (("S0", "S8 minus S0", GREEN, -0.0012), ("S5c_c", "S8 minus S5c_c", PINK, 0.0012)):
        m = [e3["sweep"][str(r)]["S8_minus"][key]["mean"] for r in rhos]
        lo = [e3["sweep"][str(r)]["S8_minus"][key]["ci95"][0] for r in rhos]
        hi = [e3["sweep"][str(r)]["S8_minus"][key]["ci95"][1] for r in rhos]
        xs = np.array(rhos) + off
        ax.errorbar(xs, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt="o-", color=c, mec=CHARCOAL, mew=0.5, lw=1.6, capsize=2.5, label=lab)
    rs = e3["rho_star"]["S5c_c"]["crossing_rho_s"]
    ax.axvline(rs, color=CHARCOAL, ls=":", lw=1)
    ax.text(rs + 0.002, ax.get_ylim()[0] + 0.01, f"rho* = {rs:.3f} s\n(vs S5c; no crossing vs S0)", fontsize=7)
    ax.axhline(0, color=CHARCOAL, lw=0.8)
    ax.set_xlabel("retune cost rho, s")
    ax.set_ylabel("difference in J (29 scenes)")
    ax.set_title("E3: retune sweep", loc="left")
    ax.legend(fontsize=7, loc="upper left")
    arms = [("S8_full", "S8 full"), ("S8_fixed_tau", "Fixed tau"), ("S8_unc_tau_no_rho", "Unc.-sized tau, rho ignored"),
            ("S8_no_rho", "S8 without rho"), ("S5b_u", "S5b_u (point + margin)"), ("S5b_c", "S5b_c")]
    ab = e3["ablation"]
    _forest(axes[1], [a[1] for a in arms], [ab[a[0]]["J_minus_S0"]["mean"] for a in arms], [ab[a[0]]["J_minus_S0"]["ci95"][0] for a in arms],
            [ab[a[0]]["J_minus_S0"]["ci95"][1] for a in arms], [PINK if a[0].startswith("S8") else GREY for a in arms], "J minus J(S0)", "E3: coupling ablation, rho = 0.02 s")
    folds = list(e3["folds"].items())
    _forest(axes[2], [f"{k.split('_',1)[1]}  ({v['cell']})" for k, v in folds], [v["S8_minus_S0_J"]["mean"] for _, v in folds],
            [v["S8_minus_S0_J"]["ci95"][0] for _, v in folds], [v["S8_minus_S0_J"]["ci95"][1] for _, v in folds], [PINK] * len(folds),
            "J(S8) - J(S0)", "E3: leave-one-out folds (K5)")
    fig.tight_layout()
    _save(fig, out, FIGURES[2])


def fig4(res, out):
    e4 = _load(res, "e4_summary.json")["by_eps"]
    d1 = _load(res, "d1_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    eps = ["0.0", "0.02", "0.05", "1.0"]
    lab = ["0%", "2%", "5%", "100%"]
    x = np.arange(len(eps))
    allw = [e4[e]["calibration_all_windows"] for e in eps]
    ax.bar(x - 0.2, [a["ece"] for a in allw], 0.38, color=PINK, edgecolor=CHARCOAL, linewidth=0.5, label="ECE, all executed windows")
    ax.plot(x - 0.2, [a["ece_null_floor"] for a in allw], "_", color=CHARCOAL, ms=26, mew=2, label="Monte Carlo null floor")
    pw = [e4[e].get("calibration_probe_windows") for e in eps]
    xp = [i for i, p in enumerate(pw) if p and p.get("n")]
    ax.bar([i + 0.2 for i in xp], [pw[i]["ece"] for i in xp], 0.38, color=PALE_GREEN, edgecolor=CHARCOAL, linewidth=0.5, label="ECE, probe windows only")
    ax.plot([i + 0.2 for i in xp], [pw[i]["ece_null_floor"] for i in xp], "_", color=GREY, ms=26, mew=2, label="null floor (same n)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"eps = {l}" for l in lab])
    ax.set_ylabel("binned ECE (10 bins)")
    ax.set_title("E4: calibration of the frozen Rung 1 forecaster", loc="left")
    ax.set_ylim(0, 0.09)
    ax.legend(fontsize=6.8, loc="upper right", markerscale=0.3, handlelength=1.4)
    ax = axes[1]
    t = d1["terms"]
    parts = [("Future knowledge\nS6 - S7", t["future_knowledge_S6_minus_S7"], d1["shares_of_total_regret"]["future_knowledge_S6_minus_S7"], GREEN),
             ("Association\nS7 - S4", t["association_S7_minus_S4"], d1["shares_of_total_regret"]["association_S7_minus_S4"], PALE_PINK),
             ("Algorithm\nS4 - S8", t["algorithm_S4_minus_S8"], d1["shares_of_total_regret"]["algorithm_S4_minus_S8"], PINK)]
    base = 0.0
    for i, (lbl, term, share, c) in enumerate(parts):
        ax.bar(i, term["mean"], 0.6, bottom=base, color=c, edgecolor=CHARCOAL, linewidth=0.5)
        ax.errorbar(i, base + term["mean"], yerr=[[term["mean"] - term["ci95"][0]], [term["ci95"][1] - term["mean"]]], color=CHARCOAL, lw=0.9, capsize=2.5)
        top = base + term["ci95"][1] - term["mean"] + term["mean"]
        ax.text(i, top + 0.006, f"{term['mean']:.3f}\n{share['mean'] * 100:.0f}% of total", ha="center", fontsize=7)
        base += term["mean"]
    tot = t["total_regret_S6_minus_S8"]
    ax.bar(3, tot["mean"], 0.6, color=CHARCOAL, edgecolor=CHARCOAL)
    ax.errorbar(3, tot["mean"], yerr=[[tot["mean"] - tot["ci95"][0]], [tot["ci95"][1] - tot["mean"]]], color=GREY, lw=0.9, capsize=2.5)
    ax.text(3, tot["ci95"][1] + 0.006, f"{tot['mean']:.3f}\ntotal", ha="center", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels([p[0] for p in parts] + ["Total regret\nS6 - S8"], fontsize=7)
    ax.set_ylabel("J regret vs the full-future oracle S6")
    ax.set_ylim(0, 0.215)
    ax.set_title("D1: association-gap waterfall (29 scenes)", loc="left")
    fig.tight_layout()
    _save(fig, out, FIGURES[3])


def regenerate(results_dir="results", out_dir="figures"):
    _style()
    for f in (fig1, fig2, fig3, fig4):
        f(results_dir, out_dir)
    return [os.path.join(out_dir, n + ext) for n in FIGURES for ext in (".pdf", ".png")]

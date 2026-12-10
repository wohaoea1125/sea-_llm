"""Verdict figure for the three-point design (§36): the 48-seed paired greedy
evaluation, which is the only cross-arm口径 that may be used for energy.

Inputs
    reports/three_point/three_point_summary.csv   (from analyze_three_point.py)

Panels
    (a) Pareto plane: sojourn vs flight energy per Mb, one point per checkpoint
    (b) pre-registered criterion 1: v53 - v54 at ep1400/1800/2000, with the
        ±10 % decision band drawn in
    (c) v53's own trajectory in the same evaluation (does 2000 episodes help?)
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "reports", "three_point", "three_point_summary.csv")
OUT = os.path.join(ROOT, "reports", "point_design_2026-12-10")
COLOR = {"v40": "#7f8c8d", "v54": "#c0392b", "v53": "#1f4e79"}


def style() -> None:
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.0, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
        "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
        "ytick.color": "#1b2631", "figure.facecolor": "white",
        "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
        "legend.frameon": False,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=int, nargs="+",
                    default=[800, 1000, 1400, 1800, 2000])
    args = ap.parse_args()

    d = pd.read_csv(SRC)
    d["fly"] = d["efly"] / d["thr"]
    d = d[d["ckpt"].isin(args.ckpts)].copy()
    os.makedirs(OUT, exist_ok=True)
    style()

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15))

    # ---- (a) Pareto plane -------------------------------------------------
    ax = axes[0]
    for arm, g in d.groupby("arm"):
        g = g.sort_values("ckpt")
        ax.plot(g["soj"], g["fly"], "-o", color=COLOR[arm], lw=1.5, ms=5.2,
                label=arm if arm != "v40" else "v40 (no penalty, div 0.3)")
        for _, r in g.iterrows():
            ax.annotate(f"{int(r['ckpt']) // 100}",
                        xy=(r["soj"], r["fly"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=6.8,
                        color=COLOR[arm])
    ax.set_xlabel("mean task sojourn  (s, greedy, 48 paired seeds)")
    ax.set_ylabel("flight energy per Mb  (J/Mb, greedy)")
    ax.set_title("(a) Pareto plane: v53 sits below v54 at every checkpoint")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.18, lw=0.6)

    # ---- (b) criterion 1 --------------------------------------------------
    ax = axes[1]
    ref = d[d["arm"] == "v54"].set_index("ckpt")
    cur = d[d["arm"] == "v53"].set_index("ckpt")
    ck = [c for c in args.ckpts if c >= 1400 and c in ref.index and c in cur.index]
    metrics = [("fly", "flight J/Mb"), ("j_per_mb_total", "total J/Mb"),
               ("soj", "sojourn"), ("p95", "p95 sojourn")]
    x = np.arange(len(ck))
    width = 0.2
    for i, (col, lab) in enumerate(metrics):
        vals = [100 * (cur.loc[c, col] - ref.loc[c, col]) / ref.loc[c, col] for c in ck]
        ax.bar(x + (i - 1.5) * width, vals, width, label=lab,
               color=["#b9770e", "#e59866", "#2471a3", "#7fb3d5"][i],
               edgecolor="white", lw=0.6)
    ax.axhspan(-10, 10, color="#95a5a6", alpha=0.13, lw=0)
    ax.axhline(-10, color="#7f8c8d", lw=0.9, ls="--")
    ax.axhline(0, color="#5d6d7e", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ep{c}" for c in ck])
    ax.set_ylabel("v53 relative to v54  (%)")
    ax.set_title("(b) criterion 1: the penalty pays for itself\n(negative = better)")
    ax.legend(fontsize=7.6, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), columnspacing=0.9, handlelength=1.4)
    ax.text(0.02, 0.93, "±10 % decision band", transform=ax.transAxes,
            fontsize=7.2, color="#7f8c8d")

    # ---- (c) v53 trajectory ----------------------------------------------
    ax = axes[2]
    g = d[d["arm"] == "v53"].sort_values("ckpt")
    ax.plot(g["ckpt"], g["soj"], "-o", color="#c0392b", lw=1.9, ms=5,
            label="sojourn (left)")
    ax.set_xlabel("checkpoint (episodes)")
    ax.set_ylabel("mean sojourn  (s)", color="#c0392b")
    ax.tick_params(axis="y", colors="#c0392b")
    ax.set_title("(c) longer training keeps paying, no plateau by 2000")
    ax2 = ax.twinx()
    ax2.plot(g["ckpt"], g["efly"] / g["thr"], "-s", color="#b9770e", lw=1.9,
             ms=4.6, label="flight J/Mb (right)")
    ax2.set_ylabel("flight J/Mb", color="#b9770e")
    ax2.tick_params(axis="y", colors="#b9770e")
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.grid(alpha=0.18, lw=0.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right")

    fig.suptitle("Three-point design verdict — greedy evaluation, 48 paired seeds",
                 fontsize=11.4, y=1.0)
    fig.tight_layout()
    p = os.path.join(OUT, "point_design_verdict.png")
    fig.savefig(p, bbox_inches="tight")
    print("saved", p)


if __name__ == "__main__":
    main()

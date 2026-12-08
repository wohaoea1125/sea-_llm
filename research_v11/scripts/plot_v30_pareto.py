"""v30 Pareto view: what a lower-side k constraint actually buys.

Because dR/dk ~ 0 (SSR falls and sim rises in almost exact cancellation), k used
to drift freely.  The k_lo knob turns that drift into a *choice*: each setting
sits on a clean trade-off between secrecy rate and semantic fidelity.

Left  : SSR vs similarity, one trajectory per arm (marker = start, X = latest)
Right : the same trade-off as a scatter over 60-episode means, with k annotated
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "runs", "v30_comparison")
os.makedirs(OUT, exist_ok=True)

ARMS = [
    ("v29_team_kpen_600_seed0", "baseline: one-sided k", "#5F5E5A"),
    ("v30_klo12_w05_700_seed0", "K1  k>=12  w=0.5", "#378ADD"),
    ("v30_klo14_w10_700_seed0", "K2  k>=14  w=1.0", "#A32D2D"),
    ("v30_hinge15_w05_700_seed0", "S1  hinge 0.15/0.5", "#1D9E75"),
]

plt.rcParams.update({
    "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.5, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(run):
    f = glob.glob(os.path.join(BASE, "runs", run, "MAPPO_DDQN*.csv"))
    if not f:
        return None
    return pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

for run, label, color in ARMS:
    d = load(run)
    if d is None:
        continue
    s = d[["avg_ssr_msuts_per_s", "avg_episode_similarity"]].rolling(
        41, center=True, min_periods=10).mean()
    a1.plot(s.avg_ssr_msuts_per_s, s.avg_episode_similarity,
            color=color, lw=1.7, alpha=0.9, label=label)
    a1.scatter([s.avg_ssr_msuts_per_s.iloc[0]], [s.avg_episode_similarity.iloc[0]],
               color=color, s=26, marker="o", zorder=5)
    a1.scatter([s.avg_ssr_msuts_per_s.iloc[-1]], [s.avg_episode_similarity.iloc[-1]],
               color=color, s=46, marker="X", zorder=6)

    m = d[["avg_ssr_msuts_per_s", "avg_episode_similarity", "avg_semantic_k"]].rolling(
        60, min_periods=60).mean().dropna()
    a2.scatter(m.avg_ssr_msuts_per_s, m.avg_episode_similarity,
               c=color, s=10, alpha=0.35)
    tail = m.tail(1)
    if len(tail):
        a2.annotate("%s\nk=%.1f" % (label.split(":")[0].split("  ")[0], tail.avg_semantic_k.iloc[0]),
                    (tail.avg_ssr_msuts_per_s.iloc[0], tail.avg_episode_similarity.iloc[0]),
                    textcoords="offset points", xytext=(8, 6), fontsize=8, color=color,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92))

a1.axhline(0.91, color="#888780", lw=1.0, ls="--", alpha=0.8)
a1.text(0.82, 0.9125, "sim floor 0.91", fontsize=8, color="#5F5E5A", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9))
a1.set_xlim(0.78, 1.82)
a1.set_xlabel("SSR (MSUT/s, 4 UAVs summed)")
a1.set_ylabel("semantic similarity")
a1.set_title("the same run walks a trade-off curve\ncircle = ep 1, X = latest", fontsize=10.5)
a1.legend(loc="lower left", fontsize=8, framealpha=0.95)

a2.set_xlim(0.78, 1.82)
a2.axhline(0.91, color="#888780", lw=1.0, ls="--", alpha=0.8)
a2.set_xlabel("SSR (MSUT/s)")
a2.set_ylabel("semantic similarity")
a2.set_title("60-episode means: k sets the operating point", fontsize=10.5)

fig.suptitle("v30 - dR/dk ~ 0 made k drift; a lower-side hinge turns drift into a controllable trade-off",
             fontsize=12, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.945])
p = os.path.join(OUT, "pareto.png")
fig.savefig(p, bbox_inches="tight")
print("saved", p)

print("\n%-34s %6s %7s %8s %8s %8s %8s" % ("arm", "n", "k", "sim", "SSR", "thr", "soj"))
for run, label, _ in ARMS:
    d = load(run)
    if d is None:
        continue
    t = d.tail(60)
    print("%-34s %6d %7.2f %8.4f %8.3f %8.1f %8.3f" % (
        label, len(d), t.avg_semantic_k.mean(), t.avg_episode_similarity.mean(),
        t.avg_ssr_msuts_per_s.mean(), t.total_episode_throughput_mbits.mean(),
        t.avg_completed_task_sojourn_s.mean()))

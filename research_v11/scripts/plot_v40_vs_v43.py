"""v40（W_EFLIGHT=0，2000 集）与 v43（W_EFLIGHT=1.0，1000 集）的终点对比。

要点：飞行能耗随训练集数单调下降 71 %，而 sojourn / p95 全程横盘 ——
能耗主要是训练时长的函数，奖励项只给同预算下的偏移。
全部为 48 配对种子、贪心动作、冻结 v23 DDQN 干扰机。
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "reports/v40_vs_v43_2026-12-10"
RB = "reports/rule_baselines_2026-12-10/rule_baselines_per_episode.csv"


def ld(path):
    e = pd.read_csv(path)
    e = e[e["policy"] == "learned"]
    return e


v43 = [
    (800, ld(RB)),
    (1000, ld(f"{D}/v43_ep1000_per_episode.csv")),
]
v40 = [(ep, ld(f"{D}/v40_ep{ep}_per_episode.csv")) for ep in (800, 1000, 1400, 1800, 2000)]

M = {
    "efly": lambda d: d.efly.mean() / d.thr.mean(),
    "soj": lambda d: d.soj.mean(),
    "p95": lambda d: d.p95.mean(),
}

C40, C43 = "#c0392b", "#1f6fb4"

fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

panels = [
    ("efly", "flight energy per Mb  (J/Mb)", "(a) energy keeps falling with training time"),
    ("soj", "end-to-end sojourn (s)", "(b) sojourn was flat long before that"),
    ("p95", "p95 sojourn (s)", "(c) so does the tail"),
]

for ax, (key, ylab, title) in zip(axes, panels):
    for data, col, lab, mk in ((v40, C40, "v40  (W$_{efly}$=0, 2000 ep)", "o"),
                               (v43, C43, "v43  (W$_{efly}$=1.0, 1000 ep)", "s")):
        xs = [e for e, _ in data]
        ys = [M[key](d) for _, d in data]
        ses = [d[key].std(ddof=1) / np.sqrt(len(d)) / (d.thr.mean() if key == "efly" else 1.0)
               for _, d in data]
        ax.errorbar(xs, ys, yerr=ses, marker=mk, ms=6.5, lw=1.7, color=col,
                    capsize=2.5, label=lab, zorder=3)
    ax.set(xlabel="training episodes", ylabel=ylab, title=title)
    ax.grid(alpha=0.25)
    ax.set_xlim(650, 2150)

# (a) 标注
ax = axes[0]
ax.annotate("77.0", (800, 77.0), xytext=(0, 9), textcoords="offset points",
            ha="center", fontsize=8.5, color=C40)
ax.annotate("22.0\n(−71 %)", (2000, 22.0), xytext=(-6, 12), textcoords="offset points",
            ha="center", fontsize=9, color=C40, weight="bold")
ax.annotate("65.6", (800, 65.6), xytext=(0, -16), textcoords="offset points",
            ha="center", fontsize=8.5, color=C43)
ax.annotate("57.3", (1000, 57.3), xytext=(14, 2), textcoords="offset points",
            ha="left", fontsize=8.5, color=C43)
ax.set_ylim(5, 95)
ax.text(1120, 8.5, "no energy term in this run, yet it drops 71 %", fontsize=8.8,
        color=C40, style="italic")

# (b) 标注横盘
ax = axes[1]
ax.axhspan(3.73, 3.96, color="#999", alpha=0.13, zorder=0)
ax.set_ylim(3.69, 4.01)
ax.text(700, 3.985, "all six checkpoints within 6 %", fontsize=8.6, color="#444")

axes[0].legend(loc="upper right", fontsize=8.4, frameon=False)

fig.suptitle("v40 vs the current recipe — 48 paired seeds, greedy actions, frozen DDQN jammer",
             fontsize=11, y=1.02)
fig.tight_layout()
out = os.path.join(D, "v40_vs_v43_training_time.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("[written]", os.path.abspath(out))

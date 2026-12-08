"""v30: does a lower-side k constraint stop the semantic drift?

Three arms, all on the fixed v23 DDQN opponent, seed 0, 700 episodes:
  K1  k_lo_w=0.5, k_lo=12   (gentle two-sided band)
  K2  k_lo_w=1.0, k_lo=14   (strong band)
  S1  hinge span 0.15 / w 0.5, no k_lo   (the ablation I originally proposed)
Reference: v29_team_kpen_600_seed0 (same beta=4 + team_reward recipe, one-sided k only).

Outputs runs/v30_comparison/kdrift.png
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
    ("v29_team_kpen_600_seed0", "v29 baseline (one-sided k)", "#888780", "-"),
    ("v30_klo12_w05_700_seed0", "K1 k>=12, w=0.5", "#378ADD", "-"),
    ("v30_klo14_w10_700_seed0", "K2 k>=14, w=1.0", "#A32D2D", "-"),
    ("v30_hinge15_w05_700_seed0", "S1 hinge 0.15 / w=0.5", "#1D9E75", "-"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def load(run):
    f = glob.glob(os.path.join(BASE, "runs", run, "MAPPO_DDQN*.csv"))
    if not f:
        return None
    d = pd.read_csv(f[0])
    d = d.sort_values("episode").reset_index(drop=True)
    return d


def ma(x, w=41):
    return pd.Series(x).rolling(w, center=True, min_periods=max(5, w // 4)).mean().values


fig, ax = plt.subplots(2, 3, figsize=(16.2, 8.6))

PANELS = [
    ("avg_semantic_k", "semantic k (higher = more units per transmission)", "k"),
    ("avg_episode_similarity", "semantic similarity", "sim"),
    ("total_episode_throughput_mbits", "throughput (Mb / episode)", "thr"),
    ("avg_completed_task_sojourn_s", "end-to-end sojourn (s)", "sojourn"),
    ("uav_episode_reward", "episode reward (NOT comparable across recipes)", "reward"),
    ("avg_k_high_penalty", "k penalty term per agent-step", "k penalty"),
]

for i, (col, title, short) in enumerate(PANELS):
    a = ax[i // 3, i % 3]
    for run, label, color, ls in ARMS:
        d = load(run)
        if d is None or col not in d.columns:
            continue
        a.plot(d.episode, ma(d[col].values), color=color, lw=1.9, ls=ls, label=label)
        if len(d) > 60:
            a.scatter([d.episode.iloc[-1]], [d[col].tail(20).mean()],
                      color=color, s=18, zorder=5)
    a.set_title(title, fontsize=10.5)
    a.set_xlabel("episode")

a = ax[0, 0]
a.legend(loc="lower right", fontsize=7.6, framealpha=0.93)
a.set_ylim(9.0, max(19.0, a.get_ylim()[1] + 0.8))

fig.suptitle(
    "v30 - the k penalty was a one-sided hinge, so k_w did nothing while k sat at 10-11.6",
    fontsize=12.5, y=0.985)

fig.tight_layout(rect=[0, 0, 1, 0.955])
p = os.path.join(OUT, "kdrift.png")
fig.savefig(p, bbox_inches="tight")
print("saved", p)

print("\n%-34s %6s %8s %8s %8s %8s %9s" % ("arm", "n", "k", "sim", "thr", "sojourn", "k_pen"))
for run, label, _, _ in ARMS:
    d = load(run)
    if d is None:
        print("%-34s missing" % run)
        continue
    t = d.tail(60)
    print("%-34s %6d %8.2f %8.4f %8.1f %8.3f %9.4f" % (
        label, len(d), t.avg_semantic_k.mean(), t.avg_episode_similarity.mean(),
        t.total_episode_throughput_mbits.mean(), t.avg_completed_task_sojourn_s.mean(),
        t.avg_k_high_penalty.mean()))

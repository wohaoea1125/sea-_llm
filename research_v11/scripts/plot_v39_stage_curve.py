"""The convergence curve the paper needs: fixed jammer, paired eval seeds,
checkpoints 100..600 of v39 (beta=0, ue_attn_head on, no k penalty, delay term 0.8).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "runs", "_feval_v39b0", "fixed_evaluation_summary.csv")
OUT = os.path.join(ROOT, "runs", "semantic_audit")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(CSV).sort_values("checkpoint_episode")
ep = d.checkpoint_episode.to_numpy()

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 160, "savefig.dpi": 160,
})

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))

# (a) sojourn
ax = axes[0]
ax.plot(ep, d.avg_completed_task_sojourn_s, "o-", color="#1f4e79", lw=1.8, ms=5)
ax.fill_between(ep,
                d.avg_completed_task_sojourn_s - d.avg_completed_task_sojourn_s_std,
                d.avg_completed_task_sojourn_s + d.avg_completed_task_sojourn_s_std,
                color="#1f4e79", alpha=0.18, lw=0)
ax.axhline(8.34, color="#c0392b", ls="--", lw=1.2)
ax.text(72, 8.60, "uniform random 8.34 s", color="#c0392b", va="bottom", fontsize=8)
ax.axhline(3.71, color="#27ae60", ls=":", lw=1.4)
ax.text(72, 3.30, "best rule 3.71 s", color="#27ae60", va="top", fontsize=8)
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("task sojourn (s)")
ax.set_title("(a) sojourn  18.6 s $\\rightarrow$ 3.72 s  ($-$80 %)", fontsize=10.2)
ax.set_xlim(60, 640)
ax.set_ylim(0, 21)

# (b) throughput
ax = axes[1]
ax.plot(ep, d.total_episode_throughput_mbits, "s-", color="#8e44ad", lw=1.8, ms=4.5)
ax.fill_between(ep,
                d.total_episode_throughput_mbits - d.total_episode_throughput_mbits_std,
                d.total_episode_throughput_mbits + d.total_episode_throughput_mbits_std,
                color="#8e44ad", alpha=0.16, lw=0)
ax.axhline(386.0, color="#27ae60", ls=":", lw=1.4)
ax.text(72, 388.0, "ceiling 386 Mb", color="#27ae60", va="bottom", fontsize=8)
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("episode throughput (Mb)")
ax.set_title("(b) throughput  236 $\\rightarrow$ 385.6 Mb  ($+$63 %)", fontsize=10.2)
ax.set_xlim(60, 640)
ax.set_ylim(200, 410)

# (c) served vs arrived + backlog on twin axis
ax = axes[2]
ax.plot(ep, d.episode_served_over_arrived, "^-", color="#e67e22", lw=1.8, ms=4.5,
        label="served / arrived")
ax.set_ylim(0.5, 1.02)
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("served / arrived")
ax2 = ax.twinx()
ax2.plot(ep, d.end_backlog_mbits, "v--", color="#7f8c8d", lw=1.4, ms=4,
         label="end backlog (Mb)")
ax2.set_ylabel("end backlog (Mb)", color="#5d6d7e")
ax2.tick_params(axis="y", colors="#5d6d7e")
ax2.spines["top"].set_visible(False)
ax.set_title("(c) it stops dropping work: 0.59 $\\rightarrow$ 0.964", fontsize=10.2)
ax.set_xlim(60, 640)
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.8,
          loc="center right", frameon=False)

fig.suptitle("Route A with the permutation-invariant UE head: the first curve that rises "
             "and then plateaus  (fixed jammer, 24 paired eval seeds)", fontsize=11.4, y=1.02)
fig.tight_layout()
out = os.path.join(OUT, "v39_stage_curve.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

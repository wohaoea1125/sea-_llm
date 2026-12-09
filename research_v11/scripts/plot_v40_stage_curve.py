"""v40: the 2000-episode convergence curve, fixed jammer, 24 paired eval seeds.

Reads runs/_feval_v40b/fixed_evaluation_summary.csv (greedy UAV policy,
eval seeds 98000+, frozen v23 DDQN jammer) and draws the three panels the
paper needs: sojourn, throughput, and "does it still drop work".
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "runs", "_feval_v40b", "fixed_evaluation_summary.csv")
OUT = os.path.join(ROOT, "reports", "semantic_audit_2026-12-09")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(CSV).sort_values("checkpoint_episode")
ep = d.checkpoint_episode.to_numpy()

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))

# (a) sojourn
ax = axes[0]
ax.plot(ep, d.avg_completed_task_sojourn_s, "o-", color="#1f4e79", lw=1.9, ms=5)
ax.fill_between(ep,
                d.avg_completed_task_sojourn_s - d.avg_completed_task_sojourn_s_std,
                d.avg_completed_task_sojourn_s + d.avg_completed_task_sojourn_s_std,
                color="#1f4e79", alpha=0.16, lw=0)
ax.axhline(8.34, color="#c0392b", ls="--", lw=1.2)
ax.text(1080, 8.55, "uniform random  8.34 s", color="#c0392b", va="bottom", fontsize=8)
ax.axhline(3.71, color="#1e8449", ls=":", lw=1.4)
ax.text(1080, 3.45, "best rule  3.71 s", color="#1e8449", va="top", fontsize=8)
ax.annotate("3.73 s @ ep600", xy=(600, 3.73), xytext=(760, 5.4),
            fontsize=8, color="#1f4e79",
            arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0))
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("task sojourn (s)")
ax.set_title("(a) sojourn  8.63 s $\\rightarrow$ 3.73 s  ($-$57 %)", fontsize=10.2)
ax.set_xlim(0, 2100)
ax.set_ylim(2.8, 9.2)

# (b) throughput
ax = axes[1]
ax.plot(ep, d.total_episode_throughput_mbits, "s-", color="#7d3c98", lw=1.9, ms=4.5)
ax.fill_between(ep,
                d.total_episode_throughput_mbits - d.total_episode_throughput_mbits_std,
                d.total_episode_throughput_mbits + d.total_episode_throughput_mbits_std,
                color="#7d3c98", alpha=0.15, lw=0)
ax.axhline(386.0, color="#1e8449", ls=":", lw=1.4)
ax.text(1080, 387.2, "physical ceiling  386 Mb", color="#1e8449", va="bottom", fontsize=8)
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("episode throughput (Mb)")
ax.set_title("(b) throughput  356 $\\rightarrow$ 384.5 Mb  ($+$8 %)", fontsize=10.2)
ax.set_xlim(0, 2100)
ax.set_ylim(348, 392)

# (c) served/arrived + backlog
ax = axes[2]
ax.plot(ep, d.episode_served_over_arrived, "^-", color="#d35400", lw=1.9, ms=4.5,
        label="served / arrived")
ax.set_ylim(0.86, 0.985)
ax.set_xlabel("training checkpoint (episode)")
ax.set_ylabel("served / arrived")
ax2 = ax.twinx()
ax2.plot(ep, d.end_backlog_mbits, "v--", color="#7f8c8d", lw=1.5, ms=4,
         label="end backlog (Mb)")
ax2.set_ylabel("end backlog (Mb)", color="#5d6d7e")
ax2.tick_params(axis="y", colors="#5d6d7e")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(True)
ax.set_title("(c) served / arrived  0.891 $\\rightarrow$ 0.962", fontsize=10.2)
ax.set_xlim(0, 2100)
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.8,
          loc="center right", frameon=False)

fig.suptitle("v40: route A + permutation-invariant UE head, 2000 episodes "
             "(frozen v23 jammer, 24 paired eval seeds, greedy policy)",
             fontsize=11.4, y=1.02)
fig.tight_layout()
out = os.path.join(OUT, "v40_stage_curve.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

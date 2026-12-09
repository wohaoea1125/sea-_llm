"""v40 reward curves: UAV vs jammer returns, the five reward components,
and whether the rise tracks the metric it is supposed to reward.

All averages are 200-episode moving averages computed with a 'valid' window,
so the x axis starts at episode 200 and no fake drop appears at the tail.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = [os.path.join(ROOT, "runs", "v40_routeA_attn_2000_seed0", f)
       for f in os.listdir(os.path.join(ROOT, "runs", "v40_routeA_attn_2000_seed0"))
       if f.startswith("MAPPO_") and f.endswith(".csv")][0]
OUT = os.path.join(ROOT, "reports", "semantic_audit_2026-12-09")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(CSV)
d.columns = [c.strip() for c in d.columns]
ep = d.iloc[:, 0].to_numpy()

def ma(x, w=200):
    x = np.asarray(x, dtype=float)
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid"), ep[w - 1:]

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})

fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.95))

# (a) UAV vs jammer return
ax = axes[0]
for col, colr, lab in [("uav_episode_reward", "#1f4e79",
                        "UAV (team)   103 $\\rightarrow$ 260  (+152 %)"),
                       ("jammer_episode_reward", "#d35400",
                        "jammer (DDQN)   126 $\\rightarrow$ 148  (+17 %)")]:
    y, x = ma(d[col])
    ax.plot(x, y, color=colr, lw=1.9, label=lab)
ax.set_xlabel("episode")
ax.set_ylabel("episode return")
ax.set_title("(a) episode return:  UAV rises then plateaus,\njammer only creeps up", fontsize=10.0)
ax.legend(frameon=False, fontsize=8.2, loc="lower right")
ax.set_xlim(200, 2000)
ax.set_ylim(85, 295)

# (b) components
ax = axes[1]
comp = [("avg_throughput_reward", "throughput", "#7d3c98"),
        ("avg_security_reward", "security (SSR)", "#1e8449"),
        ("avg_diversity_bonus", "diversity (constant!)", "#b7950b"),
        ("avg_semantic_penalty", "semantic penalty", "#c0392b"),
        ("avg_delay_reward", "queue-delay reward", "#2471a3")]
for col, lab, colr in comp:
    y, x = ma(d[col])
    dashed = (col == "avg_diversity_bonus")
    ax.plot(x, y, color=colr, lw=2.6 if dashed else 1.8,
            ls="--" if dashed else "-", label=lab)
ax.axhline(0.0, color="#7f8c8d", lw=1.0, ls="-")
ax.set_xlabel("episode")
ax.set_ylabel("reward component  (per agent-step)")
ax.set_title("(b) components: only delay / throughput /\nsecurity move; diversity is dead weight", fontsize=10.0)
ax.legend(frameon=False, fontsize=7.8, loc="upper center",
          bbox_to_anchor=(0.5, -0.20), ncol=3, handlelength=1.6,
          columnspacing=1.0)
ax.set_xlim(200, 2000)
ax.set_ylim(-1.45, 1.55)
ax.annotate("constant 0.300 = 37 % of return", xy=(760, 0.30), xytext=(820, -0.72),
            fontsize=8, color="#b7950b",
            arrowprops=dict(arrowstyle="->", color="#b7950b", lw=0.9))

# (c) return vs sojourn, twin axis
ax = axes[2]
y_r, x_r = ma(d["uav_episode_reward"])
ax.plot(x_r, y_r, color="#1f4e79", lw=1.9)
ax.set_xlabel("episode")
ax.set_ylabel("UAV episode return", color="#1f4e79")
ax.tick_params(axis="y", colors="#1f4e79")
ax2 = ax.twinx()
y_s, x_s = ma(d["avg_completed_task_sojourn_s"])
ax2.plot(x_s, y_s, color="#c0392b", lw=1.9, ls="--")
ax2.set_ylabel("task sojourn (s)", color="#c0392b")
ax2.tick_params(axis="y", colors="#c0392b")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(True)
ax.set_title("(c) the return rise tracks the sojourn drop\n(no 'reward the lazy policy' inversion)", fontsize=10.0)
ax.set_xlim(200, 2000)

fig.suptitle("v40 reward structure, 2000 episodes (200-episode moving average)",
             fontsize=11.4, y=1.03)
fig.tight_layout()
out = os.path.join(OUT, "v40_reward_curves.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

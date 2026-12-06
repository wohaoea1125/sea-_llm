"""Why the v23 UAV arm looks slow to converge: separate the task from the残差.

Fig (1x3)
    A  settling time per metric  -- throughput/completion settle at ep 1,
       sim at ~1500, k at ~1900, SSR/delay/sojourn never.
    B  policy-side activity       -- entropy_disc and approx_kl are flat over
       2000 episodes: the 25-way UE head is not specialising at all.
    C  k and sim trajectories     -- k oscillates 9.4..14.3 before settling.
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "v23_jammer_curves"
OUT.mkdir(parents=True, exist_ok=True)
W = 101


def load_csv(pat):
    f = glob.glob(str(ROOT / "runs" / pat))
    if not f:
        raise FileNotFoundError(pat)
    return pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)


d = load_csv("v23_beta4_sim15_2000_seed0/MAPPO_DDQN*.csv")
d0 = load_csv("v23_beta0_sim15_2000_seed0/MAPPO_DDQN*.csv")
dg = pd.read_csv(glob.glob(str(ROOT / "runs" / "v23_beta4_sim15_2000_seed0" / "diag_ppo*.csv"))[0])
dg0 = pd.read_csv(glob.glob(str(ROOT / "runs" / "v23_beta0_sim15_2000_seed0" / "diag_ppo*.csv"))[0])

C_B4, C_B0, C_K, C_SIM, C_KL = "#12508F", "#B08B3E", "#8E5A9E", "#C0453F", "#3F8F6B"

fig, ax = plt.subplots(1, 3, figsize=(18.0, 5.9))

# ---- A: settling time
mets = [
    ("throughput", "total_episode_throughput_mbits", True),
    ("completion", "episode_task_completion_fraction", True),
    ("diversity bonus", "avg_diversity_bonus", True),
    ("backlog", "end_backlog_mbits", True),
    ("similarity", "avg_episode_similarity", True),
    ("semantic k", "avg_semantic_k", True),
    ("sojourn", "avg_completed_task_sojourn_s", False),
    ("SSR", "avg_ssr_msuts_per_s", False),
    ("link delay", "avg_episode_delay", False),
]
rows = []
for lab, col, _ in mets:
    s = d[col].rolling(W, center=True, min_periods=1).mean()
    fin = s.tail(200).mean()
    e1 = next((d.episode.iloc[i] for i in range(len(s))
               if ((s - fin).abs() <= 0.01 * abs(fin)).iloc[i:].all()), None)
    rows.append((lab, e1))
rows = rows[::-1]
a = ax[0]
for i, (lab, e) in enumerate(rows):
    val = e if e is not None else 2000
    never = e is None
    col = "#B9B6AE" if never else ("#12508F" if val < 800 else "#C0453F")
    a.barh(i, val, height=0.62, color=col, edgecolor="none")
    txt = f"ep {val}" if not never else f"never (>{2000})"
    a.text(val + 25, i, txt, va="center", fontsize=8.5)
a.set_yticks(range(len(rows)))
a.set_yticklabels([r[0] for r in rows], fontsize=9)
a.set_xlim(0, 2500)
a.set_xlabel("episode where MA101 stays inside +/-1% of final")
a.set_title("(1) what actually takes 2000 episodes\n"
            "throughput/completion are settled at ep 1", fontsize=10.5)
a.grid(axis="x", alpha=0.25, lw=0.6)

# ---- B: policy activity
a = ax[1]
a.plot(dg.episode, dg.entropy_disc, color=C_B4, lw=1.8, label="entropy_disc, beta=4")
a.plot(dg0.episode, dg0.entropy_disc, color=C_B0, lw=1.5, ls="--", label="entropy_disc, beta=0")
a.axhline(np.log(25), color="k", lw=0.8, ls=":", alpha=0.6)
a.text(30, np.log(25) - 0.05, "log 25 = 3.219 (uniform)", fontsize=8, alpha=0.8)
a.set_ylabel("25-way UE-selection entropy (nat)")
a.set_ylim(2.0, 3.35)
a2 = a.twinx()
a2.plot(dg.episode, dg.approx_kl, color=C_KL, lw=1.2, alpha=0.9, label="approx_kl")
a2.set_ylabel("approx KL per update", color=C_KL)
a2.tick_params(axis="y", labelcolor=C_KL)
a2.set_ylim(0, 0.02)
a.set_title("(2) policy-side activity is FLAT for 2000 episodes\n"
            f"entropy {dg.entropy_disc.head(40).mean():.3f} -> {dg.entropy_disc.tail(40).mean():.3f}, "
            f"KL {dg.approx_kl.head(40).mean():.5f} -> {dg.approx_kl.tail(40).mean():.5f}", fontsize=10.5)
from matplotlib.lines import Line2D
h1, l1 = a.get_legend_handles_labels()
h2 = [Line2D([], [], color=C_KL, lw=1.2, label="approx_kl")]
a.legend(h1 + h2, l1 + ["approx_kl"], loc="center right", fontsize=8, framealpha=0.95)
a.set_xlabel("episode")
a.grid(alpha=0.25, lw=0.6)

# ---- C: k and sim
a = ax[2]
ep = d.episode
k = d.avg_semantic_k
sim = d.avg_episode_similarity
a.plot(ep, k, color=C_K, lw=0.45, alpha=0.25)
a.plot(ep, k.rolling(W, center=True, min_periods=1).mean(), color=C_K, lw=2.0, label="semantic k (MA101)")
a.set_ylabel("semantic k", color=C_K)
a.tick_params(axis="y", labelcolor=C_K)
a.set_ylim(5, 20)
a3 = a.twinx()
a3.plot(ep, sim, color=C_SIM, lw=0.45, alpha=0.2)
a3.plot(ep, sim.rolling(W, center=True, min_periods=1).mean(), color=C_SIM, lw=2.0, label="similarity (MA101)")
a3.set_ylabel("semantic similarity", color=C_SIM)
a3.tick_params(axis="y", labelcolor=C_SIM)
a3.set_ylim(0.86, 0.955)
a.axvspan(600, 900, color="#12508F", alpha=0.06)
a.set_title("(3) residual dims wander instead of climbing\n"
            "k 12.8 -> 14.3 -> 9.4 -> 11.2 (non-monotone)", fontsize=10.5)
h1, l1 = a.get_legend_handles_labels()
h2, l2 = a3.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, framealpha=0.95)
a.set_xlabel("episode")
a.grid(alpha=0.25, lw=0.6)

for a in ax:
    a.tick_params(labelsize=8.5)
fig.suptitle("v23 UAV arm: the task converges in 1 episode; the residual dimensions take 2000 because the actor head is frozen",
             fontsize=12.5, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.945))
fig.savefig(OUT / "panel_convergence_speed.png", dpi=140)
print("saved", OUT / "panel_convergence_speed.png")
for lab, e in rows[::-1]:
    print(f"{lab:16s} settled at ep {e}")

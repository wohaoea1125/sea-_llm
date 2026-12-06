"""Reward decomposition for the accepted v23 recipe (2000 episodes, no-LLM).

Four terms carry the whole reward:
    throughput  = 1.0 * clip(proc / 0.90 Mb, 0, 2)
    SSR         = 1.5 * 2x/(1+x),  x = SSR / 1.3
    semantic    = -1.5 * clip((0.91 - sim) / 0.02, 0, 1)      (floor hinge)
    diversity   = +0.3 if the four UAVs pick different UEs
Everything else (delay, k high/low, battery, small-task, collision, duplicate,
backlog, completion ...) evaluates to exactly 0.0 in this recipe.

Fig 1: the four terms over training, plus the per-episode composition.
Fig 2: what deleting the semantic penalty does to the reward -- the score goes
       up 23% while the policy gets worse.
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
OUT = ROOT / "runs" / "v23_final_curves"
W = 101
NE = 2000

B4 = [f"v23_beta4_sim15_2000_seed{s}" for s in range(3)]
B0 = ["v23_beta0_sim15_2000_seed0"]
V22 = [f"v22_beta4_2000_seed{s}" for s in range(3)]

C_B4 = "#12508F"
C_B0 = "#8E3B3B"
C_V22 = "#C0453F"
C_THR = "#2C6E9B"
C_SSR = "#3F8F6B"
C_SIM = "#C0453F"
C_DIV = "#B08B3E"


def load(name: str) -> pd.DataFrame:
    files = glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN*.csv"))
    if not files:
        raise FileNotFoundError(name)
    return pd.read_csv(files[0]).sort_values("episode").reset_index(drop=True)


def ma(x, w=W):
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().to_numpy()


def matrix(runs, col):
    return np.vstack([load(r).set_index("episode")[col].reindex(range(1, NE + 1)).interpolate().to_numpy()
                      for r in runs])


def draw(ax, runs, col, color, label, ls="-", lw=2.1, band=True):
    m = matrix(runs, col)
    mu = m.mean(0)
    ax.plot(np.arange(1, NE + 1), ma(mu), color=color, ls=ls, lw=lw, label=label)
    if band and m.shape[0] > 1:
        sem = m.std(0, ddof=1) / np.sqrt(m.shape[0])
        ax.fill_between(np.arange(1, NE + 1), ma(mu - sem), ma(mu + sem), color=color, alpha=0.15, lw=0)


def tidy(ax, ylab, title):
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, NE)


TERMS = [
    ("avg_throughput_reward", "Throughput term  (w = 1.0)"),
    ("avg_security_reward", "SSR term  (w = 1.5)"),
    ("avg_semantic_floor_penalty", "Semantic hinge  (w = -1.5, floor 0.91)"),
    ("avg_diversity_bonus", "No-collision bonus  (+0.3)"),
]


def fig_terms():
    fig = plt.figure(figsize=(15.6, 9.2))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    draw(ax, B4, "uav_episode_reward", C_B4, "beta=4, sim_w=1.5 (3 seeds)")
    draw(ax, B0, "uav_episode_reward", C_B0, "beta=0, sim_w=1.5")
    draw(ax, V22, "uav_episode_reward", C_V22, "beta=4, sim_w=0 (penalty off)", ls="--")
    ax.set_ylim(415, 730)
    tidy(ax, "Episode reward (4 agents)", "(a) Total reward")
    ax.legend(fontsize=7.8, loc="lower center", frameon=False)

    for k, (col, ylab) in enumerate(TERMS[:3]):
        ax = fig.add_subplot(gs[0, k + 1]) if k < 2 else fig.add_subplot(gs[1, 0])
        draw(ax, B4, col, C_B4, "beta=4, sim_w=1.5 (3 seeds)")
        draw(ax, B0, col, C_B0, "beta=0, sim_w=1.5")
        draw(ax, V22, col, C_V22, "beta=4, sim_w=0", ls="--")
        tidy(ax, "Per agent-step", f"({chr(98 + k)}) {ylab}")
        if col == "avg_semantic_floor_penalty":
            ax.axhline(0.0, color="#999999", lw=0.9, ls=":")
            ax.text(1000, -0.004, "penalty disabled -> identically 0", fontsize=7.8,
                    color="#777777", ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            ax.set_ylim(-0.265, 0.02)

    # (e) stacked composition, beta=4 mean
    ax = fig.add_subplot(gs[1, 1])
    ep = np.arange(1, NE + 1)
    pos = np.zeros(NE)
    for col, c, lab in [("avg_throughput_reward", C_THR, "throughput"),
                        ("avg_security_reward", C_SSR, "SSR"),
                        ("avg_diversity_bonus", C_DIV, "no-collision")]:
        y = ma(matrix(B4, col).mean(0))
        ax.fill_between(ep, pos, pos + y, color=c, alpha=0.85, lw=0, label=lab)
        pos = pos + y
    pen = ma(matrix(B4, "avg_semantic_floor_penalty").mean(0))
    ax.fill_between(ep, 0, pen, color=C_SIM, alpha=0.85, lw=0, label="semantic hinge")
    total = ma(matrix(B4, "uav_episode_reward").mean(0) / 320.0)
    ax.plot(ep, total, color="black", lw=1.6, label="total")
    ax.set_ylim(-0.30, 2.70)
    tidy(ax, "Contribution per agent-step", "(e) Composition of one agent-step (beta=4)")
    ax.legend(fontsize=7.8, loc="upper left", frameon=False, ncol=2)

    # (f) bar comparison
    ax = fig.add_subplot(gs[1, 2])
    arms = [("v23 beta=4\nsim_w=1.5", B4), ("v23 beta=0\nsim_w=1.5", B0), ("v22 beta=4\nsim_w=0", V22)]
    cols = ["avg_throughput_reward", "avg_security_reward", "avg_diversity_bonus"]
    colors = [C_THR, C_SSR, C_DIV]
    labels = ["throughput", "SSR", "no-collision"]
    x = np.arange(len(arms))
    bottom = np.zeros(len(arms))
    for col, c, lab in zip(cols, colors, labels):
        vals = np.array([np.mean([load(r).iloc[-200:][col].mean() for r in rr]) for _, rr in arms])
        ax.bar(x, vals, 0.55, bottom=bottom, color=c, alpha=0.85, label=lab, ec="white", lw=1.2)
        bottom += vals
    penv = np.array([np.mean([load(r).iloc[-200:]["avg_semantic_floor_penalty"].mean() for r in rr]) for _, rr in arms])
    ax.bar(x, penv, 0.28, color=C_SIM, alpha=0.9, label="semantic hinge", ec="white", lw=1.2)
    for i, (b, p) in enumerate(zip(bottom, penv)):
        ax.text(i, b + 0.05, f"total {b + p:.2f}", ha="center", fontsize=9, fontweight="bold")
        if abs(p) > 1e-6:
            ax.text(i, p - 0.06, f"{p:.2f}", ha="center", va="top", fontsize=8.2, color=C_SIM)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in arms], fontsize=8.6)
    ax.axhline(0, color="#666666", lw=1.0)
    ax.set_ylim(-0.45, 3.05)
    ax.set_ylabel("Per agent-step", fontsize=10)
    ax.set_title("(f) Steady-state make-up (last 200 episodes)", fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6, axis="y")
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.8, loc="upper left", frameon=False, ncol=2)

    fig.suptitle("v23 reward, 2000 episodes, no-LLM  |  R = 1.5 s_ssr + 1.0 s_thr - 1.5 hinge + 0.3",
                 fontsize=12.5, fontweight="bold", x=0.045, ha="left", y=0.985)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_v23_reward.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


def fig_trap():
    """Deleting the semantic hinge raises the score while the policy degrades."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4))
    fig.subplots_adjust(wspace=0.30)

    ax = axes[0]
    draw(ax, B4, "uav_episode_reward", C_B4, "sim_w = 1.5  (kept)")
    draw(ax, V22, "uav_episode_reward", C_V22, "sim_w = 0  (deleted)", ls="--")
    tidy(ax, "Episode reward (4 agents)", "(a) Score goes up when the penalty is deleted")
    ax.legend(fontsize=8.4, loc="lower right", frameon=False)

    ax = axes[1]
    draw(ax, B4, "avg_semantic_floor_penalty", C_B4, "sim_w = 1.5")
    draw(ax, V22, "avg_semantic_floor_penalty", C_V22, "sim_w = 0", ls="--")
    ax.axhline(0, color="#999999", ls=":", lw=0.9)
    tidy(ax, "Hinge value per agent-step", "(b) Because that term is exactly zero")
    ax.legend(fontsize=8.4, loc="lower left", frameon=False)

    ax = axes[2]
    m4 = matrix(B4, "avg_episode_similarity")
    m22 = matrix(V22, "avg_episode_similarity")
    ep = np.arange(1, NE + 1)
    ax.plot(ep, ma(m4.mean(0)), color=C_B4, lw=2.2, label="sim_w = 1.5")
    ax.plot(ep, ma(m22.mean(0)), color=C_V22, lw=2.2, ls="--", label="sim_w = 0")
    ax.fill_between(ep, ma(m4.mean(0)), ma(m22.mean(0)), color="#DDDDDD", alpha=0.5, lw=0)
    ax.annotate("0.265 of similarity\ncosts 0.6% throughput",
                xy=(1250, 0.745), xytext=(200, 0.775), fontsize=8.6, color="#444444",
                arrowprops=dict(arrowstyle="->", color="#888888", lw=1.0))
    ax.set_ylim(0.62, 0.945)
    tidy(ax, "Semantic similarity", "(c) While the policy degrades")
    ax.legend(fontsize=8.4, loc="lower left", frameon=False)

    fig.suptitle("Why the reward cannot be trusted as a score: the collapsed arm reports the highest return",
                 fontsize=12.2, fontweight="bold", x=0.045, ha="left", y=1.02)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_v23_reward_trap.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    fig_terms()
    fig_trap()

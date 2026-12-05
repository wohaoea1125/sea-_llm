"""2000-episode verdict: restore the semantic hinge and the collapse stops.

v22 deleted the semantic penalty (``uav_v11_sim_w = 0``) and the semantic k
drifted to its floor over 2000 episodes.  v23 puts it back at 1.5 and is
otherwise bit-identical, so the pair isolates that single weight.

Two figures:
  panel_v23_final.png   -- six-panel 2000-ep curves, beta=4 (3 seeds) vs beta=0
  panel_v23_vs_v22.png  -- the repair, overlaid on the collapsed runs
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

C_B4 = ["#9DBFE8", "#79C7A9", "#EFC183"]
C_M4 = "#12508F"
C_M0 = "#8E3B3B"
C_V22 = "#C0453F"


def load(name: str) -> pd.DataFrame:
    files = glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN*.csv"))
    if not files:
        raise FileNotFoundError(name)
    return pd.read_csv(files[0]).sort_values("episode").reset_index(drop=True)


def ma(x, w=W):
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().to_numpy()


def draw(ax, runs, colors, mean_color, label, col, lw_bold=2.2, band=True):
    mat = []
    for i, r in enumerate(runs):
        d = load(r)
        ax.plot(d.episode, ma(d[col].values), color=colors[i % len(colors)], lw=1.0, alpha=0.85)
        mat.append(d.set_index("episode")[col].reindex(range(1, NE + 1)).interpolate())
    mat = np.vstack([m.to_numpy() for m in mat])
    mu = mat.mean(0)
    ax.plot(np.arange(1, NE + 1), ma(mu), color=mean_color, lw=lw_bold, label=label)
    if band and mat.shape[0] > 1:
        sem = mat.std(0, ddof=1) / np.sqrt(mat.shape[0])
        ax.fill_between(np.arange(1, NE + 1), ma(mu - sem), ma(mu + sem),
                        color=mean_color, alpha=0.15, lw=0)


def tidy(ax, ylab, title):
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, NE)


def tag(ax, y, text):
    ax.text(0.035, y, text, transform=ax.get_yaxis_transform(), va="bottom", ha="left",
            fontsize=8.6, color="#444444", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))


def fig_final():
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.2))
    fig.subplots_adjust(hspace=0.46, wspace=0.26)

    panels = [
        ("total_episode_throughput_mbits", "Throughput (Mb/ep)",
         "(a) Throughput  +8.1%", "upper center"),
        ("avg_completed_task_sojourn_s", "Sojourn (s)",
         "(b) Sojourn  -41%", "upper center"),
        ("avg_episode_similarity", "Similarity",
         "(c) Similarity stays 0.91", "upper left"),
        ("avg_semantic_k", "Semantic k",
         "(d) k stays 11.6", "upper left"),
        ("avg_ssr_msuts_per_s", "SSR (MSUT/s)",
         "(e) SSR 1.36, not inflated", "upper left"),
        ("end_backlog_mbits", "Backlog (Mb)",
         "(f) Backlog  -59%", "center left"),
    ]

    for k, (col, ylab, title, legloc) in enumerate(panels):
        ax = axes[k // 3][k % 3]
        draw(ax, B4, C_B4, C_M4, "beta=4, sim_w=1.5 (3 seeds)", col)
        draw(ax, B0, C_B4, C_M0, "beta=0, sim_w=1.5", col, band=False)
        tidy(ax, ylab, title)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.30 * (ymax - ymin))
        ax.legend(fontsize=8.0, loc=legloc, frameon=False)

    # steady-state tags on the informative panels
    tag(axes[0][0], 380.4, "steady 380.4 Mb")
    tag(axes[0][1], 4.74, "4.74 s")
    tag(axes[1][0], 11.61, "k = 11.6")

    fig.suptitle("2000 episodes, no-LLM, queue bias beta = 4  |  semantic hinge back on: nothing collapses",
                 fontsize=12.8, fontweight="bold", x=0.045, ha="left", y=0.985)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_v23_final.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


def fig_repair():
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.24)

    specs = [
        ("avg_episode_similarity", "Semantic similarity",
         "(a) Similarity: 0.65 with the hinge off, 0.91 with it back on"),
        ("avg_semantic_k", "Semantic k",
         "(b) Semantic k: 2.3 -> 11.6, the free dimension is priced again"),
        ("avg_ssr_msuts_per_s", "SSR (MSUT/s, 4 agents)",
         "(c) SSR: the apparent 2.78 was k bought at 1/k"),
        ("total_episode_throughput_mbits", "Throughput per episode (Mb)",
         "(d) Cost of the repair: 0.6% throughput"),
    ]

    for k, (col, ylab, title) in enumerate(specs):
        ax = axes[k // 2][k % 2]
        draw(ax, V22, [C_V22] * 3, C_V22, "sim_w = 0.0  (hinge off)", col, lw_bold=2.4)
        draw(ax, B4, C_B4, C_M4, "sim_w = 1.5  (hinge on)", col, lw_bold=2.4)
        tidy(ax, ylab, title)
        ax.legend(fontsize=8.4, loc="best", frameon=False)

    fig.suptitle("Same recipe, one weight apart: uav_v11_sim_w 0.0 -> 1.5, 2000 episodes, seed 0-2",
                 fontsize=12.6, fontweight="bold", x=0.06, ha="left", y=0.98)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_v23_vs_v22.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    fig_final()
    fig_repair()

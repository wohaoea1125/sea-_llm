"""2000-episode runs: the semantic collapse that 150 episodes could not show.

beta=4 fixes throughput from episode 1, but the two dimensions that carry no
reward gradient (semantic similarity and the semantic k) drift monotonically for
2000 episodes.  The old 2000-episode baseline with the semantic hinge switched
on is drawn for reference: it holds sim at 0.93 with k ~ 14.5.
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
OUT = ROOT / "runs" / "v22_beta_2000_curves"
W = 101

B4 = [f"v22_beta4_2000_seed{s}" for s in range(3)]
B0 = [f"v22_beta0_2000_seed{s}" for s in range(2)]
REF = "baseline_seed0_final"         # 2000 ep, semantic hinge ON (sim_w 1.5, k_w 0.3)

C_B4 = ["#9DBFE8", "#79C7A9", "#EFC183"]
C_B0 = ["#E0A0A0", "#C57F7F"]
C_M4 = "#12508F"
C_M0 = "#8E3B3B"
C_REF = "#4A4A4A"


def load(name: str) -> pd.DataFrame:
    files = glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN*.csv"))
    if not files:
        raise FileNotFoundError(name)
    return pd.read_csv(files[0]).sort_values("episode").reset_index(drop=True)


def ma(x, w=W):
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().to_numpy()


def draw(ax, runs, colors, mean_color, label, col, lw_bold=2.2):
    mat = []
    for r in runs:
        d = load(r)
        ax.plot(d.episode, ma(d[col].values), color=colors[runs.index(r) % len(colors)],
                lw=1.0, alpha=0.85)
        mat.append(d.set_index("episode")[col].reindex(range(1, 2001)).interpolate())
    mat = np.vstack([m.to_numpy() for m in mat])
    mu = mat.mean(0)
    ax.plot(np.arange(1, 2001), ma(mu), color=mean_color, lw=lw_bold, label=label)
    if mat.shape[0] > 1:
        sem = mat.std(0, ddof=1) / np.sqrt(mat.shape[0])
        ax.fill_between(np.arange(1, 2001), ma(mu - sem), ma(mu + sem),
                        color=mean_color, alpha=0.15, lw=0)


def tidy(ax, ylab, title):
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 2000)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.22)

    ax = axes[0][0]
    draw(ax, B4, C_B4, C_M4, "beta = 4.0  (semantic hinge OFF)", "total_episode_throughput_mbits")
    draw(ax, B0, C_B0, C_M0, "beta = 0.0  (semantic hinge OFF)", "total_episode_throughput_mbits")
    r = load(REF)
    ax.plot(r.episode, ma(r.total_episode_throughput_mbits.values), color=C_REF, ls="--",
            lw=1.8, label="2000-ep arm, semantic hinge ON")
    ax.set_ylim(330, 400)
    tidy(ax, "Throughput per episode (Mb)",
         "(a) Throughput: flat for the whole run, exactly as designed")
    ax.legend(fontsize=8.2, loc="lower left", frameon=False)

    ax = axes[0][1]
    draw(ax, B4, C_B4, C_M4, "beta = 4.0  (semantic hinge OFF)", "avg_episode_similarity")
    draw(ax, B0, C_B0, C_M0, "beta = 0.0  (semantic hinge OFF)", "avg_episode_similarity")
    r = load(REF)
    ax.plot(r.episode, ma(r.avg_episode_similarity.values), color=C_REF, ls="--",
            lw=1.8, label="2000-ep arm, semantic hinge ON")
    ax.axhline(0.91, color="#BBBBBB", ls=":", lw=1.2)
    ax.text(1990, 0.962, "sim floor 0.91 -- penalty off in both beta arms",
            fontsize=8.5, color="#777777", ha="right")
    ax.set_ylim(0.55, 0.98)
    tidy(ax, "Semantic similarity",
         "(b) Similarity collapses: 0.91 -> 0.65, monotonic")
    ax.legend(fontsize=8.2, loc="lower left", frameon=False)

    ax = axes[1][0]
    draw(ax, B4, C_B4, C_M4, "beta = 4.0", "avg_semantic_k")
    draw(ax, B0, C_B0, C_M0, "beta = 0.0", "avg_semantic_k")
    r = load(REF)
    ax.plot(r.episode, ma(r.avg_semantic_k.values), color=C_REF, ls="--", lw=1.8,
            label="2000-ep arm, semantic hinge ON")
    ax.set_ylim(0, 17)
    tidy(ax, "Semantic k", "(c) Semantic k goes to the floor: 10.7 -> 2.3")

    ax = axes[1][1]
    draw(ax, B4, C_B4, C_M4, "beta = 4.0", "avg_ssr_msuts_per_s")
    draw(ax, B0, C_B0, C_M0, "beta = 0.0", "avg_ssr_msuts_per_s")
    r = load(REF)
    ax.plot(r.episode, ma(r.avg_ssr_msuts_per_s.values), color=C_REF, ls="--", lw=1.8,
            label="2000-ep arm, semantic hinge ON")
    tidy(ax, "SSR (MSUT/s, 4 agents)",
         "(d) SSR rises 1.37 -> 2.78: bought entirely with k")
    ax.legend(fontsize=8.2, loc="upper left", frameon=False)

    fig.suptitle("2000 episodes, no-LLM  |  the reward only has a gradient for throughput and SSR",
                 fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.98)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_v22_collapse.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()

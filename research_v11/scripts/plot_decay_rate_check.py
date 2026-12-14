"""Does a slower alpha decay shrink the dip?  Three arms, same schedule shape,
only the peak differs (0.3 / 0.4 / 0.6).

Top panel: reward gap vs the same-seed no-LLM control (50-ep rolling difference).
Bottom panel: the alpha that was actually in force at each episode.

If the dip were caused by the *rate* of decay, speeding the decay up would help.
The panels show the dip instead tracks the *level* of alpha: it bottoms while
alpha is still near its own peak, and only recovers on its way down.

Usage:  python scripts/plot_decay_rate_check.py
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
OUT = ROOT / "reports" / "p2_tradeoff_2026-12-14"

ARMS = [
    ("0.3", "p2_alpha030_seed0", "#27ae60"),
    ("0.4", "p2_alpha040_seed0", "#e67e22"),
    ("0.6", "r2_ramp200_uavonly", "#c0392b"),
]


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def diag(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "llm_diag*.csv"))[0])


def main() -> int:
    ctl = load("v53_efly_w10_2000_seed0")
    rc = ctl.uav_episode_reward.rolling(50, min_periods=50).mean()

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.4, 1.0]))

    ax = axes[0]
    ax.axvspan(801, 1800, color="#f4d03f", alpha=0.16, lw=0, zorder=1)
    ax.axspan = None
    for peak, run, col in ARMS:
        d = load(run)
        ra = d.uav_episode_reward.rolling(50, min_periods=50).mean()
        gap = (ra - rc).dropna()
        ax.plot(d.episode.loc[gap.index], gap, color=col, lw=2.1, label=f"alpha peak {peak}", zorder=3)
        # bottom of the dip
        post = gap[gap.index >= 799]
        i = post.idxmin()
        ax.plot([d.episode.loc[i]], [post.loc[i]], "o", color=col, ms=5, zorder=5)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.text(300, 0.90, "alpha = 0 before ep800 (both runs) - gap here is run noise",
            ha="center", fontsize=9, color="#555555", transform=ax.get_xaxis_transform())
    ax.annotate("dip bottoms at\n  ep1008 (peak 0.3)\n  ep1084 (peak 0.4)\n  ep1052 (peak 0.6)",
                xy=(1084, -90), xytext=(1180, -215), fontsize=8.8, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
    ax.text(1830, -205, "all three recover\nonly as alpha falls", fontsize=8.8, color="#555555",
            ha="left", va="bottom")
    ax.set_xlim(0, 2000)
    ax.set_ylim(-250, 70)
    ax.set_ylabel("reward gap vs no-LLM, seed 0\n(50-ep rolling difference)")
    ax.set_title("The dip follows the level of alpha, not the speed of its decay")
    ax.legend(loc="lower left", fontsize=9, ncol=3, frameon=False)
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    ax2.axvspan(801, 1800, color="#f4d03f", alpha=0.16, lw=0, zorder=1)
    for peak, run, col in ARMS:
        g = diag(run)
        ax2.plot(g.episode, g.alpha_prior, color=col, lw=1.9, label=f"peak {peak}")
    ax2.set_xlim(0, 2000)
    ax2.set_ylim(0, 0.66)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("alpha actually in force")
    ax2.text(400, 0.52, "warm-up: alpha = 0 (ep1-800)", fontsize=8.8, color="#555555")
    ax2.text(1120, 0.60, "linear decay 0.4 -> 0.15 over 800 episodes  (0.00031 / episode)",
             fontsize=8.8, color="#555555")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "decay_rate_check.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

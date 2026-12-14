"""Focused view of the single alpha=0.4 arm against the no-LLM control.

Shows three things the four-arm figure compresses:
  - ep1-800: alpha is 0 in both runs, so the gap here is pure run-to-run noise
    (up to ~ +20), which is why a single-seed curve comparison needs pairing;
  - ep801-1800: alpha > 0 (peak 0.4 at ep1000, decay to 0.15 by ep1800);
  - the dip bottoms at ep1001-1100 and the arm crosses the control at ep1701.

Usage:  python scripts/plot_alpha04_curve.py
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


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def main() -> int:
    arm = load("p2_alpha040_seed0")
    ctl = load("v53_efly_w10_2000_seed0")
    g = pd.read_csv(glob.glob(str(ROOT / "runs" / "p2_alpha040_seed0" / "llm_diag*.csv"))[0])

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.6, 1.0]))

    ax = axes[0]
    ra = arm.uav_episode_reward.rolling(50, min_periods=50).mean()
    rc = ctl.uav_episode_reward.rolling(50, min_periods=50).mean()
    ax.axvspan(801, 1800, color="#f4d03f", alpha=0.16, lw=0, zorder=1)
    ax.axvspan(1, 800, color="#95a5a6", alpha=0.10, lw=0, zorder=1)
    ax.plot(ctl.episode, rc, color="#2c6fb5", lw=2.0, label="no LLM (seed 0)", zorder=3)
    ax.plot(arm.episode, ra, color="#e67e22", lw=2.4, label="LLM prior, alpha peak 0.4", zorder=4)
    ax.axhline(0, color="#333333", lw=0.9)
    ax.text(300, 0.06, "alpha = 0 in BOTH runs\n(any gap here is run noise)",
            ha="center", fontsize=9, color="#555555", transform=ax.get_xaxis_transform())
    ax.text(820, 0.95, "prior active: 0 -> 0.4 (ep1000) -> 0.15 (ep1800)",
            ha="left", fontsize=9, color="#8a6d0b", transform=ax.get_xaxis_transform())
    ax.annotate("worst block 1001-1100\n73.6 vs 150.3", xy=(1050, ra.loc[1040]),
                xytext=(1150, 22), fontsize=9, color="#a04000",
                arrowprops=dict(arrowstyle="->", color="#a04000", lw=1.1))
    ax.annotate("crosses back at ep1701", xy=(1701, 165), xytext=(1560, 96),
                fontsize=9, color="#1e8449",
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.1))
    ax.set_xlim(0, 2000)
    ax.set_ylim(-120, 215)
    ax.set_ylabel("team reward per episode (50-ep rolling mean)")
    ax.set_title("alpha = 0.4: above the control early, dips in the middle, ends slightly above",
                 fontsize=11.5, loc="left")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)

    ax = axes[1]
    ax.plot(g.episode, g.alpha_prior, color="#8a6d0b", lw=1.8)
    ax.fill_between(g.episode, 0, g.alpha_prior, color="#f4d03f", alpha=0.35)
    ax.set_ylim(-0.02, 0.48)
    ax.set_xlabel("episode")
    ax.set_ylabel("alpha")
    ax.set_title("the alpha schedule actually applied (zero API calls throughout)",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.25, ls=":")

    fig.tight_layout()
    p = OUT / "alpha04_curve.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("saved", p)

    print("\n100-episode blocks:")
    for s in range(1, 2001, 100):
        e = s + 99
        x = arm[(arm.episode >= s) & (arm.episode <= e)].uav_episode_reward.mean()
        y = ctl[(ctl.episode >= s) & (ctl.episode <= e)].uav_episode_reward.mean()
        print(f"  {s:5d}-{e:4d}  arm {x:7.1f}  ctl {y:7.1f}  diff {x-y:+7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

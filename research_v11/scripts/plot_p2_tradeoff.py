"""P2: does lowering the alpha peak remove the collapse without losing the gain?

Pre-registered criteria in experiment log section 60.  Four arms at seed 0, all
identical apart from the alpha peak: no-LLM (0), alpha 0.3, 0.4, 0.6.

Panel A: reward vs episode, 50-ep rolling mean.  The shaded strip is the window
         the M1 criterion reads (ep900-1150).
Panel B: the trade-off itself.  x = worst rolling-50 mean inside that window
         (left = collapse), y = final 200-episode reward.  Also marks the
         control's three-seed endpoint mean (169.39) as the "no gain" line.

Usage:  python scripts/plot_p2_tradeoff.py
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
    ("no LLM", "v53_efly_w10_2000_seed0", "#2c6fb5", "-"),
    ("alpha peak 0.3", "p2_alpha030_seed0", "#16a085", "-"),
    ("alpha peak 0.4", "p2_alpha040_seed0", "#e67e22", "-"),
    ("alpha peak 0.6", "r2_ramp200_uavonly", "#c0392b", "-"),
]
CONTROL_MEAN = 169.386
WINDOW = (900, 1150)


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))

    ax = axes[0]
    ax.axvspan(*WINDOW, color="#f4d03f", alpha=0.20, lw=0, zorder=1)
    pts = []
    for name, run, color, style in ARMS:
        d = load(run)
        r = d.uav_episode_reward.rolling(50, min_periods=50).mean()
        ax.plot(d.episode, r, color=color, lw=1.8, ls=style, label=name, zorder=3)
        w = r[(d.episode >= WINDOW[0]) & (d.episode <= WINDOW[1])]
        pts.append((name, color, w.min(), d.tail(200).uav_episode_reward.mean()))
    ax.axhline(CONTROL_MEAN, color="#2c6fb5", ls=":", lw=1.0, zorder=2)
    ax.text(120, CONTROL_MEAN + 4, "no-LLM 3-seed mean 169.4", fontsize=8, color="#2c6fb5")
    ax.text(np.mean(WINDOW), 0.06, "M1 window (ep900-1150)", ha="center",
            transform=ax.get_xaxis_transform(), fontsize=8.5, color="#8a6d0b")
    ax.set_xlim(0, 2000)
    ax.set_xlabel("episode")
    ax.set_ylabel("team reward per episode (50-ep rolling mean)")
    ax.set_title("A.  Lower alpha peak: the dip shrinks until it disappears", fontsize=11, loc="left")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)

    ax = axes[1]
    ax.axvline(0, color="#333333", lw=1.1)
    ax.text(-2, 186, "collapse threshold", fontsize=8.5, color="#333333", ha="right")
    ax.axhline(CONTROL_MEAN, color="#2c6fb5", ls=":", lw=1.1)
    ax.text(-116, CONTROL_MEAN + 1.2, "control mean (169.4): below = no gain",
            fontsize=8, color="#2c6fb5")
    xs, ys = [], []
    for name, color, m1, fin in pts[1:]:
        ax.scatter(m1, fin, s=120, color=color, zorder=5, edgecolor="white", lw=1.2)
        ax.annotate(f"{name.split()[-1]}", (m1, fin), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=10, color=color)
        xs.append(m1)
        ys.append(fin)
    order = np.argsort(xs)
    ax.plot(np.array(xs)[order], np.array(ys)[order], color="#888888", lw=1.1, ls="--", zorder=3)
    ax.set_xlim(-120, 150)
    ax.set_ylim(160, 190)
    ax.set_xlabel("worst rolling-50 mean inside ep900-1150  (left = collapse)")
    ax.set_ylabel("final 200-episode reward")
    ax.set_title("B.  Trade-off: no free lunch, but 0.4 buys most of it", fontsize=11, loc="left")
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle("P2: alpha peak 0.6 -> 0.4 removes the collapse and keeps 70% of the gain; "
                 "0.3 is too low", fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / "p2_tradeoff.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print(f"saved {p}")
    for name, _, m1, fin in pts:
        print(f"  {name:16s} min50={m1:7.1f}  final={fin:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

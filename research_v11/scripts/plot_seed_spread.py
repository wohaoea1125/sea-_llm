"""Is the r2 gain bigger than the no-LLM seed spread?

r2 (warm 800 + ramp 200 + UAV-only prior) finished at 181.2 mean reward over its
last 200 episodes, against 165.7 for the no-LLM control at the same seed.  That
looks like a +9.4 % win.  But v53 was run at three seeds and its own last-200
means are 165.7 / 163.3 / 179.2 -- a 15.8-point spread.  A single-seed advantage
of the same size as the control's seed noise is not evidence.

This figure puts both facts on one axis.

Panel A: 100-episode block means, no-LLM seeds drawn as a min-max band around
         their mean, the three replay arms on top.  Shows where the prior helps
         and where it collapses.
Panel B: the same data as (arm - no-LLM seed0), so the size of the mid-training
         hole is readable.  The shaded strip is the control's seed spread; any
         gap that stays inside it is not yet a result.

Usage:  python scripts/plot_seed_spread.py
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
OUT = ROOT / "reports" / "seed_spread_2026-12-14"

CONTROL = ["v53_efly_w10_2000_seed0", "v53_efly_w10_2000_seed1", "v53_efly_w10_2000_seed2"]
ARMS = {
    "r0  per-episode replay, hard cut": ("r0_replay_hard", "#8e44ad", "-"),
    "r1  ramp200, jammer LLM on": ("r1_replay_ramp200", "#d35400", "-"),
    "r2  ramp200, UAV-only": ("r2_ramp200_uavonly", "#c0392b", "-"),
}
BLOCK = 100
X0, X1 = 600, 2000


def load(run: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))
    if not f:
        raise SystemExit(f"missing run: {run}")
    return pd.read_csv(f[0])


def blocks(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.episode >= X0) & (df.episode <= X1)].copy()
    d["blk"] = ((d.episode - X0) // BLOCK).astype(int)
    g = d.groupby("blk").uav_episode_reward.agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= BLOCK * 0.8]
    g["x"] = X0 + g.blk * BLOCK + BLOCK / 2
    return g


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    ctrl = [blocks(load(r)) for r in CONTROL]
    xs = ctrl[0].x.values
    M = np.vstack([c["mean"].values for c in ctrl])
    lo, hi, mid = M.min(0), M.max(0), M.mean(0)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=160)

    ax = axes[0]
    ax.fill_between(xs, lo, hi, color="#2c3e50", alpha=0.16,
                    label="no-LLM, 3-seed min-max")
    ax.plot(xs, mid, color="#2c3e50", lw=2.2, label="no-LLM, 3-seed mean")
    for lab, (run, col, ls) in ARMS.items():
        g = blocks(load(run))
        ax.plot(g.x.values, g["mean"].values, ls, color=col, lw=1.9, label=lab)
    ax.axhline(0, color="#7f8c8d", lw=0.8, ls=":")
    ax.axvspan(850, 1150, color="#f39c12", alpha=0.10)
    ax.text(1000, ax.get_ylim()[0] * 0.92, "the hole", ha="center",
            fontsize=9, color="#b9770e")
    ax.set_xlabel("training episode")
    ax.set_ylabel("UAV episode reward (100-episode block mean)")
    ax.set_title("A. The prior wins early, collapses mid-run, wins late",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")

    ax = axes[1]
    base = ctrl[0]["mean"].values
    for lab, (run, col, ls) in ARMS.items():
        g = blocks(load(run))
        ax.plot(g.x.values, g["mean"].values - base, ls, color=col, lw=1.9, label=lab)
    spread = hi - lo
    ax.axhspan(-spread.mean(), spread.mean(), color="#2c3e50", alpha=0.12,
               label=f"no-LLM seed spread (±{spread.mean()/2:.1f})")
    ax.axhline(0, color="#2c3e50", lw=1.0)
    ax.set_xlabel("training episode")
    ax.set_ylabel("reward difference vs no-LLM seed 0")
    ax.set_title("B. Most of the 'gain' sits inside the control's own seed noise",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")

    fig.tight_layout()
    p = OUT / "seed_spread.png"
    fig.savefig(p, bbox_inches="tight")
    print(f"[saved] {p}")

    # numbers for the log
    print("\nlast-200 means")
    for r in CONTROL:
        print(f"  {r:32s} {load(r).tail(200).uav_episode_reward.mean():7.2f}")
    for lab, (run, _, _) in ARMS.items():
        print(f"  {run:32s} {load(run).tail(200).uav_episode_reward.mean():7.2f}")
    fin = [load(r).tail(200).uav_episode_reward.mean() for r in CONTROL]
    print(f"\ncontrol final spread = {max(fin)-min(fin):.2f} "
          f"(sd {np.std(fin, ddof=1):.2f}, mean {np.mean(fin):.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

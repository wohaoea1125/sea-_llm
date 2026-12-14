"""Arm B (inject at ep400) vs arm p2 (inject at ep800) vs no-LLM control.

Top panel: team reward per episode, 50-episode rolling mean.
Bottom panel: the same curves minus the no-LLM control (same seed 0), with the
two pre-registered lines drawn in (-20 target for arm B, -90.2 observed for p2).

Usage:  python scripts/plot_b_vs_nollm.py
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
OUT = ROOT / "reports" / "b_warm400_2026-12-14"


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def diag(run: str) -> pd.DataFrame | None:
    f = glob.glob(str(ROOT / "runs" / run / "llm_diag*.csv"))
    return pd.read_csv(f[0]) if f else None


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    s.index = d.episode.values
    return s


def main() -> int:
    ctl = load("v53_efly_w10_2000_seed0")
    p2 = load("p2_alpha040_seed0")
    b = load("b_warm400_alpha040_seed0")
    rc, rp, rb = roll(ctl), roll(p2), roll(b)

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 7.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.5, 1.0]))

    ax = axes[0]
    ax.axvspan(401, 1401, color="#f4d03f", alpha=0.14, lw=0, zorder=1)
    ax.plot(rc.index, rc, color="#2c6fb5", lw=2.0, label="no LLM (control, seed 0)", zorder=3)
    ax.plot(rp.index, rp, color="#e67e22", lw=1.9, label="alpha 0.4, inject ep800 (p2)", zorder=4)
    ax.plot(rb.index, rb, color="#27ae60", lw=2.4, label="alpha 0.4, inject ep400 (B, new)", zorder=5)
    for x, c, t in [(401, "#27ae60", "B inject"), (601, "#27ae60", "B peak"),
                    (801, "#e67e22", "p2 inject"), (1000, "#e67e22", "p2 peak")]:
        ax.axvline(x, color=c, ls=":", lw=1.0, alpha=0.75)
    ax.text(401, 0.965, "B inject\nep401", fontsize=8, color="#1e8449",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(801, 0.965, "p2 inject\nep801", fontsize=8, color="#b35a00",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(1460, 0.10, "shaded: arm B prior active\n(ep401 - ep1401)", fontsize=8.5,
            color="#8a6d0b", ha="left", va="bottom", transform=ax.get_xaxis_transform())

    f_c = ctl.tail(200).uav_episode_reward.mean()
    f_p = p2.tail(200).uav_episode_reward.mean()
    f_b = b.tail(200).uav_episode_reward.mean()
    ax.text(1850, 0.30, f"last 200ep\ncontrol {f_c:.1f}\np2 {f_p:.1f}\nB {f_b:.1f}",
            fontsize=8.5, color="#333333", ha="left", va="bottom",
            transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.9))
    ax.set_xlim(0, 2000)
    ax.set_ylim(-140, 200)
    ax.set_ylabel("team reward per episode\n(50-ep rolling mean)")
    ax.set_title("Injection at ep400 (arm B) vs ep800 (p2) vs no-LLM control")
    ax.legend(loc="lower left", fontsize=8.8, frameon=False)
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    ax2.axvspan(401, 1401, color="#f4d03f", alpha=0.14, lw=0, zorder=1)
    gb = (rb - rc).dropna()
    gp = (rp - rc).dropna()
    ax2.plot(gp.index, gp, color="#e67e22", lw=1.8, label="p2 (inject ep800) - control")
    ax2.plot(gb.index, gb, color="#27ae60", lw=2.2, label="B (inject ep400) - control")
    ax2.axhline(0, color="#333333", lw=0.9)
    ax2.axhline(-20, color="#1e8449", ls="--", lw=1.1)
    ax2.text(30, -46, "N1 threshold -20", fontsize=8.3, color="#1e8449")
    post_p = gp[gp.index > 400]
    post_b = gb[gb.index > 400]
    ax2.text(15, -96, f"p2 min after ep400: {post_p.min():.1f}",
             fontsize=8.3, color="#b35a00")
    ax2.text(15, -78, f"B  min after ep400: {post_b.min():.1f}",
             fontsize=8.3, color="#1e8449")
    ax2.set_xlim(0, 2000)
    ax2.set_ylim(-215, 60)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("reward minus control\n(50-ep rolling)")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "b_vs_nollm.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

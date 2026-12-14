"""Where the reward difference actually comes from (width 8.51 vs no-LLM control).

Panel A: per-segment decomposition of the reward gap into the four terms that
move, converted to reward-per-episode (link-step mean x weight x 320).
Panel B: the cumulative gap over the whole run -- the endpoint gain is smaller
than the mid-run loss, so the running total stays negative.

Usage:  /d/anaconda/python.exe scripts/plot_w042_decomp.py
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
OUT = ROOT / "reports" / "w042_vs_nollm_2026-12-14"
LINK_STEPS = 320            # 4 UAV x 80 steps
TERMS = [
    ("avg_semantic_penalty", 1.0, "semantic penalty (lighter is better)", "#27ae60"),
    ("avg_security_reward", 1.5, "secrecy (SSR)", "#2c6fb5"),
    ("avg_throughput_reward", 1.0, "throughput", "#8e44ad"),
    ("avg_delay_reward", 0.8, "queue delay", "#c0392b"),
]
SEGS = [("ep801-1100\nprior peaks", 801, 1100),
        ("ep1101-1400\nrecovering", 1101, 1400),
        ("ep1401-1800\nstable", 1401, 1800),
        ("ep1801-2000\nendpoint", 1801, 2000)]


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def main() -> int:
    ctl, new = load("v53_efly_w10_2000_seed0"), load("w_r042_rankprior_seed0")

    fig, axes = plt.subplots(2, 1, figsize=(11.4, 8.6),
                             gridspec_kw=dict(height_ratios=[1.55, 1.0]))
    ax = axes[0]
    x = np.arange(len(SEGS))
    width = 0.62
    pos = np.zeros(len(SEGS))
    neg = np.zeros(len(SEGS))
    for col, wgt, lbl, colr in TERMS:
        vals = np.array([(new[col].iloc[i - 1:j].mean() - ctl[col].iloc[i - 1:j].mean())
                         * wgt * LINK_STEPS for _, i, j in SEGS])
        base = np.where(vals >= 0, pos, neg)
        ax.bar(x, vals, width, bottom=base, color=colr, label=lbl,
               edgecolor="white", lw=0.7, zorder=3)
        pos = pos + np.where(vals > 0, vals, 0.0)
        neg = neg + np.where(vals < 0, vals, 0.0)
    tot = np.array([new.uav_episode_reward.iloc[i - 1:j].mean()
                    - ctl.uav_episode_reward.iloc[i - 1:j].mean() for _, i, j in SEGS])
    ax.plot(x, tot, "o-", color="#111111", lw=1.8, ms=6, zorder=6,
            label="total reward gap (actual)")
    for xi, t in zip(x, tot):
        ax.annotate(f"{t:+.1f}", (xi, t), textcoords="offset points",
                    xytext=(0, 13 if t >= 0 else -17), ha="center",
                    fontsize=9.2, fontweight="bold", color="#111111", zorder=7)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in SEGS], fontsize=9)
    ax.set_ylim(-62, 40)
    ax.set_ylabel("contribution to reward gap\n(reward per episode)")
    ax.set_title("Width 8.51 minus no-LLM control: the drawdown is almost entirely queue delay")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.94,
              edgecolor="#cccccc", ncol=2)
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    gap = (new.uav_episode_reward.values - ctl.uav_episode_reward.values)
    cum = np.cumsum(gap)
    ax2.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax2.plot(np.arange(1, len(cum) + 1), cum, color="#16a085", lw=2.2)
    ax2.axhline(0, color="#333333", lw=0.9)
    ax2.fill_between(np.arange(1, len(cum) + 1), cum, 0,
                     where=cum <= 0, color="#c0392b", alpha=0.16, lw=0)
    lo = int(np.argmin(cum)) + 1
    ax2.annotate(f"lowest {cum.min():,.0f}\n@ ep{lo}",
                 xy=(lo, cum.min()), xytext=(lo + 90, cum.min() + 4200),
                 fontsize=8.6, color="#a93226",
                 arrowprops=dict(arrowstyle="->", color="#a93226", lw=0.9))
    ax2.text(30, 0.86, f"cumulative gap over 2000 episodes: {cum[-1]:,.0f} reward-episodes\n"
                       f"loss ep801-1800 = {gap[800:1800].sum():,.0f}   "
                       f"gain ep1801-2000 = {gap[1800:].sum():+,.0f}",
             fontsize=8.8, color="#333333", ha="left", va="top",
             transform=ax2.get_xaxis_transform(),
             bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.93))
    ax2.set_xlim(0, 2000)
    ax2.set_ylim(-32000, 9000)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("cumulative reward gap\n(this run minus control)")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "w042_decomp.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

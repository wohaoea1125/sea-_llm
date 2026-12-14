"""Prior-width sweep: same LLM ordering, different sharpness.

All three LLM arms replay the same matrix with the same alpha schedule
(warm800 + ramp200 + decay800, peak 0.4) and differ only in how sharp the
prior is:

  w_r058  eff_n 3.31  (narrow)   top1 = 0.58, overflow-guarded to 0.572
  p2      eff_n 5.39  (as the LLM wrote it, zone floor only)
  w_r042  eff_n 8.51  (wide)     top1 = 0.42

Top panel: reward, 50-episode rolling. Bottom: each arm minus the same-seed
no-LLM control, so the mid-run drawdown and the endpoint gain share a scale.

Usage:  /d/anaconda/python.exe scripts/plot_width_sweep.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "width_sweep_2026-12-14"
CTL = "v53_efly_w10_2000_seed0"

ARMS = [
    ("w_r058_rankprior_seed0", "#8e44ad", "eff_n 3.31 (narrow)", 2.0),
    ("p2_alpha040_seed0", "#e67e22", "eff_n 5.39 (LLM's own width, p2)", 1.9),
    ("w_r042_rankprior_seed0", "#27ae60", "eff_n 8.51 (wide, new)", 2.5),
]


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    s.index = d.episode.values
    return s


def main() -> int:
    ctl = load(CTL)
    rc = roll(ctl)
    data = [(lbl, col, lw, roll(load(run)), load(run)) for run, col, lbl, lw in ARMS]

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 8.0), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.4, 1.1]))

    ax = axes[0]
    ax.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax.plot(rc.index, rc, color="#2c6fb5", lw=2.1, label="no LLM (control, seed 0)", zorder=3)
    for lbl, col, lw, r, _ in data:
        ax.plot(r.index, r, color=col, lw=lw, label=lbl, zorder=4)
    for x, t in [(801, "prior on\nep801"), (1001, "peak 0.4\nep1001")]:
        ax.axvline(x, color="#7f7f7f", ls=":", lw=1.0, alpha=0.8)
    ax.text(801, 0.965, "prior on\nep801", fontsize=8, color="#555555",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(1001, 0.965, "peak 0.4\nep1001", fontsize=8, color="#555555",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(812, 0.045, "shaded: prior active (ep801-1801)", fontsize=8.4,
            color="#8a6d0b", ha="left", va="bottom", transform=ax.get_xaxis_transform())

    f_c = ctl.tail(200).uav_episode_reward.mean()
    lines = ["last 200 episodes", f"no LLM            {f_c:.1f}"]
    for lbl, col, _, _, d in data:
        tag = " ".join(lbl.split(" ")[:2])
        lines.append(f"{tag:17s} {d.tail(200).uav_episode_reward.mean():.1f}")
    ax.text(1795, 0.30, "\n".join(lines), fontsize=8.4, color="#333333",
            ha="right", va="bottom", transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.92), zorder=8)
    ax.set_xlim(0, 2000)
    ax.set_ylim(-145, 215)
    ax.set_ylabel("team reward per episode\n(50-ep rolling mean)")
    ax.set_title("Same LLM ordering, same alpha schedule -- only the prior WIDTH differs")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.92,
              edgecolor="#cccccc")
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    ax2.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax2.axhline(0, color="#333333", lw=0.9)
    for lbl, col, lw, r, _ in data:
        g = (r - rc).dropna()
        ax2.plot(g.index, g, color=col, lw=lw, label=f"{lbl.split(' ')[0]} - control")
    post = {}
    for lbl, col, lw, r, _ in data:
        g = (r - rc).dropna()
        p = g[g.index > 800]
        post[lbl] = (p.min(), int(p.idxmin()))
    txt = "\n".join(f"{k.split(' ')[0]}: min {v[0]:.1f} @ ep{v[1]}" for k, v in post.items())
    ax2.text(15, 0.10, txt, fontsize=8.4, color="#333333", ha="left", va="bottom",
             transform=ax2.get_xaxis_transform(),
             bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.92))
    ax2.set_xlim(0, 2000)
    ax2.set_ylim(-205, 95)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("reward minus control\n(50-ep rolling)")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "width_sweep.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

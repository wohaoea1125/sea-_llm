"""Did the LLM prior actually beat the no-LLM control, at matched seeds?

r2 (warm 800 + ramp 200 + UAV-only prior) was run at three seeds, and each is
compared with the no-LLM control v53 at the SAME seed.  The pre-registered
criterion was: all three paired differences the same sign and their mean > 8.

Result: +15.55 / +21.48 / +10.33, mean +15.78 -> pass.

Panel A: reward vs episode, 50-episode rolling mean, three seeds per arm.
         The shaded strip is the mid-training collapse (ep880-1160) that all
         three r2 seeds share and no control seed has.
Panel B: paired difference (r2 minus control, same seed) with its mean.  Shows
         that the damage is transient but large, and that the endpoint gain is
         smaller than the hole.

Usage:  python scripts/plot_final_verdict.py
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
OUT = ROOT / "reports" / "final_verdict_2026-12-14"

PAIRS = [
    ("seed0", "v53_efly_w10_2000_seed0", "r2_ramp200_uavonly"),
    ("seed1", "v53_efly_w10_2000_seed1", "r2_ramp200_uavonly_seed1"),
    ("seed2", "v53_efly_w10_2000_seed2", "r2_ramp200_uavonly_seed2"),
]
C_CTL, C_ARM = "#2c6fb5", "#c0392b"
WARM, COLLAPSE = 800, (880, 1160)
SMOOTH = 50


def load(run: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0]
    return pd.read_csv(f)


def smooth(d: pd.DataFrame) -> pd.Series:
    return d.uav_episode_reward.rolling(SMOOTH, min_periods=SMOOTH).mean()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4))
    ax = axes[0]

    ctl_all, arm_all = [], []
    for name, c_ctl, c_arm in PAIRS:
        dc, da = load(c_ctl), load(c_arm)
        sc, sa = smooth(dc), smooth(da)
        ax.plot(dc.episode, sc, color=C_CTL, lw=0.9, alpha=0.45, zorder=2)
        ax.plot(da.episode, sa, color=C_ARM, lw=0.9, alpha=0.45, zorder=2)
        ctl_all.append(sc.values)
        arm_all.append(sa.values)

    ep = dc.episode.values
    n = min(len(x) for x in ctl_all)
    ctl_m = np.nanmean(np.vstack([x[:n] for x in ctl_all]), axis=0)
    arm_m = np.nanmean(np.vstack([x[:n] for x in arm_all]), axis=0)

    ax.axvspan(*COLLAPSE, color="#f4d03f", alpha=0.22, lw=0, zorder=1)
    ax.axvline(WARM, color="#555555", ls="--", lw=1.1, zorder=3)
    ax.text(WARM + 12, ax.get_ylim()[1], " prior injected\n (ep 800)", va="top",
            fontsize=8.5, color="#555555")

    ax.plot(ep[:n], ctl_m, color=C_CTL, lw=2.6, label="no LLM (3 seeds, mean)", zorder=4)
    ax.plot(ep[:n], arm_m, color=C_ARM, lw=2.6, label="LLM prior (3 seeds, mean)", zorder=5)

    ax.text(1060, 0.90, "collapse (all 3 seeds)", ha="center", va="bottom",
            fontsize=9, color="#8a6d0b", transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="none", alpha=0.75))

    ax.set_xlim(0, 2000)
    ax.set_xlabel("episode")
    ax.set_ylabel("team reward per episode  (50-ep rolling mean)")
    ax.set_title("A.  Training curve: the prior wins at the end, but falls through the floor first",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.set_ylim(bottom=min(-60, np.nanmin(arm_m) - 15))

    # ---------------- panel B ----------------
    ax = axes[1]
    diffs = []
    for name, c_ctl, c_arm in PAIRS:
        sc, sa = smooth(load(c_ctl)), smooth(load(c_arm))
        diffs.append(sa.values - sc.values)
    m = min(len(x) for x in diffs)
    D = np.vstack([x[:m] for x in diffs])
    for i, row in enumerate(D):
        ax.plot(ep[:m], row, color="#7f8c8d", lw=0.8, alpha=0.5, zorder=2)
    ax.plot(ep[:m], np.nanmean(D, axis=0), color="#8e44ad", lw=2.6,
            label="mean of 3 paired differences", zorder=4)
    ax.axhline(0, color="#333333", lw=1.0, zorder=3)
    ax.axvspan(*COLLAPSE, color="#f4d03f", alpha=0.22, lw=0, zorder=1)
    ax.axhline(8, color="#27ae60", ls="--", lw=1.1, zorder=3)
    ax.text(860, 18, "pre-registered win threshold (+8)", fontsize=8.5, color="#27ae60")

    fin = np.nanmean(D[:, -200:], axis=1)
    ax.annotate(f"endpoint mean {fin.mean():+.1f}", xy=(1900, fin.mean()),
                xytext=(1500, -105), fontsize=9.5, color="#8e44ad",
                arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.2))
    ax.text(150, -178, "endpoint, per seed:  "
            f"{fin[0]:+.1f} / {fin[1]:+.1f} / {fin[2]:+.1f}", fontsize=8.5,
            color="#555555", bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.9))

    ax.set_xlim(0, 2000)
    ax.set_xlabel("episode")
    ax.set_ylabel("reward difference  (LLM prior - no LLM, same seed)")
    ax.set_title("B.  Paired difference: the hole reaches -190, the final gain is +16",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

    fig.suptitle("Three matched seeds: the LLM prior gains +15.8 at the endpoint, "
                 "but only after a 300-episode collapse", fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / "final_verdict.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print(f"saved {p}")

    print("\nendpoint (last 200 episodes) per seed:")
    for i, (name, _, _) in enumerate(PAIRS):
        print(f"  {name}: paired diff {fin[i]:+.2f}")
    print(f"  mean {fin.mean():+.2f}   same sign {bool((fin > 0).all())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

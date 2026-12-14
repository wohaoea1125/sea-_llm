"""Where is the LLM arm actually short of the goal?

The goal is "LLM-assisted MAPPO beats plain MAPPO on final reward or on
convergence speed".  r2 (warm 800 + ramp 200 + UAV-only prior) reaches 181.2 on
its last 200 episodes, the best of any arm, so the final-reward half looks met.
This figure checks the two halves that are NOT met.

Panel A -- convergence.  The honest threshold is the level the control actually
reaches (v53's three-seed mean final, 169.39), not a round number.  Time to
reach it is measured on a 50-episode rolling mean.  r2 arrives *later* than
every control seed because of the mid-run hole, so "faster convergence" fails.

Panel B -- what the win costs.  The flight-energy penalty is
-W*clip(E/e_ref,0,1) with e_ref = 0.5*m*v_max^2 = 956 J, but the UAV cruises at
~2.3 of 15 m/s, so the term only uses 2.4 % of its declared range.  r2 burns
2.51x the energy of the control and is charged ~4.5 points for it.  This panel
re-prices energy by shrinking e_ref by k and asks when the +15.5 disappears.
Break-even is k ~= 4.4.

Usage:  python scripts/plot_gap_to_goal.py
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
OUT = ROOT / "reports" / "gap_to_goal_2026-12-14"

CONTROL = {
    "v53 seed0": "v53_efly_w10_2000_seed0",
    "v53 seed1": "v53_efly_w10_2000_seed1",
    "v53 seed2": "v53_efly_w10_2000_seed2",
}
ARM = ("r2 seed0", "r2_ramp200_uavonly")


def load(run: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))
    if not f:
        raise SystemExit(f"missing run: {run}")
    return pd.read_csv(f[0])


def cross_episode(df: pd.DataFrame, level: float) -> int:
    roll = df.uav_episode_reward.rolling(50, min_periods=50).mean()
    hit = roll[roll >= level]
    return int(df.episode.iloc[hit.index[0]]) if len(hit) else -1


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ctrl = {k: load(v) for k, v in CONTROL.items()}
    arm = load(ARM[1])

    level = np.mean([d.tail(200).uav_episode_reward.mean() for d in ctrl.values()])

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8), dpi=160)

    # ---------------- Panel A ----------------
    ax = axes[0]
    names = list(ctrl) + [ARM[0]]
    vals = [cross_episode(d, level) for d in ctrl.values()] + [cross_episode(arm, level)]
    cols = ["#2c3e50"] * len(ctrl) + ["#c0392b"]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yy, v in zip(y, vals):
        ax.text(v + 30, yy, f"{v}", va="center", fontsize=9.5, color="#2c3e50")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel(f"episodes to reach {level:.1f} (50-ep rolling mean)")
    ax.set_xlim(0, max(vals) * 1.18)
    ctrl_mean = np.mean(vals[:-1])
    ax.axvline(ctrl_mean, color="#2c3e50", ls="--", lw=1.2)
    ax.set_ylim(-0.95, len(names) - 0.4)
    ax.text(ctrl_mean, -0.82, f"control mean {ctrl_mean:.0f}", ha="center",
            va="center", fontsize=8.5, color="#2c3e50")
    ax.set_title("A. Convergence: the LLM arm arrives later, not sooner",
                 fontsize=11, loc="left")
    ax.grid(axis="x", alpha=0.25, lw=0.6)

    # ---------------- Panel B ----------------
    ax = axes[1]
    e_ref = 0.5 * 8.5 * 15.0 ** 2
    e_ctl = ctrl["v53 seed0"].tail(200).total_flight_energy_joules.mean()
    e_arm = arm.tail(200).total_flight_energy_joules.mean()
    gain = (arm.tail(200).uav_episode_reward.mean()
            - ctrl["v53 seed0"].tail(200).uav_episode_reward.mean())
    steps, agents = 320, 4

    ks = np.linspace(0.5, 8, 200)

    def penalty_gap(k: float) -> float:
        ref = e_ref / k
        s_c = min(1.0, e_ctl / (steps * agents) / ref)
        s_a = min(1.0, e_arm / (steps * agents) / ref)
        return (s_a - s_c) * steps

    # `gain` is the OBSERVED difference, so it already contains the penalty gap
    # charged at k = 1.  Re-pricing means swapping that gap out, not subtracting
    # a second copy of it:  net(k) = gain - (gap(k) - gap(1)).
    gap_now = penalty_gap(1.0)
    net = np.array([gain - (penalty_gap(k) - gap_now) for k in ks])

    ax.plot(ks, net, color="#c0392b", lw=2.2)
    ax.axhline(0, color="#2c3e50", lw=1.1)
    ax.axvline(1.0, color="#7f8c8d", ls=":", lw=1.2)
    ax.text(1.06, net.max() * 0.86, "current\ncalibration", fontsize=8.5, color="#7f8c8d")
    kbe = ks[np.argmin(np.abs(net))]
    ax.axvline(kbe, color="#e67e22", ls="--", lw=1.2)
    ax.plot([kbe], [0], "o", color="#e67e22", ms=6)
    ax.annotate(f"break-even k = {kbe:.1f}", xy=(kbe, 0), xytext=(kbe + 0.7, net.max() * 0.45),
                fontsize=9, color="#e67e22",
                arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.1))
    ax.fill_between(ks, net, 0, where=net > 0, color="#27ae60", alpha=0.14)
    ax.fill_between(ks, net, 0, where=net <= 0, color="#c0392b", alpha=0.14)
    ax.set_xlabel("energy price multiplier k  (e_ref shrunk by k, i.e. stricter)")
    ax.set_ylabel("r2 advantage over no-LLM (reward points)")
    ax.set_title(f"B. The +{gain:.1f} only survives cheap energy (arm burns {e_arm/e_ctl:.2f}x)",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.25, lw=0.6)

    fig.tight_layout()
    p = OUT / "gap_to_goal.png"
    fig.savefig(p, bbox_inches="tight")
    print(f"[saved] {p}")
    print(f"\ncontrol final level = {level:.2f}")
    for n, v in zip(names, vals):
        print(f"  {n:10s} reaches it at ep {v}")
    print(f"\nr2 gain = {gain:+.2f}, energy ratio = {e_arm/e_ctl:.2f}, break-even k = {kbe:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""v55 (real-LLM prior, alpha 0.6 -> 0.15 over ep1-800) vs no-LLM control.

Top panel : team reward per episode, 50-episode rolling mean.
Bottom    : v55 minus control (same seed 0), zero line + key annotations.

Usage:  python scripts/plot_v55_vs_nollm.py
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
OUT = ROOT / "reports" / "v55_vs_nollm_2026-12-14"

LLM_RUN = "v55_llm_v53_2000_seed0"
CTL_RUN = "v53_efly_w10_2000_seed0"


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
    ctl = load(CTL_RUN)
    llm = load(LLM_RUN)
    rc, rl = roll(ctl), roll(llm)

    dg = diag(LLM_RUN)
    alpha_txt = ""
    if dg is not None and "alpha_prior" in dg.columns:
        a0, a8, a_end = dg.alpha_prior.iloc[0], dg.alpha_prior.iloc[min(800, len(dg) - 1)], dg.alpha_prior.iloc[-1]
        alpha_txt = f"alpha {a0:.3f} (ep1) -> {a8:.3f} (ep801) -> {a_end:.3f} (ep2000)"

    f_c = ctl.tail(200).uav_episode_reward.mean()
    f_l = llm.tail(200).uav_episode_reward.mean()
    gap = (rl - rc).dropna()
    cum_gap = (llm.uav_episode_reward.values - ctl.uav_episode_reward.values).sum()
    early = (rl.rolling(100, min_periods=100).mean() - rc.rolling(100, min_periods=100).mean()).dropna()

    print(f"control last200 = {f_c:.2f}   v55 last200 = {f_l:.2f}   diff = {f_l - f_c:+.2f}")
    print(f"cumulative reward gap (all 2000 ep) = {cum_gap:+.0f}")
    print(f"min rolling-50 gap = {gap.min():.1f} @ ep{gap.idxmin()}   max = {gap.max():.1f} @ ep{gap.idxmax()}")
    print(f"ep1-400 mean gap = {early[early.index <= 400].mean():+.2f}   ep401-800 = {early[(early.index > 400) & (early.index <= 800)].mean():+.2f}")
    print(alpha_txt)

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 7.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.5, 1.0]))

    ax = axes[0]
    ax.axvspan(1, 801, color="#f4d03f", alpha=0.14, lw=0, zorder=1)
    ax.axvspan(801, 2000, color="#f4d03f", alpha=0.06, lw=0, zorder=1)
    ax.plot(rc.index, rc, color="#2c6fb5", lw=2.2, label="no LLM (control, seed 0)", zorder=4)
    ax.plot(rl.index, rl, color="#8e44ad", lw=2.0, label="v55: real LLM prior, alpha 0.6 -> 0.15", zorder=5)
    ax.axvline(1, color="#8e44ad", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(801, color="#8e44ad", ls=":", lw=1.0, alpha=0.7)
    ax.text(20, 0.965, "prior ON from ep1\n(no warm-up)", fontsize=8.2, color="#6c3483",
            ha="left", va="top", transform=ax.get_xaxis_transform())
    ax.text(820, 0.965, "alpha flat at 0.15", fontsize=8.2, color="#6c3483",
            ha="left", va="top", transform=ax.get_xaxis_transform())
    ax.text(1815, 0.28, f"last 200ep\ncontrol {f_c:.1f}\nv55 {f_l:.1f}\ndiff {f_l - f_c:+.1f}",
            fontsize=8.6, color="#333333", ha="left", va="bottom",
            transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.92))
    ax.set_xlim(0, 2000)
    ax.set_ylim(-140, 200)
    ax.set_ylabel("team reward per episode\n(50-ep rolling mean)")
    ax.set_title("v55 (real LLM prior from episode 1) vs no-LLM control, seed 0")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    ax2.axvspan(1, 801, color="#f4d03f", alpha=0.14, lw=0, zorder=1)
    ax2.axvspan(801, 2000, color="#f4d03f", alpha=0.06, lw=0, zorder=1)
    ax2.plot(gap.index, gap, color="#8e44ad", lw=2.0, label="v55 - control")
    ax2.axhline(0, color="#333333", lw=0.9)
    ax2.fill_between(gap.index, gap.values, 0, where=(gap.values < 0),
                     color="#8e44ad", alpha=0.12, lw=0)
    ax2.text(560, -305, f"min {gap.min():.1f} @ ep{gap.idxmin()}", fontsize=8.4, color="#6c3483")
    ax2.text(15, gap.max() + 6, f"max {gap.max():.1f} @ ep{gap.idxmax()}", fontsize=8.4, color="#6c3483")
    ax2.set_xlim(0, 2000)
    ax2.set_ylim(-330, 85)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("v55 minus control\n(50-ep rolling)")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", fontsize=8.6, frameon=False)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "v55_vs_nollm.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

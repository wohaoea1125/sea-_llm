#!/usr/bin/env python
"""Figures for the section-75 real-LLM pilot (A0 / B / C, seed 0).

Four panels:
  (a) 50-episode rolling reward, ep 600..end for A0/B/C plus w042/v53 references
  (b) rolling difference vs A0 for B and C (same schedule, only the teacher differs)
  (c) C alpha trajectory and post-shaping prior eff_n (ep 780..end)
  (d) fixed checkpoint evaluation (ep810/830/850, 48 paired seeds, greedy,
      teacher removed, frozen jammer) for A0/B/C if the gate evaluation exists.

Usage:  /d/anaconda/python.exe scripts/plot_pilot_2026-12-15.py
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
OUT = ROOT / "reports" / "live_pilot_2026-12-15"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {"A0 (no teacher)": "live_A0_noprior_seed0",
        "B (zone rule)": "live_B_zonesoft_seed0",
        "C (Qwen-Flash)": "live_C_qwen_seed0",
        "w042 replay": "w_r042_rankprior_seed0",
        "v53 no-LLM": "v53_efly_w10_2000_seed0"}
COL = {"A0 (no teacher)": "#7a7a7a", "B (zone rule)": "#2b8a3e",
       "C (Qwen-Flash)": "#1f6fd0", "w042 replay": "#e8590c", "v53 no-LLM": "#9c36b5"}


def load(run: str) -> pd.DataFrame:
    cands = sorted(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv")))
    if not cands:
        return pd.DataFrame()
    d = pd.read_csv(cands[-1])
    return d[d.episode > 0].reset_index(drop=True)


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=10).mean()
    s.index = d.episode.values
    return s


def main() -> int:
    data = {k: load(v) for k, v in RUNS.items()}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

    # (a) rolling reward
    ax = axes[0, 0]
    for k, d in data.items():
        if d.empty:
            continue
        s = roll(d)
        s = s[s.index >= 600]
        if s.empty:
            continue
        ls = "--" if k in ("w042 replay", "v53 no-LLM") else "-"
        lw = 1.3 if k in ("w042 replay", "v53 no-LLM") else 2.0
        ax.plot(s.index, s.values, color=COL[k], linestyle=ls, lw=lw, label=k)
    ax.axvline(800, color="k", ls=":", alpha=0.5)
    ax.axvline(850, color="k", ls=":", alpha=0.5)
    ax.set(title="(a) 50-episode rolling UAV reward (ep600+)", xlabel="episode",
           ylabel="reward / episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # (b) diff vs A0
    ax = axes[0, 1]
    if not data["A0 (no teacher)"].empty:
        ra = roll(data["A0 (no teacher)"])
        for k in ("B (zone rule)", "C (Qwen-Flash)", "w042 replay"):
            d = data[k]
            if d.empty:
                continue
            r = roll(d)
            j = pd.concat([r.rename("x"), ra.rename("a")], axis=1).dropna()
            j = j[j.index >= 650]
            if j.empty:
                continue
            ax.plot(j.index, (j.x - j.a).values, color=COL[k], lw=1.8, label=f"{k} − A0")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(800, color="k", ls=":", alpha=0.5)
    ax.axvline(850, color="k", ls=":", alpha=0.5)
    ax.set(title="(b) rolling reward difference vs A0", xlabel="episode",
           ylabel="Δ reward / episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # (c) C alpha + eff_n
    ax = axes[1, 0]
    f = sorted(glob.glob(str(ROOT / "runs" / RUNS["C (Qwen-Flash)"] / "llm_diag*.csv")))
    if f:
        dg = pd.read_csv(f[0])
        sub = dg[dg.episode >= 780]
        ax.plot(sub.episode, sub.alpha_prior, color="#1f6fd0", lw=2.0, label="alpha (C)")
        ax.set_xlabel("episode")
        ax.set_ylabel("alpha_prior", color="#1f6fd0")
        ax.tick_params(axis="y", labelcolor="#1f6fd0")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        eff = np.exp(sub.uav_prior_entropy.astype(float))
        ax2.plot(sub.episode, eff, color="#e8590c", lw=1.5, ls="--", label="eff_n (shaped prior)")
        ax2.axhline(8.5062, color="#e8590c", lw=0.8, ls=":")
        ax2.set_ylabel("effective prior width (eff_n)", color="#e8590c")
        ax2.tick_params(axis="y", labelcolor="#e8590c")
        ax2.set_ylim(7.0, 26.0)
        ax.set_title("(c) C: alpha schedule and shaped prior width")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # (d) fixed eval if present
    ax = axes[1, 1]
    cols = {"reward": "uav_episode_reward", "ssr": "avg_ssr_msuts_per_s"}
    ok = False
    axs = ax.twinx()
    for arm in ("A0", "B", "C"):
        out = ROOT / "runs" / f"_feval_pilot_{arm}"
        xs, ys, zs = [], [], []
        for ep in (810, 830, 850):
            f = glob.glob(str(out / f"ep{ep:05d}" / "MAPPO*.csv"))
            if not f:
                continue
            d = pd.read_csv(f[0])
            xs.append(ep)
            ys.append(float(d.uav_episode_reward.mean()))
            zs.append(float(d.avg_ssr_msuts_per_s.mean()))
        if xs:
            ok = True
            c = COL[[k for k in COL if k.startswith(arm)][0]]
            ax.plot(xs, ys, marker="o", color=c,
                    label={"A0": "A0", "B": "B", "C": "C"}[arm])
            axs.plot(xs, zs, marker="s", ls="--", lw=1.2, color=c, alpha=0.85,
                     label={"A0": "A0 SSR", "B": "B SSR", "C": "C SSR"}[arm])
    if ok:
        ax.set(title="(d) fixed eval ep810/830/850 (48 paired seeds, greedy, no teacher)",
               xlabel="checkpoint episode", ylabel="UAV eval reward (solid, left)")
        axs.set_ylabel("SSR (dashed, right)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axs.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2, loc="lower left")
    else:
        ax.text(0.5, 0.5, "fixed eval pending (gate at ep850)", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("(d) fixed eval")
    ax.grid(alpha=0.25)

    fig.suptitle("Real-LLM pilot (section 75): warm800 + ramp200 + alpha 0.4→0.15/800, "
                 "rank top1=0.42, UAV-only, seed0", fontsize=11)
    out = OUT / "live_pilot.png"
    fig.savefig(out, dpi=160)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

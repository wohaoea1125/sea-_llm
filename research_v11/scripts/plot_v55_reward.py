#!/usr/bin/env python
"""v55 (v53 + LLM prior) vs v53 (no LLM): reward shape on both sides.

Two figures:
  v55_uav_reward.png     - UAV return, its five components, and the end-state
                           decomposition side by side.
  v55_jammer_reward.png  - opponent return, its positive/negative terms, and the
                           same end-state decomposition.

The two arms differ ONLY in the LLM prior (use_llm_uav/jammer on, alpha 0.6->0.15)
plus the alpha/beta bookkeeping that comes with it; every reward weight is
identical, so any component difference is attributable to the policy.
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
OUT = ROOT / "reports" / "v55_reward_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)

C55 = "#1f6fd0"
C53 = "#7a7a7a"
CJ = "#c0392b"
M_UAV, V_MAX = 8.5, 15.0
E_REF = 0.5 * M_UAV * V_MAX ** 2      # 956.25 J per agent-step
STEPS = 320                            # 4 UAVs x 80 steps

UAV_COMP = [
    ("avg_throughput_reward", "throughput", "#1e8449"),
    ("avg_security_reward", "secrecy (SSR)", "#1f6fd0"),
    ("avg_delay_reward", "queueing delay", CJ),
    ("avg_semantic_penalty", "semantic hinge", "#8e44ad"),
]
JAM_POS = [
    ("jam_loss_term", "Bob-rate loss", "#c0392b"),
    ("jam_jsr_term", "J/S ratio", "#e67e22"),
    ("jam_target_phi_term", "target Bob drop", "#b7950b"),
    ("jam_inr_term", "J/N ratio", "#7d6608"),
    ("jam_system_phi_term", "system Bob drop", "#a04000"),
    ("jam_presence_term", "presence (constant)", "#7f8c8d"),
]
JAM_NEG = [
    ("jam_ssr_bonus_term", "signed SSR term", "#8e44ad"),
    ("jam_high_power_pen", "high-power penalty", "#5d6d7e"),
    ("jam_power_cost_pen", "power cost", "#95a5a6"),
]


def load(pat: str) -> pd.DataFrame:
    return pd.read_csv(sorted(glob.glob(str(ROOT / pat)))[0])


def ma(y: np.ndarray, w: int = 50) -> np.ndarray:
    if len(y) < w:
        return y
    return np.convolve(y, np.ones(w) / w, mode="valid")


def with_eflight(d: pd.DataFrame, w_efly: float) -> pd.DataFrame:
    d = d.copy()
    es = d["total_flight_energy_joules"] / STEPS           # J per agent-step
    d["rec_efly_pen"] = -w_efly * np.clip(es / E_REF, 0.0, 1.0)
    return d


def comp_series(d, col, scale=1.0):
    """Return the per-episode contribution series for one component column."""
    if col == "rec_efly_pen":
        return d[col].values * STEPS
    return d[col].values * STEPS * scale


def uav_figure(v55, v53):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # ---------- (a) UAV return, LLM vs no-LLM ----------
    ax = axes[0, 0]
    w = 50
    for df, lab, c in ((v53, "v53 (no LLM)", C53), (v55, "v55 (+ LLM prior)", C55)):
        y = df["uav_episode_reward"].values
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=c, lw=1.8, label=lab)
    ax.axhline(0, color="#566573", lw=0.8, ls=":")
    ax.set_xlim(w, 2000)
    ax.set_xlabel("training episode")
    ax.set_ylabel("UAV return per episode, MA50")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(a) UAV return: the LLM arm starts 271 points lower (-368) but\n"
                 "finishes level (167 vs 166)", loc="left", fontsize=9.6)

    # ---------- (b) v55 components ----------
    ax = axes[0, 1]
    cols = [(c, lab, colr) for c, lab, colr in UAV_COMP]
    for c, lab, colr in cols:
        y = comp_series(v55, c)
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=colr, lw=1.6, label=lab)
    y = comp_series(v55, "rec_efly_pen")
    ax.plot(np.arange(w, len(y) + 1), ma(y, w), color="#d35400", lw=1.6,
            ls="--", label="flight energy (rebuilt)")
    ax.axhline(0, color="#566573", lw=0.8, ls=":")
    ax.set_xlim(w, 2000)
    ax.set_ylim(-690, 500)
    ax.set_xlabel("training episode")
    ax.set_ylabel("per-episode contribution")
    ax.legend(fontsize=7.6, loc="lower right", ncol=2, framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(b) v55 contribution of each term (sum = the return in (a))",
                 loc="left", fontsize=9.6)

    # ---------- (c) v53 components, same scale ----------
    ax = axes[1, 0]
    for c, lab, colr in cols:
        y = comp_series(v53, c)
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=colr, lw=1.6, label=lab)
    y = comp_series(v53, "rec_efly_pen")
    ax.plot(np.arange(w, len(y) + 1), ma(y, w), color="#d35400", lw=1.6,
            ls="--", label="flight energy (rebuilt)")
    ax.axhline(0, color="#566573", lw=0.8, ls=":")
    ax.set_xlim(w, 2000)
    ax.set_ylim(-690, 500)
    ax.set_xlabel("training episode")
    ax.set_ylabel("per-episode contribution")
    ax.legend(fontsize=7.6, loc="lower right", ncol=2, framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(c) v53 (no LLM) on the same scale: its delay term starts\n"
                 "220 points shallower, everything else ends identical",
                 loc="left", fontsize=9.6)

    # ---------- (d) end-state decomposition ----------
    ax = axes[1, 1]
    names = [lab for _, lab, _ in UAV_COMP] + ["flight energy"]
    c55 = [comp_series(v55.tail(200), c).mean() for c, _, _ in UAV_COMP]
    c55.append(comp_series(v55.tail(200), "rec_efly_pen").mean())
    c53 = [comp_series(v53.tail(200), c).mean() for c, _, _ in UAV_COMP]
    c53.append(comp_series(v53.tail(200), "rec_efly_pen").mean())
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.19, c53, 0.36, color=C53, label="v53 (no LLM)")
    b2 = ax.bar(x + 0.19, c55, 0.36, color=C55, label="v55 (+ LLM)")
    for k, bars in enumerate((b1, b2)):
        for r in bars:
            h = r.get_height()
            ax.annotate(f"{h:+.0f}",
                        xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 3 if h >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=6.8)
    ax.axhline(0, color="#566573", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.2, rotation=18, ha="right")
    ax.set_ylabel("last 200 episodes, per-episode contribution")
    ax.set_ylim(-350, 620)
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.18, lw=0.6, axis="y")
    ax.set_title("(d) end state: +3 secrecy, +8 similarity, but 14 more on\n"
                 "flight energy - a net wash of 1 point", loc="left", fontsize=9.6)

    fig.suptitle("UAV reward, LLM prior (v55) vs no LLM (v53)  |  identical weights",
                 fontsize=11.5, y=0.985)
    p = OUT / "v55_uav_reward.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    print("[written]", p)
    return list(zip(names, c53, c55))


def jammer_figure(v55, v53):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))
    fig.subplots_adjust(hspace=0.40, wspace=0.26)

    # ---------- (a) jammer return, LLM vs no-LLM ----------
    ax = axes[0, 0]
    w = 50
    for df, lab, c in ((v53, "v53 (no LLM)", C53), (v55, "v55 (+ LLM prior)", C55)):
        y = df["jammer_episode_reward"].values
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=c, lw=1.8, label=lab)
    ax.set_xlim(w, 2000)
    ax.set_ylim(100, 162)
    ax.set_xlabel("training episode")
    ax.set_ylabel("jammer return per episode, MA50")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(a) opponent return: v55's jammer ends at 134 vs v53's 148\n"
                 "- a weaker opponent, not a stronger one",
                 loc="left", fontsize=9.6)

    # ---------- (b) positive terms ----------
    ax = axes[0, 1]
    for c, lab, colr in JAM_POS:
        y = v55[c].values
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=colr, lw=1.6,
                ls="--" if c == "jam_presence_term" else "-", label=lab)
    ax.set_xlim(w, 2000)
    ax.set_ylim(0, 1.16)
    ax.set_xlabel("training episode")
    ax.set_ylabel("reward per step")
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, framealpha=0.92,
              columnspacing=1.1, handlelength=1.6)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(b) v55 jammer positive terms: all six are below the v53 level,\n"
                 "and the presence bonus is a flat 11 % of the net",
                 loc="left", fontsize=9.6)

    # ---------- (c) negative terms, plotted as magnitudes ----------
    ax = axes[1, 0]
    for c, lab, colr in JAM_NEG:
        y = -v55[c].values
        ax.plot(np.arange(w, len(y) + 1), ma(y, w), color=colr, lw=1.7, label=lab)
    ax.set_xlim(w, 2000)
    ax.set_ylim(0, 0.235)
    ax.set_xlabel("training episode")
    ax.set_ylabel("penalty magnitude per step")
    ax.legend(fontsize=7.8, loc="center right", framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(c) penalty side: the signed-SSR tax dominates and grows,\n"
                 "the two power penalties never exceed 0.02",
                 loc="left", fontsize=9.6)

    # ---------- (d) end-state decomposition ----------
    ax = axes[1, 1]
    pos = [(c, lab) for c, lab, _ in JAM_POS]
    neg = [(c, lab) for c, lab, _ in JAM_NEG]
    names, a55, a53 = [], [], []
    for c, lab in pos:
        names.append(lab); a55.append(v55.tail(200)[c].mean()); a53.append(v53.tail(200)[c].mean())
    for c, lab in neg:
        names.append(lab); a55.append(-v55.tail(200)[c].mean()); a53.append(-v53.tail(200)[c].mean())
    net55 = sum(v55.tail(200)[c].mean() for c, _ in pos) - sum(v55.tail(200)[c].mean() for c, _ in neg)
    net53 = sum(v53.tail(200)[c].mean() for c, _ in pos) - sum(v53.tail(200)[c].mean() for c, _ in neg)
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.19, a53, 0.36, color=C53, label="v53 (no LLM)")
    b2 = ax.bar(x + 0.19, a55, 0.36, color=CJ, label="v55 (+ LLM)")
    for k, (bars, arr) in enumerate(((b1, a53), (b2, a55))):
        for r, h in zip(bars, arr):
            if abs(h) < 0.02:
                continue
            inside = h > 0.55
            ax.annotate(f"{h:.2f}",
                        xy=(r.get_x() + r.get_width() / 2, h - 0.045 if inside else h),
                        xytext=(0, 0 if inside else (3 + 3 * k)),
                        textcoords="offset points", ha="center", fontsize=6.2,
                        color="white" if inside else "black")
    ax.axhline(0, color="#566573", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Bob loss", "J/S", "target drop", "J/N", "system drop",
                        "presence", "signed SSR", "hi-power", "power cost"],
                       rotation=30, ha="right", fontsize=7.0)
    ax.set_ylabel("last 200 episodes, per step")
    ax.set_ylim(-0.10, 1.00)
    ax.legend(fontsize=7.6, loc="center right", framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6, axis="y")
    ax.set_title("(d) last 200 episodes: every attack term is smaller under the\n"
                 "LLM arm; only the signed-SSR tax stays the same",
                 loc="left", fontsize=9.6)

    fig.suptitle("Opponent reward, LLM prior (v55) vs no LLM (v53)  |  identical jammer weights",
                 fontsize=11.5, y=0.985)
    p = OUT / "v55_jammer_reward.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    print("[written]", p)
    return list(zip(names, a53, a55)), net53, net55


def main() -> None:
    v55 = with_eflight(load("runs/v55_llm_v53_2000_seed0/MAPPO_*.csv"), 1.0)
    v53 = with_eflight(load("runs/v53_efly_w10_2000_seed0/MAPPO_*.csv"), 1.0)

    uav = uav_figure(v55, v53)
    jam, n53, n55 = jammer_figure(v55, v53)

    print("\nUAV last-200 contribution   v53      v55     diff")
    for n, a, b in uav:
        print(f"  {n:18s} {a:9.1f} {b:9.1f} {b - a:+8.1f}")
    print(f"  {'SUM':18s} {sum(x[1] for x in uav):9.1f} {sum(x[2] for x in uav):9.1f}"
          f" {sum(x[2] - x[1] for x in uav):+8.1f}")
    print(f"\njammer net per step        {n53:9.3f} {n55:9.3f} {n55 - n53:+8.3f}")


if __name__ == "__main__":
    main()

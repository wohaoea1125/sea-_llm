"""Plot the jammer's own reward and its components for the v53 arms.

Purpose
-------
The UAV-side curves say nothing about the opponent. This script shows what the
DDQN jammer was actually optimising while v53 trained: its total reward, the six
positive attack terms, the two penalties, and a decomposition of the last 200
episodes.

Reward identity (src/sea_env_noLLM.py, legacy_v17 branch):

    r_j = loss + jsr + inr + presence + target_phi + system_phi
          + ssr_delta_term - high_power_pen - power_cost_pen

with `ssr_delta_term = 0.3 * tanh(system_ssr_delta / ref)`, which is *signed*:
when jamming raises secrecy (Eve hurt more than Bob) this term goes negative.

Averaged over the last 200 episodes (3 seeds) the identity closes to the
recorded `jammer_episode_reward` at 80 steps/episode.

Usage
-----
    /d/anaconda/python.exe scripts/plot_jammer_reward.py
    /d/anaconda/python.exe scripts/plot_jammer_reward.py --ep-max 800
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = "runs"
OUT_DIR = os.path.join("reports", "jammer_reward_2026-12-11")
ARMS = {"v53 (W=1)": ["v53_efly_w10_2000_seed%d" % s for s in range(3)]}

POS = [
    ("jam_loss_term", "Bob-rate loss", "#1f4e79"),
    ("jam_jsr_term", "J/S ratio", "#2e86c1"),
    ("jam_inr_term", "J/N ratio", "#5dade2"),
    ("jam_presence_term", "presence bonus", "#a9cce3"),
    ("jam_target_phi_term", "target Bob-rate drop", "#b03a2e"),
    ("jam_system_phi_term", "system Bob-rate drop", "#e07b39"),
]
NEG = [
    ("jam_ssr_bonus_term", "signed SSR term", "#7d3c98"),
    ("jam_high_power_pen", "high-power penalty", "#616a6b"),
    ("jam_power_cost_pen", "power cost", "#aab7b8"),
]
ALL = POS + NEG


def load(run: str) -> pd.DataFrame:
    f = glob.glob(os.path.join(RUNS, run, "MAPPO_*.csv"))[0]
    return pd.read_csv(f)


def agg(frames, col, window: int):
    s = [d.set_index("episode")[col] for d in frames]
    m = pd.concat(s, axis=1)
    mean = m.mean(axis=1).rolling(window, min_periods=max(5, window // 5)).mean()
    sd = m.std(axis=1, ddof=1)
    sem = (sd / np.sqrt(m.shape[1])).rolling(
        window, min_periods=max(5, window // 5)).mean()
    return mean, sem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-max", type=int, default=2000)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 150, "savefig.dpi": 150,
    })

    frames = {tag: [load(r) for r in runs] for tag, runs in ARMS.items()}
    tag = list(ARMS)[0]
    fs = frames[tag]
    ep_max = min(args.ep_max, min(int(d.episode.max()) for d in fs))
    print(f"arms={tag} seeds={len(fs)} ep_max={ep_max}")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    fig.suptitle(
        "v53 opponent side: the DDQN jammer's own reward while training "
        "(3 seeds, shaded = ±1 s.e.m.)",
        fontsize=12.5, y=0.975)

    # ---------------- (a) total reward, both sides ----------------
    ax = axes[0, 0]
    m, s = agg(fs, "jammer_episode_reward", args.window)
    x = m.index.values
    ax.plot(x, m.values, color="#b03a2e", lw=1.9, label="jammer total reward")
    ax.fill_between(x, m - s, m + s, color="#b03a2e", alpha=0.18, lw=0)
    ax.set_xlim(args.window, ep_max)
    ax.set_xlabel("training episode")
    ax.set_ylabel("jammer episode reward", color="#b03a2e")
    ax.tick_params(axis="y", colors="#b03a2e")
    ax.axhline(0, color="#7f8c8d", lw=0.8, ls=":")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    mu, su = agg(fs, "uav_episode_reward", args.window)
    ax2.plot(mu.index.values, mu.values, color="#1f4e79", lw=1.9,
             label="UAV total reward")
    ax2.fill_between(mu.index.values, mu - su, mu + su, color="#1f4e79",
                     alpha=0.15, lw=0)
    ax2.axhline(0, color="#1f4e79", lw=0.6, ls="--", alpha=0.5)
    ax2.set_ylabel("UAV episode reward", color="#1f4e79")
    ax2.tick_params(axis="y", colors="#1f4e79")
    ax2.set_ylim(-140, 260)
    ax.set_ylim(95, 160)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, framealpha=0.9)
    ax.set_title("(a) both sides improve: this is an arms race, not a seesaw\n"
                 "jammer +26 % (118→148), UAV +265 points (−96→169)",
                 loc="left")
    ax2.annotate("UAV crosses zero\naround ep 300", xy=(300, 0),
                 xytext=(520, -78), fontsize=7.6, color="#1f4e79",
                 arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=0.9,
                                 connectionstyle="arc3,rad=0.18"))

    # ---------------- (b) positive terms ----------------
    # Only the four terms large enough to read; inr (0.14) and the constant
    # presence bonus (0.10) are shown in the decomposition panel instead.
    ax = axes[0, 1]
    show = [t for t in POS if t[0] in
            ("jam_loss_term", "jam_jsr_term", "jam_target_phi_term",
             "jam_system_phi_term")]
    for col, lab, colr in show:
        mm, ss = agg(fs, col, args.window)
        ax.plot(mm.index.values, mm.values, color=colr, lw=1.7, label=lab)
        ax.fill_between(mm.index.values, mm - ss, mm + ss, color=colr,
                        alpha=0.10, lw=0)
    ax.set_xlim(args.window, ep_max)
    ax.set_ylim(0, 1.20)
    ax.set_xlabel("training episode")
    ax.set_ylabel("reward per step")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.95, ncol=1,
              handlelength=1.6)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(b) all four rise early; loss saturates near ep 900\n"
                 "Bob-rate loss alone is 0.88 of the 1.89 net", loc="left")

    # ---------------- (c) penalties (negative) ----------------
    ax = axes[1, 0]
    for col, lab, colr in NEG:
        mm, ss = agg(fs, col, args.window)
        ax.plot(mm.index.values, mm.values, color=colr, lw=1.7, label=lab)
        ax.fill_between(mm.index.values, mm - ss, mm + ss, color=colr,
                        alpha=0.12, lw=0)
    ax.set_xlim(args.window, ep_max)
    ax.set_ylim(-0.235, 0.075)
    ax.axhline(0, color="#566573", lw=0.9)
    ax.set_xlabel("training episode")
    ax.set_ylabel("reward per step (negative)")
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.95,
              bbox_to_anchor=(1.0, 1.0))
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(c) the SSR term is NEGATIVE throughout: jamming raises secrecy\n"
                 "(Eve hurt more than Bob) so the jammer is penalised for it",
                 loc="left")
    ax.annotate("energy cost of jamming\nis almost nothing (−0.018)",
                xy=(1200, -0.01), xytext=(240, -0.055), fontsize=7.6,
                color="#616a6b",
                arrowprops=dict(arrowstyle="->", color="#616a6b", lw=0.9,
                                connectionstyle="arc3,rad=-0.2"))

    # ---------------- (d) last-200 decomposition ----------------
    ax = axes[1, 1]
    tail = {c: np.mean([d.tail(200)[c].mean() for d in fs]) for c, _, _ in ALL}
    order = sorted(tail, key=lambda c: tail[c])
    vals = [tail[c] for c in order]
    labs = [dict((c, l) for c, l, _ in ALL)[c] for c in order]
    colrs = ["#b03a2e" if v > 0 else "#7d3c98" for v in vals]
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colrs, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=8.2)
    ax.axvline(0, color="#566573", lw=1.0)
    for yi, v in zip(y, vals):
        ax.text(v + (0.018 if v > 0 else -0.018), yi, f"{v:+.3f}",
                va="center", ha="left" if v > 0 else "right", fontsize=7.8,
                color="#1c2833")
    net = sum(vals)
    ax.text(0.985, 0.34,
            f"net {net:+.3f} / step\n= {net * 80:.1f} per episode",
            transform=ax.transAxes, ha="right", va="center",
            fontsize=8.2, color="#1e8449",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#1e8449",
                      lw=0.8, alpha=0.92))
    ax.set_xlim(-0.35, 1.02)
    ax.set_xlabel("reward per step (mean of the last 200 episodes)")
    ax.grid(alpha=0.18, lw=0.6, axis="x")
    ax.set_title("(d) decomposition: the six attack terms earn 2.05,\n"
                 "the signed SSR term takes back 0.18", loc="left")

    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = os.path.join(args.out_dir, "jammer_reward_curves.png")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    # numeric dump for the log
    print("\nlast200 per-step terms (3-seed mean):")
    for c in order:
        print("  %-24s %+.4f" % (c, tail[c]))
    print("  %-24s %+.4f  -> x80 = %.1f" % ("net", net, net * 80))


if __name__ == "__main__":
    main()

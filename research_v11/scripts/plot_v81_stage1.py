#!/usr/bin/env python
"""Stage-1 action-head diagnostic figures (English labels, no y truncation tricks)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "reports" / "v81_2026-12-18" / "stage1"
FIG = S1 / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COL = {"A": "#2b6cb0", "FDecay": "#dd6b20"}
MODE_LABEL = {
    "greedy": "UE greedy + continuous deterministic",
    "greedy_contstoch": "UE greedy + continuous stochastic",
    "mixed": "UE stochastic + continuous deterministic",
    "stochastic": "UE stochastic + continuous stochastic",
}
MODE_ORDER = ["greedy", "greedy_contstoch", "mixed", "stochastic"]


def seed_mean_sd(d, metric):
    g = d.groupby(["arm", "mode", "ckpt", "train_seed"])[metric].mean().reset_index()
    return g.groupby(["arm", "mode", "ckpt"])[metric].agg(["mean", "std"]).reset_index()


def plot_metric_grid(d, metric, ylabel, fname, modes=MODE_ORDER, logy=False):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    for ax, mode in zip(axes.ravel(), modes):
        for arm in ("A", "FDecay"):
            sub = d[(d.arm == arm) & (d["mode"] == mode)]
            if sub.empty:
                continue
            a = seed_mean_sd(sub, metric).sort_values("ckpt")
            x = a.ckpt.values
            y = a["mean"].values
            sd = a["std"].fillna(0).values
            ax.plot(x, y, marker="o", ms=4, lw=1.8, color=COL[arm], label=arm)
            ax.fill_between(x, y - sd, y + sd, color=COL[arm], alpha=0.18, lw=0)
            for seed, g in sub.groupby("train_seed"):
                gs = g.sort_values("ckpt")
                ax.plot(gs.ckpt, gs[metric], lw=0.6, color=COL[arm], alpha=0.25)
        ax.set_title(MODE_LABEL.get(mode, mode), fontsize=10)
        ax.set_xlabel("Training checkpoint (episode)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, lw=0.5)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"v81 Stage-1 action-head diagnostic: {metric} (mean ± SD across 3 training seeds; 8 locked scenes)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / fname, dpi=180)
    plt.close(fig)


def main() -> int:
    d = pd.read_csv(S1 / "stage1_actionhead_summary.csv")
    d = d[d.n_scenes >= 6].copy()
    plot_metric_grid(d, "reward", "Episode reward (mean over 8 scenes)", "fig_s1_reward_modes.png")
    plot_metric_grid(d, "compl", "Task completion rate", "fig_s1_completion_modes.png")
    plot_metric_grid(d, "delay", "Deadline delay (s)", "fig_s1_delay_modes.png")
    plot_metric_grid(d, "ssr", "SSR (MΩ·s⁻¹ or env unit)", "fig_s1_ssr_modes.png")
    plot_metric_grid(d, "efly", "Flight energy (J)", "fig_s1_efly_modes.png")

    # seed2 contrast heatmap: FDecay and A difference vs mean(seed0,seed1) at ep2000 for reward/SSR/delay
    cpath = S1 / "stage1_seed2_contrast.csv"
    if cpath.exists():
        c = pd.read_csv(cpath)
        c = c[c.ckpt == 2000]
        for metric in ("reward", "ssr", "delay", "compl"):
            sub = c[c.metric == metric]
            p = sub.pivot_table(index="arm", columns="mode", values="seed2_minus_seed01")
            p = p.reindex(columns=[m for m in MODE_ORDER if m in p.columns])
            fig, ax = plt.subplots(figsize=(7.2, 2.4))
            vals = p.values.astype(float)
            vmax = np.nanmax(np.abs(vals)) or 1.0
            im = ax.imshow(vals, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(p.columns)))
            ax.set_xticklabels([MODE_LABEL.get(m, m) for m in p.columns], fontsize=7, rotation=12, ha="right")
            ax.set_yticks(range(len(p.index)))
            ax.set_yticklabels(p.index)
            for i in range(vals.shape[0]):
                for j in range(vals.shape[1]):
                    ax.text(j, i, f"{vals[i, j]:+.3g}", ha="center", va="center", fontsize=8)
            ax.set_title(f"Seed 2 minus mean(seed 0,1) at ep2000: {metric}", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            fig.tight_layout()
            fig.savefig(FIG / f"fig_s1_seed2_contrast_{metric}.png", dpi=180)
            plt.close(fig)

    # behavior diagnostics at greedy ep2000 & across checkpoints
    for metric, ylabel in [
        ("ent_norm", "Normalized UE entropy"),
        ("top1", "UE top-1 probability"),
        ("margin", "UE top1-top2 margin"),
        ("uid_run_mean", "Mean consecutive same-UID run length"),
        ("end_backlog", "End-of-episode backlog (Mb)"),
        ("jain", "Jain fairness"),
        ("p95_user_wait_steps", "P95 user waiting time (steps)"),
        ("ecomp", "Compute energy (J)"),
        ("mean_d_ue_uav_m", "Mean UAV-UE distance (m)"),
        ("mean_jammer_loss_db", "Mean jammer loss (dB)"),
    ]:
        if metric in d.columns:
            plot_metric_grid(d, metric, ylabel, f"fig_s1_{metric}_modes.png")
    print(f"[v81-stage1-plot] wrote figures to {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
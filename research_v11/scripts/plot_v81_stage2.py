#!/usr/bin/env python
"""Stage-2 teacher quality / deployment-alignment figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S2 = ROOT / "reports" / "v81_2026-12-18" / "stage2"
FIG = S2 / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TCOL = {
    "zone_soft": "#dd6b20",
    "heuristic": "#2b6cb0",
    "random_legal": "#718096",
    "mappo_sampled": "#805ad5",
    "mappo_greedy": "#2f855a",
}


def main() -> int:
    raw = pd.read_csv(S2 / "stage2_teacher_raw.csv")
    ov = pd.read_csv(S2 / "stage2_summary_overall.csv")
    sd = pd.read_csv(S2 / "stage2_summary_by_seed.csv")

    # 1. original gate delta vs deployment-consistent greedy delta
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=False, sharey=False)
    for ax, t in zip(axes, ["zone_soft", "mappo_greedy"]):
        d = raw[raw.teacher == t]
        g = d.gate_orig.astype(int).values
        acc = g == 1
        ax.scatter(d.orig_delta_gate[acc], d.deploy_delta_greedy_mean[acc], s=16,
                   color="#dd6b20", alpha=0.75, label="original gate accepted")
        ax.scatter(d.orig_delta_gate[~acc], d.deploy_delta_greedy_mean[~acc], s=14,
                   color="#4a5568", alpha=0.55, label="original gate rejected")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Original gate ΔG (training stochastic protocol)")
        ax.set_ylabel("Deployment-consistent ΔG (3-pair mean)")
        ax.set_title(f"{t}: gate vs deployment benefit")
        ax.grid(alpha=0.2, lw=0.5)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_s2_gate_vs_deploy_benefit.png", dpi=180)
    plt.close(fig)

    # 2. teacher quality overview
    order = ["zone_soft", "heuristic", "random_legal", "mappo_sampled", "mappo_greedy"]
    ov = ov.set_index("teacher").reindex(order).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    x = np.arange(len(order))
    def bar(ax, col, title, ylabel):
        vals = ov[col].astype(float).values
        ax.bar(x, vals, color=[TCOL.get(t, "#888") for t in order], alpha=0.85)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=15, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.2, lw=0.5)
    bar(axes[0, 0], "deploy_delta_mean", "Deployment-consistent mean ΔG", "ΔG (discounted, H=10)")
    bar(axes[0, 1], "deploy_positive_rate", "Deployment-consistent positive rate", "P(ΔG > 0)")
    bar(axes[1, 0], "gate_accept_rate", "Original gate acceptance rate", "Acceptance rate")
    bar(axes[1, 1], "net_gain_deploy_gate_deploy_metric_mean", "Oracle deploy-gate net gain", "E[max(ΔG_deploy,0)]")
    fig.suptitle("v81 Stage-2 (288 states): teacher quality under deployment-consistent evaluation", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "fig_s2_teacher_quality_overview.png", dpi=180)
    plt.close(fig)

    # 3. seed consistency: original gate vs deploy gate net gain for zone_soft
    zs = sd[sd.teacher == "zone_soft"].sort_values("train_seed")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.arange(len(zs))
    w = 0.36
    axes[0].bar(xs - w / 2, zs.net_gain_original_gate_deploy_metric_mean, w, label="Original gate", color="#4a5568")
    axes[0].bar(xs + w / 2, zs.net_gain_deploy_gate_deploy_metric_mean, w, label="DeployGate (oracle 3-pair)", color="#dd6b20")
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"seed {s}" for s in zs.train_seed])
    axes[0].set_ylabel("Mean net ΔG per request (reject = 0)")
    axes[0].set_title("zone_soft: net gain by training seed")
    axes[0].legend(fontsize=7, frameon=False); axes[0].grid(axis="y", alpha=0.2, lw=0.5)
    axes[1].bar(xs - w / 2, zs.p_acc_nonpos, w, label="Accepted but ΔG_deploy ≤ 0", color="#c53030")
    axes[1].bar(xs + w / 2, zs.p_rej_pos, w, label="Rejected but ΔG_deploy > 0", color="#2f855a")
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"seed {s}" for s in zs.train_seed])
    axes[1].set_ylabel("Proportion of all states")
    axes[1].set_title("zone_soft: original-gate misclassification")
    axes[1].legend(fontsize=7, frameon=False); axes[1].grid(axis="y", alpha=0.2, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_s2_seed_consistency.png", dpi=180)
    plt.close(fig)

    # 4. physical effects (deployment-consistent)
    phys = [("d_ssr_msuts_mean", "ΔSSR (MS/s)"), ("d_thr_mbits_mean", "ΔThroughput (Mb)"),
            ("d_efly_j_mean", "ΔFlight energy (J)"), ("d_ecomp_j_mean", "ΔCompute energy (J)"),
            ("d_delay_s_mean", "ΔDelay (s)"), ("d_end_backlog_mb_mean", "ΔEnd backlog (Mb)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, (col, lab) in zip(axes.ravel(), phys):
        if col not in ov.columns:
            ax.axis("off"); continue
        vals = ov[col].astype(float).values
        ax.bar(x, vals, color=[TCOL.get(t, "#888") for t in order], alpha=0.85)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha="right", fontsize=7)
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.2, lw=0.5)
    fig.suptitle("v81 Stage-2: deployment-consistent physical effects by teacher", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "fig_s2_teacher_physical_effects.png", dpi=180)
    plt.close(fig)

    # 5. H=20 pre-locked subset consistency
    h = raw[raw.is_h20_subset == 1].copy()
    if len(h):
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.1), sharex=False, sharey=False)
        for ax, t in zip(axes, order):
            d = h[h.teacher == t]
            ax.scatter(d.deploy_delta_greedy_mean, d.h20_deploy_delta_greedy, s=14,
                       color=TCOL.get(t, "#888"), alpha=0.75)
            ax.axhline(0, color="k", lw=0.7); ax.axvline(0, color="k", lw=0.7)
            ax.set_title(f"{t}\nH=20 vs H=10", fontsize=8)
            ax.set_xlabel("ΔG H=10"); ax.set_ylabel("ΔG H=20")
            ax.grid(alpha=0.2, lw=0.5)
        fig.suptitle("H=20 pre-locked subset robustness (independent seed stream)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(FIG / "fig_s2_h20_consistency.png", dpi=180)
        plt.close(fig)
    print(f"[v81-stage2-plot] wrote figures to {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
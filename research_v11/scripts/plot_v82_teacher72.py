#!/usr/bin/env python
"""v82 English research figures for the 72-state teacher benchmark (zero real API)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "reports" / "v82_2026-12-18" / "teacher72"
FIG = Path(__file__).resolve().parents[1] / "reports" / "v82_2026-12-18" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})
COL = {"mappo_greedy": "#8c8c8c", "mappo_sampled": "#7b6cd9", "random_legal": "#d98c5f",
       "heuristic": "#4f9d69", "zone_soft": "#2f6db5"}
LABEL = {"mappo_greedy": "T0 MAPPO greedy", "mappo_sampled": "T1 MAPPO sampled",
         "random_legal": "T2 Random legal", "heuristic": "T3 Heuristic", "zone_soft": "T4 Zone soft"}
ORDER = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft"]

raw = pd.read_csv(OUT / "cand_raw72.csv")
gate = pd.read_csv(OUT / "gate72.csv")
rs = pd.read_csv(OUT / "summary_raw_candidates.csv").set_index("teacher")
gs = pd.read_csv(OUT / "summary_gates.csv").set_index("teacher")
stats = json.loads((OUT / "stats_summary.json").read_text(encoding="utf-8"))

def ci(key):
    v = stats[key]
    return v["mean"] - v["ci95_low"], v["ci95_high"] - v["mean"]

# 1 raw candidate reward
fig, ax = plt.subplots(figsize=(6.6, 3.6))
xs = np.arange(len(ORDER))
vals = [rs.loc[t, "mean_delta_g"] for t in ORDER]
errs = [ci(f"raw_paired_{t}_minus_heuristic") if False else (0, 0) for t in ORDER]
# state-level SE error bars (descriptive), plus T5 disabled placeholder
se = [rs.loc[t, "std_across_states"] / np.sqrt(72) for t in ORDER]
ax.bar(xs, vals, color=[COL[t] for t in ORDER], width=0.62, yerr=se, capsize=3, alpha=0.9)
ax.bar([5], [0.0], color="white", edgecolor="#b23b3b", hatch="///", width=0.62)
ax.text(5, 0.2, "T5 Real LLM\nAPI disabled\n(0 calls)", ha="center", va="bottom", fontsize=7.5, color="#b23b3b")
for x, v in zip(xs, vals):
    ax.text(x, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(list(xs) + [5]); ax.set_xticklabels([LABEL[t] for t in ORDER] + ["T5 Real LLM\n(not run)"], rotation=12, ha="right")
ax.set_ylabel("Raw candidate $\\Delta G$ (mean over 3 CRN streams)")
ax.set_title("(a) Un-gated candidate quality on 72 dev states")
ax.set_ylim(0, 3.6)
fig.tight_layout(); fig.savefig(FIG / "fig1_raw_candidate_reward.png"); plt.close(fig)

# 2 positive rate + distributions
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
ax = axes[0]
ps = [rs.loc[t, "positive_state_rate"] for t in ORDER]
ax.bar(xs, ps, color=[COL[t] for t in ORDER], width=0.62)
for x, v in zip(xs, ps):
    ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4"])
ax.set_ylabel("Positive-mean state rate"); ax.set_ylim(0, 1.0)
ax.set_title("(a) Positive reward rate")
ax = axes[1]
data = [raw[raw.teacher == t].delta_g_mean.values for t in ORDER]
bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
for patch, t in zip(bp["boxes"], ORDER):
    patch.set_facecolor(COL[t]); patch.set_alpha(0.75)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4"])
ax.set_ylabel("State mean $\\Delta G$ (3 streams)")
ax.set_title("(b) Independent verification distribution")
fig.tight_layout(); fig.savefig(FIG / "fig2_positive_rate_distribution.png"); plt.close(fig)

# 3 paired scatter: T5 placeholder + zone vs heuristic
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
ax = axes[0]
ax.axis("off")
ax.text(0.5, 0.62, "T5 Real LLM: NOT AVAILABLE", ha="center", va="center", fontsize=12, color="#b23b3b", weight="bold")
ax.text(0.5, 0.38, "Real API disabled (budget authorization absent)\n0 real calls; no fabricated LLM points.",
        ha="center", va="center", fontsize=8.5)
ax.set_title("(a) Real LLM vs rule teachers")
ax = axes[1]
piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
x, y = piv["heuristic"].values, piv["zone_soft"].values
ax.scatter(x, y, s=18, alpha=0.75, color="#2f6db5", edgecolor="white", linewidth=0.3)
lim = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Heuristic $\\Delta G$"); ax.set_ylabel("Zone soft $\\Delta G$")
ax.set_title("(b) Zone soft vs heuristic (paired states)")
fig.tight_layout(); fig.savefig(FIG / "fig3_paired_candidate_scatter.png"); plt.close(fig)

# 4 gate net gains and acceptance
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
ts = ["mappo_sampled", "random_legal", "heuristic", "zone_soft"]
xs2 = np.arange(len(ts))
ax = axes[0]
w = 0.26
for i, (col, lab, c) in enumerate([("net_original_gate", "Original Gate", "#b56b45"),
                                    ("net_deploy_gate", "DeployGate (1 pair H=10)", "#2f6db5"),
                                    ("net_oracle", "Oracle (3-pair upper bound)", "#4f9d69")]):
    ax.bar(xs2 + (i - 1) * w, [gs.loc[t, col] for t in ts], width=w, label=lab, color=c)
ax.set_xticks(xs2); ax.set_xticklabels(["T1", "T2", "T3", "T4"])
ax.set_ylabel("Net $\\Delta G$ per request (reject=0)")
ax.set_title("(a) Gating net gain")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
for i, (col, lab, c) in enumerate([("orig_accept_rate", "Original Gate", "#b56b45"),
                                    ("deploy_accept_rate", "DeployGate", "#2f6db5"),
                                    ("oracle_accept_rate", "Oracle", "#4f9d69")]):
    ax.bar(xs2 + (i - 1) * w, [gs.loc[t, col] for t in ts], width=w, label=lab, color=c)
ax.set_xticks(xs2); ax.set_xticklabels(["T1", "T2", "T3", "T4"])
ax.set_ylabel("Acceptance rate"); ax.set_ylim(0, 1.0)
ax.set_title("(b) Acceptance rate")
fig.tight_layout(); fig.savefig(FIG / "fig4_gate_oracle_comparison.png"); plt.close(fig)

# 5 teacher quality by checkpoint stage
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for t in ["mappo_sampled", "random_legal", "heuristic", "zone_soft"]:
    g = raw[raw.teacher == t].groupby("ckpt_ep").delta_g_mean.agg(["mean", "sem"])
    ax.errorbar(g.index, g["mean"], yerr=g["sem"], marker="o", capsize=3, label=LABEL[t], color=COL[t])
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xticks([100, 200, 400])
ax.set_xlabel("Student checkpoint (training episode)")
ax.set_ylabel("Raw candidate $\\Delta G$")
ax.set_title("Teacher candidate value decays as the student matures")
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig5_teacher_quality_by_stage.png"); plt.close(fig)

# 6 physical tradeoff
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
metrics = [("d_ssr_msuts", "$\\Delta$SSR (M-suts/s)"), ("d_delay_s", "$\\Delta$deadline delay (s)"),
           ("d_efly_j", "$\\Delta$flight energy (J)"), ("d_ecomp_j", "$\\Delta$compute energy (J)")]
for ax, (col, lab) in zip(axes.ravel(), metrics):
    ax.bar(xs2, [rs.loc[t, col] for t in ts], color=[COL[t] for t in ts], width=0.62)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs2); ax.set_xticklabels(["T1", "T2", "T3", "T4"])
    ax.set_title(lab)
fig.suptitle("Deployment-consistent physical changes (candidate minus student greedy)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig6_physical_tradeoff.png"); plt.close(fig)

# 7 API cost/latency
fig, ax = plt.subplots(figsize=(6.6, 3.2))
lat = [rs.loc[t, "latency_ms_static"] for t in ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft"]]
ax.barh(range(len(ORDER)), lat, color=[COL[t] for t in ORDER], height=0.6)
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([LABEL[t] for t in ORDER])
ax.set_xlabel("Static candidate-generation latency (ms, local CPU; not API latency)")
ax.set_title("Real LLM API: 0 calls, actual cost USD 0.00; budget cap USD 0.0166 (72 calls)")
for i, v in enumerate(lat):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig7_api_cost_latency.png"); plt.close(fig)

# 8 H10 vs H20 paired horizon and stream variance
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
ax = axes[0]
for i, t in enumerate(ts):
    h10 = rs.loc[t, "mean_delta_g"]; h20 = rs.loc[t, "mean_delta_g_h20"]
    ax.plot([0, 1], [h10, h20], marker="o", color=COL[t], label=LABEL[t])
ax.set_xticks([0, 1]); ax.set_xticklabels(["H=10", "H=20 paired stream"])
ax.set_ylabel("Mean raw $\\Delta G$")
ax.set_title("(a) Paired horizon extension")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
for i, t in enumerate(ts):
    sd10 = rs.loc[t, "mean_within_state_stream_sd_h10"]; sd20 = rs.loc[t, "mean_within_state_stream_sd_h20"]
    ax.plot([0, 1], [sd10, sd20], marker="o", color=COL[t])
ax.set_xticks([0, 1]); ax.set_xticklabels(["H=10", "H=20"])
ax.set_ylabel("Within-state stream SD of $\\Delta G$")
ax.set_title("(b) Repeated-stream estimation noise")
fig.tight_layout(); fig.savefig(FIG / "fig8_horizon_repeated_stream.png"); plt.close(fig)
print("figures saved to", FIG)
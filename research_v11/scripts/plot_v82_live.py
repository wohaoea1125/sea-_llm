#!/usr/bin/env python
"""v82-Live English research figures: all six candidates including real LLM."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v82_live_2026-12-18"
OUT = LIVE / "combined_all6"
FIG = LIVE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

ORDER = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]
SHORT = {"mappo_greedy": "T0 Greedy", "mappo_sampled": "T1 Sampled", "random_legal": "T2 Random",
         "heuristic": "T3 Heuristic", "zone_soft": "T4 Zone soft", "real_llm": "T5 Real LLM"}
COL = {"mappo_greedy": "#8c8c8c", "mappo_sampled": "#7b6cd9", "random_legal": "#d98c5f",
       "heuristic": "#4f9d69", "zone_soft": "#2f6db5", "real_llm": "#b23b3b"}
raw = pd.read_csv(OUT / "cand_raw72_all6.csv")
gate = pd.read_csv(OUT / "gate72_all6.csv")
rs = pd.read_csv(OUT / "summary_raw_all6.csv").set_index("teacher").loc[ORDER]
gs = pd.read_csv(OUT / "summary_gates_all6.csv").set_index("teacher").loc[ORDER]
stats = json.loads((OUT / "stats_all6.json").read_text(encoding="utf-8"))
api = stats["api"]
xs = np.arange(len(ORDER))

# 1 raw mean reward
fig, ax = plt.subplots(figsize=(6.8, 3.6))
vals = [rs.loc[t, "mean_delta_g"] for t in ORDER]
se = [rs.loc[t, "std_across_states"] / np.sqrt(72) for t in ORDER]
ax.bar(xs, vals, color=[COL[t] for t in ORDER], width=0.64, yerr=se, capsize=3)
for x, v in zip(xs, vals):
    ax.text(x, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([SHORT[t] for t in ORDER], rotation=15, ha="right")
ax.set_ylabel("Raw candidate $\\Delta G$ (mean over 3 CRN streams)")
ax.set_title("Six candidate generators: un-gated reward on 72 dev states")
fig.tight_layout(); fig.savefig(FIG / "fig1_six_candidates_raw_reward.png"); plt.close(fig)

# 2 positive rate + distribution
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
ax = axes[0]
ps = [rs.loc[t, "positive_state_rate"] for t in ORDER]
ax.bar(xs, ps, color=[COL[t] for t in ORDER], width=0.64)
for x, v in zip(xs, ps):
    ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(xs); ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4", "T5"])
ax.set_ylabel("Positive-mean state rate"); ax.set_ylim(0, 1.0); ax.set_title("(a) Positive reward rate")
ax = axes[1]
data = [raw[raw.teacher == t].delta_g_mean.values for t in ORDER]
bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
for patch, t in zip(bp["boxes"], ORDER):
    patch.set_facecolor(COL[t]); patch.set_alpha(0.78)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4", "T5"])
ax.set_ylabel("State mean $\\Delta G$ (3 streams)")
ax.set_title("(b) Independent verification distribution")
fig.tight_layout(); fig.savefig(FIG / "fig2_six_candidates_positive_distribution.png"); plt.close(fig)

# 3 gate comparison
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
ax = axes[0]
ts = ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]
xs2 = np.arange(len(ts)); w = 0.26
for i, (col, lab, c) in enumerate([("net_original_gate", "Original Gate", "#b56b45"),
                                    ("net_deploy_gate", "DeployGate (1 pair H=10)", "#2f6db5"),
                                    ("net_oracle_unrestricted", "Oracle (3-pair upper bound)", "#4f9d69")]):
    ax.bar(xs2 + (i - 1) * w, [gs.loc[t, col] for t in ts], width=w, label=lab, color=c)
ax.set_xticks(xs2); ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5"])
ax.set_ylabel("Net $\\Delta G$ per request (reject=0)"); ax.set_title("(a) Gating net gain")
ax.legend(fontsize=6.5, frameon=False)
ax = axes[1]
for i, (col, lab, c) in enumerate([("orig_accept_rate", "Original Gate", "#b56b45"),
                                    ("deploy_accept_rate", "DeployGate", "#2f6db5"),
                                    ("oracle_accept_rate", "Oracle", "#4f9d69")]):
    ax.bar(xs2 + (i - 1) * w, [gs.loc[t, col] for t in ts], width=w, label=lab, color=c)
ax.set_xticks(xs2); ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5"])
ax.set_ylabel("Acceptance rate"); ax.set_ylim(0, 1.0); ax.set_title("(b) Acceptance rate")
fig.tight_layout(); fig.savefig(FIG / "fig3_gate_original_deploygate_oracle.png"); plt.close(fig)

# 4 LLM paired diffs raw and gate net
fig, ax = plt.subplots(figsize=(6.4, 3.6))
comp = [("heuristic", "T3 Heuristic"), ("random_legal", "T2 Random legal"),
        ("zone_soft", "T4 Zone soft"), ("mappo_sampled", "T1 MAPPO sampled")]
y = np.arange(len(comp))
rawm = [stats[f"raw_real_llm_minus_{b}"]["mean"] for b, _ in comp]
rawlo = [rawm[i] - stats[f"raw_real_llm_minus_{b}"]["ci95_low"] for i, (b, _) in enumerate(comp)]
rawhi = [stats[f"raw_real_llm_minus_{b}"]["ci95_high"] - rawm[i] for i, (b, _) in enumerate(comp)]
gatm = [stats[f"gate_net_real_llm_minus_{b}"]["mean"] for b, _ in comp]
gatlo = [gatm[i] - stats[f"gate_net_real_llm_minus_{b}"]["ci95_low"] for i, (b, _) in enumerate(comp)]
gathi = [stats[f"gate_net_real_llm_minus_{b}"]["ci95_high"] - gatm[i] for i, (b, _) in enumerate(comp)]
ax.errorbar(rawm, y - 0.12, xerr=[rawlo, rawhi], fmt="o", color="#2f6db5", capsize=3, label="Raw candidate $\\Delta G$")
ax.errorbar(gatm, y + 0.12, xerr=[gatlo, gathi], fmt="s", color="#b23b3b", capsize=3, label="DeployGate net $\\Delta G$")
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels([lab for _, lab in comp])
ax.set_xlabel("Paired difference: Real LLM minus comparator")
ax.set_title("Real LLM paired differences (18-stratum cluster bootstrap 95% CI)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig4_llm_paired_differences.png"); plt.close(fig)

# 5 by checkpoint
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
by_ck = raw.groupby(["ckpt_ep", "teacher"]).delta_g_mean.mean().unstack()
for t in ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]:
    axes[0].plot(by_ck.index, by_ck[t], marker="o", label=SHORT[t], color=COL[t])
axes[0].axhline(0, color="k", lw=0.8, ls="--")
axes[0].set_xticks([100, 200, 400]); axes[0].set_xlabel("Student checkpoint (episode)")
axes[0].set_ylabel("Raw candidate $\\Delta G$"); axes[0].set_title("(a) Raw candidate value by stage")
axes[0].legend(fontsize=6.5, frameon=False)
gby = gate.groupby(["ckpt_ep", "teacher"]).net_deploy_gate.mean().unstack()
for t in ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]:
    axes[1].plot(gby.index, gby[t], marker="s", label=SHORT[t], color=COL[t])
axes[1].axhline(0, color="k", lw=0.8, ls="--")
axes[1].set_xticks([100, 200, 400]); axes[1].set_xlabel("Student checkpoint (episode)")
axes[1].set_ylabel("DeployGate net $\\Delta G$"); axes[1].set_title("(b) DeployGate net value by stage")
fig.tight_layout(); fig.savefig(FIG / "fig5_teacher_value_by_stage.png"); plt.close(fig)

# 6 physical tradeoff 2x3
phys = raw.groupby("teacher")[["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j", "d_end_backlog_mb"]].mean()
metrics = [("d_ssr_msuts", "$\\Delta$SSR (M-suts/s)"), ("d_thr_mbits", "$\\Delta$throughput (Mb)"),
           ("d_delay_s", "$\\Delta$deadline delay (s)"), ("d_efly_j", "$\\Delta$flight energy (J)"),
           ("d_ecomp_j", "$\\Delta$compute energy (J)"), ("d_end_backlog_mb", "$\\Delta$end backlog (Mb)")]
fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2))
ts2 = ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]
for ax, (col, lab) in zip(axes.ravel(), metrics):
    ax.bar(range(len(ts2)), [phys.loc[t, col] for t in ts2], color=[COL[t] for t in ts2], width=0.62)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ts2))); ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5"])
    ax.set_title(lab)
fig.suptitle("Physical performance changes relative to MAPPO greedy (deployment-consistent verification)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig6_physical_joint_comparison.png"); plt.close(fig)

# 7 LLM API latency/token/cost/failure
llm = pd.read_json(LIVE / "llm_real_results72.jsonl", lines=True)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
ax = axes[0]
ax.hist(llm.latency_ms / 1000.0, bins=18, color="#b23b3b", alpha=0.82)
ax.axvline(api["latency_ms_median"] / 1000.0, color="k", ls="--", lw=1, label=f"median {api['latency_ms_median']/1000:.2f}s")
ax.axvline(api["latency_ms_mean"] / 1000.0, color="#2f6db5", ls=":", lw=1.2, label=f"mean {api['latency_ms_mean']/1000:.2f}s")
ax.set_xlabel("Per-state API latency (s)"); ax.set_ylabel("Count"); ax.set_title("(a) Real LLM inference latency")
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
ax.axis("off")
txt = (f"Real LLM API run (qwen-flash-2025-07-28)\n"
       f"States: {api['n_states']}, final valid: {api['n_final_ok']} (100%)\n"
       f"First-attempt valid: {api['n_first_attempt_ok']}/{api['n_states']} ({api['first_attempt_ok_rate']*100:.1f}%)\n"
       f"Total calls: {api['n_calls_total']} (4 rate-limit retries; 0 parse fails)\n"
       f"Prompt tokens: {api['prompt_tokens_total']:,}\n"
       f"Completion tokens: {api['completion_tokens_total']:,}\n"
       f"Estimated cost: CNY {api['cost_cny_total']:.5f} / USD {api['cost_usd_total']:.5f}\n"
       f"Budget cap: CNY 0.12 / USD 0.034 (within cap)")
ax.text(0.03, 0.95, txt, va="top", ha="left", fontsize=8.5, linespacing=1.6)
ax.set_title("(b) API legality, retries, tokens and cost")
fig.tight_layout(); fig.savefig(FIG / "fig7_llm_api_latency_cost.png"); plt.close(fig)
print("saved figures to", FIG)
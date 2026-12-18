#!/usr/bin/env python
"""v83 English research figures for Stage 1 diagnosis and T0-T7 structured teachers."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
V83 = ROOT / "reports" / "v83_2026-12-18"
S1 = V83 / "stage1"
C8 = V83 / "combined_all8"
FIG = V83 / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft",
            "real_llm", "t6_human_score", "t7_search_score"]
SHORT = {"mappo_greedy": "T0 Greedy", "mappo_sampled": "T1 Sampled", "random_legal": "T2 Random",
         "heuristic": "T3 Heuristic", "zone_soft": "T4 Zone soft", "real_llm": "T5 LLM UID",
         "t6_human_score": "T6 Human score", "t7_search_score": "T7 Search score"}
COL = {"mappo_greedy": "#8c8c8c", "mappo_sampled": "#7b6cd9", "random_legal": "#d98c5f",
       "heuristic": "#4f9d69", "zone_soft": "#2f6db5", "real_llm": "#b23b3b",
       "t6_human_score": "#6a3d9a", "t7_search_score": "#e6a817"}
raw = pd.read_csv(C8 / "cand_raw72_all8.csv")
gate = pd.read_csv(C8 / "gate72_all8.csv")
rs = pd.read_csv(C8 / "summary_raw_all8.csv").set_index("teacher").loc[TEACHERS]
gs = pd.read_csv(C8 / "summary_gates_all8.csv").set_index("teacher").loc[TEACHERS]
stats = json.loads((C8 / "stats_all8.json").read_text(encoding="utf-8"))

# ---- Fig 1: LLM feature percentile diagnostics ----
fs = pd.read_csv(S1 / "feature_rank_summary_by_teacher.csv").set_index("teacher")
feat_cols = ["backlog_pct", "urgency_pct", "closeness_pct", "eve_safety_pct", "ssr_proxy_pct", "jammer_safety_pct"]
feat_labels = ["Backlog", "Urgency", "Closeness", "Eve safety", "SSR proxy", "Jammer safety"]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
x = np.arange(len(feat_cols)); w = 0.11
show_t = ["mappo_greedy", "random_legal", "heuristic", "zone_soft", "real_llm"]
for j, t in enumerate(show_t):
    vals = [fs.loc[t, c] for c in feat_cols]
    ax.bar(x + (j - 3) * w, vals, width=w, label=SHORT[t], color=COL[t])
ax.axhline(0.5, color="k", ls="--", lw=0.9)
ax.set_xticks(x); ax.set_xticklabels(feat_labels, rotation=15, ha="right")
ax.set_ylabel("Mean percentile among 25 users (higher = more preferred)")
ax.set_ylim(0, 1.0)
ax.set_title("LLM direct-UID choices vs rule and structured-score teachers: observable feature profiles")
ax.legend(fontsize=6.4, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout(); fig.savefig(FIG / "fig1_llm_feature_profile.png"); plt.close(fig)

# ---- Fig 2: UID agreement + unique high states ----
ua = pd.read_csv(S1 / "uid_agreement_matrix.csv", index_col=0)
order6 = [t for t in TEACHERS if t in ua.index]
ua = ua.loc[order6, order6]
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
ax = axes[0]
im = ax.imshow(ua.values, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(len(order6))); ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4", "T5"][:len(order6)])
ax.set_yticks(range(len(order6))); ax.set_yticklabels(["T0", "T1", "T2", "T3", "T4", "T5"][:len(order6)])
for i in range(len(order6)):
    for j in range(len(order6)):
        ax.text(j, i, f"{ua.values[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if ua.values[i, j] < 0.55 else "black")
ax.set_title("(a) Per-UAV UID agreement")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax = axes[1]
uniq = json.loads((S1 / "unique_and_complementarity_summary.json").read_text(encoding="utf-8"))
labels = ["LLM unique\nhigh (>0)", "LLM better than\nbest other", "LLM lowers than\nbest other"]
counts = [uniq["n_llm_unique_high_gt0"], uniq["n_states_llm_minus_best_other_gt0"],
          72 - uniq["n_states_llm_minus_best_other_gt0"]]
colors = ["#4f9d69", "#2f6db5", "#b23b3b"]
ax.bar(range(3), counts, color=colors, width=0.55)
for i, c in enumerate(counts):
    ax.text(i, c + 1, str(c), ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Number of states (out of 72)")
ax.set_title("(b) Post-hoc complementarity diagnostic")
fig.tight_layout(); fig.savefig(FIG / "fig2_uid_agreement_and_complementarity.png"); plt.close(fig)

# ---- Fig 3: T0-T7 raw and gate ----
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
ax = axes[0]
means = [rs.loc[t, "mean_delta_g"] for t in TEACHERS]
se = [rs.loc[t, "std_across_states"] / np.sqrt(72) for t in TEACHERS]
ax.bar(range(len(TEACHERS)), means, yerr=se, capsize=2.5, color=[COL[t] for t in TEACHERS], width=0.64)
for i, m in enumerate(means):
    ax.text(i, m + 0.08, f"{m:.2f}", ha="center", fontsize=7)
ax.set_xticks(range(len(TEACHERS))); ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7"])
ax.set_ylabel("Raw $\\Delta G$ (mean over 3 CRN streams)")
ax.set_title("(a) Raw candidate quality")
ax = axes[1]
net = [gs.loc[t, "net_deploy_gate"] for t in TEACHERS]
ax.bar(range(len(TEACHERS)), net, color=[COL[t] for t in TEACHERS], width=0.64)
for i, m in enumerate(net):
    ax.text(i, m + 0.06, f"{m:.2f}", ha="center", fontsize=7)
ax.set_xticks(range(len(TEACHERS))); ax.set_xticklabels(["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7"])
ax.set_ylabel("DeployGate net $\\Delta G$ per request")
ax.set_title("(b) Realizable DeployGate net gain")
fig.tight_layout(); fig.savefig(FIG / "fig3_all8_raw_and_deploygate.png"); plt.close(fig)

# ---- Fig 4: by stage ----
by = raw.groupby(["ckpt_ep", "teacher"]).delta_g_mean.mean().unstack()
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for t in TEACHERS:
    ax.plot(by.index, by[t], marker="o", ms=4, label=SHORT[t], color=COL[t], lw=1.5)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xticks([100, 200, 400]); ax.set_xlabel("Student checkpoint (episode)")
ax.set_ylabel("Raw candidate $\\Delta G$")
ax.set_title("Raw teacher value by training stage")
ax.legend(fontsize=6.5, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig4_value_by_stage_all8.png"); plt.close(fig)

# ---- Fig 5: structured paired differences ----
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
comps = [("heuristic", "T3 Heuristic"), ("random_legal", "T2 Random"), ("zone_soft", "T4 Zone"),
         ("mappo_sampled", "T1 Sampled"), ("real_llm", "T5 LLM UID"), ("mappo_greedy", "T0 Greedy")]
for ax, kind, title in [(axes[0], "raw", "(a) Raw $\\Delta G$"), (axes[1], "gate_net", "(b) DeployGate net")]:
    y = np.arange(len(comps))
    for off, t, c in [(-0.15, "t7_search_score", "#e6a817"), (0.15, "t6_human_score", "#6a3d9a")]:
        means, lo, hi = [], [], []
        for b, _ in comps:
            key = f"{kind}_{t}_minus_{b}"
            v = stats[key]
            means.append(v["mean"]); lo.append(v["mean"] - v["ci95_low"]); hi.append(v["ci95_high"] - v["mean"])
        ax.errorbar(means, y + off, xerr=[lo, hi], fmt="o", capsize=2.5, color=c, label=SHORT[t])
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([lab for _, lab in comps])
    ax.set_xlabel("Structured score minus comparator")
    ax.set_title(title)
axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig5_structured_paired_differences.png"); plt.close(fig)

# ---- Fig 6: tune vs holdout robustness ----
sp = pd.read_csv(C8 / "summary_split_tune_holdout_all8.csv")
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
for ax, col, title in [(axes[0], "mean_raw", "(a) Raw $\\Delta G$"), (axes[1], "net_deploy_gate", "(b) DeployGate net")]:
    ts = ["heuristic", "zone_soft", "random_legal", "real_llm", "t6_human_score", "t7_search_score"]
    x = np.arange(len(ts)); w = 0.36
    for j, s in enumerate(["tune", "holdout"]):
        vals = [sp[(sp.teacher == t) & (sp.split == s)][col].iloc[0] for t in ts]
        ax.bar(x + (j - 0.5) * w, vals, width=w, label=s, color=("#5aa6d9" if s == "tune" else "#e6a817"))
    ax.set_xticks(x); ax.set_xticklabels(["T3", "T4", "T2", "T5", "T6", "T7"])
    ax.set_title(title); ax.legend(fontsize=7, frameon=False)
    ax.axhline(0, color="k", lw=0.7)
fig.suptitle("T7 search split diagnostic: tune scenes 93001/93003 vs held-out 93006/93008", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "fig6_tune_holdout_split.png"); plt.close(fig)

# ---- Fig 7: physical changes T0-T7 ----
phys = raw.groupby("teacher")[["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j", "d_end_backlog_mb"]].mean()
metrics = [("d_ssr_msuts", "$\\Delta$SSR (M-suts/s)"), ("d_thr_mbits", "$\\Delta$throughput (Mb)"),
           ("d_delay_s", "$\\Delta$deadline delay (s)"), ("d_efly_j", "$\\Delta$flight energy (J)"),
           ("d_ecomp_j", "$\\Delta$compute energy (J)"), ("d_end_backlog_mb", "$\\Delta$end backlog (Mb)")]
fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.4))
ts_show = ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm", "t6_human_score", "t7_search_score"]
for ax, (col, lab) in zip(axes.ravel(), metrics):
    ax.bar(range(len(ts_show)), [phys.loc[t, col] for t in ts_show], color=[COL[t] for t in ts_show], width=0.62)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ts_show))); ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5", "T6", "T7"], fontsize=7.5)
    ax.set_title(lab)
fig.suptitle("Physical changes relative to MAPPO greedy (deployment-consistent 3-pair verification)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig7_physical_profile_all8.png"); plt.close(fig)
print("saved", FIG)
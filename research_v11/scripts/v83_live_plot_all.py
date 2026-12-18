#!/usr/bin/env python
"""English research figures for v83-Live real T8 and independent confirmation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
C9 = LIVE / "combined_all9"
CONF = LIVE / "confirm"
FIG = LIVE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft",
            "real_llm", "t6_human_score", "t7_search_score", "t8_llm_score"]
SHORT = {"mappo_greedy": "T0 Greedy", "mappo_sampled": "T1 Sampled", "random_legal": "T2 Random",
         "heuristic": "T3 Heuristic", "zone_soft": "T4 Zone soft", "real_llm": "T5 LLM UID",
         "t6_human_score": "T6 Human score", "t7_search_score": "T7 Search score",
         "t8_llm_score": "T8 LLM score (real)"}
TICK = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
COL = {"mappo_greedy": "#8c8c8c", "mappo_sampled": "#7b6cd9", "random_legal": "#d98c5f",
       "heuristic": "#4f9d69", "zone_soft": "#2f6db5", "real_llm": "#b23b3b",
       "t6_human_score": "#6a3d9a", "t7_search_score": "#e6a817", "t8_llm_score": "#1f9e89"}

rs = pd.read_csv(C9 / "summary_raw_all9.csv").set_index("teacher").loc[TEACHERS]
gs = pd.read_csv(C9 / "summary_gates_all9.csv").set_index("teacher").loc[TEACHERS]
raw = pd.read_csv(C9 / "cand_raw72_all9_with_static.csv")
stats = json.loads((C9 / "stats_all9.json").read_text(encoding="utf-8"))
t8r = json.loads((LIVE / "t8_real_result.json").read_text(encoding="utf-8"))

# ---- Fig 1: T0-T8 raw and DeployGate ----
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
for ax, src, col, errcol, title, ylab in [
    (axes[0], rs, "mean_delta_g", "std_across_states", "(a) Raw candidate quality", "Raw $\\Delta G$ (mean over 3 CRN streams)"),
    (axes[1], gs, "net_deploy_gate", None, "(b) Realizable DeployGate net gain", "DeployGate net $\\Delta G$ per request")]:
    means = [src.loc[t, col] for t in TEACHERS]
    err = [src.loc[t, errcol] / np.sqrt(72) for t in TEACHERS] if errcol else None
    ax.bar(range(len(TEACHERS)), means, yerr=err, capsize=2.5, color=[COL[t] for t in TEACHERS], width=0.64)
    for i, m in enumerate(means):
        ax.text(i, m + (0.10 if m >= 0 else -0.24), f"{m:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(TEACHERS))); ax.set_xticklabels(TICK)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel(ylab); ax.set_title(title)
fig.tight_layout(); fig.savefig(FIG / "fig1_all9_raw_and_deploygate.png"); plt.close(fig)

# ---- Fig 2: T8 paired differences ----
comps = [("mappo_greedy", "T0 Greedy"), ("mappo_sampled", "T1 Sampled"), ("random_legal", "T2 Random"),
         ("heuristic", "T3 Heuristic"), ("zone_soft", "T4 Zone"), ("real_llm", "T5 LLM UID"),
         ("t6_human_score", "T6 Human score"), ("t7_search_score", "T7 Search score")]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
for ax, kind, title in [(axes[0], "raw", "(a) Raw $\\Delta G$"), (axes[1], "gate_net", "(b) DeployGate net")]:
    y = np.arange(len(comps))
    means, lo, hi = [], [], []
    for b, _ in comps:
        v = stats[f"{kind}_t8_llm_score_minus_{b}"]
        means.append(v["mean"]); lo.append(v["mean"] - v["ci95_low"]); hi.append(v["ci95_high"] - v["mean"])
    ax.errorbar(means, y, xerr=[lo, hi], fmt="o", capsize=3, color=COL["t8_llm_score"], lw=1.5)
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([lab for _, lab in comps])
    ax.set_xlabel("T8 minus comparator (95% paired cluster bootstrap CI)")
    ax.set_title(title)
fig.tight_layout(); fig.savefig(FIG / "fig2_t8_paired_differences.png"); plt.close(fig)

# ---- Fig 3: by stage ----
by_raw = pd.read_csv(C9 / "summary_raw_by_ckpt_all9.csv")
by_gate = pd.read_csv(C9 / "summary_gate_by_ckpt_all9.csv")
rcol = "mean_delta_g"
gcol = "net_deploy"
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
for ax, df, col, title, ylab in [
    (axes[0], by_raw, rcol, "(a) Raw teacher value by stage", "Raw candidate $\\Delta G$"),
    (axes[1], by_gate, gcol, "(b) DeployGate net by stage", "DeployGate net $\\Delta G$ per request")]:
    for t in TEACHERS:
        d = df[df.teacher == t].sort_values("ckpt_ep")
        if len(d):
            ax.plot(d["ckpt_ep"], d[col], marker="o", ms=4, label=SHORT[t], color=COL[t], lw=1.5)
    ax.set_xticks([100, 200, 400]); ax.set_xlabel("Student checkpoint (episode)")
    ax.axhline(0, color="k", lw=0.7, ls="--"); ax.set_ylabel(ylab); ax.set_title(title)
axes[0].legend(fontsize=6.2, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig3_t8_value_by_stage.png"); plt.close(fig)

# ---- Fig 4: tune vs holdout ----
sp = pd.read_csv(C9 / "summary_split_tune_holdout_all9.csv")
ts = ["mappo_sampled", "random_legal", "real_llm", "t6_human_score", "t7_search_score", "t8_llm_score"]
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
for ax, col, title in [(axes[0], "mean_raw", "(a) Raw $\\Delta G$"), (axes[1], "net_deploy_gate", "(b) DeployGate net")]:
    x = np.arange(len(ts)); w = 0.36
    for j, s in enumerate(["tune", "holdout"]):
        vals = [sp[(sp.teacher == t) & (sp.split == s)][col].iloc[0] for t in ts]
        ax.bar(x + (j - 0.5) * w, vals, width=w, label=s, color=("#5aa6d9" if s == "tune" else "#e6a817"))
    ax.set_xticks(x); ax.set_xticklabels(["T1", "T2", "T5", "T6", "T7", "T8"])
    ax.set_title(title); ax.legend(fontsize=7, frameon=False); ax.axhline(0, color="k", lw=0.7)
fig.suptitle("T7 search split diagnostic and T8 robustness: tune scenes 93001/93003 vs holdout 93006/93008", fontsize=9.3)
fig.tight_layout(); fig.savefig(FIG / "fig4_t8_tune_holdout_split.png"); plt.close(fig)

# ---- Fig 5: physical profile T0-T8 ----
phys = pd.read_csv(C9 / "summary_physical_all9.csv").set_index("teacher").loc[TEACHERS]
metrics = [("d_ssr_msuts", "$\\Delta$SSR (M-suts/s)"), ("d_thr_mbits", "$\\Delta$throughput (Mb)"),
           ("d_delay_s", "$\\Delta$deadline delay (s)"), ("d_ecomp_j", "$\\Delta$compute energy (J)"),
           ("d_end_backlog_mb", "$\\Delta$end backlog (Mb)"), ("d_efly_j", "$\\Delta$flight energy (J)")]
ts_show = ["mappo_sampled", "random_legal", "real_llm", "t6_human_score", "t7_search_score", "t8_llm_score"]
fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4))
for ax, (col, lab) in zip(axes.ravel(), metrics):
    ax.bar(range(len(ts_show)), [phys.loc[t, col] for t in ts_show], color=[COL[t] for t in ts_show], width=0.62)
    ax.set_xticks(range(len(ts_show))); ax.set_xticklabels(["T1", "T2", "T5", "T6", "T7", "T8"], fontsize=7)
    ax.set_title(lab); ax.axhline(0, color="k", lw=0.7)
fig.suptitle("Mean physical changes relative to T0 (MAPPO greedy), 72 development states", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig5_physical_profile_all9.png"); plt.close(fig)

# ---- Fig 6: feature selection percentile T6/T7/T8 ----
fs = pd.read_csv(C9 / "feature_rank_summary_t6_t7_t8.csv").set_index("teacher")
feat_cols = ["backlog_pct", "urgency_pct", "closeness_pct", "eve_safety_pct", "jammer_safety_pct",
             "ssr_proxy_pct", "in_zone_frac", "sea_frac"]
feat_labels = ["Backlog", "Urgency", "Closeness", "Eve safety", "Jammer safety", "SSR proxy", "In-zone", "Sea"]
fig, ax = plt.subplots(figsize=(8.2, 3.8))
x = np.arange(len(feat_cols)); w = 0.25
for j, t in enumerate(["t6_human_score", "t7_search_score", "t8_llm_score"]):
    vals = [fs.loc[t, c] for c in feat_cols]
    ax.bar(x + (j - 1) * w, vals, width=w, label=SHORT[t], color=COL[t])
ax.axhline(0.5, color="k", ls="--", lw=0.9)
ax.set_xticks(x); ax.set_xticklabels(feat_labels, rotation=15, ha="right")
ax.set_ylabel("Mean percentile among 25 users (higher = more preferred)")
ax.set_ylim(0, 1.0)
ax.set_title("Structured teachers T6/T7/T8: selected-user observable feature percentiles")
ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
fig.tight_layout(); fig.savefig(FIG / "fig6_feature_percentile_t6_t7_t8.png"); plt.close(fig)

# ---- Fig 7: T8 policy weights, rules audit, API cost ----
pol = t8r["policy"]
audit = json.loads((C9 / "t8_rule_activation_summary.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
wlab = ["backlog", "urgency", "closeness", "SSR proxy", "Eve safety", "Jammer safety", "unblocked", "sea", "zone", "battery"]
wval = [pol["weights"].get(k, 0.0) for k in
        ["backlog_norm", "urgency_norm", "closeness_norm", "ssr_proxy_norm", "eve_safety_norm",
         "jammer_safety_norm", "unblocked_norm", "sea_flag", "zone_bonus", "battery_norm"]]
axes[0].bar(range(len(wlab)), wval, color=COL["t8_llm_score"], width=0.64)
axes[0].set_xticks(range(len(wlab))); axes[0].set_xticklabels(wlab, rotation=30, ha="right", fontsize=7)
axes[0].set_ylabel("Frozen T8 weight"); axes[0].set_title("(a) Real LLM-generated scoring weights")
axes[1].bar([0, 1, 2], [audit["rule1_fires_states"], audit["rule2_fires_states"], audit["any_rule_active_states"]],
            color=["#5aa6d9", "#5aa6d9", "#1f9e89"], width=0.55)
for i, val in enumerate([audit["rule1_fires_states"], audit["rule2_fires_states"], audit["any_rule_active_states"]]):
    axes[1].text(i, val + 0.8, str(val), ha="center", fontsize=8)
axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["Rule 1\nsteps_left<=20", "Rule 2\njammer>0.75", "Any rule"], fontsize=7.5)
axes[1].set_ylabel("States (out of 72)"); axes[1].set_ylim(0, 80)
axes[1].set_title("(b) Dynamic-rule activation audit (dev states)")
fig.tight_layout(); fig.savefig(FIG / "fig7_t8_policy_and_rule_audit.png"); plt.close(fig)

# ---- Fig 8: confirmation if available ----
conf_raw_p = CONF / "confirm_cand_raw72.csv"
if conf_raw_p.exists():
    cr = pd.read_csv(conf_raw_p); cg = pd.read_csv(CONF / "confirm_gate72.csv")
    cs = pd.read_csv(CONF / "confirm_summary.csv"); cgs = pd.read_csv(CONF / "confirm_gate_summary.csv")
    ct = ["mappo_greedy", "mappo_sampled", "random_legal", "t6_human_score", "t7_search_score", "t8_llm_score"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, df, col, title, ylab in [
        (axes[0], cs.set_index("teacher"), "mean_delta_g", "(a) Confirmation raw $\\Delta G$", "Raw $\\Delta G$"),
        (axes[1], cgs.set_index("teacher"), "net_deploy_gate", "(b) Confirmation DeployGate net", "DeployGate net $\\Delta G$ per request")]:
        vals = [df.loc[t, col] if t in df.index else 0.0 for t in ct]
        ax.bar(range(len(ct)), vals, color=[COL[t] for t in ct], width=0.62)
        for i, m in enumerate(vals):
            ax.text(i, m + (0.08 if m >= 0 else -0.22), f"{m:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(ct))); ax.set_xticklabels(["T0", "T1", "T2", "T6", "T7", "T8"])
        ax.axhline(0, color="k", lw=0.7); ax.set_ylabel(ylab); ax.set_title(title)
    fig.tight_layout(); fig.savefig(FIG / "fig8_independent_confirmation.png"); plt.close(fig)
print("figures written", FIG)
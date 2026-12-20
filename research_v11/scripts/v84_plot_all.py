#!/usr/bin/env python
"""v84 English scientific figures (zero API)."""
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
V84 = ROOT / "reports" / "v84_2026-12-20"
FIG = V84 / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "figure.dpi": 200, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"t6_human_score": "#1f77b4", "t7_search_score": "#ff7f0e", "t8_llm_score": "#d62728",
       "p5_human_physics": "#2ca02c", "p6_search_physics": "#9467bd"}


def fig1():
    dev = pd.read_csv(LIVE / "combined_all9" / "summary_p10_corrected_dev.csv")
    con = pd.read_csv(LIVE / "confirm" / "confirm_p10_corrected.csv")
    keep = ["t6_human_score", "t7_search_score", "t8_llm_score", "real_llm"]
    labels = ["T6 human", "T7 search", "T8 LLM", "T5 LLM-UID"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, df, title in [(axes[0], dev, "Development (72 states)"), (axes[1], con, "Confirmation (72 states)")]:
        vals_old = [float(df[df.teacher == t].mean_within_state_stream_p10.iloc[0]) if len(df[df.teacher == t]) else np.nan for t in keep]
        vals_new = [float(df[df.teacher == t].cross_state_p10_linear.iloc[0]) if len(df[df.teacher == t]) else np.nan for t in keep]
        x = np.arange(len(keep)); w = 0.36
        ax.bar(x - w / 2, vals_old, w, color="#bbbbbb", label="old: mean within-state stream P10")
        ax.bar(x + w / 2, vals_new, w, color=["#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"], label="corrected: cross-state P10")
        ax.axhline(-1.0, color="k", ls="--", lw=1.0, label="tail guardrail -1.0")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15); ax.set_title(title)
        for xi, v in zip(x + w / 2, vals_new):
            if np.isfinite(v):
                ax.text(xi, v - (0.35 if v < 0 else -0.35), f"{v:.2f}", ha="center", va="top" if v < 0 else "bottom", fontsize=7)
    axes[0].set_ylabel("Cross-state P10 of delta-G")
    axes[1].legend(loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig1_v83_p10_correction.png"); plt.close(fig)


def fig2():
    pr = pd.read_csv(V84 / "stage2_ssr" / "ssr_proxy_vs_true_first_step_pairs.csv")
    fc = pd.read_csv(V84 / "stage2_ssr" / "v84_feature_vs_true_first_step_corr.csv")
    s = json.loads((V84 / "stage2_ssr" / "ssr_proxy_correlation_summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    ax = axes[0]
    rng = np.random.default_rng(0)
    ax.scatter(pr.ssr_proxy_mbps + rng.normal(0, 0.03, len(pr)), pr.true_ssr_first_step_msuts, s=3, alpha=0.18, color="#1f77b4", rasterized=True)
    ax.set_xlabel("v83 SSR proxy (Mbps, raw untruncated)"); ax.set_ylabel("True first-step semantic SSR (M-uts/s)")
    ax.set_title(f"Pairwise Spearman rho = {s['correlations'][0]['spearman']:.3f}")
    ax = axes[1]
    cats = ["All pairs", "Sea", "Land", "Jammed UAV", "Non-jammed UAV"]
    vals = [s["correlations"][0]["spearman"], s["correlations"][1]["spearman"], s["correlations"][2]["spearman"],
            s["correlations"][3]["spearman"], s["correlations"][4]["spearman"]]
    ax.bar(range(len(cats)), vals, color=["#7f7f7f", "#2ca02c", "#8c564b", "#d62728", "#1f77b4"])
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, rotation=20)
    ax.set_ylabel("Spearman correlation (proxy vs true SSR)"); ax.set_title("Proxy loses even more under jamming")
    ax = axes[2]
    order = fc.sort_values("within_state_uav_mean_spearman")
    cols = ["#d62728" if v < 0 else "#2ca02c" for v in order.within_state_uav_mean_spearman]
    ax.barh(range(len(order)), order.within_state_uav_mean_spearman, color=cols)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order.feature, fontsize=7)
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Within-state/UAV mean Spearman with true first-step SSR")
    ax.set_title("New physics-aware features")
    fig.tight_layout(); fig.savefig(FIG / "fig2_ssr_proxy_vs_physics_features.png"); plt.close(fig)


def fig3():
    au = pd.read_csv(V84 / "stage2_ssr" / "uid_audit_candidate_summary.csv")
    orc = json.loads((V84 / "stage2_ssr" / "uid_audit_summary.json").read_text(encoding="utf-8"))["oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    color_map = {"random_legal": "#7f7f7f", "random_legal_2": "#c7c7c7", "t6_human_score": "#1f77b4",
                 "t7_search_score": "#ff7f0e", "t8_llm_score": "#d62728", "proxy_only": "#8c564b",
                 "true_ssr_first_step": "#9467bd", "true_ssr_plus_backlog": "#e377c2",
                 "backlog_near": "#17becf", "true_ssr_plus_eve": "#bcbd22", "true_ssr_plus_proxy": "#2ca02c"}
    ax.axhspan(0, 0.15, xmin=0.0, xmax=1.0, color="#e8f5e9", alpha=0.55)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    for _, r in au.iterrows():
        ax.scatter(r.delta_g_mean, r.d_ssr_mean, s=75 + 9 * r.joint_positive_rate_stream * 10,
                   color=color_map.get(r.candidate, "#333333"), edgecolor="k", lw=0.4)
        ax.annotate(r.candidate.replace("true_ssr_plus_", "TSSR+").replace("true_ssr_", "TSSR_").replace("_score", ""),
                    (r.delta_g_mean, r.d_ssr_mean), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("H=10 mean delta-G (16 states, 2 CRN streams)")
    ax.set_ylabel("H=10 mean delta-SSR (M-uts/s)")
    ax.set_title("UID controllability audit: joint-improvement quadrant")
    ax = axes[1]
    x = np.arange(len(au)); ax.bar(x, au.joint_positive_rate_stream, color=[color_map.get(c, "#333") for c in au.candidate])
    ax.set_xticks(x); ax.set_xticklabels(au.candidate, rotation=38, ha="right", fontsize=7)
    ax.set_ylabel("Stream-level joint (dG>0 & dSSR>0) rate")
    ax.set_title(f"Oracle diagnostic: {orc['states_with_any_joint_positive_all_candidates']}/16 states have\nany joint-positive candidate ({orc['states_with_any_joint_positive_nonllm_candidates']}/16 non-LLM)")
    fig.tight_layout(); fig.savefig(FIG / "fig3_uid_controllability_audit.png"); plt.close(fig)


def fig4():
    conf = pd.read_csv(V84 / "stage3_gate" / "confirm_gate_loss_summary.csv")
    dev = pd.read_csv(V84 / "stage3_gate" / "dev_gate_loss_summary.csv")
    dec = json.loads((V84 / "stage3_gate" / "t8_vs_t6_gate_decomposition.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax = axes[0]
    teachers = ["t6_human_score", "t7_search_score", "t8_llm_score"]
    labels = ["T6 human", "T7 search", "T8 LLM"]
    x = np.arange(len(teachers)); w = 0.24
    for i, (metric, lab, col) in enumerate([("verify_mean_raw", "raw", "#4c72b0"), ("false_reject_opportunity_per_request", "false-reject opportunity loss", "#dd8452"),
                                            ("avoided_negative_loss_per_request", "avoided negative loss", "#55a868"), ("net_deploy_gate", "DeployGate net", "#c44e52")]):
        vals = [conf[conf.teacher == t][metric].iloc[0] for t in teachers]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Per-request delta-G"); ax.set_title("Confirmation: raw advantage vs DeployGate net")
    ax.legend(frameon=False, fontsize=7)
    d = dec["confirm"]
    txt = f"T8 - T6\nraw {d['raw_diff_t8_minus_t6']:+.3f}\nopportunity loss {d['opportunity_loss_diff_t8_minus_t6']:+.3f}\navoided loss {d['avoided_loss_diff_t8_minus_t6']:+.3f}\ngate {d['gate_diff_t8_minus_t6']:+.3f}"
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=7.5, bbox=dict(fc="white", ec="#cccccc"))
    ax = axes[1]
    x = np.arange(3)
    a1 = [conf[conf.teacher == t].frac_gate_ssr_positive_states.iloc[0] for t in teachers]
    a0 = [conf[conf.teacher == t].frac_gate_ssr_negative_states.iloc[0] for t in teachers]
    ax.bar(x - 0.18, a1, 0.36, label="true dSSR > 0 states", color="#55a868")
    ax.bar(x + 0.18, a0, 0.36, label="true dSSR <= 0 states", color="#dd8452")
    ax.axhline(0.5, color="k", ls=":", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_ylabel("DeployGate acceptance rate"); ax.set_title("Gate acceptance by realized SSR sign")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig4_gate_loss_decomposition.png"); plt.close(fig)


def fig5():
    rs = pd.read_csv(V84 / "controls_eval" / "controls_raw_summary.csv")
    gs = pd.read_csv(V84 / "controls_eval" / "controls_gate_summary.csv")
    pr = pd.read_csv(V84 / "controls_eval" / "controls_paired_diffs.csv")
    order = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics"]
    labels = ["T6 human\n(v83 feat)", "T7 search\n(v83 feat)", "T8 LLM\n(v83 feat)", "P5 human\n(physics)", "P6 search\n(physics)"]
    rs = rs.set_index("teacher").loc[order].reset_index(); gs = gs.set_index("teacher").loc[order].reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    ax = axes[0]
    x = np.arange(len(order)); w = 0.25
    ax.bar(x - w, rs.raw_mean, w, label="raw", color="#4c72b0")
    ax.bar(x, gs.net_deploy_gate, w, label="DeployGate", color="#55a868")
    ax.bar(x + w, gs.net_reward_security_gate, w, label="Reward-Security Gate", color="#c44e52")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("Per-request delta-G (development)")
    ax.set_title("Raw and gated teacher value (dev re-used)"); ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    sel = pr[(pr.b == "t6_human_score") & (pr.a.isin(["p5_human_physics", "p6_search_physics", "t8_llm_score"]))]
    comparisons = [("t8_llm_score", "T8 - T6"), ("p6_search_physics", "P6 - T6"), ("p5_human_physics", "P5 - T6")]
    y = np.arange(len(comparisons)); h = 0.24
    for i, (metric, col, lab) in enumerate([("raw", "#4c72b0", "raw"), ("deploy_gate", "#55a868", "DeployGate"), ("rs_gate", "#c44e52", "RS Gate")]):
        vals, lo, hi = [], [], []
        for a, _ in comparisons:
            sub = sel[(sel.a == a) & (sel.metric == metric)]
            vals.append(float(sub["mean"].iloc[0])); lo.append(float(sub["ci_lo"].iloc[0])); hi.append(float(sub["ci_hi"].iloc[0]))
        ax.barh(y + (i - 1) * h, vals, h, color=col, label=lab)
        ax.errorbar(vals, y + (i - 1) * h, xerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.axvline(0.25, color="#d62728", ls="--", lw=0.9, label="+0.25 target")
    ax.axvline(0, color="k", lw=0.7); ax.set_yticks(y); ax.set_yticklabels([b for _, b in comparisons])
    ax.set_xlabel("Paired difference in delta-G [95% CI]"); ax.set_title("Paired differences vs T6 (development)")
    ax.legend(frameon=False, fontsize=6.5); ax.invert_yaxis()
    ax = axes[2]
    ax.scatter(rs.d_ssr_msuts, gs.net_deploy_gate, s=70, c=[COL[t] for t in order], edgecolor="k", lw=0.4)
    for _, r in rs.iterrows():
        g = gs[gs.teacher == r.teacher].iloc[0]
        ax.annotate(r.teacher.split("_")[0].upper(), (r.d_ssr_msuts, g.net_deploy_gate), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.axvline(0, color="k", lw=0.7); ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("Raw delta-SSR vs greedy (M-uts/s)"); ax.set_ylabel("DeployGate net delta-G")
    ax.set_title("Reward vs realized SSR trade-off")
    fig.tight_layout(); fig.savefig(FIG / "fig5_controls_dev_raw_gate.png"); plt.close(fig)


def fig6():
    r = pd.read_csv(V84 / "controls_eval" / "controls_cand_raw72.csv")
    g = pd.read_csv(V84 / "controls_eval" / "controls_gates72.csv")
    m = g.merge(r[["state_idx", "teacher", "d_ssr_msuts"]], on=["state_idx", "teacher"])
    order = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics"]
    cols = [COL[t] for t in order]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharex=False)
    for t, c in zip(order, cols):
        d = m[m.teacher == t]
        axes[0].scatter(d.verification_mean_delta, d.deploy_gate_delta_h10, s=16, alpha=0.6, color=c, label=t.replace("_score", "").replace("_physics", " phys"))
        axes[1].scatter(d.d_ssr_msuts, d.deploy_gate_dssr_h10, s=16, alpha=0.6, color=c)
    lims = [min(m.verification_mean_delta.min(), m.deploy_gate_delta_h10.min()) - 0.5,
            max(m.verification_mean_delta.max(), m.deploy_gate_delta_h10.max()) + 0.5]
    axes[0].plot(lims, lims, "k--", lw=0.8); axes[0].set_xlim(lims); axes[0].set_ylim(lims)
    axes[0].set_xlabel("Independent verification delta-G (3-stream mean)"); axes[0].set_ylabel("DeployGate H=10 estimate delta-G")
    axes[0].set_title("Gate reward estimate vs realized reward"); axes[0].legend(frameon=False, fontsize=6.5)
    l2 = [-0.7, 0.7]
    axes[1].plot(l2, l2, "k--", lw=0.8); axes[1].axhline(-0.01, color="#d62728", ls=":", lw=1.0, label="RS guardrail -0.01")
    axes[1].axhline(0, color="k", lw=0.6); axes[1].set_xlim(l2); axes[1].set_ylim(l2)
    axes[1].set_xlabel("Realized raw delta-SSR (M-uts/s)"); axes[1].set_ylabel("Gate H=10 estimate delta-SSR")
    axes[1].set_title("Single-branch SSR estimate is not reliable"); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig6_gate_estimator_accuracy.png"); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print("saved", sorted(p.name for p in FIG.glob("*.png")))
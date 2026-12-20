#!/usr/bin/env python
"""v84-Live English scientific figures for README (zero API)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v84_live_2026-12-20"
FIG = LIVE / "figures"; FIG.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "reports" / "v84_2026-12-20"

def main():
    # Figure 1: DeployGate net gain comparison dev vs confirm
    dev_b = pd.read_csv(BASE / "controls_eval/controls_gate_summary.csv").rename(columns={"accept_deploy": "deploy_accept_rate"})
    dev_p = pd.read_csv(LIVE / "dev_eval/p7_dev_gate_summary.csv")
    dev = pd.concat([dev_b[["teacher", "net_deploy_gate", "deploy_accept_rate"]], dev_p[["teacher", "net_deploy_gate", "deploy_accept_rate"]]], ignore_index=True)
    conf = pd.read_csv(LIVE / "confirm/confirm_gate_summary.csv")[["teacher", "net_deploy_gate", "deploy_accept_rate"]]
    teachers = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics", "p7_llm_physics"]
    labels = ["T6\n(human)", "T7\n(search)", "T8\n(old LLM)", "P5\n(human phys.)", "P6\n(search phys.)", "P7\n(real LLM phys.)"]
    dv = [float(dev[dev.teacher == t].net_deploy_gate.iloc[0]) for t in teachers]
    cv = [float(conf[conf.teacher == t].net_deploy_gate.iloc[0]) for t in teachers]
    x = np.arange(len(teachers)); w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=180)
    b1 = ax.bar(x - w/2, dv, w, label="Development (72 cached states)", color="#4C78A8", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, cv, w, label="Independent confirmation (72 new states)", color="#F58518", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + (0.08 if h >= 0 else -0.28), f"{h:.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("DeployGate net reward gain per request", fontsize=11)
    ax.set_title("v84-Live P7 vs frozen teachers: DeployGate net gain (H=10, same protocol)", fontsize=12, pad=10)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.set_ylim(0, max(max(dv), max(cv)) + 0.65)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_p7_dev_confirm_gate.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: confirmation P7-P6 paired diffs by student run / scene + ablations
    conf_pairs = pd.read_csv(LIVE / "confirm/confirm_paired_diffs.csv")
    gate = pd.read_csv(LIVE / "confirm/confirm_gates72.csv")
    states = pd.DataFrame([json.loads(l) for l in (LIVE / "confirm/confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    meta = states[["state_idx", "train_seed", "scene_seed", "ckpt_ep"]]
    piv = gate.pivot_table(index="state_idx", columns="teacher", values="net_deploy_gate").reset_index().merge(meta, on="state_idx")
    piv["diff"] = piv["p7_llm_physics"] - piv["p6_search_physics"]
    by_run = piv.groupby("train_seed")["diff"].mean()
    by_scene = piv.groupby("scene_seed")["diff"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180, gridspec_kw={"width_ratios": [1, 2.1]})
    ax = axes[0]
    colors = ["#E45756", "#E45756", "#E45756"]
    ax.bar([f"seed {i}" for i in by_run.index], by_run.values, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", lw=0.8)
    for i, v in enumerate(by_run.values):
        ax.text(i, v - 0.08, f"{v:.2f}", ha="center", va="top", fontsize=9)
    ax.set_ylabel("P7 - P6 DeployGate net gain", fontsize=10)
    ax.set_title("(a) By student run (3 clusters)", fontsize=10.5)
    ax.set_ylim(min(by_run.values) - 0.35, 0.25); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax = axes[1]
    ax.bar([str(s) for s in by_scene.index], by_scene.values, color=["#4C78A8" if v > 0 else "#E45756" for v in by_scene.values], edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", lw=0.8)
    for i, v in enumerate(by_scene.values):
        ax.text(i, v + (0.10 if v >= 0 else -0.10), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_title("(b) By scene seed (8 clusters)", fontsize=10.5)
    ax.set_ylabel("P7 - P6 DeployGate net gain", fontsize=10)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    ax.set_ylim(min(by_scene.values) - 0.55, max(by_scene.values) + 0.55); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    fig.suptitle("v84-Live P7 vs P6: negative paired DeployGate difference on every student run", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_p7_minus_p6_confirm_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: P7 ablations dev vs confirm (raw and gate)
    dev_p = pd.read_csv(LIVE / "dev_eval/p7_dev_gate_summary.csv").set_index("teacher")
    dev_r = pd.read_csv(LIVE / "dev_eval/p7_dev_raw_summary.csv").set_index("teacher")
    con_p = pd.read_csv(LIVE / "confirm/confirm_gate_summary.csv").set_index("teacher")
    con_r = pd.read_csv(LIVE / "confirm/confirm_raw_summary.csv").set_index("teacher")
    ab = ["p7_llm_physics", "p7_no_interaction", "p7_no_rule", "p7_static"]
    abl = ["P7 full", "P7 no interaction", "P7 no rule", "P7 static"]
    x = np.arange(len(ab)); w = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    vals = [
        ("Dev raw", [dev_r.loc[t].raw_mean for t in ab], "#4C78A8"),
        ("Dev DeployGate", [dev_p.loc[t].net_deploy_gate for t in ab], "#72B7B2"),
        ("Confirm raw", [con_r.loc[t].raw_mean for t in ab], "#F58518"),
        ("Confirm DeployGate", [con_p.loc[t].net_deploy_gate for t in ab], "#E45756"),
    ]
    for i, (lab, v, c) in enumerate(vals):
        bars = ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=c, edgecolor="black", linewidth=0.4)
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x() + bar.get_width()/2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(abl, fontsize=9.5)
    ax.set_ylabel("Reward gain per request", fontsize=11)
    ax.set_title("v84-Live P7 low-cost ablations: interaction helps; rule rarely changes action", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.set_ylim(0, max(max(v[1]) for v in vals) + 0.55)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_p7_ablations.png", bbox_inches="tight")
    plt.close(fig)
    print("figures written", list(FIG.glob("fig*.png")))

if __name__ == "__main__":
    main()
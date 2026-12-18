#!/usr/bin/env python
"""Consolidated publication-style figures for v77-v80 results and v81 teacher/DeployGate audit."""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\LLM_MAPPO-main\research_v11"
V80 = os.path.join(ROOT, "reports", "v80_2026-12-17")
V81 = os.path.join(ROOT, "reports", "v81_2026-12-18")
OUT = os.path.join(V81, "figures")
os.makedirs(OUT, exist_ok=True)
COLORS = {"A": "#1f77b4", "FDecay": "#d62728", "DeployGate": "#2ca02c"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22,
                     "figure.dpi": 160, "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def roll(s, w):
    return pd.Series(s).rolling(w, min_periods=1).mean()


def load_train(arm, seed):
    fs = glob.glob(os.path.join(V80, "train_logs", f"{arm}_seed{seed}", "MAPPO_DDQN_*.csv"))
    return pd.read_csv(fs[0])


def ev(ss, mode):
    return pd.read_csv(os.path.join(V80, "stage_eval", f"fixed_eval_{ss}_{mode}_summary.csv"))


def panel_label(ax, s):
    ax.text(-0.10, 1.05, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for ax, xmax, ttl in [(axes[0], 2000, "Full training (ep1-2000)"), (axes[1], 1000, "Early window (ep1-1000)")]:
        for arm in ("A", "FDecay"):
            mat = []
            for seed in (0, 1, 2):
                d = load_train(arm, seed); d = d[d.episode <= xmax]
                y = roll(d.uav_episode_reward.to_numpy(float), 50)
                ax.plot(d.episode, y, color=COLORS[arm], alpha=0.22, lw=0.8)
                mat.append(y)
            m = np.vstack(mat); ep = d.episode.to_numpy(float)
            ax.plot(ep, m.mean(0), color=COLORS[arm], lw=2.0, label=f"{arm} mean")
            ax.fill_between(ep, m.min(0), m.max(0), color=COLORS[arm], alpha=0.13, label=f"{arm} min-max")
        for x in (200, 500):
            ax.axvline(x, color="gray", ls="--" if x == 200 else ":", lw=1)
        ax.set_xlabel("Training episode"); ax.set_ylabel("Online training reward (50-ep rolling)")
        ax.set_title(ttl); ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    panel_label(axes[0], "(a)"); panel_label(axes[1], "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig1_online_learning_multiseed.png")); plt.close(fig)


def fig2():
    fig = plt.figure(figsize=(11.2, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    ax = fig.add_subplot(gs[0, :2])
    for arm in ("A", "FDecay"):
        mat = []
        for seed in (0, 1, 2):
            d = ev("main", "greedy"); d = d[(d.arm == arm) & (d.train_seed == seed)].sort_values("ckpt")
            ax.plot(d.ckpt, d.reward, color=COLORS[arm], alpha=0.22, lw=0.8)
            mat.append(d.reward.to_numpy(float))
        m = np.vstack(mat)
        ax.plot(d.ckpt, m.mean(0), color=COLORS[arm], lw=2, marker="o", ms=3.5, label=arm)
        ax.fill_between(d.ckpt, m.min(0), m.max(0), color=COLORS[arm], alpha=0.12)
    ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Teacher-removed greedy reward")
    ax.set_title("Fixed greedy evaluation on 48 paired main scenes (3 training seeds)")
    ax.legend(fontsize=8)
    panel_label(ax, "(a)")
    ax2 = fig.add_subplot(gs[0, 2])
    d = ev("main", "greedy"); d = d[d.ckpt == 2000]
    a = d[d.arm == "A"].set_index("train_seed").reward
    f = d[d.arm == "FDecay"].set_index("train_seed").reward
    ax2.scatter(a, f, color=COLORS["FDecay"], s=55, zorder=3)
    for s in a.index:
        ax2.annotate(f"s{s}", (a.loc[s], f.loc[s]), textcoords="offset points", xytext=(4, 3), fontsize=8)
    lo = min(a.min(), f.min()); hi = max(a.max(), f.max()); pad = 0.1 * (hi - lo + 1)
    ax2.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="gray", lw=1)
    ax2.set_xlim(lo - pad, hi + pad); ax2.set_ylim(lo - pad, hi + pad)
    ax2.set_xlabel("A ep2000 reward"); ax2.set_ylabel("FDecay ep2000 reward")
    ax2.set_title("Paired by training seed"); panel_label(ax2, "(b)")

    ax3 = fig.add_subplot(gs[1, :])
    modes = [("greedy", "Greedy / det"), ("stochastic", "UE stoch / cont stoch"), ("mixed", "UE stoch / cont det")]
    x = np.arange(len(modes)); w = 0.20
    for k, arm in enumerate(("A", "FDecay")):
        for j, ss in enumerate(("main", "confirm")):
            vals = []
            for mode, _ in modes:
                d = ev(ss, mode); d = d[d.ckpt == 2000]
                vals.append(d[d.arm == arm].reward.mean())
            pos = x + (k * 2 + j - 1.5) * w
            ax3.bar(pos, vals, width=w, color=COLORS[arm], alpha=0.55 if j == 0 else 0.9,
                    hatch="" if j == 0 else "//", label=f"{arm} {ss}")
    ax3.set_xticks(x); ax3.set_xticklabels([m[1] for m in modes])
    ax3.set_ylabel("Ep2000 fixed-evaluation reward"); ax3.set_title("Action-head randomisation: UE and continuous heads (main vs confirm)")
    ax3.legend(fontsize=7.5, ncol=4); panel_label(ax3, "(c)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig2_fixed_eval_and_modes.png")); plt.close(fig)


def fig3():
    metrics = [("ssr", "SSR (M-suts/s)"), ("thr", "Throughput (Mb)"), ("compl", "Completion ratio"),
               ("delay", "Deadline delay (s)"), ("soj", "Task sojourn (s)"), ("efly", "Flight energy (J)"),
               ("ecomp", "Compute energy (J)"), ("jain", "Jain fairness"), ("p95_user_wait_steps", "P95 user wait (slots)"),
               ("user_ssr_mean", "User-level SSR"), ("user_ssr_p10", "User SSR P10"), ("max_unserved_steps", "Longest unserved (steps)")]
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 7.6))
    for ax, (m, lab) in zip(axes.flat, metrics):
        d = ev("main", "greedy"); d = d[d.ckpt == 2000]
        a = d[d.arm == "A"].set_index("train_seed")[m]; f = d[d.arm == "FDecay"].set_index("train_seed")[m]
        diffs = (f - a).dropna().to_numpy(float)
        ax.bar(0, diffs.mean(), width=0.5, color=COLORS["FDecay"], alpha=0.45)
        ax.scatter(np.linspace(-0.1, 0.1, len(diffs)), diffs, color="black", s=16, zorder=3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks([0]); ax.set_xticklabels([lab], fontsize=8)
        ax.set_title("FDecay - A (3 seeds)", fontsize=8.5)
    fig.suptitle("v80 ep2000 greedy main48: paired physical / fairness differences (bars=mean, dots=seeds)", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig3_physical_tradeoffs.png"), bbox_inches="tight"); plt.close(fig)


def fig4():
    ts = pd.read_csv(os.path.join(V80, "train_summary_multiseed.csv"))
    thr = pd.read_csv(os.path.join(V80, "threshold_steps_multiseed.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8))
    x = np.arange(3); w = 0.35
    ax = axes[0, 0]
    for i, arm in enumerate(("A", "FDecay")):
        v = ts[ts.arm == arm].set_index("train_seed").loc[[0, 1, 2], "online_auc_1_500"].to_numpy()
        ax.bar(x + (i - 0.5) * w, v, width=w, color=COLORS[arm], alpha=0.8, label=arm)
    ax.set_xticks(x); ax.set_xticklabels(["seed 0", "seed 1", "seed 2"]); ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("Online reward AUC (ep1-500)"); ax.set_title("(a) Early online sample efficiency"); ax.legend(fontsize=8)
    ax = axes[0, 1]
    for i, arm in enumerate(("A", "FDecay")):
        v = ts[ts.arm == arm].set_index("train_seed").loc[[0, 1, 2], "extra_sim_steps"].to_numpy() / 1000.0
        ax.bar(x + (i - 0.5) * w, v, width=w, color=COLORS[arm], alpha=0.8, label=arm)
    ax.set_xticks(x); ax.set_xticklabels(["seed 0", "seed 1", "seed 2"])
    ax.set_ylabel("Extra counterfactual sim steps (k)"); ax.set_title("(b) Full-history teacher simulation cost"); ax.legend(fontsize=8)
    ax = axes[1, 0]
    for i, arm in enumerate(("A", "FDecay")):
        v = ts[ts.arm == arm].set_index("train_seed").loc[[0, 1, 2], "wall_min"].to_numpy()
        ax.bar(x + (i - 0.5) * w, v, width=w, color=COLORS[arm], alpha=0.8, label=arm)
    ax.set_xticks(x); ax.set_xticklabels(["seed 0", "seed 1", "seed 2"])
    ax.set_ylabel("Wall-clock time (min)"); ax.set_title("(c) End-to-end wall-clock cost"); ax.legend(fontsize=8)
    ax = axes[1, 1]
    for i, arm in enumerate(("A", "FDecay")):
        v = thr[(thr.arm == arm) & (thr.threshold == 0)].set_index("train_seed").loc[[0, 1, 2], "real_interaction_steps"].to_numpy() / 80.0
        ax.bar(x + (i - 0.5) * w, v, width=w, color=COLORS[arm], alpha=0.8, label=f"{arm} (reward=0)")
    ax.set_xticks(x); ax.set_xticklabels(["seed 0", "seed 1", "seed 2"])
    ax.set_ylabel("Episode reaching sustained threshold"); ax.set_title("(d) Online interaction steps to reward>=0"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig4_cost_efficiency.png")); plt.close(fig)


def fig5():
    t80 = pd.read_csv(os.path.join(V80, "teacher_audit", "teacher_audit_raw.csv"))
    t81 = pd.read_csv(os.path.join(V81, "stage2", "stage2_teacher_raw.csv"))
    order = ["zone_soft", "heuristic", "random_legal", "mappo_sampled", "mappo_greedy"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    ax = axes[0]
    g = t80.groupby("teacher").agg(pos=("positive_delta", "mean"), delta=("delta_disc", "mean")).reindex(["zone_soft", "heuristic", "random_legal"])
    ax.bar(np.arange(3) - 0.18, g.pos, width=0.35, color="#2ca02c", alpha=0.8, label="positive rate")
    ax.set_ylim(0, 1); ax.set_xticks(np.arange(3)); ax.set_xticklabels(["zone_soft", "heuristic", "random_legal"], rotation=15)
    ax.set_title("v80 audit (18 states): sign of original gate"); ax.legend(fontsize=7)
    ax = axes[1]
    # summary file provides robust aggregates
    so = pd.read_csv(os.path.join(V81, "stage2", "stage2_summary_overall.csv")).set_index("teacher")
    ax.bar(np.arange(len(order)) - 0.18, [so.loc[t, "net_gain_original_gate_deploy_metric_mean"] for t in order], width=0.35, color="#1f77b4", alpha=0.8, label="orig gate")
    ax.bar(np.arange(len(order)) + 0.18, [so.loc[t, "net_gain_deploy_gate_deploy_metric_mean"] for t in order], width=0.35, color="#ff7f0e", alpha=0.8, label="deploy-consistent gate")
    ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(order, rotation=20, ha="right"); ax.set_ylabel("Net ΔG per request (deploy metric)")
    ax.set_title("v81 audit (288 states): gate objective alignment"); ax.legend(fontsize=7)
    ax = axes[2]
    seeds = [0, 1, 2]
    orig = [so.loc["zone_soft", "net_gain_original_gate_deploy_metric_mean"]] * 3
    sb = pd.read_csv(os.path.join(V81, "stage2", "stage2_summary_by_seed.csv")); sb = sb[sb.teacher == "zone_soft"].set_index("train_seed").loc[seeds]
    ax.bar(np.arange(3) - 0.18, sb["net_gain_original_gate_deploy_metric_mean"], width=0.35, color="#1f77b4", alpha=0.8, label="orig gate")
    ax.bar(np.arange(3) + 0.18, sb["net_gain_deploy_gate_deploy_metric_mean"], width=0.35, color="#ff7f0e", alpha=0.8, label="deploy-consistent")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"seed {s}" for s in seeds]); ax.set_title("zone_soft: 3/3 seeds improve"); ax.legend(fontsize=7)
    for a_ in axes: panel_label(a_, "")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig5_teacher_gate_audit.png")); plt.close(fig)


def fig6():
    p = os.path.join(V81, "deploygate_eval", "raw_eval_main_greedy_screen.csv")
    if not os.path.exists(p):
        return
    dg = pd.read_csv(p); dg["arm"] = "DeployGate"
    v80 = pd.read_csv(os.path.join(V80, "stage_eval", "raw_eval_main_greedy.csv"))
    v80 = v80[v80.arm.isin(["A", "FDecay"]) & (v80.ckpt <= 500)]
    allr = pd.concat([v80, dg], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1))
    ax = axes[0]
    for arm in ("A", "FDecay", "DeployGate"):
        g = allr[allr.arm == arm].groupby(["train_seed", "ckpt"]).reward.mean().reset_index()
        mat = []
        for sd in (0, 1, 2):
            gs = g[g.train_seed == sd].sort_values("ckpt")
            ax.plot(gs.ckpt, gs.reward, color=COLORS[arm], alpha=0.22, lw=0.8)
            mat.append(gs.reward.to_numpy(float))
        m = np.vstack(mat); ck = gs.ckpt.to_numpy()
        ax.plot(ck, m.mean(0), color=COLORS[arm], lw=2, marker="o", ms=4, label=arm)
        ax.fill_between(ck, m.min(0), m.max(0), color=COLORS[arm], alpha=0.12)
    ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Teacher-removed greedy reward (main48)")
    ax.set_title("v81 DeployGate phase-4 screen (ep100-500)"); ax.legend(fontsize=8)
    panel_label(ax, "(a)")
    ax = axes[1]
    so = pd.read_csv(os.path.join(V81, "stage2", "stage2_summary_by_seed.csv")); so = so[so.teacher == "zone_soft"]
    ax.bar(np.arange(3) - 0.18, so["net_gain_original_gate_deploy_metric_mean"], width=0.35, color="#1f77b4", alpha=0.8, label="original gate")
    ax.bar(np.arange(3) + 0.18, so["net_gain_deploy_gate_deploy_metric_mean"], width=0.35, color="#ff7f0e", alpha=0.8, label="deploy-consistent")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"seed {s}" for s in (0, 1, 2)])
    ax.set_ylabel("Net ΔG per request"); ax.set_title("Teacher audit: deploy alignment gain by seed"); ax.legend(fontsize=8)
    panel_label(ax, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "paper_fig6_v81_deploygate_screen.png")); plt.close(fig)


def summary_tables():
    # compact paper table for v80 final greedy at ep2000
    rows = []
    for ss in ("main", "confirm"):
        for mode in ("greedy", "stochastic", "mixed"):
            d = ev(ss, mode); d = d[d.ckpt == 2000]
            for arm in ("A", "FDecay"):
                x = d[d.arm == arm]
                rows.append({"seedset": ss, "mode": mode, "arm": arm, "n_seeds": len(x),
                             "reward_mean": x.reward.mean(), "reward_sd": x.reward.std(ddof=1),
                             "ssr_mean": x.ssr.mean(), "thr_mean": x.thr.mean(), "delay_mean": x.delay.mean(),
                             "compl_mean": x.compl.mean(), "efly_mean": x.efly.mean(), "ecomp_mean": x.ecomp.mean()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "paper_table_v80_final_metrics.csv"), index=False)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); summary_tables()
    print("wrote paper figures to", OUT)
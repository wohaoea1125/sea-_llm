#!/usr/bin/env python
"""v79 analysis: long-horizon learning & teacher withdrawal.

Outputs under reports/v79_2026-12-16/:
  train_logs/            raw v79 logs + combined 1..2000 CSVs
  train_summary.csv      reward / metric window means
  train_auc_summary.csv  training-reward AUC (mean) for 1-200/500/1000/2000
  threshold_steps.csv    sustained online-reward thresholds and fixed-eval thresholds
  train_last200_summary.csv
  cost_summary.csv       env steps, extra counterfactual steps, wall time
  stage1_diag/           factorial D/E/F (+A/B/C from v78) and F temperature summaries
  stage2_eval/           eval AUC summary, final comparisons
  figures/               English scientific figures (PNG, 250 dpi)
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v79_2026-12-16"
FIG = REP / "figures"
ARMS = ["A", "F", "FOff", "FDecay", "D", "C"]
CORE = ["A", "F", "FOff", "FDecay"]
COLORS = {"A": "#333333", "F": "#1f77b4", "FOff": "#2ca02c", "FDecay": "#d62728",
          "D": "#9467bd", "C": "#ff7f0e"}
SRC_RUN = {"A": "v77_A_seed0", "F": "v78_F_seed0", "FOff": "v78_F_seed0",
           "FDecay": "v78_F_seed0", "D": "v78_D_seed0", "C": "v77_C_seed0"}
WINDOWS = [("1-200", 1, 200), ("201-500", 201, 500), ("501-1000", 501, 1000),
           ("1001-1500", 1001, 1500), ("1501-2000", 1501, 2000),
           ("1-500", 1, 500), ("1-1000", 1, 1000), ("1-2000", 1, 2000),
           ("1801-2000", 1801, 2000), ("1901-2000", 1901, 2000)]
PHYS_COLS = ["avg_ssr_msuts_per_s", "total_episode_throughput_mbits", "avg_episode_delay",
             "avg_completed_task_sojourn_s", "episode_task_completion_fraction",
             "total_flight_energy_joules", "avg_episode_similarity",
             "end_backlog_mbits", "episode_served_over_arrived", "avg_task_time_cost_s"]
COMP_COLS = ["avg_delay_reward", "avg_throughput_reward", "avg_semantic_penalty",
             "avg_security_reward", "avg_backlog_penalty", "avg_completion_reward",
             "avg_processed_reward", "avg_completion_deficit_penalty",
             "avg_duplicate_penalty", "avg_small_task_penalty"]


def _first_csv(pattern: str):
    fs = glob.glob(str(ROOT / pattern))
    return fs[0] if fs else None


def load_arm_train(arm: str) -> pd.DataFrame:
    run_dir = ROOT / "runs" / f"v79_{arm}_seed0"
    v79_path = _first_csv(f"runs/v79_{arm}_seed0/MAPPO_DDQN_LLM_*.csv")
    v79 = pd.read_csv(v79_path) if v79_path else pd.DataFrame()
    src_path = _first_csv(f"runs/{SRC_RUN[arm]}/MAPPO_DDQN_LLM_*.csv")
    src = pd.read_csv(src_path) if src_path else pd.DataFrame()
    if len(src):
        src = src[src["episode"] <= 200].copy()
    df = pd.concat([src, v79], ignore_index=True, sort=False)
    if len(df):
        df = df.sort_values("episode").drop_duplicates("episode", keep="last").reset_index(drop=True)
    df["arm"] = arm
    return df


def collect_logs():
    (REP / "train_logs").mkdir(parents=True, exist_ok=True)
    (REP / "configs").mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        run = ROOT / "runs" / f"v79_{arm}_seed0"
        train = load_arm_train(arm)
        train.to_csv(REP / "train_logs" / f"train_{arm}_combined.csv", index=False)
        for pref, tag in (("MAPPO_DDQN_LLM_*.csv", "train_v79"),
                          ("diag_ppo_LLM_*.csv", "diag_ppo"),
                          ("llm_diag_LLM_*.csv", "llm_diag"),
                          ("selective_diag_*.csv", "selective_diag")):
            f = glob.glob(str(run / pref))
            if f:
                shutil.copy2(f[0], REP / "train_logs" / f"{tag}_{arm}.csv")
        g = run / "grad_diag_long.csv"
        if g.exists():
            shutil.copy2(g, REP / "train_logs" / f"grad_diag_long_{arm}.csv")
        for cfg in ("v79_config.json", "resolved_runner.yaml"):
            if (run / cfg).exists():
                shutil.copy2(run / cfg, REP / "configs" / f"{arm}_{cfg}")
        train.to_csv(REP / "train_logs" / f"train_{arm}_combined.csv", index=False)
    return {a: load_arm_train(a) for a in ARMS}


def training_summaries(trains):
    rows, auc_rows, last_rows = [], [], []
    for arm in ARMS:
        df = trains[arm]
        for name, a, b in WINDOWS:
            x = df[(df.episode >= a) & (df.episode <= b)]
            if x.empty:
                continue
            r = {"arm": arm, "window": name, "ep_start": a, "ep_end": b, "n": len(x)}
            for c in ["uav_episode_reward"] + PHYS_COLS + COMP_COLS:
                if c in x.columns:
                    r[c] = float(x[c].mean())
            rows.append(r)
        x = df.tail(200)
        if len(x):
            lr = {"arm": arm, "n": len(x), "ep_start": int(x.episode.iloc[0]),
                  "ep_end": int(x.episode.iloc[-1])}
            for c in ["uav_episode_reward"] + PHYS_COLS + COMP_COLS:
                if c in x.columns:
                    lr[c] = float(x[c].mean())
            last_rows.append(lr)
        for a, b in [(1, 200), (1, 500), (1, 1000), (1, 2000), (201, 500),
                     (201, 1000), (201, 2000)]:
            x = df[(df.episode >= a) & (df.episode <= b)]
            if len(x):
                auc_rows.append({"arm": arm, "window": f"{a}-{b}", "ep_start": a,
                                 "ep_end": b, "n": len(x),
                                 "train_reward_auc_mean": float(x["uav_episode_reward"].mean()),
                                 "train_reward_last": float(x["uav_episode_reward"].iloc[-1]),
                                 "steps": int(len(x) * 80)})
    pd.DataFrame(rows).to_csv(REP / "train_summary.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(REP / "train_auc_summary.csv", index=False)
    if last_rows:
        pd.DataFrame(last_rows).to_csv(REP / "train_last200_summary.csv", index=False)


def _extra_sim_cum(arm: str) -> float:
    f = _first_csv(f"runs/v79_{arm}_seed0/selective_diag_*.csv")
    if not f:
        return 0.0
    d = pd.read_csv(f)
    if "extra_sim_steps_cum" in d.columns and len(d):
        return float(d["extra_sim_steps_cum"].iloc[-1])
    return float(d["extra_sim_steps"].fillna(0).sum()) if "extra_sim_steps" in d else 0.0


def _wall_min(arm: str):
    p = ROOT / "runs" / f"_v79_{arm}.out"
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = re.findall(r"training completed in ([0-9.]+) min", txt)
        if m:
            return float(m[-1])
    f = _first_csv(f"runs/v79_{arm}_seed0/selective_diag_*.csv")
    if f:
        d = pd.read_csv(f)
        if "wall_clock_time_s" in d.columns:
            return float(d["wall_clock_time_s"].sum()) / 60.0
    return float("nan")


def threshold_analysis(trains):
    rows = []
    for arm in ARMS:
        df = trains[arm]
        if df.empty:
            continue
        r = df.set_index("episode")["uav_episode_reward"]
        for th in [-90, -70, -50, 0, 50, 100]:
            roll10 = r.rolling(10).mean()
            found = None
            for e in range(20, 2000 - 10 + 1):
                if e not in roll10.index or e + 10 not in roll10.index:
                    continue
                if roll10.loc[e] >= th and r.loc[e + 1:e + 10].mean() >= th:
                    found = e
                    break
            rows.append({"arm": arm, "criterion": "online_reward_sustained",
                         "threshold": th, "episode": found if found is not None else -1,
                         "steps": (found * 80) if found is not None else -1,
                         "steps_with_extra": int(found * 80 + _extra_sim_cum(arm)) if found is not None else -1})
    # fixed-eval greedy thresholds (main seed set)
    sp = REP / "stage2_eval" / "fixed_eval_main_greedy_summary.csv"
    if sp.exists():
        sd = pd.read_csv(sp)
        for arm in ARMS:
            d = sd[sd.arm == arm].sort_values("checkpoint_episode")
            if d.empty:
                continue
            for th in [-300, -250, -200, -150, -100, -50, 0]:
                hit = d[d["reward"] >= th]
                ep = int(hit["checkpoint_episode"].iloc[0]) if len(hit) else -1
                rows.append({"arm": arm, "criterion": "fixed_eval_greedy",
                             "threshold": th, "episode": ep,
                             "steps": ep * 80 if ep > 0 else -1,
                             "steps_with_extra": -1})
    pd.DataFrame(rows).to_csv(REP / "threshold_steps.csv", index=False)


def cost_summary(trains):
    rows = []
    for arm in ARMS:
        extra = _extra_sim_cum(arm)
        wall = _wall_min(arm)
        base = 2000 * 80
        rows.append({"arm": arm, "episodes": 2000, "steps_per_episode": 80,
                     "base_env_steps": base, "extra_counterfactual_sim_steps": extra,
                     "total_env_simulation_steps": base + extra,
                     "extra_overhead_frac": extra / base,
                     "v79_continuation_wall_minutes": wall,
                     "wall_time_source": "_v79_{arm}.out [END] line"})
    pd.DataFrame(rows).to_csv(REP / "cost_summary.csv", index=False)


def grad_diagnostics():
    out = {}
    for arm in ARMS:
        p = ROOT / "runs" / f"v79_{arm}_seed0" / "grad_diag_long.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        if not len(g):
            continue
        g["arm"] = arm
        active = g["gn_sel"] > 0
        g["ue_grad_ratio"] = np.where(active, g["gn_sel_ue_enc"] / g["gn_ppo_ue_enc"].clip(lower=1e-12), np.nan)
        # Since distillation grad support is exactly ue_enc (gn_sel == gn_sel_ue_enc and
        # cont/base sel norms are exactly 0), the global cosine equals
        # cos_ue * (||g_ppo_ue|| / ||g_ppo||); recover local UE cosine exactly.
        g["ue_cosine"] = np.where(active, g["cosine"] * g["gn_ppo"] / g["gn_ppo_ue_enc"].clip(lower=1e-12), np.nan)
        out[arm] = g
        g.to_csv(REP / "train_logs" / f"grad_diag_derived_{arm}.csv", index=False)
    if out:
        allg = pd.concat(out.values(), ignore_index=True)
        allg.to_csv(REP / "grad_diag_long_all_arms.csv", index=False)
    return out


def stage1_analysis():
    rep = REP / "stage1_diag"
    rep.mkdir(parents=True, exist_ok=True)
    fs_v78 = ROOT / "reports" / "v78_2026-12-16" / "stage1_diag"
    files = []
    pv78 = fs_v78 / "factorial_4combo_48seeds.csv"
    if pv78.exists():
        d = pd.read_csv(pv78)
        d["source"] = "v78_reuse"
        files.append(d)
    pv79 = rep / "factorial_DEF_4combo_48seeds.csv"
    if pv79.exists():
        d = pd.read_csv(pv79)
        d["source"] = "v79_new"
        files.append(d)
    if files:
        allf = pd.concat(files, ignore_index=True)
        allf["combo"] = allf.apply(lambda r: ("argmax" if r.disc_mode == "argmax" else f"sampT{int(r.disc_temp*100)}")
                                   + "_" + r.cont_mode, axis=1)
        allf.to_csv(rep / "factorial_all_arms_4combo_48seeds.csv", index=False)
        summ = allf.groupby(["arm", "ckpt", "combo"]).agg(
            n=("reward", "size"), reward_mean=("reward", "mean"),
            reward_se=("reward", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            ssr=("ssr", "mean"), thr=("thr", "mean"), compl=("compl", "mean"),
            soj=("soj", "mean"), efly=("efly", "mean"), delay=("delay", "mean"),
            sim=("sim", "mean"), end_backlog=("end_backlog", "mean"),
            ent_norm=("ent_norm", "mean"), top1=("top1", "mean"),
            margin=("margin", "mean"), chosen_argmax_frac=("chosen_argmax_frac", "mean"),
            unserved_frac=("unserved_frac", "mean")).reset_index()
        summ.to_csv(rep / "factorial_all_summary.csv", index=False)
        # paired diffs vs A per arm/ckpt/combo
        rows = []
        for (ck, combo), g in allf.groupby(["ckpt", "combo"]):
            da = g[g.arm == "A"].set_index("reset_seed")["reward"]
            if da.empty:
                continue
            for arm in sorted(set(g.arm) - {"A"}):
                db = g[g.arm == arm].set_index("reset_seed")["reward"]
                m = pd.DataFrame({"a": da, "b": db}).dropna()
                if len(m) == 0:
                    continue
                diff = m["b"] - m["a"]
                rows.append({"arm": arm, "vs": "A", "ckpt": ck, "combo": combo, "n": len(diff),
                             "d_reward": float(diff.mean()),
                             "se": float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else np.nan,
                             "t": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
                             if len(diff) > 1 and diff.std(ddof=1) > 0 else np.nan})
        pd.DataFrame(rows).to_csv(rep / "factorial_paired_vs_A.csv", index=False)
    # F temperature summaries
    trows = []
    for tag, fn in [("search", "F_temp_search_20seeds.csv"), ("confirm", "F_temp_confirm_40seeds.csv")]:
        p = rep / fn
        if not p.exists():
            p = ROOT / "reports" / "v78_2026-12-16" / "stage1_diag" / ("temp_search_20seeds.csv" if tag == "search" else "temp_confirm_40seeds.csv")
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d.arm == "F"] if "arm" in d.columns else d
        d["temp_label"] = d.apply(lambda r: "argmax" if r.disc_mode == "argmax" else f"{float(r.disc_temp):g}", axis=1)
        g = d.groupby(["temp_label", "ckpt"]).agg(
            n=("reward", "size"), reward_mean=("reward", "mean"),
            reward_se=("reward", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
            ssr=("ssr", "mean"), thr=("thr", "mean"), compl=("compl", "mean"),
            soj=("soj", "mean"), efly=("efly", "mean"), end_backlog=("end_backlog", "mean"),
            ent_norm=("ent_norm", "mean"), top1=("top1", "mean"), margin=("margin", "mean"),
            chosen_argmax_frac=("chosen_argmax_frac", "mean"),
            unserved_frac=("unserved_frac", "mean")).reset_index()
        g["seed_set"] = tag
        trows.append(g)
    if trows:
        pd.concat(trows, ignore_index=True).to_csv(rep / "F_temperature_summary.csv", index=False)


def eval_analysis():
    rep = REP / "stage2_eval"
    summ = []
    for f in sorted(glob.glob(str(rep / "fixed_eval_*_summary.csv"))):
        d = pd.read_csv(f)
        summ.append(d)
    if summ:
        alls = pd.concat(summ, ignore_index=True).sort_values(
            ["seedset", "mode", "arm", "checkpoint_episode"])
        alls.to_csv(rep / "fixed_eval_all_summary.csv", index=False)
    # eval AUC per seed over available checkpoints
    rows = []
    for ss in ["main", "confirm"]:
        for mode in ["greedy", "stochastic", "mixed_stoch_det"]:
            for arm in ARMS:
                fs = sorted(glob.glob(str(rep / f"evalseeds_{ss}_{mode}_{arm}_ep*.csv")))
                if not fs:
                    continue
                parts = []
                for f in fs:
                    d = pd.read_csv(f)
                    d["ep"] = int(Path(f).stem.rsplit("ep", 1)[-1])
                    parts.append(d[["reset_seed", "ep", "reward"]])
                dd = pd.concat(parts, ignore_index=True)
                per = dd.groupby("reset_seed")["reward"].mean()
                rows.append({"seedset": ss, "mode": mode, "arm": arm,
                             "n_checkpoints": dd["ep"].nunique(),
                             "checkpoints": ",".join(map(str, sorted(dd.ep.unique()))),
                             "n_seeds": len(per),
                             "eval_reward_auc_mean": float(per.mean()),
                             "eval_reward_auc_se": float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else np.nan})
    if rows:
        pd.DataFrame(rows).to_csv(rep / "fixed_eval_auc_summary.csv", index=False)


# ----------------------------- plotting -------------------------------------
def _roll(s, w):
    return pd.Series(s).rolling(w, min_periods=max(2, w // 3)).mean()


def plot_train_reward(trains):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 50
    # A prefix + F shared prefix drawn once; branch point at ep200
    for arm in CORE:
        df = trains[arm]
        if df.empty:
            continue
        ep = df["episode"].values
        y = df["uav_episode_reward"].values
        ax.plot(ep, y, color=COLORS[arm], alpha=0.12, lw=0.7)
        ax.plot(ep, _roll(y, w), color=COLORS[arm], lw=1.8, label=arm)
    ax.axvline(200, color="0.35", ls="--", lw=1.0)
    ax.axvline(500, color="#d62728", ls=":", lw=1.1)
    ax.text(203, ax.get_ylim()[1] * 0.94 if False else 0.95, "", transform=ax.get_xaxis_transform())
    ax.annotate("ep200 branch\n(shared F prefix for F/F-Off/F-Decay)", xy=(200, 0.96),
                xycoords=("data", "axes fraction"), xytext=(235, 0.96),
                textcoords=("data", "axes fraction"), fontsize=7.2, color="0.3", va="top")
    ax.annotate("ep500 F-Decay\nteacher exits", xy=(500, 0.78), xycoords=("data", "axes fraction"),
                xytext=(535, 0.78), textcoords=("data", "axes fraction"), fontsize=7.2,
                color="#d62728", va="top")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Online training reward (UAV)")
    ax.set_title(f"v79 long-horizon training reward (raw alpha=0.12; rolling mean window={w})")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_train_reward_2000.png", dpi=250)
    plt.close(fig)


def plot_train_windows(trains):
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8))
    for ax, (a, b, ttl) in zip(axes.ravel(),
                               [(1, 200, "Episodes 1–200 (shared prefix)"),
                                (1, 500, "Episodes 1–500 (AUC)"),
                                (1, 1000, "Episodes 1–1000 (AUC)"),
                                (1, 2000, "Episodes 1–2000 (AUC)")]):
        vals = []
        for arm in ARMS:
            df = trains[arm]
            x = df[(df.episode >= a) & (df.episode <= b)]
            vals.append(float(x["uav_episode_reward"].mean()) if len(x) else np.nan)
        ax.bar(ARMS, vals, color=[COLORS[x] for x in ARMS], alpha=0.85)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(ttl, fontsize=9)
        ax.set_ylabel("Mean training reward")
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    fig.suptitle("v79 training-reward AUC windows (single seed screen)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig2_train_windows.png", dpi=250)
    plt.close(fig)


def plot_eval_curves():
    rep = REP / "stage2_eval"
    for mode, fname, ttl in [
        ("greedy", "fig3_fixed_eval_greedy.png",
         "Teacher-removed fixed evaluation: UE greedy + continuous deterministic (PRIMARY)"),
        ("stochastic", "fig4_fixed_eval_stochastic.png",
         "Teacher-removed fixed evaluation: UE stochastic + continuous stochastic (SECONDARY)"),
        ("mixed_stoch_det", "fig5_mixed_action_head.png",
         "Teacher-removed fixed evaluation: UE stochastic + continuous deterministic")]:
        p = rep / f"fixed_eval_main_{mode}_summary.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        for arm in ARMS:
            x = d[d.arm == arm].sort_values("checkpoint_episode")
            if x.empty:
                continue
            ax.errorbar(x.checkpoint_episode, x.reward, yerr=x.reward_se, marker="o", ms=3.5,
                        lw=1.4, color=COLORS[arm], label=arm, capsize=2, alpha=0.9)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.axvline(200, color="0.35", ls="--", lw=0.9)
        if mode == "greedy":
            pc = rep / "fixed_eval_confirm_greedy_summary.csv"
            if pc.exists():
                dc = pd.read_csv(pc)
                for arm in ARMS:
                    y = dc[(dc.arm == arm) & (dc.checkpoint_episode == 2000)]
                    if len(y):
                        ax.errorbar([2035], y.reward.values, yerr=y.reward_se.values, marker="s",
                                    ms=4, color=COLORS[arm], alpha=0.8, capsize=2)
                ax.text(2038, ax.get_ylim()[1], "confirm\nseeds", fontsize=6.5, va="top", color="0.3")
        ax.set_xlabel("Checkpoint episode")
        ax.set_ylabel("Evaluation reward (mean ± SE, 48 paired scenes)")
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=250)
        plt.close(fig)


def plot_physical():
    rep = REP / "stage2_eval"
    p = rep / "fixed_eval_main_greedy_summary.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    specs = [("ssr", "SSR (Msut/s)"), ("thr", "Throughput (Mb/ep)"),
             ("soj", "Completed-task sojourn (s)"), ("compl", "Completion fraction"),
             ("efly", "Flight energy (J)"), ("end_backlog", "End backlog (Mb)"),
             ("coverage", "User service coverage"), ("sim", "Semantic similarity")]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.8))
    for ax, (col, ylab) in zip(axes.ravel(), specs):
        for arm in ARMS:
            x = d[d.arm == arm].sort_values("checkpoint_episode")
            if x.empty or col not in x.columns:
                continue
            ax.errorbar(x.checkpoint_episode, x[col], yerr=x.get(col + "_se", None),
                        marker="o", ms=2.5, lw=1.1, color=COLORS[arm], label=arm, capsize=1.5)
        ax.set_title(ylab, fontsize=8.5)
        ax.set_xlabel("Checkpoint episode", fontsize=7)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("v79 teacher-removed greedy fixed evaluation: physical and service metrics", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "fig6_physical_metrics.png", dpi=250)
    plt.close(fig)


def plot_teacher_beta():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    ax = axes[0]
    for arm in ["F", "FDecay", "C", "D"]:
        p = _first_csv(f"runs/v79_{arm}_seed0/selective_diag_*.csv")
        if not p:
            continue
        d = pd.read_csv(p)
        if "teacher_accept_rate" not in d.columns:
            continue
        y = pd.to_numeric(d["teacher_accept_rate"], errors="coerce")
        ax.plot(d["episode"], _roll(y.values, 20), lw=1.4, color=COLORS[arm],
                label=f"{arm} (events/ep mean={d['gate_events'].mean():.1f})")
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Teacher acceptance rate (rolling 20 ep)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Teacher gate acceptance")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    ax = axes[1]
    for arm in ARMS:
        p = _first_csv(f"runs/v79_{arm}_seed0/llm_diag_LLM_*.csv")
        if not p:
            continue
        d = pd.read_csv(p)
        ax.plot(d["episode"], d["beta_kl"], lw=1.4, color=COLORS[arm], label=arm)
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_xlabel("Episode (v79 continuation)")
    ax.set_ylabel("Effective distillation beta_kl")
    ax.set_title("Beta schedule (actual logged value)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_teacher_accept_beta.png", dpi=250)
    plt.close(fig)


def plot_grad(gd):
    if not gd:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5))
    ax = axes[0, 0]
    for arm in ["F", "FDecay", "C", "D"]:
        if arm not in gd:
            continue
        g = gd[arm]
        x = g[g["ue_grad_ratio"].notna()]
        ax.plot(x["episode"], _roll(x["ue_grad_ratio"].values, 5), lw=1.3,
                color=COLORS[arm], label=arm)
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_title("UE-head local gradient ratio ||g_distill_ue|| / ||g_PPO_ue||")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    ax = axes[0, 1]
    for arm in ["F", "FDecay", "C", "D"]:
        if arm not in gd:
            continue
        g = gd[arm]
        x = g[g["ue_cosine"].notna()]
        ax.plot(x["episode"], _roll(x["ue_cosine"].values, 5), lw=1.3,
                color=COLORS[arm], label=arm)
        ax.axhline(0, color="0.5", lw=0.7)
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_title("UE-head local gradient cosine similarity (derived exactly)")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    ax = axes[1, 0]
    for arm in ARMS:
        if arm not in gd:
            continue
        g = gd[arm]
        ax.plot(g["episode"], _roll(g["gn_ppo_ue_enc"].values, 5), lw=1.2,
                color=COLORS[arm], label=arm)
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_title("UE-head PPO gradient norm ||g_PPO_ue||")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2)
    ax = axes[1, 1]
    for arm in ["F", "FDecay", "C", "D"]:
        if arm not in gd:
            continue
        g = gd[arm]
        ax.plot(g["episode"], _roll(g["gn_sel_ue_enc"].values, 5), lw=1.2,
                color=COLORS[arm], label=arm)
    ax.axvline(500, color="#d62728", ls=":", lw=1.0)
    ax.set_title("UE-head weighted distillation gradient norm ||g_sel_ue||")
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    fig.suptitle("v79 per-PPO-update UE-head gradient diagnostics (every update, all stages)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig8_grad_ratio_cosine.png", dpi=250)
    plt.close(fig)


def plot_coverage_backlog(trains):
    rep = REP / "stage2_eval"
    p = rep / "fixed_eval_main_greedy_summary.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    ax = axes[0]
    for arm in CORE:
        x = d[d.arm == arm].sort_values("checkpoint_episode")
        if x.empty:
            continue
        ax.plot(x.checkpoint_episode, x["coverage"], marker="o", ms=3, lw=1.3,
                color=COLORS[arm], label=arm)
        ax.plot(x.checkpoint_episode, x["unserved_last40_frac"], marker="x", ms=3, lw=1.0,
                ls="--", color=COLORS[arm], alpha=0.7)
    ax.set_title("Greedy eval: coverage (solid) & unserved-in-last-40 (dashed)", fontsize=8.5)
    ax.set_xlabel("Checkpoint episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    ax = axes[1]
    for arm in CORE:
        x = d[d.arm == arm].sort_values("checkpoint_episode")
        if x.empty:
            continue
        ax.errorbar(x.checkpoint_episode, x["end_backlog"], yerr=x.get("end_backlog_se"),
                    marker="o", ms=3, lw=1.3, color=COLORS[arm], label=arm, capsize=2)
    ax.set_title("Greedy eval: episode end queue backlog (Mb)", fontsize=8.5)
    ax.set_xlabel("Checkpoint episode")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_coverage_backlog.png", dpi=250)
    plt.close(fig)


def plot_cost(trains, gd):
    cpath = REP / "cost_summary.csv"
    tpath = REP / "threshold_steps.csv"
    if not cpath.exists():
        return
    c = pd.read_csv(cpath)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax = axes[0]
    ax.bar(c["arm"], c["extra_counterfactual_sim_steps"], color=[COLORS[x] for x in c["arm"]])
    ax.set_title("Extra counterfactual simulation steps (1800-ep continuation)")
    ax.set_ylabel("Environment steps")
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.bar(c["arm"], c["v79_continuation_wall_minutes"], color=[COLORS[x] for x in c["arm"]])
    ax.set_title("v79 continuation wall-clock time")
    ax.set_ylabel("Minutes")
    ax.grid(axis="y", alpha=0.25)
    ax = axes[2]
    if tpath.exists():
        t = pd.read_csv(tpath)
        t = t[(t.criterion == "online_reward_sustained") & (t.threshold == 50)]
        q = c.merge(t[["arm", "steps", "steps_with_extra"]], on="arm", how="left")
        q["total_steps"] = q["steps_with_extra"].where(q["steps_with_extra"] > 0, np.nan)
        ax.bar(q["arm"], q["total_steps"], color=[COLORS[x] for x in q["arm"]])
        ax.set_title("Steps to sustained online reward ≥ +50")
        ax.set_ylabel("Environment steps (incl. extra sim)")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("v79 compute / interaction efficiency", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig10_cost_efficiency.png", dpi=250)
    plt.close(fig)


def plot_train_components(trains):
    cols = [("avg_delay_reward", "Delay reward"),
            ("avg_throughput_reward", "Throughput reward"),
            ("avg_security_reward", "Security reward (SSR)"),
            ("avg_backlog_penalty", "Backlog penalty"),
            ("avg_completion_reward", "Completion reward"),
            ("avg_processed_reward", "Processed reward")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.6))
    for ax, (col, ttl) in zip(axes.ravel(), cols):
        for arm in CORE:
            df = trains[arm]
            if df.empty or col not in df.columns:
                continue
            ax.plot(df.episode, _roll(df[col].values, 50), lw=1.4, color=COLORS[arm], label=arm)
        ax.axvline(200, color="0.35", ls="--", lw=0.8)
        ax.axvline(500, color="#d62728", ls=":", lw=0.8)
        ax.set_title(ttl, fontsize=8.5)
        ax.set_xlabel("Episode", fontsize=7)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("v79 online training reward components (rolling window=50)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "fig11_train_components.png", dpi=250)
    plt.close(fig)


def plot_stage1():
    rep = REP / "stage1_diag"
    p = rep / "factorial_all_summary.csv"
    if p.exists():
        d = pd.read_csv(p)
        df = d[d.ckpt == 200]
        arms = [a for a in ["A", "D", "E", "F"] if a in set(df.arm)]
        combos = ["argmax_det", "argmax_stoch", "sampT100_det", "sampT100_stoch"]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        w = 0.19
        xs = np.arange(len(arms))
        for j, combo in enumerate(combos):
            vals, errs = [], []
            for a in arms:
                r = df[(df.arm == a) & (df.combo == combo)]
                vals.append(float(r.reward_mean.iloc[0]) if len(r) else np.nan)
                errs.append(float(r.reward_se.iloc[0]) if len(r) else np.nan)
            ax.bar(xs + (j - 1.5) * w, vals, width=w, yerr=errs, capsize=2,
                   label=combo, alpha=0.85)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(arms)
        ax.set_ylabel("Teacher-removed eval reward (ep200, 48 seeds)")
        ax.set_title("Stage 1: action-head factorial at ep200 (A reused from v78)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2)
        fig.tight_layout()
        fig.savefig(FIG / "fig12_stage1_action_head_factorial.png", dpi=250)
        plt.close(fig)
    p = rep / "F_temperature_summary.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.ckpt == 200]
        order = ["argmax", "0.1", "0.25", "0.5", "0.75", "1", "1.5"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for tag, marker in [("search", "o"), ("confirm", "s")]:
            x = d[d.seed_set == tag].copy()
            x["ord"] = x["temp_label"].astype(str).map({k: i for i, k in enumerate(order)})
            x = x.sort_values("ord")
            ax.errorbar(x["ord"], x.reward_mean, yerr=x.reward_se, marker=marker,
                        lw=1.4, capsize=2, label="search (97001-97020)" if tag == "search"
                        else "confirm (97501-97540)")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.axvline(4, color="0.35", ls="--", lw=0.9)
        ax.set_xlabel("UE selection temperature (argmax or softmax T); continuous deterministic")
        ax.set_ylabel("Teacher-removed eval reward (ep200, mean ± SE)")
        ax.set_title("Stage 1: F temperature search and independent confirmation")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "fig13_stage1_F_temperature.png", dpi=250)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    trains = collect_logs()
    training_summaries(trains)
    threshold_analysis(trains)
    cost_summary(trains)
    gd = grad_diagnostics()
    stage1_analysis()
    eval_analysis()
    if not a.no_plots:
        plot_train_reward(trains)
        plot_train_windows(trains)
        plot_eval_curves()
        plot_physical()
        plot_teacher_beta()
        plot_grad(gd)
        plot_coverage_backlog(trains)
        plot_cost(trains, gd)
        plot_train_components(trains)
        plot_stage1()
    print("v79 analysis complete ->", REP)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python
"""v80 multi-seed analysis: CSVs and English scientific figures.

Primary replication unit = independent training seed (A/FDecay seeds 0,1,2).
Scenes are paired within seed and aggregated to a seed mean before cross-seed
mean/SD/CI; scene-level SE is shown for descriptive pairing only.
"""
from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v80_2026-12-17"
EV = REP / "stage_eval"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ARMS = ["A", "FDecay"]
SEEDS = [0, 1, 2]
COLORS = {"A": "#1f77b4", "FDecay": "#d62728"}
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
SUMMARY_METRICS = ["reward", "ssr", "thr", "delay", "soj", "compl", "sim", "efly",
                   "ecomp", "end_backlog", "ent_norm", "top1", "margin", "jain",
                   "p95_user_wait_steps", "mean_user_wait_steps", "max_unserved_steps",
                   "user_ssr_mean", "user_ssr_p10", "user_ssr_min", "user_ssr_std",
                   "unserved_frac", "unserved_last40_frac", "hhi",
                   "mean_d_ue_uav_m", "mean_d_jam_uav_m", "mean_sinr_b_db",
                   "mean_jammer_loss_db", "mean_rsec_bps", "frac_target_channel",
                   "uav_path_length_mean_m", "uav_disp_end_mean_m"]


def _roll(s, w=50):
    return s.rolling(w, min_periods=1).mean()


def _stats(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "se": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else np.nan
    tc = T_CRIT_95.get(n - 1, 1.96)
    return {"n": n, "mean": float(np.mean(v)), "sd": sd, "se": se,
            "ci95_low": float(np.mean(v) - tc * se), "ci95_high": float(np.mean(v) + tc * se)}


def load_train(arm, seed):
    p = glob.glob(str(ROOT / "runs" / f"v80_{arm}_seed{seed}" / "MAPPO_DDQN_LLM_*.csv"))[0]
    return pd.read_csv(p).sort_values("episode").reset_index(drop=True)


def wall_min(arm, seed):
    p = ROOT / "runs" / f"_v80_{arm}_seed{seed}.out"
    if p.exists():
        m = re.findall(r"training completed in ([0-9.]+) min", p.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return float(m[-1])
    return np.nan


def training_summaries():
    rows, thr_rows = [], []
    for arm in ARMS:
        for seed in SEEDS:
            d = load_train(arm, seed)
            r = d.set_index("episode")["uav_episode_reward"]
            ep = d["episode"].to_numpy(float)
            y = d["uav_episode_reward"].to_numpy(float)
            rec = {"arm": arm, "train_seed": seed, "n_episodes": len(d),
                   "online_auc_1_200": float(np.trapz(y[ep <= 200], ep[ep <= 200]) / max(ep[ep <= 200][-1] - ep[ep <= 200][0], 1)),
                   "online_auc_1_500": float(np.trapz(y[ep <= 500], ep[ep <= 500]) / max(ep[ep <= 500][-1] - ep[ep <= 500][0], 1)),
                   "online_auc_1_1000": float(np.trapz(y[ep <= 1000], ep[ep <= 1000]) / max(ep[ep <= 1000][-1] - ep[ep <= 1000][0], 1)),
                   "online_auc_1_2000": float(np.trapz(y, ep) / max(ep[-1] - ep[0], 1)),
                   "online_auc_201_2000": float(np.trapz(y[ep >= 201], ep[ep >= 201]) / max(ep[ep >= 201][-1] - ep[ep >= 201][0], 1)),
                   "last100_reward": float(d.tail(100).uav_episode_reward.mean()),
                   "last200_reward": float(d.tail(200).uav_episode_reward.mean()),
                   "last100_ssr": float(d.tail(100).avg_ssr_msuts_per_s.mean()),
                   "last100_thr": float(d.tail(100).total_episode_throughput_mbits.mean()),
                   "last100_compl": float(d.tail(100).episode_task_completion_fraction.mean()),
                   "last100_efly": float(d.tail(100).total_flight_energy_joules.mean()),
                   "last100_delay": float(d.tail(100).avg_episode_delay.mean()),
                   "last100_soj": float(d.tail(100).avg_completed_task_sojourn_s.mean()),
                   "wall_min": wall_min(arm, seed),
                   "extra_sim_steps": 0.0, "total_sim_steps": 2000 * 80,
                   "teacher_prior_calls": 0, "gate_joint_evaluations": 0,
                   "teacher_active_episodes": 0}
            selp = glob.glob(str(ROOT / "runs" / f"v80_{arm}_seed{seed}" / "selective_diag_*.csv"))
            if selp:
                s = pd.read_csv(selp[0]).sort_values("episode")
                extra = float(s.extra_sim_steps_cum.iloc[-1]) if len(s) else 0.0
                act_ep = int((s.gate_events > 0).sum())
                rec.update({"extra_sim_steps": extra, "total_sim_steps": 2000 * 80 + extra,
                            "teacher_prior_calls": 2 * act_ep,
                            "gate_joint_evaluations": int(s.gate_events.sum()),
                            "teacher_active_episodes": act_ep})
            rows.append(rec)
            for th in (-50, 0, 50):
                roll10 = r.rolling(10).mean()
                found = None
                for e in range(20, 2000 - 9):
                    if e not in roll10.index or (e + 10) not in roll10.index:
                        continue
                    if roll10.loc[e] >= th and r.loc[e + 1:e + 10].mean() >= th:
                        found = e
                        break
                cum_ex = 0.0
                if found is not None and selp:
                    s = pd.read_csv(selp[0]).sort_values("episode")
                    sub = s[s.episode <= found]
                    if len(sub):
                        cum_ex = float(sub.extra_sim_steps_cum.iloc[-1])
                thr_rows.append({
                    "arm": arm, "train_seed": seed, "threshold": th,
                    "episode": found if found is not None else -1,
                    "real_interaction_steps": found * 80 if found is not None else -1,
                    "cum_extra_sim_steps_to_threshold": cum_ex if found is not None else -1,
                    "total_sim_steps_to_threshold": (found * 80 + cum_ex) if found is not None else -1,
                })
    ts = pd.DataFrame(rows)
    ts.to_csv(REP / "train_summary_multiseed.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(REP / "threshold_steps_multiseed.csv", index=False)
    # aggregate across seeds
    agg = []
    for arm, d in ts.groupby("arm"):
        rec = {"arm": arm}
        for c in ["online_auc_1_200", "online_auc_1_500", "online_auc_1_1000",
                  "online_auc_1_2000", "online_auc_201_2000", "last100_reward",
                  "last200_reward", "last100_ssr", "last100_thr", "last100_compl",
                  "last100_efly", "last100_delay", "last100_soj", "wall_min",
                  "extra_sim_steps", "total_sim_steps", "teacher_prior_calls",
                  "gate_joint_evaluations"]:
            st = _stats(d[c])
            rec[c + "_mean"], rec[c + "_sd"] = st["mean"], st["sd"]
        agg.append(rec)
    pd.DataFrame(agg).to_csv(REP / "train_summary_multiseed_agg.csv", index=False)
    return ts, pd.DataFrame(agg), pd.DataFrame(thr_rows)


def fixed_eval_summaries():
    """Across-seed summaries for each seedset/mode/arm/ckpt and paired F-A."""
    long_rows = []
    paired_rows = []
    for ss in ("main", "confirm"):
        for mode in ("greedy", "stochastic", "mixed"):
            p = EV / f"fixed_eval_{ss}_{mode}_summary.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            # paired F-A per seed from paired CSV if present
            pp = EV / f"fixed_eval_{ss}_{mode}_paired.csv"
            pd_ = pd.read_csv(pp) if pp.exists() else None
            for (arm, ck), g in d.groupby(["arm", "ckpt"]):
                rec = {"seedset": ss, "mode": mode, "arm": arm, "ckpt": int(ck),
                       "n_train_seeds": int(g.train_seed.nunique())}
                for c in SUMMARY_METRICS:
                    st = _stats(g[c])
                    rec[c + "_mean"], rec[c + "_sd"], rec[c + "_ci95_low"], rec[c + "_ci95_high"] = (
                        st["mean"], st["sd"], st["ci95_low"], st["ci95_high"])
                    if arm == "FDecay" and pd_ is not None:
                        sub = pd_[(pd_.ckpt == ck) & (pd_.metric == c)]
                        if len(sub):
                            # per-seed paired scene mean diff, then across-seed stats
                            per_seed = sub.groupby("train_seed")["mean_diff_F_minus_A"].mean()
                            stp = _stats(per_seed)
                            recp = {"seedset": ss, "mode": mode, "ckpt": int(ck),
                                    "metric": c, "n_seeds": int(len(per_seed)),
                                    "per_seed_diffs": ";".join(f"{v:.4f}" for v in per_seed.values),
                                    "n_positive_seeds": int((per_seed > 0).sum()),
                                    "mean_diff": stp["mean"], "sd_diff": stp["sd"],
                                    "se_diff_across_seeds": stp["se"],
                                    "ci95_low": stp["ci95_low"], "ci95_high": stp["ci95_high"],
                                    "scene_pair_se_mean_descriptive": float(sub["se_diff"].mean())}
                            paired_rows.append(recp)
                long_rows.append(rec)
    long = pd.DataFrame(long_rows)
    paired = pd.DataFrame(paired_rows)
    long.to_csv(REP / "fixed_eval_cross_seed_summary.csv", index=False)
    paired.to_csv(REP / "fixed_eval_paired_F_vs_A_cross_seed.csv", index=False)
    return long, paired


def fixed_eval_auc_tables():
    rows = []
    for ss in ("main", "confirm"):
        for mode in ("greedy", "stochastic", "mixed"):
            p = EV / f"fixed_eval_{ss}_{mode}_summary.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            for (arm, seed), g in d.groupby(["arm", "train_seed"]):
                g = g.sort_values("ckpt")
                x = g.ckpt.to_numpy(float)
                rec = {"seedset": ss, "mode": mode, "arm": arm, "train_seed": int(seed),
                       "n_ckpts": len(g), "ckpt_min": int(x[0]), "ckpt_max": int(x[-1])}
                for c in ["reward", "ssr", "thr", "soj", "delay", "compl", "efly", "jain",
                          "p95_user_wait_steps", "user_ssr_mean"]:
                    if c in g:
                        y = g[c].to_numpy(float)
                        if len(x) >= 2:
                            rec[c + "_trap_auc"] = float(np.trapz(y, x) / max(x[-1] - x[0], 1))
                            for tag, mask in [("early_100_500", (x >= 100) & (x <= 500)),
                                              ("mid_100_1000", (x >= 100) & (x <= 1000)),
                                              ("late_1000_2000", (x >= 1000) & (x <= 2000))]:
                                if mask.sum() >= 2:
                                    rec[c + "_" + tag + "_trap_auc"] = float(
                                        np.trapz(y[mask], x[mask]) / max(x[mask][-1] - x[mask][0], 1))
                                else:
                                    rec[c + "_" + tag + "_trap_auc"] = np.nan
                        else:
                            # single-checkpoint seedset: trapezoid AUC is undefined
                            rec[c + "_trap_auc"] = np.nan
                            for tag in ["early_100_500", "mid_100_1000", "late_1000_2000"]:
                                rec[c + "_" + tag + "_trap_auc"] = np.nan
                        rec[c + "_arith_mean"] = float(np.mean(y))
                rows.append(rec)
    raw = pd.DataFrame(rows)
    raw.to_csv(REP / "fixed_eval_auc_by_seed.csv", index=False)
    out = []
    for (ss, mode, arm), g in raw.groupby(["seedset", "mode", "arm"]):
        rec = {"seedset": ss, "mode": mode, "arm": arm, "n_train_seeds": int(g.train_seed.nunique())}
        for c in [x for x in raw.columns if x.endswith("_trap_auc") or x.endswith("_arith_mean")]:
            st = _stats(g[c])
            rec[c + "_mean"], rec[c + "_sd"], rec[c + "_ci95_low"], rec[c + "_ci95_high"] = (
                st["mean"], st["sd"], st["ci95_low"], st["ci95_high"])
        out.append(rec)
    pd.DataFrame(out).to_csv(REP / "fixed_eval_auc_cross_seed_summary.csv", index=False)
    return raw


def latex_nan(x):
    return float(x) if x is not None and np.isfinite(x) else np.nan


def build_plots(ts):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 150, "savefig.dpi": 220})
    # common training curves per seed
    curves = {}
    for arm in ARMS:
        for seed in SEEDS:
            d = load_train(arm, seed)
            curves[(arm, seed)] = d

    # fig1: full training curve, 50-ep mean per seed + cross-seed mean & min-max band
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    for arm in ARMS:
        mat = []
        for seed in SEEDS:
            d = curves[(arm, seed)]
            y = _roll(d.uav_episode_reward, 50).to_numpy(float)
            ep = d.episode.to_numpy(float)
            ax.plot(ep, y, color=COLORS[arm], alpha=0.25, lw=0.8)
            mat.append(y)
        mat = np.vstack(mat)
        mean = mat.mean(0); lo = mat.min(0); hi = mat.max(0)
        ax.plot(ep, mean, color=COLORS[arm], lw=2.0, label=f"{arm} mean (seeds 0-2)")
        ax.fill_between(ep, lo, hi, color=COLORS[arm], alpha=0.13)
    ax.axvline(200, color="gray", ls="--", lw=1.0)
    ax.axvline(500, color="gray", ls=":", lw=1.0)
    ax.text(205, ax.get_ylim()[0] * 0.9 + ax.get_ylim()[1] * 0.1, "ep200: FDecay decay starts", fontsize=7.5)
    ax.text(505, ax.get_ylim()[0] * 0.9 + ax.get_ylim()[1] * 0.1, "ep500: teacher exit", fontsize=7.5)
    ax.set_xlabel("Training episode"); ax.set_ylabel("Training reward (50-episode rolling mean)")
    ax.set_title("v80 multi-seed training reward (A vs FDecay, 2000 episodes)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig1_train_reward_multiseed.png"); plt.close(fig)

    # fig2: zoom first 500 and first 1000
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, xmax, title in zip(axes, [500, 1000], ["First 500 episodes", "First 1000 episodes"]):
        for arm in ARMS:
            mat = []
            for seed in SEEDS:
                d = curves[(arm, seed)]
                x = d[d.episode <= xmax]
                y = _roll(x.uav_episode_reward, 50).to_numpy(float)
                ax.plot(x.episode, y, color=COLORS[arm], alpha=0.25, lw=0.8)
                mat.append(y)
            mat = np.vstack(mat)
            ax.plot(x.episode, mat.mean(0), color=COLORS[arm], lw=2.0, label=arm)
            ax.fill_between(x.episode, mat.min(0), mat.max(0), color=COLORS[arm], alpha=0.13)
        ax.axvline(200, color="gray", ls="--", lw=1); ax.axvline(500, color="gray", ls=":", lw=1)
        ax.set_title(title); ax.set_xlabel("Training episode"); ax.set_ylabel("Training reward (50-ep rolling)")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig2_train_zoom_500_1000.png"); plt.close(fig)

    # fixed eval helper
    def ev_df(ss, mode):
        p = EV / f"fixed_eval_{ss}_{mode}_summary.csv"
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    # fig3 greedy fixed eval
    for mode, fname in [("greedy", "fig3_fixed_eval_greedy_multiseed.png"),
                        ("stochastic", "fig4_fixed_eval_stochastic_multiseed.png"),
                        ("mixed", "fig5_fixed_eval_mixed_multiseed.png")]:
        dm = ev_df("main", mode)
        dc = ev_df("confirm", mode)
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [2.1, 1.0]})
        ax = axes[0]
        for arm in ARMS:
            mat = []
            for seed in SEEDS:
                g = dm[(dm.arm == arm) & (dm.train_seed == seed)].sort_values("ckpt")
                ax.plot(g.ckpt, g.reward, color=COLORS[arm], alpha=0.25, lw=0.8, marker=".", ms=3)
                mat.append(g.reward.to_numpy(float))
            mat = np.vstack(mat)
            ax.plot(g.ckpt, mat.mean(0), color=COLORS[arm], lw=2.0, marker="o", ms=4, label=arm)
            ax.fill_between(g.ckpt, mat.min(0), mat.max(0), color=COLORS[arm], alpha=0.13)
        ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Teacher-removed greedy reward")
        ax.set_title(f"{mode}: main 48 scenes, mean (shaded min-max across 3 seeds)")
        ax.legend(fontsize=8)
        ax = axes[1]
        if len(dc):
            for i, arm in enumerate(ARMS):
                g = dc[dc.arm == arm]
                for seed in SEEDS:
                    gs = g[g.train_seed == seed].sort_values("ckpt")
                    ax.plot(gs.ckpt + (i - 0.5) * 12, gs.reward, color=COLORS[arm], alpha=0.3,
                            lw=0.8, marker=".", ms=3)
                stats = g.groupby("ckpt").reward.agg(["mean", "std"]).reset_index()
                yerr = stats["std"].fillna(0.0).to_numpy(float)
                ax.errorbar(stats.ckpt + (i - 0.5) * 25, stats["mean"], yerr=yerr,
                            color=COLORS[arm], marker="s", capsize=3, lw=1.8, label=arm)
            ax.set_xlim(2000 - 80, 2000 + 80) if dc.ckpt.nunique() == 1 else None
            ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("Confirm-set reward")
            ax.set_title("New confirm scenes (48, mean±SD)")
            ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)

    # fig6 final paired scatter
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    for ax, ss in zip(axes, ["main", "confirm"]):
        d = ev_df(ss, "greedy")
        d = d[d.ckpt == 2000]
        a = d[d.arm == "A"].set_index("train_seed").reward
        f = d[d.arm == "FDecay"].set_index("train_seed").reward
        idx = sorted(set(a.index) & set(f.index))
        ax.scatter(a.loc[idx], f.loc[idx], c=[COLORS["FDecay"]] * len(idx), s=55, zorder=3)
        for s in idx:
            ax.annotate(f"seed {s}", (a.loc[s], f.loc[s]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        lo = min(a.loc[idx].min(), f.loc[idx].min()); hi = max(a.loc[idx].max(), f.loc[idx].max())
        pad = 0.08 * (hi - lo + 1)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", color="gray", lw=1)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("A ep2000 greedy reward"); ax.set_ylabel("FDecay ep2000 greedy reward")
        ax.set_title(f"{ss}: paired by training seed")
    fig.tight_layout(); fig.savefig(FIG / "fig6_final_greedy_paired_scatter.png"); plt.close(fig)

    # fig7 SSR multiseed + fig8 joint final metrics
    dm = ev_df("main", "greedy"); dc = ev_df("confirm", "greedy")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for arm in ARMS:
        mat = []
        for seed in SEEDS:
            g = dm[(dm.arm == arm) & (dm.train_seed == seed)].sort_values("ckpt")
            ax.plot(g.ckpt, g.ssr, color=COLORS[arm], alpha=0.25, lw=0.8)
            mat.append(g.ssr.to_numpy(float))
        mat = np.vstack(mat)
        ax.plot(g.ckpt, mat.mean(0), color=COLORS[arm], lw=2, marker="o", ms=4, label=arm)
        ax.fill_between(g.ckpt, mat.min(0), mat.max(0), color=COLORS[arm], alpha=0.13)
    ax.set_xlabel("Checkpoint episode"); ax.set_ylabel("SSR (M-suts/s)")
    ax.set_title("v80 fixed greedy SSR trajectory (main 48 scenes, mean / min-max across seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig7_ssr_multiseed.png"); plt.close(fig)

    metrics = [("reward", "Reward"), ("ssr", "SSR"), ("thr", "Throughput (Mb)"),
               ("efly", "Flight energy (J)"), ("delay", "Deadline delay (s)"),
               ("soj", "Task sojourn (s)"), ("compl", "Completion"), ("jain", "Jain fairness")]
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.6))
    for ax, (metric, label) in zip(axes.flat, metrics):
        for j, ss in enumerate(["main", "confirm"]):
            d = ev_df(ss, "greedy")
            d = d[d.ckpt == 2000]
            a = d[d.arm == "A"].set_index("train_seed")[metric]
            f = d[d.arm == "FDecay"].set_index("train_seed")[metric]
            diffs = (f - a).dropna().to_numpy(float)
            xpos = j + np.linspace(-0.08, 0.08, len(diffs))
            ax.bar(j, diffs.mean(), width=0.45, color=["#1f77b4", "#9467bd"][j], alpha=0.45)
            ax.scatter(xpos, diffs, color="black", s=14, zorder=3)
            ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["main", "confirm"])
        ax.set_title(f"{label}: FDecay − A\ndots = training seeds", fontsize=8.5)
    fig.suptitle("v80 ep2000 greedy paired difference by seed set", y=1.01)
    fig.tight_layout(); fig.savefig(FIG / "fig8_joint_final_metrics.png", bbox_inches="tight"); plt.close(fig)

    # fig9 cost/efficiency: extra sim steps and threshold episodes
    thr = pd.read_csv(REP / "threshold_steps_multiseed.csv") if (REP / "threshold_steps_multiseed.csv").exists() else pd.DataFrame()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    x = np.arange(len(SEEDS)); width = 0.35
    ax = axes[0, 0]
    for i, arm in enumerate(ARMS):
        vals = ts[ts.arm == arm].set_index("train_seed").loc[SEEDS, "extra_sim_steps"].to_numpy()
        ax.bar(x + (i - 0.5) * width, vals / 1000.0, width=width, color=COLORS[arm], alpha=0.75, label=arm)
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in SEEDS])
    ax.set_ylabel("Extra counterfactual sim steps (k)"); ax.set_title("(a) Full-history extra simulation cost (ep1-2000)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for i, arm in enumerate(ARMS):
        vals_tot = ts[ts.arm == arm].set_index("train_seed").loc[SEEDS, "total_sim_steps"].to_numpy() / 1000.0
        ax.bar(x + (i - 0.5) * width, vals_tot, width=width, color=COLORS[arm], alpha=0.55,
               label=f"{arm} total sim")
        ax.plot(x + (i - 0.5) * width, np.full(len(SEEDS), 160.0), marker="_", ms=16,
                color=COLORS[arm], ls="none", label=f"{arm} real interactions=160k")
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in SEEDS])
    ax.set_ylabel("Simulation steps (k)"); ax.set_title("(b) Total simulated steps vs real episode interactions")
    ax.legend(fontsize=7)
    ax = axes[1, 0]
    for i, arm in enumerate(ARMS):
        vals = ts[ts.arm == arm].set_index("train_seed").loc[SEEDS, "wall_min"].to_numpy(float)
        ax.bar(x + (i - 0.5) * width, vals, width=width, color=COLORS[arm], alpha=0.75, label=arm)
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in SEEDS])
    ax.set_ylabel("Wall-clock training time (min)"); ax.set_title("(c) End-to-end wall-clock time")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    if len(thr):
        for i, arm in enumerate(ARMS):
            for k, th in enumerate([-50, 0, 50]):
                vals = thr[(thr.arm == arm) & (thr.threshold == th)].set_index("train_seed").loc[SEEDS, "real_interaction_steps"].to_numpy() / 80.0
                ax.bar(np.arange(len(SEEDS)) + (i * 3 + k - 2.5) * 0.11, vals, width=0.1, color=COLORS[arm], alpha=0.4 + 0.2 * k,
                       label=f"{arm} th={th:+d}")
        ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in SEEDS]); ax.set_ylabel("Episode reaching sustained threshold")
        ax.set_title("(d) Online sustained-threshold interaction episodes")
        ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig9_train_cost_efficiency.png"); plt.close(fig)

    # fig10 grad/gate: UE local gradient ratio, teacher gate acceptance, actual beta schedule
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    for arm in ARMS:
        for seed in SEEDS:
            p = ROOT / "runs" / f"v80_{arm}_seed{seed}" / "grad_diag_long.csv"
            if not p.exists():
                continue
            g = pd.read_csv(p)
            g["ue_local_ratio"] = g.gn_sel_ue_enc / (g.gn_ppo_ue_enc + 1e-12)
            g["ue_cos"] = g.cosine * g.gn_ppo / (g.gn_ppo_ue_enc + 1e-12)
            g["w"] = pd.cut(g.episode, [0, 200, 500, 1000, 1500, 2000])
            q = g.groupby("w", observed=True).agg(x=("episode", "mean"), ratio=("ue_local_ratio", "mean"), cos=("ue_cos", "mean")).reset_index()
            ax.plot(q.x, q.ratio, color=COLORS[arm], alpha=0.25, lw=0.8)
            if seed == 0:
                qq = g.groupby("w", observed=True).agg(x=("episode", "mean"), ratio=("ue_local_ratio", "mean")).reset_index()
                ax.plot(qq.x, qq.ratio, color=COLORS[arm], lw=2, label=f"{arm} mean")
    ax.set_title("UE local distillation/PPO\ngradient norm ratio by window")
    ax.set_xlabel("Episode (window mean)"); ax.set_ylabel("ratio"); ax.legend(fontsize=8)
    ax = axes[1]
    for arm in ARMS:
        mat = []
        for seed in SEEDS:
            sp = glob.glob(str(ROOT / "runs" / f"v80_{arm}_seed{seed}" / "selective_diag_*.csv"))
            if not sp:
                continue
            sd = pd.read_csv(sp[0]).sort_values("episode")
            sd = sd[sd.gate_events > 0].copy()
            if len(sd):
                sd["acc_rate"] = sd.accepted_events / sd.gate_events.clip(lower=1)
                sd["acc_roll"] = sd.acc_rate.rolling(25, min_periods=1).mean()
                ax.plot(sd.episode, sd.acc_rate, color=COLORS[arm], alpha=0.10, lw=0.5)
                mat.append(sd.set_index("episode").acc_roll.reindex(range(1, 501)).interpolate().to_numpy())
        if mat:
            mm = np.vstack(mat).mean(0)
            ax.plot(np.arange(1, 501), mm, color=COLORS[arm], lw=2, label=f"{arm} mean (25-ep rolling)")
    ax.set_title("Teacher gate acceptance rate\n(accepted events / gate events; thin=raw, thick=25-ep mean)")
    ax.set_xlabel("Episode (ep1-500 active window)"); ax.set_ylabel("acceptance rate"); ax.legend(fontsize=8)
    ax = axes[2]
    for arm in ARMS:
        mat = []
        for seed in SEEDS:
            p = ROOT / "runs" / f"v80_{arm}_seed{seed}" / "grad_diag_long.csv"
            if not p.exists():
                continue
            g = pd.read_csv(p)
            ax.plot(g.episode, g.beta_kl, color=COLORS[arm], alpha=0.25, lw=0.8)
            mat.append(g.set_index("episode").beta_kl.reindex(range(1, 2001)).interpolate().to_numpy())
        if mat:
            mm = np.vstack(mat).mean(0)
            ax.plot(np.arange(1, 2001), mm, color=COLORS[arm], lw=2, label=arm)
    ax.set_title("Actual beta_kl schedule (teacher coefficient)")
    ax.set_xlabel("Episode"); ax.set_ylabel("beta_kl"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig10_ue_grad_gate.png"); plt.close(fig)

    # fig11 fairness/wait/user SSR at ep2000 greedy
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    for ax, (metric, label) in zip(axes, [("jain", "Jain fairness"), ("p95_user_wait_steps", "P95 user wait (slots)"),
                                           ("user_ssr_mean", "User-level mean SSR (M-suts/s)")]):
        for j, ss in enumerate(["main", "confirm"]):
            d = ev_df(ss, "greedy"); d = d[d.ckpt == 2000]
            for i, arm in enumerate(ARMS):
                vals = d[d.arm == arm].set_index("train_seed").loc[SEEDS, metric].to_numpy(float)
                ax.bar(j + (i - 0.5) * 0.3, vals.mean(), width=0.28, color=COLORS[arm], alpha=0.7)
                ax.scatter(j + (i - 0.5) * 0.3 + np.linspace(-0.05, 0.05, len(vals)), vals, color="black", s=10, zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["main", "confirm"])
        ax.set_title(label, fontsize=9)
    fig.suptitle("v80 ep2000 greedy fairness / wait / user-level SSR (bars=mean, dots=seeds)", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / "fig11_fairness_wait_userssr.png", bbox_inches="tight"); plt.close(fig)

    # fig12 SSR attribution relative changes main ep2000 greedy
    d = dm[(dm.ckpt == 2000)]
    a = d[d.arm == "A"].mean(numeric_only=True); f = d[d.arm == "FDecay"].mean(numeric_only=True)
    comp = [("ssr", "SSR"), ("thr", "Throughput"), ("mean_rsec_bps", "Secrecy rate"),
            ("mean_sinr_b_db", "SINR_b (dB)"), ("mean_jammer_loss_db", "Jammer loss (dB)"),
            ("mean_d_ue_uav_m", "UAV-UE distance"), ("uav_path_length_mean_m", "UAV path length"),
            ("efly", "Flight energy"), ("ecomp", "Compute energy")]
    vals = [(f[c] - a[c]) / (abs(a[c]) + 1e-12) * 100.0 for c, _ in comp]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar([l for _, l in comp], vals, color=["#d62728" if v >= 0 else "#1f77b4" for v in vals], alpha=0.75)
    ax.axhline(0, color="gray", lw=0.8); ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("Relative change FDecay vs A (%)")
    ax.set_title("v80 ep2000 greedy: SSR / link / geometry / energy attribution (main mean)")
    fig.tight_layout(); fig.savefig(FIG / "fig12_ssr_attribution.png"); plt.close(fig)

    # fig13 teacher audit
    tpath = REP / "teacher_audit" / "teacher_audit_raw.csv"
    if tpath.exists():
        t = pd.read_csv(tpath)
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
        order = ["zone_soft", "heuristic", "random_legal"]
        g = t.groupby("teacher").agg(pos=("positive_delta", "mean"), delta=("delta_disc", "mean"), agree=("uid_agreement_per_agent", "mean")).reindex(order)
        axes[0].bar(range(3), g.pos, color=["#2ca02c", "#ff7f0e", "#9467bd"], alpha=0.8)
        axes[0].set_xticks(range(3)); axes[0].set_xticklabels(order, rotation=15); axes[0].set_ylim(0, 1)
        axes[0].set_title("Counterfactual positive rate (zero API)")
        axes[1].bar(range(3), g.delta, color=["#2ca02c", "#ff7f0e", "#9467bd"], alpha=0.8)
        axes[1].axhline(0, color="gray", lw=0.8); axes[1].set_xticks(range(3)); axes[1].set_xticklabels(order, rotation=15)
        axes[1].set_title("Mean counterfactual ΔG (H=10)")
        fig.tight_layout(); fig.savefig(FIG / "fig13_teacher_quality_audit.png"); plt.close(fig)


def main():
    ts, tagg, thr = training_summaries()
    long, paired = fixed_eval_summaries()
    fixed_eval_auc_tables()
    build_plots(ts)
    print("[v80-analyze] wrote summaries and figures to", REP, flush=True)


if __name__ == "__main__":
    main()
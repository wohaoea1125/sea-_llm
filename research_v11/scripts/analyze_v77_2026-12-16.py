#!/usr/bin/env python
"""v77 选择性蒸馏：训练日志汇总、指标（AUC / 达阈值步数 / 末 50 集均值）与英文科研图。"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v77_selective_distill_2026-12-16"
ARMS = {"A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0"}
LABELS = {"A": "A: MAPPO (no teacher)", "B": "B: MAPPO + unconditional one-hot distillation",
          "C": "C: MAPPO + team-gated selective distillation"}
COLORS = {"A": "#555555", "B": "#1f77b4", "C": "#d62728"}
COMP_COLS = {
    "avg_ssr_msuts_per_s": "Average SSR (Msut/s)",
    "total_episode_throughput_mbits": "Processed throughput (Mb/ep)",
    "avg_completed_task_sojourn_s": "Completed-task sojourn (s)",
    "episode_task_completion_fraction": "Task completion fraction",
    "avg_episode_similarity": "Semantic similarity",
    "total_flight_energy_joules": "Flight energy (J)",
    "avg_episode_delay": "Selected service delay (s)",
    "end_backlog_mbits": "End backlog (Mb)",
}


def load_train(arm: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / ARMS[arm] / "MAPPO_DDQN_*.csv"))[0]
    return pd.read_csv(f).sort_values("episode").reset_index(drop=True)


def load_sel(arm: str) -> pd.DataFrame | None:
    g = glob.glob(str(ROOT / "runs" / ARMS[arm] / "selective_diag_*.csv"))
    return pd.read_csv(g[0]).sort_values("episode").reset_index(drop=True) if g else None


def load_events(arm: str) -> pd.DataFrame:
    rows = []
    p = ROOT / "runs" / ARMS[arm] / "selective_events.jsonl"
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            r = {"episode": e["episode"], "step": e["step"], "gate": e["gate"],
                 "delta_disc": e.get("delta_disc"), "delta_undisc": e.get("delta_undisc"),
                 "agreement": e.get("agreement")}
            r.update({f"d_{k}": v for k, v in (e.get("d_comps") or {}).items()})
            rows.append(r)
    return pd.DataFrame(rows)


def first_step_reaching(x: np.ndarray, thresh: float) -> float:
    idx = np.where(x >= thresh)[0]
    return float(idx[0] + 1) if len(idx) else np.nan


def parse_log_time(arm: str) -> np.ndarray:
    """Per-episode wall-clock seconds from the training log line 'steps=80 time=X.Xs'."""
    import re
    p = ROOT / "runs" / f"_v77_{arm}_seed0.log"
    vals = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"steps=\d+\s+time=([\d.]+)s", line)
            if m:
                vals.append(float(m.group(1)))
    return np.array(vals)


def main() -> None:
    REP.mkdir(parents=True, exist_ok=True)
    dfs = {a: load_train(a) for a in ARMS}
    sels = {a: load_sel(a) for a in ARMS}
    ev = {a: load_events(a) for a in ("B", "C")}

    # ---------- per-episode training curves ----------
    for a, d in dfs.items():
        d.to_csv(REP / f"train_episodes_{a}.csv", index=False)

    # ---------- summary metrics ----------
    rows = []
    for a, d in dfs.items():
        r = d["uav_episode_reward"].values.astype(float)
        roll10 = pd.Series(r).rolling(10, min_periods=3).mean().values
        s = {"arm": a}
        for seg in (20, 50, 100, 200):
            s[f"mean_reward_ep1_{seg}"] = float(np.nanmean(r[:seg]))
            s[f"auc_ep1_{seg}"] = float(np.nansum(r[:seg]))  # reward-sum AUC (episode units)
        s["auc_all"] = float(np.nansum(r))
        s["last50_mean"] = float(np.nanmean(r[-50:]))
        s["last20_mean"] = float(np.nanmean(r[-20:]))
        s["best_roll10"] = float(np.nanmax(roll10))
        s["final_roll10"] = float(np.nanmean(r[-10:]))
        for th in (-120.0, -100.0, -90.0, -80.0, -70.0, -60.0):
            s[f"steps_to_roll10_{int(th)}"] = first_step_reaching(roll10, th)
        for k, v in s.items():
            if k != "arm":
                s[k] = v
        # last-50 physical metrics
        for c in COMP_COLS:
            if c in d.columns:
                s[f"last50_{c}"] = float(d[c].values[-50:].mean())
        # time
        t = parse_log_time(a)
        dls = dfs[a]
        dls["wall_s"] = np.nan
        n = min(len(t), len(dls))
        dls.loc[:n - 1, "wall_s"] = t[:n]
        s["train_wall_s"] = float(np.nansum(t))
        s["train_wall_min_parallel_run"] = float(np.nansum(t) / 60.0)
        if sels[a] is not None:
            sd = sels[a]
            s["sim_steps_total"] = float(sd["extra_sim_steps_cum"].iloc[-1])
            s["real_env_steps_total"] = float(len(d) * 80)
            s["total_env_interactions"] = s["real_env_steps_total"] + s["sim_steps_total"]
            s["wall_clock_s_sel"] = float(sd["wall_clock_time_s"].sum())
            s["accept_rate_mean"] = float(sd["teacher_accept_rate"].mean())
            s["agreement_mean"] = float(sd["teacher_action_agreement"].mean())
            s["bc_loss_mean_update_eps"] = float(sd["selective_bc_loss"].dropna().mean())
            s["eff_distill_loss_mean_update_eps"] = float(sd["effective_distill_loss"].dropna().mean())
            s["distill_grad_norm_mean_update_eps"] = float(sd["distill_grad_norm"].dropna().mean())
        else:
            s["sim_steps_total"] = 0.0
            s["real_env_steps_total"] = float(len(d) * 80)
            s["total_env_interactions"] = s["real_env_steps_total"]
        rows.append(s)
    summ = pd.DataFrame(rows)
    summ.to_csv(REP / "train_summary.csv", index=False)
    print("=== Training summary (seed 0, 200 episodes) ===")
    show = ["arm", "auc_ep1_50", "auc_ep1_100", "auc_all", "last50_mean", "best_roll10",
            "steps_to_roll10_-100", "steps_to_roll10_-80", "steps_to_roll10_-70"]
    print(summ[show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nlast50 physical metrics:")
    print(summ[["arm"] + [f"last50_{c}" for c in COMP_COLS if f"last50_{c}" in summ.columns]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---------- gating / selective summary ----------
    sel_rows = []
    for a in ("B", "C"):
        sd = sels.get(a)
        if sd is None:
            continue
        e = ev[a]
        row = {"arm": a, "gate_events_total": int(sd["gate_events"].sum()),
               "accepted_total": int(sd["accepted_events"].sum()),
               "accept_rate_overall": float(sd["accepted_events"].sum() / max(1, sd["gate_events"].sum())),
               "agreement_overall": float(e["agreement"].mean()),
               "sim_steps_total": int(sd["extra_sim_steps_cum"].iloc[-1]),
               "wall_clock_s_total": float(sd["wall_clock_time_s"].sum()),
               "bc_loss_mean": float(sd["selective_bc_loss"].dropna().mean()),
               "eff_loss_mean": float(sd["effective_distill_loss"].dropna().mean()),
               "grad_norm_mean": float(sd["distill_grad_norm"].dropna().mean()),
               "grad_norm_max": float(sd["distill_grad_norm"].dropna().max()),
               "sel_valid_samples_mean": float(sd["sel_valid_samples"].where(sd["sel_valid_samples"] >= 0).dropna().mean())}
        if a == "C":
            g = e["delta_disc"].astype(float)
            acc = g[e["gate"] == 1]
            rej = g[e["gate"] == 0]
            row.update({"dg_mean_all": float(g.mean()),
                        "accepted_mean": float(acc.mean()) if len(acc) else np.nan,
                        "accepted_median": float(acc.median()) if len(acc) else np.nan,
                        "rejected_mean": float(rej.mean()) if len(rej) else np.nan,
                        "accepted_pos_frac": float((acc > 0).mean()) if len(acc) else np.nan,
                        "dg_std_all": float(g.std())})
        sel_rows.append(row)
    sel_summ = pd.DataFrame(sel_rows)
    sel_summ.to_csv(REP / "selective_summary.csv", index=False)
    print("\n=== Selective / distillation summary ===")
    print(sel_summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if "C" in ev:
        ev["C"].to_csv(REP / "teacher_events_C.csv", index=False)
        g = ev["C"]["delta_disc"].astype(float)
        acc, rej = g[ev["C"]["gate"] == 1], g[ev["C"]["gate"] == 0]
        if len(acc) or len(rej):
            st = {"accepted_n": len(acc), "rejected_n": len(rej),
                  "accepted_mean": float(acc.mean()), "accepted_median": float(acc.median()),
                  "rejected_mean": float(rej.mean()) if len(rej) else np.nan,
                  "accepted_pos_frac": float((acc > 0).mean())}
            (REP / "teacher_gain_stats_C.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
            print("C teacher gain stats:", st)

    # ---------- figures ----------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: training reward curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for a, d in dfs.items():
        r = d["uav_episode_reward"].values.astype(float)
        ep = d["episode"].values
        axes[0].plot(ep, r, color=COLORS[a], alpha=0.18, lw=0.8)
        sm = pd.Series(r).rolling(15, min_periods=5).mean().values
        axes[0].plot(ep, sm, color=COLORS[a], lw=2.0, label=LABELS[a])
        axes[1].plot(ep, np.cumsum(r), color=COLORS[a], lw=2.0, label=LABELS[a])
    axes[0].set(xlabel="Training episode", ylabel="UAV episode reward",
                title="(a) Training reward (raw faint, 15-episode rolling mean bold)")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].set(xlabel="Training episode", ylabel="Cumulative reward (AUC, episode units)",
                title="(b) Cumulative reward (area under training curve)")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.savefig(REP / "fig1_train_reward.png", dpi=180)
    plt.close(fig)

    # Fig 2: reward components
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, c in zip(axes.flat, ["avg_ssr_msuts_per_s", "total_episode_throughput_mbits",
                                 "avg_completed_task_sojourn_s", "episode_task_completion_fraction",
                                 "avg_episode_similarity", "total_flight_energy_joules"]):
        for a, d in dfs.items():
            if c not in d.columns:
                continue
            y = pd.Series(d[c].values.astype(float)).rolling(10, min_periods=3).mean().values
            ax.plot(d["episode"].values, y, color=COLORS[a], lw=1.6, label=LABELS[a])
        ax.set(xlabel="Training episode", ylabel=COMP_COLS[c], title=COMP_COLS[c])
    axes.flat[0].legend(fontsize=7, loc="best")
    fig.suptitle("Reward-component trends during training (10-episode rolling mean, seed 0)", fontsize=12)
    fig.savefig(REP / "fig2_reward_components.png", dpi=180)
    plt.close(fig)

    # Fig 3: fixed evaluation (if available)
    fe = REP / "fixed_eval_summary.csv"
    if fe.is_file():
        fdf = pd.read_csv(fe)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        for a in ARMS:
            da = fdf[fdf.arm == a].sort_values("checkpoint_episode")
            if da.empty:
                continue
            axes[0].errorbar(da["checkpoint_episode"], da["reward"], yerr=da["reward_se"],
                             marker="o", color=COLORS[a], capsize=3, lw=1.8, label=LABELS[a])
            axes[1].plot(da["checkpoint_episode"], da["ssr"], marker="o", color=COLORS[a], lw=1.8)
            axes[2].errorbar(da["checkpoint_episode"], da["thr"], yerr=da["thr_se"],
                             marker="o", color=COLORS[a], capsize=3, lw=1.8)
        axes[0].set(xlabel="UAV training checkpoint (episode)", ylabel="Evaluation UAV reward",
                    title="(a) Fixed-scene eval reward (teacher removed, greedy)")
        axes[0].legend(fontsize=7, loc="best")
        axes[1].set(xlabel="UAV training checkpoint (episode)", ylabel="Average SSR (Msut/s)",
                    title="(b) Fixed-scene eval average SSR")
        axes[2].set(xlabel="UAV training checkpoint (episode)", ylabel="Throughput (Mb/episode)",
                    title="(c) Fixed-scene eval throughput")
        fig.savefig(REP / "fig3_fixed_eval.png", dpi=180)
        plt.close(fig)

        # Fig 3b: ep200 bar with per-seed scatter
        ep_last = int(fdf["checkpoint_episode"].max())
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
        for ax, k, lbl in zip(axes, ["reward", "ssr", "soj", "efly"],
                              ["UAV reward", "Average SSR (Msut/s)", "Completed-task sojourn (s)", "Flight energy (J)"]):
            for i, a in enumerate(ARMS):
                f = REP / f"evalseeds_{a}_ep{ep_last:05d}.csv"
                if not f.is_file():
                    continue
                v = pd.read_csv(f)[k].values
                ax.bar(i, v.mean(), color=COLORS[a], alpha=0.55)
                ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
            ax.set_xticks(range(len(ARMS)), list(ARMS)); ax.set(title=lbl)
        fig.suptitle(f"Teacher-removed greedy evaluation at checkpoint ep{ep_last} (48 paired seeds, mean ± SE)", fontsize=12)
        fig.savefig(REP / "fig3b_fixed_eval_ep200_bars.png", dpi=180)
        plt.close(fig)

    # Fig 4: teacher acceptance and agreement
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    dCs = sels["C"]
    w = 20
    for a in ("B", "C"):
        sd = sels.get(a)
        if sd is None:
            continue
        axes[0].plot(sd["episode"], sd["teacher_accept_rate"].rolling(w, min_periods=5).mean(),
                     color=COLORS[a], lw=1.8, label=LABELS[a])
        axes[1].plot(sd["episode"], sd["teacher_action_agreement"].rolling(w, min_periods=5).mean(),
                     color=COLORS[a], lw=1.8, label=LABELS[a])
        axes[2].plot(sd["episode"], sd["distill_grad_norm"].dropna().rolling(5, min_periods=1).mean().reindex(sd["episode"]),
                     color=COLORS[a], lw=1.4, alpha=0.85, label=LABELS[a])
    axes[0].set(xlabel="Training episode", ylabel="Gate acceptance rate", ylim=(-0.05, 1.05),
                title="(a) Teacher acceptance rate (20-ep rolling)")
    axes[0].legend(fontsize=7, loc="best")
    axes[1].set(xlabel="Training episode", ylabel="Action agreement (fraction of UAVs)",
                ylim=(-0.05, 1.05), title="(b) Teacher-student top-1 agreement (20-ep rolling)")
    axes[1].legend(fontsize=7, loc="best")
    axes[2].set(xlabel="Training episode", ylabel="Auxiliary gradient norm",
                title="(c) Distillation gradient norm at update episodes")
    axes[2].legend(fontsize=7, loc="best")
    fig.savefig(REP / "fig4_teacher_gating.png", dpi=180)
    plt.close(fig)

    # Fig 5: teacher gain distribution and mean DG trend (C)
    eC = ev["C"].copy()
    eC["delta_disc"] = pd.to_numeric(eC["delta_disc"], errors="coerce")
    eC = eC.dropna(subset=["delta_disc"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    acc = eC.loc[eC.gate == 1, "delta_disc"].values
    rej = eC.loc[eC.gate == 0, "delta_disc"].values
    lo, hi = eC["delta_disc"].min(), eC["delta_disc"].max()
    bins = np.linspace(lo, hi, 40)
    if len(acc):
        axes[0].hist(acc, bins=bins, color=COLORS["C"], alpha=0.7, label=f"accepted (n={len(acc)}, mean={acc.mean():+.2f})")
    if len(rej):
        axes[0].hist(rej, bins=bins, color="#999999", alpha=0.7, label=f"rejected (n={len(rej)}, mean={rej.mean():+.2f})")
    axes[0].axvline(0.0, color="k", ls="--", lw=1)
    axes[0].set(xlabel=r"Counterfactual team reward gap $\Delta G$ (H=10, $\gamma$=0.99)",
                ylabel="Number of gating events", title="(a) C arm: distribution of ΔG by gate decision")
    axes[0].legend(fontsize=7)
    eC["ep_bin"] = ((eC["episode"] - 1) // 25) * 25 + 1
    gb = eC.groupby("ep_bin")["delta_disc"].mean()
    axes[1].plot(gb.index + 12, gb.values, marker="o", color=COLORS["C"], lw=1.8)
    axes[1].axhline(0.0, color="k", ls="--", lw=1)
    axes[1].set(xlabel="Training episode (25-episode bin center)", ylabel="Mean ΔG",
                title="(b) C arm: mean counterfactual gain over training")
    for k, lbl in [("d_throughput_reward", "throughput"), ("d_security_reward", "security"),
                   ("d_delay_reward", "delay"), ("d_semantic_penalty", "semantic")]:
        if k in eC.columns:
            g_k = eC.groupby("ep_bin")[k].mean()
            axes[2].plot(g_k.index + 12, g_k.values, marker="o", ms=3, lw=1.4, label=lbl)
    axes[2].axhline(0.0, color="k", ls="--", lw=1)
    axes[2].set(xlabel="Training episode (25-episode bin center)", ylabel="Mean Δ component reward",
                title="(c) C arm: ΔG broken down by reward component")
    axes[2].legend(fontsize=7)
    fig.savefig(REP / "fig5_teacher_gain_distribution.png", dpi=180)
    plt.close(fig)

    # Fig 6: cost comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for a, d in dfs.items():
        ep = d["episode"].values.astype(float)
        axes[0].plot(ep, ep * 80.0, color=COLORS[a], lw=1.8, label=f"{LABELS[a]} (real env steps)")
    for a in ("B", "C"):
        sd = sels.get(a)
        if sd is None:
            continue
        axes[0].plot(sd["episode"].values, sd["episode"].values * 80.0 + sd["extra_sim_steps_cum"].values,
                     color=COLORS[a], ls="--", lw=1.4, label=f"{a}: real + counterfactual sim steps")
    axes[0].set(xlabel="Training episode", ylabel="Cumulative environment steps",
                title="(a) Real vs simulated environment interactions")
    axes[0].legend(fontsize=6)
    for a, d in dfs.items():
        t = d["wall_s"].values.astype(float)
        axes[1].plot(d["episode"].values, t, color=COLORS[a], lw=0.8, alpha=0.35)
        axes[1].plot(d["episode"].values, pd.Series(t).rolling(15, min_periods=3).mean().values,
                     color=COLORS[a], lw=2.0, label=LABELS[a])
    axes[1].set(xlabel="Training episode", ylabel="Wall-clock time per episode (s)",
                title="(b) Per-episode wall-clock time (3 arms run in parallel)")
    axes[1].legend(fontsize=6)
    tot = []
    for a, d in dfs.items():
        t = d["wall_s"].astype(float)
        tot.append(float(np.nansum(t)))
    axes[2].bar(range(len(ARMS)), tot, color=[COLORS[a] for a in ARMS], alpha=0.75)
    for i, v in enumerate(tot):
        axes[2].text(i, v, f"{v/60.0:.1f} min", ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(range(len(ARMS)), [LABELS[a] for a in ARMS], fontsize=7)
    axes[2].set(ylabel="Total training wall-clock time (s)", title="(c) Total training time (200 episodes)")
    fig.savefig(REP / "fig6_cost_comparison.png", dpi=180)
    plt.close(fig)
    print("\nSaved figures to", REP)

    # Fig 7: greedy vs stochastic evaluation at ep200 (diagnostic)
    dg = REP / "diag_greedy_vs_stochastic_ep200.csv"
    if dg.is_file():
        dd = pd.read_csv(dg)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)
        for ax, k, lbl in zip(axes, ["reward", "thr", "soj"],
                              ["Evaluation UAV reward", "Throughput (Mb/episode)", "Completed-task sojourn (s)"]):
            x = np.arange(3)
            w = 0.36
            for j, proto in enumerate(["greedy", "stochastic"]):
                sub = dd[dd.protocol == proto].set_index("arm").loc[list(ARMS)]
                ax.bar(x + (j - 0.5) * w, sub[k].values, width=w,
                       yerr=sub["reward_se"].values if k == "reward" else None,
                       color=("#7f7f7f" if j == 0 else "#2ca02c"), alpha=0.8, label=proto)
            ax.set_xticks(x, ["A", "B", "C"]); ax.set(title=lbl); ax.legend(fontsize=8)
        fig.suptitle("Teacher-removed fixed evaluation at ep200 (48 paired seeds): greedy vs stochastic UAV policy", fontsize=11)
        fig.savefig(REP / "fig7_greedy_vs_stochastic_ep200.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
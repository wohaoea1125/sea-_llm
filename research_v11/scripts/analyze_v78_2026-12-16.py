#!/usr/bin/env python
"""v78 analysis + English scientific figures (stage 1 diagnostics, stage 2 grad/cf,
stage 3 D/E/F training & teacher-removed fixed evaluation).

Usage: python scripts/analyze_v78_2026-12-16.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v78_2026-12-16"
S1 = REP / "stage1_diag"
S2 = REP / "stage2_diag"
S3 = REP / "stage3_eval"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ARMS = ["A", "B", "C", "D", "E", "F"]
RUNS = {"A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0",
        "D": "v78_D_seed0", "E": "v78_E_seed0", "F": "v78_F_seed0"}
LABELS = {"A": "A: MAPPO (no teacher)", "B": "B: uncond, β=0.3",
          "C": "C: gated, β=0.3", "D": "D: uncond, β=0.1905",
          "E": "E: random gate, β=0.3", "F": "F: gated, β=0.1"}
COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c",
          "D": "#9467bd", "E": "#8c564b", "F": "#d62728"}
CKPTS = [10, 50, 100, 150, 200]
THRESHOLDS = [-120, -100, -90, -80, -70, -60]
SRC_S3 = {"stage3_eval": S3, "stage1_diag": S1, "stage2_diag": S2}
for _k, _v in SRC_S3.items():
    _v.mkdir(parents=True, exist_ok=True)


def _glob1(pattern):
    f = sorted(glob.glob(str(pattern)))
    return Path(f[0]) if f else None


# ----------------------------------------------------------------------------
# training curves & summary
# ----------------------------------------------------------------------------
def load_train(arm):
    d = _glob1(ROOT / "runs" / RUNS[arm] / "MAPPO_DDQN_*.csv")
    df = pd.read_csv(d).sort_values("episode").reset_index(drop=True)
    return df


def load_sel(arm):
    p = _glob1(ROOT / "runs" / RUNS[arm] / "selective_diag_*.csv")
    return pd.read_csv(p) if p else None


def roll(x, k=10):
    return pd.Series(x).rolling(k, min_periods=1).mean().values


def first_step(series, thr):
    idx = np.where(series >= thr)[0]
    return int(idx[0] + 1) if len(idx) else np.nan


def train_tables():
    rows = []
    for arm in ARMS:
        df = load_train(arm)
        r = df["uav_episode_reward"].values
        r10 = roll(r, 10)
        row = {"arm": arm, "n_episodes": len(df)}
        for h in (20, 50, 100, 200):
            row[f"mean_reward_ep1_{h}"] = float(r[:h].mean())
            row[f"auc_ep1_{h}"] = float(np.trapz(r[:h]) / h)
        row["last50_mean"] = float(r[-50:].mean())
        row["last20_mean"] = float(r[-20:].mean())
        row["last10_mean"] = float(r[-10:].mean())
        row["best_roll10"] = float(r10.max())
        row["final_roll10"] = float(r10[-1])
        for t in THRESHOLDS:
            row[f"steps_to_roll10_{t}"] = first_step(r10, t)
        for col, nm in [
            ("avg_ssr_msuts_per_s", "ssr"),
            ("total_episode_throughput_mbits", "thr"),
            ("avg_completed_task_sojourn_s", "soj"),
            ("episode_task_completion_fraction", "compl"),
            ("avg_episode_similarity", "sim"),
            ("total_flight_energy_joules", "efly"),
            ("avg_episode_delay", "delay"),
            ("avg_throughput_reward", "r_thr"),
            ("avg_security_reward", "r_sec"),
            ("avg_delay_reward", "r_delay"),
            ("avg_semantic_penalty", "r_sem"),
        ]:
            if col in df.columns:
                row[f"last50_{nm}"] = float(df[col].values[-50:].mean())
        for col, nm in [("avg_security_reward", "r_sec"), ("avg_throughput_reward", "r_thr"),
                        ("avg_delay_reward", "r_delay"), ("avg_semantic_penalty", "r_sem")]:
            if col in df.columns:
                row[f"mean_{nm}"] = float(df[col].mean())
        sd = load_sel(arm)
        if sd is not None and len(sd):
            row["accept_rate_mean"] = float(sd["accepted_events"].sum() / sd["gate_events"].sum())
            row["agreement_mean"] = float(sd["teacher_action_agreement"].mean())
            row["bc_loss_mean"] = float(sd["selective_bc_loss"].dropna().mean())
            row["eff_distill_loss_mean"] = float(sd["effective_distill_loss"].dropna().mean())
            row["distill_grad_norm_mean"] = float(sd["distill_grad_norm"].dropna().mean())
            row["extra_sim_steps"] = int(sd["extra_sim_steps_cum"].iloc[-1]) if "extra_sim_steps_cum" in sd else 0
            row["wall_clock_time_s"] = float(sd["wall_clock_time_s"].sum())
            row["extra_sim_steps"] = int(sd["extra_sim_steps_cum"].iloc[-1]) if "extra_sim_steps_cum" in sd else 0
            row["total_env_interactions"] = int(16000 + row["extra_sim_steps"])
        else:
            row["wall_clock_time_s"] = np.nan
            row["extra_sim_steps"] = 0
            row["total_env_interactions"] = int(16000)
            row.setdefault("accept_rate_mean", np.nan)
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(REP / "train_summary.csv", index=False)
    return summ


# ----------------------------------------------------------------------------
# stage 1 tables
# ----------------------------------------------------------------------------
METRICS_S1 = ["reward", "ssr", "thr", "delay", "sim", "efly", "compl", "soj",
              "ent_norm", "top1", "margin", "chosen_argmax_frac", "unserved_frac",
              "low_served_frac", "unserved_last40_frac", "hhi", "max_share"]


def agg_s1(df, keys):
    g = df.groupby(keys)
    out = g["reward"].agg(n="size", reward="mean", reward_se="sem").reset_index()
    for m in METRICS_S1[1:]:
        if m in df.columns:
            out[m] = g[m].mean().values
            out[m + "_se"] = g[m].sem().values
    return out


def stage1_tables():
    # validate
    v = pd.read_csv(S1 / "validate_ep200.csv")
    va = agg_s1(v, ["arm", "disc_mode", "disc_temp", "cont_mode"])
    va.to_csv(S1 / "validate_summary.csv", index=False)
    # factorial
    f = pd.read_csv(S1 / "factorial_4combo_48seeds.csv")
    fa = agg_s1(f, ["arm", "ckpt", "disc_mode", "cont_mode"])
    fa.to_csv(S1 / "factorial_summary.csv", index=False)
    # paired diffs vs argmax+det baseline within arm/ckpt/seed
    base = f[(f.disc_mode == "argmax") & (f.cont_mode == "det")].set_index(["arm", "ckpt", "reset_seed"])["reward"]
    pv = f.copy()
    pv["reward"] = pv["reward"] - pv.set_index(["arm", "ckpt", "reset_seed"])["reward"].index.map(base)
    pdiff = pv.groupby(["arm", "ckpt", "disc_mode", "cont_mode", "disc_temp"])["reward"].agg(
        d_reward="mean", d_reward_se="sem", n="size").reset_index()
    pdiff = pdiff[~((pdiff.disc_mode == "argmax") & (pdiff.cont_mode == "det"))]
    pdiff.to_csv(S1 / "factorial_paired_vs_argmax_det.csv", index=False)
    # temperature search & confirm
    for tag, fn in (("search", "temp_search_20seeds.csv"), ("confirm", "temp_confirm_40seeds.csv")):
        p = S1 / fn
        if not p.exists():
            print(f"[warn] missing {p}")
            continue
        t = pd.read_csv(p)
        ta = agg_s1(t, ["arm", "ckpt", "disc_mode", "disc_temp"])
        ta.to_csv(S1 / f"temperature_{tag}_summary.csv", index=False)
    return va, fa, pdiff


# ----------------------------------------------------------------------------
# stage 2 tables
# ----------------------------------------------------------------------------
def stage2_tables():
    rows = []
    ck = json.loads((S2 / "grad_diag_ckpt_check.json").read_text())
    mb_curves = {}
    for arm in ("A", "B", "C"):
        p = S2 / f"grad_diag_{arm}_ep10.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rec = d["records"][0]
        mb_curves[arm] = {"mb": rec["mb"], "kl_pre_post": rec["kl_pre_post"],
                          "argmax_change_frac": rec["argmax_change_frac"]}
        row = {"arm": arm, "sel_mode": rec["sel_mode"], "beta_kl": rec["beta_kl"],
               "n_buffer_rows": rec["cnt"], "n_teacher_rows": rec["n_sel_valid_rows"],
               "kl_pre_post": rec["kl_pre_post"], "kl_post_pre": rec["kl_post_pre"],
               "argmax_change_frac": rec["argmax_change_frac"],
               "top1_pre": rec["top1_pre"], "top1_post": rec["top1_post"],
               "logit_std_pre": rec["logit_std_pre"], "logit_std_post": rec["logit_std_post"],
               "n_minibatches": len(rec["mb"])}
        if rec["mb"]:
            for k in rec["mb"][0]:
                row[k] = float(np.mean([m[k] for m in rec["mb"]]))
            row["cosine_min"] = float(np.min([m["cosine"] for m in rec["mb"]]))
            row["cosine_max"] = float(np.max([m["cosine"] for m in rec["mb"]]))
        if arm in ck:
            for k, v in ck[arm].items():
                row["ckpt_" + k] = v
        rows.append(row)
    gd = pd.DataFrame(rows)
    gd.to_csv(S2 / "stage2_first_update_grad.csv", index=False)
    (S2 / "first_update_mb_curves.json").write_text(json.dumps(mb_curves, indent=2))
    # counterfactual check summary
    cfp = S2 / "cf_check_events.csv"
    if cfp.exists():
        cf = pd.read_csv(cfp)
        acc = cf[cf.gate > 0.5]
        locneg = 0
        nvalid = 0
        for i in range(4):
            locneg += int((acc[f"dG_uav{i}"] < 0).sum())
            nvalid += int(acc[f"dG_uav{i}"].notna().sum())
        collisions = int(sum((acc[f"hybrid_collision_uav{i}"] == 1).sum() for i in range(4)))
        summ = {
            "n_events": int(len(cf)), "n_accepted": int(len(acc)),
            "deterministic_repro_exact": bool(np.allclose(cf.dG_H10, cf.dG_rep)),
            "H10_vs_H20_gate_agreement": float((cf.gate == cf.gate_H20).mean()),
            "H10_vs_H20_sign_agreement": float(((cf.dG_H10 > 0) == (cf.dG_H20 > 0)).mean()),
            "corr_H10_H20": float(cf.dG_H10.corr(cf.dG_H20)),
            "policy_seed_only_gate_agreement": float((cf.gate == cf.gate_seed_only).mean()),
            "policy_seed_only_sign_agreement": float(((cf.dG_H10 > 0) == (cf.dG_seed_only > 0)).mean()),
            "corr_H10_seed_only": float(cf.dG_H10.corr(cf.dG_seed_only)),
            "independent_traj_gate_agreement": float((cf.gate == cf.gate_indep).mean()),
            "independent_traj_sign_agreement": float(((cf.dG_H10 > 0) == (cf.gate_indep > 0)).mean()),
            "corr_H10_indep": float(cf.dG_H10.corr(cf.dG_indep)),
            "accepted_mean_dG_H10": float(acc.dG_H10.mean()),
            "accepted_mean_dG_indep": float(acc.dG_indep.mean()),
            "per_uav_decomp_valid": int(nvalid),
            "per_uav_local_negative": int(locneg),
            "per_uav_local_negative_frac": float(locneg / max(nvalid, 1)),
            "hybrid_uid_collisions": int(collisions),
        }
        (S2 / "stage2_cf_summary.json").write_text(json.dumps(summ, indent=2))
    return gd


# ----------------------------------------------------------------------------
# stage 3 fixed-eval summaries & decision tables
# ----------------------------------------------------------------------------
def load_eval_summary(mode):
    p = S3 / f"fixed_eval_{mode}_summary.csv"
    return pd.read_csv(p) if p.exists() else None


def load_eval_scores(mode, arm, ep):
    p = S3 / f"evalseeds_{mode}_{arm}_ep{ep:05d}.csv"
    return pd.read_csv(p) if p.exists() else None


def paired_test(mode, a, b, ep, metric="reward"):
    da = load_eval_scores(mode, a, ep)
    db = load_eval_scores(mode, b, ep)
    if da is None or db is None:
        return None
    m = da[["seed", metric]].merge(db[["seed", metric]], on="seed", suffixes=("_a", "_b"))
    diff = (m[metric + "_a"] - m[metric + "_b"]).values
    t, p = stats.ttest_rel(m[metric + "_a"], m[metric + "_b"])
    return {"comparison": f"{a}-{b}", "mode": mode, "ep": ep, "metric": metric,
            "mean_a": float(m[metric + "_a"].mean()), "mean_b": float(m[metric + "_b"].mean()),
            "diff": float(diff.mean()), "diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "t": float(t), "p": float(p), "n": int(len(diff)),
            "wins": int((diff > 0).sum())}


def stage3_decision_tables():
    rows = []
    for mode in ("greedy", "stochastic"):
        for ep in CKPTS:
            for a, b in [("B", "A"), ("C", "A"), ("D", "A"), ("E", "A"), ("F", "A"),
                         ("C", "D"), ("C", "E"), ("F", "C"), ("C", "B"), ("D", "B"), ("F", "D")]:
                for met in ("reward", "ssr", "thr", "soj", "compl", "efly"):
                    r = paired_test(mode, a, b, ep, met)
                    if r:
                        rows.append(r)
    if rows:
        pd.DataFrame(rows).to_csv(S3 / "stage3_paired_tests.csv", index=False)


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def fig_train(summ):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for arm in ARMS:
        df = load_train(arm)
        r = df["uav_episode_reward"].values
        ep = np.arange(1, len(r) + 1)
        ax[0].plot(ep, r, color=COLORS[arm], alpha=0.18, lw=0.8)
        ax[0].plot(ep, roll(r, 10), color=COLORS[arm], lw=2.0, label=LABELS[arm])
    ax[0].set_xlabel("Training episode")
    ax[0].set_ylabel("Online UAV episode reward")
    ax[0].set_title("(a) Training reward (thin: raw, thick: rolling mean 10)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=7.5, loc="lower right")
    for arm in ARMS:
        df = load_train(arm)
        r = df["uav_episode_reward"].values
        ax[1].plot(np.arange(1, len(r) + 1), np.cumsum(r), color=COLORS[arm], lw=2.0, label=LABELS[arm])
    ax[1].set_xlabel("Training episode")
    ax[1].set_ylabel("Cumulative online reward")
    ax[1].set_title("(b) Cumulative reward (AUC proxy)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_train_reward.png", dpi=150)
    plt.close(fig)

    comps = [("avg_episode_delay", "Avg delay (s)"), ("total_episode_throughput_mbits", "Throughput (Mb)"),
             ("avg_ssr_msuts_per_s", "SSR (Msuts/s)"), ("episode_task_completion_fraction", "Completion fraction"),
             ("avg_completed_task_sojourn_s", "Sojourn (s)"), ("total_flight_energy_joules", "Flight energy (J)"),
             ("avg_delay_reward", "Delay reward"), ("avg_throughput_reward", "Throughput reward"),
             ("avg_security_reward", "Security reward"), ("avg_semantic_penalty", "Semantic penalty")]
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, (col, nm) in zip(axes.ravel(), comps):
        for arm in ARMS:
            df = load_train(arm)
            if col not in df.columns:
                continue
            ax.plot(df["episode"].values, roll(df[col].values, 10), color=COLORS[arm], lw=1.6, label=arm)
        ax.set_title(nm, fontsize=10)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    handles = [plt.Line2D([0], [0], color=COLORS[a], lw=2, label=LABELS[a]) for a in ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG / "fig2_train_components.png", dpi=140)
    plt.close(fig)


def fig_fixed_eval(mode, fname):
    summ = load_eval_summary(mode)
    if summ is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ep = 200
    sub = summ[summ.checkpoint_episode == ep]
    xs = np.arange(len(sub))
    ax[0].bar(xs, sub["reward"].values, yerr=sub["reward_se"].values, capsize=4,
              color=[COLORS[a] for a in sub["arm"]])
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(sub["arm"].values)
    ax[0].set_ylabel("Teacher-removed evaluation reward")
    ax[0].set_title(f"(a) ep200 fixed evaluation ({mode})")
    ax[0].grid(alpha=0.3, axis="y")
    for arm in ARMS:
        s = summ[summ.arm == arm].sort_values("checkpoint_episode")
        if s.empty:
            continue
        ax[1].errorbar(s["checkpoint_episode"], s["reward"], yerr=s["reward_se"],
                       color=COLORS[arm], marker="o", capsize=3, lw=1.8, label=LABELS[arm])
    ax[1].set_xlabel("Checkpoint episode")
    ax[1].set_ylabel("Teacher-removed evaluation reward")
    ax[1].set_title(f"(b) Reward across checkpoints ({mode})")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def fig_gating():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for arm in ["B", "C", "D", "E", "F"]:
        sd = load_sel(arm)
        if sd is None:
            continue
        ep = sd["episode"].values
        acc = (sd["accepted_events"] / sd["gate_events"].clip(lower=1)).rolling(10, min_periods=1).mean().values
        axes[0].plot(ep, acc, color=COLORS[arm], lw=1.8, label=arm)
        axes[1].plot(ep, sd["effective_distill_loss"].astype(float).rolling(5, min_periods=1).mean(),
                     color=COLORS[arm], lw=1.8, label=arm)
        axes[2].plot(ep, sd["distill_grad_norm"].astype(float).rolling(5, min_periods=1).mean(),
                     color=COLORS[arm], lw=1.8, label=arm)
    axes[0].set_title("(a) Realised gate acceptance rate (rolling 10)")
    axes[1].set_title("(b) Effective distillation loss (update eps, rolling 5)")
    axes[2].set_title("(c) Distillation gradient norm (rolling 5)")
    for ax in axes:
        ax.set_xlabel("Training episode")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_teacher_gating_and_distill.png", dpi=150)
    plt.close(fig)


def fig_gain_dist():
    evs = []
    for arm in ["C", "F"]:
        p = ROOT / "runs" / RUNS[arm] / "selective_events.jsonl"
        if p.exists():
            e = pd.read_json(p, lines=True)
            e["arm"] = arm
            evs.append(e)
    if not evs:
        return
    ev = pd.concat(evs, ignore_index=True)
    ev["delta_disc"] = pd.to_numeric(ev["delta_disc"], errors="coerce")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, arm in enumerate(["C", "F"]):
        e = ev[ev.arm == arm].dropna(subset=["delta_disc"])
        if e.empty:
            continue
        acc = e[e.gate > 0.5]["delta_disc"]
        rej = e[e.gate <= 0.5]["delta_disc"]
        bins = np.linspace(-25, 25, 51)
        ax[i].hist(acc, bins=bins, alpha=0.7, color="#2ca02c", label=f"accepted (n={len(acc)}, μ={acc.mean():+.2f})")
        ax[i].hist(rej, bins=bins, alpha=0.6, color="#d62728", label=f"rejected (n={len(rej)}, μ={rej.mean():+.2f})")
        ax[i].axvline(0, color="k", lw=0.8)
        ax[i].set_title(f"Arm {arm}: H=10 team ΔG distribution (400 gate events)")
        ax[i].set_xlabel("ΔG = G_teacher - G_student (discounted)")
        ax[i].set_ylabel("Count")
        ax[i].legend(fontsize=8)
        ax[i].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_teacher_gain_distribution.png", dpi=150)
    plt.close(fig)


def fig_cost(summ):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    xs = np.arange(len(summ))
    ax[0].bar(xs - 0.2, summ["total_env_interactions"].values / 1000.0, width=0.4,
              color=[COLORS[a] for a in summ["arm"]], label="total env interactions (k)")
    ax[0].bar(xs + 0.2, summ["extra_sim_steps"].values / 1000.0, width=0.4,
              color="#7f7f7f", label="extra counterfactual sim steps (k)")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(summ["arm"].values)
    ax[0].set_ylabel("Thousand environment steps")
    ax[0].set_title("(a) Environment interaction budget")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")
    wall = summ["wall_clock_time_s"].values
    ax[1].bar(xs, wall, color=[COLORS[a] for a in summ["arm"]])
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(summ["arm"].values)
    ax[1].set_ylabel("Training wall-clock time (s)")
    ax[1].set_title("(b) Wall-clock time (200 episodes, 0 LLM API)")
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_cost_comparison.png", dpi=150)
    plt.close(fig)


def fig_stage1():
    p = S1 / "factorial_summary.csv"
    if p.exists():
        fa = pd.read_csv(p)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
        combos = [("argmax", "det", "UE argmax + cont det (greedy)", "-"),
                  ("argmax", "stoch", "UE argmax + cont stoch", "--"),
                  ("temp", "det", "UE sample(T=1) + cont det", "-"),
                  ("temp", "stoch", "UE sample(T=1) + cont stoch (stochastic)", "--")]
        markers = {"argmax_det": "o", "argmax_stoch": "s", "temp_det": "^", "temp_stoch": "D"}
        for ax, arm in zip(axes, ["A", "B", "C"]):
            for dm, cm, lab, ls in combos:
                s = fa[(fa.arm == arm) & (fa.disc_mode == dm) & (fa.cont_mode == cm)].sort_values("ckpt")
                if s.empty:
                    continue
                ax.errorbar(s["ckpt"], s["reward"], yerr=s["reward_se"], color=COLORS[arm],
                            marker=markers[f"{dm}_{cm}"], ls=ls, capsize=3, lw=1.6, label=lab)
            ax.set_title(f"Arm {arm}: action-head factorial")
            ax.set_xlabel("Checkpoint episode")
            ax.set_ylabel("Teacher-removed eval reward (48 seeds)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "fig8_stage1_action_head_factorial.png", dpi=150)
        plt.close(fig)

    ts, tc = S1 / "temperature_search_summary.csv", S1 / "temperature_confirm_summary.csv"
    if ts.exists() and tc.exists():
        a_ts, a_tc = pd.read_csv(ts), pd.read_csv(tc)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, arm in zip(axes, ["A", "B", "C"]):
            for df, mk, ls, tag, alpha in ((a_ts, "o", "--", "search (20 seeds)", 0.55),
                                           (a_tc, "s", "-", "confirm (40 seeds)", 1.0)):
                s = df[(df.arm == arm) & (df.ckpt == 200)]
                base = s[s.disc_mode == "argmax"].iloc[0]
                t = s[s.disc_mode == "temp"].sort_values("disc_temp")
                ax.errorbar(t["disc_temp"], t["reward"], yerr=t["reward_se"], color=COLORS[arm],
                            marker=mk, ls=ls, capsize=3, alpha=alpha, label=f"{arm} {tag}")
                ax.axhline(base["reward"], color=COLORS[arm], ls=":", lw=1.0, alpha=alpha)
                ax.scatter([0.0], [base["reward"]], color=COLORS[arm], marker="x", alpha=alpha)
            ax.set_xlabel("UE-head sampling temperature (0 = argmax)")
            ax.set_ylabel("Teacher-removed eval reward at ep200")
            ax.set_title(f"Arm {arm}: UE temperature scan (cont = det)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "fig9_stage1_temperature.png", dpi=150)
        plt.close(fig)


def fig_stage2():
    p = S2 / "first_update_mb_curves.json"
    if p.exists():
        d = json.loads(p.read_text())
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for arm in ("B", "C"):
            mb = d[arm]["mb"]
            x = np.arange(1, len(mb) + 1)
            axes[0].plot(x, [m["gn_ppo"] for m in mb], color=COLORS[arm], label=f"{arm} PPO grad")
            axes[0].plot(x, [m["gn_sel"] for m in mb], color=COLORS[arm], ls="--", label=f"{arm} distill grad")
            axes[1].plot(x, [m["ratio"] for m in mb], color=COLORS[arm], label=f"{arm} ratio")
            axes[2].plot(x, [m["cosine"] for m in mb], color=COLORS[arm], label=f"{arm} cosine")
        axes[0].set_title("(a) First PPO update: grad norms (full actor)")
        axes[1].set_title("(b) ||g_distill|| / ||g_PPO|| per minibatch")
        axes[2].set_title("(c) cosine(g_PPO, g_distill) per minibatch")
        for ax in axes:
            ax.set_xlabel("Minibatch index (1..20)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[2].axhline(0, color="k", lw=0.6)
        fig.tight_layout()
        fig.savefig(FIG / "fig10_stage2_first_update_gradients.png", dpi=150)
        plt.close(fig)


def main():
    summ = train_tables()
    stage1_tables()
    stage2_tables()
    stage3_decision_tables()
    fig_train(summ)
    fig_fixed_eval("greedy", "fig3_fixed_eval_greedy.png")
    fig_fixed_eval("stochastic", "fig4_fixed_eval_stochastic.png")
    fig_gating()
    fig_gain_dist()
    fig_cost(summ)
    fig_stage1()
    fig_stage2()
    print("[analyze] done")
    print(summ[["arm", "last50_mean", "last20_mean", "auc_ep1_200", "accept_rate_mean",
                "eff_distill_loss_mean", "distill_grad_norm_mean", "extra_sim_steps", "wall_clock_time_s"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
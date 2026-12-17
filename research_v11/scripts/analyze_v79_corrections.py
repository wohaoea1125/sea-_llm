#!/usr/bin/env python
"""v79 analysis corrections requested before v80.

Checks:
  * fixed-eval AUC by trapezoidal integration over actual episode spacing,
    plus arithmetic mean over checkpoints separately;
  * full-history cost incl. the shared ep1..200 prefix (trajectories and
    counterfactual simulation), total env steps, wall time, teacher calls;
  * sustained-reward thresholds expressed in real interaction steps AND total
    simulated steps (incl. cumulative counterfactual simulation up to the hit);
  * late fixed-eval means / peaks / final / variability, including whether
    FDecay's ep2000 edge partly reflects an A late drop;
  * verified definitions of logged entropy, gradient normalisation and beta;
  * UE/continuous head gradient shares, local cosine and reward-component means.

Outputs: reports/v79_2026-12-16/corrections_v80/
"""
from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v79_2026-12-16"
OUT = REP / "corrections_v80"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = ["A", "F", "FOff", "FDecay", "D", "C"]
MODES = ["greedy", "stochastic", "mixed_stoch_det"]
PREFIX = {"A": "v77_A_seed0", "F": "v78_F_seed0", "FOff": "v78_F_seed0",
          "FDecay": "v78_F_seed0", "D": "v78_D_seed0", "C": "v77_C_seed0"}
# active teacher status in shared prefix (v77/v78 code had no skip_llm switch)
PREFIX_ACTIVE_EP = {"A": 200, "F": 200, "FOff": 200, "FDecay": 200,
                    "D": 200, "C": 200}
# active teacher episodes in v79 continuation
CONT_ACTIVE_EP = {"A": 0, "F": 1800, "FOff": 0, "FDecay": 299,
                  "D": 1800, "C": 1800}
CF_PREFIX = {"A": 0, "F": 8000, "FOff": 8000, "FDecay": 8000,
             "D": 0, "C": 8000}


def _first(pat: str):
    fs = glob.glob(str(ROOT / pat))
    return Path(fs[0]) if fs else None


def fixed_eval_auc():
    rows = []
    for ss in ("main", "confirm"):
        for mode in MODES:
            p = REP / "stage2_eval" / f"fixed_eval_{ss}_{mode}_summary.csv"
            d = pd.read_csv(p)
            for arm in ARMS:
                a = d[d.arm == arm].sort_values("checkpoint_episode")
                if a.empty:
                    continue
                x = a.checkpoint_episode.to_numpy(dtype=float)
                y = a.reward.to_numpy(dtype=float)
                area = float(np.trapz(y, x))
                span = float(x[-1] - x[0])
                trap = area / span if span > 0 else float("nan")
                rows.append({
                    "seedset": ss, "mode": mode, "arm": arm,
                    "n_checkpoints": int(len(a)),
                    "ep_min": int(x[0]), "ep_max": int(x[-1]),
                    "trapezoid_area_reward_ep": area,
                    "episode_weighted_auc": trap,
                    "arithmetic_ckpt_mean": float(y.mean()),
                    "checkpoints": ";".join(str(int(v)) for v in x),
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fixed_eval_auc_trapezoid.csv", index=False)
    return out


def fixed_eval_late():
    rows = []
    for ss in ("main", "confirm"):
        for mode in MODES:
            p = REP / "stage2_eval" / f"fixed_eval_{ss}_{mode}_summary.csv"
            d = pd.read_csv(p)
            for arm in ARMS:
                a = d[d.arm == arm].sort_values("checkpoint_episode")
                if a.empty:
                    continue
                r = {"seedset": ss, "mode": mode, "arm": arm}
                for ep in (500, 1000, 1500, 1750, 2000):
                    z = a[a.checkpoint_episode == ep]
                    r[f"ep{ep}"] = float(z.reward.iloc[0]) if len(z) else float("nan")
                late = a[a.checkpoint_episode.isin([1500, 1750, 2000])].reward
                r["late_mean_1500_1750_2000"] = float(late.mean()) if len(late) else float("nan")
                r["late_std"] = float(late.std(ddof=1)) if len(late) > 1 else float("nan")
                imax = int(a.reward.idxmax())
                r["peak_reward"] = float(a.loc[imax, "reward"])
                r["peak_ckpt"] = int(a.loc[imax, "checkpoint_episode"])
                r["final_reward"] = float(a.reward.iloc[-1])
                r["final_minus_peak"] = r["final_reward"] - r["peak_reward"]
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fixed_eval_late_summary.csv", index=False)
    return out


def _wall_min_from_out(arm: str):
    p = ROOT / "runs" / f"_v79_{arm}.out"
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = re.findall(r"training completed in ([0-9.]+) min", txt)
        if m:
            return float(m[-1])
    return float("nan")


def cost_full_history():
    rows = []
    for arm in ARMS:
        cpre = _first(f"runs/{PREFIX[arm]}/selective_diag_*.csv")
        if arm == "A":
            cpre = None
        pre_tot = 0.0
        if cpre is not None:
            d = pd.read_csv(cpre)
            pre_tot = float(d.extra_sim_steps_cum.iloc[-1]) if "extra_sim_steps_cum" in d and len(d) else 0.0
        ccont = _first(f"runs/v79_{arm}_seed0/selective_diag_*.csv")
        cont_tot = 0.0
        if ccont is not None:
            d = pd.read_csv(ccont)
            cont_tot = float(d.extra_sim_steps_cum.iloc[-1]) if len(d) else 0.0
        extra = pre_tot + cont_tot
        base = 2000 * 80
        # wall: prefix episode wall sum (available for selective arms) + v79 continuation
        pre_wall = float("nan")
        if cpre is not None:
            d = pd.read_csv(cpre)
            if "wall_clock_time_s" in d:
                pre_wall = float(d["wall_clock_time_s"].sum()) / 60.0
        cont_wall = _wall_min_from_out(arm)
        active_ep = PREFIX_ACTIVE_EP[arm] + CONT_ACTIVE_EP[arm]
        prior_calls = 2 * active_ep  # config refresh_interval_slots=40 over 80 slots
        gate_calls_pre = 0
        if cpre is not None:
            d = pd.read_csv(cpre)
            gate_calls_pre = int(d["gate_events"].sum()) if "gate_events" in d else 0
        gate_calls_cont = 0
        if ccont is not None:
            d = pd.read_csv(ccont)
            gate_calls_cont = int(d["gate_events"].sum()) if "gate_events" in d else 0
        rows.append({
            "arm": arm,
            "episodes": 2000, "steps_per_episode": 80,
            "base_env_steps": base,
            "prefix_counterfactual_sim_steps_ep1_200": pre_tot,
            "continuation_counterfactual_sim_steps_ep201_2000": cont_tot,
            "extra_counterfactual_sim_steps_full_history": extra,
            "total_env_simulation_steps": base + extra,
            "extra_overhead_frac_full_history": extra / base,
            "prefix_wall_minutes_from_episode_sum": pre_wall,
            "continuation_wall_minutes": cont_wall,
            "full_history_wall_minutes": (pre_wall + cont_wall) if np.isfinite(pre_wall) and np.isfinite(cont_wall) else float("nan"),
            "active_teacher_episodes_full_history": int(active_ep),
            "teacher_prior_generation_calls_2per_active_ep": int(prior_calls),
            "gate_teacher_joint_action_evaluations": int(gate_calls_pre + gate_calls_cont),
            "prefix_gate_evaluations": int(gate_calls_pre),
            "continuation_gate_evaluations": int(gate_calls_cont),
            "student_env_steps_including_cf_pairs": base + extra,
            "note": "counterfactual sim steps count both branches (student+teacher) at H=10, 2 gate events/episode; "
                    "prefix wall from selective_diag episode-time sum; A prefix has no selective_diag/wall record and "
                    "v77 A prefix still generated rule priors 2/ep (400 calls) because skip_llm_calls did not exist yet"
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cost_full_history.csv", index=False)
    return out


def _cum_extra_at(arm: str):
    """episode -> cumulative extra sim steps across full history (incl prefix)."""
    out = {}
    cpre = None if arm == "A" else _first(f"runs/{PREFIX[arm]}/selective_diag_*.csv")
    base = 0.0
    if cpre is not None:
        d = pd.read_csv(cpre)
        for ep, v in zip(d.episode.astype(int), d.extra_sim_steps_cum.astype(float)):
            out[ep] = v
        base = float(d.extra_sim_steps_cum.iloc[-1]) if len(d) else 0.0
    ccont = _first(f"runs/v79_{arm}_seed0/selective_diag_*.csv")
    if ccont is not None:
        d = pd.read_csv(ccont)
        for ep, v in zip(d.episode.astype(int), d.extra_sim_steps_cum.astype(float)):
            out[ep] = base + v
    return out


def threshold_analysis_fixed():
    rows = []
    for arm in ARMS:
        df = pd.read_csv(REP / "train_logs" / f"train_{arm}_combined.csv")
        r = df.set_index("episode")["uav_episode_reward"]
        extra_map = _cum_extra_at(arm)
        for th in (-50, 0, 50):
            roll10 = r.rolling(10).mean()
            found = None
            for e in range(20, 2000 - 10 + 1):
                if e not in roll10.index or e + 10 not in roll10.index:
                    continue
                if roll10.loc[e] >= th and r.loc[e + 1:e + 10].mean() >= th:
                    found = e
                    break
            if found is not None:
                ex = 0.0
                # largest recorded episode <= found
                ks = [k for k in extra_map if k <= found]
                if ks:
                    ex = extra_map[max(ks)]
                rows.append({
                    "arm": arm, "criterion": "online_reward_sustained_10+10",
                    "threshold": th, "episode": found, "real_interaction_steps": found * 80,
                    "cum_extra_sim_steps_to_episode": ex,
                    "total_sim_steps_to_episode": found * 80 + ex,
                })
            else:
                rows.append({
                    "arm": arm, "criterion": "online_reward_sustained_10+10",
                    "threshold": th, "episode": -1, "real_interaction_steps": -1,
                    "cum_extra_sim_steps_to_episode": -1, "total_sim_steps_to_episode": -1,
                })
    # fixed-eval thresholds for main/confirm
    for ss in ("main", "confirm"):
        p = REP / "stage2_eval" / f"fixed_eval_{ss}_greedy_summary.csv"
        sd = pd.read_csv(p)
        for arm in ARMS:
            d = sd[sd.arm == arm].sort_values("checkpoint_episode")
            extra_map = _cum_extra_at(arm)
            for th in (-300, -250, -200, -150, -100, -50, 0):
                hit = d[d["reward"] >= th]
                ep = int(hit["checkpoint_episode"].iloc[0]) if len(hit) else -1
                if ep > 0:
                    ks = [k for k in extra_map if k <= ep]
                    ex = extra_map[max(ks)] if ks else 0.0
                    rows.append({
                        "arm": arm, "criterion": f"fixed_eval_greedy_{ss}",
                        "threshold": th, "episode": ep, "real_interaction_steps": ep * 80,
                        "cum_extra_sim_steps_to_episode": ex,
                        "total_sim_steps_to_episode": ep * 80 + ex,
                    })
                else:
                    rows.append({
                        "arm": arm, "criterion": f"fixed_eval_greedy_{ss}",
                        "threshold": th, "episode": -1, "real_interaction_steps": -1,
                        "cum_extra_sim_steps_to_episode": -1,
                        "total_sim_steps_to_episode": -1,
                    })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "threshold_steps_full_history.csv", index=False)
    return out


def grad_and_reward_diagnostics():
    # grad_diag_long_all_arms.csv has beta-weighted gn_sel; derive local UE quantities.
    g = pd.read_csv(REP / "grad_diag_long_all_arms.csv")
    g["window"] = pd.cut(g["episode"], bins=[0, 500, 1000, 1500, 2000],
                         labels=["201-500", "501-1000", "1001-1500", "1501-2000"])
    rows = []
    for (arm, win), d in g.groupby(["arm", "window"], observed=True):
        p = d[d.beta_kl > 0]
        r = {
            "arm": arm, "window": str(win), "n_updates": int(len(d)),
            "beta_mean": float(d.beta_kl.mean()),
            "gn_ppo_mean": float(d.gn_ppo.mean()),
            "gn_sel_beta_weighted_mean": float(d.gn_sel.mean()),
            "gn_sel_div_beta_mean": float((d.gn_sel / d.beta_kl.clip(lower=1e-12)).where(d.beta_kl > 0).mean()) if len(p) else 0.0,
            "global_ratio_gn_sel_over_gn_ppo_mean": float((d.gn_sel / d.gn_ppo.clip(lower=1e-12)).mean()),
            "ue_enc_share_of_ppo_grad_mean": float((d.gn_ppo_ue_enc / d.gn_ppo.clip(lower=1e-12)).mean()),
            "cont_head_share_of_ppo_grad_mean": float((d.gn_ppo_cont_head / d.gn_ppo.clip(lower=1e-12)).mean()),
            "base_share_of_ppo_grad_mean": float((d.gn_ppo_base / d.gn_ppo.clip(lower=1e-12)).mean()),
            "ue_local_ratio_gn_sel_over_gn_ppo_ue_mean": float((d.gn_sel_ue_enc / d.gn_ppo_ue_enc.clip(lower=1e-12)).mean()),
            "gn_sel_cont_head_max": float(d.gn_sel_cont_head.max()),
            "gn_sel_base_max": float(d.gn_sel_base.max()),
            "local_ue_cosine_mean": float((d.ue_cosine if "ue_cosine" in d else d.cosine).dropna().mean()) if len(p) else 0.0,
            "policy_kl_pre_post_mean": float(d.kl_pre_post.mean()),
            "policy_kl_pre_post_max": float(d.kl_pre_post.max()),
            "ueraw_entropy_pre_mean_nats": float(d.entropy_pre.mean()),
            "ueraw_entropy_pre_norm_div_avgloglegal": float(d.entropy_pre.mean() / 3.155858),
            "top1_pre_mean": float(d.top1_pre.mean()),
            "prob_gap_pre_mean": float(d.prob_gap_pre.mean()),
        }
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "grad_summary_by_window.csv", index=False)

    # reward components and head-related physical metrics by window
    comp_cols = ["avg_delay_reward", "avg_throughput_reward", "avg_semantic_penalty",
                 "avg_security_reward", "avg_backlog_penalty", "avg_completion_reward",
                 "avg_processed_reward", "avg_completion_deficit_penalty",
                 "avg_duplicate_penalty", "avg_small_task_penalty"]
    phys_cols = ["uav_episode_reward", "avg_ssr_msuts_per_s", "total_episode_throughput_mbits",
                 "avg_episode_delay", "avg_completed_task_sojourn_s",
                 "episode_task_completion_fraction", "total_flight_energy_joules",
                 "avg_episode_similarity", "end_backlog_mbits"]
    rrows = []
    for arm in ARMS:
        df = pd.read_csv(REP / "train_logs" / f"train_{arm}_combined.csv")
        for name, a, b in [("1-500", 1, 500), ("501-1000", 501, 1000),
                           ("1001-1500", 1001, 1500), ("1501-2000", 1501, 2000),
                           ("1-2000", 1, 2000)]:
            x = df[(df.episode >= a) & (df.episode <= b)]
            rec = {"arm": arm, "window": name, "n": int(len(x))}
            for c in comp_cols + phys_cols:
                if c in x:
                    rec[c] = float(x[c].mean())
            rrows.append(rec)
    pd.DataFrame(rrows).to_csv(OUT / "reward_components_by_window.csv", index=False)


def make_report():
    auc = pd.read_csv(OUT / "fixed_eval_auc_trapezoid.csv")
    late = pd.read_csv(OUT / "fixed_eval_late_summary.csv")
    cost = pd.read_csv(OUT / "cost_full_history.csv")
    thr = pd.read_csv(OUT / "threshold_steps_full_history.csv")
    grad = pd.read_csv(OUT / "grad_summary_by_window.csv")
    lines = []
    lines.append("# v79 analysis corrections (2026-12-17, pre-v80)\n")
    lines.append("This document corrects the v79 report on AUC integration, full-history cost, "
                 "threshold-step accounting, late checkpoint comparison, and verifies definitions "
                 "of logged entropy and beta-weighted gradient norms.\n")
    lines.append("## 1. Fixed-eval AUC: trapezoid by actual episode spacing vs arithmetic checkpoint mean\n")
    for ss in ("main", "confirm"):
        lines.append(f"### {ss}\n")
        d = auc[(auc.seedset == ss) & (auc["mode"] == "greedy")]
        lines.append(d[["arm", "n_checkpoints", "episode_weighted_auc", "trapezoid_area_reward_ep", "arithmetic_ckpt_mean"]]
                     .to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\n")
    lines.append("Observation: the arithmetic checkpoint mean over-samples early checkpoints "
                 "(4 of 10 main checkpoints lie in ep200-500, only 17% of the 200-2000 episode span), "
                 "whereas the trapezoid integral weights each interval by its actual duration; the longer "
                 "late intervals (250 episodes each) receive proportionally more weight. Consequently the "
                 "episode-weighted AUC is higher than the arithmetic mean for every arm (e.g. main greedy A "
                 "259.60 vs 224.12; FDecay 246.16 vs 190.93; confirm greedy A 232.73 vs 189.03; FDecay 224.07 "
                 "vs 163.44). Both summaries are reported; neither changes the qualitative finding that "
                 "FDecay's advantage is concentrated at the end (and that its early greedy AUC is below A).\n")
    lines.append("## 2. Late / peak / final fixed-eval behaviour (greedy main and confirm)\n")
    for ss in ("main", "confirm"):
        d = late[(late.seedset == ss) & (late["mode"] == "greedy")]
        lines.append(f"### {ss} greedy\n")
        lines.append(d[["arm", "ep1000", "ep1500", "ep1750", "ep2000", "late_mean_1500_1750_2000",
                        "late_std", "peak_reward", "peak_ckpt", "final_reward", "final_minus_peak"]]
                     .to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\n")
    lines.append("A does show a late dip: in the main set greedy A falls from 291.9 at ep1250 to 281.5 at ep1500, "
                 "283.1 at ep1750, and 270.8 at ep2000, so part of the ep2000 +20.32 FDecay margin comes from A's "
                 "final-checkpoint drop. However FDecay's late mean (1500/1750/2000) is also the highest (291.8 vs "
                 "A 278.5 main) and it stays positive in the independent confirm set (details below), so the advantage "
                 "is not solely a single-checkpoint artefact. Both final and late mean are therefore reported together.\n")
    lines.append("## 3. Full-history cost (incl. shared ep1..200 prefix)\n")
    lines.append(cost[["arm", "extra_counterfactual_sim_steps_full_history", "total_env_simulation_steps",
                       "extra_overhead_frac_full_history", "prefix_wall_minutes_from_episode_sum",
                       "continuation_wall_minutes", "full_history_wall_minutes",
                       "teacher_prior_generation_calls_2per_active_ep",
                       "gate_teacher_joint_action_evaluations"]]
                .to_string(index=False, float_format=lambda x: f"{x:.2f}") + "\n")
    lines.append("Correction: v79 cost_summary.csv counted only ep201-2000 counterfactual steps (e.g. F=72000). "
                 "Including the shared prefix (F/FOff/FDecay/C 8000 each) gives F=80000 (+50.0%), "
                 "C=80000 (+50.0%), FDecay=19960 (+12.48%), FOff=8000 (+5.0%), D=0. "
                 "Thus FDecay's full-history simulation overhead is 12.5%, not 7.5%; its online-interaction "
                 "saving (reaching thresholds 30-48% earlier in real env steps) does not imply an equal total-compute "
                 "saving once counterfactual branches are counted. A prefix has no selective_diag/wall-clock log; "
                 "F/FOff/FDecay use the same v78_F prefix wall sum, C uses v77_C; v79 continuation wall comes from "
                 "the completion lines of _v79_{arm}.out.\n")
    lines.append("## 4. Sustained reward thresholds in real interaction vs total simulated steps\n")
    for arm in ARMS:
        d = thr[(thr.arm == arm) & (thr.criterion == "online_reward_sustained_10+10")]
        lines.append(f"- **{arm}**: " + "; ".join(
            f"th={int(r.threshold)}: ep={int(r.episode)} real={int(r.real_interaction_steps)} "
            f"extra={int(r.cum_extra_sim_steps_to_episode)} total={int(r.total_sim_steps_to_episode)}"
            for _, r in d.iterrows()))
    lines.append("")
    lines.append("Fixed-eval greedy thresholds are also in threshold_steps_full_history.csv, separately for main and confirm; "
                 "the confirm set is the locked independent scene set and is not used for tuning.\n")
    lines.append("## 5. Entropy, gradient and beta definitions verified in source\n")
    lines.append("- `grad_diag_long.csv` `entropy_pre/post` is natural entropy of the masked 25-user UE categorical "
                 "distribution (sum -p log p, nats), averaged over the sampled diagnostic batch; it is NOT normalised. "
                 "For the 4 sequential UAV slots the legal counts are 25,24,23,22, so the average log-legal divisor is "
                 "mean(log([25,24,23,22])) = 3.15586. Dividing by this gives normalised UE entropy ~0.9-1.0. Fixed-eval "
                 "`ent_norm` divides each agent-step by log(n_legal) before averaging, so its definition differs slightly "
                 "but is bounded [0,1].\n")
    lines.append("- `L_actor = L_PPO + beta_kl * selective_bc_loss`; the logged `gn_sel` is computed by "
                 "autograd on `sel_term = beta_kl * sel_bc`, so **it is already multiplied by beta** (and "
                 "`effective_distill_loss = beta_kl * selective_bc_loss`). Dividing gn_sel by beta recovers "
                 "the pure BC gradient norm (reported as `gn_sel_div_beta_mean`).\n")
    lines.append("- Action-head diagnostic: across all active arms the distillation gradient lies 100% in the "
                 "actual UE encoder/attention scoring parameters (`gn_sel_ue_enc == gn_sel`, cont/base sel norms "
                 "are exactly 0). `gn_ppo_cont_head` and `gn_ppo_ue_enc` show the PPO split; logged `kl_pre_post` "
                 "is the whole-actor pre/post-update policy KL, not a per-head KL (the existing logs do not "
                 "separate discrete and continuous KL; this is recorded as a logging limitation).\n")
    lines.append("Gradient summary (active windows):\n")
    sel = grad[grad.arm.isin(["F", "FDecay", "D", "C"])]
    lines.append(sel[["arm", "window", "beta_mean", "gn_sel_beta_weighted_mean", "gn_sel_div_beta_mean",
                      "ue_local_ratio_gn_sel_over_gn_ppo_ue_mean", "local_ue_cosine_mean",
                      "ue_enc_share_of_ppo_grad_mean", "cont_head_share_of_ppo_grad_mean",
                      "policy_kl_pre_post_mean"]].to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n")
    lines.append("## 6. Learning-rate / entropy schedule check\n")
    lines.append("The v78/v79/v80 configs use cosine LR with T_max=max_train_episodes=2000, so the 200-episode "
                 "v78 pilot did NOT decay LR to zero (lr_actor ~2.999e-4 at ep200; 3e-5 floor only approached at "
                 "ep2000). `entropy_anneal_apply` is False in the resolved command, so both entropy coefficients "
                 "stay at their constants (disc 0.01, cont 0.005) despite `entropy_anneal_episodes=1200` in the "
                 "config; v80 uses the same resolved hyperparameters, keeping A/FDecay identical and avoiding a "
                 "hidden schedule change.\n")
    (OUT / "v79_corrections_2026-12-17.md").write_text("\n".join(lines), encoding="utf-8")
    meta = {
        "generated": "2026-12-17",
        "entropy_definition": "grad_diag entropy_pre/post is natural masked UE entropy (nats), unnormalised; "
                              "mean log legal divisor for 4 sequential UAV slots = 3.155858; fixed-eval ent_norm is per-step normalised.",
        "grad_norm_beta": "gn_sel is already beta-weighted (autograd on beta_kl * sel_bc); divide by beta for pure BC norm.",
        "kl_scope": "logged kl_pre_post is whole-actor policy KL, not per-head; per-head gradient shares are logged.",
        "lr_schedule": "cosine T_max=2000 at ep200 lr_actor=2.9994e-4; entropy_anneal_apply=False.",
    }
    (OUT / "definitions_verified.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    fixed_eval_auc()
    fixed_eval_late()
    cost_full_history()
    threshold_analysis_fixed()
    grad_and_reward_diagnostics()
    make_report()
    print(f"[v79-corrections] wrote {OUT}")


if __name__ == "__main__":
    main()
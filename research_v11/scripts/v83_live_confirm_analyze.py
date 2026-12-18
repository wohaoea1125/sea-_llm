#!/usr/bin/env python
"""Analyze v83-Live independent confirmation (zero API), apply prereg criteria."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import v83_scoring_teacher as T  # noqa: E402

LIVE = ROOT / "reports" / "v83_live_2026-12-18"
CONF = LIVE / "confirm"
ALL = ["mappo_greedy", "mappo_sampled", "random_legal", "t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"]
SHORT = {"mappo_greedy": "T0 MAPPO greedy", "mappo_sampled": "T1 MAPPO sampled", "random_legal": "T2 Random legal",
         "t6_human_score": "T6 Human-designed Score", "t7_search_score": "T7 Search-tuned Score",
         "t8_llm_score": "T8 Real LLM Score (frozen)", "t8_static": "T8-static (rules off)"}
PRIMARY = ["mappo_greedy", "mappo_sampled", "random_legal", "t6_human_score", "t7_search_score", "t8_llm_score"]


def boot_ci(df, col, clusters=("train_seed", "ckpt_ep"), n_boot=5000, seed=20261222):
    rng = np.random.default_rng(seed)
    d = df.copy()
    cols = list(clusters)
    d["_cl"] = d[cols].astype(str).agg("|".join, axis=1)
    agg = d.groupby("_cl")[col].agg(["sum", "count"]).reset_index()
    sums = agg["sum"].to_numpy(float); cnts = agg["count"].to_numpy(float)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    bs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"mean": float(df[col].mean()), "ci95_low": float(np.percentile(bs, 2.5)),
            "ci95_high": float(np.percentile(bs, 97.5)), "n_clusters": int(len(agg)),
            "cluster": "+".join(cols)}


def pair_stats(df, col, pairs, kind, meta):
    piv = df.pivot_table(index="state_idx", columns="teacher", values=col)
    rows, stats = [], {}
    for a, b in pairs:
        d = (piv[a] - piv[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff")
        vr = boot_ci(d, "diff", clusters=("train_seed",))
        rec = {**v, "student_run_boot_ci": [vr["ci95_low"], vr["ci95_high"]],
               "positive_pair_rate": float((d["diff"] > 0).mean()),
               "win_states": int((d["diff"] > 0).sum()), "loss_states": int((d["diff"] < 0).sum())}
        stats[f"{kind}_{a}_minus_{b}"] = rec
        rows.append({"kind": kind, "teacher_a": a, "teacher_b": b, **rec})
    return pd.DataFrame(rows), stats


def main() -> int:
    raw = pd.read_csv(CONF / "confirm_cand_raw72.csv")
    gate = pd.read_csv(CONF / "confirm_gate72.csv")
    raw["label"] = raw.teacher.map(SHORT); gate["label"] = gate.teacher.map(SHORT)
    states = [json.loads(l) for l in (CONF / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t8 = json.loads((LIVE / "t8_real_result.json").read_text(encoding="utf-8"))["policy"]

    rows = []
    for t in ALL:
        g = raw[raw.teacher == t]
        rows.append({
            "teacher": t, "label": SHORT[t], "n_states": len(g),
            "mean_delta_g": g.delta_g_mean.mean(), "median_state_mean": g.delta_g_mean.median(),
            "median_stream_delta": g.delta_g_median.mean(), "std_across_states": g.delta_g_mean.std(ddof=1),
            "mean_p10": g.delta_g_p10.mean(), "worst_state_mean": g.delta_g_mean.min(),
            "best_state_mean": g.delta_g_mean.max(),
            "positive_state_rate": (g.delta_g_mean > 0).mean(), "positive_stream_rate": g.positive_stream_rate.mean(),
            "uid_legality_rate": g.legality_rate.mean(), "internal_conflict_rate": g.internal_uid_conflict_rate.mean(),
            "agreement_agent_greedy": g.uid_agreement_per_agent_greedy.mean(),
            "exact_joint_match_greedy": g.exact_joint_match_greedy.mean(),
            "mean_within_state_stream_sd": g.delta_g_std_across_streams.mean(),
        })
    rs = pd.DataFrame(rows).set_index("teacher").loc[ALL].reset_index()
    rs.to_csv(CONF / "confirm_summary.csv", index=False)

    grows = []
    for t in ALL:
        g = gate[gate.teacher == t]; n = len(g)
        k_o = int(g.orig_gate_bit.sum()); k_d = int(g.deploy_gate_bit.sum())
        acc_d = g[g.deploy_gate_bit == 1]
        grows.append({
            "teacher": t, "label": SHORT[t], "n_states": n,
            "oracle_accept_rate": g.oracle_bit.mean(), "orig_accept_rate": g.orig_gate_bit.mean(),
            "deploy_accept_rate": g.deploy_gate_bit.mean(),
            "orig_false_accept_rate": g.false_accept_orig.mean(), "orig_false_reject_rate": g.false_reject_orig.mean(),
            "deploy_false_accept_rate": g.false_accept_deploy.mean(), "deploy_false_reject_rate": g.false_reject_deploy.mean(),
            "net_original_gate": g.net_original_gate.mean(), "net_deploy_gate": g.net_deploy_gate.mean(),
            "net_oracle_unrestricted": g.net_oracle.mean(),
            "accepted_mean_deploy_conditional": acc_d.verification_mean_delta.mean() if len(acc_d) else np.nan,
            "accepted_negative_rate_deploy": (acc_d.verification_mean_delta < 0).mean() if len(acc_d) else np.nan,
            "deploy_gap_to_oracle": g.net_oracle.mean() - g.net_deploy_gate.mean(),
            "extra_sim_steps_deploy_gate": int(g.extra_sim_steps_deploy_gate.sum()),
        })
    gs = pd.DataFrame(grows).set_index("teacher").loc[ALL].reset_index()
    gs.to_csv(CONF / "confirm_gate_summary.csv", index=False)

    meta = raw[raw.teacher == "mappo_greedy"][["state_idx", "arm", "train_seed", "ckpt_ep", "stage", "scene_seed", "gate_step"]]
    comps = ["mappo_greedy", "mappo_sampled", "random_legal", "t6_human_score", "t7_search_score"]
    pairs = [("t8_llm_score", b) for b in comps] + [("t8_llm_score", "t8_static")]
    pdf_r, stats_r = pair_stats(raw, "delta_g_mean", pairs, "raw", meta)
    pdf_g, stats_g = pair_stats(gate, "net_deploy_gate", pairs, "gate_net", meta)
    pdf_r.to_csv(CONF / "confirm_paired_raw.csv", index=False)
    pdf_g.to_csv(CONF / "confirm_paired_gate.csv", index=False)
    stats = {**stats_r, **stats_g}

    # physical vs T0
    phys = raw.groupby("teacher")[["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j",
                                   "d_end_backlog_mb", "d_mean_backlog_mb"]].mean().loc[ALL].reset_index()
    phys.to_csv(CONF / "confirm_physical.csv", index=False)

    # by ckpt
    byr = raw.groupby(["ckpt_ep", "teacher"]).delta_g_mean.mean().reset_index().rename(columns={"delta_g_mean": "mean_raw"})
    byg = gate.groupby(["ckpt_ep", "teacher"]).net_deploy_gate.mean().reset_index().rename(columns={"net_deploy_gate": "net_deploy_gate"})
    by = byr.merge(byg, on=["ckpt_ep", "teacher"], how="left")
    by.to_csv(CONF / "confirm_by_ckpt.csv", index=False)

    # student-run means
    runm = gate.groupby(["train_seed", "teacher"]).net_deploy_gate.mean().unstack()
    runm.to_csv(CONF / "confirm_by_student_run.csv")

    # rule activation audit on confirm states
    r1 = r2 = anyr = 0; identical = 0
    for st in states:
        obs = st["llm_observation"]
        a1 = int(obs["steps_left"] <= 20)
        a2 = int(obs["jammer"]["power_ratio"] > 0.75)
        r1 += a1; r2 += a2; anyr += int(a1 or a2)
        u8 = T.assign_uids(obs, t8["weights"], t8["rules"])
        us = T.assign_uids(obs, t8["weights"], [])
        identical += int(u8 == us)
    ra = {"n_states": len(states), "steps_left_values": sorted(set(s["llm_observation"]["steps_left"] for s in states)),
          "step_values": sorted(set(s["llm_observation"]["step"] for s in states)),
          "jammer_power_values": sorted(set(s["llm_observation"]["jammer"]["power_ratio"] for s in states)),
          "rule1_fires_states": r1, "rule2_fires_states": r2, "any_rule_active_states": anyr,
          "t8_vs_t8_static_uids_identical_states": identical}
    (CONF / "confirm_rule_activation_summary.json").write_text(json.dumps(ra, indent=2), encoding="utf-8")

    # prereg criteria
    rsx = rs.set_index("teacher"); gsx = gs.set_index("teacher"); physx = phys.set_index("teacher")
    ctrl_candidates = ["t6_human_score", "t7_search_score", "random_legal", "mappo_sampled"]
    strongest = max(ctrl_candidates, key=lambda t: gsx.loc[t, "net_deploy_gate"])
    gain = float(gsx.loc["t8_llm_score", "net_deploy_gate"] - gsx.loc[strongest, "net_deploy_gate"])
    pg = stats[f"gate_net_t8_llm_score_minus_{strongest}"]
    # per student run diff T8 - strongest
    run_diff = (gate[gate.teacher == "t8_llm_score"].groupby("train_seed").net_deploy_gate.mean()
                - gate[gate.teacher == strongest].groupby("train_seed").net_deploy_gate.mean())
    n_runs_pos = int((run_diff > 0).sum())
    guard = {
        "legality_rate_ok": bool(rsx.loc["t8_llm_score", "uid_legality_rate"] == 1.0),
        "delta_ssr_vs_T0_ok": bool(physx.loc["t8_llm_score", "d_ssr_msuts"] >= -0.01),
        "delta_delay_vs_T0_ok": bool(physx.loc["t8_llm_score", "d_delay_s"] <= 0.025),
        "delta_end_backlog_vs_T0_ok": bool(physx.loc["t8_llm_score", "d_end_backlog_mb"] <= -0.50),
        "delta_ecomp_vs_T0_ok": bool(physx.loc["t8_llm_score", "d_ecomp_j"] <= 60.0),
        "p10_ok": bool(rsx.loc["t8_llm_score", "mean_p10"] >= -1.0),
    }
    guard_all = all(guard.values())
    primary_pass = bool(gain >= 0.25 and pg["ci95_low"] >= 0.0 and n_runs_pos >= 2 and guard_all)
    ssr_adv = float(physx.loc["t8_llm_score", "d_ssr_msuts"] - physx.loc[strongest, "d_ssr_msuts"])
    p10_adv = float(rsx.loc["t8_llm_score", "mean_p10"] - rsx.loc[strongest, "mean_p10"])
    worst_gap = float(rsx.loc[strongest, "worst_state_mean"] - rsx.loc["t8_llm_score", "worst_state_mean"])
    alt_pass = bool(0.0 <= gain < 0.25 and ssr_adv >= 0.02 and p10_adv >= 0.50 and worst_gap <= 1.0 and guard_all)
    decision = {
        "strongest_non_llm_control": strongest,
        "t8_gate_net": float(gsx.loc["t8_llm_score", "net_deploy_gate"]),
        "strongest_control_gate_net": float(gsx.loc[strongest, "net_deploy_gate"]),
        "gain_vs_strongest": gain, "paired_gate_ci95": [pg["ci95_low"], pg["ci95_high"]],
        "student_run_boot_ci95": pg["student_run_boot_ci"],
        "per_student_run_t8_minus_strongest": {str(int(k)): float(v) for k, v in run_diff.items()},
        "positive_student_runs": n_runs_pos,
        "guardrails": guard, "guardrails_all_ok": guard_all,
        "primary_go": primary_pass, "alternative_go": alt_pass,
        "ssr_advantage_vs_strongest": ssr_adv, "p10_advantage_vs_strongest": p10_adv,
        "worst_state_gap_strongest_minus_t8": worst_gap,
        "decision": "GO" if (primary_pass or alt_pass) else "NO-GO",
    }
    (CONF / "confirm_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (CONF / "confirm_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    print(rs.to_string())
    print(gs.to_string())
    print(phys.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
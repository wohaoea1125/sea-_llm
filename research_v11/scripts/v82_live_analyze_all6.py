#!/usr/bin/env python
"""v82-Live: combine T0-T4 (v82) and T5 (real LLM) on 72 states; paired stats;
correct oracle top-k definition and report bootstrap sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V82 = ROOT / "reports" / "v82_2026-12-18" / "teacher72"
LIVE = ROOT / "reports" / "v82_live_2026-12-18"
OUT = LIVE / "combined_all6"
OUT.mkdir(parents=True, exist_ok=True)

TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]
NAME = {"mappo_greedy": "T0 MAPPO greedy", "mappo_sampled": "T1 MAPPO sampled",
        "random_legal": "T2 Random legal", "heuristic": "T3 Heuristic",
        "zone_soft": "T4 Zone soft", "real_llm": "T5 Real LLM"}
rng = np.random.default_rng(20261219)


def boot_ci(df, col, clusters=("arm", "train_seed", "ckpt_ep"), n_boot=5000):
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


def main() -> int:
    r04 = pd.read_csv(V82 / "cand_raw72.csv")
    g04 = pd.read_csv(V82 / "gate72.csv")
    r5 = pd.read_csv(LIVE / "t5_cand_raw72.csv")
    g5 = pd.read_csv(LIVE / "t5_gate72.csv")
    raw = pd.concat([r04, r5], ignore_index=True, sort=False)
    gate = pd.concat([g04, g5], ignore_index=True, sort=False)
    raw = raw.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    gate = gate.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    raw.to_csv(OUT / "cand_raw72_all6.csv", index=False)
    gate.to_csv(OUT / "gate72_all6.csv", index=False)

    # ---------- raw summary ----------
    rows = []
    for t, g in raw.groupby("teacher"):
        rows.append({
            "teacher": t, "label": NAME[t], "n_states": len(g),
            "mean_delta_g": g.delta_g_mean.mean(),
            "median_state_mean": g.delta_g_mean.median(),
            "median_stream_delta": g.delta_g_median.mean(),
            "std_across_states": g.delta_g_mean.std(ddof=1),
            "mean_p10": g.delta_g_p10.mean(),
            "worst_state_mean": g.delta_g_mean.min(),
            "best_state_mean": g.delta_g_mean.max(),
            "positive_state_rate": (g.delta_g_mean > 0).mean(),
            "positive_stream_rate": g.positive_stream_rate.mean(),
            "uid_legality_rate": g.legality_rate.mean(),
            "internal_conflict_rate": g.internal_uid_conflict_rate.mean(),
            "agreement_agent_greedy": g.uid_agreement_per_agent_greedy.mean(),
            "exact_joint_match_greedy": g.exact_joint_match_greedy.mean(),
            "mean_within_state_stream_sd": g.delta_g_std_across_streams.mean(),
            "latency_ms_mean": g.latency_ms.mean() if "latency_ms" in g else np.nan,
            "api_cost_cny_mean": g.api_cost_cny.mean() if "api_cost_cny" in g else 0.0,
        })
    rs = pd.DataFrame(rows).set_index("teacher").loc[TEACHERS].reset_index()
    rs.to_csv(OUT / "summary_raw_all6.csv", index=False)

    # ---------- paired raw diffs ----------
    piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    meta = raw[raw.teacher == "zone_soft"][["state_idx", "arm", "train_seed", "ckpt_ep", "stage", "scene_seed"]]
    pairs = [("real_llm", "heuristic"), ("real_llm", "zone_soft"), ("real_llm", "random_legal"),
             ("real_llm", "mappo_sampled"), ("real_llm", "mappo_greedy"),
             ("mappo_sampled", "mappo_greedy"), ("random_legal", "mappo_greedy"),
             ("heuristic", "mappo_greedy"), ("zone_soft", "mappo_greedy")]
    pd_rows, stats = [], {}
    for a, b in pairs:
        d = (piv[a] - piv[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff")
        v_model = boot_ci(d, "diff", clusters=("arm", "train_seed"))
        stats[f"raw_{a}_minus_{b}"] = {**v, "model_run_boot_ci": [v_model["ci95_low"], v_model["ci95_high"]],
                                       "positive_pair_rate": float((d["diff"] > 0).mean())}
        pd_rows.append({"kind": "raw", "a": a, "b": b, **stats[f"raw_{a}_minus_{b}"]})
    pd.DataFrame(pd_rows).to_csv(OUT / "paired_raw_diffs_all6.csv", index=False)

    # ---------- gate summary with corrected oracle top-k ----------
    grows = []
    for t, g in gate.groupby("teacher"):
        n = len(g)
        oracle_pos = g.oracle_bit == 1
        k_o = int(g.orig_gate_bit.sum()); k_d = int(g.deploy_gate_bit.sum())
        vals = np.sort(np.maximum(g.verification_mean_delta.to_numpy(float), 0.0))[::-1]
        oracle_topk_o = float(vals[:k_o].sum() / n) if k_o > 0 else 0.0
        oracle_topk_d = float(vals[:k_d].sum() / n) if k_d > 0 else 0.0
        grows.append({
            "teacher": t, "label": NAME[t], "n_states": n,
            "oracle_accept_rate": g.oracle_bit.mean(),
            "orig_accept_rate": g.orig_gate_bit.mean(),
            "deploy_accept_rate": g.deploy_gate_bit.mean(),
            "orig_false_accept_rate": g.false_accept_orig.mean(),
            "orig_false_reject_rate": g.false_reject_orig.mean(),
            "deploy_false_accept_rate": g.false_accept_deploy.mean(),
            "deploy_false_reject_rate": g.false_reject_deploy.mean(),
            "deploy_false_accept_given_neg": g.false_accept_deploy.sum() / max((~oracle_pos).sum(), 1),
            "deploy_false_reject_given_pos": g.false_reject_deploy.sum() / max(oracle_pos.sum(), 1),
            "net_original_gate": g.net_original_gate.mean(),
            "net_deploy_gate": g.net_deploy_gate.mean(),
            "net_oracle_unrestricted": g.net_oracle.mean(),
            "oracle_topk_same_k_orig": oracle_topk_o,
            "oracle_topk_same_k_deploy": oracle_topk_d,
            "accepted_mean_orig_conditional": g.accepted_verify_delta_orig.mean(),
            "accepted_mean_deploy_conditional": g.accepted_verify_delta_deploy.mean(),
            "accepted_negative_rate_orig": (g.accepted_verify_delta_orig < 0).sum() / max(k_o, 1),
            "accepted_negative_rate_deploy": (g.accepted_verify_delta_deploy < 0).sum() / max(k_d, 1),
            "deploy_gap_to_oracle": g.net_oracle.mean() - g.net_deploy_gate.mean(),
            "extra_sim_steps_per_request_orig": 20.0,
            "extra_sim_steps_per_request_deploy": 20.0,
            "extra_sim_steps_per_request_oracle": 60.0,
            "total_extra_sim_steps_orig_72": 20.0 * n,
            "total_extra_sim_steps_deploy_72": 20.0 * n,
            "total_extra_sim_steps_oracle_72": 60.0 * n,
        })
    gs = pd.DataFrame(grows).set_index("teacher").loc[TEACHERS].reset_index()
    gs.to_csv(OUT / "summary_gates_all6.csv", index=False)

    # gate paired net diffs: real_llm minus others; and T1-T4 minus greedy reference 0
    netpiv = gate.pivot_table(index="state_idx", columns="teacher", values="net_deploy_gate")
    gate_stats = []
    for a, b in [("real_llm", "heuristic"), ("real_llm", "zone_soft"), ("real_llm", "random_legal"),
                 ("real_llm", "mappo_sampled"), ("mappo_sampled", "mappo_greedy"),
                 ("random_legal", "mappo_greedy"), ("heuristic", "mappo_greedy"), ("zone_soft", "mappo_greedy")]:
        d = (netpiv[a] - netpiv[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff")
        stats[f"gate_net_{a}_minus_{b}"] = v
        gate_stats.append({"kind": "gate_net", "a": a, "b": b, **v})
    pd.DataFrame(gate_stats).to_csv(OUT / "paired_gate_diffs_all6.csv", index=False)

    # original gate net diff for real_llm vs others maybe
    gorig = gate.pivot_table(index="state_idx", columns="teacher", values="net_original_gate")
    o_rows = []
    for a, b in [("real_llm", "heuristic"), ("real_llm", "zone_soft"), ("real_llm", "random_legal"),
                 ("real_llm", "mappo_sampled")]:
        d = (gorig[a] - gorig[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff")
        stats[f"gate_orig_{a}_minus_{b}"] = v
        o_rows.append({"kind": "gate_orig", "a": a, "b": b, **v})
    pd.DataFrame(o_rows).to_csv(OUT / "paired_gate_orig_diffs_all6.csv", index=False)

    # ---------- by checkpoint/stage ----------
    by_ck = raw.groupby(["ckpt_ep", "teacher"]).agg(
        mean_delta_g=("delta_g_mean", "mean"), positive_state_rate=("positive_mean_rate", "mean"),
        p10=("delta_g_p10", "mean"), legality=("legality_rate", "mean")).reset_index()
    by_ck.to_csv(OUT / "summary_raw_by_ckpt_all6.csv", index=False)
    gby = gate.groupby(["ckpt_ep", "teacher"]).agg(
        orig_accept=("orig_gate_bit", "mean"), deploy_accept=("deploy_gate_bit", "mean"),
        net_orig=("net_original_gate", "mean"), net_deploy=("net_deploy_gate", "mean"),
        net_oracle=("net_oracle", "mean")).reset_index()
    gby.to_csv(OUT / "summary_gate_by_ckpt_all6.csv", index=False)

    # paired LLM vs others at each ckpt
    ck_rows = []
    for ck, grp in raw.groupby("ckpt_ep"):
        p = grp.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
        mm = grp[grp.teacher == "real_llm"][["state_idx", "arm", "train_seed", "ckpt_ep"]]
        for b in ["heuristic", "zone_soft", "random_legal", "mappo_sampled"]:
            d = (p["real_llm"] - p[b]).rename("diff").reset_index().merge(mm, on="state_idx")
            v = boot_ci(d, "diff", n_boot=2000)
            ck_rows.append({"ckpt_ep": int(ck), "b": b, **v})
    pd.DataFrame(ck_rows).to_csv(OUT / "paired_llm_by_ckpt.csv", index=False)

    # ---------- physical summary ----------
    phys_cols = ["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j",
                 "d_end_backlog_mb", "d_mean_backlog_mb"]
    phys = raw.groupby("teacher")[phys_cols].mean().loc[TEACHERS].reset_index()
    phys.to_csv(OUT / "summary_physical_all6.csv", index=False)
    # physical per ckpt for LLM and others
    phys_ck = raw.groupby(["ckpt_ep", "teacher"])[phys_cols].mean().reset_index()
    phys_ck.to_csv(OUT / "summary_physical_by_ckpt_all6.csv", index=False)

    # ---------- LLM API summary ----------
    llm = pd.read_json(LIVE / "llm_real_results72.jsonl", lines=True)
    attempt_rows = []
    for _, r in llm.iterrows():
        recs = r.get("attempt_records", [])
        if not isinstance(recs, list):
            recs = []
        for k, a in enumerate(recs):
            attempt_rows.append({"state_idx": int(r.state_idx), "attempt": k,
                                 "error": a.get("error", ""), "parse_ok": a.get("parse_ok"),
                                 "parse_reason": a.get("parse_reason", ""), "model": a.get("model", ""),
                                 "prompt_tokens": int(a.get("prompt_tokens", 0)),
                                 "completion_tokens": int(a.get("completion_tokens", 0)),
                                 "latency_ms": float(a.get("latency_ms", 0.0))})
    att = pd.DataFrame(attempt_rows)
    att.to_csv(OUT / "llm_attempt_records72.csv", index=False)
    api_summary = {
        "n_states": int(len(llm)), "n_final_ok": int(llm.llm_ok.sum()),
        "final_ok_rate": float(llm.llm_ok.mean()),
        "n_first_attempt_ok": int(att[att.attempt == 0].parse_ok.fillna(False).sum()),
        "first_attempt_ok_rate": float(att[att.attempt == 0].parse_ok.fillna(False).mean()),
        "n_calls_total": int(len(att)),
        "n_api_errors": int((att.error.fillna("") != "").sum()),
        "n_parse_failures": int(((att.error.fillna("") == "") & (~att.parse_ok.fillna(False))).sum()),
        "cost_cny_total": float(llm.cost_cny_est.sum()), "cost_usd_total": float(llm.cost_usd_est.sum()),
        "prompt_tokens_total": int(llm.prompt_tokens_actual.sum()),
        "completion_tokens_total": int(llm.completion_tokens_actual.sum()),
        "latency_ms_mean": float(llm.latency_ms.mean()),
        "latency_ms_median": float(llm.latency_ms.median()),
        "latency_ms_p95": float(llm.latency_ms.quantile(0.95)),
        "model_actuals": sorted(set(llm.model_actual.astype(str))),
        "first_attempt_error_types": att[att.error.fillna("") != ""].error.str.extract(r"^([A-Za-z0-9_]+)")[0].value_counts().to_dict(),
    }
    (OUT / "llm_api_summary.json").write_text(json.dumps(api_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- save stats ----------
    stats.update({"api": api_summary})
    (OUT / "stats_all6.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# v82-Live all-six summary\n"]
    lines.append("## Raw candidates\n" + rs.to_string(index=False))
    lines.append("\n## Gates (oracle top-k <= unrestricted oracle by construction)\n" +
                 gs[["teacher", "orig_accept_rate", "deploy_accept_rate", "net_original_gate", "net_deploy_gate",
                     "net_oracle_unrestricted", "oracle_topk_same_k_deploy", "deploy_gap_to_oracle",
                     "deploy_false_accept_rate", "deploy_false_reject_rate"]].to_string(index=False))
    lines.append("\n## Key paired diffs (18-stratum cluster bootstrap)\n")
    for k, v in stats.items():
        if k == "api":
            continue
        lines.append(f"- {k}: {v['mean']:.3f} CI [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]")
    (OUT / "stats_all6.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:80]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
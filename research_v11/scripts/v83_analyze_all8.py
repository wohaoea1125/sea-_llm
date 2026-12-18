#!/usr/bin/env python
"""v83: combine T0-T5 (v82/v82-Live) and T6/T7 (v83) on the same 72 dev states.

T8 is not run (zero paid API until owner authorization); no mock T8 is included
in performance tables.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v82_live_2026-12-18"
V83 = ROOT / "reports" / "v83_2026-12-18"
OUT = V83 / "combined_all8"
OUT.mkdir(parents=True, exist_ok=True)

TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft",
            "real_llm", "t6_human_score", "t7_search_score"]
NAME = {
    "mappo_greedy": "T0 MAPPO greedy", "mappo_sampled": "T1 MAPPO sampled",
    "random_legal": "T2 Random legal", "heuristic": "T3 Heuristic",
    "zone_soft": "T4 Zone soft", "real_llm": "T5 Real LLM direct UID",
    "t6_human_score": "T6 Human-designed Score", "t7_search_score": "T7 Search-tuned Score",
}
rng = np.random.default_rng(20261220)


def boot_ci(df, col, clusters=("arm", "train_seed", "ckpt_ep"), n_boot=5000):
    d = df.copy()
    cols = list(clusters)
    d["_cl"] = d[cols].astype(str).agg("|".join, axis=1)
    agg = d.groupby("_cl")[col].agg(["sum", "count"]).reset_index()
    sums = agg["sum"].to_numpy(float); cnts = agg["count"].to_numpy(float)
    if len(agg) == 0:
        raise ValueError("no rows")
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    bs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"mean": float(df[col].mean()), "ci95_low": float(np.percentile(bs, 2.5)),
            "ci95_high": float(np.percentile(bs, 97.5)), "n_clusters": int(len(agg)),
            "cluster": "+".join(cols)}


def pair_stats(raw, col, pairs, kind, meta):
    piv = raw.pivot_table(index="state_idx", columns="teacher", values=col)
    rows, stats = [], {}
    for a, b in pairs:
        d = (piv[a] - piv[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff")
        vm = boot_ci(d, "diff", clusters=("arm", "train_seed"))
        key = f"{kind}_{a}_minus_{b}"
        rec = {**v, "model_run_boot_ci": [vm["ci95_low"], vm["ci95_high"]],
               "positive_pair_rate": float((d["diff"] > 0).mean()),
               "win_states": int((d["diff"] > 0).sum()), "loss_states": int((d["diff"] < 0).sum())}
        stats[key] = rec
        rows.append({"kind": kind, "teacher_a": a, "teacher_b": b, **rec})
    return pd.DataFrame(rows), stats


def main() -> int:
    r6 = pd.read_csv(LIVE / "combined_all6" / "cand_raw72_all6.csv")
    g6 = pd.read_csv(LIVE / "combined_all6" / "gate72_all6.csv")
    r7 = pd.read_csv(V83 / "t6_t7_cand_raw72.csv")
    g7 = pd.read_csv(V83 / "t6_t7_gate72.csv")
    raw = pd.concat([r6, r7], ignore_index=True, sort=False)
    gate = pd.concat([g6, g7], ignore_index=True, sort=False)
    for df in (raw, gate):
        df["split"] = np.where(df.scene_seed.isin([93001, 93003]), "tune", "holdout")
        df["label"] = df.teacher.map(NAME)
    raw = raw.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    gate = gate.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    raw.to_csv(OUT / "cand_raw72_all8.csv", index=False)
    gate.to_csv(OUT / "gate72_all8.csv", index=False)

    # raw summary
    rows = []
    for t in TEACHERS:
        g = raw[raw.teacher == t]
        rows.append({
            "teacher": t, "label": NAME[t], "n_states": len(g),
            "mean_delta_g": g.delta_g_mean.mean(), "median_state_mean": g.delta_g_mean.median(),
            "median_stream_delta": g.delta_g_median.mean(), "std_across_states": g.delta_g_mean.std(ddof=1),
            "mean_p10": g.delta_g_p10.mean(), "worst_state_mean": g.delta_g_mean.min(),
            "best_state_mean": g.delta_g_mean.max(),
            "positive_state_rate": (g.delta_g_mean > 0).mean(),
            "positive_stream_rate": g.positive_stream_rate.mean(),
            "uid_legality_rate": g.legality_rate.mean(), "internal_conflict_rate": g.internal_uid_conflict_rate.mean(),
            "agreement_agent_greedy": g.uid_agreement_per_agent_greedy.mean(),
            "exact_joint_match_greedy": g.exact_joint_match_greedy.mean(),
            "mean_within_state_stream_sd": g.delta_g_std_across_streams.mean(),
            "latency_ms_mean": g.latency_ms.mean() if "latency_ms" in g else np.nan,
            "api_cost_cny_mean": g.api_cost_cny.mean() if "api_cost_cny" in g else 0.0,
        })
    rs = pd.DataFrame(rows).set_index("teacher").loc[TEACHERS].reset_index()
    rs.to_csv(OUT / "summary_raw_all8.csv", index=False)

    meta = raw[raw.teacher == "zone_soft"][["state_idx", "arm", "train_seed", "ckpt_ep", "stage", "scene_seed", "split"]]
    pairs = [
        ("real_llm", "heuristic"), ("real_llm", "zone_soft"), ("real_llm", "random_legal"),
        ("real_llm", "mappo_sampled"), ("real_llm", "mappo_greedy"),
        ("t6_human_score", "t7_search_score"),
        ("t7_search_score", "t6_human_score"),
        ("t6_human_score", "heuristic"), ("t6_human_score", "zone_soft"), ("t6_human_score", "random_legal"),
        ("t6_human_score", "mappo_sampled"), ("t6_human_score", "real_llm"), ("t6_human_score", "mappo_greedy"),
        ("t7_search_score", "heuristic"), ("t7_search_score", "zone_soft"), ("t7_search_score", "random_legal"),
        ("t7_search_score", "mappo_sampled"), ("t7_search_score", "real_llm"), ("t7_search_score", "mappo_greedy"),
    ]
    pdf, stats = pair_stats(raw, "delta_g_mean", pairs, "raw", meta)
    pdf.to_csv(OUT / "paired_raw_diffs_all8.csv", index=False)

    # gate summary
    gcols = ["orig_accept_rate", "deploy_accept_rate", "oracle_accept_rate", "net_original_gate", "net_deploy_gate",
             "net_oracle", "deploy_false_accept_rate", "deploy_false_reject_rate"]
    grows = []
    for t in TEACHERS:
        g = gate[gate.teacher == t]
        n = len(g); k_o = int(g.orig_gate_bit.sum()); k_d = int(g.deploy_gate_bit.sum())
        vals = np.sort(np.maximum(g.verification_mean_delta.to_numpy(float), 0.0))[::-1]
        grows.append({
            "teacher": t, "label": NAME[t], "n_states": n,
            "oracle_accept_rate": g.oracle_bit.mean(),
            "orig_accept_rate": g.orig_gate_bit.mean(), "deploy_accept_rate": g.deploy_gate_bit.mean(),
            "orig_false_accept_rate": g.false_accept_orig.mean(), "orig_false_reject_rate": g.false_reject_orig.mean(),
            "deploy_false_accept_rate": g.false_accept_deploy.mean(), "deploy_false_reject_rate": g.false_reject_deploy.mean(),
            "net_original_gate": g.net_original_gate.mean(), "net_deploy_gate": g.net_deploy_gate.mean(),
            "net_oracle_unrestricted": g.net_oracle.mean(),
            "oracle_topk_same_k_orig": float(vals[:k_o].sum() / n), "oracle_topk_same_k_deploy": float(vals[:k_d].sum() / n),
            "accepted_mean_orig_conditional": g.accepted_verify_delta_orig.mean(),
            "accepted_mean_deploy_conditional": g.accepted_verify_delta_deploy.mean(),
            "accepted_negative_rate_orig": (g.accepted_verify_delta_orig < 0).sum() / max(k_o, 1),
            "accepted_negative_rate_deploy": (g.accepted_verify_delta_deploy < 0).sum() / max(k_d, 1),
            "deploy_gap_to_oracle": g.net_oracle.mean() - g.net_deploy_gate.mean(),
            "extra_sim_steps_per_request_orig": 20.0, "extra_sim_steps_per_request_deploy": 20.0,
            "extra_sim_steps_per_request_oracle": 60.0,
        })
    gs = pd.DataFrame(grows).set_index("teacher").loc[TEACHERS].reset_index()
    gs.to_csv(OUT / "summary_gates_all8.csv", index=False)

    gpdf, gstats = pair_stats(gate, "net_deploy_gate", [
        (a, b) for a, b in pairs if b != "mappo_greedy"] + [
        (t, "mappo_greedy") for t in ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm", "t6_human_score", "t7_search_score"]],
        "gate_net", meta)
    gpdf.to_csv(OUT / "paired_gate_diffs_all8.csv", index=False)
    stats.update(gstats)

    # tune/holdout split summary
    split_rows = []
    for t in TEACHERS:
        for sp in ["tune", "holdout"]:
            g = raw[(raw.teacher == t) & (raw.split == sp)]
            gg = gate[(gate.teacher == t) & (gate.split == sp)]
            split_rows.append({"teacher": t, "split": sp, "n": len(g),
                               "mean_raw": g.delta_g_mean.mean(), "positive_state_rate": (g.delta_g_mean > 0).mean(),
                               "net_deploy_gate": gg.net_deploy_gate.mean(), "deploy_accept_rate": gg.deploy_gate_bit.mean(),
                               "net_oracle": gg.net_oracle.mean()})
    pd.DataFrame(split_rows).to_csv(OUT / "summary_split_tune_holdout_all8.csv", index=False)

    # by ckpt
    raw.groupby(["ckpt_ep", "teacher"]).agg(mean_delta_g=("delta_g_mean", "mean"),
        positive_state_rate=("positive_mean_rate", "mean"), p10=("delta_g_p10", "mean"),
        legality=("legality_rate", "mean")).reset_index().to_csv(OUT / "summary_raw_by_ckpt_all8.csv", index=False)
    gate.groupby(["ckpt_ep", "teacher"]).agg(orig_accept=("orig_gate_bit", "mean"),
        deploy_accept=("deploy_gate_bit", "mean"), net_orig=("net_original_gate", "mean"),
        net_deploy=("net_deploy_gate", "mean"), net_oracle=("net_oracle", "mean")).reset_index().to_csv(
        OUT / "summary_gate_by_ckpt_all8.csv", index=False)

    # physical
    phys_cols = ["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j",
                 "d_end_backlog_mb", "d_mean_backlog_mb"]
    raw.groupby("teacher")[phys_cols].mean().loc[TEACHERS].reset_index().to_csv(OUT / "summary_physical_all8.csv", index=False)
    raw.groupby(["ckpt_ep", "teacher"])[phys_cols].mean().reset_index().to_csv(OUT / "summary_physical_by_ckpt_all8.csv", index=False)

    # paired T6/T7 at each ckpt (and T6 vs T7)
    ck_rows = []
    for ck, grp in raw.groupby("ckpt_ep"):
        p = grp.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
        mm = grp[grp.teacher == "real_llm"][["state_idx", "arm", "train_seed", "ckpt_ep"]]
        for a, b in [("t7_search_score", "t6_human_score"), ("t7_search_score", "heuristic"),
                     ("t7_search_score", "real_llm"), ("t6_human_score", "heuristic")]:
            d = (p[a] - p[b]).rename("diff").reset_index().merge(mm, on="state_idx")
            v = boot_ci(d, "diff", n_boot=2000)
            ck_rows.append({"ckpt_ep": int(ck), "a": a, "b": b, **v})
    pd.DataFrame(ck_rows).to_csv(OUT / "paired_structured_by_ckpt.csv", index=False)

    # Search budget / T7 selected weights
    t7meta = json.loads((V83 / "t7_search" / "t7_search_meta.json").read_text(encoding="utf-8"))
    stats["_meta"] = {"n_teachers_evaluated": len(TEACHERS), "T8_real_status": "not_run_waiting_owner_authorization",
                      "t7_search": t7meta}
    (OUT / "stats_all8.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# v83 all-eight summary (T0-T7; T8 not run)\n",
             "## Raw candidates\n" + rs.to_string(index=False),
             "\n## Gates\n" + gs[["teacher", "orig_accept_rate", "deploy_accept_rate", "net_original_gate",
                                 "net_deploy_gate", "net_oracle_unrestricted", "oracle_topk_same_k_deploy"]].to_string(index=False),
             "\n## Key paired diffs\n"]
    for k, v in stats.items():
        if k.startswith("_") or "mean" not in v:
            continue
        lines.append(f"- {k}: {v['mean']:.3f} CI [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]")
    (OUT / "stats_all8.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:100]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
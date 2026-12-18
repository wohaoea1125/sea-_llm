#!/usr/bin/env python
"""v83-Live: combine T0-T7 and real frozen T8 (+T8-static ablation), paired stats,
oracle unique-high diagnostic and T6/T7/T8 feature-selection percentiles."""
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
from v83_stage1_diagnose import percentile_high, ssr_proxy  # noqa: E402

V83 = ROOT / "reports" / "v83_2026-12-18"
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
C8 = V83 / "combined_all8"
OUT = LIVE / "combined_all9"
OUT.mkdir(parents=True, exist_ok=True)
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"

MAIN = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft",
        "real_llm", "t6_human_score", "t7_search_score", "t8_llm_score"]
ALL = MAIN + ["t8_static"]
NAME = {
    "mappo_greedy": "T0 MAPPO greedy", "mappo_sampled": "T1 MAPPO sampled",
    "random_legal": "T2 Random legal", "heuristic": "T3 Heuristic", "zone_soft": "T4 Zone soft",
    "real_llm": "T5 Real LLM direct UID", "t6_human_score": "T6 Human-designed Score",
    "t7_search_score": "T7 Search-tuned Score", "t8_llm_score": "T8 Real LLM Score (frozen)",
    "t8_static": "T8-static (rules off)",
}
rng = np.random.default_rng(20261221)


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


def pair_stats(df, col, pairs, kind, meta):
    piv = df.pivot_table(index="state_idx", columns="teacher", values=col)
    rows, stats = [], {}
    for a, b in pairs:
        d = (piv[a] - piv[b]).rename("diff").reset_index().merge(meta, on="state_idx")
        v = boot_ci(d, "diff"); vm = boot_ci(d, "diff", clusters=("arm", "train_seed"))
        key = f"{kind}_{a}_minus_{b}"
        rec = {**v, "model_run_boot_ci": [vm["ci95_low"], vm["ci95_high"]],
               "positive_pair_rate": float((d["diff"] > 0).mean()),
               "win_states": int((d["diff"] > 0).sum()), "loss_states": int((d["diff"] < 0).sum())}
        stats[key] = rec
        rows.append({"kind": kind, "teacher_a": a, "teacher_b": b, **rec})
    return pd.DataFrame(rows), stats


def main() -> int:
    raw8 = pd.read_csv(C8 / "cand_raw72_all8.csv")
    gate8 = pd.read_csv(C8 / "gate72_all8.csv")
    raw_t8 = pd.read_csv(LIVE / "t8_cand_raw72.csv")
    gate_t8 = pd.read_csv(LIVE / "t8_gate72.csv")
    raw = pd.concat([raw8[raw8.teacher.isin(MAIN[:-1])], raw_t8], ignore_index=True, sort=False)
    gate = pd.concat([gate8[gate8.teacher.isin(MAIN[:-1])], gate_t8], ignore_index=True, sort=False)
    for df in (raw, gate):
        df["label"] = df.teacher.map(NAME)
        if "split" not in df.columns:
            df["split"] = np.where(df.scene_seed.isin([93001, 93003]), "tune", "holdout")
    raw = raw.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    gate = gate.sort_values(["state_idx", "teacher"]).reset_index(drop=True)
    raw.to_csv(OUT / "cand_raw72_all9_with_static.csv", index=False)
    gate.to_csv(OUT / "gate72_all9_with_static.csv", index=False)

    # raw summary
    rows = []
    for t in ALL:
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
        })
    rs = pd.DataFrame(rows).set_index("teacher").loc[ALL].reset_index()
    rs.to_csv(OUT / "summary_raw_all9.csv", index=False)

    meta = raw[raw.teacher == "zone_soft"][["state_idx", "arm", "train_seed", "ckpt_ep", "stage", "scene_seed", "split"]]
    pairs = [("t8_llm_score", b) for b in ["t6_human_score", "t7_search_score", "real_llm", "random_legal",
                                           "mappo_sampled", "heuristic", "zone_soft", "mappo_greedy"]]
    pairs += [("t8_llm_score", "t8_static"),
              ("t6_human_score", "t7_search_score"), ("t7_search_score", "t6_human_score")]
    pdf, stats = pair_stats(raw, "delta_g_mean", pairs, "raw", meta)
    pdf.to_csv(OUT / "paired_raw_diffs_all9.csv", index=False)

    # gate summary
    grows = []
    for t in ALL:
        g = gate[gate.teacher == t]
        n = len(g); k_o = int(g.orig_gate_bit.sum()); k_d = int(g.deploy_gate_bit.sum())
        vals = np.sort(np.maximum(g.verification_mean_delta.to_numpy(float), 0.0))[::-1]
        op = g.oracle_bit == 1
        grows.append({
            "teacher": t, "label": NAME[t], "n_states": n,
            "oracle_accept_rate": g.oracle_bit.mean(), "orig_accept_rate": g.orig_gate_bit.mean(),
            "deploy_accept_rate": g.deploy_gate_bit.mean(),
            "orig_false_accept_rate": g.false_accept_orig.mean(), "orig_false_reject_rate": g.false_reject_orig.mean(),
            "deploy_false_accept_rate": g.false_accept_deploy.mean(), "deploy_false_reject_rate": g.false_reject_deploy.mean(),
            "net_original_gate": g.net_original_gate.mean(), "net_deploy_gate": g.net_deploy_gate.mean(),
            "net_oracle_unrestricted": g.net_oracle.mean(),
            "oracle_topk_same_k_deploy": float(vals[:k_d].sum() / n),
            "deploy_false_accept_given_neg": g.false_accept_deploy.sum() / max((~op).sum(), 1),
            "deploy_false_reject_given_pos": g.false_reject_deploy.sum() / max(op.sum(), 1),
            "accepted_mean_deploy_conditional": g.accepted_verify_delta_deploy.mean(),
            "accepted_negative_rate_deploy": (g.accepted_verify_delta_deploy < 0).sum() / max(k_d, 1),
            "deploy_gap_to_oracle": g.net_oracle.mean() - g.net_deploy_gate.mean(),
        })
    gs = pd.DataFrame(grows).set_index("teacher").loc[ALL].reset_index()
    gs.to_csv(OUT / "summary_gates_all9.csv", index=False)
    gpdf, gstats = pair_stats(gate, "net_deploy_gate", pairs, "gate_net", meta)
    gpdf.to_csv(OUT / "paired_gate_diffs_all9.csv", index=False)
    stats.update(gstats)

    # tune/holdout
    srows = []
    for t in ALL:
        for sp in ["tune", "holdout"]:
            g = raw[(raw.teacher == t) & (raw.split == sp)]
            gg = gate[(gate.teacher == t) & (gate.split == sp)]
            srows.append({"teacher": t, "split": sp, "n": len(g), "mean_raw": g.delta_g_mean.mean(),
                          "positive_state_rate": (g.delta_g_mean > 0).mean(),
                          "net_deploy_gate": gg.net_deploy_gate.mean(),
                          "deploy_accept_rate": gg.deploy_gate_bit.mean(), "net_oracle": gg.net_oracle.mean()})
    pd.DataFrame(srows).to_csv(OUT / "summary_split_tune_holdout_all9.csv", index=False)

    # stage
    raw.groupby(["ckpt_ep", "teacher"]).agg(mean_delta_g=("delta_g_mean", "mean"),
        positive_state_rate=("positive_mean_rate", "mean"), p10=("delta_g_p10", "mean"),
        legality=("legality_rate", "mean")).reset_index().to_csv(OUT / "summary_raw_by_ckpt_all9.csv", index=False)
    gate.groupby(["ckpt_ep", "teacher"]).agg(orig_accept=("orig_gate_bit", "mean"),
        deploy_accept=("deploy_gate_bit", "mean"), net_orig=("net_original_gate", "mean"),
        net_deploy=("net_deploy_gate", "mean"), net_oracle=("net_oracle", "mean")).reset_index().to_csv(
        OUT / "summary_gate_by_ckpt_all9.csv", index=False)

    # physical
    phys_cols = ["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j",
                 "d_end_backlog_mb", "d_mean_backlog_mb"]
    raw.groupby("teacher")[phys_cols].mean().loc[ALL].reset_index().to_csv(OUT / "summary_physical_all9.csv", index=False)
    raw.groupby(["ckpt_ep", "teacher"])[phys_cols].mean().reset_index().to_csv(OUT / "summary_physical_by_ckpt_all9.csv", index=False)

    # paired T8 at each ckpt and paired physical? raw paired diffs at each ckpt
    ck_rows = []
    for ck, grp in raw.groupby("ckpt_ep"):
        p = grp.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
        mm = grp[grp.teacher == "real_llm"][["state_idx", "arm", "train_seed", "ckpt_ep"]]
        for b in ["t6_human_score", "t7_search_score", "real_llm", "random_legal", "heuristic", "zone_soft"]:
            d = (p["t8_llm_score"] - p[b]).rename("diff").reset_index().merge(mm, on="state_idx")
            v = boot_ci(d, "diff", n_boot=2000)
            ck_rows.append({"ckpt_ep": int(ck), "a": "t8_llm_score", "b": b, **v})
    pd.DataFrame(ck_rows).to_csv(OUT / "paired_t8_by_ckpt.csv", index=False)

    # unique oracle diagnostic vs non-LLM T1/T2/T3/T4/T6/T7
    nonllm = ["mappo_sampled", "random_legal", "heuristic", "zone_soft", "t6_human_score", "t7_search_score"]
    piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    best_other = piv[nonllm].max(axis=1)
    diff = piv["t8_llm_score"] - best_other
    u = piv["t8_llm_score"] > best_other
    uh = u & (piv["t8_llm_score"] > 0)
    # per-state detail
    det = pd.DataFrame({"state_idx": piv.index, "t8_delta_g": piv["t8_llm_score"].values,
                        "best_nonllm_delta_g": best_other.values, "best_nonllm_teacher": piv[nonllm].idxmax(axis=1).values,
                        "t8_minus_best_nonllm": diff.values, "t8_strict_best": u.values, "t8_unique_positive": uh.values})
    det.merge(meta, on="state_idx").to_csv(OUT / "t8_unique_positive_states.csv", index=False)
    unique_summary = {
        "n_states": int(len(piv)), "n_t8_strict_best": int(u.sum()),
        "n_t8_unique_positive": int(uh.sum()), "rate_t8_unique_positive_over_72": float(uh.mean()),
        "mean_t8_delta_g_on_unique_positive": float(piv.loc[uh, "t8_llm_score"].mean()) if uh.any() else 0.0,
        "mean_gain_vs_best_nonllm_on_unique_positive": float(diff[uh].mean()) if uh.any() else 0.0,
        "mean_t8_minus_best_nonllm_all72": float(diff.mean()), "median_t8_minus_best_nonllm_all72": float(diff.median()),
        "n_states_t8_better_than_best_nonllm": int((diff > 0).sum()),
        "note": "Post-hoc oracle diagnostic over T1/T2/T3/T4/T6/T7 on the same 72 dev states; not deployable performance.",
    }
    (OUT / "t8_unique_positive_summary.json").write_text(json.dumps(unique_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # rule activation audit on 72 dev states
    res = json.loads((LIVE / "t8_real_result.json").read_text(encoding="utf-8"))
    pol = res["policy"]
    states = [json.loads(l) for l in (PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    act_rows = []
    for st in states:
        o = st["llm_observation"]
        base = T.apply_rules(pol["weights"], o, [])
        full = T.apply_rules(pol["weights"], o, pol["rules"])
        r1 = bool(o["steps_left"] <= 20)
        r2 = bool(float(o["jammer"]["power_ratio"]) > 0.75)
        act_rows.append({"state_idx": int(st["state_idx"]), "steps_left": int(o["steps_left"]),
                         "jammer_power_ratio": float(o["jammer"]["power_ratio"]),
                         "rule1_steps_lte_20_fires": int(r1), "rule2_jammer_gt_075_fires": int(r2),
                         "any_rule_changes_weights": int(base != full)})
    act = pd.DataFrame(act_rows)
    act.to_csv(OUT / "t8_rule_activation_audit72.csv", index=False)
    rule_summary = {
        "n_states": int(len(act)), "steps_left_values": sorted(act.steps_left.unique().tolist()),
        "jammer_power_values": sorted(act.jammer_power_ratio.unique().tolist()),
        "rule1_fires_states": int(act.rule1_steps_lte_20_fires.sum()),
        "rule2_fires_states": int(act.rule2_jammer_gt_075_fires.sum()),
        "any_rule_active_states": int(act.any_rule_changes_weights.sum()),
        "t8_vs_t8_static_uids_identical_states": int((piv["t8_llm_score"] == piv["t8_static"]).sum()),
        "note": "Rule 2 uses strict >0.75 while observed jammer power is exactly 0.75, so inactive; rule 1 needs steps_left<=20 while dev states have steps_left 80 or 40, so inactive. T8 == T8-static on all 72 dev states.",
    }
    (OUT / "t8_rule_activation_summary.json").write_text(json.dumps(rule_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # feature-selection percentiles for T6/T7/T8 using same stage1 logic
    state_map = {int(st["state_idx"]): st["llm_observation"] for st in states}
    cand_files = [V83 / "t6_t7_cand_raw72.csv", LIVE / "t8_cand_raw72.csv"]
    cands = pd.concat([pd.read_csv(f) for f in cand_files], ignore_index=True, sort=False)
    cands = cands[cands.teacher.isin(["t6_human_score", "t7_search_score", "t8_llm_score"])]
    frows = []
    for _, rr in cands.iterrows():
        sidx = int(rr.state_idx); t = rr.teacher; obs = state_map[sidx]
        uids = [int(x) for x in str(rr.cand_uids).split(";")]
        users = {int(u["id"]): u for u in obs["users"]}
        uavs = obs["uavs"]; zone_of = {}
        for k, z in obs["responsibility_zone_for_uav"].items():
            i = int(str(k).replace("uav_", ""))
            for uid in z:
                zone_of[int(uid)] = i
        sel_d, sel_back, sel_urg, sel_eve, sel_jam, sel_ssr, sel_safety = [], [], [], [], [], [], []
        in_zone, sea, blocked, jammed_uav = [], [], [], []
        for i, uid in enumerate(uids):
            u = users[uid]; d = float(u["dist_to_uavs_m"][i])
            eve_d = float(u["dist_to_eve_m"]); jam_d = float(u["dist_to_jammer_m"])
            all_d_i = [float(x["dist_to_uavs_m"][i]) for x in obs["users"]]
            all_eve = [float(x["dist_to_eve_m"]) for x in obs["users"]]
            all_jam = [float(x["dist_to_jammer_m"]) for x in obs["users"]]
            all_back = [float(x["backlog_mbits"]) for x in obs["users"]]
            sel_d.append(percentile_high([-x for x in all_d_i], -d))
            sel_eve.append(percentile_high(all_eve, eve_d))
            sel_jam.append(percentile_high(all_jam, jam_d))
            sel_back.append(percentile_high(all_back, float(u["backlog_mbits"])))
            sel_urg.append(float(25 - int(u["urgency_rank"])) / 24.0)
            safety = eve_d - d
            all_safety = [float(x["dist_to_eve_m"]) - float(x["dist_to_uavs_m"][i]) for x in obs["users"]]
            sel_safety.append(percentile_high(all_safety, safety))
            all_ssr = [ssr_proxy(obs, i, x) for x in obs["users"]]
            sel_ssr.append(percentile_high(all_ssr, ssr_proxy(obs, i, u)))
            in_zone.append(int(zone_of.get(uid, -1) == i)); sea.append(int(u["region"] == "sea"))
            blocked.append(int(bool(u["link_blocked"]))); jammed_uav.append(int(bool(uavs[i]["is_current_jammed_channel"])))
        frows.append({"state_idx": sidx, "ckpt_ep": int(rr.ckpt_ep), "teacher": t,
                      "backlog_pct": float(np.mean(sel_back)), "urgency_pct": float(np.mean(sel_urg)),
                      "closeness_pct": float(np.mean(sel_d)), "eve_safety_pct": float(np.mean(sel_eve)),
                      "jammer_safety_pct": float(np.mean(sel_jam)), "ssr_proxy_pct": float(np.mean(sel_ssr)),
                      "secrecy_margin_pct": float(np.mean(sel_safety)), "in_zone_frac": float(np.mean(in_zone)),
                      "sea_frac": float(np.mean(sea)), "blocked_frac": float(np.mean(blocked)),
                      "jammed_uav_frac": float(np.mean(jammed_uav)),
                      "mean_distance_m": float(np.mean([float(users[u]["dist_to_uavs_m"][i]) for i, u in enumerate(uids)])),
                      "mean_backlog_mbits": float(np.mean([float(users[u]["backlog_mbits"]) for u in uids]))})
    fdf = pd.DataFrame(frows)
    fdf.to_csv(OUT / "feature_rank_by_state_t6_t7_t8.csv", index=False)
    cols = ["backlog_pct", "urgency_pct", "closeness_pct", "eve_safety_pct", "jammer_safety_pct",
            "ssr_proxy_pct", "secrecy_margin_pct", "in_zone_frac", "sea_frac", "blocked_frac",
            "jammed_uav_frac", "mean_distance_m", "mean_backlog_mbits"]
    fdf.groupby("teacher")[cols].mean().to_csv(OUT / "feature_rank_summary_t6_t7_t8.csv")
    fdf.groupby(["ckpt_ep", "teacher"])[cols].mean().reset_index().to_csv(OUT / "feature_rank_by_stage_t6_t7_t8.csv", index=False)

    stats["_meta"] = {"source_t8_result": str(LIVE / "t8_real_result.json"),
                      "policy_sha256": res["policy_canonical_sha256"],
                      "t8_api_calls": res["n_api_calls"], "t8_cost_cny": res["total_cost_cny"],
                      "rule_activation": rule_summary, "unique_oracle": unique_summary}
    (OUT / "stats_all9.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("T8 raw mean", float(rs.set_index("teacher").loc["t8_llm_score", "mean_delta_g"]),
          "gate", float(gs.set_index("teacher").loc["t8_llm_score", "net_deploy_gate"]))
    print("unique", unique_summary)
    print("rules", rule_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
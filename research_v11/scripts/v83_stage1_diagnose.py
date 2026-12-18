#!/usr/bin/env python
"""v83 Stage 1: zero-API diagnosis of the 72 real-LLM outputs and states."""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v82_live_2026-12-18"
COMB = LIVE / "combined_all6"
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
OUT = ROOT / "reports" / "v83_2026-12-18" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)

TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft", "real_llm"]
T_OTHER = ["mappo_sampled", "random_legal", "heuristic", "zone_soft"]
C0 = 3e8
PI = math.pi


def two_ray_gain(tx, rx, freq_hz, epsilon_r=80.0):
    tx_h, rx_h = float(tx[2]), float(rx[2])
    lamb = C0 / float(freq_hz)
    v1 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h - tx_h], dtype=float)
    v2 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h + tx_h], dtype=float)
    d1, d2 = max(float(np.linalg.norm(v1)), 0.1), max(float(np.linalg.norm(v2)), 0.1)
    theta_inc = np.arccos(np.clip((tx_h + rx_h) / d2, -1.0, 1.0))
    sin_t = math.sin(theta_inc) / math.sqrt(epsilon_r)
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t ** 2))
    cos_i = math.cos(theta_inc)
    gamma = (cos_i - math.sqrt(epsilon_r) * cos_t) / (cos_i + math.sqrt(epsilon_r) * cos_t)
    return lamb / (4 * PI) * (np.exp(-1j * 2 * PI * d1 / lamb) / d1 +
                              gamma * np.exp(-1j * 2 * PI * d2 / lamb) / d2)


def free_space_gain(d3d, freq_hz=2.4e9, excess_db=1.0):
    d = max(float(d3d), 1.0)
    fspl = 20.0 * math.log10(d) + 20.0 * math.log10(freq_hz) - 147.55
    return 10.0 ** (-(fspl + float(excess_db)) / 10.0)


def ssr_proxy(obs, uav_id, user):
    """Deterministic geometry-only secrecy-capacity proxy (Mbps), no fading/jammer."""
    ue = np.array([user["x_m"], user["y_m"], 15.0 if user["region"] == "land" else 5.0], dtype=float)
    uav = obs["uavs"][uav_id]
    uav_xyz = np.array([uav["x_m"], uav["y_m"], 100.0], dtype=float)
    eve_xyz = np.array([obs["eve"]["x_m"], obs["eve"]["y_m"], 15.0], dtype=float)
    if user["region"] == "sea":
        gb = abs(two_ray_gain(ue, uav_xyz, 2.4e9, 80.0)) ** 2
        ge = abs(two_ray_gain(ue, eve_xyz, 2.4e9, 80.0)) ** 2
    else:
        db = float(np.linalg.norm(ue - uav_xyz))
        de = float(np.linalg.norm(ue - eve_xyz))
        gb = free_space_gain(db, excess_db=(20.0 if user.get("link_blocked") else 1.0))
        ge = free_space_gain(de, excess_db=20.0)
    p, noise = 1.0, 1e-13
    sinr_b = p * gb / noise
    sinr_e = p * ge / noise
    return max(0.0, math.log2(1.0 + sinr_b) - math.log2(1.0 + sinr_e))


def percentile_high(values, v):
    """Fraction of values <= v, tie-aware; 1=highest."""
    arr = np.asarray(values, dtype=float)
    return float((arr < v).sum() + 0.5 * ((arr == v).sum() - 1)) / max(len(arr) - 1, 1)


def parse_uids(s):
    return [int(x) for x in str(s).split(";")]


def main():
    raw = pd.read_csv(COMB / "cand_raw72_all6.csv")
    gate = pd.read_csv(COMB / "gate72_all6.csv")
    states = {int(r["state_idx"]): r for r in
              (json.loads(l) for l in (PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    llm_real = {int(r["state_idx"]): r for r in
                (json.loads(l) for l in (LIVE / "llm_real_results72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

    # ---------- 0. Numerical verification against raw CSV ----------
    verify = {"raw_summary_recomputed": {}, "gate_summary_recomputed": {}, "report_claims": {}}
    for t in TEACHERS:
        g = raw[raw.teacher == t]
        verify["raw_summary_recomputed"][t] = {
            "n": int(len(g)), "mean_delta_g": float(g.delta_g_mean.mean()),
            "median_state_mean": float(g.delta_g_mean.median()),
            "std_across_states_ddof1": float(g.delta_g_mean.std(ddof=1)),
            "positive_state_rate": float((g.delta_g_mean > 0).mean()),
            "positive_stream_rate": float(g.positive_stream_rate.mean()),
            "mean_p10": float(g.delta_g_p10.mean()),
            "worst_state_mean": float(g.delta_g_mean.min()),
            "best_state_mean": float(g.delta_g_mean.max()),
            "mean_within_state_stream_sd": float(g.h10_within_state_stream_sd.mean()),
        }
        gg = gate[gate.teacher == t]
        verify["gate_summary_recomputed"][t] = {
            "n": int(len(gg)),
            "net_deploy_gate": float(gg.net_deploy_gate.mean()),
            "net_original_gate": float(gg.net_original_gate.mean()),
            "net_oracle": float(gg.net_oracle.mean()),
            "deploy_accept_rate": float(gg.deploy_gate_bit.mean()),
            "orig_accept_rate": float(gg.orig_gate_bit.mean()),
            "deploy_false_accept_rate": float(gg.false_accept_deploy.mean()),
            "deploy_false_reject_rate": float(gg.false_reject_deploy.mean()),
            "deploy_topk_oracle": float(np.sort(np.maximum(gg.verification_mean_delta.values, 0.0))[::-1][:int(gg.deploy_gate_bit.sum())].sum()),
        }
    sraw = pd.read_csv(COMB / "summary_raw_all6.csv").set_index("teacher")
    sgate = pd.read_csv(COMB / "summary_gates_all6.csv").set_index("teacher")
    max_err = 0.0
    for t in TEACHERS:
        max_err = max(max_err, abs(verify["raw_summary_recomputed"][t]["mean_delta_g"] - float(sraw.loc[t, "mean_delta_g"])))
        max_err = max(max_err, abs(verify["gate_summary_recomputed"][t]["net_deploy_gate"] - float(sgate.loc[t, "net_deploy_gate"])))
    verify["max_abs_err_vs_summary_csv"] = float(max_err)
    verify["report_claims"] = {
        "llm_mean_raw": 1.998797, "llm_median_state": 1.124953, "llm_pos_state_rate": 0.597222,
        "llm_pos_stream_rate": 0.587963, "llm_gate_net": 1.896979, "llm_gate_accept": 0.527778,
        "llm_orig_gate_net": 1.611198, "llm_oracle": 3.065382, "llm_topk_oracle": 3.025635,
        "llm_p10": -1.649470, "llm_worst": -13.602658, "llm_best": 16.047701,
        "api_calls": 76, "final_ok": 72, "cost_cny_total": 0.03993675,
    }

    state_ids = sorted(states.keys())

    # ---------- 0b. Input completeness / units / precision audit ----------
    input_issues = []
    obs_all = [states[s]["llm_observation"] for s in state_ids]
    for sidx, o in zip(state_ids, obs_all):
        if len(o["users"]) != 25 or len(o["uavs"]) != 4:
            input_issues.append([sidx, "count"])
        if o["legal_uids"] != list(range(25)):
            input_issues.append([sidx, "legal_uids"])
        if sorted(u["urgency_rank"] for u in o["users"]) != list(range(1, 26)):
            input_issues.append([sidx, "urgency_rank_not_permutation"])
        zids = [int(u) for v in o["responsibility_zone_for_uav"].values() for u in v]
        if sorted(zids) != list(range(25)):
            input_issues.append([sidx, "zone_not_partition"])
        for u in o["users"]:
            if len(u["dist_to_uavs_m"]) != 4:
                input_issues.append([sidx, "dist_len"])
    input_audit = {
        "n_states": len(obs_all), "issues": input_issues,
        "n_users_per_state": 25, "n_uavs_per_state": 4,
        "legal_uids_all_0_24": all(o["legal_uids"] == list(range(25)) for o in obs_all),
        "urgency_rank_is_permutation_1_25": all(sorted(u["urgency_rank"] for u in o["users"]) == list(range(1, 26)) for o in obs_all),
        "zones_disjoint_union_25": all(sorted([int(u) for v in o["responsibility_zone_for_uav"].values() for u in v]) == list(range(25)) for o in obs_all),
        "jammer_power_values": sorted(set(round(o["jammer"]["power_ratio"], 3) for o in obs_all)),
        "jammed_channels": sorted(set(int(o["jammer"]["current_jammed_channel"]) for o in obs_all)),
        "steps_present": sorted(set(int(o["step"]) for o in obs_all)),
        "episode_len": sorted(set(int(o["episode_len"]) for o in obs_all)),
        "battery_pct_values": sorted(set(int(u["battery_pct"]) for o in obs_all for u in o["uavs"])),
        "backlog_min_max_mbits": [float(min(u["backlog_mbits"] for o in obs_all for u in o["users"])), float(max(u["backlog_mbits"] for o in obs_all for u in o["users"]))],
        "distance_min_max_m": [int(min(d for o in obs_all for u in o["users"] for d in u["dist_to_uavs_m"])), int(max(d for o in obs_all for u in o["users"] for d in u["dist_to_uavs_m"]))],
        "sea_user_fraction": float(np.mean([u["region"] == "sea" for o in obs_all for u in o["users"]])),
        "blocked_user_fraction": float(np.mean([bool(u["link_blocked"]) for o in obs_all for u in o["users"]])),
        "precision_note": "LLM prompt uses x/y rounded 2 decimals, distances rounded to integer metres, backlog 2 decimals, battery integer percent; rules use continuous env_state. Units: backlog Mbits, distances m, battery %, jammer power_ratio dimensionless 0-1.",
    }
    (OUT / "input_audit.json").write_text(json.dumps(input_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 1. UID and joint agreement matrices ----------
    uid_by_t = {t: raw[raw.teacher == t].set_index("state_idx").cand_uids.to_dict() for t in TEACHERS}
    agree_agent = pd.DataFrame(index=TEACHERS, columns=TEACHERS, dtype=float)
    agree_joint = pd.DataFrame(index=TEACHERS, columns=TEACHERS, dtype=float)
    for a in TEACHERS:
        for b in TEACHERS:
            per, joint = [], []
            for sidx in state_ids:
                ua, ub = parse_uids(uid_by_t[a][sidx]), parse_uids(uid_by_t[b][sidx])
                per.append(np.mean([int(x == y) for x, y in zip(ua, ub)]))
                joint.append(int(ua == ub))
            agree_agent.loc[a, b] = float(np.mean(per))
            agree_joint.loc[a, b] = float(np.mean(joint))
    agree_agent.to_csv(OUT / "uid_agreement_matrix.csv")
    agree_joint.to_csv(OUT / "joint_match_matrix.csv")

    # joint best-set match: overlap of the 4-user set ignoring UAV assignment
    agree_set = pd.DataFrame(index=TEACHERS, columns=TEACHERS, dtype=float)
    for a in TEACHERS:
        for b in TEACHERS:
            vals = []
            for sidx in state_ids:
                ua, ub = set(parse_uids(uid_by_t[a][sidx])), set(parse_uids(uid_by_t[b][sidx]))
                vals.append(len(ua & ub) / 4.0)
            agree_set.loc[a, b] = float(np.mean(vals))
    agree_set.to_csv(OUT / "user_set_overlap_matrix.csv")

    # ---------- 2. Feature diagnostics per teacher/state ----------
    feat_rows = []
    for sidx in state_ids:
        st = states[sidx]
        obs = st["llm_observation"]
        users = obs["users"]
        uavs = obs["uavs"]
        zones = obs["responsibility_zone_for_uav"]
        zone_of = {}
        for k, ids in zones.items():
            for uid in ids:
                zone_of[int(uid)] = int(str(k).split("_")[1])
        jam_power = float(obs["jammer"]["power_ratio"])
        jam_ch = int(obs["jammer"]["current_jammed_channel"])
        for t in TEACHERS:
            uids = parse_uids(uid_by_t[t][sidx])
            sel_d, sel_back, sel_urg, sel_eve, sel_jam, sel_ssr, sel_safety = [], [], [], [], [], [], []
            in_zone, sea, blocked, jammed_uav = [], [], [], []
            for i, uid in enumerate(uids):
                u = users[uid]
                d = float(u["dist_to_uavs_m"][i])
                eve_d = float(u["dist_to_eve_m"])
                jam_d = float(u["dist_to_jammer_m"])
                all_d_i = [float(x["dist_to_uavs_m"][i]) for x in users]
                all_eve = [float(x["dist_to_eve_m"]) for x in users]
                all_jam = [float(x["dist_to_jammer_m"]) for x in users]
                all_back = [float(x["backlog_mbits"]) for x in users]
                # closeness percentile: 1 = closest; Eve safety percentile: 1 = farthest from Eve
                sel_d.append(percentile_high([-x for x in all_d_i], -d))
                sel_eve.append(percentile_high(all_eve, eve_d))
                sel_jam.append(percentile_high(all_jam, jam_d))
                sel_back.append(percentile_high(all_back, float(u["backlog_mbits"])))
                sel_urg.append(float(25 - int(u["urgency_rank"])) / 24.0)
                safety = eve_d - d
                all_safety = [float(x["dist_to_eve_m"]) - float(x["dist_to_uavs_m"][i]) for x in users]
                sel_safety.append(percentile_high(all_safety, safety))
                all_ssr = [ssr_proxy(obs, i, x) for x in users]
                sel_ssr.append(percentile_high(all_ssr, ssr_proxy(obs, i, u)))
                in_zone.append(int(zone_of.get(uid, -1) == i))
                sea.append(int(u["region"] == "sea"))
                blocked.append(int(bool(u["link_blocked"])))
                jammed_uav.append(int(bool(uavs[i]["is_current_jammed_channel"])))
            feat_rows.append({
                "state_idx": sidx, "arm": st["arm"], "train_seed": int(st["train_seed"]),
                "ckpt_ep": int(st["ckpt_ep"]), "scene_seed": int(st["scene_seed"]),
                "gate_step": int(st["gate_step"]), "teacher": t,
                "uids": ";".join(map(str, uids)),
                "backlog_pct": float(np.mean(sel_back)), "urgency_pct": float(np.mean(sel_urg)),
                "closeness_pct": float(np.mean(sel_d)), "eve_safety_pct": float(np.mean(sel_eve)),
                "jammer_safety_pct": float(np.mean(sel_jam)), "ssr_proxy_pct": float(np.mean(sel_ssr)),
                "secrecy_margin_pct": float(np.mean(sel_safety)),
                "in_zone_frac": float(np.mean(in_zone)), "sea_frac": float(np.mean(sea)),
                "blocked_frac": float(np.mean(blocked)), "jammed_uav_frac": float(np.mean(jammed_uav)),
                "mean_distance_m": float(np.mean([float(users[u]["dist_to_uavs_m"][i]) for i, u in enumerate(uids)])),
                "mean_backlog_mbits": float(np.mean([float(users[u]["backlog_mbits"]) for u in uids])),
                "mean_eve_dist_m": float(np.mean([float(users[u]["dist_to_eve_m"]) for u in uids])),
                "mean_jammer_dist_m": float(np.mean([float(users[u]["dist_to_jammer_m"]) for u in uids])),
                "jammer_power_ratio": jam_power,
                "jammed_channel": jam_ch,
                "step": int(obs["step"]), "steps_left": int(obs["steps_left"]),
            })
    feat = pd.DataFrame(feat_rows)
    feat.to_csv(OUT / "feature_rank_by_state_teacher.csv", index=False)

    feat_sum = feat.groupby("teacher")[["backlog_pct", "urgency_pct", "closeness_pct", "eve_safety_pct",
                                        "jammer_safety_pct", "ssr_proxy_pct", "secrecy_margin_pct",
                                        "in_zone_frac", "sea_frac", "blocked_frac", "jammed_uav_frac",
                                        "mean_distance_m", "mean_backlog_mbits", "mean_eve_dist_m",
                                        "mean_jammer_dist_m"]].mean().reindex(TEACHERS).reset_index()
    feat_sum.to_csv(OUT / "feature_rank_summary_by_teacher.csv", index=False)

    feat_stage = feat.groupby(["ckpt_ep", "teacher"])[[
        "backlog_pct", "closeness_pct", "eve_safety_pct", "jammer_safety_pct", "ssr_proxy_pct",
        "secrecy_margin_pct", "in_zone_frac", "sea_frac", "blocked_frac", "jammed_uav_frac",
        "mean_distance_m", "mean_backlog_mbits", "mean_eve_dist_m", "mean_jammer_dist_m"]].mean().reset_index()
    feat_stage.to_csv(OUT / "feature_rank_by_stage_teacher.csv", index=False)

    # jammer-active vs inactive states: does the teacher avoid jammed-channel UAV?
    feat["jammer_active"] = (feat.jammer_power_ratio > 0).astype(int)
    jam_sum = feat.groupby(["teacher", "jammer_active"]).agg(
        n=("state_idx", "size"), jammed_uav_frac=("jammed_uav_frac", "mean"),
        jammer_safety_pct=("jammer_safety_pct", "mean")).reset_index()
    jam_sum.to_csv(OUT / "jammer_usage_summary.csv", index=False)

    # ---------- 3. Per-state LLM diagnostics, unique gains, oracle complementarity ----------
    piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    llm_feat = feat[feat.teacher == "real_llm"].set_index("state_idx")
    rep = []
    for sidx in state_ids:
        st = states[sidx]
        row = {"state_idx": sidx, "arm": st["arm"], "train_seed": int(st["train_seed"]),
               "ckpt_ep": int(st["ckpt_ep"]), "scene_seed": int(st["scene_seed"]),
               "gate_step": int(st["gate_step"]), "step": int(st["llm_observation"]["step"])}
        for t in TEACHERS:
            row[f"dg_{t}"] = float(piv.loc[sidx, t])
        others = [float(piv.loc[sidx, t]) for t in T_OTHER]
        row["best_other_dg"] = max(others)
        row["best_other_teacher"] = T_OTHER[int(np.argmax(others))]
        row["llm_minus_best_other"] = row["dg_real_llm"] - row["best_other_dg"]
        row["llm_minus_best_rule"] = row["dg_real_llm"] - max(float(piv.loc[sidx, t]) for t in ["random_legal", "heuristic", "zone_soft"])
        row["llm_unique_best"] = int(row["dg_real_llm"] > row["best_other_dg"])
        row["llm_unique_high"] = int(row["llm_unique_best"] and row["dg_real_llm"] > 0)
        for c in llm_feat.columns:
            if c not in ("uids",):
                row[f"llm_{c}"] = llm_feat.loc[sidx, c]
        # reward components and physical deltas for LLM from raw
        rr = raw[(raw.state_idx == sidx) & (raw.teacher == "real_llm")].iloc[0]
        for c in ["d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j", "d_end_backlog_mb",
                  "d_throughput_reward", "d_security_reward", "d_delay_reward", "d_semantic_penalty",
                  "d_flight_energy_penalty", "d_processed_task", "d_secure_semantic_work_suts"]:
            row[c] = float(rr[c])
        row["delta_g_streams"] = rr.delta_g_streams
        rep.append(row)
    rep = pd.DataFrame(rep).sort_values("state_idx")
    rep.to_csv(OUT / "llm_state_diagnostics.csv", index=False)

    uniq = rep[rep.llm_unique_high == 1].copy()
    unique_summary = {
        "n_llm_unique_best_any": int(rep.llm_unique_best.sum()),
        "n_llm_unique_high_gt0": int((rep.llm_unique_high == 1).sum()),
        "rate_llm_unique_high_over_72": float((rep.llm_unique_high == 1).mean()),
        "mean_delta_g_on_unique_high": float(uniq.dg_real_llm.mean()) if len(uniq) else None,
        "mean_gain_vs_best_other_on_unique_high": float(uniq.llm_minus_best_other.mean()) if len(uniq) else None,
        "mean_llm_minus_best_other_all72": float(rep.llm_minus_best_other.mean()),
        "median_llm_minus_best_other_all72": float(rep.llm_minus_best_other.median()),
        "n_states_llm_minus_best_other_gt0": int((rep.llm_minus_best_other > 0).sum()),
        "note": "Post-hoc oracle diagnostic: best_other is max of T1-T4 verification mean on the same 72 dev states; not deployable.",
    }
    (OUT / "unique_and_complementarity_summary.json").write_text(json.dumps(unique_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rep[["state_idx", "arm", "train_seed", "ckpt_ep", "dg_real_llm", "best_other_dg", "best_other_teacher",
         "llm_minus_best_other", "llm_unique_best", "llm_unique_high"]].to_csv(OUT / "llm_vs_best_other_by_state.csv", index=False)
    uniq.to_csv(OUT / "llm_unique_high_states.csv", index=False)

    # ---------- 4. Stage diagnostics: reward component attribution & feature choices ----------
    stage_raw = raw[raw.teacher == "real_llm"].groupby("ckpt_ep")[
        ["delta_g_mean", "positive_mean_rate", "positive_stream_rate", "delta_g_p10",
         "d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_efly_j", "d_ecomp_j", "d_end_backlog_mb",
         "d_throughput_reward", "d_security_reward", "d_delay_reward", "d_semantic_penalty",
         "d_flight_energy_penalty", "d_processed_task", "d_secure_semantic_work_suts"]].mean().reset_index()
    stage_raw.to_csv(OUT / "llm_stage_component_attribution.csv", index=False)

    # compare against T3/T4 heuristics stages for feature shift context
    stage_comp = raw.groupby(["ckpt_ep", "teacher"]).delta_g_mean.mean().unstack().reset_index()
    stage_comp.to_csv(OUT / "stage_mean_delta_g_all_teachers.csv", index=False)

    # ---------- 5. Representative states ----------
    # highest 3, lowest 3, near-zero 3 (non-greedy llm candidate) by |delta_g|
    sel_high = rep.nlargest(3, "dg_real_llm")
    sel_low = rep.nsmallest(3, "dg_real_llm")
    rep_nz = rep[rep.llm_unique_best.notna()].copy()
    rep_nz["abs_dg"] = rep_nz.dg_real_llm.abs()
    sel_mid = rep_nz.nsmallest(3, "abs_dg")
    sel_ids = list(dict.fromkeys(sel_high.state_idx.tolist() + sel_low.state_idx.tolist() + sel_mid.state_idx.tolist()))
    lines = ["# v83 Stage 1 代表性状态诊断\n",
             "所有收益均为相对 MAPPO Greedy 的原始 ΔG（3 对独立复核流均值）。\n"]
    for sidx in sel_ids:
        st = states[sidx]
        obs = st["llm_observation"]
        rr = rep[rep.state_idx == sidx].iloc[0]
        lr = llm_real[sidx]
        tag = "HIGH" if sidx in sel_high.state_idx.tolist() else ("LOW" if sidx in sel_low.state_idx.tolist() else "NEAR-ZERO")
        lines.append(f"## State {sidx} ({tag}) — arm {st['arm']} seed {st['train_seed']} ep{st['ckpt_ep']} scene {st['scene_seed']} gate_step {st['gate_step']}\n")
        lines.append(f"- LLM UIDs: `{uid_by_t['real_llm'][sidx]}`; raw output: `{lr['raw'].strip()}`")
        lines.append(f"- Greedy UIDs: `{uid_by_t['mappo_greedy'][sidx]}`; Heuristic: `{uid_by_t['heuristic'][sidx]}`; Zone: `{uid_by_t['zone_soft'][sidx]}`; Random: `{uid_by_t['random_legal'][sidx]}`")
        lines.append(f"- ΔG: LLM **{rr.dg_real_llm:.3f}**, greedy 0, sampled {rr.dg_mappo_sampled:.3f}, random {rr.dg_random_legal:.3f}, heuristic {rr.dg_heuristic:.3f}, zone {rr.dg_zone_soft:.3f}; best other {rr.best_other_dg:.3f} ({rr.best_other_teacher})")
        lines.append(f"- Reward components: throughput {rr.d_throughput_reward:.3f}, security {rr.d_security_reward:.3f}, delay {rr.d_delay_reward:.3f}, semantic_penalty {rr.d_semantic_penalty:.3f}, flight_energy_penalty {rr.d_flight_energy_penalty:.3f}, processed_task {rr.d_processed_task:.0f}")
        lines.append(f"- Physical: ΔSSR {rr.d_ssr_msuts:.4f}, ΔThr {rr.d_thr_mbits:.3f} Mb, ΔDelay {rr.d_delay_s:.4f} s, ΔEfly {rr.d_efly_j:.2f} J, ΔEcomp {rr.d_ecomp_j:.2f} J, ΔEndBacklog {rr.d_end_backlog_mb:.3f} Mb")
        lines.append(f"- LLM chosen-feature percentiles: backlog {rr.llm_backlog_pct:.2f}, urgency {rr.llm_urgency_pct:.2f}, closeness {rr.llm_closeness_pct:.2f}, Eve-safety {rr.llm_eve_safety_pct:.2f}, SSR-proxy {rr.llm_ssr_proxy_pct:.2f}; in-zone {rr.llm_in_zone_frac:.2f}; jammed UAV frac {rr.llm_jammed_uav_frac:.2f}")
        lines.append(f"- Environment: step {obs['step']}/{obs['episode_len']}, jammer power_ratio {obs['jammer']['power_ratio']}, jammed channel {obs['jammer']['current_jammed_channel']}; UAV battery {[u['battery_pct'] for u in obs['uavs']]}")
        lines.append(f"- Responsibility zones: `{obs['responsibility_zone_for_uav']}`\n")
    (OUT / "representative_states.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- 6. Save verification/summary json ----------
    summary = {
        "n_states": 72,
        "verification": verify,
        "input_audit": input_audit,
        "uid_agreement_agent": agree_agent.to_dict(),
        "joint_match_rate": agree_joint.to_dict(),
        "user_set_overlap": agree_set.to_dict(),
        "feature_summary": feat_sum.set_index("teacher").to_dict(orient="index"),
        "jammer_usage": jam_sum.to_dict(orient="records"),
        "llm_unique_summary": unique_summary,
        "stage_llm_components": stage_raw.to_dict(orient="records"),
    }
    (OUT / "stage1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"verify_max_err": max_err, "unique": unique_summary}, ensure_ascii=False, indent=2))
    print("\nfeature summary:\n", feat_sum.to_string(index=False))
    print("\nLLM stage components:\n", stage_raw.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
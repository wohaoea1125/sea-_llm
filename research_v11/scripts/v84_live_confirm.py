#!/usr/bin/env python
"""v84-Live independent confirmation for frozen real P7 (zero new API).

Pre-registered in confirm/confirm_prereg.json BEFORE running this script.
New scenes 99101..99118, steps [1,41,61,76,...], new state_idx 7001..7072,
new CRN streams. Students: existing v81_DeployGate seeds 0/1/2 x ep100/200/400
(disclosed limitation: not fully unseen; used in v83 confirm but never for
T7/P6 selection; all scenes/steps/streams here are new).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_v80_2026_12_17 as E  # noqa: E402
import eval_v81_deploygate as E81  # noqa: E402,F401
import teacher_filter as TF  # noqa: E402
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402
import v81_llm_prepare as VPREP  # noqa: E402
import v83_scoring_teacher as T  # noqa: E402
import v84_physical_teacher as P  # noqa: E402

warnings.filterwarnings("ignore")
LIVE = ROOT / "reports" / "v84_live_2026-12-20"
OUT = LIVE / "confirm"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
STATES = OUT / "confirm_states72.jsonl"
H = 10
SCENES = [99101, 99103, 99106, 99108, 99111, 99113, 99116, 99118]
STEPS = [1, 41, 61, 76, 1, 41, 61, 76]
CKPTS = [100, 200, 400]
BASELINES = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics"]
P7_VARIANTS = ["p7_llm_physics", "p7_no_interaction", "p7_no_rule", "p7_static"]
ALL_TEACHERS = BASELINES + P7_VARIANTS


def decode_off_k(env, act):
    a = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
    an = (a + 1.0) / 2.0
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    if env._use_legacy_action_range:
        off = float(sig(float(a[3]))); k = int(round(7 + 13 * sig(float(a[4]))))
    else:
        off = float(np.clip(env.offload_range_min + (env.offload_range_max - env.offload_range_min) * float(an[3]),
                            env.offload_range_min, env.offload_range_max))
        k = int(np.clip(round(env.k_range_min + (env.k_range_max - env.k_range_min) * float(an[4])),
                        env.k_range_min, env.k_range_max))
    return off, k


def build_states():
    if STATES.exists():
        rows = [json.loads(l) for l in STATES.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) == 72:
            return rows
    rows = []
    sidx = 7001
    for sd in (0, 1, 2):
        for ck in CKPTS:
            runner = E.S.build_runner(f"DeployGate_s{sd}", int(ck), seed=98000)
            for scene, step in zip(SCENES, STEPS):
                st = V82._build_gate_state(runner, scene, step)
                env = runner.env
                state_for_obs = {
                    "env_state": st["env_state"],
                    "geometry": {
                        "uav_positions_xy_m": np.asarray(env.uav_positions, dtype=float).tolist(),
                        "user_positions_xy_m": np.asarray(env.loc_ue_list, dtype=float).tolist(),
                        "jammer_xy_m": np.asarray(env.loc_jammer, dtype=float).reshape(-1).tolist(),
                        "eve_xy_m": np.asarray(env.loc_eve, dtype=float).reshape(-1).tolist(),
                    },
                    "M": int(env.M), "N": int(env.N),
                }
                obs_llm = VPREP.build_llm_observation(state_for_obs)
                rows.append({"state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                             "scene_seed": int(scene), "gate_step": int(step), "llm_observation": obs_llm,
                             "student_greedy_uids": list(map(int, st["greedy_uids"]))})
                sidx += 1
    assert len(rows) == 72 and sidx == 7073
    STATES.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


def load_policies():
    t7m = json.loads((ROOT / "reports/v83_2026-12-18/t7_search/t7_search_meta.json").read_text(encoding="utf-8"))
    t8r = json.loads((ROOT / "reports/v83_live_2026-12-18/t8_real_result.json").read_text(encoding="utf-8"))
    if not (t8r.get("real") and t8r.get("frozen") and t8r.get("ok")):
        raise RuntimeError("T8 frozen policy missing")
    p7r = json.loads((LIVE / "p7_hotfix1_real_result.json").read_text(encoding="utf-8"))
    if not (p7r.get("real") and p7r.get("frozen") and p7r.get("ok")):
        raise RuntimeError("P7 hotfix1 frozen policy missing")
    p7 = P.validate_p7_policy(p7r["policy"])
    p6 = json.loads((ROOT / "reports/v84_2026-12-20/p6_search/p6_policy.json").read_text(encoding="utf-8"))
    p5 = {k: v for k, v in P.P5_POLICY.items() if k != "name"}
    base7 = {"weights": dict(p7["weights"]), "rationale": p7["rationale"]}
    scoring = {
        "t6_human_score": (T.T6_WEIGHTS, []),
        "t7_search_score": (t7m["selected_weights"], []),
        "t8_llm_score": (t8r["policy"]["weights"], t8r["policy"]["rules"]),
    }
    phys = {
        "p5_human_physics": p5, "p6_search_physics": p6,
        "p7_llm_physics": p7,
        "p7_no_interaction": dict(base7, interactions=[], rules=list(p7["rules"])),
        "p7_no_rule": dict(base7, interactions=list(p7["interactions"]), rules=[]),
        "p7_static": dict(base7, interactions=[], rules=[]),
    }
    return scoring, phys


def process_stratum(task):
    sd, ck, records = task
    fn = CACHE / f"DeployGate_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        return json.loads(fn.read_text(encoding="utf-8"))
    t0 = time.time()
    scoring, phys = load_policies()
    runner = E.S.build_runner(f"DeployGate_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M = int(runner.env.M); actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    jammer = V81._jammer_fn(runner)
    raw_rows, gate_rows, aux_rows = [], [], []
    gen_ms = {t: 0.0 for t in ALL_TEACHERS}
    for rr in records:
        sidx = int(rr["state_idx"]); obs = rr["llm_observation"]
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], list(map(int, st["greedy_uids"]))
        offk = [decode_off_k(runner.env, a_greedy[aid]) for aid in agents]
        cand_uids = {}
        for t in scoring:
            tg = time.time(); cand_uids[t] = T.assign_uids(obs, *scoring[t]); gen_ms[t] += (time.time() - tg) * 1000
        for t in phys:
            tg = time.time(); cand_uids[t] = P.assign_uids_v84(obs, phys[t], offk); gen_ms[t] += (time.time() - tg) * 1000
        first_dep = {t: V81._action_from_uids(actor, obs_dict, agents, cand_uids[t], M)[0] for t in ALL_TEACHERS}

        def akey(a):
            return tuple(np.asarray(a[aid], dtype=np.float32).tobytes() for aid in agents)

        verify = {t: {"d": [], "m": []} for t in ALL_TEACHERS}
        for r in range(3):
            br_seed = 850000 + sidx * 137 + r * 7919
            off = 307 + 149 * r + (sidx % 17)
            bs = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, br_seed, off, H)
            cache_b = {}
            for t in ALL_TEACHERS:
                k = akey(first_dep[t])
                if k not in cache_b:
                    bt = V81._run_branch(snap, agents, first_dep[t], choose_greedy, jammer, br_seed, off, H)
                    cache_b[k] = (float(bt["disc"] - bs["disc"]), V82._branch_metrics(bt, bs))
                dv, mv = cache_b[k]
                verify[t]["d"].append(dv); verify[t]["m"].append(mv)

        gseed_d = 930000 + sidx * 101
        goff_d = 83 + (sidx % 11)
        bs_g = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
        gate_cache = {}
        for t in ALL_TEACHERS:
            uids = cand_uids[t]
            v10 = np.array(verify[t]["d"], dtype=float)
            vm = float(v10.mean()); m10 = verify[t]["m"]
            raw_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"), "scene_seed": int(rr["scene_seed"]),
                "gate_step": int(rr["gate_step"]), "teacher": t, "cand_uids": ";".join(map(str, uids)),
                "greedy_uids": ";".join(map(str, u_greedy)),
                "legality_rate": V81._legality(uids, M), "internal_uid_conflict_rate": V81._conflicts(uids),
                "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(uids, u_greedy)])),
                "exact_joint_match_greedy": int(list(uids) == list(u_greedy)),
                "delta_g_mean": vm, "delta_g_std_across_streams": float(v10.std(ddof=1)),
                "delta_g_median": float(np.median(v10)), "delta_g_min": float(v10.min()),
                "delta_g_p10": float(np.percentile(v10, 10)),
                "positive_stream_rate": float(np.mean(v10 > 0)), "positive_mean_rate": int(vm > 0),
                "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                "gen_ms": gen_ms[t] / len(records), "latency_ms": 0.0, "api_calls": 0, "api_cost_cny": 0.0,
                "uid_changed_vs_full": int(list(uids) != list(cand_uids["p7_llm_physics"])),
                **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
            })
            k = akey(first_dep[t])
            if k not in gate_cache:
                bt_g = V81._run_branch(snap, agents, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H)
                gate_cache[k] = (float(bt_g["disc"] - bs_g["disc"]), float((bt_g["ssr_mean"] - bs_g["ssr_mean"]) / 1e6), V82._branch_metrics(bt_g, bs_g))
            dG_d, dSSR_d, mv_g = gate_cache[k]
            bit = int(dG_d > 0.0); bit_or = int(vm > 0.0)
            gate_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"), "scene_seed": int(rr["scene_seed"]),
                "gate_step": int(rr["gate_step"]), "teacher": t, "verification_mean_delta": vm, "oracle_bit": bit_or,
                "deploy_gate_bit": bit, "deploy_gate_delta_h10": dG_d, "deploy_gate_dssr_h10": dSSR_d,
                "net_deploy_gate": float(bit * vm), "net_oracle": float(max(vm, 0.0)),
                "accepted_verify_delta_deploy": float(vm) if bit else np.nan,
                "false_accept_deploy": int(bit == 1 and bit_or == 0),
                "false_reject_deploy": int(bit == 0 and bit_or == 1),
                "opportunity_loss_deploy": float((1 - bit) * max(vm, 0.0)),
                "avoided_negative_loss_deploy": float(-(1 - bit) * min(vm, 0.0)),
                "gate_ssr_net_msuts": float(bit * dSSR_d),
                "extra_sim_steps_deploy_gate": 20,
            })
        # P7 rule trigger / UID change / feature percentile / selection stats
        p = phys["p7_llm_physics"]
        rule = p["rules"][0] if p["rules"] else None
        trig = None
        if rule:
            w = rule["when"]
            if "steps_left_lte" in w:
                trig = {"condition": "steps_left_lte", "threshold": w["steps_left_lte"], "steps_left": obs["steps_left"],
                        "triggered": bool(int(obs["steps_left"]) <= int(w["steps_left_lte"]))}
            else:
                trig = {"condition": "jammer_power_gt", "threshold": w["jammer_power_gt"],
                        "jammer_power_ratio": obs["jammer"]["power_ratio"],
                        "triggered": bool(float(obs["jammer"]["power_ratio"]) > float(w["jammer_power_gt"]))}
        X = P.feature_tensor_v84(obs, offk); legal = sorted(set(int(u) for u in obs["legal_uids"]))
        uids = cand_uids["p7_llm_physics"]
        pct = {}
        for fi, f in enumerate(P.FEATURES_V84):
            vals = []
            for i, u in enumerate(uids):
                v = float(X[i, u, fi]); allv = X[i, legal, fi]
                if f != "battery_norm":
                    vals.append(float(np.mean(allv <= v + 1e-12)))
            pct[f] = float(np.mean(vals)) if vals else np.nan
        users = {int(u["id"]): u for u in obs["users"]}
        dists = [float(users[int(u)]["dist_to_uavs_m"][i]) for i, u in enumerate(uids)]
        sea = [1.0 if users[int(u)]["region"] == "sea" else 0.0 for u in uids]
        aux_rows.append({"state_idx": sidx, "train_seed": int(sd), "ckpt_ep": int(ck), "scene_seed": int(rr["scene_seed"]),
                         "steps_left": float(obs["steps_left"]), "jammer_power_ratio": float(obs["jammer"]["power_ratio"]),
                         "rule_trigger": trig,
                         "uid_changed_no_rule": int(cand_uids["p7_no_rule"] != uids),
                         "uid_changed_no_interaction": int(cand_uids["p7_no_interaction"] != uids),
                         "uid_changed_static": int(cand_uids["p7_static"] != uids),
                         "sel_mean_distance_m": float(np.mean(dists)), "sel_sea_fraction": float(np.mean(sea)),
                         "feature_percentile": pct})
    out = {"raw_rows": raw_rows, "gate_rows": gate_rows, "aux_rows": aux_rows,
           "gen_ms_per_state": {t: gen_ms[t] / len(records) for t in ALL_TEACHERS}, "elapsed_sec": time.time() - t0}
    fn.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[v84-p7-confirm] s{sd} ep{ck} sec={time.time()-t0:.1f} raw={len(raw_rows)}", flush=True)
    return out


def worker(task):
    return process_stratum(task)


def boot_mean(x, n=4000, seed=8503):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def cluster_boot(df, value_col, cluster_col, n=4000, seed=8504):
    cl = sorted(df[cluster_col].unique())
    means = df.groupby(cluster_col)[value_col].mean().reindex(cl).values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), (n, len(cl)))
    ms = means[idx].mean(axis=1)
    return {"n_clusters": len(cl), "cluster_means": [float(x) for x in means],
            "ci_lo": float(np.quantile(ms, 0.025)), "ci_hi": float(np.quantile(ms, 0.975)),
            "positive_clusters": int(np.sum(means > 0))}


def main():
    t0 = time.time()
    states = build_states()
    audit = {"n_states": len(states), "scenes": sorted(set(r["scene_seed"] for r in states)),
             "gate_steps": sorted(set(r["gate_step"] for r in states)),
             "steps_left": sorted(set(r["llm_observation"]["steps_left"] for r in states)),
             "jammer_power": sorted(set(r["llm_observation"]["jammer"]["power_ratio"] for r in states)),
             "train_seeds": sorted(set(r["train_seed"] for r in states)), "ckpts": sorted(set(r["ckpt_ep"] for r in states))}
    (OUT / "confirm_input_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    by = {}
    for r in states:
        by.setdefault((r["train_seed"], r["ckpt_ep"]), []).append(r)
    tasks = [(sd, ck, recs) for (sd, ck), recs in sorted(by.items())]
    outs = []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as pool:
        for o in pool.imap_unordered(worker, tasks):
            outs.append(o)
    raw = pd.DataFrame([x for o in outs for x in o["raw_rows"]]).sort_values(["state_idx", "teacher"])
    gate = pd.DataFrame([x for o in outs for x in o["gate_rows"]]).sort_values(["state_idx", "teacher"])
    aux = pd.DataFrame([x for o in outs for x in o["aux_rows"]]).sort_values("state_idx")
    raw.to_csv(OUT / "confirm_cand_raw72.csv", index=False)
    gate.to_csv(OUT / "confirm_gates72.csv", index=False)

    raw_summ, gate_summ = [], []
    for t in ALL_TEACHERS:
        g = raw[raw.teacher == t]; h = gate[gate.teacher == t]
        n = len(h); acc = int(h.deploy_gate_bit.sum()); pos = int(h.oracle_bit.sum()); neg = n - pos
        raw_summ.append({"teacher": t, "n": n, "raw_mean": g.delta_g_mean.mean(), "raw_median": g.delta_g_mean.median(),
                         "positive_rate": (g.delta_g_mean > 0).mean(), "correct_cross_state_p10": np.percentile(g.delta_g_mean, 10),
                         "worst": g.delta_g_mean.min(), "d_ssr_msuts": g.d_ssr_msuts.mean(), "d_thr_mbits": g.d_thr_mbits.mean(),
                         "d_delay_s": g.d_delay_s.mean(), "d_efly_j": g.d_efly_j.mean(), "d_ecomp_j": g.d_ecomp_j.mean(),
                         "d_end_backlog_mb": g.d_end_backlog_mb.mean(), "legality_rate": g.legality_rate.mean(),
                         "internal_uid_conflict_rate": g.internal_uid_conflict_rate.mean(),
                         "uid_agreement_greedy": g.uid_agreement_per_agent_greedy.mean(),
                         "gen_ms_per_state": g.gen_ms.mean()})
        gate_summ.append({"teacher": t, "n": n, "net_deploy_gate": h.net_deploy_gate.mean(), "net_oracle": h.net_oracle.mean(),
                          "deploy_accept_rate": h.deploy_gate_bit.mean(), "false_accept_rate": h.false_accept_deploy.mean(),
                          "false_reject_rate": h.false_reject_deploy.mean(),
                          "false_accept_given_neg": h.false_accept_deploy.sum() / max(neg, 1),
                          "false_reject_given_pos": h.false_reject_deploy.sum() / max(pos, 1),
                          "accepted_mean_verify_delta": h.accepted_verify_delta_deploy.mean(),
                          "accepted_negative_rate": ((h.accepted_verify_delta_deploy < 0).sum() / max(acc, 1)),
                          "opportunity_loss": h.opportunity_loss_deploy.mean(),
                          "avoided_negative_loss": h.avoided_negative_loss_deploy.mean(),
                          "gate_ssr_net_msuts": h.gate_ssr_net_msuts.mean(),
                          "gate_dG_bias": (h.deploy_gate_delta_h10 - h.verification_mean_delta).mean(),
                          "gate_dG_mae": (h.deploy_gate_delta_h10 - h.verification_mean_delta).abs().mean(),
                          "gate_dG_corr_verify": float(np.corrcoef(h.deploy_gate_delta_h10, h.verification_mean_delta)[0, 1]) if h.verification_mean_delta.std() > 0 else np.nan})
    pd.DataFrame(raw_summ).to_csv(OUT / "confirm_raw_summary.csv", index=False)
    pd.DataFrame(gate_summ).to_csv(OUT / "confirm_gate_summary.csv", index=False)

    # Paired state-level differences, P7 vs each comparator
    piv_raw = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    piv_gate = gate.pivot_table(index="state_idx", columns="teacher", values="net_deploy_gate")
    piv_ssr = raw.pivot_table(index="state_idx", columns="teacher", values="d_ssr_msuts")
    piv_gssr = gate.pivot_table(index="state_idx", columns="teacher", values="gate_ssr_net_msuts")
    pairs = [("p7_llm_physics", b) for b in BASELINES] + [("p7_llm_physics", v) for v in P7_VARIANTS if v != "p7_llm_physics"]
    prs = []
    for a, b in pairs:
        for metric, piv in [("raw", piv_raw), ("deploy_gate", piv_gate), ("raw_d_ssr", piv_ssr), ("gate_ssr_net", piv_gssr)]:
            x = (piv[a] - piv[b]).dropna().values
            ci = boot_mean(x)
            prs.append({"a": a, "b": b, "metric": metric, "n": len(x), "mean": float(np.mean(x)), "ci_lo": ci[0], "ci_hi": ci[1],
                        "ci_lower_ge_0": bool(ci[0] >= 0.0)})
    pd.DataFrame(prs).to_csv(OUT / "confirm_paired_diffs.csv", index=False)

    # Student-run and scene-level sensitivity for P7 vs P6
    diff_gate = (piv_gate["p7_llm_physics"] - piv_gate["p6_search_physics"]).rename("diff_p7_minus_p6_gate").reset_index()
    meta = states_df = pd.DataFrame([{k: r[k] for k in ["state_idx", "train_seed", "ckpt_ep", "scene_seed", "gate_step"]} for r in states])
    diff_gate = diff_gate.merge(meta, on="state_idx")
    by_run = diff_gate.groupby("train_seed").diff_p7_minus_p6_gate.agg(["count", "mean", "median", "min", "max"]).reset_index()
    by_run.to_csv(OUT / "confirm_by_student_run.csv", index=False)
    by_scene = diff_gate.groupby("scene_seed").diff_p7_minus_p6_gate.agg(["count", "mean", "median", "min", "max"]).reset_index()
    by_scene.to_csv(OUT / "confirm_by_scene.csv", index=False)
    by_ep = diff_gate.groupby("ckpt_ep").diff_p7_minus_p6_gate.agg(["count", "mean", "median", "min", "max"]).reset_index()
    by_ep.to_csv(OUT / "confirm_by_ep_p7_minus_p6.csv", index=False)
    # full by ep summary for all main teachers
    strata = []
    for (ep, t), g in raw.groupby(["ckpt_ep", "teacher"]):
        h = gate[(gate.ckpt_ep == ep) & (gate.teacher == t)]
        strata.append({"ckpt_ep": int(ep), "teacher": t, "raw_mean": g.delta_g_mean.mean(), "deploy_gate_mean": h.net_deploy_gate.mean(),
                       "d_ssr_msuts": g.d_ssr_msuts.mean(), "gate_accept_rate": h.deploy_gate_bit.mean()})
    pd.DataFrame(strata).to_csv(OUT / "confirm_by_ep.csv", index=False)
    run_sens = cluster_boot(diff_gate, "diff_p7_minus_p6_gate", "train_seed")
    scene_sens = cluster_boot(diff_gate, "diff_p7_minus_p6_gate", "scene_seed")

    # Decision evaluation strictly per prereg.
    p7g = gate[gate.teacher == "p7_llm_physics"]; p6g = gate[gate.teacher == "p6_search_physics"]
    p7r = raw[raw.teacher == "p7_llm_physics"]; p6r = raw[raw.teacher == "p6_search_physics"]
    diff_main = piv_gate["p7_llm_physics"] - piv_gate["p6_search_physics"]
    ci_main = boot_mean(diff_main.values)
    pt_gain = float(diff_main.mean())
    run_pos = int((by_run["mean"] > 0).sum())
    p7_net_ci = boot_mean(p7g.net_deploy_gate.values)
    p7_p10 = float(np.percentile(p7r.delta_g_mean, 10)); p6_p10 = float(np.percentile(p6r.delta_g_mean, 10))
    p7_worst = float(p7r.delta_g_mean.min()); p6_worst = float(p6r.delta_g_mean.min())
    checks_formal = {
        "point_gain_vs_P6_ge_0.25": bool(pt_gain >= 0.25),
        "paired_95ci_lower_nonneg": bool(ci_main[0] >= 0.0),
        "at_least_2_of_3_student_runs_positive": bool(run_pos >= 2),
        "delta_ssr_vs_greedy_T0_ge_-0.01": bool(float(p7r.d_ssr_msuts.mean()) >= -0.01),
        "cross_state_p10_ge_-1.0": bool(p7_p10 >= -1.0),
        "worst_state_within_P6_minus_1.0": bool(p7_worst >= p6_worst - 1.0),
        "legality_1.0": bool(float(p7r.legality_rate.mean()) == 1.0),
        "delta_delay_le_0.025": bool(float(p7r.d_delay_s.mean()) <= 0.025),
        "delta_end_backlog_le_-0.5": bool(float(p7r.d_end_backlog_mb.mean()) <= -0.5),
        "delta_ecomp_le_60": bool(float(p7r.d_ecomp_j.mean()) <= 60.0),
        "delta_ssr_P7_minus_P6_ge_-0.01": bool(float(p7r.d_ssr_msuts.mean() - p6r.d_ssr_msuts.mean()) >= -0.01),
    }
    formal_go = all(checks_formal.values())
    checks_exp = {
        "gate_vs_greedy_positive_point": bool(float(p7g.net_deploy_gate.mean()) > 0.0),
        "gate_vs_greedy_positive_paired_ci_lower_gt_0": bool(p7_net_ci[0] > 0.0),
        "gate_vs_P6_point_ge_-0.25": bool(pt_gain >= -0.25),
        "raw_ssr_vs_T0_ge_-0.01": bool(float(p7r.d_ssr_msuts.mean()) >= -0.01),
        "gated_ssr_net_vs_T0_ge_-0.01": bool(float(p7g.gate_ssr_net_msuts.mean()) >= -0.01),
        "p10_within_P6_minus_1.0": bool(p7_p10 >= p6_p10 - 1.0),
        "worst_within_P6_minus_1.0": bool(p7_worst >= p6_worst - 1.0),
        "legality_1.0": bool(float(p7r.legality_rate.mean()) == 1.0),
        "delay_le_0.025": bool(float(p7r.d_delay_s.mean()) <= 0.025),
        "end_backlog_le_-0.5": bool(float(p7r.d_end_backlog_mb.mean()) <= -0.5),
        "ecomp_le_60": bool(float(p7r.d_ecomp_j.mean()) <= 60.0),
    }
    exploratory = (not formal_go) and all(checks_exp.values())
    decision = {
        "created_at_utc+8": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "p7_policy_sha256": "eed848c50beeb59b774ddb1f7cd76f02d75625a343e5b6dd39d22e90484f9e5d",
        "strongest_non_llm": "p6_search_physics", "formal_go": bool(formal_go), "exploratory_training_allowed": bool(exploratory),
        "primary_p7_minus_p6_deploy_gate": {"mean": pt_gain, "ci": ci_main, "student_runs_positive": run_pos,
                                             "student_run_means": dict(zip(by_run.train_seed.astype(int), by_run["mean"].astype(float))),
                                             "cluster_sensitivity_student_run": run_sens, "cluster_sensitivity_scene": scene_sens,
                                             "ci_note": "point >=0.25 is minimum meaningful difference; CI lower>=0 only proves gain>0"},
        "p7_deploy_gate_vs_greedy_ci": p7_net_ci,
        "tail": {"p7_p10": p7_p10, "p6_p10": p6_p10, "p7_worst": p7_worst, "p6_worst": p6_worst},
        "checks_formal_go": checks_formal, "checks_exploratory": checks_exp,
        "decision": ("FORMAL_GO" if formal_go else ("EXPLORATORY_ONLY_FORMAL_NO_GO" if exploratory else "NO_GO")),
        "note": "If exploratory only, formal NO-GO is preserved and any v85 probe is a limited exploratory knowledge-transfer probe, not formal teacher quality GO.",
    }
    (OUT / "confirm_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    aux_summary = {
        "n_states": len(aux), "rule_trigger_states": int(sum(bool((r["rule_trigger"] or {}).get("triggered")) for _, r in aux.iterrows())),
        "rule_trigger_steps_left": sorted(set(float(r["steps_left"]) for _, r in aux.iterrows() if bool((r["rule_trigger"] or {}).get("triggered")))),
        "uid_changed_no_rule_states": int(aux.uid_changed_no_rule.sum()),
        "uid_changed_no_interaction_states": int(aux.uid_changed_no_interaction.sum()),
        "uid_changed_static_states": int(aux.uid_changed_static.sum()),
        "gen_ms_per_state": {t: float(np.mean([o["gen_ms_per_state"][t] for o in outs])) for t in ALL_TEACHERS},
        "selection_mean_distance_m": float(aux.sel_mean_distance_m.mean()), "selection_sea_fraction": float(aux.sel_sea_fraction.mean()),
        "feature_percentile_mean": {f: float(np.nanmean([r["feature_percentile"][f] for _, r in aux.iterrows()])) for f in P.FEATURES_V84},
    }
    (OUT / "confirm_aux.json").write_text(json.dumps({"summary": aux_summary, "states": aux.to_dict("records")}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(raw_summ).round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(gate_summ).round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(prs).round(3).to_string(index=False), flush=True)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print("aux:", json.dumps(aux_summary, ensure_ascii=False), flush=True)
    print(f"done {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
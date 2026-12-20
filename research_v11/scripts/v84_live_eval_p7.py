#!/usr/bin/env python
"""v84-Live P7 real LLM physics-aware teacher development evaluation (zero new API).

Uses the same 72 cached v83-Live confirmation states now declared DEVELOPMENT
data for v84, same H=10/3-CRN verification streams, same DeployGate stream,
same decode_off_k fixed-greedy-prefix approximation as v84_controls_eval.py.
Evaluates frozen real P7 full policy + low-cost ablations:
  p7_llm_physics (full), p7_no_interaction, p7_no_rule, p7_static (both off).
Baselines T6/T7/T8/P5/P6 are loaded from v84_2026-12-20/controls_eval caches.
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
import v84_physical_teacher as P  # noqa: E402
from v84_controls_eval import decode_off_k  # noqa: E402

warnings.filterwarnings("ignore")
LIVE = ROOT / "reports" / "v84_live_2026-12-20"
CONF = ROOT / "reports" / "v83_live_2026-12-18" / "confirm"
OUT = LIVE / "dev_eval"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
H = 10
VARIANTS = ["p7_llm_physics", "p7_no_interaction", "p7_no_rule", "p7_static"]
BASELINES = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics"]


def load_frozen_p7():
    r = json.loads((LIVE / "p7_hotfix1_real_result.json").read_text(encoding="utf-8"))
    if not (r.get("real") and r.get("frozen") and r.get("ok")):
        raise RuntimeError("real frozen P7 missing")
    return P.validate_p7_policy(r["policy"])


def make_variants(full):
    base = {"weights": dict(full["weights"]), "rationale": full["rationale"]}
    return {
        "p7_llm_physics": dict(base, interactions=list(full["interactions"]), rules=list(full["rules"])),
        "p7_no_interaction": dict(base, interactions=[], rules=list(full["rules"])),
        "p7_no_rule": dict(base, interactions=list(full["interactions"]), rules=[]),
        "p7_static": dict(base, interactions=[], rules=[]),
    }


def _rule_triggers(obs, full):
    out = []
    for r in full["rules"]:
        w = r["when"]
        if "steps_left_lte" in w:
            out.append({"condition": "steps_left_lte", "threshold": float(w["steps_left_lte"]), "steps_left": float(obs.get("steps_left", np.nan)),
                        "triggered": bool(int(obs["steps_left"]) <= int(w["steps_left_lte"]))})
        if "jammer_power_gt" in w:
            jp = float(obs["jammer"]["power_ratio"])
            out.append({"condition": "jammer_power_gt", "threshold": float(w["jammer_power_gt"]), "jammer_power_ratio": jp,
                        "triggered": bool(jp > float(w["jammer_power_gt"]))})
    return out


def _feature_percentiles(obs, full, uids, offk):
    X = P.feature_tensor_v84(obs, offk)
    N, M, F = X.shape
    legal = set(int(u) for u in obs.get("legal_uids", range(M)))
    pct = []
    for i in range(N):
        vals = X[i, sorted(legal), :]
        u = int(uids[i])
        row = {}
        for fi, f in enumerate(P.FEATURES_V84):
            v = float(X[i, u, fi])
            if f == "battery_norm":
                row[f] = np.nan
            else:
                row[f] = float(np.mean(vals[:, fi] <= v + 1e-12))
        pct.append(row)
    return {f: float(np.nanmean([r[f] for r in pct])) for f in P.FEATURES_V84}


def _selection_stats(obs, uids):
    users = {int(u["id"]): u for u in obs["users"]}
    agents = [f"uav_{i}" for i in range(len(obs["uavs"]))]
    dists, sea, blocked = [], [], []
    for i, u in enumerate(uids):
        uu = users[int(u)]
        dists.append(float(uu["dist_to_uavs_m"][i]))
        sea.append(1.0 if uu.get("region") == "sea" else 0.0)
        blocked.append(1.0 if bool(uu.get("link_blocked")) else 0.0)
    jam = obs["jammer"]
    jammed_uav = sum(1 for i, a in enumerate(agents) if float(jam.get("power_ratio", 0.0)) > 0.0 and int(obs["uavs"][i].get("is_current_jammed_channel", 0)) == 1)
    return {
        "sel_mean_dist_ue_uav_m": float(np.mean(dists)),
        "sel_sea_fraction": float(np.mean(sea)),
        "sel_blocked_fraction": float(np.mean(blocked)),
        "jammer_power_ratio": float(jam.get("power_ratio", 0.0)),
        "jammer_current_channel_jammed": int(jam.get("current_jammed_channel", 0)),
        "n_jammed_uavs": int(jammed_uav),
        "n_legal_users": int(len(obs.get("legal_uids", []))),
    }


def process_stratum(task):
    sd, ck, records = task
    fn = CACHE / f"DeployGate_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        d = json.loads(fn.read_text(encoding="utf-8"))
        return d
    t0 = time.time()
    full = load_frozen_p7()
    pols = make_variants(full)
    runner = E.S.build_runner(f"DeployGate_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M = int(runner.env.M); actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    choose_stoch = V81._choose_stochastic(runner)
    jammer = V81._jammer_fn(runner)
    raw_rows, gate_rows, feat_rows, trig_rows, uid_rows = [], [], [], [], []
    gen_ms = {v: 0.0 for v in VARIANTS}
    for rr in records:
        sidx = int(rr["state_idx"]); obs = rr["llm_observation"]
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], list(map(int, st["greedy_uids"]))
        sample_seed = 810000 + sidx * 131
        a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents, sample_seed)
        offk = [decode_off_k(runner.env, a_greedy[aid]) for aid in agents]
        cand_uids = {}
        for v in VARIANTS:
            tg = time.time()
            cand_uids[v] = P.assign_uids_v84(obs, pols[v], offk)
            gen_ms[v] += (time.time() - tg) * 1000.0
        first_dep = {v: V81._action_from_uids(actor, obs_dict, agents, cand_uids[v], M)[0] for v in VARIANTS}
        # rule trigger & UID change diagnostics
        trg = _rule_triggers(obs, full)
        trig_rows.append({"state_idx": sidx, "train_seed": int(sd), "ckpt_ep": int(ck),
                          "steps_left": float(obs["steps_left"]), "jammer_power_ratio": float(obs["jammer"]["power_ratio"]),
                          "rule_triggered": bool(any(x["triggered"] for x in trg)), "detail": trg,
                          "uid_changed_no_interaction": int(cand_uids["p7_no_interaction"] != cand_uids["p7_llm_physics"]),
                          "uid_changed_no_rule": int(cand_uids["p7_no_rule"] != cand_uids["p7_llm_physics"]),
                          "uid_changed_static": int(cand_uids["p7_static"] != cand_uids["p7_llm_physics"])})
        uid_rows.append({"state_idx": sidx, "full_uids": list(map(int, cand_uids["p7_llm_physics"])),
                         "no_interaction_uids": list(map(int, cand_uids["p7_no_interaction"])),
                         "no_rule_uids": list(map(int, cand_uids["p7_no_rule"])),
                         "static_uids": list(map(int, cand_uids["p7_static"]))})
        feat_rows.append({"state_idx": sidx, "percentile": _feature_percentiles(obs, full, cand_uids["p7_llm_physics"], offk),
                          "selection": _selection_stats(obs, cand_uids["p7_llm_physics"])})

        def akey(a):
            return tuple(np.asarray(a[aid], dtype=np.float32).tobytes() for aid in agents)

        verify = {v: {"d": [], "m": []} for v in VARIANTS}
        for r in range(3):
            br_seed = 840000 + sidx * 131 + r * 7919
            off = 251 + 137 * r + (sidx % 19)
            bs = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, br_seed, off, H)
            cache_b = {}
            for v in VARIANTS:
                k = akey(first_dep[v])
                if k not in cache_b:
                    bt = V81._run_branch(snap, agents, first_dep[v], choose_greedy, jammer, br_seed, off, H)
                    cache_b[k] = (float(bt["disc"] - bs["disc"]), V82._branch_metrics(bt, bs))
                dv, mv = cache_b[k]
                verify[v]["d"].append(dv); verify[v]["m"].append(mv)

        gseed_d = 920000 + sidx * 97
        goff_d = 71 + (sidx % 13)
        bs_g = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
        gate_cache = {}
        for v in VARIANTS:
            k = akey(first_dep[v])
            if k not in gate_cache:
                bt_g = V81._run_branch(snap, agents, first_dep[v], choose_greedy, jammer, gseed_d, goff_d, H)
                gate_cache[k] = (float(bt_g["disc"] - bs_g["disc"]), float((bt_g["ssr_mean"] - bs_g["ssr_mean"]) / 1e6), V82._branch_metrics(bt_g, bs_g))
            dG_d, dSSR_d, mv_g = gate_cache[k]
            v10 = np.array(verify[v]["d"], dtype=float)
            vm = float(v10.mean()); m10 = verify[v]["m"]
            bit = int(dG_d > 0.0); bit_or = int(vm > 0.0)
            uids = cand_uids[v]
            raw_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"), "scene_seed": int(rr["scene_seed"]),
                "gate_step": int(rr["gate_step"]), "teacher": v, "cand_uids": ";".join(map(str, uids)),
                "greedy_uids": ";".join(map(str, u_greedy)),
                "legality_rate": V81._legality(uids, M), "internal_uid_conflict_rate": V81._conflicts(uids),
                "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(uids, u_greedy)])),
                "exact_joint_match_greedy": int(list(uids) == list(u_greedy)),
                "delta_g_mean": vm, "delta_g_std_across_streams": float(v10.std(ddof=1)),
                "delta_g_median": float(np.median(v10)), "delta_g_min": float(v10.min()),
                "delta_g_p10": float(np.percentile(v10, 10)),
                "positive_stream_rate": float(np.mean(v10 > 0)), "positive_mean_rate": int(vm > 0),
                "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                "gen_ms": gen_ms[v] / len(records), "latency_ms": 0.0, "api_calls": 0, "api_cost_cny": 0.0,
                "uid_changed_vs_full": int(list(uids) != list(cand_uids["p7_llm_physics"])),
                **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
            })
            gate_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"), "scene_seed": int(rr["scene_seed"]),
                "gate_step": int(rr["gate_step"]), "teacher": v,
                "verification_mean_delta": vm, "oracle_bit": bit_or,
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
    out = {"raw_rows": raw_rows, "gate_rows": gate_rows, "feat_rows": feat_rows, "trig_rows": trig_rows,
           "uid_rows": uid_rows, "gen_ms_per_state": {v: gen_ms[v] / len(records) for v in VARIANTS},
           "elapsed_sec": time.time() - t0}
    fn.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[v84-p7-dev] s{sd} ep{ck} sec={time.time()-t0:.1f} raw={len(raw_rows)}", flush=True)
    return out


def worker(task):
    return process_stratum(task)


def boot(x, n=4000, seed=8403):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main():
    t0 = time.time()
    states = [json.loads(l) for l in (CONF / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by = {}
    for r in states:
        by.setdefault((int(r["train_seed"]), int(r["ckpt_ep"])), []).append(r)
    tasks = [(sd, ck, recs) for (sd, ck), recs in sorted(by.items())]
    outs = []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as pool:
        for o in pool.imap_unordered(worker, tasks):
            outs.append(o)
    raw_rows = [x for o in outs for x in o["raw_rows"]]
    gate_rows = [x for o in outs for x in o["gate_rows"]]
    feat_rows = sorted([x for o in outs for x in o["feat_rows"]], key=lambda x: x["state_idx"])
    trig_rows = sorted([x for o in outs for x in o["trig_rows"]], key=lambda x: x["state_idx"])
    uid_rows = sorted([x for o in outs for x in o["uid_rows"]], key=lambda x: x["state_idx"])
    raw_p7 = pd.DataFrame(raw_rows).sort_values(["state_idx", "teacher"])
    gate_p7 = pd.DataFrame(gate_rows).sort_values(["state_idx", "teacher"])
    raw_p7.to_csv(OUT / "p7_dev_cand_raw72.csv", index=False)
    gate_p7.to_csv(OUT / "p7_dev_gates72.csv", index=False)

    # Load frozen baseline caches from v84 controls eval.
    base_raw = pd.read_csv(ROOT / "reports/v84_2026-12-20/controls_eval/controls_cand_raw72.csv")
    base_gate = pd.read_csv(ROOT / "reports/v84_2026-12-20/controls_eval/controls_gates72.csv")
    base_raw = base_raw[base_raw.teacher.isin(BASELINES)]
    base_gate = base_gate[base_gate.teacher.isin(BASELINES)]

    # raw summary for P7 variants
    raw_summ = []
    for t, g in raw_p7.groupby("teacher"):
        raw_summ.append({"teacher": t, "n": len(g), "raw_mean": g.delta_g_mean.mean(), "raw_median": g.delta_g_mean.median(),
                         "positive_rate": (g.delta_g_mean > 0).mean(), "correct_cross_state_p10": np.percentile(g.delta_g_mean, 10),
                         "worst": g.delta_g_mean.min(), "d_ssr_msuts": g.d_ssr_msuts.mean(), "d_thr_mbits": g.d_thr_mbits.mean(),
                         "d_delay_s": g.d_delay_s.mean(), "d_efly_j": g.d_efly_j.mean(), "d_ecomp_j": g.d_ecomp_j.mean(),
                         "d_end_backlog_mb": g.d_end_backlog_mb.mean(), "uid_agreement_greedy": g.uid_agreement_per_agent_greedy.mean(),
                         "gen_ms_per_state": g.gen_ms.mean()})
    pd.DataFrame(raw_summ).to_csv(OUT / "p7_dev_raw_summary.csv", index=False)

    gate_summ = []
    for t, h in gate_p7.groupby("teacher"):
        n = len(h); acc = int(h.deploy_gate_bit.sum()); pos = int(h.oracle_bit.sum()); neg = n - pos
        gate_summ.append({"teacher": t, "n": n, "net_deploy_gate": h.net_deploy_gate.mean(), "net_oracle": h.net_oracle.mean(),
                          "deploy_accept_rate": h.deploy_gate_bit.mean(),
                          "false_accept_rate": h.false_accept_deploy.mean(), "false_reject_rate": h.false_reject_deploy.mean(),
                          "false_accept_given_neg": h.false_accept_deploy.sum() / max(neg, 1),
                          "false_reject_given_pos": h.false_reject_deploy.sum() / max(pos, 1),
                          "accepted_mean_verify_delta": h.accepted_verify_delta_deploy.mean(),
                          "accepted_negative_rate": ((h.accepted_verify_delta_deploy < 0).sum() / max(acc, 1)),
                          "opportunity_loss": h.opportunity_loss_deploy.mean(),
                          "avoided_negative_loss": h.avoided_negative_loss_deploy.mean(),
                          "gate_ssr_net_msuts": h.gate_ssr_net_msuts.mean(),
                          "gate_dG_bias": (h.deploy_gate_delta_h10 - h.verification_mean_delta).mean(),
                          "gate_dG_mae": (h.deploy_gate_delta_h10 - h.verification_mean_delta).abs().mean(),
                          "gate_dG_corr_verify": float(np.corrcoef(h.deploy_gate_delta_h10, h.verification_mean_delta)[0, 1]) if h.verification_mean_delta.std() > 0 else np.nan,
                          "extra_sim_steps_per_request": 20.0})
    pd.DataFrame(gate_summ).to_csv(OUT / "p7_dev_gate_summary.csv", index=False)

    # Merge all teachers table + paired diffs.
    raw_all = pd.concat([base_raw, raw_p7], ignore_index=True)
    gate_all = pd.concat([base_gate, gate_p7], ignore_index=True)
    raw_all.to_csv(OUT / "all_dev_cand_raw72.csv", index=False)
    gate_all.to_csv(OUT / "all_dev_gates72.csv", index=False)
    piv_raw = raw_all.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    piv_gate = gate_all.pivot_table(index="state_idx", columns="teacher", values="net_deploy_gate")
    piv_ssr = raw_all.pivot_table(index="state_idx", columns="teacher", values="d_ssr_msuts")
    piv_gssr = gate_all.pivot_table(index="state_idx", columns="teacher", values="gate_ssr_net_msuts")
    pairs = [("p7_llm_physics", b) for b in BASELINES] + [
        ("p7_llm_physics", "p7_no_interaction"), ("p7_llm_physics", "p7_no_rule"), ("p7_llm_physics", "p7_static"),
        ("p6_search_physics", "p7_static"), ("t8_llm_score", "t6_human_score")]
    prs = []
    for a, b in pairs:
        for metric, piv in [("raw", piv_raw), ("deploy_gate", piv_gate), ("raw_d_ssr", piv_ssr), ("gate_ssr_net", piv_gssr)]:
            if a not in piv.columns or b not in piv.columns:
                continue
            x = (piv[a] - piv[b]).dropna().values
            ci = boot(x)
            prs.append({"a": a, "b": b, "metric": metric, "n": len(x), "mean": float(np.mean(x)), "ci_lo": ci[0], "ci_hi": ci[1]})
    pd.DataFrame(prs).to_csv(OUT / "p7_dev_paired_diffs.csv", index=False)

    # Strata ep100/200/400 summaries for P7 variants and key baselines.
    strata = []
    for (ep, t), g in raw_all.groupby(["ckpt_ep", "teacher"]):
        h = gate_all[(gate_all.ckpt_ep == ep) & (gate_all.teacher == t)]
        if t in BASELINES + VARIANTS:
            strata.append({"ckpt_ep": int(ep), "teacher": t, "raw_mean": g.delta_g_mean.mean(), "deploy_gate_mean": h.net_deploy_gate.mean(),
                           "d_ssr_msuts": g.d_ssr_msuts.mean(), "gate_accept_rate": h.deploy_gate_bit.mean()})
    pd.DataFrame(strata).to_csv(OUT / "p7_dev_by_ep.csv", index=False)

    # Feature percentile / selection stats / rule triggers / ablation identity.
    feat_agg = {f: float(np.nanmean([r["percentile"][f] for r in feat_rows])) for f in P.FEATURES_V84}
    sel_agg = {k: float(np.mean([r["selection"][k] for r in feat_rows])) for k in feat_rows[0]["selection"]}
    abl = {
        "n_states": len(trig_rows),
        "rule_condition_trigger_states": int(sum(1 for r in trig_rows if r["rule_triggered"])),
        "rule_condition_trigger_examples": sorted(set([x["condition"] for r in trig_rows for x in r["detail"] if x["triggered"]])),
        "uid_changed_vs_no_interaction_states": int(sum(r["uid_changed_no_interaction"] for r in trig_rows)),
        "uid_changed_vs_no_rule_states": int(sum(r["uid_changed_no_rule"] for r in trig_rows)),
        "uid_changed_vs_static_states": int(sum(r["uid_changed_static"] for r in trig_rows)),
        "steps_left_values": sorted(set(float(r["steps_left"]) for r in trig_rows)),
        "jammer_power_values": sorted(set(float(r["jammer_power_ratio"]) for r in trig_rows)),
        "gen_ms_per_state": {v: float(np.mean([o["gen_ms_per_state"][v] for o in outs])) for v in VARIANTS},
        "feature_selected_percentile_mean": feat_agg,
        "selection_mean": sel_agg,
        "rule_triggers_by_state": trig_rows,
        "uids_by_state": uid_rows,
    }
    (OUT / "p7_dev_aux.json").write_text(json.dumps(abl, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_states": len(states), "n_baselines": BASELINES,
            "variants": VARIANTS, "H": H, "n_verify_streams": 3,
            "protocol": "identical to v84_controls_eval.py: 3 CRN verify streams + 1 DeployGate stream; fixed greedy-prefix off/k approximation identical for P5/P6/P7",
            "dev_reference_target_gate": 3.299, "elapsed_sec": round(time.time() - t0, 1)}
    (OUT / "p7_dev_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(raw_summ).round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(gate_summ).round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(prs).round(3).to_string(index=False), flush=True)
    print("aux summary:", {k: abl[k] for k in abl if k not in ("rule_triggers_by_state", "uids_by_state")}, flush=True)
    print(f"done {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
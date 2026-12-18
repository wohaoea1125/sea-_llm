#!/usr/bin/env python
"""v82: Fair teacher comparison on the 72 pre-selected dev states (zero real LLM API).

T0 MAPPO greedy, T1 MAPPO sampled, T2 random legal, T3 heuristic, T4 zone_soft.
T5 real LLM is intentionally left unavailable while the owner budget authorization
is absent (`enabled=false` in llm_budget_v81.json); no API is called here.

Protocols
---------
- deploy verification: 3 independent CRN pairs, H=10, deployment-consistent
  greedy policy (first step UID from candidate + deterministic continuous action
  under candidate's own prefix; continuation teacher-free student greedy).
  Seeds 840000 + state_idx*131 + r*7919, offsets 251+137*r+(state_idx%19).
- Original Gate: exactly v80/v81 original protocol (step-1 sampled student action
  with only UID replaced; stochastic continuation; gate stream seed
  770000 + state_idx*97, offset 0, H=10).
- DeployGate: one CRN pair, H=10, deployment-consistent greedy, independent
  stream seed 920000 + state_idx*97, offset 71 + (state_idx%13).
- Oracle: accept iff the mean of the 3 independent deploy verification pairs > 0
  (ideal screening reference; in-sample selection upper bound).
- H10/H20 paired horizon control: same stream seed/offset, run H=20 and compare
  to H=10; repeated-stream variance is summarized from the 3 independent streams.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_v80_2026_12_17 as E  # noqa: E402
import eval_v81_deploygate as E81  # noqa: E402,F401  (registers runner keys)
import prior_audition as PA  # noqa: E402
import teacher_filter as TF  # noqa: E402
import v81_stage2_teacher_audit as V81  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v82_2026-12-18" / "teacher72"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
LLM_PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
H = 10
H2 = 20
TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "heuristic", "zone_soft"]


def _build_gate_state(runner, scene, gate_step):
    env = runner.env
    M = int(env.M)
    torch.manual_seed((int(scene) * 1000003 + 17) % (2 ** 31 - 1))
    obs, _ = env.reset(seed=int(scene))
    for step in range(1, int(gate_step) + 1):
        agents = env.agents.copy()
        js = env.get_jammer_state()
        jm = env.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        env.set_jammer_exec_action(ja)
        a_g, u_g, _ = V81._greedy_action(runner.agent.actor, obs, agents, M)
        if step == int(gate_step):
            return {
                "snap": TF.snapshot_env(env), "obs": obs, "agents": agents,
                "env_state": env._build_llm_env_state(), "greedy_uids": list(map(int, u_g)),
                "greedy_action": a_g,
            }
        nxt, _, _, _, _ = env.step(a_g)
        obs = nxt
    raise RuntimeError("gate_step not reached")


def _branch_metrics(bt, bs):
    d = V81._metrics_diff(bt, bs)
    for k in TF.COMP_INFO_KEYS:
        d["d_" + k] = float(bt["comps"][k] - bs["comps"][k])
    return d


def _process_stratum(task):
    arm, sd, ck, records = task
    t0 = time.time()
    fn = CACHE / f"{arm}_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        d = json.loads(fn.read_text(encoding="utf-8"))
        return d["raw_rows"], d["gate_rows"]

    runner = E.S.build_runner(f"{arm}_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M, N = int(runner.env.M), int(runner.env.N)
    actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    choose_stoch = V81._choose_stochastic(runner)
    jammer = V81._jammer_fn(runner)
    raw_rows, gate_rows = [], []

    for rr in records:
        sidx = int(rr["state_idx"])
        st = _build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents_order, env_state = st["snap"], st["obs"], st["agents"], st["env_state"]
        a_greedy, u_greedy = st["greedy_action"], st["greedy_uids"]
        sample_seed = 810000 + sidx * 131
        a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents_order, sample_seed)

        pri_zone = PA._zone_prior(env_state, M, N, PA._OUTSIDE_SHARE["zone_soft"])
        uz, _ = TF.teacher_joint_uids(pri_zone, agents_order, M)
        uh = V81._simple_heuristic_uids(env_state, agents_order, M)
        ur = V81._random_legal_uids(agents_order, M, rng_seed=881000 + sidx)
        cand_uids = {
            "mappo_greedy": list(map(int, u_greedy)),
            "mappo_sampled": list(map(int, u_sample)),
            "random_legal": list(map(int, ur)),
            "heuristic": list(map(int, uh)),
            "zone_soft": list(map(int, uz)),
        }
        first_dep = {}
        for t in TEACHERS:
            a_dep, _ = V81._action_from_uids(actor, obs_dict, agents_order, cand_uids[t], M)
            first_dep[t] = a_dep

        verify = {t: {"d10": [], "d20": [], "m10": [], "m20": []} for t in TEACHERS}
        for r in range(3):
            br_seed = 840000 + sidx * 131 + r * 7919
            off = 251 + 137 * r + (sidx % 19)
            bs10 = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H)
            bs20 = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H2)
            for t in TEACHERS:
                if t == "mappo_greedy":
                    bt10, bt20 = bs10, bs20
                else:
                    bt10 = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, br_seed, off, H)
                    bt20 = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, br_seed, off, H2)
                verify[t]["d10"].append(float(bt10["disc"] - bs10["disc"]))
                verify[t]["d20"].append(float(bt20["disc"] - bs20["disc"]))
                verify[t]["m10"].append(_branch_metrics(bt10, bs10))
                verify[t]["m20"].append(_branch_metrics(bt20, bs20))

        gseed_o = 770000 + sidx * 97
        bs_orig = V81._run_branch(snap, agents_order, a_sample, choose_stoch, jammer, gseed_o, 0, H)
        orig_gate = {}
        for t in TEACHERS:
            if t == "mappo_sampled":
                bt = bs_orig
            else:
                ft = {a: np.array(a_sample[a], dtype=np.float32, copy=True) for a in agents_order}
                for i, aid in enumerate(agents_order):
                    ft[aid][0] = TF.encode_uid(cand_uids[t][i], M)
                bt = V81._run_branch(snap, agents_order, ft, choose_stoch, jammer, gseed_o, 0, H)
            d = float(bt["disc"] - bs_orig["disc"])
            orig_gate[t] = {"delta": d, "bit": int(d > 0.0)}

        gseed_d = 920000 + sidx * 97
        goff_d = 71 + (sidx % 13)
        bs_g10 = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
        bs_g20 = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H2)
        dgate = {}
        for t in TEACHERS:
            if t == "mappo_greedy":
                bt10, bt20 = bs_g10, bs_g20
            else:
                bt10 = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H)
                bt20 = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H2)
            d10 = float(bt10["disc"] - bs_g10["disc"])
            d20 = float(bt20["disc"] - bs_g20["disc"])
            dgate[t] = {"delta10": d10, "bit10": int(d10 > 0.0),
                        "delta20": d20, "bit20": int(d20 > 0.0)}

        for t in TEACHERS:
            v10 = np.array(verify[t]["d10"], dtype=float)
            v20 = np.array(verify[t]["d20"], dtype=float)
            vm, v20m = float(v10.mean()), float(v20.mean())
            raw_rows.append({
                "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
                "teacher": t,
                "cand_uids": ";".join(map(str, cand_uids[t])),
                "greedy_uids": ";".join(map(str, u_greedy)),
                "legality_rate": V81._legality(cand_uids[t], M),
                "internal_uid_conflict_rate": V81._conflicts(cand_uids[t]),
                "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(cand_uids[t], u_greedy)])),
                "exact_joint_match_greedy": int(list(cand_uids[t]) == list(u_greedy)),
                "delta_g_mean": vm,
                "delta_g_std_across_streams": float(v10.std(ddof=1)),
                "delta_g_median": float(np.median(v10)),
                "delta_g_min": float(v10.min()),
                "delta_g_p10": float(np.percentile(v10, 10)),
                "positive_stream_rate": float(np.mean(v10 > 0)),
                "positive_mean_rate": int(vm > 0),
                "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                "h20_delta_g_mean": v20m,
                "h20_delta_g_streams": ";".join(f"{x:.6f}" for x in v20),
                "h20_minus_h10_mean": float(np.mean(v20 - v10)),
                "h20_minus_h10_std": float(np.std(v20 - v10, ddof=1)),
                "h10_within_state_stream_sd": float(v10.std(ddof=1)),
                "h20_within_state_stream_sd": float(v20.std(ddof=1)),
                "latency_ms": 0.0 if t in ("mappo_greedy", "mappo_sampled") else float(
                    {"random_legal": 0.05, "heuristic": 0.15, "zone_soft": 1.0}.get(t, 0.0)),
                "api_calls": 0, "api_cost_usd": 0.0,
                **{k: float(np.mean([m[k] for m in verify[t]["m10"]])) for k in verify[t]["m10"][0]},
                **{"h20_" + k: float(np.mean([m[k] for m in verify[t]["m20"]])) for k in verify[t]["m20"][0]},
            })

            bits_o = orig_gate[t]["bit"]
            bits_d = dgate[t]["bit10"]
            bits_d20 = dgate[t]["bit20"]
            bits_or = int(vm > 0.0)
            oracle_same_k_d = float(np.sort(np.maximum(v10, 0.0))[::-1][:max(bits_d, 0)].sum()) if bits_d > 0 else 0.0
            oracle_same_k_o = float(np.sort(np.maximum(v10, 0.0))[::-1][:max(bits_o, 0)].sum()) if bits_o > 0 else 0.0
            gate_rows.append({
                "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]), "teacher": t,
                "verification_mean_delta": vm,
                "oracle_bit": bits_or,
                "orig_gate_bit": bits_o, "orig_gate_delta_h10": float(orig_gate[t]["delta"]),
                "deploy_gate_bit": bits_d, "deploy_gate_delta_h10": float(dgate[t]["delta10"]),
                "deploy_gate_bit_h20": bits_d20, "deploy_gate_delta_h20": float(dgate[t]["delta20"]),
                "net_original_gate": float(bits_o * vm),
                "net_deploy_gate": float(bits_d * vm),
                "net_oracle": float(max(vm, 0.0)),
                "net_deploy_gate_h20_gate": float(bits_d20 * vm),
                "accepted_verify_delta_orig": float(vm) if bits_o else np.nan,
                "accepted_verify_delta_deploy": float(vm) if bits_d else np.nan,
                "false_accept_orig": int(bits_o == 1 and bits_or == 0),
                "false_reject_orig": int(bits_o == 0 and bits_or == 1),
                "false_accept_deploy": int(bits_d == 1 and bits_or == 0),
                "false_reject_deploy": int(bits_d == 0 and bits_or == 1),
                "false_accept_deploy_h20": int(bits_d20 == 1 and bits_or == 0),
                "false_reject_deploy_h20": int(bits_d20 == 0 and bits_or == 1),
                "oracle_same_accept_k_orig": oracle_same_k_o,
                "oracle_same_accept_k_deploy": oracle_same_k_d,
                "extra_sim_steps_orig_gate": 20,
                "extra_sim_steps_deploy_gate": 20,
                "extra_sim_steps_oracle_review": 60,
                "extra_sim_steps_deploy_gate_h20": 40,
            })

    fn.write_text(json.dumps({"raw_rows": raw_rows, "gate_rows": gate_rows}, ensure_ascii=False), encoding="utf-8")
    print(f"[v82-teacher72] {arm} s{sd} ep{ck} n={len(records)} sec={time.time()-t0:.1f}", flush=True)
    return raw_rows, gate_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sel = pd.read_csv(LLM_PREP / "llm_selection72.csv").sort_values("state_idx").reset_index(drop=True)
    if args.limit:
        sel = sel.iloc[: args.limit].copy()

    budget_p = LLM_PREP / "llm_budget_v81.json"
    budget = json.loads(budget_p.read_text(encoding="utf-8")) if budget_p.exists() else {}
    budget_enabled = bool(budget.get("enabled", False))
    t5_available = False
    status_rows = []
    for _, r in sel.iterrows():
        status_rows.append({
            "state_idx": int(r.state_idx), "arm": r.arm, "train_seed": int(r.train_seed),
            "ckpt_ep": int(r.ckpt_ep), "scene_seed": int(r.scene_seed),
            "gate_step": int(r.gate_step),
            "t5_status": ("available" if t5_available else
                          ("api_disabled_no_owner_authorization" if not budget_enabled else "no_real_result_file")),
            "api_enabled_in_budget": int(budget_enabled), "api_calls": 0,
        })
    pd.DataFrame(status_rows).to_csv(OUT / "llm_status72.csv", index=False)

    tasks = []
    for (arm, sd, ck), grp in sel.groupby(["arm", "train_seed", "ckpt_ep"], sort=False):
        tasks.append((arm, int(sd), int(ck), grp.to_dict("records")))

    t_start = time.time()
    raw_rows, gate_rows = [], []
    if args.workers <= 1:
        for t in tasks:
            a, b = _process_stratum(t)
            raw_rows.extend(a); gate_rows.extend(b)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            for a, b in pool.imap_unordered(_process_stratum, tasks):
                raw_rows.extend(a); gate_rows.extend(b)

    raw = pd.DataFrame(raw_rows).sort_values(["state_idx", "teacher"])
    gdf = pd.DataFrame(gate_rows).sort_values(["state_idx", "teacher"])
    raw.to_csv(OUT / "cand_raw72.csv", index=False)
    gdf.to_csv(OUT / "gate72.csv", index=False)

    raw_sum = []
    for t, g in raw.groupby("teacher"):
        raw_sum.append({
            "teacher": t, "n_states": len(g),
            "mean_delta_g": g.delta_g_mean.mean(),
            "median_delta_g": g.delta_g_mean.median(),
            "std_across_states": g.delta_g_mean.std(ddof=1),
            "mean_stream_p10": g.delta_g_p10.mean(),
            "min_state_mean": g.delta_g_mean.min(),
            "positive_state_rate": (g.delta_g_mean > 0).mean(),
            "positive_stream_rate": g.positive_stream_rate.mean(),
            "uid_legality_rate": g.legality_rate.mean(),
            "internal_conflict_rate": g.internal_uid_conflict_rate.mean(),
            "uid_agreement_agent_greedy": g.uid_agreement_per_agent_greedy.mean(),
            "exact_joint_match_greedy": g.exact_joint_match_greedy.mean(),
            "mean_within_state_stream_sd_h10": g.h10_within_state_stream_sd.mean(),
            "mean_within_state_stream_sd_h20": g.h20_within_state_stream_sd.mean(),
            "mean_h20_minus_h10": g.h20_minus_h10_mean.mean(),
            "mean_delta_g_h20": g.h20_delta_g_mean.mean(),
            "d_ssr_msuts": g.d_ssr_msuts.mean(), "d_thr_mbits": g.d_thr_mbits.mean(),
            "d_delay_s": g.d_delay_s.mean(), "d_efly_j": g.d_efly_j.mean(),
            "d_ecomp_j": g.d_ecomp_j.mean(), "d_end_backlog_mb": g.d_end_backlog_mb.mean(),
            "d_mean_backlog_mb": g.d_mean_backlog_mb.mean(),
            "latency_ms_static": g.latency_ms.mean(), "api_calls": 0,
        })
    raw_sum = pd.DataFrame(raw_sum).sort_values("mean_delta_g", ascending=False)
    raw_sum.to_csv(OUT / "summary_raw_candidates.csv", index=False)

    piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    pair_rows = []
    for i, a in enumerate(TEACHERS):
        for b in TEACHERS[i + 1:]:
            d = (piv[a] - piv[b]).dropna()
            pair_rows.append({"teacher_a": a, "teacher_b": b, "n": len(d),
                              "mean_paired_diff": d.mean(), "std": d.std(ddof=1),
                              "positive_rate": (d > 0).mean()})
    pd.DataFrame(pair_rows).to_csv(OUT / "paired_candidate_diffs.csv", index=False)

    gate_sum = []
    for t, g in gdf.groupby("teacher"):
        n = len(g)
        oracle_pos = g.oracle_bit == 1
        gate_sum.append({
            "teacher": t, "n_states": n,
            "oracle_accept_rate": g.oracle_bit.mean(),
            "orig_accept_rate": g.orig_gate_bit.mean(),
            "deploy_accept_rate": g.deploy_gate_bit.mean(),
            "deploy_h20_accept_rate": g.deploy_gate_bit_h20.mean(),
            "orig_false_accept_rate": g.false_accept_orig.mean(),
            "orig_false_reject_rate": g.false_reject_orig.mean(),
            "deploy_false_accept_rate": g.false_accept_deploy.mean(),
            "deploy_false_reject_rate": g.false_reject_deploy.mean(),
            "deploy_h20_false_accept_rate": g.false_accept_deploy_h20.mean(),
            "deploy_h20_false_reject_rate": g.false_reject_deploy_h20.mean(),
            "orig_false_accept_given_neg": (g.false_accept_orig.sum() / max(int((~oracle_pos).sum()), 1)),
            "orig_false_reject_given_pos": (g.false_reject_orig.sum() / max(int(oracle_pos.sum()), 1)),
            "deploy_false_accept_given_neg": (g.false_accept_deploy.sum() / max(int((~oracle_pos).sum()), 1)),
            "deploy_false_reject_given_pos": (g.false_reject_deploy.sum() / max(int(oracle_pos.sum()), 1)),
            "net_original_gate": g.net_original_gate.mean(),
            "net_deploy_gate": g.net_deploy_gate.mean(),
            "net_deploy_gate_h20_gate": g.net_deploy_gate_h20_gate.mean(),
            "net_oracle": g.net_oracle.mean(),
            "accepted_mean_orig": g.accepted_verify_delta_orig.mean(),
            "accepted_mean_deploy": g.accepted_verify_delta_deploy.mean(),
            "accepted_negative_rate_orig": (g.accepted_verify_delta_orig < 0).sum() / max(int(g.orig_gate_bit.sum()), 1),
            "accepted_negative_rate_deploy": (g.accepted_verify_delta_deploy < 0).sum() / max(int(g.deploy_gate_bit.sum()), 1),
            "oracle_same_k_orig": g.oracle_same_accept_k_orig.mean(),
            "oracle_same_k_deploy": g.oracle_same_accept_k_deploy.mean(),
            "deploy_gap_to_oracle": g.net_oracle.mean() - g.net_deploy_gate.mean(),
            "extra_sim_steps_per_request_orig_gate": 20.0,
            "extra_sim_steps_per_request_deploy_gate": 20.0,
            "extra_sim_steps_per_request_deploy_gate_h20": 40.0,
            "extra_sim_steps_per_request_oracle_review": 60.0,
            "total_extra_sim_steps_orig_gate": 20.0 * n,
            "total_extra_sim_steps_deploy_gate": 20.0 * n,
            "total_extra_sim_steps_deploy_gate_h20": 40.0 * n,
            "total_extra_sim_steps_oracle_review": 60.0 * n,
        })
    gate_sum = pd.DataFrame(gate_sum).sort_values("net_deploy_gate", ascending=False)
    gate_sum.to_csv(OUT / "summary_gates.csv", index=False)

    for key in ["stage", "arm", "train_seed", "ckpt_ep"]:
        raw.groupby([key, "teacher"]).delta_g_mean.mean().unstack().to_csv(OUT / f"summary_raw_by_{key}.csv")
        gdf.groupby([key, "teacher"])[["net_original_gate", "net_deploy_gate", "net_oracle",
                                       "orig_gate_bit", "deploy_gate_bit"]].mean().unstack().to_csv(
            OUT / f"summary_gate_by_{key}.csv")

    meta = {
        "n_states": int(len(sel)), "teachers_evaluated": TEACHERS,
        "t5_real_llm_status": ("available" if t5_available else "disabled_no_owner_authorization"),
        "api_calls": 0, "budget_enabled": bool(budget_enabled),
        "gate_stream": "deploy seed=920000+state_idx*97 offset=71+state_idx%13 H=10; orig seed=770000+state_idx*97 offset=0 H=10",
        "verify_streams": "840000+state_idx*131+r*7919, offset=251+137*r+(state_idx%19), r=0,1,2, H=10",
        "h20_paired": "same seeds/offsets as verify and deploy gate, run to H=20",
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (OUT / "summary_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    print(raw_sum.to_string(index=False))
    print(gate_sum[["teacher", "orig_accept_rate", "deploy_accept_rate", "net_original_gate",
                    "net_deploy_gate", "net_oracle", "deploy_gap_to_oracle"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
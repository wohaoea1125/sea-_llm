#!/usr/bin/env python
"""v83-Live independent confirmation (zero new API).

Students: v81_DeployGate seeds 0/1/2, ckpts 100/200/400 (independent runs, not
used in v82/v83 dev 72-state selection). New scenes 97001..97018 (8 scenes,
gate steps 1/41 alternating), new state_idx 6001..6072, new CRN streams via
state_idx. Teachers: T0/T1/T2/T6/T7/T8 (+T8-static audit duplicate).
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
import eval_v81_deploygate as E81  # noqa: E402,F401 (registers DeployGate_s0..2)
import prior_audition as PA  # noqa: E402
import teacher_filter as TF  # noqa: E402
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402
import v81_llm_prepare as VPREP  # noqa: E402
import v83_scoring_teacher as T  # noqa: E402

warnings.filterwarnings("ignore")

LIVE = ROOT / "reports" / "v83_live_2026-12-18"
CONF = LIVE / "confirm"
CONF.mkdir(parents=True, exist_ok=True)
CACHE = CONF / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
STATES = CONF / "confirm_states72.jsonl"
T7_META = ROOT / "reports" / "v83_2026-12-18" / "t7_search" / "t7_search_meta.json"
T8_RESULT = LIVE / "t8_real_result.json"
H = 10
SCENES = [97001, 97003, 97006, 97008, 97011, 97013, 97016, 97018]
STEPS = [1, 41, 1, 41, 1, 41, 1, 41]
CKPTS = [100, 200, 400]
TEACHERS = ["mappo_greedy", "mappo_sampled", "random_legal", "t6_human_score", "t7_search_score", "t8_llm_score"]


def build_states():
    if STATES.exists():
        rows = [json.loads(l) for l in STATES.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) == 72:
            return rows
    rows = []
    sidx = 6001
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
                rows.append({
                    "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                    "scene_seed": int(scene), "gate_step": int(step),
                    "llm_observation": obs_llm,
                    "student_greedy_uids": list(map(int, st["greedy_uids"])),
                })
                sidx += 1
    assert len(rows) == 72 and sidx == 6073
    STATES.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows


def load_policies():
    t7m = json.loads(T7_META.read_text(encoding="utf-8"))
    r = json.loads(T8_RESULT.read_text(encoding="utf-8"))
    if not (r.get("real") and r.get("frozen") and r.get("ok")):
        raise RuntimeError("T8 frozen policy missing")
    pol = r["policy"]
    return {
        "t6_human_score": (T.T6_WEIGHTS, []),
        "t7_search_score": (t7m["selected_weights"], []),
        "t8_llm_score": (pol["weights"], pol["rules"]),
        "t8_static": (pol["weights"], []),
    }


def process_stratum(sd, ck, records):
    fn = CACHE / f"DeployGate_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        d = json.loads(fn.read_text(encoding="utf-8"))
        return d["raw_rows"], d["gate_rows"]
    t0 = time.time()
    runner = E.S.build_runner(f"DeployGate_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M = int(runner.env.M)
    actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    choose_stoch = V81._choose_stochastic(runner)
    jammer = V81._jammer_fn(runner)
    policies = load_policies()
    all_teachers = TEACHERS + ["t8_static"]
    raw_rows, gate_rows = [], []
    for rr in records:
        sidx = int(rr["state_idx"])
        obs_llm = rr["llm_observation"]
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents_order = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], st["greedy_uids"]
        env_state = st["env_state"]
        sample_seed = 810000 + sidx * 131
        a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents_order, sample_seed)
        pri_zone = PA._zone_prior(env_state, M, int(runner.env.N), PA._OUTSIDE_SHARE["zone_soft"])
        uz, _ = TF.teacher_joint_uids(pri_zone, agents_order, M)
        ur = V81._random_legal_uids(agents_order, M, rng_seed=881000 + sidx)
        cand_uids = {
            "mappo_greedy": list(map(int, u_greedy)),
            "mappo_sampled": list(map(int, u_sample)),
            "random_legal": list(map(int, ur)),
            "zone_soft": list(map(int, uz)),
        }
        for t in ["t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"]:
            cand_uids[t] = T.assign_uids(obs_llm, *policies[t])
        # first-step actions: T1 uses actual sampled action; others deterministic action from UIDs
        first_dep = {"mappo_sampled": a_sample}
        for t in ["mappo_greedy", "random_legal", "t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"]:
            first_dep[t], _ = V81._action_from_uids(actor, obs_dict, agents_order, cand_uids[t], M)

        def akey(a):
            return tuple(np.asarray(a[aid], dtype=np.float32).tobytes() for aid in agents_order)

        verify = {t: {"d": [], "m": []} for t in all_teachers}
        for r in range(3):
            br_seed = 840000 + sidx * 131 + r * 7919
            off = 251 + 137 * r + (sidx % 19)
            bs = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H)
            cache_b = {}
            for t in all_teachers:
                if t == "mappo_greedy":
                    dv, mv = 0.0, V82._branch_metrics(bs, bs)
                else:
                    k = akey(first_dep[t])
                    if k not in cache_b:
                        bt = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, br_seed, off, H)
                        cache_b[k] = (float(bt["disc"] - bs["disc"]), V82._branch_metrics(bt, bs))
                    dv, mv = cache_b[k]
                verify[t]["d"].append(dv); verify[t]["m"].append(mv)

        gseed_o = 770000 + sidx * 97
        bs_orig = V81._run_branch(snap, agents_order, a_sample, choose_stoch, jammer, gseed_o, 0, H)
        gseed_d = 920000 + sidx * 97
        goff_d = 71 + (sidx % 13)
        bs_g = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
        gate_cache_o, gate_cache_d = {}, {}
        for t in all_teachers:
            uids = cand_uids[t]
            v10 = np.array(verify[t]["d"], dtype=float)
            vm = float(v10.mean()); m10 = verify[t]["m"]
            raw_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
                "teacher": t, "cand_uids": ";".join(map(str, uids)),
                "greedy_uids": ";".join(map(str, u_greedy)),
                "legality_rate": V81._legality(uids, M), "internal_uid_conflict_rate": V81._conflicts(uids),
                "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(uids, u_greedy)])),
                "exact_joint_match_greedy": int(list(uids) == list(u_greedy)),
                "delta_g_mean": vm, "delta_g_std_across_streams": float(v10.std(ddof=1)),
                "delta_g_median": float(np.median(v10)), "delta_g_min": float(v10.min()),
                "delta_g_p10": float(np.percentile(v10, 10)),
                "positive_stream_rate": float(np.mean(v10 > 0)), "positive_mean_rate": int(vm > 0),
                "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                "latency_ms": 1.0, "api_calls": 0, "api_cost_cny": 0.0, "api_cost_usd": 0.0,
                **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
            })
            # Original Gate
            ku = tuple(uids)
            if t == "mappo_sampled":
                d_orig = 0.0
            elif ku not in gate_cache_o:
                ft_o = {a: np.array(a_sample[a], dtype=np.float32, copy=True) for a in agents_order}
                for i, aid in enumerate(agents_order):
                    ft_o[aid][0] = TF.encode_uid(uids[i], M)
                bt_o = V81._run_branch(snap, agents_order, ft_o, choose_stoch, jammer, gseed_o, 0, H)
                gate_cache_o[ku] = float(bt_o["disc"] - bs_orig["disc"])
                d_orig = gate_cache_o[ku]
            else:
                d_orig = gate_cache_o[ku]
            if t == "mappo_sampled":
                d_orig = 0.0
            bit_o = int(d_orig > 0.0)
            # DeployGate
            if t == "mappo_greedy":
                d_dep = 0.0
            else:
                kd = akey(first_dep[t])
                if kd not in gate_cache_d:
                    bt_g = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H)
                    gate_cache_d[kd] = float(bt_g["disc"] - bs_g["disc"])
                d_dep = gate_cache_d[kd]
            bit_d = int(d_dep > 0.0)
            bit_or = int(vm > 0.0)
            gate_rows.append({
                "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
                "teacher": t, "verification_mean_delta": vm, "oracle_bit": bit_or,
                "orig_gate_bit": bit_o, "orig_gate_delta_h10": d_orig,
                "deploy_gate_bit": bit_d, "deploy_gate_delta_h10": d_dep,
                "net_original_gate": float(bit_o * vm), "net_deploy_gate": float(bit_d * vm),
                "net_oracle": float(max(vm, 0.0)),
                "accepted_verify_delta_orig": float(vm) if bit_o else np.nan,
                "accepted_verify_delta_deploy": float(vm) if bit_d else np.nan,
                "false_accept_orig": int(bit_o == 1 and bit_or == 0),
                "false_reject_orig": int(bit_o == 0 and bit_or == 1),
                "false_accept_deploy": int(bit_d == 1 and bit_or == 0),
                "false_reject_deploy": int(bit_d == 0 and bit_or == 1),
                "extra_sim_steps_orig_gate": 20, "extra_sim_steps_deploy_gate": 20,
                "extra_sim_steps_oracle_review": 60,
            })
    fn.write_text(json.dumps({"raw_rows": raw_rows, "gate_rows": gate_rows}, ensure_ascii=False), encoding="utf-8")
    print(f"[v83-confirm] s{sd} ep{ck} sec={time.time()-t0:.1f}", flush=True)
    return raw_rows, gate_rows


def worker(task):
    return process_stratum(*task)


def main() -> int:
    states = build_states()
    # input audit
    audit = {"n_states": len(states), "scenes": sorted(set(r["scene_seed"] for r in states)),
             "steps": sorted(set(r["llm_observation"]["step"] for r in states)),
             "steps_left": sorted(set(r["llm_observation"]["steps_left"] for r in states)),
             "jammer_power": sorted(set(r["llm_observation"]["jammer"]["power_ratio"] for r in states)),
             "n_users": sorted(set(len(r["llm_observation"]["users"]) for r in states)),
             "n_uavs": sorted(set(len(r["llm_observation"]["uavs"]) for r in states))}
    (CONF / "confirm_input_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    by_stratum = {}
    for r in states:
        by_stratum.setdefault((r["train_seed"], r["ckpt_ep"]), []).append(r)
    tasks = [(sd, ck, recs) for (sd, ck), recs in sorted(by_stratum.items())]
    raw_rows, gate_rows = [], []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as pool:
        for a, b in pool.imap_unordered(worker, tasks):
            raw_rows += a; gate_rows += b
    pd.DataFrame(raw_rows).sort_values(["state_idx", "teacher"]).to_csv(CONF / "confirm_cand_raw72.csv", index=False)
    pd.DataFrame(gate_rows).sort_values(["state_idx", "teacher"]).to_csv(CONF / "confirm_gate72.csv", index=False)
    print(f"done n_raw={len(raw_rows)} n_gate={len(gate_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python
"""v83-Live: evaluate real frozen T8 LLM-generated structured score on 72 dev states,
plus T8-static ablation (same base weights, dynamic rules disabled).

Same protocol/streams as v82/v82-Live and v83 T6/T7.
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
import v83_scoring_teacher as T  # noqa: E402

warnings.filterwarnings("ignore")

LIVE = ROOT / "reports" / "v83_live_2026-12-18"
LIVE.mkdir(parents=True, exist_ok=True)
CACHE = LIVE / "t8_cache"
CACHE.mkdir(parents=True, exist_ok=True)
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
RESULT = LIVE / "t8_real_result.json"
H = 10
SCORS = ["t8_llm_score", "t8_static"]


def load_policies():
    r = json.loads(RESULT.read_text(encoding="utf-8"))
    if not (r.get("real") and r.get("frozen") and r.get("ok")):
        raise RuntimeError("T8 real frozen policy missing or invalid")
    pol = r["policy"]
    return {"t8_llm_score": (pol["weights"], pol["rules"]),
            "t8_static": (pol["weights"], [])}


def process_stratum(arm, sd, ck, records):
    fn = CACHE / f"{arm}_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        d = json.loads(fn.read_text(encoding="utf-8"))
        return d["raw_rows"], d["gate_rows"]
    t0 = time.time()
    runner = E.S.build_runner(f"{arm}_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M = int(runner.env.M)
    actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    choose_stoch = V81._choose_stochastic(runner)
    jammer = V81._jammer_fn(runner)
    policies = load_policies()
    raw_rows, gate_rows = [], []
    for rr in records:
        sidx = int(rr["state_idx"])
        obs_llm = rr["llm_observation"]
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents_order = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], st["greedy_uids"]
        sample_seed = 810000 + sidx * 131
        a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents_order, sample_seed)
        uids_map = {t: T.assign_uids(obs_llm, *policies[t]) for t in SCORS}
        first_dep = {t: V81._action_from_uids(actor, obs_dict, agents_order, uids_map[t], M)[0] for t in SCORS}

        # branch cache keyed by exact action arrays (T8 == T8-static when rules inactive)
        def akey(a):
            return tuple(np.asarray(a[aid], dtype=np.float32).tobytes() for aid in agents_order)

        verify = {t: {"d": [], "m": []} for t in SCORS}
        for r in range(3):
            br_seed = 840000 + sidx * 131 + r * 7919
            off = 251 + 137 * r + (sidx % 19)
            bs = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H)
            cache_b = {}
            for t in SCORS:
                k = akey(first_dep[t])
                if k not in cache_b:
                    bt = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, br_seed, off, H)
                    cache_b[k] = (float(bt["disc"] - bs["disc"]), V82._branch_metrics(bt, bs))
                dv, mv = cache_b[k]
                verify[t]["d"].append(dv)
                verify[t]["m"].append(mv)

        gseed_o = 770000 + sidx * 97
        bs_orig = V81._run_branch(snap, agents_order, a_sample, choose_stoch, jammer, gseed_o, 0, H)
        gseed_d = 920000 + sidx * 97
        goff_d = 71 + (sidx % 13)
        bs_g = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)

        gate_cache_o, gate_cache_d = {}, {}
        for t in SCORS:
            uids = uids_map[t]
            v10 = np.array(verify[t]["d"], dtype=float)
            vm = float(v10.mean())
            m10 = verify[t]["m"]
            raw_rows.append({
                "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
                "split": ("tune" if int(rr["scene_seed"]) in {93001, 93003} else "holdout"),
                "teacher": t, "cand_uids": ";".join(map(str, uids)),
                "greedy_uids": ";".join(map(str, u_greedy)),
                "legality_rate": V81._legality(uids, M),
                "internal_uid_conflict_rate": V81._conflicts(uids),
                "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(uids, u_greedy)])),
                "exact_joint_match_greedy": int(list(uids) == list(u_greedy)),
                "delta_g_mean": vm,
                "delta_g_std_across_streams": float(v10.std(ddof=1)),
                "delta_g_median": float(np.median(v10)),
                "delta_g_min": float(v10.min()),
                "delta_g_p10": float(np.percentile(v10, 10)),
                "positive_stream_rate": float(np.mean(v10 > 0)),
                "positive_mean_rate": int(vm > 0),
                "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                "latency_ms": 1.0, "api_calls": 0, "api_cost_cny": 0.0, "api_cost_usd": 0.0,
                **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
            })
            # Original Gate (stochastic continuation), cache by candidate UIDs
            ku = tuple(uids)
            if ku not in gate_cache_o:
                ft_o = {a: np.array(a_sample[a], dtype=np.float32, copy=True) for a in agents_order}
                for i, aid in enumerate(agents_order):
                    ft_o[aid][0] = TF.encode_uid(uids[i], M)
                bt_o = V81._run_branch(snap, agents_order, ft_o, choose_stoch, jammer, gseed_o, 0, H)
                gate_cache_o[ku] = float(bt_o["disc"] - bs_orig["disc"])
            d_orig = gate_cache_o[ku]
            bit_o = int(d_orig > 0.0)
            # DeployGate (greedy continuation), cache by candidate first action
            kd = akey(first_dep[t])
            if kd not in gate_cache_d:
                bt_g = V81._run_branch(snap, agents_order, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H)
                gate_cache_d[kd] = float(bt_g["disc"] - bs_g["disc"])
            d_dep = gate_cache_d[kd]
            bit_d = int(d_dep > 0.0)
            bit_or = int(vm > 0.0)
            gate_rows.append({
                "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
                "stage": ("early" if int(ck) <= 200 else "mid"),
                "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
                "split": ("tune" if int(rr["scene_seed"]) in {93001, 93003} else "holdout"),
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
    print(f"[v83-live-t8] {arm} s{sd} ep{ck} sec={time.time()-t0:.1f}", flush=True)
    return raw_rows, gate_rows


def worker(task):
    return process_stratum(*task)


def main() -> int:
    sel = pd.read_csv(PREP / "llm_selection72.csv").sort_values("state_idx").reset_index(drop=True)
    states = {int(r["state_idx"]): r for r in
              (json.loads(l) for l in (PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    tasks = []
    for (arm, sd, ck), grp in sel.groupby(["arm", "train_seed", "ckpt_ep"], sort=False):
        recs = [{**r.to_dict(), "llm_observation": states[int(r.state_idx)]["llm_observation"]} for _, r in grp.iterrows()]
        tasks.append((arm, int(sd), int(ck), recs))
    raw_rows, gate_rows = [], []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as pool:
        for a, b in pool.imap_unordered(worker, tasks):
            raw_rows += a; gate_rows += b
    pd.DataFrame(raw_rows).sort_values(["state_idx", "teacher"]).to_csv(LIVE / "t8_cand_raw72.csv", index=False)
    pd.DataFrame(gate_rows).sort_values(["state_idx", "teacher"]).to_csv(LIVE / "t8_gate72.csv", index=False)
    print(f"done n_raw={len(raw_rows)} n_gate={len(gate_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
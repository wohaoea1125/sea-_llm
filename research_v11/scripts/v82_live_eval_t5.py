#!/usr/bin/env python
"""v82-Live: evaluate real-LLM T5 candidate UIDs on the 72 states with the exact
same deployment-consistent protocol/streams as T0-T4 (zero API calls here)."""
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
import eval_v81_deploygate as E81  # noqa: E402,F401
import teacher_filter as TF  # noqa: E402
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v82_live_2026-12-18"
CACHE = OUT / "t5_cache"
CACHE.mkdir(parents=True, exist_ok=True)
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
H = 10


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
    raw_rows, gate_rows = [], []
    for rr in records:
        sidx = int(rr["state_idx"])
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents_order = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], st["greedy_uids"]
        uids = [int(x) for x in rr["llm_uids"]]
        sample_seed = 810000 + sidx * 131
        a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents_order, sample_seed)
        first_dep, _ = V81._action_from_uids(actor, obs_dict, agents_order, uids, M)

        v10, m10 = [], []
        for r in range(3):
            br_seed = 840000 + sidx * 131 + r * 7919
            off = 251 + 137 * r + (sidx % 19)
            bs = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H)
            bt = V81._run_branch(snap, agents_order, first_dep, choose_greedy, jammer, br_seed, off, H)
            v10.append(float(bt["disc"] - bs["disc"]))
            m10.append(V82._branch_metrics(bt, bs))
        v10 = np.array(v10, dtype=float)
        vm = float(v10.mean())

        gseed_o = 770000 + sidx * 97
        bs_orig = V81._run_branch(snap, agents_order, a_sample, choose_stoch, jammer, gseed_o, 0, H)
        ft = {a: np.array(a_sample[a], dtype=np.float32, copy=True) for a in agents_order}
        for i, aid in enumerate(agents_order):
            ft[aid][0] = TF.encode_uid(uids[i], M)
        bt_orig = V81._run_branch(snap, agents_order, ft, choose_stoch, jammer, gseed_o, 0, H)
        d_orig = float(bt_orig["disc"] - bs_orig["disc"])
        bit_o = int(d_orig > 0.0)

        gseed_d = 920000 + sidx * 97
        goff_d = 71 + (sidx % 13)
        bs_g = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
        bt_g = V81._run_branch(snap, agents_order, first_dep, choose_greedy, jammer, gseed_d, goff_d, H)
        d_dep = float(bt_g["disc"] - bs_g["disc"])
        bit_d = int(d_dep > 0.0)
        bit_or = int(vm > 0.0)

        raw_rows.append({
            "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
            "stage": ("early" if int(ck) <= 200 else "mid"),
            "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
            "teacher": "real_llm", "cand_uids": ";".join(map(str, uids)),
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
            "latency_ms": float(rr.get("latency_ms", 0.0)),
            "api_calls": int(rr.get("attempts", 0)),
            "api_cost_cny": float(rr.get("cost_cny_est", 0.0)),
            "api_cost_usd": float(rr.get("cost_usd_est", 0.0)),
            "prompt_tokens": int(rr.get("prompt_tokens_actual", 0)),
            "completion_tokens": int(rr.get("completion_tokens_actual", 0)),
            "first_attempt_ok": int(bool(rr.get("attempt_records", [{}])[0].get("parse_ok"))),
            **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
        })
        gate_rows.append({
            "state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
            "stage": ("early" if int(ck) <= 200 else "mid"),
            "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]),
            "teacher": "real_llm",
            "verification_mean_delta": vm, "oracle_bit": bit_or,
            "orig_gate_bit": bit_o, "orig_gate_delta_h10": d_orig,
            "deploy_gate_bit": bit_d, "deploy_gate_delta_h10": d_dep,
            "net_original_gate": float(bit_o * vm),
            "net_deploy_gate": float(bit_d * vm),
            "net_oracle": float(max(vm, 0.0)),
            "accepted_verify_delta_orig": float(vm) if bit_o else np.nan,
            "accepted_verify_delta_deploy": float(vm) if bit_d else np.nan,
            "false_accept_orig": int(bit_o == 1 and bit_or == 0),
            "false_reject_orig": int(bit_o == 0 and bit_or == 1),
            "false_accept_deploy": int(bit_d == 1 and bit_or == 0),
            "false_reject_deploy": int(bit_d == 0 and bit_or == 1),
            "extra_sim_steps_orig_gate": 20,
            "extra_sim_steps_deploy_gate": 20,
            "extra_sim_steps_oracle_review": 60,
        })
    fn.write_text(json.dumps({"raw_rows": raw_rows, "gate_rows": gate_rows}, ensure_ascii=False), encoding="utf-8")
    print(f"[v82-live-t5] {arm} s{sd} ep{ck} sec={time.time()-t0:.1f}", flush=True)
    return raw_rows, gate_rows


def worker(task):
    return process_stratum(*task)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sel = pd.read_csv(PREP / "llm_selection72.csv").sort_values("state_idx").reset_index(drop=True)
    llm = {}
    for l in (OUT / "llm_real_results72.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            llm[int(r["state_idx"])] = r
    tasks = []
    for (arm, sd, ck), grp in sel.groupby(["arm", "train_seed", "ckpt_ep"], sort=False):
        recs = []
        for _, r in grp.iterrows():
            sidx = int(r.state_idx)
            lr = llm[sidx]
            if not lr.get("llm_ok"):
                raise SystemExit(f"state {sidx} has no valid LLM output; cannot treat fallback as LLM")
            recs.append({**r.to_dict(), "llm_uids": lr["llm_uids"], **{k: lr.get(k, 0) for k in
                         ["attempts", "latency_ms", "cost_cny_est", "cost_usd_est", "prompt_tokens_actual", "completion_tokens_actual", "attempt_records"]}})
        tasks.append((arm, int(sd), int(ck), recs))
    raw_rows, gate_rows = [], []
    if args.workers <= 1:
        for t in tasks:
            a, b = process_stratum(*t); raw_rows += a; gate_rows += b
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for a, b in pool.imap_unordered(worker, tasks):
                raw_rows += a; gate_rows += b
    pd.DataFrame(raw_rows).sort_values("state_idx").to_csv(OUT / "t5_cand_raw72.csv", index=False)
    pd.DataFrame(gate_rows).sort_values("state_idx").to_csv(OUT / "t5_gate72.csv", index=False)
    print(f"done n_raw={len(raw_rows)} n_gate={len(gate_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
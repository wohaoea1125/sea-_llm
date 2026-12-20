#!/usr/bin/env python
"""v84 P6: automatic weight/rule/interaction search in the SAME expression space
as the planned v84 LLM policy (zero API).

Pre-declared search budget:
  24 random policy candidates drawn from a finite grid + optional one
  pair-interaction + optional one finite-state rule; each evaluated on 24
  balanced development states (arm A / FDecay, seeds 0,1, ckpts 100/200/400,
  2 states per stratum) with 1 CRN H=10 stream.  Selection metric: mean raw
  delta-G; tie-break mean delta-SSR.  The best candidate is frozen as P6 and
  never retuned on the later development evaluation.
"""
from __future__ import annotations
import copy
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
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402
import v84_physical_teacher as P  # noqa: E402

warnings.filterwarnings("ignore")
DEV_STATES = ROOT / "reports" / "v81_2026-12-18" / "llm_prep" / "llm_states72.jsonl"
OUT = ROOT / "reports" / "v84_2026-12-20" / "p6_search"
OUT.mkdir(parents=True, exist_ok=True)
H = 10
N_CAND = 24
SEED = 840001

GRID = {
    "backlog_norm": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "service_cost_norm": [-0.6, -0.4, -0.2, 0.0, 0.2],
    "unblocked_norm": [0.0, 0.2, 0.4],
    "sea_flag": [-0.1, 0.0, 0.1],
    "zone_bonus": [0.0, 0.1],
    "battery_norm": [0.0],
    "legal_link_q_norm": [0.0, 0.2, 0.4, 0.6, 0.8],
    "eve_link_q_norm": [-0.6, -0.4, -0.2, 0.0],
    "secrecy_margin_norm": [0.0, 0.3, 0.6, 0.9],
    "jammed_secrecy_capacity_norm": [0.0, 0.3, 0.6, 0.9],
    "est_processed_norm": [0.0, 0.2, 0.5, 0.8],
    "est_compute_energy_norm": [-0.4, -0.2, 0.0],
}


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


def sample_policy(rng):
    w = {f: float(rng.choice(vals)) for f, vals in GRID.items()}
    inter = []
    if rng.random() < 0.6:
        a, b = P.ALLOWED_INTERACTION_PAIRS[int(rng.integers(0, len(P.ALLOWED_INTERACTION_PAIRS)))]
        inter.append({"a": a, "b": b, "weight": float(rng.choice([-0.3, -0.15, 0.15, 0.3]))})
    rules = []
    if rng.random() < 0.5:
        when = {"steps_left_lte": 20} if rng.random() < 0.5 else {"jammer_power_gt": 0.75}
        feat = str(rng.choice(P.FEATURES_V84[1:]))
        dv = float(rng.choice([-0.2, 0.2]))
        rules.append({"when": when, "weight_adjust": {feat: dv}})
    pol = {"weights": w, "interactions": inter, "rules": rules}
    P._validated_policy(pol)
    return pol


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    policies = [sample_policy(rng) for _ in range(N_CAND)]
    # pre-register candidates before evaluation
    (OUT / "p6_candidates_prereg.json").write_text(json.dumps({"seed": SEED, "n_candidates": N_CAND, "grid": GRID,
                                                               "candidates": policies}, indent=2), encoding="utf-8")
    rows = [json.loads(l) for l in DEV_STATES.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame([{k: r[k] for k in ["state_idx", "arm", "train_seed", "ckpt_ep"]} for r in rows])
    sel = []
    for arm, sd in [("A", 0), ("A", 1), ("FDecay", 0), ("FDecay", 1)]:
        for ck in [100, 200, 400]:
            g = df[(df.arm == arm) & (df.train_seed == sd) & (df.ckpt_ep == ck)].sort_values("state_idx").head(2)
            sel.extend(g.state_idx.tolist())
    sel = sorted(set(sel))[:24]
    recs = {int(r["state_idx"]): r for r in rows}
    chosen = [recs[i] for i in sel]
    (OUT / "p6_search_prereg.json").write_text(json.dumps({
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "state_idx": sel, "n_states": len(sel),
        "streams_per_state": 1, "H": H, "n_candidates": N_CAND,
        "branches": len(sel) * N_CAND + len(sel),
        "note": "development-only search; old dev 72 states are NOT a final blind test for v84",
    }, indent=2), encoding="utf-8")
    by_stratum = {}
    for r in chosen:
        by_stratum.setdefault((r["arm"], int(r["train_seed"]), int(r["ckpt_ep"])), []).append(r)
    # results[candidate_idx] list of (dg, dssr, dthr)
    res = {i: [] for i in range(N_CAND)}
    gen_ms = 0.0
    for (arm, sd, ck), rs in sorted(by_stratum.items()):
        runner = E.S.build_runner(f"{arm}_s{sd}", int(ck), seed=98000)
        runner.agent.actor.eval()
        M = int(runner.env.M); actor = runner.agent.actor
        choose_greedy = V81._choose_greedy(runner, M)
        jammer = V81._jammer_fn(runner)
        for rr in rs:
            sidx = int(rr["state_idx"]); obs = rr["llm_observation"]
            st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
            snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
            a_greedy, greedy_uids = st["greedy_action"], list(map(int, st["greedy_uids"]))
            offk = [decode_off_k(runner.env, a_greedy[aid]) for aid in agents]
            r_seed = 840000 + sidx * 131
            off = 251 + (sidx % 19)
            bs = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, r_seed, off, H)
            for pi, pol in enumerate(policies):
                tg = time.time()
                uids = P.assign_uids_v84(obs, pol, offk)
                gen_ms += (time.time() - tg) * 1000
                if uids == greedy_uids:
                    res[pi].append((0.0, 0.0, 0.0)); continue
                fd, _ = V81._action_from_uids(actor, obs_dict, agents, uids, M)
                bt = V81._run_branch(snap, agents, fd, choose_greedy, jammer, r_seed, off, H)
                mv = V82._branch_metrics(bt, bs)
                res[pi].append((float(bt["disc"] - bs["disc"]), float(mv.get("d_ssr_msuts", 0.0)), float(mv.get("d_thr_mbits", 0.0))))
        print(f"[v84 p6] {arm} s{sd} ep{ck} done {time.time()-t0:.1f}s", flush=True)
    srows = []
    for pi, pol in enumerate(policies):
        a = np.array(res[pi], dtype=float)
        srows.append({"candidate": pi, "mean_delta_g": float(a[:, 0].mean()), "median_delta_g": float(np.median(a[:, 0])),
                      "mean_d_ssr": float(a[:, 1].mean()), "mean_d_thr": float(a[:, 2].mean()),
                      "positive_g_rate": float((a[:, 0] > 0).mean()),
                      "joint_positive_rate": float(((a[:, 0] > 0) & (a[:, 1] > 0)).mean()),
                      "n_states": len(a), "policy_json": json.dumps(pol, ensure_ascii=False)})
    sdf = pd.DataFrame(srows).sort_values(["mean_delta_g", "mean_d_ssr"], ascending=[False, False]).reset_index(drop=True)
    sdf.to_csv(OUT / "p6_search_results.csv", index=False)
    best_idx = int(sdf.iloc[0].candidate)
    best_pol = {"name": "P6_search_physics", **policies[best_idx]}
    (OUT / "p6_policy.json").write_text(json.dumps(best_pol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(sdf.drop(columns=["policy_json"]).head(8).round(3).to_string(index=False))
    print("BEST", best_idx, json.dumps(best_pol, ensure_ascii=False))
    print("gen_ms_per_state_candidate", gen_ms / (len(sel) * N_CAND), "total_sec", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
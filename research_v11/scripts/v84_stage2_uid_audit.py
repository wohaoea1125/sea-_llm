#!/usr/bin/env python
"""v84 Stage 2: pre-budgeted candidate-UID counterfactual audit (zero API).

Pre-registered budget (written before running):
  16 confirmation states (evenly spaced by state_idx among the 72),
  11 candidate UID policies, 2 CRN H=10 streams = 352 candidate branches
  plus 32 shared greedy baselines. All candidates use the same branch budget
  and the same greedy continuation protocol as v83-Live confirmation.
The true-SSR candidate generator uses the 100-pair first-step SSR table
computed in v84_stage2_ssr_diag.py (simulator cost: ~0.7 s/state) and is an
oracle/controllability diagnostic, not a deployable policy.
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
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_v80_2026_12_17 as E  # noqa: E402
import eval_v81_deploygate as E81  # noqa: E402,F401
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402

warnings.filterwarnings("ignore")
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
OUT = ROOT / "reports" / "v84_2026-12-20" / "stage2_ssr"
H = 10
N_STATES = 16
CANDIDATES = ["random_legal", "random_legal_2", "t6_human_score", "t7_search_score", "t8_llm_score",
              "proxy_only", "true_ssr_first_step", "true_ssr_plus_backlog", "backlog_near",
              "true_ssr_plus_eve", "true_ssr_plus_proxy"]
STREAMS = 2


def assign_from_score(S, obs):
    S = np.array(S, dtype=float, copy=True)
    legal = set(int(u) for u in obs.get("legal_uids", range(S.shape[1])))
    for j in range(S.shape[1]):
        if j not in legal:
            S[:, j] = -1e12
    S = S - 1e-9 * np.arange(S.shape[1])[None, :]
    rows, cols = linear_sum_assignment(-S)
    return [int(c) for _, c in sorted(zip(rows, cols))]


def z(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def main() -> int:
    t_start = time.time()
    states = [json.loads(l) for l in (LIVE / "confirm" / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    states = sorted(states, key=lambda r: int(r["state_idx"]))
    pick = sorted(set(int(round(i)) for i in np.linspace(0, len(states) - 1, N_STATES)))
    chosen = [states[i] for i in pick]
    chosen_idx = [int(r["state_idx"]) for r in chosen]
    # preregistration record before simulation
    prereg = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "subset": "16 evenly spaced confirmation states by sorted state_idx",
        "state_idx": chosen_idx,
        "candidates": CANDIDATES, "n_candidates": len(CANDIDATES), "streams": STREAMS,
        "branches": len(CANDIDATES) * len(chosen) * STREAMS,
        "baseline_branches": len(chosen) * STREAMS, "H": H,
        "crn_protocol": "v83_live_confirm: br_seed=840000+sidx*131+r*7919, off=251+137*r+(sidx%19)",
        "note": "true-SSR-aware generators are oracle controllability diagnostics only",
    }
    (OUT / "uid_audit_prereg.json").write_text(json.dumps(prereg, indent=2), encoding="utf-8")
    pairs = pd.read_csv(OUT / "ssr_proxy_vs_true_first_step_pairs.csv")
    raw = pd.read_csv(LIVE / "confirm" / "confirm_cand_raw72.csv")
    raw_map = {(int(r.state_idx), r.teacher): [int(x) for x in str(r.cand_uids).split(";")] for _, r in raw.iterrows()}
    by_stratum = {}
    for rr in chosen:
        by_stratum.setdefault((int(rr["train_seed"]), int(rr["ckpt_ep"])), []).append(rr)
    rows = []
    cand_gen_ms = {c: 0.0 for c in CANDIDATES}
    for (sd, ck), recs in sorted(by_stratum.items()):
        runner = E.S.build_runner(f"DeployGate_s{sd}", int(ck), seed=98000)
        runner.agent.actor.eval()
        M = int(runner.env.M); actor = runner.agent.actor
        choose_greedy = V81._choose_greedy(runner, M)
        jammer = V81._jammer_fn(runner)
        for rr in recs:
            sidx = int(rr["state_idx"])
            obs = rr["llm_observation"]
            st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
            snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
            a_greedy, greedy_uids = st["greedy_action"], list(map(int, st["greedy_uids"]))
            d = pairs[pairs.state_idx == sidx]
            n_uav = len(agents)
            users = obs["users"]; N = len(users); uidx = {int(u["id"]): j for j, u in enumerate(users)}
            proxy = np.zeros((n_uav, N)); tssr = np.zeros((n_uav, N)); backlog = np.zeros((n_uav, N))
            dist = np.zeros((n_uav, N)); eve = np.zeros((n_uav, N))
            for _, pr in d.iterrows():
                j = uidx[int(pr.uid)]; i = int(pr.uav_id)
                proxy[i, j] = pr.ssr_proxy_mbps; tssr[i, j] = pr.true_ssr_first_step_msuts
            for j, u in enumerate(users):
                backlog[:, j] = float(u["backlog_mbits"])
                eve[:, j] = float(u["dist_to_eve_m"])
                dist[:, j] = [float(x) for x in u["dist_to_uavs_m"]]
            cand = {}
            t0 = time.time(); cand["random_legal"] = V81._random_legal_uids(agents, M, rng_seed=881000 + sidx)
            cand["random_legal_2"] = V81._random_legal_uids(agents, M, rng_seed=882000 + sidx)
            for c in ["random_legal", "random_legal_2"]:
                cand_gen_ms[c] += (time.time() - t0) * 1000 / 2
            for t in ["t6_human_score", "t7_search_score", "t8_llm_score"]:
                cand[t] = raw_map[(sidx, t)]
            starts = {
                "proxy_only": z(proxy),
                "true_ssr_first_step": z(tssr),
                "true_ssr_plus_backlog": z(tssr) + 0.5 * z(backlog),
                "backlog_near": z(backlog) - 0.5 * z(dist),
                "true_ssr_plus_eve": z(tssr) + 0.5 * z(eve),
                "true_ssr_plus_proxy": z(tssr) + 0.5 * z(proxy),
            }
            for c, S in starts.items():
                t0 = time.time(); cand[c] = assign_from_score(S, obs); cand_gen_ms[c] += (time.time() - t0) * 1000
            # timing floor: true-SSR generators require 100 simulator calls
            for c in ["true_ssr_first_step", "true_ssr_plus_backlog", "true_ssr_plus_eve", "true_ssr_plus_proxy"]:
                cand_gen_ms[c] += 700.0  # measured ~7 ms per _calculate_comm_compute pair from diag timing
            first_dep = {}
            for c in CANDIDATES:
                first_dep[c], _ = V81._action_from_uids(actor, obs_dict, agents, cand[c], M)
            for r in range(STREAMS):
                br_seed = 840000 + sidx * 131 + r * 7919
                off = 251 + 137 * r + (sidx % 19)
                bs = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, br_seed, off, H)
                for c in CANDIDATES:
                    bt = V81._run_branch(snap, agents, first_dep[c], choose_greedy, jammer, br_seed, off, H)
                    mv = V82._branch_metrics(bt, bs)
                    rows.append({
                        "state_idx": sidx, "train_seed": sd, "ckpt_ep": ck, "stream": r, "candidate": c,
                        "cand_uids": ";".join(map(str, cand[c])), "greedy_uids": ";".join(map(str, greedy_uids)),
                        "delta_g": float(bt["disc"] - bs["disc"]),
                        "d_ssr_msuts": mk(mv, "d_ssr_msuts"), "d_thr_mbits": mk(mv, "d_thr_mbits"),
                        "d_delay_s": mk(mv, "d_delay_s"), "d_efly_j": mk(mv, "d_efly_j"),
                        "d_ecomp_j": mk(mv, "d_ecomp_j"), "d_end_backlog_mb": mk(mv, "d_end_backlog_mb"),
                        "d_processed_task": mk(mv, "d_processed_task"),
                        "uid_changed": int(sum(a != b for a, b in zip(cand[c], greedy_uids))),
                        "baseline_disc": float(bs["disc"]),
                    })
        print(f"[v84 s2 audit] s{sd} ep{ck} done {time.time()-t_start:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "uid_audit_352branches.csv", index=False)
    # per state-candidate means across streams
    agg = df.groupby(["state_idx", "candidate"]).agg(
        delta_g=("delta_g", "mean"), d_ssr=("d_ssr_msuts", "mean"), d_thr=("d_thr_mbits", "mean"),
        d_delay=("d_delay_s", "mean"), d_efly=("d_efly_j", "mean"), d_ecomp=("d_ecomp_j", "mean"),
        d_end_backlog=("d_end_backlog_mb", "mean"), uid_changed=("uid_changed", "mean"),
        positive_g_rate=("delta_g", lambda x: float((x > 0).mean())),
        positive_ssr_rate=("d_ssr_msuts", lambda x: float((x > 0).mean())),
        joint_rate=("delta_g", lambda x: float(np.nan)),
    ).reset_index()
    # recompute joint per state-candidate from streams
    joint = df.assign(joint=(df.delta_g > 0) & (df.d_ssr_msuts > 0)).groupby(["state_idx", "candidate"]).joint.mean()
    agg = agg.drop(columns=["joint_rate"]).merge(joint.rename("joint_rate").reset_index(), on=["state_idx", "candidate"])
    agg.to_csv(OUT / "uid_audit_state_candidate_means.csv", index=False)
    summ = []
    for c in CANDIDATES:
        g = df[df.candidate == c]
        per = agg[agg.candidate == c]
        summ.append({
            "candidate": c, "delta_g_mean": float(g.delta_g.mean()), "d_ssr_mean": float(g.d_ssr_msuts.mean()),
            "d_thr_mean": float(g.d_thr_mbits.mean()), "d_delay_mean": float(g.d_delay_s.mean()),
            "d_efly_mean": float(g.d_efly_j.mean()), "d_ecomp_mean": float(g.d_ecomp_j.mean()),
            "d_end_backlog_mean": float(g.d_end_backlog_mb.mean()),
            "positive_g_rate_stream": float((g.delta_g > 0).mean()), "positive_ssr_rate_stream": float((g.d_ssr_msuts > 0).mean()),
            "joint_positive_rate_stream": float(((g.delta_g > 0) & (g.d_ssr_msuts > 0)).mean()),
            "states_positive_g": float((per.delta_g > 0).mean()), "states_positive_ssr": float((per.d_ssr > 0).mean()),
            "states_joint_positive": float((per.joint_rate > 0).mean()),
            "states_with_both_positive_any_stream": float((((per.delta_g > 0) & (per.d_ssr > 0))).mean()),
            "uid_changed_mean": float(g.uid_changed.mean()),
            "gen_ms_per_state": cand_gen_ms[c] / len(chosen),
        })
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "uid_audit_candidate_summary.csv", index=False)
    # oracle diagnostic per state: exists candidate with delta_g>0 and d_ssr>0
    excl = ["t6_human_score", "t7_search_score", "t8_llm_score"]
    per_state = []
    for sidx, d in agg.groupby("state_idx"):
        d_all = d[d.candidate.isin(CANDIDATES)]
        d_non = d[~d.candidate.isin(excl)]
        def any_joint(x):
            y = x[(x.delta_g > 0) & (x.d_ssr > 0)]
            return {"exists": int(len(y) > 0), "n": int(len(y)), "candidates": ";".join(y.candidate.tolist())}
        per_state.append({"state_idx": sidx, **{"all_" + k: v for k, v in any_joint(d_all).items()},
                          **{"nonllm_" + k: v for k, v in any_joint(d_non).items()}})
    ps = pd.DataFrame(per_state)
    ps.to_csv(OUT / "uid_audit_oracle_per_state.csv", index=False)
    oracle = {
        "n_states": len(ps), "states_with_any_joint_positive_all_candidates": int(ps["all_exists"].sum()),
        "states_with_any_joint_positive_nonllm_candidates": int(ps["nonllm_exists"].sum()),
        "oracle_note": "Existence of a candidate with mean delta_g>0 and mean d_ssr>0 across 2 CRN streams; oracle diagnostic only, not deployable.",
    }
    (OUT / "uid_audit_summary.json").write_text(json.dumps({"oracle": oracle, "prereg": prereg}, indent=2), encoding="utf-8")
    print(sm.round(3).to_string(index=False))
    print(json.dumps(oracle, indent=2))
    print(f"total {time.time()-t_start:.1f}s")
    return 0


def mk(mv, key):
    v = mv.get(key, np.nan)
    try:
        return float(v)
    except Exception:
        return np.nan


if __name__ == "__main__":
    raise SystemExit(main())
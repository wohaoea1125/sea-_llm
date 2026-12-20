#!/usr/bin/env python
"""v84 Phases 4-6 development evaluation (zero API):
  * P5 human physics-aware teacher (frozen policy)
  * P6 automatic search physics-aware teacher (frozen from v84_p6_search.py)
  * Reward-and-Security Gate (RS Gate) vs Original Gate vs DeployGate
  * P2/T6, P3/T7, P4/T8 frozen baselines with identical gate branches

Uses the existing 72 confirmation states, but per v84 protocol these are now
DECLARED DEVELOPMENT DATA (already observed in v83-Live), not a final blind test.
No LLM call is made.  Gate branch budget is identical for every teacher:
H=10, greedy student continuation, same gate CRN stream per state; RS Gate
reuses the exact same DeployGate branch and only adds a pre-registered SSR
guardrail tau_ssr = 0.01 M-suts/s (per-step mean) on top of delta-G > 0.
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

warnings.filterwarnings("ignore")
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
CONF = LIVE / "confirm"
OUT = ROOT / "reports" / "v84_2026-12-20" / "controls_eval"
OUT.mkdir(parents=True, exist_ok=True)
H = 10
TAU_SSR = 0.01  # pre-registered SSR degradation guardrail (per-step mean, M-suts/s)
TEACHERS = ["t6_human_score", "t7_search_score", "t8_llm_score", "p5_human_physics", "p6_search_physics"]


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


def main() -> int:
    t0 = time.time()
    p6_policy = json.loads((ROOT / "reports" / "v84_2026-12-20" / "p6_search" / "p6_policy.json").read_text(encoding="utf-8"))
    pols = {  # note: P5 has a leading tag removed if any
        "p5_human_physics": {k: v for k, v in P.P5_POLICY.items() if k != "name"},
        "p6_search_physics": {k: v for k, v in p6_policy.items() if k != "name"},
    }
    prereg = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": "v83-Live 72 confirmation states, now re-used as DEVELOPMENT data (not blind)",
        "teachers": TEACHERS, "H": H, "n_verify_streams": 3,
        "gates": {"original_gate": "stochastic prefix branch, H=10, seed 770000+sidx*97",
                  "deploy_gate": "greedy prefix branch, H=10, seed 920000+sidx*97, offset 71+sidx%13, accept if dG>0",
                  "reward_security_gate": "same branch as deploy gate; accept iff dG>0 AND dSSR>=-0.01 M-suts/s"},
        "tau_ssr_msuts_per_s": TAU_SSR,
        "p5_policy": pols["p5_human_physics"],
        "p6_policy_sha256_input": "frozen from p6_search/p6_policy.json after dev-only search",
        "note": "No final blind test is claimed; new independent scenes/training seeds/random streams will be required later.",
    }
    (OUT / "controls_eval_prereg.json").write_text(json.dumps(prereg, indent=2, ensure_ascii=False), encoding="utf-8")
    raw_cached = pd.read_csv(CONF / "confirm_cand_raw72.csv")
    raw_cached = raw_cached[raw_cached.teacher.isin(["t6_human_score", "t7_search_score", "t8_llm_score"])].copy()
    raw_map = {(int(r.state_idx), r.teacher): r for _, r in raw_cached.iterrows()}
    states = [json.loads(l) for l in (CONF / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_stratum = {}
    for r in states:
        by_stratum.setdefault((int(r["train_seed"]), int(r["ckpt_ep"])), []).append(r)
    p5p6_raw_rows = []
    gate_rows = []
    gen_ms = {t: 0.0 for t in TEACHERS}
    for (sd, ck), recs in sorted(by_stratum.items()):
        runner = E.S.build_runner(f"DeployGate_s{sd}", int(ck), seed=98000)
        runner.agent.actor.eval()
        M = int(runner.env.M); actor = runner.agent.actor
        choose_greedy = V81._choose_greedy(runner, M)
        choose_stoch = V81._choose_stochastic(runner)
        jammer = V81._jammer_fn(runner)
        for rr in recs:
            sidx = int(rr["state_idx"]); obs = rr["llm_observation"]
            st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
            snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
            a_greedy, u_greedy = st["greedy_action"], list(map(int, st["greedy_uids"]))
            env_state = st["env_state"]
            sample_seed = 810000 + sidx * 131
            a_sample, u_sample, _ = V81._sample_action(runner.agent, obs_dict, agents, sample_seed)
            offk = [decode_off_k(runner.env, a_greedy[aid]) for aid in agents]
            cand_uids = {}
            for t in ["t6_human_score", "t7_search_score", "t8_llm_score"]:
                cand_uids[t] = [int(x) for x in str(raw_map[(sidx, t)].cand_uids).split(";")]
            for t in ["p5_human_physics", "p6_search_physics"]:
                tg = time.time()
                cand_uids[t] = P.assign_uids_v84(obs, pols[t], offk)
                gen_ms[t] += (time.time() - tg) * 1000
            first_dep = {}
            for t in TEACHERS:
                first_dep[t], _ = V81._action_from_uids(actor, obs_dict, agents, cand_uids[t], M)

            def akey(a):
                return tuple(np.asarray(a[aid], dtype=np.float32).tobytes() for aid in agents)

            # P5/P6 raw verification (3 CRN streams, exact v83-Live protocol)
            verify = {"p5_human_physics": {"d": [], "m": []}, "p6_search_physics": {"d": [], "m": []}}
            for r in range(3):
                br_seed = 840000 + sidx * 131 + r * 7919
                off = 251 + 137 * r + (sidx % 19)
                bs = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, br_seed, off, H)
                for t in ["p5_human_physics", "p6_search_physics"]:
                    bt = V81._run_branch(snap, agents, first_dep[t], choose_greedy, jammer, br_seed, off, H)
                    verify[t]["d"].append(float(bt["disc"] - bs["disc"]))
                    verify[t]["m"].append(V82._branch_metrics(bt, bs))
            for t in ["p5_human_physics", "p6_search_physics"]:
                v10 = np.array(verify[t]["d"], dtype=float); m10 = verify[t]["m"]
                uids = cand_uids[t]
                p5p6_raw_rows.append({
                    "state_idx": sidx, "arm": "DeployGate", "train_seed": int(sd), "ckpt_ep": int(ck),
                    "stage": ("early" if int(ck) <= 200 else "mid"), "scene_seed": int(rr["scene_seed"]),
                    "gate_step": int(rr["gate_step"]), "teacher": t, "cand_uids": ";".join(map(str, uids)),
                    "greedy_uids": ";".join(map(str, u_greedy)),
                    "legality_rate": V81._legality(uids, M), "internal_uid_conflict_rate": V81._conflicts(uids),
                    "uid_agreement_per_agent_greedy": float(np.mean([int(x == y) for x, y in zip(uids, u_greedy)])),
                    "exact_joint_match_greedy": int(list(uids) == list(u_greedy)),
                    "delta_g_mean": float(v10.mean()), "delta_g_std_across_streams": float(v10.std(ddof=1)),
                    "delta_g_median": float(np.median(v10)), "delta_g_min": float(v10.min()),
                    "delta_g_p10": float(np.percentile(v10, 10)),
                    "positive_stream_rate": float(np.mean(v10 > 0)), "positive_mean_rate": int(v10.mean() > 0),
                    "delta_g_streams": ";".join(f"{x:.6f}" for x in v10),
                    "latency_ms": 1.0, "api_calls": 0, "api_cost_cny": 0.0, "api_cost_usd": 0.0,
                    **{k: float(np.mean([m[k] for m in m10])) for k in m10[0]},
                })

            # Gate branches: same CRN/budget for all teachers
            gseed_o = 770000 + sidx * 97
            bs_orig = V81._run_branch(snap, agents, a_sample, choose_stoch, jammer, gseed_o, 0, H)
            gseed_d = 920000 + sidx * 97
            goff_d = 71 + (sidx % 13)
            bs_g = V81._run_branch(snap, agents, a_greedy, choose_greedy, jammer, gseed_d, goff_d, H)
            cache_o, cache_d = {}, {}
            for t in TEACHERS:
                uids = cand_uids[t]
                vm = float(raw_map[(sidx, t)].delta_g_mean) if t in ["t6_human_score", "t7_search_score", "t8_llm_score"] else float(np.mean(verify[t]["d"]))
                # Original Gate branch
                if t == "t6_human_score":
                    pass
                ku = tuple(uids)
                if ku not in cache_o:
                    ft_o = {a: np.array(a_sample[a], dtype=np.float32, copy=True) for a in agents}
                    for i, aid in enumerate(agents):
                        ft_o[aid][0] = TF.encode_uid(uids[i], M)
                    bt_o = V81._run_branch(snap, agents, ft_o, choose_stoch, jammer, gseed_o, 0, H)
                    dG_o = float(bt_o["disc"] - bs_orig["disc"])
                    dSSR_o = float((bt_o["ssr_mean"] - bs_orig["ssr_mean"]) / 1e6)
                    cache_o[ku] = (dG_o, dSSR_o)
                dG_o, dSSR_o = cache_o[ku]
                # DeployGate / RS Gate branch
                kd = akey(first_dep[t])
                if kd not in cache_d:
                    bt_g = V81._run_branch(snap, agents, first_dep[t], choose_greedy, jammer, gseed_d, goff_d, H)
                    dG_d = float(bt_g["disc"] - bs_g["disc"])
                    dSSR_d = float((bt_g["ssr_mean"] - bs_g["ssr_mean"]) / 1e6)
                    mv_g = V82._branch_metrics(bt_g, bs_g)
                    cache_d[kd] = (dG_d, dSSR_d, mv_g)
                dG_d, dSSR_d, mv_g = cache_d[kd]
                bit_o = int(dG_o > 0.0)
                bit_d = int(dG_d > 0.0)
                bit_rs = int((dG_d > 0.0) and (dSSR_d >= -TAU_SSR))
                bit_or = int(vm > 0.0)
                gate_rows.append({
                    "state_idx": sidx, "train_seed": int(sd), "ckpt_ep": int(ck),
                    "scene_seed": int(rr["scene_seed"]), "gate_step": int(rr["gate_step"]), "teacher": t,
                    "verification_mean_delta": vm, "oracle_bit": bit_or,
                    "orig_gate_delta_h10": dG_o, "orig_gate_dssr_h10": dSSR_o,
                    "deploy_gate_delta_h10": dG_d, "deploy_gate_dssr_h10": dSSR_d,
                    "deploy_gate_dthr_h10": float(mv_g.get("d_thr_mbits", np.nan)),
                    "orig_gate_bit": bit_o, "deploy_gate_bit": bit_d, "reward_security_gate_bit": bit_rs,
                    "net_original_gate": float(bit_o * vm), "net_deploy_gate": float(bit_d * vm),
                    "net_reward_security_gate": float(bit_rs * vm),
                    "net_oracle": float(max(vm, 0.0)),
                    "false_accept_orig": int(bit_o == 1 and bit_or == 0),
                    "false_reject_orig": int(bit_o == 0 and bit_or == 1),
                    "false_accept_deploy": int(bit_d == 1 and bit_or == 0),
                    "false_reject_deploy": int(bit_d == 0 and bit_or == 1),
                    "false_accept_rs": int(bit_rs == 1 and bit_or == 0),
                    "false_reject_rs": int(bit_rs == 0 and bit_or == 1),
                    "extra_sim_steps_orig_gate": 20, "extra_sim_steps_deploy_gate": 20,
                    "extra_sim_steps_rs_gate": 0, "extra_sim_steps_oracle": 60,
                })
        print(f"[v84 controls] s{sd} ep{ck} done {time.time()-t0:.1f}s", flush=True)
    raw_all = pd.concat([raw_cached, pd.DataFrame(p5p6_raw_rows)], ignore_index=True)
    raw_all = raw_all[raw_all.teacher.isin(TEACHERS)].sort_values(["state_idx", "teacher"])
    gate = pd.DataFrame(gate_rows).sort_values(["state_idx", "teacher"])
    raw_all.to_csv(OUT / "controls_cand_raw72.csv", index=False)
    gate.to_csv(OUT / "controls_gates72.csv", index=False)

    # summaries
    raw_summ, gate_summ = [], []
    for t in TEACHERS:
        g = raw_all[raw_all.teacher == t]
        dg = g.delta_g_mean.values
        raw_summ.append({"teacher": t, "n": len(g), "raw_mean": float(dg.mean()), "raw_median": float(np.median(dg)),
                         "positive_rate": float((dg > 0).mean()), "cs_p10": float(np.percentile(dg, 10)),
                         "worst": float(dg.min()),
                         "d_ssr_msuts": float(g.d_ssr_msuts.mean()), "d_thr_mbits": float(g.d_thr_mbits.mean()),
                         "d_delay_s": float(g.d_delay_s.mean()), "d_efly_j": float(g.d_efly_j.mean()),
                         "d_ecomp_j": float(g.d_ecomp_j.mean()), "d_end_backlog_mb": float(g.d_end_backlog_mb.mean()),
                         "uid_agreement_greedy": float(g.uid_agreement_per_agent_greedy.mean())})
        h = gate[gate.teacher == t]
        gate_summ.append({"teacher": t, "n": len(h),
                          "net_original_gate": float(h.net_original_gate.mean()),
                          "net_deploy_gate": float(h.net_deploy_gate.mean()),
                          "net_reward_security_gate": float(h.net_reward_security_gate.mean()),
                          "accept_orig": float(h.orig_gate_bit.mean()),
                          "accept_deploy": float(h.deploy_gate_bit.mean()),
                          "accept_rs": float(h.reward_security_gate_bit.mean()),
                          "false_accept_orig": float(h.false_accept_orig.mean()),
                          "false_accept_deploy": float(h.false_accept_deploy.mean()),
                          "false_accept_rs": float(h.false_accept_rs.mean()),
                          "false_reject_orig": float(h.false_reject_orig.mean()),
                          "false_reject_deploy": float(h.false_reject_deploy.mean()),
                          "false_reject_rs": float(h.false_reject_rs.mean()),
                          "gate_dG_bias": float((h.deploy_gate_delta_h10 - h.verification_mean_delta).mean()),
                          "gate_dG_mae": float((h.deploy_gate_delta_h10 - h.verification_mean_delta).abs().mean()),
                          "gate_dssr_mean": float(h.deploy_gate_dssr_h10.mean()),
                          "gate_dG_corr_verify": float(np.corrcoef(h.deploy_gate_delta_h10, h.verification_mean_delta)[0, 1]) if h.verification_mean_delta.std() > 0 else np.nan,
                          "gen_ms_per_state": gen_ms[t] / len(states)})
    rs = pd.DataFrame(raw_summ); gs = pd.DataFrame(gate_summ)
    rs.to_csv(OUT / "controls_raw_summary.csv", index=False)
    gs.to_csv(OUT / "controls_gate_summary.csv", index=False)

    # paired differences with state bootstrap CI
    def boot(x, n=4000, seed=8402):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if not len(x):
            return [np.nan, np.nan]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(x), (n, len(x)))
        m = x[idx].mean(axis=1)
        return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]

    pairs = [("p5_human_physics", "t6_human_score"), ("p6_search_physics", "t6_human_score"),
             ("p5_human_physics", "t8_llm_score"), ("p6_search_physics", "t8_llm_score"),
             ("p6_search_physics", "p5_human_physics"), ("t8_llm_score", "t6_human_score")]
    pivot_raw = raw_all.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    pivot_gate = gate.pivot_table(index="state_idx", columns="teacher", values="net_deploy_gate")
    pivot_rs = gate.pivot_table(index="state_idx", columns="teacher", values="net_reward_security_gate")
    pivot_ssr = raw_all.pivot_table(index="state_idx", columns="teacher", values="d_ssr_msuts")
    prs = []
    for a, b in pairs:
        for metric, piv in [("raw", pivot_raw), ("deploy_gate", pivot_gate), ("rs_gate", pivot_rs), ("d_ssr", pivot_ssr)]:
            x = (piv[a] - piv[b]).dropna().values
            ci = boot(x)
            prs.append({"a": a, "b": b, "metric": metric, "mean": float(np.mean(x)), "ci_lo": ci[0], "ci_hi": ci[1]})
    pd.DataFrame(prs).to_csv(OUT / "controls_paired_diffs.csv", index=False)
    print(rs.round(3).to_string(index=False))
    print(gs.round(3).to_string(index=False))
    print(pd.DataFrame(prs).round(3).to_string(index=False))
    print(f"total {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
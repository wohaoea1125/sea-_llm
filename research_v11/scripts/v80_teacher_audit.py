#!/usr/bin/env python
"""v80 teacher-quality audit (zero API).

Fixed test set built from three existing v79-FDecay checkpoints (early ep200,
mid ep1000, late ep2000) on three locked scene seeds (96001..96003), at the
two gate slots of the 80-slot episode (steps 1 and 41), all with frozen DDQN
jammer and teacher removed from the environment.  Same env_state, masks,
H=10 counterfactual horizon and branch random streams for every teacher:

  zone_soft : mathematical Voronoi-zone + backlog-ranking rule teacher
  heuristic : simple global backlog/distance/Eve score with sequential dedup
  random    : uniform random legal UID without replacement (private RNG)
  llm       : prepared real-LLM interface; DISABLED in this round (zero API)

Metrics: legality rate, UID conflict rate, teacher-student UID agreement,
counterfactual discounted gain distribution, positive rate, independent-
trajectory sign reproduction, physical deltas (SSR, throughput, energy,
backlog, delay), recommendation latency, and API cost (0 here).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

import v78_diag_stage1 as S          # noqa: E402
import prior_audition as PA            # noqa: E402
import teacher_filter as TF            # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "v80_2026-12-17" / "teacher_audit"
OUT.mkdir(parents=True, exist_ok=True)

# Reuse v79 eval protocol, loading the v79-FDecay full-state checkpoints.
S.RUNS = {"FDecay": "v79_FDecay_seed0"}
S.PROTOS = {"FDecay": ROOT / "runs" / "_v79eval_proto_FDecay" / "protocol_resolved.json"}
S.SCRATCH = ROOT / "runs" / "_v80_teacher_audit_ctx"

STAGES = [("early", 200), ("mid", 1000), ("late", 2000)]
SCENES = [96001, 96002, 96003]
GATE_STEPS = (1, 41)
HORIZON = 10
GAMMA = 0.99
TEACHERS = ["zone_soft", "heuristic", "random_legal"]


def _student_joint_greedy(env, actor, obs_dict, agents_order):
    M = int(env.M)
    a_dict, uids = {}, []
    selected = set()
    for aid in agents_order:
        mask = torch.ones(M, dtype=torch.float32)
        for su in selected:
            mask[su] = 0.0
        obs = torch.tensor(obs_dict[aid], dtype=torch.float32).unsqueeze(0)
        up, am, _ = actor(torch.cat([obs, mask.unsqueeze(0)], dim=-1))
        p = up * mask.unsqueeze(0)
        s = p.sum(-1, keepdim=True)
        p = p + (s < 1e-8).float() * up
        p = p / (p.sum(-1, keepdim=True) + 1e-8)
        uid = int(torch.argmax(p[0]).item())
        selected.add(uid)
        uids.append(uid)
        ca = torch.tanh(am).squeeze(0).detach().cpu().numpy().astype(np.float32)
        ue_c = float(uid) / max(M - 1, 1) * 2.0 - 1.0
        a_dict[aid] = np.concatenate([np.array([ue_c], dtype=np.float32), ca]).astype(np.float32)
    return a_dict, uids


def _simple_heuristic_uids(env_state, agents_order, M):
    """Global (non-zoned) backlog/distance/Eve score, sequential de-duplication."""
    users = env_state.get("users") or []
    selected = set()
    out = []
    for i, aid in enumerate(agents_order):
        best_u, best_s = None, -1e18
        for u in users:
            uid = int(u["id"])
            if uid in selected:
                continue
            d = float(u["dist_to_uavs_m"][i])
            task = float(u["backlog_mbits"])
            eve_d = float(u["dist_to_eve_m"])
            blocked_pen = 0.25 if (u.get("blocked") and u.get("region") == "land") else 0.0
            s = 1.2 * task - 0.0025 * d + 0.0008 * eve_d - blocked_pen
            if s > best_s:
                best_s, best_u = s, uid
        if best_u is None:
            for uid in range(M):
                if uid not in selected:
                    best_u = uid
                    break
        selected.add(int(best_u))
        out.append(int(best_u))
    return out


def _random_legal_uids(agents_order, M, rng_seed):
    rng = np.random.default_rng(int(rng_seed))
    remaining = list(range(M))
    out = []
    for _ in agents_order:
        k = int(rng.integers(0, len(remaining)))
        u = int(remaining.pop(k))
        out.append(u)
    return out


def _onehot_priors(uids, agents_order, M):
    pri = {}
    for aid, uid in zip(agents_order, uids):
        v = np.zeros(M, dtype=np.float64)
        v[int(uid)] = 1.0
        pri[aid] = v
    return pri


def _conflicts(uids):
    return int(len(uids) - len(set(int(u) for u in uids)))


def _legality(uids, agents_order, M):
    selected = set()
    ok = 0
    for u in uids:
        if 0 <= int(u) < M and int(u) not in selected:
            ok += 1
        selected.add(int(u))
    return ok / max(len(agents_order), 1)


def _student_prefix_conflict(uids, student_uids):
    """For each teacher agent i>0, count recommending a UID the student already
    committed to in an earlier slot (alternative joint action vs live prefix)."""
    sel = set()
    c = 0
    for t, s in zip(uids, student_uids):
        if int(t) in sel:
            c += 1
        sel.add(int(s))
    return c / max(len(uids), 1)


def _run_branch(snap, agents_order, first_acts, choose_fn, jammer_fn, branch_seed,
                env_noise_offset=0):
    env = copy.deepcopy(snap)
    if int(env_noise_offset) > 0:
        TF.advance_env_rng(env, int(env_noise_offset))
    torch.manual_seed(int(branch_seed))
    acts = {a: np.array(first_acts[a], dtype=np.float32, copy=True) for a in agents_order}
    disc = undisc = 0.0
    comps = {k: 0.0 for k in TF.COMP_INFO_KEYS}
    ssr_vals, thr_sum, efly_sum, delay_vals = [], 0.0, 0.0, []
    backlog = 0.0
    steps = 0
    for h in range(HORIZON):
        obs, r_dict, term, trunc, infos = env.step(acts)
        steps += 1
        team_r = float(sum(float(r_dict[a]) for a in agents_order))
        disc += (GAMMA ** h) * team_r
        undisc += team_r
        if infos:
            info = infos.get(next(iter(infos)), {}) or {}
            for k in TF.COMP_INFO_KEYS:
                comps[k] += sum(float((infos.get(a) or {}).get(k, 0.0)) for a in agents_order)
            ssr_vals.append(float(info.get("step_total_ssr_suts_per_s", 0.0)))
            thr_sum += float(info.get("step_total_throughput", 0.0))
            efly_sum += float(info.get("step_total_flight_energy", 0.0))
            delay_vals.append(float(info.get("step_avg_delay", 0.0)))
            backlog = float(info.get("step_backlog_after_service_bits", 0.0))
        done = bool(all(term.values())) or bool(all(trunc.values()))
        if done or h == HORIZON - 1:
            break
        if jammer_fn is not None:
            ja = jammer_fn(env)
            if ja is not None:
                env.set_jammer_exec_action(ja)
        agents_now = env.agents.copy()
        nxt, _, _ = choose_fn(obs, agents_now)
        acts = nxt
    return {
        "disc": float(disc), "undisc": float(undisc), "steps": int(steps),
        "comps": comps,
        "ssr_mean": float(np.mean(ssr_vals)) if ssr_vals else 0.0,
        "thr_sum": float(thr_sum), "efly_sum": float(efly_sum),
        "delay_mean": float(np.mean(delay_vals)) if delay_vals else 0.0,
        "end_backlog": float(backlog) / 1e6,
    }


def _counterfactual(runner, snap, agents_order, student_a, teacher_uids, branch_seed,
                    env_noise_offset):
    M = int(runner.env.M)
    priors = _onehot_priors(teacher_uids, agents_order, M)
    t_uids, t_masks = TF.teacher_joint_uids(priors, agents_order, M)
    assert list(t_uids) == [int(u) for u in teacher_uids]
    first_s = {a: np.array(student_a[a], dtype=np.float32, copy=True) for a in agents_order}
    first_t = {}
    for i, aid in enumerate(agents_order):
        v = np.array(student_a[aid], dtype=np.float32, copy=True)
        v[0] = TF.encode_uid(t_uids[i], M)
        first_t[aid] = v

    def _choose(obs, agents_now):
        return runner.agent.choose_action(obs, agents_now, prior_n_dict=None,
                                          evaluate=False, current_step=0)

    def _jammer(env_copy):
        js = env_copy.get_jammer_state()
        jm = env_copy.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        return ja

    saved = TF.save_global_rng_state()
    try:
        b_s = _run_branch(snap, agents_order, first_s, _choose, _jammer,
                          branch_seed, env_noise_offset)
        b_t = _run_branch(snap, agents_order, first_t, _choose, _jammer,
                          branch_seed, env_noise_offset)
    finally:
        TF.restore_global_rng_state(saved)
    return {
        "delta_disc": b_t["disc"] - b_s["disc"],
        "delta_undisc": b_t["undisc"] - b_s["undisc"],
        "d_ssr": b_t["ssr_mean"] - b_s["ssr_mean"],
        "d_thr": b_t["thr_sum"] - b_s["thr_sum"],
        "d_efly": b_t["efly_sum"] - b_s["efly_sum"],
        "d_delay": b_t["delay_mean"] - b_s["delay_mean"],
        "d_end_backlog": b_t["end_backlog"] - b_s["end_backlog"],
        "d_comps": {k: b_t["comps"][k] - b_s["comps"][k] for k in TF.COMP_INFO_KEYS},
    }


def _teacher_candidates(env_state, agents_order, M, state_key):
    # zone_soft
    pri_zone = PA._zone_prior(env_state, M, len(agents_order),
                              PA._OUTSIDE_SHARE["zone_soft"])
    uz, _ = TF.teacher_joint_uids(pri_zone, agents_order, M)
    # heuristic
    uh = _simple_heuristic_uids(env_state, agents_order, M)
    # random legal
    ur = _random_legal_uids(agents_order, M, rng_seed=881000 + int(state_key))
    return {"zone_soft": [int(x) for x in uz],
            "heuristic": [int(x) for x in uh],
            "random_legal": [int(x) for x in ur]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, nargs="+", default=SCENES)
    ap.add_argument("--replicates", type=int, default=2,
                    help="independent branch replicates besides primary (total=1+replicates)")
    a = ap.parse_args()
    rows, states = [], []
    t0 = time.time()
    state_idx = 0
    for stage, ckpt_ep in STAGES:
        runner = S.build_runner("FDecay", ckpt_ep, seed=98000)
        runner.agent.actor.eval()
        env = runner.env
        M = int(env.M)
        for scene in a.scenes:
            torch.manual_seed((int(scene) * 1000003 + 17) % (2 ** 31 - 1))
            obs_dict, _ = env.reset(seed=int(scene))
            for step in range(1, max(GATE_STEPS) + 1):
                agents_order = env.agents.copy()
                js = env.get_jammer_state()
                jm = env.get_jammer_macro_plan()
                _, _, ja = runner._build_jammer_action("ddqn", js, jm)
                env.set_jammer_exec_action(ja)
                a_dict, s_uids = _student_joint_greedy(env, runner.agent.actor, obs_dict,
                                                       agents_order)
                if step in GATE_STEPS:
                    state_key = state_idx
                    env_state = env._build_llm_env_state()
                    snap = TF.snapshot_env(env)
                    cands = _teacher_candidates(env_state, agents_order, M, state_key)
                    states.append({
                        "state_idx": int(state_key), "stage": stage, "ckpt_ep": int(ckpt_ep),
                        "scene_seed": int(scene), "gate_step": int(step),
                        "agents_order": list(map(str, agents_order)),
                        "student_uids": list(map(int, s_uids)),
                        "env_state": env_state,
                    })
                    for teacher in TEACHERS:
                        t_uids = cands[teacher]
                        tt0 = time.perf_counter()
                        # recommendation latency measured on a fresh construction of the teacher action
                        if teacher == "zone_soft":
                            pri = PA._zone_prior(env_state, M, len(agents_order),
                                                 PA._OUTSIDE_SHARE["zone_soft"])
                            t_live, _ = TF.teacher_joint_uids(pri, agents_order, M)
                        elif teacher == "heuristic":
                            t_live = _simple_heuristic_uids(env_state, agents_order, M)
                        else:
                            t_live = _random_legal_uids(agents_order, M, 881000 + int(state_key))
                        latency_ms = (time.perf_counter() - tt0) * 1000.0
                        base_seed = 770000 + state_key * 97
                        primary = _counterfactual(runner, snap, agents_order, a_dict, t_uids,
                                                  branch_seed=base_seed, env_noise_offset=0)
                        reps = []
                        for r in range(int(a.replicates)):
                            reps.append(_counterfactual(
                                runner, snap, agents_order, a_dict, t_uids,
                                branch_seed=base_seed + 131 * (r + 1),
                                env_noise_offset=137 * (r + 1)))
                        rep_deltas = [float(x["delta_disc"]) for x in reps]
                        primary_sign = 1 if primary["delta_disc"] > 0 else (-1 if primary["delta_disc"] < 0 else 0)
                        same_sign = np.mean([1.0 if (d > 0 and primary_sign > 0) or (d < 0 and primary_sign < 0)
                                             else 0.0 for d in rep_deltas]) if reps else float("nan")
                        row = {
                            "state_idx": int(state_key), "stage": stage, "ckpt_ep": int(ckpt_ep),
                            "scene_seed": int(scene), "gate_step": int(step), "teacher": teacher,
                            "student_uids": ";".join(map(str, s_uids)),
                            "teacher_uids": ";".join(map(str, t_uids)),
                            "legality_rate": _legality(t_uids, agents_order, M),
                            "internal_uid_conflict_rate": _conflicts(t_uids) / max(len(agents_order), 1),
                            "student_prefix_conflict_rate": _student_prefix_conflict(t_uids, s_uids),
                            "uid_agreement_per_agent": float(np.mean([int(x == y) for x, y in zip(t_uids, s_uids)])),
                            "exact_joint_match": int(list(t_uids) == list(s_uids)),
                            "delta_disc": float(primary["delta_disc"]),
                            "delta_undisc": float(primary["delta_undisc"]),
                            "positive_delta": int(primary["delta_disc"] > 0),
                            "d_ssr": float(primary["d_ssr"]),
                            "d_thr": float(primary["d_thr"]),
                            "d_efly": float(primary["d_efly"]),
                            "d_delay": float(primary["d_delay"]),
                            "d_end_backlog": float(primary["d_end_backlog"]),
                            "replicate_deltas": ";".join(f"{x:.6f}" for x in rep_deltas),
                            "replicate_mean_delta": float(np.mean(rep_deltas)) if reps else float("nan"),
                            "replicate_positive_rate": float(np.mean([d > 0 for d in rep_deltas])) if reps else float("nan"),
                            "replicate_sign_agreement": float(same_sign) if reps else float("nan"),
                            "latency_ms": float(latency_ms),
                            "api_cost_usd": 0.0,
                        }
                        for k, v in primary["d_comps"].items():
                            row[f"d_{k}"] = float(v)
                        rows.append(row)
                    state_idx += 1
                obs_next, r_dict, term, trunc, infos = env.step(a_dict)
                obs_dict = obs_next
                if all(term.values()) or all(trunc.values()):
                    break
        print(f"[teacher-audit] finished stage={stage} ckpt={ckpt_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "teacher_audit_raw.csv", index=False)
    with open(OUT / "fixed_test_states.jsonl", "w", encoding="utf-8") as f:
        for s in states:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # summary by teacher and stage
    summ_rows = []
    for teacher, d in raw.groupby("teacher"):
        r = {"teacher": teacher, "n_states": int(len(d))}
        for c in ["legality_rate", "internal_uid_conflict_rate", "student_prefix_conflict_rate",
                  "uid_agreement_per_agent", "exact_joint_match", "positive_delta",
                  "delta_disc", "delta_undisc", "replicate_positive_rate",
                  "replicate_sign_agreement", "d_ssr", "d_thr", "d_efly", "d_delay",
                  "d_end_backlog", "latency_ms", "api_cost_usd"]:
            r[c + "_mean"] = float(d[c].mean())
            r[c + "_median"] = float(d[c].median())
        r["delta_disc_std"] = float(d.delta_disc.std(ddof=1)) if len(d) > 1 else float("nan")
        r["delta_disc_p10"] = float(d.delta_disc.quantile(0.10))
        r["delta_disc_p90"] = float(d.delta_disc.quantile(0.90))
        r["positive_in_all_replicates_rate"] = float((d.replicate_positive_rate == 1.0).mean())
        for k in TF.COMP_INFO_KEYS:
            r["d_" + k + "_mean"] = float(d["d_" + k].mean())
        summ_rows.append(r)
    # stage breakdown
    for (teacher, stage), d in raw.groupby(["teacher", "stage"]):
        r = {"teacher": teacher, "stage": stage, "n_states": int(len(d))}
        for c in ["delta_disc", "positive_delta", "uid_agreement_per_agent",
                  "replicate_sign_agreement", "d_ssr", "d_thr", "d_efly", "d_end_backlog",
                  "latency_ms"]:
            r[c + "_mean"] = float(d[c].mean())
        summ_rows.append(r)
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(OUT / "teacher_audit_summary.csv", index=False)

    lines = [
        "# v80 zero-API teacher quality audit (2026-12-17)",
        "",
        "Fixed test set: v79-FDecay checkpoints ep200 (early), ep1000 (mid), ep2000 (late); "
        f"scenes {list(a.scenes)}; gate steps {list(GATE_STEPS)}; frozen DDQN jammer; H={HORIZON}; "
        "delta=0; same observation/action masks/branch seeds for all teachers. "
        f"{len(states)} fixed states, {len(raw)} teacher-state evaluations, "
        f"{1 + a.replicates} common-random-number counterfactual trajectories per pair.",
        "",
        "## Overall teacher comparison",
    ]
    ov = raw.groupby("teacher").agg(
        legality=("legality_rate", "mean"), conflict=("internal_uid_conflict_rate", "mean"),
        agreement=("uid_agreement_per_agent", "mean"), positive=("positive_delta", "mean"),
        delta_mean=("delta_disc", "mean"), delta_median=("delta_disc", "median"),
        repro_sign=("replicate_sign_agreement", "mean"),
        d_ssr=("d_ssr", "mean"), d_thr=("d_thr", "mean"), d_efly=("d_efly", "mean"),
        d_backlog=("d_end_backlog", "mean"), latency_ms=("latency_ms", "mean")).reset_index()
    lines.append(ov.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lines.append("")
    lines.append("## By stage")
    st = raw.groupby(["teacher", "stage"]).agg(
        n=("state_idx", "size"), positive=("positive_delta", "mean"),
        delta_mean=("delta_disc", "mean"), agreement=("uid_agreement_per_agent", "mean"),
        repro_sign=("replicate_sign_agreement", "mean")).reset_index()
    lines.append(st.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lines.append("")
    lines.append("## Notes")
    lines.append("- All three rule/random teachers produce legal, duplicate-free joint UIDs by construction; "
                 "the audit measures whether the *counterfactual value* and physical direction are robust, not just schema legality.")
    lines.append("- The real-LLM teacher is intentionally not called in v80 (zero API). Its interface, prompt template, "
                 "JSON schema and budget cap are stored in this directory; API cost is 0 for these rows. "
                 "See llm_budget_v80.json and src/v80_teacher_api.py for the prepared guarded interface.")
    lines.append("- Physical deltas are sums/means over the H=10 counterfactual window relative to the matched student branch; "
                 "SSR is mean step SSR, throughput and flight energy are window sums, backlog is end-of-window queue (Mb).")
    (OUT / "teacher_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[teacher-audit] wrote {raw.shape[0]} rows / {len(states)} states to {OUT} in {time.time()-t0:.1f}s", flush=True)
    print(ov.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
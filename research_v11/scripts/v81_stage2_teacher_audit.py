#!/usr/bin/env python
"""v81 Stage 2: 288-state deployment-aligned teacher quality audit (zero API).

State grid (288):
  arm (A, FDecay) x train_seed (0,1,2) x ckpt (100,200,400)
  x dev scene (93001..93008) x gate step (1,41).
All states are built on a deterministic deployment-like trajectory:
student greedy (UE argmax + continuous deterministic) + frozen v53 ep800 DDQN.

Protocols
---------
orig_sample (replicates the existing training gate):
  student first action = on-policy sampled action;
  teacher first action = same sampled action with only the UE UID replaced;
  continuation = same teacher-free stochastic student policy for both branches;
  common random numbers for the two branches.

deploy_greedy (deployment-consistent):
  student first action = student greedy joint action (prefix-legal UID + det cont);
  teacher first action = teacher joint UIDs + deterministic continuous output
                         computed under the teacher's own sequential legal prefix;
  continuation = same teacher-free student greedy deterministic policy;
  common random numbers for the two branches.

Gate stream and independent verification stream are separated:
  gate:       branch_seed = 770000 + state_idx*97, env_noise_offset=0,
              uses the saved state sample action.
  verify:     3 CRN pairs with seeds/offsets starting at 840000 + state_idx*131
              (independent from the gate stream).
  h20 subset: 36 pre-locked states (scene in {93001,93005} one gate each per
              stratum) re-run with H=20 under an independent stream.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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

import eval_v80_2026_12_17 as E  # noqa: E402
import prior_audition as PA  # noqa: E402
import teacher_filter as TF  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v81_2026-12-18" / "stage2"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
E.S.SCRATCH = ROOT / "runs" / "_v81_stage2_ctx"

ARMS = [("A", 0), ("A", 1), ("A", 2), ("FDecay", 0), ("FDecay", 1), ("FDecay", 2)]
CKPTS = [100, 200, 400]
SCENES = list(range(93001, 93009))
GATE_STEPS = (1, 41)
TEACHERS = ["zone_soft", "heuristic", "random_legal", "mappo_sampled", "mappo_greedy"]
H = 10
H20 = 20
GAMMA = 0.99


def _state_idx(arm, sd, ck, scene_idx, step_idx):
    ai = 0 if arm == "A" else 1
    ci = CKPTS.index(ck)
    return (((ai * 3 + sd) * 3 + ci) * len(SCENES) + scene_idx) * 2 + step_idx


def _json_rng_state(st):
    if isinstance(st, dict):
        return {str(k): _json_rng_state(v) for k, v in st.items()}
    if isinstance(st, (np.ndarray,)):
        return st.tolist()
    if isinstance(st, (np.integer,)):
        return int(st)
    if isinstance(st, (np.floating,)):
        return float(st)
    return st


def _obs_hash(obs_dict, agents_order):
    h = hashlib.sha1()
    for a in agents_order:
        arr = np.asarray(obs_dict[a], dtype=np.float32)
        h.update(str(a).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _joint_probs(actor, obs, mask):
    up, am, astd = actor(torch.cat([obs, mask.unsqueeze(0)], dim=-1))
    p = up * mask.unsqueeze(0)
    s = p.sum(-1, keepdim=True)
    p = p + (s < 1e-8).float() * up
    p = p / (p.sum(-1, keepdim=True) + 1e-8)
    return p, am, astd


@torch.no_grad()
def _greedy_action(actor, obs_dict, agents_order, M):
    a_dict, uids, masks = {}, [], []
    selected = set()
    for aid in agents_order:
        mask = torch.ones(M, dtype=torch.float32)
        for su in selected:
            mask[su] = 0.0
        obs = torch.tensor(obs_dict[aid], dtype=torch.float32).unsqueeze(0)
        p, am, _ = _joint_probs(actor, obs, mask)
        uid = int(torch.argmax(p[0]).item())
        selected.add(uid)
        uids.append(uid)
        masks.append(mask.numpy().astype(np.float32).tolist())
        ca = torch.tanh(am).squeeze(0).detach().cpu().numpy().astype(np.float32)
        a_dict[aid] = np.concatenate(
            [np.array([TF.encode_uid(uid, M)], dtype=np.float32), ca]).astype(np.float32)
    return a_dict, uids, masks


@torch.no_grad()
def _action_from_uids(actor, obs_dict, agents_order, uids, M):
    """Deployment-consistent action: given joint UIDs, use student deterministic
    continuous output under this candidate's own sequential legal prefix."""
    a_dict, masks = {}, []
    selected = set()
    for i, aid in enumerate(agents_order):
        uid = int(uids[i])
        mask = torch.ones(M, dtype=torch.float32)
        for su in selected:
            mask[su] = 0.0
        masks.append(mask.numpy().astype(np.float32).tolist())
        obs = torch.tensor(obs_dict[aid], dtype=torch.float32).unsqueeze(0)
        _, am, _ = _joint_probs(actor, obs, mask)
        ca = torch.tanh(am).squeeze(0).detach().cpu().numpy().astype(np.float32)
        a_dict[aid] = np.concatenate(
            [np.array([TF.encode_uid(uid, M)], dtype=np.float32), ca]).astype(np.float32)
        selected.add(uid)
    return a_dict, masks


def _sample_action(agent, obs_dict, agents_order, seed):
    saved = TF.save_global_rng_state()
    try:
        torch.manual_seed(int(seed))
        a_dict, lp, mask_dict = agent.choose_action(
            obs_dict, agents_order, prior_n_dict=None, evaluate=False, current_step=0)
    finally:
        TF.restore_global_rng_state(saved)
    M = int(agent.num_users)
    uids = [TF.decode_uid(float(np.asarray(a_dict[a]).reshape(-1)[0]), M)
            for a in agents_order]
    masks = [np.asarray(mask_dict[a], dtype=np.float32).tolist() for a in agents_order]
    return a_dict, uids, masks


def _simple_heuristic_uids(env_state, agents_order, M):
    users = env_state.get("users") or []
    selected, out = set(), []
    for i, _aid in enumerate(agents_order):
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
        out.append(int(remaining.pop(k)))
    return out


def _legality(uids, M):
    selected, ok = set(), 0
    for u in uids:
        u = int(u)
        if 0 <= u < M and u not in selected:
            ok += 1
        selected.add(u)
    return ok / max(len(uids), 1)


def _conflicts(uids):
    return int(len(uids) - len(set(int(u) for u in uids))) / max(len(uids), 1)


def _prefix_conflict(uids, student_uids):
    sel, c = set(), 0
    for t, s in zip(uids, student_uids):
        if int(t) in sel:
            c += 1
        sel.add(int(s))
    return c / max(len(uids), 1)


def _run_branch(snap, agents_order, first_acts, choose_fn, jammer_fn,
                branch_seed, env_noise_offset, horizon):
    env = copy.deepcopy(snap)
    if int(env_noise_offset) > 0:
        TF.advance_env_rng(env, int(env_noise_offset))
    torch.manual_seed(int(branch_seed))
    acts = {a: np.array(first_acts[a], dtype=np.float32, copy=True) for a in agents_order}
    disc = undisc = 0.0
    comps = {k: 0.0 for k in TF.COMP_INFO_KEYS}
    ssr_vals, thr_sum, efly_sum, ecomp_sum, delay_vals, backlog_vals = [], 0.0, 0.0, 0.0, [], []
    steps = 0
    for h in range(int(horizon)):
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
            ecomp_sum += float(info.get("step_total_compute_energy", 0.0))
            delay_vals.append(float(info.get("step_avg_delay", 0.0)))
            backlog_vals.append(float(info.get("step_backlog_after_service_bits", 0.0)) / 1e6)
        done = bool(all(term.values())) or bool(all(trunc.values()))
        if done or h == int(horizon) - 1:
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
        "ecomp_sum": float(ecomp_sum),
        "delay_mean": float(np.mean(delay_vals)) if delay_vals else 0.0,
        "end_backlog": float(backlog_vals[-1]) if backlog_vals else 0.0,
        "mean_backlog": float(np.mean(backlog_vals)) if backlog_vals else 0.0,
    }


def _metrics_diff(bt, bs, prefix=""):
    return {
        prefix + "d_ssr_msuts": (bt["ssr_mean"] - bs["ssr_mean"]) / 1e6,
        prefix + "d_thr_mbits": (bt["thr_sum"] - bs["thr_sum"]) / 1e6,
        prefix + "d_efly_j": bt["efly_sum"] - bs["efly_sum"],
        prefix + "d_ecomp_j": bt["ecomp_sum"] - bs["ecomp_sum"],
        prefix + "d_delay_s": bt["delay_mean"] - bs["delay_mean"],
        prefix + "d_end_backlog_mb": bt["end_backlog"] - bs["end_backlog"],
        prefix + "d_mean_backlog_mb": bt["mean_backlog"] - bs["mean_backlog"],
    }


def _choose_stochastic(runner):
    def _fn(obs, agents_now):
        return runner.agent.choose_action(obs, agents_now, prior_n_dict=None,
                                          evaluate=False, current_step=0)
    return _fn


def _choose_greedy(runner, M):
    def _fn(obs, agents_now):
        a_dict, _, _ = _greedy_action(runner.agent.actor, obs, agents_now, M)
        return a_dict, None, None
    return _fn


def _jammer_fn(runner):
    def _fn(env_copy):
        js = env_copy.get_jammer_state()
        jm = env_copy.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        return ja
    return _fn


def _evaluate_state(runner, snap, obs_dict, agents_order, env_state, state_meta):
    env = runner.env
    M, N = int(env.M), int(env.N)
    actor = runner.agent.actor
    actor.eval()
    state_idx = int(state_meta["state_idx"])

    a_greedy, u_greedy, m_greedy = _greedy_action(actor, obs_dict, agents_order, M)
    sample_seed = 810000 + state_idx * 131
    a_sample, u_sample, m_sample = _sample_action(
        runner.agent, obs_dict, agents_order, sample_seed)

    # --- candidate teachers -------------------------------------------------
    pri_zone = PA._zone_prior(env_state, M, N, PA._OUTSIDE_SHARE["zone_soft"])
    uz, _ = TF.teacher_joint_uids(pri_zone, agents_order, M)
    uh = _simple_heuristic_uids(env_state, agents_order, M)
    ur = _random_legal_uids(agents_order, M, rng_seed=881000 + state_idx)
    cand_uids = {
        "zone_soft": [int(x) for x in uz],
        "heuristic": [int(x) for x in uh],
        "random_legal": [int(x) for x in ur],
        "mappo_sampled": [int(x) for x in u_sample],
        "mappo_greedy": [int(x) for x in u_greedy],
    }
    cand = {}
    for t in TEACHERS:
        t0 = time.perf_counter()
        a_dep, masks_dep = _action_from_uids(actor, obs_dict, agents_order, cand_uids[t], M)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        cand[t] = {
            "uids": cand_uids[t],
            "legality_rate": _legality(cand_uids[t], M),
            "internal_conflict_rate": _conflicts(cand_uids[t]),
            "prefix_masks": masks_dep,
            "first_action_deploy": {a: [round(float(x), 6) for x in v] for a, v in a_dep.items()},
            "latency_ms": float(lat_ms),
            "api_cost_usd": 0.0,
        }

    cand_rows = []
    # State record (fully replayable: replay spec, obs, RNG state, masks, candidates)
    state_rec = {
        **state_meta,
        "agents_order": list(map(str, agents_order)),
        "M": M, "N": N,
        "replay_spec": {
            "ckpt_path": str(ROOT / "runs" / f"v80_{state_meta['arm']}_seed{state_meta['train_seed']}"
                             / "ckpt" / f"ckpt_ep{int(state_meta['ckpt_ep']):05d}.pt"),
            "scene_seed": int(state_meta["scene_seed"]),
            "gate_step": int(state_meta["gate_step"]),
            "pre_gate_policy": "student_greedy_det + frozen v53 ep800 DDQN",
            "advance_steps_before_gate": int(state_meta["gate_step"]) - 1,
        },
        "obs_hash": _obs_hash(obs_dict, agents_order),
        "obs": {a: [round(float(x), 6) for x in np.asarray(obs_dict[a]).reshape(-1)]
                for a in agents_order},
        "env_rng_state": _json_rng_state(env.rng.bit_generator.state),
        "env_state": env_state,
        # Environment-observable geometry/energy fields (used to build the v81
        # LLM observation without touching hidden reward/future information).
        "geometry": {
            "uav_positions_xy_m": np.asarray(env.uav_positions, dtype=float).tolist(),
            "user_positions_xy_m": np.asarray(env.loc_ue_list, dtype=float).tolist(),
            "user_region": [int(x) for x in np.asarray(env.user_region).reshape(-1).tolist()],
            "blocked_flags": [int(x) for x in np.asarray(env.block_flag_list).reshape(-1).tolist()],
            "uav_batteries_j": [float(x) for x in np.asarray(env.uav_batteries).reshape(-1).tolist()],
            "uav_battery_initial_j": float(getattr(env, "e_battery_uav_initial", 0.0) or 0.0),
            "jammer_xy_m": np.asarray(env.loc_jammer, dtype=float).reshape(-1).tolist(),
            "eve_xy_m": np.asarray(env.loc_eve, dtype=float).reshape(-1).tolist(),
        },
        "student_greedy_uids": list(map(int, u_greedy)),
        "student_sample_seed": int(sample_seed),
        "student_sample_uids": list(map(int, u_sample)),
        "student_greedy_prefix_masks": m_greedy,
        "student_sample_prefix_masks": m_sample,
        "candidates": cand,
    }

    def _diff_branches(bt, bs):
        d = _metrics_diff(bt, bs)
        for k in TF.COMP_INFO_KEYS:
            d["d_" + k] = float(bt["comps"][k] - bs["comps"][k])
        return d

    # --- gate stream: original protocol (state sample action, stochastic cont) ---
    gate_seed = 770000 + state_idx * 97
    gate_off = 0
    choose_stoch = _choose_stochastic(runner)
    choose_greedy = _choose_greedy(runner, M)
    jammer = _jammer_fn(runner)
    bs_gate = _run_branch(snap, agents_order, a_sample, choose_stoch, jammer,
                          gate_seed, gate_off, H)

    # Precompute student branches for the independent verification streams once.
    orig_verify = []
    for r in range(3):
        s_seed = 811000 + state_idx * 131 + r * 7919
        a_s_r, _, _ = _sample_action(runner.agent, obs_dict, agents_order, s_seed)
        br_seed = 820000 + state_idx * 131 + r * 7919
        off = 211 + 137 * r + (state_idx % 17)
        bs_r = _run_branch(snap, agents_order, a_s_r, choose_stoch, jammer,
                           br_seed, off, H)
        orig_verify.append((a_s_r, bs_r, br_seed, off))
    deploy_verify = []
    for r in range(3):
        br_seed = 840000 + state_idx * 131 + r * 7919
        off = 251 + 137 * r + (state_idx % 19)
        bs_r = _run_branch(snap, agents_order, a_greedy, choose_greedy,
                           jammer, br_seed, off, H)
        deploy_verify.append((bs_r, br_seed, off))
    is_h20 = (int(state_meta["scene_seed"]) == 93001 and int(state_meta["gate_step"]) == 1) or \
             (int(state_meta["scene_seed"]) == 93005 and int(state_meta["gate_step"]) == 41)
    h20_seed = 860000 + state_idx * 131
    h20_off = 333 + (state_idx % 23)
    bs20 = None
    if is_h20:
        bs20 = _run_branch(snap, agents_order, a_greedy, choose_greedy,
                           jammer, h20_seed, h20_off, H20)

    for t in TEACHERS:
        if t == "mappo_sampled":
            bt_gate = bs_gate  # identical action; exact zero
        else:
            first_t = {a: np.array(a_sample[a], dtype=np.float32, copy=True)
                       for a in agents_order}
            for i, aid in enumerate(agents_order):
                first_t[aid][0] = TF.encode_uid(cand_uids[t][i], M)
            bt_gate = _run_branch(snap, agents_order, first_t, choose_stoch, jammer,
                                  gate_seed, gate_off, H)
        d_gate = float(bt_gate["disc"] - bs_gate["disc"])
        gate_bit = 1 if d_gate > 0.0 else 0

        # --- independent verification stream: original protocol (3 CRN pairs) ---
        orig_rates = []
        for (a_s_r, bs_r, br_seed, off) in orig_verify:
            if t == "mappo_sampled":
                bt_r = bs_r
            else:
                ft_r = {a: np.array(a_s_r[a], dtype=np.float32, copy=True)
                        for a in agents_order}
                for i, aid in enumerate(agents_order):
                    ft_r[aid][0] = TF.encode_uid(cand_uids[t][i], M)
                bt_r = _run_branch(snap, agents_order, ft_r, choose_stoch, jammer,
                                   br_seed, off, H)
            orig_rates.append(float(bt_r["disc"] - bs_r["disc"]))
        orig_verify_mean = float(np.mean(orig_rates))
        orig_verify_std = float(np.std(orig_rates, ddof=1))
        orig_verify_pos = float(np.mean([1.0 if x > 0 else 0.0 for x in orig_rates]))

        # --- independent verification stream: deployment-consistent (3 CRN pairs) ---
        dep_deltas, dep_metrics = [], []
        for (bs_r, br_seed, off) in deploy_verify:
            if t == "mappo_greedy":
                bt_r = bs_r
            else:
                ft_r = {a: np.array(cand[t]["first_action_deploy"][a], dtype=np.float32, copy=True)
                        for a in agents_order}
                bt_r = _run_branch(snap, agents_order, ft_r, choose_greedy,
                                   jammer, br_seed, off, H)
            dep_deltas.append(float(bt_r["disc"] - bs_r["disc"]))
            dep_metrics.append(_diff_branches(bt_r, bs_r))
        dep_mean = float(np.mean(dep_deltas))
        dep_std = float(np.std(dep_deltas, ddof=1))
        dep_pos = float(np.mean([1.0 if x > 0 else 0.0 for x in dep_deltas]))
        dep_metric_mean = {k: float(np.mean([m[k] for m in dep_metrics]))
                           for k in dep_metrics[0]}
        orig_metric_mean = _diff_branches(bt_gate, bs_gate)

        row = {
            **state_meta,
            "teacher": t,
            "teacher_uids": ";".join(map(str, cand_uids[t])),
            "student_greedy_uids": ";".join(map(str, u_greedy)),
            "student_sample_uids": ";".join(map(str, u_sample)),
            "legality_rate": cand[t]["legality_rate"],
            "internal_uid_conflict_rate": cand[t]["internal_conflict_rate"],
            "student_prefix_conflict_rate_greedy": _prefix_conflict(cand_uids[t], u_greedy),
            "uid_agreement_per_agent_greedy": float(np.mean(
                [int(x == y) for x, y in zip(cand_uids[t], u_greedy)])),
            "exact_joint_match_greedy": int(list(cand_uids[t]) == list(u_greedy)),
            "latency_ms": cand[t]["latency_ms"],
            "api_cost_usd": 0.0,
            "oracle_latency_ms": float(cand[t]["latency_ms"]),
            "gate_stream_seed": int(gate_seed),
            "verify_stream_base_seed": 840000 + state_idx * 131,
            "orig_delta_gate": d_gate,
            "orig_positive_gate": int(d_gate > 0),
            "gate_orig": gate_bit,
            "orig_verify_mean": orig_verify_mean,
            "orig_verify_std": orig_verify_std,
            "orig_verify_positive_rate": orig_verify_pos,
            "orig_verify_deltas": ";".join(f"{x:.6f}" for x in orig_rates),
            "deploy_delta_greedy_mean": dep_mean,
            "deploy_delta_greedy_std": dep_std,
            "deploy_greedy_positive_rate": dep_pos,
            "deploy_greedy_deltas": ";".join(f"{x:.6f}" for x in dep_deltas),
            "deploy_gate_positive": int(dep_mean > 0.0),
            "net_gain_original_gate_deploy_metric": float(gate_bit * dep_mean),
            "net_gain_deploy_gate_deploy_metric": float(max(dep_mean, 0.0)),
            "accepted_deploy_delta": float(dep_mean) if gate_bit else np.nan,
        }
        row.update(dep_metric_mean)
        for k, v in orig_metric_mean.items():
            row["orig_" + k] = v
        row["is_h20_subset"] = int(is_h20)
        if is_h20:
            if t == "mappo_greedy":
                bt20 = bs20
            else:
                ft20 = {a: np.array(cand[t]["first_action_deploy"][a], dtype=np.float32, copy=True)
                        for a in agents_order}
                bt20 = _run_branch(snap, agents_order, ft20, choose_greedy,
                                   jammer, h20_seed, h20_off, H20)
            row["h20_deploy_delta_greedy"] = float(bt20["disc"] - bs20["disc"])
            row["h20_deploy_positive"] = int(row["h20_deploy_delta_greedy"] > 0.0)
            h20_metrics = _diff_branches(bt20, bs20)
            for k, v in h20_metrics.items():
                row["h20_" + k] = v
        cand_rows.append(row)
    return state_rec, cand_rows


def _worker(task):
    arm, sd, ck = task
    arm_key = f"{arm}_s{sd}"
    runner = E.S.build_runner(arm_key, int(ck), seed=98000)
    runner.agent.actor.eval()
    env = runner.env
    M, N = int(env.M), int(env.N)
    states_out, rows_out = [], []
    for si, scene in enumerate(SCENES):
        torch.manual_seed((int(scene) * 1000003 + 17) % (2 ** 31 - 1))
        obs_dict, _ = env.reset(seed=int(scene))
        for step in range(1, max(GATE_STEPS) + 1):
            agents_order = env.agents.copy()
            js = env.get_jammer_state()
            jm = env.get_jammer_macro_plan()
            _, _, ja = runner._build_jammer_action("ddqn", js, jm)
            env.set_jammer_exec_action(ja)
            a_greedy, u_greedy, _ = _greedy_action(runner.agent.actor, obs_dict,
                                                   agents_order, M)
            if step in GATE_STEPS:
                step_idx = GATE_STEPS.index(step)
                sidx = _state_idx(arm, sd, int(ck), si, step_idx)
                env_state = env._build_llm_env_state()
                snap = TF.snapshot_env(env)
                meta = {
                    "state_idx": int(sidx), "arm": arm, "train_seed": int(sd),
                    "ckpt_ep": int(ck), "stage": ("early" if ck <= 200 else "mid"),
                    "scene_seed": int(scene), "gate_step": int(step),
                    "scene_index": int(si),
                }
                # evaluate and collect rows
                st_rec, rows = _evaluate_state(runner, snap, obs_dict, agents_order,
                                               env_state, meta)
                states_out.append(st_rec)
                rows_out.extend(rows)
            obs_next, r_dict, term, trunc, infos = env.step(a_greedy)
            obs_dict = obs_next
            if all(term.values()) or all(trunc.values()):
                break
    return {"task": [arm, int(sd), int(ck)], "states": states_out, "rows": rows_out}


def _run_task_cached(task):
    """Module-level spawn-pool target: evaluate one (arm, seed, ckpt) task."""
    t0 = time.time()
    res = _worker(task)
    fn = CACHE / f"{task[0]}_s{task[1]}_ep{task[2]:03d}.json"
    fn.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[v81-stage2] {task} states={len(res['states'])} rows={len(res['rows'])} "
          f"sec={time.time()-t0:.1f}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tasks = [(arm, sd, ck) for arm, sd in ARMS for ck in CKPTS]
    todo = []
    for t in tasks:
        fn = CACHE / f"{t[0]}_s{t[1]}_ep{t[2]:03d}.json"
        if fn.exists() and not a.force:
            continue
        todo.append(t)
    print(f"[v81-stage2] tasks={len(tasks)} todo={len(todo)} workers={a.workers}", flush=True)

    if a.workers <= 1:
        for t in todo:
            _run_task_cached(t)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=a.workers) as pool:
            for res in pool.imap_unordered(_run_task_cached, todo):
                pass

    # merge
    all_states, all_rows = [], []
    for arm, sd in ARMS:
        for ck in CKPTS:
            fn = CACHE / f"{arm}_s{sd}_ep{ck:03d}.json"
            if not fn.exists():
                continue
            d = json.loads(fn.read_text(encoding="utf-8"))
            all_states.extend(d["states"])
            all_rows.extend(d["rows"])
    all_states.sort(key=lambda x: x["state_idx"])
    with open(OUT / "stage2_states.jsonl", "w", encoding="utf-8") as f:
        for s in all_states:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    raw = pd.DataFrame(all_rows).sort_values(["state_idx", "teacher"])
    raw.to_csv(OUT / "stage2_teacher_raw.csv", index=False)
    print(f"[v81-stage2] merged states={len(all_states)} rows={len(raw)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
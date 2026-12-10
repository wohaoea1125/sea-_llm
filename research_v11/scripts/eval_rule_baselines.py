#!/usr/bin/env python
"""Evaluate hand-crafted rule policies under the SAME fixed-evaluation protocol
as `evaluate_fixed_checkpoints.py`, so a rule baseline is directly comparable
to a trained checkpoint row by row.

Why this exists
---------------
The paper claim is "the learned policy beats a strong rule baseline", not "it
beats a random one".  `diagnose_mdp_signal.py` already has rule probes, but its
trajectory dimension is only {hover, random} -- spatial planning, which is the
LLM channel that actually carries signal, was never available as a *rule*.
Without a rule that plans the trajectory, "the opponent is too weak" remains a
legitimate reviewer objection.

Arms (scheduling x planning)
----------------------------
    mw_hover              MaxWeight UE, hover                      (historical probe)
    mw_fly_ue             MaxWeight UE, fly toward its own UE
    mw_fly_backlog        MaxWeight UE, fly toward backlog-weighted centroid
    mw_fly_backlog_half   ... at half speed (energy / latency trade)
    nearest_fly_ue        nearest UE, fly toward it
    rr_fly_backlog        round-robin UE, fly to backlog centroid
    rand_fly_backlog      uniform-random UE, fly to backlog centroid
    learned               trained checkpoint (harness equivalence check)

offload and k stay at 0.55 / 13 for every rule arm: the action-surface scans
showed those two dimensions move throughput by < 0.1 %, so letting the rule
also tune them would only add degrees of freedom without adding signal.

Protocol fidelity
-----------------
    scene      <- <run>/protocol_resolved.json  (same keys run_train.py maps)
    reset seed <- base_seed + episode, episode = 1..N   (reset_seed_stride = 1)
    jammer     <- frozen DDQN checkpoint, greedy (evaluate=True)
    metrics    <- identical info keys to the CSV written by the training entry

Usage
-----
  python scripts/eval_rule_baselines.py \
      --config runs/v43_efly_w10_1000_seed0/protocol_resolved.json \
      --jammer-ckpt runs/v23_beta4_sim15_2000_seed0/ckpt/ckpt_ep02000.pt \
      --learned-ckpt runs/v43_efly_w10_1000_seed0/ckpt/ckpt_ep00800.pt \
      --seeds 98000-98047 --out reports/.../rule_baselines.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_mdp_signal import (  # noqa: E402
    build_env, enc_k, enc_offload, enc_ue, load_actor, learned_actions,
)

# policy -> (ue_kind, move_kind, speed_frac, offload, k)
# speed_frac is the fraction of the maximum per-slot displacement df_max
# (= flight_speed * t_fly = 15 m).  df = speed_frac * df_max.
POLICIES = {
    "mw_hover":            ("maxbacklog", "hover",    0.119, 0.55, 13),  # min reachable
    "mw_fly_ue":           ("maxbacklog", "to_ue",    0.880, 0.55, 13),  # max reachable
    "mw_fly_backlog":      ("maxbacklog", "to_cent",  0.880, 0.55, 13),
    "mw_fly_backlog_mid":  ("maxbacklog", "to_cent",  0.450, 0.55, 13),  # ~6.8 m, learned-like
    "mw_fly_backlog_slow": ("maxbacklog", "to_cent",  0.300, 0.55, 13),
    "nearest_fly_ue":      ("nearest",    "to_ue",    0.880, 0.55, 13),
    "rr_fly_backlog":      ("roundrobin", "to_cent",  0.880, 0.55, 13),
    "rand_fly_backlog":    ("random",     "to_cent",  0.880, 0.55, 13),
    "learned":             None,  # handled separately
}


def pick_ues(env, kind: str, rng: np.random.Generator) -> list[int]:
    """Same de-duplicating scheduler as diagnose_mdp_signal, one UE per UAV."""
    if kind == "random":
        return list(rng.permutation(env.M)[: env.N])
    if kind == "maxbacklog":
        return list(np.argsort(-np.asarray(env.task_list, dtype=float))[: env.N])
    if kind == "roundrobin":
        wait = env.step_counter * env.delta_t - env._last_served_t
        return list(np.argsort(-np.asarray(wait, dtype=float))[: env.N])
    if kind == "nearest":
        chosen, out = set(), []
        for i in range(env.N):
            d = np.linalg.norm(env.loc_ue_list - env.uav_positions[i], axis=1)
            for u in np.argsort(d):
                if int(u) not in chosen:
                    chosen.add(int(u))
                    out.append(int(u))
                    break
        return out
    raise ValueError(kind)


def encode_heading(from_xy, to_xy) -> float:
    """Encode the heading toward `to_xy` as the action slot 1.

    The environment decodes tr = (act[1] + 1) / 2 in [0, 1] and then
    theta = tr * 2*pi, so the action carries a *bearing*, not a signed angle.
    """
    dx = float(to_xy[0] - from_xy[0])
    dy = float(to_xy[1] - from_xy[1])
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return -1.0                      # theta = 0, keeps the UAV still
    bearing = float(np.arctan2(dy, dx)) % (2.0 * np.pi)   # [0, 2*pi)
    return float(np.clip(2.0 * (bearing / (2.0 * np.pi)) - 1.0, -1.0, 1.0))


def encode_speed(frac: float) -> float:
    """Encode a displacement fraction as action slot 2.

    The environment uses dr = (tanh(act[2]) + 1) / 2, so act[2] = 0 is HALF
    throttle (not hover) and act[2] = -1 still drifts at 11.9 % of df_max.
    Reproducible range is therefore frac in [0.119, 0.881].
    """
    z = 2.0 * float(np.clip(frac, 0.0, 1.0)) - 1.0
    z = float(np.clip(z, -0.999999, 0.999999))
    return float(np.clip(np.arctanh(z), -1.0, 1.0))


def backlog_centroid(env) -> np.ndarray:
    """Backlog-weighted mean UE position; falls back to the plain mean."""
    w = np.clip(np.asarray(env.task_list, dtype=float), 0.0, None)
    p = np.asarray(env.loc_ue_list, dtype=float)[:, :2]
    if w.sum() <= 1e-12:
        return p.mean(axis=0)
    return (w[:, None] * p).sum(axis=0) / w.sum()


def rule_actions(env, spec, rng) -> dict:
    ue_kind, move_kind, speed_frac, off, k = spec
    uids = pick_ues(env, ue_kind, rng)
    cent = backlog_centroid(env) if move_kind == "to_cent" else None
    a_speed = encode_speed(speed_frac)
    acts = {}
    for i, agent in enumerate(env.agents):
        uid = uids[i % len(uids)]
        if move_kind == "hover":
            a_head = -1.0                        # theta = 0
            a_speed_i = encode_speed(0.119)      # minimum reachable drift
        elif move_kind == "to_ue":
            a_head = encode_heading(env.uav_positions[i], env.loc_ue_list[uid])
            a_speed_i = a_speed
        elif move_kind == "to_cent":
            a_head = encode_heading(env.uav_positions[i], cent)
            a_speed_i = a_speed
        else:
            raise ValueError(move_kind)
        acts[agent] = np.array([enc_ue(env, uid), a_head, a_speed_i,
                                enc_offload(env, off), enc_k(env, k)], dtype=np.float32)
    return acts


def run_episode(cfg, base_seed, episode, policy, max_steps, spec,
                actor=None, beta=0.0, jammer_q=None) -> dict:
    reset_seed = int(base_seed) + int(episode)      # reset_seed_stride = 1
    env = build_env(cfg, int(base_seed), max_steps)
    obs = env.reset(seed=reset_seed)
    if isinstance(obs, tuple):
        obs = obs[0]
    rng = np.random.default_rng(reset_seed * 1000 + 7)

    tp, sim, los, fly, comp, rsec, ssr, bk = [], [], [], [], [], [], [], []
    d_ue, d_jam, sinr_b, jloss = [], [], [], []
    info = {}
    done = False
    while not done:
        if env.enable_adversary and jammer_q is not None:
            idx, _ = jammer_q.select_action(env.get_jammer_state(),
                                            env.get_jammer_macro_plan(), evaluate=True)
            env.set_jammer_exec_action(jammer_q.action_to_env(
                idx, env.v_adv * env.delta_t, env.p_jammer_max))
        if policy == "learned":
            acts = learned_actions(env, obs, actor, beta)
        else:
            acts = rule_actions(env, spec, rng)
        obs, rew, term, trunc, infos = env.step(acts)
        info = next(iter(infos.values()))
        tp.append(float(info.get("step_total_throughput", 0.0)))
        sim.append(float(info.get("step_avg_similarity", 0.0)))
        los.append(float(info.get("step_los_ratio_b", 0.0)))
        fly.append(float(info.get("step_total_flight_energy", 0.0)))
        comp.append(float(info.get("step_total_compute_energy", 0.0)))
        rsec.append(float(info.get("step_total_rsec_bps_diag", 0.0)))
        ssr.append(float(info.get("step_total_ssr_suts_per_s", 0.0)))
        bk.append(float(info.get("step_backlog_after_service_bits", 0.0)))
        d_ue.append(float(info.get("step_avg_d_ue_uav_m", 0.0)))
        d_jam.append(float(info.get("step_avg_d_jam_uav_m", 0.0)))
        sinr_b.append(float(info.get("step_avg_sinr_b_db", 0.0)))
        jloss.append(float(info.get("step_avg_jloss_db", 0.0)))
        done = bool(term.get(env.possible_agents[0], False)
                    or trunc.get(env.possible_agents[0], False))

    thr = float(np.sum(tp)) / 1e6
    efly = float(np.sum(fly))
    ecomp = float(np.sum(comp))
    return {
        "policy": policy,
        "episode": int(episode),
        "reset_seed": reset_seed,
        "soj": float(info.get("episode_mean_completed_task_sojourn_s", 0.0)),
        "p50": float(info.get("episode_sojourn_p50_s", 0.0)),
        "p95": float(info.get("episode_sojourn_p95_s", 0.0)),
        "p99": float(info.get("episode_sojourn_p99_s", 0.0)),
        "mx": float(info.get("episode_sojourn_max_s", 0.0)),
        "le3": float(info.get("episode_sojourn_frac_le_3s", 0.0)),
        "thr": thr,
        "compl": float(info.get("episode_task_completion_fraction", 0.0)),
        "sim": float(np.mean(sim)),
        "los": float(np.mean(los)),
        "rsec": float(np.mean(rsec)) / 1e6,
        "ssr": float(np.mean(ssr)) / 1e6,
        "backlog": bk[-1] / 1e6 if bk else 0.0,
        "efly": efly,
        "ecomp": ecomp,
        "j_per_mb_flight": efly / max(thr, 1e-9),
        "j_per_mb_total": (efly + ecomp) / max(thr, 1e-9),
        # 几何 / 链路诊断：用来解释"为什么 p95 变差而 SSR 变好"
        "d_ue": float(np.mean(d_ue)) if d_ue else 0.0,
        "d_jam": float(np.mean(d_jam)) if d_jam else 0.0,
        "sinr_b": float(np.mean(sinr_b)) if sinr_b else 0.0,
        "jam_loss": float(np.mean(jloss)) if jloss else 0.0,
    }


def load_jammer(cfg, seed, max_steps, ckpt: Path):
    import torch
    from jammer_ddqn import JammerDDQNAgent, JammerDDQNConfig, JammerActionConfig

    probe = build_env(cfg, seed, max_steps)
    q = JammerDDQNAgent(
        JammerDDQNConfig(state_dim=probe.get_jammer_state_dim(),
                         use_llm_in_state=False, llm_prior_beta=0.0, seed=seed),
        JammerActionConfig(num_channels=probe.N))
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    q.q_net.load_state_dict(payload["jammer_q"], strict=True)
    q.q_net.eval()
    return q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path,
                    default=ROOT / "runs/v43_efly_w10_1000_seed0/protocol_resolved.json")
    ap.add_argument("--jammer-ckpt", type=Path,
                    default=ROOT / "runs/v23_beta4_sim15_2000_seed0/ckpt/ckpt_ep02000.pt")
    ap.add_argument("--learned-ckpt", type=Path,
                    default=ROOT / "runs/v43_efly_w10_1000_seed0/ckpt/ckpt_ep00800.pt")
    ap.add_argument("--seeds", type=str, default="98000-98047",
                    help="base eval seed; episode k uses reset_seed = base + k")
    ap.add_argument("--episodes", type=int, default=0,
                    help="number of episodes; 0 = len(seed range)")
    ap.add_argument("--policies", type=str, default=",".join(POLICIES))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "reports/rule_baselines.csv")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    max_steps = int(cfg["scene"]["max_episode_steps"])
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    base_seed = seeds[0]
    episodes = args.episodes or len(seeds)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    unknown = [p for p in policies if p not in POLICIES]
    if unknown:
        sys.exit(f"[ERR] unknown policy {unknown}; known: {list(POLICIES)}")

    actor = beta = None
    if "learned" in policies:
        if not args.learned_ckpt.is_file():
            sys.exit(f"[ERR] missing learned ckpt {args.learned_ckpt}")
        actor, beta, _ = load_actor(args.learned_ckpt)
    jammer_q = load_jammer(cfg, base_seed, max_steps, args.jammer_ckpt)

    rows, total, n = [], len(policies) * episodes, 0
    for policy in policies:
        spec = POLICIES[policy]
        for ep in range(1, episodes + 1):
            n += 1
            rows.append(run_episode(cfg, base_seed, ep, policy, max_steps, spec,
                                    actor=actor, beta=beta or 0.0, jammer_q=jammer_q))
            if n % 8 == 0 or n == total:
                r = rows[-1]
                print(f"[{n}/{total}] {policy:22s} ep{ep:<3d} soj={r['soj']:.4f} "
                      f"p95={r['p95']:.3f} thr={r['thr']:.1f} "
                      f"J/Mb={r['j_per_mb_total']:.1f}", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_path = args.out.with_name(args.out.stem + "_per_episode.csv")
    df.to_csv(rows_path, index=False)

    agg_cols = ["soj", "p50", "p95", "p99", "le3", "thr", "compl", "sim", "los",
                "rsec", "ssr", "backlog", "efly", "j_per_mb_total",
                "d_ue", "d_jam", "sinr_b", "jam_loss"]
    agg = df.groupby("policy")[agg_cols].agg(["mean", "sem"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n"] = df.groupby("policy").size().values
    agg = agg[["policy", "n"] + [f"{c}_{s}" for c in agg_cols for s in ("mean", "sem")]]
    agg.to_csv(args.out, index=False)

    print(f"\n[written] {args.out}\n[written] {rows_path}")
    show = agg[["policy", "n", "soj_mean", "soj_sem", "p95_mean", "le3_mean",
                "thr_mean", "los_mean", "j_per_mb_total_mean"]]
    print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

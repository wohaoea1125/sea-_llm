"""Measure how much of the reward is actually controllable by the policy.

Motivation
----------
Every training arm from v11 to v32 shows a flat reward curve (+0.3 % over
1000 episodes).  Two very different explanations fit that observation:

  (A) the optimiser is broken  -> fix PPO (lr, batch, normalisation, ...)
  (B) the reward is insensitive to the action -> no optimiser can help.

This script separates them without any training.  It freezes the scene (paired
seeds) and the jammer, then drives the environment with policies that differ as
much as the action space allows -- uniform random UE, MaxWeight UE, round-robin
UE, all-local, all-edge, hover vs. fly.  If the reward spread across these is
small compared with the seed-to-seed spread, the reward carries almost no
policy signal and (B) holds.

Outputs
-------
runs/mdp_signal/{out}.csv          one row per (policy, seed)
runs/mdp_signal/{out}_summary.csv  mean / std / spread per policy
stdout                             reward spread vs noise, per-term separation
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_noLLM import MultiUAVEnv  # noqa: E402

DEADLINES = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def build_env(cfg: dict, seed: int, max_steps: int) -> MultiUAVEnv:
    scene = cfg["scene"]
    reward = dict(cfg["reward"])
    reward["REWARD_VERSION"] = int(reward.pop("reward_version", 4))
    return MultiUAVEnv(
        num_uavs=scene["num_uavs"],
        num_users=scene["num_users"],
        map_size=scene["map_size_m"],
        max_steps=max_steps,
        bandwidth_per_uav_mhz=scene["bandwidth_per_uav_mhz"],
        p_uplink_w=scene["uplink_power_w"],
        noise_power_w=scene["noise_power_w"],
        coastline_y_ratio=scene["coastline_y_ratio"],
        freq_hz=scene["carrier_frequency_hz"],
        k_factor=scene["rician_k_factor"],
        epsilon_r=scene["dielectric_constant"],
        ground_shadowing_sigma_db=scene["ground_shadowing_sigma_db"],
        v_adv=scene["jammer_max_speed_mps"],
        enable_adversary=bool(scene.get("enable_adversary", True)),
        seed=int(seed),
        reward_weights=reward,
        offload_range_min=scene["offload_range_min"],
        offload_range_max=scene["offload_range_max"],
        k_range_min=scene["semantic_k_min"],
        k_range_max=scene["semantic_k_max"],
        eve_zone_mode=scene.get("eve_zone_mode", "coastal_land"),
        eve_jam_gain_db=scene.get("eve_jam_gain_db", 0.0),
    )


def enc_offload(env, v):
    return 2.0 * (float(v) - env.offload_range_min) / max(
        env.offload_range_max - env.offload_range_min, 1e-9) - 1.0


def enc_k(env, v):
    return 2.0 * (float(v) - env.k_range_min) / max(
        env.k_range_max - env.k_range_min, 1e-9) - 1.0


def enc_ue(env, uid):
    return 2.0 * float(uid) / max(env.M - 1, 1) - 1.0


def pick_ues(env, kind: str, rng: np.random.Generator) -> list[int]:
    if kind == "random":
        return list(rng.permutation(env.M)[: env.N])
    if kind == "maxbacklog":
        return list(np.argsort(-np.asarray(env.task_list, dtype=float))[: env.N])
    if kind == "roundrobin":
        wait = env.step_counter * env.delta_t - env._last_served_t
        return list(np.argsort(-np.asarray(wait, dtype=float))[: env.N])
    if kind == "nearest":
        # per-agent nearest unserved-anywhere UE, then de-dup greedily
        chosen, out = set(), []
        for i in range(env.N):
            d = np.linalg.norm(env.loc_ue_list - env.uav_positions[i], axis=1)
            order = np.argsort(d)
            for u in order:
                if int(u) not in chosen:
                    chosen.add(int(u)); out.append(int(u)); break
        return out
    raise ValueError(kind)


def build_actions(env, policy: str, rng, obs=None, actor=None, beta=0.0) -> dict:
    """Return the raw action dict for one slot."""
    ue_kind, off, k, move = {
        "full_random":       ("random",     None,  None, "random"),
        "rand_ue_hover":     ("random",     0.55,  13,   "hover"),
        "rand_ue_fly":       ("random",     0.55,  13,   "random"),
        "maxbacklog_hover":  ("maxbacklog", 0.55,  13,   "hover"),
        "maxbacklog_fly":    ("maxbacklog", 0.55,  13,   "random"),
        "roundrobin_hover":  ("roundrobin", 0.55,  13,   "hover"),
        "nearest_hover":     ("nearest",    0.55,  13,   "hover"),
        "alledge_hover":     ("maxbacklog", 1.00,  13,   "hover"),
        "alllocal_hover":    ("maxbacklog", 0.00,  13,   "hover"),
        "k1_hover":          ("maxbacklog", 0.55,  1,    "hover"),
        "k20_hover":         ("maxbacklog", 0.55,  20,   "hover"),
        "learned":           ("learned",    None,  None, "learned"),
    }[policy]

    if ue_kind == "learned":
        return learned_actions(env, obs, actor, beta)
    uids = pick_ues(env, ue_kind, rng)
    acts = {}
    for i, agent in enumerate(env.agents):
        uid = uids[i % len(uids)]
        if policy == "full_random":
            acts[agent] = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            acts[agent][0] = enc_ue(env, uid)
            continue
        if move == "random":
            tr = float(rng.uniform(-1.0, 1.0)); dr = float(rng.uniform(-1.0, 1.0))
        else:
            tr, dr = 0.0, -1.0  # dr=-1 -> tanh -> 0 displacement
        acts[agent] = np.array([enc_ue(env, uid), tr, dr,
                                enc_offload(env, off), enc_k(env, k)], dtype=np.float32)
    return acts


def load_actor(ckpt_path: Path):
    import torch
    from train_mappo_sea_noLLM import Actor

    ck = torch.load(str(ckpt_path), map_location="cpu")
    saved = ck["args"]
    ns = type("NS", (), {})()
    for k, v in (saved.items() if isinstance(saved, dict) else vars(saved).items()):
        setattr(ns, k, v)
    actor = Actor(ns)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor, float(getattr(ns, "queue_bias_beta", 0.0)), int(ns.max_episode_steps)


def learned_actions(env, obs, actor, beta):
    """Reproduce exactly the evaluation-time policy of a trained checkpoint.

    Same path as PPO_agent.choose_action(evaluate=True): act on
    argmax( softmax(user_head) * (0.1 + queue)^beta * de-dup mask ), and take
    tanh() of the continuous mean.
    """
    import torch

    num_users = len(env.task_list)
    task_offset = 3 * env.N + 2 * num_users
    q_ref = 0.3 * float(env.T)
    selected = set()
    acts = {}
    for agent in env.agents:
        mask = np.ones(num_users, dtype=np.float32)
        for u in selected:
            mask[u] = 0.0
        o = np.asarray(obs[agent], dtype=np.float32)
        with torch.no_grad():
            up, am, _ = actor(torch.tensor(
                np.concatenate([o, mask]), dtype=torch.float32).unsqueeze(0))
        p = up.numpy()[0].astype(np.float64)
        if beta > 0.0:
            q = np.clip(o[task_offset:task_offset + num_users].astype(np.float64), 0.0, None)
            p = p * np.power(0.1 + q * q_ref, beta)
        p = p * mask
        p = p / max(p.sum(), 1e-12)
        uid = int(np.argmax(p))
        selected.add(uid)
        ca = np.tanh(am.numpy()[0]).astype(np.float32)
        acts[agent] = np.array([enc_ue(env, uid), ca[0], ca[1], ca[2], ca[3]],
                               dtype=np.float32)
    return acts


def run_episode(cfg, seed, policy, max_steps, jam_power=0.6, jam_rotate=True,
                actor=None, beta=0.0, jammer_q=None):
    env = build_env(cfg, seed, max_steps)
    obs = env.reset(seed=seed)
    if isinstance(obs, tuple):
        obs = obs[0]
    rng = np.random.default_rng(seed * 1000 + 7)

    rew_sum, n_ag = 0.0, 0
    terms = {k: [] for k in ("security_reward", "throughput_reward", "semantic_penalty",
                             "k_high_penalty", "battery_penalty", "delay_reward")}
    tp, dly, ssr, sim, eng, flight, small, dup = [], [], [], [], [], [], [], []
    ttc = []
    last_info = {}
    done = False
    while not done:
        if env.enable_adversary and jammer_q is not None:
            idx, _ = jammer_q.select_action(env.get_jammer_state(),
                                            env.get_jammer_macro_plan(), evaluate=True)
            env.set_jammer_exec_action(jammer_q.action_to_env(
                idx, env.v_adv * env.delta_t, env.p_jammer_max))
        elif env.enable_adversary:
            env.set_jammer_exec_action({
                "angle": 0.0, "move_distance": 0.0, "power": jam_power * env.p_jammer_max,
                "distance_ratio": 0.0, "power_ratio": jam_power,
                "target_channel": (env.step_counter % max(env.N, 1)) if jam_rotate else 0,
            })
        acts = build_actions(env, policy, rng, obs, actor, beta)
        obs, rew, term, trunc, infos = env.step(acts)
        vals = [float(v) for v in rew.values()]
        if vals:
            rew_sum += float(np.mean(vals)); n_ag += 1
        last_info = next(iter(infos.values()))
        for k in terms:
            terms[k].append(float(np.mean([v.get(k, 0.0) for v in infos.values()])))
        tp.append(float(last_info.get("step_total_throughput", 0.0)))
        dly.append(float(last_info.get("step_avg_delay", 0.0)))
        ssr.append(float(last_info.get("step_total_ssr_suts_per_s", 0.0)))
        sim.append(float(last_info.get("step_avg_similarity", 0.0)))
        flight.append(float(last_info.get("step_total_flight_energy", 0.0)))
        eng.append(float(last_info.get("step_total_flight_energy", 0.0))
                   + float(last_info.get("step_total_compute_energy", 0.0)))
        ttc.append(float(last_info.get("step_task_time_cost_s", 0.0)))
        small.append(float(last_info.get("small_task_ratio", 0.0)))
        dup.append(float(last_info.get("duplicate_ratio", 0.0)))
        done = bool(term.get(env.possible_agents[0], False)
                    or trunc.get(env.possible_agents[0], False))

    soj = np.asarray(getattr(env, "_completed_sojourns", []), dtype=float)
    n_arrived = int(getattr(env, "_episode_tasks_arrived", 0)) or (env.M * env.step_counter)
    row = {
        "seed": int(seed), "policy": policy,
        "episode_reward": rew_sum * env.N,
        "reward_per_agent_step": rew_sum / max(n_ag, 1),
        "throughput_mb": float(np.sum(tp)) / 1e6,
        "arrived_mb": float(np.sum(getattr(env, "_episode_arrived_bits", [0.0]))) / 1e6
        if hasattr(env, "_episode_arrived_bits") else float("nan"),
        "sojourn_s": float(last_info.get("episode_mean_completed_task_sojourn_s", 0.0)),
        "sojourn_p50": float(np.percentile(soj, 50)) if soj.size else float("nan"),
        "completion_frac": float(last_info.get("episode_task_completion_fraction", 0.0)),
        "avg_delay_s": float(np.mean(dly)),
        "task_time_cost_s": float(np.mean(ttc)),
        "ssr_msuts": float(np.mean(ssr)) / 1e6,
        "similarity": float(np.mean(sim)),
        "energy_j": float(np.sum(eng)),
        "flight_energy_j": float(np.sum(flight)),
        "small_task_ratio": float(np.mean(small)),
        "duplicate_ratio": float(np.mean(dup)),
    }
    for d in DEADLINES:
        row[f"ontime_{d:g}"] = float((soj <= d).sum()) / max(n_arrived, 1)
    for k, v in terms.items():
        row[k] = float(np.mean(v)) if v else 0.0
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "v32_llm_klo12.json")
    ap.add_argument("--seeds", type=str, default="91000-91019")
    ap.add_argument("--policies", type=str, default=",".join([
        "full_random", "rand_ue_hover", "maxbacklog_hover", "maxbacklog_fly",
        "roundrobin_hover", "nearest_hover", "alledge_hover", "alllocal_hover",
        "k1_hover", "k20_hover"]))
    ap.add_argument("--jam-power", type=float, default=0.6)
    ap.add_argument("--jammer-ckpt", type=Path, default=None,
                    help="Frozen DDQN checkpoint; overrides the fixed-power jammer")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--learned-ckpt", type=Path, default=None,
                    help="checkpoint whose eval-time policy is added as the 'learned' arm")
    ap.add_argument("--out", type=str, default="mdp_signal")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    max_steps = args.max_steps or int(cfg["scene"]["max_episode_steps"])
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]

    actor = beta = None
    if args.learned_ckpt is not None:
        actor, beta, _ = load_actor(args.learned_ckpt)
        if "learned" not in policies:
            policies.append("learned")

    jammer_q = None
    if args.jammer_ckpt is not None:
        import torch
        from jammer_ddqn import JammerDDQNAgent, JammerDDQNConfig, JammerActionConfig
        probe_env = build_env(cfg, seeds[0], max_steps)
        jammer_q = JammerDDQNAgent(
            JammerDDQNConfig(state_dim=probe_env.get_jammer_state_dim(),
                             use_llm_in_state=False, llm_prior_beta=0.0, seed=seeds[0]),
            JammerActionConfig(num_channels=probe_env.N))
        payload = torch.load(args.jammer_ckpt, map_location="cpu", weights_only=False)
        jammer_q.q_net.load_state_dict(payload["jammer_q"], strict=True)
        jammer_q.q_net.eval()

    rows = []
    total = len(policies) * len(seeds)
    n = 0
    for policy in policies:
        for seed in seeds:
            n += 1
            rows.append(run_episode(cfg, seed, policy, max_steps,
                                    jam_power=args.jam_power,
                                    actor=actor, beta=beta or 0.0, jammer_q=jammer_q))
            if n % 10 == 0 or n == total:
                r = rows[-1]
                print(f"[{n}/{total}] {policy:18s} seed={seed} "
                      f"R={r['episode_reward']:.2f} thr={r['throughput_mb']:.1f} "
                      f"soj={r['sojourn_s']:.3f}", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    out = ROOT / "runs" / args.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_episode.csv", index=False)

    keys = ["episode_reward", "reward_per_agent_step", "throughput_mb", "sojourn_s",
            "sojourn_p50", "completion_frac", "avg_delay_s", "ssr_msuts", "similarity",
            "energy_j", "ontime_2", "ontime_4", "security_reward", "throughput_reward",
            "semantic_penalty", "k_high_penalty", "small_task_ratio", "duplicate_ratio"]
    summ = df.groupby("policy")[keys].agg(["mean", "std"]).round(4)
    summ.to_csv(out / "summary.csv")

    pd.set_option("display.width", 240)
    print("\n=== per-policy means (paired seeds) ===")
    print(df.groupby("policy")[keys].mean().round(4).to_string())

    print("\n=== controllable signal vs. seed noise ===")
    key = "episode_reward"
    mean_r = df.groupby("policy")[key].mean()
    spread = float(mean_r.max() - mean_r.min())
    noise = float(df.groupby("policy")[key].std().fillna(0.0).mean())
    best, worst = mean_r.idxmax(), mean_r.idxmin()
    print(f"  best  policy {best:18s} R = {mean_r[best]:.2f}")
    print(f"  worst policy {worst:18s} R = {mean_r[worst]:.2f}")
    print(f"  policy spread  = {spread:.2f}   ({100*spread/abs(mean_r[worst]):.2f}% of worst)")
    print(f"  seed noise std = {noise:.2f}")
    print(f"  signal / noise = {spread/noise:.3f}" if noise > 0 else
          "  signal / noise = unavailable (one seed per policy)")
    if spread > 0 and noise > 0:
        print(f"  episodes per arm needed to resolve the whole spread at SNR 2: "
              f"{int(2*(2*noise/spread)**2)+1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

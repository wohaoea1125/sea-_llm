"""Zero-training action-response surface for the UAV service/offload decision.

Why this exists
---------------
Fifteen training arms produced "one objective up, another down".  The root-cause
analysis on 2026-12-04 showed the environment's processed volume is capped by
compute constants (pl and pe both saturate), and that throughput and service
delay are two faces of the same mechanism.  Before paying for another 2000-episode
run we need the *shape* of the objective, not another weight sweep.

This script freezes the policy and forces the two semantic/offload coordinates
directly, then measures what the physics actually does:

    offload in {0.30, 0.45, 0.5625, 0.70, 0.85}  x  k in {1, 6, 11, 16, 20}

UE selection is a deterministic rule (each UAV takes the i-th largest task), so
every cell sees the same schedule workload; only offload and k move.  No learning,
no gradient, no checkpoints.  Jammer power is zero by default (SSR column then
reads as the no-jam ceiling), pass --enable-jammer to include it.

Outputs
-------
runs/action_surface_scan/surface.csv   one row per (scene, offload, k)
runs/action_surface_scan/*.png         throughput / delay / sojourn / completion maps
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_noLLM import MultiUAVEnv  # noqa: E402

# Candidate task deadlines (s).  The old reward used 0.30 s while the measured
# FIFO sojourn median is 5-9 s, so the gate never left saturation.  These are
# scored against the real distribution to pick a point with usable gradient.
DEADLINES = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def build_env(cfg: dict, seed: int, enable_jammer: bool, max_steps: int) -> MultiUAVEnv:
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
        enable_adversary=enable_jammer,
        seed=int(seed),
        reward_weights=reward,
        offload_range_min=scene["offload_range_min"],
        offload_range_max=scene["offload_range_max"],
        k_range_min=scene["semantic_k_min"],
        k_range_max=scene["semantic_k_max"],
        eve_zone_mode=scene.get("eve_zone_mode", "coastal_land"),
        eve_jam_gain_db=scene.get("eve_jam_gain_db", 0.0),
    )


def make_actions(env: MultiUAVEnv, offload: float, k: int) -> dict:
    """Deterministic UE schedule + forced offload/k, expressed in raw action space."""
    m = env.M
    # Workload-aware but policy-free: hand the i-th largest current task to UAV i.
    order = list(np.argsort(-np.asarray(env.task_list, dtype=float))[: env.N])
    off = float(np.clip(offload, env.offload_range_min, env.offload_range_max))
    kk = int(np.clip(k, env.k_range_min, env.k_range_max))
    a_off = 2.0 * (off - env.offload_range_min) / max(env.offload_range_max - env.offload_range_min, 1e-9) - 1.0
    a_k = 2.0 * (kk - env.k_range_min) / max(env.k_range_max - env.k_range_min, 1e-9) - 1.0
    actions = {}
    for i, agent in enumerate(env.agents):
        uid = order[i % len(order)]
        a_ue = 2.0 * uid / max(m - 1, 1) - 1.0
        actions[agent] = np.array([a_ue, 0.0, 0.0, a_off, a_k], dtype=np.float32)
    return actions


def run_episode(cfg: dict, seed: int, offload: float, k: int, enable_jammer: bool,
                max_steps: int) -> dict:
    env = build_env(cfg, seed, enable_jammer, max_steps)
    obs = env.reset(seed=seed)
    tp, dly, ssr, sim, eng = [], [], [], [], []

    def absorb(info: dict):
        dly.append(float(info.get("step_avg_delay", 0.0)))
        tp.append(float(info.get("step_total_throughput", 0.0)))
        ssr.append(float(info.get("step_total_ssr_suts_per_s", 0.0)))
        sim.append(float(info.get("similarity", 0.0)))
        eng.append(float(info.get("total_energy", 0.0)))

    done = False
    last_info = {}
    while not done:
        actions = make_actions(env, offload, k)
        obs, rew, term, trunc, infos = env.step(actions)
        last_info = next(iter(infos.values()))
        absorb(last_info)
        done = bool(term.get(env.possible_agents[0], False)
                    or trunc.get(env.possible_agents[0], False))

    arrived_mb = float(np.sum(env._episode_arrived_bits)) / 1e6 if hasattr(env, "_episode_arrived_bits") else float("nan")
    throughput_mb = float(np.sum(tp)) / 1e6
    soj = np.asarray(getattr(env, "_completed_sojourns", []), dtype=float)
    # Denominator for on-time delivery is every arrived task, so tasks that never
    # finish count as missed -- otherwise the metric improves by simply dropping
    # the hard tasks.
    n_arrived = int(getattr(env, "_episode_tasks_arrived", 0)) or (env.M * env.step_counter)
    row = {
        "seed": int(seed),
        "offload": float(offload),
        "k": int(k),
        "throughput_mb": throughput_mb,
        "arrived_mb": arrived_mb,
        "avg_delay_s": float(np.mean(dly)),
        "ssr_msuts": float(np.mean(ssr)) / 1e6,
        "similarity": float(np.mean(sim)),
        "energy_j": float(np.sum(eng)),
        "completion_frac": float(last_info.get("episode_task_completion_fraction", 0.0)),
        "sojourn_s": float(last_info.get("episode_mean_completed_task_sojourn_s", 0.0)),
        "sojourn_p50": float(np.percentile(soj, 50)) if soj.size else float("nan"),
        "sojourn_p90": float(np.percentile(soj, 90)) if soj.size else float("nan"),
        "unfinished": int(last_info.get("episode_unfinished_tasks", 0)),
        "n_completed": int(soj.size),
        "n_arrived": int(n_arrived),
    }
    for d in DEADLINES:
        row[f"ontime_{d:g}"] = float((soj <= d).sum()) / max(n_arrived, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "main.yaml")
    ap.add_argument("--seeds", type=str, default="80000-80019")
    ap.add_argument("--offloads", type=str, default="0.30,0.45,0.5625,0.70,0.85")
    ap.add_argument("--ks", type=str, default="1,6,11,16,20")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = use config value")
    ap.add_argument("--enable-jammer", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "action_surface_scan")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    max_steps = args.max_steps or int(cfg["scene"]["max_episode_steps"])
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    offloads = [float(x) for x in args.offloads.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(seeds) * len(offloads) * len(ks)
    n = 0
    for off in offloads:
        for k in ks:
            for seed in seeds:
                n += 1
                row = run_episode(cfg, seed, off, k, args.enable_jammer, max_steps)
                rows.append(row)
                if n % 10 == 0 or n == total:
                    print(f"[{n}/{total}] off={off:.4f} k={k} seed={seed} "
                          f"tp={row['throughput_mb']:.2f}Mb delay={row['avg_delay_s']:.4f}s",
                          flush=True)

    csv_path = args.out / "surface.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    # Aggregated view: mean over seeds per (offload, k).
    import pandas as pd
    df = pd.DataFrame(rows)
    agg = df.groupby(["offload", "k"]).agg(
        tp=("throughput_mb", "mean"), delay=("avg_delay_s", "mean"),
        sojourn=("sojourn_s", "mean"), comp=("completion_frac", "mean"),
        unfin=("unfinished", "mean"), sim=("similarity", "mean"),
        ssr=("ssr_msuts", "mean"), e=("energy_j", "mean"),
    ).reset_index()
    agg.to_csv(args.out / "surface_agg.csv", index=False)
    for metric, fmt in [("tp", "{:.3f}"), ("delay", "{:.4f}"), ("sojourn", "{:.3f}"),
                        ("comp", "{:.4f}"), ("unfin", "{:.1f}"), ("sim", "{:.4f}"),
                        ("ssr", "{:.4f}")]:
        print(f"\n=== {metric} (rows=offload, cols=k) ===")
        piv = agg.pivot(index="offload", columns="k", values=metric)
        print(piv.to_string(float_format=lambda v: fmt.format(v)))

    best = agg.loc[agg["tp"].idxmax()]
    print(f"\nTHROUGHPUT-OPT argmax: offload={best['offload']:.4f} k={int(best['k'])} "
          f"tp={best['tp']:.3f}Mb delay={best['delay']:.4f}s sojourn={best['sojourn']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

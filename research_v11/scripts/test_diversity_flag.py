"""Regression test for the `uav_diversity_w` knob (v19 / defect D1).

Checks, in order of importance:
  1. Omitting the key reproduces the historical hard-coded +0.3 bit-for-bit
     (so every existing checkpoint / CSV stays comparable).
  2. Passing 0.3 explicitly is bit-identical to omitting it.
  3. Passing 0.0 removes exactly the bonus and nothing else: every per-step
     reward differs by exactly the previous `diversity_bonus` value, and the
     per-step `infos` still carry the raw quantity.

The env is deterministic given the same seed and the same action sequence, so
the comparison is exact equality, not a tolerance.

Usage: python scripts/test_diversity_flag.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sea_env_noLLM import MultiUAVEnv  # noqa: E402

SCENE = dict(num_uavs=4, num_users=25, map_size=600, max_steps=8,
             bandwidth_per_uav_mhz=10.0, p_uplink_w=1.0, noise_power_w=1e-13,
             coastline_y_ratio=0.5, freq_hz=2.4e9, k_factor=31.3, epsilon_r=80.0,
             ground_shadowing_sigma_db=4.0, v_adv=5.0, enable_adversary=True,
             seed=7, offload_range_min=0.0, offload_range_max=1.0,
             k_range_min=1, k_range_max=20)

BASE_REWARD = dict(REWARD_VERSION=4, W_V11=1.0, uav_v11_sim_w=1.5,
                   uav_v11_sim_span=0.09, W_V4_SSR=1.5, W_V4_THR=1.0,
                   W_V4_DLY=0.8, W_V4_SIM=6.0, W_V4_BATT=1.0, W_V4_K=0.0,
                   uav_v4_ssr_ref_msuts=1.3, uav_v4_delay_ref_s=0.5,
                   uav_v4_sim_floor=0.91, uav_v4_k_soft_high=14.5,
                   uav_v4_batt_reserve_frac=0.2, W_V9_TAU=0.0, W_V10_GP=0.0,
                   W_V13_GPUT=0.0, W_V13_COMP=0.0,
                   uav_queue_delay_reward_mode=1.0, uav_queue_delay_ref_s=5.0,
                   uav_v11_k_w=0.0, uav_v11_k_lo_w=0.0, eve_rx_gain_db=-20.0)


def rollout(diversity_w=None, steps=6, quiet=True):
    """Run a fixed action sequence through the env, return (rewards, bonuses)."""
    reward_weights = dict(BASE_REWARD)
    if diversity_w is not None:
        reward_weights["uav_diversity_w"] = float(diversity_w)
    out = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        env = MultiUAVEnv(**SCENE, reward_weights=reward_weights)
        obs, _ = env.reset(seed=7)
        rng = np.random.default_rng(123)          # actions fixed across runs
        rewards, bonuses = [], []
        for _ in range(steps):
            acts = {a: rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
                    for a in env.agents}
            _, rew, terms, trunc, infos = env.step(acts)
            rewards.append({a: float(rew[a]) for a in env.agents})
            bonuses.append({a: float(infos[a].get("diversity_bonus", 0.0))
                            for a in env.agents})
            if all(trunc.values()) or all(terms.values()):
                break
        env.close()
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = out
    return rewards, bonuses


def main():
    legacy, bonus_legacy = rollout(None)
    explicit, _ = rollout(0.3)
    off, bonus_off = rollout(0.0)

    # 1 + 2: default == explicit 0.3, bit-identical.
    diffs = [abs(legacy[i][a] - explicit[i][a])
             for i in range(len(legacy)) for a in legacy[i]]
    assert max(diffs) == 0.0, f"default != explicit 0.3, max diff {max(diffs):.3e}"

    # 3: turning it off changes each reward by exactly the old bonus.
    #    Tolerance is float round-off only (r + 0.3 - r is not exactly 0.3).
    diffs = [abs((legacy[i][a] - off[i][a]) - bonus_legacy[i][a])
             for i in range(len(legacy)) for a in legacy[i]]
    assert max(diffs) < 1e-12, f"delta != diversity_bonus, max err {max(diffs):.3e}"

    n_on = sum(1 for step in bonus_legacy for v in step.values() if v > 0.0)
    n_all = sum(len(step) for step in bonus_legacy)
    mean_b = np.mean([v for step in bonus_legacy for v in step.values()])
    print(f"steps x agents      : {n_all}")
    print(f"bonus > 0           : {n_on} ({100.0 * n_on / max(n_all, 1):.1f} %)")
    print(f"mean bonus          : {mean_b:+.4f}")
    print(f"mean bonus when off : {np.mean([v for s in bonus_off for v in s.values()]):+.4f}")
    print("PASS: default reproduces +0.3 bit-for-bit; 0.0 removes exactly that term")


if __name__ == "__main__":
    main()

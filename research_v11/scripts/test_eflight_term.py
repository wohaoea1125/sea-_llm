"""Regression + calibration test for the v20 flight-energy term (`W_V4_EFLIGHT`).

Checks:
  1. W_V4_EFLIGHT=0.0 (and the key absent) leaves every reward bit-identical.
  2. With W_V4_EFLIGHT=W the reward drops by exactly
         W * clip(E_fly / (0.5*m*v_max^2), 0, 1)
     per agent-step, using the E_fly the env itself reported in `infos`.
  3. Prints the operating magnitude of the term next to the other reward
     components, so the weight can be chosen against a measured range instead of
     guessed (the k-penalty ate 92 % of its nominal range because nobody did).

Usage: python scripts/test_eflight_term.py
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
                   uav_v11_k_w=0.0, uav_v11_k_lo_w=0.0, eve_rx_gain_db=-20.0,
                   uav_diversity_w=0.0)

W = 0.5
E_MAX = 0.5 * 8.5 * 15.0 ** 2          # 956.25 J, physical maximum per slot


def rollout(e_weight=None, steps=8, quiet=True):
    rw = dict(BASE_REWARD)
    if e_weight is not None:
        rw["W_V4_EFLIGHT"] = float(e_weight)
    out = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        env = MultiUAVEnv(**SCENE, reward_weights=rw)
        env.reset(seed=7)
        rng = np.random.default_rng(123)
        rewards, ef, comps = [], [], []
        for _ in range(steps):
            acts = {a: rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
                    for a in env.agents}
            _, rew, terms, trunc, infos = env.step(acts)
            rewards.append({a: float(rew[a]) for a in env.agents})
            ef.append({a: float(infos[a].get("flight_energy", 0.0)) for a in env.agents})
            comps.append({k: float(v) for k, v in infos[env.agents[0]].items()
                          if k.endswith(("_reward", "_penalty"))})
            if all(trunc.values()) or all(terms.values()):
                break
        env.close()
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = out
    return rewards, ef, comps


def main():
    base, ef, comps = rollout(None)
    off, _, _ = rollout(0.0)
    on, _, _ = rollout(W)

    d1 = [abs(base[i][a] - off[i][a]) for i in range(len(base)) for a in base[i]]
    assert max(d1) == 0.0, f"absent vs 0.0 differ, max {max(d1):.2e}"

    err = []
    for i in range(len(base)):
        for a in base[i]:
            expected = -W * min(max(ef[i][a] / E_MAX, 0.0), 1.0)
            err.append(abs((on[i][a] - base[i][a]) - expected))
    assert max(err) < 1e-12, f"delta != -W*clip(E/E_max), max err {max(err):.2e}"

    terms = np.array([e for step in ef for e in step.values()])
    pen = -W * np.clip(terms / E_MAX, 0.0, 1.0)
    print(f"steps x agents        : {terms.size}")
    print(f"E_fly  [min/p50/p95/max] : {terms.min():7.1f} {np.percentile(terms,50):7.1f} "
          f"{np.percentile(terms,95):7.1f} {terms.max():7.1f} J   (E_max = {E_MAX:.1f})")
    print(f"penalty[mean/p05/p95]    : {pen.mean():+.4f} {np.percentile(pen,5):+.4f} "
          f"{np.percentile(pen,95):+.4f}")
    other = {k: np.mean([c.get(k, 0.0) for c in comps]) for k in
             ("throughput_reward", "security_reward", "delay_reward",
              "semantic_penalty", "battery_penalty")}
    print("other terms (mean)    : " + "  ".join(f"{k}={v:+.3f}" for k, v in other.items()))
    print(f"energy share of total : {abs(pen.mean()) / (abs(pen.mean()) + sum(abs(v) for v in other.values()) + 1e-9) * 100:.1f} %")
    print("PASS: 0.0 is bit-identical; W=0.5 maps E_fly to a bounded [-0.5, 0] term")


if __name__ == "__main__":
    main()

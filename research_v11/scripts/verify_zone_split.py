"""验证责任片区：四架并集是否恒等于全部用户，且互不重叠。

用法: python scripts/verify_zone_split.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_LLM import MultiUAVEnv as LLMEnv  # noqa: E402

CFG = ROOT / "configs/v55_llm_v53_2000_seed0.json"


def build(cfg, seed, use_llm=False):
    s = cfg["scene"]
    rw = dict(cfg["reward"])
    rw["REWARD_VERSION"] = int(rw.pop("reward_version", 4))
    return LLMEnv(
        num_uavs=s["num_uavs"], num_users=s["num_users"], map_size=s["map_size_m"],
        max_steps=80, bandwidth_per_uav_mhz=s["bandwidth_per_uav_mhz"],
        p_uplink_w=s["uplink_power_w"], noise_power_w=s["noise_power_w"],
        coastline_y_ratio=s["coastline_y_ratio"], freq_hz=s["carrier_frequency_hz"],
        k_factor=s["rician_k_factor"], epsilon_r=s["dielectric_constant"],
        ground_shadowing_sigma_db=s["ground_shadowing_sigma_db"],
        v_adv=s["jammer_max_speed_mps"],
        enable_adversary=bool(s.get("enable_adversary", True)),
        seed=int(seed), reward_weights=rw,
        offload_range_min=s["offload_range_min"], offload_range_max=s["offload_range_max"],
        k_range_min=s["semantic_k_min"], k_range_max=s["semantic_k_max"],
        eve_zone_mode=s.get("eve_zone_mode", "coastal_land"),
        eve_jam_gain_db=s.get("eve_jam_gain_db", 0.0),
        use_llm=use_llm, llm_debug=False,
    )


def main():
    cfg = json.load(open(CFG, encoding="utf-8"))
    M = cfg["scene"]["num_users"]
    rng = np.random.default_rng(7)
    union_ok, disjoint_ok, sizes = 0, 0, []
    N_EP, N_SNAP = 20, 20
    for ep in range(N_EP):
        env = build(cfg, seed=91000 + ep)
        env.reset()
        for t in range(N_SNAP):
            st = env._build_llm_env_state()
            zones = st["responsibility_zone_for_uav"]
            sets = [set(v) for v in zones.values()]
            u = set().union(*sets)
            inter = sum(len(s) for s in sets) - len(u)
            union_ok += int(u == set(range(M)))
            disjoint_ok += int(inter == 0)
            sizes += [len(s) for s in sets]
            a = np.array([[rng.integers(M), rng.random(), rng.random()] for _ in range(env.N)])
            env.step(a)
    n = N_EP * N_SNAP
    print(f"[zone] 快照 n={n}  M={M}  N={cfg['scene']['num_uavs']}")
    print(f"  并集 = 全部 {M} 个用户的快照占比 : {union_ok/n*100:.1f}%")
    print(f"  四架片区两两不相交的快照占比     : {disjoint_ok/n*100:.1f}%")
    print(f"  片区大小 mean={np.mean(sizes):.2f}  min={min(sizes)}  max={max(sizes)}")
    print(f"  对比：旧 top-8 候选池的并集覆盖   : 55.3%（见 diagnose_coverage_limit.py）")


if __name__ == "__main__":
    main()

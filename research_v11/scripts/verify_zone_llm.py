"""实测新提示词：调真 LLM，检查先验是否落在责任片区内、并集是否覆盖全部用户。

用法: python scripts/verify_zone_llm.py [n_ep]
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


def build(cfg, seed):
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
        use_llm=True, use_llm_uav=True, use_llm_jammer=True,
        llm_model=cfg["llm"]["model"], llm_base_url=cfg["llm"]["base_url"],
        llm_api_key_env=cfg["llm"]["api_key_env"], llm_debug=False,
        llm_update_interval=40, llm_max_tokens=int(cfg["llm"]["max_tokens"]),
        llm_temperature=float(cfg["llm"]["temperature"]),
    )


def main():
    n_ep = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    cfg = json.load(open(CFG, encoding="utf-8"))
    M, N = cfg["scene"]["num_users"], cfg["scene"]["num_uavs"]
    all_cov, in_zone, zone_sz, ents, pmaxs = [], [], [], [], []
    for ep in range(n_ep):
        env = build(cfg, seed=92000 + ep)
        env.reset()  # 触发一次 LLM 调用 + 先验落盘
        st = env._build_llm_env_state()
        zones = {k.replace("uav_", ""): set(v) for k, v in st["responsibility_zone_for_uav"].items()}
        cov, oks = [], []
        for i, a in enumerate(env.possible_agents):
            p = np.asarray(env.llm_priors[a], dtype=float)
            p = p / p.sum() if p.sum() > 0 else p
            nz = set(np.flatnonzero(p > 1e-6).tolist())
            cov.append(nz)
            oks.append(len(nz & zones[str(i)]) / max(len(nz), 1))
            zone_sz.append(len(zones[str(i)]))
            aa = p[p > 0]
            ents.append(float(-(aa * np.log(aa)).sum()))
            pmaxs.append(float(p.max()))
        union = set().union(*cov)
        all_cov.append(len(union))
        in_zone.append(float(np.mean(oks)))
        print(f"  ep{ep+1}: 四架并集={len(union):2d}/{M}  片区内占比={np.mean(oks)*100:.0f}%  "
              f"每架非零={[len(c) for c in cov]}  片区大小={[len(zones[str(i)]) for i in range(N)]}")
    print(f"\n[汇总 n={n_ep}] 并集覆盖 mean={np.mean(all_cov):.1f}/{M}  "
          f"先验落在片区内的比例={np.mean(in_zone)*100:.1f}%  "
          f"熵={np.mean(ents):.3f} nat  top1={np.mean(pmaxs):.3f}")
    print(f"[对照 v55 旧臂] 并集覆盖 55.3%  熵 0.800 nat  top1 0.669  支撑集 3.26")


if __name__ == "__main__":
    main()

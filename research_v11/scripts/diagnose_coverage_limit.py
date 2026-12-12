"""为什么 v55 的 LLM 让吞吐掉 11.7%：量化"候选集"对覆盖面的硬限制。

核心怀疑
--------
`_build_llm_env_state` 给每架 UAV 的 `candidate_hint` 只有 8 个 UE，且这 8 个
按 `score = 1.2*task - 0.0025*d + ...` 排序 —— task 是全局量，四架的 top-8
高度重叠。LLM 被提示"第一推荐从候选里挑"，于是先验支撑集只有 ~3 个 UE
（实测 3.26）。α 混合后，候选集外的 UE 概率被压 (1-α) 倍，长期覆盖不到。

本脚本不复现策略，只做**结构性计数**：80 步 × 多个场景下，
四种候选生成方式分别覆盖了 25 个 UE 中的几个。

用法: python scripts/diagnose_coverage_limit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_noLLM import MultiUAVEnv  # noqa: E402

CFG = ROOT / "configs/v55_llm_v53_2000_seed0.json"
N_EP = 30
MAX_STEPS = 80


def build_env(cfg, seed):
    s = cfg["scene"]
    rw = dict(cfg["reward"])
    rw["REWARD_VERSION"] = int(rw.pop("reward_version", 4))
    return MultiUAVEnv(
        num_uavs=s["num_uavs"], num_users=s["num_users"], map_size=s["map_size_m"],
        max_steps=MAX_STEPS, bandwidth_per_uav_mhz=s["bandwidth_per_uav_mhz"],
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
    )


def old_hint(env, n_uav=4, m=25, topk=8):
    """复刻 sea_env_LLM._build_llm_env_state 的 score + 去重 first_pick。"""
    score = np.zeros((n_uav, m))
    for i in range(n_uav):
        for u in range(m):
            d = float(np.linalg.norm(env.uav_positions[i] - env.loc_ue_list[u]))
            task = float(env.task_list[u] / 1e6)
            eve_d = float(np.linalg.norm(env.loc_ue_list[u] - env.loc_eve))
            blocked_pen = 0.25 if int(env.block_flag_list[u]) == 1 and int(env.user_region[u]) == 0 else 0.0
            score[i, u] = 1.2 * task - 0.0025 * d + 0.0008 * eve_d - blocked_pen
    taken, first = set(), {}
    for i in range(n_uav):
        for u in np.argsort(-score[i]):
            if int(u) not in taken:
                first[i] = int(u); taken.add(int(u)); break
    hint = {}
    for i in range(n_uav):
        order = [int(u) for u in np.argsort(-score[i]) if int(u) != first.get(i)]
        hint[i] = [first[i]] + order[: topk - 1]
    return hint


def voronoi_hint(env, n_uav=4, m=25, cap=10):
    """每架负责"离自己最近的 UE"（Voronoi 责任区），四架并集 = 全部 M。

    负载均衡：片区超过 cap 的，把最远的溢出给片区最小的邻居。
    """
    D = np.zeros((n_uav, m))
    for i in range(n_uav):
        for u in range(m):
            D[i, u] = float(np.linalg.norm(env.uav_positions[i] - env.loc_ue_list[u]))
    owner = D.argmin(0)
    zones = {i: [u for u in range(m) if owner[u] == i] for i in range(n_uav)}
    # 把过大的片区按"距离自己最远"移交给当前最少的片区
    for _ in range(3):
        big = max(zones, key=lambda i: len(zones[i]))
        if len(zones[big]) <= cap:
            break
        small = min(zones, key=lambda i: len(zones[i]))
        if small == big:
            break
        far = max(zones[big], key=lambda u: D[big, u])
        zones[big].remove(far)
        zones[small].append(far)
    return {i: sorted(zones[i], key=lambda u: D[i, u]) for i in range(n_uav)}


def simulate(cfg, mode):
    """80 步内某 UE 是否被"某架"选中；候选池内均匀抽。"""
    rng = np.random.default_rng(2026)
    covered_hist, per_ep_cover, pool_sizes, union_frac = [], [], [], []
    for ep in range(N_EP):
        env = build_env(cfg, seed=90000 + ep)
        env.reset()
        hit = np.zeros(env.M, dtype=int)
        for t in range(MAX_STEPS):
            if mode == "v53_free":
                pools = [list(range(env.M))] * env.N
            elif mode == "v55_old_hint":
                h = old_hint(env, env.N, env.M, 8)
                pools = [h[i] for i in range(env.N)]
            else:
                h = voronoi_hint(env, env.N, env.M, 10)
                pools = [h[i] for i in range(env.N)]
            pools = [p for p in pools if p]
            # 每架从自己的池里选（近似 LLM 先验支撑集），env 强制去重靠 pool 差异
            for i in range(env.N):
                p = pools[i % len(pools)]
                u = int(rng.choice(p))
                hit[u] += 1
            # 随机动作推进（不关心奖励，只为让位置演化）
            a = np.array([[rng.integers(env.M), rng.random(), rng.random()]
                          for _ in range(env.N)])
            try:
                env.step(a)
            except Exception:
                break
            if t == 0:
                pool_sizes.append(np.mean([len(p) for p in pools]))
                union_frac.append(len(set().union(*[set(p) for p in pools])) / env.M)
        per_ep_cover.append(int((hit > 0).sum()))
        covered_hist.append(hit)
    per_ep_cover = np.array(per_ep_cover)
    never = (np.array(covered_hist) == 0).all(0)
    return dict(mode=mode, mean_cover=per_ep_cover.mean(),
                never_ue=int(never.sum()), mean_pool=float(np.mean(pool_sizes)),
                union_frac=float(np.mean(union_frac)))


def main():
    cfg = json.load(open(CFG, encoding="utf-8"))
    print(f"[cfg] {CFG.name}  M={cfg['scene']['num_users']}  N={cfg['scene']['num_uavs']}")
    print(f"[sim] {N_EP} 集 × {MAX_STEPS} 步，候选池内均匀抽（模拟 LLM 先验支撑集）\n")
    print(f"{'mode':>16} | {'每集覆盖UE数':>12} | {'从未被覆盖的UE':>13} | {'平均池大小':>10} | {'四架并集/M':>10}")
    print("-" * 78)
    for mode in ["v53_free", "v55_old_hint", "v55_new_voronoi"]:
        r = simulate(cfg, mode)
        print(f"{r['mode']:>16} | {r['mean_cover']:12.1f} | {r['never_ue']:13d} | "
              f"{r['mean_pool']:10.2f} | {r['union_frac']*100:9.1f}%")
    print("\n判读：'从未被覆盖'= 80 步里从未有任何一架选过它 -> 它整集都在排队。")


if __name__ == "__main__":
    main()

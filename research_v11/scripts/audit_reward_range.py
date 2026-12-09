#!/usr/bin/env python
"""奖励体检：每一项用了名义量程的多少，以及各项之间是否共线。

这是 experiment_log 第 13 节"量程铁律 / 分辨率铁律"的自动化版本，用在当前配方上。
判据（来自历史教训）:
  * 某一项只用到名义量程的一小截（<30 %）⇒ 该项在这个工作点上几乎没有梯度；
  * 两项之间 |corr| > 0.9 ⇒ 它们在奖励里其实是同一个维度，权重不可独立解释；
  * 某一项的符号与目标相反（例如"多干"反而被罚）⇒ 结构错误。

用法:
  python scripts/audit_reward_range.py --run runs/v43_efly_w10_1000_seed0 --last 200
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

# 名称 -> (CSV 列, 名义量程上界的含义)
TERMS = [
    ("throughput", "avg_throughput_reward", "W_V4_THR=1.0（s_thr 打满）"),
    ("security", "avg_security_reward", "W_V4_SSR=1.5（s_ssr=1）"),
    ("delay", "avg_delay_reward", "W_V4_DLY=0.8（delay→0）"),
    ("semantic", "avg_semantic_penalty", "W_V4_SIM/uav_v11_sim_w（hinge=1）"),
    ("battery", "avg_battery_penalty", "W_V4_BATT（缺口=1）"),
    ("diversity", "avg_diversity_bonus", "uav_diversity_w"),
    ("k_high", "avg_k_high_penalty", "uav_v11_k_w × max(0,k-14.5)"),
    ("k_low", "avg_k_low_penalty", "uav_v11_k_lo_w × …"),
    ("dup", "avg_duplicate_penalty", "-3/次"),
    ("small_task", "avg_small_task_penalty", "…"),
    ("collision", "avg_collision_penalty", "…"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--last", type=int, default=200)
    args = ap.parse_args()

    fs = glob.glob(os.path.join(args.run, "MAPPO*.csv"))
    if not fs:
        sys.exit(f"[ERR] 没有 MAPPO*.csv: {args.run}")
    d = pd.read_csv(max(fs, key=os.path.getmtime))
    n_ep = int(d["episode"].max())
    lo = max(1, n_ep - args.last + 1)
    w = d[(d["episode"] >= lo) & (d["episode"] <= n_ep)]
    print(f"[run] {args.run}  窗口 ep{lo}-{n_ep}（{len(w)} 集）")

    proto = os.path.join(args.run, "protocol_resolved.json")
    if os.path.exists(proto):
        rw = json.load(open(proto, encoding="utf-8")).get("reward", {})
        print("\n[reward 权重]")
        for k in sorted(rw):
            if isinstance(rw[k], (int, float)) and (
                    k.startswith("W_") or k.startswith("uav_") or k.startswith("jammer")):
                if rw[k] != 0:
                    print(f"  {k} = {rw[k]}")

    total = float(w["uav_episode_reward"].mean())
    print(f"\n[总量] uav_episode_reward（逐步均值）= {total:.4f}  / agent-step")

    print(f"\n{'term':<12} {'mean':>9} {'|mean|/Σ|·|':>11} {'sign':>5}  名义量程")
    parts = []
    for name, col, note in TERMS:
        if col not in w.columns:
            continue
        v = float(w[col].mean())
        parts.append((name, v, note))
    denom = sum(abs(v) for _, v, _ in parts)
    for name, v, note in parts:
        share = abs(v) / denom * 100 if denom else 0.0
        print(f"{name:<12} {v:+9.4f} {share:10.1f}% {'−' if v < 0 else '+':>5}  {note}")

    # 飞行能耗项（不在 CSV 里，用 total_flight_energy_joules 反推）
    if "total_flight_energy_joules" in w.columns and os.path.exists(proto):
        rw = json.load(open(proto, encoding="utf-8"))["reward"]
        w_ef = float(rw.get("W_V4_EFLIGHT", 0.0))
        e_ref = float(rw.get("uav_v4_eflight_ref_j", 956.25))
        e_per_agent_step = w["total_flight_energy_joules"].mean() / 320.0
        s_ef = e_per_agent_step / e_ref
        print(f"{'eflight':<12} {-w_ef*s_ef:+9.4f} {'':>11} {'−' if w_ef else ' '}     "
              f"W={w_ef:g}, s_ef={s_ef:.4f}（E_fly {w['total_flight_energy_joules'].mean()/1000:.1f} kJ / "
              f"E_max {e_ref:.1f} J × 320）")

    # 共线检查
    print("\n[共线检查：各分项与总奖励的相关（逐集，|r|>0.9 = 同一个维度）]")
    cols = [(n, c) for n, c, _ in TERMS if c in w.columns]
    print(f"{'term':<12} {'corr(r_total, term)':>20}")
    for name, col in cols:
        r = np.corrcoef(w["uav_episode_reward"], w[col])[0, 1]
        flag = "  <== 共线" if abs(r) > 0.9 else ""
        print(f"{name:<12} {r:+20.3f}{flag}")

    # 分项之间的最强相关
    print("\n[分项之间最强的 5 对相关]")
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = np.corrcoef(w[cols[i][1]], w[cols[j][1]])[0, 1]
            pairs.append((abs(r), r, cols[i][0], cols[j][0]))
    for _, r, a, b in sorted(pairs, reverse=True)[:5]:
        print(f"  corr({a:<11},{b:<11}) = {r:+.3f}")

    # 与主指标的关系（奖励是否指向我们真正想要的量）
    print("\n[奖励 vs 主指标（逐集相关，用来判断 objective 是否对齐）]")
    for m, lab in (("avg_completed_task_sojourn_s", "sojourn"),
                   ("total_episode_throughput_mbits", "throughput"),
                   ("avg_episode_similarity", "sim"),
                   ("total_flight_energy_joules", "E_fly")):
        if m not in w.columns:
            continue
        r = np.corrcoef(w["uav_episode_reward"], w[m])[0, 1]
        print(f"  corr(reward, {lab:<11}) = {r:+.3f}   "
              f"{'(目标应相反)' if lab == 'sojourn' else ''}")

    print("\n[趋势] ep 前半 vs 后半（同窗口）")
    h = len(w) // 2
    a, b = w.iloc[:h], w.iloc[h:]
    for m, lab in (("uav_episode_reward", "reward"),
                   ("avg_completed_task_sojourn_s", "sojourn"),
                   ("total_episode_throughput_mbits", "thr"),
                   ("total_flight_energy_joules", "E_fly")):
        if m in w.columns:
            print(f"  {lab:<8} {a[m].mean():>10.4f} -> {b[m].mean():>10.4f}  "
                  f"({(b[m].mean()-a[m].mean())/abs(a[m].mean())*100:+.2f} %)")


if __name__ == "__main__":
    main()

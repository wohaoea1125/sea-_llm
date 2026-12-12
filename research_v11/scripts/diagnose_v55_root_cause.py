#!/usr/bin/env python
"""v55 根因诊断：为什么 LLM 先验没换来更高奖励 / 更快收敛 / 反而更耗能。

只做同 seed 同段比较（训练采样口径，禁止跨口径）。
输出 4 张表的原始数字，不画图。

用法: python scripts/diagnose_v55_root_cause.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

RUNS = "runs"
V55 = "v55_llm_v53_2000_seed0"
V53 = "v53_efly_w10_2000_seed0"
BINS = [(1, 200), (201, 400), (401, 800), (801, 1200), (1201, 1600), (1601, 2000)]

COLS = [
    "uav_episode_reward", "avg_episode_delay", "total_episode_throughput_mbits",
    "avg_episode_similarity", "total_flight_energy_joules", "avg_ssr_msuts_per_s",
    "avg_duplicate_ratio", "avg_duplicate_count", "avg_unique_selected_users",
    "avg_semantic_k", "avg_delay_reward", "avg_throughput_reward",
    "avg_semantic_penalty", "avg_security_reward", "avg_d_jam_uav_m",
    "avg_d_ue_uav_m", "avg_los_ratio_b",
]


def load(run):
    f = glob.glob(os.path.join(RUNS, run, "MAPPO*.csv"))[0]
    df = pd.read_csv(f)
    return df


def seg_print(dfs, tag):
    print(f"\n=== {tag} ===")
    hdr = f"{'段':>10} | " + " | ".join(f"{n:>10}" for n in dfs)
    print(hdr)
    for lo, hi in BINS:
        cells = []
        for n, df in dfs.items():
            d = df[(df.episode >= lo) & (df.episode <= hi)]
            cells.append(f"{d['uav_episode_reward'].mean():10.2f}")
        print(f"{f'{lo}-{hi}':>10} | " + " | ".join(cells))


def seg_metric(dfs, col, tag, scale=1.0, fmt="{:.4f}"):
    print(f"\n=== {tag} ({col}) ===")
    print(f"{'段':>10} | " + " | ".join(f"{n:>12}" for n in dfs))
    for lo, hi in BINS:
        cells = []
        for n, df in dfs.items():
            d = df[(df.episode >= lo) & (df.episode <= hi)]
            cells.append(fmt.format(d[col].mean() * scale).rjust(12))
        print(f"{f'{lo}-{hi}':>10} | " + " | ".join(cells))


def corr_block(df, tag):
    print(f"\n=== 相关 {tag}（逐集,n={len(df)}）===")
    y = df["total_flight_energy_joules"].to_numpy()
    for x in ["avg_duplicate_ratio", "avg_duplicate_count", "avg_unique_selected_users",
              "avg_d_jam_uav_m", "avg_semantic_k", "avg_ssr_msuts_per_s"]:
        v = df[x].to_numpy()
        print(f"  corr(E_flight, {x:28s}) = {np.corrcoef(v, y)[0,1]:+.3f}")
    # 能耗 vs 时延（同集）
    print(f"  corr(E_flight, avg_episode_delay          ) = "
          f"{np.corrcoef(df['avg_episode_delay'].to_numpy(), y)[0,1]:+.3f}")
    print(f"  corr(dup_ratio, avg_episode_delay          ) = "
          f"{np.corrcoef(df['avg_episode_delay'].to_numpy(), df['avg_duplicate_ratio'].to_numpy())[0,1]:+.3f}")


def prior_diag(run):
    f = os.path.join(RUNS, run, "llm_priors.jsonl")
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    ep, nuniq, ent, pmax, tops = [], [], [], [], []
    for r in rows:
        pri = r.get("uav_priors") or {}
        if len(pri) < 4:
            continue
        keys = sorted(pri.keys())
        P = []
        for k in keys:
            a = np.asarray(pri[k], float)
            a = a / a.sum() if a.sum() > 0 else a
            P.append(a)
        P = np.array(P)
        t1 = P.argmax(1)
        ep.append(int(r["episode"]))
        nuniq.append(len(set(t1.tolist())))
        tops.append(t1.tolist())
        for a in P:
            aa = a[a > 0]
            ent.append(float(-(aa * np.log(aa)).sum()))
        pmax.append(float(P.max(1).mean()))
    return np.array(ep), np.array(nuniq), np.array(ent), np.array(pmax), tops


def main():
    d55 = load(V55)
    d53 = load(V53)
    print(f"[load] v55 n={len(d55)}  v53s0 n={len(d53)}")
    dfs = {"v55": d55, "v53s0": d53}

    seg_print(dfs, "UAV 每集奖励（训练采样口径）")

    for col, tag, sc, fm in [
        ("total_flight_energy_joules", "飞行能耗 J", 1e-3, "{:.1f}k"),
        ("avg_duplicate_ratio", "重复选择率", 1.0, "{:.4f}"),
        ("avg_unique_selected_users", "每步唯一用户数", 1.0, "{:.2f}"),
        ("avg_episode_delay", "平均时延 s（训练口径）", 1.0, "{:.4f}"),
        ("avg_d_jam_uav_m", "UAV-干扰机平均距离 m", 1.0, "{:.1f}"),
        ("avg_ssr_msuts_per_s", "语义 SSR", 1.0, "{:.4f}"),
        ("avg_semantic_k", "平均 k", 1.0, "{:.2f}"),
        ("avg_los_ratio_b", "LoS 占比", 1.0, "{:.4f}"),
    ]:
        seg_metric(dfs, col, tag, sc, fm)

    corr_block(d55, "v55 全程")
    # 只取 alpha>0.3 的早期，看"高 α 期"的机制
    early = d55[d55.episode <= 400]
    corr_block(early, "v55 ep1-400（α≈0.6→0.42 高注入期）")

    ep, nuniq, ent, pmax, tops = prior_diag(V55)
    print("\n=== 先验 top-1 互斥性（4 架首选落在几个不同 UE）===")
    print(f"{'段':>10} | {'不同UE数':>9} | {'完全互斥%':>9} | {'熵nat':>7} | {'top1均值':>8}")
    for lo, hi in BINS:
        m = (ep >= lo) & (ep <= hi)
        print(f"{f'{lo}-{hi}':>10} | {nuniq[m].mean():9.2f} | "
              f"{(nuniq[m] == 4).mean()*100:8.1f}% | {ent[m].mean():7.3f} | {pmax[m].mean():8.3f}")
    # 熵与"互斥性"的联合分布
    print(f"\n  全局: 不同UE数 mean={nuniq.mean():.2f}  完全互斥={((nuniq==4).mean()*100):.1f}%  "
          f"仅1个不同UE={((nuniq==1).mean()*100):.1f}%")

    # 把先验冲突率与训练 duplicate/能耗对齐（episode 级）
    dup = d55.set_index("episode")["avg_duplicate_ratio"].reindex(ep)
    ef = d55.set_index("episode")["total_flight_energy_joules"].reindex(ep)
    m = dup.notna().to_numpy() & ef.notna().to_numpy()
    print(f"  corr(先验不同UE数, 训练dup_ratio) = "
          f"{np.corrcoef(nuniq[m], dup[m])[0,1]:+.3f}")
    print(f"  corr(先验不同UE数, 飞行能耗)      = "
          f"{np.corrcoef(nuniq[m], ef[m])[0,1]:+.3f}")

    # α 与表现的时序（只看 v55）
    print("\n=== α 退火（800 集）与末段性能关系 ===")
    for lo, hi in [(1, 100), (101, 400), (401, 800), (801, 1200), (1201, 2000)]:
        d = d55[(d55.episode >= lo) & (d55.episode <= hi)]
        print(f"  ep{lo:>4}-{hi:<4}  reward={d['uav_episode_reward'].mean():8.2f}  "
              f"soj={d['avg_episode_delay'].mean():7.4f}  "
              f"Efly={d['total_flight_energy_joules'].mean()/1e3:6.1f}k  "
              f"dup={d['avg_duplicate_ratio'].mean():.4f}  "
              f"k={d['avg_semantic_k'].mean():.2f}")


if __name__ == "__main__":
    main()

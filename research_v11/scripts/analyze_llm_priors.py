#!/usr/bin/env python
"""分析 llm_priors.jsonl: 先验的支撑集/熵/机间重叠(冲突质量)。

用法: python scripts/analyze_llm_priors.py runs/v46_llm_anneal_1000_seed0
输出:
  - 每机: 平均支撑集大小(非零 UE 数)、平均香农熵(nat)、最大概率
  - 机间冲突质量  sum_j min(p_i, p_j)  (0=完全不抢, 1=完全抢同一个 UE)
  - 同支撑集比例: uav_0/2/3 支撑集完全相同的集数占比
  - llm 失败集数占比
"""
import glob
import json
import os
import sys

import numpy as np

NUAV = 4


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: analyze_llm_priors.py <run_dir>")
    run = sys.argv[1]
    f = os.path.join(run, "llm_priors.jsonl")
    if not os.path.exists(f):
        cands = glob.glob(os.path.join(run, "**", "llm_priors.jsonl"), recursive=True)
        if not cands:
            sys.exit(f"[ERR] 没有 llm_priors.jsonl: {run}")
        f = cands[0]

    rows = []
    with open(f, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    print(f"[file] {f}  episodes={len(rows)}")

    sup, ent, pmax, coll, same_sup, fails = [], [], [], [], [], 0
    for r in rows:
        pri = r.get("uav_priors") or {}
        if not pri:
            fails += 1
            continue
        if int(r.get("llm_fail", 0) or 0) > 0:
            fails += 1
        P = {}
        for k, v in pri.items():
            a = np.asarray(v, dtype=float)
            s = a.sum()
            if s > 0:
                a = a / s
            P[k] = a
        keys = sorted(P.keys())
        for k in keys:
            a = P[k]
            nz = int((a > 1e-9).sum())
            sup.append(nz)
            pmax.append(float(a.max()))
            aa = a[a > 0]
            ent.append(float(-(aa * np.log(aa)).sum()))
        K = len(keys)
        for i in range(K):
            for j in range(i + 1, K):
                # 同选概率 = sum_i p_i q_i: 两机独立采样时选中同一 UE 的概率
                # (完全相同的分布且均匀 -> 1/25=0.04; 两只都锁同一 UE -> 1.0)
                coll.append(float((P[keys[i]] * P[keys[j]]).sum()))
        if K >= 4:
            s0 = set(np.flatnonzero(P[keys[0]] > 1e-9).tolist())
            s2 = set(np.flatnonzero(P[keys[2]] > 1e-9).tolist())
            s3 = set(np.flatnonzero(P[keys[3]] > 1e-9).tolist())
            same_sup.append(1.0 if (s0 == s2 == s3 and len(s0) > 0) else 0.0)

    sup = np.array(sup); ent = np.array(ent); pmax = np.array(pmax)
    coll = np.array(coll); same_sup = np.array(same_sup)
    print(f"支撑集大小 (非零 UE 数 / 25):  mean={sup.mean():.2f}  p50={np.percentile(sup,50):.0f}  "
          f"min={sup.min():.0f}  max={sup.max():.0f}")
    print(f"先验香农熵 (nat, 上限 {np.log(25):.3f}): mean={ent.mean():.3f}  p50={np.percentile(ent,50):.3f}"
          f"  -> 等效支撑 exp(H)={np.exp(ent.mean()):.2f} 个 UE")
    print(f"最大概率:                    mean={pmax.mean():.3f}  p50={np.percentile(pmax,50):.3f}  max={pmax.max():.3f}")
    print(f"机间同选概率 sum p_i*q_i (6 对/集): mean={coll.mean():.3f}  "
          f"p50={np.percentile(coll,50):.3f}  p95={np.percentile(coll,95):.3f}")
    if len(same_sup):
        print(f"uav_0/2/3 支撑集完全相同的集数占比: {same_sup.mean()*100:.1f}%")
    print(f"LLM 失败/退化集数: {fails} / {len(rows)}  ({fails/max(1,len(rows))*100:.1f}%)")
    print()
    print("判读: 同选概率基准 = 两机都均匀铺满 25 UE 时 1/25 = 0.040;")
    print("      完全相同的窄分布(都锁同几个 UE) -> 0.2~1.0, 即机间抢同一目标。")


if __name__ == "__main__":
    main()

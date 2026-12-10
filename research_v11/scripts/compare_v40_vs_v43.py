"""对比 v40（2000 集、无能耗罚、diversity=0.3）与 v43（1000 集、W_EFLIGHT=1.0、diversity=0）
在不同训练段的物理指标。奖励绝对值不可比，只比物理量。
"""
import glob

import numpy as np
import pandas as pd

C = {
    "soj": "avg_completed_task_sojourn_s",
    "thr": "total_episode_throughput_mbits",
    "sim": "avg_episode_similarity",
    "los": "avg_los_ratio_b",
    "ssr": "avg_ssr_msuts_per_s",
    "efly": "total_flight_energy_joules",
    "ecomp": "total_compute_energy_joules",
    "k": "avg_semantic_k",
}

RUNS = [
    ("v40_routeA_attn_2000_seed0", "v40 (2000 ep, no E-penalty, div .3)",
     [(601, 800), (801, 1000), (1001, 1200), (1201, 1400), (1401, 1600), (1601, 1800), (1801, 2000)]),
    ("v43_efly_w10_1000_seed0", "v43 (1000 ep, W_efly=1.0, div 0)",
     [(401, 600), (601, 800), (801, 1000)]),
]

for run, label, segs in RUNS:
    f = sorted(glob.glob(f"runs/{run}/MAPPO*.csv"))[0]
    d = pd.read_csv(f)
    d["ep"] = np.arange(1, len(d) + 1)
    print("==", label, " rows", len(d))
    print("   %-14s %7s %7s %7s %7s %8s %9s" % ("seg", "soj", "thr", "sim", "LoS", "SSR", "J/Mb"))
    for a, b in segs:
        w = d[(d.ep > a) & (d.ep <= b)]
        if not len(w):
            continue
        r = {k: w[v].mean() for k, v in C.items()}
        jmb = (r["efly"] + r["ecomp"]) / r["thr"]
        print("   ep%4d-%4d %7.3f %7.1f %7.4f %7.4f %8.3f %9.1f" % (
            a, b, r["soj"], r["thr"], r["sim"], r["los"], r["ssr"], jmb))
    print()

# 末段逐集配对（同 seed 0，同 jammer）—— 只比物理量，不比奖励
print("=== 末段逐集配对（v40 ep1901-2000 vs v43 ep901-1000, 各 100 集）===")
a = pd.read_csv(sorted(glob.glob("runs/v40_routeA_attn_2000_seed0/MAPPO*.csv"))[0]).iloc[1900:2000]
b = pd.read_csv(sorted(glob.glob("runs/v43_efly_w10_1000_seed0/MAPPO*.csv"))[0]).iloc[900:1000]
for k, v in C.items():
    x, y = a[v].values, b[v].values
    d = y - x
    se = d.std(ddof=1) / np.sqrt(len(d))
    print("  %-6s v40=%.4f  v43=%.4f  d=%+.2f%%  (sem %.2f%%)" % (
        k, x.mean(), y.mean(), 100 * d.mean() / abs(x.mean()), 100 * se / abs(x.mean())))

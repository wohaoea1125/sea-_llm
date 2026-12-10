#!/usr/bin/env python
"""汇总"规则臂 vs 学习臂（3 seed）"的指标与几何/链路诊断，输出一张对照表。

规则臂的指标来自 `rule_baselines_per_episode.csv`（scripts/eval_rule_baselines.py，
已含真语义 SSR 列 `ssr`，以及 d_ue / d_jam / sinr_b / jam_loss）。
学习臂的指标来自各 seed 的 `_feval48_w10_s{k}/ep00800/MAPPO*.csv`。

**SSR 口径注意**：`eval_rule_baselines.py` 早期的 `ssr` 列取的是 `avg_rsec_bps_diag`
（原始安全速率，148-170 量级），与 `avg_ssr_msuts_per_s`（1.3 量级）不是一套归一化，
混起来会把 168 和 1.3 平均成 58。2026-12-10 已拆成 `rsec` + `ssr` 两列，此处可直接并用。
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RDIR = os.path.join(ROOT, "reports", "rule_baselines_2026-12-10")

MAP = {
    "soj": "avg_completed_task_sojourn_s",
    "p95": "episode_sojourn_p95_s",
    "le3": "episode_sojourn_frac_le_3s",
    "thr": "total_episode_throughput_mbits",
    "sim": "avg_episode_similarity",
    "los": "avg_los_ratio_b",
    "ssr": "avg_ssr_msuts_per_s",
    "efly": "total_flight_energy_joules",
    "ecomp": "total_compute_energy_joules",
    "d_ue": "avg_d_ue_uav_m",
    "d_jam": "avg_d_jam_uav_m",
    "sinr_b": "avg_sinr_b_db",
    "jam_loss": "avg_jammer_loss_db",
}
POLS = ["mw_hover", "mw_fly_backlog_slow", "mw_fly_backlog_mid",
        "mw_fly_backlog", "mw_fly_ue", "rr_fly_backlog", "rand_fly_backlog"]


def load_learned(seeds=(0, 1, 2)) -> pd.DataFrame:
    frames = []
    for s in seeds:
        pat = os.path.join(ROOT, "runs", f"_feval48_w10_s{s}", "ep00800", "MAPPO*.csv")
        f = glob.glob(pat)
        if not f:
            raise FileNotFoundError(pat)
        x = pd.read_csv(f[0])
        frames.append(pd.DataFrame({k: x[v] for k, v in MAP.items()}))
    return pd.concat(frames, keys=seeds, names=["seed"])


def main():
    per = pd.read_csv(os.path.join(RDIR, "rule_baselines_per_episode.csv"))
    piv = per.pivot(index="episode", columns="policy")
    L = load_learned()

    rows = []
    for pol in POLS:
        r = {"arm": pol}
        for k in MAP:
            r[k] = piv[k][pol].mean()
        r["jmb"] = (r["efly"] + r["ecomp"]) / r["thr"]
        r["n_seed"] = 1
        rows.append(r)
    # 学习臂：逐 seed 求均值，再跨 seed 平均（episode 已配对）
    r = {"arm": "learned (3 seed)"}
    for k in MAP:
        r[k] = L[k].groupby(level=0).mean().mean()
    r["jmb"] = (r["efly"] + r["ecomp"]) / r["thr"]
    r["n_seed"] = 3
    rows.append(r)

    df = pd.DataFrame(rows)
    cols = ["arm", "n_seed", "soj", "p95", "le3", "thr", "sim", "los", "ssr",
            "jmb", "d_ue", "d_jam", "sinr_b", "jam_loss"]
    df = df[cols]

    out = os.path.join(RDIR, "rule_vs_learned_mechanism.csv")
    df.to_csv(out, index=False)
    print(f"[written] {out}\n")
    show = df.copy()
    for c in ("soj", "p95", "thr", "d_ue", "d_jam"):
        show[c] = show[c].round(1 if c in ("thr", "d_ue", "d_jam") else 3)
    for c in ("le3", "sim", "los"):
        show[c] = show[c].round(4)
    for c in ("ssr", "jmb", "sinr_b", "jam_loss"):
        show[c] = show[c].round(2)
    print(show.to_string(index=False))

    # 逐 seed 的离散度：说明能耗的 seed 噪声有多大
    print("\nlearned 逐 seed：")
    for s, g in L.groupby(level=0):
        print(f"  seed{s}: soj={g.soj.mean():.4f} p95={g.p95.mean():.3f} "
              f"SSR={g.ssr.mean():.3f} LoS={g.los.mean():.4f} "
              f"J/Mb={((g.efly + g.ecomp) / g.thr).mean():.2f} "
              f"d_UE={g.d_ue.mean():.1f} d_JAM={g.d_jam.mean():.1f} "
              f"SINRb={g.sinr_b.mean():.2f} jamLoss={g.jam_loss.mean():.2f}")


if __name__ == "__main__":
    main()

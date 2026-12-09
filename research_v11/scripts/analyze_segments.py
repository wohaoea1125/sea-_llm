#!/usr/bin/env python
"""通用分段指标分析器。

用法:
  python scripts/analyze_segments.py --run runs/v46_llm_anneal_1000_seed0 \
      --seg 1-40 41-80 81-120 121-160 161-200 201-287 \
      [--ref runs/v43_efly_w10_1000_seed0 --ref-seg 1-40 41-80 ...]

输出每段: 集数 / sojourn / 吞吐 / p95 / 飞行能耗 / 能量每 Mb,
若给了 --ref, 额外打印与参考 run 同段的配对差值(%).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

SOJ = "avg_completed_task_sojourn_s"
THR = "total_episode_throughput_mbits"
P95 = "episode_sojourn_p95_s"
REW = "uav_episode_reward"
EFL = "total_flight_energy_joules"    # 可能不存在, 做兜底
EMB = None


def load_run(run_dir):
    fs = [f for f in glob.glob(os.path.join(run_dir, "MAPPO*.csv"))]
    if not fs:
        sys.exit(f"[ERR] 没有找到 MAPPO*.csv: {run_dir}")
    f = max(fs, key=os.path.getmtime)
    d = pd.read_csv(f)
    return d, os.path.basename(f)


def find_col(d, cands):
    for c in cands:
        if c in d.columns:
            return c
    return None


def seg_stats(d, a, b):
    s = d[(d["episode"] >= a) & (d["episode"] <= b)]
    if len(s) == 0:
        return None
    out = {"n": len(s), "soj": s[SOJ].mean(), "thr": s[THR].mean()}
    out["p95"] = s[P95].mean() if P95 in s.columns else np.nan
    out["rew"] = s[REW].mean() if REW in s.columns else np.nan
    ec = find_col(d, ["total_flight_energy_joules", "avg_flight_energy_j"])
    out["efl"] = s[ec].mean() if ec else np.nan
    out["emb"] = (s[ec].mean() / s[THR].mean()) if ec else np.nan
    return out


def parse_seg(tok):
    a, b = tok.split("-")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seg", nargs="+", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ref-seg", nargs="+", default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    d, fn = load_run(args.run)
    print(f"[run] {args.run}  rows={len(d)}  file={fn}")
    lab = args.label or os.path.basename(args.run.rstrip("/\\"))
    segs = [parse_seg(t) for t in args.seg]
    segs = [s for s in segs if s[0] <= len(d)]

    rd = None
    if args.ref:
        rd, rfn = load_run(args.ref)
        print(f"[ref] {args.ref}  rows={len(rd)}  file={rfn}")
        if args.ref_seg:
            rsegs = [parse_seg(t) for t in args.ref_seg]
        else:
            rsegs = segs
    else:
        rsegs = [None] * len(segs)

    print(f"{'segment':>13} {'n':>5} {'soj':>8} {'thr':>7} {'p95':>7} {'Efly(kJ)':>9} {'J/Mb':>8} {'rew':>9}")
    for (a, b), rs in zip(segs, rsegs):
        st = seg_stats(d, a, b)
        if st is None:
            continue
        line = (f"{a:5d}-{b:<7d} {st['n']:5d} {st['soj']:8.3f} {st['thr']:7.1f} "
                f"{st['p95']:7.2f} {st['efl']/1000.0:9.1f} {st['emb']:8.1f} {st['rew']:9.4f}")
        if rd is not None and rs:
            r2 = seg_stats(rd, rs[0], rs[1])
            if r2:
                ds = (st["soj"] - r2["soj"]) / r2["soj"] * 100.0
                dt = (st["thr"] - r2["thr"]) / r2["thr"] * 100.0
                de = (st["emb"] - r2["emb"]) / r2["emb"] * 100.0 if r2["emb"] else np.nan
                line += f"   Δsoj={ds:+6.2f}%  Δthr={dt:+6.2f}%  ΔJ/Mb={de:+7.1f}%"
        print(line)


if __name__ == "__main__":
    main()

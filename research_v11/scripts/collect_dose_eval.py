#!/usr/bin/env python
"""批量跑"固定评测"并把剂量扫描的六项指标汇总成一张表。

对每个 (run, W, seed)：
  1. 调 scripts/evaluate_fixed_checkpoints.py，24 个配对种子（默认 98000-98023），
     冻结干扰机 ckpt，贪心动作；
  2. 从每个 ckpt 的 MAPPO*.csv 直接读**全量**指标（该脚本的 summary 只聚合 17 个键，
     拿不到尾部与能耗），算端到端 sojourn / p95 / ≤3 s / 飞行能耗 / J/Mb / LoS。

用法:
  python scripts/collect_dose_eval.py --out reports/semantic_audit_2026-12-09/dose_fixed_eval.csv \
      --ckpt 600 800 1000 --workers 3 \
      --runs v43_efly_w10_1000_seed0:1.0:0 v45_w0_1000_seed0:0.0:0 ...

  --runs 每项格式 "<run_dir_名字>:<W>:<seed>[:<已存在的评测目录名>]"
         第 4 段可选：复用已经跑过的评测目录（如 _feval_v43t_s0），避免重跑。
"""
import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "scripts" / "evaluate_fixed_checkpoints.py"
JAMMER = ROOT / "runs" / "v23_beta4_sim15_2000_seed0" / "ckpt" / "ckpt_ep02000.pt"

COLS = {
    "soj": "avg_completed_task_sojourn_s",
    "thr": "total_episode_throughput_mbits",
    "sim": "avg_episode_similarity",
    "los": "avg_los_ratio_b",
    "efly": "total_flight_energy_joules",
    "ecomp": "total_compute_energy_joules",
    "p50": "episode_sojourn_p50_s",
    "p95": "episode_sojourn_p95_s",
    "p99": "episode_sojourn_p99_s",
    "mx": "episode_sojourn_max_s",
    "le3": "episode_sojourn_frac_le_3s",
    "dly": "avg_episode_delay",
    "compl": "episode_task_completion_fraction",
    "backlog": "end_backlog_mbits",
    "ssr": "avg_ssr_msuts_per_s",
}


def run_eval(run: Path, ckpts, eval_seed, episodes, workers, eval_dir_name=None):
    out = ROOT / "runs" / (eval_dir_name or f"_feval_{run.name}")
    if not (out / "fixed_evaluation_summary.csv").exists():
        cmd = [sys.executable, str(EVAL),
               "--train-run", str(run),
               "--jammer-ckpt", str(JAMMER),
               "--output-dir", str(out),
               "--eval-seed", str(eval_seed),
               "--eval-episodes", str(episodes),
               "--workers", str(workers),
               "--checkpoint-episodes", *[str(c) for c in ckpts]]
        log = ROOT / "runs" / f"_feval_{run.name}.log"
        print(f"[eval] {run.name} -> {out.name} (log {log.name})", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=str(ROOT.parent), stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            raise RuntimeError(f"eval failed for {run.name}; see {log}")
    else:
        print(f"[eval] {run.name} 已有 summary, 跳过", flush=True)
    return out


def read_ckpt(out: Path, ep: int) -> dict:
    f = glob.glob(str(out / f"ep{ep:05d}" / "MAPPO*.csv"))
    if not f:
        raise FileNotFoundError(f"{out}/ep{ep:05d}/MAPPO*.csv")
    d = pd.read_csv(f[0])
    row = {"n": len(d)}
    for k, c in COLS.items():
        if c in d.columns:
            row[k] = float(d[c].mean())
    if "thr" in row:
        if "efly" in row:
            row["j_per_mb_flight"] = row["efly"] / row["thr"]
            row["j_per_mb_total"] = (row["efly"] + row.get("ecomp", 0.0)) / row["thr"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="<run>:<W>:<seed>")
    ap.add_argument("--ckpt", nargs="+", type=int, default=[600, 800, 1000])
    ap.add_argument("--eval-seed", type=int, default=98000)
    ap.add_argument("--eval-episodes", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for spec in args.runs:
        parts = spec.split(":")
        name, w, seed = parts[0], parts[1], parts[2]
        edir = parts[3] if len(parts) > 3 else None
        run = ROOT / "runs" / name
        if not run.is_dir():
            print(f"[skip] 不存在: {run}")
            continue
        out = run_eval(run, args.ckpt, args.eval_seed, args.eval_episodes, args.workers, edir)
        for ep in args.ckpt:
            try:
                r = read_ckpt(out, ep)
            except FileNotFoundError as exc:
                print(f"[warn] {exc}")
                continue
            r.update({"run": name, "W": float(w), "seed": int(seed), "ckpt": ep})
            rows.append(r)

    if not rows:
        sys.exit("[ERR] 没有评测结果")
    df = pd.DataFrame(rows)
    order = ["run", "W", "seed", "ckpt", "n", "soj", "p50", "p95", "p99", "mx", "le3",
             "thr", "compl", "sim", "los", "dly", "backlog", "ssr",
             "efly", "j_per_mb_flight", "j_per_mb_total", "ecomp"]
    df = df[[c for c in order if c in df.columns]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n[written] {out}  rows={len(df)}")
    show = [c for c in ("run", "W", "seed", "ckpt", "soj", "p95", "le3", "thr", "los",
                        "j_per_mb_flight", "j_per_mb_total") if c in df.columns]
    print(df[show].to_string(index=False))

    # 按 W 汇总（3 seed 配对均值 + s.e.m.）
    if df["seed"].nunique() > 1:
        print("\n=== 按 W 汇总（跨 seed，同 ckpt）===")
        agg = df.groupby(["W", "ckpt"]).agg(
            soj=("soj", "mean"), soj_se=("soj", "sem"),
            p95=("p95", "mean"), le3=("le3", "mean"),
            thr=("thr", "mean"), los=("los", "mean"),
            jmb=("j_per_mb_total", "mean"), jmb_se=("j_per_mb_total", "sem"),
            jmb_f=("j_per_mb_flight", "mean"),
            nseed=("soj", "size")).reset_index()
        print(agg.to_string(index=False))


if __name__ == "__main__":
    main()

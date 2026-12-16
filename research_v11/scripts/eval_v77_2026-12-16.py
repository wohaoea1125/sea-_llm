#!/usr/bin/env python
"""v77 选择性蒸馏实验：撤教师固定检查点评测。

对 A/B/C 三臂的 ep10/50/100/200 检查点，在相同冻结干扰机（v53 ep800）下，
以 48 个固定场景种子 98000-98047、贪心 UAV 策略（无教师、无 LLM）评测。
复用 scripts/evaluate_fixed_checkpoints.py；协议目录由 v55 配置去掉 LLM 标志生成。
已完成的 (arm, ckpt) 直接跳过（幂等）。

用法:  D:\\anaconda\\python.exe scripts/eval_v77_2026-12-16.py [--workers 2]
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = ROOT / "configs" / "v55_llm_v53_2000_seed0.json"
FROZEN_JAMMER = ROOT / "runs" / "v53_efly_w10_2000_seed0" / "ckpt" / "ckpt_ep00800.pt"
EVAL_SCRIPT = ROOT / "scripts" / "evaluate_fixed_checkpoints.py"
SEED0 = 98000
N_SEEDS = 48
CKPTS = [10, 50, 100, 200]
ARMS = {"A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0"}
COLS = {
    "reward": "uav_episode_reward",
    "ssr": "avg_ssr_msuts_per_s",
    "thr": "total_episode_throughput_mbits",
    "soj": "avg_completed_task_sojourn_s",
    "compl": "episode_task_completion_fraction",
    "efly": "total_flight_energy_joules",
    "delay": "avg_episode_delay",
    "sim": "avg_episode_similarity",
}
REP = ROOT / "reports" / "v77_selective_distill_2026-12-16"


def prep_proto(arm: str, run: str) -> Path:
    proto = ROOT / "runs" / f"_v77eval_proto_{arm}"
    ck_dir = proto / "ckpt"
    ck_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    cfg["experiment_name"] = f"v77_eval_{arm}"
    cfg["llm"]["use_llm_uav"] = False
    cfg["llm"]["use_llm_jammer"] = False
    (proto / "protocol_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for ep in CKPTS:
        src = ROOT / "runs" / run / "ckpt" / f"ckpt_ep{ep:05d}.pt"
        if not src.is_file():
            raise SystemExit(f"missing checkpoint {src}")
        dst = ck_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    return proto


def out_dir(arm: str) -> Path:
    return ROOT / "runs" / f"_v77eval_{arm}"


def run_eval(arm: str, run: str, workers: int) -> None:
    out = out_dir(arm)
    if (out / "fixed_evaluation_summary.csv").exists():
        print(f"[skip] {arm} already evaluated", flush=True)
        return
    if out.exists():
        shutil.rmtree(out)
    proto = prep_proto(arm, run)
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--train-run", str(proto),
        "--jammer-ckpt", str(FROZEN_JAMMER),
        "--output-dir", str(out),
        "--eval-seed", str(SEED0),
        "--eval-episodes", str(N_SEEDS),
        "--workers", str(workers),
        "--checkpoint-episodes", *[str(e) for e in CKPTS],
    ]
    print(f"[eval] {arm} <- {run}", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT.parent))
    if rc:
        raise SystemExit(f"eval failed for {arm}: rc={rc}")
    print(f"[done] {arm}", flush=True)


def per_seed(arm: str, ep: int) -> pd.DataFrame:
    f = glob.glob(str(out_dir(arm) / f"ep{ep:05d}" / "MAPPO*.csv"))
    if not f:
        return pd.DataFrame()
    d = pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)
    out = pd.DataFrame({"seed": SEED0 + np.arange(len(d))})
    for k, c in COLS.items():
        out[k] = d[c].values
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    args = ap.parse_args()

    for a in args.arms:
        run_eval(a, ARMS[a], args.workers)

    REP.mkdir(parents=True, exist_ok=True)
    rows, prow = [], []
    tables = {(a, ep): per_seed(a, ep) for a in args.arms for ep in CKPTS}
    for a in args.arms:
        for ep in CKPTS:
            d = tables[(a, ep)]
            if d.empty:
                continue
            d.to_csv(REP / f"evalseeds_{a}_ep{ep:05d}.csv", index=False)
            r = {"arm": a, "checkpoint_episode": ep, "n": len(d)}
            for k in COLS:
                r[k] = float(d[k].mean())
                r[k + "_se"] = float(d[k].std(ddof=1) / np.sqrt(len(d)))
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(REP / "fixed_eval_summary.csv", index=False)
    print("\n=== v77 fixed-checkpoint greedy eval (48 seeds, frozen jammer, no teacher) ===")
    print(summ[["arm", "checkpoint_episode", "n", "reward", "reward_se", "ssr", "thr",
                "soj", "compl", "efly", "delay", "sim"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # paired diffs vs A at same ckpt & seed
    for a in [x for x in args.arms if x != "A"]:
        for ep in CKPTS:
            da, db = tables[(a, ep)], tables[("A", ep)]
            if da.empty or db.empty:
                continue
            m = da.set_index("seed").join(db.set_index("seed"), lsuffix="_a", rsuffix="_A")
            r = {"arm": a, "vs": "A", "checkpoint_episode": ep}
            for k in COLS:
                diff = m[f"{k}_a"] - m[f"{k}_A"]
                r[f"d_{k}"] = float(diff.mean())
                r[f"d_{k}_pct"] = float(diff.mean() / m[f"{k}_A"].mean() * 100.0)
                sd = diff.std(ddof=1)
                r[f"t_{k}"] = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else float("nan")
            prow.append(r)
    if prow:
        pdiff = pd.DataFrame(prow)
        pdiff.to_csv(REP / "fixed_eval_paired_vs_A.csv", index=False)
        print("\n=== paired vs A ===")
        print(pdiff[["arm", "checkpoint_episode", "d_reward", "d_reward_pct", "t_reward",
                     "d_ssr_pct", "d_thr_pct", "d_soj_pct", "d_efly_pct"]]
              .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
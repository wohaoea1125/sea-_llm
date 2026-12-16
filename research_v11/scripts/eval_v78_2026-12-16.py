#!/usr/bin/env python
"""v78 teacher-removed fixed-checkpoint evaluation for arms A-F (greedy + stochastic).

Protocol identical to v77 eval: v55 config with LLM flags stripped
(use_llm_uav=False, use_llm_jammer=False), frozen DDQN jammer
(v53 ep800), 48 fixed scenario seeds 98000-98047 (reset seeds 98001-98048),
80 steps/episode, checkpoints ep 10/50/100/150/200.

Two evaluation modes, pre-registered (experiment_log section 82):
  greedy      : UE head argmax + continuous head deterministic mean
  stochastic  : UE head sampled (T=1) + continuous head sampled
Primary endpoint (pre-registered): teacher-removed GREEDY reward at ep200.
Secondary: stochastic reward at ep200, all checkpoints, physical metrics.

For A/B/C the training checkpoints are the stored v77 runs (validated
bit-equivalent code path, see stage2 grad_diag ckpt check); D/E/F use
runs/v78_{D,E,F}_seed0. Outputs:
  runs/_v78eval_{arm}_{mode}/ep{00010,...}/
  reports/v78_2026-12-16/stage3_eval/evalseeds_{mode}_{arm}_ep{XXXXX}.csv
  reports/v78_2026-12-16/stage3_eval/fixed_eval_{mode}_summary.csv
  reports/v78_2026-12-16/stage3_eval/fixed_eval_{mode}_paired.csv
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
CKPTS = [10, 50, 100, 150, 200]
ARMS = {
    "A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0",
    "D": "v78_D_seed0", "E": "v78_E_seed0", "F": "v78_F_seed0",
}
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
REP = ROOT / "reports" / "v78_2026-12-16" / "stage3_eval"
PAIRS = [("B", "A"), ("C", "A"), ("D", "A"), ("E", "A"), ("F", "A"),
         ("C", "D"), ("C", "E"), ("F", "C"), ("C", "B"), ("D", "B")]


def prep_proto(arm: str, run: str, mode: str) -> Path:
    proto = ROOT / "runs" / f"_v78eval_proto_{arm}"
    ck_dir = proto / "ckpt"
    ck_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = proto / "protocol_resolved.json"
    if not cfg_p.exists():
        cfg = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
        cfg["experiment_name"] = f"v78_eval_{arm}"
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = False
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for ep in CKPTS:
        src = ROOT / "runs" / run / "ckpt" / f"ckpt_ep{ep:05d}.pt"
        if not src.is_file():
            raise SystemExit(f"missing checkpoint {src}")
        dst = ck_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return proto


def out_dir(arm: str, mode: str) -> Path:
    return ROOT / "runs" / f"_v78eval_{arm}_{mode}"


def run_eval(arm: str, mode: str, workers: int, ckpts) -> None:
    out = out_dir(arm, mode)
    if (out / "fixed_evaluation_summary.csv").exists():
        print(f"[skip] {arm} {mode} already evaluated", flush=True)
        return
    if out.exists():
        shutil.rmtree(out)
    proto = prep_proto(arm, ARMS[arm], mode)
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--train-run", str(proto),
        "--jammer-ckpt", str(FROZEN_JAMMER),
        "--output-dir", str(out),
        "--eval-seed", str(SEED0),
        "--eval-episodes", str(N_SEEDS),
        "--workers", str(workers),
        "--checkpoint-episodes", *[str(e) for e in ckpts],
    ]
    if mode == "stochastic":
        cmd.append("--stochastic-uav")
    print(f"[eval] {arm} {mode} <- {ARMS[arm]} ckpts={list(ckpts)}", flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT.parent))
    if rc:
        raise SystemExit(f"eval failed for {arm} {mode}: rc={rc}")
    print(f"[done] {arm} {mode}", flush=True)


def per_seed(arm: str, mode: str, ep: int) -> pd.DataFrame:
    f = glob.glob(str(out_dir(arm, mode) / f"ep{ep:05d}" / "MAPPO*.csv"))
    if not f:
        return pd.DataFrame()
    d = pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)
    out = pd.DataFrame({"seed": SEED0 + np.arange(len(d))})
    for k, c in COLS.items():
        out[k] = d[c].values
    return out


def summarize(arms, modes, ckpts) -> None:
    REP.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        rows, prow, tables = [], [], {}
        for a in arms:
            for ep in ckpts:
                d = per_seed(a, mode, ep)
                tables[(a, ep)] = d
                if d.empty:
                    continue
                d.to_csv(REP / f"evalseeds_{mode}_{a}_ep{ep:05d}.csv", index=False)
                r = {"arm": a, "checkpoint_episode": ep, "n": len(d), "mode": mode}
                for k in COLS:
                    r[k] = float(d[k].mean())
                    r[k + "_se"] = float(d[k].std(ddof=1) / np.sqrt(len(d)))
                rows.append(r)
        summ = pd.DataFrame(rows)
        if summ.empty:
            continue
        summ.to_csv(REP / f"fixed_eval_{mode}_summary.csv", index=False)
        print(f"\n=== v78 {mode} eval (48 seeds, frozen jammer, no teacher) ===")
        print(summ[["arm", "checkpoint_episode", "n", "reward", "reward_se", "ssr", "thr",
                    "soj", "compl", "efly", "delay", "sim"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        for (a, b) in PAIRS:
            for ep in ckpts:
                da, db = tables[(a, ep)], tables[(b, ep)]
                if da.empty or db.empty:
                    continue
                m = da.set_index("seed").join(db.set_index("seed"), lsuffix="_a", rsuffix="_b")
                r = {"arm": a, "vs": b, "checkpoint_episode": ep, "mode": mode}
                for k in COLS:
                    diff = m[f"{k}_a"] - m[f"{k}_b"]
                    r[f"d_{k}"] = float(diff.mean())
                    sd = diff.std(ddof=1)
                    r[f"t_{k}"] = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else float("nan")
                prow.append(r)
        if prow:
            pdiff = pd.DataFrame(prow)
            pdiff.to_csv(REP / f"fixed_eval_{mode}_paired.csv", index=False)
            print(f"\n=== {mode} paired diffs ===")
            print(pdiff[["arm", "vs", "checkpoint_episode", "d_reward", "t_reward",
                         "d_ssr", "d_thr", "d_soj", "d_efly"]]
                  .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--modes", nargs="*", default=["greedy", "stochastic"])
    ap.add_argument("--ckpts", type=int, nargs="*", default=CKPTS)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if not args.summarize_only:
        for mode in args.modes:
            for a in args.arms:
                run_eval(a, mode, args.workers, args.ckpts)
    summarize(list(ARMS), args.modes, args.ckpts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
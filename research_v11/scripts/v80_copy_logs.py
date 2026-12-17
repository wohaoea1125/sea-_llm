#!/usr/bin/env python
"""Copy compact raw training logs/configs for v80 report (exclude huge link_diag)."""
from __future__ import annotations
import glob, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v80_2026-12-17" / "train_logs"
REP.mkdir(parents=True, exist_ok=True)
ARMS = ["A", "FDecay"]
SEEDS = [0, 1, 2]
for arm in ARMS:
    for seed in SEEDS:
        src = ROOT / "runs" / f"v80_{arm}_seed{seed}"
        dst = REP / f"{arm}_seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        for pat in ["MAPPO_DDQN_LLM_*.csv", "diag_ppo_LLM_*.csv", "grad_diag_long.csv",
                    "selective_diag_*.csv", "v80_config.json", "resolved_runner.yaml"]:
            for f in glob.glob(str(src / pat)):
                shutil.copy2(f, dst / Path(f).name)
        outp = ROOT / "runs" / f"_v80_{arm}_seed{seed}.out"
        if outp.exists():
            shutil.copy2(outp, dst / "train_stdout.log")
print(f"[v80-copy] wrote compact logs to {REP}")
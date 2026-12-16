#!/usr/bin/env python
"""v79 Stage 1: complete D/E/F 4-combination action-head diagnostics and
F temperature scan/confirmation on the frozen ep10/50/100/200 checkpoints.

Reuses the v78 zero-training harness (frozen DDQN jammer, teacher removed,
identical paired eval scenes).  A/B/C rows from the v78 diagnostic are kept in
reports/v78_2026-12-16/stage1_diag/ and compared during analysis.

Protocol:
  factorial    : 48 paired seeds 98001..98048, 4 checkpoints, 4 combos
                 (UE argmax/temp T=1) x (continuous det/stoch)
  temp_search  : diagnostic scenes 97001..97020, F only (optionally --arms),
                 temps 0.1 0.25 0.5 0.75 1.0 1.5 + argmax, cont det
  temp_confirm : independent scenes 97501..97540, same temps, cont det
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v78_diag_stage1 as S  # noqa: E402

ALL_RUNS = {
    "A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0",
    "D": "v78_D_seed0", "E": "v78_E_seed0", "F": "v78_F_seed0",
}
ALL_PROTOS = {
    a: ROOT / "runs" / (f"_v77eval_proto_{a}" if a in ("A", "B", "C")
                        else f"_v78eval_proto_{a}") / "protocol_resolved.json"
    for a in ALL_RUNS
}
# Patch the imported harness at module import time.  With multiprocessing
# "spawn" the child re-imports this main module, so the patch is applied in
# every worker before S._worker / S._get_runner touch RUNS / PROTOS.
S.RUNS = dict(ALL_RUNS)
S.PROTOS = dict(ALL_PROTOS)
S.SCRATCH = ROOT / "runs" / "_v79_diag_ctx"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["factorial", "temp_search", "temp_confirm"], required=True)
    ap.add_argument("--arms", type=str, default="D,E,F")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        assert arm in ALL_RUNS, arm
        assert Path(ALL_PROTOS[arm]).exists(), ALL_PROTOS[arm]
    rep = ROOT / "reports" / "v79_2026-12-16" / "stage1_diag"
    rep.mkdir(parents=True, exist_ok=True)
    ckpts = [10, 50, 100, 200]
    tasks = []
    if a.part == "factorial":
        seeds = [98001] if a.smoke else list(range(98001, 98049))
        for arm in arms:
            for ck in ckpts:
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                tasks.append((arm, ck, "argmax", 1.0, "stoch", seeds))
                tasks.append((arm, ck, "temp", 1.0, "det", seeds))
                tasks.append((arm, ck, "temp", 1.0, "stoch", seeds))
        out = Path(a.out) if a.out else rep / "factorial_DEF_4combo_48seeds.csv"
    elif a.part == "temp_search":
        seeds = [97001] if a.smoke else list(range(97001, 97021))
        temps = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
        for arm in arms:
            for ck in ckpts:
                if a.smoke:
                    ckpts_use = [200]
                    break
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, ck, "temp", T, "det", seeds))
        if a.smoke:
            for arm in arms:
                tasks.append((arm, 200, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, 200, "temp", T, "det", seeds))
        out = Path(a.out) if a.out else rep / "F_temp_search_20seeds.csv"
    else:
        seeds = [97501] if a.smoke else list(range(97501, 97541))
        temps = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
        for arm in arms:
            for ck in ckpts:
                if a.smoke:
                    break
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, ck, "temp", T, "det", seeds))
        if a.smoke:
            for arm in arms:
                tasks.append((arm, 200, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, 200, "temp", T, "det", seeds))
        out = Path(a.out) if a.out else rep / "F_temp_confirm_40seeds.csv"
    print(f"[{a.part}] arms={arms} tasks={len(tasks)} workers={a.workers} out={out}", flush=True)
    S.run_tasks(tasks, a.workers, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
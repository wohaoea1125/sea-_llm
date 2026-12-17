#!/usr/bin/env python
"""Run v80 A/FDecay multi-seed suite with a bounded worker pool.

Default: seeds 0,1,2; arms A,FDecay; 2 concurrent training processes.
Each process gets its own run directory, stdout/stderr file and Python RNG seed.
The launcher is idempotent: runs whose stdout already contains
"[END] training completed" are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_dir(arm: str, seed: int) -> Path:
    return ROOT / "runs" / f"v80_{arm}_seed{seed}"


def out_path(arm: str, seed: int) -> Path:
    return ROOT / "runs" / f"_v80_{arm}_seed{seed}.out"


def is_done(arm: str, seed: int) -> bool:
    p = out_path(arm, seed)
    if not p.exists():
        return False
    txt = p.read_text(encoding="utf-8", errors="ignore")
    return "[END] training completed" in txt


def launch(arm: str, seed: int) -> subprocess.Popen:
    out = out_path(arm, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = [PY, "-u", str(ROOT / "scripts" / "run_v80_multiseed.py"),
           "--arm", arm, "--seed", str(seed),
           "--out", str(run_dir(arm, seed)),
           "--final-episode", "2000", "--ckpt-every", "100",
           "--milestones", "100,200,300,400,500,750,1000,1250,1500,1750,2000"]
    f = open(out, "w", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    p._out_file = f  # type: ignore[attr-defined]
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=["A", "FDecay"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(arm, s) for s in a.seeds for arm in a.arms]
    pending = [j for j in jobs if not is_done(*j)]
    running: dict[tuple[str, int], subprocess.Popen] = {}
    status_path = ROOT / "reports" / "v80_2026-12-17" / "train_suite_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = [j for j in jobs if is_done(*j)]
    print(f"[suite] jobs={jobs} already_done={done} pending={pending} workers={a.workers}", flush=True)
    while pending or running:
        while pending and len(running) < a.workers:
            arm, s = pending.pop(0)
            try:
                p = launch(arm, s)
                running[(arm, s)] = p
                print(f"[suite] started {arm} seed{s} pid={p.pid} at t={time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"[suite] FAILED to start {arm} seed{s}: {e}", flush=True)
        time.sleep(10)
        for j, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                arm, s = j
                try:
                    p._out_file.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
                running.pop(j, None)
                ok = is_done(arm, s)
                print(f"[suite] finished {arm} seed{s} rc={rc} ok={ok} t={time.time()-t0:.0f}s", flush=True)
                status = {"elapsed_s": time.time() - t0, "jobs": jobs,
                          "done": [f"{x}_{y}" for x, y in done + [j] if is_done(x, y)],
                          "running": [f"{x}_{y}" for x, y in running],
                          "pending": [f"{x}_{y}" for x, y in pending]}
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        status = {"elapsed_s": time.time() - t0, "jobs": jobs,
                  "done": [f"{x}_{y}" for x, y in jobs if is_done(x, y)],
                  "running": [f"{x}_{y}" for x, y in running],
                  "pending": [f"{x}_{y}" for x, y in pending]}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"[suite] all done in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
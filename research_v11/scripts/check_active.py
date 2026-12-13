#!/usr/bin/env python
"""Progress watcher for whatever is currently running, without a hard-coded arm list.

`check_jam_scan.py` enumerates the six dose-scan arms by name, so it goes blind
the moment a new recipe is launched.  This one just walks `runs/*/`, keeps every
directory whose CSV was touched in the last N hours, and reports it.  That is
what the hourly patrol needs: it must not care *which* arm is running.

Usage
-----
    /d/anaconda/python.exe scripts/check_active.py [--hours 6] [--json]

Health rules (same as the patrol prompt, restated here so the script and the
prompt cannot drift apart):
  * `Traceback` in the run's `.log`           -> report the tail, arm is suspect
  * `[LLM] ... fallback` in an LLM arm        -> prior degraded, arm is void
  * process count 0 while episode < target    -> the arm died; do not restart
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")

# Columns worth showing when present; every one of them has bitten us before.
WANT = [
    ("uav_episode_reward", "reward", 1),
    ("total_episode_throughput_mbits", "thr_Mb", 1),
    ("avg_episode_delay", "delay", 3),
    ("avg_episode_similarity", "sim", 3),
    ("avg_ssr_msuts_per_s", "SSR", 3),
    ("total_flight_energy_joules", "fly_J", 0),
    ("episode_task_completion_fraction", "compl", 3),
]


def _log_for(run_dir: str) -> str | None:
    """Find the log that belongs to this arm (either `<runs>/_<arm>.log` or inside).

    Launch wrappers do not have to agree with the run directory name, so also try
    the leading token of the directory (`v62_u50_nollm_2000_seed0` -> `_v62_s0.log`).
    """
    name = os.path.basename(run_dir)
    cands = [os.path.join(RUNS, f"_{name}.log")]
    token = name.split("_")[0]
    cands += sorted(glob.glob(os.path.join(RUNS, f"_{token}*.log")),
                    key=os.path.getmtime, reverse=True)
    cands += glob.glob(os.path.join(run_dir, "*.log"))
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def _health(run_dir: str) -> tuple[str, str]:
    log = _log_for(run_dir)
    if not log:
        return "no-log", ""
    try:
        with open(log, "r", encoding="utf-8", errors="replace") as fh:
            tail = fh.readlines()[-400:]
    except OSError as exc:
        return f"unreadable({exc.__class__.__name__})", ""
    blob = "".join(tail)
    note = ""
    if "Traceback" in blob:
        return "TRACEBACK", tail[-1][-160:].strip()
    for line in tail:
        if "fallback used" in line:
            note = line.strip()[:120]
            return "LLM-FALLBACK", note
    return "ok", note


def scan(hours: float) -> list[dict]:
    import pandas as pd

    cutoff = time.time() - hours * 3600
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(run_dir):
            continue
        csvs = glob.glob(os.path.join(run_dir, "MAPPO_*.csv"))
        if not csvs:
            continue
        newest = max(os.path.getmtime(c) for c in csvs)
        if newest < cutoff:
            continue
        try:
            df = pd.read_csv(csvs[0])
        except Exception:
            continue
        if df.empty:
            continue
        tail = df.tail(20)
        row = {
            "arm": os.path.basename(run_dir),
            "episode": int(df["episode"].max()),
            "age_min": round((time.time() - newest) / 60.0, 1),
        }
        for col, label, nd in WANT:
            if col in tail:
                row[label] = round(float(tail[col].mean()), nd)
        status, note = _health(run_dir)
        row["health"] = status
        if note:
            row["note"] = note
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0,
                    help="only show arms whose CSV changed within this window")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    rows = scan(a.hours)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print(f"[active] 最近 {a.hours:g} h 内没有臂在写 CSV")
        return 0

    head = f"{'arm':34s} {'ep':>5s} {'age_m':>6s} {'reward':>8s} {'thr_Mb':>7s} " \
           f"{'delay':>6s} {'sim':>6s} {'SSR':>6s} {'fly_J':>7s} {'compl':>6s}  health"
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['arm'][:34]:34s} {r['episode']:5d} {r['age_min']:6.1f} "
              f"{r.get('reward', float('nan')):8.1f} {r.get('thr_Mb', float('nan')):7.1f} "
              f"{r.get('delay', float('nan')):6.3f} {r.get('sim', float('nan')):6.3f} "
              f"{r.get('SSR', float('nan')):6.3f} {r.get('fly_J', float('nan')):7.0f} "
              f"{r.get('compl', float('nan')):6.3f}  {r['health']}"
              + (f" | {r['note']}" if r.get("note") else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

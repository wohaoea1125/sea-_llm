"""Watchdog for the pre-registered three-point design (see experiment_log.md §36).

Phase A: wait for v53 (W_V4_EFLIGHT=1.0) x 3 seeds to finish 2000 episodes.
Phase B: start v54 (W_V4_EFLIGHT=0) x 3 seeds via schtasks once memory allows.
Phase C: wait for v54 to finish, then write the DONE marker and exit.

Heartbeat is appended to runs/_watch_v53_v54.txt (last 400 lines kept) so the
hourly inspection automation / the operator can read progress without touching
the training processes.

Usage:
    /d/anaconda/python.exe scripts/watch_v53_v54.py
"""
from __future__ import annotations

import glob
import os
import subprocess
import time
from datetime import datetime

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
HEARTBEAT = os.path.join(RUNS, "_watch_v53_v54.txt")
DONE = os.path.join(RUNS, "_POINT_DESIGN_DONE.txt")

TARGET_EP = 2000
STALE_SEC = 420          # a live arm writes its CSV far more often than this
MEM_GATE_GB = 3.0        # do not start v54 until v53 has released its memory
POLL_SEC = 60

PHASES = {
    "v53": ([f"v53_efly_w10_2000_seed{s}" for s in range(3)],
            [f"mappo_v53_s{s}" for s in range(3)]),
    "v54": ([f"v54_efly_w00_2000_seed{s}" for s in range(3)],
            [f"mappo_v54_s{s}" for s in range(3)]),
}


def arm_stats(run_name: str) -> tuple[int, float]:
    """Return (episodes written, age of newest csv in seconds)."""
    pats = [os.path.join(RUNS, run_name, "MAPPO_DDQN*.csv"),
            os.path.join(RUNS, run_name, "*.csv")]
    newest = 0.0
    eps = 0
    for pat in pats:
        for f in glob.glob(pat):
            if "link_diag" in f or "diag_ppo" in f:
                continue
            try:
                with open(f, "rb") as fh:
                    eps = max(eps, max(0, sum(1 for _ in fh) - 1))
                newest = max(newest, os.path.getmtime(f))
            except OSError:
                pass
    age = (time.time() - newest) if newest else 1e9
    return eps, age


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        hist = []
        if os.path.exists(HEARTBEAT):
            with open(HEARTBEAT, "r", encoding="utf-8") as fh:
                hist = fh.read().splitlines()[-400:]
        hist.append(line)
        with open(HEARTBEAT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(hist) + "\n")
    except OSError:
        pass


def start_task(name: str) -> None:
    """NOTE: schtasks.exe is on the sandbox program blacklist, so the launch step
    can only be done from the PowerShell tool (`Start-ScheduledTask`).  Running
    this watchdog with --phase v54 therefore only monitors, it never launches.
    """
    r = subprocess.run(["schtasks", "/run", "/tn", name],
                       capture_output=True, text=True,
                       encoding="gbk", errors="replace")
    ok = r.returncode == 0 and "ERROR" not in (r.stdout + r.stderr).upper()
    log(f"start {name} -> {'OK' if ok else 'FAIL: ' + (r.stdout + r.stderr).strip()}")


def phase_done(run_names: list[str]) -> bool:
    for rn in run_names:
        eps, age = arm_stats(rn)
        ck = os.path.join(RUNS, rn, "ckpt", f"ckpt_ep{TARGET_EP:05d}.pt")
        if not (eps >= TARGET_EP or (os.path.exists(ck) and age > STALE_SEC)):
            return False
    return True


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("auto", "v53", "v54"), default="auto",
                    help="'v54' = monitor only (the launch is done by hand)")
    args = ap.parse_args()

    log(f"watchdog started (phase {args.phase})")
    started_v54 = (args.phase == "v54")
    if started_v54:
        log("mode: monitor-only, v54 assumed already running")

    while True:
        stats = {rn: arm_stats(rn) for rn in PHASES["v53"][0] + PHASES["v54"][0]}
        mem = psutil.virtual_memory()
        avail_gb = mem.available / 2 ** 30

        if not started_v54:
            parts = [f"{rn.replace('v53_efly_w10_2000_seed', 's')} ep={e} age={a:.0f}s"
                     for rn, (e, a) in stats.items() if rn.startswith("v53")]
            log(" | ".join(parts) + f" | avail={avail_gb:.1f}GB")

            if phase_done(PHASES["v53"][0]):
                log("v53 ALL DONE -> waiting 90s for processes to release memory")
                time.sleep(90)
                mem = psutil.virtual_memory()
                avail_gb = mem.available / 2 ** 30
                log(f"avail after release = {avail_gb:.1f}GB (gate {MEM_GATE_GB}GB)")
                if avail_gb < MEM_GATE_GB:
                    log("memory gate not met, re-checking next cycle")
                else:
                    for tn in PHASES["v54"][1]:
                        start_task(tn)
                        time.sleep(20)
                    started_v54 = True
                    log("phase B: v54 launched")
        else:
            if os.path.exists(DONE):
                log("DONE marker already present, exiting")
                return
            parts = [f"{rn.replace('v54_efly_w00_2000_seed', 's')} ep={e} age={a:.0f}s"
                     for rn, (e, a) in stats.items() if rn.startswith("v54")]
            log(" | ".join(parts) + f" | avail={avail_gb:.1f}GB")
            if phase_done(PHASES["v54"][0]):
                with open(DONE, "w", encoding="utf-8") as fh:
                    fh.write(f"v53 + v54 finished at {datetime.now():%Y-%m-%d %H:%M:%S}\n")
                log("v54 ALL DONE -> wrote DONE marker, watchdog exiting")
                return

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    main()

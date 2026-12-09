"""One-shot training progress probe for research_v11.

Prints a compact status block for every run that is either (a) the newest dir or
(b) has fewer rows than its requested episode count. Designed to be called by an
hourly automation, so it must be fast, read-only and never crash on partial CSVs.

Usage:
    python scripts/check_progress.py            # all active runs
    python scripts/check_progress.py --all      # include finished ones too
"""
import argparse
import glob
import os
import sys
import time
from datetime import datetime

import pandas as pd

KEY = [
    ("avg_semantic_k", "k", "{:6.2f}"),
    ("avg_episode_similarity", "sim", "{:.4f}"),
    ("avg_ssr_msuts_per_s", "SSR", "{:.3f}"),
    ("avg_completed_task_sojourn_s", "soj", "{:.3f}"),
    ("total_episode_throughput_mbits", "thr", "{:.1f}"),
    ("end_backlog_mbits", "blg", "{:.2f}"),
    ("episode_task_completion_fraction", "comp", "{:.4f}"),
]


def read_csv_safe(path):
    """Tolerate a CSV that is being appended to right now."""
    for _ in range(3):
        try:
            d = pd.read_csv(path)
            if len(d):
                return d.sort_values("episode").reset_index(drop=True)
        except Exception:
            pass
        time.sleep(0.6)
    return None


def requested_episodes(run_dir):
    """Best-effort: read max_train_episodes from the resolved yaml."""
    for name in ("resolved_runner.yaml", "resolved_runner.json"):
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            continue
        try:
            txt = open(p, "r", encoding="utf-8", errors="ignore").read()
            for line in txt.splitlines():
                if "max_train_episodes" in line:
                    return int(float(line.split(":")[-1].strip().strip(",")))
        except Exception:
            pass
    return None


def report_run(run_dir, show_finished):
    csvs = sorted(glob.glob(os.path.join(run_dir, "MAPPO_DDQN*.csv")))
    if not csvs:
        return False
    d = read_csv_safe(csvs[0])
    if d is None:
        print("  [%s] CSV unreadable right now" % os.path.basename(run_dir))
        return True

    n = len(d)
    want = requested_episodes(run_dir)
    log = run_dir.rstrip("/\\") + ".log"
    log_txt = ""
    if os.path.exists(log):
        try:
            log_txt = open(log, "r", encoding="utf-8", errors="ignore").read()
        except Exception:
            pass
    ended = "[END] training completed" in log_txt
    if ended and not show_finished:
        return False

    print("== %s  (%d%s episodes)" % (os.path.basename(run_dir), n,
                                      "" if want is None else "/%d" % want))
    tail = d.tail(50)
    last200 = d.tail(200)
    cells = []
    for col, short, fmt in KEY:
        if col in d.columns:
            cells.append("%s=%s" % (short, fmt.format(tail[col].mean())))
    print("  last50 : " + "  ".join(cells))
    cells = []
    for col, short, fmt in KEY:
        if col in d.columns:
            cells.append("%s=%s" % (short, fmt.format(last200[col].mean())))
    print("  last200: " + "  ".join(cells))

    # LLM health
    if "[LLM-UAV]" in log_txt or "[LLM]" in log_txt:
        n_plan = log_txt.count("[LLM-UAV]")
        n_fb = log_txt.lower().count("fallback_plan")
        n_deny = log_txt.count("AccessDenied") + log_txt.count("403 Client")
        print("  llm    : plans=%d  fallback=%d  denied=%d  (%.2f plans/ep)"
              % (n_plan, n_fb, n_deny, n_plan / max(n, 1)))

    # progress / ETA
    if ended:
        m = log_txt.split("[END] training completed in ")[-1].split(" ")[0]
        print("  STATE  : FINISHED in %s min" % m)
        return True

    if want and n < want:
        # rate from file mtime vs process start is unreliable; use CSV mtime spread
        try:
            t0 = os.path.getctime(csvs[0])
            t1 = time.time()
            stale = t1 - os.path.getmtime(csvs[0])
            per = (t1 - t0) / max(n, 1)
            eta = datetime.fromtimestamp(t1 + per * (want - n)).strftime("%H:%M")
            if stale > 300:
                print("  STATE  : STALLED  %d/%d (%.1f%%)  CSV 已 %.0f min 无写入"
                      "  (进程可能已退出)" % (n, want, 100.0 * n / want, stale / 60.0))
            else:
                print("  STATE  : RUNNING  %d/%d (%.1f%%)  %.3f min/ep  ETA ~%s"
                      % (n, want, 100.0 * n / want, per / 60.0, eta))
        except Exception:
            print("  STATE  : RUNNING  %d/%d" % (n, want))
    else:
        print("  STATE  : RUNNING or stalled (no episode target found)")
    err = run_dir.rstrip("/\\") + ".err"
    if os.path.exists(err) and os.path.getsize(err) > 0:
        tail_err = open(err, "r", encoding="utf-8", errors="ignore").read()[-400:]
        print("  stderr : " + tail_err.strip().replace("\n", " | "))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also show finished runs")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()

    def freshness(p):
        """Dir mtime only changes on file create/delete, so an arm that keeps
        appending to its CSV looks 'old'. Prefer the newest child file, which
        does track writes."""
        t = os.path.getmtime(p)
        for f in glob.glob(os.path.join(p, "*.csv")):
            try:
                t = max(t, os.path.getmtime(f))
            except OSError:
                pass
        return t

    runs = os.path.join(a.root, "runs")
    dirs = [p for p in glob.glob(os.path.join(runs, "*")) if os.path.isdir(p)]
    dirs.sort(key=freshness, reverse=True)

    active = 0
    print("=== research_v11 progress  %s ===" % datetime.now().strftime("%Y-%m-%d %H:%M"))
    for p in dirs[:12]:
        try:
            if report_run(p, a.all):
                active += 1
                print()
        except Exception as e:
            print("  [%s] probe failed: %s" % (os.path.basename(p), e))
    if active == 0:
        print("(no active run; pass --all to inspect finished ones)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
import io
import os
import sys
import time
from datetime import datetime


class _Tee:
    """Mirror stdout into a buffer so one call both prints and records."""

    def __init__(self, real, buf):
        self.real = real
        self.buf = buf

    def write(self, s):
        self.real.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.real.flush()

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


def find_log(run_dir):
    """Locate the training log for a run directory.

    Historically the log lives next to the run dir as '<rundir>.log', but the
    scheduled-task bat files write 'runs/_<short>.log' (e.g. runs/_r2.log).
    Missing this made every arm look un-ended, which silently hid the real
    [END] marker and made finished runs report as 'RUNNING or stalled'.
    """
    base = run_dir.rstrip("/\\")
    parent = os.path.dirname(base)
    name = os.path.basename(base)
    cands = [base + ".log", os.path.join(parent, "_%s.log" % name.split("_")[0])]
    cands += sorted(glob.glob(os.path.join(parent, "_%s*.log" % name.split("_")[0])))
    for c in cands:
        if c and os.path.exists(c):
            try:
                return c, open(c, "r", encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
    return None, ""


_CMDLINES = None


def running_cmdlines(force=False):
    """One snapshot of every live process command line (psutil, best effort)."""
    global _CMDLINES
    if _CMDLINES is not None and not force:
        return _CMDLINES
    out = []
    try:
        import psutil
        for p in psutil.process_iter(["cmdline"]):
            try:
                cl = p.info.get("cmdline") or []
                if cl:
                    out.append(" ".join(cl))
            except Exception:
                pass
    except Exception:
        pass
    _CMDLINES = out
    return out


def is_alive(run_dir):
    """True if some python process mentions this run directory on its command line."""
    token = os.path.basename(run_dir.rstrip("/\\"))
    return any(token in cl for cl in running_cmdlines())


def effective_target(run_dir, want):
    """Honour --stop-after / --stop_after_episodes.

    resolved_runner.yaml keeps max_train_episodes=2000 even when the launcher
    passes --stop-after 150, so the ETA would be 13x too far out and every
    short probe arm looked like a 2000-episode run.
    """
    token = os.path.basename(run_dir.rstrip("/\\"))
    for cl in running_cmdlines():
        if token not in cl:
            continue
        parts = cl.split()
        for i, p in enumerate(parts):
            if p in ("--stop-after", "--stop_after_episodes") and i + 1 < len(parts):
                try:
                    v = int(float(parts[i + 1]))
                    return v if want is None else min(want, v)
                except (ValueError, TypeError):
                    pass
    return want


def report_run(run_dir, show_finished):
    csvs = sorted(glob.glob(os.path.join(run_dir, "MAPPO_DDQN*.csv")))
    if not csvs:
        return False
    d = read_csv_safe(csvs[0])
    if d is None:
        print("  [%s] CSV unreadable right now" % os.path.basename(run_dir))
        return True

    n = len(d)
    want = effective_target(run_dir, requested_episodes(run_dir))
    log, log_txt = find_log(run_dir)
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

    if want and n >= want:
        print("  STATE  : DONE  %d/%d (100%%)  CSV 完整%s"
              % (n, want, "" if ended else "，日志缺 [END] 行"))
    elif want and n < want:
        # rate from file mtime vs process start is unreliable; use CSV mtime spread
        try:
            t0 = os.path.getctime(csvs[0])
            t1 = time.time()
            stale = t1 - os.path.getmtime(csvs[0])
            per = (t1 - t0) / max(n, 1)
            eta = datetime.fromtimestamp(t1 + per * (want - n)).strftime("%H:%M")
            if stale > 300:
                print("  STATE  : STALLED  %d/%d (%.1f%%)  CSV 已 %.0f min 无写入"
                      "  (进程%s)" % (n, want, 100.0 * n / want, stale / 60.0,
                                    "仍在，疑似卡住" if is_alive(run_dir) else "已退出"))
            else:
                print("  STATE  : RUNNING  %d/%d (%.1f%%)  %.3f min/ep  ETA ~%s"
                      % (n, want, 100.0 * n / want, per / 60.0, eta))
        except Exception:
            print("  STATE  : RUNNING  %d/%d" % (n, want))
    else:
        # no episode target parsed: fall back on CSV freshness only
        try:
            stale = time.time() - os.path.getmtime(csvs[0])
        except Exception:
            stale = 1e9
        if stale > 900:
            print("  STATE  : IDLE  %d eps  CSV 已 %.0f min 无写入（无 target，疑似已停）"
                  % (n, stale / 60.0))
        else:
            print("  STATE  : RUNNING  %d eps (no target parsed)" % n)
    err = run_dir.rstrip("/\\") + ".err"
    if os.path.exists(err) and os.path.getsize(err) > 0:
        tail_err = open(err, "r", encoding="utf-8", errors="ignore").read()[-400:]
        print("  stderr : " + tail_err.strip().replace("\n", " | "))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also show finished runs")
    ap.add_argument("--append-md", action="store_true",
                    help="append this snapshot to runs/PROGRESS.md (durable audit trail)")
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()

    buf = None
    if a.append_md:
        buf = io.StringIO()
        sys.stdout = _Tee(sys.__stdout__, buf)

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

    if buf is not None:
        sys.stdout = sys.__stdout__
        path = os.path.join(a.root, "PROGRESS.md")
        new = buf.getvalue()
        try:
            old = open(path, "r", encoding="utf-8").read() if os.path.exists(path) else ""
            # keep the header once, append the rest
            head = "# research_v11 训练进度巡检记录\n\n每次巡检一行一个快照，最新在最下方。\n"
            if not old:
                old = head
            if "=== research_v11 progress" in old:
                # avoid an exact duplicate snapshot (same minute, same content)
                if new.strip() in old:
                    new = ""
            if new:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(old.rstrip() + "\n\n```\n" + new.strip() + "\n```\n")
                print("snapshot appended to %s" % path, file=sys.stderr)
        except Exception as e:
            print("failed to append PROGRESS.md: %s" % e, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

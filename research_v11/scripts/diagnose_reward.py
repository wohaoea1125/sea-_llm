"""Check whether a run's reward actually tracks the physical metrics.

Any reward rewrite must pass this before an LLM arm is allowed to spend quota.
The failure mode it is designed to catch is a reward that rises while real
throughput falls: the arm looks like it is learning and is in fact learning to
do less.

Usage:
    python scripts/diagnose_reward.py runs/<arm_dir> [more dirs...]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

WINDOW = 100

COLS = {
    "reward": "uav_episode_reward",
    "throughput_mb": "total_episode_throughput_mbits",
    "service_delay": "avg_episode_delay",
    "completion": "episode_task_completion_fraction",
    "sojourn_s": "avg_completed_task_sojourn_s",
    "unfinished": "episode_unfinished_tasks",
    "ssr": "avg_ssr_msuts_per_s",
    "k": "avg_semantic_k",
    "offload": "avg_offload_ratio",
}


def _load(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "MAPPO_*.csv")))
    if not files:
        raise SystemExit(f"no MAPPO_*.csv under {run_dir}")
    return pd.read_csv(files[0])


def _cols(df):
    return {alias: col for alias, col in COLS.items() if col in df.columns}


def _window_table(df, cols, width=50):
    out = []
    n = len(df)
    for end in range(width, n + 1, width):
        w = df.iloc[end - width:end]
        row = {"window": f"{end - width + 1}-{end}"}
        for alias, col in cols.items():
            row[alias] = float(w[col].mean())
        out.append(row)
    return pd.DataFrame(out)


def report(run_dir):
    df = _load(run_dir)
    cols = _cols(df)
    print("=" * 78)
    print(os.path.basename(run_dir.rstrip("/\\")), f"({len(df)} episodes)")
    print("=" * 78)

    table = _window_table(df, cols)
    fmt = {"reward": "{:8.1f}", "throughput_mb": "{:8.1f}", "service_delay": "{:8.4f}",
           "completion": "{:8.4f}", "sojourn_s": "{:8.3f}", "unfinished": "{:8.1f}",
           "ssr": "{:7.3f}", "k": "{:6.2f}", "offload": "{:8.4f}"}
    header = "  ".join(f"{c:>8s}" if c != "window" else f"{c:>9s}" for c in table.columns)
    print(header)
    for _, r in table.iterrows():
        cells = [f"{r['window']:>9s}"]
        for c in table.columns[1:]:
            cells.append(fmt.get(c, "{}").format(r[c]))
        print("  ".join(cells))

    tail = df.tail(min(WINDOW, len(df)))
    print()
    print(f"last {len(tail)} episodes, correlation with the episode reward:")
    checks = [
        ("throughput_mb", +1, "reward must go UP with delivered bits"),
        ("completion", +1, "reward must go UP with completed fraction"),
        ("sojourn_s", -1, "reward must go DOWN with end-to-end delay"),
        ("unfinished", -1, "reward must go DOWN with the backlog"),
    ]
    verdict = True
    for alias, want, why in checks:
        if alias not in cols:
            print(f"  {alias:<14s} MISSING")
            verdict = False
            continue
        r = float(tail[cols["reward"]].corr(tail[cols[alias]]))
        ok = (r > 0.0) if want > 0 else (r < 0.0)
        verdict &= ok
        print(f"  corr(reward, {alias:<13s}) = {r:+.3f}   {'ok ' if ok else 'BAD'}  {why}")

    if "throughput_mb" in cols and len(df) >= 2 * 50:
        early = float(df[cols["throughput_mb"]].head(50).mean())
        late = float(df[cols["throughput_mb"]].tail(50).mean())
        delta = (late - early) / max(early, 1e-9) * 100.0
        print(f"  throughput first50 -> last50: {early:.1f} -> {late:.1f} Mb ({delta:+.1f}%)")
        if delta < -3.0:
            print("  BAD  throughput fell more than 3% while training")
            verdict = False

    print()
    print("VERDICT:", "ALIGNED" if verdict else "MISALIGNED")
    return verdict


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    results = [report(d) for d in argv]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

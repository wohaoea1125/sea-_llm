"""Summarise the v41 three-seed fixed evaluations into one table.

Why this reads the per-checkpoint raw CSVs instead of the summary file:
`evaluate_fixed_checkpoints.py` only aggregates the keys listed in its METRICS
dict, and that dict has no energy entry -- yet energy per delivered bit is now
the main battleground (throughput and sojourn are already at 99.5-99.7 % of the
rule ceiling).  The raw evaluation CSV does carry
`total_flight_energy_joules` / `total_compute_energy_joules`, so we aggregate
here and avoid re-running 12 evaluations for one column.

Layout expected:
    runs/_feval_v41_s{0,1,2}/ep00XXX/MAPPO*.csv      (raw, one row per eval episode)
    runs/_feval_v41_s{0,1,2}/fixed_evaluation_summary.csv   (fallback)

Usage:
    python scripts/summarize_v41_multiseed.py [--out reports/.../v41_multiseed.csv]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

# (raw column, short label, aggregation)
METRICS = [
    ("avg_completed_task_sojourn_s", "sojourn_s", "mean"),
    ("total_episode_throughput_mbits", "throughput_mb", "mean"),
    ("episode_served_over_arrived", "served_over_arrived", "mean"),
    ("end_backlog_mbits", "backlog_mb", "mean"),
    ("episode_task_completion_fraction", "completion", "mean"),
    ("avg_episode_similarity", "similarity", "mean"),
    ("avg_ssr_msuts_per_s", "ssr", "mean"),
    ("total_flight_energy_joules", "flight_energy_j", "mean"),
    ("total_compute_energy_joules", "compute_energy_j", "mean"),
    ("avg_los_ratio_b", "los_ratio", "mean"),
    ("avg_sinr_b_db", "sinr_b_db", "mean"),
    ("avg_semantic_k", "k", "mean"),
]


def read_checkpoint(run_dir, ep):
    d = os.path.join(run_dir, f"ep{ep:05d}")
    files = glob.glob(os.path.join(d, "MAPPO*.csv"))
    if not files:
        return None
    df = pd.read_csv(files[0])
    df.columns = [c.strip() for c in df.columns]
    row = {"evaluation_episodes": len(df)}
    for col, lab, _ in METRICS:
        if col in df.columns:
            row[lab] = float(df[col].mean())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pattern", default="_feval_v41_s{seed}",
                    help="run directory template relative to --root; {seed} is substituted")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        run_dir = os.path.join(args.root, args.pattern.format(seed=seed))
        ckpts = sorted(int(os.path.basename(p).lstrip("ep"))
                       for p in glob.glob(os.path.join(run_dir, "ep0*"))
                       if os.path.isdir(p))
        if not ckpts:
            print(f"[warn] no checkpoints under {run_dir}")
            continue
        for ep in ckpts:
            r = read_checkpoint(run_dir, ep)
            if r is None:
                continue
            r["ckpt"] = ep
            r["seed"] = seed
            if "flight_energy_j" in r and "throughput_mb" in r and r["throughput_mb"] > 0:
                r["joule_per_mbit"] = (r.get("flight_energy_j", 0.0)
                                       + r.get("compute_energy_j", 0.0)) / r["throughput_mb"]
            rows.append(r)
    if not rows:
        raise SystemExit("nothing to summarise")

    d = pd.DataFrame(rows)
    agg = {}
    for ck, g in d.groupby("ckpt"):
        row = {"ckpt": int(ck), "n_seed": len(g)}
        for lab in [m[1] for m in METRICS] + ["joule_per_mbit"]:
            if lab not in g.columns:
                continue
            v = g[lab].astype(float)
            row[lab] = v.mean()
            row[lab + "_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        agg[int(ck)] = row
    out = pd.DataFrame([agg[k] for k in sorted(agg)])

    show = ["ckpt", "n_seed", "sojourn_s", "sojourn_s_sem", "throughput_mb",
            "throughput_mb_sem", "similarity", "ssr", "joule_per_mbit",
            "joule_per_mbit_sem", "completion", "backlog_mb"]
    show = [c for c in show if c in out.columns]
    print(out[show].round(4).to_string(index=False))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

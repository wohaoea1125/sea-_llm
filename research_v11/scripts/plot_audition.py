"""Plot the offline prior-audition arms from their stdout logs.

All arms are zero-API replays: the LLM planner is replaced by a fixed prior
matrix, everything else (scene, seed, reward, networks) is v53 bit-identical.

Groups
------
main : the mechanism comparison at 1x jamming
    A0 no prior, A1 v55+hard zone, A2 early anneal, A3 zone hard,
    B1 v55+soft boundary, B2 zone-soft 30 %
dose : alpha dose response and the harder 50-user scene
    A0, B2, D1 a=0.2, D2 a=0.35, D3 50-user no prior, D4 50-user soft
jam  : the 16x-interference regime
    A4 no prior, A5 zone prior

The logs are the source of truth: the audition script does not give each arm
its own CSV prefix, so they all overwrite the same file under logs_sea_llm.

Usage:  python scripts/plot_audition.py --set main|dose|jam|all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_audition_logs import parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "prior_audition_2026-12-13"

STYLE = {
    "a0_noprior": ("A0  no prior (control)", "#2c3e50", "-"),
    "a1_v55replay": ("A1  v55 prior, hard zone", "#c0392b", "-"),
    "a2_earlyonly": ("A2  v55 prior, a->0 by 400", "#27ae60", "-"),
    "a3_v55zone": ("A3  zone prior, hard zone", "#8e44ad", "-"),
    "b1_v55soft": ("B1  v55 prior, soft zone", "#e67e22", "-"),
    "b2_zonesoft": ("B2  zone-soft 30 %", "#2980b9", "-"),
    "d1_soft_a02": ("D1  zone-soft, a=0.20", "#16a085", "-"),
    "d2_soft_a035": ("D2  zone-soft, a=0.35", "#d35400", "-"),
    "d3_u50_noprior": ("D3  50 users, no prior", "#2c3e50", "--"),
    "d4_u50_soft": ("D4  50 users, zone-soft", "#2980b9", "--"),
    "a4_j16_noprior": ("A4  16x jam, no prior", "#2c3e50", "-"),
    "a5_j16_zone": ("A5  16x jam, zone prior", "#8e44ad", "-"),
}
GROUPS = {
    "main": ["a0_noprior", "a1_v55replay", "a2_earlyonly", "a3_v55zone",
             "b1_v55soft", "b2_zonesoft"],
    "dose": ["a0_noprior", "b2_zonesoft", "d1_soft_a02", "d2_soft_a035"],
    "u50": ["d3_u50_noprior", "d4_u50_soft"],
    "jam": ["a4_j16_noprior", "a5_j16_zone"],
}
PANELS = [("uav_reward", "(a) UAV episode return", "return per episode"),
          ("throughput", "(b) Throughput", "Mbit per episode"),
          ("delay", "(c) Mean delivery time", "s"),
          ("ssr", "(d) Semantic secrecy rate", "Msuts/s")]


def ma(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=list(GROUPS) + ["all"])
    ap.add_argument("--episodes", type=int, default=400)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    keys = [k for g in GROUPS.values() for k in g] if a.set == "all" else GROUPS[a.set]
    data = {}
    for k in keys:
        log = ROOT / "runs" / f"_{k}.log"
        if not log.exists():
            continue
        df = parse(log)
        df = df[df.episode <= a.episodes]
        if len(df) > 20:
            data[k] = df
    if not data:
        print("[!] no logs")
        return 1

    title = {"main": "Prior audition at 1x jamming: the prior costs throughput, "
                     "not competence",
             "dose": "Prior audition (25 users): smaller alpha, smaller damage",
             "u50": "Prior audition at 50 users: 4 UAVs are now scarce, and the "
                    "prior finally pays",
             "jam": "Prior audition at 16x jamming: the secrecy edge disappears",
             "all": "Prior audition, all arms"}[a.set]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8))
    fig.suptitle(title, fontsize=13, y=0.995)
    for ax, (col, ttl, ylab) in zip(axes.ravel(), PANELS):
        for k, d in data.items():
            if col not in d:
                continue
            label, color, ls = STYLE.get(k, (k, "gray", "-"))
            y = d[col].to_numpy(dtype=float)
            ax.plot(d["episode"].to_numpy(), y, color=color, lw=0.45, alpha=0.10)
            ax.plot(np.arange(25, len(y) + 1), ma(y, 25), color=color, lw=2.0,
                    ls=ls, label=label)
        ax.set(title=ttl, xlabel="training episode", ylabel=ylab)
        ax.grid(alpha=0.25)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.8, frameon=False,
               bbox_to_anchor=(0.5, -0.045))
    fig.tight_layout(rect=(0, 0.055, 1, 0.965))
    fig.savefig(OUT / f"audition_{a.set}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    wins = [(1, 200), (201, 400)]
    metrics = ["uav_reward", "throughput", "delay", "sim", "ssr"]
    rows = []
    for k, d in data.items():
        for lo, hi in wins:
            s = d[d.episode.between(lo, hi)]
            if len(s):
                rows.append({"arm": k, "window": f"ep{lo}-{hi}",
                             **{c: round(float(s[c].mean()), 4) for c in metrics if c in s}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"audition_{a.set}_summary.csv", index=False)

    print(f"[ok] {OUT}/audition_{a.set}.png")
    base = df[(df.window == "ep201-400")]
    if len(base) and a.set in ("main", "dose", "u50"):
        b = base.iloc[0]
        print(f"  reference (ep201-400): {b.arm}")
        for _, r in base.iterrows():
            print(f"    {r.arm:18s}  thr {(r.throughput/b.throughput-1)*100:+6.2f}%   "
                  f"return {r.uav_reward-b.uav_reward:+8.2f}   "
                  f"ssr {(r.ssr/b.ssr-1)*100:+6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

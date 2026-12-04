"""Merge and plot the action-response surface produced by scan_action_surface.py.

Answers three questions before another training run is paid for:
  1. Is throughput optimal at the analytically predicted offload = 0.5625?
  2. How much delay/sojourn slack is there around that optimum (i.e. is the
     objective one-dimensional, making "throughput up AND delay down" zero-sum)?
  3. Which deadline D puts on-time delivery in a usable 0.3-0.7 band instead of
     the dead 0.3 s saturation that made the old gate constant-zero?
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEADLINES = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def load(folder: Path) -> pd.DataFrame:
    parts = sorted(folder.glob("p*/surface.csv")) or sorted(folder.glob("surface.csv"))
    if not parts:
        raise SystemExit(f"no surface.csv under {folder}")
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "runs" / "action_surface_scan")
    args = ap.parse_args()
    df = load(args.dir)
    df.to_csv(args.dir / "surface_all.csv", index=False)
    print(f"rows={len(df)}  seeds={df['seed'].nunique()}  combinations={df.groupby(['offload','k']).ngroups}")

    agg = df.groupby(["offload", "k"]).agg(
        tp=("throughput_mb", "mean"), tp_sd=("throughput_mb", "std"),
        delay=("avg_delay_s", "mean"), soj=("sojourn_s", "mean"),
        soj50=("sojourn_p50", "mean"), soj90=("sojourn_p90", "mean"),
        comp=("completion_frac", "mean"), unfin=("unfinished", "mean"),
        sim=("similarity", "mean"), ssr=("ssr_msuts", "mean"),
        e=("energy_j", "mean"),
    ).reset_index()
    for d in DEADLINES:
        agg[f"ontime_{d:g}"] = df.groupby(["offload", "k"])[f"ontime_{d:g}"].mean().values
    agg.to_csv(args.dir / "surface_agg_all.csv", index=False)

    pd.set_option("display.width", 200)
    for metric in ["tp", "delay", "soj", "soj50", "soj90", "comp", "unfin", "ssr", "sim"]:
        print(f"\n=== {metric} (rows=offload, cols=k) ===")
        print(agg.pivot(index="offload", columns="k", values=metric)
              .to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n=== on-time delivery fraction vs deadline (mean over all cells) ===")
    for d in DEADLINES:
        col = f"ontime_{d:g}"
        print(f"D={d:>4g}s  mean={df[col].mean():.3f}  "
              f"min={df[col].min():.3f}  max={df[col].max():.3f}")

    # Per-offload on-time profile: the deadline should not be chosen from the
    # global mean alone, because the policy shifts the distribution.
    print("\n=== on-time fraction by offload ===")
    prof = df.groupby("offload")[[f"ontime_{d:g}" for d in DEADLINES]].mean()
    print(prof.to_string(float_format=lambda v: f"{v:.3f}"))

    best_tp = agg.loc[agg["tp"].idxmax()]
    print(f"\nTHROUGHPUT ARGMAX: offload={best_tp['offload']:.4f} k={int(best_tp['k'])} "
          f"tp={best_tp['tp']:.3f} Mb (sd {best_tp['tp_sd']:.3f}) delay={best_tp['delay']:.4f} s "
          f"sojourn={best_tp['soj']:.3f} s")
    best_soj = agg.loc[agg["soj"].idxmin()]
    print(f"SOJOURN  ARGMIN:  offload={best_soj['offload']:.4f} k={int(best_soj['k'])} "
          f"tp={best_soj['tp']:.3f} Mb sojourn={best_soj['soj']:.3f} s")
    r = float(np.corrcoef(df["throughput_mb"], df["avg_delay_s"])[0, 1])
    rs = float(np.corrcoef(df["throughput_mb"], df["sojourn_s"])[0, 1])
    print(f"\ncorr(throughput, service delay) = {r:+.4f}")
    print(f"corr(throughput, FIFO sojourn)  = {rs:+.4f}")

    # ---------------- plots ----------------
    offs = sorted(agg["offload"].unique())
    ks = sorted(agg["k"].unique())
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    for c, k in zip(colors, ks):
        sub = agg[agg["k"] == k].sort_values("offload")
        ax.plot(sub["offload"], sub["tp"], "o-", color=c, label=f"k={k}", lw=1.8, ms=4)
    ax.axvline(0.5625, color="crimson", ls="--", lw=1.2)
    ax.text(0.565, ax.get_ylim()[1], " theoretical 0.5625", color="crimson", va="top", fontsize=8)
    ax.set_xlabel("offload ratio"); ax.set_ylabel("processed volume (Mb/episode)")
    ax.set_title("(a) Throughput vs offload"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    for c, k in zip(colors, ks):
        sub = agg[agg["k"] == k].sort_values("offload")
        ax.plot(sub["offload"], sub["delay"], "o-", color=c, label=f"k={k}", lw=1.8, ms=4)
    ax.set_xlabel("offload ratio"); ax.set_ylabel("per-link service delay (s)")
    ax.set_title("(b) Service delay vs offload"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for c, k in zip(colors, ks):
        sub = agg[agg["k"] == k].sort_values("offload")
        ax.plot(sub["offload"], sub["soj"], "o-", color=c, label=f"k={k}", lw=1.8, ms=4)
    ax.set_xlabel("offload ratio"); ax.set_ylabel("FIFO sojourn, completed tasks (s)")
    ax.set_title("(c) Task completion sojourn vs offload"); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    sc = ax.scatter(df["throughput_mb"], df["avg_delay_s"], c=df["offload"],
                    cmap="plasma", s=14, alpha=0.75)
    ax.set_xlabel("processed volume (Mb/episode)"); ax.set_ylabel("service delay (s)")
    ax.set_title(f"(d) Throughput-delay plane, r={r:+.3f}")
    plt.colorbar(sc, ax=ax, label="offload ratio"); ax.grid(alpha=0.3)

    fig.suptitle("Action-response surface (frozen policy, forced offload/k, 20 scenes)", fontsize=12)
    fig.tight_layout()
    out1 = args.dir / "action_surface.png"
    fig.savefig(out1, dpi=160)
    print(f"wrote {out1}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for c, off in zip(plt.cm.plasma(np.linspace(0.1, 0.85, len(offs))), offs):
        row = prof.loc[off]
        ax.plot(DEADLINES, row.values, "o-", color=c, label=f"off={off:.3f}", lw=1.8, ms=4)
    ax.axhspan(0.3, 0.7, color="green", alpha=0.12)
    ax.text(0.55, 0.72, "usable gradient band 0.3-0.7", fontsize=8, color="darkgreen")
    ax.set_xscale("log"); ax.set_xticks(DEADLINES)
    ax.set_xticklabels([f"{d:g}" for d in DEADLINES])
    ax.set_xlabel("deadline D (s)"); ax.set_ylabel("on-time delivery fraction")
    ax.set_title("(a) Deadline calibration"); ax.grid(alpha=0.3); ax.legend(fontsize=7)

    ax = axes[1]
    ax.hist(df["sojourn_p50"], bins=25, color="steelblue", alpha=0.8, label="p50")
    ax.hist(df["sojourn_p90"], bins=25, color="orange", alpha=0.55, label="p90")
    ax.set_xlabel("sojourn (s)"); ax.set_ylabel("episodes"); ax.legend()
    ax.set_title("(b) Completed-task sojourn distribution"); ax.grid(alpha=0.3)
    fig.tight_layout()
    out2 = args.dir / "deadline_calibration.png"
    fig.savefig(out2, dpi=160)
    print(f"wrote {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

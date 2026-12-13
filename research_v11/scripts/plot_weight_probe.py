"""Does lowering the flight-energy weight make the prior pay?

Two questions, one figure.

1. 25 users, `W_V4_EFLIGHT` 1.0 -> 0.5.  The *reported return* jumps for both
   arms (the benchmark changed), so returns are NOT comparable across rows of
   this figure -- only the physical metrics are.  What we want to see is whether
   the two grey lines (no prior, W 1.0 vs 0.5) coincide: if they do, the weight
   dial moved the accounting and not the behaviour.  Then whether the blue pair
   closes the gap to grey: it does not.

2. 50 users, same recipe, 4 UAVs are now scarce.  Here the prior arm (blue)
   should beat the control (grey) on delivery time, secrecy and flight energy.

Usage:  python scripts/plot_weight_probe.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "weight_probe_2026-12-13"

ARMS = {
    # key: (directory, label, colour, linestyle)
    "a0": ("a0_noprior", "no prior, W=1.0", "#2c3e50", "-"),
    "g2": ("g2_w05_none", "no prior, W=0.5", "#7f8c8d", "-"),
    "b2": ("b2_zonesoft", "zone prior, W=1.0", "#2980b9", "-"),
    "g1": ("g1_w05_zone", "zone prior, W=0.5", "#5dade2", "-"),
    "d3": ("d3_u50_noprior", "no prior", "#2c3e50", "-"),
    "d4": ("d4_u50_soft", "zone prior", "#c0392b", "-"),
}

PANELS = [
    ("total_episode_throughput_mbits", "Throughput (Mbit/episode)", 1.0),
    ("avg_episode_delay", "Mean delivery time (s)", 1.0),
    ("avg_ssr_msuts_per_s", "Secrecy rate (Msuts/s)", 1.0),
    ("total_flight_energy_joules", "Flight energy (J/episode)", 1.0),
]


def load(arm: str) -> pd.DataFrame | None:
    fs = glob.glob(str(ROOT / "runs" / arm / "MAPPO_*.csv"))
    if not fs:
        return None
    return pd.read_csv(fs[0])


def ma(x: np.ndarray, w: int = 20) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def draw(ax, df, col, label, colour, ls, scale=1.0):
    y = df[col].to_numpy(dtype=float) * scale
    ep = df["episode"].to_numpy()
    ax.plot(ep, y, color=colour, lw=0.4, alpha=0.12)
    ys = ma(y)
    ax.plot(ep[len(ep) - len(ys):], ys, color=colour, lw=1.7, ls=ls,
            label=f"{label}  ({y[-100:].mean():.1f})")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: load(v[0]) for k, v in ARMS.items()}
    for k, v in data.items():
        if v is None:
            print(f"[!] missing {k}")
    if data["a0"] is None:
        print("[!] control arm missing")
        return 1

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.4))

    for j, (col, ttl, sc) in enumerate(PANELS):
        ax = axes[0, j]
        for k in ("a0", "g2", "b2", "g1"):
            if data[k] is not None:
                draw(ax, data[k], col, ARMS[k][1], ARMS[k][2], ARMS[k][3], sc)
        ax.set_title(ttl, loc="left")
        ax.grid(alpha=0.25, lw=0.5)
        if j == 0:
            ax.set_ylabel("25 users / 4 UAV")

        ax = axes[1, j]
        for k in ("d3", "d4"):
            if data[k] is not None:
                draw(ax, data[k], col, ARMS[k][1], ARMS[k][2], ARMS[k][3], sc)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("episode")
        ax.grid(alpha=0.25, lw=0.5)
        if j == 0:
            ax.set_ylabel("50 users / 4 UAV")

    for ax in axes.ravel():
        ax.legend(fontsize=7.4, frameon=False, loc="best")

    fig.suptitle("Lowering the flight-energy weight does not rescue the prior.\n"
                 "Top (25 users): the grey W=1.0 / W=0.5 pair barely moves -- the "
                 "dial re-prices the books and leaves the policy alone, because the "
                 "loss sits in the queue-delay term (-51.5 /episode), not in energy.\n"
                 "Bottom (50 users): the same prior wins on delivery time, secrecy "
                 "and flight energy with no retuning at all.",
                 fontsize=11.5, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = OUT / "weight_probe.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("wrote", p)

    # Summary table for the log.
    rows = []
    for k, (arm, label, _, _) in ARMS.items():
        d = data[k]
        if d is None:
            continue
        t = d[(d.episode >= 201) & (d.episode <= 400)]
        rows.append({
            "arm": arm, "label": label,
            "reward(not comparable)": round(float(t["uav_episode_reward"].mean()), 1),
            "thr_Mb": round(float(t["total_episode_throughput_mbits"].mean()), 1),
            "soj_s": round(float(t["avg_episode_delay"].mean()), 3),
            "p95_s": round(float(t["episode_sojourn_p95_s"].mean()), 2),
            "sim": round(float(t["avg_episode_similarity"].mean()), 3),
            "SSR": round(float(t["avg_ssr_msuts_per_s"].mean()), 3),
            "fly_J": round(float(t["total_flight_energy_joules"].mean()), 0),
            "compl": round(float(t["episode_task_completion_fraction"].mean()), 3),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "weight_probe_summary.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Which alpha schedule is right after a warm start?

Three schedules, identical prior (v55 replayed offline), identical warm start of
800 episodes, identical everything else:

  w1  alpha 0.6 -> 0.15 over 800 eps (v55's original clock, shifted)
  w2  alpha 0.6 -> 0.15 over 400 eps (reach the low weight sooner)
  w4  alpha == 0.15 from the first guided episode (skip the high-alpha region)

The binned dose-response curve says every episode spent above alpha 0.25 loses
return, throughput and energy (experiment_log 54.5).  That predicts w4 wins.
It does not: w4 is the worst of the three.  The reason is that high alpha early
does more than bias the current action -- it changes the spatial-allocation habit
the actor keeps for the rest of the run.  The dose curve only measures the
current-episode cost, so it cannot see that.

Usage:  python scripts/plot_schedule_compare.py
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
OUT = ROOT / "reports" / "warmstart_2026-12-14"

ARMS = {
    "w1": ("w1_warm800_audition", "0.6 -> 0.15 / 800", "#c0392b", "-"),
    "w2": ("w2_warm800_d400", "0.6 -> 0.15 / 400", "#e67e22", "-"),
    "w4": ("w4_warm800_a015", "alpha = 0.15 (flat)", "#8e44ad", "-"),
    "v53": ("v53_efly_w10_2000_seed0", "no LLM (v53)", "#2c3e50", "--"),
}

PANELS = [
    ("uav_episode_reward", "Return (per episode)"),
    ("avg_episode_delay", "Mean delivery time (s)"),
    ("episode_sojourn_p95_s", "Delivery time p95 (s)"),
    ("avg_ssr_msuts_per_s", "Secrecy rate (Msuts/s)"),
    ("total_flight_energy_joules", "Flight energy (J/episode)"),
    ("total_episode_throughput_mbits", "Throughput (Mbit/episode)"),
]

WARM = 800


def load(arm: str) -> pd.DataFrame | None:
    fs = glob.glob(str(ROOT / "runs" / arm / "MAPPO_*.csv"))
    return pd.read_csv(fs[0]) if fs else None


def ma_valid(x: np.ndarray, w: int = 20):
    if len(x) < w:
        return x, np.arange(len(x))
    return np.convolve(x, np.ones(w) / w, mode="valid"), np.arange(w - 1, len(x))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: load(v[0]) for k, v in ARMS.items()}
    for k, v in data.items():
        if v is None:
            print(f"[!] missing {k}")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6))

    for j, (col, ttl) in enumerate(PANELS):
        ax = axes.ravel()[j]
        for k in ("v53", "w4", "w2", "w1"):
            d = data[k]
            if d is None:
                continue
            d = d[d.episode <= 2000]
            y = d[col].to_numpy(dtype=float)
            ep = d["episode"].to_numpy()
            ys, idx = ma_valid(y, 20)
            ax.plot(ep, y, color=ARMS[k][2], lw=0.3, alpha=0.08)
            tail = d[(d.episode >= 1801) & (d.episode <= 2000)][col].mean()
            ax.plot(ep[idx], ys, color=ARMS[k][2], lw=1.6, ls=ARMS[k][3],
                    label=f"{ARMS[k][1]}  ({tail:.2f})")
        ax.axvline(WARM, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("episode")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7.0, frameon=False, loc="best")

    fig.suptitle(
        "After a warm start, the high-alpha region is not just a cost -- it is also what plants the habit.\n"
        "25 users / 4 UAVs, seed 0, same v55 prior, same 800-episode warm start.  "
        "Flat alpha=0.15 is the WORST of the three despite never entering the 'expensive' region.",
        fontsize=11.3, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = OUT / "schedule_compare.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("wrote", p)

    rows = []
    for k, (arm, label, _, _) in ARMS.items():
        d = data[k]
        if d is None:
            continue
        for lo, hi, tag in ((801, 1200, "ep801-1200"), (1801, 2000, "ep1801-2000")):
            t = d[(d.episode >= lo) & (d.episode <= hi)]
            if t.empty:
                continue
            rows.append({"arm": arm, "schedule": label, "window": tag, "n": len(t),
                         "reward": round(float(t.uav_episode_reward.mean()), 2),
                         "thr_Mb": round(float(t.total_episode_throughput_mbits.mean()), 2),
                         "soj_s": round(float(t.avg_episode_delay.mean()), 4),
                         "p95_s": round(float(t.episode_sojourn_p95_s.mean()), 3),
                         "SSR": round(float(t.avg_ssr_msuts_per_s.mean()), 4),
                         "fly_J": round(float(t.total_flight_energy_joules.mean()), 1),
                         "compl": round(float(t.episode_task_completion_fraction.mean()), 4)})
    df = pd.DataFrame(rows)
    csv = OUT / "schedule_compare_summary.csv"
    df.to_csv(csv, index=False)
    print("wrote", csv)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

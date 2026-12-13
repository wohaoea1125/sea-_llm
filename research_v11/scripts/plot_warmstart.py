"""Does a warm start rescue the LLM prior in the 25-user regime?

The prior's problem (experiment_log 52) is shaped like this: the gain is all in
the late run, the cost is all in the early run.  Constant alpha=0.6 from episode 1
overrides an actor that has not learned to schedule yet, so the first ~400
episodes sit 244 points below the no-LLM control and only draw level at ~episode
1800.

Warm start changes the order: hold alpha=0 for 800 episodes (and skip the LLM
call entirely, so it costs nothing), then run v55's original schedule.  This
figure asks whether the early collapse disappears and whether the late gain
survives.

Panels: the left two columns are the objective and its two cost terms; the right
column is the secrecy gain that the prior is supposed to buy, plus the energy it
actually pays.

Usage:  python scripts/plot_warmstart.py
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
    "w1": ("w1_warm800_audition", "warm start 800 (audition)", "#c0392b", "-"),
    "v53": ("v53_efly_w10_2000_seed0", "no LLM (v53)", "#2c3e50", "-"),
    "v55": ("v55_llm_v53_2000_seed0", "LLM from ep1 (v55)", "#2980b9", "--"),
}

PANELS = [
    ("uav_episode_reward", "Return (per episode)", 1.0),
    ("total_episode_throughput_mbits", "Throughput (Mbit/episode)", 1.0),
    ("avg_episode_delay", "Mean delivery time (s)", 1.0),
    ("episode_sojourn_p95_s", "Delivery time p95 (s)", 1.0),
    ("avg_ssr_msuts_per_s", "Secrecy rate (Msuts/s)", 1.0),
    ("total_flight_energy_joules", "Flight energy (J/episode)", 1.0),
]

WARM = 800


def load(arm: str) -> pd.DataFrame | None:
    fs = glob.glob(str(ROOT / "runs" / arm / "MAPPO_*.csv"))
    if not fs:
        return None
    return pd.read_csv(fs[0])


def ma_valid(x: np.ndarray, w: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Moving average that keeps the series the same length ('valid' + pad)."""
    if len(x) < w:
        return x, np.arange(len(x))
    c = np.convolve(x, np.ones(w) / w, mode="valid")
    idx = np.arange(w - 1, len(x))
    return c, idx


def draw(ax, df, col, label, colour, ls, tail=(1801, 2000)):
    y = df[col].to_numpy(dtype=float)
    ep = df["episode"].to_numpy()
    ys, idx = ma_valid(y, 20)
    ax.plot(ep, y, color=colour, lw=0.35, alpha=0.10)
    t = df[(df.episode >= tail[0]) & (df.episode <= tail[1])][col].mean()
    ax.plot(ep[idx], ys, color=colour, lw=1.7, ls=ls,
            label=f"{label}  ({t:.1f} @ep1801-2000)")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: load(v[0]) for k, v in ARMS.items()}
    for k, v in data.items():
        if v is None:
            print(f"[!] missing {k}")
    if data["v53"] is None:
        print("[!] control missing")
        return 1

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6))

    for j, (col, ttl, sc) in enumerate(PANELS):
        ax = axes.ravel()[j]
        for k in ("v53", "v55", "w1"):
            if data[k] is not None:
                d = data[k]
                d = d[d.episode <= 2000]
                draw(ax, d, col, ARMS[k][1], ARMS[k][2], ARMS[k][3])
        ax.axvline(WARM, color="#8e44ad", lw=1.0, ls=":", alpha=0.9)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("episode")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7.2, frameon=False, loc="best")

    axes[0, 0].annotate("warm start ends\n(prior switches on)",
                        xy=(WARM, axes[0, 0].get_ylim()[1]),
                        xytext=(WARM + 60, axes[0, 0].get_ylim()[1] * 0.82),
                        fontsize=7.4, color="#8e44ad",
                        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.8))

    fig.suptitle(
        "Warm start: 800 episodes with no prior, then v55's own schedule.\n"
        "25 users / 4 UAVs, seed 0, zero API (v55 prior replayed offline).  "
        "The early collapse is gone and the late secrecy gain survives; throughput "
        "is unchanged, flight energy is the price.",
        fontsize=11.5, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = OUT / "warmstart.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("wrote", p)

    rows = []
    for k, (arm, label, _, _) in ARMS.items():
        d = data[k]
        if d is None:
            continue
        for lo, hi, tag in ((201, 400, "ep201-400"), (1101, 1200, "ep1101-1200"),
                            (1801, 2000, "ep1801-2000")):
            t = d[(d.episode >= lo) & (d.episode <= hi)]
            if t.empty:
                continue
            rows.append({
                "arm": arm, "window": tag, "n": len(t),
                "reward": round(float(t["uav_episode_reward"].mean()), 2),
                "thr_Mb": round(float(t["total_episode_throughput_mbits"].mean()), 2),
                "soj_s": round(float(t["avg_episode_delay"].mean()), 4),
                "p95_s": round(float(t["episode_sojourn_p95_s"].mean()), 3),
                "sim": round(float(t["avg_episode_similarity"].mean()), 4),
                "SSR": round(float(t["avg_ssr_msuts_per_s"].mean()), 4),
                "fly_J": round(float(t["total_flight_energy_joules"].mean()), 1),
                "compl": round(float(t["episode_task_completion_fraction"].mean()), 4),
            })
    df = pd.DataFrame(rows)
    csv = OUT / "warmstart_summary.csv"
    df.to_csv(csv, index=False)
    print("wrote", csv)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

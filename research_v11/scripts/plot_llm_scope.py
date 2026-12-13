"""Two questions from 2026-12-13, one figure each.

(a) Why is the 50-user return negative when the 25-user baseline is positive?
    Not a worse policy -- a reward budget that was never rescaled.  Arrivals
    double (400 -> 800 Mb/episode) while the throughput term is capped at
    `s_thr <= 2.0`, and the queue-delay charge is linear in the backlog, which
    grows 14x (21.5 -> 294 Mb).  The left panel is the 50-user baseline alone
    (v62), the right panel puts the two budgets side by side.

(b) Does giving the LLM to the UAV alone beat giving it to nobody?
    v55 is a *dual* arm (UAV + jammer); k1 replays v55's UAV priors bit-for-bit
    with `use_llm_jammer=false`, so k1 - v55 isolates the jammer's plan.

Usage:  python scripts/plot_llm_scope.py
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
OUT = ROOT / "reports" / "llm_scope_2026-12-13"

ARMS = {
    "v62": ("v62_u50_nollm_2000_seed0", "50u no LLM (v62)", "#2c3e50", "-"),
    "a0": ("a0_noprior", "25u, no LLM (A0)", "#7f8c8d", "-"),
    "v53": ("v53_efly_w10_2000_seed0", "25u, no LLM (v53)", "#2c3e50", "-"),
    "k1": ("k1_uavonly_llm", "25u, UAV-only LLM (k1)", "#c0392b", "-"),
    "v55": ("v55_llm_v53_2000_seed0", "25u, dual LLM (v55)", "#2980b9", "--"),
}
PANELS = [
    ("uav_episode_reward", "(a) UAV return", "per episode"),
    ("total_episode_throughput_mbits", "(b) Throughput", "Mbit / episode"),
    ("avg_episode_delay", "(c) Mean delivery time", "s"),
    ("avg_ssr_msuts_per_s", "(d) Semantic secrecy rate", "Msuts/s"),
]


def load(arm):
    fs = glob.glob(str(ROOT / "runs" / arm / "MAPPO_*.csv"))
    return pd.read_csv(fs[0]) if fs else None


def ma(x, w=20):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def draw(ax, df, col, label, colour, ls):
    y = df[col].to_numpy(dtype=float)
    ep = df["episode"].to_numpy()
    ax.plot(ep, y, color=colour, lw=0.35, alpha=0.10)
    ys = ma(y)
    ax.plot(ep[len(ep) - len(ys):], ys, color=colour, lw=1.6, ls=ls, label=label)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = {k: load(v[0]) for k, v in ARMS.items()}
    for k, v in d.items():
        if v is None:
            print("[!] missing", k)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    # ---- figure 1: the 50-user baseline on its own -----------------------
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.7))
    if d["v62"] is not None:
        for ax, (col, ttl, ylab) in zip(axes, PANELS):
            draw(ax, d["v62"], col, "50u no LLM (v62)", "#2c3e50", "-")
            ax.set_title(ttl, loc="left")
            ax.set_xlabel("episode")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle("v62: the 50-user / 4-UAV baseline, 2000 episodes, no LLM. "
                 "Arrivals are 800 Mb/episode and only 63 % get served, so the "
                 "return stays negative -- a budget problem, not a policy "
                 "regression.", fontsize=11.5, y=1.06)
    fig.tight_layout()
    p1 = OUT / "u50_baseline.png"
    fig.savefig(p1, dpi=165, bbox_inches="tight")
    print("wrote", p1)

    # ---- figure 2: who gets the LLM -------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.7))
    for ax, (col, ttl, ylab) in zip(axes, PANELS):
        for k in ("v53", "k1", "v55"):
            if d[k] is not None:
                df = d[k]
                df = df[df.episode <= 400]
                draw(ax, df, col, ARMS[k][1], ARMS[k][2], ARMS[k][3])
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("episode")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=7.0, frameon=False)
    fig.suptitle("Who gets the LLM (25 users, first 400 episodes). "
                 "Giving the plan to the UAV alone (k1, red) lifts the secrecy "
                 "rate far above the dual arm (v55, blue) -- the jammer's plan "
                 "was costing the UAV 14.7 % secrecy -- but both still trail "
                 "the no-LLM control in the early phase because alpha=0.6 "
                 "suppresses exploration from episode 1.", fontsize=11, y=1.07)
    fig.tight_layout()
    p2 = OUT / "llm_scope.png"
    fig.savefig(p2, dpi=165, bbox_inches="tight")
    print("wrote", p2)

    # ---- summaries -------------------------------------------------------
    rows = []
    for k, (arm, label, _, _) in ARMS.items():
        df = d[k]
        if df is None:
            continue
        lo, hi = (1900, 2000) if k == "v62" else (201, 400)
        t = df[(df.episode >= lo) & (df.episode <= hi)]
        if t.empty:
            t = df.tail(100)
        rows.append({
            "arm": arm, "label": label,
            "window": f"{int(t.episode.min())}-{int(t.episode.max())}",
            "reward": round(float(t["uav_episode_reward"].mean()), 1),
            "jammer_reward": round(float(t["jammer_episode_reward"].mean()), 1),
            "thr_Mb": round(float(t["total_episode_throughput_mbits"].mean()), 1),
            "soj_s": round(float(t["avg_episode_delay"].mean()), 3),
            "p95_s": round(float(t["episode_sojourn_p95_s"].mean()), 2),
            "sim": round(float(t["avg_episode_similarity"].mean()), 3),
            "SSR": round(float(t["avg_ssr_msuts_per_s"].mean()), 3),
            "fly_J": round(float(t["total_flight_energy_joules"].mean()), 0),
            "compl": round(float(t["episode_task_completion_fraction"].mean()), 3),
            "arrived_Mb": round(float(t["episode_arrived_mbits"].mean()), 1),
            "backlog_Mb": round(float(t["end_backlog_mbits"].mean()), 1),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "llm_scope_summary.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Interference power dose scan: 1x / 2x / 4x / 8x / 16x on the fixed v53 recipe.

Every arm is the same config except `scene.jammer_max_power_w`; the DDQN jammer
still picks from the same five relative levels, so what changes is the absolute
ceiling, not its policy.

Figures
-------
jam_power_scan_main.png     one figure, 2x3 panels, all five arms
jam_power_scan_reward.png   reward decomposition (end-state bars + time series)

Training CSV is the sampling regime — every arm is compared at the same episode
window, never across windows or against the greedy evaluation.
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
OUT = ROOT / "reports" / "jam_power_scan_2026-12-12"
OUT.mkdir(parents=True, exist_ok=True)

M_UAV, V_MAX = 8.5, 15.0
E_REF = 0.5 * M_UAV * V_MAX ** 2
STEPS = 320

ARMS = [
    ("1x", "runs/v53_efly_w10_2000_seed0", "#6b6b6b", 1.0),
    ("2x", "runs/v57_jam2w_2000_seed0", "#1f6fd0", 2.0),
    ("4x", "runs/v58_jam4w_2000_seed0", "#1e8449", 4.0),
    ("8x", "runs/v59_jam8w_2000_seed0", "#e67e22", 8.0),
    ("16x", "runs/v60_jam16w_2000_seed0", "#c0392b", 16.0),
]

COMP = [
    ("avg_throughput_reward", "throughput", "#1e8449"),
    ("avg_security_reward", "secrecy (SSR)", "#1f6fd0"),
    ("avg_delay_reward", "queueing delay", "#c0392b"),
    ("avg_semantic_penalty", "semantic hinge", "#8e44ad"),
]


def load(run: str) -> pd.DataFrame | None:
    p = glob.glob(str(ROOT / run / "MAPPO_*.csv"))
    if not p:
        return None
    d = pd.read_csv(p[0]).sort_values("episode")
    return d


def ma(x: np.ndarray, w: int) -> np.ndarray:
    v = np.convolve(x, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), v])


def energy_penalty(d: pd.DataFrame, w_efly: float = 1.0) -> np.ndarray:
    return -w_efly * np.clip(d["total_flight_energy_joules"] / (STEPS * E_REF), 0, 1)


def main() -> None:
    data = {}
    for tag, run, col, mult in ARMS:
        d = load(run)
        if d is not None:
            data[tag] = (d, col, mult)
    if not data:
        raise SystemExit("no MAPPO csv found")

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    fig.suptitle("Interference power dose scan — v53 recipe, only the jammer ceiling changes",
                 fontsize=14)

    panels = [
        ("uav_episode_reward", "UAV episode return", axes[0, 0], 20),
        ("avg_completed_task_sojourn_s", "Task sojourn (s)", axes[0, 1], 20),
        ("total_episode_throughput_mbits", "Throughput (Mb/episode)", axes[0, 2], 20),
        ("avg_episode_similarity", "Semantic similarity", axes[1, 0], 20),
        ("avg_ssr_msuts_per_s", "Semantic secrecy rate", axes[1, 1], 20),
        ("avg_jammer_power", "Actual jammer power (W)", axes[1, 2], 20),
    ]
    for col, title, ax, win in panels:
        for tag, (d, c, mult) in data.items():
            x = d["episode"].to_numpy()
            y = d[col].to_numpy() if col in d else np.full(len(d), np.nan)
            ax.plot(x, y, color=c, lw=0.45, alpha=0.18)
            ax.plot(x, ma(y, win), color=c, lw=1.9, label=f"{tag} ({mult:g} W)")
        ax.set(title=title, xlabel="training episode")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="best")
    fig.savefig(OUT / "jam_power_scan_main.png", dpi=170)
    plt.close(fig)
    print(f"[ok] {OUT / 'jam_power_scan_main.png'}")

    # ---- end-state comparison at the same episode window -------------------
    # Every arm must be compared inside one common window; a dose scan finishes
    # at different times, and the sampling regime drifts with episode index.
    common_end = min(int(d["episode"].max()) for d, _, _ in data.values())
    lo = max(1, common_end - 200 + 1)
    tags = list(data.keys())
    vals = {}
    for col in ["uav_episode_reward", "avg_delay_reward", "avg_throughput_reward",
                "avg_security_reward", "avg_semantic_penalty", "avg_jammer_power",
                "avg_episode_similarity", "total_episode_throughput_mbits",
                "avg_completed_task_sojourn_s", "avg_ssr_msuts_per_s"]:
        vals[col] = [float(data[t][0].loc[data[t][0]["episode"].between(lo, common_end), col].mean())
                     for t in tags]

    fig2, axes2 = plt.subplots(1, 2, figsize=(15.2, 5.4), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axes2[0]
    comps = [("avg_throughput_reward", "throughput"), ("avg_security_reward", "secrecy"),
             ("avg_delay_reward", "delay"), ("avg_semantic_penalty", "semantic")]
    ep_vals = []
    for t in tags:
        d = data[t][0]
        s = d.loc[d["episode"].between(lo, common_end)]
        ep_vals.append([float(s[c].mean()) * STEPS for c, _ in comps] +
                       [float(energy_penalty(s).mean()) * STEPS])
    ep_vals = np.array(ep_vals)
    names = [n for _, n in comps] + ["flight energy"]
    w = 0.16
    xs = np.arange(len(names))
    for j, t in enumerate(tags):
        ax.bar(xs + (j - 2) * w, ep_vals[j], w, label=f"{t} ({data[t][2]:g} W)",
               color=data[t][1], edgecolor="white", lw=0.6)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=8.4, rotation=12, ha="right")
    ax.set(title=f"Reward components (ep {lo}-{common_end}, x{STEPS} per-episode)",
           ylabel="contribution to episode return")
    ax.legend(fontsize=7.4, ncol=1)
    ax.grid(axis="y", alpha=0.25)

    ax = axes2[1]
    metrics = [("avg_completed_task_sojourn_s", "sojourn (s)"),
               ("total_episode_throughput_mbits", "throughput (Mb)"),
               ("avg_episode_similarity", "similarity"),
               ("avg_ssr_msuts_per_s", "secrecy rate")]
    for j, (col, nm) in enumerate(metrics):
        base = vals[col][0]
        ratios = [100.0 * (v / base - 1.0) for v in vals[col]]
        ax.plot([data[t][2] for t in tags], ratios, "o-", lw=1.8, ms=6, label=nm)
    ax.set(xscale="log", xlabel="jammer power multiplier",
           ylabel="% change vs 1x", title="Relative degradation vs the 1x arm")
    ax.set_xticks([data[t][2] for t in tags])
    ax.set_xticklabels([f"{data[t][2]:g}x" for t in tags])
    ax.axhline(0, color="k", lw=0.8)
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)
    fig2.savefig(OUT / "jam_power_scan_reward.png", dpi=170)
    plt.close(fig2)
    print(f"[ok] {OUT / 'jam_power_scan_reward.png'}")

    print(f"\n[window] ep {lo}-{common_end}")
    print(f"{'metric':>34} | " + " | ".join(f"{t:>9}" for t in tags))
    for col, _ in metrics:
        print(f"{col:>34} | " + " | ".join(f"{v:9.4f}" for v in vals[col]))


if __name__ == "__main__":
    main()

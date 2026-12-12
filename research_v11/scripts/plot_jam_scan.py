#!/usr/bin/env python
"""Interference power dose scan on the fixed v53 recipe.

Every arm is bit-identical except `scene.jammer_max_power_w`; the DDQN jammer
still chooses from the same five *relative* levels, so what changes is the
absolute ceiling, not its policy.

Figures
-------
jam_power_scan_reward.png   (a) UAV return convergence, all arms overlaid
                            (b) reward components, end window, grouped bars
jam_power_scan_main.png     2x3 panels: return / sojourn / throughput /
                            similarity / secrecy / actual jammer power

The training CSV is the *sampling* regime. All arms are compared inside one
common episode window, never across windows and never against greedy eval.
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
E_REF = 0.5 * M_UAV * V_MAX ** 2          # 956.25 J per UAV per step
STEPS = 320

# (tag, run dir, colour, multiplier, linestyle)
ARMS = [
    ("0.5x", "runs/v61_jam05w_2000_seed0", "#17a2a2", 0.5, "-"),
    ("1x",   "runs/v53_efly_w10_2000_seed0", "#4a4a4a", 1.0, "-"),
    ("2x",   "runs/v57_jam2w_2000_seed0",  "#1f6fd0", 2.0, "-"),
    ("4x",   "runs/v58_jam4w_2000_seed0",  "#1e8449", 4.0, "-"),
    ("8x",   "runs/v59_jam8w_2000_seed0",  "#e67e22", 8.0, "-"),
    ("16x",  "runs/v60_jam16w_2000_seed0", "#c0392b", 16.0, "--"),  # aux, deep saturation
]

COMPONENTS = [
    ("avg_throughput_reward", "throughput"),
    ("avg_security_reward", "secrecy"),
    ("avg_delay_reward", "delay"),
    ("avg_semantic_penalty", "semantic"),
]


def load(run: str) -> pd.DataFrame | None:
    p = glob.glob(str(ROOT / run / "MAPPO_*.csv"))
    if not p:
        return None
    return pd.read_csv(p[0]).sort_values("episode")


def ma(x: np.ndarray, w: int) -> np.ndarray:
    v = np.convolve(x, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), v])


def energy_penalty(d: pd.DataFrame, w_efly: float = 1.0) -> np.ndarray:
    """CSV has no flight_energy_penalty column: rebuild it from the joules."""
    return -w_efly * np.clip(d["total_flight_energy_joules"] / (STEPS * E_REF), 0.0, 1.0)


def main() -> None:
    data = {}
    for tag, run, col, mult, ls in ARMS:
        d = load(run)
        if d is not None:
            data[tag] = (d, col, mult, ls)
    if not data:
        raise SystemExit("no MAPPO csv found")

    tags = list(data.keys())
    common_end = min(int(d["episode"].max()) for d, _, _, _ in data.values())
    lo = max(1, common_end - 200 + 1)

    # ================= figure 1: reward convergence + components ============
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 6.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    for tag, (d, c, mult, ls) in data.items():
        x = d["episode"].to_numpy()
        y = d["uav_episode_reward"].to_numpy()
        ax.plot(x, y, color=c, lw=0.5, alpha=0.16)
        ax.plot(x, ma(y, 200), color=c, lw=2.0, ls=ls, label=f"{tag}  ({mult:g} W ceiling)")
    ax.axvspan(lo, common_end, color="#999999", alpha=0.10, lw=0)
    ax.annotate("scoring\nwindow", xy=(0.985, 0.04), xycoords="axes fraction",
                fontsize=7.4, color="#555555", ha="right", va="bottom")
    ax.set(title="(a) UAV episode return under increasing jammer power",
           xlabel="training episode", ylabel="episode return (sum over agent-steps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    ax = axes[1]
    ep_vals, names = [], [n for _, n in COMPONENTS] + ["flight\nenergy"]
    for tag in tags:
        d = data[tag][0]
        s = d.loc[d["episode"].between(lo, common_end)]
        ep_vals.append([float(s[c].mean()) * STEPS for c, _ in COMPONENTS] +
                       [float(energy_penalty(s).mean()) * STEPS])
    ep_vals = np.array(ep_vals)
    w = 0.15
    xs = np.arange(len(names))
    for j, tag in enumerate(tags):
        ax.bar(xs + (j - (len(tags) - 1) / 2) * w, ep_vals[j], w,
               label=f"{tag} ({data[tag][2]:g} W)",
               color=data[tag][1], edgecolor="white", lw=0.5,
               hatch="//" if data[tag][3] == "--" else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=8.6)
    ax.set_ylim(-400, 480)
    ax.set(title=f"(b) Reward components, ep {lo}-{common_end} (x{STEPS})",
           ylabel="per-episode contribution to return")
    ax.legend(fontsize=7.4, ncol=3, loc="lower center", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(OUT / "jam_power_scan_reward.png", dpi=175)
    plt.close(fig)
    print(f"[ok] {OUT / 'jam_power_scan_reward.png'}")

    # ================= figure 2: six-panel diagnostic =====================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), constrained_layout=True)
    fig.suptitle("Interference power dose scan — v53 recipe, only the jammer ceiling changes",
                 fontsize=14)
    panels = [
        ("uav_episode_reward", "UAV episode return", axes[0, 0]),
        ("avg_completed_task_sojourn_s", "Task sojourn (s)", axes[0, 1]),
        ("total_episode_throughput_mbits", "Throughput (Mb/episode)", axes[0, 2]),
        ("avg_episode_similarity", "Semantic similarity", axes[1, 0]),
        ("avg_ssr_msuts_per_s", "Semantic secrecy rate", axes[1, 1]),
        ("avg_jammer_power", "Actual jammer power (W)", axes[1, 2]),
    ]
    handles = None
    for col, title, ax in panels:
        for tag, (d, c, mult, ls) in data.items():
            x = d["episode"].to_numpy()
            y = d[col].to_numpy() if col in d else np.full(len(d), np.nan)
            ax.plot(x, y, color=c, lw=0.45, alpha=0.16)
            ax.plot(x, ma(y, 20), color=c, lw=1.9, ls=ls, label=f"{tag} ({mult:g} W)")
        xlabel = "training episode" if ax in (axes[1, 0], axes[1, 1], axes[1, 2]) else ""
        ax.set(title=title, xlabel=xlabel)
        ax.grid(alpha=0.25)
        handles = ax.get_legend_handles_labels()
    # one shared legend: six per-panel legends all sat on top of the data
    fig.legend(*handles, loc="lower center", ncol=6, fontsize=9.0,
               frameon=False, bbox_to_anchor=(0.5, -0.055))
    fig.savefig(OUT / "jam_power_scan_main.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {OUT / 'jam_power_scan_main.png'}")

    # ================= numeric table ======================================
    cols = ["uav_episode_reward", "avg_throughput_reward", "avg_security_reward",
            "avg_delay_reward", "avg_semantic_penalty",
            "avg_completed_task_sojourn_s", "total_episode_throughput_mbits",
            "avg_episode_similarity", "avg_ssr_msuts_per_s",
            "avg_jammer_power", "total_flight_energy_joules"]
    vals = {c: [] for c in cols}
    for tag in tags:
        d = data[tag][0]
        s = d.loc[d["episode"].between(lo, common_end)]
        for c in cols:
            vals[c].append(float(s[c].mean()))
    print(f"\n[window] ep {lo}-{common_end}   (sampling regime, same window for all arms)")
    print(f"{'metric':>34} | " + " | ".join(f"{t:>9}" for t in tags))
    for c in cols:
        print(f"{c:>34} | " + " | ".join(f"{v:9.4f}" for v in vals[c]))
    print(f"{'flight J per Mb':>34} | " + " | ".join(
        f"{vals['total_flight_energy_joules'][i] / vals['total_episode_throughput_mbits'][i]:9.2f}"
        for i in range(len(tags))))
    print(f"{'effective / ceiling W':>34} | " + " | ".join(
        f"{vals['avg_jammer_power'][i] / data[t][2]:9.3f}" for i, t in enumerate(tags)))

    pd.DataFrame({"tag": tags,
                  **{c: vals[c] for c in cols}}).to_csv(OUT / "jam_power_scan_summary.csv",
                                                        index=False)
    print(f"[ok] {OUT / 'jam_power_scan_summary.csv'}")


if __name__ == "__main__":
    main()

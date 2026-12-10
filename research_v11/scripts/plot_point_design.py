"""Reward + component curves for the three-point design (experiment_log.md §36).

Arms
    v40  W_V4_EFLIGHT=0.0  uav_diversity_w=0.3   seed0 only  (historical control)
    v54  W_V4_EFLIGHT=0.0  uav_diversity_w=0.0   seed0/1/2
    v53  W_V4_EFLIGHT=1.0  uav_diversity_w=0.0   seed0/1/2

Notes
* All curves are 200-episode moving averages with a 'valid' window, so the x
  axis starts at episode 200 and the tail is not pulled down by a short window.
* `avg_flight_energy_penalty` is NOT written by the CSV writer (the reward dict
  has the key but `train_mappo_sea_noLLM.py` uses a fixed column list), so it is
  reconstructed here from first principles:
      pen = -W * clip(E_step / E_ref, 0, 1),  E_ref = 0.5 * m_uav * v_max^2
  with E_step = total_flight_energy_joules / (N_uav * N_steps), m_uav = 8.5 kg,
  v_max = 15 m/s  ->  E_ref = 956.25 J.  W = 1.0 for v53, 0.0 otherwise.
* Flight energy per Mb uses the training (sampling) policy. Cross-arm energy
  claims must come from the greedy evaluation, not from these curves.

Usage
    /d/anaconda/python.exe scripts/plot_point_design.py
    /d/anaconda/python.exe scripts/plot_point_design.py --ep-max 1400
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "reports", "point_design_2026-12-10")

M_UAV = 8.5
V_MAX = 15.0
E_REF = 0.5 * M_UAV * V_MAX ** 2      # 956.25 J per agent-step
N_UAV = 4
N_STEPS = 80

ARMS = [
    ("v40", "v40_routeA_attn_2000_seed0", 0.0, "#7f8c8d", "-"),
    ("v54 (W=0)", "v54_efly_w00_2000_seed{seed}", 0.0, "#c0392b", "--"),
    ("v53 (W=1)", "v53_efly_w10_2000_seed{seed}", 1.0, "#1f4e79", "-"),
]
SEEDS_MULTI = (0, 1, 2)


def find_csv(run_name: str) -> str | None:
    d = os.path.join(RUNS, run_name)
    if not os.path.isdir(d):
        return None
    hits = [f for f in os.listdir(d)
            if f.startswith("MAPPO_") and f.endswith(".csv")]
    return os.path.join(d, hits[0]) if hits else None


def load(run_name: str, w_efly: float) -> pd.DataFrame | None:
    f = find_csv(run_name)
    if f is None:
        return None
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    es = d["total_flight_energy_joules"] / (N_UAV * N_STEPS)
    d["rec_efly_pen"] = -w_efly * np.clip(es / E_REF, 0.0, 1.0)
    d["flight_j_per_mb"] = (d["total_flight_energy_joules"]
                            / d["total_episode_throughput_mbits"].clip(lower=1e-9))
    return d


def ma(x, w: int, ep: np.ndarray):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return np.array([]), np.array([])
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid"), ep[w - 1:]


def stack(series: list[pd.Series]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and s.e.m. across seeds, aligned on episode index."""
    m = pd.concat(series, axis=1)
    return m.mean(axis=1).to_numpy(), (m.std(axis=1, ddof=1)
                                       / np.sqrt(m.shape[1])).to_numpy()


def style() -> None:
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.0, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
        "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
        "ytick.color": "#1b2631", "figure.facecolor": "white",
        "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
        "legend.frameon": False,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-max", type=int, default=0, help="clip x axis (0 = auto)")
    ap.add_argument("--window", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    style()

    # ---------------- load ----------------
    curves = {}      # label -> list of (ep, value) series per seed
    raw = {}
    for label, pattern, w, color, ls in ARMS:
        seeds = SEEDS_MULTI if "{seed}" in pattern else (0,)
        frames = []
        for s in seeds:
            d = load(pattern.format(seed=s), w)
            if d is not None:
                frames.append(d)
        if not frames:
            print(f"  [skip] {label}: no csv yet")
            continue
        raw[label] = frames
        print(f"  [ok]   {label}: {len(frames)} seed(s), "
              f"{len(frames[0])} episodes each")

    if not raw:
        raise SystemExit("nothing to plot yet")

    ep_max = args.ep_max or max(len(f) for fs in raw.values() for f in fs)

    def arm_curve(label, col):
        frames = raw[label]
        eps = np.arange(1, len(frames[0]) + 1)
        if len(frames) == 1:
            y, x = ma(frames[0][col], args.window, eps)
            return x, y, None
        ser = []
        for f in frames:
            y, x = ma(f[col], args.window, np.arange(1, len(f) + 1))
            ser.append(pd.Series(y, index=x))
        mu, se = stack(ser)
        return ser[0].index.to_numpy(), mu, se

    meta = {a[0]: a for a in ARMS}

    # ---------------- figure 1: return / components / energy / QoS ----------
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4))

    ax = axes[0, 0]
    for label in ("v40", "v54 (W=0)", "v53 (W=1)"):
        if label not in raw:
            continue
        _, _, w, color, ls = meta[label]
        x, y, se = arm_curve(label, "uav_episode_reward")
        ax.plot(x, y, color=color, lw=2.2 if label.startswith("v53") else 1.7, ls=ls,
                label=label)
        if se is not None:
            ax.fill_between(x, y - se, y + se, color=color, alpha=0.16, lw=0)
    ax.set_xlabel("episode")
    ax.set_ylabel("UAV episode return")
    ax.set_title("(a) UAV return: same rise, different level")
    ax.legend(loc="lower right", fontsize=8.4)
    ax.set_xlim(args.window, ep_max)

    ax = axes[0, 1]
    comps = [("avg_throughput_reward", "throughput", "#7d3c98"),
             ("avg_security_reward", "security (SSR)", "#1e8449"),
             ("avg_delay_reward", "queue delay", "#2471a3"),
             ("avg_semantic_penalty", "semantic hinge", "#c0392b"),
             ("rec_efly_pen", "flight energy (recon.)", "#b9770e"),
             ("avg_diversity_bonus", "diversity", "#7f8c8d")]
    if "v53 (W=1)" in raw:
        for col, lab, color in comps:
            x, y, _ = arm_curve("v53 (W=1)", col)
            if len(x) == 0:
                continue
            if np.nanmax(np.abs(y)) < 1e-6:
                continue
            ax.plot(x, y, color=color, lw=1.8, label=lab)
    ax.axhline(0.0, color="#95a5a6", lw=0.9)
    ax.set_xlabel("episode")
    ax.set_ylabel("reward component (per agent-step)")
    ax.set_title("(b) v53 components: throughput/SSR give, energy takes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.8,
              ncol=3, columnspacing=1.1, handlelength=1.6)
    ax.set_xlim(args.window, ep_max)

    ax = axes[1, 0]
    for label in ("v40", "v54 (W=0)", "v53 (W=1)"):
        if label not in raw:
            continue
        _, _, w, color, ls = meta[label]
        x, y, se = arm_curve(label, "flight_j_per_mb")
        ax.plot(x, y, color=color, lw=2.2 if label.startswith("v53") else 1.7,
                ls=ls, label=label)
        if se is not None:
            ax.fill_between(x, y - se, y + se, color=color, alpha=0.16, lw=0)
    ax.set_xlabel("episode")
    ax.set_ylabel("flight energy per Mb  (J/Mb, sampling policy)")
    ax.set_title("(c) energy intensity during training: the penalised arm stays on\n"
                 "a lower track (sampling policy; greedy verdict in fig. 2)")
    ax.legend(fontsize=8.4)
    ax.set_xlim(args.window, ep_max)

    ax = axes[1, 1]
    ax.plot(*arm_curve("v53 (W=1)", "avg_completed_task_sojourn_s")[:2]
            if "v53 (W=1)" in raw else ([], []), color="#c0392b", lw=2.0,
            label="sojourn  v53")
    if "v54 (W=0)" in raw:
        ax.plot(*arm_curve("v54 (W=0)", "avg_completed_task_sojourn_s")[:2],
                color="#e59866", lw=1.6, ls="--", label="sojourn  v54")
    ax.set_xlabel("episode")
    ax.set_ylabel("mean task sojourn (s)", color="#c0392b")
    ax.tick_params(axis="y", colors="#c0392b")
    ax.set_title("(d) QoS stays put while energy falls")
    ax2 = ax.twinx()
    if "v53 (W=1)" in raw:
        ax2.plot(*arm_curve("v53 (W=1)", "avg_ssr_msuts_per_s")[:2],
                 color="#1e8449", lw=1.8, label="SSR  v53")
    if "v54 (W=0)" in raw:
        ax2.plot(*arm_curve("v54 (W=0)", "avg_ssr_msuts_per_s")[:2],
                color="#7dcea0", lw=1.5, ls="--", label="SSR  v54")
    ax2.set_ylabel("semantic SSR (Msuts/s)", color="#1e8449")
    ax2.tick_params(axis="y", colors="#1e8449")
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    # inline labels instead of a legend (a legend here sits on top of the curves)
    if "v53 (W=1)" in raw:
        x, y, _ = arm_curve("v53 (W=1)", "avg_completed_task_sojourn_s")
        if len(x):
            i = int(len(x) * 0.42)
            ax.annotate("sojourn (left)", xy=(x[i], y[i]), xytext=(0, 11),
                        textcoords="offset points", fontsize=8.0, color="#c0392b")
        x, y, _ = arm_curve("v53 (W=1)", "avg_ssr_msuts_per_s")
        if len(x):
            i = int(np.nanargmax(y))
            ax2.annotate("SSR (right)", xy=(x[i], y[i]), xytext=(-14, -22),
                         textcoords="offset points", fontsize=8.0, color="#1e8449")
    ax.set_xlim(args.window, ep_max)

    fig.suptitle(f"Three-point design, {args.window}-episode moving average "
                 f"(shaded = ±1 s.e.m. over seeds)", fontsize=11.4, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    p1 = os.path.join(OUT, "point_design_reward.png")
    fig.savefig(p1, bbox_inches="tight")
    print("saved", p1)

    # ---------------- figure 2: per-component v53 vs v54 ----------------
    grid = [("avg_throughput_reward", "throughput", "#7d3c98"),
            ("avg_security_reward", "security (SSR)", "#1e8449"),
            ("avg_delay_reward", "queue delay", "#2471a3"),
            ("avg_semantic_penalty", "semantic hinge", "#c0392b"),
            ("rec_efly_pen", "flight energy (recon.)", "#b9770e"),
            ("avg_ssr_msuts_per_s", "semantic SSR (metric)", "#148f77")]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 5.6))
    for ax, (col, lab, color) in zip(axes.ravel(), grid):
        for label in ("v54 (W=0)", "v53 (W=1)"):
            if label not in raw:
                continue
            _, _, w, c, ls = meta[label]
            x, y, se = arm_curve(label, col)
            if len(x) == 0:
                continue
            ax.plot(x, y, color=c, lw=1.9 if label.startswith("v53") else 1.4,
                    ls=ls, label=label)
            if se is not None:
                ax.fill_between(x, y - se, y + se, color=c, alpha=0.16, lw=0)
        ax.set_title(lab, fontsize=9.6)
        ax.set_xlabel("episode")
        ax.set_xlim(args.window, ep_max)
        ax.grid(alpha=0.18, lw=0.6)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Component-by-component: v53 (energy penalty on) vs v54 (off)",
                 fontsize=11.2, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    p2 = os.path.join(OUT, "point_design_components.png")
    fig.savefig(p2, bbox_inches="tight")
    print("saved", p2)


if __name__ == "__main__":
    main()

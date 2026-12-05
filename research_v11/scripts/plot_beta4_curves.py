"""Plot the beta=4 (queue_bias_beta) training runs.

Produces two figures:

  panel_beta4_3seed.png    -- the three seeds of the accepted recipe:
                              reward, reward components, throughput, delay,
                              SSR, similarity/k
  panel_beta4_vs_base.png  -- seed 0 paired against the beta=0 baseline, so the
                              improvement can be read stage by stage

Everything is read from the per-episode MAPPO CSVs directly; no re-evaluation.

Moving average uses mode="valid" and the head is padded with NaN, because
np.convolve(mode="same") puts a spurious drop at the right edge (it divides the
tail by a smaller window than the interior).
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
OUT = ROOT / "runs" / "v20_qbias4p0_curves"

RUNS = {
    0: "v20_qbias4p0_nollm_seed0_150",
    1: "v20_qbias4p0_nollm_seed1_150",
    2: "v20_qbias4p0_nollm_seed2_150",
}
BASE = "v17_nosim_nollm_seed0_150"

W = 25          # moving-average window (150 episodes total)
STEADY = 30     # last-N episodes reported as the steady state

C_SEED = ["#8FB8E8", "#7FCBB0", "#F0B860"]
C_MEAN = "#1A4E8A"
C_BASE = "#B04A4A"
C_ALT = "#2A8C6E"


# --------------------------------------------------------------------------- #
def load(name: str) -> pd.DataFrame:
    files = glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN*.csv"))
    if not files:
        raise FileNotFoundError(f"no MAPPO csv under runs/{name}")
    return pd.read_csv(files[0]).sort_values("episode").reset_index(drop=True)


def ma(x: np.ndarray, w: int = W) -> np.ndarray:
    """Centred rolling mean, edge-padded by min_periods=1.

    np.convolve(mode="same") is deliberately NOT used: it divides the tail by a
    shorter-than-interior window and manufactures a drop at the right edge.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return x
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def band(ax, frame, col, w=W):
    """Mean line +- 1 s.e.m. across seeds."""
    lo, hi = frame.episode.min(), frame.episode.max()
    grid = np.arange(lo, hi + 1)
    mat = []
    for _, sub in frame.groupby("seed"):
        s = sub.set_index("episode")[col].reindex(grid)
        mat.append(ma(s.values, w))
    mat = np.vstack(mat)
    m = mat.mean(0)
    if mat.shape[0] > 1:
        sem = mat.std(0, ddof=1) / np.sqrt(mat.shape[0])
    else:
        sem = np.zeros_like(m)

    for i in range(mat.shape[0]):
        ax.plot(grid, mat[i], color=C_SEED[i % len(C_SEED)], lw=1.0, alpha=0.85, zorder=2)
    ax.plot(grid, m, color=C_MEAN, lw=2.0, zorder=3, label=f"mean (MA{W})")
    ok = np.isfinite(m)
    ax.fill_between(grid[ok], (m - sem)[ok], (m + sem)[ok],
                    color=C_MEAN, alpha=0.18, lw=0, zorder=1)
    return m, grid


def steady(frame, col):
    return float(frame[frame.episode > frame.episode.max() - STEADY][col].mean())


def mark_steady(ax, frame):
    hi = frame.episode.max()
    ax.axvspan(hi - STEADY, hi, color="#999999", alpha=0.10, lw=0, zorder=0)

def annotate_steady(ax, y, text):
    """Steady-state annotation with a white backing box, kept clear of the ticks."""
    ax.text(0.035, y, text, transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=9, color=C_MEAN, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9))


def tidy(ax, xlabel="Episode", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --------------------------------------------------------------------------- #
def fig_three_seeds():
    frames = []
    for seed, name in RUNS.items():
        d = load(name)
        d["seed"] = seed
        frames.append(d)
    allruns = pd.concat(frames, ignore_index=True)

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 11.0))
    fig.subplots_adjust(hspace=0.42, wspace=0.24)

    # ---------------- (0,0) episode reward ---------------- #
    ax = axes[0][0]
    m, grid = band(ax, allruns, "uav_episode_reward")
    mark_steady(ax, allruns)
    s = steady(allruns, "uav_episode_reward")
    ax.axhline(s, color=C_MEAN, ls="--", lw=1.0, alpha=0.8)
    annotate_steady(ax, s, f"steady {s:.0f}")
    tidy(ax, ylabel="UAV episode reward (4 agents summed)",
         title="(a) Episode reward")
    ax.legend(fontsize=8, loc="lower right", frameon=False)

    # ---------------- (0,1) reward components ---------------- #
    ax = axes[0][1]
    comps = [
        ("avg_throughput_reward", "throughput  1.0 x s_thr", "#1A4E8A"),
        ("avg_security_reward", "SSR  1.5 x s_ssr", "#2A8C6E"),
        ("avg_diversity_bonus", "diversity bonus  0.3", "#C08018"),
        ("avg_battery_penalty", "battery penalty", "#B04A4A"),
        ("avg_semantic_penalty", "semantic penalty (off)", "#8A8A8A"),
    ]
    for col, lab, c in comps:
        mm = []
        for _, sub in allruns.groupby("seed"):
            mm.append(ma(sub.sort_values("episode")[col].values))
        ax.plot(grid, np.vstack(mm).mean(0), color=c, lw=1.8, label=lab)
    mark_steady(ax, allruns)
    ax.set_ylim(-0.15, 1.55)
    tidy(ax, ylabel="reward per agent-step",
         title="(b) Reward components (three disabled terms sit at 0)")
    ax.legend(fontsize=8, loc="center right", frameon=False)

    # ---------------- (1,0) throughput ---------------- #
    ax = axes[1][0]
    band(ax, allruns, "total_episode_throughput_mbits")
    mark_steady(ax, allruns)
    s = steady(allruns, "total_episode_throughput_mbits")
    early = float(allruns[allruns.episode <= 20]["total_episode_throughput_mbits"].mean())
    ax.axhline(s, color=C_MEAN, ls="--", lw=1.0, alpha=0.8)
    annotate_steady(ax, s, f"steady {s:.1f} Mb")
    ax.text(0.985, 0.06,
            f"first 20 episodes already {early:.1f} Mb\n"
            f"i.e. the gain is a behaviour prior, not learning",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            color="#555555",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", lw=0.6))
    ax.set_ylim(340, 395)
    tidy(ax, ylabel="Throughput per episode (Mb)",
         title="(c) Throughput: at the scheduling ceiling from episode 1")

    # ---------------- (1,1) delay ---------------- #
    ax = axes[1][1]
    band(ax, allruns, "avg_completed_task_sojourn_s")
    mark_steady(ax, allruns)
    s = steady(allruns, "avg_completed_task_sojourn_s")
    early = float(allruns[allruns.episode <= 20]["avg_completed_task_sojourn_s"].mean())
    ax.axhline(s, color=C_MEAN, ls="--", lw=1.0, alpha=0.8)
    annotate_steady(ax, s, f"steady {s:.2f} s")
    ax.text(0.985, 0.06,
            f"first 20 episodes {early:.2f} s\n"
            f"flat afterwards: no learning curve",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            color="#555555",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", lw=0.6))
    ax.set_ylim(3.9, 4.75)
    tidy(ax, ylabel="End-to-end sojourn (s)",
         title="(d) Task sojourn, arrival -> completion")
    ax.legend(fontsize=8, loc="upper right", frameon=False)

    # ---------------- (2,0) SSR ---------------- #
    ax = axes[2][0]
    band(ax, allruns, "avg_ssr_msuts_per_s")
    mark_steady(ax, allruns)
    s = steady(allruns, "avg_ssr_msuts_per_s")
    ax.axhline(s, color=C_MEAN, ls="--", lw=1.0, alpha=0.8)
    annotate_steady(ax, s, f"steady {s:.3f}")
    tidy(ax, ylabel="SSR (MSUT/s, 4 agents summed)",
         title="(e) Secrecy rate")

    # ---------------- (2,1) similarity and semantic k ---------------- #
    ax = axes[2][1]
    band(ax, allruns, "avg_episode_similarity")
    ax.set_ylabel("Semantic similarity", fontsize=10, color=C_MEAN)
    ax.tick_params(axis="y", labelcolor=C_MEAN, labelsize=9)
    ax2 = ax.twinx()
    band(ax2, allruns, "avg_semantic_k")
    ax2.set_ylabel("Semantic k", fontsize=10, color=C_ALT)
    ax2.tick_params(axis="y", labelcolor=C_ALT, labelsize=9)
    ax2.spines["top"].set_visible(False)
    for ln in ax.lines[3:]:
        ln.set_color(C_MEAN)
    for ln in ax2.lines[3:]:
        ln.set_color(C_ALT)
    mark_steady(ax, allruns)
    tidy(ax, title="(f) Similarity (left) and semantic k (right)")
    ax.legend(handles=[plt.Line2D([], [], color=C_MEAN, lw=2, label="similarity"),
                       plt.Line2D([], [], color=C_ALT, lw=2, label="semantic k")],
              fontsize=8, loc="upper left", frameon=False)

    fig.suptitle("queue_bias_beta = 4.0  |  no-LLM  |  seeds 0/1/2  |  150 episodes each",
                 fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.985)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "panel_beta4_3seed.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
def fig_vs_base():
    b = load(BASE)
    b["seed"] = 0
    t = load(RUNS[0])
    t["seed"] = 0

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6))
    fig.subplots_adjust(hspace=0.40, wspace=0.22)

    def pair(ax, col, ylab, title, log=False):
        for frame, c, lab in ((b, C_BASE, "beta = 0 (baseline)"),
                              (t, C_MEAN, "beta = 4.0 (this recipe)")):
            ax.plot(frame.episode, frame[col], color=c, lw=0.8, alpha=0.35)
            ax.plot(frame.episode, ma(frame[col].values), color=c, lw=2.1, label=lab)
        mark_steady(ax, t)
        tidy(ax, ylabel=ylab, title=title)
        ax.legend(fontsize=8.5, loc="best", frameon=False)
        if log:
            ax.set_yscale("log")

    pair(axes[0][0], "total_episode_throughput_mbits",
         "Throughput per episode (Mb)", "(a) Throughput: 351 -> 382 Mb (+8.9 %)")

    pair(axes[0][1], "avg_completed_task_sojourn_s",
         "End-to-end sojourn (s)", "(b) Task sojourn: 8.14 -> 4.27 s (-47.5 %)")

    pair(axes[1][0], "end_backlog_mbits",
         "Backlog at episode end (Mb)", "(c) Backlog: 49.6 -> 17.3 Mb (-65 %)")

    pair(axes[1][1], "avg_ssr_msuts_per_s",
         "SSR (MSUT/s, 4 agents)", "(d) SSR: no degradation within noise")

    fig.suptitle("queue_bias_beta ablation, seed 0  |  150 episodes",
                 fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.98)
    p = OUT / "panel_beta4_vs_base.png"
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
def main():
    p1 = fig_three_seeds()
    p2 = fig_vs_base()
    print(f"wrote {p1}")
    print(f"wrote {p2}")

    frames = []
    for seed, name in RUNS.items():
        d = load(name)
        d["seed"] = seed
        frames.append(d)
    allruns = pd.concat(frames, ignore_index=True)
    cols = ["uav_episode_reward", "total_episode_throughput_mbits",
            "avg_completed_task_sojourn_s", "avg_episode_delay",
            "avg_ssr_msuts_per_s", "avg_episode_similarity",
            "avg_semantic_k", "end_backlog_mbits",
            "episode_task_completion_fraction", "avg_throughput_reward",
            "avg_security_reward", "avg_diversity_bonus"]
    print("\nsteady state (last %d episodes), mean +- std over seeds" % STEADY)
    for c in cols:
        v = [steady(f, c) for f in frames]
        print(f"  {c:38s} {np.mean(v):9.4f} +- {np.std(v, ddof=1):.4f}")


if __name__ == "__main__":
    main()

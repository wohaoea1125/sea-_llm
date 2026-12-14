"""Live LLM vs replayed prior: same schedule, same warm start, different prior sharpness.

v63 and w1 are the SAME configuration -- warm start 800, alpha 0.6 -> 0.15 over
800, same 25 users / 4 UAVs / seed 0.  The only difference is where the prior
matrix comes from:

  v63  real qwen-flash call, regenerated every episode   (2400 API calls)
  w1   fixed v55 matrix replayed offline                 (0 API calls)

w1 clears all three pre-registered criteria (+6.25 return, +22.9% secrecy).
v63 does not (-3.75, -6.0%).  The reason is visible in the sixth panel: the
prior matrix width.  Uniform over 25 UEs is ln(25) = 3.22 nat.  The replayed
matrix keeps about 4.4 effective candidates (1.49 nat); the live model returns
about 12 (2.49 nat).  At alpha = 0.15, mixing with a 12-wide prior is nearly
mixing with nothing.

Usage:  python scripts/plot_live_vs_replay.py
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
OUT = ROOT / "reports" / "live_vs_replay_2026-12-14"

ARMS = {
    "v63": ("v63_llm_warm800_2000_seed0", "live qwen-flash (2400 calls)", "#c0392b", "-"),
    "w1": ("w1_warm800_audition", "replayed v55 matrix (0 calls)", "#2471a3", "-"),
    "v53": ("v53_efly_w10_2000_seed0", "no LLM (v53)", "#2c3e50", "--"),
    "v55": ("v55_llm_v53_2000_seed0", "live LLM, no warm start", "#95a5a6", "--"),
}

PANELS = [
    ("uav_episode_reward", "Return (per episode)"),
    ("avg_episode_delay", "Mean delivery time (s)"),
    ("avg_ssr_msuts_per_s", "Secrecy rate (Msuts/s)"),
    ("total_flight_energy_joules", "Flight energy (J/episode)"),
    ("total_episode_throughput_mbits", "Throughput (Mbit/episode)"),
    ("episode_sojourn_p95_s", "Delivery time p95 (s)"),
]

WARM = 800


def load(arm: str) -> pd.DataFrame | None:
    fs = glob.glob(str(ROOT / "runs" / arm / "MAPPO_*.csv"))
    return pd.read_csv(fs[0]) if fs else None


def load_diag(arm: str) -> pd.DataFrame | None:
    fs = [x for x in glob.glob(str(ROOT / "runs" / arm / "*.csv")) if "llm_diag" in x]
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
        for k in ("v53", "v55", "w1", "v63"):
            d = data[k]
            if d is None:
                continue
            d = d[d.episode <= 2000]
            y = d[col].to_numpy(dtype=float)
            ep = d["episode"].to_numpy()
            ys, idx = ma_valid(y, 20)
            ax.plot(ep, y, color=ARMS[k][2], lw=0.3, alpha=0.07)
            tail = d[(d.episode >= 1801) & (d.episode <= 2000)][col].mean()
            ax.plot(ep[idx], ys, color=ARMS[k][2], lw=1.7, ls=ARMS[k][3],
                    label=f"{ARMS[k][1]}  ({tail:.2f})")
        ax.axvline(WARM, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("episode")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=6.8, frameon=False, loc="best")

    fig.suptitle(
        "Identical schedule, identical warm start -- the only difference is where the prior matrix comes from.\n"
        "The live model returns a much FLATTER prior (2.49 vs 1.49 nat), so at alpha=0.15 it is nearly mixing with noise.\n"
        "25 users / 4 UAVs, seed 0.  Uniform over 25 UEs = 3.22 nat.",
        fontsize=11.0, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = OUT / "live_vs_replay.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("wrote", p)

    # --- second figure: prior sharpness, the mechanism panel ---
    fig2, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for k in ("w1", "v63"):
        g = load_diag(ARMS[k][0])
        if g is None:
            continue
        y = np.exp(g["uav_prior_entropy"].to_numpy(dtype=float))
        ep = g["episode"].to_numpy()
        ys, idx = ma_valid(y, 20)
        ax[0].plot(ep, y, color=ARMS[k][2], lw=0.35, alpha=0.09)
        ax[0].plot(ep[idx], ys, color=ARMS[k][2], lw=1.9,
                   label=f"{ARMS[k][1]}  ({ys[-1]:.1f})")
        a = g["alpha_prior"].to_numpy(dtype=float)
        ax[1].plot(ep, a, color=ARMS[k][2], lw=1.9,
                   label=f"{ARMS[k][1]}  ({a[-1]:.3f})")
    ax[0].axhline(25, color="#7f8c8d", lw=1.0, ls=":", alpha=0.9)
    ax[0].text(30, 25.6, "uniform over all 25 UEs", fontsize=7.5, color="#7f8c8d")
    ax[0].set_ylim(0, 27)
    ax[0].set_title("Prior width: effective number of candidate UEs  exp(entropy)", loc="left")
    ax[0].set_xlabel("episode")
    ax[0].set_ylabel("effective #UEs")
    ax[0].axvline(WARM, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
    ax[0].grid(alpha=0.25, lw=0.5)
    ax[0].legend(fontsize=7.5, frameon=False)

    ax[1].set_title("Mixing weight alpha (identical by design)", loc="left")
    ax[1].set_xlabel("episode")
    ax[1].set_ylabel("alpha_prior")
    ax[1].axvline(WARM, color="#7f8c8d", lw=0.9, ls=":", alpha=0.8)
    ax[1].grid(alpha=0.25, lw=0.5)
    ax[1].legend(fontsize=7.5, frameon=False)
    fig2.suptitle("Same mixing weight, 2.7x different prior width: the live prior is diluted",
                  fontsize=10.8, y=1.02)
    fig2.tight_layout(rect=(0, 0, 1, 0.94))
    p2 = OUT / "prior_width.png"
    fig2.savefig(p2, dpi=170, bbox_inches="tight")
    print("wrote", p2)

    rows = []
    for k, (arm, label, _, _) in ARMS.items():
        d = data[k]
        if d is None:
            continue
        g = load_diag(arm)
        for lo, hi, tag in ((201, 400, "ep201-400"), (1801, 2000, "ep1801-2000")):
            t = d[(d.episode >= lo) & (d.episode <= hi)]
            if t.empty:
                continue
            rec = {"arm": arm, "prior_source": label, "window": tag, "n": len(t),
                   "reward": round(float(t.uav_episode_reward.mean()), 2),
                   "thr_Mb": round(float(t.total_episode_throughput_mbits.mean()), 2),
                   "soj_s": round(float(t.avg_episode_delay.mean()), 4),
                   "p95_s": round(float(t.episode_sojourn_p95_s.mean()), 3),
                   "sim": round(float(t.avg_episode_similarity.mean()), 4),
                   "SSR": round(float(t.avg_ssr_msuts_per_s.mean()), 4),
                   "fly_J": round(float(t.total_flight_energy_joules.mean()), 1),
                   "compl": round(float(t.episode_task_completion_fraction.mean()), 4)}
            if g is not None:
                tt = g[(g.episode >= lo) & (g.episode <= hi)]
                if len(tt):
                    rec["prior_entropy_nat"] = round(float(tt.uav_prior_entropy.mean()), 3)
                    rec["prior_eff_n"] = round(float(np.exp(tt.uav_prior_entropy.mean())), 2)
                    rec["llm_calls"] = int(tt.llm_calls.max()) if "llm_calls" in tt else 0
            rows.append(rec)
    df = pd.DataFrame(rows)
    csv = OUT / "live_vs_replay_summary.csv"
    df.to_csv(csv, index=False)
    print("wrote", csv)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

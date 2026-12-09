"""Plot the MDP-signal diagnosis: reward resolution vs. what the metrics actually do."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "mdp_signal_v31"
TRAIN_CSV = (ROOT / "runs" / "v31_llm_a30_1000_seed0" /
             "MAPPO_DDQN_LLM_v17standardJoint_users25_uavs4_seed0_jlr3e-05_jti1_20261208_135529.csv")

LABEL = {
    "roundrobin_hover": "round-robin UE, hover",
    "maxbacklog_hover": "max-backlog UE, hover",
    "maxbacklog_fly": "max-backlog UE, fly",
    "rand_ue_hover": "random UE, hover",
    "rand_ue_fly": "random UE, fly",
    "alledge_hover": "max-backlog, all-edge (off=1)",
    "alllocal_hover": "max-backlog, all-local (off=0)",
    "nearest_hover": "nearest UE, hover",
    "k20_hover": "max-backlog, k=20",
    "k1_hover": "max-backlog, k=1",
    "full_random": "uniform random (all dims)",
    "learned": "trained MAPPO (argmax)",
}


def main() -> None:
    df = pd.read_csv(RUN / "per_episode.csv")
    agg = df.groupby("policy").agg(
        reward=("episode_reward", "mean"),
        reward_sem=("episode_reward", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        soj=("sojourn_s", "mean"),
        thr=("throughput_mb", "mean"),
        ontime4=("ontime_4", "mean"),
        s_thr=("throughput_reward", "mean"),
    ).sort_values("reward")

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 1.1, 1.15]})

    # ---------------- (a) reward ordering, coloured by sojourn ----------------
    ax = axes[0]
    cmap = plt.get_cmap("RdYlGn_r")
    soj_lo, soj_hi = 3.3, 11.0
    colors = [cmap(np.clip((v - soj_lo) / (soj_hi - soj_lo), 0, 1)) for v in agg["soj"]]
    y = np.arange(len(agg))
    ax.barh(y, agg["reward"], color=colors, edgecolor="0.25", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(p, p) for p in agg.index], fontsize=9)
    ax.axvline(0.0, color="0.3", lw=0.8)
    for yi, (p, r) in enumerate(agg["reward"].items()):
        inside = abs(r) > 0.45
        ax.text(r + (0.03 if r >= 0 else -0.03) if not inside else (r / 2),
                yi, f"{r:+.2f}", va="center",
                ha="left" if r >= 0 else "right", fontsize=8.5,
                color="white" if (inside and r < 0) else "black",
                fontweight="bold" if p == "learned" else "normal")
    ax.set_xlabel("training reward per agent-step")
    ax.set_title("(a) Same reward, twelve policies\n"
                 "bar colour = end-to-end sojourn (green fast, red slow)", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(-5.3, 2.35)
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(soj_lo, soj_hi))
    cb = fig.colorbar(sm, ax=ax, pad=0.015, fraction=0.045)
    cb.set_label("sojourn (s)", fontsize=9)

    # ---------------- (b) the training curve is flat ----------------
    ax = axes[1]
    d = pd.read_csv(TRAIN_CSV)
    r = d["uav_episode_reward"].values / 320.0
    ma = pd.Series(r).rolling(51, min_periods=1).mean().values
    ax.plot(d["episode"], r, color="0.72", lw=0.5, label="per-episode")
    ax.plot(d["episode"], ma, color="#1f4e79", lw=2.0, label="MA(51)")
    base = ma[:50].mean()
    ax.axhline(base, color="#c00000", ls="--", lw=1.2)
    ax.annotate(f"ep1-50 mean {base:.3f}", xy=(20, base), xytext=(120, base - 0.16),
                fontsize=9, color="#c00000",
                arrowprops=dict(arrowstyle="->", color="#c00000", lw=0.9))
    end = ma[-50:].mean()
    ax.annotate(f"ep951-1000 mean {end:.3f}\n(+{100*(end-base)/base:.2f} % in 1000 eps)",
                xy=(950, end), xytext=(300, 1.845), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="0.2", lw=0.9))
    ymin, ymax = 1.45, 1.90
    ax.set_ylim(ymin, ymax)
    ax.axhspan(base * 0.98, base * 1.02, color="#c00000", alpha=0.08)
    ax.set_xlabel("training episode")
    ax.set_ylabel("reward per agent-step")
    ax.set_title("(b) The 1000-episode curve is flat\n"
                 "3x zoom on y; pink band = +-2 %", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)

    # ---------------- (c) each term uses a sliver of its nominal range ----------------
    ax = axes[2]
    terms = [
        ("throughput  s_thr", 2.0, 1.464 - 1.088),
        ("k penalty (the one\nthing that did move)", 6.0, 5.50),
        ("similarity hinge", 1.5, -0.144 - (-0.326)),
        ("SSR  s_ssr", 3.0, 0.482 - 0.247),
    ]
    terms.sort(key=lambda t: t[2] / t[1])
    yy = np.arange(len(terms))
    frac = [100 * used / nom for _, nom, used in terms]
    cols = ["#c00000" if f < 25 else "#1f4e79" for f in frac]
    ax.barh(yy, frac, color=cols, edgecolor="0.25", linewidth=0.6)
    for i, f in enumerate(frac):
        ax.text(f + 1.5, i, f"{f:.0f} %", va="center", fontsize=10,
                fontweight="bold", color=cols[i])
    ax.axvline(25, color="0.5", ls=":", lw=1.0)
    ax.text(26, -0.75, "25 %", fontsize=8, color="0.5")
    ax.set_yticks(yy)
    ax.set_yticklabels([t[0] for t in terms], fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("share of the term's nominal range spanned by the 12 policies (%)")
    ax.set_title("(c) Only the k-penalty is doing any work\n"
                 "the objectives spend <20 % of their own scale", fontsize=11)
    ax.grid(axis="x", alpha=0.25)

    out = RUN / "diagnosis.png"
    fig.savefig(out, dpi=170)
    print(f"wrote {out}")

    print("\nreward spread = %.3f .. %.3f  (%.3f units)"
          % (agg["reward"].min(), agg["reward"].max(),
             agg["reward"].max() - agg["reward"].min()))
    print("sojourn spread = %.2f .. %.2f s (%.1fx)"
          % (agg["soj"].min(), agg["soj"].max(), agg["soj"].max() / agg["soj"].min()))
    print("throughput spread = %.1f .. %.1f Mb (%.1f%%)"
          % (agg["thr"].min(), agg["thr"].max(),
             100 * (agg["thr"].max() / agg["thr"].min() - 1)))
    print("\ntop-5 by reward:")
    print(agg.tail(5)[["reward", "soj", "thr", "ontime4"]].round(3).to_string())


if __name__ == "__main__":
    main()

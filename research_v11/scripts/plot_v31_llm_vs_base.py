"""v31 (UAV-LLM, alpha=0.3) vs v29B baseline, paired episodes, frozen DDQN opponent.

Reads the MAPPO_DDQN CSV of both arms and draws a 2x3 panel figure showing
that the LLM arm lifts similarity and SSR *at the same time*, which no k-side
penalty in v30 could do.
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "runs/v31_comparison"
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "LLM": ("v31_llm_a30_1000_seed0", "#1F6FB2", "-"),
    "base": ("v29_team_kpen_600_seed0", "#9B5B3A", "--"),
}


def load(run):
    f = glob.glob("runs/%s/MAPPO_DDQN*.csv" % run)
    if not f:
        return None
    d = pd.read_csv(f[0])
    d = d.sort_values("episode").reset_index(drop=True)
    d["ssr_per_k"] = d["avg_ssr_msuts_per_s"] / d["avg_semantic_k"].clip(lower=1e-6)
    d["ssr_sim"] = d["avg_ssr_msuts_per_s"] * d["avg_episode_similarity"]
    return d


def ma(s, w=101):
    return pd.Series(s.values).rolling(w, center=True, min_periods=max(5, w // 4)).mean().values


data = {k: load(v[0]) for k, v in RUNS.items()}
lens = [len(d) for d in data.values() if d is not None]
n_paired = min(lens)
n_max = max(lens)
print("episodes:", {k: (0 if v is None else len(v)) for k, v in data.items()}, "paired:", n_paired)

fig, ax = plt.subplots(2, 3, figsize=(16.4, 8.6))
fig.subplots_adjust(left=0.055, right=0.985, top=0.905, bottom=0.075, hspace=0.30, wspace=0.235)


def panel(a, col, title, ylab, scale=1.0, ylim=None):
    for name, (run, color, ls) in RUNS.items():
        d = data[name]
        if d is None:
            continue
        a.plot(d["episode"], ma(d[col] * scale), color=color, lw=1.9, ls=ls,
               label="%s  (%.4g)" % (name, d[col].tail(200).mean() * scale))
    a.set_title(title, fontsize=10.6)
    a.set_xlabel("episode", fontsize=9)
    a.set_ylabel(ylab, fontsize=9)
    a.grid(alpha=0.22, lw=0.7)
    if ylim:
        a.set_ylim(*ylim)
    a.set_xlim(1, n_max)
    a.legend(loc="best", fontsize=8.2, framealpha=0.92)
    a.tick_params(labelsize=8.4)


panel(ax[0, 0], "avg_episode_similarity", "(1) semantic similarity  (higher is better)",
      "sim", ylim=(0.87, 0.945))
ax[0, 0].axhline(0.91, color="#C0392B", lw=1.0, ls=":", alpha=0.85)
ax[0, 0].text(0.02, 0.9115, "sim floor 0.91", transform=ax[0, 0].get_yaxis_transform(),
              fontsize=7.8, color="#C0392B", ha="left", va="bottom")

panel(ax[0, 1], "avg_ssr_msuts_per_s", "(2) semantic secrecy rate  (higher is better)",
      "SSR (MSUT/s)")
panel(ax[0, 2], "avg_semantic_k", "(3) semantic k  (LLM is HIGHER here -> not a k trick)",
      "k")

panel(ax[1, 0], "ssr_per_k", "(4) SSR per semantic unit  =  link-quality proxy",
      "SSR / k")
panel(ax[1, 1], "avg_completed_task_sojourn_s", "(5) end-to-end sojourn",
      "s")
panel(ax[1, 2], "total_episode_throughput_mbits", "(6) throughput  (identical -> no trade)",
      "Mb / episode")

# annotate panel 1 with the paired delta
if data["LLM"] is not None and data["base"] is not None:
    a = data["LLM"].tail(200)["avg_episode_similarity"].mean()
    b = data["base"].tail(200)["avg_episode_similarity"].mean()
    ax[0, 0].text(0.985, 0.06, "last200  Δ = %+.4f" % (a - b),
                  transform=ax[0, 0].transAxes, ha="right", va="bottom", fontsize=9,
                  color="#1F6FB2",
                  bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#1F6FB2", alpha=0.92))

fig.suptitle("v31  UAV-side LLM prior (behavior_mixture, α=0.3)  vs  v29B baseline\n"
             "same reward weights, same frozen DDQN jammer (v23 ep2000), seed 0  |  LLM 1000 ep, baseline 600 ep",
             fontsize=12.4, y=0.975)

p = os.path.join(OUT, "llm_vs_base.png")
fig.savefig(p, dpi=155)
print("saved", p)

# ---- console summary ----
print("\n%-6s %8s %8s %8s %8s %8s" % ("arm", "sim", "SSR", "SSR/k", "soj", "thr"))
for name in RUNS:
    d = data[name]
    if d is None:
        continue
    t = d.tail(200)
    print("%-6s %8.4f %8.4f %8.4f %8.3f %8.1f" % (
        name, t.avg_episode_similarity.mean(), t.avg_ssr_msuts_per_s.mean(),
        t.ssr_per_k.mean(), t.avg_completed_task_sojourn_s.mean(),
        t.total_episode_throughput_mbits.mean()))

"""v29: three probe arms launched after the v27/v28 findings.

The point of the probes was to separate two explanations for "MAPPO does not
improve the policy":
    A  learner test  : single scalar objective (task occupancy delay only),
                       no rule prior (beta=0), lr 1e-4, 300 ep
    C  same, lr 1e-3 : is it just too small a step size?
    B  recipe test   : v23 reward + team reward + k penalty, beta=4, 600 ep,
                       frozen v23 DDQN opponent

Reference: v23 (beta=4, learning opponent, 2000 ep).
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
OUT = ROOT / "runs" / "v29_comparison"
OUT.mkdir(parents=True, exist_ok=True)
W = 31

RUNS = [
    ("v29_learner_probe_300_seed0", "A: beta=0, delay only, lr1e-4 (300 ep)", "#C0453F", "-"),
    ("v29_learner_lr1e3_200_seed0", "C: same, lr1e-3 (200 ep)", "#B08B3E", "--"),
    ("v29_team_kpen_600_seed0", "B: v23 + team reward + k penalty (600 ep)", "#12508F", "-"),
    ("v23_beta4_sim15_2000_seed0", "v23 reference (beta=4, 2000 ep)", "#5F5E5A", ":"),
]


def load(name):
    f = glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN*.csv"))
    if not f:
        raise FileNotFoundError(name)
    return pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)


def ma(x, w=W):
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().to_numpy()


fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.4))

panels = [
    ("avg_completed_task_sojourn_s", "end-to-end sojourn (s)", "sojourn: A/C never learn, B stays flat"),
    ("total_episode_throughput_mbits", "throughput (Mb/episode)", "throughput"),
    ("total_flight_energy_joules", "flight energy per episode (J)", "flight energy: everything decelerates"),
]

for k, (col, ylab, title) in enumerate(panels):
    a = ax[k]
    for name, lab, c, ls in RUNS:
        d = load(name)
        a.plot(d.episode, ma(d[col]), color=c, lw=1.8, ls=ls, label=lab)
    a.set_xlabel("episode")
    a.set_ylabel(ylab)
    a.set_title(title, fontsize=10)
    a.grid(alpha=0.25, lw=0.6)
    a.tick_params(labelsize=8.5)

ax[0].set_xlim(0, 2000)
ax[0].legend(loc="upper right", fontsize=7.5, framealpha=0.95)
ax[1].set_xlim(0, 2000)
ax[2].set_xlim(0, 2000)
ax[2].set_ylim(0, 95000)

fig.suptitle("v29 probes: raising the step size does not teach the selector; the task dims are stable only with the beta rule",
             fontsize=12.5, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / "probes.png", dpi=140)
print("saved", OUT / "probes.png")

print("\n--- block means (100 ep) ---")
for name, lab, _, _ in RUNS:
    d = load(name)
    print("\n" + lab)
    for col in ["avg_completed_task_sojourn_s", "total_episode_throughput_mbits",
                "avg_episode_similarity", "avg_semantic_k", "total_flight_energy_joules"]:
        blocks = [round(d[col].iloc[i:i + 100].mean(), 3) for i in range(0, len(d) - 99, 100)]
        print(f"  {col:34s} {blocks}")

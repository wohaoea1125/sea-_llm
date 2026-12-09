"""v42 energy / LoS trade-off: does the flight-energy term buy joules for free?

Data sources (all fixed-protocol: greedy actions, 24 paired seeds 98000-98023,
frozen v23 DDQN jammer):
  runs/_feval_v41_s0   W_ef = 0.0  (baseline, v41 seed 0)
  runs/_feval_v42_w05  W_ef = 0.5
  runs/_feval_v42_w10  W_ef = 1.0
Checkpoints: 100 / 200 / 400 / 600.

Panel (a): Pareto view -- flight energy per episode vs sojourn.  Right/down is
           dominated; a point that moves left without moving up is free.
Panel (b): the risk we flagged before the run -- does flying less also degrade
           the air-to-ground LoS ratio?  If yes the gain is not free.
Panel (c): per-checkpoint trajectory of sojourn and flight energy, to see
           whether the energy term slows learning.
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "semantic_audit_2026-12-09")
os.makedirs(OUT, exist_ok=True)

ARMS = [
    ("W=0.0 (v41 seed0)", "runs/_feval_v41_s0", "#1f4e79", "o"),
    ("W=0.5", "runs/_feval_v42_w05", "#148f77", "s"),
    ("W=1.0", "runs/_feval_v42_w10", "#d35400", "^"),
]
CKPTS = [100, 200, 400, 600]


def load(run_dir, ep):
    hits = glob.glob(os.path.join(ROOT, run_dir, f"ep{ep:05d}", "MAPPO_*.csv"))
    if not hits:
        return None
    d = pd.read_csv(hits[0])
    d.columns = [c.strip() for c in d.columns]
    thr = d["total_episode_throughput_mbits"].mean()
    fly = d["total_flight_energy_joules"].mean()
    eng = d["total_compute_energy_joules"].mean()
    return dict(
        ep=ep,
        soj=d["avg_completed_task_sojourn_s"].mean(),
        thr=thr,
        comp=d["episode_task_completion_fraction"].mean(),
        sim=d["avg_episode_similarity"].mean(),
        los=d["avg_los_ratio_b"].mean(),
        fly=fly / 1000.0,
        comp_eng=eng / 1000.0,
        ej=(fly + eng) / thr,
    )


rows = []
for label, path, colour, marker in ARMS:
    for ep in CKPTS:
        r = load(path, ep)
        if r is None:
            print(f"missing {path} ep{ep}")
            continue
        r.update(arm=label, colour=colour, marker=marker)
        rows.append(r)

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no data yet")
df.to_csv(os.path.join(OUT, "v42_energy_tradeoff.csv"), index=False)

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

# ---------------- (a) Pareto: energy vs sojourn ----------------
ax = axes[0]
for label, path, colour, marker in ARMS:
    g = df[df.arm == label].sort_values("ep")
    if g.empty:
        continue
    ax.plot(g.fly, g.soj, color=colour, lw=1.4, alpha=0.65, zorder=2)
    ax.scatter(g.fly, g.soj, s=46, color=colour, marker=marker,
               edgecolor="white", linewidth=0.9, zorder=3, label=label)
    for _, r in g.iterrows():
        if r.ep == 100:
            continue
        dy = {200: 6, 400: -11, 600: 6}[int(r.ep)]
        ax.annotate(f"{int(r.ep)}", (r.fly, r.soj), fontsize=7.2, color=colour,
                    xytext=(3, dy), textcoords="offset points")
ax.set_xlabel("flight energy per episode  (kJ)")
ax.set_ylabel("sojourn  (s)")
ax.set_title("(a) Pareto: energy vs delay\nup-left good, down-right bad", fontsize=10.0)
ax.legend(frameon=False, fontsize=8.0, loc="upper left")
ax.grid(alpha=0.18, lw=0.6)

# ---------------- (b) LoS risk ----------------
ax = axes[1]
for label, path, colour, marker in ARMS:
    g = df[df.arm == label].sort_values("ep")
    if g.empty:
        continue
    ax.plot(g.fly, g.los, color=colour, lw=1.4, alpha=0.65, zorder=2)
    ax.scatter(g.fly, g.los, s=46, color=colour, marker=marker,
               edgecolor="white", linewidth=0.9, zorder=3, label=label)
    last = g.iloc[-1]
    ax.annotate(f"{last.los:.3f}", (last.fly, last.los), fontsize=7.6, color=colour,
                xytext=(4, -13), textcoords="offset points")
ax.set_xlabel("flight energy per episode  (kJ)")
ax.set_ylabel("LoS ratio  (UAV to Bob)")
ax.set_title("(b) risk check: does saving joules cost LoS?\nflat or rising = free lunch", fontsize=10.0)
ax.legend(frameon=False, fontsize=8.0, loc="upper left")
ax.grid(alpha=0.18, lw=0.6)

# ---------------- (c) per-checkpoint trajectories ----------------
ax = axes[2]
ax2 = ax.twinx()
for label, path, colour, marker in ARMS:
    g = df[df.arm == label].sort_values("ep")
    if g.empty:
        continue
    ax.plot(g.ep, g.soj, color=colour, lw=1.8, marker=marker, ms=4.5, label=label)
    ax2.plot(g.ep, g.fly, color=colour, lw=1.1, ls="--", alpha=0.55, marker=marker, ms=3.0)
ax.set_xlabel("checkpoint episode")
ax.set_ylabel("sojourn  (s)   [solid]")
ax2.set_ylabel("flight energy (kJ)   [dashed]", labelpad=2)
ax2.spines["top"].set_visible(False)
ax.set_title("(c) learning speed: solid sojourn,\ndashed flight energy", fontsize=10.0)
ax.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=1)
ax.grid(alpha=0.18, lw=0.6)
ax.set_xticks(CKPTS)
ax.set_xticklabels([str(c) for c in CKPTS])
ax.set_xlim(70, 680)

fig.tight_layout()
out = os.path.join(OUT, "v42_energy_los_tradeoff.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

# ---------------- console summary ----------------
final = df[df.ep == 600].sort_values("arm")
print("\n=== ckpt 600, fixed protocol (greedy / 24 paired seeds / frozen jammer) ===")
print(final[["arm", "soj", "thr", "comp", "sim", "los", "fly", "comp_eng", "ej"]]
      .round(4).to_string(index=False))

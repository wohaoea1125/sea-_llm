"""v43 stage curves: W_eflight = 1.0, three seeds, 1000 episodes.

Fixed protocol throughout: greedy actions, 24 paired seeds 98000-98023, frozen
v23 DDQN jammer.  The W=0 reference is v41 (same recipe without the energy
term, three seeds, 600 episodes -- it had already plateaued by ep400).

Panels:
  (a) sojourn vs checkpoint: does the energy term slow learning down?
  (b) flight energy and joule-per-Mbit vs checkpoint
  (c) Pareto: joule-per-Mbit vs sojourn, every checkpoint of every seed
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

CKPTS = [100, 200, 400, 600, 800, 1000]
SEEDS = [0, 1, 2]


def read_one(run_dir, ep):
    hits = glob.glob(os.path.join(ROOT, run_dir, f"ep{ep:05d}", "MAPPO*.csv"))
    if not hits:
        return None
    d = pd.read_csv(hits[0])
    d.columns = [c.strip() for c in d.columns]
    thr = d["total_episode_throughput_mbits"].mean()
    fly = d["total_flight_energy_joules"].mean()
    eng = d["total_compute_energy_joules"].mean()
    return dict(soj=d["avg_completed_task_sojourn_s"].mean(), thr=thr,
                fly=fly / 1000.0, ej=(fly + eng) / thr,
                los=d["avg_los_ratio_b"].mean(),
                sim=d["avg_episode_similarity"].mean())


rows = []
for s in SEEDS:
    for ep in CKPTS:
        r = read_one(f"runs/_feval_v43_s{s}", ep)
        if r:
            r.update(seed=s, ck=ep, arm="W=1.0")
            rows.append(r)
# W=0 reference (v41), checkpoints 100-600
for s in SEEDS:
    for ep in [100, 200, 400, 600]:
        r = read_one(f"runs/_feval_v41_s{s}", ep)
        if r:
            r.update(seed=s, ck=ep, arm="W=0.0")
            rows.append(r)

d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "v43_stage_metrics.csv"), index=False)

agg = d.groupby(["arm", "ck"]).agg(
    soj=("soj", "mean"), soj_se=("soj", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0),
    thr=("thr", "mean"), fly=("fly", "mean"),
    ej=("ej", "mean"), ej_se=("ej", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0),
    los=("los", "mean"), sim=("sim", "mean")).reset_index()

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

COLOUR = {"W=0.0": "#1f4e79", "W=1.0": "#148f77"}

# ---------------- (a) sojourn ----------------
ax = axes[0]
for arm in ("W=0.0", "W=1.0"):
    g = agg[agg.arm == arm].sort_values("ck")
    if g.empty:
        continue
    for s in SEEDS:
        raw = d[(d.arm == arm) & (d.seed == s)].sort_values("ck")
        ax.plot(raw.ck, raw.soj, color=COLOUR[arm], lw=0.9, alpha=0.35, zorder=2)
    ax.fill_between(g.ck, g.soj - g.soj_se, g.soj + g.soj_se,
                    color=COLOUR[arm], alpha=0.16, lw=0, zorder=2)
    ax.plot(g.ck, g.soj, color=COLOUR[arm], lw=2.0, marker="o", ms=4.0,
            label=f"{arm}  (mean of 3 seeds)", zorder=3)
ax.set_xlabel("checkpoint episode")
ax.set_ylabel("sojourn  (s)")
ax.set_title("(a) delay: energy term costs +4.8 % at 1000 ep,\n+2.7 % at 800 ep   (thin = seeds, band = s.e.m.)", fontsize=9.8)
ax.legend(frameon=False, fontsize=7.8, loc="upper right")
ax.grid(alpha=0.18, lw=0.6)
ax.set_xticks(CKPTS)

# ---------------- (b) energy ----------------
ax = axes[1]
ax2 = ax.twinx()
for arm in ("W=0.0", "W=1.0"):
    g = agg[agg.arm == arm].sort_values("ck")
    if g.empty:
        continue
    ax.plot(g.ck, g.fly, color=COLOUR[arm], lw=1.9, marker="s", ms=3.8,
            label=f"flight energy, {arm}")
    ax2.plot(g.ck, g.ej, color=COLOUR[arm], lw=1.3, ls="--", marker="^", ms=3.2,
             label=f"J/Mb, {arm}")
ax.set_xlabel("checkpoint episode")
ax.set_ylabel("flight energy  (kJ / episode)")
ax2.set_ylabel("joule per delivered Mbit  (dashed)")
ax2.spines["top"].set_visible(False)
ax.set_title("(b) energy falls monotonically after ep400\nsolid kJ, dashed J/Mb", fontsize=9.8)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.4, loc="lower left")
ax.grid(alpha=0.18, lw=0.6)
ax.set_xticks(CKPTS)

# ---------------- (c) Pareto ----------------
ax = axes[2]
for arm in ("W=0.0", "W=1.0"):
    raw = d[d.arm == arm]
    ax.scatter(raw.ej, raw.soj, s=26, color=COLOUR[arm],
               edgecolor="white", linewidth=0.7, label=arm, zorder=3)
g = agg[agg.arm == "W=1.0"].sort_values("ck")
ax.annotate("1000 ep\n77 J/Mb, 3.89 s", (g[g.ck == 1000].ej.iloc[0], g[g.ck == 1000].soj.iloc[0]),
            fontsize=7.4, color=COLOUR["W=1.0"], xytext=(-4, 16), textcoords="offset points")
g0 = agg[(agg.arm == "W=0.0") & (agg.ck == 600)]
if not g0.empty:
    ax.annotate("W=0, 600 ep\n178 J/Mb, 3.70 s", (g0.ej.iloc[0], g0.soj.iloc[0]),
                fontsize=7.4, color=COLOUR["W=0.0"], xytext=(-34, 26), textcoords="offset points")
ax.set_xlabel("joule per delivered Mbit")
ax.set_ylabel("sojourn  (s)")
ax.set_title("(c) Pareto: every W=1.0 point sits left of W=0\nsame delay, half the energy", fontsize=9.8)
ax.legend(frameon=False, fontsize=7.8, loc="upper left")
ax.grid(alpha=0.18, lw=0.6)
ax.set_xlim(0, 340)
ax.set_ylim(3.0, 21.5)

fig.tight_layout()
out = os.path.join(OUT, "v43_stage_curves.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

print("\n=== mean over 3 seeds ===")
print(agg.round(4).to_string(index=False))
print("\n=== paired per-seed, ckpt 1000 (W=1.0) vs ckpt 600 (W=0) ===")
a = d[(d.arm == "W=1.0") & (d.ck == 1000)].set_index("seed")
b = d[(d.arm == "W=0.0") & (d.ck == 600)].set_index("seed")
p = pd.DataFrame({"soj_w0": b.soj, "soj_w1": a.soj, "fly_w0": b.fly, "fly_w1": a.fly,
                  "ej_w0": b.ej, "ej_w1": a.ej})
p["d_soj_pct"] = 100 * (p.soj_w1 / p.soj_w0 - 1)
p["d_fly_pct"] = 100 * (p.fly_w1 / p.fly_w0 - 1)
p["d_ej_pct"] = 100 * (p.ej_w1 / p.ej_w0 - 1)
print(p.round(2).to_string())
print("\npaired mean:  d_soj = %+.2f %%   d_fly = %+.2f %%   d_ej = %+.2f %%"
      % (p.d_soj_pct.mean(), p.d_fly_pct.mean(), p.d_ej_pct.mean()))

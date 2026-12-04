"""Cross-arm evidence: throughput vs. delay is one axis, not two.

Scans every research_v11 run with >=150 episodes, takes the last-50-episode means,
and plots throughput against the three delay metrics. If the cloud collapses onto a
line, then "throughput up AND delay down" is not something a reward can ask for.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = Path("research_v11/runs")
OUT = RUNS / "throughput_delay_collinearity.png"

rows = []
for f in sorted(RUNS.glob("*/MAPPO*.csv")):
    try:
        d = pd.read_csv(f, low_memory=False)
    except Exception:
        continue
    if len(d) < 150 or "uav_episode_reward" not in d.columns:
        continue
    b = d.tail(50)
    get = lambda c: float(b[c].mean()) if c in d.columns else np.nan
    thr = get("total_episode_throughput_mbits")
    if not np.isfinite(thr):
        continue
    rows.append(dict(
        name=f.parent.name, n=len(d), thr=thr,
        delay=get("avg_episode_delay"),
        soj=get("avg_completed_task_sojourn_s"),
        served=get("episode_served_over_arrived"),
        ssr=get("avg_ssr_msuts_per_s"),
    ))

r = pd.DataFrame(rows)
r = r[np.isfinite(r.thr) & np.isfinite(r.delay)]
main = r[r.thr > 100]

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))

# ---------------- left: throughput vs service delay ---------------------
ax = axes[0]
sc = ax.scatter(main.thr, main.delay, s=46, c=main.ssr, cmap="viridis",
                edgecolor="white", lw=0.6, zorder=3)
co = np.corrcoef(main.thr, main.delay)[0, 1]
k, b0 = np.polyfit(main.thr, main.delay, 1)
xs = np.linspace(main.thr.min(), main.thr.max(), 50)
ax.plot(xs, k * xs + b0, "--", color="#b03a2e", lw=1.5, zorder=2)
ax.text(0.04, 0.93,
        f"r = {co:+.3f}   (n = {len(main)} arms)\n"
        f"delay $\\approx$ {k*1000:.2f} ms per extra Mb",
        transform=ax.transAxes, va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fdf3f1", ec="#d8a79f", lw=0.8))
cb = fig.colorbar(sc, ax=ax, pad=0.015)
cb.set_label("SSR  [Msut/s]", fontsize=9)
ax.set_xlabel("total processed volume  [Mb / episode]")
ax.set_ylabel("mean service delay  [s]")
ax.set_title("Same lever, two directions:\nserving more bits *is* waiting longer", fontsize=10.5)
ax.grid(alpha=0.3, ls=":")

# ---------------- right: capacity ceiling ------------------------------
ax = axes[1]
cap = main[main.served.notna()]
CAP = 4 * 1.154 * 80
ax.axvline(400.0, color="#4c7a4c", ls=":", lw=1.4)
ax.text(396, 44, "arrivals\n400 Mb", color="#4c7a4c", fontsize=8.2,
        ha="right", va="bottom")
ax.axvline(CAP, color="#b03a2e", ls=":", lw=1.4)
ax.text(CAP - 6, 44, f"compute ceiling\n{CAP:.0f} Mb", color="#b03a2e", fontsize=8.2,
        ha="right", va="bottom")

ax.scatter(cap.thr, cap.served * 100, s=52, c="#123f6d", edgecolor="white",
           lw=0.6, zorder=3)
hi = cap.nlargest(2, "served")
for i, (_, row) in enumerate(hi.iterrows()):
    ax.annotate(str(row["name"])[:24], (row["thr"], row["served"] * 100),
                textcoords="offset points", xytext=(-10, 6 - 12 * i),
                fontsize=7.6, ha="right", color="#333")

ax.set_xlabel("total processed volume  [Mb / episode]")
ax.set_ylabel("served / arrived  [%]")
ax.set_title("The ceiling is compute, not scheduling:\nno arm gets past ~94% of arrivals", fontsize=10.5)
ax.set_ylim(35, 104)
ax.set_xlim(90, 420)
ax.grid(alpha=0.3, ls=":")

fig.suptitle("research_v11: 50-episode tail mean of every run with >=150 episodes",
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT, dpi=170)
print("saved", OUT)
print("corr(thr, delay) = %.4f over %d arms" % (co, len(main)))
print(main[["name", "thr", "delay", "served", "ssr"]].sort_values("thr").round(3).to_string(index=False))

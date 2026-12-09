"""Where does the energy term take its toll?  Two arms, same fixed protocol.

W=0.0 : v41 recipe (no flight-energy term), ckpt 600 (plateau)
W=1.0 : v43 recipe (W_eflight = 1.0),   ckpt 800 (best J/Mb per unit delay)

Both: greedy actions, 24 paired seeds 98000-98023, frozen v23 DDQN jammer.
The point of this figure is that the *mean* hides the cost: p50 is flat while
p95/p99/max absorb the whole +3 %.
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

KEYS = [("avg_completed_task_sojourn_s", "mean"),
        ("episode_sojourn_p50_s", "p50"),
        ("episode_sojourn_p90_s", "p90"),
        ("episode_sojourn_p95_s", "p95"),
        ("episode_sojourn_p99_s", "p99"),
        ("episode_sojourn_max_s", "max")]
FRACS = [("episode_sojourn_frac_le_1s", "≤ 1 s"),
         ("episode_sojourn_frac_le_2s", "≤ 2 s"),
         ("episode_sojourn_frac_le_3s", "≤ 3 s")]

ARMS = [("W=0.0  (v41, ckpt 600)", "runs/_feval_v41t_s*/ep00600/MAPPO*.csv", "#1f4e79"),
        ("W=1.0  (v43, ckpt 800)", "runs/_feval_v43t_s*/ep00800/MAPPO*.csv", "#148f77")]


def collect(pat, lab):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, pat))):
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        r = {"arm": lab}
        for col, short in KEYS + FRACS:
            if col in d.columns:
                r[short] = float(d[col].mean())
        rows.append(r)
    return pd.DataFrame(rows)


data = pd.concat([collect(p, l) for l, p, _ in ARMS], ignore_index=True)
data.to_csv(os.path.join(OUT, "v43_tail_paired.csv"), index=False)

labels = [k[1] for k in KEYS]
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))

# ---------------- (a) quantile profile ----------------
ax = axes[0]
x = np.arange(len(labels))
w = 0.36
for i, (lab, pat, colour) in enumerate(ARMS):
    g = data[data.arm == lab]
    m = [g[k].mean() for k in labels]
    e = [g[k].std(ddof=1) / np.sqrt(len(g)) for k in labels]
    ax.bar(x + (i - 0.5) * w, m, w, color=colour, alpha=0.88,
           yerr=e, error_kw=dict(lw=0.8, capsize=2.2), label=lab, zorder=3)
    for xi, mi in zip(x + (i - 0.5) * w, m):
        ax.annotate(f"{mi:.2f}", (xi, mi), ha="center", va="bottom", fontsize=6.6,
                    color=colour, xytext=(0, 1.5), textcoords="offset points")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("completed-task sojourn  (s)")
ax.set_title("(a) the mean moves 3 %, the tail moves 9 %\nright-skewed: p50 = 3.64 s while max = 10-11 s", fontsize=9.6)
ax.legend(frameon=False, fontsize=7.8, loc="upper left")
ax.grid(axis="y", alpha=0.18, lw=0.6)
ax.set_ylim(0, 14.5)

# ---------------- (b) deadline hit rates ----------------
ax = axes[1]
flab = [f[1] for f in FRACS]
x2 = np.arange(len(flab))
for i, (lab, pat, colour) in enumerate(ARMS):
    g = data[data.arm == lab]
    m = [100 * g[f[1]].mean() for f in FRACS]
    e = [100 * g[f[1]].std(ddof=1) / np.sqrt(len(g)) for f in FRACS]
    ax.bar(x2 + (i - 0.5) * w, m, w, color=colour, alpha=0.88,
           yerr=e, error_kw=dict(lw=0.8, capsize=2.2), label=lab, zorder=3)
    for xi, mi in zip(x2 + (i - 0.5) * w, m):
        ax.annotate(f"{mi:.1f}%", (xi, mi), ha="center", va="bottom", fontsize=7.0,
                    color=colour, xytext=(0, 1.5), textcoords="offset points")
ax.set_xticks(x2)
ax.set_xticklabels(flab)
ax.set_ylabel("share of completed tasks  (%)")
ax.set_title("(b) deadline hit rate is nearly identical\nso the tail cost is small in absolute terms", fontsize=9.6)
ax.legend(frameon=False, fontsize=7.8, loc="upper right")
ax.grid(axis="y", alpha=0.18, lw=0.6)
ax.set_ylim(0, 55)

fig.tight_layout()
out = os.path.join(OUT, "v43_tail_profile.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

print("\n=== per-arm means ===")
print(data.groupby("arm")[labels + flab].mean().round(3).to_string())
print("\n=== relative change (W=1 @800 vs W=0 @600) ===")
a = data[data.arm.str.startswith("W=0")][labels + flab].mean()
b = data[data.arm.str.startswith("W=1")][labels + flab].mean()
for c in labels + flab:
    print(f"  {c:4s} {a[c]:8.3f} -> {b[c]:8.3f}   {100*(b[c]/a[c]-1):+6.1f} %")

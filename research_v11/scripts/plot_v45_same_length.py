"""Same-length control: does the flight-energy term cost anything?

Both arms: 1000 episodes, identical recipe, identical seeds, cosine LR schedule
with T_max = 1000 for BOTH (so the schedule is not a confounder), greedy actions,
24 paired eval seeds 98000-98023, frozen v23 DDQN jammer.

  W=0.0 : runs/_feval_v45_w0 (seed0) / runs/_feval_v45_s{1,2}
  W=1.0 : runs/_feval_v43t_s{0,1,2}   (re-evaluated with the tail columns)

Panels:
  (a) sojourn and J/Mb per checkpoint, three seeds with s.e.m.
  (b) paired per-seed scatter at ckpt 1000: energy saved vs delay change
  (c) tail profile at ckpt 1000 (p50..max, and the <=3 s share)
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

PATTERNS = {
    "W=0.0": ["runs/_feval_v45_w0", "runs/_feval_v45_s1", "runs/_feval_v45_s2"],
    "W=1.0": ["runs/_feval_v43t_s0", "runs/_feval_v43t_s1", "runs/_feval_v43t_s2"],
}
COLOUR = {"W=0.0": "#1f4e79", "W=1.0": "#148f77"}
COLS = [("avg_completed_task_sojourn_s", "soj"),
        ("total_episode_throughput_mbits", "thr"),
        ("episode_task_completion_fraction", "comp"),
        ("avg_episode_similarity", "sim"),
        ("avg_los_ratio_b", "los"),
        ("total_flight_energy_joules", "fly_j"),
        ("total_compute_energy_joules", "eng_j"),
        ("episode_sojourn_p50_s", "p50"),
        ("episode_sojourn_p95_s", "p95"),
        ("episode_sojourn_max_s", "max"),
        ("episode_sojourn_frac_le_3s", "le3s")]


def collect(arm, dirs):
    rows = []
    for i, d in enumerate(dirs):
        for f in sorted(glob.glob(os.path.join(ROOT, d, "ep*/MAPPO*.csv"))):
            df = pd.read_csv(f)
            df.columns = [c.strip() for c in df.columns]
            r = {"arm": arm, "seed": i, "ck": int(f.split("ep")[-1][:5]),
                 "n_ep": len(df)}
            for c, lab in COLS:
                r[lab] = float(df[c].mean()) if c in df.columns else np.nan
            r["fly_kj"] = r["fly_j"] / 1000.0
            r["jmbit"] = (r["fly_j"] + r["eng_j"]) / max(r["thr"], 1e-9)
            rows.append(r)
    return pd.DataFrame(rows)


data = pd.concat([collect(a, d) for a, d in PATTERNS.items()], ignore_index=True)
data.to_csv(os.path.join(OUT, "v45_same_length_pair.csv"), index=False)

agg = data.groupby(["arm", "ck"]).agg(
    n=("seed", "size"),
    soj=("soj", "mean"), soj_se=("soj", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0),
    jmbit=("jmbit", "mean"), jmbit_se=("jmbit", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0),
    fly=("fly_kj", "mean"), thr=("thr", "mean"),
    p50=("p50", "mean"), p95=("p95", "mean"), mx=("max", "mean"), le3=("le3s", "mean")).reset_index()

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#5d6d7e", "text.color": "#1b2631",
    "axes.labelcolor": "#1b2631", "xtick.color": "#1b2631",
    "ytick.color": "#1b2631", "figure.facecolor": "white",
    "axes.facecolor": "white", "figure.dpi": 170, "savefig.dpi": 170,
})
fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))

# ------------------ (a) sojourn + J/Mb ------------------
ax = axes[0]
ax2 = ax.twinx()
for arm in ("W=0.0", "W=1.0"):
    g = agg[agg.arm == arm].sort_values("ck")
    raw = data[data.arm == arm]
    for s in sorted(raw.seed.unique()):
        rs = raw[raw.seed == s].sort_values("ck")
        ax.plot(rs.ck, rs.soj, color=COLOUR[arm], lw=0.9, alpha=0.35, zorder=2)
    ax.fill_between(g.ck, g.soj - g.soj_se, g.soj + g.soj_se, color=COLOUR[arm], alpha=0.16, lw=0, zorder=2)
    ax.plot(g.ck, g.soj, color=COLOUR[arm], lw=2.0, marker="o", ms=4.2,
            label=f"sojourn, {arm}", zorder=3)
    ax2.plot(g.ck, g.jmbit, color=COLOUR[arm], lw=1.4, ls="--", marker="^", ms=3.4,
             label=f"J/Mb, {arm}")
ax.set_xlabel("checkpoint episode")
ax.set_ylabel("sojourn  (s)")
ax2.set_ylabel("joule per delivered Mbit  (dashed)")
ax2.spines["top"].set_visible(False)
ax.set_title("(a) same-length control (both T_max = 1000)\nsolid: delay, dashed: energy per bit", fontsize=9.7)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.0, loc="upper right", ncol=1)
ax.grid(alpha=0.18, lw=0.6)
ax.set_xticks([600, 800, 1000])

# ------------------ (b) paired scatter at ckpt 1000 ------------------
ax = axes[1]
a0 = data[(data.arm == "W=0.0") & (data.ck == 1000)].set_index("seed")
a1 = data[(data.arm == "W=1.0") & (data.ck == 1000)].set_index("seed")
common = sorted(set(a0.index) & set(a1.index))
d_soj = [100 * (a1.loc[s, "soj"] / a0.loc[s, "soj"] - 1) for s in common]
d_en = [100 * (a1.loc[s, "jmbit"] / a0.loc[s, "jmbit"] - 1) for s in common]
ax.axhline(0, color="#7f8c8d", lw=1.0)
ax.axvline(0, color="#7f8c8d", lw=1.0)
ax.scatter(d_en, d_soj, s=90, color=COLOUR["W=1.0"], edgecolor="white", linewidth=1.0, zorder=3)
for s, xv, yv in zip(common, d_en, d_soj):
    ax.annotate(f"seed {s}", (xv, yv), fontsize=7.6, color="#1b2631",
                xytext=(7, 5), textcoords="offset points")
ax.set_xlabel("Δ joule per Mbit  (%)")
ax.set_ylabel("Δ sojourn  (%)")
ax.set_title("(b) ckpt 1000, paired: energy falls 32-46 %,\nbut delay is mixed (-0.7 % to +3.9 %)", fontsize=9.7)
ax.grid(alpha=0.18, lw=0.6)
lim = max(4.0, max(abs(v) for v in d_soj) * 1.8)
ax.set_ylim(-lim, lim)

# ------------------ (c) tail profile ------------------
ax = axes[2]
labels = ["p50", "p95", "mx"]
labels_show = ["p50", "p95", "max"]
x = np.arange(len(labels))
w = 0.36
for i, arm in enumerate(("W=0.0", "W=1.0")):
    g = agg[(agg.arm == arm) & (agg.ck == 1000)]
    m = [g[k].iloc[0] for k in labels]
    ax.bar(x + (i - 0.5) * w, m, w, color=COLOUR[arm], alpha=0.88, label=arm, zorder=3)
    for xi, mi in zip(x + (i - 0.5) * w, m):
        ax.annotate(f"{mi:.2f}", (xi, mi), ha="center", va="bottom", fontsize=7.0,
                    color=COLOUR[arm], xytext=(0, 1.5), textcoords="offset points")
g0 = agg[(agg.arm == "W=0.0") & (agg.ck == 1000)].le3.iloc[0]
g1 = agg[(agg.arm == "W=1.0") & (agg.ck == 1000)].le3.iloc[0]
ax.set_xticks(x)
ax.set_xticklabels(labels_show)
ax.set_ylabel("sojourn quantile  (s)")
ax.set_title(f"(c) tail at ckpt 1000\n≤3 s share: {100*g0:.1f} % → {100*g1:.1f} %", fontsize=9.7)
ax.legend(frameon=False, fontsize=7.8, loc="upper left")
ax.grid(axis="y", alpha=0.18, lw=0.6)
ax.set_ylim(0, 14)

fig.tight_layout()
out = os.path.join(OUT, "v45_same_length.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)

print("\n=== mean over seeds ===")
show = ["arm", "ck", "n", "soj", "soj_se", "thr", "fly", "jmbit", "jmbit_se", "p95", "mx", "le3"]
print(agg[show].round(3).to_string(index=False))

print("\n=== paired at ckpt 1000 (W=1 vs W=0, same seed) ===")
tab = pd.DataFrame({"soj_w0": a0.loc[common, "soj"], "soj_w1": a1.loc[common, "soj"],
                    "jmbit_w0": a0.loc[common, "jmbit"], "jmbit_w1": a1.loc[common, "jmbit"],
                    "fly_w0_kj": a0.loc[common, "fly_kj"], "fly_w1_kj": a1.loc[common, "fly_kj"],
                    "p95_w0": a0.loc[common, "p95"], "p95_w1": a1.loc[common, "p95"]})
tab["d_soj_%"] = 100 * (tab.soj_w1 / tab.soj_w0 - 1)
tab["d_jmbit_%"] = 100 * (tab.jmbit_w1 / tab.jmbit_w0 - 1)
print(tab.round(3).to_string())
print("\nmean Δsoj = %+.2f %%   mean ΔJ/Mb = %+.2f %%"
      % (tab["d_soj_%"].mean(), tab["d_jmbit_%"].mean()))

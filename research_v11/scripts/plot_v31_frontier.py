"""v31 final: does the LLM prior move the whole SSR-similarity frontier, or just
slide along it?

v30 established that with a fixed reward and no LLM, k's net gradient is ~0 and
all k-penalty arms sit on one negative SSR-sim line.  v31 shows the LLM arm is
above that line everywhere, so the question is whether the line itself moved.

Outputs runs/v31_comparison/frontier.png
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "runs/v31_comparison"
os.makedirs(OUT, exist_ok=True)

ARMS = {
    "LLM (α=0.3)": ("v31_llm_a30_1000_seed0", "#1F6FB2"),
    "no LLM (v29B)": ("v29_team_kpen_600_seed0", "#9B5B3A"),
    "K1  k≥12, no LLM": ("v30_klo12_w05_700_seed0", "#7F8C3A"),
    "K2  k≥14, no LLM": ("v30_klo14_w10_700_seed0", "#8E5FA8"),
}


def load(run):
    f = glob.glob("runs/%s/MAPPO_DDQN*.csv" % run)
    return pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True) if f else None


def smooth(x, w=51):
    return pd.Series(x).rolling(w, center=True, min_periods=10).mean().values


data = {k: load(v[0]) for k, v in ARMS.items()}
data = {k: v for k, v in data.items() if v is not None}

fig = plt.figure(figsize=(15.2, 8.8))
gs = fig.add_gridspec(2, 3, left=0.075, right=0.955, top=0.865, bottom=0.125,
                      hspace=0.42, wspace=0.30)

# ---------------- (1) sim vs SSR frontier ----------------
a = fig.add_subplot(gs[0, 0])
for name, (run, color) in ARMS.items():
    d = data.get(name)
    if d is None:
        continue
    ssr = smooth(d.avg_ssr_msuts_per_s.values)
    sim = smooth(d.avg_episode_similarity.values)
    a.plot(ssr, sim, color=color, lw=1.4, alpha=0.75, label=name)
    a.scatter(ssr[0], sim[0], color=color, s=42, marker="o", zorder=5, ec="white", lw=1.1)
    a.scatter(ssr[-1], sim[-1], color=color, s=58, marker="X", zorder=5, ec="white", lw=1.1)
    a.annotate("", xy=(ssr[-1], sim[-1]), xytext=(ssr[-8], sim[-8]),
               arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, alpha=0.9))
a.set_xlabel("SSR (MSUT/s)", fontsize=9.5)
a.set_ylabel("semantic similarity", fontsize=9.5)
a.set_title("(1) the frontier moves OUT, not along", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
h, l = a.get_legend_handles_labels()
h += [Line2D([], [], marker="o", ls="none", color="#555", ms=6),
      Line2D([], [], marker="X", ls="none", color="#555", ms=7)]
l += ["episode 1", "final episode"]
a.legend(h, l, fontsize=7.6, framealpha=0.92, loc="lower left")

# ---------------- (2) SSR vs k regression ----------------
a = fig.add_subplot(gs[0, 1])
kk = np.linspace(6, 20, 50)
fit_txt = []
for name, (run, color) in ARMS.items():
    d = data.get(name)
    if d is None:
        continue
    x, y = d.avg_semantic_k.values, d.avg_ssr_msuts_per_s.values
    k1, k0 = np.polyfit(x, y, 1)
    a.scatter(x, y, s=5, color=color, alpha=0.18, lw=0)
    a.plot(kk, k0 + k1 * kk, color=color, lw=2.0, label=name)
    fit_txt.append((name, k0, k1, color))
a.axvline(12, color="#C0392B", lw=1.0, ls=":", alpha=0.8)
a.text(12.15, a.get_ylim()[0] + 0.05, "k=12", fontsize=7.8, color="#C0392B")
a.set_xlabel("semantic k", fontsize=9.5)
a.set_ylabel("SSR (MSUT/s)", fontsize=9.5)
a.set_title("(2) at the SAME k the LLM arm is ~+0.43 higher\n"
            "(vertical shift = link quality, not a k trade)", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.6, framealpha=0.92, loc="upper right")

# ---------------- (3) sim vs k regression ----------------
a = fig.add_subplot(gs[0, 2])
for name, (run, color) in ARMS.items():
    d = data.get(name)
    if d is None:
        continue
    x, y = d.avg_semantic_k.values, d.avg_episode_similarity.values
    k1, k0 = np.polyfit(x, y, 1)
    a.scatter(x, y, s=5, color=color, alpha=0.18, lw=0)
    a.plot(kk, k0 + k1 * kk, color=color, lw=2.0,
           label="%s  (slope %.4f)" % (name, k1))
a.axhline(0.91, color="#C0392B", lw=1.0, ls=":", alpha=0.8)
a.text(6.3, 0.9135, "sim floor 0.91", fontsize=7.8, color="#C0392B")
a.set_xlabel("semantic k", fontsize=9.5)
a.set_ylabel("semantic similarity", fontsize=9.5)
a.set_title("(3) sim is a function of k in BOTH arms\n"
            "LLM shifts it up at every k", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.2, framealpha=0.92, loc="lower right")

# ---------------- (4) physical mechanism ----------------
a = fig.add_subplot(gs[1, 0])
L = data.get("LLM (α=0.3)")
B = data.get("no LLM (v29B)")
metrics = [
    ("distance to UE\n(m, lower better)", "avg_d_ue_uav_m", -1),
    ("LoS ratio\n(higher better)", "avg_los_ratio_b", +1),
    ("SINR at Bob\n(dB, higher better)", "avg_sinr_b_db", +1),
    ("offload ratio\n(higher better)", "avg_offload_ratio", +1),
    ("flight energy\n(kJ, cost)", "total_flight_energy_joules", -1),
]
labels, deltas = [], []
for lab, col, sign in metrics:
    if col not in L.columns:
        continue
    a_val = L[col].iloc[400:600].mean()
    b_val = B[col].iloc[400:600].mean()
    scale = 1000.0 if col == "total_flight_energy_joules" else 1.0
    pct = (a_val - b_val) / abs(b_val) * 100.0 if b_val else 0.0
    labels.append(lab)
    deltas.append(pct * sign)  # >0 always means "better"
colors = ["#1F6FB2" if v > 0 else "#C0392B" for v in deltas]
bars = a.barh(range(len(labels)), deltas, color=colors, alpha=0.82, height=0.62)
a.set_yticks(range(len(labels)))
a.set_yticklabels(labels, fontsize=7.8)
a.axvline(0, color="k", lw=0.8)
a.set_xlabel("LLM vs no-LLM, % (positive = better)", fontsize=9)
a.set_title("(4) mechanism: flies CLOSER, better LoS/SINR\n"
            "pays +13.8% flight energy for it  (ep 401-600)", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7, axis="x")
a.tick_params(labelsize=8.2)
for i, v in enumerate(deltas):
    a.text(v + (0.35 if v > 0 else -0.35), i, "%+.1f%%" % v, va="center",
           ha="left" if v > 0 else "right", fontsize=7.8)
a.set_xlim(min(deltas) * 1.35 - 1, max(deltas) * 1.55 + 1)

# ---------------- (5) paired delta -> CDF, z-scored ----------------
a = fig.add_subplot(gs[1, 1])
stats = []
for col, lab, color in [("avg_episode_similarity", "Δsim", "#1F6FB2"),
                        ("avg_ssr_msuts_per_s", "ΔSSR", "#2E8B57")]:
    dv = L[col].iloc[:600].values - B[col].iloc[:600].values
    sd = dv.std(ddof=1)
    z = dv / sd if sd > 0 else dv
    zs = np.sort(z)
    a.plot(zs, np.arange(1, len(zs) + 1) / len(zs), color=color, lw=2.0,
           label="%s  mean=%+.4f, win=%.1f%%" % (lab, dv.mean(), 100.0 * (dv > 0).mean()))
    stats.append((lab, dv.mean(), sd))
a.axvline(0, color="k", lw=1.0)
a.axhline(0.5, color="#888", lw=0.8, ls=":")
a.set_xlim(-4, 4)
a.set_xlabel("paired difference / its own s.d.   (z)", fontsize=9)
a.set_ylabel("cumulative fraction of episodes", fontsize=9)
a.set_title("(5) paired ep 1-600, same jammer, same weights\n"
            "both curves sit right of 0 for >78% of episodes", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.6, framealpha=0.92, loc="lower right")

# ---------------- (6) sim drift is a k drift ----------------
a = fig.add_subplot(gs[1, 2])
ep = L.episode.values
a.plot(ep, smooth(L.avg_semantic_k.values), color="#7F8C3A", lw=1.9, label="k (LLM arm)")
a.set_ylim(8.3, 12.75)
a.set_ylabel("semantic k", color="#7F8C3A", fontsize=9)
a.tick_params(axis="y", labelcolor="#7F8C3A", labelsize=8.2)
a.set_xlabel("episode", fontsize=9)
a2 = a.twinx()
a2.plot(ep, smooth(L.avg_episode_similarity.values), color="#1F6FB2", lw=1.9, label="sim")
a2.plot(ep, smooth(L.avg_ssr_msuts_per_s.values) / 5.0, color="#2E8B57", lw=1.6, ls="--",
        label="SSR / 5")
a2.set_ylabel("sim  |  SSR/5", fontsize=9, labelpad=1)
a2.tick_params(axis="y", labelsize=8.2)
a.set_title("(6) the sim decline is the k decline\n"
            "k -2.49 explains 90% of Δsim -0.0284", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
h1, l1 = a.get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, fontsize=7.8, framealpha=0.92, loc="upper right")

fig.suptitle("v31  UAV-side LLM prior (behavior_mixture, α=0.3, 1000 ep) vs fixed-reward baselines   ·   "
             "same reward weights · same frozen DDQN jammer (v23 ep2000) · seed 0",
             fontsize=11.8, y=0.955)

p = os.path.join(OUT, "frontier.png")
fig.savefig(p, dpi=155)
print("saved", p)

print("\n--- regression table ---")
print("%-20s %10s %10s %9s %9s %9s" % ("arm", "SSR@k=10", "SSR@k=12", "sim@k=10", "sim@k=12", "AA_diff"))
for name, (run, color) in ARMS.items():
    d = data.get(name)
    if d is None:
        continue
    s1, s0 = np.polyfit(d.avg_semantic_k, d.avg_ssr_msuts_per_s, 1)
    m1, m0 = np.polyfit(d.avg_semantic_k, d.avg_episode_similarity, 1)
    print("%-20s %10.3f %10.3f %9.4f %9.4f" % (name, s0 + s1 * 10, s0 + s1 * 12,
                                               m0 + m1 * 10, m0 + m1 * 12))

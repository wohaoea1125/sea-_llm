"""v31 reward convergence for BOTH agents (UAV learner + DDQN jammer).

Everything is per agent-step so the numbers are comparable to the reward function:
    UAV   : uav_episode_reward    / (4 agents * 80 steps) = /320
    jammer: jammer_episode_reward / (1 agent  * 80 steps) = /80

Panel layout
  row 1  UAV    (1) total + MA band  (2) components over time  (3) first200 vs last200 bars
  row 2  jammer (4) total + MA band  (5) components over time  (6) first200 vs last200 bars + strength

Output: runs/v31_comparison/reward_convergence.png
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

RUN = "v31_llm_a30_1000_seed0"
OUT = "runs/v31_comparison"
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(glob.glob("runs/%s/MAPPO_DDQN*.csv" % RUN)[0])
d = d.sort_values("episode").reset_index(drop=True)
ep = d.episode.values
N = len(d)

d["uav_r"] = d.uav_episode_reward / 320.0
d["jam_r"] = d.jammer_episode_reward / 80.0

UAV_COMP = [
    ("avg_throughput_reward", "throughput  x1.0", "throughput  (w=1.0)", "#1F6FB2"),
    ("avg_security_reward", "SSR  x1.5", "SSR  (w=1.5)", "#2E8B57"),
    ("avg_diversity_bonus", "no-conflict  +0.3", "no-conflict bonus  (0.3)", "#8E7CC3"),
    ("avg_semantic_floor_penalty", "sim hinge  x1.5", "sim hinge  (w=1.5)", "#C0392B"),
    ("avg_k_high_penalty", "k>14.5 tail  x0.3", "k > 14.5 tail  (w=0.3)", "#E67E22"),
    ("avg_battery_penalty", "battery  x1.0", "battery reserve  (w=1.0)", "#7F8C8D"),
]
JAM_COMP = [
    ("jam_loss_term", "Bob rate loss", "Bob rate loss  0.50*tanh", "#1F6FB2"),
    ("jam_jsr_term", "JSR", "JSR", "#2E8B57"),
    ("jam_target_phi_term", "target phi_B", "target phi_B loss 0.50*tanh", "#8E7CC3"),
    ("jam_inr_term", "INR", "INR", "#16A085"),
    ("jam_system_phi_term", "system phi_B", "system phi_B loss 0.20*tanh", "#8E44AD"),
    ("jam_presence_term", "presence", "presence  (constant)", "#95A5A6"),
    ("jam_ssr_bonus_term", "signed SSR", "signed SSR  0.30*tanh", "#C0392B"),
    ("jam_high_power_pen", "high-power pen", "high-power pen", "#E67E22"),
    ("jam_power_cost_pen", "power cost pen", "power cost pen", "#D4AC0D"),
]


def ma(x, w=101):
    return pd.Series(x).rolling(w, center=True, min_periods=max(5, w // 5)).mean().values


def sem(x, w=101):
    s = pd.Series(x)
    return s.rolling(w, center=True, min_periods=max(5, w // 5)).std().values / np.sqrt(w)


fig = plt.figure(figsize=(16.4, 9.4))
gs = fig.add_gridspec(2, 3, left=0.145, right=0.965, top=0.885, bottom=0.075,
                      hspace=0.40, wspace=0.46)

# ================= (1) UAV total =================
a = fig.add_subplot(gs[0, 0])
m, e = ma(d.uav_r.values), sem(d.uav_r.values)
a.fill_between(ep, m - e, m + e, color="#1F6FB2", alpha=0.25, lw=0)
a.plot(ep, d.uav_r.values, color="#9FB6CC", lw=0.5, alpha=0.5, label="per episode")
a.plot(ep, m, color="#1F6FB2", lw=2.1, label="MA101 +/-1 s.e.m.")
fin = d.uav_r.tail(200).mean()
a.axhline(fin, color="#C0392B", lw=1.0, ls="--")
a.annotate("last200 %.4f" % fin, xy=(N * 0.985, fin), xytext=(0, 5),
           textcoords="offset points", ha="right", fontsize=8, color="#C0392B",
           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
a.set_xlabel("episode", fontsize=9)
a.set_ylabel("UAV reward / agent-step", fontsize=9)
a.set_title("(1) UAV total reward   %.4f -> %.4f  (%+.1f%%)"
            % (d.uav_r.head(200).mean(), fin,
               100 * (fin / d.uav_r.head(200).mean() - 1)), fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.8, framealpha=0.92, loc="lower right")

# ================= (2) UAV components =================
a = fig.add_subplot(gs[0, 1])
for col, _, lab, color in UAV_COMP:
    a.plot(ep, ma(d[col].values), color=color, lw=1.8, label=lab)
a.axhline(0, color="k", lw=0.8)
a.set_xlabel("episode", fontsize=9)
a.set_ylabel("reward / agent-step", fontsize=9)
a.set_title("(2) UAV components (MA101)   sim hinge deepens, k-tail shrinks", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.0, framealpha=0.93, loc="center left")

# ================= (3) UAV first vs last =================
a = fig.add_subplot(gs[0, 2])
labels = [s for _, s, _, _ in UAV_COMP]
first = [d[c].head(200).mean() for c, _, _, _ in UAV_COMP]
last = [d[c].tail(200).mean() for c, _, _, _ in UAV_COMP]
y = np.arange(len(labels))
a.barh(y - 0.19, first, height=0.34, color="#B8C6D6", label="ep 1-200")
a.barh(y + 0.19, last, height=0.34, color="#1F6FB2", label="ep 801-1000")
a.set_yticks(y)
a.set_yticklabels(labels, fontsize=8.2)
a.axvline(0, color="k", lw=0.9)
a.set_xlabel("reward contribution / agent-step", fontsize=9)
a.set_title("(3) UAV: same items, before vs after\n"
            "SUM %.4f -> %.4f  (%+.1f%%)"
            % (sum(first), sum(last), 100 * (sum(last) / sum(first) - 1)), fontsize=10.4)
a.grid(alpha=0.22, lw=0.7, axis="x")
a.tick_params(labelsize=8.4)
a.legend(fontsize=8.0, framealpha=0.92, loc="lower right")
lo = min(min(first), min(last))
hi = max(max(first), max(last))
a.set_xlim(lo * 1.55 - 0.1, hi * 1.75 + 0.1)
for i, (fv, lv) in enumerate(zip(first, last)):
    a.text(hi * 1.70, i, "%.3f / %.3f" % (fv, lv), va="center", ha="right",
           fontsize=7.0, color="#333")

# ================= (4) jammer total =================
a = fig.add_subplot(gs[1, 0])
m, e = ma(d.jam_r.values), sem(d.jam_r.values)
a.fill_between(ep, m - e, m + e, color="#7F8C3A", alpha=0.25, lw=0)
a.plot(ep, d.jam_r.values, color="#B5BF8B", lw=0.5, alpha=0.5, label="per episode")
a.plot(ep, m, color="#7F8C3A", lw=2.1, label="MA101 +/-1 s.e.m.")
finj = d.jam_r.tail(200).mean()
a.axhline(finj, color="#C0392B", lw=1.0, ls="--")
a.annotate("last200 %.4f" % finj, xy=(N * 0.985, finj), xytext=(0, 5),
           textcoords="offset points", ha="right", fontsize=8, color="#C0392B",
           bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
a.set_xlabel("episode", fontsize=9)
a.set_ylabel("jammer reward / step", fontsize=9)
a.set_title("(4) jammer (DDQN) total reward   %.4f -> %.4f  (%+.1f%%)"
            % (d.jam_r.head(200).mean(), finj,
               100 * (finj / d.jam_r.head(200).mean() - 1)), fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)
a.legend(fontsize=7.8, framealpha=0.92, loc="lower right")

# ================= (5) jammer components =================
a = fig.add_subplot(gs[1, 1])
_lab = []
for col, short, _, color in JAM_COMP:
    yy = ma(d[col].values)
    a.plot(ep, yy, color=color, lw=1.6)
    v = np.nanmean(yy[-60:])
    if abs(v) >= 0.03:
        _lab.append([v, short, color])
_lab.sort(key=lambda t: t[0])
GAP = 0.052
for i in range(1, len(_lab)):
    if _lab[i][0] - _lab[i - 1][0] < GAP:
        _lab[i][0] = _lab[i - 1][0] + GAP
for v, short, color in _lab:
    a.text(N * 1.02, v, short, color=color, fontsize=6.6, va="center", ha="left")
a.axhline(0, color="k", lw=0.8)
a.set_xlim(0, N * 1.42)
a.set_xlabel("episode", fontsize=9)
a.set_ylabel("reward / step", fontsize=9)
a.set_title("(5) jammer components (MA101)   gains all on the Bob side", fontsize=10.4)
a.grid(alpha=0.22, lw=0.7)
a.tick_params(labelsize=8.4)

# ================= (6) jammer first vs last =================
a = fig.add_subplot(gs[1, 2])
labels = [s for _, s, _, _ in JAM_COMP]
first = [d[c].head(200).mean() for c, _, _, _ in JAM_COMP]
last = [d[c].tail(200).mean() for c, _, _, _ in JAM_COMP]
y = np.arange(len(labels))
a.barh(y - 0.19, first, height=0.34, color="#C9CBAF", label="ep 1-200")
a.barh(y + 0.19, last, height=0.34, color="#7F8C3A", label="ep 801-1000")
a.set_yticks(y)
a.set_yticklabels(labels, fontsize=8.2)
a.axvline(0, color="k", lw=0.9)
a.set_xlabel("reward contribution / step", fontsize=9)
a.set_title("(6) jammer before vs after   SUM %.4f -> %.4f (%+.1f%%)\n"
            "strength outside reward: loss %.1f->%.1f dB, pow %.2f->%.2f W"
            % (sum(first), sum(last), 100 * (sum(last) / sum(first) - 1),
               d.avg_jammer_loss_db.head(200).mean(), d.avg_jammer_loss_db.tail(200).mean(),
               d.avg_jammer_power.head(200).mean(), d.avg_jammer_power.tail(200).mean()),
            fontsize=9.4)
a.grid(alpha=0.22, lw=0.7, axis="x")
a.tick_params(labelsize=8.4)
a.legend(fontsize=8.0, framealpha=0.92, loc="lower right")
lo = min(min(first), min(last))
hi = max(max(first), max(last))
a.set_xlim(lo * 1.6 - 0.05, hi * 1.72 + 0.05)
for i, (fv, lv) in enumerate(zip(first, last)):
    a.text(hi * 1.68, i, "%.3f / %.3f" % (fv, lv), va="center", ha="right",
           fontsize=7.0, color="#333")

fig.suptitle("v31  reward convergence of BOTH agents   ·   UAV MAPPO (1000 ep) + jammer DDQN (online, train_jammer=1)"
             "   ·   per agent-step   ·   same run as the frontier figure",
             fontsize=11.8, y=0.952)

p = os.path.join(OUT, "reward_convergence.png")
fig.savefig(p, dpi=155)
print("saved", p)

print("\n[UAV] reconciliation (last200, per agent-step)")
for col, _, _, _ in UAV_COMP:
    print("   %-30s %+9.5f" % (col, d[col].tail(200).mean()))
print("   %-30s %+9.5f" % ("SUM", d[[c for c, _, _, _ in UAV_COMP]].sum(axis=1).tail(200).mean()))
print("   %-30s %+9.5f" % ("CSV total", d.uav_r.tail(200).mean()))

print("\n[jammer] reconciliation (last200, per step)")
for col, _, _, _ in JAM_COMP:
    print("   %-30s %+9.5f" % (col, d[col].tail(200).mean()))
print("   %-30s %+9.5f" % ("SUM", d[[c for c, _, _, _ in JAM_COMP]].sum(axis=1).tail(200).mean()))
print("   %-30s %+9.5f" % ("CSV total", d.jam_r.tail(200).mean()))

print("\n[convergence] MA101 first entry into +/-tol of the last-200 mean")
for name, series in [("UAV reward", d.uav_r.values), ("jammer reward", d.jam_r.values),
                     ("UAV sim", d.avg_episode_similarity.values),
                     ("UAV SSR", d.avg_ssr_msuts_per_s.values)]:
    s = pd.Series(ma(series))
    fin_v = np.nanmean(s[-200:])
    out = []
    for tol in (0.02, 0.05):
        ok = (s - fin_v).abs() <= tol * abs(fin_v)
        e0 = next((ep[i] for i in range(len(ok)) if ok[i:].all()), None)
        out.append("%.0f%%:@%s" % (tol * 100, e0))
    print("   %-15s final=%8.4f   %s" % (name, fin_v, "  ".join(out)))

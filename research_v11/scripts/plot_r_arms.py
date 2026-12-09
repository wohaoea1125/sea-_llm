"""Route-A ablations: does the reward curve finally rise and then settle?

Three arms share everything except the two things route A changed:

    r0  no queue_bias_beta, no LLM prior, no queue-delay term   (control)
    r1  r0 + queue-delay term  (W_V4_DLY=0.8, ref 5 s)         (reward fix)
    r2  r1 + optimizer fixes   (reward scaling, rollout 40,
        lr 3e-4, entropy annealed to 1/5)                      (optimizer fix)

Panel layout
  row 1  (1) UAV episode reward, MA band      (2) sojourn, MA band   (3) k, MA band
  row 2  (4) semantic similarity + SSR        (5) throughput          (6) PPO health
         (sigma, critic grad norm, approx KL)

Everything that is per-step is divided by (4 agents * 80 steps) = 320 so it is
comparable with the reward function itself.

Output: runs/r_arms_comparison/convergence.png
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

OUT = "runs/r_arms_comparison"
os.makedirs(OUT, exist_ok=True)

ARMS = [
    ("r0_nobeta_nodly_2000_seed0", "r0  no beta / no delay", "#7F8C8D", "-"),
    ("r1_nobeta_dly_2000_seed0", "r1  + queue-delay term", "#1F6FB2", "-"),
    ("r2_nobeta_dly_opt_2000_seed0", "r2  r1 + reward scaling / lr 3e-4 / entropy anneal",
     "#C0392B", "-"),
    ("r3_free_k_dly_2000_seed0", "r3  r1 + k-penalty removed, lr 3e-4", "#E67E22", "-"),
]

STEPS = 320.0


def load(run):
    eps = glob.glob("runs/%s/MAPPO_DDQN*.csv" % run)
    if not eps:
        return None, None
    d = pd.read_csv(eps[0]).sort_values("episode").reset_index(drop=True)
    diag = None
    dg = glob.glob("runs/%s/diag_ppo_*.csv" % run)
    if dg:
        diag = pd.read_csv(dg[0]).sort_values("episode").reset_index(drop=True)
    return d, diag


def sm(x, w):
    """Centred moving average. `same` is used so the curve does not fake a drop
    at the right edge (a common plotting bug with a trailing window)."""
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rolling(w, center=True, min_periods=max(2, w // 4)).mean().values


def band(ax, x, y, w, color, label, lw=1.6):
    m = sm(y, w)
    sd = pd.Series(np.asarray(y, dtype=float)).rolling(
        w, center=True, min_periods=max(2, w // 4)).std().values
    ax.plot(x, m, color=color, lw=lw, label=label)
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.13, lw=0)


data = {}
for run, label, color, ls in ARMS:
    d, diag = load(run)
    if d is None:
        print("missing:", run)
        continue
    data[run] = (label, color, d, diag)
    print("%-32s episodes=%d" % (run, len(d)))

if not data:
    raise SystemExit("no arm has produced a CSV yet")

fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.6))

# ---------------- (1) UAV episode reward ----------------
ax = axes[0, 0]
for run, (label, color, d, _) in data.items():
    band(ax, d.episode, d.uav_episode_reward / STEPS, 100, color, label)
ax.axhline(0, color="0.4", lw=0.9, ls=":")
ax.set_xlabel("episode")
ax.set_ylabel("UAV reward per agent-step  (MA100 ± 1 sd)")
ax.set_title("(1) Does the return curve finally rise and settle?", fontsize=11)
ax.grid(alpha=0.25)
ax.legend(fontsize=8.5, loc="best", framealpha=0.9)

# ---------------- (2) sojourn ----------------
ax = axes[0, 1]
for run, (label, color, d, _) in data.items():
    band(ax, d.episode, d.avg_completed_task_sojourn_s, 50, color, label)
rand_lvl = 8.34
ax.axhline(rand_lvl, color="0.55", lw=1.0, ls="--")
ax.text(6, rand_lvl + 0.12, "uniform-random policy  8.34 s", fontsize=8, color="0.45")
ax.set_xlabel("episode")
ax.set_ylabel("completed-task sojourn (s)  (MA50)")
ax.set_title("(2) The metric that matters: task sojourn", fontsize=11)
ax.grid(alpha=0.25)

# ---------------- (3) k ----------------
ax = axes[0, 2]
ax.axhspan(12.0, 14.5, color="#2E8B57", alpha=0.10, lw=0)
ax.axhline(12.0, color="#2E8B57", lw=1.0, ls="--")
ax.axhline(14.5, color="#2E8B57", lw=1.0, ls="--")
ax.text(4, 14.7, "penalty-free band [12, 14.5]", fontsize=8, color="#2E8B57")
for run, (label, color, d, _) in data.items():
    band(ax, d.episode, d.avg_semantic_k, 50, color, label, lw=1.4)
ax.set_xlabel("episode")
ax.set_ylabel("semantic k  (MA50)")
ax.set_title("(3) Semantic k against the penalty band", fontsize=11)
ax.grid(alpha=0.25)

# ---------------- (4) sim + SSR ----------------
ax = axes[1, 0]
for run, (label, color, d, _) in data.items():
    ax.plot(d.episode, sm(d.avg_episode_similarity, 50), color=color, lw=1.5,
            ls="-", label=label + "  sim")
ax.set_ylabel("semantic similarity  (MA50)", color="0.15")
ax.set_xlabel("episode")
ax2 = ax.twinx()
for run, (label, color, d, _) in data.items():
    ax2.plot(d.episode, sm(d.avg_ssr_msuts_per_s, 50), color=color, lw=1.2, ls=":")
ax2.set_ylabel("SSR  (msuts/s, MA50)", color="0.35")
ax.axhline(0.91, color="#C0392B", lw=1.0, ls="--")
ax.text(4, 0.912, "sim floor 0.91", fontsize=8, color="#C0392B")
ax.set_title("(4) Security objectives: similarity (solid) and SSR (dotted)", fontsize=11)
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="lower left", framealpha=0.9)

# ---------------- (5) throughput ----------------
ax = axes[1, 1]
for run, (label, color, d, _) in data.items():
    band(ax, d.episode, d.total_episode_throughput_mbits, 50, color, label)
ax.axhline(385.7, color="0.45", lw=1.0, ls="--")
ax.text(4, 385.7 + 1.2, "scheduling ceiling 385.7 Mb/episode", fontsize=8, color="0.45")
ax.set_xlabel("episode")
ax.set_ylabel("throughput (Mb / episode)  (MA50)")
ax.set_title("(5) Throughput already starts at 91.5 % of the ceiling", fontsize=11)
ax.grid(alpha=0.25)

# ---------------- (6) PPO health ----------------
ax = axes[1, 2]
for run, (label, color, d, diag) in data.items():
    if diag is None:
        continue
    key = "reward_sigma" if "reward_sigma" in diag.columns else None
    if key is not None:
        ax.plot(diag.episode, sm(diag[key], 20), color=color, lw=1.5, ls="-")
ax.set_xlabel("episode")
ax.set_ylabel("reward scale sigma  (MA20)", color="0.15")
ax.set_title("(6) Reward-scaling divisor (r2 only) and critic grad norm", fontsize=11)
ax.grid(alpha=0.25)
ax2 = ax.twinx()
for run, (label, color, d, diag) in data.items():
    if diag is None or "grad_norm_critic" not in diag.columns:
        continue
    ax2.plot(diag.episode, sm(diag.grad_norm_critic, 20), color=color, lw=1.1, ls=":")
ax2.set_yscale("log")
ax2.set_ylabel("critic grad norm  (MA20, log)", color="0.35")

fig.suptitle("Route A: hand-built scheduler and LLM prior removed — can MAPPO learn the UE choice?",
             fontsize=13, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.972])
out = os.path.join(OUT, "convergence.png")
fig.savefig(out, dpi=160)
print("wrote", out)

# ---------------- numeric summary ----------------
rows = []
for run, (label, color, d, _) in data.items():
    n = len(d)
    k = max(1, n // 5)
    rows.append({
        "arm": label.split("  ")[0],
        "n": n,
        "R/step first20%": d.uav_episode_reward.iloc[:k].mean() / STEPS,
        "R/step last20%": d.uav_episode_reward.iloc[-k:].mean() / STEPS,
        "soj first20%": d.avg_completed_task_sojourn_s.iloc[:k].mean(),
        "soj last20%": d.avg_completed_task_sojourn_s.iloc[-k:].mean(),
        "sim last20%": d.avg_episode_similarity.iloc[-k:].mean(),
        "SSR last20%": d.avg_ssr_msuts_per_s.iloc[-k:].mean(),
        "k last20%": d.avg_semantic_k.iloc[-k:].mean(),
        "thr last20%": d.total_episode_throughput_mbits.iloc[-k:].mean(),
    })
summ = pd.DataFrame(rows).set_index("arm")
pd.set_option("display.width", 200)
print()
print(summ.round(3).to_string())
summ.to_csv(os.path.join(OUT, "summary.csv"))
print("wrote", os.path.join(OUT, "summary.csv"))

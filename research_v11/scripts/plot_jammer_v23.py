"""Jammer learning curves + reward decomposition for the v23 arm (beta=4, sim_w=1.5).

Source: runs/v23_beta4_sim15_2000_seed0 (seed 0, 2000 episodes, no LLM).

Fig A (2x3): jammer side
    A1 epsilon / action entropy        -- is it still exploring?
    A2 TD loss / Q level               -- did the critic converge?
    A3 jammer strength (loss dB, power, distance)
    A4 the nine reward components      -- what actually pays the jammer
    A5 episode reward vs attack term
    A6 UAV side: delay / sojourn / offload (delay is NOT in the reward)

Everything is plotted with a 101-episode centred MA (the raw series is too noisy
to read) and the last-200 mean is stated in the panel title.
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
OUT = ROOT / "runs" / "v23_jammer_curves"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "runs" / "v23_beta4_sim15_2000_seed0"
W = 101


def load(p):
    f = glob.glob(str(p / "MAPPO_DDQN*.csv"))
    if not f:
        raise FileNotFoundError(p)
    return pd.read_csv(f[0]).sort_values("episode").reset_index(drop=True)


def ma(x, w=W):
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().to_numpy()


d = load(RUN)
ep = d["episode"].to_numpy()
head, tail = d.head(200), d.tail(200)

C = dict(
    eps="#C0453F", ent="#2C6E9B", greed="#3F8F6B",
    td="#8E3B3B", q="#B08B3E",
    loss="#12508F", power="#C0453F", dist="#3F8F6B",
    ssr="#3F8F6B", phi_t="#2C6E9B", phi_s="#6E8CB0",
    jsr="#8E5A9E", inr="#B08B3E", pres="#8C8C8C",
    dly="#12508F", soj="#C0453F", off="#3F8F6B",
)

fig, ax = plt.subplots(2, 3, figsize=(18.5, 9.6))

# A1 epsilon / entropy
a = ax[0, 0]
a.plot(ep, ma(d.avg_jammer_epsilon), color=C["eps"], lw=1.9, label="epsilon")
a.set_ylabel("epsilon", color=C["eps"])
a.tick_params(axis="y", labelcolor=C["eps"])
a.set_ylim(0, 1.05)
a2 = a.twinx()
a2.plot(ep, ma(d.jammer_action_entropy), color=C["ent"], lw=1.7, label="action entropy")
a2.plot(ep, ma(d.jammer_greedy_entropy), color=C["greed"], lw=1.5, ls="--", label="greedy entropy")
a2.set_ylabel("entropy (nat)", color=C["ent"])
a.set_title("(1) exploration: epsilon hits 0.05 floor at ep~250\n"
            f"entropy {head.jammer_action_entropy.mean():.2f} -> {tail.jammer_action_entropy.mean():.2f}", fontsize=10.5)
a.legend(loc="upper right", fontsize=8, framealpha=0.9)
a2.legend(loc="center right", fontsize=8, framealpha=0.9)

# A2 TD loss / Q
a = ax[0, 1]
td = ma(d.avg_jammer_td_loss).copy()
td[td <= 0.05] = np.nan
a.plot(ep, td, color=C["td"], lw=1.9, label="TD loss (Huber, log)")
a.set_yscale("log")
a.set_ylim(0.45, 7.0)
a.set_ylabel("TD loss (log)", color=C["td"])
a.tick_params(axis="y", labelcolor=C["td"])
a3 = a.twinx()
a3.plot(ep, ma(d.avg_jammer_q_mean), color=C["q"], lw=1.7, ls="--", label="Q mean")
a3.plot(ep, ma(d.avg_jammer_q_max), color=C["q"], lw=1.2, ls=":", label="Q max")
a3.set_ylabel("Q value", color=C["q"])
a3.set_ylim(20, 60)
a.set_title("(2) critic: spike 5.58 at ep18, then 1.21 -> 0.93\n"
            f"Q flat at ~45 (Q_max {head.avg_jammer_q_max.mean():.1f} -> {tail.avg_jammer_q_max.mean():.1f})", fontsize=10.5)
a.legend(loc="lower left", fontsize=8, framealpha=0.9)
a3.legend(loc="upper right", fontsize=8, framealpha=0.9)

# A3 strength
a = ax[0, 2]
a.plot(ep, ma(d.avg_jammer_loss_db), color=C["loss"], lw=2.0, label="jammer loss at UAV (dB)")
a.set_ylabel("loss dB", color=C["loss"])
a.tick_params(axis="y", labelcolor=C["loss"])
a.set_ylim(7.0, 9.6)
a4 = a.twinx()
a4.plot(ep, ma(d.avg_jammer_power), color=C["power"], lw=1.8, label="power (W)")
a4.set_ylabel("power W", color=C["power"])
a4.tick_params(axis="y", labelcolor=C["power"])
a4.set_ylim(0.55, 0.96)
a.set_title("(3) attack strength: loss 7.55 -> 9.21 dB\n"
            f"power {head.avg_jammer_power.mean():.2f} -> {tail.avg_jammer_power.mean():.2f} W, "
            f"dist {head.avg_d_jam_uav_m.mean():.0f} -> {tail.avg_d_jam_uav_m.mean():.0f} m", fontsize=10.5)
a.legend(loc="lower right", fontsize=8, framealpha=0.9)
a4.legend(loc="upper left", fontsize=8, framealpha=0.9)

# A4 components
a = ax[1, 0]
comps = [
    ("jam_loss_term", "Bob-rate loss x0.50", C["loss"]),
    ("jam_jsr_term", "JSR", C["jsr"]),
    ("jam_inr_term", "INR", C["inr"]),
    ("jam_presence_term", "target present +0.10", C["pres"]),
    ("jam_target_phi_term", "target phi x0.50", C["phi_t"]),
    ("jam_system_phi_term", "system phi x0.20", C["phi_s"]),
    ("jam_ssr_bonus_term", "SSR signed x0.30", C["ssr"]),
]
for c, lab, col in comps:
    a.plot(ep, ma(d[c]), color=col, lw=1.7, label=lab)
a.plot(ep, ma(d.jam_high_power_pen),
       color="#C0453F", lw=1.3, ls=":", label="high-power pen")
a.plot(ep, ma(d.jam_power_cost_pen),
       color="#8E3B3B", lw=1.3, ls=":", label="power cost pen")
a.axhline(0, color="k", lw=0.6, alpha=0.4)
a.set_ylim(-0.30, 1.55)
a.set_ylabel("reward / step")
a.set_title("(4) what pays the jammer (per step)\n"
            "SSR term is NEGATIVE: jamming raises secrecy", fontsize=10.5)
a.legend(loc="upper left", fontsize=7.2, framealpha=0.95, ncol=2, columnspacing=0.9,
         handlelength=1.6, borderpad=0.4)

# A5 total
a = ax[1, 1]
a.plot(ep, ma(d.jammer_episode_reward), color="#12508F", lw=2.0, label="episode reward / 80")
a.plot(ep, ma(d.avg_jammer_attack_reward), color="#8E3B3B", lw=1.6, ls="--", label="physical attack term")
a.plot(ep, ma(d.avg_jammer_delta_ssr_msuts), color="#3F8F6B", lw=1.5, ls=":", label="delta SSR (msut/s)")
a.axhline(0, color="k", lw=0.6, alpha=0.4)
a.set_ylabel("reward")
a.set_title("(5) jammer return rises 24% then plateaus\n"
            f"{head.jammer_episode_reward.mean():.0f} -> {tail.jammer_episode_reward.mean():.0f} per episode", fontsize=10.5)
a.legend(loc="lower right", fontsize=8, framealpha=0.9)

# A6 UAV delay
a = ax[1, 2]
a.plot(ep, ma(d.avg_completed_task_sojourn_s), color=C["soj"], lw=2.0, label="end-to-end sojourn (s, left)")
a.plot(ep, ma(d.avg_episode_delay), color=C["dly"], lw=2.0, label="per-link delay (s, left)")
a.set_ylabel("seconds")
a.set_ylim(0.0, 6.4)
a.set_title("(6) UAV delay, though delay has zero weight\n"
            f"delay {head.avg_episode_delay.mean():.3f} -> {tail.avg_episode_delay.mean():.3f}  "
            f"sojourn {head.avg_completed_task_sojourn_s.mean():.2f} -> {tail.avg_completed_task_sojourn_s.mean():.2f}", fontsize=10.5)
a5 = a.twinx()
a5.plot(ep, ma(d.avg_offload_ratio), color=C["off"], lw=1.6, ls="--", label="offload ratio (right)")
a5.set_ylabel("offload ratio", color=C["off"])
a5.tick_params(axis="y", labelcolor=C["off"])
a5.set_ylim(0.45, 0.63)
h1, l1 = a.get_legend_handles_labels()
h2, l2 = a5.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.02, 0.20),
         fontsize=8, framealpha=0.95)

for a in ax.ravel():
    a.set_xlabel("episode")
    a.grid(alpha=0.25, lw=0.6)
    a.tick_params(labelsize=8.5)

fig.suptitle("v23 arm (beta=4, sim_w=1.5, no LLM): opponent Double-DQN learning and the latency it induces",
             fontsize=13, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "panel_jammer_learning.png", dpi=140)
print("saved", OUT / "panel_jammer_learning.png")

print("\n--- component table (per step) ---")
rows = []
for c, lab, _ in comps + [("jam_high_power_pen", "high-power pen", ""), ("jam_power_cost_pen", "power cost", "")]:
    rows.append((lab, head[c].mean(), tail[c].mean()))
tot_h = sum(d[c].head(200).mean() for c, _, _ in comps) - d.jam_high_power_pen.head(200).mean() - d.jam_power_cost_pen.head(200).mean()
tot_t = sum(d[c].tail(200).mean() for c, _, _ in comps) - d.jam_high_power_pen.tail(200).mean() - d.jam_power_cost_pen.tail(200).mean()
for lab, h, t in rows:
    print(f"{lab:24s} {h:+7.4f} -> {t:+7.4f}  ({t - h:+.4f})")
print(f"{'sum':24s} {tot_h:+7.4f} -> {tot_t:+7.4f}  ({tot_t - tot_h:+.4f})")
print(f"{'episode total':24s} {tot_h * 80:+7.2f} -> {tot_t * 80:+7.2f}")

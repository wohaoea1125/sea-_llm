"""Width-sweep winner (eff_n 8.51) vs the no-LLM control, same seed 0.

Three stacked panels, one story each:
  A  reward, 50-episode rolling -- the control is blue, the new arm is green,
     p2 (eff_n 5.39, the previous best recipe) stays as a faint dashed reference
  B  reward minus control -- mid-run drawdown and endpoint gain on one scale
  C  flight energy, 50-episode rolling -- the point of this run: the new arm
     stays on top of the control while p2 doubles it

Usage:  /d/anaconda/python.exe scripts/plot_w042_vs_nollm.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "w042_vs_nollm_2026-12-14"
CTL = "v53_efly_w10_2000_seed0"
NEW = "w_r042_rankprior_seed0"
REF = "p2_alpha040_seed0"


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def roll(s: pd.Series, ep: pd.Series, w: int = 50) -> pd.Series:
    r = s.rolling(w, min_periods=w).mean()
    r.index = ep.values
    return r


def main() -> int:
    ctl, new, ref = load(CTL), load(NEW), load(REF)
    rc = roll(ctl.uav_episode_reward, ctl.episode)
    rn = roll(new.uav_episode_reward, new.episode)
    rr = roll(ref.uav_episode_reward, ref.episode)
    ec = roll(ctl.total_flight_energy_joules / 1000.0, ctl.episode)
    en = roll(new.total_flight_energy_joules / 1000.0, new.episode)
    er = roll(ref.total_flight_energy_joules / 1000.0, ref.episode)

    fig, axes = plt.subplots(3, 1, figsize=(11.8, 9.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.2, 1.0, 1.0]))

    # ---------- A: reward ----------
    ax = axes[0]
    ax.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax.plot(rc.index, rc, color="#2c6fb5", lw=2.1, label="no LLM (control, seed 0)", zorder=3)
    ax.plot(rr.index, rr, color="#e67e22", lw=1.5, ls="--", alpha=0.75,
            label="prior width 5.39 (old recipe p2)", zorder=4)
    ax.plot(rn.index, rn, color="#27ae60", lw=2.5,
            label="prior width 8.51 (this run)", zorder=5)
    for x in (801, 1001):
        ax.axvline(x, color="#7f7f7f", ls=":", lw=1.0, alpha=0.8)
    ax.text(801, 0.965, "prior on\nep801", fontsize=8, color="#555555",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(1001, 0.965, "alpha peak 0.4\nep1001", fontsize=8, color="#555555",
            ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(812, 0.05, "shaded: prior active (ep801-1801)", fontsize=8.4,
            color="#8a6d0b", ha="left", va="bottom", transform=ax.get_xaxis_transform())

    f_c = ctl.tail(200).uav_episode_reward.mean()
    f_n = new.tail(200).uav_episode_reward.mean()
    ax.text(1795, 0.32,
            f"last 200 ep\ncontrol   {f_c:.1f}\nthis run  {f_n:.1f}  ({f_n - f_c:+.1f})",
            fontsize=8.6, color="#333333", ha="right", va="bottom",
            transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.93), zorder=8)
    ax.set_ylim(-145, 215)
    ax.set_ylabel("team reward per episode\n(50-ep rolling mean)")
    ax.set_title("This run: prior width 8.51 vs no-LLM control (same seed 0)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.93,
              edgecolor="#cccccc")
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)

    # ---------- B: reward gap ----------
    ax2 = axes[1]
    ax2.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax2.axhline(0, color="#333333", lw=0.9)
    g = (rn - rc).dropna()
    gp = (rr - rc).dropna()
    ax2.plot(gp.index, gp, color="#e67e22", lw=1.5, ls="--", alpha=0.75)
    ax2.plot(g.index, g, color="#27ae60", lw=2.3, label="this run - control")
    post = g[g.index > 800]
    ax2.text(int(post.idxmin()) + 28, float(post.min()) - 4,
             f"min {post.min():.1f} @ ep{post.idxmin()}", fontsize=8.4, color="#1e8449",
             ha="left", va="top")
    ax2.text(812, 0.06, f"endpoint {g.iloc[-1]:+.1f}   "
                        f"windows below control after ep800: {int((post < 0).sum())}/{len(post)}",
             fontsize=8.4, color="#333333", ha="left", va="bottom",
             transform=ax2.get_xaxis_transform(),
             bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.9))
    ax2.set_ylim(-175, 95)
    ax2.set_ylabel("reward minus control\n(50-ep rolling)")
    ax2.grid(axis="y", color="#dddddd", lw=0.7)
    ax2.set_axisbelow(True)

    # ---------- C: flight energy, as a multiple of the control ----------
    # Absolute kJ spans 7.7-103 kJ over training, so the raw curves overlap and
    # the early episodes leave the frame. The ratio is the quantity of interest
    # anyway: 1.0 means "same flying cost as no LLM".
    ax3 = axes[2]
    ax3.axvspan(801, 1801, color="#f4d03f", alpha=0.13, lw=0, zorder=1)
    ax3.axhline(1.0, color="#2c6fb5", lw=1.3, ls="-", alpha=0.9, zorder=3,
                label="parity with control (1.0x)")
    ratio_n = (en / ec).dropna()
    ratio_r = (er / ec).dropna()
    ax3.plot(ratio_r.index, ratio_r, color="#e67e22", lw=1.5, ls="--", alpha=0.8,
             label="width 5.39 (p2)", zorder=4)
    ax3.plot(ratio_n.index, ratio_n, color="#27ae60", lw=2.5,
             label="width 8.51 (this run)", zorder=5)
    q_c = ctl.tail(200).total_flight_energy_joules.mean() / 1000.0
    q_n = new.tail(200).total_flight_energy_joules.mean() / 1000.0
    q_r = ref.tail(200).total_flight_energy_joules.mean() / 1000.0
    ax3.text(1795, 0.055,
             f"last 200 ep\ncontrol {q_c:.1f} kJ (1.00x)\n"
             f"this run {q_n:.1f} kJ ({q_n / q_c:.2f}x)\np2 {q_r:.1f} kJ ({q_r / q_c:.2f}x)",
             fontsize=8.4, color="#333333", ha="right", va="bottom",
             transform=ax3.get_xaxis_transform(),
             bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.93), zorder=8)
    ax3.set_xlim(0, 2000)
    ax3.set_ylim(0.55, 2.85)
    ax3.set_xlabel("episode")
    ax3.set_ylabel("flight energy\nrelative to control (50-ep rolling)")
    ax3.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.93,
               edgecolor="#cccccc")
    ax3.grid(axis="y", color="#dddddd", lw=0.7)
    ax3.set_axisbelow(True)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "w042_vs_nollm.png"
    fig.savefig(p, dpi=170)
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

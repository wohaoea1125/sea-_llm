#!/usr/bin/env python
"""v55 (v53 + LLM prior) run-in-progress dashboard.

Four panels:
  (a) training-sampled sojourn, v55 vs v53, MA50  -> where the gap came from
  (b) greedy sojourn vs checkpoint, 48 paired seeds -> the hard comparison
  (c) greedy flight energy per Mb                   -> the price being paid
  (d) LLM prior diagnostics: entropy and #distinct top-1 users
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "v55_progress_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)

C55 = "#1f6fd0"
C53 = "#7a7a7a"
CG = "#c0392b"


def load_train(pat: str) -> pd.DataFrame:
    return pd.read_csv(sorted(glob.glob(str(ROOT / pat)))[0])


def ma(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) < w:
        return y
    k = np.ones(w) / w
    return np.convolve(y, k, mode="valid")


def main() -> None:
    v55 = load_train("runs/v55_llm_v53_2000_seed0/MAPPO_*.csv")
    v53 = load_train("runs/v53_efly_w10_2000_seed0/MAPPO_*.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.24)

    # ---------------- (a) training-sampled sojourn ----------------
    ax = axes[0, 0]
    w = 50
    for df, col, lab, c in ((v53, "avg_completed_task_sojourn_s", "v53 (no LLM)", C53),
                            (v55, "avg_completed_task_sojourn_s", "v55 (+ LLM prior)", C55)):
        y = df[col].values
        m = ma(y, w)
        x = np.arange(w, len(y) + 1)
        ax.plot(x, m, color=c, lw=1.7, label=lab)
    ax.axvline(len(v55) - 1, color=CG, ls=":", lw=1.2)
    ax.annotate(f"now ep{len(v55) - 1}", xy=(len(v55) - 1, ax.get_ylim()[1]),
                xytext=(-72, -14), textcoords="offset points",
                fontsize=7.6, color=CG)
    ax.set_xlim(w, 2000)
    ax.set_xlabel("training episode")
    ax.set_ylabel("task sojourn (s), MA50")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(a) training sampling: LLM arm starts 47 % slower,\n"
                 "closes to +7 % by ep 900", loc="left", fontsize=9.6)

    # ---------------- (b) greedy sojourn vs ckpt ----------------
    ax = axes[0, 1]
    ck53 = [800, 1000, 1400, 1800, 2000]
    y53 = []
    for ck in ck53:
        fr = []
        for s in range(3):
            f = ROOT / "reports/three_point" / f"v53_efly_w10_2000_seed{s}_ep{ck:05d}_per_episode.csv"
            if f.is_file():
                d = pd.read_csv(f)
                fr.append(d[d.policy == "learned"].set_index("episode")["soj"])
        if fr:
            y53.append((ck, float(pd.concat(fr).groupby(level=0).mean().mean())))
    ax.plot([a for a, _ in y53], [b for _, b in y53], "-o", color=C53, ms=4,
            lw=1.6, label="v53 (3 seeds)")

    ck55 = [400, 800, 900]
    v55pts = []
    for ck in ck55:
        f = ROOT / "reports/three_point" / f"v55_llm_2000_seed0_ep{ck:05d}_per_episode.csv"
        if f.is_file():
            d = pd.read_csv(f)
            v55pts.append((ck, float(d[d.policy == "learned"]["soj"].mean())))
    ax.plot([a for a, _ in v55pts], [b for _, b in v55pts], "-o", color=C55, ms=5,
            lw=1.8, label="v55 (seed 0)")
    for ck, v in v55pts:
        if ck == 400:
            dx, dy = (8, -10)
        elif ck == 800:
            dx, dy = (-34, -12)
        else:
            dx, dy = (7, 3)
        ax.annotate(f"{v:.2f}", xy=(ck, v), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, color=C55)
    if y53:
        ax.axhline(y53[-1][1], color=C53, ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("greedy sojourn (s)")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(b) greedy, 48 paired seeds: at ep800 v55 already matches\n"
                 "v53 at ep2000 - it got there 1200 episodes sooner", loc="left", fontsize=9.6)

    # ---------------- (c) greedy flight energy ----------------
    ax = axes[1, 0]
    y53f = []
    for ck in ck53:
        fr = []
        for s in range(3):
            f = ROOT / "reports/three_point" / f"v53_efly_w10_2000_seed{s}_ep{ck:05d}_per_episode.csv"
            if f.is_file():
                d = pd.read_csv(f)
                d = d[d.policy == "learned"].set_index("episode")
                fr.append(d["efly"] / d["thr"])
        if fr:
            y53f.append((ck, float(pd.concat(fr).groupby(level=0).mean().mean())))
    ax.plot([a for a, _ in y53f], [b for _, b in y53f], "-o", color=C53, ms=4,
            lw=1.6, label="v53 (3 seeds)")
    v55f = []
    for ck in ck55:
        f = ROOT / "reports/three_point" / f"v55_llm_2000_seed0_ep{ck:05d}_per_episode.csv"
        if f.is_file():
            d = pd.read_csv(f)
            d = d[d.policy == "learned"]
            v55f.append((ck, float((d["efly"] / d["thr"]).mean())))
    ax.plot([a for a, _ in v55f], [b for _, b in v55f], "-o", color=C55, ms=5,
            lw=1.8, label="v55 (seed 0)")
    for ck, v in v55f:
        dx, dy = (8, -6) if ck == 400 else (6, 6)
        ax.annotate(f"{v:.0f}", xy=(ck, v), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, color=C55)
    ax.set_ylim(0, max(v for _, v in v55f) * 1.18)
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("flight energy per Mb (J/Mb)")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(c) the price: LLM arm burns about twice the flight energy\n"
                 "and it is not coming down with more training", loc="left", fontsize=9.6)

    # ---------------- (d) prior diagnostics ----------------
    ax = axes[1, 1]
    eps, ent, uniq = [], [], []
    with open(ROOT / "runs/v55_llm_v53_2000_seed0/llm_priors.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            pri = d.get("uav_priors") or {}
            if not pri:
                continue
            e, tops = [], []
            for k in sorted(pri, key=lambda s: int(s.split("_")[1])):
                a = np.clip(np.asarray(pri[k], float), 1e-12, None)
                a = a / a.sum()
                e.append(float(-(a * np.log(a)).sum()))
                tops.append(int(np.argmax(a)))
            eps.append(d["episode"])
            ent.append(np.mean(e))
            uniq.append(len(set(tops)))
    xx = eps[24:]          # ma(mode="valid") drops the leading w-1 points
    ax.plot(xx, ma(np.array(ent, float), 25), color="#8e44ad", lw=1.4,
            label="prior entropy (left)")
    ax.set_ylabel("entropy of LLM prior (nats)", color="#8e44ad")
    ax.tick_params(axis="y", colors="#8e44ad")
    ax.set_ylim(0, 1.4)
    ax.set_xlabel("training episode")
    ax2 = ax.twinx()
    ax2.plot(xx, ma(np.array(uniq, float), 25), color=CG, lw=1.5,
             label="#distinct top-1 users (right)")
    ax2.set_ylabel("distinct top-1 users among 4 UAVs", color=CG)
    ax2.tick_params(axis="y", colors=CG)
    ax2.set_ylim(1.6, 3.2)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.text(0.015, 0.955, "ceiling (uniform prior) = 3.22 nats",
            transform=ax.transAxes, fontsize=7.2, color="#8e44ad", va="top")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper right",
              framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(d) the prior is sharp (H=0.8) but all four UAVs\n"
                 "crowd onto only ~2 of 25 users", loc="left", fontsize=9.6)

    fig.suptitle("v55 = v53 recipe + LLM prior  |  snapshot at ep %d / 2000"
                 % (len(v55) - 1), fontsize=11.5, y=0.985)
    p = OUT / "v55_progress.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    print("[written]", p)
    print("v55 pts soj:", v55pts)
    print("v55 pts J/Mb:", v55f)
    print("v53 pts soj:", y53)


if __name__ == "__main__":
    main()

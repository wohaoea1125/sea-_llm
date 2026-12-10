#!/usr/bin/env python
"""§36 三点设计作图：能量罚在长预算下还有没有用。

图 (a)：飞行 J/Mb 随 ckpt 的轨迹，v40(diversity=0.3, W=0) / v54(div=0, W=0) / v53(div=0, W=1.0)
图 (b)：同一批点的 soj —— 若三条线都在同一带里，说明能耗的差别不是用时延换的
图 (c)：末段（ep1400/1800/2000 平均）的 J/Mb vs SSR 定格图，标出 v40 / v54 / v53
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "three_point"

STYLE = {
    "v40": dict(color="#7a5c9e", marker="s", label="v40  W=0, div=0.3  (1 seed)"),
    "v54": dict(color="#2f7fb8", marker="o", label="v54  W=0, div=0    (3 seeds)"),
    "v53": dict(color="#c0392b", marker="^", label="v53  W=1.0, div=0  (3 seeds)"),
}


def load(arm: str, ckpt: int):
    files = sorted(OUT.glob(f"{arm}*_ep{ckpt:05d}.csv"))
    if not files:
        return None
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d = d[d["policy"] == "learned"].set_index("episode").sort_index()
        frames.append(d)
    df = pd.concat(frames).groupby(level=0).mean()
    return df


def mean_sem(df, col, ref=None):
    """ref=None 取该列本身；ref="thr" 取 col/thr 的比值（用于 J/Mb）。"""
    v = df[col].values if ref is None else (df[col] / df[ref]).values
    n = len(v)
    return v.mean(), (v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=int, nargs="+", default=[800, 1000, 1400, 1800, 2000])
    ap.add_argument("--out", default=str(OUT / "three_point_energy.png"))
    args = ap.parse_args()

    fig, axs = plt.subplots(1, 3, figsize=(15.6, 4.5))

    # ---------- (a) 飞行 J/Mb 轨迹 ----------
    ax = axs[0]
    for arm in ("v40", "v54", "v53"):
        xs, ys, es = [], [], []
        for c in args.ckpts:
            d = load(arm, c)
            if d is None:
                continue
            m, se = mean_sem(d, "efly", ref="thr")
            xs.append(c)
            ys.append(m)
            es.append(se)
        if xs:
            ax.errorbar(xs, ys, yerr=es, capsize=3, lw=1.8, ms=6,
                        **STYLE[arm])
    ax.set(xlabel="checkpoint (episodes)", ylabel="flight energy per Mb  (J/Mb)",
           title="(a) flight energy keeps falling with training\neven with no energy term (v40, v54)",
           xticks=args.ckpts)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.6, framealpha=0.95)

    # ---------- (b) soj 轨迹 ----------
    ax = axs[1]
    for arm in ("v40", "v54", "v53"):
        xs, ys, es = [], [], []
        for c in args.ckpts:
            d = load(arm, c)
            if d is None:
                continue
            m, se = mean_sem(d, "soj")
            xs.append(c)
            ys.append(m)
            es.append(se)
        if xs:
            ax.errorbar(xs, ys, yerr=es, capsize=3, lw=1.8, ms=6, **STYLE[arm])
    ax.set(xlabel="checkpoint (episodes)", ylabel="end-to-end sojourn (s)",
           title="(b) sojourn is flat across the whole budget\n(no arm pays for the energy gain)",
           xticks=args.ckpts)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.6, framealpha=0.95)

    # ---------- (c) 末段定格 ----------
    ax = axs[2]
    tail = [c for c in args.ckpts if c >= 1400] or [args.ckpts[-1]]
    for arm in ("v40", "v54", "v53"):
        J, S = [], []
        for c in tail:
            d = load(arm, c)
            if d is None:
                continue
            J.append((d["efly"] / d["thr"]).mean())
            S.append(d["ssr"].mean())
        if J:
            ax.scatter(np.mean(J), np.mean(S), s=170, zorder=4,
                       edgecolor="k", lw=0.8, **{k: v for k, v in STYLE[arm].items()
                                                 if k in ("color", "marker")})
            ax.annotate(arm, (np.mean(J), np.mean(S)), xytext=(9, 6),
                        textcoords="offset points", fontsize=9.5,
                        color=STYLE[arm]["color"], weight="bold")
    ax.set(xlabel="flight energy per Mb, last 3 checkpoints  (J/Mb)",
           ylabel="semantic SSR  (Msut/s)",
           title="(c) does the energy term buy anything\nat the 2000-episode budget?")
    ax.grid(alpha=0.28)

    fig.suptitle("Training length fixed at 2000 episodes: isolating the energy penalty (W) "
                 "from the dead diversity constant", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

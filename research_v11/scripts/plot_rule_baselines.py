#!/usr/bin/env python
"""强规则基线 vs 学习策略：三目标取舍图。

输入：reports/rule_baselines_2026-12-10/rule_baselines.csv（由
scripts/eval_rule_baselines.py 生成；48 个配对评测种子 98000-98047，
冻结 v23 DDQN 干扰机，贪心动作）。

四面板（统一用编号标记，避免标签互相压盖）：
  (a) sojourn–能耗平面：证明调度轴已饱和
  (b) SSR–能耗平面：学习策略在这里领先（飞得多 → 链路好）
  (c) 尾部时延 p95 的配对差（相对 learned，带 s.e.m.）
  (d) 真实取舍：SSR vs p95，点面积 ∝ 每 Mb 能耗

用法: python scripts/plot_rule_baselines.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "reports", "rule_baselines_2026-12-10")

C_LEARN = "#c0392b"
C_HOVER = "#7f8c8d"
C_FLY = "#1f4e79"

# 编号顺序 = 调度质量从好到坏的直觉顺序
ORDER = [
    ("learned", "MAPPO (v43, W=1.0, 3 seeds)"),
    ("mw_hover", "MaxWeight + hover"),
    ("mw_fly_backlog_slow", "MaxWeight + slow plan, 4.5 m"),
    ("mw_fly_backlog_mid", "MaxWeight + mid plan, 6.8 m"),
    ("mw_fly_backlog", "MaxWeight + full plan, 13.2 m"),
    ("mw_fly_ue", "MaxWeight + chase own UE"),
    ("rr_fly_backlog", "round-robin + plan"),
    ("rand_fly_backlog", "random UE + plan"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--learned-extra", nargs="*", default=None,
                    help="额外的 learned 臂 per-episode CSV，用于聚合成多 seed 均值")
    args = ap.parse_args()

    per = pd.read_csv(os.path.join(args.dir, "rule_baselines_per_episode.csv"))
    piv = per.pivot(index="episode", columns="policy")
    n = len(piv)

    # learned 臂可以用多个 ckpt 的评测聚合成 3-seed 均值（规则臂是确定性的，只有一组）。
    COLS = ["soj", "p95", "le3", "thr", "sim", "los", "ssr", "j_per_mb_total"]
    extra = list(args.learned_extra or [])
    if extra:
        series = [pd.DataFrame({c: piv[c]["learned"] for c in COLS})]
        for f in extra:
            e = pd.read_csv(f)
            e = e[e["policy"] == "learned"].set_index("episode").sort_index()
            series.append(pd.DataFrame({c: e[c] for c in COLS}))
        stack = pd.concat(series)
        L = stack.groupby(level=0).mean()
        print(f"[learned] aggregated {len(series)} checkpoints x {len(L)} episodes")

    def m(pol, col):
        if pol == "learned" and extra:
            return float(L[col].mean())
        return float(piv[col][pol].mean())

    def se(pol, col):
        if pol == "learned" and extra:
            v = L[col].values
        else:
            v = piv[col][pol].values
        return float(v.std(ddof=1) / np.sqrt(len(v)))
    num = {k: i + 1 for i, (k, _) in enumerate(ORDER)}

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.4), constrained_layout=True)

    def mark(ax, pol, x, y, xerr=None, yerr=None, size=150, fs=8, off=(0, 0)):
        learn = pol == "learned"
        color = C_LEARN if learn else (C_HOVER if pol == "mw_hover" else C_FLY)
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor="#999",
                    capsize=2.5, lw=1.0, zorder=1)
        ax.scatter([x], [y], s=size, color=color, edgecolor="k", lw=0.7, zorder=3,
                   marker="*" if learn else "o", alpha=0.9)
        ax.annotate(str(num[pol]), (x, y), ha="center", va="center",
                    fontsize=fs, color=color, weight="bold", zorder=4,
                    xytext=off, textcoords="offset points")

    # ---------------- (a) sojourn vs energy ----------------
    ax = axes[0, 0]
    lo, hi = 3.709, 3.812
    ax.axhspan(lo, hi, color="#eaf2f8", zorder=0)
    ax.text(715, hi - 0.004, "backlog-aware band: spread 1.3 %",
            fontsize=8.5, color="#1f4e79", va="top", ha="right")
    OFF_A = {"learned": (11, 4), "mw_hover": (11, 4),
             "mw_fly_backlog_slow": (-15, -10), "mw_fly_backlog_mid": (11, 4),
             "mw_fly_backlog": (-15, 4), "mw_fly_ue": (-15, -10)}
    for pol, _ in ORDER:
        if pol in OFF_A:
            mark(ax, pol, m(pol, "j_per_mb_total"), m(pol, "soj"),
                 se(pol, "j_per_mb_total"), se(pol, "soj"), off=OFF_A[pol])
    ax.text(-20, 3.688, "7 off scale at 4.13 s,  8 at 7.21 s", fontsize=8,
            color="#444", va="bottom")
    ax.set(xlabel="total energy per Mb  (J/Mb)", ylabel="end-to-end sojourn (s)",
           title="(a) sojourn is saturated: rule and policy overlap")
    ax.set_xlim(-40, 730)
    ax.set_ylim(3.68, 3.86)
    ax.grid(alpha=0.25)

    # ---------------- (b) SSR vs energy ----------------
    ax = axes[0, 1]
    OFF_B = {"learned": (13, 0), "mw_hover": (12, 0),
             "mw_fly_backlog_slow": (-14, -2), "mw_fly_backlog_mid": (13, 2),
             "mw_fly_backlog": (-15, -3), "mw_fly_ue": (-15, 3)}
    for pol, _ in ORDER:
        if pol in OFF_B:
            mark(ax, pol, m(pol, "j_per_mb_total"), m(pol, "ssr"),
                 se(pol, "j_per_mb_total"), se(pol, "ssr"), off=OFF_B[pol])
    gain = 100 * (m("learned", "ssr") / m("mw_fly_backlog_slow", "ssr") - 1)
    ax.annotate(f"+{gain:.1f} % semantic SSR over the\nbest rule, on 26 % less fuel",
                xy=(m("learned", "j_per_mb_total"), m("learned", "ssr")),
                xytext=(250, 1.30), fontsize=9, color=C_LEARN,
                arrowprops=dict(arrowstyle="->", color=C_LEARN, lw=1.1))
    ax.text(-20, 0.862, "8 off scale (692 J/Mb);  7 coincides with 6", fontsize=8, color="#444")
    ax.set(xlabel="total energy per Mb  (J/Mb)", ylabel="semantic SSR  (Msut/s)",
           title="(b) flying more does not buy SSR: aiming does")
    ax.set_xlim(-40, 730)
    ax.set_ylim(0.85, 1.45)
    ax.grid(alpha=0.25)

    # ---------------- (c) paired p95 delta ----------------
    ax = axes[1, 0]
    base = (L["p95"].values if extra else piv["p95"]["learned"].values)
    rows = []
    for pol, _ in ORDER:
        if pol == "learned":
            continue
        d = piv["p95"][pol].values - base
        rows.append((pol, 100 * d.mean() / base.mean(),
                     100 * d.std(ddof=1) / np.sqrt(n) / base.mean()))
    huge = [r for r in rows if r[1] > 40]
    rows = [r for r in rows if r[1] <= 40]
    for i, (pol, v, e) in enumerate(rows):
        color = C_HOVER if pol == "mw_hover" else C_FLY
        ax.errorbar(v, i, xerr=e, fmt="o", ms=9, color=color, capsize=3,
                    lw=1.4, mfc="white", mew=1.6)
        ax.annotate(str(num[pol]), (v, i), ha="center", va="center",
                    fontsize=7.5, color=color, weight="bold",
                    xytext=(0, 9), textcoords="offset points")
        ax.text(v + e + 0.6, i, f"{v:+.1f} %", va="center", fontsize=8.5, color=color)
    ax.axvline(0, color=C_LEARN, lw=1.4, ls="--")
    ax.text(0.8, 0.65, "MAPPO = 0", color=C_LEARN, fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{num[p]}  {dict(ORDER)[p]}" for p, _, _ in rows], fontsize=8.5)
    ax.set(xlabel="paired p95 sojourn change vs MAPPO  (%)",
           title="(c) every flying rule has a shorter tail than the policy")
    ax.set_xlim(-16, 34)
    for pol, v, e in huge:
        ax.text(33.4, 3.6, f"{num[pol]}: {v:+.0f} % (off scale)",
                ha="right", fontsize=8, color="#444")
    ax.grid(alpha=0.25, axis="x")

    # ---------------- (d) SSR vs p95, area ~ energy ----------------
    ax = axes[1, 1]
    OFF_D = {"learned": (13, 3), "mw_hover": (13, -3),
             "mw_fly_backlog_slow": (-17, 2), "mw_fly_backlog": (13, -3),
             "rr_fly_backlog": (13, 4), "rand_fly_backlog": (-17, 4)}
    for pol, _ in ORDER:
        if pol not in OFF_D:
            continue          # 4/6 与 3/5 相差 < 0.08 s，不重复标点
        r = 70 + 420 * m(pol, "j_per_mb_total") / 700.0
        mark(ax, pol, m(pol, "p95"), m(pol, "ssr"),
             size=r, fs=9, off=OFF_D[pol])
    ax.text(6.05, 1.235, "4 and 6 omitted: with 3 / 5 to within 0.08 s",
            fontsize=8, color="#444", va="top")
    ax.set(xlabel="p95 sojourn (s)  — lower is better",
           ylabel="semantic SSR (Msut/s)  — higher is better",
           title="(d) no policy dominates: security vs tail  (area ∝ J/Mb)")
    ax.set_xlim(5.8, 21.5)
    ax.set_ylim(0.84, 1.44)
    ax.grid(alpha=0.25)

    # ---------------- shared legend ----------------
    handles = []
    for pol, lab in ORDER:
        color = C_LEARN if pol == "learned" else (C_HOVER if pol == "mw_hover" else C_FLY)
        handles.append(Line2D([], [], marker="*" if pol == "learned" else "o", ls="none",
                              markerfacecolor=color, markeredgecolor="k",
                              markersize=13, label=f"{num[pol]}. {lab}"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.6,
               frameon=False, bbox_to_anchor=(0.5, -0.035))
    fig.suptitle("Strong rule baseline vs trained MAPPO — 48 paired seeds, frozen DDQN jammer, greedy actions",
                 fontsize=12.5)

    out = args.out or os.path.join(args.dir, "rule_vs_learned_tradeoff.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[written] {out}")


if __name__ == "__main__":
    main()

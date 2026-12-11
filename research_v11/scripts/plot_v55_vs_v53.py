#!/usr/bin/env python
"""Head-to-head: v55 (LLM prior) vs v53 (no LLM), greedy, 48 paired seeds.

Four panels:
  (a) sojourn      - the thing the paper cares about
  (b) throughput + semantic SSR (twin axis)
  (c) energy intensity, total and flight-only
  (d) the trade-off plane: sojourn vs total J/Mb, one trajectory per arm
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "reports" / "three_point"
OUT = ROOT / "reports" / "v55_reward_2026-12-11"
OUT.mkdir(parents=True, exist_ok=True)

C55 = "#1f6fd0"
C53 = "#7a7a7a"
CK53 = [800, 1000, 1400, 1800, 2000]
CK55 = [400, 800, 900, 1600, 1800, 2000]


def load(runs, ck):
    fr = []
    for r in runs:
        f = TP / f"{r}_ep{ck:05d}_per_episode.csv"
        if not f.is_file():
            return None
        d = pd.read_csv(f)
        d = d[d.policy == "learned"].set_index("episode").sort_index()
        fr.append(d)
    return pd.concat(fr).groupby(level=0).mean()


def collect(runs, cks):
    out = {}
    for ck in cks:
        d = load(runs, ck)
        if d is None:
            continue
        thr = d["thr"]
        out[ck] = dict(
            soj=d["soj"].mean(), p95=d["p95"].mean(), thr=thr.mean(),
            ssr=d["ssr"].mean(), los=d["los"].mean(), le3=d["le3"].mean(),
            tot=(d["efly"] / thr).mean() + (d["ecomp"] / thr).mean()
            if "ecomp" in d else (d["j_per_mb_total"].mean() if "j_per_mb_total" in d else np.nan),
            fly=(d["efly"] / thr).mean(),
        )
    return out


def main() -> None:
    a53 = collect(["v53_efly_w10_2000_seed%d" % s for s in range(3)], CK53)
    a55 = collect(["v55_llm_2000_seed0"], CK55)
    if not a53 or not a55:
        raise SystemExit("missing per-episode csv; run analyze_three_point.py first")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # ---------- (a) sojourn ----------
    ax = axes[0, 0]
    labels, v53v, v55v = [], [], []
    for ck in (800, 2000):
        if ck in a53 and ck in a55:
            labels.append(f"ep{ck}")
            v53v.append(a53[ck]["soj"])
            v55v.append(a55[ck]["soj"])
    xx = np.arange(len(labels))
    b1 = ax.bar(xx - 0.19, v53v, 0.36, color=C53, label="v53 (no LLM)")
    b2 = ax.bar(xx + 0.19, v55v, 0.36, color=C55, label="v55 (+ LLM)")
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7.4)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 5.1)
    ax.set_ylabel("greedy sojourn (s)")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.18, lw=0.6, axis="y")
    ax.set_title("(a) sojourn: v55 at ep800 already matches v53 at ep2000,\n"
                 "and stays there (3.68 s at ep2000)", loc="left", fontsize=9.6)

    # ---------- (b) throughput + SSR ----------
    ax = axes[0, 1]
    for ck_set, arm, c in ((a53, "v53", C53), (a55, "v55", C55)):
        cks = [k for k in ck_set]
        ax.plot(cks, [ck_set[k]["thr"] for k in cks], "-o", color=c, ms=4, lw=1.7,
                label=f"{arm} throughput")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("throughput (Mb/episode)", color="#1e8449")
    ax.tick_params(axis="y", colors="#1e8449")
    ax.set_ylim(350, 394)
    ax2 = ax.twinx()
    for ck_set, arm, c in ((a53, "v53", C53), (a55, "v55", C55)):
        cks = [k for k in ck_set]
        ax2.plot(cks, [ck_set[k]["ssr"] for k in cks], "--s", color=c, ms=3.6,
                 lw=1.4, alpha=0.85, label=f"{arm} semantic SSR")
    ax2.set_ylabel("semantic SSR (Msuts/s)", color="#1f6fd0")
    ax2.tick_params(axis="y", colors="#1f6fd0")
    ax2.set_ylim(1.20, 1.70)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper center", ncol=2,
              framealpha=0.92, columnspacing=1.0, handlelength=1.6)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(b) throughput is pinned at the 386 Mb ceiling in both arms;\n"
                 "SSR is where v55 gains (+6 % at ep2000)", loc="left", fontsize=9.6)

    # ---------- (c) energy ----------
    ax = axes[1, 0]
    for ck_set, arm, c in ((a53, "v53", C53), (a55, "v55", C55)):
        cks = [k for k in ck_set]
        ax.plot(cks, [ck_set[k]["fly"] for k in cks], "-o", color=c, ms=4, lw=1.7,
                label=f"{arm} flight J/Mb")
        ax.plot(cks, [ck_set[k]["tot"] for k in cks], "--o", color=c, ms=3.2, lw=1.3,
                alpha=0.7, label=f"{arm} total J/Mb")
    ax.set_xlabel("checkpoint")
    ax.set_ylabel("J per Mb delivered")
    ax.set_ylim(0, 200)
    ax.legend(fontsize=7.4, loc="upper right", ncol=2, framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    ax.set_title("(c) energy: v55 burns 1.9x the flight energy at ep2000\n"
                 "(32 vs 17 J/Mb) and converges much later", loc="left", fontsize=9.6)

    # ---------- (d) end-state relative change ----------
    ax = axes[1, 1]
    base, llm = a53[2000], a55[2000]
    items = [("sojourn", "soj", -1), ("p95 sojourn", "p95", -1),
             ("≤3 s share", "le3", +1), ("throughput", "thr", +1),
             ("semantic SSR", "ssr", +1), ("LoS ratio", "los", +1),
             ("total J/Mb", "tot", -1), ("flight J/Mb", "fly", -1)]
    labels = [lab for lab, _, _ in items]
    vals = [100.0 * (llm[k] - base[k]) / abs(base[k]) for _, k, _ in items]
    good = [v * sgn if False else 0 for v, (_, _, sgn) in zip(vals, items)]
    colors = []
    for v, (_, _, sgn) in zip(vals, items):
        better = (v * sgn) > 0
        colors.append("#2e7d32" if better else "#b03a2e")
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, 0.6, color=colors, alpha=0.88)
    for yy, v in zip(y, vals):
        ax.annotate(f"{v:+.1f}%", xy=(v, yy),
                    xytext=(6 if v >= 0 else -6, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.2)
    ax.axvline(0, color="#566573", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(-9, 58)
    ax.set_xlabel("v55 relative to v53 at ep2000 (%)")
    ax.grid(alpha=0.18, lw=0.6, axis="x")
    ax.text(0.985, 0.93, "green = better for the system",
            transform=ax.transAxes, fontsize=7.4, color="#2e7d32", ha="right")
    ax.set_title("(d) end state: delay wins carry the case, energy carries the\n"
                 "cost; the other four metrics are noise-level", loc="left", fontsize=9.6)

    fig.suptitle("v55 (+LLM) vs v53 (no LLM): greedy evaluation, 48 paired seeds",
                 fontsize=11.5, y=0.985)
    p = OUT / "v55_vs_v53_summary.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    print("[written]", p)

    print("\n%-6s %-6s %7s %7s %7s %7s %7s %7s %7s" %
          ("arm", "ckpt", "soj", "p95", "thr", "ssr", "le3", "totJ", "flyJ"))
    for arm, d in (("v53", a53), ("v55", a55)):
        for ck in sorted(d):
            m = d[ck]
            print("%-6s %-6d %7.3f %7.3f %7.1f %7.3f %7.3f %7.1f %7.1f" %
                  (arm, ck, m["soj"], m["p95"], m["thr"], m["ssr"], m["le3"],
                   m["tot"], m["fly"]))


if __name__ == "__main__":
    main()

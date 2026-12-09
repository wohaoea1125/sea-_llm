#!/usr/bin/env python
"""能耗权重剂量曲线：W_V4_EFLIGHT in {0, 0.5, 1.0, 2.0} 的固定评测结果。

输入：reports/semantic_audit_2026-12-09/dose_fixed_eval.csv
（由 scripts/collect_dose_eval.py 生成；三 seed 配对，24 个评测种子 98000-98023）

四面板：
  (a) 端到端 sojourn vs W（ckpt 800 / 1000，mean ± s.e.m.）
  (b) 每 Mb 总能耗 vs W（同上）
  (c) LoS 比例 vs W（pp）
  (d) sojourn–能耗 Pareto（ckpt 800），每点标 W

用法: python scripts/plot_v47_dose.py [--csv ...] [--ckpt 800]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "semantic_audit_2026-12-09")

C_800 = "#1f4e79"
C_1000 = "#c0392b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(OUT, "dose_fixed_eval.csv"))
    ap.add_argument("--ckpt", type=int, default=800)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["ckpt"].isin([args.ckpt, 1000])]
    ws = sorted(df["W"].unique())
    print(f"[in] {args.csv}  W={ws}  ckpt={sorted(df['ckpt'].unique())}")

    agg = (df.groupby(["W", "ckpt"])
             .agg(soj=("soj", "mean"), soj_se=("soj", "sem"),
                  jmb=("j_per_mb_total", "mean"), jmb_se=("j_per_mb_total", "sem"),
                  jmf=("j_per_mb_flight", "mean"),
                  los=("los", "mean"), los_se=("los", "sem"),
                  p95=("p95", "mean"), le3=("le3", "mean"),
                  thr=("thr", "mean"), n=("soj", "size"))
             .reset_index())
    print(agg.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)

    def line(ax, col, se, label, fmt, ylab, ref=None, pad=0.12, mode="lr"):
        for i, (ck, colour, marker) in enumerate(((args.ckpt, C_800, "o"), (1000, C_1000, "s"))):
            s = agg[agg["ckpt"] == ck].sort_values("W")
            if s.empty:
                continue
            ax.errorbar(s["W"], s[col], yerr=s[se], marker=marker, color=colour,
                        lw=1.9, ms=6, capsize=3, label=f"ckpt {ck}")
            for j, (x, y) in enumerate(zip(s["W"], s[col])):
                # ckpt 800 labels sit to the LEFT of the marker, ckpt 1000 to the
                # right, so the two series never collide at any W.
                if mode == "lr":
                    dx, dy = (-15, -3) if i == 0 else (15, -3)
                    ha = "right" if i == 0 else "left"
                else:                      # "ud": ckpt 800 above, ckpt 1000 below
                    dx, dy = 0, (12 if i == 0 else -17)
                    ha = "center"
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                            xytext=(dx, dy), ha=ha, fontsize=8, color=colour,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                      ec="none", alpha=0.8))
        if ref is not None:
            ax.axhline(ref, ls="--", lw=1.0, color="#888888")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - pad * (hi - lo), hi + pad * (hi - lo))
        ax.set_xlim(min(ws) - 0.18, max(ws) + 0.18)
        ax.set_xlabel(r"$W_{\mathrm{eflight}}$ (flight-energy weight)")
        ax.set_ylabel(ylab)
        ax.set_xticks(ws)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5, loc=label)

    line(axes[0, 0], "soj", "soj_se", "lower right",
         "{:.3f}", "End-to-end sojourn (s)")
    axes[0, 0].set_title("(a) latency cost of the energy term", fontsize=10, loc="left")

    line(axes[0, 1], "jmb", "jmb_se", "upper right",
         "{:.0f}", "Energy per Mb (J/Mb, flight+compute)")
    axes[0, 1].set_title("(b) energy efficiency", fontsize=10, loc="left")

    line(axes[1, 0], "los", "los_se", "lower right",
         "{:.3f}", r"LoS fraction ($\rho_{\mathrm{LoS}}$)", pad=0.16, mode="ud")
    axes[1, 0].set_title("(c) line-of-sight is not traded away", fontsize=10, loc="left")

    ax = axes[1, 1]
    for ck, colour, marker in ((args.ckpt, C_800, "o"), (1000, C_1000, "s")):
        s = agg[agg["ckpt"] == ck].sort_values("W")
        if s.empty:
            continue
        ax.plot(s["jmb"], s["soj"], marker=marker, color=colour, lw=1.6, ms=7,
                label=f"ckpt {ck}")
        for j, (w, x, y) in enumerate(zip(s["W"], s["jmb"], s["soj"])):
            dx, dy = (10, 6) if j % 2 == 0 else (12, -11)
            ax.annotate(f"W={w:g}", (x, y), textcoords="offset points",
                        xytext=(dx, dy), fontsize=8, color=colour,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                  ec="none", alpha=0.8))
    ax.set_xlabel("Energy per Mb (J/Mb, flight+compute)")
    ax.set_ylabel("End-to-end sojourn (s)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.16 * (hi - lo))
    ax.set_title(f"(d) Pareto view at ckpt {args.ckpt} (latency axis is flat within noise)",
                 fontsize=10, loc="left")

    fig.suptitle("Flight-energy weight dose response (3 seeds x 24 paired eval seeds, "
                 "greedy, frozen v23 jammer)", fontsize=11)
    p = os.path.join(OUT, "v47_energy_dose.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print(f"[fig] {p}")


if __name__ == "__main__":
    main()

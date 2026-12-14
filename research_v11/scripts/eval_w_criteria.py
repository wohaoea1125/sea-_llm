"""Evaluate the pre-registered criteria W0-W4 for the rank-shaped prior sweep.

Arms (section 68.4):
  w_r042_rankprior_seed0  top1=0.42  (measured eff_n 8.51)
  w_r058_rankprior_seed0  top1=0.58  (overflow guard -> top1 .572, eff_n 3.31)
Reference: p2_alpha040_seed0 -- same replay matrix, same alpha schedule,
measured eff_n 5.39, last200 176.23, trough -90.2 @ ep1083, SSR 1.746,
thr 379.0, reaches 169.39 at ep1663.

IMPORTANT on the comparison basis:
  * last200 / SSR / thr / to169 are compared against p2's own numbers (absolute).
  * the TROUGH must be measured against the SAME no-LLM control as p2's -90.2
    was, i.e. v53_efly_w10_2000_seed0 (section 61). Comparing against p2 would
    be a different yardstick and is not what was pre-registered.
  * alpha schedule of these two arms is warm800 + ramp200 + decay800:
    ep1-800 alpha=0, ep801-1000 ramp 0->0.4, ep1001-1800 decay 0.4->0.15.

Usage:  /d/anaconda/python.exe scripts/eval_w_criteria.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = 169.386
RUNS = ["w_r042_rankprior_seed0", "w_r058_rankprior_seed0"]
CTL = "v53_efly_w10_2000_seed0"     # no-LLM seed0, same reward version
REF = "p2_alpha040_seed0"           # eff_n 5.39 reference arm
REF_LAST200, REF_TROUGH, REF_SSR, REF_THR, REF_TO169 = 176.23, -90.2, 1.746, 379.0, 1663
W2_POST = 800                       # "ep800 之后" per section 68.4


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    s.index = d.episode.values
    return s


def first_hit(s: pd.Series, t: float) -> int:
    hit = s[s >= t]
    return int(hit.index[0]) if len(hit) else -1


def diag(run: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / run / "llm_diag*.csv"))
    return pd.read_csv(f[0]) if f else pd.DataFrame()


def slice_alpha(dg: pd.DataFrame) -> tuple[float, float, float]:
    """(alpha during warm-up, peak, alpha at the last episode)."""
    a = dg.alpha_prior
    ep = dg.episode
    warm = float(a[ep <= 800].max()) if (ep <= 800).any() else np.nan
    return warm, float(a.max()), float(a.iloc[-1])


def main() -> int:
    ctl = load(CTL)
    rctl = roll(ctl)
    ref = load(REF)
    rref = roll(ref)

    rows = []
    for run in RUNS:
        d = load(run)
        r = roll(d)
        g = (r - rctl).dropna()             # vs no-LLM control, same as p2's -90.2
        post = g[g.index > W2_POST]
        gp = (r - rref).dropna()            # vs p2 (informational)
        last = d.tail(200)
        dg = diag(run)
        ent = np.exp(dg.uav_prior_entropy.dropna())
        aw, apk, alast = slice_alpha(dg)
        rows.append(dict(
            run=run, last200=last.uav_episode_reward.mean(),
            trough=post.min(), trough_ep=int(post.idxmin()),
            neg=int((post < 0).sum()), nwin=len(post),
            vs_p2_min=gp[gp.index > W2_POST].min(),
            ssr=last.avg_ssr_msuts_per_s.mean(),
            thr=last.total_episode_throughput_mbits.mean(),
            fly=last.total_flight_energy_joules.mean(),
            to169=first_hit(r, TARGET),
            a_warm=aw, a_peak=apk, a_last=alast,
            eff_lo=float(ent.quantile(0.05)), eff_med=float(ent.quantile(0.50)),
            eff_hi=float(ent.quantile(0.95)),
            calls=int(dg.llm_calls.iloc[-1]),
        ))

    ctl_last = ctl.tail(200)
    ref_last = ref.tail(200)
    print("=== W sweep verdict ===\n")
    hdr = (f"{'arm':26s} {'last200':>8s} {'trough':>8s} {'@ep':>6s} {'neg':>5s} {'SSR':>6s} "
           f"{'thr':>7s} {'fly_J':>9s} {'to169':>6s} {'eff_p50':>8s} {'calls':>6s}")
    print(hdr)
    print("-" * len(hdr))
    print(f"{CTL + ' (ctl)':26s} {ctl_last.uav_episode_reward.mean():8.2f} {'-':>8s} {'-':>6s} "
          f"{'-':>5s} {ctl_last.avg_ssr_msuts_per_s.mean():6.3f} "
          f"{ctl_last.total_episode_throughput_mbits.mean():7.1f} "
          f"{ctl_last.total_flight_energy_joules.mean():9.0f} {'-':>6s} {'-':>8s} {'-':>6s}")
    print(f"{REF + ' (ref)':26s} {ref_last.uav_episode_reward.mean():8.2f} {REF_TROUGH:8.1f} "
          f"{1083:6d} {765:5d} {ref_last.avg_ssr_msuts_per_s.mean():6.3f} "
          f"{ref_last.total_episode_throughput_mbits.mean():7.1f} "
          f"{ref_last.total_flight_energy_joules.mean():9.0f} {REF_TO169:6d} {5.39:8.2f} {0:6d}")
    for x in rows:
        print(f"{x['run']:26s} {x['last200']:8.2f} {x['trough']:8.1f} {x['trough_ep']:6d} "
              f"{x['neg']:5d} {x['ssr']:6.3f} {x['thr']:7.1f} {x['fly']:9.0f} "
              f"{x['to169']:6d} {x['eff_med']:8.2f} {x['calls']:6d}")

    print("\n--- W0 compliance ---")
    ok_all = True
    for x in rows:
        a_ok = (abs(x["a_warm"] - 0.0) < 1e-9 and abs(x["a_peak"] - 0.4) < 1e-6
                and abs(x["a_last"] - 0.15) < 1e-6)
        w_ok = (x["eff_hi"] - x["eff_lo"]) < 1e-3
        c_ok = x["calls"] == 0
        print(f"{x['run']:26s} alpha warm={x['a_warm']:.3f} peak={x['a_peak']:.3f} "
              f"last={x['a_last']:.3f} {'OK ' if a_ok else 'BAD'} | "
              f"eff p05/p50/p95 {x['eff_lo']:.2f}/{x['eff_med']:.2f}/{x['eff_hi']:.2f} "
              f"{'OK ' if w_ok else 'BAD'} | llm_calls {x['calls']} {'OK ' if c_ok else 'BAD'}")
        ok_all = ok_all and a_ok and w_ok and c_ok
    print(f"W0 overall: {'PASS' if ok_all else 'FAIL'}")

    print("\n--- W1-W4 ---")
    for x in rows:
        w1 = x["last200"] >= REF_LAST200
        w2 = x["trough"] >= REF_TROUGH
        w3 = x["ssr"] >= 1.362 and x["thr"] >= 377.0
        w4 = 0 < x["to169"] <= REF_TO169
        print(f"{x['run']:26s} "
              f"W1 {x['last200']:7.2f} vs {REF_LAST200} {'PASS' if w1 else 'FAIL'} | "
              f"W2 {x['trough']:7.1f} vs {REF_TROUGH} {'PASS' if w2 else 'FAIL'} | "
              f"W3 SSR {x['ssr']:.3f} thr {x['thr']:.1f} {'PASS' if w3 else 'FAIL'} | "
              f"W4 {x['to169']:5d} vs {REF_TO169} {'PASS' if w4 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

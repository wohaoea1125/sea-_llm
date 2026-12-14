"""Evaluate the pre-registered criteria N1-N4 for arm B (warm 400, alpha 0.4).

Usage:  python scripts/eval_b_criteria.py
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = 169.386  # no-LLM three-seed endpoint mean, same as section 58/61


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    s.index = d.episode.values
    return s


def first_hit(s: pd.Series, t: float) -> int:
    hit = s[s >= t]
    return int(hit.index[0]) if len(hit) else -1


def main() -> int:
    ctl = load("v53_efly_w10_2000_seed0")
    p2 = load("p2_alpha040_seed0")
    b = load("b_warm400_alpha040_seed0")
    rc, rp, rb = roll(ctl), roll(p2), roll(b)

    for lbl, r, d in [("p2 (warm800)", rp, p2), ("B (warm400)", rb, b)]:
        g = (r - rc).dropna()
        post = g[g.index > 400]
        neg = int((post < 0).sum())
        i = post.idxmin()
        last = d.tail(200)
        print(f"{lbl:14s} min gap ep>400 = {post.min():7.1f} (ep{i})   "
              f"neg windows {neg:4d}/{len(post)}   "
              f"last200 {last.uav_episode_reward.mean():7.2f}   "
              f"SSR {last.avg_ssr_msuts_per_s.mean():.3f}   "
              f"thr {last.total_episode_throughput_mbits.mean():.1f}   "
              f"to169.39 {first_hit(r, TARGET)}")

    gb = (rb - rc).dropna()
    post_b = gb[gb.index > 400]
    last_b = b.tail(200)
    n1 = post_b.min() >= -20
    n2 = last_b.uav_episode_reward.mean() >= 176.23
    n3 = (last_b.avg_ssr_msuts_per_s.mean() >= 1.362
          and last_b.total_episode_throughput_mbits.mean() >= 377.0)
    n4 = first_hit(rb, TARGET) <= 1662

    print("\n--- N criteria for arm B ---")
    print(f"N1 min gap >= -20          : {post_b.min():.1f}  -> {'PASS' if n1 else 'FAIL'}")
    print(f"N2 last200 >= 176.23       : {last_b.uav_episode_reward.mean():.2f}  -> {'PASS' if n2 else 'FAIL'}")
    print(f"N3 SSR>=1.362 & thr>=377   : {last_b.avg_ssr_msuts_per_s.mean():.3f} / "
          f"{last_b.total_episode_throughput_mbits.mean():.1f}  -> {'PASS' if n3 else 'FAIL'}")
    print(f"N4 to 169.39 <= 1662       : {first_hit(rb, TARGET)}  -> {'PASS' if n4 else 'FAIL'}")

    g = pd.read_csv(glob.glob(str(ROOT / "runs" / "b_warm400_alpha040_seed0" / "llm_diag*.csv"))[0])
    print("\ncompliance: alpha ep1/400/401/600/601/1401/1402 =",
          [round(float(g[g.episode == e].alpha_prior.iloc[0]), 3)
           for e in [1, 400, 401, 600, 601, 1401, 1402]])
    print("llm_calls final =", int(g.llm_calls.iloc[-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

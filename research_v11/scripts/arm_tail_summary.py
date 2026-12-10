"""Last-200-episode summary of the three arms (training / sampling policy).

Cross-arm energy claims must NOT be taken from here -- training CSV is the
sampling policy and sits ~49 % above the greedy evaluation.  Use it only for
"what the learner was doing at the end of its budget".
"""
from __future__ import annotations

import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = [("v40", "v40_routeA_attn_2000_seed0", [0]),
        ("v54", "v54_efly_w00_2000_seed%d", [0, 1, 2]),
        ("v53", "v53_efly_w10_2000_seed%d", [0, 1, 2])]
COLS = ["uav_episode_reward", "avg_completed_task_sojourn_s",
        "episode_sojourn_p95_s", "total_episode_throughput_mbits",
        "avg_ssr_msuts_per_s", "avg_los_ratio_b", "avg_semantic_k",
        "total_flight_energy_joules", "total_compute_energy_joules",
        "avg_semantic_penalty", "avg_battery_penalty",
        "avg_diversity_bonus", "avg_delay_reward"]


def main() -> None:
    print(f"{'arm':5s} {'soj':>7s} {'p95':>6s} {'thr':>7s} {'SSR':>6s} {'LoS':>6s} "
          f"{'flyJ/Mb':>8s} {'totJ/Mb':>8s} {'ret':>7s} {'k':>6s} {'divers':>7s}")
    for tag, pat, seeds in ARMS:
        rows = []
        for s in seeds:
            run = pat % s if "%d" in pat else pat
            f = glob.glob(os.path.join(ROOT, "runs", run, "MAPPO_*.csv"))[0]
            d = pd.read_csv(f)
            d.columns = [c.strip() for c in d.columns]
            t = d.tail(200)
            thr = t["total_episode_throughput_mbits"]

            def g(col: str) -> float:
                """v40 的 CSV 早于 sojourn 分位数与 eflight 列，缺列返回 NaN 而不是炸掉。"""
                return float(t[col].mean()) if col in t.columns else float("nan")

            rows.append({
                "soj": g("avg_completed_task_sojourn_s"),
                "p95": g("episode_sojourn_p95_s"),
                "thr": thr.mean(),
                "ssr": g("avg_ssr_msuts_per_s"),
                "los": g("avg_los_ratio_b"),
                "fly": float((t["total_flight_energy_joules"] / thr).mean()),
                "tot": float(((t["total_flight_energy_joules"]
                               + t["total_compute_energy_joules"]) / thr).mean()),
                "ret": g("uav_episode_reward"),
                "k": g("avg_semantic_k"),
                "div": g("avg_diversity_bonus"),
            })
        m = pd.DataFrame(rows).mean()
        sd = pd.DataFrame(rows).std(ddof=1) if len(rows) > 1 else pd.Series(dtype=float)
        print(f"{tag:5s} {m['soj']:7.3f} {m['p95']:6.2f} {m['thr']:7.1f} {m['ssr']:6.3f} "
              f"{m['los']:6.3f} {m['fly']:8.1f} {m['tot']:8.1f} {m['ret']:7.1f} "
              f"{m['k']:6.2f} {m['div']:7.3f}"
              + (f"   (sd soj {sd['soj']:.3f}, fly {sd['fly']:.1f})" if len(sd) else ""))


if __name__ == "__main__":
    main()

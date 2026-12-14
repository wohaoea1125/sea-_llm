"""Evaluate the pre-registered P2 criteria (log section 60) for the two lower-alpha arms."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "v53 no LLM": "v53_efly_w10_2000_seed0",
    "r2 alpha=0.6": "r2_ramp200_uavonly",
    "p2 alpha=0.4": "p2_alpha040_seed0",
    "p2 alpha=0.3": "p2_alpha030_seed0",
}
TARGET, R2_FINAL, SSR_FLOOR, THR_FLOOR, EP_CAP = 169.386, 181.22, 1.362, 377.0, 1807


def load(run):
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


print(f"{'arm':14s}{'M1 min50':>10s}{'M1 win':>12s}{'末200':>8s}{'M2':>6s}{'SSR':>7s}{'吞吐':>8s}"
      f"{'M3':>6s}{'达169集':>9s}{'M4':>6s}{'能耗':>8s}")
for name, run in ARMS.items():
    d = load(run)
    roll = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    win = d[(d.episode >= 900) & (d.episode <= 1150)].index
    m1 = roll.loc[win].min()
    at = int(roll[roll >= TARGET].index[0])
    fin = d.tail(200)
    rew, ssr, thr = fin.uav_episode_reward.mean(), fin.avg_ssr_msuts_per_s.mean(), fin.total_episode_throughput_mbits.mean()
    print(f"{name:14s}{m1:10.1f}{'PASS' if m1 >= 0 else 'FAIL':>12s}{rew:8.2f}"
          f"{'PASS' if rew >= R2_FINAL else 'FAIL':>6s}{ssr:7.3f}{thr:8.1f}"
          f"{'PASS' if (ssr >= SSR_FLOOR and thr >= THR_FLOOR) else 'FAIL':>6s}"
          f"{at:9d}{'PASS' if at <= EP_CAP else 'FAIL':>6s}"
          f"{fin.total_flight_energy_joules.mean():8.0f}")

print("\nper-50 window means, ep800-1400:")
print(f"{'arm':14s}" + "".join(f"{f'{a}-{b}':>10s}" for a, b in
      [(800, 849), (850, 899), (900, 949), (950, 999), (1000, 1049), (1050, 1099),
       (1100, 1149), (1150, 1199), (1200, 1299), (1300, 1399)]))
for name, run in ARMS.items():
    d = load(run)
    row = []
    for a, b in [(800, 849), (850, 899), (900, 949), (950, 999), (1000, 1049), (1050, 1099),
                 (1100, 1149), (1150, 1199), (1200, 1299), (1300, 1399)]:
        s = d[(d.episode >= a) & (d.episode <= b)]
        row.append(f"{s.uav_episode_reward.mean():10.1f}")
    print(f"{name:14s}" + "".join(row))

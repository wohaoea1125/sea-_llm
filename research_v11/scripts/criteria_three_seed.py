"""Recompute the three-seed spread of the G2/G3/G5 criteria for log section 59."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    ("s0", "v53_efly_w10_2000_seed0", "r2_ramp200_uavonly"),
    ("s1", "v53_efly_w10_2000_seed1", "r2_ramp200_uavonly_seed1"),
    ("s2", "v53_efly_w10_2000_seed2", "r2_ramp200_uavonly_seed2"),
]
TARGET = 169.386


def load(run):
    f = glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0]
    return pd.read_csv(f)


print("== G2 episodes needed to reach the control endpoint mean (%.2f) ==" % TARGET)
for nm, c, a in PAIRS:
    for lbl, run in (("v53", c), ("r2", a)):
        d = load(run)
        r = d.uav_episode_reward.rolling(50, min_periods=50).mean()
        hit = r[r >= TARGET]
        print(f"  {nm} {lbl:4s}: {int(d.episode.iloc[hit.index[0]]) if len(hit) else 'never'}")

print("\n== G3 windows below zero after ep800 (rolling 50) ==")
for nm, c, a in PAIRS:
    for lbl, run in (("v53", c), ("r2", a)):
        d = load(run)
        s = d[d.episode >= 800]
        r = s.uav_episode_reward.rolling(50).mean()
        print(f"  {nm} {lbl:4s}: {int((r < 0).sum()):4d} windows, min {r.min():.1f}")

print("\n== G5 energy pricing, three-seed means ==")
ef = [load(a).tail(200).total_flight_energy_joules.mean() for _, _, a in PAIRS]
ec = [load(c).tail(200).total_flight_energy_joules.mean() for _, c, _ in PAIRS]
gain, e_ref, steps = 15.78, 0.5 * 8.5 * 15 ** 2, 320
sa = np.mean(ef) / 1280 / e_ref
sc = np.mean(ec) / 1280 / e_ref
print(f"  control {np.mean(ec):.0f} J ({sc*100:.2f}% of range), r2 {np.mean(ef):.0f} J ({sa*100:.2f}%), ratio {np.mean(ef)/np.mean(ec):.2f}x")
print(f"  per-seed ratios: " + " / ".join(f"{x/y:.2f}" for x, y in zip(ef, ec)))
print(f"  penalty gap now {(sa-sc)*steps:.2f} pts; break-even k = {gain/steps/(sa-sc):.2f}")

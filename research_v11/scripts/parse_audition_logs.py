"""Parse the three audition arms straight out of their stdout logs.

The audition script did not give each arm a unique CSV prefix, so all three
wrote the same filename in logs_sea_llm and only the last one survived.  The
per-episode summary block is fully printed though, so the logs are the reliable
source.  Fields parsed:

    Episode N Summary
      | UAV_reward=.. Jam_reward=..
      | delay=..s throughput=..Mb sim=.. SSR=..Msuts/s
      | completion: ratio=..

Usage:  python scripts/parse_audition_logs.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = [("A0_no_prior", "a0_noprior"),
        ("A1_v55_hardzone", "a1_v55replay"),
        ("A2_early_only", "a2_earlyonly"),
        ("A3_zone_hard", "a3_v55zone"),
        ("B1_v55_soft", "b1_v55soft"),
        ("B2_zonesoft30", "b2_zonesoft"),
        ("D1_soft_a02", "d1_soft_a02"),
        ("D2_soft_a035", "d2_soft_a035"),
        ("D3_u50_noprior", "d3_u50_noprior"),
        ("D4_u50_soft", "d4_u50_soft"),
        ("A4_j16_noprior", "a4_j16_noprior"),
        ("A5_j16_zone", "a5_j16_zone")]

RE_EP = re.compile(r"Episode\s+(\d+)\s+Summary")
RE_UAV = re.compile(r"UAV_reward=([+-][\d.]+)\s+Jam_reward=([+-][\d.]+)")
RE_MAIN = re.compile(r"delay=([\d.]+)s\s+throughput=([\d.]+)Mb\s+sim=([\d.]+)\s+SSR=([\d.]+)")
RE_PROC = re.compile(r"s=([\d.]+)Mb\s+arrived=([\d.]+)Mb\s+served/arrived=([\d.]+)\s+backlog=([\d.]+)Mb")
RE_COMP = re.compile(r"completion: ratio=([\d.]+)")


def parse(log: Path) -> pd.DataFrame:
    rows, cur = [], {}
    for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = RE_EP.search(line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"episode": int(m.group(1))}
            continue
        if not cur:
            continue
        if (m := RE_UAV.search(line)):
            cur["uav_reward"], cur["jam_reward"] = float(m.group(1)), float(m.group(2))
        elif (m := RE_MAIN.search(line)):
            cur["delay"], cur["throughput"] = float(m.group(1)), float(m.group(2))
            cur["sim"], cur["ssr"] = float(m.group(3)), float(m.group(4))
        elif (m := RE_PROC.search(line)):
            cur["backlog"] = float(m.group(4))
        elif (m := RE_COMP.search(line)):
            cur["completion"] = float(m.group(1))
    if cur:
        rows.append(cur)
    return pd.DataFrame(rows)


def main() -> None:
    data = {}
    for label, d in ARMS:
        log = ROOT / "runs" / f"_{d}.log"
        df = parse(log)
        data[label] = df
        print(f"{label:16s} parsed {len(df):4d} episodes "
              f"(ep {df.episode.min()}-{df.episode.max()})")

    wins = [(1, 50), (51, 100), (101, 200), (201, 400)]
    cols = [("uav_reward", "UAV集奖励"), ("jam_reward", "干扰机集奖励"),
            ("throughput", "吞吐Mb"), ("backlog", "期末积压Mb"),
            ("delay", "时延s"), ("sim", "相似度"), ("ssr", "SSR"),
            ("completion", "完成率")]
    for c, name in cols:
        print(f"\n--- {name} ({c}) ---")
        hdr = f"{'window':>10} | " + " | ".join(f"{k:>13}" for k, _ in data.items())
        print(hdr)
        for lo, hi in wins:
            cells = []
            for k, df in data.items():
                s = df[df.episode.between(lo, hi)]
                cells.append(f"{s[c].mean():13.3f}" if len(s) and c in s else f"{'n/a':>13}")
            print(f"ep{lo:>4}-{hi:<5} | " + " | ".join(cells))

    # comparison against A0 in the first 200 episodes
    a0 = data["A0_no_prior"]
    print("\n--- 相对 A0（无先验）的变化率，ep1-200 / ep201-400 ---")
    for k, df in data.items():
        if k.startswith("A0"):
            continue
        out = []
        for lo, hi in [(1, 200), (201, 400)]:
            s, b = df[df.episode.between(lo, hi)], a0[a0.episode.between(lo, hi)]
            thr = (s.throughput.mean() / b.throughput.mean() - 1) * 100
            rew = s.uav_reward.mean() - b.uav_reward.mean()
            out.append(f"ep{lo}-{hi}: 吞吐{thr:+6.2f}%  奖励{rew:+8.2f}")
        print(f"  {k:16s} " + "   ".join(out))


if __name__ == "__main__":
    main()

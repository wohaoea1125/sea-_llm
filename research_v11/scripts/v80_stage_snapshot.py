#!/usr/bin/env python
"""Create lightweight stage snapshots from v80 training logs (no eval needed)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v80_2026-12-17" / "stage_reports"
REP.mkdir(parents=True, exist_ok=True)
ARMS = ["A", "FDecay"]
SEEDS = [0, 1, 2]


def _read_run(arm, seed):
    r = ROOT / "runs" / f"v80_{arm}_seed{seed}"
    tr = glob.glob(str(r / "MAPPO_DDQN_LLM_*.csv"))
    if not tr:
        return None
    d = pd.read_csv(tr[0]).sort_values("episode")
    sel = glob.glob(str(r / "selective_diag_*.csv"))
    s = pd.read_csv(sel[0]).sort_values("episode") if sel else None
    gd = glob.glob(str(r / "grad_diag_long.csv"))
    g = pd.read_csv(gd[0]).sort_values("episode") if gd else None
    return d, s, g


def main():
    stages = sorted(set([int(x) for x in sys.argv[1:] if x.isdigit()]) or [500, 1000, 1500, 2000])
    for st in stages:
        lines = [f"# v80 training stage snapshot at ep{st} (2026-12-17)", ""]
        for seed in SEEDS:
            lines.append(f"## seed {seed}")
            lines.append("")
            lines.append(f"| arm | logged_ep | mean reward last100 | reward ep{st} | SSR | throughput | completion | soj | energy | beta_last | accept_rate(last100) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm in ARMS:
                rr = _read_run(arm, seed)
                if rr is None:
                    lines.append(f"| {arm} | missing | | | | | | | | | |")
                    continue
                d, s, g = rr
                x = d[d.episode <= st]
                if x.empty:
                    lines.append(f"| {arm} | 0 | | | | | | | | | |")
                    continue
                last100 = x[x.episode > max(0, int(x.episode.max()) - 100)]
                ep_row = x[x.episode == st]
                beta_last = float(g[g.episode <= st].beta_kl.iloc[-1]) if g is not None and len(g[g.episode <= st]) else 0.0
                acc_last = float(s[s.episode <= st].teacher_accept_rate.mean()) if s is not None and len(s[s.episode <= st]) and "teacher_accept_rate" in s else float("nan")
                lines.append(
                    f"| {arm} | {int(x.episode.max())} | {last100.uav_episode_reward.mean():.2f} | "
                    f"{(float(ep_row.uav_episode_reward.iloc[0]) if len(ep_row) else float('nan')):.2f} | "
                    f"{last100.avg_ssr_msuts_per_s.mean():.3f} | {last100.total_episode_throughput_mbits.mean():.2f} | "
                    f"{last100.episode_task_completion_fraction.mean():.3f} | {last100.avg_completed_task_sojourn_s.mean():.3f} | "
                    f"{last100.total_flight_energy_joules.mean():.0f} | {beta_last:.4f} | {acc_last:.3f} |")
            lines.append("")
        (REP / f"stage_ep{st:04d}.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[snapshot] wrote {REP / f'stage_ep{st:04d}.md'}", flush=True)


if __name__ == "__main__":
    main()
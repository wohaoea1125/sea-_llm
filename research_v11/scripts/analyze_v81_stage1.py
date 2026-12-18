#!/usr/bin/env python
"""Analyze v81 Stage-1 action-head decomposition (8 locked diagnostic scenes)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT / "reports" / "v81_2026-12-18" / "stage1"
SUMMARY = STAGE1 / "stage1_actionhead_summary.csv"

KEY_METRICS = [
    "reward", "ssr", "thr", "delay", "compl", "soj", "efly", "ecomp",
    "end_backlog", "mean_backlog", "max_backlog", "ent_norm", "ent_nat",
    "top1", "margin", "chosen_argmax_frac", "uid_run_mean", "uid_run_max",
    "uid_same_prev_rate", "jain", "p95_user_wait_steps", "mean_user_wait_steps",
    "max_unserved_steps", "user_ssr_mean", "user_ssr_p10", "user_ssr_min",
    "user_ssr_std", "mean_d_ue_uav_m", "mean_d_jam_uav_m", "mean_sinr_b_db",
    "mean_jammer_loss_db", "uav_path_length_mean_m", "uav_disp_end_mean_m",
    "comp_throughput_reward", "comp_security_reward", "comp_delay_reward",
    "comp_semantic_penalty", "comp_flight_energy_penalty", "comp_battery_penalty",
    "comp_on_time_constraint_penalty", "comp_processed_task",
    "comp_secure_semantic_work_suts",
]
T_CRIT_DF2 = 4.302652729911275


def main() -> int:
    d = pd.read_csv(SUMMARY)
    d = d[d.n_scenes >= 6].copy()
    metrics = [m for m in KEY_METRICS if m in d.columns]
    rows = []
    for (arm, mode, ck), g in d.groupby(["arm", "mode", "ckpt"]):
        rec = {"arm": arm, "mode": mode, "ckpt": int(ck), "n_seeds": int(g.train_seed.nunique())}
        for m in metrics:
            vals = g[m].astype(float).values
            rec[m + "_mean"] = float(np.nanmean(vals))
            rec[m + "_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            rec[m + "_ci95_low"] = rec[m + "_mean"] - T_CRIT_DF2 * rec[m + "_sd"] / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else float("nan")
            rec[m + "_ci95_high"] = rec[m + "_mean"] + T_CRIT_DF2 * rec[m + "_sd"] / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else float("nan")
        rows.append(rec)
    cross = pd.DataFrame(rows)
    cross.to_csv(STAGE1 / "stage1_cross_seed_summary.csv", index=False)

    paired_rows = []
    for (mode, ck), g in d.groupby(["mode", "ckpt"]):
        a = g[g.arm == "A"].set_index("train_seed")
        f = g[g.arm == "FDecay"].set_index("train_seed")
        seeds = sorted(set(a.index) & set(f.index))
        for seed in seeds:
            rec = {"mode": mode, "ckpt": int(ck), "train_seed": int(seed)}
            for m in metrics:
                rec[m + "_F_minus_A"] = float(f.loc[seed, m] - a.loc[seed, m])
            paired_rows.append(rec)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(STAGE1 / "stage1_F_minus_A_by_seed.csv", index=False)

    agg_rows = []
    for (mode, ck), g in paired.groupby(["mode", "ckpt"]):
        rec = {"mode": mode, "ckpt": int(ck), "n_seeds": int(len(g))}
        for m in metrics:
            c = m + "_F_minus_A"
            vals = g[c].astype(float).values
            rec[m + "_mean"] = float(np.nanmean(vals))
            rec[m + "_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            rec[m + "_ci95_low"] = rec[m + "_mean"] - T_CRIT_DF2 * rec[m + "_sd"] / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else float("nan")
            rec[m + "_ci95_high"] = rec[m + "_mean"] + T_CRIT_DF2 * rec[m + "_sd"] / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else float("nan")
            rec[m + "_positive_seeds"] = int(np.sum(vals > 0))
        agg_rows.append(rec)
    pd.DataFrame(agg_rows).to_csv(STAGE1 / "stage1_F_minus_A_cross_seed.csv", index=False)

    # seed-2 contrast: seed2 minus mean(seed0,seed1) within each arm/mode/ckpt
    c_rows = []
    for (arm, mode, ck), g in d.groupby(["arm", "mode", "ckpt"]):
        gs = g.set_index("train_seed")
        if not all(s in gs.index for s in (0, 1, 2)):
            continue
        for m in ["reward", "ssr", "delay", "compl", "efly", "ecomp",
                  "ent_norm", "margin", "uid_run_mean", "end_backlog", "jain"]:
            if m not in gs.columns:
                continue
            c_rows.append({
                "arm": arm, "mode": mode, "ckpt": int(ck), "metric": m,
                "seed0": float(gs.loc[0, m]), "seed1": float(gs.loc[1, m]),
                "seed2": float(gs.loc[2, m]),
                "seed01_mean": float(np.mean([gs.loc[0, m], gs.loc[1, m]])),
                "seed2_minus_seed01": float(gs.loc[2, m] - np.mean([gs.loc[0, m], gs.loc[1, m]])),
            })
    pd.DataFrame(c_rows).to_csv(STAGE1 / "stage1_seed2_contrast.csv", index=False)
    print("[v81-stage1-analysis] wrote cross-seed/paired/seed2 summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
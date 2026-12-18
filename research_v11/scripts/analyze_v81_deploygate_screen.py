#!/usr/bin/env python
"""v81 phase-4 engineering screen for DeployGate (pre-registered criteria).
Reads DeployGate ep100-500 main48 greedy eval raw CSV + v80 A/FDecay raw main greedy prefix.
Writes screen_summary.json and screen_summary.md.
"""
import json, os, glob, sys
import numpy as np
import pandas as pd

R = r"D:\LLM_MAPPO-main\research_v11\reports"
V80 = os.path.join(R, "v80_2026-12-17")
V81 = os.path.join(R, "v81_2026-12-18")
EVAL_DIR = os.path.join(V81, "deploygate_eval")
PREREG = os.path.join(EVAL_DIR, "screen_criteria_prereg.json")
CKPTS = [100, 200, 300, 400, 500]


def _per_seed(df, arm):
    d = df[df["arm"] == arm].copy() if "arm" in df.columns else df.copy()
    # average over 48 scenes within each (train_seed, ckpt)
    g = d.groupby(["train_seed", "ckpt"]).agg(
        reward=("reward", "mean"), ssr=("ssr", "mean"), thr=("thr", "mean"),
        delay=("delay", "mean"), compl=("compl", "mean"),
        efly=("efly", "mean"), ecomp=("ecomp", "mean"),
        soj=("soj", "mean"), jain=("jain", "mean"), n=("reward", "size"),
    ).reset_index()
    return g


def auc_trapz(ckpts, vals):
    ck = np.asarray(ckpts, float); v = np.asarray(vals, float)
    # time-normalized trapezoid (mean reward over the window), matching v80's
    # reward_early_100_500_trap_auc definition: integral / (t_max - t_min)
    return float(np.sum((v[:-1] + v[1:]) * 0.5 * np.diff(ck)) / (ck[-1] - ck[0]))


def main():
    prereg = json.load(open(PREREG, encoding="utf-8"))
    raw_v80 = pd.read_csv(os.path.join(V80, "stage_eval", "raw_eval_main_greedy.csv"))
    raw_dg_path = os.path.join(EVAL_DIR, "raw_eval_main_greedy_screen.csv")
    if not os.path.exists(raw_dg_path):
        raw_dg_path = os.path.join(EVAL_DIR, "raw_eval_main_greedy.csv")
    raw_dg = pd.read_csv(raw_dg_path)
    rows = []
    per_seed = {}
    for arm, df in [("A", raw_v80[raw_v80["arm"] == "A"]),
                    ("FDecay", raw_v80[raw_v80["arm"] == "FDecay"]),
                    ("DeployGate", raw_dg.assign(arm="DeployGate"))]:
        g = _per_seed(df, arm)
        for sd, gd in g.groupby("train_seed"):
            gd = gd.sort_values("ckpt")
            gd5 = gd[gd["ckpt"].isin(CKPTS)]
            if len(gd5) != len(CKPTS):
                raise SystemExit(f"missing ckpts for {arm} seed{sd}: {gd5['ckpt'].tolist()}")
            auc = auc_trapz(gd5["ckpt"].values, gd5["reward"].values)
            ep500 = gd5[gd5["ckpt"] == 500].iloc[0].to_dict()
            per_seed.setdefault(arm, {})[int(sd)] = {
                "auc_trapz_100_500": auc,
                "auc_arith_mean_100_500": float(gd5["reward"].mean()),
                "ep500": {k: (float(v) if k not in ("train_seed", "ckpt", "n") else int(v)) for k, v in ep500.items()},
                "curve": {int(r["ckpt"]): float(r["reward"]) for _, r in gd5.iterrows()},
                "ssr_curve": {int(r["ckpt"]): float(r["ssr"]) for _, r in gd5.iterrows()},
                "delay_curve": {int(r["ckpt"]): float(r["delay"]) for _, r in gd5.iterrows()},
            }
    def mean_of(arm, key):
        return float(np.mean([per_seed[arm][sd][key] for sd in sorted(per_seed[arm])]))
    def mean_ep500(arm, metric):
        return float(np.mean([per_seed[arm][sd]["ep500"][metric] for sd in sorted(per_seed[arm])]))

    mean_auc = {a: mean_of(a, "auc_trapz_100_500") for a in ("A", "FDecay", "DeployGate")}
    threshold = mean_auc["FDecay"] + 0.5 * (mean_auc["A"] - mean_auc["FDecay"])
    paired_auc = [per_seed["DeployGate"][sd]["auc_trapz_100_500"] - per_seed["FDecay"][sd]["auc_trapz_100_500"] for sd in (0, 1, 2)]
    n_pos = int(sum(1 for d in paired_auc if d > 0))
    ep500_dg, ep500_f, ep500_a = mean_ep500("DeployGate", "reward"), mean_ep500("FDecay", "reward"), mean_ep500("A", "reward")
    ssr_dg, ssr_f = mean_ep500("DeployGate", "ssr"), mean_ep500("FDecay", "ssr")
    delay_dg, delay_f = mean_ep500("DeployGate", "delay"), mean_ep500("FDecay", "delay")

    # gate simulation budget over ep1..500
    dg_extra = {}
    for sd in (0, 1, 2):
        fs = glob.glob(os.path.join(r"D:\LLM_MAPPO-main\research_v11\runs", f"v81_DeployGate_seed{sd}", "selective_diag_*.csv"))
        if fs:
            d = pd.read_csv(fs[0])
            d500 = d[d["episode"] <= 500]
            dg_extra[int(sd)] = float(d500["extra_sim_steps_cum"].iloc[-1]) if len(d500) else 0.0
    v80_extra = {}
    for sd in (0, 1, 2):
        fs = glob.glob(os.path.join(V80, "train_logs", f"FDecay_seed{sd}", "selective_diag_*.csv"))
        if fs:
            d = pd.read_csv(fs[0])
            d500 = d[d["episode"] <= 500]
            v80_extra[int(sd)] = float(d500["extra_sim_steps_cum"].iloc[-1]) if len(d500) else 0.0
    dg_extra_mean = float(np.mean(list(dg_extra.values()))) if len(dg_extra) == 3 else float("nan")
    v80_extra_mean = float(np.mean(list(v80_extra.values()))) if len(v80_extra) == 3 else float("nan")

    c1 = bool(mean_auc["DeployGate"] >= threshold)
    c2 = bool(n_pos >= 2)
    c3 = bool(ep500_dg > ep500_f)
    c4 = bool((ssr_dg >= ssr_f - 0.05) and (delay_dg <= delay_f + 0.02))
    c5 = bool(np.isfinite(dg_extra_mean) and dg_extra_mean <= v80_extra_mean * 1.01)
    all_pass = bool(c1 and c2 and c3 and c4 and c5)

    out = {
        "prereg": prereg,
        "raw_deploygate_eval": raw_dg_path,
        "per_seed": {a: {str(sd): per_seed[a][sd] for sd in sorted(per_seed[a])} for a in per_seed},
        "summary": {
            "mean_auc_trapz_100_500": mean_auc,
            "auc_gap_A_minus_F": mean_auc["A"] - mean_auc["FDecay"],
            "auc_threshold_half_gap": threshold,
            "paired_auc_DG_minus_F_by_seed": {str(sd): paired_auc[sd] for sd in (0, 1, 2)},
            "paired_auc_DG_minus_F_mean": float(np.mean(paired_auc)),
            "n_seeds_positive_auc": n_pos,
            "mean_ep500_reward": {"A": ep500_a, "FDecay": ep500_f, "DeployGate": ep500_dg},
            "mean_ep500_ssr": {"DeployGate": ssr_dg, "FDecay": ssr_f, "A": mean_ep500("A", "ssr")},
            "mean_ep500_delay": {"DeployGate": delay_dg, "FDecay": delay_f, "A": mean_ep500("A", "delay")},
            "extra_sim_steps_ep1_500": {"DeployGate_by_seed": dg_extra, "FDecay_v80_by_seed": v80_extra,
                                         "DeployGate_mean": dg_extra_mean, "FDecay_mean": v80_extra_mean},
        },
        "criteria_pass": {
            "c1_learning_efficiency_gap_closed": c1,
            "c2_seed_consistency": c2,
            "c3_ep500_mean": c3,
            "c4_no_severe_physical_degradation": c4,
            "c5_no_extra_gate_sim_budget": c5,
        },
        "all_pass": all_pass,
        "decision": "RESUME_TO_2000" if all_pass else "STOP_AT_500",
    }
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(os.path.join(EVAL_DIR, "screen_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    lines = ["# v81 DeployGate ep100–500 工程筛选结果", "",
             f"- DeployGate eval raw: `{raw_dg_path}`",
             f"- 预锁规则: `{PREREG}`", "",
             "| 指标 | A (v80) | FDecay (v80) | DeployGate (v81) |", "|---|---:|---:|---:|",
             f"| ep100–500 greedy AUC (trapezoid, main48, 3-seed mean) | {mean_auc['A']:.2f} | {mean_auc['FDecay']:.2f} | {mean_auc['DeployGate']:.2f} |",
             f"| ep500 greedy reward (3-seed mean) | {ep500_a:.2f} | {ep500_f:.2f} | {ep500_dg:.2f} |",
             f"| ep500 SSR (3-seed mean) | {mean_ep500('A','ssr'):.4f} | {ssr_f:.4f} | {ssr_dg:.4f} |",
             f"| ep500 deadline delay s (3-seed mean) | {mean_ep500('A','delay'):.4f} | {delay_f:.4f} | {delay_dg:.4f} |",
             f"| extra sim steps ep1–500 (mean) | — | {v80_extra_mean:.0f} | {dg_extra_mean:.0f} |", "",
             f"阈值 = FDecay AUC + 0.5*(A−FDecay) = {threshold:.2f}；DeployGate AUC = {mean_auc['DeployGate']:.2f}。",
             f"每 seed 配对 AUC 差 (DeployGate−FDecay): seed0 {paired_auc[0]:+.2f}, seed1 {paired_auc[1]:+.2f}, seed2 {paired_auc[2]:+.2f}（正 {n_pos}/3）。", "",
             "| 条件 | 结果 |", "|---|---|",
             f"| c1 AUC 消除至少一半差距 | {'PASS' if c1 else 'FAIL'} |",
             f"| c2 ≥2/3 seed 配对 AUC 改善 | {'PASS' if c2 else 'FAIL'} |",
             f"| c3 ep500 均值超 FDecay | {'PASS' if c3 else 'FAIL'} |",
             f"| c4 SSR/delay 无严重退化 | {'PASS' if c4 else 'FAIL'} |",
             f"| c5 门控模拟预算不增加 | {'PASS' if c5 else 'FAIL'} |", "",
             f"**决策: {out['decision']}**（all_pass={all_pass}）", ""]
    with open(os.path.join(EVAL_DIR, "screen_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    print("criteria:", out["criteria_pass"], "all_pass=", all_pass, "decision=", out["decision"])


if __name__ == "__main__":
    main()
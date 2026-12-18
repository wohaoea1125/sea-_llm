#!/usr/bin/env python
"""Analyze v81 Stage-2 288-state teacher audit and emit DeployGate decision."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE2 = ROOT / "reports" / "v81_2026-12-18" / "stage2"
RAW = STAGE2 / "stage2_teacher_raw.csv"
OUT_OVERALL = STAGE2 / "stage2_summary_overall.csv"
OUT_SEED = STAGE2 / "stage2_summary_by_seed.csv"
OUT_STAGE = STAGE2 / "stage2_summary_by_stage.csv"
OUT_DECISION = STAGE2 / "stage2_deploygate_decision.json"

PHYS = ["d_ssr_msuts", "d_thr_mbits", "d_efly_j", "d_ecomp_j",
        "d_delay_s", "d_end_backlog_mb", "d_mean_backlog_mb"]


def summarize(d: pd.DataFrame) -> dict:
    n = len(d)
    if n == 0:
        return {"n_states": 0}
    g = d.gate_orig.astype(int).values
    dep = d.deploy_delta_greedy_mean.astype(float).values
    acc = g == 1
    rej = ~acc
    rec = {
        "n_states": int(n),
        "legality_rate_mean": float(d.legality_rate.mean()),
        "internal_conflict_rate_mean": float(d.internal_uid_conflict_rate.mean()),
        "uid_agreement_greedy_mean": float(d.uid_agreement_per_agent_greedy.mean()),
        "exact_joint_match_greedy_mean": float(d.exact_joint_match_greedy.mean()),
        "gate_accept_rate": float(acc.mean()),
        "orig_positive_gate_rate": float(d.orig_positive_gate.mean()),
        "orig_verify_positive_rate": float(d.orig_verify_positive_rate.mean()),
        "deploy_positive_rate": float(d.deploy_gate_positive.mean()),
        "orig_delta_gate_mean": float(d.orig_delta_gate.mean()),
        "orig_verify_mean": float(d.orig_verify_mean.mean()),
        "orig_verify_std_mean": float(d.orig_verify_std.mean()),
        "deploy_delta_mean": float(np.mean(dep)),
        "deploy_delta_median": float(np.median(dep)),
        "deploy_delta_std_mean": float(d.deploy_delta_greedy_std.mean()),
        "n_acc": int(acc.sum()),
        "n_acc_pos": int((acc & (dep > 0)).sum()),
        "n_acc_nonpos": int((acc & (dep <= 0)).sum()),
        "n_rej_pos": int((rej & (dep > 0)).sum()),
        "n_rej_nonpos": int((rej & (dep <= 0)).sum()),
        "p_acc_pos": float((acc & (dep > 0)).mean()),
        "p_acc_nonpos": float((acc & (dep <= 0)).mean()),
        "p_rej_pos": float((rej & (dep > 0)).mean()),
        "p_rej_nonpos": float((rej & (dep <= 0)).mean()),
        "p_pos_given_acc": float((dep[acc] > 0).mean()) if acc.any() else float("nan"),
        "p_nonpos_given_acc": float((dep[acc] <= 0).mean()) if acc.any() else float("nan"),
        "p_pos_given_rej": float((dep[rej] > 0).mean()) if rej.any() else float("nan"),
        "accepted_delta_p10": float(np.percentile(dep[acc], 10)) if acc.any() else float("nan"),
        "accepted_delta_p25": float(np.percentile(dep[acc], 25)) if acc.any() else float("nan"),
        "accepted_delta_min": float(dep[acc].min()) if acc.any() else float("nan"),
        "accepted_neg_rate": float((dep[acc] <= 0).mean()) if acc.any() else float("nan"),
        "accepted_strong_neg_rate_lt_m1": float((dep[acc] < -1.0).mean()) if acc.any() else float("nan"),
        "accepted_strong_neg_rate_lt_m5": float((dep[acc] < -5.0).mean()) if acc.any() else float("nan"),
        "net_gain_original_gate_deploy_metric_mean": float(np.mean(g * dep)),
        "net_gain_deploy_gate_deploy_metric_mean": float(np.mean(np.maximum(dep, 0.0))),
        "net_gain_original_gate_orig_metric_mean": float(
            np.mean(g * d.orig_verify_mean.astype(float).values)),
        "latency_ms_mean": float(d.latency_ms.mean()),
        "api_cost_usd_mean": float(d.api_cost_usd.mean()),
    }
    for c in PHYS:
        if c in d.columns:
            rec[c + "_mean"] = float(d[c].mean())
    # sign mismatch between independent original verification and deploy verification
    om = d.orig_verify_mean.astype(float).values
    nz = (om != 0) & (dep != 0)
    rec["sign_mismatch_rate"] = float(np.mean(np.sign(om[nz]) != np.sign(dep[nz]))) if nz.any() else 0.0
    # H20 subset
    h = d[d.is_h20_subset == 1]
    rec["h20_n"] = int(len(h))
    if len(h):
        hd = h.h20_deploy_delta_greedy.astype(float).values
        rec["h20_deploy_delta_mean"] = float(hd.mean())
        rec["h20_deploy_positive_rate"] = float((hd > 0).mean())
        hd10 = h.deploy_delta_greedy_mean.astype(float).values
        rec["h20_sign_agreement_with_h10"] = float(np.mean(np.sign(hd) == np.sign(hd10)))
    return rec


def main() -> int:
    raw = pd.read_csv(RAW)
    # type / NaN normalization
    raw["gate_orig"] = raw["gate_orig"].astype(int)
    raw["deploy_gate_positive"] = raw["deploy_gate_positive"].astype(int)

    # overall by teacher
    rows = []
    for teacher, d in raw.groupby("teacher"):
        r = {"teacher": teacher, **summarize(d)}
        rows.append(r)
    overall = pd.DataFrame(rows).sort_values("teacher")
    overall.to_csv(OUT_OVERALL, index=False)

    # by train seed and teacher
    rows_seed = []
    for (teacher, sd), d in raw.groupby(["teacher", "train_seed"]):
        rows_seed.append({"teacher": teacher, "train_seed": int(sd), **summarize(d)})
    pd.DataFrame(rows_seed).sort_values(["teacher", "train_seed"]).to_csv(OUT_SEED, index=False)

    # by arm x train seed x ckpt x teacher (long table)
    rows_stage = []
    for (teacher, arm, sd, ck), d in raw.groupby(["teacher", "arm", "train_seed", "ckpt_ep"]):
        rows_stage.append({"teacher": teacher, "arm": arm, "train_seed": int(sd),
                           "ckpt_ep": int(ck), **summarize(d)})
    pd.DataFrame(rows_stage).sort_values(
        ["teacher", "arm", "train_seed", "ckpt_ep"]).to_csv(OUT_STAGE, index=False)

    # DeployGate decision based on the actual training teacher zone_soft.
    z = raw[raw.teacher == "zone_soft"].copy()
    zov = summarize(z)
    seed_rows = []
    for sd, d in z.groupby("train_seed"):
        s = summarize(d)
        seed_rows.append({
            "train_seed": int(sd), "n_states": s["n_states"],
            "gate_accept_rate": s["gate_accept_rate"],
            "p_acc_nonpos": s["p_acc_nonpos"], "p_rej_pos": s["p_rej_pos"],
            "net_gain_original_gate": s["net_gain_original_gate_deploy_metric_mean"],
            "net_gain_deploy_gate": s["net_gain_deploy_gate_deploy_metric_mean"],
            "net_gain_difference": s["net_gain_deploy_gate_deploy_metric_mean"] -
                                    s["net_gain_original_gate_deploy_metric_mean"],
            "deploy_delta_mean": s["deploy_delta_mean"],
            "orig_delta_mean": s["orig_delta_gate_mean"],
            "sign_mismatch_rate": s["sign_mismatch_rate"],
        })
    n_seed_improved = sum(1 for x in seed_rows if x["net_gain_difference"] > 0.0)
    inconsistency = bool((zov["p_acc_nonpos"] >= 0.05) or (zov["sign_mismatch_rate"] > 0.10))
    deploygate_supported = bool(inconsistency and n_seed_improved >= 2)
    decision = {
        "teacher_for_decision": "zone_soft",
        "pre_locked_rule": {
            "inconsistency_exist": "p_acc_nonpos >= 0.05 OR sign_mismatch_rate > 0.10",
            "higher_net_benefit_by_deploy_gate": "net_gain_deploy_gate > net_gain_original_gate",
            "seed_consistency": "at least 2/3 training seeds with positive net gain difference",
        },
        "zone_soft_overall": zov,
        "zone_soft_by_train_seed": seed_rows,
        "n_seeds_improved": int(n_seed_improved),
        "inconsistency_exist": inconsistency,
        "seed_consistency_met": bool(n_seed_improved >= 2),
        "deploygate_supported_for_training": deploygate_supported,
    }
    OUT_DECISION.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary
    cols = ["teacher", "n_states", "gate_accept_rate", "p_acc_pos", "p_acc_nonpos",
            "p_rej_pos", "deploy_delta_mean", "net_gain_original_gate_deploy_metric_mean",
            "net_gain_deploy_gate_deploy_metric_mean", "sign_mismatch_rate"]
    print("[v81-stage2-analysis] overall")
    print(overall[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("[v81-stage2-analysis] zone_soft by seed")
    print(pd.DataFrame(seed_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("[v81-stage2-analysis] decision:", deploygate_supported,
          "inconsistency=", inconsistency, "n_seed_improved=", n_seed_improved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
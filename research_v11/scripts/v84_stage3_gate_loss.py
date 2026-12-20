#!/usr/bin/env python
"""v84 Stage 3: DeployGate advantage-loss decomposition (dev + confirmation)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
OUT = ROOT / "reports" / "v84_2026-12-20" / "stage3_gate"
OUT.mkdir(parents=True, exist_ok=True)
TEACHERS = ["t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"]


def jammer_map(dev: bool):
    if dev:
        rows = [json.loads(l) for l in (ROOT / "reports" / "v81_2026-12-18" / "llm_prep" / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rows = [json.loads(l) for l in (LIVE / "confirm" / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {}
    for st in rows:
        o = st["llm_observation"]
        out[int(st["state_idx"])] = {"jammer_power_ratio": float(o["jammer"]["power_ratio"]),
                                     "steps_left": int(o["steps_left"])}
    return out


def analyze(dataset, gate_path, raw_path):
    gate = pd.read_csv(gate_path)
    raw = pd.read_csv(raw_path)
    jm = jammer_map(dataset == "dev")
    gate["jammer_power_ratio"] = gate.state_idx.map(lambda s: jm[int(s)]["jammer_power_ratio"])
    raw = raw[raw.teacher.isin(TEACHERS)].copy()
    merged = gate[gate.teacher.isin(TEACHERS)].merge(
        raw[["state_idx", "teacher", "uid_agreement_per_agent_greedy", "exact_joint_match_greedy",
             "d_ssr_msuts", "d_thr_mbits", "d_delay_s", "d_ecomp_j", "d_end_backlog_mb"]],
        on=["state_idx", "teacher"], how="left")
    merged["gate_estimate"] = merged["deploy_gate_delta_h10"]
    merged["verify"] = merged["verification_mean_delta"]
    merged["gate_error"] = merged["gate_estimate"] - merged["verify"]
    merged["abs_gate_error"] = merged["gate_error"].abs()
    merged["uid_changed_agents"] = (1.0 - merged["uid_agreement_per_agent_greedy"]) * 4.0
    merged["ssr_positive"] = (merged["d_ssr_msuts"] > 0).astype(int)
    merged.to_csv(OUT / f"{dataset}_gate_rows_merged.csv", index=False)

    rows = []
    n = len(merged) / max(merged.teacher.nunique(), 1)
    for t in TEACHERS:
        g = merged[merged.teacher == t]
        if not len(g):
            continue
        rej = g[g.deploy_gate_bit == 0]
        acc = g[g.deploy_gate_bit == 1]
        neg = g[g.verify < 0]
        pos = g[g.verify > 0]
        fa = g[(g.deploy_gate_bit == 1) & (g.verify < 0)]
        fr = g[(g.deploy_gate_bit == 0) & (g.verify > 0)]
        opp_loss = float(fr.verify.sum() / len(g))
        avoided = float((-fa.verify).sum() / len(g)) if len(fa) else 0.0
        # avoided loss over all rejected negatives (including true negatives)
        avoided_all = float((-rej[rej.verify < 0].verify).sum() / len(g))
        # note: by construction net = raw_mean - opp_loss + avoided_all; verify numerically
        raw_mean = float(g.verify.mean()); net = float(g.net_deploy_gate.mean())
        check = raw_mean - opp_loss + avoided_all
        rows.append({
            "dataset": dataset, "teacher": t, "n": len(g),
            "verify_mean_raw": raw_mean, "net_deploy_gate": net,
            "identity_check": check, "identity_residual": check - net,
            "gate_accept_rate": float(g.deploy_gate_bit.mean()),
            "false_accept_rate": float(fa.shape[0] / len(g)), "false_reject_rate": float(fr.shape[0] / len(g)),
            "false_accept_loss_per_request": float((-fa.verify).sum() / len(g)),
            "false_reject_opportunity_per_request": opp_loss,
            "avoided_negative_loss_per_request": avoided_all,
            "accepted_mean": float(acc.verify.mean()) if len(acc) else np.nan,
            "accepted_negative_rate": float((acc.verify < 0).mean()) if len(acc) else np.nan,
            "gate_mae": float(g.abs_gate_error.mean()), "gate_bias": float(g.gate_error.mean()),
            "gate_corr_verify": float(np.corrcoef(g.gate_estimate, g.verify)[0, 1]) if g.verify.std() > 0 else np.nan,
            "frac_gate_ssr_positive_states": float(g[g.ssr_positive == 1].deploy_gate_bit.mean()) if (g.ssr_positive == 1).any() else np.nan,
            "frac_gate_ssr_negative_states": float(g[g.ssr_positive == 0].deploy_gate_bit.mean()) if (g.ssr_positive == 0).any() else np.nan,
            "net_gate_when_ssr_pos": float(g[g.ssr_positive == 1].net_deploy_gate.mean()) if (g.ssr_positive == 1).any() else np.nan,
            "net_gate_when_ssr_neg": float(g[g.ssr_positive == 0].net_deploy_gate.mean()) if (g.ssr_positive == 0).any() else np.nan,
            "false_accept_loss_ssr_pos": float(g[(g.ssr_positive == 1) & (g.deploy_gate_bit == 1) & (g.verify < 0)].verify.sum()),
            "false_accept_loss_ssr_neg": float(g[(g.ssr_positive == 0) & (g.deploy_gate_bit == 1) & (g.verify < 0)].verify.sum()),
            "corr_abs_gate_error_uid_changed": float(np.corrcoef(g.abs_gate_error, g.uid_changed_agents)[0, 1]) if g.uid_changed_agents.std() > 0 else np.nan,
            "corr_abs_gate_error_jammer_power": float(np.corrcoef(g.abs_gate_error, g.jammer_power_ratio)[0, 1]) if g.jammer_power_ratio.std() > 0 else np.nan,
            "corr_abs_gate_error_abs_dssr": float(np.corrcoef(g.abs_gate_error, g.d_ssr_msuts.abs())[0, 1]) if g.d_ssr_msuts.abs().std() > 0 else np.nan,
            "corr_abs_gate_error_abs_dthr": float(np.corrcoef(g.abs_gate_error, g.d_thr_mbits.abs())[0, 1]) if g.d_thr_mbits.abs().std() > 0 else np.nan,
            "corr_gate_error_dssr": float(np.corrcoef(g.gate_error, g.d_ssr_msuts)[0, 1]) if g.d_ssr_msuts.std() > 0 else np.nan,
            "corr_gate_error_ddelay": float(np.corrcoef(g.gate_error, g.d_delay_s)[0, 1]) if g.d_delay_s.std() > 0 else np.nan,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{dataset}_gate_loss_summary.csv", index=False)
    print(df.round(3).to_string(index=False))
    return df


def main() -> int:
    d1 = analyze("confirm", LIVE / "confirm" / "confirm_gate72.csv", LIVE / "confirm" / "confirm_cand_raw72.csv")
    d2 = analyze("dev", LIVE / "combined_all9" / "gate72_all9_with_static.csv",
                 LIVE / "combined_all9" / "cand_raw72_all9_with_static.csv")
    # T8 vs T6 decomposition on both
    out = {}
    for ds, df in [("confirm", d1), ("dev", d2)]:
        x = df.set_index("teacher")
        out[ds] = {
            "raw_diff_t8_minus_t6": float(x.loc["t8_llm_score", "verify_mean_raw"] - x.loc["t6_human_score", "verify_mean_raw"]),
            "gate_diff_t8_minus_t6": float(x.loc["t8_llm_score", "net_deploy_gate"] - x.loc["t6_human_score", "net_deploy_gate"]),
            "opportunity_loss_diff_t8_minus_t6": float(x.loc["t8_llm_score", "false_reject_opportunity_per_request"] - x.loc["t6_human_score", "false_reject_opportunity_per_request"]),
            "avoided_loss_diff_t8_minus_t6": float(x.loc["t8_llm_score", "avoided_negative_loss_per_request"] - x.loc["t6_human_score", "avoided_negative_loss_per_request"]),
            "false_accept_loss_diff_t8_minus_t6": float(x.loc["t8_llm_score", "false_accept_loss_per_request"] - x.loc["t6_human_score", "false_accept_loss_per_request"]),
            "gate_mae_t8": float(x.loc["t8_llm_score", "gate_mae"]), "gate_mae_t6": float(x.loc["t6_human_score", "gate_mae"]),
        }
    (OUT / "t8_vs_t6_gate_decomposition.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
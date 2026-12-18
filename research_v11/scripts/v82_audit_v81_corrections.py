#!/usr/bin/env python
"""v82 Task 2: recompute v81 audit-correction checks from raw CSV and write tables."""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R81 = ROOT / "reports" / "v81_2026-12-18"
OUT = ROOT / "reports" / "v82_2026-12-18" / "v81_corrections"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    # ---- stage 1 consistency ----
    s1 = pd.read_csv(R81 / "stage1" / "stage1_actionhead_raw.csv")
    s1s = pd.read_csv(R81 / "stage1" / "stage1_actionhead_summary.csv")
    stage1 = {
        "raw_rows": int(len(s1)),
        "summary_rows": int(len(s1s)),
        "arms": sorted(s1["arm"].unique().tolist()),
        "train_seeds": sorted(s1["train_seed"].unique().astype(int).tolist()),
        "ckpts": sorted(s1["ckpt"].unique().astype(int).tolist()),
        "scenes": sorted(s1["reset_seed"].unique().astype(int).tolist()),
        "modes": sorted(s1["mode"].unique().tolist()),
        "expected_rows": int(2 * 3 * len(s1["ckpt"].unique()) * len(s1["mode"].unique()) * len(s1["reset_seed"].unique())),
    }
    x = s1[s1.ckpt == 2000]
    g = x.groupby(["arm", "mode"]).reward.mean().unstack("mode")
    drops = {
        "UE_randomization_holding_continuous_det__greedy_minus_mixed": {
            "A": float(g.loc["A", "greedy"] - g.loc["A", "mixed"]),
            "FDecay": float(g.loc["FDecay", "greedy"] - g.loc["FDecay", "mixed"]),
        },
        "continuous_randomization_holding_UE_greedy__greedy_minus_greedy_contstoch": {
            "A": float(g.loc["A", "greedy"] - g.loc["A", "greedy_contstoch"]),
            "FDecay": float(g.loc["FDecay", "greedy"] - g.loc["FDecay", "greedy_contstoch"]),
        },
        "joint_randomization__greedy_minus_stochastic": {
            "A": float(g.loc["A", "greedy"] - g.loc["A", "stochastic"]),
            "FDecay": float(g.loc["FDecay", "greedy"] - g.loc["FDecay", "stochastic"]),
        },
    }
    stage1["ep2000_action_head_drops"] = drops

    # ---- stage 2 confusion / definitions / selection bias ----
    raw = pd.read_csv(R81 / "stage2" / "stage2_teacher_raw.csv")
    z = raw[raw.teacher == "zone_soft"].copy()
    gate = z.gate_orig.astype(int).values
    dep_mean = z.deploy_delta_greedy_mean.astype(float).values
    om = z.orig_verify_mean.astype(float).values
    acc = gate == 1
    D = np.vstack([np.fromstring(s, sep=";") for s in z.deploy_greedy_deltas])
    D = D / D.mean(1, keepdims=True) * dep_mean[:, None] if not np.allclose(D.mean(1), dep_mean) else D
    tp = int(((gate == 1) & (dep_mean > 0)).sum())
    tn = int(((gate == 0) & (dep_mean <= 0)).sum())
    fp = int(((gate == 1) & (dep_mean <= 0)).sum())
    fn = int(((gate == 0) & (dep_mean > 0)).sum())
    binary_mismatch = (acc != (dep_mean > 0))
    sign_mismatch = np.sign(om) != np.sign(dep_mean)
    folds = []
    for k in range(3):
        other = np.delete(D, k, axis=1).mean(1)
        a = D[:, k] > 0
        folds.append({"fold": k, "accept_rate": float(a.mean()),
                      "net_gain_deploy_metric": float(np.mean(a * other))})
    orig_net = float(np.mean(gate * dep_mean))
    fold_net_mean = float(np.mean([f["net_gain_deploy_metric"] for f in folds]))
    insample_oracle = float(np.mean(np.maximum(dep_mean, 0.0)))
    per_seed = []
    for sd in (0, 1, 2):
        q = z[z.train_seed == sd]
        gg = q.gate_orig.astype(int).values
        dd = q.deploy_delta_greedy_mean.astype(float).values
        DD = np.vstack([np.fromstring(s, sep=";") for s in q.deploy_greedy_deltas])
        if not np.allclose(DD.mean(1), dd):
            DD = DD / DD.mean(1, keepdims=True) * dd[:, None]
        f_net = []
        for k in range(3):
            a = DD[:, k] > 0; other = np.delete(DD, k, axis=1).mean(1)
            f_net.append(float(np.mean(a * other)))
        per_seed.append({
            "train_seed": int(sd),
            "original_gate_net_gain": float(np.mean(gg * dd)),
            "deploygate_1pair_honest_net_gain_fold_mean": float(np.mean(f_net)),
            "deploygate_oracle_insample_net_gain": float(np.mean(np.maximum(dd, 0.0))),
            "original_gate_accept_rate": float((gg == 1).mean()),
            "deploygate_insample_accept_rate": float((dd > 0).mean()),
            "p_acc_nonpos": float(((gg == 1) & (dd <= 0)).mean()),
            "p_rej_pos": float(((gg == 0) & (dd > 0)).mean()),
        })
    h20 = z[z.is_h20_subset == 1]
    h20_summary = {
        "n_states": int(len(h20)),
        "h10_deploy_delta_mean": float(h20.deploy_delta_greedy_mean.mean()),
        "h10_positive_rate": float((h20.deploy_delta_greedy_mean > 0).mean()),
        "h20_deploy_delta_mean": float(h20.h20_deploy_delta_greedy.mean()),
        "h20_positive_rate": float((h20.h20_deploy_delta_greedy > 0).mean()),
        "sign_agreement": float((np.sign(h20.h20_deploy_delta_greedy) == np.sign(h20.deploy_delta_greedy_mean)).mean()),
        "pearson_corr": float(h20.h20_deploy_delta_greedy.corr(h20.deploy_delta_greedy_mean)),
        "h20_minus_h10_mean": float((h20.h20_deploy_delta_greedy - h20.deploy_delta_greedy_mean).mean()),
        "h20_minus_h10_std": float((h20.h20_deploy_delta_greedy - h20.deploy_delta_greedy_mean).std(ddof=1)),
        "note": "v81 H20 used an independent stream (h20_seed=860000+...) and compares against H10 3-stream mean, so horizon and random-stream effects are confounded; v82 matched-stream H10/H20 rerun separates them."
    }
    stage2 = {
        "binary_confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "N": int(len(z)),
                             "binary_mismatch_rate": float(binary_mismatch.mean()),
                             "binary_mismatch_count": int(binary_mismatch.sum()),
                             "correct_binary_rate": float((~binary_mismatch).mean())},
        "strict_sign_mismatch": {"count": int(sign_mismatch.sum()), "rate": float(sign_mismatch.mean()),
                                 "n_nonzero": int(((om != 0) & (dep_mean != 0)).sum())},
        "definitions": {
            "original_gate_net_gain": "mean(gate_orig_bit * deploy_delta_greedy_mean); gate bit from independent original-protocol gate stream, deploy return evaluated on 3 independent deploy CRN pairs",
            "deploygate_oracle_net_gain": "mean(max(deploy_delta_greedy_mean, 0)); uses the SAME 3 deploy review pairs to decide accept and to evaluate -> in-sample oracle with selection bias",
            "deploygate_realizable_1pair_net_gain_fold_mean": "for each fold k in 0..2: accept iff delta_k>0, evaluate as mean of the other 2 deploy pairs; averaged over 3 folds -> honest estimate of a single-pair DeployGate",
        },
        "net_gains": {"original_gate": orig_net, "deploygate_1pair_honest_fold_mean": fold_net_mean,
                      "deploygate_oracle_insample": insample_oracle,
                      "oracle_minus_honest": insample_oracle - fold_net_mean,
                      "honest_minus_original": fold_net_mean - orig_net},
        "fold_details": folds,
        "per_seed": per_seed,
        "h20_v81_confounded": h20_summary,
    }

    # ---- DeployGate ep500 physical + reward components + UE local grad ----
    dg = pd.read_csv(R81 / "deploygate_eval" / "raw_eval_main_greedy_screen.csv")
    v80 = pd.read_csv(ROOT / "reports" / "v80_2026-12-17" / "stage_eval" / "raw_eval_main_greedy.csv")
    cols = ["reward", "ssr", "thr", "delay", "sim", "efly", "ecomp", "end_backlog", "compl", "soj",
            "jain", "p95_user_wait_steps", "mean_user_wait_steps", "max_unserved_steps", "user_ssr_mean",
            "unserved_frac", "low_served_frac"]
    phys_rows = []
    for arm, df in [("A", v80[v80.arm == "A"]), ("FDecay", v80[v80.arm == "FDecay"]),
                    ("DeployGate", dg)]:
        x = df[df.ckpt == 500]
        for sd, g in x.groupby("train_seed"):
            r = {"arm": arm, "train_seed": int(sd)}
            r.update({c: float(g[c].mean()) for c in cols if c in g.columns})
            phys_rows.append(r)
    phys = pd.DataFrame(phys_rows)
    phys_mean = phys.groupby("arm")[cols].mean().reindex(["A", "FDecay", "DeployGate"])
    phys_mean.to_csv(OUT / "deploygate_ep500_physical_eval_mean.csv")
    phys.to_csv(OUT / "deploygate_ep500_physical_eval_by_seed.csv", index=False)

    comp = ["avg_delay_reward", "avg_throughput_reward", "avg_semantic_penalty", "avg_security_reward",
            "avg_processed_reward", "avg_semantic_floor_penalty"]
    comp_rows = []
    for arm in ("A", "FDecay", "DeployGate"):
        for sd in (0, 1, 2):
            fs = glob.glob(str(ROOT / "runs" / f"v81_DeployGate_seed{sd}" / "MAPPO_DDQN_*.csv")) if arm == "DeployGate" else \
                glob.glob(str(ROOT / "reports" / "v80_2026-12-17" / "train_logs" / f"{arm}_seed{sd}" / "MAPPO_DDQN_*.csv"))
            d = pd.read_csv(fs[0])
            x = d[(d.episode >= 451) & (d.episode <= 500)]
            r = {"arm": arm, "train_seed": sd}
            for k, name in [("uav_episode_reward", "train_reward"), ("avg_ssr_msuts_per_s", "train_ssr"),
                            ("avg_episode_delay", "train_delay"), ("total_episode_throughput_mbits", "train_thr"),
                            ("episode_task_completion_fraction", "train_compl"), ("end_backlog_mbits", "train_end_backlog"),
                            ("total_flight_energy_joules", "train_efly"), ("total_compute_energy_joules", "train_ecomp")]:
                if k in d.columns:
                    r[name] = float(x[k].mean())
            for c in comp:
                if c in d.columns:
                    r[c] = float(x[c].mean())
            comp_rows.append(r)
    compdf = pd.DataFrame(comp_rows)
    compmean = compdf.groupby("arm").mean(numeric_only=True).reindex(["A", "FDecay", "DeployGate"])
    compmean.to_csv(OUT / "deploygate_ep500_train_components_ep451_500_mean.csv")

    # UE local gradient ratio
    def ue_stats(path):
        g = pd.read_csv(path)
        g["ue_local_ratio"] = g["gn_sel_ue_enc"] / (g["gn_ppo_ue_enc"] + 1e-12)
        g["ue_local_cos"] = g["cosine"] * g["gn_ppo"] / (g["gn_ppo_ue_enc"] + 1e-12)
        out = {}
        for lo, hi, name in [(1, 200, "ep1_200"), (201, 500, "ep201_500"), (1, 500, "ep1_500")]:
            x = g[(g.episode >= lo) & (g.episode <= hi)]
            out[name] = {"ue_local_ratio": float(x.ue_local_ratio.mean()),
                         "ue_local_cos": float(x.ue_local_cos.mean()),
                         "gn_sel_ue_enc": float(x.gn_sel_ue_enc.mean()),
                         "gn_ppo_ue_enc": float(x.gn_ppo_ue_enc.mean()),
                         "beta_kl": float(x.beta_kl.mean())}
        return out
    grad_rows = []
    for arm in ("FDecay", "DeployGate"):
        for sd in (0, 1, 2):
            p = ROOT / "runs" / f"v80_FDecay_seed{sd}" / "grad_diag_long.csv" if arm == "FDecay" else \
                ROOT / "runs" / f"v81_DeployGate_seed{sd}" / "grad_diag_long.csv"
            st = ue_stats(p)
            for win in ("ep1_200", "ep201_500", "ep1_500"):
                grad_rows.append({"arm": arm, "train_seed": sd, "window": win, **st[win]})
    graddf = pd.DataFrame(grad_rows)
    graddf.to_csv(OUT / "deploygate_ue_grad_by_seed.csv", index=False)
    gradmean = graddf.groupby(["arm", "window"])[["ue_local_ratio", "ue_local_cos", "gn_sel_ue_enc", "gn_ppo_ue_enc", "beta_kl"]].mean()
    gradmean.to_csv(OUT / "deploygate_ue_grad_mean.csv")

    out = {"stage1": stage1, "stage2": stage2,
           "deploygate_ep500_physical_mean": phys_mean.round(4).to_dict(),
           "deploygate_ep500_train_components_mean": compmean.round(4).to_dict(),
           "deploygate_ue_grad_mean": gradmean.reset_index().round(5).to_dict(orient="records")}
    (OUT / "v81_correction_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"stage1": {k: stage1[k] for k in ["raw_rows", "summary_rows", "ckpts", "scenes", "modes", "expected_rows", "ep2000_action_head_drops"]},
                      "stage2": stage2["binary_confusion"], "sign": stage2["strict_sign_mismatch"],
                      "net_gains": stage2["net_gains"]}, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
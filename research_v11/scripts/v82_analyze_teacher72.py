#!/usr/bin/env python
"""v82: cluster-bootstrap and summary stats for the 72-state teacher benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports" / "v82_2026-12-18" / "teacher72"
rng = np.random.default_rng(20261218)


def cluster_boot(df, col, cluster_cols=("arm", "train_seed", "ckpt_ep"), n_boot=4000):
    df = df.copy()
    df["_cl"] = df[list(cluster_cols)].astype(str).agg("|".join, axis=1)
    agg = df.groupby("_cl")[col].agg(["sum", "count"]).reset_index()
    sums = agg["sum"].to_numpy(float)
    cnts = agg["count"].to_numpy(float)
    k = len(agg)
    idx = rng.integers(0, k, size=(n_boot, k))
    bs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"mean": float(df[col].mean()), "ci95_low": float(np.percentile(bs, 2.5)),
            "ci95_high": float(np.percentile(bs, 97.5)), "n_clusters": int(k)}


def main() -> int:
    raw = pd.read_csv(OUT / "cand_raw72.csv")
    g = pd.read_csv(OUT / "gate72.csv")
    out = {}

    piv = raw.pivot_table(index="state_idx", columns="teacher", values="delta_g_mean")
    for t in ["zone_soft", "heuristic", "random_legal", "mappo_sampled"]:
        for b in ["heuristic", "random_legal", "mappo_sampled"]:
            if t == b:
                continue
            d = (piv[t] - piv[b]).rename("diff").reset_index()
            meta = raw[raw.teacher == t][["state_idx", "arm", "train_seed", "ckpt_ep"]]
            d = d.merge(meta, on="state_idx")
            out[f"raw_paired_{t}_minus_{b}"] = cluster_boot(d, "diff")

    for t in ["zone_soft", "heuristic", "random_legal", "mappo_sampled"]:
        for col in ["net_original_gate", "net_deploy_gate", "net_oracle",
                    "net_deploy_gate_h20_gate"]:
            d = g[g.teacher == t]
            out[f"{t}_{col}"] = cluster_boot(d, col)
        d = g[g.teacher == t].copy()
        d["gate_minus_orig"] = d["net_deploy_gate"] - d["net_original_gate"]
        out[f"{t}_deploy_minus_orig_gate"] = cluster_boot(d, "gate_minus_orig")

    # H20 paired stream differences (state-level mean of paired stream deltas)
    for t, d in raw.groupby("teacher"):
        if t == "mappo_greedy":
            continue
        out[f"{t}_h20_minus_h10"] = cluster_boot(d, "h20_minus_h10_mean")
        out[f"{t}_h10_stream_sd"] = cluster_boot(d, "h10_within_state_stream_sd")
        out[f"{t}_h20_stream_sd"] = cluster_boot(d, "h20_within_state_stream_sd")

    # stage/ckpt table
    stage = raw.groupby(["ckpt_ep", "teacher"]).agg(
        mean_delta_g=("delta_g_mean", "mean"),
        positive_state_rate=("positive_mean_rate", "mean"),
        stream_sd=("h10_within_state_stream_sd", "mean")).reset_index()
    stage.to_csv(OUT / "summary_raw_by_ckpt.csv", index=False)
    gp = g.groupby(["ckpt_ep", "teacher"]).agg(
        orig_accept=("orig_gate_bit", "mean"), deploy_accept=("deploy_gate_bit", "mean"),
        net_orig=("net_original_gate", "mean"), net_deploy=("net_deploy_gate", "mean"),
        net_oracle=("net_oracle", "mean")).reset_index()
    gp.to_csv(OUT / "summary_gate_by_ckpt.csv", index=False)

    (OUT / "stats_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# v82 72-state teacher benchmark — cluster bootstrap (4000 resamples over 18 strata)\n"]
    for k, v in out.items():
        lines.append(f"- {k}: mean={v['mean']:.3f}, 95% CI [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]")
    (OUT / "stats_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
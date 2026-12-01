"""Audit whether the current physical model has a usable SSR attack signal."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIELDS = [
    "phi_b_msuts_per_s", "phi_e_msuts_per_s", "ssr_msuts_per_s",
    "phi_b_nojam_msuts_per_s", "phi_e_nojam_msuts_per_s",
    "ssr_nojam_msuts_per_s", "jammer_delta_phi_b_msuts_per_s",
    "jammer_delta_ssr_msuts_per_s", "chi_e", "similarity",
    "sinr_b_db", "sinr_e_db", "sinr_b_nojam_db", "sinr_e_nojam_db",
    "jammer_loss_db", "jsr_b_db", "inr_b_db",
]


def load_target(run_dir: Path) -> pd.DataFrame:
    path = next(run_dir.glob("link_diag*.csv"))
    frame = pd.read_csv(path)
    frame = frame[frame["is_target_channel"].astype(float) > 0.5].copy()
    for col in FIELDS:
        if col not in frame:
            frame[col] = np.nan
    return frame


def summarize(frame: pd.DataFrame) -> dict:
    out = {"target_links": int(len(frame))}
    for col in FIELDS:
        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(vals):
            out[col] = {"mean": float(vals.mean()), "median": float(vals.median()),
                        "p05": float(vals.quantile(.05)), "p95": float(vals.quantile(.95))}
    dphi = frame["jammer_delta_phi_b_msuts_per_s"].to_numpy(float)
    dssr = frame["jammer_delta_ssr_msuts_per_s"].to_numpy(float)
    dphi = np.nan_to_num(dphi, nan=0.0); dssr = np.nan_to_num(dssr, nan=0.0)
    out["fractions"] = {
        "dssr_positive": float(np.mean(dssr > 0.0)),
        "dssr_negative": float(np.mean(dssr < 0.0)),
        "bob_degraded": float(np.mean(dphi > 0.0)),
        "useful_joint_attack": float(np.mean((dphi > 0.0) & (dssr > 0.0))),
        "eve_drop_exceeds_bob_drop": float(np.mean(
            (frame["phi_e_nojam_msuts_per_s"] - frame["phi_e_msuts_per_s"]).to_numpy(float)
            > dphi)),
        "chi_e_ge_095": float(np.mean(frame["chi_e"].to_numpy(float) >= .95)),
        "chi_e_ge_098": float(np.mean(frame["chi_e"].to_numpy(float) >= .98)),
        "bob_nojam_snr_ge_20db": float(np.mean(frame["sinr_b_nojam_db"].to_numpy(float) >= 20.0)),
        "eve_nojam_snr_ge_20db": float(np.mean(frame["sinr_e_nojam_db"].to_numpy(float) >= 20.0)),
    }
    # A positive dSSR requires the Bob semantic-rate loss to exceed the Eve loss.
    bob_loss = frame["phi_b_nojam_msuts_per_s"] - frame["phi_b_msuts_per_s"]
    eve_loss = frame["phi_e_nojam_msuts_per_s"] - frame["phi_e_msuts_per_s"]
    out["loss_balance"] = {
        "bob_loss_mean": float(bob_loss.mean()),
        "eve_loss_mean": float(eve_loss.mean()),
        "bob_minus_eve_loss_mean": float((bob_loss - eve_loss).mean()),
        "corr_bob_minus_eve_with_dssr": float(np.corrcoef(
            np.nan_to_num(bob_loss - eve_loss), dssr)[0, 1]),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL=run_dir; link_diag CSV is read from each directory")
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    runs = {}
    for item in args.run:
        label, sep, raw = item.partition("=")
        if not sep or not label or not raw:
            ap.error(f"Invalid --run: {item}")
        runs[label] = Path(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = {label: load_target(path) for label, path in runs.items()}
    summary = {label: summarize(frame) for label, frame in frames.items()}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for label, frame in frames.items():
        axes[0, 0].hist(frame["jammer_delta_ssr_msuts_per_s"], bins=50, alpha=.45, label=label)
        axes[0, 1].scatter(frame["jammer_delta_phi_b_msuts_per_s"],
                            frame["jammer_delta_ssr_msuts_per_s"], s=3, alpha=.15, label=label)
        axes[0, 2].hist(frame["chi_e"], bins=40, alpha=.45, label=label)
        axes[1, 0].scatter(frame["sinr_e_nojam_db"], frame["chi_e"], s=3, alpha=.15, label=label)
        bob_loss = frame["phi_b_nojam_msuts_per_s"] - frame["phi_b_msuts_per_s"]
        eve_loss = frame["phi_e_nojam_msuts_per_s"] - frame["phi_e_msuts_per_s"]
        axes[1, 1].scatter(bob_loss, eve_loss, s=3, alpha=.15, label=label)
        axes[1, 2].scatter(frame["jammer_loss_db"], frame["jammer_delta_ssr_msuts_per_s"], s=3, alpha=.15, label=label)
    titles = ["ΔSSR 分布（正值才有效）", "Bob退化 vs ΔSSR", "Eve语义相似度分布",
              "Eve无干扰SNR vs 相似度", "Bob损失 vs Eve损失", "Bob链路损失(dB) vs ΔSSR"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title); ax.grid(alpha=.25); ax.legend(fontsize=8)
    axes[0, 1].axhline(0, color="black", linewidth=.8); axes[1, 1].plot([0, 3], [0, 3], "k--", linewidth=.8)
    plot_path = args.output_dir / "ssr_physics_audit.png"
    fig.savefig(plot_path, dpi=180); plt.close(fig)
    output = {"runs": {k: str(v.resolve()) for k, v in runs.items()}, "summary": summary,
              "plot": str(plot_path.resolve())}
    out_path = args.output_dir / "ssr_physics_audit.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

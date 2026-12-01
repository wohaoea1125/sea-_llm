"""Compare controlled SSR-weight calibration runs and save reproducible outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = {
    "uav_episode_reward": "UAV episode reward",
    "avg_ssr_msuts_per_s": "SSR (Msuts/s)",
    "avg_episode_delay": "Mean delay (s)",
    "avg_task_completion_ratio": "Task completion ratio",
    "avg_episode_similarity": "Semantic similarity",
    "avg_semantic_k": "Mean semantic k",
}

SUMMARY_FIELDS = list(METRICS) + [
    "total_episode_throughput_mbits",
    "avg_processed_task_mbits",
    "avg_offload_ratio",
    "avg_served_ratio",
    "avg_small_task_ratio",
    "avg_security_reward",
    "avg_throughput_reward",
    "avg_semantic_penalty",
]


def latest(run_dir: Path, pattern: str) -> Path:
    files = list(run_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} in {run_dir}")
    return max(files, key=lambda path: path.stat().st_mtime)


def means(frame: pd.DataFrame, fields: list[str]) -> dict[str, float]:
    return {
        field: float(pd.to_numeric(frame[field], errors="coerce").mean())
        for field in fields if field in frame
    }


def summarize(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    episode = pd.read_csv(latest(run_dir, "MAPPO*.csv"))
    diag = pd.read_csv(latest(run_dir, "diag*.csv"))
    first50, last50, last100 = episode.head(50), episode.tail(50), episode.tail(100)
    summary = {
        "run_dir": str(run_dir.resolve()),
        "episodes": int(len(episode)),
        "first50_mean": means(first50, SUMMARY_FIELDS),
        "last50_mean": means(last50, SUMMARY_FIELDS),
        "last100_mean": means(last100, SUMMARY_FIELDS),
        "last100_slope_per_episode": {},
        "last100_quantiles": {},
        "ppo_first20_mean": means(diag.head(20), list(diag.columns)),
        "ppo_last20_mean": means(diag.tail(20), list(diag.columns)),
    }
    x = np.arange(len(last100), dtype=float)
    for field in SUMMARY_FIELDS:
        if field not in last100:
            continue
        values = pd.to_numeric(last100[field], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() >= 2:
            summary["last100_slope_per_episode"][field] = float(
                np.polyfit(x[finite], values[finite], 1)[0]
            )
            summary["last100_quantiles"][field] = {
                "p05": float(np.nanquantile(values, 0.05)),
                "p50": float(np.nanquantile(values, 0.50)),
                "p95": float(np.nanquantile(values, 0.95)),
            }
    return episode, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run", action="append", required=True,
        help="LABEL=RUN_DIR; repeat for every calibration arm",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict] = {}
    for item in args.run:
        label, separator, raw_dir = item.partition("=")
        if not separator or not label or not raw_dir:
            parser.error(f"Invalid --run value: {item!r}")
        frame, summary = summarize(Path(raw_dir))
        frames[label] = frame
        summaries[label] = summary

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for axis, (field, title) in zip(axes.flat, METRICS.items()):
        for label, frame in frames.items():
            values = pd.to_numeric(frame[field], errors="coerce")
            axis.plot(
                frame["episode"], values.rolling(args.window, min_periods=1).mean(),
                label=label, linewidth=1.8,
            )
        axis.set_title(f"{title} (rolling {args.window})")
        axis.set_xlabel("Episode")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    curves = args.output_dir / "ssr_calibration_curves.png"
    fig.savefig(curves, dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for label, summary in summaries.items():
        final = summary["last100_mean"]
        axis.scatter(
            final["avg_episode_delay"], final["avg_ssr_msuts_per_s"], s=90,
            label=label,
        )
        axis.annotate(
            f"{label}\ncomp={final['avg_task_completion_ratio']:.3f}\n"
            f"sim={final['avg_episode_similarity']:.3f}",
            (final["avg_episode_delay"], final["avg_ssr_msuts_per_s"]),
            xytext=(6, 6), textcoords="offset points", fontsize=8,
        )
    axis.set_xlabel("Last-100 mean delay (s), lower is better")
    axis.set_ylabel("Last-100 mean SSR (Msuts/s), higher is better")
    axis.set_title("SSR calibration: final operating points")
    axis.margins(x=0.12, y=0.18)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    pareto = args.output_dir / "ssr_calibration_pareto.png"
    fig.savefig(pareto, dpi=180)
    plt.close(fig)

    output = {
        "window": args.window,
        "curves": str(curves.resolve()),
        "pareto": str(pareto.resolve()),
        "runs": summaries,
    }
    summary_path = args.output_dir / "ssr_calibration_summary.json"
    summary_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"summary": str(summary_path), "runs": list(summaries)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

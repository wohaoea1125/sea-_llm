"""Analyze paired frozen-UAV jammer training and deterministic evaluation runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TRAIN_FIELDS = [
    "jammer_episode_reward", "avg_jammer_attack_reward",
    "avg_jammer_delta_phi_b_msuts", "avg_jammer_delta_ssr_msuts",
    "jam_ssr_bonus_term",
    "avg_ssr_msuts_per_s", "avg_jammer_power", "avg_jammer_epsilon",
    "avg_jammer_td_loss", "avg_jammer_q_mean", "avg_jammer_q_max",
    "jammer_greedy_entropy", "jammer_greedy_top_share",
    "jammer_explore_ratio", "avg_target_jammer_loss_db",
    "avg_target_jsr_b_db", "avg_target_inr_b_db",
]

EVAL_FIELDS = [
    "jammer_episode_reward", "avg_jammer_attack_reward",
    "avg_jammer_delta_phi_b_msuts", "avg_jammer_delta_ssr_msuts",
    "jam_ssr_bonus_term",
    "avg_ssr_msuts_per_s", "avg_jammer_power", "uav_episode_reward",
    "avg_episode_delay", "total_episode_throughput_mbits",
    "avg_task_completion_ratio", "avg_episode_similarity",
    "avg_target_jammer_loss_db", "avg_target_jsr_b_db", "avg_target_inr_b_db",
]

CURVES = {
    "jammer_episode_reward": "Jammer episode reward",
    "avg_jammer_delta_phi_b_msuts": "Target semantic-rate degradation",
    "avg_jammer_delta_ssr_msuts": "Signed SSR degradation (positive is effective)",
    "jam_ssr_bonus_term": "Signed SSR reward component",
    "avg_ssr_msuts_per_s": "System SSR (lower means stronger attack)",
    "avg_jammer_power": "Mean jammer power",
    "avg_jammer_td_loss": "DDQN TD loss",
    "avg_jammer_q_mean": "DDQN mean Q",
}


def latest(run_dir: Path, pattern: str) -> Path:
    files = list(run_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} in {run_dir}")
    return max(files, key=lambda path: path.stat().st_mtime)


def load_episode(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(latest(run_dir, "MAPPO*.csv"))


def numeric_mean(frame: pd.DataFrame, fields: list[str]) -> dict[str, float]:
    return {
        field: float(pd.to_numeric(frame[field], errors="coerce").mean())
        for field in fields if field in frame
    }


def parse_hist(value: object, bins: int) -> np.ndarray:
    try:
        parts = [float(item) for item in str(value).split("|")]
    except ValueError:
        return np.zeros(bins, dtype=float)
    out = np.zeros(bins, dtype=float)
    out[: min(bins, len(parts))] = parts[:bins]
    return out


def mean_hist(frame: pd.DataFrame, field: str, bins: int) -> list[float]:
    if field not in frame:
        return [0.0] * bins
    values = np.stack([parse_hist(value, bins) for value in frame[field]])
    return np.nanmean(values, axis=0).tolist()


def train_summary(frame: pd.DataFrame) -> dict:
    first100, last100 = frame.head(100), frame.tail(100)
    summary = {
        "episodes": int(len(frame)),
        "first100_mean": numeric_mean(first100, TRAIN_FIELDS),
        "last100_mean": numeric_mean(last100, TRAIN_FIELDS),
        "last100_slope_per_episode": {},
        "last100_greedy_power_hist": mean_hist(last100, "jammer_greedy_pow_hist", 5),
        "last100_greedy_channel_hist": mean_hist(last100, "jammer_greedy_ch_hist", 4),
    }
    x = np.arange(len(last100), dtype=float)
    for field in TRAIN_FIELDS:
        if field not in last100:
            continue
        values = pd.to_numeric(last100[field], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() >= 2:
            summary["last100_slope_per_episode"][field] = float(
                np.polyfit(x[finite], values[finite], 1)[0]
            )
    return summary


def eval_summary(frame: pd.DataFrame) -> dict:
    out = {"episodes": int(len(frame)), "mean": {}, "ci95_half_width": {}}
    for field in EVAL_FIELDS:
        if field not in frame:
            continue
        values = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        out["mean"][field] = float(values.mean())
        out["ci95_half_width"][field] = float(
            1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        )
    return out


def paired_summary(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    if len(left) != len(right):
        raise ValueError("Paired evaluation runs have different episode counts")
    result = {}
    for field in EVAL_FIELDS:
        if field not in left or field not in right:
            continue
        a = pd.to_numeric(left[field], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(right[field], errors="coerce").to_numpy(dtype=float)
        delta = b - a
        delta = delta[np.isfinite(delta)]
        result[field] = {
            "right_minus_left_mean": float(delta.mean()),
            "ci95_half_width": float(
                1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0.0
            ),
            "right_greater_fraction": float(np.mean(delta > 0.0)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="append", required=True,
                        help="LABEL=TRAIN_RUN_DIR; exactly two runs")
    parser.add_argument("--eval", action="append", required=True,
                        help="LABEL=EVAL_RUN_DIR; labels must match --train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()

    def parse(items: list[str]) -> dict[str, Path]:
        result = {}
        for item in items:
            label, separator, raw_path = item.partition("=")
            if not separator or not label or not raw_path:
                parser.error(f"Invalid run specification: {item!r}")
            result[label] = Path(raw_path)
        return result

    train_dirs, eval_dirs = parse(args.train), parse(args.eval)
    if len(train_dirs) != 2 or set(train_dirs) != set(eval_dirs):
        parser.error("Provide exactly two matching train/eval labels")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_frames = {label: load_episode(path) for label, path in train_dirs.items()}
    eval_frames = {label: load_episode(path) for label, path in eval_dirs.items()}
    labels = list(train_dirs)

    columns = 4
    rows = int(np.ceil(len(CURVES) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(19, 4.5 * rows),
                             constrained_layout=True, squeeze=False)
    for axis, (field, title) in zip(axes.flat, CURVES.items()):
        for label, frame in train_frames.items():
            values = pd.to_numeric(frame[field], errors="coerce")
            axis.plot(frame["episode"], values.rolling(args.window, min_periods=1).mean(),
                      label=label, linewidth=1.8)
        axis.set_title(f"{title} (rolling {args.window})")
        axis.set_xlabel("Episode")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    for axis in axes.flat[len(CURVES):]:
        axis.set_visible(False)
    training_plot = args.output_dir / "jammer_training_curves.png"
    fig.savefig(training_plot, dpi=180)
    plt.close(fig)

    eval_plot_fields = [
        ("jammer_episode_reward", "Jammer reward"),
        ("avg_jammer_delta_phi_b_msuts", "Target rate degradation"),
        ("avg_ssr_msuts_per_s", "System SSR"),
        ("avg_jammer_power", "Jammer power"),
        ("avg_task_completion_ratio", "UAV completion ratio"),
        ("avg_episode_delay", "UAV mean delay"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    eval_summaries = {label: eval_summary(frame) for label, frame in eval_frames.items()}
    for axis, (field, title) in zip(axes.flat, eval_plot_fields):
        means = [eval_summaries[label]["mean"][field] for label in labels]
        errors = [eval_summaries[label]["ci95_half_width"][field] for label in labels]
        axis.bar(labels, means, yerr=errors, capsize=4)
        axis.set_title(f"{title} (mean ± 95% CI)")
        axis.tick_params(axis="x", rotation=10)
        axis.grid(axis="y", alpha=0.25)
    evaluation_plot = args.output_dir / "jammer_deterministic_evaluation.png"
    fig.savefig(evaluation_plot, dpi=180)
    plt.close(fig)

    train_summaries = {label: train_summary(frame) for label, frame in train_frames.items()}
    power = np.asarray([train_summaries[label]["last100_greedy_power_hist"] for label in labels])
    channel = np.asarray([train_summaries[label]["last100_greedy_channel_hist"] for label in labels])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(labels)); width = 0.16
    for index, value in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        axes[0].bar(x + (index - 2) * width, power[:, index], width, label=str(value))
    axes[0].set_xticks(x, labels); axes[0].set_title("Last-100 greedy power distribution")
    axes[0].set_ylabel("Action fraction"); axes[0].legend(title="Power")
    width = 0.18
    for index in range(4):
        axes[1].bar(x + (index - 1.5) * width, channel[:, index], width, label=str(index))
    axes[1].set_xticks(x, labels); axes[1].set_title("Last-100 greedy channel distribution")
    axes[1].set_ylabel("Action fraction"); axes[1].legend(title="Channel")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    action_plot = args.output_dir / "jammer_greedy_action_preferences.png"
    fig.savefig(action_plot, dpi=180)
    plt.close(fig)

    output = {
        "training_plot": str(training_plot.resolve()),
        "evaluation_plot": str(evaluation_plot.resolve()),
        "action_plot": str(action_plot.resolve()),
        "training": train_summaries,
        "evaluation": eval_summaries,
        "paired_right_minus_left": {
            "left": labels[0], "right": labels[1],
            "metrics": paired_summary(eval_frames[labels[0]], eval_frames[labels[1]]),
        },
    }
    output_path = args.output_dir / "jammer_comparison_summary.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(output_path), "labels": labels}, ensure_ascii=False))


if __name__ == "__main__":
    main()

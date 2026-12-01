#!/usr/bin/env python3
"""基于真实 episode CSV 绘制标准名称的结果图。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def moving_average(values, window):
    if values is None or len(values) == 0:
        return []
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        window = len(values)
    if window <= 1:
        return values.tolist()
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    return (cumsum[window:] - cumsum[:-window]) / window


# 奖励成分 -> 真实物理指标映射（用于除总奖励收敛图外的成分图）
# key: mapping.yaml 中的标准名；value: (CSV 列名, y 轴标签, 图表标题后缀, 是否需除以 total_steps)
REAL_UNIT_MAP = {
    "delay_reward": ("avg_episode_delay", "Delay (s)", "Episode Delay", False),
    "throughput_reward": ("total_episode_throughput_mbits", "Throughput per step (Mbits)", "Episode Throughput", True),
    "processed_reward": ("avg_processed_task_mbits", "Processed Data per step (Mbits)", "Processed Task Data", False),
    "semantic_rate_reward": ("avg_episode_similarity", "Similarity", "Average Semantic Similarity", False),
    "security_reward": ("avg_rsec_mbps_diag", "Rsec (Mbps)", "Average Secrecy Rate", False),
    "completion_reward": ("avg_task_completion_ratio", "Completion Ratio", "Task Completion Ratio", False),
    "diversity_bonus": ("avg_unique_selected_users", "Unique Users", "Unique Selected Users", False),
}


def per_step_values(df, col):
    """如果存在 total_steps 列且指标是 episode 累积量，则返回每 step 平均值。"""
    values = df[col].values.astype(float)
    if "total_steps" in df.columns:
        steps = df["total_steps"].values.astype(float)
        steps = np.where(steps <= 0, 1.0, steps)
        return values / steps
    return values


def load_mapping(project_root: Path):
    map_path = project_root / "templates" / "log_field_mapping.yaml"
    if map_path.exists():
        return yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}
    return {}


def find_episode_csv(run_dir: Path):
    csvs = sorted(run_dir.glob("*.csv"))
    episode_csvs = [p for p in csvs if not p.name.startswith("link_diag")]
    if not episode_csvs:
        return None
    return sorted(episode_csvs, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def plot_curve(values, output_path, title, ylabel, smooth_window=50, xlabel="Episode"):
    if values is None or len(values) == 0:
        return False
    values = np.asarray(values, dtype=float)
    xs = np.arange(len(values))
    smooth = moving_average(values, smooth_window)
    smooth_xs = np.arange(len(smooth)) + (smooth_window - 1)

    plt.figure(figsize=(8, 5))
    plt.plot(xs, values, alpha=0.35, linewidth=0.8, label="raw")
    if len(smooth) > 0:
        plt.plot(smooth_xs, smooth, linewidth=2.0, label=f"MA-{smooth_window}")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return True


def plot_multi_components(series_dict, output_path, title, ylabel, smooth_window=50, xlabel="Episode"):
    if not series_dict:
        return False
    plt.figure(figsize=(10, 6))
    for label, values in series_dict.items():
        values = np.asarray(values, dtype=float)
        smooth = moving_average(values, smooth_window)
        smooth_xs = np.arange(len(smooth)) + (smooth_window - 1)
        if len(smooth) > 0:
            plt.plot(smooth_xs, smooth, linewidth=2.0, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--smooth_window", type=int, default=50)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    project_root = run_dir.parent.parent

    csv_path = find_episode_csv(run_dir)
    if csv_path is None:
        print(f"[ERROR] 未在 {run_dir} 找到 episode CSV，跳过绘图。")
        return

    print(f"[INFO] 使用 CSV：{csv_path}")
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)

    mapping = load_mapping(project_root)
    metric_defs = mapping.get("metrics", {})

    index_field = mapping.get("index_field", "episode")
    xs = df[index_field].values if index_field in df.columns else np.arange(len(df))

    plotted = []

    # UAV reward (per step)
    uav_spec = metric_defs.get("uav_total_reward", {})
    for col in uav_spec.get("fields", ["uav_episode_reward"]):
        if col in df.columns:
            uav_per_step = per_step_values(df, col)
            if plot_curve(uav_per_step, run_dir / "uav_reward_curve.png",
                          "UAV Reward per Step", "UAV reward / step", args.smooth_window):
                plotted.append("uav_reward_curve.png")
            break

    # Jammer reward (per step)
    jammer_spec = metric_defs.get("jammer_total_reward", {})
    for col in jammer_spec.get("fields", ["jammer_episode_reward"]):
        if col in df.columns:
            jam_per_step = per_step_values(df, col)
            if plot_curve(jam_per_step, run_dir / "jammer_reward_curve.png",
                          "Jammer Reward per Step", "Jammer reward / step", args.smooth_window):
                plotted.append("jammer_reward_curve.png")
            break

    # UAV reward components
    component_series = {}
    for std_name, spec in metric_defs.items():
        if spec.get("group") != "uav_reward_component":
            continue
        for col in spec.get("fields", []):
            if col not in df.columns:
                continue
            component_series[std_name] = df[col].values

            # 优先使用真实物理单位绘制单个成分图
            real_col, ylabel, real_title, need_per_step = None, std_name, std_name, False
            if std_name in REAL_UNIT_MAP:
                cand_col, cand_ylabel, cand_title, cand_per_step = REAL_UNIT_MAP[std_name]
                if cand_col in df.columns:
                    real_col, ylabel, real_title, need_per_step = cand_col, cand_ylabel, cand_title, cand_per_step

            if real_col is not None:
                plot_values = per_step_values(df, real_col) if need_per_step else df[real_col].values
            else:
                plot_values = df[col].values

            plot_title = f"UAV: {real_title}"
            plot_curve(plot_values, run_dir / f"uav_component_{std_name}.png",
                       plot_title, ylabel, args.smooth_window)
            break

    if component_series:
        plot_multi_components(component_series, run_dir / "uav_reward_components.png",
                              "UAV Reward Components (Smoothed)", "Reward component", args.smooth_window)
        plotted.append("uav_reward_components.png")

    # UAV penalties
    penalty_series = {}
    for std_name, spec in metric_defs.items():
        if spec.get("group") != "uav_penalty":
            continue
        for col in spec.get("fields", []):
            if col in df.columns:
                penalty_series[std_name] = df[col].values
                break
    if penalty_series:
        plot_multi_components(penalty_series, run_dir / "uav_penalty_components.png",
                              "UAV Penalty Components (Smoothed)", "Penalty value", args.smooth_window)
        plotted.append("uav_penalty_components.png")

    # Loss / entropy
    loss_series = {}
    for std_name, spec in metric_defs.items():
        if spec.get("group") != "loss":
            continue
        for col in spec.get("fields", []):
            if col in df.columns:
                loss_series[std_name] = df[col].values
                break
    if loss_series:
        plot_multi_components(loss_series, run_dir / "loss_curve.png",
                              "Training Loss and Entropy", "Value", args.smooth_window)
        plotted.append("loss_curve.png")

    # 记录绘图元数据
    meta = {
        "source_csv": str(csv_path),
        "smooth_window": args.smooth_window,
        "plotted_files": plotted,
    }
    (run_dir / "plot_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"绘图完成，输出目录：{run_dir}")
    print(f"生成文件：{plotted}")


if __name__ == "__main__":
    main()

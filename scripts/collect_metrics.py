#!/usr/bin/env python3
"""基于真实 episode CSV 生成 metrics.json。"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def to_float(x):
    try:
        if x is None or str(x).strip() == "":
            return None
        v = float(x)
        if math.isfinite(v):
            return v
        return None
    except Exception:
        return None


def load_mapping(project_root: Path):
    map_path = project_root / "templates" / "log_field_mapping.yaml"
    if map_path.exists():
        return yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}
    return {}


def find_csv_files(run_dir: Path):
    """返回 run_dir 下所有 CSV 文件，并按 episode / link 分类。"""
    all_csvs = sorted(run_dir.glob("*.csv"))
    episode_csvs = [p for p in all_csvs if not p.name.startswith("link_diag")]
    link_csvs = [p for p in all_csvs if p.name.startswith("link_diag")]
    return episode_csvs, link_csvs


def read_episode_df(csv_path: Path):
    """读取 episode CSV，返回 DataFrame 或 None。"""
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
        # 把非有限值标为 NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        return df
    except Exception as e:
        print(f"[WARN] 读取 {csv_path} 失败：{e}")
        return None


def has_nonfinite(series: pd.Series):
    return bool(series.isna().any())


def trend_stats(series: pd.Series, window_ratio=0.2, min_points=10):
    values = series.dropna().astype(float).values
    n = len(values)
    if n < max(min_points, 5):
        return {"available": False, "reason": "数据点太少"}

    window = max(1, int(n * window_ratio))
    early = values[:window]
    late = values[-window:]

    early_mean = float(np.mean(early))
    late_mean = float(np.mean(late))
    late_std = float(np.std(late, ddof=0))
    improvement = late_mean - early_mean
    relative_improvement = improvement / (abs(early_mean) + 1e-8)

    xs = np.arange(n, dtype=float)
    x_mean = xs.mean()
    denom = ((xs - x_mean) ** 2).sum() + 1e-8
    slope = ((xs - x_mean) * (values - values.mean())).sum() / denom

    late_std_ratio = late_std / (abs(late_mean) + 1e-8)

    return {
        "available": True,
        "count": n,
        "window": window,
        "early_mean": early_mean,
        "late_mean": late_mean,
        "late_std": late_std,
        "late_std_ratio": late_std_ratio,
        "absolute_improvement": improvement,
        "relative_improvement": relative_improvement,
        "slope": float(slope),
        "has_upward_trend": bool(improvement > 0 and slope > 0),
        "roughly_converged": bool(late_std_ratio <= 0.35),
        "final_value": float(values[-1]),
        "max_value": float(values.max()),
        "min_value": float(values.min()),
    }


def component_status(stats: dict, direction: str = "maximize"):
    if not stats.get("available"):
        return "无数据"

    rel = stats.get("relative_improvement", 0.0)
    std_ratio = stats.get("late_std_ratio", 999.0)

    if direction in ("maximize", "stable_positive"):
        if rel > 0.05:
            return "上升"
        if rel < -0.10:
            return "下降"
    elif direction in ("minimize", "minimize_penalty"):
        # 对于惩罚项，数值减小（更负）是恶化；越接近 0 是改善
        if rel < -0.05:
            return "改善"
        if rel > 0.10:
            return "恶化"
    elif direction == "stable":
        if std_ratio <= 0.50:
            return "稳定"
        return "波动"

    if std_ratio <= 0.50:
        return "稳定"
    return "波动"


def check_log_health(log_path: Path):
    if not log_path.exists():
        return {
            "nan_detected": False,
            "inf_detected": False,
            "traceback_detected": False,
            "loss_explosion_detected": False,
        }
    text = log_path.read_text(encoding="utf-8", errors="ignore").lower()
    # 检查 loss 爆炸：出现 loss 行且数值绝对值超过阈值
    loss_pattern = re.compile(r"loss[:=\s]+(-?\d+\.?\d*(?:e[+-]?\d+)?)")
    loss_explosion = False
    for m in loss_pattern.finditer(text):
        try:
            if abs(float(m.group(1))) > 1000.0:
                loss_explosion = True
                break
        except ValueError:
            continue

    return {
        "nan_detected": "nan" in text,
        "inf_detected": bool(re.search(r"(?:^|[^a-z])inf([^a-z]|$)", text)),
        "traceback_detected": "traceback" in text,
        "loss_explosion_detected": loss_explosion,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window_ratio", type=float, default=0.2)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output = Path(args.output)
    project_root = run_dir.parent.parent  # experiments/run_id -> project_root

    metrics = {
        "run_id": run_dir.name,
        "status": "unknown",
        "source": {},
        "uav_total_reward": {},
        "jammer_reward": {},
        "uav_reward_components": {},
        "key_performance": {},
        "loss": {},
        "health": {},
        "notes": [],
    }

    mapping = load_mapping(project_root)
    metrics["source"]["mapping_file"] = str(project_root / "templates" / "log_field_mapping.yaml")

    episode_csvs, link_csvs = find_csv_files(run_dir)
    metrics["source"]["episode_csvs"] = [str(p) for p in episode_csvs]
    metrics["source"]["link_csvs"] = [str(p) for p in link_csvs]

    df = None
    used_csv = None
    if episode_csvs:
        # 使用最新/最大的 episode CSV
        used_csv = sorted(episode_csvs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
        df = read_episode_df(used_csv)

    if df is None:
        metrics["status"] = "unknown"
        metrics["notes"].append("未在 run_dir 中找到可读的 episode CSV。")
    else:
        metrics["source"]["used_csv"] = str(used_csv)
        metrics["source"]["rows"] = len(df)
        metrics["source"]["columns"] = list(df.columns)
        metrics["source"]["nan_detected"] = bool(df.isna().any().any())
        metrics["source"]["inf_detected"] = bool(np.isinf(df.select_dtypes(include=[np.number])).any().any())

        index_field = mapping.get("index_field", "episode")
        if index_field in df.columns:
            metrics["source"]["episodes"] = int(df[index_field].max()) if pd.api.types.is_numeric_dtype(df[index_field]) else len(df)
        else:
            metrics["source"]["episodes"] = len(df)

        metric_defs = mapping.get("metrics", {})

        # UAV 总奖励
        uav_field = metric_defs.get("uav_total_reward", {}).get("fields", ["uav_episode_reward"])
        uav_col = None
        for col in uav_field:
            if col in df.columns:
                uav_col = col
                break
        if uav_col:
            metrics["uav_total_reward"] = trend_stats(df[uav_col], window_ratio=args.window_ratio)
            metrics["uav_total_reward"]["field"] = uav_col
            metrics["uav_total_reward"]["direction"] = "maximize"
        else:
            metrics["notes"].append("CSV 中未找到 UAV 总奖励字段。")

        # Jammer 奖励
        jammer_field = metric_defs.get("jammer_total_reward", {}).get("fields", ["jammer_episode_reward"])
        jammer_col = None
        for col in jammer_field:
            if col in df.columns:
                jammer_col = col
                break
        if jammer_col:
            metrics["jammer_reward"] = trend_stats(df[jammer_col], window_ratio=args.window_ratio)
            metrics["jammer_reward"]["field"] = jammer_col
            metrics["jammer_reward"]["direction"] = "stable_positive"
        else:
            metrics["notes"].append("CSV 中未找到 Jammer 奖励字段。")

        # UAV 奖励成分与关键性能
        for std_name, spec in metric_defs.items():
            if std_name in ("uav_total_reward", "jammer_total_reward"):
                continue
            col = None
            for candidate in spec.get("fields", []):
                if candidate in df.columns:
                    col = candidate
                    break
            if not col:
                continue
            stats = trend_stats(df[col], window_ratio=args.window_ratio)
            stats["field"] = col
            stats["direction"] = spec.get("direction", "maximize")
            stats["status"] = component_status(stats, stats["direction"])
            group = spec.get("group", "other")
            if group in ("uav_reward_component", "uav_penalty"):
                metrics["uav_reward_components"][std_name] = stats
            elif group in ("performance", "link"):
                metrics["key_performance"][std_name] = stats
            elif group == "loss":
                metrics["loss"][std_name] = stats

    # Loss 和 entropy（当前 CSV 可能没有，保留从 log 解析的兜底）
    log_path = run_dir / "train.log"
    health = check_log_health(log_path)
    metrics["health"] = health

    # 状态判定
    if health["nan_detected"] or health["inf_detected"] or health["traceback_detected"] or health["loss_explosion_detected"]:
        metrics["status"] = "failed"
    elif metrics["uav_total_reward"].get("available"):
        metrics["status"] = "success"
    else:
        metrics["status"] = "unknown"

    # 读取训练退出码
    exit_code_path = run_dir / "train_exit_code.txt"
    if exit_code_path.exists():
        try:
            metrics["train_exit_code"] = int(exit_code_path.read_text(encoding="utf-8").strip())
        except Exception:
            metrics["train_exit_code"] = None
    else:
        metrics["train_exit_code"] = None

    metrics["window_ratio"] = args.window_ratio

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已写入指标文件：{output}")


if __name__ == "__main__":
    main()

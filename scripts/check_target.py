#!/usr/bin/env python3
"""判断当前轮次是否达到科研目标。"""
import argparse
import json
from pathlib import Path

import yaml


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path):
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def judge(metrics: dict, target: dict):
    result = {
        "target_reached": False,
        "uav_reward_has_upward_trend": False,
        "uav_reward_converged": False,
        "jammer_reward_converged": False,
        "reward_components_ok": False,
        "health_ok": False,
        "reasons": [],
    }

    uav = metrics.get("uav_total_reward", {})
    jammer = metrics.get("jammer_reward", {})
    health = metrics.get("health", {})

    # 健康检查
    if health.get("nan_detected") or health.get("inf_detected") or health.get("traceback_detected") or health.get("loss_explosion_detected"):
        result["health_ok"] = False
        result["reasons"].append("训练日志中检测到 NaN/Inf/Traceback/Loss 爆炸。")
    else:
        result["health_ok"] = True

    # UAV 总奖励趋势
    if uav.get("available"):
        min_imp = target.get("metrics", {}).get("uav_total_reward", {}).get("min_late_improvement_over_early", 0.05)
        max_std = target.get("metrics", {}).get("uav_total_reward", {}).get("max_late_std_ratio", 0.35)
        rel_imp = uav.get("relative_improvement", 0.0)
        late_std_ratio = uav.get("late_std_ratio", 999.0)

        if rel_imp >= min_imp and uav.get("has_upward_trend", False):
            result["uav_reward_has_upward_trend"] = True
            result["reasons"].append(f"UAV 总奖励有上升趋势（相对提升 {rel_imp:.2%}）。")
        else:
            result["reasons"].append(f"UAV 总奖励上升趋势不足（相对提升 {rel_imp:.2%}）。")

        if late_std_ratio <= max_std:
            result["uav_reward_converged"] = True
            result["reasons"].append(f"UAV 总奖励后期波动较小（std_ratio={late_std_ratio:.3f}）。")
        else:
            result["reasons"].append(f"UAV 总奖励后期波动较大（std_ratio={late_std_ratio:.3f}）。")
    else:
        result["reasons"].append("缺少 UAV 总奖励数据。")

    # Jammer 奖励收敛
    if jammer.get("available"):
        max_std = target.get("metrics", {}).get("jammer_reward", {}).get("max_late_std_ratio", 0.50)
        late_std_ratio = jammer.get("late_std_ratio", 999.0)
        if late_std_ratio <= max_std:
            result["jammer_reward_converged"] = True
            result["reasons"].append(f"Jammer 奖励后期波动较小（std_ratio={late_std_ratio:.3f}）。")
        else:
            result["reasons"].append(f"Jammer 奖励后期波动较大（std_ratio={late_std_ratio:.3f}）。")
    else:
        result["reasons"].append("缺少 Jammer 奖励数据。")

    # UAV 奖励成分
    components = metrics.get("uav_reward_components", {})
    target_components = target.get("metrics", {}).get("uav_reward_components", {}).get("components", {})
    bad_components = []
    ok_components = []
    for name, spec in target_components.items():
        stats = components.get(name, {})
        if not stats.get("available"):
            continue
        desired = spec.get("desired", "upward_or_stable")
        status = stats.get("status", "无数据")
        if desired in ("upward_or_stable", "maximize"):
            if status in ("上升", "稳定"):
                ok_components.append(name)
            else:
                bad_components.append(name)
        elif desired in ("minimize_penalty",):
            if status in ("改善", "稳定"):
                ok_components.append(name)
            else:
                bad_components.append(name)
        elif desired == "stable":
            if status in ("稳定",):
                ok_components.append(name)
            else:
                bad_components.append(name)
        else:
            ok_components.append(name)

    # 允许少量成分不佳（避免单轮噪声误判）
    max_bad = max(1, len(target_components) // 5)
    if len(bad_components) <= max_bad:
        result["reward_components_ok"] = True
        result["reasons"].append(f"UAV 奖励成分总体良好（{len(ok_components)} 项 OK，{len(bad_components)} 项需关注）。")
    else:
        result["reasons"].append(f"UAV 奖励成分中 {bad_components} 项明显恶化。")

    # 综合判定
    required = target.get("stop_condition", {}).get("target_reached_when", [])
    checks = {
        "UAV 总奖励有上升趋势": result["uav_reward_has_upward_trend"],
        "UAV 总奖励后期基本收敛": result["uav_reward_converged"],
        "UAV 关键奖励成分没有明显恶化": result["reward_components_ok"],
        "无 NaN 或 inf": not health.get("nan_detected", False) and not health.get("inf_detected", False),
        "无明显奖励崩溃或 loss 爆炸": not health.get("traceback_detected", False) and not health.get("loss_explosion_detected", False),
    }
    all_met = all(checks.get(cond, False) for cond in required)
    result["target_reached"] = bool(all_met and result["health_ok"])

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="experiments/latest/metrics.json")
    parser.add_argument("--target", default="configs/target.yaml")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    metrics = load_json(Path(args.metrics))
    target = load_yaml(Path(args.target))

    if metrics is None:
        print(json.dumps({"target_reached": False, "reason": f"未找到 {args.metrics}"}, ensure_ascii=False))
        return
    if target is None:
        print(json.dumps({"target_reached": False, "reason": f"未找到 {args.target}"}, ensure_ascii=False))
        return

    result = judge(metrics, target)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

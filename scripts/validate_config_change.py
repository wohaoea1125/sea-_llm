#!/usr/bin/env python3
"""验证 configs/current.yaml 的修改是否合规。"""
import argparse
import json
from pathlib import Path

import yaml


def flatten_dict(d, parent=""):
    items = {}
    if isinstance(d, dict):
        for k, v in d.items():
            new_key = f"{parent}.{k}" if parent else str(k)
            if isinstance(v, dict):
                items.update(flatten_dict(v, new_key))
            else:
                items[new_key] = v
    return items


def in_range(value, spec):
    t = spec.get("type")
    if t == "float":
        try:
            v = float(value)
        except Exception:
            return False, f"不是有效的 float"
    elif t == "int":
        try:
            v = int(value)
        except Exception:
            return False, f"不是有效的 int"
    elif t == "bool":
        if not isinstance(value, bool):
            return False, f"不是有效的 bool"
        return True, ""
    else:
        return True, ""

    if "min" in spec and v < spec["min"]:
        return False, f"{v} < min={spec['min']}"
    if "max" in spec and v > spec["max"]:
        return False, f"{v} > max={spec['max']}"
    return True, ""


def relative_change(old, new):
    old = float(old)
    new = float(new)
    if old == 0:
        return float("inf") if new != 0 else 0.0
    return abs(new - old) / abs(old)


def absolute_change(old, new):
    return abs(float(new) - float(old))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="configs/current.yaml")
    parser.add_argument("--previous", default="", help="上一轮配置快照路径，用于检测变化幅度")
    parser.add_argument("--allowed", default="configs/allowed_tuning_space.yaml")
    parser.add_argument("--locked", default="configs/locked_scene.yaml")
    args = parser.parse_args()

    result = {"ok": True, "reasons": [], "violations": [], "changes": []}

    # 加载配置
    try:
        current = yaml.safe_load(Path(args.current).read_text(encoding="utf-8")) or {}
    except Exception as e:
        result["ok"] = False
        result["reasons"].append(f"无法解析 {args.current}：{e}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    try:
        allowed = yaml.safe_load(Path(args.allowed).read_text(encoding="utf-8")) or {}
    except Exception as e:
        result["ok"] = False
        result["reasons"].append(f"无法解析 {args.allowed}：{e}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    try:
        locked = yaml.safe_load(Path(args.locked).read_text(encoding="utf-8")) or {}
    except Exception as e:
        result["ok"] = False
        result["reasons"].append(f"无法解析 {args.locked}：{e}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    current_flat = flatten_dict(current)
    previous_flat = {}
    if args.previous and Path(args.previous).exists():
        previous = yaml.safe_load(Path(args.previous).read_text(encoding="utf-8")) or {}
        previous_flat = flatten_dict(previous)

    locked_keys = set(locked.get("locked_yaml_keys", []))
    # 需要手动授权的键可由用户显式覆盖，不视为场景参数锁定
    manual_permission = set(allowed.get("parameters_requiring_manual_permission", []))
    effectively_locked = locked_keys - manual_permission
    for key in effectively_locked:
        if key in current_flat:
            # 锁定键可以存在，但如果提供了 previous 且值改变，则违规
            if args.previous and key in previous_flat:
                if current_flat[key] != previous_flat[key]:
                    result["ok"] = False
                    result["violations"].append(f"禁止修改基础场景参数：{key}")

    # 检查只允许修改的键
    allowed_training = allowed.get("allowed_training_parameters", {})
    allowed_reward = allowed.get("allowed_reward_weights", {})
    allowed_metadata = set(allowed.get("allowed_top_level_metadata", []))
    manual_permission = set(allowed.get("parameters_requiring_manual_permission", []))
    # reward_weights 内部的键在扁平化后是 reward_weights.W_PROCESSED 这种形式，
    # 因此把允许列表中的奖励权重键加上前缀后再做匹配。
    allowed_reward_flat = {
        f"reward_weights.{k}": v for k, v in allowed_reward.items()
    }
    allowed_keys = (
        set(allowed_training.keys())
        | set(allowed_reward_flat.keys())
        | allowed_metadata
        | manual_permission
    )

    for key, value in current_flat.items():
        # 跳过不在 allowed 也不在 locked 的键（例如 device 等固定训练元数据）
        if key in locked_keys:
            continue
        if key in allowed_keys:
            continue
        # 其他顶层元数据允许存在但不允许修改；如果有 previous 且变化，提示
        if args.previous and key in previous_flat and current_flat[key] != previous_flat[key]:
            result["ok"] = False
            result["violations"].append(f"未授权的参数修改：{key}")

    # 对需要手动授权的键做基本范围校验（当前仅 max_train_episodes）
    for key in manual_permission:
        if key not in current_flat:
            continue
        value = current_flat[key]
        if key == "max_train_episodes":
            try:
                v = int(value)
                if v < 200:
                    result["ok"] = False
                    result["violations"].append(f"max_train_episodes={v} 小于 target.yaml 最小值 200")
                if v > 2000:
                    result["ok"] = False
                    result["violations"].append(f"max_train_episodes={v} 超过原始上限 2000")
            except Exception:
                result["ok"] = False
                result["violations"].append(f"max_train_episodes={value} 不是有效整数")

    # 范围校验（使用扁平化键后的规格表）
    all_specs = {**allowed_training, **allowed_reward_flat}
    for key, spec in all_specs.items():
        if key not in current_flat:
            continue
        value = current_flat[key]
        ok, msg = in_range(value, spec)
        if not ok:
            result["ok"] = False
            result["violations"].append(f"参数 {key}={value} 超出允许范围：{msg}")

    # 变化幅度校验
    if previous_flat:
        changed = []
        for key in allowed_keys:
            old = previous_flat.get(key)
            new = current_flat.get(key)
            if old is None or new is None:
                continue
            if old == new:
                continue
            spec = all_specs.get(key, {})
            rel_limit = spec.get("max_relative_change")
            abs_limit = spec.get("max_absolute_change")
            # 非数值型元数据（如 experiment_name）不计入变化幅度
            try:
                rel = relative_change(old, new)
                abs_chg = absolute_change(old, new)
            except (ValueError, TypeError):
                changed.append({
                    "key": key,
                    "old": old,
                    "new": new,
                    "relative_change": None,
                    "absolute_change": None,
                })
                continue
            changed.append({
                "key": key,
                "old": old,
                "new": new,
                "relative_change": rel,
                "absolute_change": abs_chg,
            })
            if rel_limit is not None and rel > rel_limit:
                result["ok"] = False
                result["violations"].append(
                    f"参数 {key} 相对变化 {rel:.2%} 超过限制 {rel_limit:.2%}"
                )
            if abs_limit is not None and abs_chg > abs_limit:
                result["ok"] = False
                result["violations"].append(
                    f"参数 {key} 绝对变化 {abs_chg:.4f} 超过限制 {abs_limit:.4f}"
                )
        result["changes"] = changed

        max_major = allowed.get("global_rules", {}).get("max_major_changes_per_iteration", 3)
        max_reward = allowed.get("global_rules", {}).get("max_reward_weight_changes_per_iteration", 2)
        major_changes = [c for c in changed if all_specs.get(c["key"], {}).get("is_training_hyperparameter")]
        reward_changes = [c for c in changed if all_specs.get(c["key"], {}).get("is_reward_weight")]
        if len(major_changes) > max_major:
            result["ok"] = False
            result["violations"].append(f"训练超参数修改数量 {len(major_changes)} 超过限制 {max_major}")
        if len(reward_changes) > max_reward:
            result["ok"] = False
            result["violations"].append(f"奖励权重修改数量 {len(reward_changes)} 超过限制 {max_reward}")

    if result["ok"]:
        result["reasons"].append("配置变更通过校验。")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

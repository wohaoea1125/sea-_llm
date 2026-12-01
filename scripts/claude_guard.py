#!/usr/bin/env python3
"""Claude Code 安全钩子。

运行方式：
  python scripts/claude_guard.py

预期从 stdin 读取 JSON payload（Claude Code tool-use hook 格式）：
  {
    "agent_type": "shiyan-yunxing-agent|shiyan-fenxi-agent|...",
    "tool_name": "Bash|Edit|Write|...",
    "tool_input": {...}
  }

如果 stdin 不是 JSON，则按纯文本 prompt 进行关键词拦截。
"""
import json
import os
import re
import sys


def respond(decision, reason=""):
    print(json.dumps({"decision": decision, "reason": reason}, ensure_ascii=False))
    sys.exit(0 if decision == "approve" else 1)


def normalize_path(path: str) -> str:
    if not path:
        return ""
    return path.replace("\\", "/")


def main():
    raw = sys.stdin.read()
    agent_type = ""
    tool_name = ""
    tool_input = {}

    try:
        payload = json.loads(raw)
        agent_type = payload.get("agent_type", "")
        tool_name = payload.get("tool_name", "")
        tool_input = payload.get("tool_input", {}) or {}
    except Exception:
        # 不是 JSON，当作 prompt 文本拦截
        payload = None
        lower = raw.lower()
        blocked_prompts = [
            r"运行训练",
            r"跑训练",
            r"开始训练",
            r"run_one_experiment\.sh",
            r"train_mappo_sea_noLLM\.py",
        ]
        if agent_type == "shiyan-fenxi-agent":
            for pat in blocked_prompts:
                if re.search(pat, lower):
                    respond("block", "实验分析 agent 不能通过 prompt 要求运行训练。")
        respond("approve", "prompt 文本通过检查。")

    # 也允许通过环境变量获取 agent 类型（作为兜底）
    if not agent_type:
        agent_type = os.environ.get("CLAUDE_AGENT_NAME", "")

    command = tool_input.get("command", "") or ""
    file_path = (
        tool_input.get("file_path")
        or tool_input.get("path")
        or tool_input.get("filename")
        or ""
    )
    normalized = normalize_path(file_path)

    protected_files = {
        "configs/locked_scene.yaml",
        "configs/target.yaml",
        "case2_LLM/sea_env_noLLM.py",
        "case2_LLM/jammer_ddqn.py",
        "case2_LLM/train_mappo_sea_noLLM.py",
        "case2_LLM/train_curriculum.py",
        "ss_k_SNR.csv",
    }
    protected_dirs = [
        "case2_LLM/logs_sea/",
        "case2_LLM/figures/",
        "experiments/",
    ]

    # 禁止修改受保护文件
    if tool_name in ("Edit", "Write", "MultiEdit"):
        if normalized in protected_files:
            respond("block", f"禁止修改基础场景或目标保护文件：{normalized}")

        for d in protected_dirs:
            if normalized.startswith(d):
                # experiments/ 下的 runner_summary.md 等产物允许运行 agent 写入
                if agent_type == "shiyan-yunxing-agent" and normalized.startswith("experiments/run_"):
                    break
                respond("block", f"禁止修改受保护目录中的文件：{normalized}")

        if "locked_scene" in normalized.lower():
            respond("block", f"禁止修改场景锁定文件：{normalized}")

    # 分析 agent 禁止运行训练
    if agent_type == "shiyan-fenxi-agent" and tool_name == "Bash":
        blocked_patterns = [
            r"run_one_experiment\.sh",
            r"train_mappo_sea_noLLM\.py",
            r"\bpython\s+.*train",
            r"\btorchrun\b",
            r"\baccelerate\s+launch\b",
        ]
        for pat in blocked_patterns:
            if re.search(pat, command):
                respond("block", "实验分析 agent 不允许运行训练命令。只有实验运行 agent 可以跑训练。")

    # 运行 agent 禁止修改配置、源码、奖励权重、场景
    if agent_type == "shiyan-yunxing-agent":
        if tool_name in ("Edit", "MultiEdit"):
            respond("block", "实验运行 agent 不允许编辑文件。它只能运行一轮实验并写入实验产物。")

        if tool_name == "Write" and normalized:
            if not normalized.startswith("experiments/run_"):
                respond("block", "实验运行 agent 只能向 experiments/run_*/ 目录写实验产物。")

        if tool_name == "Bash":
            if re.search(r"configs/current\.yaml|configs/allowed_tuning_space\.yaml", command):
                respond("block", "实验运行 agent 不允许修改配置文件。")

    # 禁止危险删除命令
    if tool_name == "Bash":
        dangerous_patterns = [
            r"rm\s+-rf\s+experiments",
            r"rm\s+-rf\s+\.git",
            r"git\s+reset\s+--hard",
            r"git\s+clean\s+-fd",
            r"rm\s+-rf\s+case2_LLM/logs_sea",
        ]
        for pat in dangerous_patterns:
            if re.search(pat, command):
                respond("block", f"检测到危险命令，已阻止：{command}")

    respond("approve", "通过 Claude guard 检查。")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""外部调度器：顺序调度运行 Agent 和分析 Agent，实现 no-LLM 自动调参闭环。

本脚本不是第三个 Agent，只是一个普通的 Python 调度脚本。
训练由本脚本直接后台启动（避免 Bash 工具超时），分析则通过 Claude Code Agent 调用。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def safe_print(text, file=None, end="\n"):
    """安全打印，避免 Windows GBK 控制台对 UTF-8 字符报错。"""
    if text is None:
        return
    file = file or sys.stdout
    try:
        print(text, file=file, end=end)
    except UnicodeEncodeError:
        try:
            file.buffer.write(text.encode("utf-8", errors="replace"))
            file.buffer.write(end.encode("utf-8", errors="replace"))
            file.buffer.flush()
        except Exception:
            pass


def run_command(cmd, cwd=None):
    """运行命令并返回 (returncode, stdout, stderr)。"""
    print(f"[CMD] {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=cwd or str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if proc.stdout:
        safe_print(proc.stdout)
    if proc.stderr:
        safe_print(proc.stderr, file=sys.stderr)
    return proc.returncode, proc.stdout, proc.stderr


def next_run_id():
    code, out, _ = run_command([sys.executable, "scripts/create_next_run_id.py"])
    if code != 0:
        raise RuntimeError("无法生成下一个 run_id")
    return out.strip()


def call_agent(agent_name: str, run_id: str):
    """通过 Claude Code CLI 调用指定 Agent。"""
    prompt = (
        f"请以 {agent_name} 身份完成分配给您的任务。\n"
        f"项目根目录：{PROJECT_ROOT}\n"
        f"本轮 run_id：{run_id}\n"
        f"请严格遵循 {agent_name} 的指令，完成后返回结构化总结。"
    )
    cmd = [
        "claude",
        "-p",
        "--agent", agent_name,
        "--permission-mode", "bypassPermissions",
        prompt,
    ]
    return run_command(cmd, cwd=PROJECT_ROOT)


def run_training(run_id: str, single_run_timeout: int = 7200):
    """直接后台执行 run_one_experiment.sh 并轮询等待，避免 Agent Bash 工具超时。"""
    cmd = [
        "bash",
        str(PROJECT_ROOT / "scripts" / "run_one_experiment.sh"),
        run_id,
    ]
    run_dir = PROJECT_ROOT / "experiments" / run_id
    # orchestrator 自己的轮询日志放在 experiments/orchestrator_logs/ 下，
    # 避免提前创建 run_dir 导致 run_one_experiment.sh 的防覆盖检查失败。
    proc_log = PROJECT_ROOT / "experiments" / "orchestrator_logs" / f"{run_id}.log"

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    print(f"[ORCHESTRATOR] 启动训练：{' '.join(cmd)}")
    proc_log.parent.mkdir(parents=True, exist_ok=True)
    with open(proc_log, "w", encoding="utf-8", errors="ignore") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=creationflags,
        )

    print(f"[ORCHESTRATOR] 训练进程 PID：{proc.pid}")
    start = time.time()
    while proc.poll() is None:
        elapsed = time.time() - start
        if elapsed > single_run_timeout:
            print(f"[ORCHESTRATOR] 训练超过 {single_run_timeout}s 超时，终止进程。")
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            return -1
        time.sleep(10)

    return proc.returncode


def check_run_products(run_dir: Path):
    required = [
        run_dir / "train.log",
        run_dir / "metrics.json",
        run_dir / "uav_reward_curve.png",
        run_dir / "jammer_reward_curve.png",
        run_dir / "config_snapshot.yaml",
        run_dir / "runner_summary.md",
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    return missing


def read_train_exit_code(run_dir: Path):
    path = run_dir / "train_exit_code.txt"
    if path.exists():
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except Exception:
            return None
    return None


def read_decision(run_dir: Path):
    path = run_dir / "decision.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_target(metrics_path: Path, target_path: Path):
    """调用独立脚本校验科研目标。"""
    code, out, err = run_command([
        sys.executable,
        "scripts/check_target.py",
        "--metrics", str(metrics_path),
        "--target", str(target_path),
    ])
    return code == 0, out + err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_runs", type=int, default=30)
    parser.add_argument("--max_failed_runs", type=int, default=3)
    parser.add_argument("--consecutive_success_required", type=int, default=2)
    parser.add_argument("--single_run_timeout", type=int, default=7200, help="单轮训练超时（秒）")
    parser.add_argument("--dry_run", action="store_true", help="只打印计划，不真正运行")
    parser.add_argument("--use_runner_agent", action="store_true", help="用 Claude Agent 运行训练（默认由本脚本直接后台执行）")
    args = parser.parse_args()

    target_path = PROJECT_ROOT / "configs" / "target.yaml"

    log_path = PROJECT_ROOT / "experiments" / "scheduler_log.json"
    scheduler_log = []
    if log_path.exists():
        try:
            scheduler_log = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(scheduler_log, list):
                scheduler_log = []
        except Exception:
            scheduler_log = []

    # 从历史日志恢复计数与轮次起点
    existing_rounds = [entry.get("round", 0) for entry in scheduler_log if isinstance(entry.get("round"), int)]
    start_round = max(existing_rounds, default=0) + 1

    def is_target_success(entry):
        return bool(entry.get("target_reached", False)) and bool(entry.get("independent_target_ok", False))

    def is_run_failure(entry):
        return entry.get("status") in ("run_failed", "analyst_failed", "missing_decision")

    # 仅根据最近连续成功/失败计算状态
    consecutive_success = 0
    for entry in reversed(scheduler_log):
        if is_target_success(entry):
            consecutive_success += 1
        elif entry.get("status") not in ("dry_run",):
            break

    failed_runs = sum(1 for entry in scheduler_log if is_run_failure(entry))

    for round_idx in range(start_round, start_round + args.max_runs):
        print(f"\n{'='*60}")
        print(f"[ORCHESTRATOR] 开始第 {round_idx}/{args.max_runs} 轮")
        print(f"{'='*60}")

        run_id = next_run_id()
        run_dir = PROJECT_ROOT / "experiments" / run_id
        print(f"[ORCHESTRATOR] 生成 run_id：{run_id}")

        if args.dry_run:
            print(f"[DRY RUN] 将调用 shiyan-yunxing-agent 运行 {run_id}")
            print(f"[DRY RUN] 将调用 shiyan-fenxi-agent 分析 {run_id}")
            scheduler_log.append({"round": round_idx, "run_id": run_id, "action": "dry_run"})
            continue

        # 1) 运行训练
        if args.use_runner_agent:
            print(f"[ORCHESTRATOR] 调用 shiyan-yunxing-agent 运行 {run_id}")
            train_exit, _, _ = call_agent("shiyan-yunxing-agent", run_id)
        else:
            print(f"[ORCHESTRATOR] 直接后台执行训练脚本 {run_id}")
            train_exit = run_training(run_id, single_run_timeout=args.single_run_timeout)

        # 2) 检查产物
        missing = check_run_products(run_dir)
        exit_code = read_train_exit_code(run_dir)
        if exit_code is None:
            exit_code = train_exit

        if missing or exit_code != 0:
            failed_runs += 1
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "run_failed",
                "exit_code": exit_code,
                "missing": missing,
            })
            print(f"[ORCHESTRATOR] 本轮运行失败或产物缺失：{missing}，退出码={exit_code}")
            if failed_runs >= args.max_failed_runs:
                print("[ORCHESTRATOR] 累计失败次数达到阈值，停止循环。")
                break
            continue

        # 3) 调用分析 Agent
        print(f"[ORCHESTRATOR] 调用 shiyan-fenxi-agent 分析 {run_id}")
        code, _, _ = call_agent("shiyan-fenxi-agent", run_id)
        if code != 0:
            print("[ORCHESTRATOR] 分析 Agent 返回非零退出码，停止循环。")
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "analyst_failed",
            })
            break

        # 4) 读取决策
        decision = read_decision(run_dir)
        if decision is None:
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "missing_decision",
            })
            print("[ORCHESTRATOR] 未找到 decision.json，停止循环以避免盲目进入下一轮。")
            break

        target_reached = bool(decision.get("target_reached", False))
        scene_modified = bool(decision.get("scene_parameters_modified", False))
        reward_meaning_modified = bool(decision.get("reward_physical_meaning_modified", False))
        use_llm = decision.get("use_llm", None)

        if scene_modified:
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "scene_modified",
            })
            print("[ORCHESTRATOR] 检测到 scene_parameters_modified=true，立即退出。")
            break

        if reward_meaning_modified:
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "reward_meaning_modified",
            })
            print("[ORCHESTRATOR] 检测到 reward_physical_meaning_modified=true，立即退出。")
            break

        if use_llm is True:
            scheduler_log.append({
                "round": round_idx,
                "run_id": run_id,
                "status": "use_llm_changed_to_true",
            })
            print("[ORCHESTRATOR] 检测到 use_llm=true，立即退出。")
            break

        # 5) 独立目标校验
        metrics_path = run_dir / "metrics.json"
        target_ok, target_msg = check_target(metrics_path, target_path)
        print(f"[ORCHESTRATOR] 独立目标校验：{'通过' if target_ok else '未通过'}")
        if target_msg:
            safe_print(target_msg)

        scheduler_log.append({
            "round": round_idx,
            "run_id": run_id,
            "status": "target_reached" if target_reached else "continue",
            "independent_target_ok": target_ok,
            "decision": decision,
        })

        # 打印分析摘要
        print("\n[ORCHESTRATOR] 本轮分析摘要：")
        print(f"  - 主要诊断：{decision.get('main_diagnosis', 'N/A')}")
        print(f"  - 修改参数：{decision.get('changed_parameters', [])}")
        print(f"  - 修改奖励权重：{decision.get('changed_reward_weights', [])}")
        print(f"  - 预期效果：{decision.get('expected_effect', 'N/A')}")
        print(f"  - 风险：{decision.get('risk', 'N/A')}")
        print(f"  - 是否达到目标：{target_reached}")
        print(f"  - 下一步：{decision.get('next_action', 'N/A')}")

        if target_reached and target_ok:
            consecutive_success += 1
            print(f"[ORCHESTRATOR] 本轮达到目标（已连续 {consecutive_success} 轮）。")
            if consecutive_success >= args.consecutive_success_required:
                print("[ORCHESTRATOR] 连续多轮达到目标，科研目标达成，停止循环。")
                break
        else:
            consecutive_success = 0
            print("[ORCHESTRATOR] 本轮未达到目标，进入下一轮。")

    # 保存调度日志
    log_path = PROJECT_ROOT / "experiments" / "scheduler_log.json"
    log_path.write_text(json.dumps(scheduler_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ORCHESTRATOR] 调度日志已保存：{log_path}")


if __name__ == "__main__":
    main()

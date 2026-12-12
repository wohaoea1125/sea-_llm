"""Evaluate saved UAV policies against one frozen jammer on paired scene seeds."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ENTRY = ROOT / "scripts" / "run_train.py"
CONFIG = ROOT / "configs" / "main.yaml"
METRICS = {
    "uav_episode_reward": "UAV evaluation reward",
    "total_episode_throughput_mbits": "Processed Mb/episode",
    "avg_ssr_msuts_per_s": "Raw SSR (Msut/s)",
    "episode_served_over_arrived": "Processed / arrived",
    "end_backlog_mbits": "End backlog (Mb)",
    "avg_episode_delay": "Selected service delay (s)",
    "avg_completed_task_sojourn_s": "Completed-task queue plus service time (s)",
    "episode_task_completion_fraction": "Fraction of arrived tasks completed",
    "episode_unfinished_tasks": "Unfinished task count",
    "avg_task_time_cost_s": "Task occupancy time per slot (task-s)",
    "avg_episode_similarity": "Semantic similarity",
    "avg_security_reward": "SSR reward",
    "avg_secure_semantic_work_suts": "Delivered secure semantic work (sut/UAV/slot)",
    "avg_delay_reward": "Delay reward",
    "avg_throughput_reward": "Processing-rate reward",
    "avg_processed_deficit_penalty": "Arrival guard penalty",
    "avg_backlog_penalty": "Backlog penalty",
    "avg_semantic_penalty": "Semantic penalty",
}


def evaluate_one(checkpoint: Path, args: argparse.Namespace, rate_weight: float,
                 eve_gain: float, max_steps: int) -> dict:
    episode = int(checkpoint.stem.rsplit("ep", 1)[-1])
    output = args.output_dir / f"ep{episode:05d}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation directory must start empty: {output}")
    output.mkdir(parents=True)
    command = [
        sys.executable, str(TRAIN_ENTRY), "--config", str(args.train_run / "protocol_resolved.json"),
        "--output-dir", str(output), "--seed", str(args.eval_seed),
        "--episodes", str(args.eval_episodes), "--max-steps", str(max_steps),
        "--no-llm",
        "--eve-jam-gain-db", str(eve_gain), "--reset-seed-stride", "1",
        "--jammer-ckpt", str(args.jammer_ckpt),
        "--uav-ckpt", str(checkpoint),
        # The trainer only reads the jammer ceiling from the CLI, so a dose-scan
        # protocol (>1.0 W) would be silently evaluated at the legacy 1.0 W
        # without this flag — the checkpoint would look better than it is.
        "--p_jammer_max_w", str(float(args.jammer_max_w)),
    ]
    if args.reward_mode == "ssr_delay_rate":
        command.extend([
            "--uav-ssr-delay-rate-guard",
            "--guard-rate-weight", str(rate_weight),
            "--guard-delay-weight", str(args.reward_config["W_V4_DLY"]),
            "--guard-arrival-weight", str(args.reward_config["W_V4_ARRIVAL_GUARD"]),
            "--guard-arrival-ratio", str(args.reward_config["uav_v4_arrival_guard_ratio"]),
            "--guard-backlog-weight", str(args.reward_config.get("W_V4_BACKLOG", 0.0)),
        ])
        task_obs_scale = float(args.reward_config.get("uav_task_obs_log_scale_bits", 0.0))
        if task_obs_scale > 0:
            command.extend(["--guard-task-obs-log-scale-mbits", str(task_obs_scale / 1.0e6)])
        if float(args.reward_config.get("uav_v4_secure_work_mode", 0.0)) > 0:
            command.append("--guard-secure-work")
        if float(args.reward_config.get("uav_queue_delay_reward_mode", 0.0)) > 0:
            command.append("--guard-queue-delay")
    elif args.reward_mode == "two_rate":
        command.extend(["--uav-ssr-processing-rate",
                        "--processing-rate-weight", str(rate_weight)])
    else:
        # Versioned arm: replay the exact reward block, keys and values alike.
        command.extend(["--reward-json", json.dumps(args.reward_config, sort_keys=True)])
    if args.stochastic_uav:
        command.append("--eval-stochastic-uav")
    queue_beta = float(args.training_config.get("queue_bias_beta", 0.0))
    if queue_beta > 0 and args.reward_mode == "ssr_delay_rate":
        command.extend(["--queue-bias-beta", str(queue_beta)])
    with (output / "console.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT.parent, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Checkpoint {episode} evaluation failed; see {output / 'console.log'}")
    csvs = list(output.glob("MAPPO*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(f"Expected one episode CSV for checkpoint {episode}: {csvs}")
    df = pd.read_csv(csvs[0])
    if (len(df) != args.eval_episodes or not df["train_uav"].eq(0).all()
            or not df["train_jammer"].eq(0).all() or not df["uav_evaluate"].eq(1).all()):
        raise RuntimeError(f"Checkpoint {episode} was not a complete frozen evaluation")
    row = {"checkpoint_episode": episode, "evaluation_episodes": len(df)}
    for name in METRICS:
        row[name] = float(df[name].mean())
        row[name + "_std"] = float(df[name].std(ddof=1))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-run", type=Path, required=True)
    parser.add_argument("--jammer-ckpt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint-episodes", type=int, nargs="+", default=None,
                        help="Evaluate only these saved episode numbers (including 0 when a baseline is needed).")
    parser.add_argument("--stochastic-uav", action="store_true",
                        help="Sample the frozen UAV policy; default is per-agent greedy action.")
    args = parser.parse_args()
    args.train_run = args.train_run.resolve()
    args.jammer_ckpt = args.jammer_ckpt.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.eval_episodes <= 0 or args.workers <= 0 or not args.jammer_ckpt.is_file():
        parser.error("Need positive evaluation episodes/workers and an existing jammer checkpoint")
    protocol = json.loads((args.train_run / "protocol_resolved.json").read_text(encoding="utf-8"))
    reward = protocol["reward"]
    if protocol["llm"]["use_llm_uav"] or protocol["llm"]["use_llm_jammer"]:
        parser.error("Training protocol must have both LLM priors disabled")
    if reward.get("uav_ssr_delay_rate_mode"):
        args.reward_mode = "ssr_delay_rate"
    elif reward.get("uav_two_rate_mode"):
        args.reward_mode = "two_rate"
    else:
        # Any other recipe (the plain v4 arm included) is replayed verbatim
        # through --reward-json instead of needing a bespoke code path here.
        args.reward_mode = "versioned"
    args.reward_config = reward
    args.training_config = protocol["training"]
    args.jammer_max_w = float(protocol["scene"].get("jammer_max_power_w", 1.0))
    rate_weight = float(reward.get("W_V4_TEAM_RATE", 0.0))
    eve_gain = float(protocol["scene"]["eve_jam_gain_db"])
    max_steps = int(protocol["scene"]["max_episode_steps"])
    checkpoints = sorted((args.train_run / "ckpt").glob("ckpt_ep*.pt"))
    if not checkpoints:
        parser.error("Training run needs at least one checkpoint")
    if args.checkpoint_episodes is not None:
        selected = set(args.checkpoint_episodes)
        checkpoints = [p for p in checkpoints
                       if int(p.stem.rsplit("ep", 1)[-1]) in selected]
        if {int(p.stem.rsplit("ep", 1)[-1]) for p in checkpoints} != selected:
            parser.error("Some requested checkpoint episodes are missing")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_one, ckpt, args, rate_weight, eve_gain, max_steps): ckpt
                   for ckpt in checkpoints}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"evaluated checkpoint {row['checkpoint_episode']}", flush=True)
    summary = pd.DataFrame(rows).sort_values("checkpoint_episode")
    summary.to_csv(args.output_dir / "fixed_evaluation_summary.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    names = list(METRICS)[:6]
    for ax, name in zip(axes.flat, names):
        ax.plot(summary["checkpoint_episode"], summary[name], marker="o")
        ax.set(title=METRICS[name], xlabel="UAV training episode")
        ax.grid(alpha=0.25)
    fig.savefig(args.output_dir / "fixed_evaluation_curves.png", dpi=160)
    plt.close(fig)
    print(summary[["checkpoint_episode", *names]].to_string(index=False))


if __name__ == "__main__":
    main()

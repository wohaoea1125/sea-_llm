"""Generate scientific training diagnostics from one or more run directories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def latest(run: Path, pattern: str):
    fs = list(run.glob(pattern))
    return max(fs, key=lambda p: p.stat().st_mtime) if fs else None


def smooth(x, w=50):
    return x.rolling(w, min_periods=1).mean()


def plot_run(run: Path, window: int = 50):
    run = run.resolve()
    epf, dgf = latest(run, "MAPPO*.csv"), latest(run, "diag*.csv")
    if epf is None:
        raise FileNotFoundError(f"No MAPPO episode CSV in {run}")
    d = pd.read_csv(epf)
    protocol = run / "protocol_resolved.json"
    reward_cfg = (json.loads(protocol.read_text(encoding="utf-8")).get("reward", {})
                  if protocol.exists() else {})
    two_rate = bool(reward_cfg.get("uav_two_rate_mode", False))
    delay_rate = bool(reward_cfg.get("uav_ssr_delay_rate_mode", False))
    out = {}

    fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    groups = [
        (["uav_episode_reward", "jammer_episode_reward"], "Episode reward", "reward"),
        (["avg_processed_reward", "avg_throughput_reward", "avg_security_reward",
          "avg_processed_deficit_penalty", "avg_completion_deficit_penalty",
          "avg_semantic_floor_penalty"], "UAV reward components", "reward_components"),
        (["avg_task_completion_ratio", "avg_episode_similarity", "avg_offload_ratio"],
         "Task / semantic metrics", "task_semantic"),
        (["avg_episode_delay", "avg_ssr_msuts_per_s", "avg_jammer_power", "avg_jammer_epsilon"],
         "Delay / SSR / jammer", "system_metrics"),
    ]
    for axis, (cols, title, _) in zip(ax.flat, groups):
        for c in cols:
            if c in d:
                axis.plot(d.episode, smooth(pd.to_numeric(d[c]), window), label=c)
        axis.set_title(f"{title} (rolling {window})")
        axis.set_xlabel("episode")
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    fig.suptitle(run.name)
    path = run / "training_diagnostics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out["training_diagnostics"] = str(path)

    # Keep the original overview, and provide separate scales for reward audit.
    fig, ax = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    detailed = [
        (ax[0, 0], ["uav_episode_reward", "jammer_episode_reward"], "Episode rewards"),
        (ax[0, 1], ["avg_security_reward", "avg_throughput_reward", "avg_delay_reward",
                    "avg_semantic_penalty", "avg_battery_penalty",
                    "avg_on_time_constraint_penalty"], "UAV reward components"),
        (ax[1, 0], ["avg_jammer_attack_reward", "avg_jammer_power_penalty",
                    "jam_high_power_pen", "jam_power_cost_pen"], "Jammer reward components"),
        (ax[1, 1], ["avg_task_completion_ratio", "avg_on_time_completion_fraction",
                    "avg_ssr_msuts_per_s", "avg_jammer_delta_phi_b_msuts"], "Physical diagnostics"),
    ]
    if two_rate or delay_rate:
        detailed[1] = (ax[0, 1],
                       ["avg_security_reward", "avg_throughput_reward",
                        "avg_delay_reward", "avg_processed_deficit_penalty",
                        "avg_backlog_penalty",
                        "avg_semantic_penalty", "avg_battery_penalty"],
                       "UAV reward components")
        detailed[3] = (ax[1, 1],
                       ["avg_task_completion_ratio", "avg_ssr_msuts_per_s",
                        "avg_jammer_delta_phi_b_msuts"],
                       "Physical diagnostics")
    for axis, cols, title in detailed:
        for c in cols:
            if c in d:
                axis.plot(d.episode, smooth(pd.to_numeric(d[c]), window), label=c)
        axis.set(title=f"{title} (rolling {window})", xlabel="episode")
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    path = run / "reward_components.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    out["reward_components"] = str(path)

    if "episode_arrived_mbits" in d:
        fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        groups = [
            (["episode_arrived_mbits", "total_episode_throughput_mbits"], "Workload (Mb/episode)"),
            (["end_backlog_mbits"], "End-of-episode backlog (Mb)"),
            (["episode_served_over_arrived", "avg_task_completion_ratio",
              "avg_on_time_completion_fraction"], "Completion definitions"),
            (["avg_low_processing_penalty", "avg_processed_deficit_penalty",
              "avg_delay_reward", "avg_throughput_reward"], "Competing reward components"),
        ]
        if two_rate or delay_rate:
            groups[2] = (["episode_served_over_arrived", "avg_task_completion_ratio"],
                         "Service and selected-task completion")
            groups[3] = (["avg_security_reward", "avg_throughput_reward",
                          "avg_delay_reward", "avg_processed_deficit_penalty",
                          "avg_backlog_penalty",
                          "avg_semantic_penalty", "avg_battery_penalty"],
                         "Active reward components")
        for axis, (cols, title) in zip(ax.flat, groups):
            for c in cols:
                if c in d:
                    axis.plot(d.episode, smooth(pd.to_numeric(d[c]), window), label=c)
            axis.set(title=title, xlabel="episode")
            axis.grid(alpha=.25)
            axis.legend(fontsize=7)
        path = run / "workload_diagnostics.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out["workload_diagnostics"] = str(path)

    if "avg_completed_task_sojourn_s" in d:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        task_groups = [
            (["avg_episode_delay", "avg_completed_task_sojourn_s"],
             "Service versus completed-task sojourn (s)"),
            (["episode_task_completion_fraction"], "Fraction of arrived tasks completed"),
            (["episode_completed_tasks", "episode_unfinished_tasks"],
             "Completed and unfinished task counts"),
            (["total_episode_throughput_mbits", "end_backlog_mbits"],
             "Processed work and remaining backlog (Mb)"),
        ]
        for axis, (cols, title) in zip(axes.flat, task_groups):
            for c in cols:
                axis.plot(d.episode, smooth(pd.to_numeric(d[c]), window), label=c)
            axis.set(title=title, xlabel="episode")
            axis.grid(alpha=.25)
            axis.legend(fontsize=7)
        path = run / "task_delay_diagnostics.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out["task_delay_diagnostics"] = str(path)

    if dgf is not None:
        q = pd.read_csv(dgf)
        fig, ax = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        for c in ["v_loss", "pi_loss", "approx_kl", "clipfrac", "grad_norm_actor", "grad_norm_critic"]:
            if c in q:
                target = ax[0, 0] if c in ("v_loss", "pi_loss") else ax[0, 1] if c in ("approx_kl", "clipfrac") else ax[1, 0]
                target.plot(q.episode, smooth(pd.to_numeric(q[c]), max(3, window // 5)), label=c)
        for c in ["entropy_disc", "entropy_cont", "reward_sigma", "ret_std"]:
            if c in q:
                ax[1, 1].plot(q.episode, smooth(pd.to_numeric(q[c]), max(3, window // 5)), label=c)
        titles = ["PPO losses", "PPO KL / clipping", "Gradient norms", "Entropy / scale"]
        for a, t in zip(ax.flat, titles):
            a.set_title(t); a.set_xlabel("episode"); a.grid(alpha=.25); a.legend(fontsize=8)
        path = run / "ppo_diagnostics.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        out["ppo_diagnostics"] = str(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", nargs="+", type=Path, required=True)
    ap.add_argument("--window", type=int, default=50)
    args = ap.parse_args()
    for r in args.run_dir:
        print(plot_run(r, args.window))


if __name__ == "__main__":
    main()

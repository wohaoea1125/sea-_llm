"""Run the copied V11 entrypoint from the nested protocol configuration.

The adapter keeps the experiment protocol readable while translating only the
arguments understood by the legacy training entrypoint. It never mutates the
protocol file and writes the resolved configuration into the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CONFIG = ROOT / "configs" / "main.yaml"


def _flag(args: list[str], name: str, value) -> None:
    if isinstance(value, bool):
        if value:
            args.append(f"--{name}")
        return
    args.extend([f"--{name}", str(value)])


def build_command(cfg: dict, output_dir: Path, seed: int | None) -> list[str]:
    scene = cfg["scene"]
    algo = cfg["algorithm"]
    llm = cfg["llm"]
    train = cfg["training"]
    jammer = cfg["jammer_training"]

    resolved_path = output_dir / "resolved_runner.yaml"
    reward_cfg = dict(cfg["reward"])
    # The environment's canonical field is uppercase REWARD_VERSION.  Keep the
    # YAML user-facing spelling lowercase, but normalize it in the resolved
    # runner config so the intended reward branch is actually selected.
    if "reward_version" in reward_cfg and "REWARD_VERSION" not in reward_cfg:
        reward_cfg["REWARD_VERSION"] = reward_cfg["reward_version"]
    reward_cfg.pop("reward_version", None)

    flat = {
        "num_uavs": scene["num_uavs"], "num_users": scene["num_users"],
        "map_size": scene["map_size_m"], "max_episode_steps": scene["max_episode_steps"],
        "max_train_episodes": train["max_train_episodes"],
        "save_ckpt_every": cfg["logging"]["checkpoint_interval_episodes"],
        "jammer_mode": scene["jammer_mode"], "enable_adversary": scene["enable_adversary"],
        "bandwidth_per_uav_mhz": scene["bandwidth_per_uav_mhz"],
        "p_uplink_w": scene["uplink_power_w"], "noise_power_w": scene["noise_power_w"],
        # Jammer power ceiling. Anything > 1.0 W is the 2026-12-12 dose scan;
        # configs without the key keep the legacy 1.0 W and stay bit-identical.
        "p_jammer_max_w": float(scene.get("jammer_max_power_w", 1.0)),
        "coastline_y_ratio": scene["coastline_y_ratio"], "freq_hz": scene["carrier_frequency_hz"],
        "eve_zone_mode": scene.get("eve_zone_mode", "coastal_land"),
        "eve_jam_gain_db": scene.get("eve_jam_gain_db", 0.0),
        "k_factor": scene["rician_k_factor"], "epsilon_r": scene["dielectric_constant"],
        "ground_shadowing_sigma_db": scene["ground_shadowing_sigma_db"],
        "v_adv": scene["jammer_max_speed_mps"],
        "offload_range_min": scene["offload_range_min"],
        "offload_range_max": scene["offload_range_max"],
        "k_range_min": scene["semantic_k_min"],
        "k_range_max": scene["semantic_k_max"],
        "gamma": train["gamma"], "lamda": train["gae_lambda"],
        "epsilon": train["ppo_clip"], "K_epochs": train["ppo_epochs"],
        "rollout_episodes": train["rollout_episodes"], "mini_batch_size": train["mini_batch_size"],
        "reset_seed_stride": int(train.get("reset_seed_stride", 0)),
        "lr_actor": train["actor_lr"], "lr_critic": train["critic_lr"],
        "entropy_coef_disc": train["entropy_coef_discrete"],
        "entropy_coef_cont": train["entropy_coef_continuous"],
        "jammer_gamma": jammer["gamma"], "jammer_lr": jammer["learning_rate"],
        "jammer_warmup_steps": jammer["warmup_steps"],
        "jammer_target_update_interval": jammer["target_update_interval"],
        "jammer_epsilon_decay_steps": jammer["epsilon_decay_steps"],
        "jammer_use_huber": int(jammer["huber_loss"]), "jammer_td_clamp": jammer["td_error_clamp"],
        "uav_prior_mode": algo["uav_prior_mode"], "beta_kl": algo["uav_prior_beta_start"],
        "alpha_prior": float(algo.get("uav_prior_alpha", 0.0)),
        # Rank-shaped prior (2026-12-14): keep the LLM's ordering, set the width
        # here. 0.0 keeps the legacy behaviour bit-identical.
        "prior_rank_top1": float(algo.get("prior_rank_top1", 0.0) or 0.0),
        "prior_rank_topk": int(algo.get("prior_rank_topk", 5) or 5),
        # Cross-agent de-confliction of the per-UAV argmax. 0.0 = legacy.
        "prior_mutex_dist": float(algo.get("prior_mutex_dist", 0.0) or 0.0),
        "uav_prior_alpha_end": algo.get("uav_prior_alpha_end"),
        "uav_prior_alpha_decay_episodes": int(algo.get("uav_prior_alpha_decay_episodes", 0) or 0),
        # Warm start / soft ramp-in (2026-12-13).  These three used to be forwarded
        # to the child process but never written into resolved_runner.yaml, so a
        # finished run could not be re-launched from its own directory.  Adding
        # them here is documentation only: the trainer ignores unknown keys.
        "uav_prior_alpha_warmup_episodes": int(
            algo.get("uav_prior_alpha_warmup_episodes", 0) or 0),
        "uav_prior_alpha_ramp_episodes": int(
            algo.get("uav_prior_alpha_ramp_episodes", 0) or 0),
        "llm_delay_episodes": int(algo.get("llm_delay_episodes", 0) or 0),
        "llm_update_interval": llm["refresh_interval_slots"], "llm_model": llm["model"],
        "llm_temperature": llm["temperature"], "llm_max_retries": llm["max_retries"],
        "llm_max_tokens": llm["max_tokens"], "llm_timeout": llm["timeout_s"],
        "jammer_llm_prior_beta": algo["jammer_prior_mix_start"],
        "jammer_prior_behavior_mix": algo["jammer_prior_mix_start"],
        "jammer_use_prior_behavior": bool(llm["use_llm_jammer"]),
        "jammer_prior_behavior_mix_end": algo["jammer_prior_mix_end"],
        "jammer_prior_mix_decay_episodes": algo["jammer_prior_mix_decay_episodes"],
        "use_llm": bool(llm["use_llm_uav"] or llm["use_llm_jammer"]),
        "reward_weights": reward_cfg,
        "queue_bias_beta": float(train.get("queue_bias_beta", 0.0)),
        "team_reward": bool(train.get("team_reward", False)),
    }
    resolved_path.write_text(yaml.safe_dump(flat, sort_keys=False), encoding="utf-8")

    cmd = [sys.executable, str(SRC / "mappo_train_v17_LLM.py"),
           "--config", str(resolved_path), "--output_dir", str(output_dir)]
    mapping = {
        "num_uavs": scene["num_uavs"],
        "num_users": scene["num_users"],
        "map_size": scene["map_size_m"],
        "max_episode_steps": scene["max_episode_steps"],
        "jammer_mode": scene["jammer_mode"],
        "enable_adversary": scene["enable_adversary"],
        "bandwidth_per_uav_mhz": scene["bandwidth_per_uav_mhz"],
        "p_uplink_w": scene["uplink_power_w"],
        "noise_power_w": scene["noise_power_w"],
        # Only forwarded when explicitly set: passing 1.0 to every arm would be
        # numerically identical, but silence is the safer default for replays.
        **({"p_jammer_max_w": float(scene["jammer_max_power_w"])}
           if scene.get("jammer_max_power_w") is not None else {}),
        "coastline_y_ratio": scene["coastline_y_ratio"],
        "eve_zone_mode": scene.get("eve_zone_mode", "coastal_land"),
        "eve_jam_gain_db": scene.get("eve_jam_gain_db", 0.0),
        "freq_hz": scene["carrier_frequency_hz"],
        "k_factor": scene["rician_k_factor"],
        "epsilon_r": scene["dielectric_constant"],
        "ground_shadowing_sigma_db": scene["ground_shadowing_sigma_db"],
        "v_adv": scene["jammer_max_speed_mps"],
        "offload_range_min": scene["offload_range_min"],
        "offload_range_max": scene["offload_range_max"],
        "k_range_min": scene["semantic_k_min"],
        "k_range_max": scene["semantic_k_max"],
        "max_train_episodes": train["max_train_episodes"],
        "save_ckpt_every": cfg["logging"]["checkpoint_interval_episodes"],
        "gamma": train["gamma"],
        "lamda": train["gae_lambda"],
        "epsilon": train["ppo_clip"],
        "K_epochs": train["ppo_epochs"],
        "rollout_episodes": train["rollout_episodes"],
        "reset_seed_stride": int(train.get("reset_seed_stride", 0)),
        "mini_batch_size": train["mini_batch_size"],
        "lr_actor": train["actor_lr"],
        "lr_critic": train["critic_lr"],
        # Cosine-annealing floors. Defaults reproduce the previously hard-coded
        # 1e-5 / 1e-6 so every older config stays bit-identical.
        "lr_actor_min": float(train.get("actor_lr_min", 1e-5)),
        "lr_critic_min": float(train.get("critic_lr_min", 1e-6)),
        "entropy_coef_disc": train["entropy_coef_discrete"],
        "entropy_coef_cont": train["entropy_coef_continuous"],
        "team_reward": bool(train.get("team_reward", False)),
        "jammer_gamma": jammer["gamma"],
        "jammer_lr": jammer["learning_rate"],
        "jammer_warmup_steps": jammer["warmup_steps"],
        "jammer_target_update_interval": jammer["target_update_interval"],
        "jammer_epsilon_decay_steps": jammer["epsilon_decay_steps"],
        "jammer_use_huber": int(jammer["huber_loss"]),
        "jammer_td_clamp": jammer["td_error_clamp"],
        "uav_prior_mode": algo["uav_prior_mode"],
        "alpha_prior": float(algo.get("uav_prior_alpha", 0.0)),
        "beta_kl": algo["uav_prior_beta_start"],
        "llm_update_interval": llm["refresh_interval_slots"],
        "llm_model": llm["model"],
        "llm_temperature": llm["temperature"],
        "llm_max_retries": llm["max_retries"],
        "llm_max_tokens": llm["max_tokens"],
        "llm_timeout": llm["timeout_s"],
        "jammer_llm_prior_beta": algo["jammer_prior_mix_start"],
        "jammer_prior_behavior_mix": algo["jammer_prior_mix_start"],
        "jammer_use_prior_behavior": bool(llm["use_llm_jammer"]),
        "jammer_prior_behavior_mix_end": algo["jammer_prior_mix_end"],
        "jammer_prior_mix_decay_episodes": algo["jammer_prior_mix_decay_episodes"],
        # --- P0/P1 trainer knobs (all default to the legacy behaviour) ---
        "reward_scaling": bool(train.get("reward_scaling", False)),
        "reward_scale_ema": float(train.get("reward_scale_ema", 0.05)),
        "max_grad_norm": float(train.get("max_grad_norm", 0.5)),
        "entropy_anneal_episodes": int(train.get("entropy_anneal_episodes", 0)),
        # Default False: the entropy anneal was dead in every arm up to v48, so
        # switching it on silently would break comparability with the whole
        # W_V4_EFLIGHT dose scan.
        "entropy_anneal_apply": bool(train.get("entropy_anneal_apply", False)),
        # Permutation-invariant UE scoring head (default off = legacy dense head).
        "ue_attn_head": bool(algo.get("ue_actor_head", False)),
    }
    for name, value in mapping.items():
        _flag(cmd, name, value)
    # Optional entropy floor. None means "no annealing" and must not be passed,
    # otherwise argparse would receive the literal string "None".
    for name, key in (("entropy_coef_end_disc", "entropy_coef_end_discrete"),
                      ("entropy_coef_end_cont", "entropy_coef_end_continuous")):
        if train.get(key) is not None:
            _flag(cmd, name, float(train[key]))

    # Same rule for the LLM prior weight: only forward the annealing target when
    # the config explicitly asks for it, so every earlier arm stays bit-identical.
    if algo.get("uav_prior_alpha_end") is not None:
        _flag(cmd, "alpha_prior_end", float(algo["uav_prior_alpha_end"]))
        _flag(cmd, "alpha_prior_decay_episodes",
              int(algo.get("uav_prior_alpha_decay_episodes", 0) or 0))

    # Warm start (2026-12-13).  Forwarded only when non-zero so every earlier
    # config keeps producing a bit-identical command line.
    if int(algo.get("uav_prior_alpha_warmup_episodes", 0) or 0) > 0:
        _flag(cmd, "alpha_prior_warmup_episodes",
              int(algo["uav_prior_alpha_warmup_episodes"]))
    if int(algo.get("uav_prior_alpha_ramp_episodes", 0) or 0) > 0:
        _flag(cmd, "alpha_prior_ramp_episodes",
              int(algo["uav_prior_alpha_ramp_episodes"]))
    if int(algo.get("llm_delay_episodes", 0) or 0) > 0:
        _flag(cmd, "llm_delay_episodes", int(algo["llm_delay_episodes"]))

    # Two-phase alpha decay (2026-12-14).  Forwarded only when explicitly
    # switched on, so every earlier config keeps producing a bit-identical
    # command line (the parser default is "linear").
    if str(algo.get("uav_prior_alpha_decay_shape", "linear") or "linear") != "linear":
        _flag(cmd, "alpha_prior_decay_shape",
              str(algo["uav_prior_alpha_decay_shape"]))
        if algo.get("uav_prior_alpha_knee") is not None:
            _flag(cmd, "alpha_prior_knee", float(algo["uav_prior_alpha_knee"]))
        if algo.get("uav_prior_alpha_knee_frac") is not None:
            _flag(cmd, "alpha_prior_knee_frac",
                  float(algo["uav_prior_alpha_knee_frac"]))

    # Rank-shaped prior (2026-12-14).  Forwarded only when enabled, so every
    # earlier config keeps producing a bit-identical command line.  The same
    # values also land in resolved_runner.yaml above, so a finished run can be
    # relaunched from its own directory.
    if float(algo.get("prior_rank_top1", 0.0) or 0.0) > 0.0:
        _flag(cmd, "prior_rank_top1", float(algo["prior_rank_top1"]))
        _flag(cmd, "prior_rank_topk", int(algo.get("prior_rank_topk", 5) or 5))
    if float(algo.get("prior_mutex_dist", 0.0) or 0.0) > 0.0:
        _flag(cmd, "prior_mutex_dist", float(algo["prior_mutex_dist"]))

    # LLM endpoint must reach the child process explicitly.  Leaving it empty
    # makes the planner talk to api.openai.com with a DashScope-style key and
    # every call fails into _fallback_plan() (uniform priors + zero jammer plan),
    # which silently invalidates the LLM arm.
    if llm.get("base_url"):
        _flag(cmd, "llm_base_url", llm["base_url"])
    if llm.get("api_key_env"):
        _flag(cmd, "llm_api_key_env", llm["api_key_env"])

    if llm["use_llm_uav"] or llm["use_llm_jammer"]:
        cmd.append("--use_llm")
    if llm["use_llm_uav"]:
        cmd.append("--use_llm_uav")
    if llm["use_llm_jammer"]:
        cmd.append("--use_llm_jammer")
    if seed is not None:
        _flag(cmd, "seed", seed)

    return cmd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--stop-after", type=int, default=None,
                        help="stop after N episodes but keep the full-length lr schedule")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="Save UAV and jammer checkpoints every N episodes.")
    parser.add_argument("--save-initial-checkpoint", action="store_true",
                        help="Also save the untrained episode-0 policy for fixed evaluation.")
    parser.add_argument("--eval-stochastic-uav", action="store_true",
                        help="Freeze a loaded UAV checkpoint but sample its policy during evaluation.")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--oracle-prior", action="store_true",
                        help="Distil a rule-shaped prior into the actor through the existing "
                             "KL channel, without calling the LLM (see uav_rule_prior_mode).")
    parser.add_argument("--uav-only-llm", action="store_true")
    parser.add_argument("--jammer-only-llm", action="store_true")
    parser.add_argument("--llm-update-interval", type=int, default=None,
                        help="LLM prior refresh interval in slots; 80 means once per 80-slot episode.")
    parser.add_argument("--llm-max-tokens", type=int, default=None,
                        help="Maximum tokens returned by the LLM planner.")
    parser.add_argument("--llm-base-url", "--llm_base_url", dest="llm_base_url",
                        type=str, default=None,
                        help="OpenAI-compatible endpoint for the LLM planner. Without it the "
                             "client falls back to the official OpenAI host and every request "
                             "fails, silently turning the LLM arm into a uniform-prior arm.")
    parser.add_argument("--llm-api-key-env", "--llm_api_key_env", dest="llm_api_key_env",
                        type=str, default=None,
                        help="Environment variable that holds the API key (e.g. LLM_API_KEY).")
    parser.add_argument("--delay-weight", type=float, default=None,
                        help="Override the independent normalized delay objective weight.")
    parser.add_argument("--disable-deadline-gate", action="store_true",
                        help="Disable W_V10_GP so reward uses the explicit V4 delay term.")
    parser.add_argument("--gp-deadline-s", type=float, default=None,
                        help="Per-link delivery deadline used by the throughput gate. The frozen-policy "
                             "response surface puts service delay at 0.36-0.84 s, so the historical "
                             "0.30 s sat in saturation.")
    parser.add_argument("--gp-sigma-s", type=float, default=None,
                        help="Softness of the throughput gate; larger keeps more gradient at the slow end.")
    parser.add_argument("--joint-three-objective-bob-power", action="store_true",
                        help="No-LLM joint MAPPO/DDQN: UAV SSR+throughput+delay with on-time constraint; jammer Bob degradation minus power.")
    parser.add_argument("--goodput-weight", type=float, default=None,
                        help="v13 single objective: weight on the on-time goodput. Replaces the "
                             "gated throughput term, so 'serve less, serve faster' earns nothing. "
                             "0 (default) leaves the v4/v10 reward untouched.")
    parser.add_argument("--goodput-deadline-s", type=float, default=None,
                        help="End-to-end sojourn deadline for the goodput gate. Measured sojourn "
                             "runs 3-10 s; 4 s puts the on-time fraction near 0.6.")
    parser.add_argument("--goodput-sigma-s", type=float, default=None,
                        help="Softness of the sojourn gate; wide enough that the slow end keeps "
                             "a gradient.")
    parser.add_argument("--goodput-ref-mbits", type=float, default=None,
                        help="Reference bits per agent-step for normalising the goodput term.")
    parser.add_argument("--completion-hinge-weight", type=float, default=None,
                        help="v13 constraint: weight on max(0, target - cumulative completed "
                             "fraction). Without it the goodput is maximised by serving only the "
                             "freshest task per link and letting the backlog rot.")
    parser.add_argument("--completion-hinge-target", type=float, default=None,
                        help="Cumulative completion fraction the hinge protects (default 0.90).")
    parser.add_argument("--workload-guard", action="store_true",
                        help="Add per-link and system-wide workload deficit penalties to the joint three-objective arm.")
    parser.add_argument("--workload-guard-v2", action="store_true",
                        help="Rebalance the three-objective arm toward delivered workload after the first guard pilot.")
    parser.add_argument("--uav-ssr-processing-rate", action="store_true",
                        help="Two-objective UAV arm: realized SSR plus team processed bits per second; no deadline or delay reward.")
    parser.add_argument("--processing-rate-weight", type=float, default=None,
                        help="Override the team processing-rate weight in the two-objective arm.")
    parser.add_argument("--uav-ssr-delay-rate-guard", action="store_true",
                        help="UAV SSR and service delay, with optional rate reward and arrival-based service guard.")
    parser.add_argument("--guard-rate-weight", type=float, default=None)
    parser.add_argument("--guard-delay-weight", type=float, default=None)
    parser.add_argument("--guard-arrival-weight", type=float, default=None)
    parser.add_argument("--guard-arrival-ratio", type=float, default=None)
    parser.add_argument("--guard-backlog-weight", type=float, default=None)
    parser.add_argument("--guard-task-obs-log-scale-mbits", type=float, default=None,
                        help="Log-scale UAV queue observations using this Mb scale; jammer state is unchanged.")
    parser.add_argument("--guard-secure-work", action="store_true",
                        help="Reward actual SSR times transmission time (secure semantic work).")
    parser.add_argument("--guard-queue-delay", action="store_true",
                        help="Replace selected-link service-time reward with queue-wide task-time cost.")
    parser.add_argument("--uav-queue-delay-reward", action="store_true",
                        help="Use the team FIFO task-occupancy clock as the latency term on top of the "
                             "v4 branch (LLM and no-LLM both allowed). Independent of the legacy guard arm.")
    parser.add_argument("--queue-delay-weight", type=float, default=None,
                        help="Weight of the queue-occupancy clock (stored as W_V4_DLY).")
    parser.add_argument("--queue-delay-ref-s", type=float, default=None,
                        help="Reference task sojourn in seconds for the queue-occupancy clock.")
    parser.add_argument("--queue-bias-beta", type=float, default=None,
                        help="Soft backlog factor in the MAPPO user-selection distribution.")
    parser.add_argument("--jammer-ckpt", type=Path, default=None)
    parser.add_argument("--uav-ckpt", type=Path, default=None)
    parser.add_argument("--jammer-lr", type=float, default=None)
    parser.add_argument("--p_jammer_max_w", type=float, default=None,
                        help="Override scene.jammer_max_power_w (jammer power ceiling). "
                             "evaluate_fixed_checkpoints.py forwards this so dose-scan "
                             "protocols are not silently evaluated at the legacy 1.0 W.")
    parser.add_argument("--reset-seed-stride", type=int, default=None)
    parser.add_argument("--jammer-signed-ssr-weight", type=float, default=None)
    parser.add_argument("--jammer-disable-ssr", action="store_true",
                        help="Controlled ablation: remove SSR from jammer reward; keep Bob/JSR/INR terms.")
    parser.add_argument("--eve-jam-gain-db", type=float, default=None,
                        help="Override scene Eve-side jammer attenuation for a controlled physics arm.")
    parser.add_argument(
        "--ssr-weight", type=float, default=None,
        help="Override reward.W_V4_SSR for a controlled reward-calibration run.",
    )
    parser.add_argument(
        "--disable-k-penalty", action="store_true",
        help="Set both V4 and V11 high-k reward penalties to zero; k still spans 1..20.",
    )
    parser.add_argument("--semantic-span", type=float, default=None,
                        help="Override reward.uav_v11_sim_span for the semantic hinge.")
    parser.add_argument("--semantic-weight", type=float, default=None,
                        help="Override reward.uav_v11_sim_w for the semantic hinge.")
    parser.add_argument(
        "--reward-json", type=str, default=None,
        help="Merge an arbitrary JSON object into the `reward` section, mirroring every "
             "key and value.  Used by the paired evaluator to replay the exact reward "
             "recipe of a finished run, so a new reward no longer needs a new CLI flag "
             "before it can be evaluated.",
    )
    args = parser.parse_args()

    # The training subprocess runs with ``cwd=research_v11/src``.  Resolve the
    # user-facing output directory before building the command so CSV/log paths
    # never silently land under ``src/research_v11`` when a relative path is
    # supplied.
    args.output_dir = args.output_dir.resolve()
    args.config = args.config.resolve()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.reward_json is not None:
        # Generic reward replay.  The paired evaluator reads the finished run's
        # protocol_resolved.json and feeds the reward block back verbatim, so an
        # arm can be re-evaluated even when its knobs were never given a CLI
        # flag.  Explicit flags below still win, because they are applied after
        # this merge.
        try:
            overlay = json.loads(args.reward_json)
        except json.JSONDecodeError as exc:
            parser.error(f"--reward-json is not valid JSON: {exc}")
        if not isinstance(overlay, dict):
            parser.error("--reward-json must decode to a JSON object")
        cfg.setdefault("reward", {}).update(overlay)
    if args.episodes is not None:
        cfg["training"]["max_train_episodes"] = args.episodes
    if args.max_steps is not None:
        cfg["scene"]["max_episode_steps"] = args.max_steps
    if args.checkpoint_every is not None:
        if args.checkpoint_every <= 0:
            parser.error("--checkpoint-every must be positive")
        cfg["logging"]["checkpoint_interval_episodes"] = args.checkpoint_every
    if args.save_initial_checkpoint and cfg["logging"]["checkpoint_interval_episodes"] <= 0:
        parser.error("--save-initial-checkpoint requires checkpoint saving")
    if args.eval_stochastic_uav and args.uav_ckpt is None:
        parser.error("--eval-stochastic-uav requires --uav-ckpt")
    if args.no_llm:
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = False
    if args.uav_only_llm:
        cfg["llm"]["use_llm_uav"] = True
        cfg["llm"]["use_llm_jammer"] = False
    if args.jammer_only_llm:
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = True
    if args.llm_update_interval is not None:
        if args.llm_update_interval <= 0:
            parser.error("--llm-update-interval must be positive")
        cfg["llm"]["refresh_interval_slots"] = int(args.llm_update_interval)
    if args.llm_max_tokens is not None:
        if args.llm_max_tokens <= 0:
            parser.error("--llm-max-tokens must be positive")
        cfg["llm"]["max_tokens"] = int(args.llm_max_tokens)
    if args.llm_base_url is not None:
        cfg["llm"]["base_url"] = str(args.llm_base_url)
    if args.llm_api_key_env is not None:
        cfg["llm"]["api_key_env"] = str(args.llm_api_key_env)

    # Quota is the binding constraint on long arms: every refresh is a full
    # request to the relay.  Spell out the cadence so a stray 20 never slips in
    # unnoticed (the historical argparse default was 20, i.e. four calls per
    # 80-slot episode, even though the config asked for two).
    if cfg["llm"]["use_llm_uav"] or cfg["llm"]["use_llm_jammer"]:
        _interval = int(cfg["llm"]["refresh_interval_slots"])
        _steps = int(cfg["scene"]["max_episode_steps"])
        if _interval <= 0:
            parser.error("llm.refresh_interval_slots must be positive")
        _at = [0] + list(range(_interval, _steps, _interval))
        _calls = len(_at)
        print(f"[LLM-CADENCE] refresh_interval_slots={_interval}, max_episode_steps={_steps} "
              f"-> {_calls} call(s)/episode at steps {_at}", flush=True)
        if _calls > 2:
            print(f"[LLM-CADENCE-WARN] {_calls} calls/episode. The macro plan is a coarse spatial "
                  f"hint, so any interval below {_steps // 2} slots burns quota without adding "
                  f"information; use {_steps // 2} for two calls.", flush=True)
    if args.delay_weight is not None:
        if args.delay_weight < 0.0:
            parser.error("--delay-weight must be non-negative")
        cfg["reward"]["W_V4_DLY"] = float(args.delay_weight)
    if args.disable_deadline_gate:
        cfg["reward"]["W_V10_GP"] = 0.0
    if args.gp_deadline_s is not None:
        if args.gp_deadline_s <= 0.0:
            parser.error("--gp-deadline-s must be positive")
        cfg["reward"]["uav_v10_gp_deadline_s"] = float(args.gp_deadline_s)
    if args.gp_sigma_s is not None:
        if args.gp_sigma_s <= 0.0:
            parser.error("--gp-sigma-s must be positive")
        cfg["reward"]["uav_v10_gp_sigma_s"] = float(args.gp_sigma_s)
    if args.goodput_weight is not None:
        if args.goodput_weight < 0.0:
            parser.error("--goodput-weight must be non-negative")
        cfg["reward"]["W_V13_GPUT"] = float(args.goodput_weight)
        if args.goodput_weight > 0.0:
            # The deadline-gated throughput and the goodput count the same bits
            # twice.  With the goodput active the gate must go, otherwise the
            # policy can keep buying delay with volume, and the explicit delay
            # objective is already encoded in the sojourn deadline.
            cfg["reward"]["W_V10_GP"] = 0.0
            cfg["reward"]["W_V4_DLY"] = 0.0
    if args.goodput_deadline_s is not None:
        if args.goodput_deadline_s <= 0.0:
            parser.error("--goodput-deadline-s must be positive")
        cfg["reward"]["uav_v13_deadline_s"] = float(args.goodput_deadline_s)
    if args.goodput_sigma_s is not None:
        if args.goodput_sigma_s <= 0.0:
            parser.error("--goodput-sigma-s must be positive")
        cfg["reward"]["uav_v13_sigma_s"] = float(args.goodput_sigma_s)
    if args.goodput_ref_mbits is not None:
        if args.goodput_ref_mbits <= 0.0:
            parser.error("--goodput-ref-mbits must be positive")
        cfg["reward"]["uav_v13_ref_bits"] = float(args.goodput_ref_mbits) * 1e6
    if args.completion_hinge_weight is not None:
        if args.completion_hinge_weight < 0.0:
            parser.error("--completion-hinge-weight must be non-negative")
        cfg["reward"]["W_V13_COMP"] = float(args.completion_hinge_weight)
    if args.completion_hinge_target is not None:
        if not 0.0 < args.completion_hinge_target <= 1.0:
            parser.error("--completion-hinge-target must be in (0, 1]")
        cfg["reward"]["uav_v13_comp_target"] = float(args.completion_hinge_target)
    if args.joint_three_objective_bob_power:
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = False
        cfg["reward"].update({
            "W_V4_SSR": 1.5, "W_V4_THR": 1.0, "W_V4_DLY": 1.0,
            "W_V10_GP": 0.0, "W_V4_ON_TIME": 2.0,
            "uav_v4_on_time_min": 0.90,
            "uav_v4_on_time_deadline_s": 0.30,
            "uav_v4_on_time_sigma_s": 0.06,
            "jammer_reward_mode": "bob_power",
            "jammer_phi_b_ref_msuts": 0.80,
            "jammer_reward_w_power_cost": 0.10,
            "jammer_reward_w_high_power": 0.20,
            "W_V4_K": 0.0, "uav_v11_k_w": 0.0,
        })
    if args.workload_guard:
        if not args.joint_three_objective_bob_power:
            parser.error("--workload-guard requires --joint-three-objective-bob-power")
        cfg["reward"].update({
            "W_V4_LOW_PROC": 1.5,
            "uav_v4_min_processed_bits": 800000.0,
            "W_V4_SYSTEM_DEFICIT": 1.0,
            "uav_v4_system_target_bits": 3200000.0,
        })
    if args.workload_guard_v2:
        if not args.workload_guard:
            parser.error("--workload-guard-v2 requires --workload-guard")
        cfg["reward"].update({
            "W_V4_THR": 2.5,
            "W_V4_DLY": 0.3,
            "W_V4_ON_TIME": 0.5,
            "W_V4_SYSTEM_DEFICIT": 2.0,
        })
    if args.uav_ssr_processing_rate:
        if args.joint_three_objective_bob_power or args.workload_guard or args.workload_guard_v2:
            parser.error("--uav-ssr-processing-rate cannot be combined with older reward arms")
        if args.delay_weight is not None:
            parser.error("--delay-weight is incompatible with --uav-ssr-processing-rate")
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = False
        cfg["reward"].update({
            "uav_two_rate_mode": True,
            "W_V4_SSR": 4.0,
            "uav_v4_ssr_ref_msuts": 0.03,
            "W_V4_THR": 0.0,
            "W_V4_TEAM_RATE": 1.0,
            "uav_v4_team_rate_ref_bps": 5.0e6,
            "W_V4_DLY": 0.0,
            "W_V9_TAU": 0.0,
            "W_V10_GP": 0.0,
            "W_V4_ON_TIME": 0.0,
            "W_V4_LOW_PROC": 0.0,
            "W_V4_SYSTEM_DEFICIT": 0.0,
            "W_V4_K": 0.0,
            "uav_v11_k_w": 0.0,
            "jammer_reward_mode": "bob_power",
            "jammer_phi_b_ref_msuts": 0.80,
            "jammer_reward_w_power_cost": 0.10,
            "jammer_reward_w_high_power": 0.20,
        })
    if args.processing_rate_weight is not None:
        if not args.uav_ssr_processing_rate or args.processing_rate_weight <= 0.0:
            parser.error("--processing-rate-weight requires the two-rate arm and a positive value")
        cfg["reward"]["W_V4_TEAM_RATE"] = float(args.processing_rate_weight)
    if args.uav_ssr_delay_rate_guard:
        if (args.joint_three_objective_bob_power or args.workload_guard
                or args.workload_guard_v2 or args.uav_ssr_processing_rate):
            parser.error("--uav-ssr-delay-rate-guard cannot combine with older reward arms")
        if args.delay_weight is not None or args.processing_rate_weight is not None:
            parser.error("use --guard-delay-weight and --guard-rate-weight for this arm")
        cfg["llm"]["use_llm_uav"] = False
        cfg["llm"]["use_llm_jammer"] = False
        cfg["reward"].update({
            "uav_ssr_delay_rate_mode": True,
            "W_V4_SSR": 4.0,
            "uav_v4_ssr_ref_msuts": 0.03,
            "W_V4_THR": 0.0,
            "W_V4_TEAM_RATE": 2.0,
            "uav_v4_team_rate_ref_bps": 5.0e6,
            "W_V4_DLY": 0.5,
            "uav_v4_delay_ref_s": 1.0,
            "W_V4_ARRIVAL_GUARD": 6.0,
            "uav_v4_arrival_guard_ratio": 0.88,
            "W_V4_BACKLOG": 0.0,
            "uav_v4_backlog_ref_bits": 50.0e6,
            "uav_task_obs_log_scale_bits": 0.0,
            "uav_v4_secure_work_mode": 0.0,
            "uav_queue_delay_reward_mode": 0.0,
            "uav_queue_delay_ref_s": 10.0,
            "W_V9_TAU": 0.0,
            "W_V10_GP": 0.0,
            "W_V4_ON_TIME": 0.0,
            "W_V4_LOW_PROC": 0.0,
            "W_V4_SYSTEM_DEFICIT": 0.0,
            "W_V4_K": 0.0,
            "uav_v11_k_w": 0.0,
            "jammer_reward_mode": "bob_power",
            "jammer_phi_b_ref_msuts": 0.80,
            "jammer_reward_w_power_cost": 0.10,
            "jammer_reward_w_high_power": 0.20,
        })
        if args.guard_rate_weight is not None:
            cfg["reward"]["W_V4_TEAM_RATE"] = args.guard_rate_weight
        if args.guard_delay_weight is not None:
            cfg["reward"]["W_V4_DLY"] = args.guard_delay_weight
        if args.guard_arrival_weight is not None:
            cfg["reward"]["W_V4_ARRIVAL_GUARD"] = args.guard_arrival_weight
        if args.guard_arrival_ratio is not None:
            cfg["reward"]["uav_v4_arrival_guard_ratio"] = args.guard_arrival_ratio
        if args.guard_backlog_weight is not None:
            cfg["reward"]["W_V4_BACKLOG"] = args.guard_backlog_weight
        if args.guard_task_obs_log_scale_mbits is not None:
            if args.guard_task_obs_log_scale_mbits <= 0:
                parser.error("--guard-task-obs-log-scale-mbits must be positive")
            cfg["reward"]["uav_task_obs_log_scale_bits"] = (
                args.guard_task_obs_log_scale_mbits * 1.0e6)
        if args.guard_secure_work:
            cfg["reward"]["uav_v4_secure_work_mode"] = 1.0
            # 1000 secure semantic units delivered in one slot is the reference.
            cfg["reward"]["uav_v4_ssr_ref_msuts"] = 0.001
        if args.guard_queue_delay:
            cfg["reward"]["uav_queue_delay_reward_mode"] = 1.0
    if args.queue_bias_beta is not None:
        if args.queue_bias_beta < 0:
            parser.error("--queue-bias-beta must be nonnegative")
        if float(cfg["reward"].get("uav_task_obs_log_scale_bits", 0.0)) > 0:
            parser.error("queue bias currently requires linear queue observations")
        cfg["training"]["queue_bias_beta"] = args.queue_bias_beta
    if args.ssr_weight is not None:
        if args.ssr_weight <= 0.0:
            parser.error("--ssr-weight must be positive")
        cfg["reward"]["W_V4_SSR"] = float(args.ssr_weight)
    if args.uav_queue_delay_reward:
        cfg["reward"]["uav_queue_delay_reward_mode"] = 1.0
        if args.queue_delay_weight is not None:
            if args.queue_delay_weight <= 0.0:
                parser.error("--queue-delay-weight must be positive")
            cfg["reward"]["W_V4_DLY"] = float(args.queue_delay_weight)
        if float(cfg["reward"].get("W_V4_DLY", 0.0)) <= 0.0:
            parser.error("--uav-queue-delay-reward needs a positive W_V4_DLY / --queue-delay-weight")
    if args.queue_delay_ref_s is not None:
        if not args.uav_queue_delay_reward:
            parser.error("--queue-delay-ref-s requires --uav-queue-delay-reward")
        if args.queue_delay_ref_s <= 0.0:
            parser.error("--queue-delay-ref-s must be positive")
        cfg["reward"]["uav_queue_delay_ref_s"] = float(args.queue_delay_ref_s)
    if args.disable_k_penalty:
        cfg["reward"]["W_V4_K"] = 0.0
        cfg["reward"]["uav_v11_k_w"] = 0.0
    if args.semantic_span is not None:
        if args.semantic_span <= 0.0:
            parser.error("--semantic-span must be positive")
        cfg["reward"]["uav_v11_sim_span"] = float(args.semantic_span)
    if args.semantic_weight is not None:
        if args.semantic_weight < 0.0:
            parser.error("--semantic-weight must be nonnegative")
        cfg["reward"]["uav_v11_sim_w"] = float(args.semantic_weight)
    if args.jammer_lr is not None:
        if args.jammer_lr <= 0.0:
            parser.error("--jammer-lr must be positive")
        cfg["jammer_training"]["learning_rate"] = float(args.jammer_lr)
    if args.p_jammer_max_w is not None:
        if args.p_jammer_max_w <= 0.0:
            parser.error("--p_jammer_max_w must be positive")
        cfg.setdefault("scene", {})["jammer_max_power_w"] = float(args.p_jammer_max_w)
    if args.reset_seed_stride is not None:
        if args.reset_seed_stride < 0:
            parser.error("--reset-seed-stride must be non-negative")
        cfg["training"]["reset_seed_stride"] = int(args.reset_seed_stride)
    if args.jammer_signed_ssr_weight is not None:
        if args.jammer_signed_ssr_weight < 0.0:
            parser.error("--jammer-signed-ssr-weight must be non-negative")
        cfg["reward"]["jammer_reward_w_signed_ssr"] = float(
            args.jammer_signed_ssr_weight
        )
    if args.jammer_disable_ssr:
        cfg["reward"]["jammer_reward_disable_ssr"] = 1.0
    if args.eve_jam_gain_db is not None:
        cfg.setdefault("scene", {})["eve_jam_gain_db"] = float(args.eve_jam_gain_db)
    if args.workload_guard:
        for key in ("W_V4_LOW_PROC", "W_V4_SYSTEM_DEFICIT"):
            if float(cfg["reward"].get(key, 0.0)) <= 0.0:
                parser.error(f"--workload-guard requires positive {key}")
    if args.uav_ssr_processing_rate:
        rw = cfg["reward"]
        disabled = ("W_V4_THR", "W_V4_DLY", "W_V9_TAU", "W_V10_GP",
                    "W_V4_ON_TIME", "W_V4_LOW_PROC", "W_V4_SYSTEM_DEFICIT",
                    "W_V4_K", "uav_v11_k_w")
        if any(float(rw.get(key, 0.0)) != 0.0 for key in disabled):
            parser.error("two-rate arm has an active legacy reward term")
        if not (float(rw["W_V4_SSR"]) > 0 and float(rw["W_V4_TEAM_RATE"]) > 0):
            parser.error("both SSR and processing-rate weights must be positive")
        if cfg["llm"]["use_llm_uav"] or cfg["llm"]["use_llm_jammer"]:
            parser.error("two-rate no-LLM arm must disable both LLM priors")
    if args.uav_ssr_delay_rate_guard:
        rw = cfg["reward"]
        disabled = ("W_V4_THR", "W_V9_TAU", "W_V10_GP", "W_V4_ON_TIME",
                    "W_V4_LOW_PROC", "W_V4_SYSTEM_DEFICIT", "W_V4_K", "uav_v11_k_w")
        if any(float(rw.get(key, 0.0)) != 0.0 for key in disabled):
            parser.error("SSR-delay arm has an active obsolete reward term")
        if not (float(rw["W_V4_SSR"]) > 0 and float(rw["W_V4_DLY"]) > 0
                and float(rw["W_V4_TEAM_RATE"]) >= 0
                and float(rw["W_V4_ARRIVAL_GUARD"]) >= 0
                and float(rw["W_V4_BACKLOG"]) >= 0
                and (float(rw["W_V4_ARRIVAL_GUARD"]) > 0
                     or float(rw["W_V4_BACKLOG"]) > 0
                     or float(rw["uav_queue_delay_reward_mode"]) > 0)
                and 0 < float(rw["uav_v4_arrival_guard_ratio"]) <= 1):
            parser.error("SSR-delay weights or arrival guard are invalid")
        if cfg["llm"]["use_llm_uav"] or cfg["llm"]["use_llm_jammer"]:
            parser.error("SSR-delay arm requires no LLM")
    elif args.guard_secure_work or args.guard_queue_delay or any(x is not None for x in (args.guard_rate_weight, args.guard_delay_weight,
                                     args.guard_arrival_weight, args.guard_arrival_ratio,
                                     args.guard_backlog_weight,
                                     args.guard_task_obs_log_scale_mbits)):
        parser.error("--guard-* overrides require --uav-ssr-delay-rate-guard")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "protocol_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    command = build_command(cfg, args.output_dir, args.seed)
    if getattr(args, "oracle_prior", False):
        command.append("--oracle_prior")
    if args.save_initial_checkpoint:
        command.append("--save_initial_ckpt")
    if args.eval_stochastic_uav:
        command.append("--eval_stochastic_uav")
    if args.jammer_ckpt is not None:
        ckpt = args.jammer_ckpt
        if not ckpt.is_absolute():
            ckpt = (Path.cwd() / ckpt).resolve()
        command.extend(["--jammer_ckpt", str(ckpt)])
    if args.uav_ckpt is not None:
        ckpt = args.uav_ckpt
        if not ckpt.is_absolute():
            ckpt = (Path.cwd() / ckpt).resolve()
        command.extend(["--uav_ckpt", str(ckpt)])
    if args.stop_after is not None:
        # Keeps the cosine lr schedule of the full-length run, so a short probe
        # arm is comparable with the real one instead of jumping to eta_min.
        command.extend(["--stop_after_episodes", str(int(args.stop_after))])
    return subprocess.call(command, cwd=str(SRC), env=env)


if __name__ == "__main__":
    raise SystemExit(main())

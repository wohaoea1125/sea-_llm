#!/usr/bin/env python
"""v78 selective-distillation launcher (zero API; rule teacher = zone_soft).

Arms
----
  A : plain MAPPO, no teacher (selective_distill=off, beta_kl=0, alpha_prior=0)
  B : MAPPO + UNCONDITIONAL rule one-hot distillation, beta_kl=0.3, gate=1
  C : MAPPO + REWARD-AWARE TEAM GATE (H=10 counterfactual DeltaG > 0), beta_kl=0.3
  D : MAPPO + UNCONDITIONAL rule one-hot distillation, beta_kl=0.1905
      (= 0.3 * 0.635, matches the v77 C-arm average distillation weight;
      effective-loss ratio 0.564/0.891=0.633 would give 0.1899, same value)
  E : MAPPO + RANDOM TEAM GATE, beta_kl=0.3.  Gate bit is a private-RNG
      Bernoulli draw with a pre-registered per-episode acceptance probability
      schedule matched to the v77 C-arm profile (200 eps; mean 0.635).
      No counterfactual rollout, all other code paths identical to B/C/F.
  F : MAPPO + REWARD-AWARE TEAM GATE (same as C), beta_kl=0.1

Shared protocol: identical to v77 (run_v77_distill.py): v53 reward, seed=0,
80 slots/ep, 200 episodes (LR schedule max_train_episodes=2000), frozen DDQN
jammer ckpt_ep00800.pt (argmax), alpha_prior=0, uav_prior_mode=kl_regularization,
filter_horizon=10, filter_margin=0, filter_interval=40, teacher_refresh_interval=40,
zone_soft stubbed LLM (zero API), checkpoints every 10 episodes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M              # noqa: E402
from llm_joint_planner import LLMJointPlanner  # noqa: E402
from prior_audition import make_stub          # noqa: E402
from run_train import build_command           # noqa: E402

BASE_CFG = ROOT / "configs" / "v55_llm_v53_2000_seed0.json"
JAMMER_CKPT = ROOT / "runs" / "v53_efly_w10_2000_seed0" / "ckpt" / "ckpt_ep00800.pt"
SCHEDULE_PATH = ROOT / "reports" / "v78_2026-12-16" / "random_gate_schedule.json"

ARM_SPECS = {
    "A": {"mode": "off",     "beta": 0.0},
    "B": {"mode": "uncond",  "beta": 0.3},
    "C": {"mode": "gated",   "beta": 0.3},
    "D": {"mode": "uncond",  "beta": 0.1905},
    "E": {"mode": "random",  "beta": 0.3},
    "F": {"mode": "gated",   "beta": 0.1},
}
ARM_TO_MODE = {k: v["mode"] for k, v in ARM_SPECS.items()}


def make_arm_cfg(arm: str, episodes: int = 200, beta_kl: float | None = None,
                 ckpt_every: int = 10, base_cfg: Path | None = None,
                 experiment_prefix: str = "v78") -> dict:
    spec = ARM_SPECS[arm]
    if beta_kl is None:
        beta_kl = float(spec["beta"])
    cfg = json.loads(Path(base_cfg or BASE_CFG).read_text(encoding="utf-8"))
    algo = cfg["algorithm"]
    llm = cfg["llm"]
    train = cfg["training"]
    train["max_train_episodes"] = 2000
    llm["use_llm_uav"] = True
    llm["use_llm_jammer"] = False
    llm["refresh_interval_slots"] = 40
    algo["uav_prior_mode"] = "kl_regularization"
    algo["uav_prior_alpha"] = 0.0
    algo["uav_prior_alpha_end"] = 0.0
    algo["uav_prior_beta_start"] = float(beta_kl) if spec["mode"] != "off" else 0.0
    algo["jammer_prior_mix_start"] = 0.0
    algo["jammer_prior_mix_end"] = 0.0
    for k in ("prior_rank_top1", "prior_rank_topk", "prior_mutex_dist",
              "uav_prior_alpha_warmup_episodes", "uav_prior_alpha_ramp_episodes",
              "uav_prior_alpha_decay_episodes", "llm_delay_episodes",
              "uav_prior_alpha_decay_shape", "uav_prior_alpha_knee",
              "uav_prior_alpha_knee_frac"):
        algo.pop(k, None)
    cfg.setdefault("logging", {})["checkpoint_interval_episodes"] = int(ckpt_every)
    cfg["experiment_name"] = f"{experiment_prefix}_{arm}_{Path(base_cfg or BASE_CFG).stem}"
    return cfg


def build_v78_args(arm: str, out_dir, seed: int = 0, episodes: int = 200,
                   beta_kl: float | None = None, filter_horizon: int = 10,
                   filter_margin: float = 0.0, filter_interval: int = 40,
                   ckpt_every: int = 10, base_cfg: Path | None = None,
                   jammer_ckpt: Path | None = JAMMER_CKPT, uav_ckpt: str = "",
                   stub_teacher: bool = True, save_cfg: bool = True,
                   grad_diag: bool = False,
                   random_gate_schedule: Path | None = None,
                   random_gate_seed: int = 20261216,
                   experiment_prefix: str = "v78"):
    spec = ARM_SPECS[arm]
    if beta_kl is None:
        beta_kl = float(spec["beta"])
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_arm_cfg(arm, episodes=episodes, beta_kl=beta_kl,
                       ckpt_every=ckpt_every, base_cfg=base_cfg,
                       experiment_prefix=experiment_prefix)
    cfg.setdefault("v78", {})
    cmd = build_command(cfg, out, int(seed))
    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0]] + cmd[2:]
        args = M.load_args()
    finally:
        sys.argv = saved_argv
    args.output_dir = str(out)
    args.log_path = str(out)
    args.stop_after_episodes = int(episodes)
    args.beta_kl = float(beta_kl) if spec["mode"] != "off" else 0.0
    args.alpha_prior = 0.0
    args.selective_distill = spec["mode"]
    args.filter_horizon = int(filter_horizon)
    args.filter_margin = float(filter_margin)
    args.filter_interval = int(filter_interval)
    args.teacher_refresh_interval = int(filter_interval)
    args.save_ckpt_every = int(ckpt_every)
    args.jammer_ckpt = str(jammer_ckpt) if jammer_ckpt is not None else ""
    args.uav_ckpt = str(uav_ckpt or "")
    args.grad_diag = bool(grad_diag)
    sched_p = None
    if spec["mode"] == "random":
        sched_p = Path(random_gate_schedule) if random_gate_schedule else SCHEDULE_PATH
        args.random_gate_schedule = str(sched_p)
    else:
        args.random_gate_schedule = ""
    args.random_gate_seed = int(random_gate_seed)

    if stub_teacher:
        LLMJointPlanner.generate_joint_plan = make_stub("zone_soft")  # type: ignore[method-assign]

    # Same seeding as the official entrypoint __main__ and run_v77_distill:
    # must happen before the Runner builds env/networks.
    M.base.set_global_seeds(int(seed))

    rec = {
        "arm": arm, "mode": args.selective_distill, "seed": int(seed),
        "episodes": int(episodes), "max_train_episodes_schedule": 2000,
        "beta_kl": float(args.beta_kl),
        "alpha_prior": float(args.alpha_prior),
        "uav_prior_mode": args.uav_prior_mode,
        "filter_horizon": int(filter_horizon),
        "filter_margin": float(filter_margin),
        "filter_interval": int(filter_interval),
        "teacher_refresh_interval": int(filter_interval),
        "gate_steps_1indexed": [s for s in range(1, int(args.max_episode_steps) + 1)
                                if (s - 1) % int(filter_interval) == 0],
        "teacher": "zone_soft rule stub (prior_audition.make_stub) -- zero LLM API",
        "jammer_ckpt": args.jammer_ckpt,
        "jammer_frozen": bool(args.jammer_ckpt),
        "uav_ckpt": args.uav_ckpt,
        "ckpt_every": int(ckpt_every),
        "base_cfg": str(base_cfg or BASE_CFG),
        "grad_diag": bool(grad_diag),
        "random_gate_schedule": args.random_gate_schedule,
        "random_gate_seed": int(random_gate_seed),
        "resolved_command": cmd,
    }
    if save_cfg:
        (out / f"{experiment_prefix}_config.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return args, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARM_SPECS.keys()), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--beta-kl", type=float, default=None,
                    help="override beta (default: arm spec)")
    ap.add_argument("--filter-horizon", type=int, default=10)
    ap.add_argument("--filter-margin", type=float, default=0.0)
    ap.add_argument("--filter-interval", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--uav-ckpt", type=str, default="")
    ap.add_argument("--jammer-ckpt", type=str, default=str(JAMMER_CKPT))
    ap.add_argument("--grad-diag", action="store_true", default=False)
    ap.add_argument("--random-gate-schedule", type=str, default="")
    ap.add_argument("--random-gate-seed", type=int, default=20261216)
    a = ap.parse_args()
    args, rec = build_v78_args(
        a.arm, a.out, seed=a.seed, episodes=a.episodes, beta_kl=a.beta_kl,
        filter_horizon=a.filter_horizon, filter_margin=a.filter_margin,
        filter_interval=a.filter_interval, ckpt_every=a.ckpt_every,
        jammer_ckpt=Path(a.jammer_ckpt) if a.jammer_ckpt else None,
        uav_ckpt=a.uav_ckpt, stub_teacher=True, save_cfg=True, grad_diag=a.grad_diag,
        random_gate_schedule=(Path(a.random_gate_schedule) if a.random_gate_schedule else None),
        random_gate_seed=a.random_gate_seed)
    print(f"[v78] arm={a.arm} mode={args.selective_distill} beta_kl={args.beta_kl} "
          f"episodes={a.episodes} out={args.output_dir} jammer={args.jammer_ckpt} "
          f"alpha={args.alpha_prior} grad_diag={args.grad_diag}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
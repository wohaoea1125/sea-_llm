#!/usr/bin/env python
"""v77 selective-distillation launcher (zero API; rule teacher = zone_soft).

Arms
----
  A : plain MAPPO, no teacher (selective_distill=off, beta_kl=0, alpha_prior=0)
  B : MAPPO + UNCONDITIONAL rule one-hot distillation (gate = 1 on every
      validated teacher joint action at slots 0 and 40 of every episode)
  C : MAPPO + TEAM-LEVEL GATED rule one-hot distillation (gate = 1 iff the
      H=10 counterfactual team return DeltaG = G_teacher - G_student > delta)

Shared protocol (pre-registered 2026-12-16, experiment_log section 81)
-----------------------------------------------------------------------
* Environment, reward (v53), MAPPO hyper-parameters: from
  configs/v55_llm_v53_2000_seed0.json with algorithm modifications below only.
* seed=0, 80 slots/episode, 200 episodes (stop_after_episodes=200; the LR /
  entropy schedule keeps max_train_episodes=2000, exactly like the earlier
  short arms live_A0/live_B/live_C and the audition arms).
* beta_kl = 0.3 (constant in B/C, no 1-ep/N anneal), alpha_prior = 0,
  uav_prior_mode = kl_regularization (legacy prior-KL channel disabled when
  selective distillation is on), filter_horizon=10, filter_margin=0,
  filter_interval=40, teacher_refresh_interval=40 (= llm refresh interval).
* Frozen DDQN jammer: runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt
  (argmax, no updates, jammer prior beta = 0).
* ZERO LLM API: LLMJointPlanner.generate_joint_plan is stubbed to the
  zone_soft rule teacher (prior_audition.make_stub("zone_soft")).
* Checkpoints every 10 episodes (ep 10 ... 200).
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

ARM_TO_MODE = {"A": "off", "B": "uncond", "C": "gated"}


def make_arm_cfg(arm: str, episodes: int = 200, beta_kl: float = 0.3,
                 ckpt_every: int = 10, base_cfg: Path | None = None,
                 dropout_free: bool = True) -> dict:
    cfg = json.loads(Path(base_cfg or BASE_CFG).read_text(encoding="utf-8"))
    algo = cfg["algorithm"]
    llm = cfg["llm"]
    train = cfg["training"]
    # keep LR / entropy schedule horizon identical to the historical arms
    train["max_train_episodes"] = 2000
    llm["use_llm_uav"] = True
    llm["use_llm_jammer"] = False
    llm["refresh_interval_slots"] = 40
    # pure Actor on-policy sampling: no behavior mixture, no alpha
    algo["uav_prior_mode"] = "kl_regularization"
    algo["uav_prior_alpha"] = 0.0
    algo["uav_prior_alpha_end"] = 0.0
    algo["uav_prior_beta_start"] = float(beta_kl) if arm in ("B", "C") else 0.0
    # jammer prior channel off (frozen jammer = pure Q argmax)
    algo["jammer_prior_mix_start"] = 0.0
    algo["jammer_prior_mix_end"] = 0.0
    for k in ("prior_rank_top1", "prior_rank_topk", "prior_mutex_dist",
              "uav_prior_alpha_warmup_episodes", "uav_prior_alpha_ramp_episodes",
              "uav_prior_alpha_decay_episodes", "llm_delay_episodes",
              "uav_prior_alpha_decay_shape", "uav_prior_alpha_knee",
              "uav_prior_alpha_knee_frac"):
        algo.pop(k, None)
    cfg.setdefault("logging", {})["checkpoint_interval_episodes"] = int(ckpt_every)
    cfg["experiment_name"] = f"v77_{arm}_{Path(base_cfg or BASE_CFG).stem}"
    return cfg


def build_v77_args(arm: str, out_dir, seed: int = 0, episodes: int = 200,
                   beta_kl: float = 0.3, filter_horizon: int = 10,
                   filter_margin: float = 0.0, filter_interval: int = 40,
                   ckpt_every: int = 10, base_cfg: Path | None = None,
                   jammer_ckpt: Path | None = JAMMER_CKPT, uav_ckpt: str = "",
                   stub_teacher: bool = True, save_cfg: bool = True):
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_arm_cfg(arm, episodes=episodes, beta_kl=beta_kl,
                       ckpt_every=ckpt_every, base_cfg=base_cfg)
    cfg.setdefault("v77", {})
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
    args.beta_kl = float(beta_kl) if arm in ("B", "C") else 0.0
    args.alpha_prior = 0.0
    args.selective_distill = ARM_TO_MODE[arm]
    args.filter_horizon = int(filter_horizon)
    args.filter_margin = float(filter_margin)
    args.filter_interval = int(filter_interval)
    args.teacher_refresh_interval = int(filter_interval)
    args.save_ckpt_every = int(ckpt_every)
    args.jammer_ckpt = str(jammer_ckpt) if jammer_ckpt is not None else ""
    args.uav_ckpt = str(uav_ckpt or "")

    if stub_teacher:
        LLMJointPlanner.generate_joint_plan = make_stub("zone_soft")  # type: ignore[method-assign]

    # Same seeding as the official entrypoint __main__ (mappo_train_v17_LLM.py):
    # must happen before the Runner builds env/networks, otherwise every arm
    # would start from a different random initialisation.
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
        "resolved_command": cmd,
    }
    if save_cfg:
        (out / "v77_config.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return args, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--beta-kl", type=float, default=0.3)
    ap.add_argument("--filter-horizon", type=int, default=10)
    ap.add_argument("--filter-margin", type=float, default=0.0)
    ap.add_argument("--filter-interval", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--uav-ckpt", type=str, default="")
    ap.add_argument("--jammer-ckpt", type=str, default=str(JAMMER_CKPT))
    a = ap.parse_args()
    args, rec = build_v77_args(
        a.arm, a.out, seed=a.seed, episodes=a.episodes, beta_kl=a.beta_kl,
        filter_horizon=a.filter_horizon, filter_margin=a.filter_margin,
        filter_interval=a.filter_interval, ckpt_every=a.ckpt_every,
        jammer_ckpt=Path(a.jammer_ckpt) if a.jammer_ckpt else None,
        uav_ckpt=a.uav_ckpt, stub_teacher=True, save_cfg=True)
    print(f"[v77] arm={a.arm} mode={args.selective_distill} beta_kl={args.beta_kl} "
          f"episodes={a.episodes} out={args.output_dir} jammer={args.jammer_ckpt} "
          f"beta_prior={args.beta_kl} alpha={args.alpha_prior}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
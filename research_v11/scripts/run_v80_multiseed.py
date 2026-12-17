#!/usr/bin/env python
"""v80 multi-seed validation of annealed teacher distillation (zero API).

Arms
----
  A      : plain MAPPO from scratch (ep1..2000), no teacher, no distillation.
  FDecay : from scratch (ep1..2000)
             ep1..200   gated selective one-hot distillation, beta=0.1
             ep201..499 beta linear 0.1 -> 0
             ep500..2000 beta=0; teacher/BC/counterfactual fully skipped.

Everything else is identical to v79/v78-F: v53 reward, 80 slots/episode,
frozen DDQN v53 ep800, zone_soft rule stub, alpha_prior=0, H=10, margin=0,
gate interval 40, team reward, PPO hyperparameters and T_max=2000 cosine LR.
No warm start and no checkpoint initialization from previous experiments.
Seeds are paired: A and FDecay at the same seed use identical initialisation
and RNG protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
import run_v78_distill as V78   # noqa: E402

FINAL_EPISODE = 2000
MILESTONES = "100,200,300,400,500,750,1000,1250,1500,1750,2000"


def _default_out(arm: str, seed: int) -> Path:
    return ROOT / "runs" / f"v80_{arm}_seed{seed}"


def build_v80_args(arm: str, out_dir=None, seed: int = 0, stop_after: int = 0,
                   ckpt_every: int = 100, milestones: str = MILESTONES,
                   grad_diag_every: int = 1, final_episode: int = FINAL_EPISODE,
                   save_cfg: bool = True):
    if arm not in ("A", "FDecay"):
        raise ValueError(f"v80 arm must be A or FDecay, got {arm!r}")
    out = Path(out_dir) if out_dir is not None else _default_out(arm, seed)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    base_arm = "A" if arm == "A" else "F"
    args, rec = V78.build_v78_args(
        base_arm, out, seed=int(seed), episodes=200, ckpt_every=int(ckpt_every),
        experiment_prefix="v80")
    args.start_episode = 1
    args.max_train_episodes = int(final_episode)
    args.stop_after_episodes = int(stop_after)
    args.warm_start_ckpt = ""
    args.warm_start_scheduler_steps = 0
    args.warm_start_ret_std = 0.0
    args.warm_start_restore_optimizer = False
    args.save_full_state = True
    args.save_ckpt_every = int(ckpt_every)
    args.ckpt_milestones = str(milestones or "")
    args.grad_diag = True
    args.grad_diag_every_updates = int(grad_diag_every)
    if arm == "FDecay":
        args.beta_decay_start_episode = 200
        args.beta_decay_end_episode = 500
        args.selective_distill = "gated"
        args.beta_kl = 0.1
    else:
        args.beta_decay_start_episode = 0
        args.beta_decay_end_episode = 0
        args.selective_distill = "off"
        args.beta_kl = 0.0
    args.alpha_prior = 0.0

    rec.update({
        "v80": True, "arm": arm, "base_v78_arm": base_arm,
        "seed": int(seed),
        "protocol": "from_scratch_no_warm_start",
        "start_episode": 1,
        "max_train_episodes": int(final_episode),
        "stop_after_episodes": int(stop_after),
        "warm_start_ckpt": "",
        "warm_start_ret_std": 0.0,
        "save_full_state": True,
        "ckpt_milestones": str(milestones or ""),
        "save_ckpt_every": int(ckpt_every),
        "grad_diag": True,
        "grad_diag_every_updates": int(grad_diag_every),
        "beta_decay_start_episode": int(args.beta_decay_start_episode),
        "beta_decay_end_episode": int(args.beta_decay_end_episode),
        "mode": args.selective_distill,
        "beta_kl_start": float(args.beta_kl),
        "training_budget": int(final_episode),
        "steps_per_episode": int(args.max_episode_steps),
        "jammer_ckpt": str(args.jammer_ckpt),
        "teacher": "zone_soft rule stub (zero API)",
        "alpha_prior": 0.0,
        "filter_horizon": int(args.filter_horizon),
        "filter_margin": float(args.filter_margin),
        "filter_interval": int(args.filter_interval),
        "teacher_refresh_interval": int(args.teacher_refresh_interval),
        "lr_schedule": "cosine T_max=max_train_episodes=2000 (same as v78/v79)",
    })
    if save_cfg:
        (out / "v80_config.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return args, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "FDecay"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--milestones", default=MILESTONES)
    ap.add_argument("--grad-diag-every", type=int, default=1)
    ap.add_argument("--final-episode", type=int, default=FINAL_EPISODE)
    a = ap.parse_args()
    out = Path(a.out) if a.out else _default_out(a.arm, a.seed)
    args, rec = build_v80_args(
        a.arm, out_dir=out, seed=a.seed, stop_after=a.stop_after,
        ckpt_every=a.ckpt_every, milestones=a.milestones,
        grad_diag_every=a.grad_diag_every, final_episode=a.final_episode)
    print(f"[v80] arm={a.arm} seed={a.seed} mode={args.selective_distill} "
          f"beta_start={args.beta_kl} decay={args.beta_decay_start_episode}->{args.beta_decay_end_episode} "
          f"episodes=1..{args.max_train_episodes} stop_after={args.stop_after_episodes} "
          f"lr_Tmax={args.max_train_episodes} out={args.output_dir}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
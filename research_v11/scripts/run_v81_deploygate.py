#!/usr/bin/env python
"""v81 DeployGate launcher (deployment-consistent counterfactual gate).

Arm: DeployGate = FDecay protocol with gate branches evaluated under the
deployment-consistent deterministic protocol:
  gate = 1[ G_teacher_deploy - G_student_greedy_deploy > 0 ]
  ep1..200   beta=0.1
  ep201..499 beta linear 0.1 -> 0
  ep500..    beta=0, teacher/BC/counterfactual skipped
Training action remains the real on-policy sampled action; teacher action is
never written to the PPO buffer; H=10, interval 40, one counterfactual pair,
zone_soft rule teacher, alpha_prior=0, frozen v53 ep800 DDQN, seed pairing with
v80 A/FDecay initialisation and training budget.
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
import run_v80_multiseed as V80   # noqa: E402


def default_out(seed: int, tag: str = "") -> Path:
    name = f"v81_DeployGate_seed{seed}" + (f"_{tag}" if tag else "")
    return ROOT / "runs" / name


def build_v81_args(seed: int, out_dir=None, stop_after: int = 0,
                   final_episode: int = 2000, start_episode: int = 1,
                   warm_start_ckpt: str = "", ckpt_every: int = 100,
                   milestones: str = V80.MILESTONES, grad_diag_every: int = 1,
                   experiment_prefix: str = "v81"):
    out = Path(out_dir) if out_dir is not None else default_out(seed)
    if not out.is_absolute():
        out = ROOT / out
    args, rec = V80.build_v80_args(
        "FDecay", out_dir=out, seed=int(seed), stop_after=int(stop_after),
        ckpt_every=int(ckpt_every), milestones=milestones,
        grad_diag_every=int(grad_diag_every), final_episode=int(final_episode),
        save_cfg=False)
    args.selective_distill = "deploy_gated"
    args.start_episode = int(start_episode)
    args.max_train_episodes = int(final_episode)
    args.stop_after_episodes = int(stop_after)
    args.warm_start_ckpt = str(warm_start_ckpt or "")
    args.warm_start_restore_full_state = bool(warm_start_ckpt)
    args.warm_start_restore_optimizer = False
    args.warm_start_scheduler_steps = 0
    args.warm_start_ret_std = 0.0
    args.save_full_state = True
    rec.update({
        "v81": True,
        "arm": "DeployGate",
        "protocol": ("strict_full_state_resume" if warm_start_ckpt
                     else "from_scratch_no_warm_start"),
        "start_episode": int(start_episode),
        "max_train_episodes": int(final_episode),
        "stop_after_episodes": int(stop_after),
        "warm_start_ckpt": str(warm_start_ckpt or ""),
        "warm_start_restore_full_state": bool(warm_start_ckpt),
        "save_full_state": True,
        "mode": "deploy_gated",
        "selective_distill": "deploy_gated",
        "gate_protocol": "deployment_consistent_greedy_det_CRN",
        "gate_metric": "delta_G_deploy_teacher_vs_student_greedy",
        "beta_decay_start_episode": 200,
        "beta_decay_end_episode": 500,
        "beta_kl_start": 0.1,
        "filter_horizon": int(args.filter_horizon),
        "filter_margin": float(args.filter_margin),
        "filter_interval": int(args.filter_interval),
        "teacher_refresh_interval": int(args.teacher_refresh_interval),
        "training_budget": int(final_episode),
        "steps_per_episode": int(args.max_episode_steps),
        "lr_schema": "cosine T_max=max_train_episodes (identical to v80)",
        "seed_pairing": "same seed as v80 A/FDecay; no old ckpt as init",
    })
    (out / "v81_config.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return args, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--final-episode", type=int, default=2000)
    ap.add_argument("--start-episode", type=int, default=1)
    ap.add_argument("--warm-start-ckpt", type=str, default="")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--milestones", default=V80.MILESTONES)
    ap.add_argument("--grad-diag-every", type=int, default=1)
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else default_out(a.seed, a.tag)
    args, rec = build_v81_args(
        a.seed, out_dir=out, stop_after=a.stop_after,
        final_episode=a.final_episode, start_episode=a.start_episode,
        warm_start_ckpt=a.warm_start_ckpt, ckpt_every=a.ckpt_every,
        milestones=a.milestones, grad_diag_every=a.grad_diag_every)
    print(f"[v81] DeployGate seed={a.seed} mode={args.selective_distill} "
          f"episodes={args.start_episode}..{args.max_train_episodes} "
          f"stop_after={args.stop_after_episodes} resume={args.warm_start_ckpt or 'none'} "
          f"out={args.output_dir}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
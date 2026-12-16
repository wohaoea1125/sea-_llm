#!/usr/bin/env python
"""v79 long-horizon launcher: warm start from ep200 ckpts and train to ep2000 (zero API).

Arms
----
  A      : plain MAPPO, no teacher; warm start v77_A ep200
  F      : MAPPO + gated selective one-hot distillation, beta=0.1 fixed;
           warm start v78_F ep200
  FOff   : teacher withdrawn immediately at ep201 (beta=0, mode=off -> no
           gating, no counterfactual, no BC); warm start v78_F ep200
  FDecay : teacher beta linearly decays 0.1 -> 0 over ep201..ep500, then
           teacher/gating/CF fully skipped for ep501..ep2000; warm start v78_F ep200
  D      : unconditional weak distillation beta=0.1905; warm start v78_D ep200
  C      : gated selective distillation beta=0.3; warm start v77_C ep200

WARM-START PROTOCOL (explicit; the v77/v78 checkpoints contain only
actor/critic/jammer_q/args/episode, so strict optimizer+RNG resume is impossible):
  * all arms load actor+critic weights from their own ep200 checkpoint;
  * fresh Adam optimizer state (uniform reset for every arm);
  * cosine LR schedule advanced by 20 PPO-update steps (ep200 = 20 completed
    updates at rollout_episodes=10), matching the original T_max=2000 schedule;
  * reward-scaling EMA ret_std restored from the arm's own last diag row at ep200;
  * Python/NumPy/PyTorch and env RNG streams restarted from the same seed=0 for
    every arm (paired environment noise from ep201 onward);
  * rollout buffer empty (ep200 is a complete PPO update boundary).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
import run_v78_distill as V78    # noqa: E402

START_EPISODE = 201
FINAL_EPISODE = 2000
MILESTONES = "300,400,500,750,1000,1250,1500,1750,2000"

ARMS = {
    "A": {"base": "A", "ckpt": "runs/v77_A_seed0/ckpt/ckpt_ep00200.pt",
          "diag_run": "runs/v77_A_seed0", "decay": (0, 0)},
    "F": {"base": "F", "ckpt": "runs/v78_F_seed0/ckpt/ckpt_ep00200.pt",
          "diag_run": "runs/v78_F_seed0", "decay": (0, 0)},
    "FOff": {"base": "A", "ckpt": "runs/v78_F_seed0/ckpt/ckpt_ep00200.pt",
             "diag_run": "runs/v78_F_seed0", "decay": (0, 0)},
    "FDecay": {"base": "F", "ckpt": "runs/v78_F_seed0/ckpt/ckpt_ep00200.pt",
               "diag_run": "runs/v78_F_seed0", "decay": (200, 500)},
    "D": {"base": "D", "ckpt": "runs/v78_D_seed0/ckpt/ckpt_ep00200.pt",
          "diag_run": "runs/v78_D_seed0", "decay": (0, 0)},
    "C": {"base": "C", "ckpt": "runs/v77_C_seed0/ckpt/ckpt_ep00200.pt",
          "diag_run": "runs/v77_C_seed0", "decay": (0, 0)},
}


def _last_ret_std(run_rel: str) -> float:
    fs = glob.glob(str(ROOT / run_rel / "diag_ppo_LLM_*.csv"))
    if not fs:
        return 0.0
    d = pd.read_csv(fs[0])
    if "ret_std" not in d.columns or len(d) == 0:
        return 0.0
    return float(d["ret_std"].dropna().iloc[-1])


def build_v79_args(arm: str, out_dir, seed: int = 0, grad_diag_every: int = 10,
                   save_cfg: bool = True):
    spec = ARMS[arm]
    base_arm = spec["base"]
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = str((ROOT / spec["ckpt"]).resolve())
    ret_std = _last_ret_std(spec["diag_run"])
    args, rec = V78.build_v78_args(
        base_arm, out, seed=seed, episodes=200, ckpt_every=100,
        experiment_prefix="v79")
    args.start_episode = START_EPISODE
    args.max_train_episodes = FINAL_EPISODE
    args.stop_after_episodes = 0
    args.warm_start_ckpt = ckpt
    args.warm_start_scheduler_steps = (START_EPISODE - 1) // max(1, int(args.rollout_episodes))
    args.warm_start_ret_std = float(ret_std)
    args.warm_start_restore_optimizer = False
    args.save_full_state = True
    args.ckpt_milestones = MILESTONES
    args.save_ckpt_every = 100
    args.grad_diag = True
    args.grad_diag_every_updates = int(grad_diag_every)
    args.beta_decay_start_episode = int(spec["decay"][0])
    args.beta_decay_end_episode = int(spec["decay"][1])
    rec.update({
        "v79": True, "arm": arm, "base_v78_arm": base_arm,
        "start_episode": START_EPISODE, "final_episode": FINAL_EPISODE,
        "warm_start_ckpt": ckpt, "warm_start_ret_std": float(ret_std),
        "warm_start_scheduler_steps": int(args.warm_start_scheduler_steps),
        "warm_start_restore_optimizer": False,
        "warm_start_protocol": "weight-only: actor+critic loaded; Adam reset; cosine LR "
                               "advanced 20 PPO-update steps; ret_std restored from own ep200 "
                               "diag; all RNG streams restarted from seed=0; buffer empty",
        "save_full_state": True, "ckpt_milestones": MILESTONES,
        "grad_diag": True, "grad_diag_every_updates": int(grad_diag_every),
        "beta_decay_start_episode": int(spec["decay"][0]),
        "beta_decay_end_episode": int(spec["decay"][1]),
        "mode": args.selective_distill, "beta_kl_start": float(args.beta_kl),
        "seed": int(seed),
    })
    if save_cfg:
        (out / "v79_config.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return args, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS.keys()), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-diag-every", type=int, default=10)
    a = ap.parse_args()
    args, rec = build_v79_args(a.arm, a.out, seed=a.seed, grad_diag_every=a.grad_diag_every)
    print(f"[v79] arm={a.arm} base={rec['base_v78_arm']} mode={args.selective_distill} "
          f"beta_start={args.beta_kl} decay={rec['beta_decay_start_episode']}->{rec['beta_decay_end_episode']} "
          f"episodes={args.start_episode}..{args.max_train_episodes} "
          f"warm_ckpt={args.warm_start_ckpt} ret_std={args.warm_start_ret_std:.4f} "
          f"sched_steps={args.warm_start_scheduler_steps} out={args.output_dir}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
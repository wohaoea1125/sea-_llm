#!/usr/bin/env python
"""v79 Stage 0: audit historical ep200 checkpoints + warm-start metadata.

Reads the legacy v77/v78 ep200 checkpoints (keys, episode, actor/critic
availability), the last diag row of each source run (ret_std, lr, global_step)
and checks whether ep200 is a complete PPO update boundary (episode % 10 == 0).
Writes reports/v79_2026-12-16/stage0/checkpoint_audit.json.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v79_2026-12-16" / "stage0"
SRC = {
    "A": "v77_A_seed0", "F": "v78_F_seed0", "D": "v78_D_seed0", "C": "v77_C_seed0",
}


def audit(run_rel: str):
    run = ROOT / "runs" / run_rel
    ck = run / "ckpt" / "ckpt_ep00200.pt"
    payload = torch.load(ck, map_location="cpu")
    keys = sorted(payload.keys())
    actor_keys = list(payload["actor"].keys())
    dpath = glob.glob(str(run / "diag_ppo_LLM_*.csv"))
    diag = pd.read_csv(dpath[0]) if dpath else pd.DataFrame()
    lpath = glob.glob(str(run / "llm_diag_LLM_*.csv"))
    ldiag = pd.read_csv(lpath[0]) if lpath else pd.DataFrame()
    return {
        "run": run_rel,
        "ckpt": str(ck),
        "ckpt_exists": ck.exists(),
        "ckpt_keys": keys,
        "ckpt_episode": int(payload.get("episode", -1)),
        "actor_num_tensors": len(actor_keys),
        "has_optimizer": ("optimizer_actor" in payload),
        "has_scheduler": ("scheduler_actor" in payload),
        "has_rng": ("rng_torch" in payload),
        "has_ret_std": ("ret_std" in payload),
        "has_full_state": bool(payload.get("full_state", False)),
        "strict_resume_possible": all(k in payload for k in
                                      ("optimizer_actor", "optimizer_critic", "scheduler_actor",
                                       "scheduler_critic", "rng_torch", "rng_numpy", "rng_env")),
        "ep200_update_boundary": bool(int(payload.get("episode", 0)) % 10 == 0),
        "diag_last_episode": int(diag["episode"].iloc[-1]) if len(diag) else None,
        "diag_last_ret_std": float(diag["ret_std"].iloc[-1]) if len(diag) and "ret_std" in diag else None,
        "diag_last_lr_actor": float(diag["lr_actor"].iloc[-1]) if len(diag) and "lr_actor" in diag else None,
        "diag_last_lr_critic": float(diag["lr_critic"].iloc[-1]) if len(diag) and "lr_critic" in diag else None,
        "diag_n_episodes": int(len(diag)),
        "diag_last_global_step": int(diag["global_step"].iloc[-1]) if len(diag) and "global_step" in diag else None,
        "llm_diag_beta_last": float(ldiag["beta_kl"].iloc[-1]) if len(ldiag) and "beta_kl" in ldiag else None,
        "llm_diag_beta_unique": sorted(set(round(float(x), 6) for x in ldiag["beta_kl"].unique()))
        if len(ldiag) and "beta_kl" in ldiag else None,
    }


def main():
    out = {"legacy_checkpoints": {a: audit(r) for a, r in SRC.items()},
           "conclusion": {
               "legacy_ckpts_strict_resume": False,
               "reason": "legacy payload keys are only episode,args,actor,critic,jammer_q; "
                         "no optimizer/scheduler/RNG/env-RNG/ret_std/rollout-buffer state",
               "ep200_boundary": "episode 200 % rollout_episodes 10 == 0; update then "
                                 "scheduler.step then checkpoint, so weights are post-update",
               "warm_start_protocol": {
                   "type": "WEIGHT-ONLY WARM START (explicitly not strict resume)",
                   "actor_critic": "loaded from arm's own ep200 checkpoint (strict=True)",
                   "optimizer": "fresh Adam state for all arms (uniform reset)",
                   "scheduler": "CosineAnnealingLR T_max=2000 advanced by 20 PPO-update steps "
                                "to reconstruct lr position at ep200",
                   "reward_scaling_ema": "ret_std restored from arm's own diag log last row at ep200",
                   "rng": "Python/NumPy/PyTorch and env RNG streams restarted from seed=0 for all arms",
                   "rollout_buffer": "empty (ep200 is a complete PPO update boundary)",
                   "lr_schedule_note": "original training used max_train_episodes=2000 for the "
                                       "cosine schedule even in the 200-episode pilot; lr at ep200 "
                                       "was still ~2.9994e-4 (20/2000 steps), so continuation is "
                                       "on the original schedule, not a collapsed lr=0 schedule",
               },
           }}
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "checkpoint_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    for a, r in out["legacy_checkpoints"].items():
        print(a, r["run"], "keys=", r["ckpt_keys"], "ep=", r["ckpt_episode"],
              "ret_std=", r["diag_last_ret_std"], "lr=", r["diag_last_lr_actor"],
              "beta=", r["llm_diag_beta_last"], "boundary=", r["ep200_update_boundary"])
    print("saved", REP / "checkpoint_audit.json")


if __name__ == "__main__":
    main()
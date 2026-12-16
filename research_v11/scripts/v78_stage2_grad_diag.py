#!/usr/bin/env python
"""v78 stage 2: first-PPO-update gradient diagnostics for arms A/B/C (zero API).

Re-runs the exact v78 launcher configuration for 10 episodes with the
read-only `grad_diag` hook enabled in PPO_agent_LLM.update (separate autograd
gradients of the PPO term and the weighted one-hot distillation term at the
same parameters; pre/post-update policy KL, top-1 probability and logit std on
a fixed buffer subset).

Outputs (reports/v78_2026-12-16/stage2_diag/):
  grad_diag_{arm}_ep10.json   per-update records (first update + update #2)
  grad_diag_ckpt_check.json   max-abs diffs: saved ep10 ckpt vs post-update
                              weights, and v78 ep10 ckpt vs stored v77 ckpt
                              (bit-identical regression check for A/B/C).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
from run_v78_distill import build_v78_args  # noqa: E402

OUTDIR = ROOT / "reports" / "v78_2026-12-16" / "stage2_diag"


def _maxdiff(sd_a, sd_b):
    keys = set(sd_a.keys()) & set(sd_b.keys())
    return float(max(float((sd_a[k].float() - sd_b[k].float()).abs().max().item())
                     for k in keys))


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    ckpt_check = {}
    for arm in ("A", "B", "C"):
        out = ROOT / "runs" / f"_v78_s2_grad_{arm}"
        args, rec = build_v78_args(arm, out, seed=0, episodes=10, ckpt_every=10,
                                   grad_diag=True, experiment_prefix="v78s2")
        runner = M.Runner_MAPPO_UAV_LLM(args)
        runner.run()
        recs = getattr(runner.agent, "grad_diag_records", [])
        (OUTDIR / f"grad_diag_{arm}_ep10.json").write_text(
            json.dumps({"arm": arm, "config": rec,
                        "n_updates_recorded": len(recs), "records": recs},
                       indent=2), encoding="utf-8")
        ck = torch.load(out / "ckpt" / "ckpt_ep00010.pt", map_location="cpu")
        actor_now = {k: v.detach().cpu().clone() for k, v in runner.agent.actor.state_dict().items()}
        critic_now = {k: v.detach().cpu().clone() for k, v in runner.agent.critic.state_dict().items()}
        ck77 = torch.load(ROOT / "runs" / f"v77_{arm}_seed0" / "ckpt" / "ckpt_ep00010.pt",
                          map_location="cpu")
        ckpt_check[arm] = {
            "ep10_ckpt_vs_live_actor_maxdiff": _maxdiff(ck["actor"], actor_now),
            "ep10_ckpt_vs_live_critic_maxdiff": _maxdiff(ck["critic"], critic_now),
            "ep10_ckpt_vs_v77_actor_maxdiff": _maxdiff(ck["actor"], ck77["actor"]),
            "ep10_ckpt_vs_v77_critic_maxdiff": _maxdiff(ck["critic"], ck77["critic"]),
            "ep10_ckpt_episode_field": int(ck["episode"]),
        }
        if arm == "A":
            # A's final weights after the 10th-episode update are exactly the
            # saved ep10 ckpt; record actor param count for reference.
            ckpt_check[arm]["n_actor_params"] = int(sum(v.numel() for v in actor_now.values()))
        print(f"[stage2-grad] arm={arm} updates={len(recs)} ckpt={ckpt_check[arm]}", flush=True)

    (OUTDIR / "grad_diag_ckpt_check.json").write_text(
        json.dumps(ckpt_check, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
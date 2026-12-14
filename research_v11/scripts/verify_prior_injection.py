#!/usr/bin/env python
"""Zero-API harness: does a sharp prior actually reach the action sampler?

Motivation (2026-12-13).  The v55 LLM arm logged priors with entropy 0.78 nat
and top1 0.67, and `diag_ppo.entropy_disc` dropped from 3.156 (v53) to 2.413,
which says the *update-time* distribution was mixed.  Yet the executed UE
distribution stayed uniform (histogram entropy 3.20 vs ln25 = 3.219) and the
prior's argmax matched the executed UE only 4.0 % of the time, versus 41.7 %
predicted by 0.6*0.67 + 0.4*(1/25).

That contradiction can only be settled by instrumenting a live rollout.  This
script patches `LLMJointPlanner.generate_joint_plan` with a deterministic sharp
prior (no network, no API quota) and records, for every step and agent,

    prior argmax  vs  the UE index actually handed to the environment.

Usage
-----
    /d/anaconda/python.exe scripts/verify_prior_injection.py [episodes] [alpha]

Default 2 episodes, alpha taken from the config (0.6).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M              # noqa: E402
import train_mappo_sea_noLLM as base         # noqa: E402
from llm_joint_planner import LLMJointPlanner  # noqa: E402
from run_train import build_command          # noqa: E402

CONFIG = ROOT / "configs" / "v55_llm_v53_2000_seed0.json"
OUT = ROOT / "runs" / "_tmp_harness"
OUT.mkdir(parents=True, exist_ok=True)

# --- 1. deterministic sharp prior, one distinct target per UAV --------------
TARGETS = [0, 6, 12, 18]


def _fake_plan(self, env_state=None, num_uavs=None, max_retries=2):
    m = int(getattr(self, "num_users", 25))
    n = int(num_uavs or getattr(self, "num_uavs", 4))
    pri = {}
    for i in range(n):
        p = np.full(m, 0.02 / max(m - 1, 1), dtype=np.float64)
        p[TARGETS[i % len(TARGETS)] % m] = 1.0 - 0.02
        pri[f"uav_{i}"] = p.tolist()
    return {
        "uav_priors": pri,
        "jammer_plan": {"theta": 0.0, "angle": 0.0, "distance": 0.5,
                        "power": 0.5, "power_ratio": 0.5, "target_channel": 0},
    }


LLMJointPlanner.generate_joint_plan = _fake_plan

# --- 2. record every sampling decision -------------------------------------
REC: list[tuple[int, int, int, bool]] = []      # (prior argmax, chosen, mask_used, evaluate)
_orig_choose = base.PPO_agent.choose_action


def _choose(self, obs_n_dict, agents_order, prior_n_dict=None, evaluate=False, current_step=0):
    out = _orig_choose(self, obs_n_dict, agents_order,
                       prior_n_dict=prior_n_dict, evaluate=evaluate, current_step=current_step)
    a_dict = out[0]
    for aid in agents_order:
        if prior_n_dict and aid in prior_n_dict:
            p = np.asarray(prior_n_dict[aid], dtype=np.float64)
            ue = int(round((float(a_dict[aid][0]) + 1.0) / 2.0 * (self.num_users - 1)))
            REC.append((int(np.argmax(p)), ue, 1, bool(evaluate)))
    return out


base.PPO_agent.choose_action = _choose


def main() -> int:
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if len(sys.argv) > 2:
        cfg["algorithm"]["uav_prior_alpha"] = float(sys.argv[2])

    cmd = build_command(cfg, OUT, 0)
    args = M.build_parser().parse_args(cmd[2:])
    args.stop_after_episodes = episodes
    args.output_dir = str(OUT)

    runner = M.Runner_MAPPO_UAV_LLM(args)
    print(f"[cfg] alpha_prior={getattr(runner.agent, 'alpha_prior', None)}  "
          f"mode={getattr(runner.agent, 'uav_prior_mode', None)}  "
          f"judge_gate=?  episodes={episodes}")
    runner.run()

    rec = np.asarray(REC)
    print(f"\n[records] n={len(rec)}")
    if len(rec):
        hit = (rec[:, 0] == rec[:, 1]).mean()
        print(f"  先验 argmax 与实际送给环境的 UE 一致率 = {hit * 100:5.2f}%")
        print(f"  实际 UE 的取值个数 = {len(np.unique(rec[:, 1]))}   "
              f"直方图熵 = {-_hist(rec[:, 1]):.4f}")
        print(f"  evaluate 模式占比 = {rec[:, 3].mean():.3f}")
        per_agent = {}
        for tgt in TARGETS:
            m = rec[:, 0] == tgt
            if m.any():
                per_agent[tgt] = (rec[m, 1] == tgt).mean()
        print("  各目标 UE 的命中率:", {k: round(v, 3) for k, v in per_agent.items()})
    return 0


def _hist(x):
    h = np.bincount(x.astype(int), minlength=25).astype(float)
    h /= max(h.sum(), 1.0)
    h = h[h > 0]
    return -(h * np.log(h)).sum()


if __name__ == "__main__":
    raise SystemExit(main())

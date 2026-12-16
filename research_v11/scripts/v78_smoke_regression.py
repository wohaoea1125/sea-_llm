#!/usr/bin/env python
"""v78 smoke tests (D/E/F 10 episodes) + A/B/C regression vs stored v77 checkpoints.

Checks:
  * D/E/F 10-episode smoke complete without NaN; selective_diag populated.
  * E random gate: realised accept rate ~ schedule, extra_sim_steps == 0,
    first-10-episode rewards identical to legacy arms (gate RNG does not perturb
    env/actor sampling streams), and identical for two different gate seeds.
  * D/E/F first-10-episode rollout rewards equal to plain MAPPO (only the ep10
    update can differ: rollout before update is teacher-independent).
  * A/B/C v78 re-run 10 eps: rewards and ep10 ckpt match stored v77 runs
    within floating-point tolerance (validates reusing v77 checkpoints).
  * C with grad_diag=True == C without (bit-identical) -> diagnostics read-only.

Output: reports/v78_2026-12-16/stage3/smoke_regression.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
from run_v78_distill import build_v78_args  # noqa: E402

OUT = ROOT / "reports" / "v78_2026-12-16" / "stage3"


def _mappo_csv(d: Path):
    f = glob.glob(str(d / "MAPPO_DDQN_*.csv"))
    return pd.read_csv(f[0]) if f else None


def _run(arm, tag, episodes=10, **kw):
    out = ROOT / "runs" / f"_v78_{tag}"
    args, rec = build_v78_args(arm, out, seed=0, episodes=episodes, ckpt_every=10,
                               experiment_prefix=f"v78{tag}", **kw)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return out


def _actor_maxdiff(a, b):
    sa = torch.load(a, map_location="cpu")["actor"]
    sb = torch.load(b, map_location="cpu")["actor"]
    return float(max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa))


def main() -> int:
    res = {}
    v77_first10 = {}
    for arm in ("A", "B", "C"):
        d = _mappo_csv(ROOT / "runs" / f"v77_{arm}_seed0")
        v77_first10[arm] = d["uav_episode_reward"].values[:10].copy()

    # ---- 10-episode runs for D/E/F + A/B/C regression ----
    runs = {}
    for arm in ("D", "E", "F", "A", "B", "C"):
        runs[arm] = _run(arm, f"smoke_{arm}")
        d = _mappo_csv(runs[arm])
        rw = d["uav_episode_reward"].values[:10]
        res[f"smoke_{arm}"] = {
            "episodes": int(len(d)),
            "rewards": [float(x) for x in rw],
            "reward_diff_vs_plain_A_first10_max": float(np.max(np.abs(rw - v77_first10["A"]))),
            "any_nan": bool(np.isnan(d.values.astype(float)).any()
                            if d.dtypes.map(lambda t: np.issubdtype(t, np.number)).all()
                            else np.isnan(d.select_dtypes(include=[np.number]).values).any()),
        }
        if arm in ("D", "E", "F"):
            sf = glob.glob(str(runs[arm] / "selective_diag_*.csv"))
            sd = pd.read_csv(sf[0])
            res[f"smoke_{arm}"]["selective_diag_rows"] = int(len(sd))
            res[f"smoke_{arm}"]["accept_rate_overall"] = float(
                sd["accepted_events"].sum() / max(1, sd["gate_events"].sum()))
            res[f"smoke_{arm}"]["extra_sim_steps_cum_last"] = int(sd["extra_sim_steps_cum"].iloc[-1])
            res[f"smoke_{arm}"]["effective_distill_loss_ep10"] = float(sd["effective_distill_loss"].iloc[-1])
            res[f"smoke_{arm}"]["distill_grad_norm_ep10"] = float(sd["distill_grad_norm"].iloc[-1])
            ev = pd.read_json(runs[arm] / "selective_events.jsonl", lines=True)
            res[f"smoke_{arm}"]["events"] = int(len(ev))
            res[f"smoke_{arm}"]["events_gate1"] = int(ev["gate"].sum())

    # ---- rollout independence: before first update all arms' rewards equal ----
    base = _mappo_csv(runs["A"])["uav_episode_reward"].values[:10]
    for arm in ("B", "C", "D", "E", "F"):
        rw = _mappo_csv(runs[arm])["uav_episode_reward"].values[:10]
        res[f"smoke_{arm}"]["rollout_diff_vs_A_ep1_10_max"] = float(np.max(np.abs(rw - base)))

    # ---- E with another gate seed: identical rollout, different gate bits ----
    outE2 = _run("E", "smoke_E_seed2", random_gate_seed=987654)
    rwE2 = _mappo_csv(outE2)["uav_episode_reward"].values[:10]
    rwE = _mappo_csv(runs["E"])["uav_episode_reward"].values[:10]
    evE = pd.read_json(runs["E"] / "selective_events.jsonl", lines=True)
    evE2 = pd.read_json(outE2 / "selective_events.jsonl", lines=True)
    res["smoke_E_gate_seed_independence"] = {
        "rewards_maxdiff_seedA_vs_seedB": float(np.max(np.abs(rwE - rwE2))),
        "gate_sequence_differs": bool((evE["gate"].values != evE2["gate"].values).any()),
        "gate_seedA_first20": [int(x) for x in evE["gate"].values[:20]],
        "gate_seedB_first20": [int(x) for x in evE2["gate"].values[:20]],
    }

    # ---- A/B/C regression vs v77 stored ep10 ----
    for arm in ("A", "B", "C"):
        v77ck = ROOT / "runs" / f"v77_{arm}_seed0" / "ckpt" / "ckpt_ep00010.pt"
        res[f"regression_{arm}"] = {
            "actor_ep10_maxdiff_vs_v77": _actor_maxdiff(runs[arm] / "ckpt" / "ckpt_ep00010.pt", v77ck),
            "reward_ep1_10_maxdiff_vs_v77": float(np.max(np.abs(
                _mappo_csv(runs[arm])["uav_episode_reward"].values[:10] - v77_first10[arm]))),
        }
    # C grad_diag on (stage2 run) vs C no-diag: read-only check in separate process
    s2 = ROOT / "runs" / "_v78_s2_grad_C" / "ckpt" / "ckpt_ep00010.pt"
    res["grad_diag_readonly_C_ckpt_maxdiff"] = _actor_maxdiff(s2, runs["C"] / "ckpt" / "ckpt_ep00010.pt")
    s2rw = _mappo_csv(ROOT / "runs" / "_v78_s2_grad_C")["uav_episode_reward"].values[:10]
    res["grad_diag_readonly_C_reward_maxdiff"] = float(
        np.max(np.abs(s2rw - _mappo_csv(runs["C"])["uav_episode_reward"].values[:10])))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke_regression.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
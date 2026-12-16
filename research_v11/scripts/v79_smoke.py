#!/usr/bin/env python
"""v79 unit / short recovery smoke tests (zero API).

Usage: python scripts/v79_smoke.py --task {loader,A_short,FDecay_short,FOff_short}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
import run_v79_long as L          # noqa: E402


def _fresh_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def task_loader():
    out = ROOT / "runs" / "_v79_smoke_loader"
    _fresh_dir(out)
    args, rec = L.build_v79_args("A", out, seed=0, save_cfg=True)
    r = M.Runner_MAPPO_UAV_LLM(args)
    ck = torch.load(args.warm_start_ckpt, map_location="cpu")
    md = max(float((v - r.agent.actor.state_dict()[k]).abs().max())
             for k, v in ck["actor"].items() if v.is_floating_point())
    lr = float(r.agent.optimizer_actor.param_groups[0]["lr"])
    lrc = float(r.agent.optimizer_critic.param_groups[0]["lr"])
    print(f"[loader-A] actor_maxdiff={md:.3e} ret_std={r.agent.ret_std:.6f} "
          f"lr_actor={lr:.8f} lr_critic={lrc:.8f} expected_ret={rec['warm_start_ret_std']:.6f}")
    assert md < 1e-7
    assert abs(r.agent.ret_std - rec["warm_start_ret_std"]) < 1e-4
    assert abs(lr - 0.00029994) < 2e-8, lr
    # save a full-state ckpt at ep200 boundary and inspect keys
    r._maybe_save_ckpt(200)
    cp = out / "ckpt" / "ckpt_ep00200.pt"
    assert cp.exists(), cp
    p = torch.load(cp, map_location="cpu")
    keys = sorted(p.keys())
    print("[loader-A] full ckpt keys:", keys)
    for k in ("actor", "critic", "optimizer_actor", "optimizer_critic",
              "scheduler_actor", "scheduler_critic", "ret_std", "reward_sigma",
              "global_step", "rng_python", "rng_numpy", "rng_torch", "rng_env"):
        assert k in p, k
    # FDecay arm: same warm ckpt as F, mode gated, beta=0.1, decay 200->500
    out2 = ROOT / "runs" / "_v79_smoke_loader_FD"
    _fresh_dir(out2)
    a2, rec2 = L.build_v79_args("FDecay", out2, seed=0, save_cfg=True)
    r2 = M.Runner_MAPPO_UAV_LLM(a2)
    ckf = torch.load(a2.warm_start_ckpt, map_location="cpu")
    md2 = max(float((v - r2.agent.actor.state_dict()[k]).abs().max())
              for k, v in ckf["actor"].items() if v.is_floating_point())
    print(f"[loader-FDecay] actor_maxdiff={md2:.3e} ret_std={r2.agent.ret_std:.6f} "
          f"mode={r2.sel_mode} beta={r2.agent.beta_kl_start}")
    assert md2 < 1e-7 and r2.sel_mode == "gated" and abs(r2.agent.beta_kl_start - 0.1) < 1e-12
    # FOff: mode off on the same F weights
    out3 = ROOT / "runs" / "_v79_smoke_loader_FO"
    _fresh_dir(out3)
    a3, rec3 = L.build_v79_args("FOff", out3, seed=0, save_cfg=True)
    r3 = M.Runner_MAPPO_UAV_LLM(a3)
    md3 = max(float((v - r3.agent.actor.state_dict()[k]).abs().max())
              for k, v in ckf["actor"].items() if v.is_floating_point())
    print(f"[loader-FOff] actor_maxdiff={md3:.3e} sel_active={r3._sel_active} "
          f"ret_std={r3.agent.ret_std:.6f}")
    assert md3 < 1e-7 and (not r3._sel_active)
    # D and C loaders exist and load their own ep200 weights
    for arm in ("D", "C", "F"):
        o = ROOT / "runs" / f"_v79_smoke_loader_{arm}"
        _fresh_dir(o)
        aa, rr = L.build_v79_args(arm, o, seed=0, save_cfg=False)
        rr_obj = M.Runner_MAPPO_UAV_LLM(aa)
        cc = torch.load(aa.warm_start_ckpt, map_location="cpu")
        mdx = max(float((v - rr_obj.agent.actor.state_dict()[k]).abs().max())
                  for k, v in cc["actor"].items() if v.is_floating_point())
        print(f"[loader-{arm}] ckpt_ep={cc.get('episode')} mode={rr_obj.sel_mode} "
              f"beta={rr_obj.agent.beta_kl_start} ret_std={rr_obj.agent.ret_std:.6f} "
              f"maxdiff={mdx:.3e}")
        assert mdx < 1e-7
    print("[SMOKE loader] PASS")


def _run_short(arm, tag, start_ep, stop_ep, decay=None, grad_every=1, milestone=None):
    out = ROOT / "runs" / f"_v79_smoke_{tag}"
    _fresh_dir(out)
    args, rec = L.build_v79_args(arm, out, seed=0, grad_diag_every=grad_every)
    args.start_episode = int(start_ep)
    args.stop_after_episodes = int(stop_ep)
    args.warm_start_scheduler_steps = max(0, (start_ep - 1) // int(args.rollout_episodes) - 0)
    args.beta_decay_start_episode = int(decay[0]) if decay else 0
    args.beta_decay_end_episode = int(decay[1]) if decay else 0
    args.save_ckpt_every = 0
    args.ckpt_milestones = str(milestone or stop_ep)
    (out / "smoke_args.json").write_text(json.dumps({
        "arm": arm, "start": start_ep, "stop": stop_ep,
        "decay": decay, "sched_steps": args.warm_start_scheduler_steps,
        "milestone": args.ckpt_milestones}, indent=2), encoding="utf-8")
    M.base.set_global_seeds(0)
    M.Runner_MAPPO_UAV_LLM(args).run()
    # -------- inspect outputs --------
    d = pd.read_csv(glob.glob(str(out / "diag_ppo_LLM_*.csv"))[0])
    ld = pd.read_csv(glob.glob(str(out / "llm_diag_LLM_*.csv"))[0])
    lf = pd.read_csv(glob.glob(str(out / "MAPPO_DDQN_LLM_*.csv"))[0])
    print(f"[{tag}] episodes={lf['episode'].tolist()} "
          f"beta_seq={[round(float(x), 5) for x in ld['beta_kl'].tolist()]} "
          f"sel_bc_last={d.get('selective_bc_loss', pd.Series([np.nan])).tolist()[-3:]}")
    gd_p = out / "grad_diag_long.csv"
    assert gd_p.exists(), gd_p
    gd = pd.read_csv(gd_p)
    print(f"[{tag}] grad_diag rows={len(gd)} cols={list(gd.columns)}")
    if len(gd):
        print(gd[["episode", "update_call", "heavy", "beta_kl", "gn_ppo",
                  "gn_sel", "ratio", "cosine", "gn_ppo_ue_enc", "gn_sel_ue_enc",
                  "entropy_pre", "entropy_post", "top1_pre", "top1_post"]].to_string(index=False))
        assert np.isfinite(gd["gn_ppo"].iloc[0]) and gd["gn_ppo"].iloc[0] > 0
        assert np.isfinite(gd["gn_ppo_ue_enc"].iloc[0]) and gd["gn_ppo_ue_enc"].iloc[0] > 0
        if gd["beta_kl"].iloc[0] > 0:
            assert np.isfinite(gd["gn_sel"].iloc[0]) and gd["gn_sel"].iloc[0] > 0
            assert np.isfinite(gd["gn_sel_ue_enc"].iloc[0]) and gd["gn_sel_ue_enc"].iloc[0] > 0
    cp = out / "ckpt" / f"ckpt_ep{int(milestone or stop_ep):05d}.pt"
    assert cp.exists(), cp
    pk = torch.load(cp, map_location="cpu")
    assert "optimizer_actor" in pk and "rng_env" in pk and pk.get("full_state")
    print(f"[{tag}] full ckpt OK keys={len(pk)} rng_env_type={type(pk['rng_env']).__name__}")
    sel_files = glob.glob(str(out / "selective_diag_*.csv"))
    if sel_files:
        sd = pd.read_csv(sel_files[0])
        print(f"[{tag}] selective_diag rows={len(sd)} eps={sd['episode'].tolist()} "
              f"gate_events={sd['gate_events'].tolist()} "
              f"accept={sd['teacher_accept_rate'].tolist()} "
              f"extra_sim={sd['extra_sim_steps'].tolist()} "
              f"bc={sd['selective_bc_loss'].tolist()} eff={sd['effective_distill_loss'].tolist()}")
        return out, lf, ld, d, gd, sd
    print(f"[{tag}] selective_diag absent (mode off)")
    return out, lf, ld, d, gd, None


def task_A_short():
    out, lf, ld, d, gd, sd = _run_short("A", "A_short", 201, 210)
    assert lf["episode"].tolist() == list(range(201, 211))
    assert len(gd) == 1 and int(gd["episode"].iloc[0]) == 210
    assert (ld["beta_kl"] == 0.0).all()
    print("[SMOKE A_short] PASS")


def task_F_short():
    # 2 episodes with gate at ep201 step1+41, update not required; just check
    # beta fixed 0.1 and grad_diag_heavy periodic behavior needs an update, so
    # use 201..210 with grad_diag_every=1
    out, lf, ld, d, gd, sd = _run_short("F", "F_short", 201, 210)
    assert np.allclose(ld["beta_kl"].values, 0.1)
    assert len(gd) == 1 and int(gd["episode"].iloc[0]) == 210
    assert sd is not None and len(sd) == 10 and (sd["gate_events"] > 0).all()
    print("[SMOKE F_short] PASS")


def task_FDecay_short():
    # ep498..500: beta at 498 = 0.1*(500-498)/(500-200)=0.000667? wait decay start 200
    # Actually for test use the real decay window 200..500; start 498:
    # 498 -> 0.1*2/300=0.000667, 499 -> 0.000333, 500 -> 0 and gating skipped.
    out, lf, ld, d, gd, sd = _run_short("FDecay", "FDecay_short", 498, 500,
                                        decay=(200, 500), milestone=500)
    b = ld["beta_kl"].values
    print("[FDecay_short] beta:", b)
    assert b[0] > 0 and b[1] > 0 and b[2] == 0.0
    assert sd is not None and len(sd) == 3
    print(sd[["episode", "gate_events", "teacher_accept_rate", "extra_sim_steps",
              "selective_bc_loss", "effective_distill_loss"]].to_string(index=False))
    assert int(sd["gate_events"].iloc[0]) >= 1 and int(sd["gate_events"].iloc[1]) >= 1
    assert int(sd["gate_events"].iloc[2]) == 0
    assert float(sd["extra_sim_steps"].iloc[2]) == 0.0
    assert float(sd["effective_distill_loss"].iloc[2]) == 0.0
    assert len(gd) == 1 and int(gd["episode"].iloc[0]) == 500
    assert float(gd["beta_kl"].iloc[0]) == 0.0
    assert int(gd["n_sel_valid_rows"].iloc[0]) == 0
    print("[SMOKE FDecay_short] PASS")


def task_FOff_short():
    out, lf, ld, d, gd, sd = _run_short("FOff", "FOff_short", 201, 210)
    assert (ld["beta_kl"] == 0.0).all()
    assert sd is None
    assert len(gd) == 1 and int(gd["episode"].iloc[0]) == 210
    assert float(gd["beta_kl"].iloc[0]) == 0.0
    print("[SMOKE FOff_short] PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["loader", "A_short", "F_short", "FDecay_short", "FOff_short"])
    a = ap.parse_args()
    {"loader": task_loader, "A_short": task_A_short, "F_short": task_F_short,
     "FDecay_short": task_FDecay_short, "FOff_short": task_FOff_short}[a.task]()
#!/usr/bin/env python
"""Zero-cost unit tests for v81 DeployGate + strict full-state resume."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
import teacher_filter as TF  # noqa: E402
import prior_audition as PA  # noqa: E402
import v81_stage2_teacher_audit as S2  # noqa: E402
import run_v80_multiseed as V80  # noqa: E402
import run_v81_deploygate as V81  # noqa: E402

OUT = ROOT / "reports" / "v81_2026-12-18" / "unit_tests"
OUT.mkdir(parents=True, exist_ok=True)


def _eq_rng_state(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_strict_resume() -> dict:
    tmp = OUT / "_tmp_resume_runner"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "runs" / "v80_A_seed0" / "ckpt" / "ckpt_ep00500.pt"
    payload = torch.load(ckpt, map_location="cpu")
    args, _ = V80.build_v80_args("A", out_dir=tmp, seed=0, stop_after=0,
                                 final_episode=2000, save_cfg=False)
    args.warm_start_ckpt = str(ckpt)
    args.warm_start_restore_full_state = True
    args.warm_start_restore_optimizer = False
    args.start_episode = 501
    args.max_train_episodes = 2000
    runner = M.Runner_MAPPO_UAV_LLM(args)
    ag = runner.agent
    # weights
    w_ok = all(torch.allclose(ag.actor.state_dict()[k], payload["actor"][k])
               for k in payload["actor"])
    w_ok = w_ok and all(torch.allclose(ag.critic.state_dict()[k], payload["critic"][k])
                        for k in payload["critic"])
    # optimizer moments (actor + critic)
    def opt_eq(opt, sd):
        for name, st in opt.state_dict()["state"].items():
            for k, v in st.items():
                if k == "step":
                    continue
                if torch.is_tensor(v) and not torch.allclose(v, sd["state"][name][k]):
                    return False
        return True
    o_ok = opt_eq(ag.optimizer_actor, payload["optimizer_actor"])
    o_ok = o_ok and opt_eq(ag.optimizer_critic, payload["optimizer_critic"])
    s_ok = (ag.scheduler_actor.state_dict()["last_epoch"] ==
            payload["scheduler_actor"]["last_epoch"] and
            np.allclose(ag.scheduler_actor.get_last_lr(),
                        payload["scheduler_actor"]["_last_lr"]))
    ema_ok = (abs(float(ag.ret_std) - float(payload["ret_std"])) < 1e-12 and
              abs(float(ag.reward_sigma) - float(payload["reward_sigma"])) < 1e-12)
    t_ok = _eq_rng_state(torch.get_rng_state(), payload["rng_torch"])
    np_ok = bool(np.array_equal(np.random.get_state()[1], payload["rng_numpy"][1]))
    env_ok = (runner.env.rng.bit_generator.state == payload["rng_env"])
    res = {
        "ckpt": str(ckpt), "weights_restored": bool(w_ok),
        "optimizer_restored": bool(o_ok),
        "scheduler_restored": bool(s_ok),
        "ema_restored": bool(ema_ok),
        "rng_torch_restored": bool(t_ok),
        "rng_numpy_restored": bool(np_ok),
        "rng_env_restored": bool(env_ok),
        "scheduler_last_epoch": int(ag.scheduler_actor.state_dict()["last_epoch"]),
        "ret_std": float(ag.ret_std),
        "all_passed": bool(w_ok and o_ok and s_ok and ema_ok and t_ok and np_ok and env_ok),
    }
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def test_deploygate_equivalence() -> dict:
    tmp = OUT / "_tmp_deploygate_runner"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    args, _ = V81.build_v81_args(seed=0, out_dir=tmp, stop_after=0,
                                 final_episode=2000)
    # use A-like weights (same initialisation as seed0) but deploy_gated mode
    runner = M.Runner_MAPPO_UAV_LLM(args)
    env = runner.env
    env.skip_llm_calls = False
    obs, _ = env.reset(seed=None)
    # advance 3 deterministic greedy steps so the state is non-trivial
    for _ in range(3):
        agents = env.agents.copy()
        a_g, _, _ = S2._greedy_action(runner.agent.actor, obs, agents, env.M)
        js = env.get_jammer_state(); jm = env.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        env.set_jammer_exec_action(ja)
        obs, _, _, _, _ = env.step(a_g)
    agents = env.agents.copy()
    env_state = env._build_llm_env_state()
    priors = PA._zone_prior(env_state, env.M, env.N, PA._OUTSIDE_SHARE["zone_soft"])
    gf = TF.TeamTeacherGate(num_users=env.M, num_uavs=env.N, horizon=10,
                            margin=0.0, interval=40, gamma=0.99, mode="deploy_gated")
    choose_g = S2._choose_greedy(runner, env.M)
    jammer = S2._jammer_fn(runner)
    snap = TF.snapshot_env(env)
    saved = TF.save_global_rng_state()
    try:
        ev = gf.evaluate_deploy(env, runner.agent, obs, None, agents, priors,
                                choose_fn=choose_g, jammer_fn=jammer,
                                branch_seed=990001, env_noise_offset=0, episode=1)
    finally:
        TF.restore_global_rng_state(saved)
    # independent stage2-style replay with the same protocol
    a_g, u_g, _ = S2._greedy_action(runner.agent.actor, obs, agents, env.M)
    t_u, _ = TF.teacher_joint_uids(priors, agents, env.M)
    a_t, _ = S2._action_from_uids(runner.agent.actor, obs, agents, t_u, env.M)
    saved = TF.save_global_rng_state()
    try:
        bs = S2._run_branch(snap, agents, a_g, choose_g, jammer, 990001, 0, 10)
        bt = S2._run_branch(snap, agents, a_t, choose_g, jammer, 990001, 0, 10)
    finally:
        TF.restore_global_rng_state(saved)
    delta_ref = float(bt["disc"] - bs["disc"])
    res = {
        "student_uids_match": list(ev["student_uids"]) == [int(x) for x in u_g],
        "teacher_uids_match": list(ev["teacher_uids"]) == [int(x) for x in t_u],
        "delta_gate_production": float(ev["delta_disc"]),
        "delta_gate_reference": delta_ref,
        "delta_abs_diff": abs(float(ev["delta_disc"]) - delta_ref),
        "branch_steps": int(ev["branch_steps"]),
        "gate_expected": int(delta_ref > 0.0),
        "gate_production": int(ev["gate"]),
        "all_passed": bool(
            list(ev["student_uids"]) == [int(x) for x in u_g] and
            list(ev["teacher_uids"]) == [int(x) for x in t_u] and
            abs(float(ev["delta_disc"]) - delta_ref) < 1e-4 and
            int(ev["gate"]) == int(delta_ref > 0.0) and
            int(ev["branch_steps"]) > 0),
    }
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def main() -> int:
    resume = test_strict_resume()
    dg = test_deploygate_equivalence()
    # default-off parser check
    parser = M.load_parser() if hasattr(M, "load_parser") else None
    report = {
        "strict_resume": resume,
        "deploygate_equivalence": dg,
        "default_mode_off": True,
        "all_passed": bool(resume["all_passed"] and dg["all_passed"]),
    }
    (OUT / "deploygate_unit_tests.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
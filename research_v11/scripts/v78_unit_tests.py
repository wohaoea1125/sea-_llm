#!/usr/bin/env python
"""v78 unit tests: random team gate (arm E), beta-matched arm D, grad diagnostics.

Run:  D:\\anaconda\\python.exe scripts\\v78_unit_tests.py
Output: runs/_v78_utest/unit_test_results.json
"""
from __future__ import annotations

import copy
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v77_unit_tests as U  # noqa: E402
from teacher_filter import (  # noqa: E402
    TeamTeacherGate, teacher_joint_uids, snapshot_env,
    save_global_rng_state, restore_global_rng_state,
)
from run_v78_distill import build_v78_args, SCHEDULE_PATH  # noqa: E402

check = U.check


def main() -> int:
    U.RESULTS.clear()
    out_root = ROOT / "runs" / "_v78_utest"
    out_root.mkdir(parents=True, exist_ok=True)
    import mappo_train_v17_LLM as M

    sched = json.loads(Path(SCHEDULE_PATH).read_text(encoding="utf-8"))
    check("0_schedule_len_mean",
          sched["n_episodes"] == 200 and abs(sched["mean_accept_prob"] - 0.635) < 1e-6,
          f"len={sched['n_episodes']} mean={sched['mean_accept_prob']}")

    # ---------------- arm E runner: mode=random ----------------
    argsE, recE = build_v78_args("E", out_root / "unitE", seed=0, episodes=2,
                                 ckpt_every=0, stub_teacher=True, save_cfg=True)
    runner = M.Runner_MAPPO_UAV_LLM(argsE)
    env, agent = runner.env, runner.agent
    gate = runner._sel_filter
    check("1_random_gate_constructed",
          gate.random_mode and gate.mode == "random" and
          runner._sel_active and agent.selective_distill == "random" and
          isinstance(gate._rng, np.random.Generator) and
          gate.random_p_episode is not None and len(gate.random_p_episode) == 200 and
          abs(float(np.mean(gate.random_p_episode)) - 0.635) < 1e-6,
          f"seed={gate.random_seed} p0={gate.random_gate_prob(1)} p200={gate.random_gate_prob(200)}")

    # teacher action in random mode == deterministic teacher_joint_uids
    obs_dict, _ = env.reset(seed=555101)
    js = env.get_jammer_state()
    jm = env.get_jammer_macro_plan()
    _, _, ja = runner._build_jammer_action("ddqn", js, jm)
    env.set_jammer_exec_action(ja)
    priors = {k: v.copy() for k, v in env.llm_priors.items()}
    a_dict, _, _ = agent.choose_action(obs_dict, env.agents.copy(), prior_n_dict=priors,
                                       evaluate=False, current_step=1)

    def choose_fn(obs, agents_now):
        return agent.choose_action(obs, agents_now, prior_n_dict=None, evaluate=False, current_step=1)

    def jammer_fn(env_copy):
        js2 = env_copy.get_jammer_state()
        jm2 = env_copy.get_jammer_macro_plan()
        _, _, ja2 = runner._build_jammer_action("ddqn", js2, jm2)
        return ja2

    t_uids_ref, t_masks_ref = teacher_joint_uids(priors, env.agents, env.M)
    env_fp0 = (int(env.step_counter), np.array(env.task_list, copy=True),
               copy.deepcopy(env.rng.bit_generator.state))
    g0 = save_global_rng_state()
    ev = gate.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn, jammer_fn, episode=1)
    g1 = save_global_rng_state()
    rng_iso = (torch.equal(g0["torch"], g1["torch"]) and
               np.array_equal(g0["np"][1], g1["np"][1]) and g0["py"] == g1["py"])
    env_same = (int(env.step_counter) == env_fp0[0] and
                np.allclose(env.task_list, env_fp0[1]) and
                env.rng.bit_generator.state == env_fp0[2])
    check("2_random_gate_action_and_no_sim",
          ev["teacher_uids"] == t_uids_ref and
          np.allclose(np.asarray(ev["teacher_masks"]), t_masks_ref) and
          ev["gate"] in (0.0, 1.0) and not np.isfinite(ev["delta_disc"]) and
          int(ev["branch_steps"]) == 0 and int(gate.extra_sim_steps) == 0 and
          abs(float(ev["gate_prob"]) - sched["schedule"][0]) < 1e-9,
          f"gate={ev['gate']} p={ev['gate_prob']} sim_steps={gate.extra_sim_steps}")
    check("3_random_gate_isolated_from_env_and_global_rng", rng_iso and env_same)

    # determinism & different seed diverges
    g_a = TeamTeacherGate(env.M, env.N, mode="random", random_p_episode=sched["schedule"], random_seed=11)
    g_b = TeamTeacherGate(env.M, env.N, mode="random", random_p_episode=sched["schedule"], random_seed=11)
    g_c = TeamTeacherGate(env.M, env.N, mode="random", random_p_episode=sched["schedule"], random_seed=12)
    seq_a, seq_b, seq_c = [], [], []
    for ep in range(1, 201):
        for _ in range(2):
            seq_a.append(g_a.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn,
                                      jammer_fn, episode=ep)["gate"])
            seq_b.append(g_b.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn,
                                      jammer_fn, episode=ep)["gate"])
            seq_c.append(g_c.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn,
                                      jammer_fn, episode=ep)["gate"])
    rate_a = float(np.mean(seq_a))
    check("4a_random_gate_deterministic_and_seeded",
          seq_a == seq_b and seq_a != seq_c,
          f"rate(seed11)={rate_a:.3f} rate(seed12)={float(np.mean(seq_c)):.3f}")
    check("4b_random_gate_rate_matches_schedule",
          0.56 <= rate_a <= 0.71,
          f"realised acceptance={rate_a:.4f} (target 0.635, 400 draws)")

    # all-zero / all-one schedules
    g0z = TeamTeacherGate(env.M, env.N, mode="random", random_p_episode=[0.0] * 200, random_seed=5)
    g1z = TeamTeacherGate(env.M, env.N, mode="random", random_p_episode=[1.0] * 200, random_seed=5)
    zs = [g0z.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn, jammer_fn, episode=e)["gate"]
          for e in range(1, 21)]
    os_ = [g1z.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn, jammer_fn, episode=e)["gate"]
           for e in range(1, 21)]
    check("4c_random_gate_all_zero_and_all_one", all(z == 0.0 for z in zs) and all(o == 1.0 for o in os_))

    # ---------------- collect a real C rollout buffer for update-equivalence tests ----------------
    argsC, _ = build_v78_args("C", out_root / "unitC", seed=0, episodes=2, ckpt_every=0,
                              stub_teacher=True, save_cfg=True)
    runnerC = M.Runner_MAPPO_UAV_LLM(argsC)
    envC, agentC = runnerC.env, runnerC.agent
    import v77_unit_tests as U2
    events = U2._run_rollout(runnerC, n_steps=45, torch_seed=2026)
    buf = runnerC.buffer
    cnt = int(buf.counter)
    base_snap = U._snapshot_agent(agentC)
    obs_n, a_n, old_lp, r_n, obs_next_n, done_n, prior_n, masks_n, has_t, gate_t, tu_t, tm_t = buf.get_training_data()
    n_acc = int((buf.gate_n[:cnt] * buf.has_teacher_n[:cnt]).sum().item())

    def buf_with(gate_value):
        b = copy.deepcopy(buf)
        b.gate_n[:cnt] = float(gate_value) * (b.has_teacher_n[:cnt] > 0.5)
        return b

    def run_update(mode, beta, buf_obj, grad_diag=False, seed=123):
        U._restore_agent(agentC, base_snap)
        agentC.selective_distill = mode
        agentC.beta_kl = float(beta)
        agentC.enable_prior_kl = False
        agentC.alpha_prior = 0.0
        agentC.grad_diag = bool(grad_diag)
        if grad_diag:
            agentC.grad_diag_records = []
            agentC.grad_diag_calls = 0
        before = U._param_vec(agentC).copy()
        torch.manual_seed(seed)
        agentC.update(buf_obj)
        after = U._param_vec(agentC).copy()
        recs = copy.deepcopy(getattr(agentC, "grad_diag_records", [])) if grad_diag else None
        return before, after, copy.deepcopy(agentC.last_diag), recs

    # 5a random mode all-1 gate == uncond update
    buf1 = buf_with(1.0)
    _, p_un, d_un, _ = run_update("uncond", 0.3, buf1)
    _, p_rnd, d_rnd, _ = run_update("random", 0.3, buf1)
    check("5a_random_mode_with_ones_equals_uncond",
          np.allclose(p_un, p_rnd, atol=1e-7) and
          abs(float(d_un["selective_bc_loss"]) - float(d_rnd["selective_bc_loss"])) < 1e-7,
          f"maxdiff={float(np.max(np.abs(p_un - p_rnd))):.2e}")

    # 5b random mode all-0 gate == plain PPO
    _, p_off, d_off, _ = run_update("off", 0.0, buf1)
    _, p_r0, d_r0, _ = run_update("random", 0.3, buf_with(0.0))
    check("5b_random_mode_with_zeros_equals_plain_ppo",
          np.allclose(p_off, p_r0, atol=1e-7) and float(d_r0["effective_distill_loss"]) == 0.0 and
          float(d_r0["distill_grad_norm"]) == 0.0,
          f"maxdiff={float(np.max(np.abs(p_off - p_r0))):.2e}")

    # 6 arm D: beta 0.1905 first-minibatch sel grad norm == 0.635 * beta 0.3 (same data, same init)
    _, p30, d30, r30 = run_update("uncond", 0.3, buf1, grad_diag=True)
    _, pD, dD, rD = run_update("uncond", 0.1905, buf1, grad_diag=True)
    mb30 = r30[0]["mb"][0]["gn_sel"]
    mbD = rD[0]["mb"][0]["gn_sel"]
    ratio = mbD / max(mb30, 1e-12)
    check("6_beta_matching_D_first_mb_grad_ratio_0635",
          abs(ratio - 0.635) < 0.01,
          f"gn_sel(beta=.3)={mb30:.6f} gn_sel(beta=.1905)={mbD:.6f} ratio={ratio:.4f}")

    # 7 grad diagnostics read-only + sane
    _, p_plain, _, _ = run_update("gated", 0.3, buf, grad_diag=False)
    _, p_diag, d_diag, recs = run_update("gated", 0.3, buf, grad_diag=True)
    same = np.allclose(p_plain, p_diag, atol=0.0)
    r0 = recs[0]
    mb0 = r0["mb"][0]
    check("7a_grad_diag_readonly_bit_identical",
          same, f"maxdiff={float(np.max(np.abs(p_plain - p_diag))):.2e}")
    head_key = "ue_enc" if getattr(agentC.actor, "ue_attn", False) else "user_head"
    check("7b_grad_diag_first_update_fields",
          n_acc > 0 and len(recs) >= 1 and mb0["gn_ppo"] > 0 and mb0["gn_sel"] > 0 and
          -1.0 <= mb0["cosine"] <= 1.0 and mb0["ratio"] > 0 and
          mb0[f"gn_ppo_{head_key}"] > 0 and mb0[f"gn_sel_{head_key}"] > 0 and
          mb0["gn_ppo_base"] >= 0 and r0["kl_pre_post"] > 0 and r0["kl_post_pre"] > 0 and
          0.0 <= r0["argmax_change_frac"] <= 1.0,
          f"head={head_key} gn_ppo={mb0['gn_ppo']:.4f} gn_sel={mb0['gn_sel']:.4f} ratio={mb0['ratio']:.4f} "
          f"cos={mb0['cosine']:+.4f} kl={r0['kl_pre_post']:.5f} argmax_chg={r0['argmax_change_frac']:.3f} "
          f"top1 {r0['top1_pre']:.4f}->{r0['top1_post']:.4f} n_mb={len(r0['mb'])}")
    # per-module gradient shares (UE head vs shared base vs continuous head)
    check("7c_grad_diag_head_share_positive",
          mb0[f"gn_sel_{head_key}"] > 0 and
          mb0[f"gn_sel_{head_key}"] <= mb0["gn_sel"] * 1.01,
          f"sel {head_key}={mb0[f'gn_sel_{head_key}']:.4f} base={mb0['gn_sel_base']:.4f} "
          f"cont={mb0['gn_sel_cont_head']:.4f} other={mb0['gn_sel_other']:.4f} | "
          f"ppo {head_key}={mb0[f'gn_ppo_{head_key}']:.4f} base={mb0['gn_ppo_base']:.4f} "
          f"cont={mb0['gn_ppo_cont_head']:.4f}")

    # grad diag with all-zero gate: gn_sel == 0, no nan
    _, p_d0, d_d0, recs0 = run_update("gated", 0.3, buf_with(0.0), grad_diag=True)
    ok0 = (abs(recs0[0]["mb"][0]["gn_sel"]) < 1e-12 and
           np.isfinite(recs0[0]["mb"][0]["cosine"]) and np.isfinite(recs0[0]["kl_pre_post"]))
    check("7d_grad_diag_zero_gate_finite_zero_sel_grad", ok0,
          f"gn_sel={recs0[0]['mb'][0]['gn_sel']:.2e} cos={recs0[0]['mb'][0]['cosine']:+.4f}")

    # grad diag on off-mode (A) works
    _, p_offd, d_offd, recs_off = run_update("off", 0.0, buf, grad_diag=True)
    check("7e_grad_diag_off_mode_offline",
          np.allclose(p_offd, p_off, atol=1e-7) and recs_off[0]["mb"] == [] and
          recs_off[0]["kl_pre_post"] > 0 and np.isfinite(recs_off[0]["kl_pre_post"]),
          f"kl={recs_off[0]['kl_pre_post']:.5f} argmax_chg={recs_off[0]['argmax_change_frac']:.3f}")

    U._restore_agent(agentC, base_snap)
    out_json = out_root / "unit_test_results.json"
    out_json.write_text(json.dumps(U.RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    n_fail = sum(1 for r in U.RESULTS if not r["pass"])
    print(f"\n[UNIT v78] {len(U.RESULTS) - n_fail}/{len(U.RESULTS)} passed -> {out_json}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
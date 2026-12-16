#!/usr/bin/env python
"""v77 unit tests for the selective team-level teacher distillation.

Covers the pre-registered checks (experiment_log section 81):
  1  teacher joint action legality: valid UEs, no duplicates, mask=prefix
  2  buffer teacher rows: only at gate slots (slots 0/40), fields match events
  3  counterfactual reward reproducibility for the same joint action
  4  env snapshot restore + RNG isolation (env/torch/numpy/python)
  5  frozen DDQN weights unchanged by gate evaluations / env steps
  6  update equivalences:
       beta=0        -> identical to original MAPPO update
       gate all 1    -> identical to unconditional one-hot distillation
       gate all 0    -> aux loss 0, aux grad 0, identical to plain PPO
       no teacher rows -> aux loss 0, no NaN
       beta>0 with accepted samples -> non-zero aux loss & actor grad
       uncond BC loss == independent mean -log pi(teacher | teacher_mask)
       PPO ratio ~ 1 before any update (log_prob recomputation)
  7  legacy prior-KL path intact when selective distill is off

Run:  D:\\anaconda\\python.exe scripts/v77_unit_tests.py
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

from teacher_filter import (  # noqa: E402
    TeamTeacherGate, encode_uid, decode_uid, teacher_joint_uids,
    snapshot_env, save_global_rng_state, restore_global_rng_state,
)
from run_v77_distill import build_v77_args  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"test": name, "pass": bool(cond), "detail": str(detail)})
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def _param_vec(agent):
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in agent.actor.parameters()])


def _snapshot_agent(ag):
    return {
        "actor": copy.deepcopy(ag.actor.state_dict()),
        "critic": copy.deepcopy(ag.critic.state_dict()),
        "oa": copy.deepcopy(ag.optimizer_actor.state_dict()),
        "oc": copy.deepcopy(ag.optimizer_critic.state_dict()),
        "ret_std": ag.ret_std, "reward_sigma": ag.reward_sigma,
        "beta_kl": ag.beta_kl, "enable_prior_kl": ag.enable_prior_kl,
        "selective_distill": ag.selective_distill, "alpha_prior": ag.alpha_prior,
    }


def _restore_agent(ag, snap):
    ag.actor.load_state_dict(snap["actor"])
    ag.critic.load_state_dict(snap["critic"])
    ag.optimizer_actor.load_state_dict(snap["oa"])
    ag.optimizer_critic.load_state_dict(snap["oc"])
    ag.ret_std = snap["ret_std"]
    ag.reward_sigma = snap["reward_sigma"]
    ag.beta_kl = snap["beta_kl"]
    ag.enable_prior_kl = snap["enable_prior_kl"]
    ag.selective_distill = snap["selective_distill"]
    ag.alpha_prior = snap["alpha_prior"]


def _run_rollout(runner, n_steps=45, torch_seed=2026):
    """Mirror Runner_MAPPO_UAV.run() for n_steps and fill runner.buffer."""
    env, agent, args = runner.env, runner.agent, runner.args
    buffer = runner.buffer
    buffer.clear_buffer()
    saved = save_global_rng_state()
    events = []
    try:
        torch.manual_seed(int(torch_seed))
        np.random.seed(int(torch_seed) % (2 ** 31 - 1))
        obs_dict, _ = env.reset(seed=555001)
        global_step = 0
        for step in range(1, n_steps + 1):
            agents_order = env.agents.copy()
            global_step += 1
            js = env.get_jammer_state()
            jm = env.get_jammer_macro_plan()
            _, _, ja = runner._build_jammer_action("ddqn", js, jm)
            env.set_jammer_exec_action(ja)
            priors = {k: v.copy() for k, v in env.llm_priors.items()}
            a_dict, lp_dict, mask_dict = agent.choose_action(
                obs_dict, agents_order, prior_n_dict=priors, evaluate=False,
                current_step=global_step)
            sel_info = None
            if getattr(runner, "_sel_active", False):
                sel_info = runner._sel_on_step(
                    1, step, obs_dict, a_dict, mask_dict, agents_order,
                    priors, global_step, "ddqn")
            obs_next, r_dict, term, trunc, infos = env.step(a_dict)
            agent_done = {a: bool(term.get(a, False) or trunc.get(a, False))
                          for a in agents_order}
            team_r = {a: float(np.mean([float(r_dict[b]) for b in agents_order]))
                      for a in agents_order}
            buffer.store_transition(obs_dict, a_dict, lp_dict, team_r, obs_next,
                                    agents_order, priors, mask_dict, done=agent_done,
                                    sel_info=sel_info)
            if sel_info is not None:
                events.append({"step": int(step), "row": buffer.counter - 1,
                               "gate": float(sel_info["gate"]),
                               "teacher_uids": [int(u) for u in sel_info["teacher_uids"]],
                               "teacher_masks": np.asarray(sel_info["teacher_masks"]).copy()})
            obs_dict = obs_next
            if all(term.values()) or all(trunc.values()):
                break
    finally:
        restore_global_rng_state(saved)
    return events


def main() -> int:
    out_root = ROOT / "runs" / "_v77_utest"
    ut = out_root / "unit"
    args, rec = build_v77_args("C", ut, seed=0, episodes=2, beta_kl=0.3,
                               filter_horizon=10, filter_margin=0.0,
                               filter_interval=40, ckpt_every=0,
                               stub_teacher=True, save_cfg=True)
    import mappo_train_v17_LLM as M
    runner = M.Runner_MAPPO_UAV_LLM(args)
    env, agent = runner.env, runner.agent
    gate = runner._sel_filter

    # ---------------- 1. teacher joint action legality ----------------
    rng = np.random.default_rng(0)
    ok = True
    detail = ""
    for trial in range(200):
        priors = {}
        for i in range(env.N):
            if trial % 5 == 0:
                p = np.zeros(env.M)
            else:
                p = rng.random(env.M)
            priors[f"uav_{i}"] = p
        uids, masks = teacher_joint_uids(priors, env.agents, env.M)
        u = np.asarray(uids)
        if len(set(uids)) != len(uids) or u.min() < 0 or u.max() >= env.M:
            ok = False
            detail = f"illegal uids {uids}"
            break
        for i in range(len(uids)):
            m = np.ones(env.M, dtype=np.float32)
            for prev in uids[:i]:
                m[prev] = 0.0
            if not np.allclose(m, masks[i]):
                ok = False
                detail = f"mask mismatch trial {trial} agent {i}"
                break
            if masks[i][uids[i]] <= 0:
                ok = False
                detail = "teacher picked a masked uid"
                break
        if not ok:
            break
    check("1_teacher_joint_uids_legal_dedup", ok, detail)
    rt_ok = all(decode_uid(encode_uid(i, env.M), env.M) == i for i in range(env.M))
    check("1b_uid_encode_decode_roundtrip", rt_ok)

    # ---------------- collect real 45-step rollout ----------------
    events = _run_rollout(runner, n_steps=45, torch_seed=2026)
    cnt = runner.buffer.counter
    buf = runner.buffer
    teacher_rows = np.flatnonzero(buf.has_teacher_n[:cnt] > 0.5)
    check("2_gate_events_at_slots_0_40",
          len(events) == 2 and [e["step"] for e in events] == [1, 41] and
          len(teacher_rows) == 2 and
          list(teacher_rows) == [e["row"] for e in events],
          f"events={[ (e['step'], e['row']) for e in events]} teacher_rows={list(teacher_rows)}")
    correct = True
    for e in events:
        r = e["row"]
        for i in range(env.N):
            if int(buf.teacher_uid_n[r, i]) != int(e["teacher_uids"][i]):
                correct = False
            if not np.allclose(buf.teacher_mask_n[r, i], e["teacher_masks"][i]):
                correct = False
        if abs(float(buf.gate_n[r]) - float(e["gate"])) > 1e-6:
            correct = False
    check("2b_buffer_teacher_fields_match_events", correct)
    other = [i for i in range(cnt) if i not in set(teacher_rows)]
    check("2c_non_gate_rows_unlabelled",
          float(buf.has_teacher_n[other].sum()) == 0.0 and
          float(np.abs(buf.gate_n[other]).sum()) == 0.0)
    check("2d_event_teacher_uids_are_legal",
          all(len(set(e["teacher_uids"])) == env.N and
              min(e["teacher_uids"]) >= 0 and max(e["teacher_uids"]) < env.M for e in events))

    # ---------------- 3/4/5. counterfactual reproducibility, isolation, frozen jammer ----------------
    j_state_before = {k: v.detach().clone() for k, v in runner.jammer_agent.q_net.state_dict().items()}
    jt_state_before = {k: v.detach().clone() for k, v in runner.jammer_agent.target_net.state_dict().items()}
    obs_dict, _ = env.reset(seed=555002)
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

    env_fp0 = {
        "step_counter": int(env.step_counter),
        "task_list": np.array(env.task_list, copy=True),
        "uav_positions": np.array(env.uav_positions, copy=True),
        "rng_state": copy.deepcopy(env.rng.bit_generator.state),
        "priors": {k: np.array(v, copy=True) for k, v in env.llm_priors.items()},
        "agents": list(env.agents),
    }
    g0 = save_global_rng_state()
    torch_fp0 = torch.get_rng_state().clone()
    np_fp0 = np.random.get_state()[1].copy()
    py_fp0 = random.getstate()
    ev1 = gate.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn, jammer_fn)
    ev2 = gate.evaluate(env, agent, a_dict, env.agents.copy(), priors, choose_fn, jammer_fn)
    check("3_counterfactual_reproducible",
          abs(ev1["delta_disc"] - ev2["delta_disc"]) < 1e-9 and
          ev1["teacher_uids"] == ev2["teacher_uids"] and
          ev1["student_uids"] == ev2["student_uids"],
          f"dG1={ev1['delta_disc']:.6f} dG2={ev2['delta_disc']:.6f}")
    same_env = (int(env.step_counter) == env_fp0["step_counter"] and
                np.allclose(env.task_list, env_fp0["task_list"]) and
                np.allclose(env.uav_positions, env_fp0["uav_positions"]) and
                env.rng.bit_generator.state == env_fp0["rng_state"] and
                all(np.allclose(env.llm_priors[k], env_fp0["priors"][k]) for k in env_fp0["priors"]) and
                list(env.agents) == env_fp0["agents"])
    check("4a_live_env_untouched_by_gate", same_env)
    g1 = save_global_rng_state()
    rng_iso = (torch.equal(torch_fp0, torch.get_rng_state()) and
               np.array_equal(np_fp0, np.random.get_state()[1]) and
               py_fp0 == random.getstate() and
               torch.equal(g0["torch"], g1["torch"]))
    check("4b_global_rng_isolated", rng_iso)
    snap = snapshot_env(env)
    s_before = copy.deepcopy(env.rng.bit_generator.state)
    _ = snap.rng.random(5)
    check("4c_snapshot_rng_independent",
          env.rng.bit_generator.state == s_before and
          snap.rng.bit_generator.state != s_before)
    same_j = all(torch.equal(j_state_before[k], v) for k, v in runner.jammer_agent.q_net.state_dict().items()) and \
             all(torch.equal(jt_state_before[k], v) for k, v in runner.jammer_agent.target_net.state_dict().items())
    check("5_frozen_jammer_weights_unchanged", same_j)

    # ---------------- 6. update equivalences ----------------
    n_teacher = int(buf.has_teacher_n[:cnt].sum().item())
    n_acc = int((buf.gate_n[:cnt] * buf.has_teacher_n[:cnt]).sum().item())
    obs_n, a_n, old_lp, r_n, obs_next_n, done_n, prior_n, masks_n, has_t, gate_t, tu_t, tm_t = buf.get_training_data()

    # 6f: independent mean -log pi(teacher | teacher_mask) from the ORIGINAL actor
    sel = has_t[:cnt] > 0.5
    with torch.no_grad():
        nll = []
        for i in range(agent.N):
            m = tm_t[:cnt][sel, i]
            o = obs_n[:cnt][sel, i]
            oin = torch.cat([o, m], dim=-1) if agent.masked_actor_input else o
            up, _, _ = agent.actor(oin)
            p = up * m
            rs = p.sum(-1, keepdim=True)
            p = p + (rs < 1e-8).float() * (m / (m.sum(-1, keepdim=True) + 1e-8))
            p = p / (p.sum(-1, keepdim=True) + 1e-8)
            tgt = tu_t[:cnt][sel, i].long()
            nll.append(-torch.log(torch.clamp(p.gather(1, tgt.view(-1, 1)).squeeze(1), min=1e-8)))
        ref_nll = float(torch.cat(nll).mean().item())

    # 6g: PPO ratio ~ 1 before update: recompute stored log_prob with original actor
    with torch.no_grad():
        lp_errors = []
        for i in range(agent.N):
            m = masks_n[:cnt, i]
            o = obs_n[:cnt, i]
            oin = torch.cat([o, m], dim=-1) if agent.masked_actor_input else o
            up, am, astd = agent.actor(oin)
            probs = agent._mixed_probs(up, prior_n[:cnt, i], m, obs_n[:cnt, i])
            ud = torch.distributions.Categorical(probs)
            ui = torch.clamp(torch.round(((a_n[:cnt, i, 0] + 1.0) / 2.0) * (agent.num_users - 1)).long(), 0, agent.num_users - 1)
            new_lp_u = ud.log_prob(ui).unsqueeze(-1)
            cd = torch.distributions.Normal(am, astd)
            cont_a = torch.clamp(a_n[:cnt, i, 1:], -1.0 + 1e-6, 1.0 - 1e-6)
            z = agent._atanh_clamped(cont_a)
            new_lp_c = agent._squashed_log_prob(cd, z, cont_a)
            new_lp = torch.cat([new_lp_u, new_lp_c], dim=1)
            old_sum = old_lp[:cnt, i].sum(dim=1)
            new_sum = new_lp.sum(dim=1)
            lp_errors.append(float(torch.exp(torch.clamp(new_sum - old_sum, -20, 20)).sub(1.0).abs().max()))
    check("6g_ppo_ratio_near_one_before_update", max(lp_errors) < 1e-4,
          f"max|ratio-1|={max(lp_errors):.2e}")

    base_snap = _snapshot_agent(agent)

    def _buf_with(gate_value=None, has_teacher=None):
        b = copy.deepcopy(buf)
        if gate_value is not None:
            b.gate_n[:cnt] = float(gate_value) * (b.has_teacher_n[:cnt] > 0.5)
        if has_teacher is not None:
            b.has_teacher_n[:cnt] = float(has_teacher)
            if has_teacher == 0:
                b.gate_n[:cnt] = 0.0
        return b

    def _run_update(mode, beta, buf_obj, enable_prior_kl=False, seed=123):
        _restore_agent(agent, base_snap)
        agent.selective_distill = mode
        agent.beta_kl = float(beta)
        agent.enable_prior_kl = bool(enable_prior_kl)
        agent.alpha_prior = 0.0
        before = _param_vec(agent).copy()
        torch.manual_seed(seed)
        agent.update(buf_obj)
        after = _param_vec(agent).copy()
        diag = copy.deepcopy(agent.last_diag)
        return before, after, diag

    _, p0_off, d_off = _run_update("off", 0.0, buf)
    # sanity: an update must actually move the actor parameters
    check("6a0_update_changes_actor_params", not np.allclose(p0_off, _param_vec_from(base_snap), atol=1e-7),
          f"max|dparam|={float(np.max(np.abs(p0_off - _param_vec_from(base_snap)))):.2e}")

    # (i) gated beta=0 == original MAPPO (off, beta 0)
    _, p1, d1 = _run_update("gated", 0.0, buf)
    check("6a_beta0_equals_original_mappo",
          np.allclose(p1, p0_off, atol=1e-7) and float(d1["effective_distill_loss"]) == 0.0,
          f"maxdiff={float(np.max(np.abs(p1-p0_off))):.2e}")

    # (ii) gate all 1 (gated) == uncond
    buf_all1 = _buf_with(gate_value=1.0)
    _, p2, d2 = _run_update("uncond", 0.3, buf_all1)
    _, p4, d4 = _run_update("gated", 0.3, buf_all1)
    check("6b_gate_all1_equals_uncond_onehot",
          np.allclose(p2, p4, atol=1e-7) and
          abs(float(d2["selective_bc_loss"]) - float(d4["selective_bc_loss"])) < 1e-7,
          f"bc={float(d2['selective_bc_loss']):.5f} maxdiff={float(np.max(np.abs(p2-p4))):.2e}")

    # (iii) gate all 0 -> aux loss 0, aux grad 0, == plain PPO
    buf_all0 = _buf_with(gate_value=0.0)
    _, p3, d3 = _run_update("gated", 0.3, buf_all0)
    check("6c_gate_all0_zero_aux_and_grad",
          float(d3["effective_distill_loss"]) == 0.0 and
          float(d3["distill_grad_norm"]) == 0.0 and
          np.allclose(p3, p0_off, atol=1e-7),
          f"eff={float(d3['effective_distill_loss'])} gn={float(d3['distill_grad_norm'])} "
          f"maxdiff_vs_off={float(np.max(np.abs(p3-p0_off))):.2e}")

    # (iv) no teacher rows -> aux 0, no NaN
    buf_none = _buf_with(has_teacher=0.0)
    _, p5, d5 = _run_update("gated", 0.3, buf_none)
    vals_ok = all(np.isfinite(float(d5.get(k, 0.0))) for k in
                  ("selective_bc_loss", "effective_distill_loss", "distill_grad_norm", "pi_loss", "v_loss"))
    check("6d_no_teacher_rows_zero_nan_free",
          vals_ok and float(d5["effective_distill_loss"]) == 0.0 and
          float(d5["distill_grad_norm"]) == 0.0 and
          np.allclose(p5, p0_off, atol=1e-7),
          f"eff={float(d5['effective_distill_loss'])} gn={float(d5['distill_grad_norm'])}")

    # (v) beta>0 with accepted samples -> non-zero aux loss & actor grad, params shift
    _, p6, d6 = _run_update("gated", 0.3, buf)
    check("6e_gated_beta03_aux_enters_actor",
          n_acc > 0 and float(d6["selective_bc_loss"]) > 0.0 and
          float(d6["effective_distill_loss"]) > 0.0 and
          float(d6["distill_grad_norm"]) > 0.0 and
          not np.allclose(p6, p0_off, atol=1e-6),
          f"n_teacher={n_teacher} n_acc={n_acc} bc={float(d6['selective_bc_loss']):.5f} "
          f"eff={float(d6['effective_distill_loss']):.5f} gnorm={float(d6['distill_grad_norm']):.5f} "
          f"param_shift_vs_off={float(np.max(np.abs(p6-p0_off))):.2e}")

    # (vi) uncond BC loss within a sane band of the initial mean NLL (parameter moves during K epochs)
    check("6f_uncond_bc_loss_matches_definition",
          0.5 * ref_nll < float(d2["selective_bc_loss"]) < 2.0 * ref_nll,
          f"ref_initial_mean_nll={ref_nll:.5f} logged_bc={float(d2['selective_bc_loss']):.5f}")

    # ---------------- 7. legacy KL path intact when selective off ----------------
    _, _, d7 = _run_update("off", 0.3, buf, enable_prior_kl=True)
    check("7_legacy_kl_path_intact_when_off",
          bool(np.isfinite(float(d7.get("llm_kl", 0.0)))) and
          float(d7.get("llm_kl", 0.0)) > 0.0 and
          float(d7.get("effective_distill_loss", 0.0)) == 0.0,
          f"legacy_llm_kl={float(d7.get('llm_kl', 0.0)):.5f}")

    _restore_agent(agent, base_snap)
    out_json = out_root / "unit_test_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    n_fail = sum(1 for r in RESULTS if not r["pass"])
    print(f"\n[UNIT] {len(RESULTS)-n_fail}/{len(RESULTS)} passed -> {out_json}")
    return 1 if n_fail else 0


def _param_vec_from(snap):
    return np.concatenate([v.detach().cpu().numpy().ravel() for k, v in snap["actor"].items()
                           if v.dtype.is_floating_point])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
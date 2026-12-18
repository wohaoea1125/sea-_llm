"""v77 selective distillation: team-level counterfactual gate for a rule teacher.

Design (pre-registered 2026-12-16, experiment_log section 81)
-------------------------------------------------------------
* Only the UAV user-selection (UE) head is distilled, with a one-hot
  behaviour-cloning loss on the validated teacher joint action:
      actor_loss = ppo_loss - ent + beta_kl * selective_bc_loss
  where for every validated teacher sample s
      selective_bc_loss = mean_s [ gate_s * ( -log pi_actor(a_teacher_s | obs_s, teacher_mask_s) ) ]
  and gate_s = 1 for all teacher samples in the "uncond" arm, or
      gate_s = 1[ G_teacher - G_student > margin ]
  in the "gated" arm.
* Gate timing: slot indices 0, 40, ... (loop step 1, 41, ...), i.e. the
  on-policy slots where the rule prior was refreshed.  The gate of slot 0
  is NOT carried over to later slots.
* Counterfactual rollout: deep-copy the live environment (never mutate the
  real one), build the teacher's sequential de-duplicated greedy joint UE
  action from the rule priors, then roll BOTH branches for H slots with the
  *same* student policy.  Only the first slot's joint UE action differs; the
  continuous action components of the first slot are the student's sampled
  ones.  Both branches start from identical environment-RNG, torch, numpy
  and python RNG states, so differences are due to the action change only,
  and the global RNG state is restored afterwards (no leakage into the real
  training stream).  The frozen DDQN jammer is deterministic (argmax) in
  both branches.
* Delta G is the gamma-discounted cumulative TEAM reward (sum over UAVs of
  the environment's per-agent reward), identical to the one the critic
  optimizes.  The undiscounted sum is logged alongside.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import torch

# Per-agent reward components exposed by the env infos; summed over UAVs for
# the component-diff diagnostics (also used by the phase-0 offline pilot).
COMP_INFO_KEYS = (
    "throughput_reward",
    "security_reward",
    "delay_reward",
    "semantic_penalty",
    "flight_energy_penalty",
    "processed_task",
    "secure_semantic_work_suts",
)


def encode_uid(uid: int, num_users: int) -> float:
    return float(uid) / max(int(num_users) - 1, 1) * 2.0 - 1.0


def decode_uid(ue_c: float, num_users: int) -> int:
    uid = int(round((float(ue_c) + 1.0) / 2.0 * (int(num_users) - 1)))
    return int(min(max(uid, 0), int(num_users) - 1))


def teacher_joint_uids(priors: dict, agents_order: list, num_users: int):
    """Greedy sequential de-duplicated argmax of the rule prior.

    Returns (uids list aligned with agents_order, masks float32 (N, M)).
    The mask of agent i is the legality mask under the TEACHER's own prefix
    (previously teacher-selected users removed), exactly the mask that must be
    fed into the actor when computing the one-hot imitation loss.
    """
    selected = set()
    uids: list[int] = []
    masks: list[np.ndarray] = []
    uni = np.ones(num_users, dtype=np.float64) / max(num_users, 1)
    for aid in agents_order:
        mask = np.ones(num_users, dtype=np.float32)
        for u in selected:
            mask[u] = 0.0
        p = priors.get(aid, None)
        p = uni.copy() if p is None else np.asarray(p, dtype=np.float64).reshape(-1)
        if p.size != num_users:
            p = uni.copy()
        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        p = np.clip(p, 0.0, None) * mask.astype(np.float64)
        if float(p.sum()) <= 1e-12:
            p = mask.astype(np.float64)
        uid = int(np.argmax(p))
        selected.add(uid)
        uids.append(uid)
        masks.append(mask)
    return uids, np.stack(masks, axis=0).astype(np.float32)


def save_global_rng_state() -> dict:
    return {
        "torch": torch.get_rng_state().clone(),
        "np": np.random.get_state(),
        "py": random.getstate(),
    }


def restore_global_rng_state(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["np"])
    random.setstate(st["py"])


def snapshot_env(env):
    """Deep-copy an env without dragging the (unpicklable) planner object."""
    planner = env.__dict__.pop("llm_joint_planner", None) if hasattr(env, "__dict__") else None
    try:
        snap = copy.deepcopy(env)
    finally:
        if planner is not None:
            env.__dict__["llm_joint_planner"] = planner
    return snap


def advance_env_rng(env, k: int) -> None:
    """Advance the env's private numpy Generator by k draws (in place).

    Channels share the same Generator object (aliasing preserved by deepcopy),
    so this re-draws the environment stochasticity for an independent-seed
    replication without touching the live training env.
    """
    if int(k) <= 0:
        return
    rng = getattr(env, "rng", None)
    if rng is not None:
        rng.random(int(k))


def deployment_action_from_uids(agent, obs_dict, agents_order, uids, num_users):
    """v81 deployment-consistent action for a given joint UID tuple.

    The UID is fixed by the teacher/candidate; the continuous action is the
    student actor's deterministic deployment output (tanh(mean)) computed under
    this candidate's OWN sequential legal prefix (earlier candidate UIDs masked).
    The latent continuous z is deterministic, so no RNG is consumed.
    """
    M = int(num_users)
    out = {}
    selected = set()
    with torch.no_grad():
        for i, aid in enumerate(agents_order):
            uid = int(uids[i])
            mask = torch.ones(M, dtype=torch.float32)
            for su in selected:
                mask[su] = 0.0
            obs = torch.tensor(np.asarray(obs_dict[aid], dtype=np.float32)).reshape(1, -1)
            obs_in = torch.cat([obs, mask.unsqueeze(0)], dim=-1) if getattr(agent, "masked_actor_input", True) else obs
            _, am, _ = agent.actor(obs_in)
            ca = torch.tanh(am).squeeze(0).detach().cpu().numpy().astype(np.float32)
            out[aid] = np.concatenate(
                [np.array([encode_uid(uid, M)], dtype=np.float32), ca]).astype(np.float32)
            selected.add(uid)
    return out


class TeamTeacherGate:
    """Team-level counterfactual gate (one instance per training runner)."""

    def __init__(self, num_users: int, num_uavs: int, horizon: int = 10,
                 margin: float = 0.0, interval: int = 40, gamma: float = 0.99,
                 mode: str = "gated", random_p_episode=None,
                 random_seed: int = 20261216):
        self.num_users = int(num_users)
        self.num_uavs = int(num_uavs)
        self.horizon = max(1, int(horizon))
        self.margin = float(margin)
        self.interval = max(1, int(interval))
        self.gamma = float(gamma)
        self.mode = str(mode)
        self.uncond = self.mode == "uncond"
        # v78 arm E: random team-level gate.  The gate bit is drawn from a
        # PRIVATE numpy Generator that is never shared with the env RNG, the
        # torch sampler or the global numpy RNG, so it cannot perturb the
        # student sampling stream or the training environment.  Acceptance
        # probability per episode follows an externally supplied pre-registered
        # schedule (matched to the v77 C-arm acceptance profile).
        self.random_mode = self.mode == "random"
        self.random_p_episode = (None if random_p_episode is None
                                 else np.asarray(random_p_episode, dtype=np.float64).reshape(-1))
        self.random_seed = int(random_seed)
        self._rng = np.random.default_rng(self.random_seed) if self.random_mode else None
        self.extra_sim_steps = 0

    def random_gate_prob(self, episode) -> float:
        if self.random_p_episode is None or self.random_p_episode.size == 0:
            return 0.635
        ep = int(episode if episode is not None else 1)
        idx = min(max(ep, 1), int(self.random_p_episode.size)) - 1
        return float(np.clip(self.random_p_episode[idx], 0.0, 1.0))

    def gate_steps(self, max_steps: int):
        return [s for s in range(1, int(max_steps) + 1) if (s - 1) % self.interval == 0]

    def should_gate(self, step: int) -> bool:
        return (int(step) - 1) % self.interval == 0

    def evaluate_deploy(self, env, agent, obs_dict, a_dict, agents_order, priors,
                        choose_fn, jammer_fn=None, branch_seed=None,
                        env_noise_offset=0, episode=None):
        """v81 DeployGate: deployment-consistent counterfactual gate.

        gate = 1[ G_teacher_deploy - G_student_greedy_deploy > margin ].
        First step:
          * student branch: student greedy joint UID + deterministic continuous
            (``agent.choose_action(evaluate=True)``);
          * teacher branch: teacher joint UID + deterministic continuous from
            the student actor under the TEACHER's own legal prefix.
        Continuation (h >= 1): same teacher-free student greedy deterministic
        policy in both branches.  The live training action/buffer is untouched
        (caller still samples on-policy); only the gate evaluation is deploy-like.
        """
        M = self.num_users
        t_uids, t_masks = teacher_joint_uids(priors, agents_order, M)
        s_action, _, _ = agent.choose_action(
            obs_dict, agents_order, prior_n_dict=None, evaluate=True, current_step=0)
        s_uids = [decode_uid(float(np.asarray(s_action[aid]).reshape(-1)[0]), M)
                  for aid in agents_order]
        first_student = {a: np.array(s_action[a], dtype=np.float32, copy=True)
                         for a in agents_order}
        first_teacher = deployment_action_from_uids(
            agent, obs_dict, agents_order, t_uids, M)

        ev = {
            "student_uids": [int(u) for u in s_uids],
            "teacher_uids": [int(u) for u in t_uids],
            "teacher_masks": t_masks,
            "agreement": float(np.mean([int(a == b) for a, b in zip(s_uids, t_uids)])),
            "deploy_mode": True,
        }
        snap = snapshot_env(env)
        if int(env_noise_offset) > 0:
            advance_env_rng(snap, int(env_noise_offset))
        saved = save_global_rng_state()
        try:
            if branch_seed is not None:
                torch.manual_seed(int(branch_seed))
            else:
                restore_global_rng_state(saved)
            b_s = self._run_branch(snap, agents_order, first_student, choose_fn, jammer_fn)
            if branch_seed is not None:
                torch.manual_seed(int(branch_seed))
            else:
                restore_global_rng_state(saved)
            b_t = self._run_branch(snap, agents_order, first_teacher, choose_fn, jammer_fn)
        finally:
            restore_global_rng_state(saved)

        delta_disc = float(b_t["disc"] - b_s["disc"])
        delta_undisc = float(b_t["undisc"] - b_s["undisc"])
        d_comps = {k: float(b_t["comps"][k] - b_s["comps"][k]) for k in COMP_INFO_KEYS}
        ev.update({
            "gate": 1.0 if delta_disc > self.margin else 0.0,
            "delta_disc": delta_disc,
            "delta_undisc": delta_undisc,
            "d_comps": d_comps,
            "branch_steps": int(b_t["steps"] + b_s["steps"]),
            "teacher_return_disc": float(b_t["disc"]),
            "student_return_disc": float(b_s["disc"]),
        })
        self.extra_sim_steps += int(b_t["steps"] + b_s["steps"])
        return ev

    # ------------------------------------------------------------------
    def _run_branch(self, snap, agents_order, first_acts, choose_fn, jammer_fn):
        env = copy.deepcopy(snap)
        acts = {a: np.array(first_acts[a], dtype=np.float32, copy=True) for a in agents_order}
        disc = 0.0
        undisc = 0.0
        comps = {k: 0.0 for k in COMP_INFO_KEYS}
        steps = 0
        for h in range(self.horizon):
            obs, r_dict, term, trunc, infos = env.step(acts)
            steps += 1
            team_r = float(sum(float(r_dict[a]) for a in agents_order))
            disc += (self.gamma ** h) * team_r
            undisc += team_r
            if infos:
                for k in COMP_INFO_KEYS:
                    d = 0.0
                    for a in agents_order:
                        d += float((infos.get(a) or {}).get(k, 0.0))
                    comps[k] += d
            done = bool(all(term.values())) or bool(all(trunc.values()))
            if done or h == self.horizon - 1:
                break
            if jammer_fn is not None:
                ja = jammer_fn(env)
                if ja is not None:
                    env.set_jammer_exec_action(ja)
            agents_now = env.agents.copy()
            next_acts, _, _ = choose_fn(obs, agents_now)
            acts = next_acts
        return {"disc": float(disc), "undisc": float(undisc), "steps": int(steps),
                "comps": comps}

    # ------------------------------------------------------------------
    def evaluate(self, env, agent, a_dict, agents_order, priors,
                 choose_fn, jammer_fn=None, student_uid_override=None,
                 branch_seed=None, env_noise_offset=0, episode=None):
        """Build the teacher action, run both counterfactual branches.

        Parameters
        ----------
        env : live training env, ready to step (jammer exec action already set)
        agent : PPO agent exposing choose_action(obs, agents_order, None, False, t)
        a_dict : the student's sampled joint action at this slot (dict aid -> (5,))
        priors : dict aid -> rule-prior vector at this slot
        choose_fn : callable(obs, agents) -> (a_dict, lp_dict, mask_dict) used for
                    the continuation slots (h >= 1) of BOTH branches
        jammer_fn : callable(env_copy) -> env action dict or None
        """
        M = self.num_users
        t_uids, t_masks = teacher_joint_uids(priors, agents_order, M)
        s_uids = []
        for aid in agents_order:
            u = decode_uid(float(np.asarray(a_dict[aid]).reshape(-1)[0]), M)
            if student_uid_override is not None:
                u = int(student_uid_override[aid])
            s_uids.append(u)

        ev = {
            "student_uids": [int(u) for u in s_uids],
            "teacher_uids": [int(u) for u in t_uids],
            "teacher_masks": t_masks,
            "agreement": float(np.mean([int(a == b) for a, b in zip(s_uids, t_uids)])),
        }
        if self.uncond:
            ev.update({"gate": 1.0, "delta_disc": float("nan"),
                       "delta_undisc": float("nan"), "d_comps": {},
                       "branch_steps": 0})
            return ev
        if self.random_mode:
            # v78 arm E: no counterfactual rollout, gate bit is a private-RNG
            # Bernoulli draw with the pre-registered per-episode acceptance
            # probability (same teacher action / timing as arms B, C, F).
            p = self.random_gate_prob(episode)
            gate = 1.0 if float(self._rng.random()) < p else 0.0
            ev.update({"gate": gate, "gate_prob": float(p),
                       "delta_disc": float("nan"), "delta_undisc": float("nan"),
                       "d_comps": {}, "branch_steps": 0})
            return ev

        # First-step joint actions: student = sampled action; teacher = same but UE slot replaced.
        first_student = {a: np.array(a_dict[a], dtype=np.float32, copy=True) for a in agents_order}
        first_teacher = {}
        for i, aid in enumerate(agents_order):
            v = np.array(a_dict[aid], dtype=np.float32, copy=True)
            v[0] = encode_uid(t_uids[i], M)
            first_teacher[aid] = v

        snap = snapshot_env(env)
        if int(env_noise_offset) > 0:
            advance_env_rng(snap, int(env_noise_offset))
        saved = save_global_rng_state()
        try:
            # Student branch
            if branch_seed is not None:
                torch.manual_seed(int(branch_seed))
            else:
                restore_global_rng_state(saved)
            b_s = self._run_branch(snap, agents_order, first_student, choose_fn, jammer_fn)
            # Teacher branch: identical env snapshot + identical RNG stream
            if branch_seed is not None:
                torch.manual_seed(int(branch_seed))
            else:
                restore_global_rng_state(saved)
            b_t = self._run_branch(snap, agents_order, first_teacher, choose_fn, jammer_fn)
        finally:
            restore_global_rng_state(saved)

        delta_disc = float(b_t["disc"] - b_s["disc"])
        delta_undisc = float(b_t["undisc"] - b_s["undisc"])
        d_comps = {k: float(b_t["comps"][k] - b_s["comps"][k]) for k in COMP_INFO_KEYS}
        ev.update({
            "gate": 1.0 if delta_disc > self.margin else 0.0,
            "delta_disc": delta_disc,
            "delta_undisc": delta_undisc,
            "d_comps": d_comps,
            "branch_steps": int(b_t["steps"] + b_s["steps"]),
            "teacher_return_disc": float(b_t["disc"]),
            "student_return_disc": float(b_s["disc"]),
        })
        self.extra_sim_steps += int(b_t["steps"] + b_s["steps"])
        return ev
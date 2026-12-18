"""
mappo_train_v17.py  (No-LLM baseline, v17 standard joint training)
========================================================
Joint training: MAPPO (UAV fleet) + DDQN (Jammer adversary).

Main changes:
  1. Standard joint training only: train MAPPO UAV and DDQN jammer together.
  2. No staged training, no UAV freeze, no curriculum phases.
  3. Logs target-link/all-link J/S diagnostics and v16 reward guards.
  4. Jammer reward uses Bob/UAV degradation with weak positive SSR-delta auxiliary term.
"""

import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

from sea_env_noLLM import MultiUAVEnv

from jammer_ddqn import (
    JammerDDQNAgent,
    JammerDDQNConfig,
    JammerActionConfig,
    get_jammer_augmented_state_dim,
)


def set_global_seeds(seed: int, deterministic_torch: bool = True):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ReplayBuffer_Multi_agent:
    def __init__(self, args):
        self.N = args.num_uavs
        self.obs_dim = args.obs_dim
        self.action_dim = args.action_dim
        self.max_episode_steps = args.max_episode_steps
        self.rollout_episodes = int(getattr(args, "rollout_episodes", 5))
        self.buffer_size = self.max_episode_steps * self.rollout_episodes
        self.counter = 0
        self.num_users = args.num_users

        self.prior_n = np.zeros((self.buffer_size, self.N, self.num_users), dtype=np.float32)
        self.mask_n = np.ones((self.buffer_size, self.N, self.num_users), dtype=np.float32)
        self.obs_n = np.zeros((self.buffer_size, self.N, self.obs_dim), dtype=np.float32)
        self.obs_next_n = np.zeros((self.buffer_size, self.N, self.obs_dim), dtype=np.float32)
        self.a_n = np.zeros((self.buffer_size, self.N, self.action_dim), dtype=np.float32)
        self.r_n = np.zeros((self.buffer_size, self.N, 1), dtype=np.float32)
        self.log_prob_n = np.zeros((self.buffer_size, self.N, self.action_dim), dtype=np.float32)
        # 2a-A3: per-agent done (was [buf, 1, 1] -> only agent0 got the flag)
        self.done_n = np.zeros((self.buffer_size, self.N, 1), dtype=np.float32)
        # v77 selective distillation (defaults: no teacher sample, gate 0)
        self.has_teacher_n = np.zeros(self.buffer_size, dtype=np.float32)
        self.gate_n = np.zeros(self.buffer_size, dtype=np.float32)
        self.teacher_uid_n = np.zeros((self.buffer_size, self.N), dtype=np.int64)
        self.teacher_mask_n = np.ones((self.buffer_size, self.N, self.num_users), dtype=np.float32)

    def store_transition(self, obs_n_dict, a_n_dict, log_prob_n_dict, r_n_dict,
                         obs_next_n_dict, agents_order, prior_n_dict, mask_n_dict, done=False,
                         sel_info=None):
        if self.counter >= self.buffer_size:
            raise RuntimeError(f"ReplayBuffer full: {self.counter}/{self.buffer_size}")
        if sel_info is not None:
            self.has_teacher_n[self.counter] = 1.0
            self.gate_n[self.counter] = float(sel_info.get("gate", 0.0))
            tu = sel_info.get("teacher_uids")
            tm = sel_info.get("teacher_masks")
            if tu is not None:
                for i in range(len(agents_order)):
                    self.teacher_uid_n[self.counter, i] = int(tu[i])
            if tm is not None:
                self.teacher_mask_n[self.counter] = np.asarray(tm, dtype=np.float32)
        else:
            self.has_teacher_n[self.counter] = 0.0
            self.gate_n[self.counter] = 0.0
        for i, aid in enumerate(agents_order):
            self.obs_n[self.counter, i] = obs_n_dict[aid]
            self.obs_next_n[self.counter, i] = obs_next_n_dict[aid]
            self.a_n[self.counter, i] = a_n_dict[aid]
            self.log_prob_n[self.counter, i] = log_prob_n_dict[aid]
            self.r_n[self.counter, i] = r_n_dict[aid]
            self.prior_n[self.counter, i] = prior_n_dict.get(
                aid, np.ones(self.num_users, dtype=np.float32) / self.num_users)
            self.mask_n[self.counter, i] = mask_n_dict.get(
                aid, np.ones(self.num_users, dtype=np.float32))
        # 2a-A3: accept scalar / dict / sequence of per-agent done flags
        if isinstance(done, dict):
            for i, aid in enumerate(agents_order):
                self.done_n[self.counter, i, 0] = float(bool(done.get(aid, False)))
        elif isinstance(done, (list, tuple, np.ndarray)):
            for i in range(len(agents_order)):
                self.done_n[self.counter, i, 0] = float(bool(done[i]))
        else:
            self.done_n[self.counter, :, 0] = float(done)
        self.counter += 1

    def get_training_data(self):
        return (
            torch.tensor(self.obs_n, dtype=torch.float32),
            torch.tensor(self.a_n, dtype=torch.float32),
            torch.tensor(self.log_prob_n, dtype=torch.float32),
            torch.tensor(self.r_n, dtype=torch.float32),
            torch.tensor(self.obs_next_n, dtype=torch.float32),
            torch.tensor(self.done_n, dtype=torch.float32),
            torch.tensor(self.prior_n, dtype=torch.float32),
            torch.tensor(self.mask_n, dtype=torch.float32),
            torch.tensor(self.has_teacher_n, dtype=torch.float32),
            torch.tensor(self.gate_n, dtype=torch.float32),
            torch.tensor(self.teacher_uid_n, dtype=torch.long),
            torch.tensor(self.teacher_mask_n, dtype=torch.float32),
        )

    def clear_buffer(self):
        self.counter = 0
        self.done_n.fill(0.0)
        self.has_teacher_n.fill(0.0)
        self.gate_n.fill(0.0)


def _ortho_init(module, gain):
    """Orthogonal init (Huang et al. 2022, 37 Implementation Details, detail #2)."""
    for m in module:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            nn.init.constant_(m.bias, 0.0)


class Actor(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_users = args.num_users
        self.num_uavs = int(getattr(args, "num_uavs", 4))
        self.obs_dim = int(getattr(args, "obs_dim", 0))
        h1, h2 = args.hidden_sizes
        # 2a-A1: actor sees obs + the UE mask (already-chosen users), because the
        # sequential de-dup mask is otherwise unobservable -> discrete head cannot learn.
        in_dim = int(getattr(args, "actor_obs_dim", args.obs_dim))
        self.base = nn.Sequential(
            nn.Linear(in_dim, h1), nn.Tanh(),
            nn.Linear(h1, h2), nn.Tanh(),
        )
        self.user_head = nn.Linear(h2, self.num_users)
        self.continuous_head = nn.Linear(h2, args.action_dim - 1)
        self.actor_logstd = nn.Parameter(torch.ones(1, args.action_dim - 1) * -0.5)
        # stage-1: orthogonal init, policy heads with small gain (0.01)
        _ortho_init(self.base, np.sqrt(2.0))
        nn.init.orthogonal_(self.user_head.weight, gain=0.01)
        nn.init.constant_(self.user_head.bias, 0.0)
        nn.init.orthogonal_(self.continuous_head.weight, gain=0.01)
        nn.init.constant_(self.continuous_head.bias, 0.0)
        # Permutation-invariant UE scoring head (default OFF, keeps old ckpts valid).
        #
        # Why this exists: the observation lists users in fixed slots
        # (loc_ue_list / task_list flattened in index order), so the dense 25-way
        # head can in principle read logit_j off slot j.  A supervised sanity check
        # (scripts/test_ue_attn_head.py) confirms it: the dense head fits
        # "argmax backlog" to 100 % in ~100 gradient steps, so representational
        # capacity is NOT the bottleneck.  What is missing is the RL credit
        # assignment -- see DIAGNOSIS_2026-12-09.md.
        #
        # This head is therefore a controlled alternative, not a fix: it scores
        # each user with one shared encoder
        #     s_j = f([ue_j - uav_i, |ue_j - uav_i|, backlog_j, blocked_j]) + g(ctx)
        # then softmaxes over j.  It has an order-of-magnitude fewer parameters in
        # the decision layer and a strong ranking prior, so if it learns the
        # schedule while the dense head does not, the difference is inductive bias;
        # if both stall, the problem is the signal.
        self.ue_attn = bool(getattr(args, "ue_attn_head", False))
        if self.ue_attn:
            self.ue_enc = nn.Sequential(
                nn.Linear(5, 64), nn.Tanh(),
                nn.Linear(64, 64), nn.Tanh(),
                nn.Linear(64, 1),
            )
            nn.init.orthogonal_(self.ue_enc[0].weight, np.sqrt(2.0))
            nn.init.constant_(self.ue_enc[0].bias, 0.0)
            nn.init.orthogonal_(self.ue_enc[2].weight, np.sqrt(2.0))
            nn.init.constant_(self.ue_enc[2].bias, 0.0)
            nn.init.orthogonal_(self.ue_enc[4].weight, gain=0.01)
            nn.init.constant_(self.ue_enc[4].bias, 0.0)

    def _ue_features(self, obs):
        """Slice per-UE relative features out of the flat observation.

        Layout produced by SeaEnv._get_obs (N = num_uavs, M = num_users):
            [0, 2N)        uav positions (flattened)
            [2N, 3N)       battery
            [3N, 3N+2M)    UE positions (flattened)
            [3N+2M, 3N+3M) backlog
            [3N+3M, 3N+4M) blocked flag
            ...            jammer / eve / power
            [-N, 0)        one-hot agent id   (only within obs_dim; the de-dup mask
                           is appended *after* obs_dim, so it must not be indexed)
        """
        N, M = self.num_uavs, self.num_users
        o = obs[..., :self.obs_dim] if self.obs_dim > 0 else obs
        uav = o[..., :2 * N].reshape(-1, N, 2)
        loc = o[..., 3 * N:3 * N + 2 * M].reshape(-1, M, 2)
        q = o[..., 3 * N + 2 * M:3 * N + 3 * M]
        blk = o[..., 3 * N + 3 * M:3 * N + 4 * M]
        aid = o[..., self.obs_dim - N:self.obs_dim] if self.obs_dim > 0 else o[..., -N:]
        idx = aid.argmax(dim=-1)
        rows = torch.arange(uav.shape[0], device=obs.device)
        me = uav[rows, idx]                              # [B, 2]
        rel = loc - me.unsqueeze(1)                      # [B, M, 2]
        dist = rel.norm(dim=-1, keepdim=True)            # [B, M, 1]
        return torch.cat([rel, dist, q.unsqueeze(-1), blk.unsqueeze(-1)], dim=-1)

    def forward(self, obs):
        feat = self.base(obs)
        am = self.continuous_head(feat)
        # 2a-A4: clamp log-std to a sane range (37 details: clamp, avoid exp blow-up)
        logstd = torch.clamp(self.actor_logstd, -20.0, 2.0).expand_as(am)
        if self.ue_attn:
            # A common scalar context offset would cancel inside softmax and
            # receive zero gradient; the shared UE scorer is the actual policy.
            scores = self.ue_enc(self._ue_features(obs)).squeeze(-1)
            # Normalise the relative geometry so the encoder sees O(1) inputs.
            up = F.softmax(scores, dim=-1)
        else:
            up = F.softmax(self.user_head(feat), dim=-1)
        return up, am, torch.exp(logstd)


class Critic(nn.Module):
    def __init__(self, args):
        super().__init__()
        h1, h2 = args.hidden_sizes
        # CTDE critic: consume the concatenated observations of all UAVs.
        in_dim = int(getattr(args, "critic_obs_dim", args.obs_dim))
        self.critic = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, 1),
        )
        # stage-1: orthogonal init (hidden sqrt(2), output 1.0)
        _ortho_init(self.critic, np.sqrt(2.0))
        last = self.critic[-1]
        nn.init.orthogonal_(last.weight, gain=1.0)
        nn.init.constant_(last.bias, 0.0)

    def forward(self, s):
        return self.critic(s)


class PPO_agent:
    def __init__(self, args):
        self.beta_kl_start = args.beta_kl
        self.beta_kl = self.beta_kl_start
        self.alpha_prior = float(getattr(args, "alpha_prior", 0.0))
        # The research V11 protocol keeps the MAPPO behavior policy equal to
        # the actor policy.  An action-prior mixture is available only as an
        # explicit ablation because it changes the policy whose ratio PPO uses.
        self.uav_prior_mode = str(getattr(args, "uav_prior_mode", "behavior_mixture")).lower()
        self.num_users = args.num_users
        self.N = args.num_uavs
        self.queue_bias_beta = float(getattr(args, "queue_bias_beta", 0.0))
        if self.queue_bias_beta < 0:
            raise ValueError("queue_bias_beta must be nonnegative")
        self.queue_obs_ref_mbits = 0.3 * float(getattr(args, "max_episode_steps", 80))
        self.obs_dim = args.obs_dim
        self.critic_obs_dim = int(getattr(args, "critic_obs_dim", self.N * self.obs_dim))
        setattr(args, "critic_obs_dim", self.critic_obs_dim)
        # 2a-A1: actor input = obs (+ UE mask when masked_actor_input=True)
        self.masked_actor_input = bool(getattr(args, "masked_actor_input", True))
        self.actor_obs_dim = int(getattr(args, "actor_obs_dim", args.obs_dim))
        self.action_dim = args.action_dim
        self.mini_batch_size = args.mini_batch_size
        self.gamma = args.gamma
        self.lamda = args.lamda
        self.epsilon = args.epsilon
        self.K_epochs = args.K_epochs
        self.entropy_coef = args.entropy_coef
        # 2a-A4: split entropy coefficients. Original code added discrete mean entropy
        # (1 scalar) to continuous sum entropy (4 dims) under ONE coefficient, giving the
        # continuous part 4x the intended weight. None -> fall back to entropy_coef.
        _ed = getattr(args, "entropy_coef_disc", None)
        _ec = getattr(args, "entropy_coef_cont", None)
        self.ent_disc_coef = float(args.entropy_coef) if _ed is None else float(_ed)
        self.ent_cont_coef = float(args.entropy_coef) if _ec is None else float(_ec)

        # ---- stage-1 additions ----
        # L-6 reward scaling: divide reward by EMA std of discounted returns
        # (Engstrom et al. 2020; Huang et al. 2022 reward scaling).
        self.reward_scaling = bool(getattr(args, "reward_scaling", False))
        self.reward_scale_ema = float(getattr(args, "reward_scale_ema", 0.05))
        self.max_grad_norm = float(getattr(args, "max_grad_norm", 0.5))
        self.ret_std = None          # running std of discounted returns
        self.reward_sigma = 1.0      # last applied divisor
        self.last_diag = {}

        self.actor = Actor(args)
        self.critic = Critic(args)

        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=args.lr_actor, eps=1e-5)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), lr=args.lr_critic, eps=1e-5)
        # eta_min used to be hard-coded (1e-5 / 1e-6). Making it configurable lets an
        # lr-sensitivity sweep scale the WHOLE cosine curve by the same factor
        # instead of collapsing all arms onto one floor at the end of training.
        # Defaults reproduce the old hard-coded values bit-for-bit.
        lr_actor_min = float(getattr(args, "lr_actor_min", 1e-5))
        lr_critic_min = float(getattr(args, "lr_critic_min", 1e-6))
        self.scheduler_actor = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_actor, T_max=args.max_train_episodes, eta_min=lr_actor_min)
        self.scheduler_critic = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_critic, T_max=args.max_train_episodes, eta_min=lr_critic_min)

    @staticmethod
    def _atanh_clamped(x, eps=1e-6):
        x = torch.clamp(x, -1.0 + eps, 1.0 - eps)
        return 0.5 * torch.log((1.0 + x) / (1.0 - x))

    @staticmethod
    def _squashed_log_prob(dist, z, a, eps=1e-6):
        return dist.log_prob(z) - torch.log(1.0 - a.pow(2) + eps)

    def _mixed_probs(self, up, prior, mask, obs=None):
        """2a-A2: single source of truth for the UE sampling distribution.

        The same function MUST be used in choose_action (where log_prob is stored)
        and in update (where log_prob is recomputed). Otherwise the PPO ratio is not
        1 at the first epoch and the gradient is systematically biased whenever
        alpha_prior > 0 or a de-dup mask is active.
        """
        if (self.uav_prior_mode == "behavior_mixture" and
                prior is not None and self.alpha_prior > 0.0):
            pr = torch.clamp(prior, min=1e-8)
            pr = pr / pr.sum(-1, keepdim=True)
            # Entropy gate (2026-12-11): a near-uniform prior carries no
            # information, and mixing it in at alpha>0 actively FLATTENS the
            # policy -- strictly worse than leaving the arm alone. The preflight
            # call returns H=3.219 nat == log(25), so gate it per agent.
            _ent = -(pr * torch.log(pr)).sum(-1, keepdim=True)
            _hmax = float(np.log(float(pr.shape[-1])))
            _gate = (_ent < 0.92 * _hmax).to(pr.dtype)
            _a = self.alpha_prior * _gate
            mixed = (1.0 - _a) * up + _a * pr
            mixed = mixed / mixed.sum(-1, keepdim=True)
        else:
            mixed = up
        if self.queue_bias_beta > 0.0:
            if obs is None:
                raise ValueError("queue-biased policy requires the current observation")
            task_offset = 3 * self.N + 2 * self.num_users
            queue_feature = obs[..., task_offset:task_offset + self.num_users]
            if queue_feature.shape[-1] != self.num_users:
                raise ValueError("observation lacks per-user queue features")
            # The linear task feature uses 0.3 Mb times the episode horizon.
            # The relative bias is monotone in the current queue and remains
            # soft: the learned actor can still select any unmasked user.
            queue_mbits = torch.clamp(queue_feature, min=0.0) * self.queue_obs_ref_mbits
            bias = torch.pow(0.1 + queue_mbits, self.queue_bias_beta)
            mixed = mixed * bias
            mixed = mixed / (mixed.sum(-1, keepdim=True) + 1e-8)
        probs = mixed * mask
        row_sum = probs.sum(-1, keepdim=True)
        fallback = (row_sum < 1e-8).float()
        probs = probs + fallback * mixed
        return probs / (probs.sum(-1, keepdim=True) + 1e-8)

    def choose_action(self, obs_n_dict, agents_order, prior_n_dict=None, evaluate=False, current_step=0):
        with torch.no_grad():
            a_n_dict, log_prob_n_dict, mask_n_dict = {}, {}, {}
            selected_users = set()

            for aid in agents_order:
                # 2a-A1: compute the de-dup mask BEFORE the forward pass so the actor
                # can observe which UEs are still available.
                mask = torch.ones(self.num_users, dtype=torch.float32)
                for su in selected_users:
                    mask[su] = 0.0

                obs = torch.tensor(obs_n_dict[aid], dtype=torch.float32).unsqueeze(0)
                obs_in = torch.cat([obs, mask.unsqueeze(0)], dim=-1) if self.masked_actor_input else obs
                up, am, astd = self.actor(obs_in)

                pr = None
                if prior_n_dict and aid in prior_n_dict:
                    pr = torch.tensor(prior_n_dict[aid], dtype=torch.float32).unsqueeze(0)

                masked_probs = self._mixed_probs(up, pr, mask, obs)

                ue_dist = torch.distributions.Categorical(masked_probs)
                ue_act = torch.argmax(masked_probs, dim=-1) if evaluate else ue_dist.sample()
                ue_lp = ue_dist.log_prob(ue_act)
                selected_users.add(int(ue_act.item()))

                cd = torch.distributions.Normal(am, astd)

                # v15/v16: tanh-squashed continuous action.
                # PPO log_prob now matches the [-1, 1] action executed by the environment.
                z = am if evaluate else cd.sample()
                ca = torch.tanh(z)
                clp = self._squashed_log_prob(cd, z, ca)

                ue_c = (ue_act.float() / max(self.num_users - 1, 1) * 2.0 - 1.0).view(1)
                a_n_dict[aid] = torch.cat([ue_c, ca.squeeze(0)], dim=0).numpy()
                log_prob_n_dict[aid] = torch.cat([ue_lp.view(1), clp.squeeze(0)], dim=0).numpy()
                mask_n_dict[aid] = mask.numpy()

        return a_n_dict, log_prob_n_dict, mask_n_dict

    def _scale_rewards(self, r_n, done_n, cnt):
        """L-6 reward scaling: r / std(discounted return), std tracked by EMA."""
        if not self.reward_scaling:
            self.reward_sigma = 1.0
            return r_n, 1.0
        with torch.no_grad():
            g = torch.zeros(self.N, 1, dtype=torch.float32)
            rets = torch.zeros(cnt, self.N, 1, dtype=torch.float32)
            for t in reversed(range(cnt)):
                nt = 1.0 - done_n[t]
                g = r_n[t] * nt + self.gamma * g * nt
                rets[t] = g
            std = float(rets.std(unbiased=False).item())
        if (not np.isfinite(std)) or std < 1e-6:
            std = 1.0
        if self.ret_std is None:
            self.ret_std = std
        else:
            self.ret_std = (1.0 - self.reward_scale_ema) * self.ret_std + self.reward_scale_ema * std
        self.reward_sigma = max(float(self.ret_std), 1.0)
        return r_n / self.reward_sigma, self.reward_sigma

    def update(self, buffer):
        obs_n, a_n, old_lp, r_n, obs_next_n, done_n, prior_n, masks_n = buffer.get_training_data()[:8]
        cnt = buffer.counter
        if cnt <= 0:
            return

        obs_n, a_n, old_lp, r_n = obs_n[:cnt], a_n[:cnt], old_lp[:cnt], r_n[:cnt]
        obs_next_n, done_n, masks_n = obs_next_n[:cnt], done_n[:cnt], masks_n[:cnt]

        r_n, sigma = self._scale_rewards(r_n, done_n, cnt)

        adv, vt = self._get_adv(r_n, obs_n, obs_next_n, done_n, cnt)
        adv_raw_std = float(adv.std(unbiased=False).item())
        mb_size = min(self.mini_batch_size, cnt)

        diag = {
            "v_loss": [], "pi_loss": [], "kl": [], "clipfrac": [],
            "ent_d": [], "ent_c": [], "gn_a": [], "gn_c": [],
            "adv_std_raw": adv_raw_std, "reward_sigma": sigma,
            "ret_std": float(self.ret_std) if self.ret_std is not None else 1.0,
        }

        for _ in range(self.K_epochs):
            for idx in BatchSampler(SubsetRandomSampler(range(cnt)), mb_size, False):
                idx = torch.tensor(idx, dtype=torch.long)

                # P0-4: per-mini-batch advantage normalization (37 details, #7)
                adv_mb = adv[idx]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std(unbiased=False) + 1e-8)

                critic_obs = obs_n[idx].reshape(-1, self.critic_obs_dim)
                # One centralized value is shared by all agents; use the
                # mean return target for the value regression.
                critic_target = vt[idx].mean(dim=1)
                v = self.critic(critic_obs)
                critic_loss = F.mse_loss(v, critic_target)
                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                gn_c = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer_critic.step()

                actor_losses = []
                for i in range(self.N):
                    mask_i = masks_n[idx, i]
                    a_obs = obs_n[idx, i]
                    if self.masked_actor_input:
                        # 2a-A1: actor sees the same (obs, mask) pair as at sampling time
                        a_obs = torch.cat([a_obs, mask_i], dim=-1)
                    up, am, astd = self.actor(a_obs)
                    # 2a-A2: rebuild the EXACT sampling distribution (prior mix + mask)
                    probs = self._mixed_probs(up, prior_n[idx, i], mask_i,
                                              obs_n[idx, i])
                    ud = torch.distributions.Categorical(probs)

                    ui = torch.round(((a_n[idx, i, 0] + 1.0) / 2.0) * (self.num_users - 1)).long()
                    ui = torch.clamp(ui, 0, self.num_users - 1)
                    new_lp_u = ud.log_prob(ui).unsqueeze(-1)

                    cd = torch.distributions.Normal(am, astd)

                    # v15/v16: buffer stores tanh-squashed actions, so recover z via atanh.
                    cont_a = torch.clamp(a_n[idx, i, 1:], -1.0 + 1e-6, 1.0 - 1e-6)
                    z = self._atanh_clamped(cont_a)
                    new_lp_c = self._squashed_log_prob(cd, z, cont_a)

                    new_lp = torch.cat([new_lp_u, new_lp_c], dim=1)

                    old_logp_sum = old_lp[idx, i].sum(dim=1, keepdim=True)
                    new_logp_sum = new_lp.sum(dim=1, keepdim=True)
                    log_ratio = torch.clamp(new_logp_sum - old_logp_sum, -20.0, 20.0)
                    ratio = torch.exp(log_ratio)

                    # P2 diagnostics: approx-KL & clip fraction
                    with torch.no_grad():
                        diag["kl"].append(float(((ratio - 1.0) - log_ratio).mean().item()))
                        diag["clipfrac"].append(
                            float(((ratio - 1.0).abs() > self.epsilon).float().mean().item()))

                    adv_i = adv_mb[:, i].detach()
                    surr1 = ratio * adv_i
                    surr2 = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * adv_i
                    policy_loss = -torch.min(surr1, surr2).mean()
                    ent_d = ud.entropy().mean()
                    ent_c = cd.entropy().sum(-1).mean()
                    with torch.no_grad():
                        diag["ent_d"].append(float(ent_d.item()))
                        diag["ent_c"].append(float(ent_c.item()))
                        diag["pi_loss"].append(float(policy_loss.item()))
                    # 2a-A4: separate coefficients instead of one mixed-scale entropy
                    actor_losses.append(
                        policy_loss - self.ent_disc_coef * ent_d - self.ent_cont_coef * ent_c)

                actor_loss = torch.stack(actor_losses).mean()
                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                gn_a = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.optimizer_actor.step()
                with torch.no_grad():
                    diag["gn_a"].append(float(gn_a))
                    diag["gn_c"].append(float(gn_c))
                    diag["v_loss"].append(float(critic_loss.item()))

        def _m(xs):
            return float(np.mean(xs)) if xs else 0.0

        self.last_diag = {k: (_m(v) if isinstance(v, list) else v) for k, v in diag.items()}
        self.last_diag["n_grad_steps"] = self.K_epochs * max(1, int(np.ceil(cnt / mb_size)))

    def _get_adv(self, r_n, obs_n, obs_next_n, done_n, cnt):
        with torch.no_grad():
            v = self.critic(obs_n.reshape(cnt, self.critic_obs_dim)).view(cnt, 1, 1)
            v_next = self.critic(obs_next_n.reshape(cnt, self.critic_obs_dim)).view(cnt, 1, 1)
            v = v.expand(-1, self.N, -1)
            v_next = v_next.expand(-1, self.N, -1)
            adv = torch.zeros_like(r_n)
            gae = torch.zeros(self.N, 1, dtype=torch.float32)

            for t in reversed(range(cnt)):
                next_nonterminal = 1.0 - done_n[t]
                delta = r_n[t] + self.gamma * v_next[t] * next_nonterminal - v[t]
                gae = delta + self.gamma * self.lamda * next_nonterminal * gae
                adv[t] = gae

            vt = adv + v
            # NOTE: advantage normalization moved to per-mini-batch inside update()
            # (P0-4, Huang et al. 2022 detail #7). Raw adv is returned here.
        return adv, vt


def team_training_rewards(rewards, agents_order):
    """Broadcast the cooperative team mean used by the shared MAPPO critic.

    The environment's local rewards and physical diagnostics remain untouched.
    Mean rather than sum keeps the return scale comparable to each agent's
    previous local reward and is proportional to the same team objective.
    """
    team_mean = float(np.mean([float(rewards[aid]) for aid in agents_order]))
    return {aid: team_mean for aid in agents_order}


class Runner_MAPPO_UAV:
    def __init__(self, args):
        self.args = args
        self.env = MultiUAVEnv(
            num_uavs=args.num_uavs, num_users=args.num_users,
            map_size=args.map_size, max_steps=args.max_episode_steps,
            use_local_llm=False,
            p_jammer_max_w=args.p_jammer_max_w,
            bandwidth_per_uav_mhz=args.bandwidth_per_uav_mhz,
            p_uplink_w=args.p_uplink_w, noise_power_w=args.noise_power_w,
            coastline_y_ratio=args.coastline_y_ratio,
            freq_hz=args.freq_hz, k_factor=args.k_factor,
            epsilon_r=args.epsilon_r,
            ground_shadowing_sigma_db=args.ground_shadowing_sigma_db,
            v_adv=args.v_adv,
            enable_adversary=args.enable_adversary,
            seed=args.seed,
            reward_weights=getattr(args, "reward_weights", None),
            offload_range_min=getattr(args, "offload_range_min", None),
            offload_range_max=getattr(args, "offload_range_max", None),
            k_range_min=getattr(args, "k_range_min", None),
            k_range_max=getattr(args, "k_range_max", None),
            eve_zone_mode=getattr(args, "eve_zone_mode", "coastal_land"),
            eve_jam_gain_db=getattr(args, "eve_jam_gain_db", 0.0),
        )

        first = self.env.possible_agents[0]
        args.obs_dim = self.env.observation_space(first).shape[0]
        args.action_dim = self.env.action_space(first).shape[0]
        args.num_uavs = self.env.N
        # 2a-A1: actor input = obs + UE mask
        args.masked_actor_input = bool(getattr(args, "masked_actor_input", True))
        args.actor_obs_dim = args.obs_dim + (args.num_users if args.masked_actor_input else 0)

        print(f"[DIM] obs_dim={args.obs_dim}, actor_obs_dim={args.actor_obs_dim}, "
              f"action_dim={args.action_dim}")

        self.agent = PPO_agent(args)
        self.buffer = ReplayBuffer_Multi_agent(args)
        self.team_reward = bool(getattr(args, "team_reward", False))
        print(f"[MAPPO-REWARD] {'team_mean' if self.team_reward else 'local_per_agent'}")
        self.uav_frozen = False
        self._load_and_freeze_uav(getattr(args, "uav_ckpt", ""))
        # v79: weight-only warm start (actor+critic) from a previous checkpoint.
        self._load_warm_start_uav(getattr(args, "warm_start_ckpt", ""))

        jed = self.env.get_jammer_state_dim()
        jfd = get_jammer_augmented_state_dim(jed, True)
        print(f"[TARGET] Jammer DDQN: env_state_dim={jed}, augmented_dim={jfd}")

        self.jammer_agent = JammerDDQNAgent(
            config=JammerDDQNConfig(
                state_dim=jed,
                device="cpu",
                gamma=float(getattr(args, "jammer_gamma", 0.99) or 0.99),
                lr=args.jammer_lr,
                batch_size=128,
                buffer_size=100000,
                epsilon_decay_steps=args.jammer_epsilon_decay_steps,
                warmup_steps=args.jammer_warmup_steps,
                train_interval=args.jammer_train_interval,
                target_update_interval=args.jammer_target_update_interval,
                llm_prior_beta=0.0,
                use_llm_in_state=False,
                seed=args.seed,
                use_huber_loss=bool(int(getattr(args, "jammer_use_huber", 0) or 0)),
                td_clamp=float(getattr(args, "jammer_td_clamp", 0.0) or 0.0),
                reward_norm=bool(int(getattr(args, "jammer_reward_norm", 0) or 0)),
            ),
            action_config=JammerActionConfig(num_channels=args.num_uavs),
        )
        self.jammer_max_move = self.env.v_adv * self.env.delta_t
        self.jammer_max_power = self.env.p_jammer_max
        # A frozen jammer removes the opponent's non-stationarity from the loop,
        # which is what makes a reward/exploration ablation attributable to its
        # own variable.  The subclass may set this to True after loading weights.
        self.jammer_frozen = False
        # v77 selective distillation is opt-in (subclass sets it); default off
        # keeps every historical arm bit-identical.
        self._sel_active = False
        print(f"[TARGET] Jammer action_dim={self.jammer_agent.get_action_dim()}")

        self._setup_logging()
        self._restore_full_state_rng()

    def _load_and_freeze_uav(self, checkpoint_path):
        """Load a deterministic UAV opponent and prevent accidental PPO updates."""
        path = str(checkpoint_path or "").strip()
        if not path:
            return
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or "actor" not in payload:
            raise ValueError(f"UAV checkpoint has no actor state_dict: {path}")
        self.agent.actor.load_state_dict(payload["actor"], strict=True)
        if "critic" in payload:
            self.agent.critic.load_state_dict(payload["critic"], strict=True)
        self.agent.actor.eval()
        self.agent.critic.eval()
        self.agent.actor.requires_grad_(False)
        self.agent.critic.requires_grad_(False)
        self.uav_frozen = True
        print(f"[UAV] frozen (deterministic actions, no PPO updates) from {path}")

    def _load_warm_start_uav(self, checkpoint_path):
        """v79 weight-only warm start: load actor/critic weights from a checkpoint.

        The historical ckpts only contain actor/critic/jammer_q/args/episode, so
        optimizer moments, reward-scaling EMA and RNG streams cannot be resumed
        strictly.  This loader defines the UNIFIED warm-start protocol used by
        every v79 arm:
          * actor + critic weights loaded (strict=True);
          * optimizer states restored only if the ckpt has them AND
            --warm_start_restore_optimizer is passed (full-state ckpts);
          * --warm_start_ret_std (if > 0) restores the reward-scaling EMA stat
            (read from the arm's own diag log at its ep200);
          * --warm_start_scheduler_steps advances the cosine LR schedulers by
            that many PPO-update steps (reconstructs continuation position);
          * Python/NumPy/PyTorch RNG states are reset by the caller's seed.
        """
        path = str(checkpoint_path or "").strip()
        if not path:
            return
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or "actor" not in payload:
            raise ValueError(f"warm-start checkpoint has no actor state_dict: {path}")
        self.agent.actor.load_state_dict(payload["actor"], strict=True)
        if "critic" in payload:
            self.agent.critic.load_state_dict(payload["critic"], strict=True)
        full_restore = bool(getattr(self.args, "warm_start_restore_full_state", False))
        if full_restore:
            # v81 strict full-state resume (optimizer + LR scheduler + reward
            # scaling EMA + RNG streams).  Refuse to silently fall back.
            need = ("optimizer_actor", "optimizer_critic",
                    "scheduler_actor", "scheduler_critic")
            missing = [k for k in need if k not in payload]
            if missing or not bool(payload.get("full_state", False)):
                raise ValueError(
                    f"--warm_start_restore_full_state requires a full-state ckpt; "
                    f"missing={missing}, full_state={payload.get('full_state', False)}")
            self.agent.optimizer_actor.load_state_dict(payload["optimizer_actor"])
            self.agent.optimizer_critic.load_state_dict(payload["optimizer_critic"])
            self.agent.scheduler_actor.load_state_dict(payload["scheduler_actor"])
            self.agent.scheduler_critic.load_state_dict(payload["scheduler_critic"])
            self.agent.ret_std = float(payload.get("ret_std", 0.0) or 0.0)
            self.agent.reward_sigma = float(payload.get("reward_sigma", max(self.agent.ret_std, 1.0)))
            self._full_state_rng_payload = payload
            print(f"[WARM-START][FULL] restored optimizer/scheduler/EMA from {path} "
                  f"(ckpt_episode={payload.get('episode')}, ret_std={self.agent.ret_std}, "
                  f"reward_sigma={self.agent.reward_sigma}, "
                  f"scheduler_actor_last_epoch={payload['scheduler_actor'].get('last_epoch')})",
                  flush=True)
        else:
            if "optimizer_actor" in payload and "optimizer_critic" in payload and \
                    bool(getattr(self.args, "warm_start_restore_optimizer", False)):
                try:
                    self.agent.optimizer_actor.load_state_dict(payload["optimizer_actor"])
                    self.agent.optimizer_critic.load_state_dict(payload["optimizer_critic"])
                except Exception as _e:
                    print(f"[WARM-START] optimizer restore skipped: {_e}")
            rs = float(getattr(self.args, "warm_start_ret_std", 0.0) or 0.0)
            if rs > 0.0:
                self.agent.ret_std = rs
                self.agent.reward_sigma = max(rs, 1.0)
            steps = int(getattr(self.args, "warm_start_scheduler_steps", 0) or 0)
            for _ in range(max(0, steps)):
                self.agent.scheduler_actor.step()
                self.agent.scheduler_critic.step()
            print(f"[WARM-START] loaded actor/critic from {path} "
                  f"(ckpt_episode={payload.get('episode')}, ret_std={getattr(self.agent, 'ret_std', None)}, "
                  f"scheduler_steps={steps}, full_state={'optimizer_actor' in payload}, "
                  f"restore_opt={bool(getattr(self.args, 'warm_start_restore_optimizer', False))})",
                  flush=True)

    def _restore_full_state_rng(self):
        """Restore torch/numpy/python/CUDA/env RNG streams captured by a full-state ckpt.

        Called at the end of Runner construction (after all network / opponent
        initialisations that may consume RNG) so that the resumed trajectory is
        the same as an uninterrupted run.
        """
        payload = getattr(self, "_full_state_rng_payload", None)
        if not payload:
            return
        try:
            if "rng_torch" in payload:
                torch.set_rng_state(payload["rng_torch"])
            if torch.cuda.is_available() and "rng_cuda" in payload:
                torch.cuda.set_rng_state_all(payload["rng_cuda"])
            if "rng_numpy" in payload:
                np.random.set_state(payload["rng_numpy"])
            if "rng_python" in payload:
                random.setstate(payload["rng_python"])
            if "rng_env" in payload:
                _er = getattr(getattr(self, "env", None), "rng", None)
                if _er is not None and hasattr(_er, "bit_generator"):
                    _er.bit_generator.state = payload["rng_env"]
            print("[WARM-START][FULL] restored torch/numpy/python/env RNG streams",
                  flush=True)
        except Exception as _e:
            raise RuntimeError(f"full-state RNG restore failed: {_e}") from _e
        finally:
            self._full_state_rng_payload = None

    def get_training_stage(self, episode):
        """Return an explicit one-sided or joint-training protocol."""
        current_jammer_mode = self.args.jammer_mode
        train_uav = not getattr(self, "uav_frozen", False)
        # A frozen jammer still *acts* (mode stays "ddqn") but never learns.
        train_jammer = (current_jammer_mode == "ddqn"
                        and not getattr(self, "jammer_frozen", False))
        uav_evaluate = bool(getattr(self, "uav_frozen", False))
        if uav_evaluate and train_jammer:
            stage_name = "jammer_training_frozen_uav"
        elif train_uav and not train_jammer:
            stage_name = "uav_training_frozen_jammer"
        elif not train_uav and not train_jammer:
            stage_name = "frozen_evaluation"
        else:
            stage_name = "joint_training"
        return current_jammer_mode, train_uav, train_jammer, uav_evaluate, stage_name

    def _setup_logging(self):
        log_dir = self.args.log_path
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        flow_tag = "frozenUAV" if getattr(self, "uav_frozen", False) else "standardJoint"
        tag = (
            f"v17{flow_tag}_users{self.args.num_users}_uavs{self.args.num_uavs}"
            f"_seed{self.args.seed}_jlr{self.args.jammer_lr:g}"
            f"_jti{self.args.jammer_train_interval}"
        )

        self.csv_path = os.path.join(log_dir, f"MAPPO_DDQN_NoLLM_{tag}_{ts}.csv")
        headers = [
            "episode", "stage", "train_uav", "train_jammer", "uav_evaluate", "total_steps",
            "uav_episode_reward", "jammer_episode_reward",
            "avg_episode_delay", "total_episode_throughput_mbits", "avg_episode_similarity",
            "total_flight_energy_joules", "total_compute_energy_joules",
            "avg_jammer_power", "avg_ssr_msuts_per_s", "avg_rsec_mbps_diag",
            "avg_delay_reward", "avg_throughput_reward", "avg_semantic_penalty", "avg_security_reward",
            "avg_secure_semantic_work_suts",
            "avg_small_task_penalty", "avg_collision_penalty", "avg_duplicate_penalty", "avg_diversity_bonus",
            "avg_collision_ratio", "avg_duplicate_ratio", "avg_duplicate_count", "avg_unique_selected_users",
            "avg_small_task_ratio", "avg_served_ratio",
            "avg_log10_gb", "avg_log10_ge", "avg_log10_gjb", "avg_log10_gje",
            "avg_rb_mbps", "avg_re_mbps", "avg_link_rsec_mbps", "rsec_positive_ratio",
            "avg_max_possible_similarity", "avg_best_semantic_k",
            "avg_sinr_b_db", "avg_snr_nojam_b_db", "avg_jammer_loss_db", "avg_semantic_k",
            "avg_similarity_gap", "avg_los_ratio_b", "avg_d_ue_uav_m", "avg_d_jam_uav_m",
            "avg_gb_gjb_ratio_db",
            "avg_all_p_sig_b_dbw", "avg_all_p_jam_b_dbw", "avg_all_jsr_b_db", "avg_all_inr_b_db",
            "avg_target_p_sig_b_dbw", "avg_target_p_jam_b_dbw", "avg_target_jsr_b_db", "avg_target_inr_b_db",
            "avg_target_sinr_b_db", "avg_target_snr_nojam_b_db", "avg_target_jammer_loss_db", "avg_target_attack_count",
            "avg_processed_reward", "avg_semantic_rate_reward", "avg_low_processing_penalty",
            "avg_quality_gate", "avg_semantic_floor_penalty", "avg_similarity_gap_penalty",
            "avg_k_low_penalty", "avg_k_high_penalty", "avg_processed_deficit_penalty",
            "avg_backlog_penalty",
            "avg_task_completion_ratio", "avg_completion_reward", "avg_completion_deficit_penalty",
            "avg_on_time_constraint_penalty", "avg_on_time_completion_fraction",
            "avg_absolute_processed_deficit_penalty",
            "avg_fake_delay_penalty", "avg_delay_completion_gate",
            "avg_processed_task_mbits", "avg_offload_ratio", "avg_processed_local_mbits", "avg_processed_edge_mbits",
            "episode_arrived_mbits", "end_backlog_mbits", "episode_served_over_arrived",
            "episode_arrived_tasks", "episode_completed_tasks", "episode_unfinished_tasks",
            "episode_task_completion_fraction", "avg_completed_task_sojourn_s",
            "episode_sojourn_p50_s", "episode_sojourn_p90_s", "episode_sojourn_p95_s",
            "episode_sojourn_p99_s", "episode_sojourn_max_s",
            "episode_sojourn_frac_le_1s", "episode_sojourn_frac_le_2s",
            "episode_sojourn_frac_le_3s", "episode_sojourn_sample_n",
            "avg_task_time_cost_s",
            "avg_selected_available_mbits",
            "avg_jammer_delta_ssr_msuts", "avg_jammer_delta_phi_b_msuts",
            "avg_jammer_attack_reward", "avg_jammer_power_penalty",
            "avg_jammer_ssr_term", "avg_jammer_ssr_norm", "avg_jammer_high_power_penalty",
            "avg_jammer_power_excess", "avg_jammer_total_ssr_msuts_per_s",
            "avg_jammer_target_ssr_msuts_per_s", "avg_jammer_target_ssr_nojam_msuts_per_s",
            "avg_jammer_target_phi_b_msuts_per_s", "avg_jammer_target_phi_b_nojam_msuts_per_s",
            "avg_jammer_target_link_count", "avg_jammer_epsilon",
            # Phase-2 jammer diagnostics (2026-11-20): Q-net health + action distribution
            "avg_jammer_td_loss", "avg_jammer_q_mean", "avg_jammer_q_max",
            "jammer_action_entropy", "jammer_power_hist", "jammer_angle_hist", "jammer_channel_hist",
            # Phase-2b (19:20): greedy-only action stats -> policy preference without epsilon noise
            "jammer_greedy_entropy", "jammer_greedy_pow_hist", "jammer_greedy_ang_hist",
            "jammer_greedy_ch_hist", "jammer_greedy_top_action", "jammer_greedy_top_share",
            "jammer_greedy_steps", "jammer_explore_ratio",
            # Phase-2d (21:20): fine-grained jammer reward decomposition
            "jam_loss_term", "jam_jsr_term", "jam_inr_term", "jam_presence_term",
            "jam_target_phi_term", "jam_system_phi_term", "jam_ssr_bonus_term",
            "jam_high_power_pen", "jam_power_cost_pen",
            # REWARD_VERSION 4: battery-reserve constraint contribution
            "avg_battery_penalty",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)

        self.link_diag_path = os.path.join(log_dir, f"link_diag_{tag}_{ts}.csv")
        link_headers = [
            "episode", "step", "agent", "channel_id", "jammed_channel", "beta_m",
            "ue_id", "ue_region", "is_los_b", "d_ue_uav_m", "d_jam_uav_m",
            "sinr_b_db", "snr_nojam_b_db", "sinr_e_db", "snr_nojam_e_db", "jammer_loss_db",
            "p_sig_b_dbw", "p_jam_b_dbw", "jsr_b_db", "inr_b_db", "is_target_channel",
            "k", "best_k", "similarity", "max_possible_similarity", "similarity_gap",
            "rb_mbps", "re_mbps", "rsec_mbps_diag",
            "phi_b_msuts_per_s", "phi_e_msuts_per_s", "ssr_msuts_per_s", "chi_e",
            "phi_b_nojam_msuts_per_s", "phi_e_nojam_msuts_per_s", "ssr_nojam_msuts_per_s",
            "jammer_delta_phi_b_msuts_per_s", "jammer_delta_ssr_msuts_per_s",
        ]
        with open(self.link_diag_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(link_headers)

        # ---- stage-1 P2: PPO diagnostics log ----
        self.diag_path = os.path.join(log_dir, f"diag_ppo_{tag}_{ts}.csv")
        diag_headers = [
            "episode", "global_step", "n_grad_steps", "v_loss", "pi_loss",
            "approx_kl", "clipfrac", "entropy_disc", "entropy_cont",
            "grad_norm_actor", "grad_norm_critic",
            "adv_std_raw", "reward_sigma", "ret_std",
            "lr_actor", "lr_critic", "buffer_steps",
            # Effective entropy coefficients.  Added 2026-12-10 (experiment_log
            # section 32) because the annulus was dead for every arm until then and
            # there was no way to verify from the logs that it actually ran.
            "ent_coef_disc", "ent_coef_cont",
        ]
        with open(self.diag_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(diag_headers)

        print(f"[LOG] episode CSV: {self.csv_path}")
        print(f"[LOG] link CSV   : {self.link_diag_path}")
        print(f"[LOG] diag CSV   : {self.diag_path}\n")

    @staticmethod
    def _mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    def _maybe_save_ckpt(self, episode):
        """Checkpoint saver.  Saves every ``save_ckpt_every`` episodes and at
        every episode in ``ckpt_milestones`` (comma separated).  All payloads have
        the legacy keys (episode/args/actor/critic/jammer_q); when
        ``save_full_state`` is true the payload also carries optimizer states,
        scheduler states, reward-scaling EMA, counters and RNG states so that a
        future run can be resumed strictly (v79)."""
        every = int(getattr(self.args, "save_ckpt_every", 0) or 0)
        ms_raw = str(getattr(self.args, "ckpt_milestones", "") or "")
        milestones = set()
        for tok in ms_raw.replace(";", ",").split(","):
            tok = tok.strip()
            if tok.isdigit():
                milestones.add(int(tok))
        if not ((every > 0 and episode % every == 0) or int(episode) in milestones):
            return
        ckpt_dir = getattr(self.args, "ckpt_dir", "") or os.path.join(
            getattr(self.args, "output_dir", "") or ".", "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        payload = {"episode": int(episode), "args": vars(self.args)}
        actor = getattr(self.agent, "actor", None)
        critic = getattr(self.agent, "critic", None)
        if actor is not None:
            payload["actor"] = actor.state_dict()
        if critic is not None:
            payload["critic"] = critic.state_dict()
        q_net = getattr(getattr(self, "jammer_agent", None), "q_net", None)
        if q_net is not None:
            payload["jammer_q"] = q_net.state_dict()
        if bool(getattr(self.args, "save_full_state", False)):
            try:
                payload["optimizer_actor"] = self.agent.optimizer_actor.state_dict()
                payload["optimizer_critic"] = self.agent.optimizer_critic.state_dict()
                payload["scheduler_actor"] = self.agent.scheduler_actor.state_dict()
                payload["scheduler_critic"] = self.agent.scheduler_critic.state_dict()
                payload["ret_std"] = float(getattr(self.agent, "ret_std", 0.0) or 0.0)
                payload["reward_sigma"] = float(getattr(self.agent, "reward_sigma", 1.0) or 1.0)
                payload["global_step"] = int(getattr(self, "_global_step", 0) or 0)
                payload["rng_python"] = random.getstate()
                payload["rng_numpy"] = np.random.get_state()
                payload["rng_torch"] = torch.get_rng_state()
                if torch.cuda.is_available():
                    payload["rng_cuda"] = torch.cuda.get_rng_state_all()
                _er = getattr(getattr(self, "env", None), "rng", None)
                if _er is not None and hasattr(_er, "bit_generator"):
                    payload["rng_env"] = _er.bit_generator.state
                payload["full_state"] = True
            except Exception as _e:
                print(f"  [CKPT][WARN] full state save partial: {_e}", flush=True)
        path = os.path.join(ckpt_dir, f"ckpt_ep{episode:05d}.pt")
        torch.save(payload, path)
        print(f"  [CKPT] saved {path}", flush=True)

    def _build_jammer_action(self, current_jammer_mode, js, jm):
        if current_jammer_mode == "none":
            return 0, {"epsilon": 0.0}, {
                "angle": 0.0, "move_distance": 0.0, "power": 0.0,
                "distance_ratio": 0.0, "power_ratio": 0.0, "target_channel": 0,
            }

        if current_jammer_mode == "fixed":
            return 0, {"epsilon": 0.0}, {
                "angle": 0.0, "move_distance": 0.0, "power": self.jammer_max_power,
                "distance_ratio": 0.0, "power_ratio": 1.0, "target_channel": 0,
            }

        if current_jammer_mode == "random":
            angle = np.random.uniform(0.0, 2.0 * np.pi)
            distance_ratio = np.random.choice([0.0, 0.5, 1.0])
            power_ratio = np.random.choice([0.0, 0.25, 0.5, 0.75, 1.0])
            target_channel = int(np.random.randint(0, max(self.env.N, 1)))
            return 0, {"epsilon": 1.0}, {
                "angle": angle,
                "move_distance": distance_ratio * self.jammer_max_move,
                "power": power_ratio * self.jammer_max_power,
                "distance_ratio": distance_ratio,
                "power_ratio": power_ratio,
                "target_channel": target_channel,
            }

        # Argmax when frozen: a learning jammer explores (epsilon-end 0.05) but a
        # frozen one must behave as a fixed, reproducible opponent.
        ji, jinfo = self.jammer_agent.select_action(
            js, jm, evaluate=bool(getattr(self, "jammer_frozen", False)))
        ja = self.jammer_agent.action_to_env(ji, self.jammer_max_move, self.jammer_max_power)
        return ji, jinfo, ja

    def _on_episode_start(self, episode):
        """Hook called at the beginning of each episode. Subclasses may override."""
        self.agent.beta_kl = self.agent.beta_kl_start * max(0.1, 1 - episode / self.args.max_train_episodes)
        self._anneal_alpha_prior(episode)
        self._anneal_entropy(episode)

    def _anneal_alpha_prior(self, episode):
        """Annealing of the LLM action-prior mixture weight (default: no-op).

        Split out of ``_on_episode_start`` because the LLM runner overrides that
        hook and used to forget ``super()``, which silently disabled every
        annealing block (see experiment_log section 26).  Subclasses must call
        this explicitly instead of relying on inheritance.
        """
        # Optional annealing of the LLM action-prior mixture weight.  With a
        # constant alpha the prior keeps overriding the learned UE policy for the
        # whole run, which measurably hurts once the actor is better than the
        # prior (v44 smoke: alpha=0.3 costs 12 % sojourn by episode 20).  Annealing
        # makes the prior shape early exploration only.  Default OFF (alpha_prior_end
        # absent or negative) keeps every earlier run bit-identical.
        # Warm start: hold the prior OFF for the first N episodes so the actor can
        # first learn the scheduling basis on its own.  Without this the prior
        # overrides an untrained actor from episode 1, which is what made every
        # constant-alpha LLM arm lose the first ~400 episodes (experiment_log 52).
        # Default 0 keeps every earlier run bit-identical.
        _warm = int(getattr(self.args, "alpha_prior_warmup_episodes", 0) or 0)
        if _warm > 0:
            if episode <= _warm:
                self.agent.alpha_prior = 0.0
                return
        _a_end = getattr(self.args, "alpha_prior_end", None)
        if (_a_end is not None and float(_a_end) >= 0.0
                and (self.agent.alpha_prior > 0.0 or _warm > 0)):
            _a_start = float(getattr(self.args, "alpha_prior", 0.0))
            _adec = int(getattr(self.args, "alpha_prior_decay_episodes", 0) or 0)
            if _adec <= 0:
                _adec = int(self.args.max_train_episodes)
            # The anneal clock starts after the warm start, not at episode 1.
            _rel = episode - 1 - _warm
            # Optional ramp-in: after a warm start the prior is switched on at
            # full strength, which shows up as a step in the return curve at the
            # first guided episode.  Ramping alpha 0 -> alpha_prior over N
            # episodes spreads that step out.  Default 0 reproduces the hard
            # switch exactly.
            _ramp = int(getattr(self.args, "alpha_prior_ramp_episodes", 0) or 0)
            if _ramp > 0 and _rel < _ramp:
                self.agent.alpha_prior = _a_start * (_rel + 1) / float(_ramp)
            else:
                _af = min(1.0, max(0.0, (_rel - _ramp) / float(_adec)))
                # Optional two-phase decay (2026-12-14, experiment_log 63.2 / 66).
                # The hole in the return curve scales with the time spent ABOVE
                # alpha ~ 0.2 (where the prior keeps overriding the actor's own
                # ordering), while the late gain scales with the integral of
                # alpha.  A pure linear decay couples the two: every extra
                # episode of dose also buys an extra episode of conflict, and
                # 63.2 measured exactly that (peak 0.3/0.4/0.6 -> hole
                # -15891/-30299/-76878, always "hole lasts as long as
                # alpha > 0.2").  two_phase decouples them: drop to
                # `alpha_prior_knee` inside the first `alpha_prior_knee_frac`
                # of the decay window, then ease to alpha_prior_end over the
                # rest, so the dose is spent at a low alpha instead of a long
                # stay above the conflict threshold.
                # Default "linear" reproduces every earlier arm bit-identically.
                _shape = str(getattr(self.args, "alpha_prior_decay_shape", "linear")
                             or "linear")
                _knee = getattr(self.args, "alpha_prior_knee", None)
                _kfrac = getattr(self.args, "alpha_prior_knee_frac", None)
                if (_shape == "two_phase" and _knee is not None and _kfrac is not None
                        and 0.0 < float(_kfrac) < 1.0):
                    _knee = float(_knee)
                    _kfrac = float(_kfrac)
                    if _af < _kfrac:
                        self.agent.alpha_prior = (
                            _a_start + (_af / _kfrac) * (_knee - _a_start))
                    else:
                        self.agent.alpha_prior = (
                            _knee + ((_af - _kfrac) / (1.0 - _kfrac))
                            * (float(_a_end) - _knee))
                else:
                    self.agent.alpha_prior = _a_start + _af * (float(_a_end) - _a_start)

    def _anneal_entropy(self, episode):
        """Linear annealing of the entropy bonus (default: no-op)."""
        # Optional linear annealing of the entropy bonus.  A constant coefficient
        # is what keeps sigma at 0.598 for 2000 episodes: the sampled policy never
        # sharpens, so the deterministic (argmax) policy stays at its initial
        # uniform solution.  Default OFF (entropy_anneal_episodes=0) keeps every
        # earlier run bit-identical.
        _anneal = int(getattr(self.args, "entropy_anneal_episodes", 0) or 0)
        if _anneal > 0:
            _frac = min(1.0, max(0.0, (episode - 1) / float(_anneal)))
            for _attr, _s_name, _e_name in (
                    ("ent_disc_coef", "entropy_coef_disc", "entropy_coef_end_disc"),
                    ("ent_cont_coef", "entropy_coef_cont", "entropy_coef_end_cont")):
                _start = getattr(self.args, _s_name, None)
                if _start is None:
                    _start = float(self.args.entropy_coef)
                _end = getattr(self.args, _e_name, None)
                if _end is None:
                    _end = _start
                setattr(self.agent, _attr,
                        float(_start) + _frac * (float(_end) - float(_start)))

    def run(self):
        print("=" * 65)
        print("[START] MAPPO + Jammer-DDQN training [v17 standard joint]")
        print(f"episodes={self.args.max_train_episodes}, steps/ep={self.args.max_episode_steps}")
        print("=" * 65)

        start_episode = max(1, int(getattr(self.args, "start_episode", 1) or 1))
        global_step = (start_episode - 1) * int(self.args.max_episode_steps)
        self._global_step = global_step
        if start_episode > 1:
            print(f"[RESUME] continuing at episode {start_episode} "
                  f"(global_step={global_step}, max_train_episodes={self.args.max_train_episodes})",
                  flush=True)
        train_start_time = time.time()
        rollout_episodes = max(1, int(getattr(self.args, "rollout_episodes", 5)))
        self.buffer.clear_buffer()
        if bool(getattr(self.args, "save_initial_ckpt", False)):
            self._maybe_save_ckpt(start_episode - 1)

        for episode in range(start_episode, self.args.max_train_episodes + 1):
            current_jammer_mode, train_uav, train_jammer, uav_evaluate, stage_name = self.get_training_stage(episode)
            if not train_uav and self.buffer.counter > 0:
                self.buffer.clear_buffer()

            ep_start = time.time()
            self._on_episode_start(episode)

            ep_uav_r = 0.0
            ep_jam_r = 0.0
            ep_delays, ep_tps, ep_sims = [], [], []
            ep_task_time_cost_s = []
            ep_fly_e, ep_comp_e = [], []
            ep_jam_pow, ep_rsec, ep_ssr = [], [], []

            ep_delay_reward, ep_throughput_reward = [], []
            ep_semantic_penalty, ep_security_reward = [], []
            ep_secure_semantic_work = []
            ep_small_task_penalty, ep_collision_penalty = [], []
            ep_battery_penalty = []
            ep_duplicate_penalty, ep_diversity_bonus = [], []

            ep_collision_ratio, ep_duplicate_ratio = [], []
            ep_duplicate_count, ep_unique_selected_users = [], []
            ep_small_task_ratio, ep_served_ratio = [], []

            ep_log10_gb, ep_log10_ge = [], []
            ep_log10_gjb, ep_log10_gje = [], []
            ep_rb_mbps, ep_re_mbps = [], []
            ep_link_rsec_mbps, ep_rsec_pos_ratio = [], []
            ep_max_possible_similarity, ep_best_semantic_k = [], []

            ep_sinrb_db, ep_snrnojam_db, ep_jloss_db = [], [], []
            ep_semantic_k, ep_sim_gap = [], []
            ep_los_ratio_b, ep_d_ue_uav, ep_d_jam_uav = [], [], []

            ep_all_p_sig_dbw, ep_all_p_jam_dbw = [], []
            ep_all_jsr_db, ep_all_inr_db = [], []
            ep_target_p_sig_dbw, ep_target_p_jam_dbw = [], []
            ep_target_jsr_db, ep_target_inr_db = [], []
            ep_target_sinr_db, ep_target_snr_nojam_db = [], []
            ep_target_jloss_db, ep_target_attack_count = [], []

            ep_processed_reward, ep_semantic_rate_reward = [], []
            ep_low_processing_penalty = []
            ep_quality_gate = []
            ep_semantic_floor_penalty = []
            ep_similarity_gap_penalty = []
            ep_k_low_penalty = []
            ep_k_high_penalty = []
            ep_processed_deficit_penalty = []
            ep_backlog_penalty = []
            ep_task_completion_ratio = []
            ep_completion_reward = []
            ep_completion_deficit_penalty = []
            ep_on_time_constraint_penalty = []
            ep_on_time_completion_fraction = []
            ep_absolute_processed_deficit_penalty = []
            ep_fake_delay_penalty = []
            ep_delay_completion_gate = []
            ep_processed_task_mbits, ep_offload_ratio = [], []
            ep_processed_local_mbits, ep_processed_edge_mbits = [], []
            ep_arrived_bits, ep_backlog_bits, ep_selected_available_bits = [], [], []

            ep_jam_delta_ssr, ep_jam_delta_phi_b = [], []
            ep_jam_attack_reward, ep_jam_power_penalty = [], []
            ep_jam_ssr_term, ep_jam_ssr_norm, ep_jam_high_power_penalty = [], [], []
            ep_jam_power_excess, ep_jam_total_ssr = [], []
            # Phase-2d: fine-grained jammer reward decomposition (9 components)
            ep_jam_c_loss, ep_jam_c_jsr, ep_jam_c_inr = [], [], []
            ep_jam_c_presence, ep_jam_c_tphi, ep_jam_c_sphi = [], [], []
            ep_jam_c_ssrbonus, ep_jam_c_powercost = [], []
            ep_jam_target_ssr, ep_jam_target_ssr_nojam = [], []
            ep_jam_target_phi_b, ep_jam_target_phi_b_nojam = [], []
            ep_jam_target_link_count, ep_jam_epsilon = [], []
            # Phase-2 diagnostics: Q-net health + action distribution
            ep_jam_td_loss, ep_jam_q_mean, ep_jam_q_max = [], [], []
            _jpow_hist = [0] * 5
            _jang_hist = [0] * 8
            _jch_hist = [0] * 4
            _jact_hist = {}
            _jact_total = 0
            # Phase-2b: same histograms but ONLY for greedy (argmax) picks -> uncontaminated policy view
            _jpow_g = [0] * 5
            _jang_g = [0] * 8
            _jch_g = [0] * 4
            _jact_g = {}
            _jact_total_g = 0
            _jexplore_total = 0

            print(f"\n{'─'*65}")
            print(f"Episode {episode}/{self.args.max_train_episodes} | stage={stage_name} | "
                  f"jammer={current_jammer_mode} | train_uav={train_uav} train_jam={train_jammer}")
            print(f"{'─'*65}")

            # Paired-episode support: identical env draw for the same episode index across arms.
            _stride = int(getattr(self.args, "reset_seed_stride", 0) or 0)
            reset_seed = int(self.args.seed) + int(episode) * _stride if _stride > 0 else None
            obs_dict, _ = self.env.reset(seed=reset_seed)
            ep_steps = 0

            for step in range(1, self.args.max_episode_steps + 1):
                agents_order = self.env.agents.copy()
                if not agents_order:
                    break

                ep_steps += 1
                global_step += 1
                self._global_step = global_step

                js = self.env.get_jammer_state()
                jm = self.env.get_jammer_macro_plan()
                ji, jinfo, ja = self._build_jammer_action(current_jammer_mode, js, jm)
                self.env.set_jammer_exec_action(ja)

                priors = {k: v.copy() for k, v in self.env.llm_priors.items()}
                a_dict, lp_dict, mask_dict = self.agent.choose_action(
                    obs_dict, agents_order, prior_n_dict=priors,
                    evaluate=(uav_evaluate and not bool(getattr(
                        self.args, "eval_stochastic_uav", False))),
                    current_step=global_step,
                )

                # v77 selective distillation hook (default off: sel_info is None
                # and the buffer entry carries has_teacher=0, gate=0).
                sel_info = None
                if getattr(self, "_sel_active", False) and train_uav:
                    sel_info = self._sel_on_step(
                        episode, step, obs_dict, a_dict, mask_dict, agents_order,
                        priors, global_step, current_jammer_mode)

                obs_next, r_dict, term, trunc, infos = self.env.step(a_dict)
                done = all(term.values()) or all(trunc.values())

                if train_uav:
                    # 2a-A3: pass per-agent termination instead of a single scalar
                    agent_done = {a: bool(term.get(a, False) or trunc.get(a, False)) for a in agents_order}
                    training_rewards = (team_training_rewards(r_dict, agents_order)
                                        if self.team_reward else r_dict)
                    self.buffer.store_transition(
                        obs_dict, a_dict, lp_dict, training_rewards, obs_next,
                        agents_order, priors, mask_dict, done=agent_done,
                        sel_info=sel_info,
                    )

                jr, jr_info = self.env.get_jammer_reward_from_infos(infos)

                if current_jammer_mode == "ddqn" and train_jammer:
                    njs = self.env.get_jammer_state()
                    njm = self.env.get_jammer_macro_plan()
                    self.jammer_agent.store_transition(js, jm, ji, jr, njs, njm, done)
                    self.jammer_agent.step()
                    _jupd = self.jammer_agent.update()
                    # Phase-2 diagnostics: only count real gradient steps (loss>0 means trained)
                    if isinstance(_jupd, dict) and _jupd.get("loss", 0.0) > 0.0:
                        ep_jam_td_loss.append(float(_jupd.get("loss", 0.0)))
                        ep_jam_q_mean.append(float(_jupd.get("q_mean", 0.0)))
                        ep_jam_q_max.append(float(_jupd.get("q_max", 0.0)))
                    # action distribution (power 5 bins / angle 8 bins / channel 4 bins)
                    try:
                        _p = float(np.clip(ja.get("power", 0.0), 0.0, 1.0))
                        _pow_bin = min(4, int(round(_p * 4)))
                        _a = float(ja.get("angle", 0.0)) % (2.0 * math.pi)
                        _ang_bin = int(_a / (2.0 * math.pi) * 8) % 8
                        _c = ja.get("target_channel", None)
                        _ch_bin = None if _c is None else max(0, min(3, int(_c)))
                        _jpow_hist[_pow_bin] += 1
                        _jang_hist[_ang_bin] += 1
                        if _ch_bin is not None:
                            _jch_hist[_ch_bin] += 1
                        _jact_hist[int(ji)] = _jact_hist.get(int(ji), 0) + 1
                        _jact_total += 1
                        # split by epsilon-greedy branch: greedy picks reveal the learned policy
                        if jinfo.get("explored", False):
                            _jexplore_total += 1
                        else:
                            _jpow_g[_pow_bin] += 1
                            _jang_g[_ang_bin] += 1
                            if _ch_bin is not None:
                                _jch_g[_ch_bin] += 1
                            _jact_g[int(ji)] = _jact_g.get(int(ji), 0) + 1
                            _jact_total_g += 1
                    except Exception:
                        pass

                ep_uav_r += sum(r_dict.values())
                ep_jam_r += jr

                fk = next(iter(infos))
                info = infos[fk]

                ep_all_p_sig_dbw.append(info.get("step_all_p_sig_b_dbw", info.get("step_avg_p_sig_b_dbw", -300.0)))
                ep_all_p_jam_dbw.append(info.get("step_all_p_jam_b_dbw", info.get("step_avg_p_jam_b_dbw", -300.0)))
                ep_all_jsr_db.append(info.get("step_all_jsr_b_db", info.get("step_avg_jsr_b_db", -300.0)))
                ep_all_inr_db.append(info.get("step_all_inr_b_db", info.get("step_avg_inr_b_db", -300.0)))
                ep_target_p_sig_dbw.append(info.get("step_target_p_sig_b_dbw", -300.0))
                ep_target_p_jam_dbw.append(info.get("step_target_p_jam_b_dbw", -300.0))
                ep_target_jsr_db.append(info.get("step_target_jsr_b_db", -300.0))
                ep_target_inr_db.append(info.get("step_target_inr_b_db", -300.0))
                ep_target_sinr_db.append(info.get("step_target_sinr_b_db", 0.0))
                ep_target_snr_nojam_db.append(info.get("step_target_snr_nojam_b_db", 0.0))
                ep_target_jloss_db.append(info.get("step_target_jammer_loss_db", 0.0))
                ep_target_attack_count.append(info.get("step_target_attack_count", 0.0))

                ep_delays.append(info.get("step_avg_delay", 0.0))
                ep_task_time_cost_s.append(info.get("step_task_time_cost_s", 0.0))
                ep_tps.append(info.get("step_total_throughput", 0.0))
                ep_arrived_bits.append(info.get("step_arrived_bits", 0.0))
                ep_backlog_bits.append(info.get("step_backlog_after_service_bits", 0.0))
                ep_selected_available_bits.append(info.get("step_selected_available_bits", 0.0))
                ep_sims.append(info.get("step_avg_similarity", 0.0))
                ep_fly_e.append(info.get("step_total_flight_energy", 0.0))
                ep_comp_e.append(info.get("step_total_compute_energy", 0.0))
                ep_jam_pow.append(info.get("jammer_power", 0.0))
                ep_rsec.append(info.get("step_total_rsec_bps_diag", 0.0))
                ep_ssr.append(info.get("step_total_ssr_suts_per_s", 0.0))

                step_delay_rewards, step_throughput_rewards = [], []
                step_semantic_penalties, step_security_rewards = [], []
                step_secure_semantic_work = []
                step_small_task_penalties, step_collision_penalties = [], []
                step_battery_penalties = []
                step_duplicate_penalties, step_diversity_bonuses = [], []
                step_processed_rewards, step_semantic_rate_rewards = [], []
                step_low_processing_penalties = []
                step_quality_gates = []
                step_semantic_floor_penalties = []
                step_similarity_gap_penalties = []
                step_k_low_penalties = []
                step_k_high_penalties = []
                step_processed_deficit_penalties = []
                step_backlog_penalties = []
                step_task_completion_ratios = []
                step_completion_rewards = []
                step_completion_deficit_penalties = []
                step_on_time_constraint_penalties = []
                step_on_time_completion_fractions = []
                step_absolute_processed_deficit_penalties = []
                step_fake_delay_penalties = []
                step_delay_completion_gates = []
                step_processed_task_mbits, step_offload_ratios = [], []
                step_processed_local_mbits, step_processed_edge_mbits = [], []

                for aid in agents_order:
                    inf = infos.get(aid, {})
                    step_delay_rewards.append(inf.get("delay_reward", 0.0))
                    step_throughput_rewards.append(inf.get("throughput_reward", 0.0))
                    step_semantic_penalties.append(inf.get("semantic_penalty", 0.0))
                    step_security_rewards.append(inf.get("security_reward", 0.0))
                    step_secure_semantic_work.append(inf.get("secure_semantic_work_suts", 0.0))
                    step_small_task_penalties.append(inf.get("small_task_penalty", 0.0))
                    step_collision_penalties.append(inf.get("collision_penalty", 0.0))
                    step_battery_penalties.append(inf.get("battery_penalty", 0.0))
                    step_duplicate_penalties.append(inf.get("duplicate_penalty", 0.0))
                    step_diversity_bonuses.append(inf.get("diversity_bonus", 0.0))
                    step_processed_rewards.append(inf.get("processed_reward", 0.0))
                    step_semantic_rate_rewards.append(inf.get("semantic_rate_reward", 0.0))
                    step_low_processing_penalties.append(inf.get("low_processing_penalty", 0.0))
                    step_quality_gates.append(inf.get("quality_gate", 0.0))
                    step_semantic_floor_penalties.append(inf.get("semantic_floor_penalty", 0.0))
                    step_similarity_gap_penalties.append(inf.get("similarity_gap_penalty", 0.0))
                    step_k_low_penalties.append(inf.get("k_low_penalty", 0.0))
                    step_k_high_penalties.append(inf.get("k_high_penalty", 0.0))
                    step_processed_deficit_penalties.append(inf.get("processed_deficit_penalty", 0.0))
                    step_backlog_penalties.append(inf.get("backlog_penalty", 0.0))
                    step_task_completion_ratios.append(inf.get("task_completion_ratio", 0.0))
                    step_completion_rewards.append(inf.get("completion_reward", 0.0))
                    step_completion_deficit_penalties.append(inf.get("completion_deficit_penalty", 0.0))
                    step_on_time_constraint_penalties.append(inf.get("on_time_constraint_penalty", 0.0))
                    step_on_time_completion_fractions.append(inf.get("on_time_completion_fraction", 0.0))
                    step_absolute_processed_deficit_penalties.append(inf.get("absolute_processed_deficit_penalty", inf.get("processed_deficit_penalty", 0.0)))
                    step_fake_delay_penalties.append(inf.get("fake_delay_penalty", 0.0))
                    step_delay_completion_gates.append(inf.get("delay_completion_gate", 0.0))
                    if inf.get("link_data_available", False):
                        step_processed_task_mbits.append(inf.get("processed_task", 0.0) / 1e6)
                        step_offload_ratios.append(inf.get("offload_ratio", 0.0))
                        step_processed_local_mbits.append(inf.get("actual_processed_locally", 0.0) / 1e6)
                        step_processed_edge_mbits.append(inf.get("actual_processed_on_edge", 0.0) / 1e6)

                ep_delay_reward.append(self._mean(step_delay_rewards))
                ep_throughput_reward.append(self._mean(step_throughput_rewards))
                ep_semantic_penalty.append(self._mean(step_semantic_penalties))
                ep_security_reward.append(self._mean(step_security_rewards))
                ep_secure_semantic_work.append(self._mean(step_secure_semantic_work))
                ep_small_task_penalty.append(self._mean(step_small_task_penalties))
                ep_collision_penalty.append(self._mean(step_collision_penalties))
                ep_battery_penalty.append(self._mean(step_battery_penalties))
                ep_duplicate_penalty.append(self._mean(step_duplicate_penalties))
                ep_diversity_bonus.append(self._mean(step_diversity_bonuses))
                ep_processed_reward.append(self._mean(step_processed_rewards))
                ep_semantic_rate_reward.append(self._mean(step_semantic_rate_rewards))
                ep_low_processing_penalty.append(self._mean(step_low_processing_penalties))
                ep_quality_gate.append(self._mean(step_quality_gates))
                ep_semantic_floor_penalty.append(self._mean(step_semantic_floor_penalties))
                ep_similarity_gap_penalty.append(self._mean(step_similarity_gap_penalties))
                ep_k_low_penalty.append(self._mean(step_k_low_penalties))
                ep_k_high_penalty.append(self._mean(step_k_high_penalties))
                ep_processed_deficit_penalty.append(self._mean(step_processed_deficit_penalties))
                ep_backlog_penalty.append(self._mean(step_backlog_penalties))
                ep_task_completion_ratio.append(self._mean(step_task_completion_ratios))
                ep_completion_reward.append(self._mean(step_completion_rewards))
                ep_completion_deficit_penalty.append(self._mean(step_completion_deficit_penalties))
                ep_on_time_constraint_penalty.append(self._mean(step_on_time_constraint_penalties))
                ep_on_time_completion_fraction.append(self._mean(step_on_time_completion_fractions))
                ep_absolute_processed_deficit_penalty.append(self._mean(step_absolute_processed_deficit_penalties))
                ep_fake_delay_penalty.append(self._mean(step_fake_delay_penalties))
                ep_delay_completion_gate.append(self._mean(step_delay_completion_gates))
                ep_processed_task_mbits.append(self._mean(step_processed_task_mbits))
                ep_offload_ratio.append(self._mean(step_offload_ratios))
                ep_processed_local_mbits.append(self._mean(step_processed_local_mbits))
                ep_processed_edge_mbits.append(self._mean(step_processed_edge_mbits))

                ep_collision_ratio.append(info.get("collision_ratio", 0.0))
                ep_duplicate_ratio.append(info.get("duplicate_ratio", info.get("collision_ratio", 0.0)))
                ep_duplicate_count.append(info.get("duplicate_count", 0.0))
                ep_unique_selected_users.append(info.get("unique_selected_users", 0.0))
                ep_small_task_ratio.append(info.get("small_task_ratio", 0.0))
                ep_served_ratio.append(info.get("served_ratio", 0.0))

                ep_log10_gb.append(info.get("link_avg_log10_gb", 0.0))
                ep_log10_ge.append(info.get("link_avg_log10_ge", 0.0))
                ep_log10_gjb.append(info.get("link_avg_log10_gjb", 0.0))
                ep_log10_gje.append(info.get("link_avg_log10_gje", 0.0))
                ep_rb_mbps.append(info.get("link_avg_rb_mbps", 0.0))
                ep_re_mbps.append(info.get("link_avg_re_mbps", 0.0))
                ep_link_rsec_mbps.append(info.get("link_avg_rsec_mbps", 0.0))
                ep_rsec_pos_ratio.append(info.get("link_rsec_positive_ratio", 0.0))

                ep_max_possible_similarity.append(info.get("step_avg_max_possible_similarity", 0.0))
                ep_best_semantic_k.append(info.get("step_avg_best_semantic_k", 0.0))

                ep_sinrb_db.append(info.get("step_avg_sinr_b_db", 0.0))
                ep_snrnojam_db.append(info.get("step_avg_snr_nojam_b_db", 0.0))
                ep_jloss_db.append(info.get("step_avg_jloss_db", 0.0))
                ep_semantic_k.append(info.get("step_avg_semantic_k", 0.0))
                ep_sim_gap.append(info.get("step_avg_similarity_gap", 0.0))
                ep_los_ratio_b.append(info.get("step_los_ratio_b", 0.0))
                ep_d_ue_uav.append(info.get("step_avg_d_ue_uav_m", 0.0))
                ep_d_jam_uav.append(info.get("step_avg_d_jam_uav_m", 0.0))

                ep_jam_delta_ssr.append(jr_info.get("jammer_attack_delta_msuts", 0.0))
                ep_jam_delta_phi_b.append(jr_info.get("jammer_delta_phi_b_msuts", 0.0))
                ep_jam_attack_reward.append(jr_info.get("jammer_attack_reward", 0.0))
                ep_jam_power_penalty.append(jr_info.get("jammer_power_penalty", 0.0))
                ep_jam_ssr_term.append(jr_info.get("jammer_ssr_term", 0.0))
                ep_jam_ssr_norm.append(jr_info.get("jammer_ssr_norm", 0.0))
                ep_jam_high_power_penalty.append(jr_info.get("jammer_high_power_penalty", 0.0))
                ep_jam_power_excess.append(jr_info.get("jammer_power_excess", 0.0))
                # Phase-2d: reward decomposition
                ep_jam_c_loss.append(jr_info.get("jammer_loss_term", 0.0))
                ep_jam_c_jsr.append(jr_info.get("jammer_jsr_term", 0.0))
                ep_jam_c_inr.append(jr_info.get("jammer_inr_term", 0.0))
                ep_jam_c_presence.append(jr_info.get("jammer_presence_term", 0.0))
                ep_jam_c_tphi.append(jr_info.get("jammer_target_phi_term", 0.0))
                ep_jam_c_sphi.append(jr_info.get("jammer_system_phi_term", 0.0))
                ep_jam_c_ssrbonus.append(jr_info.get("jammer_ssr_delta_bonus", 0.0))
                ep_jam_c_powercost.append(jr_info.get("jammer_power_cost_penalty", 0.0))
                ep_jam_total_ssr.append(jr_info.get("jammer_total_ssr_msuts_per_s", 0.0))
                ep_jam_target_ssr.append(jr_info.get("jammer_target_ssr_msuts_per_s", 0.0))
                ep_jam_target_ssr_nojam.append(jr_info.get("jammer_target_ssr_nojam_msuts_per_s", 0.0))
                ep_jam_target_phi_b.append(jr_info.get("jammer_target_phi_b_msuts_per_s", 0.0))
                ep_jam_target_phi_b_nojam.append(jr_info.get("jammer_target_phi_b_nojam_msuts_per_s", 0.0))
                ep_jam_target_link_count.append(jr_info.get("jammer_target_link_count", 0.0))
                ep_jam_epsilon.append(jinfo.get("epsilon", 0.0))

                with open(self.link_diag_path, "a", newline="", encoding="utf-8") as ldf:
                    lw = csv.writer(ldf)
                    for aid in agents_order:
                        ainf = infos.get(aid, {})
                        if not ainf.get("link_data_available", False):
                            continue
                        lw.writerow([
                            episode, step, aid,
                            ainf.get("channel_id", -1), ainf.get("jammed_channel", -1),
                            f"{ainf.get('beta_m', 0.0):.1f}",
                            ainf.get("ue_id", -1), ainf.get("ue_region", -1),
                            ainf.get("is_los_b", 0),
                            f"{ainf.get('d_ue_uav_m', 0.0):.4f}",
                            f"{ainf.get('d_jam_uav_m', 0.0):.4f}",
                            f"{ainf.get('sinr_b_db', 0.0):.4f}",
                            f"{ainf.get('snr_nojam_b_db', 0.0):.4f}",
                            f"{ainf.get('sinr_e_db', -300.0):.4f}",
                            f"{ainf.get('snr_nojam_e_db', -300.0):.4f}",
                            f"{ainf.get('jammer_loss_db', 0.0):.4f}",
                            f"{ainf.get('p_sig_b_dbw', -300.0):.4f}",
                            f"{ainf.get('p_jam_b_dbw', -300.0):.4f}",
                            f"{ainf.get('jsr_b_db', -300.0):.4f}",
                            f"{ainf.get('inr_b_db', -300.0):.4f}",
                            ainf.get("is_target_channel", 0),
                            ainf.get("semantic_k", 1), ainf.get("best_semantic_k", 1),
                            f"{ainf.get('similarity', 0.0):.6f}",
                            f"{ainf.get('max_possible_similarity', 0.0):.6f}",
                            f"{ainf.get('similarity_gap', 0.0):.6f}",
                            f"{ainf.get('rb_bps', 0.0) / 1e6:.4f}",
                            f"{ainf.get('re_bps', 0.0) / 1e6:.4f}",
                            f"{ainf.get('rsec_bps', 0.0) / 1e6:.4f}",
                            f"{ainf.get('phi_b_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('phi_e_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('ssr_suts_per_s', 0.0) / 1e6:.4f}",
                            f"{ainf.get('chi_e', 0.0):.6f}",
                            f"{ainf.get('phi_b_nojam_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('phi_e_nojam_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('ssr_nojam_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('jammer_delta_phi_b_msuts_per_s', 0.0):.4f}",
                            f"{ainf.get('jammer_delta_ssr_msuts_per_s', 0.0):.4f}",
                        ])

                if step == 1 or step % self.args.print_every == 0 or step == self.args.max_episode_steps:
                    step_uav_r = sum(r_dict.values())
                    print(
                        f"  Step {step:3d}/{self.args.max_episode_steps} | "
                        f"UAV_r={step_uav_r:+7.2f} Jam_r={jr:+6.3f} | "
                        f"delay={info.get('step_avg_delay', 0):.4f}s "
                        f"TP={info.get('step_total_throughput', 0)/1e6:.3f}Mb "
                        f"sim={info.get('step_avg_similarity', 0):.3f} "
                        f"SS-R={info.get('step_total_ssr_suts_per_s', 0)/1e6:.3f} "
                        f"JΔphi={jr_info.get('jammer_delta_phi_b_msuts', 0.0):+.3f} "
                        f"JΔssr={jr_info.get('jammer_attack_delta_msuts', 0.0):+.3f} "
                        f"pow={ja.get('power', 0):.2f}W ε={jinfo.get('epsilon', 0):.2f}",
                        flush=True,
                    )

                obs_dict = obs_next
                if done:
                    break

            should_update = train_uav and (episode % rollout_episodes == 0 or episode == self.args.max_train_episodes)
            if should_update and self.buffer.counter > 0:
                print(f"  PPO update: rollout_steps={self.buffer.counter}, rollout_episodes={rollout_episodes}", flush=True)
                self.agent.update(self.buffer)
                d = getattr(self.agent, "last_diag", {}) or {}
                if d:
                    print(
                        f"  [PPO] v_loss={d.get('v_loss', 0):.4f} pi_loss={d.get('pi_loss', 0):+.4f} "
                        f"kl={d.get('kl', 0):.5f} clip={d.get('clipfrac', 0):.3f} "
                        f"ent_d={d.get('ent_d', 0):.3f} ent_c={d.get('ent_c', 0):.3f} "
                        f"gnA={d.get('gn_a', 0):.2f} gnC={d.get('gn_c', 0):.2f} "
                        f"sigma={d.get('reward_sigma', 1):.2f}", flush=True)
                    with open(self.diag_path, "a", newline="", encoding="utf-8") as df:
                        csv.writer(df).writerow([
                            episode, global_step, d.get("n_grad_steps", 0),
                            f"{d.get('v_loss', 0):.6f}", f"{d.get('pi_loss', 0):.6f}",
                            f"{d.get('kl', 0):.6f}", f"{d.get('clipfrac', 0):.6f}",
                            f"{d.get('ent_d', 0):.6f}", f"{d.get('ent_c', 0):.6f}",
                            f"{d.get('gn_a', 0):.6f}", f"{d.get('gn_c', 0):.6f}",
                            f"{d.get('adv_std_raw', 0):.6f}", f"{d.get('reward_sigma', 1):.6f}",
                            f"{d.get('ret_std', 1):.6f}",
                            f"{self.agent.optimizer_actor.param_groups[0]['lr']:.8f}",
                            f"{self.agent.optimizer_critic.param_groups[0]['lr']:.8f}",
                            self.buffer.counter,
                            f"{float(getattr(self.agent, 'ent_disc_coef', 0.0)):.8f}",
                            f"{float(getattr(self.agent, 'ent_cont_coef', 0.0)):.8f}",
                        ])
                self.buffer.clear_buffer()
                # Advance the learning-rate schedules only when an optimizer
                # update actually occurred. This avoids calling scheduler.step()
                # before optimizer.step() during rollout accumulation episodes.
                self.agent.scheduler_actor.step()
                self.agent.scheduler_critic.step()
                # v79: optional per-update gradient diagnostics hook (LLM runner).
                if hasattr(self, "_log_grad_diag_update"):
                    try:
                        self._log_grad_diag_update(episode)
                    except Exception as _gd_e:
                        print(f"[GRAD-DIAG] write failed: {_gd_e}", flush=True)
            self._maybe_save_ckpt(episode)

            # Episode statistics.
            ad = self._mean(ep_delays)
            ttp = float(np.sum(ep_tps)) / 1e6 if ep_tps else 0.0
            episode_arrived_mbits = float(np.sum(ep_arrived_bits)) / 1e6
            end_backlog_mbits = float(ep_backlog_bits[-1]) / 1e6 if ep_backlog_bits else 0.0
            episode_served_over_arrived = ttp / max(episode_arrived_mbits, 1e-9)
            episode_arrived_tasks = int(info.get("step_arrived_tasks", 0) * ep_steps)
            episode_completed_tasks = int(info.get("episode_completed_tasks", 0))
            episode_unfinished_tasks = int(info.get("episode_unfinished_tasks", 0))
            episode_task_completion_fraction = float(info.get("episode_task_completion_fraction", 0.0))
            avg_completed_task_sojourn_s = float(info.get("episode_mean_completed_task_sojourn_s", 0.0))
            # Tail distribution of the completed-task sojourn (env writes it only on
            # the terminal step, so a non-terminal info would report 0.0 here).
            soj_p50 = float(info.get("episode_sojourn_p50_s", 0.0))
            soj_p90 = float(info.get("episode_sojourn_p90_s", 0.0))
            soj_p95 = float(info.get("episode_sojourn_p95_s", 0.0))
            soj_p99 = float(info.get("episode_sojourn_p99_s", 0.0))
            soj_max = float(info.get("episode_sojourn_max_s", 0.0))
            soj_le1 = float(info.get("episode_sojourn_frac_le_1s", 0.0))
            soj_le2 = float(info.get("episode_sojourn_frac_le_2s", 0.0))
            soj_le3 = float(info.get("episode_sojourn_frac_le_3s", 0.0))
            soj_n = int(info.get("episode_sojourn_sample_n", 0))
            avg_task_time_cost_s = self._mean(ep_task_time_cost_s)
            avg_selected_available_mbits = self._mean(ep_selected_available_bits) / 1e6
            asim = self._mean(ep_sims)
            tfe = float(np.sum(ep_fly_e)) if ep_fly_e else 0.0
            tce = float(np.sum(ep_comp_e)) if ep_comp_e else 0.0
            ajp = self._mean(ep_jam_pow)
            arsec = self._mean(ep_rsec) / 1e6
            assr = self._mean(ep_ssr) / 1e6

            avg_delay_reward = self._mean(ep_delay_reward)
            avg_throughput_reward = self._mean(ep_throughput_reward)
            avg_semantic_penalty = self._mean(ep_semantic_penalty)
            avg_security_reward = self._mean(ep_security_reward)
            avg_secure_semantic_work = self._mean(ep_secure_semantic_work)
            avg_small_task_penalty = self._mean(ep_small_task_penalty)
            avg_collision_penalty = self._mean(ep_collision_penalty)
            avg_battery_penalty = self._mean(ep_battery_penalty)
            avg_duplicate_penalty = self._mean(ep_duplicate_penalty)
            avg_diversity_bonus = self._mean(ep_diversity_bonus)

            avg_collision_ratio = self._mean(ep_collision_ratio)
            avg_duplicate_ratio = self._mean(ep_duplicate_ratio)
            avg_duplicate_count = self._mean(ep_duplicate_count)
            avg_unique_selected_users = self._mean(ep_unique_selected_users)
            avg_small_task_ratio = self._mean(ep_small_task_ratio)
            avg_served_ratio = self._mean(ep_served_ratio)

            avg_log10_gb = self._mean(ep_log10_gb)
            avg_log10_ge = self._mean(ep_log10_ge)
            avg_log10_gjb = self._mean(ep_log10_gjb)
            avg_log10_gje = self._mean(ep_log10_gje)
            avg_gb_gjb_ratio_db = 10.0 * (avg_log10_gb - avg_log10_gjb)

            avg_rb_mbps = self._mean(ep_rb_mbps)
            avg_re_mbps = self._mean(ep_re_mbps)
            avg_link_rsec_mbps = self._mean(ep_link_rsec_mbps)
            avg_rsec_pos_ratio = self._mean(ep_rsec_pos_ratio)
            avg_max_possible_similarity = self._mean(ep_max_possible_similarity)
            avg_best_semantic_k = self._mean(ep_best_semantic_k)

            avg_sinrb_db = self._mean(ep_sinrb_db)
            avg_snrnojam_db = self._mean(ep_snrnojam_db)
            avg_jloss_db = self._mean(ep_jloss_db)
            avg_semantic_k_val = self._mean(ep_semantic_k)
            avg_sim_gap = self._mean(ep_sim_gap)
            avg_los_ratio_b = self._mean(ep_los_ratio_b)
            avg_d_ue_uav = self._mean(ep_d_ue_uav)
            avg_d_jam_uav = self._mean(ep_d_jam_uav)

            avg_all_p_sig_dbw = self._mean(ep_all_p_sig_dbw)
            avg_all_p_jam_dbw = self._mean(ep_all_p_jam_dbw)
            avg_all_jsr_db = self._mean(ep_all_jsr_db)
            avg_all_inr_db = self._mean(ep_all_inr_db)
            avg_target_p_sig_dbw = self._mean(ep_target_p_sig_dbw)
            avg_target_p_jam_dbw = self._mean(ep_target_p_jam_dbw)
            avg_target_jsr_db = self._mean(ep_target_jsr_db)
            avg_target_inr_db = self._mean(ep_target_inr_db)
            avg_target_sinr_db = self._mean(ep_target_sinr_db)
            avg_target_snr_nojam_db = self._mean(ep_target_snr_nojam_db)
            avg_target_jloss_db = self._mean(ep_target_jloss_db)
            avg_target_attack_count = self._mean(ep_target_attack_count)

            avg_processed_reward = self._mean(ep_processed_reward)
            avg_semantic_rate_reward = self._mean(ep_semantic_rate_reward)
            avg_low_processing_penalty = self._mean(ep_low_processing_penalty)
            avg_quality_gate = self._mean(ep_quality_gate)
            avg_semantic_floor_penalty = self._mean(ep_semantic_floor_penalty)
            avg_similarity_gap_penalty = self._mean(ep_similarity_gap_penalty)
            avg_k_low_penalty = self._mean(ep_k_low_penalty)
            avg_k_high_penalty = self._mean(ep_k_high_penalty)
            avg_processed_deficit_penalty = self._mean(ep_processed_deficit_penalty)
            avg_backlog_penalty = self._mean(ep_backlog_penalty)
            avg_task_completion_ratio = self._mean(ep_task_completion_ratio)
            avg_completion_reward = self._mean(ep_completion_reward)
            avg_completion_deficit_penalty = self._mean(ep_completion_deficit_penalty)
            avg_on_time_constraint_penalty = self._mean(ep_on_time_constraint_penalty)
            avg_on_time_completion_fraction = self._mean(ep_on_time_completion_fraction)
            avg_absolute_processed_deficit_penalty = self._mean(ep_absolute_processed_deficit_penalty)
            avg_fake_delay_penalty = self._mean(ep_fake_delay_penalty)
            avg_delay_completion_gate = self._mean(ep_delay_completion_gate)
            avg_processed_task_mbits = self._mean(ep_processed_task_mbits)
            avg_offload_ratio = self._mean(ep_offload_ratio)
            avg_processed_local_mbits = self._mean(ep_processed_local_mbits)
            avg_processed_edge_mbits = self._mean(ep_processed_edge_mbits)

            avg_jam_delta_ssr = self._mean(ep_jam_delta_ssr)
            avg_jam_delta_phi_b = self._mean(ep_jam_delta_phi_b)
            avg_jam_attack_reward = self._mean(ep_jam_attack_reward)
            avg_jam_power_penalty = self._mean(ep_jam_power_penalty)
            avg_jam_ssr_term = self._mean(ep_jam_ssr_term)
            avg_jam_ssr_norm = self._mean(ep_jam_ssr_norm)
            avg_jam_high_power_penalty = self._mean(ep_jam_high_power_penalty)
            avg_jam_power_excess = self._mean(ep_jam_power_excess)
            # Phase-2d reward decomposition means
            avg_jam_c_loss = self._mean(ep_jam_c_loss)
            avg_jam_c_jsr = self._mean(ep_jam_c_jsr)
            avg_jam_c_inr = self._mean(ep_jam_c_inr)
            avg_jam_c_presence = self._mean(ep_jam_c_presence)
            avg_jam_c_tphi = self._mean(ep_jam_c_tphi)
            avg_jam_c_sphi = self._mean(ep_jam_c_sphi)
            avg_jam_c_ssrbonus = self._mean(ep_jam_c_ssrbonus)
            avg_jam_c_powercost = self._mean(ep_jam_c_powercost)
            avg_jam_total_ssr = self._mean(ep_jam_total_ssr)
            avg_jam_target_ssr = self._mean(ep_jam_target_ssr)
            avg_jam_target_ssr_nojam = self._mean(ep_jam_target_ssr_nojam)
            avg_jam_target_phi_b = self._mean(ep_jam_target_phi_b)
            avg_jam_target_phi_b_nojam = self._mean(ep_jam_target_phi_b_nojam)
            avg_jam_target_link_count = self._mean(ep_jam_target_link_count)
            avg_jam_epsilon = self._mean(ep_jam_epsilon)

            # Phase-2 jammer diagnostics: Q health + action entropy/histograms
            avg_jam_td_loss = self._mean(ep_jam_td_loss)
            avg_jam_q_mean = self._mean(ep_jam_q_mean)
            avg_jam_q_max = self._mean(ep_jam_q_max)
            if _jact_total > 0:
                _probs = np.array([v / _jact_total for v in _jact_hist.values()], dtype=np.float64)
                jam_act_entropy = float(-(  _probs * np.log(_probs + 1e-12)).sum())
                _tot = float(_jact_total)
                jam_pow_hist = "|".join(f"{v / _tot:.2f}" for v in _jpow_hist)
                jam_ang_hist = "|".join(f"{v / _tot:.2f}" for v in _jang_hist)
                jam_ch_hist = "|".join(f"{v / max(1.0, sum(_jch_hist)):.2f}" for v in _jch_hist)
            else:
                jam_act_entropy, jam_pow_hist, jam_ang_hist, jam_ch_hist = 0.0, "", "", ""

            # Phase-2b: greedy-only policy view (removes epsilon-greedy random noise)
            jam_greedy_steps = _jact_total_g
            jam_explore_ratio = (_jexplore_total / _jact_total) if _jact_total > 0 else 0.0
            if _jact_total_g > 0:
                _pg = np.array([v / _jact_total_g for v in _jact_g.values()], dtype=np.float64)
                jam_greedy_entropy = float(-(_pg * np.log(_pg + 1e-12)).sum())
                _tg = float(_jact_total_g)
                jam_greedy_pow_hist = "|".join(f"{v / _tg:.2f}" for v in _jpow_g)
                jam_greedy_ang_hist = "|".join(f"{v / _tg:.2f}" for v in _jang_g)
                _sumc = max(1.0, float(sum(_jch_g)))
                jam_greedy_ch_hist = "|".join(f"{v / _sumc:.2f}" for v in _jch_g)
                _top = max(_jact_g.items(), key=lambda kv: kv[1])
                jam_greedy_top_action = int(_top[0])
                jam_greedy_top_share = float(_top[1] / _tg)
            else:
                jam_greedy_entropy = 0.0
                jam_greedy_pow_hist = jam_greedy_ang_hist = jam_greedy_ch_hist = ""
                jam_greedy_top_action = -1
                jam_greedy_top_share = 0.0

            ep_time = time.time() - ep_start
            total_time = time.time() - train_start_time
            eta = (total_time / max(episode, 1)) * (self.args.max_train_episodes - episode)

            print(f"\n  ╔══ Episode {episode} Summary ══")
            print(f"  | stage={stage_name} steps={ep_steps} time={ep_time:.1f}s ETA={eta/60:.1f}min")
            print(f"  | UAV_reward={ep_uav_r:+.2f} Jam_reward={ep_jam_r:+.2f}")
            print(f"  | delay={ad:.4f}s throughput={ttp:.2f}Mb sim={asim:.4f} SSR={assr:.3f}Msuts/s")
            print(f"  | Jam power={ajp:.3f}W J_ssr_term={avg_jam_ssr_term:+.4f} highP_pen={avg_jam_high_power_penalty:.4f} eps={avg_jam_epsilon:.3f}")
            print(f"  | Reward parts: delay={avg_delay_reward:.3f}, throughput={avg_throughput_reward:.3f}, semantic={avg_semantic_penalty:.3f}, security={avg_security_reward:.3f}")
            print(f"  | Reward subparts: processed={avg_processed_reward:.3f}, sem_rate={avg_semantic_rate_reward:.3f}, low_proc={avg_low_processing_penalty:.3f}")
            print(f"  | v16 guards: qgate={avg_quality_gate:.3f}, sim_floor={avg_semantic_floor_penalty:.3f}, gap_pen={avg_similarity_gap_penalty:.3f}, k_pen={avg_k_low_penalty:.3f}, proc_def={avg_processed_deficit_penalty:.3f}")
            print(f"  | completion: ratio={avg_task_completion_ratio:.3f}, on_time={avg_on_time_completion_fraction:.3f}, on_time_pen={avg_on_time_constraint_penalty:.3f}, reward={avg_completion_reward:.3f}, comp_def={avg_completion_deficit_penalty:.3f}")
            print(f"  | Link: Rb={avg_rb_mbps:.3f}Mbps Re={avg_re_mbps:.3f}Mbps Jloss={avg_jloss_db:.2f}dB dJU={avg_d_jam_uav:.1f}m")
            print(f"  | Target J/S: JSR={avg_target_jsr_db:.2f}dB INR={avg_target_inr_db:.2f}dB Jloss={avg_target_jloss_db:.2f}dB count={avg_target_attack_count:.2f}")
            print(f"  | Process: proc={avg_processed_task_mbits:.4f}Mb arrived={episode_arrived_mbits:.1f}Mb served/arrived={episode_served_over_arrived:.3f} backlog={end_backlog_mbits:.1f}Mb")
            print(f"  ╚{'═'*50}")

            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    episode, stage_name, int(train_uav), int(train_jammer), int(uav_evaluate), ep_steps,
                    ep_uav_r, ep_jam_r,
                    ad, ttp, asim, tfe, tce, ajp, assr, arsec,
                    avg_delay_reward, avg_throughput_reward, avg_semantic_penalty, avg_security_reward,
                    avg_secure_semantic_work,
                    avg_small_task_penalty, avg_collision_penalty, avg_duplicate_penalty, avg_diversity_bonus,
                    avg_collision_ratio, avg_duplicate_ratio, avg_duplicate_count, avg_unique_selected_users,
                    avg_small_task_ratio, avg_served_ratio,
                    avg_log10_gb, avg_log10_ge, avg_log10_gjb, avg_log10_gje,
                    avg_rb_mbps, avg_re_mbps, avg_link_rsec_mbps, avg_rsec_pos_ratio,
                    avg_max_possible_similarity, avg_best_semantic_k,
                    avg_sinrb_db, avg_snrnojam_db, avg_jloss_db, avg_semantic_k_val,
                    avg_sim_gap, avg_los_ratio_b, avg_d_ue_uav, avg_d_jam_uav,
                    avg_gb_gjb_ratio_db,
                    avg_all_p_sig_dbw, avg_all_p_jam_dbw, avg_all_jsr_db, avg_all_inr_db,
                    avg_target_p_sig_dbw, avg_target_p_jam_dbw, avg_target_jsr_db, avg_target_inr_db,
                    avg_target_sinr_db, avg_target_snr_nojam_db, avg_target_jloss_db, avg_target_attack_count,
                    avg_processed_reward, avg_semantic_rate_reward, avg_low_processing_penalty,
                    avg_quality_gate, avg_semantic_floor_penalty, avg_similarity_gap_penalty,
                    avg_k_low_penalty, avg_k_high_penalty, avg_processed_deficit_penalty,
                    avg_backlog_penalty,
                    avg_task_completion_ratio, avg_completion_reward, avg_completion_deficit_penalty,
                    avg_on_time_constraint_penalty, avg_on_time_completion_fraction,
                    avg_absolute_processed_deficit_penalty,
                    avg_fake_delay_penalty, avg_delay_completion_gate,
                    avg_processed_task_mbits, avg_offload_ratio, avg_processed_local_mbits, avg_processed_edge_mbits,
                    episode_arrived_mbits, end_backlog_mbits, episode_served_over_arrived,
                    episode_arrived_tasks, episode_completed_tasks, episode_unfinished_tasks,
                    episode_task_completion_fraction, avg_completed_task_sojourn_s,
                    soj_p50, soj_p90, soj_p95, soj_p99, soj_max,
                    soj_le1, soj_le2, soj_le3, soj_n,
                    avg_task_time_cost_s,
                    avg_selected_available_mbits,
                    avg_jam_delta_ssr, avg_jam_delta_phi_b,
                    avg_jam_attack_reward, avg_jam_power_penalty,
                    avg_jam_ssr_term, avg_jam_ssr_norm, avg_jam_high_power_penalty,
                    avg_jam_power_excess, avg_jam_total_ssr,
                    avg_jam_target_ssr, avg_jam_target_ssr_nojam,
                    avg_jam_target_phi_b, avg_jam_target_phi_b_nojam,
                    avg_jam_target_link_count, avg_jam_epsilon,
                    avg_jam_td_loss, avg_jam_q_mean, avg_jam_q_max,
                    jam_act_entropy, jam_pow_hist, jam_ang_hist, jam_ch_hist,
                    jam_greedy_entropy, jam_greedy_pow_hist, jam_greedy_ang_hist,
                    jam_greedy_ch_hist, jam_greedy_top_action, jam_greedy_top_share,
                    jam_greedy_steps, jam_explore_ratio,
                    # Phase-2d reward decomposition
                    avg_jam_c_loss, avg_jam_c_jsr, avg_jam_c_inr, avg_jam_c_presence,
                    avg_jam_c_tphi, avg_jam_c_sphi, avg_jam_c_ssrbonus,
                    avg_jam_high_power_penalty, avg_jam_c_powercost,
                    avg_battery_penalty,
                ])

            # v77 selective distillation per-episode diagnostics (hook defined
            # by the LLM runner; no-op unless the arm enables selective distill).
            if getattr(self, "_sel_active", False) and hasattr(self, "_sel_log_episode"):
                try:
                    self._sel_log_episode(episode, ep_start)
                except Exception as _sel_e:
                    print(f"[SEL-DIAG] write failed: {_sel_e}")

            _stop = int(getattr(self.args, "stop_after_episodes", 0) or 0)
            if _stop > 0 and episode >= _stop:
                print(f"[EARLY-STOP] stop_after_episodes={_stop} reached", flush=True)
                break

        self.env.close()
        total = time.time() - train_start_time
        print(f"\n{'='*65}")
        print(f"[END] training completed in {total/60:.1f} min")
        print(f"episode CSV: {self.csv_path}")
        print(f"link CSV   : {self.link_diag_path}")
        print(f"{'='*65}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default="",
                        help="YAML config file with training parameters and reward weights.")
    parser.add_argument("--output_dir", type=str, default="",
                        help="Directory where this run's CSVs/logs will be saved. Overrides --log_path.")
    parser.add_argument("--run_id", type=str, default="",
                        help="Optional run identifier, logged for traceability.")

    parser.add_argument("--log_path", type=str, default="./logs_sea")
    parser.add_argument("--num_uavs", type=int, default=4)
    parser.add_argument("--num_users", type=int, default=25)
    parser.add_argument("--map_size", type=int, default=600)
    parser.add_argument("--max_train_episodes", type=int, default=2000)
    parser.add_argument("--max_episode_steps", type=int, default=80)

    parser.add_argument("--p_jammer_max_w", type=float, default=1.0)
    parser.add_argument("--jammer_mode", type=str, default="ddqn", choices=["none", "fixed", "random", "ddqn"])
    parser.add_argument("--bandwidth_per_uav_mhz", type=float, default=10.0)
    parser.add_argument("--p_uplink_w", type=float, default=1.0)
    parser.add_argument("--noise_power_w", type=float, default=1e-13)
    parser.add_argument("--coastline_y_ratio", type=float, default=0.5)
    parser.add_argument("--freq_hz", type=float, default=2.4e9)
    parser.add_argument("--k_factor", type=float, default=31.3)
    parser.add_argument("--epsilon_r", type=float, default=80.0)
    parser.add_argument("--ground_shadowing_sigma_db", type=float, default=4.0)
    parser.add_argument("--v_adv", type=float, default=5.0)
    parser.add_argument("--enable_adversary", default=True, action="store_true")
    parser.add_argument("--no_adversary", dest="enable_adversary", action="store_false")

    parser.add_argument("--lr_actor", type=float, default=1e-5)
    parser.add_argument("--lr_critic", type=float, default=5e-5)
    # Cosine-annealing floor. Defaults equal the previously hard-coded 1e-5/1e-6
    # so every older config stays bit-identical; an lr sweep should scale these
    # together with lr_actor/lr_critic.
    parser.add_argument("--lr_actor_min", type=float, default=1e-5)
    parser.add_argument("--lr_critic_min", type=float, default=1e-6)
    parser.add_argument("--hidden_sizes", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--gamma", type=float, default=0.97)
    parser.add_argument("--lamda", type=float, default=0.90)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--rollout_episodes", type=int, default=5)
    parser.add_argument("--K_epochs", type=int, default=3)
    parser.add_argument("--entropy_coef", type=float, default=0.006)
    # Entropy annealing (default OFF).  Set --entropy_anneal_episodes>0 together
    # with --entropy_coef_end_* to let the sampling distribution sharpen.
    parser.add_argument("--entropy_anneal_episodes", type=int, default=0)
    parser.add_argument("--entropy_coef_end_disc", type=float, default=None)
    parser.add_argument("--entropy_coef_end_cont", type=float, default=None)
    # Reward scaling + configurable grad clip (default OFF / 0.5 = legacy).
    parser.add_argument("--reward_scaling", action="store_true",
                        help="divide the step reward by an EMA of the discounted-return std")
    parser.add_argument("--reward_scale_ema", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--mini_batch_size", type=int, default=64)
    parser.add_argument("--beta_kl", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=0)

    # Quick-validation infrastructure (default off = bit-identical to previous runs)
    parser.add_argument("--reset_seed_stride", type=int, default=0,
                        help=">0: env.reset(seed=seed+episode*stride) so every arm sees identical "
                             "UE layouts / task draws in episode k (paired A/B comparison).")
    parser.add_argument("--team_reward", action="store_true",
                        help="Broadcast the UAV team-mean reward to every actor to match the shared critic.")
    parser.add_argument("--save_ckpt_every", type=int, default=0,
                        help=">0: torch.save(actor, critic, jammer) every N episodes for warm-start A/B.")
    parser.add_argument("--save_initial_ckpt", action="store_true",
                        help="Save the initial episode-0 actor for fixed evaluation.")
    parser.add_argument("--eval_stochastic_uav", action="store_true",
                        help="Keep loaded UAV weights frozen but sample from its policy.")
    parser.add_argument("--ckpt_dir", type=str, default="",
                        help="Directory for checkpoints (default: <output_dir>/ckpt).")
    parser.add_argument("--stop_after_episodes", type=int, default=0,
                        help=">0: break out of the episode loop early (keeps the lr schedule of the "
                             "full run, so short A/B arms behave like the real one).")

    parser.add_argument("--jammer_lr", type=float, default=3e-5)
    parser.add_argument("--jammer_train_interval", type=int, default=1)
    parser.add_argument("--jammer_warmup_steps", type=int, default=800)
    parser.add_argument("--jammer_target_update_interval", type=int, default=300)
    parser.add_argument("--jammer_epsilon_decay_steps", type=int, default=-1)
    # Phase-2b numeric-stability switches (default OFF -> legacy behaviour)
    parser.add_argument("--jammer_use_huber", type=int, default=0,
                        help="1: smooth_l1 instead of mse for the DDQN regression")
    parser.add_argument("--jammer_td_clamp", type=float, default=0.0,
                        help=">0: clamp the TD target into [-x, +x]")
    parser.add_argument("--jammer_reward_norm", type=int, default=0,
                        help="1: divide jammer step reward by running std (EMA)")
    parser.add_argument("--jammer_gamma", type=float, default=0.99,
                        help="DDQN discount. 0.99 -> effective horizon 100 steps (> episode length 80), "
                             "which lets over-estimation accumulate without bound.")
    # Opponent isolation: load a trained DDQN and keep it fixed (argmax, no
    # gradient updates). Empty string keeps joint training exactly as before.
    parser.add_argument("--jammer_ckpt", type=str, default="",
                        help="path to a ckpt_ep*.pt; loads jammer_q and freezes it")
    parser.add_argument("--uav_ckpt", type=str, default="",
                        help="path to a ckpt_ep*.pt; loads actor/critic and freezes UAV")

    parser.set_defaults(use_staged_training=False)
    parser.add_argument("--no_staged_training", dest="use_staged_training", action="store_false")
    parser.add_argument("--use_staged_training", dest="use_staged_training", action="store_true")
    parser.add_argument("--phase1_episodes", type=int, default=300)
    parser.add_argument("--phase2_episodes", type=int, default=700)
    parser.add_argument("--phase3_episodes", type=int, default=1100)
    parser.add_argument("--alternate_period", type=int, default=20)

    parser.add_argument("--print_every", type=int, default=20)

    # Two-pass parsing: load YAML defaults before final parse so CLI args override them.
    pre_args, _ = parser.parse_known_args()
    cfg = {}
    reward_weights = None
    if pre_args.config and os.path.exists(pre_args.config):
        with open(pre_args.config, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        for k, v in loaded.items():
            if isinstance(v, dict):
                if k == "reward_weights":
                    reward_weights = v
                continue
            cfg[k] = v

    known_dests = {action.dest for action in parser._actions}
    parser.set_defaults(**{k: v for k, v in cfg.items() if k in known_dests})

    args = parser.parse_args()

    args.reward_weights = reward_weights
    if args.output_dir:
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        args.log_path = str(out_path)

    if args.config:
        print(f"[CONFIG] loaded config: {args.config}")
    if args.run_id:
        print(f"[RUN_ID] {args.run_id}")

    if args.jammer_epsilon_decay_steps <= 0:
        args.jammer_epsilon_decay_steps = 80000

    set_global_seeds(args.seed)

    print(f"Global seed = {args.seed}")
    print("Training mode = standard_joint_only (no staged training)")
    print(f"Actor lr = {args.lr_actor}")
    print(f"Critic lr = {args.lr_critic}")
    print(f"Jammer lr = {args.jammer_lr}")
    print(f"Jammer warmup_steps = {args.jammer_warmup_steps}")
    print(f"Jammer epsilon_decay_steps = {args.jammer_epsilon_decay_steps}")
    print(f"Output dir = {args.log_path}")

    Runner_MAPPO_UAV(args).run()

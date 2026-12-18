"""
mappo_train_v17_LLM.py
======================
LLM-assisted training entrypoint based on your v17 standard joint training.

This file intentionally reuses the original codebase:
- sea_env_LLM.MultiUAVEnv wraps sea_env_noLLM.MultiUAVEnv and adds LLM priors.
- jammer_ddqn.JammerDDQNAgent already supports LLM prior fusion through
  Q(s,a) + beta * log p_LLM(a).
- PPO_agent_LLM below adds the missing KL regularization from UAV LLM prior
  to the MAPPO actor update.

Place this file together with:
  sea_env_noLLM.py
  jammer_ddqn.py
  mappo_train_v17.py
  llm_joint_planner.py
  sea_env_LLM.py
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

import train_mappo_sea_noLLM as base
from sea_env_LLM import MultiUAVEnv
from jammer_ddqn import (
    JammerDDQNAgent,
    JammerDDQNConfig,
    JammerActionConfig,
    get_jammer_augmented_state_dim,
)


class PPO_agent_LLM(base.PPO_agent):
    """
    Same MAPPO agent as v17, but actor update includes:
        L_actor = L_PPO + beta_kl * KL(p_LLM || pi_actor)
    where p_LLM is the UAV-specific UE service prior stored in ReplayBuffer.
    """

    def update(self, buffer):
        (obs_n, a_n, old_lp, r_n, obs_next_n, done_n, prior_n, masks_n,
         has_teacher_n, gate_n, teacher_uid_n, teacher_mask_n) = buffer.get_training_data()
        cnt = buffer.counter
        if cnt <= 0:
            return

        obs_n = obs_n[:cnt]
        a_n = a_n[:cnt]
        old_lp = old_lp[:cnt]
        r_n = r_n[:cnt]
        obs_next_n = obs_next_n[:cnt]
        done_n = done_n[:cnt]
        prior_n = prior_n[:cnt]
        masks_n = masks_n[:cnt]
        has_teacher_n = has_teacher_n[:cnt]
        gate_n = gate_n[:cnt]
        teacher_uid_n = teacher_uid_n[:cnt]
        teacher_mask_n = teacher_mask_n[:cnt]

        # v77 selective distillation switch ("off" | "uncond" | "gated" | "random").
        # When on, the legacy full-distribution prior KL channel is DISABLED and
        # replaced by a one-hot behaviour-cloning loss on the validated teacher
        # joint action (see teacher_filter.py).  Default "off" = legacy path,
        # bit-identical.  v78 adds "random" (arm E: private-RNG Bernoulli gate).
        sel_mode = str(getattr(self, "selective_distill", "off") or "off")
        # v79: when beta_kl has been withdrawn to exactly 0 (F-Decay after the
        # withdrawal window), the BC term is skipped completely -- no teacher
        # rows are consumed, no extra backward graph is built.  For v77/v78 all
        # arms had beta>0 when mode != off, so this is bit-identical there.
        sel_on = (sel_mode in ("uncond", "gated", "random", "deploy_gated")
                  and float(getattr(self, "beta_kl", 0.0) or 0.0) > 0.0)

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
        # LLM prior KL is otherwise invisible: without it we cannot tell whether
        # beta_kl is a gentle regularizer or the thing that actually drives the
        # actor. Track it separately from the PPO ratio-KL.
        llm_kl_vals = []
        # v77 selective one-hot distillation diagnostics
        distill_bc_vals = []
        distill_grad_vals = []
        sel_valid_total = int(has_teacher_n.sum().item()) if sel_on else 0

        # ---- v78 stage-2 gradient diagnostics (default OFF, read-only) ----
        # Never alters the optimisation (only extra autograd.grad calls with
        # retain_graph=True and no_grad forward passes on a fixed buffer subset).
        _gd = bool(getattr(self, "grad_diag", False))
        _gd_rec = None
        _gd_pre = None
        _sid = None
        if _gd:
            self.grad_diag_calls = int(getattr(self, "grad_diag_calls", 0)) + 1
            _gd_every = max(1, int(getattr(self, "grad_diag_every_updates", 1) or 1))
            _gd_heavy = bool(((self.grad_diag_calls - 1) % _gd_every) == 0)
            _gd_rec = {"update_call": int(self.grad_diag_calls), "cnt": int(cnt),
                       "sel_mode": sel_mode, "beta_kl": float(getattr(self, "beta_kl", 0.0)),
                       "n_sel_valid_rows": int(sel_valid_total), "heavy": bool(_gd_heavy),
                       "mb": []}
            _stride = max(1, int(cnt) // 128)
            _sid = torch.arange(0, int(cnt), _stride, dtype=torch.long)[:128]
            _gd_pre = []
            with torch.no_grad():
                for _i in range(self.N):
                    _mo = masks_n[_sid, _i]
                    _oo = obs_n[_sid, _i]
                    if self.masked_actor_input:
                        _oo = torch.cat([_oo, _mo], dim=-1)
                    _up, _, _ = self.actor(_oo)
                    _p0 = _up * _mo
                    _rs0 = _p0.sum(-1, keepdim=True)
                    _p0 = _p0 + (_rs0 < 1e-8).float() * (_mo / (_mo.sum(-1, keepdim=True) + 1e-8))
                    _p0 = _p0 / (_p0.sum(-1, keepdim=True) + 1e-8)
                    _lp0 = torch.log(torch.clamp(_p0, min=1e-12))
                    _ent0 = float(-(_p0 * _lp0).sum(-1).mean().item())
                    _top2 = torch.topk(_p0, 2, dim=-1).values
                    _gap0 = float((_top2[:, 0] - _top2[:, 1]).mean().item())
                    _lpa = _lp0.masked_fill(_mo <= 0, float("nan"))
                    _rg0 = float((torch.nan_to_num(_lpa, nan=-1e9).max(-1).values
                                  - torch.nan_to_num(_lpa, nan=1e9).min(-1).values).mean().item())
                    _gd_pre.append({"probs": _p0.cpu(), "argmax": _p0.argmax(-1).cpu(),
                                    "top1": float(_p0.max(-1).values.mean().item()),
                                    "entropy": _ent0, "gap": _gap0, "logit_range": _rg0,
                                    "logit_std": float(_lp0.std(unbiased=False).item())})
        else:
            _gd_heavy = False

        for _ in range(self.K_epochs):
            for idx in BatchSampler(SubsetRandomSampler(range(cnt)), mb_size, False):
                idx = torch.tensor(idx, dtype=torch.long)

                # P0-4: per-mini-batch advantage normalization
                adv_mb = adv[idx]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std(unbiased=False) + 1e-8)

                # Critic update
                critic_obs = obs_n[idx].reshape(-1, self.critic_obs_dim)
                critic_target = vt[idx].mean(dim=1)
                v = self.critic(critic_obs)
                critic_loss = F.mse_loss(v, critic_target)

                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                gn_c = nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.optimizer_critic.step()

                actor_losses = []
                kl_losses = []
                sel_bc_terms = []
                sel_valid_rows = 0

                for i in range(self.N):
                    mask_i = masks_n[idx, i]
                    a_obs = obs_n[idx, i]
                    if self.masked_actor_input:
                        # 2a-A1: actor sees (obs, mask), same as at sampling time
                        a_obs = torch.cat([a_obs, mask_i], dim=-1)
                    up, am, astd = self.actor(a_obs)

                    # 2a-A2: sampling distribution = (1-alpha)*actor + alpha*prior, then masked.
                    # log_prob MUST be recomputed from this exact distribution.
                    probs = self._mixed_probs(up, prior_n[idx, i], mask_i,
                                              obs_n[idx, i])

                    # Pure (masked) actor distribution, used only by the KL regularizer.
                    actor_probs = up * mask_i
                    row_sum = actor_probs.sum(-1, keepdim=True)
                    fallback = (row_sum < 1e-8).float()
                    actor_probs = actor_probs + fallback * up
                    actor_probs = actor_probs / (actor_probs.sum(-1, keepdim=True) + 1e-8)

                    ud = torch.distributions.Categorical(probs)
                    ui = torch.round(((a_n[idx, i, 0] + 1.0) / 2.0) * (self.num_users - 1)).long()
                    ui = torch.clamp(ui, 0, self.num_users - 1)
                    new_lp_u = ud.log_prob(ui).unsqueeze(-1)

                    cd = torch.distributions.Normal(am, astd)
                    cont_a = torch.clamp(a_n[idx, i, 1:], -1.0 + 1e-6, 1.0 - 1e-6)
                    z = self._atanh_clamped(cont_a)
                    new_lp_c = self._squashed_log_prob(cd, z, cont_a)

                    new_lp = torch.cat([new_lp_u, new_lp_c], dim=1)
                    old_logp_sum = old_lp[idx, i].sum(dim=1, keepdim=True)
                    new_logp_sum = new_lp.sum(dim=1, keepdim=True)

                    log_ratio = torch.clamp(new_logp_sum - old_logp_sum, -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    adv_i = adv_mb[:, i].detach()

                    with torch.no_grad():
                        diag["kl"].append(float(((ratio - 1.0) - log_ratio).mean().item()))
                        diag["clipfrac"].append(
                            float(((ratio - 1.0).abs() > self.epsilon).float().mean().item()))

                    surr1 = ratio * adv_i
                    surr2 = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * adv_i

                    policy_loss = -torch.min(surr1, surr2).mean()
                    ent_d = ud.entropy().mean()
                    ent_c = cd.entropy().sum(-1).mean()
                    with torch.no_grad():
                        diag["ent_d"].append(float(ent_d.item()))
                        diag["ent_c"].append(float(ent_c.item()))
                        diag["pi_loss"].append(float(policy_loss.item()))
                    # 2a-A4: separate entropy coefficients
                    actor_losses.append(
                        policy_loss - self.ent_disc_coef * ent_d - self.ent_cont_coef * ent_c)

                    # ---------- LLM prior KL regularization ----------
                    # F.kl_div(log(actor_probs), llm_prior) = KL(p_LLM || pi_actor)
                    prior_i = prior_n[idx, i]
                    prior_i = torch.nan_to_num(prior_i, nan=0.0, posinf=0.0, neginf=0.0)
                    prior_i = torch.clamp(prior_i, min=0.0)

                    # Apply the same UE mask so LLM will not regularize toward a masked duplicate UE.
                    prior_i = prior_i * mask_i
                    prior_sum = prior_i.sum(-1, keepdim=True)
                    uniform_i = mask_i / (mask_i.sum(-1, keepdim=True) + 1e-8)
                    prior_i = torch.where(prior_sum > 1e-8, prior_i / (prior_sum + 1e-8), uniform_i)

                    kl_loss = F.kl_div(
                        torch.log(actor_probs + 1e-8),
                        prior_i,
                        reduction="batchmean",
                    )
                    kl_losses.append(kl_loss)
                    llm_kl_vals.append(float(kl_loss.detach().item()))

                    # ---------- v77 selective one-hot teacher distillation ----------
                    # One-hot behaviour cloning on the validated teacher joint
                    # action, computed with the mask under the TEACHER's own
                    # selection prefix (never the student's mask).
                    if sel_on:
                        valid_i = has_teacher_n[idx] > 0.0
                        if bool(valid_i.any()):
                            tm_i = teacher_mask_n[idx, i]
                            tu_i = teacher_uid_n[idx, i].long()
                            obs_t = obs_n[idx, i]
                            if self.masked_actor_input:
                                obs_t = torch.cat([obs_t, tm_i], dim=-1)
                            up_t, _, _ = self.actor(obs_t)
                            p_t = up_t * tm_i
                            rs_t = p_t.sum(-1, keepdim=True)
                            fb_t = (rs_t < 1e-8).float()
                            p_t = p_t + fb_t * (tm_i / (tm_i.sum(-1, keepdim=True) + 1e-8))
                            p_t = p_t / (p_t.sum(-1, keepdim=True) + 1e-8)
                            p_sel = p_t.gather(1, tu_i.view(-1, 1)).squeeze(1)
                            p_sel = torch.clamp(p_sel, min=1e-8)
                            w_i = gate_n[idx] * valid_i.float()
                            sel_bc_terms.append(-(w_i * torch.log(p_sel)).sum())
                            sel_valid_rows += int(valid_i.sum().item())

                actor_loss = torch.stack(actor_losses).mean()
                # ---- v79 per-update gradient diagnostics (heavy block gated) ----
                # Defines groups on the actually working UE head (ue_enc with
                # ue_attn_head=True; user_head legacy dense head has zero grad).
                def _grp(nm):
                    if nm.startswith("ue_enc"):
                        return "ue_enc"
                    if nm.startswith("user_head"):
                        return "user_head"
                    if nm.startswith("base"):
                        return "base"
                    if nm.startswith("continuous_head") or "logstd" in nm:
                        return "cont_head"
                    return "other"

                _gd_mr = None
                _gg_ppo = None
                _gp = None
                _np = 0.0
                _ap = None
                if _gd_heavy:
                    # Separate PPO-term gradient at the same parameters (read-only,
                    # graph retained for the real backward).  Also works when the
                    # arm has no teacher (sel_on=False) so A logs UE PPO grad too.
                    _ap = [p for p in self.actor.parameters() if p.requires_grad]
                    _gg_ppo = torch.autograd.grad(actor_loss, _ap, retain_graph=True,
                                                  allow_unused=True)
                    _names = [n for n, _pp in self.actor.named_parameters() if _pp.requires_grad]
                    _gp = torch.cat([(torch.zeros(_pp.numel()) if gg is None
                                      else gg.reshape(-1).detach().cpu())
                                     for gg, _pp in zip(_gg_ppo, _ap)])
                    _np = float(_gp.norm().item())
                    _gd_mr = {"gn_ppo": _np, "gn_sel": 0.0, "ratio": 0.0, "cosine": 0.0}
                    for _tag in ("ue_enc", "user_head", "base", "cont_head", "other"):
                        _sp2 = 0.0
                        _off = 0
                        for j, nm in enumerate(_names):
                            _ne = int(_ap[j].numel())
                            if _grp(nm) == _tag:
                                _sp2 += float((_gp[_off:_off + _ne] ** 2).sum().item())
                            _off += _ne
                        _gd_mr[f"gn_ppo_{_tag}"] = _sp2 ** 0.5
                        _gd_mr[f"gn_sel_{_tag}"] = 0.0
                if sel_on and sel_bc_terms and sel_valid_rows > 0:
                    # Normalisation: sum(gate * -log p) / (# valid teacher samples)
                    # -> "uncond" (gate=1) is the plain mean one-hot BC loss and
                    # "gated" differs ONLY by the gate weight.  No valid sample
                    # (or all gates 0) => aux loss is exactly 0, no NaN.
                    sel_bc = torch.stack(sel_bc_terms).sum() / float(sel_valid_rows)
                    sel_term = float(self.beta_kl) * sel_bc
                    if _ap is None:
                        _ap = [p for p in self.actor.parameters() if p.requires_grad]
                    if _ap:
                        _g = torch.autograd.grad(sel_term, _ap, retain_graph=True,
                                                 allow_unused=True)
                        _gn = sum((gg.detach() ** 2).sum() for gg in _g if gg is not None)
                        distill_grad_vals.append(float(torch.sqrt(_gn).item())
                                                 if torch.is_tensor(_gn) else 0.0)
                        if _gd_mr is not None:
                            _gs = torch.cat([(torch.zeros(_pp.numel()) if gg is None
                                              else gg.reshape(-1).detach().cpu())
                                             for gg, _pp in zip(_g, _ap)])
                            _ns = float(_gs.norm().item())
                            _gd_mr["gn_sel"] = _ns
                            _gd_mr["ratio"] = _ns / max(_np, 1e-12)
                            _gd_mr["cosine"] = float((_gp @ _gs).item() / max(_np * _ns, 1e-12))
                            for _tag in ("ue_enc", "user_head", "base", "cont_head", "other"):
                                _ss2 = 0.0
                                _off = 0
                                for j, nm in enumerate(_names):
                                    _ne = int(_ap[j].numel())
                                    if _grp(nm) == _tag:
                                        _ss2 += float((_gs[_off:_off + _ne] ** 2).sum().item())
                                    _off += _ne
                                _gd_mr[f"gn_sel_{_tag}"] = _ss2 ** 0.5
                    distill_bc_vals.append(float(sel_bc.detach().item()))
                    actor_loss = actor_loss + sel_term
                if _gd_mr is not None:
                    _gd_rec["mb"].append(_gd_mr)

                # A strict no-LLM baseline must not be regularized toward the
                # replay buffer's uniform fallback prior.  The LLM runner is
                # shared by all arms, so gate KL by the explicit UAV-prior
                # enable flag rather than by whether a planner object exists.
                # v77: when selective distillation is ON the full-distribution
                # prior KL channel is disabled (only the one-hot BC term acts).
                if (not sel_on and getattr(self, "enable_prior_kl", True) and kl_losses and
                        float(getattr(self, "beta_kl", 0.0)) > 0.0):
                    _kl_mean = torch.stack(kl_losses).mean()
                    if os.environ.get("DBG_PRIOR_KL") and not getattr(self, "_dbg_pkl_done", False):
                        self._dbg_pkl_done = True
                        print(f"[DBG_PRIOR_KL] enable={self.enable_prior_kl} "
                              f"beta_kl={float(self.beta_kl):.4f} "
                              f"KL(prior||actor)={float(_kl_mean):.4f} "
                              f"prior_row0={prior_n[0, 0].detach().cpu().numpy()[:5]}",
                              flush=True)
                    actor_loss = actor_loss + self.beta_kl * _kl_mean
                elif os.environ.get("DBG_PRIOR_KL") and not getattr(self, "_dbg_pkl_done", False):
                    self._dbg_pkl_done = True
                    print(f"[DBG_PRIOR_KL] SKIPPED enable={getattr(self, 'enable_prior_kl', None)} "
                          f"n_kl={len(kl_losses)} beta_kl={float(getattr(self, 'beta_kl', -1)):.4f}",
                          flush=True)

                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                gn_a = nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.optimizer_actor.step()
                with torch.no_grad():
                    diag["gn_a"].append(float(gn_a))
                    diag["gn_c"].append(float(gn_c))
                    diag["v_loss"].append(float(critic_loss.item()))

        def _m(xs):
            return float(np.mean(xs)) if xs else 0.0

        self.last_diag = {k: (_m(v) if isinstance(v, list) else v) for k, v in diag.items()}
        self.last_diag["n_grad_steps"] = self.K_epochs * max(1, int(np.ceil(cnt / mb_size)))
        self.last_llm_kl = _m(llm_kl_vals)
        self.last_diag["llm_kl"] = self.last_llm_kl
        # v77 selective distillation: mean over minibatches of the auxiliary
        # one-hot BC loss (unweighted), its beta-weighted contribution, the
        # gradient norm it injects into the actor, and the number of labelled
        # teacher rows in the rollout buffer.
        self.last_distill_bc = _m(distill_bc_vals)
        self.last_diag["selective_bc_loss"] = self.last_distill_bc
        self.last_diag["effective_distill_loss"] = float(self.beta_kl) * self.last_distill_bc
        self.last_diag["distill_grad_norm"] = _m(distill_grad_vals)
        self.last_diag["sel_valid_samples"] = int(sel_valid_total)

        # ---- v78 stage-2 post-update diagnostics (only when grad_diag=True) ----
        if _gd and _gd_pre is not None:
            _post = []
            with torch.no_grad():
                for _i in range(self.N):
                    _mo = masks_n[_sid, _i]
                    _oo = obs_n[_sid, _i]
                    if self.masked_actor_input:
                        _oo = torch.cat([_oo, _mo], dim=-1)
                    _up, _, _ = self.actor(_oo)
                    _p1 = _up * _mo
                    _rs1 = _p1.sum(-1, keepdim=True)
                    _p1 = _p1 + (_rs1 < 1e-8).float() * (_mo / (_mo.sum(-1, keepdim=True) + 1e-8))
                    _p1 = _p1 / (_p1.sum(-1, keepdim=True) + 1e-8)
                    _lp1 = torch.log(torch.clamp(_p1, min=1e-12))
                    _ent1 = float(-(_p1 * _lp1).sum(-1).mean().item())
                    _top2 = torch.topk(_p1, 2, dim=-1).values
                    _gap1 = float((_top2[:, 0] - _top2[:, 1]).mean().item())
                    _lpa = _lp1.masked_fill(_mo <= 0, float("nan"))
                    _rg1 = float((torch.nan_to_num(_lpa, nan=-1e9).max(-1).values
                                  - torch.nan_to_num(_lpa, nan=1e9).min(-1).values).mean().item())
                    _post.append({"probs": _p1.cpu(), "argmax": _p1.argmax(-1).cpu(),
                                  "top1": float(_p1.max(-1).values.mean().item()),
                                  "entropy": _ent1, "gap": _gap1, "logit_range": _rg1,
                                  "logit_std": float(_lp1.std(unbiased=False).item())})
            _kl12 = []
            _kl21 = []
            _chg = []
            for _i in range(self.N):
                _pa = _gd_pre[_i]["probs"]
                _pb = _post[_i]["probs"]
                _kl12.append(float((_pa * (torch.log(_pa + 1e-12) - torch.log(_pb + 1e-12)))
                                   .sum(-1).mean().item()))
                _kl21.append(float((_pb * (torch.log(_pb + 1e-12) - torch.log(_pa + 1e-12)))
                                   .sum(-1).mean().item()))
                _chg.append(float((_gd_pre[_i]["argmax"] != _post[_i]["argmax"]).float().mean().item()))
            _gd_rec.update({
                "kl_pre_post": float(np.mean(_kl12)),
                "kl_post_pre": float(np.mean(_kl21)),
                "argmax_change_frac": float(np.mean(_chg)),
                "top1_pre": float(np.mean([g["top1"] for g in _gd_pre])),
                "top1_post": float(np.mean([g["top1"] for g in _post])),
                "logit_std_pre": float(np.mean([g["logit_std"] for g in _gd_pre])),
                "logit_std_post": float(np.mean([g["logit_std"] for g in _post])),
                "entropy_pre": float(np.mean([g["entropy"] for g in _gd_pre])),
                "entropy_post": float(np.mean([g["entropy"] for g in _post])),
                "prob_gap_pre": float(np.mean([g["gap"] for g in _gd_pre])),
                "prob_gap_post": float(np.mean([g["gap"] for g in _post])),
                "logit_range_pre": float(np.mean([g["logit_range"] for g in _gd_pre])),
                "logit_range_post": float(np.mean([g["logit_range"] for g in _post])),
                "per_agent_kl_pre_post": _kl12,
                "per_agent_argmax_change": _chg,
            })
            if not hasattr(self, "grad_diag_records"):
                self.grad_diag_records = []
            self.grad_diag_records.append(_gd_rec)
            _base_dg = {k: _gd_rec[k] for k in
                        ("update_call", "beta_kl", "heavy", "n_sel_valid_rows",
                         "kl_pre_post", "kl_post_pre", "argmax_change_frac",
                         "top1_pre", "top1_post", "logit_std_pre", "logit_std_post",
                         "entropy_pre", "entropy_post", "prob_gap_pre", "prob_gap_post",
                         "logit_range_pre", "logit_range_post")}
            _dg_grad_keys = ("gn_ppo", "gn_sel", "ratio", "cosine",
                             "gn_ppo_ue_enc", "gn_sel_ue_enc", "gn_ppo_user_head",
                             "gn_sel_user_head", "gn_ppo_base", "gn_sel_base",
                             "gn_ppo_cont_head", "gn_sel_cont_head", "gn_ppo_other",
                             "gn_sel_other")
            if _gd_rec["mb"]:
                _mbs = _gd_rec["mb"]
                self.last_grad_diag = {k: float(np.mean([m[k] for m in _mbs])) for k in _mbs[0]}
                self.last_grad_diag.update(_base_dg)
            else:
                self.last_grad_diag = dict(_base_dg)
                for k in _dg_grad_keys:
                    self.last_grad_diag[k] = float("nan")


class Runner_MAPPO_UAV_LLM(base.Runner_MAPPO_UAV):
    """Runner that uses sea_env_LLM.MultiUAVEnv and PPO_agent_LLM."""

    def __init__(self, args):
        self.args = args

        # Guard: llm_warmup_episodes has contradictory semantics in the two
        # halves of the design. sea_env_LLM stops calling the LLM once
        # episode > warmup, while this runner keeps beta_kl = 0 for
        # episode <= warmup. With warmup > 0 the two windows do not overlap, so
        # you end up (a) with LLM priors but no KL, then (b) with KL pulling the
        # actor towards a UNIFORM prior. Force 0 = LLM always on, KL annealed.
        if getattr(args, "use_llm", False) and int(getattr(args, "llm_warmup_episodes", 0)) > 0:
            print(f"[LLM][WARN] llm_warmup_episodes={args.llm_warmup_episodes} is incompatible with "
                  f"the KL schedule (env stops calling the LLM after warmup, runner only starts "
                  f"applying KL after warmup). Forcing 0 = LLM active for the whole run.")
            args.llm_warmup_episodes = 0

        self.env = MultiUAVEnv(
            num_uavs=args.num_uavs,
            num_users=args.num_users,
            map_size=args.map_size,
            max_steps=args.max_episode_steps,
            use_local_llm=args.use_local_llm,
            use_llm=args.use_llm,
            use_llm_uav=getattr(args, "use_llm_uav", args.use_llm),
            use_llm_jammer=getattr(args, "use_llm_jammer", args.use_llm),
            llm_model=args.llm_model,
            llm_base_url=args.llm_base_url,
            llm_api_key_env=args.llm_api_key_env,
            llm_update_interval=args.llm_update_interval,
            llm_warmup_episodes=args.llm_warmup_episodes,
            llm_delay_episodes=int(getattr(args, "llm_delay_episodes", 0) or 0),
            llm_max_retries=args.llm_max_retries,
            llm_temperature=args.llm_temperature,
            llm_max_tokens=args.llm_max_tokens,
            llm_timeout=args.llm_timeout,
            llm_debug=args.llm_debug,
            llm_prior_mode=args.llm_prior_mode,
            llm_placebo_seed=args.llm_placebo_seed,
            llm_placebo_entropy=args.llm_placebo_entropy,
            prior_rank_top1=float(getattr(args, "prior_rank_top1", 0.0) or 0.0),
            prior_rank_topk=int(getattr(args, "prior_rank_topk", 5) or 5),
            prior_mutex_dist=float(getattr(args, "prior_mutex_dist", 0.0) or 0.0),
            p_jammer_max_w=args.p_jammer_max_w,
            bandwidth_per_uav_mhz=args.bandwidth_per_uav_mhz,
            p_uplink_w=args.p_uplink_w,
            noise_power_w=args.noise_power_w,
            coastline_y_ratio=args.coastline_y_ratio,
            freq_hz=args.freq_hz,
            k_factor=args.k_factor,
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
        self.agent = PPO_agent_LLM(args)
        # The prior channel is normally gated on the LLM being active.  An oracle
        # prior (a scheduling rule published by the env) needs the same KL channel
        # without any API call, so it must open the gate explicitly.
        self.agent.enable_prior_kl = bool(
            getattr(args, "use_llm_uav", args.use_llm)
            or getattr(args, "oracle_prior", False)
        )
        if not self.agent.enable_prior_kl:
            self.agent.beta_kl = 0.0
            self.agent.beta_kl_start = 0.0
        self.buffer = base.ReplayBuffer_Multi_agent(args)
        self.team_reward = bool(getattr(args, "team_reward", False))
        print(f"[MAPPO-REWARD] {'team_mean' if self.team_reward else 'local_per_agent'}")

        # ---- v77 selective team-level teacher distillation (default off) ----
        self.sel_mode = str(getattr(args, "selective_distill", "off") or "off")
        self._sel_active = self.sel_mode in ("uncond", "gated", "random", "deploy_gated")
        self._sel_filter = None
        self._sel_diag_path = ""
        self._sel_events_path = ""
        self._sel_ep_acc = {"events": 0, "delta_disc": [], "agreement": [],
                            "gate": [], "branch_steps": 0}
        self.agent.selective_distill = self.sel_mode
        self.agent.grad_diag = bool(getattr(args, "grad_diag", False))
        self.agent.grad_diag_every_updates = max(
            1, int(getattr(args, "grad_diag_every_updates", 1) or 1))
        # v79: whether the gating hook is active in the current episode
        # (turned off after teacher withdrawal for F-Decay).
        self._sel_step_active = bool(self._sel_active)
        self._beta_decay_start = int(getattr(args, "beta_decay_start_episode", 0) or 0)
        self._beta_decay_end = int(getattr(args, "beta_decay_end_episode", 0) or 0)
        if self._sel_active:
            import teacher_filter as _tf
            _h = int(getattr(args, "filter_horizon", 10))
            _mg = float(getattr(args, "filter_margin", 0.0))
            _iv = int(getattr(args, "filter_interval", 40))
            _gm = float(getattr(args, "gamma", 0.99))
            _tf_kw = {}
            if self.sel_mode == "random":
                _sched = None
                _sp = str(getattr(args, "random_gate_schedule", "") or "")
                if _sp:
                    with open(_sp, "r", encoding="utf-8") as _sf:
                        _sched = json.load(_sf)
                    if isinstance(_sched, dict):
                        _sched = _sched.get("schedule", None)
                _tf_kw = {"random_p_episode": _sched,
                          "random_seed": int(getattr(args, "random_gate_seed", 20261216))}
            self._sel_filter = _tf.TeamTeacherGate(
                num_users=self.env.M, num_uavs=self.env.N,
                horizon=_h, margin=_mg, interval=_iv, gamma=_gm, mode=self.sel_mode,
                **_tf_kw)
            if not self.team_reward:
                raise ValueError("v77 selective distillation requires team_reward=True")
            print(f"[SEL-DISTILL] mode={self.sel_mode} horizon={_h} margin={_mg} "
                  f"interval={_iv} gamma={_gm} beta_kl={float(self.agent.beta_kl):.3f} "
                  f"random_seed={_tf_kw.get('random_seed', None)} "
                  f"schedule_len={None if _tf_kw.get('random_p_episode') is None else len(_tf_kw['random_p_episode'])} "
                  f"gate_steps={self._sel_filter.gate_steps(args.max_episode_steps)}",
                  flush=True)
        self.uav_frozen = False
        self._load_and_freeze_uav(getattr(args, "uav_ckpt", ""))
        # v79: weight-only warm start (actor+critic) from a previous checkpoint.
        self._load_warm_start_uav(getattr(args, "warm_start_ckpt", ""))

        jed = self.env.get_jammer_state_dim()
        jammer_use_llm_state = bool(args.use_llm and args.jammer_use_llm_in_state)
        jfd = get_jammer_augmented_state_dim(jed, jammer_use_llm_state)
        jammer_llm_prior_beta = float(args.jammer_llm_prior_beta) if args.use_llm else 0.0

        print(
            f"[TARGET] Jammer DDQN: env_state_dim={jed}, augmented_dim={jfd}, "
            f"llm_prior_beta={jammer_llm_prior_beta}, use_llm_state={jammer_use_llm_state}"
        )

        self.jammer_agent = JammerDDQNAgent(
            config=JammerDDQNConfig(
                state_dim=jfd,
                device="cpu",
                gamma=float(getattr(args, "jammer_gamma", 0.99) or 0.99),
                lr=args.jammer_lr,
                batch_size=128,
                buffer_size=100000,
                epsilon_decay_steps=args.jammer_epsilon_decay_steps,
                warmup_steps=args.jammer_warmup_steps,
                train_interval=args.jammer_train_interval,
                target_update_interval=args.jammer_target_update_interval,
                llm_prior_beta=jammer_llm_prior_beta,
                prior_behavior_mix=float(getattr(args, "jammer_prior_behavior_mix", 0.0)),
                use_prior_behavior=bool(getattr(args, "jammer_use_prior_behavior", False)),
                use_llm_in_state=jammer_use_llm_state,
                seed=args.seed,
                use_huber_loss=bool(int(getattr(args, "jammer_use_huber", 0) or 0)),
                td_clamp=float(getattr(args, "jammer_td_clamp", 0.0) or 0.0),
                reward_norm=bool(int(getattr(args, "jammer_reward_norm", 0) or 0)),
            ),
            action_config=JammerActionConfig(num_channels=args.num_uavs),
        )

        self.jammer_max_move = self.env.v_adv * self.env.delta_t
        self.jammer_max_power = self.env.p_jammer_max
        print(f"[TARGET] Jammer action_dim={self.jammer_agent.get_action_dim()}")

        # ---- opponent isolation (Stage 3 of the tuning guide) ----
        # Freezing the opponent removes its non-stationarity from the loop, so a
        # reward/exploration ablation can be attributed to its own variable.
        _jc = (getattr(args, "jammer_ckpt", "") or "").strip()
        if _jc:
            _payload = torch.load(_jc, map_location="cpu")
            _sd = _payload.get("jammer_q", _payload) if isinstance(_payload, dict) else _payload
            self.jammer_agent.q_net.load_state_dict(_sd)
            self.jammer_agent.q_net.eval()
            self.jammer_agent.target_net.load_state_dict(_sd)
            self.jammer_agent.target_net.eval()
            self.jammer_frozen = True
            print(f"[JAMMER] frozen (argmax, no updates) from {_jc}")
        self._setup_logging()
        self._restore_full_state_rng()

    def _setup_logging(self):
        # Reuse the original headers/writer, then rename the output files to LLM-tagged names.
        super()._setup_logging()
        if not getattr(self.args, "use_llm", False):
            return

        old_csv = self.csv_path
        new_csv = old_csv.replace("MAPPO_DDQN_NoLLM_", "MAPPO_DDQN_LLM_")
        if new_csv != old_csv:
            os.replace(old_csv, new_csv)
            self.csv_path = new_csv

        old_link = self.link_diag_path
        dirname = os.path.dirname(old_link)
        basename = os.path.basename(old_link)
        if not basename.startswith("link_diag_LLM_"):
            new_link = os.path.join(dirname, "link_diag_LLM_" + basename[len("link_diag_"):])
            os.replace(old_link, new_link)
            self.link_diag_path = new_link

        old_diag = getattr(self, "diag_path", "")
        if old_diag and os.path.exists(old_diag):
            new_diag = os.path.join(os.path.dirname(old_diag),
                                    "diag_ppo_LLM_" + os.path.basename(old_diag)[len("diag_ppo_"):])
            os.replace(old_diag, new_diag)
            self.diag_path = new_diag

        print(f"[LOG-LLM] episode CSV: {self.csv_path}")
        print(f"[LOG-LLM] link CSV : {self.link_diag_path}")
        print(f"[LOG-LLM] diag CSV : {getattr(self, 'diag_path', '')}")

        # Dedicated LLM-health log. The base diag CSV has a fixed schema shared
        # with the no-LLM runs, so the LLM-specific quantities live here.
        base = os.path.basename(getattr(self, "diag_path", "diag_ppo_x.csv"))
        self._llm_diag_path = os.path.join(os.path.dirname(self.csv_path),
                                           "llm_diag_" + base[len("diag_ppo_"):])
        self._llm_diag_f = open(self._llm_diag_path, "w", newline="", encoding="utf-8")
        csv.writer(self._llm_diag_f).writerow([
            "episode", "llm_kl", "beta_kl", "alpha_prior", "uav_prior_entropy",
            "jammer_target_ch", "jammer_power", "llm_calls", "llm_ok", "llm_fail",
        ])
        self._llm_diag_f.flush()
        self._llm_prior_path = os.path.join(os.path.dirname(self.csv_path),
                                            "llm_priors.jsonl")
        self._llm_prior_f = open(self._llm_prior_path, "w", encoding="utf-8")
        print(f"[LOG-LLM] llm CSV  : {self._llm_diag_path}\n")

        # v77 selective distillation logs (only when the arm enables it)
        if getattr(self, "_sel_active", False):
            self._sel_diag_path = os.path.join(
                os.path.dirname(self.csv_path), "selective_diag_" +
                os.path.basename(self.csv_path)[len("MAPPO_DDQN_LLM_"):])
            with open(self._sel_diag_path, "w", newline="", encoding="utf-8") as sf:
                csv.writer(sf).writerow([
                    "episode", "mode", "gate_events", "accepted_events",
                    "teacher_accept_rate", "teacher_action_agreement",
                    "teacher_reward_gain_mean", "accepted_teacher_gain_mean",
                    "accepted_teacher_gain_median", "rejected_teacher_gain_mean",
                    "selective_bc_loss", "effective_distill_loss",
                    "distill_grad_norm", "sel_valid_samples",
                    "extra_sim_steps", "extra_sim_steps_cum",
                    "wall_clock_time_s",
                ])
            self._sel_events_path = os.path.join(
                os.path.dirname(self.csv_path), "selective_events.jsonl")
            print(f"[LOG-SEL] diag CSV : {self._sel_diag_path}")
            print(f"[LOG-SEL] events   : {self._sel_events_path}\n")

        # v79: per-PPO-update gradient / policy diagnostics for ALL arms
        self._grad_diag_long_path = ""
        if bool(getattr(self.args, "grad_diag", False)):
            self._grad_diag_long_path = os.path.join(
                os.path.dirname(self.csv_path), "grad_diag_long.csv")
            with open(self._grad_diag_long_path, "w", newline="", encoding="utf-8") as gf:
                csv.writer(gf).writerow([
                    "episode", "update_call", "heavy", "beta_kl", "sel_mode",
                    "n_sel_valid_rows", "gn_ppo", "gn_sel", "ratio", "cosine",
                    "gn_ppo_ue_enc", "gn_sel_ue_enc", "gn_ppo_cont_head",
                    "gn_sel_cont_head", "gn_ppo_base", "gn_sel_base",
                    "kl_pre_post", "kl_post_pre", "top1_pre", "top1_post",
                    "entropy_pre", "entropy_post", "prob_gap_pre", "prob_gap_post",
                    "logit_range_pre", "logit_range_post", "argmax_change_frac",
                ])
            print(f"[LOG-GRAD] long CSV: {self._grad_diag_long_path}")

    @staticmethod
    def _fmt_or_nan(v):
        try:
            f = float(v)
            return f"{f:.8f}" if np.isfinite(f) else "nan"
        except Exception:
            return "" if v is None else str(v)

    def _log_grad_diag_update(self, episode):
        """Write one row per PPO update from agent.last_grad_diag."""
        path = getattr(self, "_grad_diag_long_path", "")
        if not path:
            return
        d = getattr(self.agent, "last_grad_diag", None) or {}
        if not d:
            return
        keys = ["gn_ppo", "gn_sel", "ratio", "cosine",
                "gn_ppo_ue_enc", "gn_sel_ue_enc", "gn_ppo_cont_head",
                "gn_sel_cont_head", "gn_ppo_base", "gn_sel_base",
                "kl_pre_post", "kl_post_pre", "top1_pre", "top1_post",
                "entropy_pre", "entropy_post", "prob_gap_pre", "prob_gap_post",
                "logit_range_pre", "logit_range_post", "argmax_change_frac"]
        row = [int(episode), d.get("update_call", ""), int(bool(d.get("heavy", False))),
               self._fmt_or_nan(d.get("beta_kl", 0.0)), self.sel_mode,
               d.get("n_sel_valid_rows", 0)] + [self._fmt_or_nan(d.get(k)) for k in keys]
        with open(path, "a", newline="", encoding="utf-8") as gf:
            csv.writer(gf).writerow(row)

    def _log_llm_health(self, episode):
        f = getattr(self, "_llm_diag_f", None)
        if f is None:
            return
        try:
            priors = getattr(self.env, "llm_priors", {}) or {}
            ent = float(np.mean([
                -float(np.sum(np.clip(p, 1e-12, None) * np.log(np.clip(p, 1e-12, None))))
                for p in priors.values()
            ])) if priors else 0.0
            jp = self.env.get_jammer_macro_plan() if hasattr(self.env, "get_jammer_macro_plan") else {}
            planner = getattr(self.env, "llm_joint_planner", None)
            csv.writer(f).writerow([
                episode,
                f"{float(getattr(self.agent, 'last_llm_kl', 0.0)):.6f}",
                f"{float(getattr(self.agent, 'beta_kl', 0.0)):.6f}",
                f"{float(getattr(self.agent, 'alpha_prior', 0.0)):.4f}",
                f"{ent:.4f}",
                int(jp.get("target_channel", -1)),
                f"{float(jp.get('power', 0.0)):.3f}",
                int(getattr(planner, "call_count", 0)),
                int(getattr(planner, "success_count", 0)),
                int(getattr(planner, "fail_count", 0)),
            ])
            f.flush()
            pf = getattr(self, "_llm_prior_f", None)
            if pf is not None:
                pf.write(json.dumps({
                    "episode": int(episode),
                    "uav_priors": {k: np.asarray(v, dtype=float).tolist()
                                   for k, v in priors.items()},
                    "jammer_plan": jp,
                    "llm_calls": int(getattr(planner, "call_count", 0)) if planner else 0,
                    "llm_ok": int(getattr(planner, "success_count", 0)) if planner else 0,
                    "llm_fail": int(getattr(planner, "fail_count", 0)) if planner else 0,
                }, ensure_ascii=False) + "\n")
                pf.flush()
        except Exception as e:  # never let logging kill a training run
            print(f"[LLM-DIAG] write failed: {e}")

    def _on_episode_start(self, episode):
        """During LLM warmup: action-time guidance only (beta_kl=0). After warmup: annealed beta_kl with uniform priors.

        NOTE (2026-12-10, experiment_log section 26): this override does NOT call
        ``super()._on_episode_start()`` on purpose, and that used to silently kill
        two annealing blocks in the base class:
          * ``alpha_prior`` linear decay  -> now invoked explicitly below;
          * ``entropy_coef`` linear decay -> stays DISABLED here on purpose, because
            every arm from v41 to v48 (the W-scan and its baselines) ran without it.
            Enabling it now would silently make new arms incomparable with them.
            Turn it on only as a deliberate re-baselining decision, and then re-run
            the whole W-scan.
        """
        self.env.set_current_episode(episode)
        # v79: always reset the per-episode gate accumulator so that episodes
        # after teacher withdrawal log 0 events / 0 extra sim steps instead of
        # stale values from the last active episode.
        self._sel_ep_acc = {"events": 0, "delta_disc": [], "agreement": [],
                            "gate": [], "branch_steps": 0}
        warmup = int(getattr(self.args, "llm_warmup_episodes", 0))
        if warmup > 0 and episode <= warmup:
            self.agent.beta_kl = 0.0
        else:
            self.agent.beta_kl = self.agent.beta_kl_start * max(0.1, 1 - episode / self.args.max_train_episodes)
        if getattr(self, "_sel_active", False):
            # v77 pre-registration: the distillation weight beta_kl is FIXED at
            # its start value during the 200-episode pilot (the legacy
            # 1 - ep/N anneal would shrink the dose to 0.03 by ep 200).
            self.agent.beta_kl = float(self.agent.beta_kl_start)
            self._sel_step_active = True
            # v79: optional linear beta withdrawal window.  For episodes in
            # (start, end] beta ramps linearly from beta_start to 0; after `end`
            # beta is exactly 0 and the gating hook is skipped entirely (no
            # teacher joint action, no counterfactual rollouts, no BC term).
            _bs, _be = int(getattr(self, "_beta_decay_start", 0) or 0), int(getattr(self, "_beta_decay_end", 0) or 0)
            if _be > 0:
                if episode <= _bs:
                    _b = float(self.agent.beta_kl_start)
                    self._sel_step_active = True
                elif episode <= _be:
                    _b = float(self.agent.beta_kl_start) * max(
                        0.0, float(_be - episode) / max(1.0, float(_be - _bs)))
                    self._sel_step_active = bool(_b > 0.0)
                else:
                    _b = 0.0
                    self._sel_step_active = False
                self.agent.beta_kl = float(_b)
        # v79: when no teacher distillation is active in this episode (A, F-Off,
        # F-Decay after beta=0) skip env teacher-prior generation entirely, so
        # no planner/teacher call is made.  Active F/C/D arms keep the exact
        # v77/v78 env prior refresh needed by the gate teacher action.
        try:
            self.env.skip_llm_calls = not bool(
                getattr(self, "_sel_active", False) and getattr(self, "_sel_step_active", False))
        except Exception:
            pass
        # Pull in the alpha_prior anneal from the base class.  Without this call a
        # configured alpha_prior_end is dead and the arm silently degenerates into
        # a constant-alpha run (that is exactly what happened to v46).
        self._anneal_alpha_prior(episode)
        # Entropy anneal: OFF by default (see the parser help and log section 26).
        if bool(getattr(self.args, "entropy_anneal_apply", False)):
            self._anneal_entropy(episode)
        if bool(getattr(self.args, "jammer_use_prior_behavior", False)):
            horizon = max(1, int(getattr(self.args, "jammer_prior_mix_decay_episodes", 1500)))
            # Warm start also holds the jammer prior OFF: during the delay the env
            # returns a zero macro plan, and mixing that in would push the jammer
            # toward "do not move, zero power" for 800 episodes.  The anneal clock
            # starts after the warm start, same as alpha_prior.
            _warm = int(getattr(self.args, "alpha_prior_warmup_episodes", 0) or 0)
            _ramp = int(getattr(self.args, "alpha_prior_ramp_episodes", 0) or 0)
            if _warm > 0 and episode <= _warm:
                self.jammer_agent.set_prior_behavior_mix(0.0)
            else:
                start = float(getattr(self.args, "jammer_prior_behavior_mix", 0.30))
                end = float(getattr(self.args, "jammer_prior_behavior_mix_end", 0.05))
                _jrel = episode - _warm
                if _ramp > 0 and _jrel <= _ramp:
                    # Ramp the jammer prior in as well, otherwise it steps to full
                    # mix at the same episode alpha does and the two steps add up.
                    self.jammer_agent.set_prior_behavior_mix(start * _jrel / float(_ramp))
                else:
                    progress = min(1.0, max(0.0, float(_jrel - _ramp) / horizon))
                    self.jammer_agent.set_prior_behavior_mix(
                        start + (end - start) * progress)
        self._log_llm_health(episode)

    # ------------------------------------------------------------------
    # v77 selective team-level teacher distillation
    # ------------------------------------------------------------------
    def _sel_on_step(self, episode, step, obs_dict, a_dict, mask_dict, agents_order,
                     priors, global_step, current_jammer_mode):
        """Called by base.run() right after the student's action is sampled."""
        gf = self._sel_filter
        if gf is None or not getattr(self, "_sel_step_active", True) or not gf.should_gate(step):
            return None
        if int(step) == 1 or self._sel_ep_acc.get("events", 0) == 0:
            # fresh per-episode accumulators (episode boundary)
            if int(step) == 1:
                self._sel_ep_acc = {"events": 0, "delta_disc": [], "agreement": [],
                                    "gate": [], "branch_steps": 0}
        agent = self.agent
        # Continuation policy for h >= 1: the SAME on-policy student sampling
        # used by training.  Global RNG streams are synced across the two
        # branches inside TeamTeacherGate.evaluate (common random numbers).
        def _choose(obs, agents_now):
            return agent.choose_action(obs, agents_now, prior_n_dict=None,
                                       evaluate=False, current_step=int(global_step))
        def _jammer(env_copy):
            if current_jammer_mode != "ddqn":
                return None
            js = env_copy.get_jammer_state()
            jm = env_copy.get_jammer_macro_plan()
            _, _, ja = self._build_jammer_action(current_jammer_mode, js, jm)
            return ja
        if self.sel_mode == "deploy_gated":
            # v81 DeployGate: gate compares deployment-consistent branches:
            # student greedy joint UID + det continuous vs teacher joint UID
            # + det continuous under teacher prefix; continuation = student
            # greedy deterministic in both branches.  Live training action
            # remains the on-policy sampled a_dict stored in the PPO buffer.
            def _choose_deploy(obs, agents_now):
                return agent.choose_action(obs, agents_now, prior_n_dict=None,
                                           evaluate=True, current_step=int(global_step))
            ev = gf.evaluate_deploy(self.env, agent, obs_dict, a_dict, agents_order, priors,
                                    choose_fn=_choose_deploy, jammer_fn=_jammer,
                                    episode=int(episode))
        else:
            ev = gf.evaluate(self.env, agent, a_dict, agents_order, priors,
                             choose_fn=_choose, jammer_fn=_jammer, episode=int(episode))
        ev["episode"] = int(episode)
        ev["step"] = int(step)
        self._log_sel_event(ev, obs_dict, agents_order)
        acc = self._sel_ep_acc
        acc["events"] += 1
        acc["delta_disc"].append(float(ev["delta_disc"]))
        acc["agreement"].append(float(ev["agreement"]))
        acc["gate"].append(float(ev["gate"]))
        acc["branch_steps"] += int(ev.get("branch_steps", 0))
        print(f"  [SEL] ep={episode} slot={step-1} mode={self.sel_mode} "
              f"student={ev['student_uids']} teacher={ev['teacher_uids']} "
              f"dG={ev['delta_disc']:+.4f} gate={int(ev['gate'])}", flush=True)
        return {"gate": ev["gate"], "teacher_uids": ev["teacher_uids"],
                "teacher_masks": ev["teacher_masks"]}

    def _log_sel_event(self, ev, obs_dict, agents_order):
        path = getattr(self, "_sel_events_path", "")
        if not path:
            return
        tm = np.asarray(ev["teacher_masks"], dtype=float)
        rec = {
            "episode": int(ev.get("episode", 0)),
            "step": int(ev.get("step", 0)),
            "student_uids": [int(u) for u in ev["student_uids"]],
            "teacher_uids": [int(u) for u in ev["teacher_uids"]],
            "teacher_masks": np.round(tm, 4).tolist(),
            "gate": float(ev["gate"]),
            "delta_disc": None if not np.isfinite(ev.get("delta_disc", np.nan)) else float(ev["delta_disc"]),
            "delta_undisc": None if not np.isfinite(ev.get("delta_undisc", np.nan)) else float(ev["delta_undisc"]),
            "agreement": float(ev.get("agreement", 0.0)),
            "d_comps": {k: float(v) for k, v in (ev.get("d_comps") or {}).items()},
            "obs": {str(aid): [round(float(x), 6) for x in np.asarray(obs_dict[aid]).reshape(-1)]
                    for aid in agents_order},
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _sel_log_episode(self, episode, ep_start):
        import time as _time
        acc = self._sel_ep_acc or {}
        d = getattr(self.agent, "last_diag", {}) or {}
        events = int(acc.get("events", 0))
        gates = np.asarray(acc.get("gate", []), dtype=float)
        deltas = np.asarray(acc.get("delta_disc", []), dtype=float)
        agrees = np.asarray(acc.get("agreement", []), dtype=float)
        acc_rate = float(gates.mean()) if gates.size else float("nan")
        agreement = float(agrees.mean()) if agrees.size else float("nan")
        gain_mean = float(deltas.mean()) if deltas.size else float("nan")
        if gates.size:
            acc_g = deltas[gates > 0.5]
            rej_g = deltas[gates <= 0.5]
        else:
            acc_g = rej_g = np.asarray([], dtype=float)
        acc_mean = float(acc_g.mean()) if acc_g.size else float("nan")
        acc_med = float(np.median(acc_g)) if acc_g.size else float("nan")
        rej_mean = float(rej_g.mean()) if rej_g.size else float("nan")
        rollout_eps = max(1, int(self.args.rollout_episodes)) if hasattr(self.args, "rollout_episodes") else 10
        updated = int(episode) % rollout_eps == 0 or int(episode) == int(self.args.max_train_episodes)
        if updated:
            bc_loss = float(d.get("selective_bc_loss", 0.0))
            eff_loss = float(d.get("effective_distill_loss", 0.0))
            gnorm = float(d.get("distill_grad_norm", 0.0))
            n_valid = int(d.get("sel_valid_samples", 0))
        else:
            bc_loss = eff_loss = gnorm = float("nan")
            n_valid = -1
        cum_steps = int(getattr(self._sel_filter, "extra_sim_steps", 0)) if self._sel_filter else 0
        row = [int(episode), self.sel_mode, events,
               int(np.sum(gates > 0.5)) if gates.size else 0,
               f"{acc_rate:.4f}", f"{agreement:.4f}", f"{gain_mean:.6f}",
               f"{acc_mean:.6f}", f"{acc_med:.6f}", f"{rej_mean:.6f}",
               f"{bc_loss:.6f}", f"{eff_loss:.6f}", f"{gnorm:.6f}", n_valid,
               int(acc.get("branch_steps", 0)), cum_steps,
               f"{_time.time() - float(ep_start):.3f}"]
        with open(self._sel_diag_path, "a", newline="", encoding="utf-8") as sf:
            csv.writer(sf).writerow(row)
        if events:
            print(f"  [SEL-EP] ep={int(episode)} events={events} accept_rate={acc_rate:.2f} "
                  f"agree={agreement:.2f} dG={gain_mean:+.4f} bc={bc_loss:.4f} "
                  f"gn={gnorm:.4f} sim_steps={acc.get('branch_steps', 0)}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="", help="YAML config file.")
    parser.add_argument("--output_dir", type=str, default="", help="Directory for CSVs/logs. Overrides --log_path.")
    parser.add_argument("--run_id", type=str, default="", help="Optional run identifier.")
    parser.add_argument("--log_path", type=str, default="./logs_sea_llm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")

    # Scene parameters
    parser.add_argument("--num_uavs", type=int, default=4)
    parser.add_argument("--num_users", type=int, default=25)
    parser.add_argument("--map_size", type=int, default=600)
    parser.add_argument("--max_train_episodes", type=int, default=2000)
    parser.add_argument("--max_episode_steps", type=int, default=80)
    parser.add_argument("--queue_bias_beta", type=float, default=0.0,
                        help="Soft per-user queue factor in MAPPO action probabilities.")
    parser.add_argument("--p_jammer_max_w", type=float, default=1.0)
    parser.add_argument("--jammer_mode", type=str, default="ddqn", choices=["none", "fixed", "random", "ddqn"])
    parser.add_argument("--bandwidth_per_uav_mhz", type=float, default=10.0)
    parser.add_argument("--p_uplink_w", type=float, default=1.0)
    parser.add_argument("--noise_power_w", type=float, default=1e-13)
    parser.add_argument("--coastline_y_ratio", type=float, default=0.5)
    parser.add_argument("--eve_zone_mode", type=str, default="coastal_land",
                        choices=["coastal_land", "sea", "far_land"])
    parser.add_argument("--eve_jam_gain_db", type=float, default=0.0)
    parser.add_argument("--freq_hz", type=float, default=2.4e9)
    parser.add_argument("--k_factor", type=float, default=31.3)
    parser.add_argument("--epsilon_r", type=float, default=80.0)
    parser.add_argument("--ground_shadowing_sigma_db", type=float, default=4.0)
    parser.add_argument("--v_adv", type=float, default=5.0)
    parser.add_argument("--enable_adversary", default=True, action="store_true")
    parser.add_argument("--no_adversary", dest="enable_adversary", action="store_false")

    # MAPPO parameters
    parser.add_argument("--lr_actor", type=float, default=2.2e-5)
    parser.add_argument("--lr_critic", type=float, default=5.0e-5)
    # Cosine-annealing floor (see train_mappo_sea_noLLM). Defaults reproduce the
    # old hard-coded 1e-5/1e-6; scale together with lr_actor/lr_critic in a sweep.
    parser.add_argument("--lr_actor_min", type=float, default=1e-5)
    parser.add_argument("--lr_critic_min", type=float, default=1e-6)
    parser.add_argument("--hidden_sizes", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--gamma", type=float, default=0.97)
    parser.add_argument("--lamda", type=float, default=0.90)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--rollout_episodes", type=int, default=5)
    parser.add_argument("--K_epochs", type=int, default=3)
    parser.add_argument("--entropy_coef", type=float, default=0.011)
    parser.add_argument("--oracle_prior", action="store_true", default=False,
                        help="Open the prior KL channel without the LLM.  The env publishes "
                             "a rule-shaped prior (uav_rule_prior_mode) and the actor distils "
                             "it through beta_kl * KL(prior || actor).")
    parser.add_argument("--mini_batch_size", type=int, default=64)
    parser.add_argument("--beta_kl", type=float, default=0.3)
    parser.add_argument("--alpha_prior", type=float, default=0.0,
                        help="Action-time mixing weight for LLM UAV priors (0 = no LLM guidance during action selection).")
    parser.add_argument("--alpha_prior_end", type=float, default=None,
                        help="Optional FINAL value of --alpha_prior for linear annealing. "
                             "None = keep alpha_prior constant for the whole run (legacy).")
    parser.add_argument("--alpha_prior_decay_episodes", type=int, default=0,
                        help="Episodes over which alpha_prior anneals to alpha_prior_end "
                             "(0 falls back to max_train_episodes).")
    parser.add_argument("--alpha_prior_warmup_episodes", type=int, default=0,
                        help="Warm start: force alpha_prior=0 for the first N episodes, then "
                             "start the usual anneal from episode N+1. 0 = OFF (bit-identical "
                             "to every earlier arm). Use it to give the actor a learned "
                             "scheduling basis before the prior starts overriding it.")
    parser.add_argument("--alpha_prior_ramp_episodes", type=int, default=0,
                        help="Ramp alpha_prior 0 -> alpha_prior over N episodes right after the "
                             "warm start, instead of switching it on at full strength. 0 = hard "
                             "switch (bit-identical to every earlier arm). The jammer prior mix "
                             "is ramped the same way, otherwise the two steps stack.")
    parser.add_argument("--alpha_prior_decay_shape", type=str, default="linear",
                        choices=["linear", "two_phase"],
                        help="Shape of the alpha_prior anneal between its peak and "
                             "alpha_prior_end. 'linear' (default) is bit-identical to every "
                             "earlier arm. 'two_phase' drops to --alpha_prior_knee inside the "
                             "first --alpha_prior_knee_frac of the decay window and then eases "
                             "to alpha_prior_end over the rest, so the same dose is spent at a "
                             "low alpha instead of a long stay above the ~0.2 conflict "
                             "threshold (experiment_log 63.2: the hole lasts as long as "
                             "alpha > 0.2).")
    parser.add_argument("--alpha_prior_knee", type=float, default=None,
                        help="alpha value the two-phase decay lands on after the fast leg. "
                             "63.2 puts the conflict-free line at 0.16-0.18. Only read when "
                             "--alpha_prior_decay_shape two_phase.")
    parser.add_argument("--alpha_prior_knee_frac", type=float, default=None,
                        help="fraction of the decay window spent on the fast leg (0,1). "
                             "0.15 = 0.4 -> knee in 15 % of the window. Only read when "
                             "--alpha_prior_decay_shape two_phase.")
    parser.add_argument("--llm_delay_episodes", type=int, default=0,
                        help="Warm start: skip the LLM call entirely for the first N episodes "
                             "(uniform fallback priors, zero API cost). Must be <= "
                             "--alpha_prior_warmup_episodes, otherwise the prior is fetched but "
                             "never used. 0 = OFF.")
    parser.add_argument("--uav_prior_mode", type=str, default="kl_regularization",
                        choices=["kl_regularization", "behavior_mixture"],
                        help="Default V11 uses KL regularization. behavior_mixture is an explicit ablation.")

    # Jammer DDQN parameters
    parser.add_argument("--jammer_lr", type=float, default=3.0e-5)
    parser.add_argument("--jammer_train_interval", type=int, default=1)
    parser.add_argument("--jammer_warmup_steps", type=int, default=800)
    parser.add_argument("--jammer_target_update_interval", type=int, default=300)
    parser.add_argument("--jammer_epsilon_decay_steps", type=int, default=-1)
    # Phase-2b numeric-stability switches (default OFF -> legacy behaviour)
    parser.add_argument("--jammer_use_huber", type=int, default=0)
    parser.add_argument("--jammer_td_clamp", type=float, default=0.0)
    parser.add_argument("--jammer_reward_norm", type=int, default=0)
    parser.add_argument("--jammer_gamma", type=float, default=0.99)
    # Opponent isolation: load a trained DDQN and keep it fixed (argmax, no
    # gradient updates). Empty string keeps joint training exactly as before.
    parser.add_argument("--jammer_ckpt", type=str, default="",
                        help="path to a ckpt_ep*.pt; loads jammer_q and freezes it")
    parser.add_argument("--uav_ckpt", type=str, default="",
                        help="path to a ckpt_ep*.pt; loads actor/critic and freezes UAV")

    # LLM parameters
    parser.add_argument("--use_llm", action="store_true", help="Enable LLM assistance for UAV and Jammer.")
    parser.add_argument("--use_llm_uav", action="store_true", help="Enable the UAV part of the joint LLM prior.")
    parser.add_argument("--use_llm_jammer", action="store_true", help="Enable the jammer part of the joint LLM prior.")
    parser.add_argument("--use_local_llm", action="store_true", help="Use local Ollama-compatible LLM.")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--llm_base_url", type=str, default="")
    parser.add_argument("--llm_api_key_env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--llm_update_interval", type=int, default=40,
                        help="Slots between LLM planner calls. Default 40 gives exactly two calls "
                             "per 80-slot episode (step 0 and step 40). Do not set below T/2: the "
                             "macro plan is a coarse spatial hint and finer refresh only burns quota.")
    parser.add_argument("--llm_warmup_episodes", type=int, default=0,
                        help="Number of initial episodes to use LLM priors; 0 means always use LLM if enabled.")
    parser.add_argument("--llm_max_retries", type=int, default=3)
    parser.add_argument("--llm_temperature", type=float, default=0.2)
    parser.add_argument("--llm_max_tokens", type=int, default=2600)
    parser.add_argument("--llm_timeout", type=float, default=60.0)
    parser.add_argument("--llm_debug", default=True, action="store_true")
    parser.add_argument("--no_llm_debug", dest="llm_debug", action="store_false")

    # Ablation control: does the gain come from LLM *information*, or merely from
    # having a concentrated prior channel wired into the actor at all?
    #   real    -- priors come from the LLM (unchanged legacy behaviour)
    #   placebo -- priors are Dirichlet draws matched to the real prior's
    #              entropy distribution: same sharpness, zero information.
    #              No API call is made, alpha_prior / beta_kl are untouched.
    parser.add_argument("--llm_prior_mode", type=str, default="real",
                        choices=["real", "placebo"],
                        help="'placebo' replaces LLM priors with entropy-matched random "
                             "Dirichlet priors to ablate the informational content.")
    parser.add_argument("--llm_placebo_seed", type=int, default=0,
                        help="Seed for the placebo prior stream (per-episode RNG).")
    parser.add_argument("--llm_placebo_entropy", type=float, default=-1.0,
                        help="<0: draw target entropy from the empirical grid of the real "
                             "priors; >=0: pin it to this value (sensitivity check).")
    # Rank-shaped prior (2026-12-14).  Keep only the LLM's ORDERING and rebuild
    # the probability matrix at a width set here, because the model's own
    # sharpness is not controllable (eff_n 2.6 / 5.4 / 18.1 for the same intent).
    # Default 0.0 = disabled, legacy behaviour is bit-identical.
    parser.add_argument("--prior_rank_top1", type=float, default=0.0,
                        help="Mass of the top-ranked UE when rebuilding the prior from its "
                             "ranking. 0 disables the feature (legacy). Typical: 0.45.")
    parser.add_argument("--prior_rank_topk", type=int, default=5,
                        help="How many ranked candidates get geometric mass before the "
                             "remainder is shared evenly (used only when "
                             "--prior_rank_top1 > 0).")
    parser.add_argument("--prior_mutex_dist", type=float, default=0.0,
                        help="If > 0, de-conflict the four UAV priors: a user belongs to "
                             "its nearest UAV (the same rule step() uses to break "
                             "duplicate picks), and each prior's top-1 is swapped onto "
                             "the best-ranked user it actually owns. Only positions are "
                             "exchanged, so the prior width is unchanged. Measured "
                             "motivation: 34.1%% of recorded rounds have two or more "
                             "UAVs' argmax on the same user. 0 = disabled (legacy).")

    # Jammer LLM fusion
    parser.add_argument("--jammer_llm_prior_beta", type=float, default=0.3)
    parser.add_argument("--jammer_prior_behavior_mix", type=float, default=0.3)
    parser.add_argument("--jammer_prior_behavior_mix_end", type=float, default=0.05)
    parser.add_argument("--jammer_prior_mix_decay_episodes", type=int, default=1500)
    parser.add_argument("--jammer_use_prior_behavior", action="store_true")
    parser.add_argument("--jammer_use_llm_in_state", default=False, action="store_true")
    parser.add_argument("--no_jammer_use_llm_in_state", dest="jammer_use_llm_in_state", action="store_false")

    # Compatibility training-flow args
    parser.set_defaults(use_staged_training=False)
    parser.add_argument("--no_staged_training", dest="use_staged_training", action="store_false")
    parser.add_argument("--use_staged_training", dest="use_staged_training", action="store_true")
    parser.add_argument("--phase1_episodes", type=int, default=300)
    parser.add_argument("--phase2_episodes", type=int, default=700)
    parser.add_argument("--phase3_episodes", type=int, default=1100)
    parser.add_argument("--alternate_period", type=int, default=20)
    parser.add_argument("--print_every", type=int, default=20)

    # Stage-1: reward scaling (L-6) + PPO diagnostics (P2)
    parser.add_argument("--reward_scaling", default=False, action="store_true",
                        help="Divide reward by EMA std of discounted returns.")
    parser.add_argument("--no_reward_scaling", dest="reward_scaling", action="store_false")
    parser.add_argument("--reward_scale_ema", type=float, default=0.05,
                        help="EMA coefficient for the running return std.")

    # Stage-2a: mask-aware actor + split entropy coefficients
    parser.add_argument("--masked_actor_input", default=True, action="store_true",
                        help="Feed the per-agent UE mask into the actor (2a-A1).")
    parser.add_argument("--no_masked_actor_input", dest="masked_actor_input", action="store_false")
    parser.add_argument("--entropy_coef_disc", type=float, default=None,
                        help="Entropy coefficient for the discrete UE head (2a-A4).")
    parser.add_argument("--entropy_coef_cont", type=float, default=None,
                        help="Entropy coefficient for the continuous head (2a-A4).")
    # Entropy annealing (default OFF).  A constant coefficient is why sigma never
    # drops below ~0.6 and the argmax policy stays at its initial constants.
    parser.add_argument("--entropy_anneal_episodes", type=int, default=0,
                        help=">0: linearly anneal both entropy coefficients over N episodes.")
    # Until 2026-12-10 the entropy anneal lived only in the base class hook, which
    # this runner overrides -- so it never ran in ANY arm (see experiment_log
    # section 26).  Enabling it changes the training distribution, so arms v41-v48
    # (the whole W_V4_EFLIGHT dose scan) all ran WITHOUT it; turning it on is a
    # deliberate re-baselining decision and must not happen implicitly.
    parser.add_argument("--entropy_anneal_apply", action="store_true",
                        help="Apply the entropy anneal inside the LLM runner hook "
                             "(default off keeps every arm bit-comparable with v41-v48).")
    parser.add_argument("--entropy_coef_end_disc", type=float, default=None,
                        help="Discrete entropy floor. Unset = no annealing.")
    parser.add_argument("--entropy_coef_end_cont", type=float, default=None,
                        help="Continuous entropy floor. Unset = no annealing.")
    parser.add_argument("--max_grad_norm", type=float, default=0.5,
                        help="Gradient clip norm for actor and critic (0.5 = legacy).")
    parser.add_argument("--ue_attn_head", action="store_true",
                        help="Permutation-invariant per-UE scoring head for the 25-way choice "
                             "(default off = the dense user_head, bit-identical to before).")
    parser.add_argument("--team_reward", action="store_true",
                        help="Broadcast the UAV team-mean reward to every actor to match the shared critic.")

    # ---- v77 selective team-level teacher distillation (default OFF) ----
    # "off"    : historical behaviour, bit-identical (legacy KL channel intact)
    # "uncond" : one-hot BC on every validated teacher joint action (gate = 1)
    # "gated"  : delta-G counterfactual gate decides whether a teacher sample
    #            is distilled (gate = 1[G_teacher - G_student > filter_margin])
    parser.add_argument("--selective_distill", type=str, default="off",
                        choices=["off", "uncond", "gated", "random", "deploy_gated"],
                        help="v77/v78/v81 team-level rule-teacher one-hot distillation mode.")
    parser.add_argument("--random_gate_schedule", type=str, default="",
                        help="v78 arm E: JSON list of per-episode acceptance probabilities "
                             "for the private-RNG random team gate (mode=random).")
    parser.add_argument("--random_gate_seed", type=int, default=20261216,
                        help="Private RNG seed for the random team gate (independent of env/actor).")
    parser.add_argument("--grad_diag", action="store_true", default=False,
                        help="v78 stage-2 read-only gradient diagnostics per PPO update.")
    parser.add_argument("--filter_horizon", type=int, default=10,
                        help="Counterfactual rollout horizon H (slots) for the gate.")
    parser.add_argument("--filter_margin", type=float, default=0.0,
                        help="Delta-G acceptance margin delta (gate = dG > delta).")
    parser.add_argument("--filter_interval", type=int, default=40,
                        help="Gate/distillation timing: slot indices 0, interval, 2*interval ...")
    parser.add_argument("--teacher_refresh_interval", type=int, default=40,
                        help="Teacher prior refresh interval in slots (documentation; must equal "
                             "llm_update_interval for the gate slots to see a fresh prior).")

    # Stage-2b L-1: explicit action-range mapping (leave unset for legacy sigmoid)
    parser.add_argument("--offload_range_min", type=float, default=None,
                        help="Lower bound of the offload-ratio range (L-1).")
    parser.add_argument("--offload_range_max", type=float, default=None,
                        help="Upper bound of the offload-ratio range (L-1).")
    parser.add_argument("--k_range_min", type=int, default=None,
                        help="Lower bound of semantic_k (L-1).")
    parser.add_argument("--k_range_max", type=int, default=None,
                        help="Upper bound of semantic_k (L-1).")

    # Quick-validation infrastructure (default off = bit-identical to previous runs)
    parser.add_argument("--reset_seed_stride", type=int, default=0,
                        help=">0: env.reset(seed=seed+episode*stride) so every arm sees identical "
                             "UE layouts / task draws in episode k (paired A/B comparison).")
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
    # ---- v79 long-horizon warm start / beta decay / diagnostics ----
    parser.add_argument("--start_episode", type=int, default=1,
                        help="First episode index of this run (default 1 = legacy).")
    parser.add_argument("--warm_start_ckpt", type=str, default="",
                        help="v79 weight-only warm start: load actor/critic from this ckpt.")
    parser.add_argument("--warm_start_scheduler_steps", type=int, default=0,
                        help="Advance cosine LR schedulers by this many PPO-update steps "
                             "(reconstructs continuation position for warm start).")
    parser.add_argument("--warm_start_ret_std", type=float, default=0.0,
                        help=">0: restore the reward-scaling EMA ret_std from the arm's own log.")
    parser.add_argument("--warm_start_restore_optimizer", action="store_true",
                        help="Restore optimizer states when the ckpt contains them (full-state ckpts).")
    parser.add_argument("--warm_start_restore_full_state", action="store_true",
                        help="v81 strict full-state resume: restore optimizer, scheduler, "
                             "reward-scaling EMA and torch/numpy/python/env RNG streams.")
    parser.add_argument("--save_full_state", action="store_true",
                        help="Also save optimizer/scheduler/RNG/EMA state in checkpoints.")
    parser.add_argument("--ckpt_milestones", type=str, default="",
                        help="Comma separated extra episodes to save checkpoints at.")
    parser.add_argument("--beta_decay_start_episode", type=int, default=0,
                        help="v79 linear teacher-withdrawal window start (inclusive, beta=start).")
    parser.add_argument("--beta_decay_end_episode", type=int, default=0,
                        help="v79 beta reaches 0 here; afterwards teacher/gating is skipped entirely.")
    parser.add_argument("--grad_diag_every_updates", type=int, default=1,
                        help="Compute heavy per-group gradient diagnostics every N PPO updates.")

    # Logging compatibility
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--smooth_window", type=int, default=50)
    return parser


def load_args():
    parser = build_parser()

    # Two-pass parsing: YAML defaults first, CLI overrides second.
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

    if args.jammer_epsilon_decay_steps <= 0:
        args.jammer_epsilon_decay_steps = 80000

    return args


if __name__ == "__main__":
    args = load_args()

    if args.config:
        print(f"[CONFIG] loaded config: {args.config}")
    if args.run_id:
        print(f"[RUN_ID] {args.run_id}")

    base.set_global_seeds(args.seed)

    print(f"Global seed = {args.seed}")
    print("Training mode = standard_joint_only (no staged training)")
    print(f"LLM enabled = {args.use_llm}")
    print(f"LLM model = {args.llm_model}")
    print(f"LLM update interval = {args.llm_update_interval}")
    print(f"LLM warmup episodes = {args.llm_warmup_episodes}")
    print(f"UAV beta_kl = {args.beta_kl if args.use_llm_uav else 0.0} (effective)")
    print(f"UAV alpha_prior = {args.alpha_prior}")
    print(f"LLM prior source mode = {args.llm_prior_mode}"
          + (f" (placebo entropy={'empirical grid' if args.llm_placebo_entropy < 0 else f'{args.llm_placebo_entropy:.3f}'}"
             f", seed={args.llm_placebo_seed})" if args.llm_prior_mode == "placebo" else ""))
    print(f"UAV prior injection = {args.uav_prior_mode} (KL is regularization; behavior_mixture is ablation)")
    print(f"Jammer LLM prior beta = {args.jammer_llm_prior_beta if args.use_llm_jammer else 0.0}")
    print(f"Actor lr = {args.lr_actor}")
    print(f"Critic lr = {args.lr_critic}")
    print(f"Jammer lr = {args.jammer_lr}")
    print(f"Jammer warmup_steps = {args.jammer_warmup_steps}")
    print(f"Jammer epsilon_decay_steps = {args.jammer_epsilon_decay_steps}")
    print(f"Output dir = {args.log_path}")

    Runner_MAPPO_UAV_LLM(args).run()

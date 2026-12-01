"""
jammer_ddqn.py
==============
Jammer adversary controlled by Double-DQN with LLM prior fusion.
"""

import math
import random
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

Transition = namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"])


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return (np.array([b.state for b in batch], dtype=np.float32),
                np.array([b.action for b in batch], dtype=np.int64),
                np.array([b.reward for b in batch], dtype=np.float32),
                np.array([b.next_state for b in batch], dtype=np.float32),
                np.array([b.done for b in batch], dtype=np.float32))
    def __len__(self): return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims=(256, 256)):
        super().__init__()
        layers = []
        ind = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(ind, h), nn.ReLU()]; ind = h
        layers.append(nn.Linear(ind, action_dim))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)
    def forward(self, x): return self.net(x)


@dataclass
class JammerActionConfig:
    angle_bins: int = 8
    distance_levels: Tuple[float, ...] = (0.0, 0.5, 1.0)
    power_levels: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    # 正交子带数量；在主程序中设为 num_uavs，约定 channel_id == UAV index。
    num_channels: int = 1

@dataclass
class JammerDDQNConfig:
    state_dim: int
    device: str = "cpu"
    gamma: float = 0.99
    lr: float = 3e-4
    batch_size: int = 128
    buffer_size: int = 100000
    target_update_interval: int = 200
    hidden_dims: Tuple[int, ...] = (256, 256)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000
    warmup_steps: int = 1000
    train_interval: int = 1
    gradient_clip: float = 10.0
    # Phase-2b numeric-stability switches (all default OFF -> legacy behaviour kept bit-exact)
    use_huber_loss: bool = False      # MSE -> smooth_l1, prevents quadratic blow-up of large TD errors
    td_clamp: float = 0.0             # >0: clamp TD target to [-td_clamp, +td_clamp]
    reward_norm: bool = False         # >1: divide per-step reward by running std (EMA)
    reward_norm_alpha: float = 0.05
    llm_prior_beta: float = 1.5
    prior_behavior_mix: float = 0.0
    use_prior_behavior: bool = False
    use_llm_in_state: bool = True
    prior_temp: float = 1.0
    angle_sigma: float = math.pi / 6
    distance_sigma: float = 0.25
    power_sigma: float = 0.25
    seed: int = 42


class JammerDDQNAgent:
    def __init__(self, config, action_config=None):
        self.cfg = config
        self.device = torch.device(config.device)
        set_seed(config.seed)
        self.action_cfg = action_config or JammerActionConfig()
        self.action_table = self._build_action_table()
        self.action_dim = len(self.action_table)
        self.q_net = QNetwork(self.cfg.state_dim, self.action_dim,
                              self.cfg.hidden_dims).to(self.device)
        self.target_net = QNetwork(self.cfg.state_dim, self.action_dim,
                                   self.cfg.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)
        self.replay_buffer = ReplayBuffer(self.cfg.buffer_size)
        self.total_steps = 0; self.learn_steps = 0
        # running std tracker for optional reward normalisation
        self._r_mean = 0.0; self._r_var = 1.0; self._r_count = 0

    def set_prior_behavior_mix(self, value: float) -> None:
        self.cfg.prior_behavior_mix = float(np.clip(value, 0.0, 1.0))

    def _build_action_table(self):
        t = []
        angles = [2*math.pi*i/self.action_cfg.angle_bins
                  for i in range(self.action_cfg.angle_bins)]
        num_channels = max(1, int(self.action_cfg.num_channels))
        for a in angles:
            for d in self.action_cfg.distance_levels:
                for p in self.action_cfg.power_levels:
                    for ch in range(num_channels):
                        t.append({
                            "angle": a,
                            "distance": d,
                            "power": p,
                            "target_channel": ch,
                        })
        return t

    def get_action_dim(self): return self.action_dim
    def decode_action(self, idx): return self.action_table[idx]

    @staticmethod
    def _angle_diff(a, b):
        d = abs(a-b) % (2*math.pi); return min(d, 2*math.pi-d)

    def _normalize_llm_plan(self, plan):
        if plan is None:
            return {"angle": 0, "distance": 0, "power": 0, "target_channel": None}
        a = plan.get("angle", plan.get("theta", 0))
        d = plan.get("distance", plan.get("move_distance", 0))
        p = plan.get("power", plan.get("power_ratio", 0))
        ch = plan.get("target_channel", plan.get("channel", None))
        if ch is not None:
            ch = int(np.clip(int(ch), 0, max(int(self.action_cfg.num_channels)-1, 0)))
        return {"angle": float(a)%(2*math.pi),
                "distance": float(np.clip(d,0,1)),
                "power": float(np.clip(p,0,1)),
                "target_channel": ch}

    def build_prior_from_llm(self, plan):
        p = self._normalize_llm_plan(plan)
        scores = []
        for a in self.action_table:
            da = self._angle_diff(a["angle"], p["angle"])
            dd = abs(a["distance"]-p["distance"])
            dp = abs(a["power"]-p["power"])
            s = (-(da**2)/(2*(self.cfg.angle_sigma**2+1e-8))
                 -(dd**2)/(2*(self.cfg.distance_sigma**2+1e-8))
                 -(dp**2)/(2*(self.cfg.power_sigma**2+1e-8)))
            # 如果上层给了目标子带先验，则偏向该子带；否则对子带维度保持中性。
            if p.get("target_channel") is not None:
                s += 0.0 if int(a.get("target_channel", 0)) == int(p["target_channel"]) else -4.0
            scores.append(s/max(self.cfg.prior_temp, 1e-8))
        scores = np.array(scores, dtype=np.float32)
        scores -= np.max(scores)
        e = np.exp(scores)
        return (e/(np.sum(e)+1e-8)).astype(np.float32)

    def augment_state_with_llm(self, env_state, plan):
        env_state = np.asarray(env_state, dtype=np.float32)
        if not self.cfg.use_llm_in_state: return env_state
        p = self._normalize_llm_plan(plan)
        ch_norm = 0.0
        if p.get("target_channel") is not None and int(self.action_cfg.num_channels) > 1:
            ch_norm = float(p["target_channel"]) / float(max(int(self.action_cfg.num_channels) - 1, 1))
        return np.concatenate([env_state, np.array([
            math.cos(p["angle"]), math.sin(p["angle"]),
            p["distance"], p["power"], ch_norm], dtype=np.float32)])

    def get_epsilon(self):
        if self.total_steps >= self.cfg.epsilon_decay_steps:
            return self.cfg.epsilon_end
        r = self.total_steps / max(1, self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + r*(self.cfg.epsilon_end-self.cfg.epsilon_start)

    def select_action(self, env_state, llm_plan=None, evaluate=False):
        state = self.augment_state_with_llm(env_state, llm_plan)
        prior = self.build_prior_from_llm(llm_plan)
        eps = 0 if evaluate else self.get_epsilon()
        explored = False
        if not evaluate and random.random() < eps:
            idx = random.randrange(self.action_dim)
            explored = True
        else:
            st = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q = self.q_net(st).squeeze(0).cpu().numpy()
            if self.cfg.use_prior_behavior and llm_plan is not None:
                q_shift = q / max(float(self.cfg.prior_temp), 1e-6)
                q_shift -= np.max(q_shift)
                q_probs = np.exp(q_shift)
                q_probs /= np.sum(q_probs) + 1e-8
                mix = float(np.clip(self.cfg.prior_behavior_mix, 0.0, 1.0))
                behavior = (1.0 - mix) * q_probs + mix * prior
                idx = int(np.random.choice(self.action_dim, p=behavior / (behavior.sum() + 1e-8)))
                explored = True
            else:
                idx = int(np.argmax(q + self.cfg.llm_prior_beta*np.log(prior+1e-8)))
        a = self.decode_action(idx).copy()
        a["prior"] = float(prior[idx]); a["epsilon"] = float(eps)
        # explored=False means this pick came from the greedy argmax -> the true policy preference
        a["explored"] = bool(explored)
        return idx, a

    def _normalize_reward(self, r):
        """Scale reward by a running std (EMA). Mean is NOT subtracted: the jammer reward is
        strictly positive and we want to keep the Q scale interpretable."""
        a = float(self.cfg.reward_norm_alpha)
        self._r_count += 1
        if self._r_count == 1:
            self._r_mean = float(r); self._r_var = 1.0
            return float(r)
        self._r_mean = (1 - a) * self._r_mean + a * float(r)
        self._r_var = (1 - a) * self._r_var + a * (float(r) - self._r_mean) ** 2
        std = max(math.sqrt(max(self._r_var, 0.0)), 1e-3)
        return float(r) / std

    def store_transition(self, es, lp, action, reward, nes, nlp, done):
        s = self.augment_state_with_llm(es, lp)
        ns = self.augment_state_with_llm(nes, nlp)
        r = self._normalize_reward(reward) if self.cfg.reward_norm else reward
        self.replay_buffer.push(s, action, r, ns, float(done))

    def update(self):
        info = {"loss": 0, "q_mean": 0, "q_max": 0, "buffer_size": len(self.replay_buffer)}
        if len(self.replay_buffer) < max(self.cfg.batch_size, self.cfg.warmup_steps):
            return info
        if self.total_steps % self.cfg.train_interval != 0: return info
        st, ac, rw, ns, dn = self.replay_buffer.sample(self.cfg.batch_size)
        st_t = torch.tensor(st, dtype=torch.float32, device=self.device)
        ac_t = torch.tensor(ac, dtype=torch.long, device=self.device).unsqueeze(1)
        rw_t = torch.tensor(rw, dtype=torch.float32, device=self.device).unsqueeze(1)
        ns_t = torch.tensor(ns, dtype=torch.float32, device=self.device)
        dn_t = torch.tensor(dn, dtype=torch.float32, device=self.device).unsqueeze(1)
        qv = self.q_net(st_t).gather(1, ac_t)
        with torch.no_grad():
            na = self.q_net(ns_t).argmax(1, True)
            nq = self.target_net(ns_t).gather(1, na)
            td = rw_t + self.cfg.gamma*(1-dn_t)*nq
            if float(self.cfg.td_clamp) > 0.0:
                c = float(self.cfg.td_clamp)
                td = torch.clamp(td, -c, c)
        if self.cfg.use_huber_loss:
            loss = nn.functional.smooth_l1_loss(qv, td)
        else:
            loss = nn.functional.mse_loss(qv, td)
        self.optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.gradient_clip)
        self.optimizer.step(); self.learn_steps += 1
        if self.learn_steps % self.cfg.target_update_interval == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        info["loss"] = loss.item(); info["q_mean"] = qv.mean().item()
        info["q_max"] = qv.max().item(); info["q_min"] = qv.min().item()
        return info

    def step(self): self.total_steps += 1

    def save(self, path):
        torch.save({"q_net": self.q_net.state_dict(),
                     "target_net": self.target_net.state_dict(),
                     "optimizer": self.optimizer.state_dict(),
                     "total_steps": self.total_steps,
                     "learn_steps": self.learn_steps}, path)

    def load(self, path, map_location=None):
        ck = torch.load(path, map_location=map_location or self.device)
        self.q_net.load_state_dict(ck["q_net"])
        self.target_net.load_state_dict(ck["target_net"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.total_steps = ck.get("total_steps", 0)
        self.learn_steps = ck.get("learn_steps", 0)

    def action_to_env(self, idx, max_move, max_power):
        a = self.decode_action(idx)
        return {"angle": float(a["angle"]),
                "move_distance": float(a["distance"]*max_move),
                "power": float(a["power"]*max_power),
                "distance_ratio": float(a["distance"]),
                "power_ratio": float(a["power"]),
                "target_channel": int(a.get("target_channel", 0))}


def get_jammer_augmented_state_dim(env_state_dim, use_llm_in_state=True):
    return env_state_dim + (5 if use_llm_in_state else 0)



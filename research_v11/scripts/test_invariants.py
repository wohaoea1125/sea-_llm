"""Fast, dependency-light scientific invariants for the V11 implementation.

Run with the project runtime, e.g. ``D:/anaconda/python.exe ...``.  These are
not performance tests; they catch silent protocol errors before long runs.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from sea_env_noLLM import MultiUAVEnv  # noqa: E402
from train_mappo_sea_noLLM import PPO_agent  # noqa: E402
from jammer_ddqn import JammerDDQNAgent, JammerDDQNConfig, JammerActionConfig  # noqa: E402


def check_env():
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600, max_steps=80,
                      bandwidth_per_uav_mhz=10.0, v_adv=5.0, seed=123,
                      offload_range_min=0.0, offload_range_max=1.0,
                      k_range_min=1, k_range_max=20)
    obs, _ = env.reset(seed=123)
    obs_dim = len(next(iter(obs.values())))
    assert len(obs) == 4 and all(v.shape == (obs_dim,) for v in obs.values())
    all_obs = []
    for _ in range(80):
        actions = {a: np.random.uniform(-1, 1, 5).astype(np.float32)
                   for a in env.agents}
        obs, _, term, trunc, _ = env.step(actions)
        all_obs.extend(obs.values())
        assert not any(term.values()) or all(trunc.values())
    x = np.asarray(all_obs)
    assert np.isfinite(x).all(), "environment emitted NaN/Inf"
    # All normalized features are expected to remain in [0, 1].  A small
    # tolerance allows numerical roundoff but catches cumulative-backlog bugs.
    assert float(x.min()) >= -1e-6 and float(x.max()) <= 1.000001, \
        (float(x.min()), float(x.max()))
    assert env._use_legacy_action_range is False
    return {"obs_shape": obs_dim, "obs_min": float(x.min()),
            "obs_max": float(x.max()), "task_obs_ref": env.task_obs_ref}


def _ppo_args(mode, alpha):
    return SimpleNamespace(beta_kl=0.3, alpha_prior=alpha,
        uav_prior_mode=mode, num_users=5, num_uavs=2, obs_dim=9,
        actor_obs_dim=14, masked_actor_input=True, action_dim=4,
        mini_batch_size=4, gamma=.99, lamda=.95, epsilon=.2, K_epochs=1,
        entropy_coef=.01, entropy_coef_disc=.01, entropy_coef_cont=.005,
        hidden_sizes=(16, 16), lr_actor=1e-3, lr_critic=1e-3,
        max_train_episodes=10)


def check_policy_prior():
    prior = {"uav_0": np.array([.02, .03, .05, .1, .8], dtype=np.float32),
             "uav_1": np.ones(5, dtype=np.float32) / 5}
    obs = {k: np.zeros(9, dtype=np.float32) for k in prior}
    # Default KL mode: behavior distribution remains actor-native.
    p = PPO_agent(_ppo_args("kl_regularization", .8))
    a, lp, masks = p.choose_action(obs, ["uav_0", "uav_1"], prior, evaluate=False)
    assert set(a) == set(obs) and all(np.isfinite(v).all() for v in a.values())
    assert all(np.isfinite(v).all() for v in lp.values())
    assert all(np.isfinite(v).all() for v in masks.values())
    # Explicit mixture mode must still produce valid categorical probabilities.
    m = PPO_agent(_ppo_args("behavior_mixture", .8))
    up = torch.ones(1, 5) / 5
    pr = torch.tensor(prior["uav_0"]).unsqueeze(0)
    mask = torch.ones(5)
    probs = m._mixed_probs(up, pr, mask)
    assert torch.isfinite(probs).all() and torch.allclose(probs.sum(-1), torch.ones(1))
    return {"kl_mode": p.uav_prior_mode, "mixture_sum": float(probs.sum())}


def check_jammer_prior():
    ac = JammerActionConfig(angle_bins=4, distance_levels=(0., .5, 1.),
                            power_levels=(0., .5, 1.), num_channels=4)
    cfg = JammerDDQNConfig(state_dim=17, hidden_dims=(16, 16),
                           epsilon_start=0., epsilon_end=0.,
                           use_prior_behavior=True, prior_behavior_mix=.4)
    agent = JammerDDQNAgent(cfg, ac)
    plan = {"angle": 1.0, "distance": .5, "power": .5, "target_channel": 2}
    prior = agent.build_prior_from_llm(plan)
    assert prior.shape == (agent.action_dim,) and np.isfinite(prior).all()
    assert abs(float(prior.sum()) - 1.) < 1e-5
    idx, action = agent.select_action(np.zeros(12, dtype=np.float32), plan)
    assert 0 <= idx < agent.action_dim and 0 <= action["target_channel"] < 4
    return {"action_dim": agent.action_dim, "prior_sum": float(prior.sum()),
            "selected": int(idx)}


if __name__ == "__main__":
    results = {"env": check_env(), "policy": check_policy_prior(),
               "jammer": check_jammer_prior()}
    print("INVARIANTS_PASS", results)

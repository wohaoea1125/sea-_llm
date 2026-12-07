"""Fast, dependency-light scientific invariants for the V11 implementation.

Run with the project runtime, e.g. ``D:/anaconda/python.exe ...``.  These are
not performance tests; they catch silent protocol errors before long runs.
"""
from pathlib import Path
from collections import deque
import sys
from types import SimpleNamespace

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from sea_env_noLLM import MultiUAVEnv  # noqa: E402
from train_mappo_sea_noLLM import PPO_agent, team_training_rewards  # noqa: E402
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


def check_task_delay_accounting():
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                      max_steps=2, seed=19)
    env._task_batches[0] = deque([[0.0, 100.0, 100.0], [1.0, 200.0, 200.0]])
    count, delay_sum = env._record_task_service(0, 150.0, 1.5)
    assert count == 1 and abs(delay_sum - 1.5) < 1e-9
    assert abs(env._task_batches[0][0][1] - 150.0) < 1e-9
    count, delay_sum = env._record_task_service(0, 150.0, 2.4)
    assert count == 1 and abs(delay_sum - 1.4) < 1e-9
    assert not env._task_batches[0]
    env.reset(seed=19)
    actions = {agent: np.array([-1.0 + i * 2.0 / 24, 0, 0, 0, 0], dtype=np.float32)
               for i, agent in enumerate(env.agents)}
    for step in (1, 2):
        _, _, _, _, infos = env.step(actions)
        info = next(iter(infos.values()))
        assert info["episode_completed_tasks"] + info["episode_unfinished_tasks"] == 25 * step
        queued = sum(entry[1] for queue in env._task_batches for entry in queue)
        assert abs(queued - float(env.task_list.sum())) < 1e-3
        assert np.isfinite(info["episode_mean_completed_task_sojourn_s"])
    return {"completed": info["episode_completed_tasks"],
            "unfinished": info["episode_unfinished_tasks"]}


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
    biased_args = _ppo_args("kl_regularization", 0.0)
    biased_args.obs_dim = 25
    biased_args.actor_obs_dim = 30
    biased_args.queue_bias_beta = 1.0
    biased_args.max_episode_steps = 80
    biased = PPO_agent(biased_args)
    queue_obs = torch.zeros(1, 25)
    queue_obs[0, 16:21] = torch.tensor([.01, .02, .05, .10, .20])
    qprobs = biased._mixed_probs(up, None, mask, queue_obs)
    assert torch.all(qprobs[0, 1:] > qprobs[0, :-1])
    assert torch.allclose(qprobs.sum(-1), torch.ones(1))
    masked = biased._mixed_probs(up, None, torch.tensor([1., 1., 0., 1., 1.]), queue_obs)
    assert masked[0, 2] == 0 and torch.allclose(masked.sum(-1), torch.ones(1))
    # A strong queue bias must use the same distribution during sampling and
    # PPO updates; otherwise the importance ratio starts away from one.
    biased.queue_bias_beta = 4.0
    obs_b = {aid: queue_obs.squeeze(0).numpy().copy() for aid in prior}
    acts_b, old_lp_b, masks_b = biased.choose_action(
        obs_b, ["uav_0", "uav_1"], evaluate=False)
    grad_norms = []
    for aid in ("uav_0", "uav_1"):
        raw_obs = torch.as_tensor(obs_b[aid]).unsqueeze(0)
        agent_mask = torch.as_tensor(masks_b[aid]).unsqueeze(0)
        up_b, _, _ = biased.actor(torch.cat([raw_obs, agent_mask], dim=-1))
        policy_b = biased._mixed_probs(up_b, None, agent_mask, raw_obs)
        selected = int(round((float(acts_b[aid][0]) + 1.0) * 0.5 * 4))
        logp_b = torch.distributions.Categorical(policy_b).log_prob(
            torch.tensor([selected]))
        assert abs(float(logp_b.item()) - float(old_lp_b[aid][0])) < 1e-5
        biased.actor.zero_grad()
        (-logp_b).backward()
        grad_norm = float(biased.actor.user_head.weight.grad.norm().item())
        assert np.isfinite(grad_norm) and grad_norm > 1e-9
        grad_norms.append(grad_norm)
    return {"kl_mode": p.uav_prior_mode, "mixture_sum": float(probs.sum()),
            "queue_beta4_user_head_grad_norms": grad_norms}


def check_team_reward():
    local = {f"uav_{i}": float(i + 1) for i in range(4)}
    order = list(local)
    broadcast = team_training_rewards(local, order)
    assert all(abs(broadcast[aid] - 2.5) < 1e-12 for aid in order)
    assert sum(local.values()) == 10.0
    # The team mean is proportional to the physical team sum but keeps the
    # single-agent return scale seen by the critic and PPO approximately fixed.
    assert abs(4 * broadcast[order[0]] - sum(local.values())) < 1e-12
    return {"local_rewards": local, "team_reward": broadcast[order[0]]}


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


def check_signed_jammer_ssr_reward():
    """Chapter 4 Eq. (4-27): raising SSR must reduce jammer reward."""
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                      bandwidth_per_uav_mhz=10.0, v_adv=5.0, seed=321,
                      reward_weights={"jammer_reward_w_signed_ssr": 0.30})
    common = dict(target_jammer_loss_db=20.0, target_jsr_db=0.0,
                  target_inr_db=20.0, target_link_count=1.0)
    suppress, suppress_info = env.compute_jammer_reward(
        1.0e6, total_ssr_nojam_suts_per_s=2.0e6, **common)
    raise_ssr, raise_info = env.compute_jammer_reward(
        3.0e6, total_ssr_nojam_suts_per_s=2.0e6, **common)
    assert suppress_info["jammer_ssr_delta_bonus"] > 0.0
    assert raise_info["jammer_ssr_delta_bonus"] < 0.0
    assert suppress > raise_ssr
    return {"suppression_reward": float(suppress),
            "raised_ssr_reward": float(raise_ssr)}


def check_eve_residual():
    """Chapter 4 Eq. (4-12): rho must be configurable, default to no suppression,
    and must not leak into the UAV-side reward path."""
    kwargs = dict(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                  bandwidth_per_uav_mhz=10.0, v_adv=5.0, seed=11)
    base = MultiUAVEnv(**kwargs)
    assert abs(float(base.eve_jam_residual_factor) - 1.0) < 1e-12, \
        "default rho must stay 1.0 so archived runs remain bit-comparable"
    low = MultiUAVEnv(reward_weights={"eve_jam_residual_factor": 0.1}, **kwargs)
    assert abs(float(low.eve_jam_residual_factor) - 0.1) < 1e-12
    for name in ("W_V4_SSR", "uav_v11_sim_w", "jammer_reward_w_signed_ssr",
                 "W_V4_K", "uav_v11_k_w"):
        assert getattr(low, name, None) == getattr(base, name, None), \
            f"rho must not perturb UAV reward weight {name}"
    return {"rho_default": float(base.eve_jam_residual_factor),
            "rho_override": float(low.eve_jam_residual_factor)}


def check_eve_gain():
    """Eve's receiver gain must be configurable, keep the historical -20 dB
    default bit-identical, and must not leak into the UAV reward path."""
    kwargs = dict(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                  bandwidth_per_uav_mhz=10.0, v_adv=5.0, seed=11)
    base = MultiUAVEnv(**kwargs)
    assert abs(float(base.eve_rx_gain_db) + 20.0) < 1e-12, \
        "default eve_rx_gain_db must stay -20 dB so archived runs remain bit-comparable"
    # bit-identical check: the dB->linear conversion must not drift on the default
    assert abs(float(base.eve_rx_gain_linear) - 1e-2) < 1e-15, \
        "default eve_rx_gain_linear must stay exactly 0.01"
    weak = MultiUAVEnv(reward_weights={"eve_rx_gain_db": -40.0}, **kwargs)
    assert abs(float(weak.eve_rx_gain_db) + 40.0) < 1e-12, \
        "eve_rx_gain_db override did not apply"
    # the linear form must be recomputed, otherwise the override silently does nothing
    assert abs(float(weak.eve_rx_gain_linear) - 1e-4) < 1e-15, \
        "eve_rx_gain_linear was not recomputed after the dB override"
    for name in ("W_V4_SSR", "uav_v11_sim_w", "jammer_reward_w_signed_ssr",
                 "W_V4_K", "uav_v11_k_w", "eve_jam_residual_factor"):
        assert getattr(weak, name, None) == getattr(base, name, None), \
            f"eve_rx_gain_db must not perturb {name}"
    return {"gain_db_default": float(base.eve_rx_gain_db),
            "gain_linear_default": float(base.eve_rx_gain_linear),
            "gain_linear_at_minus40": float(weak.eve_rx_gain_linear)}


def check_workload_guard():
    """The configured V4 arm must charge a small processed task."""
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                      seed=19, reward_weights={
                          "REWARD_VERSION": 4, "W_V11": 1,
                          "W_V4_LOW_PROC": 1.5,
                          "uav_v4_min_processed_bits": 800000,
                          "W_V4_SYSTEM_DEFICIT": 2,
                          "uav_v4_system_target_bits": 3200000,
                      })
    def components(bits):
        _, parts = env._calculate_reward(
            delay=0.2, energy=0.0, similarity=0.96,
            processed_task=bits, ssr_suts_per_s=0.2e6,
            semantic_rate_bps=0.0, task_available=bits,
            semantic_k=10, battery_frac=1.0)
        return parts
    small, enough = components(200000), components(800000)
    assert small["low_processing_penalty"] < -1.0
    assert enough["low_processing_penalty"] == 0.0
    assert env.W_V4_SYSTEM_DEFICIT == 2.0
    return {"small_task_penalty": small["low_processing_penalty"]}


def check_two_rate_reward():
    """The new arm rewards real edge traffic and team work, without a deadline."""
    weights = {
        "REWARD_VERSION": 4, "W_V11": 1,
        "uav_two_rate_mode": True, "W_V4_SSR": 4.0,
        "uav_v4_ssr_ref_msuts": 0.03, "W_V4_THR": 0.0,
        "W_V4_TEAM_RATE": 1.0, "uav_v4_team_rate_ref_bps": 5e6,
        "W_V4_DLY": 0.0, "W_V9_TAU": 0.0, "W_V10_GP": 0.0,
        "W_V4_ON_TIME": 0.0, "W_V4_LOW_PROC": 0.0,
        "W_V4_SYSTEM_DEFICIT": 0.0, "W_V4_K": 0.0,
        "uav_v11_k_w": 0.0,
    }
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                      seed=31, reward_weights=weights)
    def score(delay, edge):
        return env._calculate_reward(
            delay=delay, energy=0.0, similarity=0.96,
            processed_task=500000, ssr_suts_per_s=30000,
            semantic_rate_bps=0.0, task_available=500000,
            processed_edge_task=edge, processed_local_task=500000-edge,
            semantic_k=10, battery_frac=1.0)
    local_reward, local = score(0.2, 0.0)
    edge_reward, edge = score(0.2, 500000)
    late_reward, late = score(0.8, 500000)
    assert local["security_reward"] == 0.0
    assert edge["security_reward"] > 0.0
    assert edge_reward == late_reward
    assert all(edge[k] == 0.0 for k in (
        "throughput_reward", "delay_reward", "on_time_constraint_penalty",
        "low_processing_penalty", "processed_deficit_penalty", "k_high_penalty"))
    obs, _ = env.reset(seed=31)
    actions = {agent: np.array([-1.0 + i * 2.0 / 24, 0, 0, 0, 0], dtype=np.float32)
               for i, agent in enumerate(env.agents)}
    _, _, _, _, infos = env.step(actions)
    step = next(iter(infos.values()))
    expected = step["step_total_throughput"] / 5e6
    assert abs(step["team_rate_reward"] - expected) < 1e-8
    assert expected > 0.0
    return {"team_rate_reward": expected, "edge_ssr_reward": edge["security_reward"]}


def check_ssr_delay_arrival_guard():
    """SSR and delay are active; only real arrival shortfall triggers the guard."""
    weights = {
        "REWARD_VERSION": 4, "W_V11": 1,
        "uav_ssr_delay_rate_mode": True, "W_V4_SSR": 4.0,
        "uav_v4_ssr_ref_msuts": 0.03, "W_V4_THR": 0.0,
        "W_V4_TEAM_RATE": 2.0, "uav_v4_team_rate_ref_bps": 5e6,
        "W_V4_DLY": 0.5, "uav_v4_delay_ref_s": 1.0,
        "W_V4_ARRIVAL_GUARD": 6.0, "uav_v4_arrival_guard_ratio": 0.88,
        "W_V9_TAU": 0.0, "W_V10_GP": 0.0, "W_V4_ON_TIME": 0.0,
        "W_V4_LOW_PROC": 0.0, "W_V4_SYSTEM_DEFICIT": 0.0,
        "W_V4_K": 0.0, "uav_v11_k_w": 0.0,
    }
    env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600, max_steps=2,
                      seed=37, reward_weights=weights)
    def score(delay, edge):
        return env._calculate_reward(
            delay=delay, energy=0.0, similarity=0.96,
            processed_task=500000, ssr_suts_per_s=30000,
            semantic_rate_bps=0.0, task_available=500000,
            processed_edge_task=edge, processed_local_task=500000-edge,
            semantic_k=10, battery_frac=1.0)
    fast, fast_info = score(0.2, 500000)
    slow, slow_info = score(0.8, 500000)
    _, local_info = score(0.2, 0)
    assert fast > slow and fast_info["delay_reward"] > slow_info["delay_reward"]
    assert fast_info["security_reward"] > 0 and local_info["security_reward"] == 0
    assert fast_info["throughput_reward"] == 0
    assert fast_info["on_time_constraint_penalty"] == 0
    env.reset(seed=37)
    actions = {agent: np.array([-1.0 + i * 2.0 / 24, 0, 0, 0, 0], dtype=np.float32)
               for i, agent in enumerate(env.agents)}
    _, _, _, _, infos = env.step(actions)
    step = next(iter(infos.values()))
    assert step["processed_deficit_penalty"] == 0.0
    _, _, _, _, infos = env.step(actions)
    step = next(iter(infos.values()))
    expected = -6.0 * env.T * max(
        0.0, 0.88 - env._episode_processed_bits / env._episode_arrived_bits)
    assert abs(step["processed_deficit_penalty"] - expected) < 1e-8
    dense_weights = dict(weights, W_V4_ARRIVAL_GUARD=0.0, W_V4_BACKLOG=0.5,
                         uav_v4_backlog_ref_bits=50e6)
    dense = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                        max_steps=2, seed=37, reward_weights=dense_weights)
    dense.reset(seed=37)
    _, _, _, _, dense_infos = dense.step(actions)
    dense_step = next(iter(dense_infos.values()))
    dense_expected = -0.5 * dense_step["step_backlog_after_service_bits"] / 50e6
    assert abs(dense_step["backlog_penalty"] - dense_expected) < 1e-8
    assert dense_step["processed_deficit_penalty"] == 0.0
    # The queue transform changes only the UAV input, not the DDQN jammer state.
    log_weights = dict(dense_weights, uav_task_obs_log_scale_bits=1e6)
    log_env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                          max_steps=80, seed=37, reward_weights=log_weights)
    linear_env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                             max_steps=80, seed=37, reward_weights=dense_weights)
    log_env.task_list[:] = linear_env.task_list[:] = 2e6
    offset = 2 * log_env.N + log_env.N + 2 * log_env.M
    log_feature = log_env._get_obs()[log_env.agents[0]][offset]
    linear_feature = linear_env._get_obs()[linear_env.agents[0]][offset]
    assert 0 < linear_feature < log_feature < 1
    assert np.array_equal(log_env.get_jammer_state(), linear_env.get_jammer_state())
    secure_weights = dict(weights, uav_v4_secure_work_mode=1.0,
                          uav_v4_ssr_ref_msuts=0.001)
    secure_env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                             max_steps=2, seed=37, reward_weights=secure_weights)
    def secure_score(tx_s):
        return secure_env._calculate_reward(
            delay=0.4, energy=0.0, similarity=0.96,
            processed_task=500000, ssr_suts_per_s=100000,
            semantic_rate_bps=0.0, task_available=500000,
            processed_edge_task=500000, processed_local_task=0,
            semantic_k=10, battery_frac=1.0,
            transmission_time_s=tx_s)
    _, idle = secure_score(0.0)
    _, active = secure_score(0.01)
    assert idle["security_reward"] == 0.0
    assert abs(active["secure_semantic_work_suts"] - 1000.0) < 1e-8
    assert active["security_reward"] > idle["security_reward"]
    queue_weights = dict(weights, W_V4_ARRIVAL_GUARD=0.0, W_V4_BACKLOG=0.0,
                         uav_queue_delay_reward_mode=1.0,
                         uav_queue_delay_ref_s=10.0)
    queue_env = MultiUAVEnv(num_uavs=4, num_users=25, map_size=600,
                            max_steps=2, seed=37, reward_weights=queue_weights)
    _, direct = queue_env._calculate_reward(
        delay=0.4, energy=0.0, similarity=0.96,
        processed_task=500000, ssr_suts_per_s=100000,
        semantic_rate_bps=0.0, task_available=500000,
        processed_edge_task=500000, processed_local_task=0,
        semantic_k=10, battery_frac=1.0)
    assert direct["delay_reward"] == 0.0
    queue_env.reset(seed=37)
    _, _, _, _, queue_infos = queue_env.step(actions)
    queue_step = next(iter(queue_infos.values()))
    queue_expected = -0.5 * queue_step["step_task_time_cost_s"] / (25 * 10.0)
    assert abs(queue_step["delay_reward"] - queue_expected) < 1e-8
    assert queue_step["backlog_penalty"] == 0.0
    return {"fast_delay_reward": fast_info["delay_reward"],
            "slow_delay_reward": slow_info["delay_reward"],
            "arrival_guard_penalty": expected,
            "backlog_penalty": dense_expected, "log_task_feature": float(log_feature)}


if __name__ == "__main__":
    results = {"env": check_env(), "task_delay": check_task_delay_accounting(),
               "policy": check_policy_prior(), "team_reward": check_team_reward(),
               "jammer": check_jammer_prior(),
               "signed_ssr": check_signed_jammer_ssr_reward(),
               "eve_residual": check_eve_residual(),
               "eve_gain": check_eve_gain(),
               "workload_guard": check_workload_guard(),
               "two_rate_reward": check_two_rate_reward(),
               "ssr_delay_guard": check_ssr_delay_arrival_guard()}
    print("INVARIANTS_PASS", results)

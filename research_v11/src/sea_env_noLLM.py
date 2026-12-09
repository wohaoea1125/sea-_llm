import math
from collections import deque
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

# 优先从本文件所在目录查找 ss_k_SNR.csv，避免因工作目录不同导致找不到
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_CSV_CANDIDATES = [
    os.path.join(_MODULE_DIR, "ss_k_SNR.csv"),
    "ss_k_SNR.csv",
]
_DF_SEMANTIC_SIMILARITY = None
for _csv_path in _CSV_CANDIDATES:
    try:
        _DF_SEMANTIC_SIMILARITY = pd.read_csv(_csv_path, header=None)
        print(f"[INFO] Loaded semantic similarity table from {_csv_path}")
        break
    except FileNotFoundError:
        continue

if _DF_SEMANTIC_SIMILARITY is None:
    print("[WARNING] ss_k_SNR.csv not found; using dummy semantic table.")
    # 固定 seed 生成 dummy table，保证不同运行之间可复现
    _rng = np.random.RandomState(42)
    _DF_SEMANTIC_SIMILARITY = pd.DataFrame(_rng.rand(21, 10))
    _DF_SEMANTIC_SIMILARITY.iloc[0] = np.linspace(-10, 30, 10)

DF_SEMANTIC_SIMILARITY = _DF_SEMANTIC_SIMILARITY

def semantic_similarity(k, SNR_linear):
    snr_db = 10.0 * np.log10(max(float(SNR_linear), 1e-12))
    df = DF_SEMANTIC_SIMILARITY
    xs = df.iloc[0, :].astype(float)
    k = int(np.clip(k, 1, len(df) - 1))
    if snr_db <= float(xs.iloc[0]):
        return float(df.iloc[k, 0])
    if snr_db >= float(xs.iloc[-1]):
        return float(df.iloc[k, -1])
    idx = int(np.searchsorted(xs.to_numpy(), snr_db, side="right"))
    x1, x2 = float(xs.iloc[idx - 1]), float(xs.iloc[idx])
    y1, y2 = float(df.iloc[k, idx - 1]), float(df.iloc[k, idx])
    return float(y1 + (y2 - y1) * (snr_db - x1) / max(x2 - x1, 1e-12))

C0 = 3e8
PI = np.pi

def fresnel_coeff(theta_inc, epsilon_r=80.0):
    sin_t = np.sin(theta_inc) / np.sqrt(epsilon_r)
    cos_t = np.sqrt(max(0.0, 1.0 - sin_t ** 2))
    cos_i = np.cos(theta_inc)
    return (cos_i - np.sqrt(epsilon_r) * cos_t) / (cos_i + np.sqrt(epsilon_r) * cos_t)

def two_ray_gain(tx_pos_xyz, rx_pos_xyz, freq_hz, epsilon_r=80.0):
    tx_h, rx_h = float(tx_pos_xyz[2]), float(rx_pos_xyz[2])
    lamb = C0 / float(freq_hz)
    v1 = np.array([rx_pos_xyz[0]-tx_pos_xyz[0], rx_pos_xyz[1]-tx_pos_xyz[1], rx_h-tx_h], dtype=float)
    v2 = np.array([rx_pos_xyz[0]-tx_pos_xyz[0], rx_pos_xyz[1]-tx_pos_xyz[1], rx_h+tx_h], dtype=float)
    d1, d2 = max(float(np.linalg.norm(v1)), 0.1), max(float(np.linalg.norm(v2)), 0.1)
    theta_inc = np.arccos(np.clip((tx_h + rx_h) / d2, -1.0, 1.0))
    gamma = fresnel_coeff(theta_inc, epsilon_r)
    return lamb / (4 * PI) * (np.exp(-1j * 2 * PI * d1 / lamb) / d1 +
                              gamma * np.exp(-1j * 2 * PI * d2 / lamb) / d2)

def rician_fading(rng, K):
    phi0 = rng.uniform(0.0, 2.0 * PI)
    los = np.sqrt(K / (K + 1.0)) * np.exp(1j * phi0)
    nlos = np.sqrt(1.0 / (K + 1.0)) * (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
    return los + nlos

class SimpleA2GLoSNLoSChannel:
    def __init__(self, rng, freq_hz, p_los=0.8, eta_los_db=1.0, eta_nlos_db=20.0,
                 sigma_los_db=2.0, sigma_nlos_db=6.0, K_los=10.0):
        self.rng = rng
        self.freq_hz = float(freq_hz)
        self.p_los = float(p_los)
        self.eta_los_db = float(eta_los_db)
        self.eta_nlos_db = float(eta_nlos_db)
        self.sigma_los_db = float(sigma_los_db)
        self.sigma_nlos_db = float(sigma_nlos_db)
        self.K_los = float(K_los)

    def _fspl_db(self, d3d):
        d3d = max(float(d3d), 1.0)
        return 20.0 * np.log10(d3d) + 20.0 * np.log10(self.freq_hz) - 147.55

    def _small_fading(self, is_los):
        if is_los:
            K = self.K_los
            phi0 = self.rng.uniform(0.0, 2.0 * PI)
            los = np.sqrt(K / (K + 1.0)) * np.exp(1j * phi0)
            scat = np.sqrt(1.0 / (K + 1.0)) * (self.rng.normal() + 1j * self.rng.normal()) / np.sqrt(2.0)
            return los + scat
        return (self.rng.normal() + 1j * self.rng.normal()) / np.sqrt(2.0)

    def sample_channel(self, tx_xyz, rx_xyz, force_blocked=None):
        tx, rx = np.array(tx_xyz, dtype=float), np.array(rx_xyz, dtype=float)
        d3d = max(float(np.linalg.norm(tx - rx)), 1.0)
        is_los = (self.rng.random() < self.p_los) if force_blocked is None else (not bool(force_blocked))
        fspl_db = self._fspl_db(d3d)
        if is_los:
            pl_db = fspl_db + self.eta_los_db + self.rng.normal(0.0, self.sigma_los_db)
        else:
            pl_db = fspl_db + self.eta_nlos_db + self.rng.normal(0.0, self.sigma_nlos_db)
        gain_linear = 10.0 ** (-pl_db / 10.0)
        return np.sqrt(gain_linear) * self._small_fading(is_los), int(is_los), float(self.p_los), float(pl_db)

class GroundChannel:
    def __init__(self, rng, shadowing_sigma_db=1.0):
        self.rng = rng
        self.alpha = 1.7
        self.K_U = 31.3
        self.A_U = 68.8
        self.shadowing_sigma_db = float(shadowing_sigma_db)
        self.transmit_gain = 10.0 ** (25.0 / 10.0)
        self.receive_gain = 10.0 ** (5.0 / 10.0)

    def sample_shadowing_db(self):
        return float(self.rng.normal(0.0, self.shadowing_sigma_db))

    def sample_small_fading(self):
        B = math.sqrt(self.K_U / (1.0 + self.K_U)) + math.sqrt(1.0 / (1.0 + self.K_U)) * float(self.rng.normal())
        phi = float(self.rng.uniform(0.0, 2.0 * PI))
        return complex(B, 0.0) * np.exp(1j * phi)

    def get_gain(self, user_pos_xyz, uav_pos_xyz, shadowing_db, small_fading):
        d = max(float(np.linalg.norm(np.array(user_pos_xyz, dtype=float) - np.array(uav_pos_xyz, dtype=float))), 1.0)
        pl_db = self.A_U + 10.0 * self.alpha * math.log10(d) + float(shadowing_db)
        h_abs = math.sqrt(self.receive_gain * self.transmit_gain * 10.0 ** (-pl_db / 10.0))
        return complex(h_abs, 0.0) * complex(small_fading)

class UniformPriorPlanner:
    def __init__(self, num_users):
        self.num_users = int(num_users)
        self.call_count = 0
        self.success_count = 0
        self.fail_count = 0

    def generate_joint_plan(self, env_state, num_uavs, max_retries=3):
        self.call_count += 1
        self.success_count += 1
        return {
            "uav_priors": {f"uav_{i}": np.ones(self.num_users, dtype=np.float32) / self.num_users for i in range(num_uavs)},
            "jammer_plan": {"theta": 0.0, "distance": 0.0, "power_level": 0},
            "eve_plan": {"theta": 0.0, "distance": 0.0},
        }

class MultiUAVEnv(gym.Env):
    def __init__(self, num_uavs=6, num_users=20, map_size=500, max_steps=40,
                 use_local_llm=False, bandwidth_per_uav_mhz=1.0,
                 p_uplink_w=1.0, p_jammer_max_w=1.0, noise_power_w=1e-13,
                 coastline_y_ratio=0.5, freq_hz=2.4e9, k_factor=31.3,
                 epsilon_r=80.0, ground_shadowing_sigma_db=1.0,
                 v_adv=1.0, enable_adversary=True, seed=None,
                 reward_weights=None,
                 offload_range_min=None, offload_range_max=None,
                 k_range_min=None, k_range_max=None,
                 eve_zone_mode="coastal_land",
                 eve_jam_gain_db=0.0):
        super().__init__()
        print("=" * 65)
        print("[INFO] MultiUAVEnv No-LLM v9-stable")
        print(f"    UAVs={num_uavs}, Users={num_users}, Map={map_size}x{map_size}m, Steps={max_steps}")
        print(f"    Adversary={'ON' if enable_adversary else 'OFF'}, JammerMax={p_jammer_max_w}W, BW={bandwidth_per_uav_mhz}MHz/UAV")
        print("=" * 65)

        self.base_seed = None if seed is None else int(seed)
        self.rng = np.random.default_rng(self.base_seed)
        self.N, self.M = int(num_uavs), int(num_users)
        self.ground_length = self.ground_width = float(map_size)
        self.height = 100.0
        self.T = int(max_steps)
        self.B_uav = float(bandwidth_per_uav_mhz) * 1e6
        self.B = self.B_uav * self.N
        self.p_uplink = float(p_uplink_w)
        self.p_jammer_max = float(p_jammer_max_w)
        self.noise_power = float(noise_power_w)
        self.f_ue, self.f_uav = 1.0e9, 2.5e9
        self.r, self.s = 1e-27, 1000
        self.delta_t, self.flight_speed, self.t_fly = 1.0, 15.0, 1.0
        self.v_ue, self.v_adv = 1.0, float(v_adv)
        self.m_uav, self.e_battery_uav_initial = 8.5, 80000.0
        self.ave_semantic_info = 15
        self.semantic_entropy_sut = 4.0
        self.avg_sentence_len = 1.0
        self.eavesdrop_indicator = 1.0
        self.eve_jam_residual_factor = 1.0
        self.PER_STEP_TASK_MIN, self.PER_STEP_TASK_MAX = 0.1e6, 0.3e6
        # Backlog is cumulative because new tasks arrive every slot. Normalize
        # observations by the maximum backlog that can accumulate in one
        # episode, rather than by a single-slot arrival. This keeps the task
        # feature in [0, 1] for the configured horizon.
        self.task_obs_ref = max(self.PER_STEP_TASK_MAX * self.T, self.PER_STEP_TASK_MAX)
        self.coastline_y = float(coastline_y_ratio) * self.ground_length
        self.eve_zone_mode = str(eve_zone_mode)
        if self.eve_zone_mode not in {"coastal_land", "sea", "far_land"}:
            raise ValueError("eve_zone_mode must be coastal_land, sea, or far_land")
        self.eve_jam_gain_db = float(eve_jam_gain_db)
        self.eve_jam_gain_linear = 10.0 ** (self.eve_jam_gain_db / 10.0)
        self.user_region = np.zeros(self.M, dtype=np.int64)
        self.eve_rx_gain_db = -20.0
        self.eve_rx_gain_linear = 10.0 ** (self.eve_rx_gain_db / 10.0)

        self.freq_hz, self.k_factor, self.epsilon_r = float(freq_hz), float(k_factor), float(epsilon_r)
        self.ground_channel = GroundChannel(self.rng, shadowing_sigma_db=ground_shadowing_sigma_db)
        self.land_a2g_channel = SimpleA2GLoSNLoSChannel(self.rng, freq_hz=self.freq_hz)
        self.enable_adversary = bool(enable_adversary)
        self.step_counter = 0

        # L-1 (stage-2b): explicit action-range mapping.
        # The policy outputs are tanh-squashed into [-1, 1]; the legacy mapping
        # offload = sigmoid(a) and k = 7 + 13*sigmoid(a) therefore hard-caps the
        # reachable set at offload in [0.269, 0.731] and k in [10.5, 16.5],
        # regardless of what the policy wants. When the ranges below are set we
        # instead map a in [-1, 1] linearly onto the full intended interval.
        # Leaving them as None keeps the legacy behaviour bit-exactly, so older
        # runs remain reproducible.
        self.offload_range_min = None if offload_range_min is None else float(offload_range_min)
        self.offload_range_max = None if offload_range_max is None else float(offload_range_max)
        self.k_range_min = None if k_range_min is None else int(k_range_min)
        self.k_range_max = None if k_range_max is None else int(k_range_max)
        self._use_legacy_action_range = not (
            self.offload_range_min is not None and self.offload_range_max is not None
            and self.offload_range_max > self.offload_range_min
            and self.k_range_min is not None and self.k_range_max is not None
            and self.k_range_max > self.k_range_min
        )
        if not self._use_legacy_action_range:
            print(f"    [ACTION-RANGE] offload in [{self.offload_range_min}, {self.offload_range_max}], "
                  f"k in [{self.k_range_min}, {self.k_range_max}] (linear map, legacy sigmoid disabled)")
        else:
            print("    [ACTION-RANGE] legacy sigmoid mapping "
                  "(offload in [0.269, 0.731], k in [10.5, 16.5])")

        self.debug_link = True
        self.debug_print_every = 40
        self._reset_link_debug_stats()

        self.llm_joint_planner = UniformPriorPlanner(num_users=self.M)
        self.prior_update_interval = 20
        self.llm_priors = {}

        self.jammer_power_levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64) * self.p_jammer_max
        self.jammer_macro_plan = {"theta": 0.0, "distance": 0.0, "power_level": 0}
        self.eve_macro_plan = {"theta": 0.0, "distance": 0.0}
        self.num_channels = self.N
        self.jammed_channel = 0
        self.jammer_exec_action = {"angle": 0.0, "move_distance": 0.0, "power": 0.0,
                                   "distance_ratio": 0.0, "power_ratio": 0.0, "target_channel": 0}
        self.p_jammer_t = 0.0
        self.jammer_min_power = 0.08

        # ======================================================================
        # v17-final UAV reward alignment parameters
        # Keep v15's successful processed/offload direction, only fix the
        # per-link SSR scale that made security_reward stay negative.
        # Target order:
        #   1) absolute processed task / throughput
        #   2) similarity floor, not similarity maximization
        #   3) SSR/security once semantic quality is acceptable
        #   4) delay cannot be improved by processing less work
        # ======================================================================
        self.uav_q_ref_bits = 0.90e6
        self.uav_q_min_bits = 0.30e6
        self.uav_ssr_ref_msuts_per_s = 0.22
        self.uav_ssr_min_msuts_per_s = 0.06
        self.uav_delay_target_s = 0.50

        # Similarity remains a guard. k is still hard-limited in step() to [7, 20].
        self.uav_similarity_target = 0.93
        self.uav_similarity_floor = 0.91
        self.uav_k_min_soft = 7.0
        self.uav_similarity_gap_free = 0.025
        self.uav_processed_deficit_floor = 1.00
        self.uav_completion_target = 0.85

        # Small edge/offload guard from v15: prevents returning to local-only.
        self.uav_edge_ref_bits = 0.45e6
        self.uav_local_ref_bits = 0.48e6

        # ======================================================================
        # v17/v18 jammer reward alignment.  Chapter 4, Eq. (4-27), contains the
        # signed term w4 * (R_sec^(0) - R_sec).  A positive-only approximation
        # lets the jammer harm Eve more than Bob and accidentally raise SSR with
        # no penalty.  The signed weight defaults to 0 for backward compatibility
        # and is enabled explicitly by the v18 calibration protocol.
        # ======================================================================
        self.jammer_power_high_threshold = 0.90
        self.jammer_reward_w_high_power = 0.03
        self.jammer_reward_w_power_cost = 0.005
        self.jammer_reward_mode = "legacy_v17"
        self.jammer_phi_b_ref_msuts = 0.80
        self.jammer_reward_w_signed_ssr = 0.0
        self.jammer_reward_disable_ssr = 0.0
        self.jammer_target_phi_b_delta_ref_msuts = 0.25
        self.jammer_system_phi_b_delta_ref_msuts = 0.80
        self.jammer_ssr_delta_ref_msuts = 0.80
        self.jammer_loss_ref_db = 10.0

        # UAV reward weights (v17-final defaults). These may be overridden via reward_weights.
        self.W_PROCESSED = 6.0
        self.W_ABS_PROCESSED_DEFICIT = 6.0
        self.W_EDGE = 1.35
        self.W_COMPLETION = 1.0
        self.W_COMPLETION_DEFICIT = 1.5
        self.W_FAKE_DELAY = 5.0
        self.W_SEM_RATE = 0.05
        self.W_SEMANTIC = 0.8
        self.W_SECURITY = 1.70
        self.W_SECURITY_LOW = 0.30
        self.W_DELAY = 1.40
        self.W_LOCAL_DELAY_BALANCE = 0.80
        self.W_LOW_PROCESS = 2.0
        self.W_SEMANTIC_FLOOR = 2.0
        self.W_SIM_GAP = 1.5
        self.W_K_LOW = 0.20
        # v3.1 semantic-floor shaping (see _calculate_reward). 0.0 = legacy hinge.
        self.uav_sim_floor_tau = 0.0
        self.uav_sim_floor_span = 0.0

        self._REWARD_WEIGHT_NAMES = [
            "jammer_reward_w_high_power", "jammer_reward_w_power_cost",
            "jammer_reward_w_signed_ssr",
            "jammer_reward_mode", "jammer_phi_b_ref_msuts",
            "jammer_reward_disable_ssr",
            # Chapter 4 Eq. (4-12): rho in [0,1] is the residual (un-suppressed)
            # fraction of jammer power seen at Eve.  rho=1.0 means Eve performs no
            # interference rejection; rho=0 means perfect suppression.  This is a
            # scene parameter, not a reward weight, but it is routed through the
            # same dict so it can be scanned without touching the env signature.
            "eve_jam_residual_factor",
            # Eve's receiver gain in dB.  Also a scene knob, not a reward weight,
            # routed through the same dict for the same reason.  Measured on the
            # R4 link log: SINR_Bob p50 = 43.7 dB, SINR_Eve p50 = 24.1 dB, and
            # chi(k=9) saturates at 5 dB, so both endpoints sit deep on the
            # saturation plateau and the clean-link secrecy gap is exactly 0.
            # Lowering this value moves Eve down the chi knee and restores a
            # non-degenerate secrecy margin.
            "eve_rx_gain_db",
            "W_PROCESSED", "W_ABS_PROCESSED_DEFICIT", "W_EDGE", "W_COMPLETION",
            "W_COMPLETION_DEFICIT", "W_FAKE_DELAY", "W_SEM_RATE", "W_SEMANTIC",
            "W_SECURITY", "W_SECURITY_LOW", "W_DELAY", "W_LOCAL_DELAY_BALANCE",
            "W_LOW_PROCESS", "W_SEMANTIC_FLOOR", "W_SIM_GAP", "W_K_LOW",
            "REWARD_VERSION",
            # stage-3 (REWARD_VERSION 3) knobs
            "W_K_HIGH", "W_UID_REPEAT", "uav_k_soft_high", "uav_ssr_base_msuts_per_s",
            # v3.1 semantic-floor shaping (0.0 / 0.0 keeps the legacy hinge)
            "uav_sim_floor_tau", "uav_sim_floor_span",
            # ---- REWARD_VERSION 4: three-objective weighted sum ----
            # objective weights (SSR / throughput / delay), deliberately equal
            # because each objective is already divided by its own reference.
            "W_V4_SSR", "W_V4_THR", "W_V4_DLY",
            # v18: the throughput normaliser.  0.90e6 was calibrated against the
            # random-scheduler operating point (proc ~ 1.10 Mb), which caps
            # s_thr = clip(proc/Q_REF, 0, 2) at 2.45 Mb -- just above the single
            # step compute ceiling 2.34 Mb, so the clip never binds.  Exposing it
            # lets the throughput term be rescaled without touching W_V4_THR.
            "uav_q_ref_bits",
            # v18 diagnostic: 0 = policy decides the UE (default), 1 = largest
            # backlog first, 2 = longest unserved first.  Measures the scheduling
            # ceiling without touching any historical run.
            "uav_force_rule_ue",
            # v18 oracle-prior distillation: instead of hard-overriding the UE
            # head, publish a backlog-shaped 4x25 prior into self.llm_priors so the
            # existing KL(prior || actor) channel distils the rule into the actor.
            #   1 = softmax over backlog, temperature = uav_rule_prior_sharp
            # Default 0 leaves llm_priors at uniform, i.e. no distillation.
            "uav_rule_prior_mode", "uav_rule_prior_sharp",
            # constraint weights: semantic floor, battery reserve, k cap
            "W_V4_SIM", "W_V4_BATT", "W_V4_K",
            # v20 objective: flight energy per slot, normalised by the physical
            # maximum 0.5*m*v_max^2.  Default 0.0 = off, every earlier run
            # bit-identical.  Set uav_v4_eflight_ref_j to override the reference.
            "W_V4_EFLIGHT", "uav_v4_eflight_ref_j",
            "W_V4_LOW_PROC", "uav_v4_min_processed_bits",
            # v19 diagnostic knob: the "unique UE" diversity bonus used to be a
            # hard-coded 0.3 per agent-step.  It is a constant in practice -- the
            # 25-way head picks a distinct UE on almost every step -- so it
            # contributes 37 % of the reward magnitude while carrying no
            # gradient information (measured on v40: +0.3000 from episode 1 to
            # 2000, zero variance).  Default 0.3 reproduces every earlier run
            # bit-for-bit; set 0.0 to remove the dead weight.
            "uav_diversity_w",
            "W_V4_SYSTEM_DEFICIT", "uav_v4_system_target_bits",
            "uav_two_rate_mode", "uav_ssr_delay_rate_mode",
            "W_V4_TEAM_RATE", "uav_v4_team_rate_ref_bps",
            "W_V4_ARRIVAL_GUARD", "uav_v4_arrival_guard_ratio",
            "W_V4_BACKLOG", "uav_v4_backlog_ref_bits",
            "uav_task_obs_log_scale_bits",
            "uav_v4_secure_work_mode",
            "uav_queue_delay_reward_mode", "uav_queue_delay_ref_s",
            # normalisation references
            "uav_v4_ssr_ref_msuts", "uav_v4_delay_ref_s",
            "uav_v4_batt_reserve_frac", "uav_v4_sim_floor", "uav_v4_k_soft_high",
            # v4.1 diagnostic knob: override the semantic-floor hinge span while
            # keeping the per-step excess slope fixed. Default 0.0 reproduces
            # (uav_similarity_target - uav_v4_sim_floor) bit-for-bit, so every
            # existing run is unaffected unless this is set explicitly.
            "uav_v4_sim_span",
            # v9 delta (REWARD_VERSION 4 only): delay demoted from objective to a
            # non-saturating SLA constraint. W_V9_TAU = 0.0 keeps v4.1 bit-for-bit.
            # Keep W_V9_TAU above (dQ/dtau)/uav_q_ref_bits (measured 2.81 /s) or
            # the agent is paid to slow down; 3.5 leaves a 25% margin.
            "W_V9_TAU", "uav_v9_tau_sla_s", "uav_v9_tau_cap",
            # v10: throughput counted only when the link meets the deadline
            "W_V10_GP", "uav_v10_gp_deadline_s", "uav_v10_gp_sigma_s",
            "uav_v10_gp_ref_bits", "W_V4_ON_TIME", "uav_v4_on_time_min",
            "uav_v4_on_time_deadline_s", "uav_v4_on_time_sigma_s",
            "uav_v4_on_time_weight",
            # ---- v13: single-objective on-time goodput ----
            # Replaces `processed_task * gate(mean link delay)` with
            # `sum(batch_bits * gate(task sojourn))`.  The multiplicative form
            # was measured to be gameable: across a 500-episode arm the gated
            # throughput term correlates -0.826 with real throughput and -0.927
            # with link delay, so a 70 % gate gain bought a 15 % volume loss.
            # The gate also only saw link service time (0.37 s) and never the
            # queue (sojourn 10.6 s), so abandoning tasks was free.
            # W_V13_GPUT == 0.0 (default) leaves every earlier run bit-identical.
            "W_V13_GPUT", "uav_v13_deadline_s", "uav_v13_sigma_s",
            "uav_v13_ref_bits",
            # v13 constraint: cumulative completion must stay above target.
            # The goodput alone is an absolute level, so the cheapest way to
            # raise it is to serve only the freshest task on each link and let
            # the backlog rot -- measured: 400 episodes, reward +11.9 %, real
            # throughput -37.6 %, completion 0.886 -> 0.552.  A hinge on the
            # cumulative completion fraction makes that trade infeasible while
            # costing nothing once the target is met.
            "W_V13_COMP", "uav_v13_comp_target",
            # ---- v11: reshape the objective/constraint curves (v4 branch) ----
            # Fixes three measured defects of the v10 reward (see lab_v11/AUDIT):
            #   (1) SSR clip(x/0.30,0,2) leaves 22.4 % of links pinned at the ceiling
            #       with exactly zero gradient                 -> soft clip 2x/(1+x)
            #   (2) sim penalty 6*clip((0.91-chi)/0.02,0,1) is bang-bang: 90 % zeros
            #       and 7.5 % full -6 hits (8.7x the throughput term)  -> 1.5/0.09 band
            #   (3) k penalty plus the two above eat 56.5 % of the positive terms
            #                                                          -> 0.45 -> 0.30
            # W_V11 == 0.0 (default) reproduces v10 bit-for-bit.
            "W_V11", "uav_v11_sim_w", "uav_v11_sim_span", "uav_v11_k_w",
            # Lower bound on the semantic-k target. The v11 k penalty is
            # one-sided (max(0, k - k_soft_high)), so it is exactly zero for any
            # k below k_soft_high -- turning k_w on does nothing when the policy
            # sits at k ~ 10-12.  These two knobs add the missing side:
            #   -k_lo_w * max(0, k_lo - k)
            # uav_v11_k_lo_w == 0.0 (default) keeps the reward bit-identical.
            "uav_v11_k_lo_w", "uav_v11_k_lo",
            # if 1, the battery is charged even when the step is skipped
            # (duplicate UE / task too small), so "do nothing" is no longer free.
            "uav_v4_charge_on_skip",
            # ---- REWARD_VERSION 5: saturating objectives, calibrated c ----
            # objective weights. Set a weight to 0 to switch that objective off,
            # so the same branch covers both the 2-objective (SSR + deadline
            # goodput) and the 3-objective (SSR + Q + tau) formulations.
            "W_V5_SSR", "W_V5_Q", "W_V5_DLY", "W_V5_GP",
            # constraint weights
            "W_V5_SIM", "W_V5_K", "W_V5_BATT",
            # saturating half-points, i.e. s = x/(x+c) reaches 0.5 at x = c
            "uav_v5_ssr_c_msuts", "uav_v5_q_c_bits", "uav_v5_tau_c_s",
            # deadline goodput: gp = Q * sigmoid((D - tau)/sigma)
            "uav_v5_gp_deadline_s", "uav_v5_gp_sigma_s", "uav_v5_gp_c_bits",
            # constraint geometry
            "uav_v5_sim_floor", "uav_v5_sim_span",
            "uav_v5_k_soft_high", "uav_v5_k_span", "uav_v5_batt_reserve_frac",
            "uav_v5_charge_on_skip",
            # ---- REWARD_VERSION 6: fixed reference values from the model ----
            # Normalisation follows the paper's own model rather than empirical
            # quantiles:
            #   SSR : R_ref = B*I/(K_min*Lbar)              [analytical ceiling]
            #   Q   : S_ref = queue cap / typical served size
            #   tau : tau_ref = Delta t                     [one slot]
            # and s = x / x_ref, no clip (values above 1 are legitimate).
            "W_V6_SSR", "W_V6_Q", "W_V6_DLY", "W_V6_GP",
            "W_V6_SIM", "W_V6_K", "W_V6_BATT",
            "uav_v6_ssr_ref_msuts", "uav_v6_q_ref_bits", "uav_v6_tau_ref_s",
            "uav_v6_ssr_clip_max", "uav_v6_q_clip_max",
            # optional deadline-goodput objective (structural ablation)
            "uav_v6_gp_deadline_s", "uav_v6_gp_sigma_s", "uav_v6_gp_ref_bits",
            "uav_v6_sim_floor", "uav_v6_sim_span",
            "uav_v6_k_soft_high", "uav_v6_k_span", "uav_v6_batt_reserve_frac",
            "uav_v6_charge_on_skip",
            # ---- v8: latency demoted from objective to upper-bound constraint ----
            # Motivation: measured over 9 checkpoints, Q ~ R_eff*tau with
            # R_eff = 2.585 +- 0.021 Mb/s (spread 2.7%, per-episode corr 0.9961).
            # Q and tau are therefore the same quantity on two scales, and any
            # weighted sum of them has dR/dtau driven by (R_eff/Q_ref - 1/tau_ref),
            # which is positive for every reference pair we tried -> "slower scores
            # higher", and a policy can farm the latency bonus by doing less work.
            # Demoting tau to a hinge constraint removes that loophole: below
            # tau_max the latency term has exactly zero gradient, so doing less
            # work only loses Q reward.
            "W_V8_TAU", "uav_v8_tau_max_s", "uav_v8_tau_span_s",
        ]
        # Always run the initialiser: it is what defines possible_agents, action_dim
        # and the action spaces.  Guarding it on `reward_weights is not None` meant
        # that any caller who did not pass a weight dict got an object that crashed
        # on the very first reset() -- a fragility with no upside.
        self._apply_reward_weights(reward_weights or {})

    def _eve_bounds(self):
        """Return Eve's configured x/y sampling and motion bounds."""
        x0, x1 = 0.2 * self.ground_width, 0.8 * self.ground_width
        if self.eve_zone_mode == "sea":
            y0, y1 = self.coastline_y, self.ground_length
        elif self.eve_zone_mode == "far_land":
            y0, y1 = 0.0, max(0.0, self.coastline_y - 100.0)
        else:
            y0, y1 = max(0.0, self.coastline_y - 50.0), self.coastline_y
        return x0, x1, y0, y1

    def _apply_reward_weights(self, reward_weights):
        """Apply externally supplied reward weights while keeping defaults for unknown keys."""
        allowed = set(self._REWARD_WEIGHT_NAMES)
        for key, value in reward_weights.items():
            if key in allowed:
                setattr(self, key, str(value) if key == "jammer_reward_mode" else float(value))
            else:
                print(f"[WARN] MultiUAVEnv: unknown reward weight '{key}' ignored")

        # Recompute the linear form after possible overrides so that a scan which
        # only changes eve_rx_gain_db actually takes effect.  Idempotent when the
        # default (-20 dB) is kept, so historical runs stay bit-identical.
        self.eve_rx_gain_linear = 10.0 ** (self.eve_rx_gain_db / 10.0)

        self.possible_agents = [f"uav_{i}" for i in range(self.N)]
        self.agents = self.possible_agents.copy()
        self.action_dim = 5
        self.action_spaces = {a: spaces.Box(-1.0, 1.0, shape=(self.action_dim,), dtype=np.float32) for a in self.agents}
        self.state_dim = 2*self.N + self.N + 2*self.M + self.M + self.M + 2 + 2 + 1 + self.N
        self.observation_spaces = {a: spaces.Box(-np.inf, np.inf, shape=(self.state_dim,), dtype=np.float32) for a in self.agents}
        self.reset()
        print("  [OK] environment initialized.\n")

    @staticmethod
    def _safe_db10(x, floor=1e-30):
        return float(10.0 * np.log10(max(float(x), floor)))

    def _to_xyz_user(self, xy, user_region):
        return np.array([xy[0], xy[1], 15.0 if int(user_region) == 0 else 5.0], dtype=np.float64)

    def _to_xyz_uav(self, xy):
        return np.array([xy[0], xy[1], self.height], dtype=np.float64)

    def _to_xyz_ground_node(self, xy):
        return np.array([xy[0], xy[1], 15.0], dtype=np.float64)

    def _update_policy_priors(self):
        uniform = np.ones(self.M, dtype=np.float32) / self.M
        for a in self.possible_agents:
            self.llm_priors[a] = uniform.copy()
        self.jammer_macro_plan = {"theta": 0.0, "distance": 0.0, "power_level": 0}
        self.eve_macro_plan = {"theta": 0.0, "distance": 0.0}

    def _generate_new_tasks(self):
        arrivals = self.rng.uniform(self.PER_STEP_TASK_MIN, self.PER_STEP_TASK_MAX, size=self.M)
        self.task_list += arrivals
        self._last_arrival_bits = float(np.sum(arrivals))
        birth_s = self.step_counter * self.delta_t
        for uid, bits in enumerate(arrivals):
            # Third field keeps the batch's original size: the v13 goodput term
            # credits a completed task with everything it carried, and a batch
            # can be served across several slots before it retires.
            self._task_batches[uid].append([birth_s, float(bits), float(bits)])

    def _record_task_service(self, uid, served_bits, completion_time_s):
        """Consume one user's FIFO task batches; return completed-task statistics.

        All bits served by one UAV in a slot are assigned that link's measured
        completion time. This is a conservative slot-level completion estimate
        because the simulator does not track within-slot bit ordering.
        """
        remaining = max(float(served_bits), 0.0)
        completed, delay_sum = 0, 0.0
        queue = self._task_batches[uid]
        while remaining > 1e-6 and queue:
            entry = queue[0]
            birth_s, batch_bits = entry[0], entry[1]
            orig_bits = float(entry[2]) if len(entry) > 2 else float(batch_bits)
            used = min(remaining, batch_bits)
            batch_bits -= used
            remaining -= used
            if batch_bits <= 1e-6:
                queue.popleft()
                completed += 1
                sojourn_s = max(0.0, completion_time_s - birth_s)
                delay_sum += sojourn_s
                # Diagnostic only: keeps the full sojourn distribution so a
                # deadline can be calibrated to the real operating range instead
                # of guessed (the previous 0.3 s gate sat in dead saturation at a
                # measured 5-9 s median).  No RNG, no reward, no action change.
                sojourns = getattr(self, "_completed_sojourns", None)
                if sojourns is not None:
                    sojourns.append(sojourn_s)
                # v13 goodput: credit the whole task, weighted by how clearly it
                # met the end-to-end deadline.  Nothing is credited until the
                # task actually retires, so leaving work in the queue scores zero
                # instead of buying a shorter link delay.
                acc = getattr(self, "_step_on_time_bits", None)
                if acc is not None:
                    deadline_s = float(getattr(self, "uav_v13_deadline_s", 4.0))
                    sigma_s = max(float(getattr(self, "uav_v13_sigma_s", 0.8)), 1e-6)
                    gate = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, (sojourn_s - deadline_s) / sigma_s))))
                    owner = getattr(self, "_serving_agent_by_uid", {}).get(uid)
                    if owner is not None:
                        acc[owner] = float(acc.get(owner, 0.0)) + gate * orig_bits
            else:
                queue[0][1] = batch_bits
        if remaining > 1e-3:
            raise RuntimeError("served task bits exceeded FIFO queue")
        return completed, delay_sum

    def _get_obs(self):
        task_log_scale = float(getattr(self, "uav_task_obs_log_scale_bits", 0.0))
        if task_log_scale > 0.0:
            # Keep the same [0, 1] range while resolving differences among
            # ordinary queues (about 1-2 Mb/user in the current scene).
            task_obs = np.log1p(self.task_list / task_log_scale) / np.log1p(
                self.task_obs_ref / task_log_scale)
            task_obs = np.clip(task_obs, 0.0, 1.0)
        else:
            task_obs = np.clip(self.task_list / max(self.task_obs_ref, 1e-9), 0.0, 1.0)
        base_obs = np.concatenate([
            self.uav_positions.flatten() / self.ground_width,
            self.uav_batteries / self.e_battery_uav_initial,
            self.loc_ue_list.flatten() / self.ground_width,
            task_obs,
            self.block_flag_list.astype(np.float32),
            (self.loc_jammer / self.ground_width).astype(np.float32),
            (self.loc_eve / self.ground_width).astype(np.float32),
            np.array([self.p_jammer_t / max(self.p_jammer_max, 1e-9)], dtype=np.float32),
        ]).astype(np.float32)
        obs = {}
        for a in self.agents:
            agent_id = np.zeros(self.N, dtype=np.float32)
            agent_id[self.possible_agents.index(a)] = 1.0
            obs[a] = np.concatenate([base_obs, agent_id]).astype(np.float32)
        return obs

    def get_jammer_state(self):
        return np.concatenate([
            self.uav_positions.flatten() / self.ground_width,
            self.uav_batteries / self.e_battery_uav_initial,
            self.loc_ue_list.flatten() / self.ground_width,
            np.clip(self.task_list / max(self.task_obs_ref, 1e-9), 0.0, 1.0),
            self.block_flag_list.astype(np.float32),
            self.user_region.astype(np.float32),
            (self.loc_jammer / self.ground_width).astype(np.float32),
            (self.loc_eve / self.ground_width).astype(np.float32),
            np.array([self.p_jammer_t / max(self.p_jammer_max, 1e-9)], dtype=np.float32),
        ]).astype(np.float32)

    def get_jammer_state_dim(self):
        return 2*self.N + self.N + 2*self.M + self.M + self.M + self.M + 2 + 2 + 1

    def get_jammer_macro_plan(self):
        t = float(self.jammer_macro_plan.get("theta", 0.0))
        d = float(self.jammer_macro_plan.get("distance", 0.0))
        pl = int(np.clip(int(self.jammer_macro_plan.get("power_level", 0)), 0, len(self.jammer_power_levels)-1))
        dr = float(np.clip(d / max(self.v_adv*self.delta_t, 1e-9), 0.0, 1.0))
        pr = float(np.clip(self.jammer_power_levels[pl] / max(self.p_jammer_max, 1e-9), 0.0, 1.0))
        return {"theta": t, "distance": dr, "power": pr}

    def set_current_episode(self, episode):
        """Compatibility hook; no-op for the no-LLM environment."""
        pass

    def set_jammer_exec_action(self, ad):
        if ad is None:
            ad = {}
        ang = float(ad.get("angle", 0.0))
        md = float(np.clip(ad.get("move_distance", 0.0), 0.0, self.v_adv*self.delta_t))
        pw = float(np.clip(ad.get("power", 0.0), 0.0, self.p_jammer_max))
        dr = float(ad.get("distance_ratio", md / max(self.v_adv*self.delta_t, 1e-9)))
        pr = float(ad.get("power_ratio", pw / max(self.p_jammer_max, 1e-9)))
        tc = int(np.clip(int(ad.get("target_channel", getattr(self, "jammed_channel", 0))), 0, max(self.N-1, 0)))
        self.jammed_channel = tc
        self.jammer_exec_action = {"angle": ang, "move_distance": md, "power": pw,
                                   "distance_ratio": float(np.clip(dr, 0, 1)),
                                   "power_ratio": float(np.clip(pr, 0, 1)),
                                   "target_channel": tc}

    def get_jammer_exec_action(self):
        return self.jammer_exec_action.copy()

    def compute_jammer_reward(self,
                              total_ssr_suts_per_s,
                              total_ssr_nojam_suts_per_s=None,
                              target_ssr_suts_per_s=None,
                              target_ssr_nojam_suts_per_s=None,
                              total_phi_b_msuts_per_s=None,
                              total_phi_b_nojam_msuts_per_s=None,
                              target_phi_b_msuts_per_s=None,
                              target_phi_b_nojam_msuts_per_s=None,
                              target_jammer_loss_db=0.0,
                              target_jsr_db=-300.0,
                              target_inr_db=0.0,
                              target_link_count=0.0):
        """
        v17-final jammer reward.

        v16 made the reward positive, but the physical attack curves still became
        weaker: target SINR rose and target jammer loss / JSR did not improve.
        Therefore v17 makes the jammer objective more physical and less saturated:

        - primary: target-link jammer loss and JSR, using clipped-linear terms;
        - secondary: positive Bob/phi_b degradation only;
        - Eq. (4-27) alignment: signed SSR suppression when configured;
        - very light power cost, with high-power penalty only near 0.90 Pmax.

        This keeps the same DDQN/action/environment logic, but gives the jammer a
        clearer gradient toward effective target-link interference within 2000
        standard-joint episodes.
        """
        total_ssr_msuts = float(total_ssr_suts_per_s) / 1e6
        total_ssr_nojam_msuts = (
            total_ssr_msuts
            if total_ssr_nojam_suts_per_s is None
            else float(total_ssr_nojam_suts_per_s) / 1e6
        )
        target_ssr_msuts = 0.0 if target_ssr_suts_per_s is None else float(target_ssr_suts_per_s) / 1e6
        target_ssr_nojam_msuts = (
            target_ssr_msuts
            if target_ssr_nojam_suts_per_s is None
            else float(target_ssr_nojam_suts_per_s) / 1e6
        )

        total_phi_b = 0.0 if total_phi_b_msuts_per_s is None else float(total_phi_b_msuts_per_s)
        total_phi_b_nojam = total_phi_b if total_phi_b_nojam_msuts_per_s is None else float(total_phi_b_nojam_msuts_per_s)
        target_phi_b = 0.0 if target_phi_b_msuts_per_s is None else float(target_phi_b_msuts_per_s)
        target_phi_b_nojam = target_phi_b if target_phi_b_nojam_msuts_per_s is None else float(target_phi_b_nojam_msuts_per_s)

        system_phi_b_delta_msuts = total_phi_b_nojam - total_phi_b
        target_phi_b_delta_msuts = target_phi_b_nojam - target_phi_b
        system_ssr_delta_msuts = total_ssr_nojam_msuts - total_ssr_msuts
        target_ssr_delta_msuts = target_ssr_nojam_msuts - target_ssr_msuts

        target_phi_ref = float(getattr(self, "jammer_target_phi_b_delta_ref_msuts", 0.25))
        system_phi_ref = float(getattr(self, "jammer_system_phi_b_delta_ref_msuts", 0.80))
        ssr_delta_ref = float(getattr(self, "jammer_ssr_delta_ref_msuts", 0.80))

        # Physical target-link terms. Do not use tanh(loss/10), because v16's
        # 31-33 dB loss was already saturated and gave almost no improvement
        # signal. These linear-clipped terms still distinguish 31 dB from 34 dB.
        loss_db = max(float(target_jammer_loss_db), 0.0)
        jsr_db = float(target_jsr_db)
        inr_db = float(target_inr_db)
        target_link_count = float(target_link_count)

        loss_term = 0.85 * float(np.clip(loss_db / 35.0, 0.0, 1.30))
        jsr_term = 0.65 * float(np.clip((jsr_db + 12.0) / 12.0, 0.0, 1.40))
        # INR is already very high in many runs, so keep it weak and bounded.
        inr_term = 0.15 * float(np.clip((inr_db + 20.0) / 60.0, 0.0, 1.00))
        target_presence_bonus = 0.10 * float(np.clip(target_link_count, 0.0, 1.0))

        # Bob-rate degradation remains positive-only.  The SSR term follows
        # Chapter 4 Eq. (4-27): R_sec^(0) - R_sec is signed, so a jammer that
        # raises secrecy receives a negative contribution instead of a free pass.
        target_phi_term = 0.50 * float(np.tanh(max(0.0, target_phi_b_delta_msuts) / max(target_phi_ref, 1e-9)))
        system_phi_term = 0.20 * float(np.tanh(max(0.0, system_phi_b_delta_msuts) / max(system_phi_ref, 1e-9)))
        signed_ssr_w = float(getattr(self, "jammer_reward_w_signed_ssr", 0.0))
        disable_ssr = float(getattr(self, "jammer_reward_disable_ssr", 0.0)) > 0.5
        if disable_ssr:
            ssr_delta_term = 0.0
            reward_mode = "v19_bob_physical_only"
        elif signed_ssr_w > 0.0:
            ssr_delta_term = signed_ssr_w * float(np.tanh(
                system_ssr_delta_msuts / max(ssr_delta_ref, 1e-9)))
            reward_mode = "v18_ch4_signed_ssr"
        else:
            # Exact legacy behavior for old configs and archived checkpoints.
            ssr_delta_term = 0.08 * float(np.tanh(
                max(0.0, system_ssr_delta_msuts) / max(ssr_delta_ref, 1e-9)))
            reward_mode = "v17_physical_target_degradation"

        pr = float(self.p_jammer_t / max(self.p_jammer_max, 1e-9))
        high_th = float(getattr(self, "jammer_power_high_threshold", 0.90))
        w_high_power = float(getattr(self, "jammer_reward_w_high_power", 0.03))
        w_power_cost = float(getattr(self, "jammer_reward_w_power_cost", 0.005))

        power_excess = max(0.0, pr - high_th) / max(1.0 - high_th, 1e-9)
        high_power_penalty = w_high_power * (power_excess ** 2)
        power_cost = w_power_cost * (pr ** 2)
        power_penalty = high_power_penalty + power_cost

        physical_attack_term = loss_term + jsr_term + inr_term + target_presence_bonus
        semantic_degradation_term = target_phi_term + system_phi_term
        causal_ssr_term = ssr_delta_term
        if str(getattr(self, "jammer_reward_mode", "legacy_v17")) == "bob_power":
            # Explicit two-objective pilot: normalized system Bob-rate loss minus
            # normalized transmit-power cost. SSR/JSR/INR remain diagnostics.
            phi_ref = max(float(getattr(self, "jammer_phi_b_ref_msuts", 0.80)), 1e-9)
            bob_term = float(np.clip(system_phi_b_delta_msuts / phi_ref, -1.0, 1.0))
            power_penalty = (w_power_cost * pr ** 2) + high_power_penalty
            rw = float(bob_term - power_penalty)
            physical_attack_term = bob_term
            semantic_degradation_term = 0.0
            causal_ssr_term = 0.0
            reward_mode = "bob_degradation_power_cost"
        else:
            bob_term = float(system_phi_term + target_phi_term)
            rw = float(physical_attack_term + semantic_degradation_term + causal_ssr_term - power_penalty)
        return rw, {
            "jammer_reward_total": float(rw),
            "jammer_reward_mode": reward_mode,

            # backward-compatible plotting names
            "jammer_ssr_term": float(physical_attack_term + semantic_degradation_term + causal_ssr_term),
            "jammer_ssr_norm": float(system_ssr_delta_msuts / max(ssr_delta_ref, 1e-9)),
            "jammer_high_power_penalty": float(high_power_penalty),
            "jammer_power_excess": float(power_excess),
            "jammer_power_penalty": float(power_penalty),
            "jammer_attack_reward": float(physical_attack_term + semantic_degradation_term + causal_ssr_term),
            "jammer_attack_delta_msuts": float(target_ssr_delta_msuts),
            "jammer_delta_phi_b_msuts": float(target_phi_b_delta_msuts),
            "jammer_total_ssr_msuts_per_s": float(total_ssr_msuts),

            # v17 diagnostics
            "jammer_target_phi_b_delta_msuts": float(target_phi_b_delta_msuts),
            "jammer_system_phi_b_delta_msuts": float(system_phi_b_delta_msuts),
            "jammer_system_ssr_delta_msuts": float(system_ssr_delta_msuts),
            "jammer_target_ssr_delta_msuts": float(target_ssr_delta_msuts),
            "jammer_target_phi_term": float(target_phi_term),
            "jammer_bob_degradation_term": float(bob_term),
            "jammer_system_phi_term": float(system_phi_term),
            "jammer_loss_term": float(loss_term),
            "jammer_jsr_term": float(jsr_term),
            "jammer_inr_term": float(inr_term),
            # Phase-2d: previously local-only components, now exported for plotting
            "jammer_presence_term": float(target_presence_bonus),
            # Kept under the legacy key because the CSV schema already exposes
            # it as jam_ssr_bonus_term; in v18 this value is signed.
            "jammer_ssr_delta_bonus": float(ssr_delta_term),
            "jammer_power_cost_penalty": float(power_cost),
            "jammer_physical_attack_term": float(physical_attack_term),
            "jammer_target_jsr_db": float(jsr_db),
            "jammer_target_inr_db": float(inr_db),

            "jammer_power": float(self.p_jammer_t),
            "jammer_power_ratio": float(pr),
            "jammed_channel": int(getattr(self, "jammed_channel", 0)),
        }

    def get_jammer_reward_from_infos(self, infos):
        """
        v17-final jammer reward from current step infos.

        Uses per-step diagnostics already produced by the environment. The main
        reward is Bob/UAV semantic-rate degradation, not raw SSR delta.
        """
        pr = float(self.p_jammer_t / max(self.p_jammer_max, 1e-9))
        jammed_ch = int(getattr(self, "jammed_channel", -1))

        if not isinstance(infos, dict) or not infos:
            return self.compute_jammer_reward(0.0)

        valid_infos = [
            x for x in infos.values()
            if isinstance(x, dict) and x.get("link_data_available", False)
        ]

        total_ssr = sum(float(x.get("ssr_suts_per_s", 0.0)) for x in valid_infos)
        total_ssr_nojam = sum(
            float(x.get("ssr_nojam_suts_per_s", x.get("ssr_suts_per_s", 0.0)))
            for x in valid_infos
        )
        total_phi_b = sum(float(x.get("phi_b_msuts_per_s", 0.0)) for x in valid_infos)
        total_phi_b_nojam = sum(
            float(x.get("phi_b_nojam_msuts_per_s", x.get("phi_b_msuts_per_s", 0.0)))
            for x in valid_infos
        )

        target_infos = [
            x for x in valid_infos
            if int(x.get("channel_id", -999)) == jammed_ch
        ]

        target_ssr = sum(float(x.get("ssr_suts_per_s", 0.0)) for x in target_infos)
        target_ssr_nojam = sum(
            float(x.get("ssr_nojam_suts_per_s", x.get("ssr_suts_per_s", 0.0)))
            for x in target_infos
        )
        target_phi_b = sum(float(x.get("phi_b_msuts_per_s", 0.0)) for x in target_infos)
        target_phi_b_nojam = sum(
            float(x.get("phi_b_nojam_msuts_per_s", x.get("phi_b_msuts_per_s", 0.0)))
            for x in target_infos
        )

        target_losses = [
            float(x.get("link_meta", {}).get("snr_nojam_b", 0.0))
            for x in target_infos
        ]
        # Prefer the already logged per-link dB loss when available; otherwise compute from SINR/SNR.
        target_jammer_loss_vals = []
        for x in target_infos:
            sinr_b = float(x.get("sinr_b", 0.0))
            snr_nojam_b = float(x.get("sinr_b_nojam", x.get("snr_nojam_b", 0.0)))
            if snr_nojam_b > 0.0 and sinr_b > 0.0:
                target_jammer_loss_vals.append(max(10.0 * np.log10(max(snr_nojam_b, 1e-12)) -
                                                   10.0 * np.log10(max(sinr_b, 1e-12)), 0.0))
        target_jammer_loss_db = float(np.mean(target_jammer_loss_vals)) if target_jammer_loss_vals else 0.0

        target_jsr_db_vals = []
        target_inr_db_vals = []
        for x in target_infos:
            lm = x.get("link_meta", {}) if isinstance(x.get("link_meta", {}), dict) else {}
            jsr_db_val = x.get("jsr_b_db", lm.get("jsr_b_db", None))
            inr_db_val = x.get("inr_b_db", lm.get("inr_b_db", None))
            if jsr_db_val is not None:
                target_jsr_db_vals.append(float(jsr_db_val))
            if inr_db_val is not None:
                target_inr_db_vals.append(float(inr_db_val))
        target_jsr_db = float(np.mean(target_jsr_db_vals)) if target_jsr_db_vals else -300.0
        target_inr_db = float(np.mean(target_inr_db_vals)) if target_inr_db_vals else 0.0

        rw, out = self.compute_jammer_reward(
            total_ssr,
            total_ssr_nojam_suts_per_s=total_ssr_nojam,
            target_ssr_suts_per_s=target_ssr,
            target_ssr_nojam_suts_per_s=target_ssr_nojam,
            total_phi_b_msuts_per_s=total_phi_b,
            total_phi_b_nojam_msuts_per_s=total_phi_b_nojam,
            target_phi_b_msuts_per_s=target_phi_b,
            target_phi_b_nojam_msuts_per_s=target_phi_b_nojam,
            target_jammer_loss_db=target_jammer_loss_db,
            target_jsr_db=target_jsr_db,
            target_inr_db=target_inr_db,
            target_link_count=float(len(target_infos)),
        )

        out.update({
            "jammer_target_ssr_msuts_per_s": float(target_ssr / 1e6),
            "jammer_target_ssr_nojam_msuts_per_s": float(target_ssr_nojam / 1e6),
            "jammer_target_phi_b_msuts_per_s": float(target_phi_b),
            "jammer_target_phi_b_nojam_msuts_per_s": float(target_phi_b_nojam),
            "jammer_target_link_count": int(len(target_infos)),
            "jammer_attack_delta_msuts": float((target_ssr_nojam - target_ssr) / 1e6),
            "jammer_delta_phi_b_msuts": float(target_phi_b_nojam - target_phi_b),
            "jammer_target_jammer_loss_db": float(target_jammer_loss_db),
            "jammer_target_jsr_db": float(target_jsr_db),
            "jammer_target_inr_db": float(target_inr_db),
            "jammer_power": float(self.p_jammer_t),
            "jammer_power_ratio": float(pr),
            "jammed_channel": jammed_ch,
        })
        return rw, out

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            seed = int(seed)
            self.rng = np.random.default_rng(seed)
            self.ground_channel.rng = self.rng
            self.land_a2g_channel.rng = self.rng
            for sp in self.action_spaces.values():
                sp.seed(seed)
            for sp in self.observation_spaces.values():
                sp.seed(seed)

        self.step_counter = 0
        self._reset_link_debug_stats()
        self.uav_positions = np.zeros((self.N, 2), dtype=np.float64)
        self.uav_batteries = np.full(self.N, self.e_battery_uav_initial, dtype=np.float64)
        self.jammer_macro_plan = {"theta": 0.0, "distance": 0.0, "power_level": 0}
        self.eve_macro_plan = {"theta": 0.0, "distance": 0.0}
        self.jammed_channel = 0
        self.jammer_exec_action = {"angle": 0.0, "move_distance": 0.0, "power": 0.0,
                                   "distance_ratio": 0.0, "power_ratio": 0.0, "target_channel": 0}

        y0 = self.coastline_y + 0.15 * (self.ground_length - self.coastline_y)
        y1 = self.coastline_y + 0.65 * (self.ground_length - self.coastline_y)
        for i in range(self.N):
            self.uav_positions[i] = [self.rng.uniform(0.2*self.ground_width, 0.8*self.ground_width),
                                     self.rng.uniform(y0, y1)]

        self.loc_ue_list = np.zeros((self.M, 2), dtype=np.float64)
        n_land = min(self.M, int(round(0.52*self.M)))
        for u in range(n_land):
            self.user_region[u] = 0
            self.loc_ue_list[u] = [self.rng.random()*self.ground_width, self.rng.random()*self.coastline_y]
        for u in range(n_land, self.M):
            self.user_region[u] = 1
            self.loc_ue_list[u] = [self.rng.random()*self.ground_width,
                                   self.coastline_y + self.rng.random()*(self.ground_length-self.coastline_y)]

        self.block_flag_list = (self.rng.random(self.M) < 0.2).astype(np.int64)
        self.loc_jammer = np.array([self.rng.uniform(0.2*self.ground_width, 0.8*self.ground_width),
                                    self.rng.uniform(max(0.0, self.coastline_y-50.0), self.coastline_y)], dtype=np.float64)

        ex0, ex1, ey0, ey1 = self._eve_bounds()
        for _ in range(200):
            eve = np.array([self.rng.uniform(ex0, ex1),
                            self.rng.uniform(ey0, ey1)], dtype=np.float64)
            if np.linalg.norm(eve - self.loc_jammer) > 100.0:
                self.loc_eve = eve
                break
        else:
            self.loc_eve = np.array([0.8*self.ground_width, ey1], dtype=np.float64)

        self.p_jammer_t = 0.0
        self.task_list = np.zeros(self.M, dtype=np.float64)
        # Diagnostic only (uav_force_rule_ue == 2): last time each UE was served.
        # A new attribute, so nothing else changes and all runs stay bit-identical.
        self._last_served_t = np.zeros(self.M, dtype=np.float64)
        self._task_batches = [deque() for _ in range(self.M)]
        self._episode_tasks_completed = 0
        self._episode_task_delay_sum_s = 0.0
        # v13 diagnostic: bits of tasks that retired inside their deadline.
        self._episode_on_time_bits = 0.0
        self._step_on_time_bits = None
        self._serving_agent_by_uid = {}
        # Diagnostic distribution for deadline calibration (see _record_task_service).
        self._completed_sojourns = []
        self._generate_new_tasks()
        self._episode_arrived_bits = 0.0
        self._episode_processed_bits = 0.0
        self._last_uid_by_agent = {}
        self.agents = self.possible_agents.copy()
        self._update_policy_priors()
        return self._get_obs(), {a: {} for a in self.agents}

    def _update_adversary(self):
        if not self.enable_adversary:
            self.p_jammer_t = 0.0
            self.jammed_channel = -1
            return
        jt = float(self.jammer_exec_action.get("angle", 0.0))
        jd = float(np.clip(self.jammer_exec_action.get("move_distance", 0.0), 0.0, self.v_adv*self.delta_t))
        raw_jp = float(self.jammer_exec_action.get("power", 0.0))
        jp = 0.0 if raw_jp <= 0.0 else float(np.clip(raw_jp, self.jammer_min_power, self.p_jammer_max))
        self.loc_jammer = self._move_point(self.loc_jammer, jt, jd)
        self.loc_jammer[1] = min(self.loc_jammer[1], self.coastline_y)
        self.p_jammer_t = jp
        self.jammed_channel = int(np.clip(self.jammer_exec_action.get("target_channel", self.jammed_channel), 0, max(self.N-1, 0)))

        th = self.rng.uniform(0.0, 2.0*math.pi)
        de = self.rng.uniform(0.0, 1.5*self.delta_t)
        ex0, ex1, ey0, ey1 = self._eve_bounds()
        self.loc_eve[0] = float(np.clip(self.loc_eve[0] + math.cos(th)*de, ex0, ex1))
        self.loc_eve[1] = float(np.clip(self.loc_eve[1] + math.sin(th)*de, ey0, ey1))

    def _decode_ue_selection(self, v):
        return int(np.clip(round(((float(v)+1.0)/2.0)*(self.M-1)), 0, self.M-1))

    def _get_flight_parameters(self, tr, dr):
        return float(dr)*self.flight_speed*self.t_fly, float(tr)*math.pi*2.0

    def _land_a2g_link(self, tx, rx, blocked=None):
        return self.land_a2g_channel.sample_channel(tx, rx, force_blocked=blocked)

    def _sea_a2g_link(self, tx, rx):
        return two_ray_gain(tx, rx, self.freq_hz, self.epsilon_r) * rician_fading(self.rng, self.k_factor), 1, 1.0, None

    def _surface_link(self, tx, rx):
        return self.ground_channel.get_gain(tx, rx, self.ground_channel.sample_shadowing_db(),
                                            self.ground_channel.sample_small_fading())

    def _maritime_surface_link(self, tx, rx):
        return two_ray_gain(tx, rx, self.freq_hz, self.epsilon_r) * rician_fading(self.rng, self.k_factor)

    def _eavesdrop_link(self, ue_xyz, eve_xyz, ue_region):
        return self._maritime_surface_link(ue_xyz, eve_xyz) if int(ue_region) == 1 else self._surface_link(ue_xyz, eve_xyz)

    def _semantic_secrecy_rate_suts_per_s(self, sinr_b, sinr_e, k, beta_m=1.0):
        chi_b = semantic_similarity(int(k), float(sinr_b))
        chi_e = semantic_similarity(int(k), float(sinr_e))
        phi_b = self.B_uav * self.semantic_entropy_sut * chi_b / (max(int(k), 1) * self.avg_sentence_len)
        phi_e = self.B_uav * self.semantic_entropy_sut * chi_e / (max(int(k), 1) * self.avg_sentence_len)
        return float(phi_b), float(phi_e), float(max(phi_b - phi_e, 0.0))

    def _uplink_secure_rate_bps(self, ue_xyz, uav_xyz, eve_xyz, jam_xyz,
                                ue_region, ue_id=None, semantic_k=1, channel_id=None):
        if int(ue_region) == 1:
            h_b, los_b, plos_b, pl_b = self._sea_a2g_link(ue_xyz, uav_xyz)
        else:
            bl = self.block_flag_list[int(ue_id)] if ue_id is not None and hasattr(self, "block_flag_list") else None
            h_b, los_b, plos_b, pl_b = self._land_a2g_link(ue_xyz, uav_xyz, bl)
        h_e = self._eavesdrop_link(ue_xyz, eve_xyz, ue_region)
        h_jb, los_jb, plos_jb, pl_jb = self._land_a2g_link(jam_xyz, uav_xyz)
        h_je = self._surface_link(jam_xyz, eve_xyz)

        g_b = float(np.abs(h_b)**2)
        g_e = self.eve_rx_gain_linear * float(np.abs(h_e)**2)
        g_jb = float(np.abs(h_jb)**2)
        g_je = float(np.abs(h_je)**2)
        channel_id = int(0 if channel_id is None else channel_id)

        beta_m = 1.0 if (self.enable_adversary and self.p_jammer_t > 0.0 and
                         channel_id == int(getattr(self, "jammed_channel", -1))) else 0.0
        I_b = beta_m * self.p_jammer_t * g_jb
        I_e = (beta_m * self.eavesdrop_indicator * self.eve_jam_residual_factor
               * self.eve_jam_gain_linear * self.p_jammer_t * g_je)

        # ------------------------------------------------------------------
        # v10 physical interference diagnosis at UAV/Bob receiver.
        # 注意：p_jam_b_w 只有 target channel(beta_m=1) 才非零。
        # 训练后同时看 all-link 与 target-link，避免未攻击链路稀释 J/S。
        # ------------------------------------------------------------------
        p_sig_b_w = self.p_uplink * g_b
        p_jam_b_w = I_b
        jsr_b = p_jam_b_w / max(p_sig_b_w, 1e-30)
        inr_b = p_jam_b_w / max(self.noise_power, 1e-30)
        p_sig_b_dbw = self._safe_db10(p_sig_b_w)
        p_jam_b_dbw = self._safe_db10(p_jam_b_w)
        jsr_b_db = self._safe_db10(jsr_b)
        inr_b_db = self._safe_db10(inr_b)
        is_target_channel = int(beta_m > 0.5)

        sinr_b = self.p_uplink * g_b / (self.noise_power + I_b + 1e-18)
        sinr_e = self.p_uplink * g_e / (self.noise_power + I_e + 1e-18)
        rb = self.B_uav * math.log2(1.0 + max(sinr_b, 0.0))
        re = self.B_uav * math.log2(1.0 + max(sinr_e, 0.0))
        rsec = max(rb - re, 0.0)
        phi_b, phi_e, ssr = self._semantic_secrecy_rate_suts_per_s(sinr_b, sinr_e, semantic_k)

        sinr_b_nojam = self.p_uplink * g_b / (self.noise_power + 1e-18)
        sinr_e_nojam = self.p_uplink * g_e / (self.noise_power + 1e-18)
        rb_nojam = self.B_uav * math.log2(1.0 + max(sinr_b_nojam, 0.0))
        re_nojam = self.B_uav * math.log2(1.0 + max(sinr_e_nojam, 0.0))
        rsec_nojam = max(rb_nojam - re_nojam, 0.0)
        phi_b_nojam, phi_e_nojam, ssr_nojam = self._semantic_secrecy_rate_suts_per_s(sinr_b_nojam, sinr_e_nojam, semantic_k)

        d_ue_uav = float(np.linalg.norm(np.array(ue_xyz, dtype=float) - np.array(uav_xyz, dtype=float)))
        d_jam_uav = float(np.linalg.norm(np.array(jam_xyz, dtype=float) - np.array(uav_xyz, dtype=float)))

        if getattr(self, "debug_link", False):
            st = self.link_debug_stats
            st["count"] += 1
            st["gb_list"].append(g_b); st["ge_list"].append(g_e)
            st["gjb_list"].append(g_jb); st["gje_list"].append(g_je)
            st["sinrb_list"].append(sinr_b); st["sinre_list"].append(sinr_e)
            st["rb_list"].append(rb/1e6); st["re_list"].append(re/1e6); st["rsec_list"].append(rsec/1e6)
            if rsec > 0:
                st["rsec_positive"] += 1

        lm = {
            "is_los_b": int(los_b), "g_b": g_b, "g_e": g_e, "g_jb": g_jb, "g_je": g_je,
            "sinr_b": float(sinr_b), "sinr_e": float(sinr_e),
            "sinr_b_nojam": float(sinr_b_nojam), "sinr_e_nojam": float(sinr_e_nojam),
            "sinr_e_db": self._safe_db10(sinr_e),
            "snr_nojam_e_db": self._safe_db10(sinr_e_nojam),
            "rb_mbps": float(rb/1e6), "re_mbps": float(re/1e6), "rsec_mbps": float(rsec/1e6),
            "rb_nojam_mbps": float(rb_nojam/1e6), "re_nojam_mbps": float(re_nojam/1e6), "rsec_nojam_mbps": float(rsec_nojam/1e6),
            "phi_b_msuts_per_s": float(phi_b/1e6), "phi_e_msuts_per_s": float(phi_e/1e6), "ssr_msuts_per_s": float(ssr/1e6),
            "phi_b_nojam_msuts_per_s": float(phi_b_nojam/1e6), "phi_e_nojam_msuts_per_s": float(phi_e_nojam/1e6),
            "ssr_nojam_msuts_per_s": float(ssr_nojam/1e6),
            "phi_b_nojam_suts_per_s": float(phi_b_nojam), "phi_e_nojam_suts_per_s": float(phi_e_nojam),
            "ssr_nojam_suts_per_s": float(ssr_nojam),
            "jammer_delta_ssr_suts_per_s": float(ssr_nojam - ssr),
            "jammer_delta_ssr_msuts_per_s": float((ssr_nojam - ssr)/1e6),
            "jammer_delta_phi_b_suts_per_s": float(phi_b_nojam - phi_b),
            "jammer_delta_phi_b_msuts_per_s": float((phi_b_nojam - phi_b)/1e6),
            "chi_e": float(semantic_similarity(int(semantic_k), float(sinr_e))),
            "beta_m": float(beta_m), "channel_id": int(channel_id),
            "jammed_channel": int(getattr(self, "jammed_channel", -1)),
            "p_los_b": float(plos_b), "pl_b": pl_b, "is_los_jb": int(los_jb),
            "p_los_jb": float(plos_jb), "pl_jb": pl_jb,
            "snr_nojam_b": float(sinr_b_nojam), "d_ue_uav_m": d_ue_uav, "d_jam_uav_m": d_jam_uav,
            "p_sig_b_w": float(p_sig_b_w), "p_jam_b_w": float(p_jam_b_w),
            "p_sig_b_dbw": float(p_sig_b_dbw), "p_jam_b_dbw": float(p_jam_b_dbw),
            "jsr_b": float(jsr_b), "jsr_b_db": float(jsr_b_db),
            "inr_b": float(inr_b), "inr_b_db": float(inr_b_db),
            "is_target_channel": int(is_target_channel),
        }
        return rb, re, rsec, sinr_b, sinr_e, lm, phi_b, phi_e, ssr

    def _calculate_comm_compute(self, uav_pos, user_pos, user_region,
                                ue_id, task_size, offload_ratio, k, channel_id=None):
        keys = ["total_processed", "delay", "similarity", "e_server", "e_local", "t_tr",
                "actual_processed_locally", "actual_processed_on_edge", "rb_bps", "re_bps",
                "rsec_bps", "ssr_suts_per_s", "sinr_b", "sinr_e"]
        if task_size <= 0:
            out = {kk: 0.0 for kk in keys}
            out.update({"link_meta": {}, "semantic_rate_bps": 0.0,
                        "ssr_nojam_suts_per_s": 0.0, "jammer_delta_ssr_suts_per_s": 0.0,
                        "jammer_delta_ssr_msuts_per_s": 0.0, "phi_b_nojam_suts_per_s": 0.0,
                        "phi_e_nojam_suts_per_s": 0.0, "jammer_delta_phi_b_suts_per_s": 0.0,
                        "jammer_delta_phi_b_msuts_per_s": 0.0, "sinr_b_nojam": 0.0, "sinr_e_nojam": 0.0,
                        "phi_b_nojam_msuts_per_s": 0.0, "phi_e_nojam_msuts_per_s": 0.0, "ssr_nojam_msuts_per_s": 0.0,
                        "phi_b_msuts_per_s": 0.0, "phi_e_msuts_per_s": 0.0, "chi_e": 0.0,
                        "beta_m": 0.0, "channel_id": -1, "jammed_channel": int(getattr(self, "jammed_channel", -1)),
                        "max_possible_similarity": 0.0, "best_semantic_k": 1, "semantic_k": int(k),
                        "similarity_gap": 0.0, "snr_nojam_b": 0.0, "d_ue_uav_m": 0.0, "d_jam_uav_m": 0.0,
                        "p_sig_b_w": 0.0, "p_jam_b_w": 0.0,
                        "p_sig_b_dbw": -300.0, "p_jam_b_dbw": -300.0,
                        "jsr_b": 0.0, "jsr_b_db": -300.0,
                        "inr_b": 0.0, "inr_b_db": -300.0,
                        "is_target_channel": 0})
            return out

        lcr, ecr = self.f_ue / self.s, self.f_uav / self.s
        ue_xyz, uav_xyz = self._to_xyz_user(user_pos, user_region), self._to_xyz_uav(uav_pos)
        eve_xyz, jam_xyz = self._to_xyz_ground_node(self.loc_eve), self._to_xyz_ground_node(self.loc_jammer)
        rb, re, rsec, sinr_b, sinr_e, lm, phi_b, phi_e, ssr = self._uplink_secure_rate_bps(
            ue_xyz, uav_xyz, eve_xyz, jam_xyz, int(user_region), int(ue_id),
            semantic_k=int(k), channel_id=channel_id)

        sim = semantic_similarity(int(k), float(sinr_b)) if sinr_b > 0 else 0.0
        if sinr_b > 0:
            sims = [semantic_similarity(kk, float(sinr_b)) for kk in range(1, 21)]
            max_possible_similarity = float(max(sims))
            best_semantic_k = int(np.argmax(sims) + 1)
        else:
            max_possible_similarity, best_semantic_k = 0.0, 1

        sr = rb * (self.ave_semantic_info * sim) / (max(int(k), 1) * 43.0) if rb > 0 and sim > 0 else 0.0
        tl, te = task_size * (1 - offload_ratio), task_size * offload_ratio
        pl = min(tl, lcr * self.delta_t)
        ec = self.delta_t / (1.0 / sr + 1.0 / ecr) if sr > 0 and ecr > 0 else 0.0
        pe = min(te, ec)
        tp = pl + pe
        t_l = pl / (lcr + 1e-12)
        t_tr = pe / (rb + 1e-12)
        t_e = pe / (ecr + 1e-12)
        delay = max(t_l, t_tr + t_e)
        e_s = self.r * 10.0 * (self.f_uav ** 3) * t_e
        e_l = self.r * (self.f_ue ** 3) * t_l

        return {
            "total_processed": float(tp), "delay": float(delay), "similarity": float(sim),
            "e_server": float(e_s), "e_local": float(e_l), "t_tr": float(t_tr),
            "actual_processed_locally": float(pl), "actual_processed_on_edge": float(pe),
            "rb_bps": float(rb), "re_bps": float(re), "rsec_bps": float(rsec), "ssr_suts_per_s": float(ssr),
            "ssr_nojam_suts_per_s": float(lm.get("ssr_nojam_suts_per_s", ssr)),
            "jammer_delta_ssr_suts_per_s": float(lm.get("jammer_delta_ssr_suts_per_s", 0.0)),
            "jammer_delta_ssr_msuts_per_s": float(lm.get("jammer_delta_ssr_msuts_per_s", 0.0)),
            "phi_b_nojam_suts_per_s": float(lm.get("phi_b_nojam_suts_per_s", 0.0)),
            "phi_e_nojam_suts_per_s": float(lm.get("phi_e_nojam_suts_per_s", 0.0)),
            "jammer_delta_phi_b_suts_per_s": float(lm.get("jammer_delta_phi_b_suts_per_s", 0.0)),
            "jammer_delta_phi_b_msuts_per_s": float(lm.get("jammer_delta_phi_b_msuts_per_s", 0.0)),
            "semantic_rate_bps": float(sr), "sinr_b": float(sinr_b), "sinr_e": float(sinr_e),
            "sinr_b_nojam": float(lm.get("sinr_b_nojam", 0.0)), "sinr_e_nojam": float(lm.get("sinr_e_nojam", 0.0)),
            "sinr_e_db": float(lm.get("sinr_e_db", -300.0)),
            "snr_nojam_e_db": float(lm.get("snr_nojam_e_db", -300.0)),
            "phi_b_nojam_msuts_per_s": float(lm.get("phi_b_nojam_msuts_per_s", 0.0)),
            "phi_e_nojam_msuts_per_s": float(lm.get("phi_e_nojam_msuts_per_s", 0.0)),
            "ssr_nojam_msuts_per_s": float(lm.get("ssr_nojam_msuts_per_s", 0.0)),
            "link_meta": lm, "phi_b_msuts_per_s": float(phi_b/1e6), "phi_e_msuts_per_s": float(phi_e/1e6),
            "chi_e": float(lm.get("chi_e", 0.0)), "beta_m": float(lm.get("beta_m", 0.0)),
            "channel_id": int(lm.get("channel_id", -1)), "jammed_channel": int(lm.get("jammed_channel", -1)),
            "max_possible_similarity": float(max_possible_similarity), "best_semantic_k": int(best_semantic_k),
            "semantic_k": int(k), "similarity_gap": float(max_possible_similarity - sim),
            "snr_nojam_b": float(lm.get("snr_nojam_b", 0.0)),
            "d_ue_uav_m": float(lm.get("d_ue_uav_m", 0.0)), "d_jam_uav_m": float(lm.get("d_jam_uav_m", 0.0)),
            "p_sig_b_w": float(lm.get("p_sig_b_w", 0.0)),
            "p_jam_b_w": float(lm.get("p_jam_b_w", 0.0)),
            "p_sig_b_dbw": float(lm.get("p_sig_b_dbw", -300.0)),
            "p_jam_b_dbw": float(lm.get("p_jam_b_dbw", -300.0)),
            "jsr_b": float(lm.get("jsr_b", 0.0)),
            "jsr_b_db": float(lm.get("jsr_b_db", -300.0)),
            "inr_b": float(lm.get("inr_b", 0.0)),
            "inr_b_db": float(lm.get("inr_b_db", -300.0)),
            "is_target_channel": int(lm.get("is_target_channel", 0)),
        }

    def _calculate_reward(self, delay, energy, similarity,
                          processed_task, ssr_suts_per_s, semantic_rate_bps,
                          task_available=None, semantic_k=None, similarity_gap=None,
                          processed_edge_task=0.0, processed_local_task=0.0,
                          battery_frac=None, transmission_time_s=0.0,
                          flight_energy_j=None):
        """
        UAV reward v17-final.

        Keep v15's useful processed/offload shaping, but fix the SSR scale to
        per-link values so security_reward is no longer a long-term negative
        punishment.
        """
        Q_REF = float(getattr(self, "uav_q_ref_bits", 0.90e6))
        Q_MIN = float(getattr(self, "uav_q_min_bits", 0.30e6))
        SSR_REF = float(getattr(self, "uav_ssr_ref_msuts_per_s", 0.22))
        SSR_MIN = float(getattr(self, "uav_ssr_min_msuts_per_s", 0.06))
        DELAY_TARGET = float(getattr(self, "uav_delay_target_s", 0.50))

        SIM_TARGET = float(getattr(self, "uav_similarity_target", 0.93))
        SIM_FLOOR = float(getattr(self, "uav_similarity_floor", 0.91))
        K_MIN_SOFT = float(getattr(self, "uav_k_min_soft", 7.0))
        SIM_GAP_FREE = float(getattr(self, "uav_similarity_gap_free", 0.025))
        COMPLETION_TARGET = float(getattr(self, "uav_completion_target", 0.85))
        PROC_DEFICIT_FLOOR = float(getattr(self, "uav_processed_deficit_floor", 1.0))
        EDGE_REF = float(getattr(self, "uav_edge_ref_bits", 0.45e6))
        LOCAL_REF = float(getattr(self, "uav_local_ref_bits", 0.48e6))

        SR_REF = max(
            self.B_uav * self.semantic_entropy_sut / max(self.avg_sentence_len, 1e-9),
            1e-9
        )

        # Main objective remains absolute processed work.
        W_PROCESSED = float(getattr(self, "W_PROCESSED", 6.0))
        W_ABS_PROCESSED_DEFICIT = float(getattr(self, "W_ABS_PROCESSED_DEFICIT", 6.0))
        W_EDGE = float(getattr(self, "W_EDGE", 1.35))
        W_COMPLETION = float(getattr(self, "W_COMPLETION", 1.0))
        W_COMPLETION_DEFICIT = float(getattr(self, "W_COMPLETION_DEFICIT", 1.5))
        W_FAKE_DELAY = float(getattr(self, "W_FAKE_DELAY", 5.0))

        W_SEM_RATE = float(getattr(self, "W_SEM_RATE", 0.05))
        W_SEMANTIC = float(getattr(self, "W_SEMANTIC", 0.8))
        W_SECURITY = float(getattr(self, "W_SECURITY", 1.70))
        W_SECURITY_LOW = float(getattr(self, "W_SECURITY_LOW", 0.30))
        W_DELAY = float(getattr(self, "W_DELAY", 1.40))
        W_LOCAL_DELAY_BALANCE = float(getattr(self, "W_LOCAL_DELAY_BALANCE", 0.80))
        W_LOW_PROCESS = float(getattr(self, "W_LOW_PROCESS", 2.0))

        W_SEMANTIC_FLOOR = float(getattr(self, "W_SEMANTIC_FLOOR", 2.0))
        W_SIM_GAP = float(getattr(self, "W_SIM_GAP", 1.5))
        W_K_LOW = float(getattr(self, "W_K_LOW", 0.20))
        # ---- REWARD_VERSION 3 additions ----
        # v1/v2 have no cost for k above the environment optimum (~14.5): the
        # policy inflated k from 15.5 to 17.5 in run67, which hurts similarity and
        # delay while the reward barely noticed. W_K_HIGH charges the excess.
        W_K_HIGH = float(getattr(self, "W_K_HIGH", 0.0))
        K_SOFT_HIGH = float(getattr(self, "uav_k_soft_high", 14.5))
        # v1/v2 security term is clip(ssr_norm, 0, 1.5) with ssr_norm ~3.5-4.2 in
        # practice, i.e. permanently saturated -> SSR could drop 15% for free.
        # v3 measures SSR relative to a reference level instead of to SSR_REF.
        SSR_BASE = float(getattr(self, "uav_ssr_base_msuts_per_s", 0.60))
        _rver = int(getattr(self, "REWARD_VERSION", 1))

        processed_task = float(processed_task)
        processed_edge_task = float(processed_edge_task)
        processed_local_task = float(processed_local_task)
        delay = float(delay)
        similarity = float(np.clip(similarity, 0.0, 1.0))
        ssr_msuts = float(ssr_suts_per_s) / 1e6
        semantic_rate_bps = float(semantic_rate_bps)
        similarity_gap = 0.0 if similarity_gap is None else float(similarity_gap)

        if task_available is None:
            task_available = max(processed_task, Q_REF)
        task_available = max(float(task_available), 1e-9)

        processed_norm = processed_task / max(Q_REF, 1e-9)
        edge_norm = processed_edge_task / max(EDGE_REF, 1e-9)
        local_norm = processed_local_task / max(LOCAL_REF, 1e-9)
        proc_factor = float(np.clip(processed_norm, 0.0, 1.0))
        semantic_rate_norm = semantic_rate_bps / max(SR_REF, 1e-9)
        ssr_norm = ssr_msuts / max(SSR_REF, 1e-9)

        task_completion_ratio = float(np.clip(processed_task / task_available, 0.0, 1.5))
        completion_gate = float(np.clip(task_completion_ratio / max(COMPLETION_TARGET, 1e-9), 0.0, 1.0))

        quality_gate = float(np.clip(
            (similarity - SIM_FLOOR) / max(SIM_TARGET - SIM_FLOOR, 1e-9),
            0.0,
            1.0
        ))

        # =====================================================================
        # REWARD_VERSION 6 -- fixed reference values taken from the model.
        #
        # The three reference values come from the derivation, not from data:
        #
        #   R_sec = B*I/(K*Lbar) * [chi - chi_E]^+
        #   => ceiling R_ref = B*I/(K_min*Lbar) = 10e6*4/(1*1) = 40 Msuts/s
        #      and the normalised form is exactly (K_min/K)*[chi-chi_E]^+, in [0,1]
        #
        #   Psi  <= queue, so S_ref is the queue cap (see the config header; this
        #           env accumulates 0.1-0.3 Mb per slot per UE, so the per-slot
        #           generator maximum is NOT the queue cap)
        #
        #   tau_ref = Delta t = 1 s, so tau > 1 slot simply gives s > 1
        #
        # Measured check on 4800 frozen-policy steps showed the SSR ceiling is
        # unreachable (p95 / R_ref = 6.6%, because [chi-chi_E]^+ is ~0.1 in
        # practice -- the eavesdropper decodes the same semantics almost as well).
        # Per the paper's own escape clause this arm therefore calibrates R_ref to
        # the reference policy's p95, and that choice is printed at startup so it
        # always ends up in the experiment record.
        # =====================================================================
        if _rver >= 6:
            V6_SSR_REF = max(float(getattr(self, "uav_v6_ssr_ref_msuts", 2.65)), 1e-9)
            V6_Q_REF = max(float(getattr(self, "uav_v6_q_ref_bits", 2.06e6)), 1e-9)
            V6_TAU_REF = max(float(getattr(self, "uav_v6_tau_ref_s", 1.0)), 1e-9)
            V6_SSR_MAX = float(getattr(self, "uav_v6_ssr_clip_max", 3.0))
            V6_Q_MAX = float(getattr(self, "uav_v6_q_clip_max", 3.0))
            V6_GP_D = float(getattr(self, "uav_v6_gp_deadline_s", 0.30))
            V6_GP_SIG = max(float(getattr(self, "uav_v6_gp_sigma_s", 0.03)), 1e-6)
            V6_GP_REF = max(float(getattr(self, "uav_v6_gp_ref_bits", 0.60e6)), 1e-9)
            V6_SIM_FLOOR = float(getattr(self, "uav_v6_sim_floor", SIM_FLOOR))
            V6_SIM_SPAN = max(float(getattr(self, "uav_v6_sim_span", 0.09)), 1e-9)
            V6_K_SOFT = float(getattr(self, "uav_v6_k_soft_high", K_SOFT_HIGH))
            V6_K_SPAN = max(float(getattr(self, "uav_v6_k_span", 5.5)), 1e-9)
            V6_BATT_RESERVE = float(np.clip(
                float(getattr(self, "uav_v6_batt_reserve_frac", 0.20)), 0.0, 0.95))

            W6_SSR = float(getattr(self, "W_V6_SSR", 1.0))
            W6_Q = float(getattr(self, "W_V6_Q", 1.0))
            W6_DLY = float(getattr(self, "W_V6_DLY", 1.0))
            W6_GP = float(getattr(self, "W_V6_GP", 0.0))
            W6_SIM = float(getattr(self, "W_V6_SIM", 2.0))
            W6_K = float(getattr(self, "W_V6_K", 0.60))
            W6_BATT = float(getattr(self, "W_V6_BATT", 1.0))

            # v8 latency hinge (default OFF: W_V8_TAU = 0 keeps v6/v7 behaviour bit-identical)
            W8_TAU = float(getattr(self, "W_V8_TAU", 0.0))
            V8_TAU_MAX = float(getattr(self, "uav_v8_tau_max_s", 0.30))
            V8_TAU_SPAN = max(float(getattr(self, "uav_v8_tau_span_s", 0.05)), 1e-9)

            # --- objectives: plain ratio to a fixed reference, no clip at 1 ---
            s_ssr = float(np.clip(ssr_msuts / V6_SSR_REF, 0.0, V6_SSR_MAX))
            s_q = float(np.clip(processed_norm, 0.0, V6_Q_MAX) * Q_REF / V6_Q_REF)
            s_dly = float(delay / V6_TAU_REF)
            gp_gate = float(1.0 / (1.0 + np.exp((delay - V6_GP_D) / V6_GP_SIG)))
            gp_bits = float(max(processed_norm, 0.0)) * Q_REF * gp_gate
            s_gp = float(gp_bits / V6_GP_REF)

            # --- constraints: linear inside a band, flat outside (bounded) ---
            s_sim = float(np.clip((V6_SIM_FLOOR - similarity) / V6_SIM_SPAN, 0.0, 1.0))
            if battery_frac is None:
                battery_frac_used, s_batt = 1.0, 0.0
            else:
                battery_frac_used = float(np.clip(battery_frac, 0.0, 1.0))
                s_batt = float(np.clip(
                    (V6_BATT_RESERVE - battery_frac_used) / max(V6_BATT_RESERVE, 1e-9),
                    0.0, 1.0))
            if semantic_k is None:
                s_k = 0.0
            else:
                s_k = float(np.clip((float(semantic_k) - V6_K_SOFT) / V6_K_SPAN, 0.0, 1.0))

            v6_ssr_term = W6_SSR * s_ssr
            v6_q_term = W6_Q * s_q
            v6_dly_term = -W6_DLY * s_dly          # latency enters with a minus sign
            v6_gp_term = W6_GP * s_gp
            s_tau_ex = float(np.clip((delay - V8_TAU_MAX) / V8_TAU_SPAN, 0.0, 1.0))
            v8_tau_pen = -W8_TAU * s_tau_ex        # zero gradient below tau_max
            v6_sim_pen = -W6_SIM * s_sim
            v6_k_pen = -W6_K * s_k
            v6_batt_pen = -W6_BATT * s_batt

            v6_reward = (v6_ssr_term + v6_q_term + v6_dly_term + v6_gp_term
                         + v8_tau_pen + v6_sim_pen + v6_batt_pen + v6_k_pen)
            if os.environ.get("DBG_V6") and not getattr(self, "_dbg_v6_done", False):
                self._dbg_v6_done = True
                print(f"[DBG_V6] ssr={ssr_msuts:.4f}/ref={V6_SSR_REF:.3f} s_ssr={s_ssr:.4f} "
                      f"q={max(processed_norm,0)*Q_REF/1e6:.3f}Mb/ref={V6_Q_REF/1e6:.3f}Mb "
                      f"s_q={s_q:.4f} tau={delay:.4f}/ref={V6_TAU_REF:.2f} s_dly={s_dly:.4f} "
                      f"gp_ref={V6_GP_REF/1e6:.3f}Mb s_gp={s_gp:.4f} "
                      f"tau_max={V8_TAU_MAX:.2f}s s_tau_ex={s_tau_ex:.4f} w={W8_TAU:.2f} "
                      f"sim={similarity:.4f} s_sim={s_sim:.4f} k={semantic_k} r={v6_reward:.4f}")
            return float(v6_reward), {
                "security_reward": float(v6_ssr_term),
                "throughput_reward": float(v6_q_term + v6_gp_term),
                "delay_reward": float(v6_dly_term + v8_tau_pen),
                "semantic_penalty": float(v6_sim_pen),
                "battery_penalty": float(v6_batt_pen),
                "k_high_penalty": float(v6_k_pen),
                "v6_s_ssr": s_ssr, "v6_s_q": s_q, "v6_s_dly": s_dly,
                "v6_s_gp": s_gp, "v6_s_sim": s_sim, "v6_s_k": s_k,
                "v8_tau_excess": s_tau_ex, "v8_tau_pen": v8_tau_pen,
                "v6_gp_bits": gp_bits, "v6_gp_gate": gp_gate,
                "v6_battery_frac": battery_frac_used,
                "v4_objective": float(v6_ssr_term + v6_q_term + v6_dly_term + v6_gp_term),
                "processed_reward": float(v6_q_term + v6_gp_term),
                "edge_processed_reward": 0.0,
                "local_delay_balance_penalty": 0.0,
                "absolute_processed_deficit_penalty": 0.0,
                "completion_reward": 0.0,
                "completion_deficit_penalty": 0.0,
                "fake_delay_penalty": 0.0,
                "delay_completion_gate": float(completion_gate),
                "semantic_rate_reward": 0.0,
                "semantic_rate_reward_raw": 0.0,
                "low_processing_penalty": 0.0,
                "processed_deficit_penalty": 0.0,
                "semantic_floor_penalty": float(v6_sim_pen),
                "similarity_gap_penalty": 0.0,
                "k_low_penalty": 0.0,
                "processed_task_norm": float(processed_norm),
                "processed_edge_norm": float(edge_norm),
                "processed_local_norm": float(local_norm),
                "task_completion_ratio": float(task_completion_ratio),
                "semantic_rate_norm": float(semantic_rate_norm),
                "ssr_msuts_per_s": float(ssr_msuts),
                "ssr_norm": float(ssr_norm),
                "proc_factor": float(proc_factor),
                "quality_gate": float(quality_gate),
                "quality_gate_linear": float(quality_gate),
            }

        # =====================================================================
        # REWARD_VERSION 5 -- saturating objectives with calibrated half-points.
        #
        # Why not "x / reference + clip" (the v4 form)?
        #   Measured on 4800 frozen-policy agent-steps, clip() pins the terms to
        #   their bounds: SSR sat at 0 on 60.5% of steps and at the upper bound on
        #   21.7%, leaving only 17.8% with any gradient. A pinned term carries no
        #   learning signal, so the nominal weight stops meaning anything.
        #
        # v5 replaces the division by a saturating utility
        #       s(x) = x / (x + c),   0 -> 0,  c -> 0.5,  inf -> 1
        #   which is bounded in [0,1), strictly increasing and differentiable
        #   everywhere, so no sample is ever wasted. The half-point c is set to a
        #   fixed quantile of a reference policy (see the config header), which is
        #   the same idea as Liu et al. dividing by a physical capacity, only with
        #   "reachable ceiling" instead of "theoretical ceiling" -- the latter
        #   differs from what the policy reaches by 15x for SSR here.
        #
        # Two variants are supported by the same code, selected by weights:
        #   (a) 2 objectives:  W_V5_SSR, W_V5_GP   (Q and tau fused into goodput)
        #   (b) 3 objectives:  W_V5_SSR, W_V5_Q, W_V5_DLY
        # (a) exists because Q and tau are collinear (corr = +0.948) under a fixed
        # compute budget: Q grows with service time, so +Q and -tau cancel. A
        # deadline goodput is the fusion that keeps both effects and still leaves
        # the term independent of SSR (corr = +0.15).
        # =====================================================================
        if _rver >= 5:
            V5_SSR_C = max(float(getattr(self, "uav_v5_ssr_c_msuts", 0.45)), 1e-9)
            V5_Q_C = max(float(getattr(self, "uav_v5_q_c_bits", 1.80e6)), 1e-9)
            V5_TAU_C = max(float(getattr(self, "uav_v5_tau_c_s", 0.27)), 1e-9)
            V5_GP_D = float(getattr(self, "uav_v5_gp_deadline_s", 0.30))
            V5_GP_SIG = max(float(getattr(self, "uav_v5_gp_sigma_s", 0.03)), 1e-6)
            V5_GP_C = max(float(getattr(self, "uav_v5_gp_c_bits", 0.60e6)), 1e-9)
            V5_SIM_FLOOR = float(getattr(self, "uav_v5_sim_floor", SIM_FLOOR))
            V5_SIM_SPAN = max(float(getattr(self, "uav_v5_sim_span", 0.09)), 1e-9)
            V5_K_SOFT = float(getattr(self, "uav_v5_k_soft_high", K_SOFT_HIGH))
            V5_K_SPAN = max(float(getattr(self, "uav_v5_k_span", 5.5)), 1e-9)
            V5_BATT_RESERVE = float(np.clip(
                float(getattr(self, "uav_v5_batt_reserve_frac", 0.20)), 0.0, 0.95))

            W5_SSR = float(getattr(self, "W_V5_SSR", 1.0))
            W5_Q = float(getattr(self, "W_V5_Q", 0.0))
            W5_DLY = float(getattr(self, "W_V5_DLY", 0.0))
            W5_GP = float(getattr(self, "W_V5_GP", 0.0))
            W5_SIM = float(getattr(self, "W_V5_SIM", 2.0))
            W5_K = float(getattr(self, "W_V5_K", 0.60))
            W5_BATT = float(getattr(self, "W_V5_BATT", 1.0))

            # --- normalised objectives, all in [0,1) ---
            q_bits = float(max(processed_norm, 0.0)) * Q_REF
            s_ssr = float(ssr_msuts / (ssr_msuts + V5_SSR_C)) if ssr_msuts > 0.0 else 0.0
            s_q = float(q_bits / (q_bits + V5_Q_C))
            s_dly = float(V5_TAU_C / (delay + V5_TAU_C))
            gp_gate = float(1.0 / (1.0 + np.exp((delay - V5_GP_D) / V5_GP_SIG)))
            gp_bits = q_bits * gp_gate
            s_gp = float(gp_bits / (gp_bits + V5_GP_C))

            # --- constraints: linear inside a band, then flat (bounded) ---
            s_sim = float(np.clip((V5_SIM_FLOOR - similarity) / V5_SIM_SPAN, 0.0, 1.0))
            if battery_frac is None:
                battery_frac_used, s_batt = 1.0, 0.0
            else:
                battery_frac_used = float(np.clip(battery_frac, 0.0, 1.0))
                s_batt = float(np.clip(
                    (V5_BATT_RESERVE - battery_frac_used) / max(V5_BATT_RESERVE, 1e-9),
                    0.0, 1.0))
            if semantic_k is None:
                s_k = 0.0
            else:
                s_k = float(np.clip((float(semantic_k) - V5_K_SOFT) / V5_K_SPAN, 0.0, 1.0))

            v5_ssr_term = W5_SSR * s_ssr
            v5_q_term = W5_Q * s_q
            v5_dly_term = W5_DLY * s_dly
            v5_gp_term = W5_GP * s_gp
            v5_sim_pen = -W5_SIM * s_sim
            v5_k_pen = -W5_K * s_k
            v5_batt_pen = -W5_BATT * s_batt

            v5_reward = (v5_ssr_term + v5_q_term + v5_dly_term + v5_gp_term
                         + v5_sim_pen + v5_batt_pen + v5_k_pen)
            if os.environ.get("DBG_V5") and not getattr(self, "_dbg_v5_done", False):
                self._dbg_v5_done = True
                print(f"[DBG_V5] rver={_rver} ssr={ssr_msuts:.4f}/c={V5_SSR_C:.3f} "
                      f"s_ssr={s_ssr:.4f} q={q_bits/1e6:.3f}Mb s_q={s_q:.4f} "
                      f"tau={delay:.4f} s_dly={s_dly:.4f} gp={gp_bits/1e6:.3f}Mb "
                      f"s_gp={s_gp:.4f} sim={similarity:.4f} s_sim={s_sim:.4f} k={semantic_k} "
                      f"r={v5_reward:.4f}")
            return float(v5_reward), {
                # objectives -- the CSV reuses the v3 column names so that all
                # existing analysis scripts keep working
                "security_reward": float(v5_ssr_term),
                "throughput_reward": float(v5_q_term + v5_gp_term),
                "delay_reward": float(v5_dly_term),
                # constraints
                "semantic_penalty": float(v5_sim_pen),
                "battery_penalty": float(v5_batt_pen),
                "k_high_penalty": float(v5_k_pen),
                # diagnostics
                "v5_s_ssr": s_ssr, "v5_s_q": s_q, "v5_s_dly": s_dly,
                "v5_s_gp": s_gp, "v5_s_sim": s_sim, "v5_s_k": s_k,
                "v5_gp_bits": gp_bits, "v5_gp_gate": gp_gate,
                "v5_battery_frac": battery_frac_used,
                "v4_objective": float(v5_ssr_term + v5_q_term + v5_dly_term + v5_gp_term),
                # keys the CSV writer expects
                "processed_reward": float(v5_q_term + v5_gp_term),
                "edge_processed_reward": 0.0,
                "local_delay_balance_penalty": 0.0,
                "absolute_processed_deficit_penalty": 0.0,
                "completion_reward": 0.0,
                "completion_deficit_penalty": 0.0,
                "fake_delay_penalty": 0.0,
                "delay_completion_gate": float(completion_gate),
                "semantic_rate_reward": 0.0,
                "semantic_rate_reward_raw": 0.0,
                "low_processing_penalty": 0.0,
                "processed_deficit_penalty": 0.0,
                "semantic_floor_penalty": float(v5_sim_pen),
                "similarity_gap_penalty": 0.0,
                "k_low_penalty": 0.0,
                "processed_task_norm": float(processed_norm),
                "processed_edge_norm": float(edge_norm),
                "processed_local_norm": float(local_norm),
                "task_completion_ratio": float(task_completion_ratio),
                "semantic_rate_norm": float(semantic_rate_norm),
                "ssr_msuts_per_s": float(ssr_msuts),
                "ssr_norm": float(ssr_norm),
                "proc_factor": float(proc_factor),
                "quality_gate": float(quality_gate),
                "quality_gate_linear": float(quality_gate),
            }

        # =====================================================================
        # REWARD_VERSION 4 -- the explicit three-objective weighted sum.
        #
        # The paper states P1 as
        #     max  w1*SSR + w2*Throughput - w3*Delay
        #     s.t. chi >= chi_min,  k <= k_soft,  E >= E_reserve
        # and v4 makes the training signal *literally* that expression, instead
        # of the 16-term engineering penalty of v3. Each objective is divided by
        # a fixed reference so the three numbers are comparable and the weights
        # have their literal meaning ("1 unit of normalised SSR").
        #
        #   s_ssr = clip(SSR / SSR_REF,            0, 2)
        #   s_thr = clip(processed / Q_REF,        0, 2)
        #   s_dly = clip(1 - delay / DELAY_REF,   -1, 1)
        #
        # Everything that is not an objective is a *constraint* and enters only
        # through a bounded hinge, so no single term can swamp the objective the
        # way semantic_floor (slope -100) did in v3.
        # =====================================================================
        if _rver >= 4:
            V4_SSR_REF = max(float(getattr(self, "uav_v4_ssr_ref_msuts", 1.0)), 1e-9)
            V4_DLY_REF = max(float(getattr(self, "uav_v4_delay_ref_s", 0.5)), 1e-9)
            # v10 deadline-aware throughput (see the note at s_thr below).
            W10_GP = float(getattr(self, "W_V10_GP", 0.0))
            V10_D = float(getattr(self, "uav_v10_gp_deadline_s", 0.30))
            V10_SIG = max(float(getattr(self, "uav_v10_gp_sigma_s", 0.06)), 1e-6)
            V10_REF = max(float(getattr(self, "uav_v10_gp_ref_bits", 0.38e6)), 1e-9)
            V4_BATT_RESERVE = float(np.clip(
                float(getattr(self, "uav_v4_batt_reserve_frac", 0.20)), 0.0, 0.95))
            V4_SIM_FLOOR = float(getattr(self, "uav_v4_sim_floor", SIM_FLOOR))
            # The default span is (target - floor) = 0.02, which makes the hinge
            # extremely steep (-100 per unit similarity) and lets it dominate the
            # objective.  `uav_v4_sim_span` > 0 overrides the span only, keeping
            # the floor untouched, so widening it is a clean single-variable
            # ablation.  Unset (0.0) -> identical to the original formulation.
            _v4_span_raw = float(getattr(self, "uav_v4_sim_span", 0.0) or 0.0)
            V4_SIM_SPAN = max(
                _v4_span_raw if _v4_span_raw > 0.0 else (SIM_TARGET - V4_SIM_FLOOR),
                1e-9)
            V4_K_SOFT = float(getattr(self, "uav_v4_k_soft_high", K_SOFT_HIGH))
            # Zero-weighting a term (e.g. W_V4_BATT=0) makes it bit-identical to
            # the corresponding "constraint dropped" ablation.
            W4_SSR = float(getattr(self, "W_V4_SSR", 1.0))
            W4_THR = float(getattr(self, "W_V4_THR", 1.0))
            # v20: flight-energy objective. Measured on v41 (three seeds, frozen
            # jammer, 24 paired eval seeds): throughput 385.1/385.3/384.8 Mb and
            # sojourn 3.684/3.708/3.711 s -- indistinguishable -- while flight
            # energy was 76 836 / 56 884 / 36 483 J, a 2.1x spread. The reward
            # contained no energy term at all (flight_energy only reached the
            # infos dict), so the objective was exactly flat in that direction:
            # the 2.1x is unexploited slack, not a trade-off. This term closes it.
            # Default 0.0 keeps every earlier run bit-identical.
            W4_EFLIGHT = float(getattr(self, "W_V4_EFLIGHT", 0.0))
            W4_DLY = float(getattr(self, "W_V4_DLY", 1.0))
            W4_SIM = float(getattr(self, "W_V4_SIM", 2.0))
            W4_BATT = float(getattr(self, "W_V4_BATT", 1.0))
            W4_K = float(getattr(self, "W_V4_K", 0.45))
            W4_LOW_PROC = float(getattr(self, "W_V4_LOW_PROC", 0.0))
            MIN_PROC = max(float(getattr(self, "uav_v4_min_processed_bits", 0.8e6)), 1e-9)
            W4_ON_TIME = float(getattr(self, "W_V4_ON_TIME", 0.0))
            ON_TIME_MIN = float(np.clip(getattr(self, "uav_v4_on_time_min", 0.90), 0.0, 1.0))
            ON_TIME_D = max(float(getattr(self, "uav_v4_on_time_deadline_s", 0.30)), 1e-9)
            ON_TIME_SIG = max(float(getattr(self, "uav_v4_on_time_sigma_s", 0.06)), 1e-6)
            # ---- v9 delta: delay demoted from objective to SLA constraint ----
            # W_V9_TAU == 0.0 (default) reproduces v4.1 bit-for-bit.
            #
            # Why: Q and tau are collinear (corr 0.998, dQ/dtau = 2.53 Mb/s), so
            # the two linear objectives cancel into one and the net coefficient
            # is positive -- the agent is *paid* for being slow:
            #     dR/dtau = (dQ/dtau)/Q_ref - 1/tau_ref = 2.81 - 2.00 = +0.81.
            # Two rules make the constraint version safe:
            #   A) the per-second slope must exceed the throughput credit it can
            #      buy, otherwise slowing down still nets a gain: W_V9_TAU > 2.81;
            #   B) the penalty must never saturate inside the reachable band,
            #      otherwise the arms that most need pulling back get no gradient
            #      at all -- exactly how run135 (v8, span 0.05) failed at tau=0.47.
            # `cap` only bounds the value for numerical safety (3.0 is never hit:
            # the worst observed tau=0.4215 gives 0.43).
            W9_TAU = float(getattr(self, "W_V9_TAU", 0.0))
            V9_SLA = max(float(getattr(self, "uav_v9_tau_sla_s", 0.30)), 1e-9)
            V9_CAP = max(float(getattr(self, "uav_v9_tau_cap", 3.0)), 1e-9)

            # ---- v11 curve reshaping (v4 branch only) ----
            # Each of the three switches below replaces a curve that the audit
            # showed to be saturating or bang-bang.  W_V11 == 0.0 keeps the v10
            # formulas untouched, so the R0 control arm and the R1 treatment arm
            # can be produced by the same binary with one config digit different.
            W11 = float(getattr(self, "W_V11", 0.0))
            V11_SIM_W = float(getattr(self, "uav_v11_sim_w", 1.5))
            V11_SIM_SPAN = max(float(getattr(self, "uav_v11_sim_span", 0.09)), 1e-9)
            V11_K_W = float(getattr(self, "uav_v11_k_w", 0.30))
            # Lower-side k constraint. The v11 term above is a one-sided upper
            # hinge, so it contributes exactly 0 whenever k <= k_soft_high. With
            # k measured at 10-12 while k_soft_high = 14.5, enabling k_w had no
            # effect at all; this adds the missing side. Default weight 0.0
            # therefore leaves every earlier run bit-identical.
            V11_K_LO_W = float(getattr(self, "uav_v11_k_lo_w", 0.0))
            V11_K_LO = float(getattr(self, "uav_v11_k_lo", 0.0))

            two_rate_mode = bool(getattr(self, "uav_two_rate_mode", False))
            delay_rate_mode = bool(getattr(self, "uav_ssr_delay_rate_mode", False))
            ssr_reward_msuts = (ssr_msuts * float(np.clip(
                                    processed_edge_task / max(processed_task, 1e-9), 0.0, 1.0))
                                if (two_rate_mode or delay_rate_mode) else ssr_msuts)
            secure_work_suts = 0.0
            if delay_rate_mode and bool(getattr(self, "uav_v4_secure_work_mode", False)):
                # Secrecy rate is available only while edge data is transmitted.
                # Rate [sut/s] times actual transmission time [s] is delivered
                # secure semantic work [sut], so an idle link earns no credit.
                secure_work_suts = max(ssr_suts_per_s, 0.0) * max(transmission_time_s, 0.0)
                ssr_reward_msuts = secure_work_suts / max(self.delta_t, 1e-9) / 1e6
            if W11 > 0.0:
                # Soft clip   s = 2x/(1+x),  x = ssr/ssr_ref.
                # It shares both landmarks with the hard clip it replaces --
                # s(ref) = 1.0 and s -> 2.0 as x grows -- so the term keeps its
                # scale (measured mean 0.419 vs 0.480, -12.7 %) while removing
                # the ceiling: the hard version pins 22.4 % of links at 2.0 and
                # leaves them with exactly zero gradient, ds/dx here never drops
                # below 0.08 in the observed range.
                # A plain x/(x+c) was tried first and rejected: 62.4 % of links
                # carry ssr = 0, so it cannot be calibrated to the old scale
                # (mean falls to 0.44x) and would silently cut the SSR weight.
                _v11_x = ssr_reward_msuts / V4_SSR_REF
                s_ssr = float(2.0 * _v11_x / (1.0 + _v11_x))
            else:
                s_ssr = float(np.clip(ssr_reward_msuts / V4_SSR_REF, 0.0, 2.0))
            # --- v10: throughput objective = bits delivered *inside* the deadline --
            # v4.1 credits `processed_task` (everything the link carried) and handles
            # latency through a separate term built on the EPISODE-MEAN delay.  That
            # separation is what makes the objective blind to the deadline: measured
            # on 200 paired episodes, only 38.5 % (136) / 45.6 % (137) of the
            # delivered bits actually arrive within 0.3 s although the mean delay is
            # 0.25 s -- the distribution is heavily right-tailed, so a mean-based
            # term cannot express it and Q stays collinear with tau.
            # v10 scores each link on its own delay with a soft gate and removes the
            # independent delay term (W_V4_DLY must be set to 0 in the config).
            # W_V10_GP == 0.0 (default) reproduces v4.1 bit-for-bit.
            W13_GPUT = float(getattr(self, "W_V13_GPUT", 0.0))
            if W13_GPUT != 0.0:
                # v13 replaces this term outright with the on-time goodput, which
                # is only known after the FIFO service loop runs.  Emitting zero
                # here keeps the two from double counting; the credit is added at
                # the end of step().  Keeping the gate as well would restore the
                # exact arithmetic that let the policy buy delay with volume:
                # the gate multiplies total bits, so a 70 % gate gain paid for a
                # 15 % throughput loss.
                s_thr = 0.0
            elif W10_GP > 0.0:
                # Logistic gate, sigma widened from 0.04 to 0.06 on purpose.
                # sigma=0.04 is sharper at D (separates a tight vs a long-tailed
                # schedule by 24 %) but dies outside it: at cold start every link
                # sits near 0.55 s, the gate falls to 0.002 and the throughput term
                # carries no gradient at all, so the policy can only learn from SSR.
                # sigma=0.06 keeps 15.9 % of the separation while retaining
                # dR/dtau = -0.43 at 0.55 s, which is enough to bootstrap.
                _v10_gate = float(1.0 / (1.0 + np.exp((delay - V10_D) / V10_SIG)))
                s_thr = float(np.clip(
                    processed_task * _v10_gate / max(V10_REF, 1e-9), 0.0, 2.0))
            else:
                s_thr = float(np.clip(processed_norm, 0.0, 2.0))
            s_dly = float(np.clip(1.0 - delay / V4_DLY_REF, -1.0, 1.0))
            _queue_delay_mode = bool(getattr(self, "uav_queue_delay_reward_mode", False))
            if two_rate_mode or delay_rate_mode or _queue_delay_mode:
                on_time_fraction = 0.0
            else:
                on_time_fraction = float(np.clip(
                    task_completion_ratio / max(COMPLETION_TARGET, 1e-9)
                    * (1.0 / (1.0 + np.exp((delay - ON_TIME_D) / ON_TIME_SIG))),
                    0.0, 1.0))
            on_time_penalty = -W4_ON_TIME * max(0.0, ON_TIME_MIN - on_time_fraction)
            if os.environ.get("DBG_V4") and not getattr(self, "_dbg_v4_done", False):
                self._dbg_v4_done = True
                print(f"[DBG_V4] rver={_rver} ref={V4_SSR_REF} ssr_M={ssr_msuts:.6f} "
                      f"s_ssr={s_ssr:.4f} sim={similarity:.4f} W_SIM={W4_SIM} "
                      f"w=(ssr,thr,dly)={W4_SSR},{W4_THR},{W4_DLY}")

            v4_ssr_term = W4_SSR * s_ssr
            v4_thr_term = W4_THR * s_thr
            low_proc_penalty = -W4_LOW_PROC * max(0.0, 1.0 - processed_task / MIN_PROC)
            if W9_TAU > 0.0:
                v4_dly_term = -W9_TAU * min(max(0.0, delay - V9_SLA), V9_CAP / W9_TAU)
            elif bool(getattr(self, "uav_queue_delay_reward_mode", False)):
                # Queue-wide task occupancy time is charged after every user's
                # FIFO service has been applied in step(), so the per-link
                # service delay must not be scored a second time here.
                v4_dly_term = 0.0
            else:
                v4_dly_term = W4_DLY * s_dly

            # --- constraints (bounded hinges, max magnitude == weight) ---
            if W11 > 0.0:
                # Wider band, lower weight.  The slope drops from -300 to -17 and
                # the saturation value from -6 to -1.5: a bad link is still
                # penalised, but the value head no longer has to fit a cliff.
                v4_sim_pen = -V11_SIM_W * float(np.clip(
                    (V4_SIM_FLOOR - similarity) / V11_SIM_SPAN, 0.0, 1.0))
            else:
                v4_sim_pen = -W4_SIM * float(np.clip(
                    (V4_SIM_FLOOR - similarity) / V4_SIM_SPAN, 0.0, 1.0))
            if battery_frac is None:
                battery_frac_used = 1.0
                v4_batt_pen = 0.0
            else:
                battery_frac_used = float(np.clip(battery_frac, 0.0, 1.0))
                v4_batt_pen = -W4_BATT * float(np.clip(
                    (V4_BATT_RESERVE - battery_frac_used) / max(V4_BATT_RESERVE, 1e-9),
                    0.0, 1.0))
            if semantic_k is None:
                v4_k_pen = 0.0
            elif W11 > 0.0:
                v4_k_pen = -V11_K_W * max(0.0, float(semantic_k) - V4_K_SOFT)
                if V11_K_LO_W > 0.0:
                    # Two-sided band: pay for k below the target as well, so the
                    # SSR ~ 1/k shortcut no longer drags k (and, through the
                    # similarity floor, sim) down without resistance.
                    v4_k_pen -= V11_K_LO_W * max(0.0, V11_K_LO - float(semantic_k))
            else:
                v4_k_pen = -W4_K * max(0.0, float(semantic_k) - V4_K_SOFT)

            # --- optional flight-energy objective (v20) ---
            # Normalised by the physical maximum kinetic energy of one slot,
            # E_max = 0.5 * m * v_max^2, so the term is s_ef = (df/df_max)^2 in
            # [0, 1] and the penalty lives in [-W, 0] -- a bounded, dimension-free
            # shape instead of a raw Joule count whose scale changes with the
            # policy (the k-penalty mistake: it ate 92 % of the nominal range).
            if W4_EFLIGHT > 0.0 and flight_energy_j is not None:
                _e_ref = float(getattr(self, "uav_v4_eflight_ref_j", 0.0))
                if _e_ref <= 0.0:
                    _e_ref = 0.5 * float(self.m_uav) * float(self.flight_speed) ** 2
                v4_efly_pen = -W4_EFLIGHT * float(np.clip(
                    float(flight_energy_j) / max(_e_ref, 1e-9), 0.0, 1.0))
            else:
                v4_efly_pen = 0.0

            v4_reward = (v4_ssr_term + v4_thr_term + v4_dly_term
                         + v4_sim_pen + v4_batt_pen + v4_k_pen + on_time_penalty
                         + low_proc_penalty + v4_efly_pen)
            return float(v4_reward), {
                # --- the three objectives, one column each ---
                "security_reward": float(v4_ssr_term),
                "throughput_reward": float(v4_thr_term),
                "delay_reward": float(v4_dly_term),
                # --- the three constraints ---
                "semantic_penalty": float(v4_sim_pen),
                "battery_penalty": float(v4_batt_pen),
                "flight_energy_penalty": float(v4_efly_pen),
                "on_time_constraint_penalty": float(on_time_penalty),
                "on_time_completion_fraction": float(on_time_fraction),
                "k_high_penalty": float(v4_k_pen),
                # --- normalised objective values (for plots / sanity checks) ---
                "v4_s_ssr": s_ssr, "v4_s_thr": s_thr, "v4_s_dly": s_dly,
                "v4_battery_frac": battery_frac_used,
                "v4_objective": float(v4_ssr_term + v4_thr_term + v4_dly_term),
                # --- keys that must exist for the CSV writer, all zero here ---
                "processed_reward": float(v4_thr_term),
                "edge_processed_reward": 0.0,
                "local_delay_balance_penalty": 0.0,
                "absolute_processed_deficit_penalty": 0.0,
                "completion_reward": 0.0,
                "completion_deficit_penalty": 0.0,
                "fake_delay_penalty": 0.0,
                "delay_completion_gate": float(completion_gate),
                "semantic_rate_reward": 0.0,
                "semantic_rate_reward_raw": 0.0,
                "low_processing_penalty": float(low_proc_penalty),
                "processed_deficit_penalty": 0.0,
                "semantic_floor_penalty": float(v4_sim_pen),
                "similarity_gap_penalty": 0.0,
                "k_low_penalty": 0.0,
                "processed_task_norm": float(processed_norm),
                "processed_edge_norm": float(edge_norm),
                "processed_local_norm": float(local_norm),
                "task_completion_ratio": float(task_completion_ratio),
                "semantic_rate_norm": float(semantic_rate_norm),
                "ssr_msuts_per_s": float(ssr_msuts),
                "rewarded_ssr_msuts_per_s": float(ssr_reward_msuts),
                "secure_semantic_work_suts": float(secure_work_suts),
                "ssr_norm": float(ssr_norm),
                "proc_factor": float(proc_factor),
                "quality_gate": float(quality_gate),
                "quality_gate_linear": float(quality_gate),
            }

        # 1. Work/throughput terms. Keep v15's wider processed-reward range.
        processed_reward = W_PROCESSED * float(np.clip(processed_norm, 0.0, 2.2))
        edge_processed_reward = W_EDGE * float(np.clip(edge_norm, 0.0, 1.5)) * quality_gate
        absolute_processed_deficit_penalty = -W_ABS_PROCESSED_DEFICIT * max(
            0.0,
            PROC_DEFICIT_FLOOR - processed_norm
        )
        completion_reward = W_COMPLETION * float(np.clip(task_completion_ratio, 0.0, 1.0))
        completion_deficit_penalty = -W_COMPLETION_DEFICIT * max(
            0.0,
            COMPLETION_TARGET - task_completion_ratio
        )

        semantic_rate_reward_raw = W_SEM_RATE * np.tanh(semantic_rate_norm)
        semantic_rate_reward = semantic_rate_reward_raw * quality_gate

        throughput_reward = processed_reward + edge_processed_reward + completion_reward + semantic_rate_reward

        # 2. Semantic quality is a guard.
        semantic_reward = W_SEMANTIC * (similarity - SIM_TARGET)
        # v3.1 (run71+) semantic floor shaping -- two numeric knobs, both
        # defaulting to the legacy behaviour so every earlier run stays
        # bit-identical.
        #   Problem: the plain hinge -W*max(0,(FLOOR-sim)/(TARGET-FLOOR)) has
        #   slope W/0.02 = 100 reward units per unit similarity, so a +/-0.01
        #   wobble of sim around 0.91 moves the step reward by +/-1 (hundreds
        #   per episode) and the kink at sim == FLOOR makes the update noisy.
        #   uav_sim_floor_span (0 -> TARGET-FLOOR): widen the normalisation
        #       interval, i.e. flatten the slope proportionally.
        #   uav_sim_floor_tau  (0 -> plain hinge): replace max(0,z) with the
        #       C1-smooth softplus tau*log(1+exp(z/tau)). For z >> tau it
        #       recovers z, for z << 0 it decays smoothly to 0 instead of
        #       hitting a corner, so the penalty always keeps a gradient.
        _FLOOR_SPAN = float(getattr(self, "uav_sim_floor_span", 0.0))
        if _FLOOR_SPAN <= 0.0:
            _FLOOR_SPAN = max(SIM_TARGET - SIM_FLOOR, 1e-9)
        _FLOOR_TAU = float(getattr(self, "uav_sim_floor_tau", 0.0))
        _floor_z = (SIM_FLOOR - similarity) / max(_FLOOR_SPAN, 1e-9)
        if _FLOOR_TAU > 0.0:
            _soft = _FLOOR_TAU * float(np.logaddexp(0.0, _floor_z / _FLOOR_TAU))
            semantic_floor_penalty = -W_SEMANTIC_FLOOR * _soft
        else:
            semantic_floor_penalty = -W_SEMANTIC_FLOOR * max(0.0, _floor_z)

        # 3. Security/SSR.
        #    v1/v2: clip(ssr_norm, 0, 1.5) -- measured ssr_norm is 3.5-4.2, so this
        #    is pinned at the ceiling and gives NO gradient when SSR moves.
        #    v3: relative to SSR_BASE on the achievable scale (0.78-0.92 MSUT/s),
        #    clipped to [-1, 1] *relative* change, so a 15% SSR loss costs 15% of
        #    W_SECURITY instead of ~0. The quality gate is softened (0.25 + 0.75*g)
        #    so the SSR signal does not disappear exactly when similarity is bad.
        if _rver >= 3:
            ssr_rel = (ssr_msuts - SSR_BASE) / max(SSR_BASE, 1e-9)
            security_positive_raw = W_SECURITY * float(np.clip(ssr_rel, -1.0, 1.0))
            security_positive = security_positive_raw * (0.25 + 0.75 * quality_gate)
        else:
            security_positive_raw = W_SECURITY * float(np.clip(ssr_norm, 0.0, 1.50))
            security_positive = security_positive_raw * quality_gate
        security_low_penalty = -W_SECURITY_LOW * max(
            0.0,
            (SSR_MIN - ssr_msuts) / max(SSR_MIN, 1e-9)
        )
        security_reward = security_positive + security_low_penalty

        # 4. Delay term, gated by task completion.
        #    REWARD_VERSION 1 (legacy): one-sided hinge -> zero gradient below target.
        #    REWARD_VERSION 2: symmetric linear bridge -> "faster is better" keeps a
        #    gradient all the way down, and k/offload inflation is charged via delay.
        if _rver >= 2:
            delay_reward = W_DELAY * float(np.clip(
                (DELAY_TARGET - delay) / max(DELAY_TARGET, 1e-9), -1.0, 1.0
            )) * (0.5 + 0.5 * completion_gate)
        else:
            delay_reward = -W_DELAY * max(
                0.0,
                (delay - DELAY_TARGET) / max(DELAY_TARGET, 1e-9)
            ) * completion_gate

        # v3: fake_delay is dropped. After v2 made the delay term two-sided, this
        # cross term (deficit x "too fast") only double-charges the same behaviour
        # and can reward slowing down when throughput is below the floor.
        if _rver >= 3:
            fake_delay_penalty = 0.0
        else:
            fake_delay_penalty = -W_FAKE_DELAY * max(
                0.0, PROC_DEFICIT_FLOOR - processed_norm
            ) * max(
                0.0, (DELAY_TARGET - delay) / max(DELAY_TARGET, 1e-9)
            )

        # Local processing around 0.55 Mb was the main reason v16 delay stayed
        # near 0.55 s. This mild penalty pushes the policy toward slightly more
        # edge/offload work, without changing the action space or task model.
        local_delay_balance_penalty = -W_LOCAL_DELAY_BALANCE * max(
            0.0,
            local_norm - 1.0
        )

        low_processing_penalty = -W_LOW_PROCESS * max(
            0.0,
            (Q_MIN - processed_task) / max(Q_MIN, 1e-9)
        )

        processed_deficit_penalty = absolute_processed_deficit_penalty

        if semantic_k is None:
            k_low_penalty = 0.0
            k_high_penalty = 0.0
        else:
            k_low_penalty = -W_K_LOW * max(0.0, K_MIN_SOFT - float(semantic_k))
            # v3: charge k above the soft optimum (env best_k is ~14.5).
            k_high_penalty = -W_K_HIGH * max(0.0, float(semantic_k) - K_SOFT_HIGH)

        similarity_gap_penalty = -W_SIM_GAP * max(
            0.0,
            similarity_gap - SIM_GAP_FREE
        )

        reward = (
            throughput_reward
            + semantic_reward
            + security_reward
            + delay_reward
            + low_processing_penalty
            + processed_deficit_penalty
            + completion_deficit_penalty
            + semantic_floor_penalty
            + similarity_gap_penalty
            + k_low_penalty
            + k_high_penalty
            + fake_delay_penalty
            + local_delay_balance_penalty
        )

        return float(reward), {
            "delay_reward": float(delay_reward),
            "throughput_reward": float(throughput_reward),
            "semantic_penalty": float(semantic_reward),
            "security_reward": float(security_reward),

            "processed_reward": float(processed_reward),
            "edge_processed_reward": float(edge_processed_reward),
            "local_delay_balance_penalty": float(local_delay_balance_penalty),
            "absolute_processed_deficit_penalty": float(absolute_processed_deficit_penalty),
            "completion_reward": float(completion_reward),
            "completion_deficit_penalty": float(completion_deficit_penalty),
            "fake_delay_penalty": float(fake_delay_penalty),
            "delay_completion_gate": float(completion_gate),

            "semantic_rate_reward": float(semantic_rate_reward),
            "semantic_rate_reward_raw": float(semantic_rate_reward_raw),
            "low_processing_penalty": float(low_processing_penalty),

            "processed_deficit_penalty": float(processed_deficit_penalty),
            "semantic_floor_penalty": float(semantic_floor_penalty),
            "similarity_gap_penalty": float(similarity_gap_penalty),
            "k_low_penalty": float(k_low_penalty),
            "k_high_penalty": float(k_high_penalty),
            # v4-only column; 0 for v1-v3 so the CSV schema stays uniform.
            "battery_penalty": 0.0,

            "processed_task_norm": float(processed_norm),
            "processed_edge_norm": float(edge_norm),
            "processed_local_norm": float(local_norm),
            "task_completion_ratio": float(task_completion_ratio),
            "semantic_rate_norm": float(semantic_rate_norm),
            "ssr_msuts_per_s": float(ssr_msuts),
            "ssr_norm": float(ssr_norm),
            "proc_factor": float(proc_factor),
            "quality_gate": float(quality_gate),
            "quality_gate_linear": float(quality_gate),
        }

    def _charge_skipped_step(self, i, ef, df, theta, pp):
        """v4 only: a skipped step (duplicate UE / task too small) still costs
        battery and still moves the UAV, so "pick a busy UE and idle" is no
        longer a free action. Returns the energy actually spent."""
        if ef <= 0.0:
            return 0.0
        if self.uav_batteries[i] < ef:
            return 0.0
        self.uav_batteries[i] -= float(ef)
        pp[i, 0] = float(np.clip(self.uav_positions[i, 0] + df * math.cos(theta),
                                 0.0, self.ground_width))
        pp[i, 1] = float(np.clip(self.uav_positions[i, 1] + df * math.sin(theta),
                                 0.0, self.ground_length))
        return float(ef)

    def _move_point(self, xy, theta, dist):
        return np.array([np.clip(xy[0] + math.cos(theta)*dist, 0.0, self.ground_width),
                         np.clip(xy[1] + math.sin(theta)*dist, 0.0, self.ground_length)], dtype=np.float64)

    def step(self, actions):
        self.step_counter += 1
        # Refresh at completed interior block boundaries (20/40/60 for an
        # 80-slot episode), but not at the terminal slot itself.  The terminal
        # slot's prior would be consumed only once before reset() creates the
        # next episode's initial prior.
        if (self.step_counter > 1 and self.step_counter < self.T
                and self.step_counter % self.prior_update_interval == 0):
            self._update_policy_priors()

        rewards = {}
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}
        pp = np.copy(self.uav_positions)
        ptu = np.zeros(self.M, dtype=np.float64)

        # ------------------------------------------------------------------
        # v18 oracle-prior distillation (default 0 = untouched).
        #
        # The learned 25-way UE head stays at entropy 3.19/3.22 (uniform) no
        # matter how the reward is shaped, because the advantage of backlog-aware
        # scheduling is a long-horizon collective effect that a per-step GAE
        # cannot resolve.  A hard override (uav_force_rule_ue) proves the ceiling
        # is 384.5 Mb vs 356.3 Mb for the learned policy, but it also removes the
        # policy from the loop.  This path instead publishes the rule as a prior
        # so the existing KL(prior || actor) term can distil it into the actor.
        #
        # Prior runs on the previous step's backlog, which is the natural
        # causality: a UAV decides this slot from what it can observe now.
        # ------------------------------------------------------------------
        if float(getattr(self, "uav_rule_prior_mode", 0.0)) > 0.0:
            _sharp = max(float(getattr(self, "uav_rule_prior_sharp", 4.0)), 1e-6)
            _x = np.asarray(self.task_list, dtype=np.float64)
            _lo, _hi = float(_x.min()), float(_x.max())
            _z = (_x - _lo) / max(_hi - _lo, 1e-9) * _sharp
            _z -= _z.max()
            _p = np.exp(_z)
            _p /= max(_p.sum(), 1e-12)
            _p32 = _p.astype(np.float32)
            for _a in self.possible_agents:
                self.llm_priors[_a] = _p32.copy()
            if os.environ.get("DBG_RULE_PRIOR") and not getattr(self, "_dbg_rp_done", False):
                self._dbg_rp_done = True
                print(f"[DBG_RULE_PRIOR] H={-float(np.sum(_p * np.log(_p + 1e-12))):.4f} "
                      f"max={_p.max():.4f} min={_p.min():.4f} "
                      f"backlog=[{_x.min()/1e6:.3f},{_x.max()/1e6:.3f}]Mb", flush=True)

        sdl, ssl, stl, sfl, scl, srl, srsec_diag = [], [], [], [], [], [], []
        ssl_sinrb_db, ssl_snrnojam, ssl_jloss_db, ssl_k_list = [], [], [], []
        ssl_los_b, ssl_d_ue_uav, ssl_d_jam_uav, ssl_sim_gap = [], [], [], []
        ssl_max_possible_similarity, ssl_best_semantic_k = [], []

        # v10 physical interference diagnosis.
        # all-link: 所有正常服务链路；target-link: 只统计 beta_m=1 的被攻击链路。
        all_p_sig_b_w, all_p_jam_b_w = [], []
        target_p_sig_b_w, target_p_jam_b_w = [], []
        target_sinr_b_db, target_snr_nojam_b_db, target_jammer_loss_db = [], [], []

        self._update_adversary()

        decoded_uid, uid_counts = {}, {}
        for agent in self.agents:
            if agent in actions:
                act_tmp = np.clip(np.asarray(actions[agent], dtype=np.float32), -1.0, 1.0)
                uid_tmp = self._decode_ue_selection(float(act_tmp[0]))
                decoded_uid[agent] = uid_tmp
                uid_counts[uid_tmp] = uid_counts.get(uid_tmp, 0) + 1

        allowed_agent_for_uid = {}
        _force_rule = int(float(getattr(self, "uav_force_rule_ue", 0.0)))
        if _force_rule > 0:
            # ------------------------------------------------------------------
            # Diagnostic override of the 25-way UE head (default 0 = untouched,
            # so every historical run stays bit-identical).
            #
            # Purpose: measure the *scheduling ceiling*.  Every reward side knob
            # tested so far (W_V4_THR x3, q_ref recalibration, sim_w=0, log-scaled
            # backlog observation) leaves throughput at 346-352 Mb, because the
            # learned UE head always stays at entropy 3.19/3.22, i.e. uniform.
            # The hypothesis is that a backlog-aware scheduler reaches the
            # arrival rate instead.  This override tests it directly.
            #
            #   1 = largest backlog first (MaxWeight, throughput optimal)
            #   2 = longest since last served (round-robin proxy)
            # ------------------------------------------------------------------
            if _force_rule == 2:
                _wait = self.step_counter * self.delta_t - self._last_served_t
                _order = np.argsort(-_wait)
            else:
                _order = np.argsort(-self.task_list)
            decoded_uid, uid_counts = {}, {}
            for _i, _a in enumerate(self.agents):
                if _a not in actions:
                    continue
                _u = int(_order[_i % len(_order)])
                decoded_uid[_a] = _u
                uid_counts[_u] = uid_counts.get(_u, 0) + 1
                # Assign the service right to the agent we picked, otherwise the
                # nearest-agent rule would rewrite the assignment and every
                # non-nearest pick would be charged as a duplicate.
                allowed_agent_for_uid[_u] = _a
        for uid_tmp in uid_counts:
            if uid_tmp in allowed_agent_for_uid:
                continue
            cand = [a for a, u in decoded_uid.items() if u == uid_tmp]
            best_agent, best_dist = None, float("inf")
            for a in cand:
                idx = self.possible_agents.index(a)
                dist = float(np.linalg.norm(self.uav_positions[idx] - self.loc_ue_list[uid_tmp]))
                if dist < best_dist:
                    best_agent, best_dist = a, dist
            allowed_agent_for_uid[uid_tmp] = best_agent

        collision_agents = sum(max(c - 1, 0) for c in uid_counts.values())
        collision_ratio = collision_agents / max(len(decoded_uid), 1)
        unique_selected_users = len(uid_counts)

        # v3 optional: the same UAV re-serving the same UE in consecutive steps.
        # Without such a term the 25-way UE head has no reason to spread service,
        # and the greedy (argmax) policy collapses onto a handful of UEs -- this is
        # exactly what Phase-0 measured (argmax 0.53 Mb/episode vs 1.10 Mb sampled).
        uid_repeat = {}
        if float(getattr(self, "W_UID_REPEAT", 0.0)) > 0.0:
            uid_repeat = {a: (self._last_uid_by_agent.get(a, -1) == int(u))
                          for a, u in decoded_uid.items()}
            self._last_uid_by_agent = {a: int(u) for a, u in decoded_uid.items()}
        small_task_count, served_count = 0, 0
        service_delay_by_user = np.zeros(self.M, dtype=np.float64)

        zero_cf = {
            "ssr_nojam_suts_per_s": 0.0, "jammer_delta_ssr_suts_per_s": 0.0,
            "jammer_delta_ssr_msuts_per_s": 0.0, "phi_b_nojam_suts_per_s": 0.0,
            "phi_e_nojam_suts_per_s": 0.0, "jammer_delta_phi_b_suts_per_s": 0.0,
            "jammer_delta_phi_b_msuts_per_s": 0.0, "sinr_b_nojam": 0.0, "sinr_e_nojam": 0.0,
            "phi_b_nojam_msuts_per_s": 0.0, "phi_e_nojam_msuts_per_s": 0.0, "ssr_nojam_msuts_per_s": 0.0,
        }

        # v4: a UAV that is skipped (duplicate UE / task too small) used to fly
        # for free -- neither battery nor position changed. That makes "pick a
        # busy UE and do nothing" a zero-cost action, which contradicts the
        # energy model. With this flag the skip branches are charged and moved
        # like any other step. Default 0 keeps every earlier run bit-identical.
        _rv_int = int(getattr(self, "REWARD_VERSION", 1))
        _charge_key = ("uav_v6_charge_on_skip" if _rv_int >= 6 else
                       "uav_v5_charge_on_skip" if _rv_int >= 5 else
                       "uav_v4_charge_on_skip")
        _charge_skip = (_rv_int >= 4 and float(getattr(self, _charge_key, 0.0)) > 0.0)

        for i, agent in enumerate(self.agents):
            if agent not in actions:
                rewards[agent] = 0.0
                continue

            act = np.clip(np.asarray(actions[agent], dtype=np.float32), -1.0, 1.0)
            uid = decoded_uid[agent]
            is_duplicate_uid = uid_counts.get(uid, 1) > 1
            is_allowed_server = allowed_agent_for_uid.get(uid, agent) == agent

            an = (act + 1.0) / 2.0
            tr, dr = float(an[1]), float((np.tanh(float(act[2])) + 1.0) / 2.0)
            sig = lambda x: 1.0 / (1.0 + np.exp(-x))
            if self._use_legacy_action_range:
                off = float(sig(float(act[3])))
                # v12: hard lower bound to prevent semantic-k collapse.
                k = int(round(7 + 13 * sig(float(act[4]))))
            else:
                # L-1: linear map a in [-1,1] -> the full intended interval, so the
                # policy is no longer trapped by the sigmoid cap.
                off = float(self.offload_range_min
                            + (self.offload_range_max - self.offload_range_min) * float(an[3]))
                off = float(np.clip(off, self.offload_range_min, self.offload_range_max))
                k = int(round(self.k_range_min
                              + (self.k_range_max - self.k_range_min) * float(an[4])))
                k = int(np.clip(k, self.k_range_min, self.k_range_max))
            df, theta = self._get_flight_parameters(tr, dr)
            # Flight energy = kinetic energy of the displacement ramped up over one
            # slot:  E_fly = 0.5 * m * ||v||^2 ,  v = df / delta_t   [Joule]
            # The old expression multiplied by t_fly as well, which is
            # dimensionally J*s; it happened to be numerically identical only
            # because delta_t == t_fly == 1.0 s. Now it is correct for any dt.
            _v_fly = df / max(self.delta_t, 1e-9)
            ef = 0.5 * self.m_uav * _v_fly * _v_fly
            ta = max(float(self.task_list[uid] - ptu[uid]), 0.0)
            collision_penalty = 0.0

            if is_duplicate_uid and not is_allowed_server:
                duplicate_penalty = -3.0
                rewards[agent] = duplicate_penalty
                infos[agent].update({
                    "reward_reason": "duplicate_user_selection", "ue_id": uid, "ue_region": int(self.user_region[uid]),
                    "delay": 0.0, "similarity": 0.0, "processed_task": 0.0,
                    "flight_energy": 0.0, "compute_energy": 0.0, "total_energy": 0.0,
                    "offload_ratio": off, "semantic_k": k, "task_available": ta,
                    "rb_bps": 0.0, "re_bps": 0.0, "rsec_bps": 0.0, "sinr_b": 0.0, "sinr_e": 0.0,
                    "jammer_power": self.p_jammer_t, "actual_processed_locally": 0.0,
                    "actual_processed_on_edge": 0.0, "local_energy": 0.0, "t_tr": 0.0,
                    "delay_reward": 0.0, "semantic_penalty": 0.0, "throughput_reward": 0.0,
                    "security_reward": 0.0, "small_task_penalty": 0.0,
                    "collision_penalty": duplicate_penalty, "duplicate_penalty": duplicate_penalty,
                    "uid_selected_count": int(uid_counts.get(uid, 1)), "is_allowed_server": 0,
                    "link_data_available": False,
                })
                infos[agent].update(zero_cf)
                _ef_skip = self._charge_skipped_step(i, ef, df, theta, pp) if _charge_skip else 0.0
                if _ef_skip > 0.0:
                    infos[agent]["flight_energy"] = float(_ef_skip)
                sdl.append(0.0); ssl.append(0.0); stl.append(0.0); sfl.append(float(_ef_skip)); scl.append(0.0); srl.append(0.0); srsec_diag.append(0.0)
                continue

            if ta < 0.1e6:
                small_task_count += 1
                small_penalty = -2.0
                rewards[agent] = float(small_penalty)
                infos[agent].update({
                    "reward_reason": "penalty_small_task", "ue_id": uid, "ue_region": int(self.user_region[uid]),
                    "delay": 0.0, "similarity": 0.0, "processed_task": 0.0,
                    "flight_energy": 0.0, "compute_energy": 0.0, "total_energy": 0.0,
                    "offload_ratio": off, "semantic_k": k, "task_available": ta,
                    "rb_bps": 0.0, "re_bps": 0.0, "rsec_bps": 0.0, "sinr_b": 0.0, "sinr_e": 0.0,
                    "jammer_power": self.p_jammer_t, "actual_processed_locally": 0.0,
                    "actual_processed_on_edge": 0.0, "local_energy": 0.0, "t_tr": 0.0,
                    "delay_reward": 0.0, "semantic_penalty": 0.0, "throughput_reward": 0.0,
                    "security_reward": 0.0, "small_task_penalty": float(small_penalty),
                    "collision_penalty": float(collision_penalty), "uid_selected_count": int(uid_counts.get(uid, 1)),
                    "link_data_available": False,
                })
                infos[agent].update(zero_cf)
                _ef_skip = self._charge_skipped_step(i, ef, df, theta, pp) if _charge_skip else 0.0
                if _ef_skip > 0.0:
                    infos[agent]["flight_energy"] = float(_ef_skip)
                sdl.append(0.0); ssl.append(0.0); stl.append(0.0); sfl.append(float(_ef_skip)); scl.append(0.0); srl.append(0.0); srsec_diag.append(0.0)
                continue

            served_count += 1
            self._last_served_t[uid] = self.step_counter * self.delta_t
            cm = self._calculate_comm_compute(self.uav_positions[i], self.loc_ue_list[uid],
                                              int(self.user_region[uid]), uid, ta, off, k, channel_id=i)
            proc, dly, sim, es = cm["total_processed"], cm["delay"], cm["similarity"], cm["e_server"]
            ptu[uid] += proc
            service_delay_by_user[uid] = dly
            te = float(ef + es)
            # Energy constraint needs the state *after* this step's spend, i.e.
            # what the UAV would have left for the next slot.
            _batt_after = float(np.clip(
                (self.uav_batteries[i] - te) / max(self.e_battery_uav_initial, 1e-9),
                0.0, 1.0))
            r, comps = self._calculate_reward(
                dly, te, sim, proc,
                cm["ssr_suts_per_s"],
                cm.get("semantic_rate_bps", 0.0),
                task_available=ta,
                semantic_k=k,
                similarity_gap=cm.get("similarity_gap", 0.0),
                processed_edge_task=cm.get("actual_processed_on_edge", 0.0),
                processed_local_task=cm.get("actual_processed_locally", 0.0),
                battery_frac=_batt_after,
                transmission_time_s=cm.get("t_tr", 0.0),
                flight_energy_j=ef,
            )
            # v19: weight of the "unique UE" diversity bonus.  Default 0.3 is
            # the historical hard-coded value, so every earlier run is
            # bit-identical; 0.0 removes a term that is constant in practice
            # (measured: +0.3000 from episode 1 to 2000, i.e. zero information)
            # but still accounted for 37 % of the reward magnitude.
            _dw = float(getattr(self, "uav_diversity_w", 0.3))
            diversity_bonus = (_dw if (_dw != 0.0 and uid_counts.get(uid, 1) == 1)
                               else 0.0)
            if bool(getattr(self, "uav_two_rate_mode", False)
                    or getattr(self, "uav_ssr_delay_rate_mode", False)):
                diversity_bonus = 0.0
            rewards[agent] = float(r + diversity_bonus)

            sinr_b_db_val = 10.0 * np.log10(max(cm["sinr_b"], 1e-12))
            snr_nojam_b_db_val = 10.0 * np.log10(max(cm["snr_nojam_b"], 1e-12))
            jammer_loss_db_val = max(snr_nojam_b_db_val - sinr_b_db_val, 0.0)
            is_los_b_val = int(cm["link_meta"].get("is_los_b", 0))
            d_ue_uav_val, d_jam_uav_val = cm["d_ue_uav_m"], cm["d_jam_uav_m"]
            sim_gap_val = cm["similarity_gap"]

            ssl_sinrb_db.append(sinr_b_db_val); ssl_snrnojam.append(snr_nojam_b_db_val)
            ssl_jloss_db.append(jammer_loss_db_val); ssl_k_list.append(k)
            ssl_los_b.append(float(is_los_b_val)); ssl_d_ue_uav.append(d_ue_uav_val)
            ssl_d_jam_uav.append(d_jam_uav_val); ssl_sim_gap.append(sim_gap_val)
            ssl_max_possible_similarity.append(cm["max_possible_similarity"])
            ssl_best_semantic_k.append(cm["best_semantic_k"])

            p_sig_now = float(cm.get("p_sig_b_w", 0.0))
            p_jam_now = float(cm.get("p_jam_b_w", 0.0))
            all_p_sig_b_w.append(p_sig_now)
            all_p_jam_b_w.append(p_jam_now)
            if int(cm.get("is_target_channel", 0)) == 1:
                target_p_sig_b_w.append(p_sig_now)
                target_p_jam_b_w.append(p_jam_now)
                target_sinr_b_db.append(sinr_b_db_val)
                target_snr_nojam_b_db.append(snr_nojam_b_db_val)
                target_jammer_loss_db.append(jammer_loss_db_val)

            infos[agent].update(comps)
            infos[agent].update({
                "diversity_bonus": float(diversity_bonus),
                "rb_bps": cm["rb_bps"], "re_bps": cm["re_bps"], "rsec_bps": cm["rsec_bps"],
                "phi_b_msuts_per_s": cm.get("phi_b_msuts_per_s", 0.0),
                "phi_e_msuts_per_s": cm.get("phi_e_msuts_per_s", 0.0),
                "ssr_suts_per_s": cm.get("ssr_suts_per_s", 0.0),
                "ssr_nojam_suts_per_s": cm.get("ssr_nojam_suts_per_s", 0.0),
                "jammer_delta_ssr_suts_per_s": cm.get("jammer_delta_ssr_suts_per_s", 0.0),
                "jammer_delta_ssr_msuts_per_s": cm.get("jammer_delta_ssr_msuts_per_s", 0.0),
                "phi_b_nojam_suts_per_s": cm.get("phi_b_nojam_suts_per_s", 0.0),
                "phi_e_nojam_suts_per_s": cm.get("phi_e_nojam_suts_per_s", 0.0),
                "jammer_delta_phi_b_suts_per_s": cm.get("jammer_delta_phi_b_suts_per_s", 0.0),
                "jammer_delta_phi_b_msuts_per_s": cm.get("jammer_delta_phi_b_msuts_per_s", 0.0),
                "sinr_b_nojam": cm.get("sinr_b_nojam", 0.0), "sinr_e_nojam": cm.get("sinr_e_nojam", 0.0),
                "phi_b_nojam_msuts_per_s": cm.get("phi_b_nojam_msuts_per_s", 0.0),
                "phi_e_nojam_msuts_per_s": cm.get("phi_e_nojam_msuts_per_s", 0.0),
                "ssr_nojam_msuts_per_s": cm.get("ssr_nojam_msuts_per_s", 0.0),
                "chi_e": cm.get("chi_e", 0.0), "beta_m": cm.get("beta_m", 0.0),
                "channel_id": cm.get("channel_id", i),
                "jammed_channel": cm.get("jammed_channel", getattr(self, "jammed_channel", -1)),
                "sinr_b": cm["sinr_b"], "sinr_e": cm["sinr_e"], "jammer_power": self.p_jammer_t,
                "ue_id": uid, "ue_region": int(self.user_region[uid]), "delay": dly,
                "similarity": sim, "processed_task": proc, "flight_energy": ef,
                "compute_energy": es, "total_energy": te, "offload_ratio": off,
                "semantic_k": k, "task_available": ta,
                "actual_processed_locally": cm["actual_processed_locally"],
                "actual_processed_on_edge": cm["actual_processed_on_edge"],
                "local_energy": cm["e_local"], "t_tr": cm["t_tr"],
                "small_task_penalty": 0.0, "collision_penalty": float(collision_penalty),
                "uid_selected_count": int(uid_counts.get(uid, 1)),
                "max_possible_similarity": cm["max_possible_similarity"],
                "best_semantic_k": cm["best_semantic_k"],
                "sinr_b_db": sinr_b_db_val, "snr_nojam_b_db": snr_nojam_b_db_val,
                "sinr_e_db": cm.get("sinr_e_db", -300.0),
                "snr_nojam_e_db": cm.get("snr_nojam_e_db", -300.0),
                "jammer_loss_db": jammer_loss_db_val, "is_los_b": is_los_b_val,
                "d_ue_uav_m": d_ue_uav_val, "d_jam_uav_m": d_jam_uav_val,
                "similarity_gap": sim_gap_val,
                "p_sig_b_w": cm.get("p_sig_b_w", 0.0),
                "p_jam_b_w": cm.get("p_jam_b_w", 0.0),
                "p_sig_b_dbw": cm.get("p_sig_b_dbw", -300.0),
                "p_jam_b_dbw": cm.get("p_jam_b_dbw", -300.0),
                "jsr_b": cm.get("jsr_b", 0.0), "jsr_b_db": cm.get("jsr_b_db", -300.0),
                "inr_b": cm.get("inr_b", 0.0), "inr_b_db": cm.get("inr_b_db", -300.0),
                "is_target_channel": cm.get("is_target_channel", 0),
                "link_data_available": True,
            })

            sdl.append(dly); ssl.append(sim); stl.append(proc); sfl.append(ef); scl.append(es)
            srl.append(cm["ssr_suts_per_s"]); srsec_diag.append(cm["rsec_bps"])

            if self.uav_batteries[i] < te:
                rewards[agent] = -400.0
                terminations[agent] = True
            else:
                self.uav_batteries[i] -= te
                pp[i, 0] = np.clip(self.uav_positions[i, 0] + df * math.cos(theta), 0.0, self.ground_width)
                pp[i, 1] = np.clip(self.uav_positions[i, 1] + df * math.sin(theta), 0.0, self.ground_length)

        if uid_repeat:
            _w = float(getattr(self, "W_UID_REPEAT", 0.0))
            for _a, _rep in uid_repeat.items():
                if _rep and _a in rewards:
                    rewards[_a] -= _w

        self.uav_positions = pp

        sad = float(np.mean(sdl)) if sdl else 0.0
        stp = float(np.sum(stl)) if stl else 0.0
        if bool(getattr(self, "uav_two_rate_mode", False)
                or getattr(self, "uav_ssr_delay_rate_mode", False)):
            rate_ref = max(float(getattr(self, "uav_v4_team_rate_ref_bps", 5.0e6)), 1e-9)
            rate_weight = float(getattr(self, "W_V4_TEAM_RATE", 1.0))
            team_rate_reward = rate_weight * (stp / max(self.delta_t, 1e-9)) / rate_ref
            for agent in rewards:
                if not terminations.get(agent, False):
                    rewards[agent] += team_rate_reward
                    infos[agent]["throughput_reward"] = team_rate_reward
                    infos[agent]["processed_reward"] = team_rate_reward
                    infos[agent]["v4_objective"] = float(infos[agent].get("v4_objective", 0.0) + team_rate_reward)
                    infos[agent]["team_rate_reward"] = team_rate_reward
        backlog_after_service = float(max(np.sum(self.task_list) - np.sum(ptu), 0.0))
        if bool(getattr(self, "uav_ssr_delay_rate_mode", False)):
            backlog_weight = float(getattr(self, "W_V4_BACKLOG", 0.0))
            backlog_ref = max(float(getattr(self, "uav_v4_backlog_ref_bits", 50.0e6)), 1e-9)
            backlog_penalty = -backlog_weight * backlog_after_service / backlog_ref
            for agent in rewards:
                if not terminations.get(agent, False):
                    rewards[agent] += backlog_penalty
                    infos[agent]["backlog_penalty"] = backlog_penalty
        arrived_bits = float(getattr(self, "_last_arrival_bits", 0.0))
        self._episode_arrived_bits += arrived_bits
        self._episode_processed_bits += stp
        if bool(getattr(self, "uav_ssr_delay_rate_mode", False)):
            target_ratio = float(getattr(self, "uav_v4_arrival_guard_ratio", 0.88))
            guard_weight = float(getattr(self, "W_V4_ARRIVAL_GUARD", 0.0))
            # The first few slots cannot serve 88% of arrivals: only four of
            # twenty-five newly generated user tasks can be chosen. Enforce
            # the service ratio once per episode, when queued work can be
            # recovered, rather than charging an infeasible per-slot target.
            at_end = self.step_counter >= self.T or all(terminations.values())
            service_ratio = self._episode_processed_bits / max(self._episode_arrived_bits, 1e-9)
            arrival_guard_penalty = (-guard_weight * self.T * max(0.0, target_ratio - service_ratio)
                                     if at_end else 0.0)
            for agent in rewards:
                if not terminations.get(agent, False):
                    rewards[agent] += arrival_guard_penalty
                    infos[agent]["processed_deficit_penalty"] = arrival_guard_penalty
                    infos[agent]["arrival_guard_penalty"] = arrival_guard_penalty
        system_deficit_penalty = 0.0
        if (int(getattr(self, "REWARD_VERSION", 1)) == 4
                and not bool(getattr(self, "uav_ssr_delay_rate_mode", False))):
            deficit_weight = float(getattr(self, "W_V4_SYSTEM_DEFICIT", 0.0))
            target_bits = max(float(getattr(self, "uav_v4_system_target_bits", 3.2e6)), 1e-9)
            system_deficit_penalty = -deficit_weight * max(0.0, 1.0 - stp / target_bits)
            for agent in rewards:
                if not terminations.get(agent, False):
                    rewards[agent] += system_deficit_penalty
                    infos[agent]["processed_deficit_penalty"] = system_deficit_penalty
        sas = float(np.mean(ssl)) if ssl else 0.0
        stf = float(np.sum(sfl)) if sfl else 0.0
        stc = float(np.sum(scl)) if scl else 0.0
        str_ = float(np.sum(srl)) if srl else 0.0
        step_rsec_diag = float(np.sum(srsec_diag)) if srsec_diag else 0.0
        small_task_ratio = small_task_count / max(len(decoded_uid), 1)
        served_ratio = served_count / max(len(decoded_uid), 1)

        s_sinrb_db = float(np.mean(ssl_sinrb_db)) if ssl_sinrb_db else 0.0
        s_snrnojam_db = float(np.mean(ssl_snrnojam)) if ssl_snrnojam else 0.0
        s_jloss_db = float(np.mean(ssl_jloss_db)) if ssl_jloss_db else 0.0
        s_semantic_k = float(np.mean(ssl_k_list)) if ssl_k_list else 0.0
        s_los_ratio_b = float(np.mean(ssl_los_b)) if ssl_los_b else 0.0
        s_d_ue_uav = float(np.mean(ssl_d_ue_uav)) if ssl_d_ue_uav else 0.0
        s_d_jam_uav = float(np.mean(ssl_d_jam_uav)) if ssl_d_jam_uav else 0.0
        s_sim_gap = float(np.mean(ssl_sim_gap)) if ssl_sim_gap else 0.0
        s_max_possible_similarity = float(np.mean(ssl_max_possible_similarity)) if ssl_max_possible_similarity else 0.0
        s_best_semantic_k = float(np.mean(ssl_best_semantic_k)) if ssl_best_semantic_k else 0.0

        def _mean_or_zero(xs):
            return float(np.mean(xs)) if len(xs) > 0 else 0.0

        def _db_or_floor(x, floor=-300.0):
            return float(floor) if float(x) <= 0.0 else float(10.0 * np.log10(max(float(x), 1e-30)))

        # all-link average: 用线性功率先平均，再转 dB，避免 dB 直接平均偏差。
        all_p_sig_mean = _mean_or_zero(all_p_sig_b_w)
        all_p_jam_mean = _mean_or_zero(all_p_jam_b_w)
        step_all_p_sig_b_dbw = _db_or_floor(all_p_sig_mean)
        step_all_p_jam_b_dbw = _db_or_floor(all_p_jam_mean)
        step_all_jsr_b_db = _db_or_floor(all_p_jam_mean / max(all_p_sig_mean, 1e-30))
        step_all_inr_b_db = _db_or_floor(all_p_jam_mean / max(self.noise_power, 1e-30))

        # target-link average: 只统计被 jammer 实际攻击的 UAV 子信道。
        target_count = int(len(target_p_sig_b_w))
        if target_count > 0:
            target_p_sig_mean = _mean_or_zero(target_p_sig_b_w)
            target_p_jam_mean = _mean_or_zero(target_p_jam_b_w)
            step_target_p_sig_b_dbw = _db_or_floor(target_p_sig_mean)
            step_target_p_jam_b_dbw = _db_or_floor(target_p_jam_mean)
            step_target_jsr_b_db = _db_or_floor(target_p_jam_mean / max(target_p_sig_mean, 1e-30))
            step_target_inr_b_db = _db_or_floor(target_p_jam_mean / max(self.noise_power, 1e-30))
            step_target_sinr_b_db = _mean_or_zero(target_sinr_b_db)
            step_target_snr_nojam_b_db = _mean_or_zero(target_snr_nojam_b_db)
            step_target_jammer_loss_db = _mean_or_zero(target_jammer_loss_db)
        else:
            step_target_p_sig_b_dbw = -300.0
            step_target_p_jam_b_dbw = -300.0
            step_target_jsr_b_db = -300.0
            step_target_inr_b_db = -300.0
            step_target_sinr_b_db = 0.0
            step_target_snr_nojam_b_db = 0.0
            step_target_jammer_loss_db = 0.0

        link_diag = {}
        if getattr(self, "debug_link", False) and self.link_debug_stats["count"] > 0:
            st = self.link_debug_stats
            cnt = max(st["count"], 1)
            def safe_mean(x):
                return float(np.mean(x)) if len(x) > 0 else 0.0
            def safe_log10_mean(x):
                arr = np.maximum(np.asarray(x, dtype=np.float64), 1e-30)
                return float(np.mean(np.log10(arr))) if arr.size > 0 else -30.0
            link_diag = {
                "link_avg_log10_gb": safe_log10_mean(st["gb_list"]),
                "link_avg_log10_ge": safe_log10_mean(st["ge_list"]),
                "link_avg_log10_gjb": safe_log10_mean(st["gjb_list"]),
                "link_avg_log10_gje": safe_log10_mean(st["gje_list"]),
                "link_avg_sinr_b": safe_mean(st["sinrb_list"]),
                "link_avg_sinr_e": safe_mean(st["sinre_list"]),
                "link_avg_rb_mbps": safe_mean(st["rb_list"]),
                "link_avg_re_mbps": safe_mean(st["re_list"]),
                "link_avg_rsec_mbps": safe_mean(st["rsec_list"]),
                "link_rsec_positive_ratio": float(st["rsec_positive"] / cnt),
            }
            self._reset_link_debug_stats()

        for a in infos:
            infos[a].update({
                "step_avg_delay": sad, "step_total_throughput": stp,
                "step_arrived_bits": arrived_bits,
                "step_backlog_after_service_bits": backlog_after_service,
                "step_selected_available_bits": float(sum(
                    float(inf.get("task_available", 0.0)) for inf in infos.values()
                    if inf.get("link_data_available", False))),
                "step_avg_similarity": sas, "step_total_flight_energy": stf,
                "step_total_compute_energy": stc, "step_total_ssr_suts_per_s": str_,
                "step_total_rsec_bps_diag": step_rsec_diag,
                "jammer_power": self.p_jammer_t, "jammed_channel": int(getattr(self, "jammed_channel", -1)),
                "step_avg_max_possible_similarity": s_max_possible_similarity,
                "step_avg_best_semantic_k": s_best_semantic_k,
                "collision_ratio": float(collision_ratio), "duplicate_ratio": float(collision_ratio),
                "duplicate_count": int(collision_agents), "unique_selected_users": int(unique_selected_users),
                "small_task_ratio": float(small_task_ratio), "served_ratio": float(served_ratio),
                "step_avg_sinr_b_db": s_sinrb_db, "step_avg_snr_nojam_b_db": s_snrnojam_db,
                "step_avg_jloss_db": s_jloss_db, "step_avg_semantic_k": s_semantic_k,
                "step_los_ratio_b": s_los_ratio_b, "step_avg_d_ue_uav_m": s_d_ue_uav,
                "step_avg_d_jam_uav_m": s_d_jam_uav, "step_avg_similarity_gap": s_sim_gap,
                # compatible old names: all-link physical diagnosis
                "step_avg_p_sig_b_dbw": step_all_p_sig_b_dbw,
                "step_avg_p_jam_b_dbw": step_all_p_jam_b_dbw,
                "step_avg_jsr_b_db": step_all_jsr_b_db,
                "step_avg_inr_b_db": step_all_inr_b_db,
                # clearer all-link names
                "step_all_p_sig_b_dbw": step_all_p_sig_b_dbw,
                "step_all_p_jam_b_dbw": step_all_p_jam_b_dbw,
                "step_all_jsr_b_db": step_all_jsr_b_db,
                "step_all_inr_b_db": step_all_inr_b_db,
                # target-link physical diagnosis
                "step_target_p_sig_b_dbw": step_target_p_sig_b_dbw,
                "step_target_p_jam_b_dbw": step_target_p_jam_b_dbw,
                "step_target_jsr_b_db": step_target_jsr_b_db,
                "step_target_inr_b_db": step_target_inr_b_db,
                "step_target_sinr_b_db": step_target_sinr_b_db,
                "step_target_snr_nojam_b_db": step_target_snr_nojam_b_db,
                "step_target_jammer_loss_db": step_target_jammer_loss_db,
                "step_target_attack_count": target_count,
            })
            infos[a].update(link_diag)

        completed_tasks, completed_delay_sum_s = 0, 0.0
        completed_service_time_sum_s = 0.0
        # v13 bookkeeping.  `_record_task_service` needs to know which agent owns
        # a user so the retired task's bits are credited to the link that carried
        # them.  `allowed_agent_for_uid` is exactly that map: when two UAVs pick
        # the same UE the nearest one wins, and only one link is charged.
        _gput_on = float(getattr(self, "W_V13_GPUT", 0.0)) != 0.0
        if _gput_on:
            self._step_on_time_bits = {a: 0.0 for a in self.agents}
            self._serving_agent_by_uid = {
                int(_u): _a for _u, _a in allowed_agent_for_uid.items() if _a is not None}
        for uid, served_bits in enumerate(ptu):
            if served_bits > 0.0:
                finish_s = (self.step_counter - 1) * self.delta_t + service_delay_by_user[uid]
                count, delay_sum = self._record_task_service(uid, served_bits, finish_s)
                completed_tasks += count
                completed_delay_sum_s += delay_sum
                completed_service_time_sum_s += count * service_delay_by_user[uid]
        self._episode_tasks_completed += completed_tasks
        self._episode_task_delay_sum_s += completed_delay_sum_s
        arrived_tasks = self.M * self.step_counter
        unfinished_tasks = sum(len(q) for q in self._task_batches)
        task_time_cost_s = (unfinished_tasks * self.delta_t
                            + completed_service_time_sum_s)
        queue_delay_reward = 0.0
        if bool(getattr(self, "uav_queue_delay_reward_mode", False)):
            # Decoupled from the legacy delay-rate arm so the same term can be
            # used on top of the v4 three-objective branch, with or without LLM
            # priors.  Default 0 keeps every earlier run bit-identical.
            delay_weight = float(getattr(self, "W_V4_DLY", 0.0))
            delay_ref = max(float(getattr(self, "uav_queue_delay_ref_s", 10.0)), 1e-9)
            queue_delay_reward = -delay_weight * task_time_cost_s / (self.M * delay_ref)
            for agent in rewards:
                if not terminations.get(agent, False):
                    rewards[agent] += queue_delay_reward
                    infos[agent]["delay_reward"] = queue_delay_reward
                    infos[agent]["v4_objective"] = float(
                        infos[agent].get("v4_objective", 0.0) + queue_delay_reward)
        if _gput_on:
            # v13: the objective is the on-time goodput and nothing else.  Bits
            # of tasks that have not retired yet, or that retired past the
            # deadline, contribute zero, so "serve less, serve faster" loses
            # points instead of winning them.  Reported under the existing
            # `throughput_reward` key so the CSV column keeps its meaning as
            # "the throughput objective this run is maximising".
            if os.environ.get("DBG_V13") and not getattr(self, "_dbg_v13_done", False):
                self._dbg_v13_done = True
                print(f"[DBG_V13] step={self.step_counter} agents={len(self.agents)} "
                      f"uid_map={len(self._serving_agent_by_uid)} "
                      f"on_time_bits={sum(self._step_on_time_bits.values()):.1f} "
                      f"ref={float(getattr(self, 'uav_v13_ref_bits', 0.0)):.0f} "
                      f"W={float(getattr(self, 'W_V13_GPUT', 0.0))}")
            _gput_ref = max(float(getattr(self, "uav_v13_ref_bits", 0.38e6)), 1e-9)
            for agent in self.agents:
                gp_bits = float(self._step_on_time_bits.get(agent, 0.0))
                gp_term = float(getattr(self, "W_V13_GPUT", 0.0)) * float(
                    np.clip(gp_bits / _gput_ref, 0.0, 2.0))
                self._episode_on_time_bits += gp_bits
                if agent in rewards:
                    rewards[agent] += gp_term
                if agent in infos:
                    infos[agent]["throughput_reward"] = gp_term
                    infos[agent]["goodput_bits"] = gp_bits
                    infos[agent]["v4_objective"] = float(
                        infos[agent].get("v4_objective", 0.0) + gp_term)
        _comp_w = float(getattr(self, "W_V13_COMP", 0.0))
        if _comp_w != 0.0:
            # Hinge on the cumulative completion fraction.  The goodput is a
            # level, so "serve only the freshest task, ignore the backlog" raises
            # it; this makes the missing work cost something.  Zero once the
            # target is met, so there is no incentive to over-serve.
            _comp_target = float(getattr(self, "uav_v13_comp_target", 0.90))
            _comp_now = self._episode_tasks_completed / max(arrived_tasks, 1)
            comp_penalty = -_comp_w * max(0.0, _comp_target - _comp_now)
            for agent in rewards:
                if terminations.get(agent, False):
                    continue
                rewards[agent] += comp_penalty
                if agent in infos:
                    infos[agent]["completion_penalty"] = comp_penalty
        for info in infos.values():
            info["step_completed_tasks"] = completed_tasks
            info["step_completed_task_delay_sum_s"] = completed_delay_sum_s
            info["step_arrived_tasks"] = self.M
            info["episode_completed_tasks"] = self._episode_tasks_completed
            info["episode_unfinished_tasks"] = unfinished_tasks
            info["episode_mean_completed_task_sojourn_s"] = (
                self._episode_task_delay_sum_s / max(self._episode_tasks_completed, 1))
            info["episode_task_completion_fraction"] = (
                self._episode_tasks_completed / max(arrived_tasks, 1))
            info["step_task_time_cost_s"] = task_time_cost_s
            info["queue_delay_reward"] = queue_delay_reward
        self.task_list -= ptu
        self.task_list = np.maximum(0.0, self.task_list)

        for a in self.agents[:]:
            if terminations.get(a, False):
                self.agents.remove(a)

        for u in range(self.M):
            th = self.rng.random() * 2.0 * math.pi
            du = self.rng.random() * self.delta_t * self.v_ue
            nx = np.clip(self.loc_ue_list[u, 0] + math.cos(th)*du, 0.0, self.ground_width)
            ny = np.clip(self.loc_ue_list[u, 1] + math.sin(th)*du, 0.0, self.ground_length)
            ny = min(ny, self.coastline_y) if self.user_region[u] == 0 else max(ny, self.coastline_y)
            self.loc_ue_list[u] = [nx, ny]

        self._generate_new_tasks()

        if not self.agents or self.step_counter >= self.T:
            terminations = {a: True for a in self.possible_agents}
            if self.step_counter >= self.T:
                truncations = {a: True for a in self.possible_agents}
            # Tail diagnostics (2026-12-10): report the sojourn distribution of the
            # tasks that actually completed this episode.  A mean cannot answer
            # "gp@theta" (fraction of tasks served within theta seconds), and the
            # v10 study showed two schedules with the same mean can differ by 18 pp
            # at 0.3 s -- so the mean is the wrong summary for a deadline objective.
            _sjs = np.asarray(getattr(self, "_completed_sojourns", None) or [], dtype=float)
            if _sjs.size:
                _q = np.percentile(_sjs, [50.0, 90.0, 95.0, 99.0])
                _tail = {
                    "episode_sojourn_p50_s": float(_q[0]),
                    "episode_sojourn_p90_s": float(_q[1]),
                    "episode_sojourn_p95_s": float(_q[2]),
                    "episode_sojourn_p99_s": float(_q[3]),
                    "episode_sojourn_max_s": float(_sjs.max()),
                    "episode_sojourn_frac_le_1s": float((_sjs <= 1.0).mean()),
                    "episode_sojourn_frac_le_2s": float((_sjs <= 2.0).mean()),
                    "episode_sojourn_frac_le_3s": float((_sjs <= 3.0).mean()),
                    "episode_sojourn_sample_n": int(_sjs.size),
                }
                for _a in self.possible_agents:
                    infos.setdefault(_a, {}).update(_tail)
            for a in self.possible_agents:
                rewards.setdefault(a, 0.0)
                infos.setdefault(a, {})

        return self._get_obs(), rewards, terminations, truncations, infos

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _reset_link_debug_stats(self):
        self.link_debug_stats = {
            "count": 0, "gb_list": [], "ge_list": [], "gjb_list": [], "gje_list": [],
            "sinrb_list": [], "sinre_list": [], "rb_list": [], "re_list": [],
            "rsec_list": [], "rsec_positive": 0,
        }

    def close(self):
        pass

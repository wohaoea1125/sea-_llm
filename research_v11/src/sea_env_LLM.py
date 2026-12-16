"""
sea_env_LLM.py
==============
LLM-enabled wrapper for the original sea_env_noLLM.MultiUAVEnv.

What this file changes:
1. Keeps the original physical channel, reward, UAV movement, jammer execution and Eve random motion.
2. Replaces uniform UAV priors with LLM-generated UE service priors when --use_llm is enabled.
3. Replaces zero jammer macro plan with LLM-generated target_channel/movement/power prior.
4. Eve remains random exactly as in the original environment; no LLM assistance for Eve.
"""

import math
from typing import Any, Dict, Optional

import numpy as np

from sea_env_noLLM import MultiUAVEnv as _BaseMultiUAVEnv
from llm_joint_planner import LLMJointPlanner, UniformPriorPlanner


# ---------------------------------------------------------------------------
# Placebo prior (ablation control; default OFF, selected by --llm_prior_mode)
# ---------------------------------------------------------------------------
# The real LLM emits one num_users-D UE-service distribution per UAV, and it is
# NOT close to uniform: pooled over the three real runs (run78/79/80, 6000
# episodes) the mean entropy is 1.531 nat against the uniform ceiling of
# ln(25)=3.219, i.e. the prior is effectively concentrated on ~4.6 of 25 UEs.
#
# Why the placebo must match that entropy instead of just being "random":
#   * Uniform-random priors (Dirichlet(1), H~3.2) are so soft that mixing them
#     at alpha_prior=0.2 and regularising with beta_kl barely moves the actor,
#     so the placebo arm silently collapses onto the no-LLM arm.
#   * Random one-hot priors (H=0) are sharper than the real thing and drag the
#     actor onto an arbitrary UE, which can be worse than no prior at all.
# Both cases would misstate "how much does an extra prior *channel* buy us",
# which is the quantity this ablation is meant to hold fixed. So we sample the
# target entropy from the empirical quantile function of the real priors and
# then draw a Dirichlet whose expected entropy equals it: identical sharpness,
# identical concentration, only the *identity* of the favoured UEs is random.
_PLACEBO_ENTROPY_QUANTILES = (
    0.0, 0.3200, 0.5368, 0.6905, 0.8047, 0.9318, 1.0297, 1.1218, 1.2173,
    1.2973, 1.3831, 1.4704, 1.5571, 1.6591, 1.8237, 2.0110, 2.3773, 2.5849,
    2.9277, 3.2189, 3.2189,
)

# Mass given to the last ranked candidate when the prior is rebuilt from its
# ranking (--prior_rank_top1 > 0).  Small but non-zero: the tail keeps every
# user reachable, which is what v55 lacked (3.3 of 25 users had any mass).
_PRIOR_RANK_TAIL = 0.02


def _digamma(x: float) -> float:
    """Digamma via recurrence + asymptotic series (avoids a scipy dependency)."""
    x = float(x)
    acc = 0.0
    while x < 6.0:
        acc -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    acc += (math.log(x) - 0.5 * inv
            - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0
                                                               - inv2 * (1.0 / 240.0 - inv2 / 132.0)))))
    return acc


def _dirichlet_mean_entropy(alpha: float, k: int) -> float:
    """E[H(p)] for p ~ Dirichlet(alpha, ..., alpha) with k components."""
    return _digamma(k * alpha + 1.0) - _digamma(alpha + 1.0)


def _solve_dirichlet_alpha(target_h: float, k: int, iters: int = 80) -> float:
    """Concentration that reproduces a requested mean entropy (monotone in alpha)."""
    lo, hi = 1e-4, 1e3
    if target_h <= _dirichlet_mean_entropy(lo, k):
        return lo
    if target_h >= _dirichlet_mean_entropy(hi, k):
        return hi
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if _dirichlet_mean_entropy(mid, k) < target_h:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


class MultiUAVEnv(_BaseMultiUAVEnv):
    def __init__(
        self,
        *args,
        use_llm: bool = False,
        use_llm_uav: Optional[bool] = None,
        use_llm_jammer: Optional[bool] = None,
        llm_model: str = "gpt-4o-mini",
        llm_base_url: str = "",
        llm_api_key_env: str = "OPENAI_API_KEY",
        llm_update_interval: int = 20,
        llm_warmup_episodes: int = 0,
        llm_delay_episodes: int = 0,
        llm_max_retries: int = 3,
        llm_temperature: float = 0.2,
        llm_max_tokens: int = 2600,
        llm_timeout: float = 60.0,
        llm_debug: bool = True,
        llm_prior_mode: str = "real",
        llm_placebo_seed: int = 0,
        llm_placebo_entropy: float = -1.0,
        prior_rank_top1: float = 0.0,
        prior_rank_topk: int = 5,
        prior_mutex_dist: float = 0.0,
        **kwargs,
    ):
        # These must exist before _BaseMultiUAVEnv.__init__ calls reset(),
        # because reset() dispatches to this subclass's _update_policy_priors().
        self.use_llm_uav = bool(use_llm if use_llm_uav is None else use_llm_uav)
        self.use_llm_jammer = bool(use_llm if use_llm_jammer is None else use_llm_jammer)
        self.use_llm = self.use_llm_uav or self.use_llm_jammer
        self.llm_model = str(llm_model)
        self.llm_base_url = str(llm_base_url or "")
        self.llm_api_key_env = str(llm_api_key_env or "OPENAI_API_KEY")
        self.llm_update_interval = int(llm_update_interval)
        self.llm_warmup_episodes = int(llm_warmup_episodes)
        # Warm start: no LLM call (hence no API cost) for the first N episodes.
        self.llm_delay_episodes = int(llm_delay_episodes)
        self.llm_max_retries = int(llm_max_retries)
        self.llm_temperature = float(llm_temperature)
        self.llm_max_tokens = int(llm_max_tokens)
        self.llm_timeout = float(llm_timeout)
        self.llm_debug = bool(llm_debug)
        # Placebo-prior control. Stored before super().__init__() because reset()
        # calls _update_policy_priors() on the way in.
        self.llm_prior_mode = str(llm_prior_mode or "real").lower()
        if self.llm_prior_mode not in ("real", "placebo"):
            raise ValueError(f"llm_prior_mode must be 'real' or 'placebo', got {llm_prior_mode!r}")
        self._placebo_seed_base = int(llm_placebo_seed)
        self._placebo_fixed_entropy = float(llm_placebo_entropy)
        # ---- Rank-shaped prior (2026-12-14) -------------------------------
        # The LLM's absolute probabilities are not a usable knob: the same
        # intent produced eff_n 2.6 (v55), 5.4 (v56) and 18.1 (v63), and 59.5 %
        # of v63's priors were killed by the entropy gate.  Its ORDERING is the
        # information we actually want, so this keeps the ordering, discards the
        # numbers, and re-allocates mass geometrically from prior_rank_top1 down
        # to _PRIOR_RANK_TAIL; everyone else shares the leftover evenly.
        # prior_rank_top1 <= 0 disables the whole thing -> legacy bit-identical.
        self.prior_rank_top1 = float(prior_rank_top1)
        self.prior_rank_topk = int(prior_rank_topk)
        if not (0.0 <= self.prior_rank_top1 < 1.0):
            raise ValueError(
                f"prior_rank_top1 must be in [0, 1), got {self.prior_rank_top1}")
        if self.prior_rank_top1 > 0.0 and self.prior_rank_topk < 1:
            raise ValueError(
                f"prior_rank_topk must be >= 1 when prior_rank_top1 > 0, "
                f"got {self.prior_rank_topk}")
        # Cross-agent conflict resolution, default off (0.0 -> bit-identical).
        #
        # Why this exists: prompt line "片区不重叠，不会撞车，不用猜别的机选谁"
        # tells the planner it never has to coordinate, and on disk 34.1 % of the
        # recorded rounds have all four UAVs' argmax on the SAME user.  Execution
        # never collides because step() resolves duplicates by distance
        # (allowed_agent_for_uid), which means the loser's preferred user is taken
        # and it is silently pushed onto its second choice -- the planner never
        # learns this.  With this knob each prior's top-1 is swapped onto the
        # best-ranked user that the UAV actually owns (nearest-wins, exactly the
        # rule the environment already uses).  Masses are permuted, never
        # rescaled, so the width (eff_n) is unchanged.
        self.prior_mutex_dist = float(prior_mutex_dist)
        if self.prior_mutex_dist < 0.0:
            raise ValueError(
                f"prior_mutex_dist must be >= 0, got {self.prior_mutex_dist}")
        self._llm_ready = False
        self.current_episode = 0

        super().__init__(*args, **kwargs)

        # Override the No-LLM planner set by the base environment.
        self.prior_update_interval = max(1, int(self.llm_update_interval))
        use_local_llm = bool(kwargs.get("use_local_llm", False))

        if self.use_llm and self.llm_prior_mode != "placebo":
            # Feed the LIVE reward weights into the prompt. Previously the planner
            # fell back to a hard-coded 7-month-old dict, so it was told
            # W_PROCESSED=6.6 / W_DELAY=1.8 / W_SECURITY=1.7 while training ran
            # 5.0 / 2.6 / 2.21, and it never learned about W_K_HIGH at all.
            live_rw = {}
            for name in getattr(self, "_REWARD_WEIGHT_NAMES", []):
                val = getattr(self, name, None)
                if isinstance(val, (int, float)):
                    live_rw[name] = float(val)
            k_lo = int(self.k_range_min) if getattr(self, "k_range_min", None) is not None else 1
            k_hi = int(self.k_range_max) if getattr(self, "k_range_max", None) is not None else 20
            self.llm_joint_planner = LLMJointPlanner(
                num_users=self.M,
                num_uavs=self.N,
                model=self.llm_model,
                use_local_llm=use_local_llm,
                base_url=self.llm_base_url,
                api_key_env=self.llm_api_key_env,
                temperature=self.llm_temperature,
                max_tokens=self.llm_max_tokens,
                timeout=self.llm_timeout,
                debug=self.llm_debug,
                reward_weights=live_rw,
                reward_version=int(getattr(self, "REWARD_VERSION", 3)),
                k_range=(k_lo, k_hi),
                sim_floor=float(getattr(self, "uav_similarity_floor", 0.91)),
                sim_target=float(getattr(self, "uav_similarity_target", 0.93)),
                k_soft_high=float(getattr(self, "uav_k_soft_high", 14.5)),
                use_llm_uav=self.use_llm_uav,
                use_llm_jammer=self.use_llm_jammer,
            )
            _interval = max(1, int(self.prior_update_interval))
            _calls_per_ep = 1 + max(0, (int(self.T) - 2) // _interval)
            print(
                f"[INFO] LLM assistance enabled: update_interval={_interval} slots, "
                f"cadence={_calls_per_ep} call(s)/{int(self.T)}-slot episode "
                f"(first at step 0, then every {_interval} slots), "
                f"model={self.llm_model}, Eve=random, "
                f"prompt weights from live config (REWARD_VERSION="
                f"{int(getattr(self, 'REWARD_VERSION', 3))})"
            )
            if _calls_per_ep > 2:
                print(f"[LLM-WARN] {_calls_per_ep} calls/episode: update_interval="
                      f"{_interval} is shorter than half an episode; this burns quota "
                      f"without adding information.")
        elif self.use_llm:
            # Placebo arm: no LLM is constructed and no HTTP call is ever made,
            # but the prior channel itself is kept alive (alpha_prior mixing and
            # beta_kl KL are unchanged), so the only difference from the real arm
            # is that the priors carry no information about *which* UE to serve.
            self.llm_joint_planner = UniformPriorPlanner(num_users=self.M)
            src = ("fixed H=%.3f" % self._placebo_fixed_entropy
                   if self._placebo_fixed_entropy >= 0 else
                   "empirical H grid [%.2f, %.2f]" % (_PLACEBO_ENTROPY_QUANTILES[0],
                                                      _PLACEBO_ENTROPY_QUANTILES[-1]))
            print(
                f"[INFO] LLM prior mode = PLACEBO (entropy-matched Dirichlet, "
                f"{src}, seed={self._placebo_seed_base}). No LLM calls; "
                f"alpha_prior/beta_kl schedule identical to the real arm."
            )
        else:
            self.llm_joint_planner = UniformPriorPlanner(num_users=self.M)
            print("[INFO] LLM assistance disabled: uniform UAV priors, zero jammer macro plan, Eve=random")

        if self.prior_rank_top1 > 0.0:
            print(
                f"[INFO] prior re-shaped from ranking: top1={self.prior_rank_top1:.3f}, "
                f"topk={self.prior_rank_topk}, tail={_PRIOR_RANK_TAIL:g}, "
                f"remaining users share the rest evenly"
            )
        if self.prior_mutex_dist > 0.0:
            print(
                "[INFO] prior argmax de-conflicted: greedy assignment by how "
                "strongly each UAV wants its own top-1, ties broken by distance; "
                "probabilities are permuted, so the width is unchanged"
            )
        self._llm_ready = True
        self._update_policy_priors()

    def _fallback_policy_priors(self):
        uniform = np.ones(self.M, dtype=np.float32) / max(self.M, 1)
        for a in self.possible_agents:
            self.llm_priors[a] = uniform.copy()
        self.jammer_macro_plan = {
            "theta": 0.0,
            "angle": 0.0,
            "distance": 0.0,
            "power": 0.0,
            "power_ratio": 0.0,
            "target_channel": 0,
        }

    def set_current_episode(self, episode: int):
        self.current_episode = int(episode)

    def _placebo_policy_priors(self):
        """Entropy-matched random priors: same shape / same sharpness, no information.

        Called from reset() once per episode, i.e. at exactly the cadence at
        which the real planner is invoked (llm_update_interval > max_steps, so
        step() never refreshes priors).

        Two details that matter for a clean comparison:
        * A dedicated Generator is used. Reusing self.rng would advance the
          environment's channel/task RNG and break the per-episode pairing with
          the real and no-LLM arms.
        * The target entropy is drawn from the empirical quantile function of
          the REAL priors (pooled run78/79/80), so the placebo reproduces both
          the mean and the episode-to-episode spread of prior sharpness.
        """
        k = int(self.M)
        ep = int(getattr(self, "current_episode", 0))
        rng = np.random.default_rng(self._placebo_seed_base * 1_000_003 + ep + 1)

        if self._placebo_fixed_entropy >= 0:
            h_target = float(self._placebo_fixed_entropy)
        else:
            curve = _PLACEBO_ENTROPY_QUANTILES
            pos = float(rng.random()) * (len(curve) - 1)
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, len(curve) - 1)
            frac = pos - i0
            h_target = float(curve[i0] * (1.0 - frac) + curve[i1] * frac)

        h_target = float(np.clip(h_target, 0.02, 0.995 * math.log(k)))
        alpha = _solve_dirichlet_alpha(h_target, k)
        conc = np.full(k, alpha, dtype=np.float64)

        realized = 0.0
        for aid in self.possible_agents:
            p = rng.dirichlet(conc).astype(np.float32)
            p = np.maximum(p, 0.0)
            s = float(p.sum())
            p = (p / s).astype(np.float32) if s > 1e-8 else np.full(k, 1.0 / k, np.float32)
            self.llm_priors[aid] = p
            realized -= float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
        realized /= max(len(self.possible_agents), 1)

        # The jammer macro plan is inert in this codebase (jammer_llm_prior_beta=0
        # and jammer_use_llm_in_state=false), so zeros match the real arm's effect.
        self.jammer_macro_plan = {
            "theta": 0.0, "angle": 0.0, "distance": 0.0,
            "power": 0.0, "power_ratio": 0.0, "target_channel": 0,
        }

        if self.llm_debug and ep % 50 == 0:
            print(f"[PLACEBO] ep={ep} H_target={h_target:.3f} alpha={alpha:.4f} "
                  f"H_realized={realized:.3f}")

    def _build_llm_env_state(self) -> Dict[str, Any]:
        """Build a compact, human-readable state for the LLM.

        Design notes (2026-11-24 rewrite):
        - Dropped x/y coordinates: the LLM reasons on distances, and the raw
          coordinates cost ~400 chars of prompt for no decision value.
        - Dropped the uav_objective / jammer_objective lists: they were
          duplicated verbatim from the system prompt on every call.
        - Distances rounded to integers (0.1 m precision is meaningless here).
        - candidate_hint → `responsibility_zone_for_uav` (2026-12-12). The old
          distinct-rank-1 top-8 lists still overlapped heavily, because `score`
          is dominated by the global backlog term: the four-way union covered
          only 55 % of the UEs, so half the users had no owner at all and their
          backlog compounded for the whole episode.
        """
        users = []
        for u in range(self.M):
            user_xy = self.loc_ue_list[u]
            dist_to_uavs = [
                int(round(float(np.linalg.norm(self.uav_positions[i] - user_xy))))
                for i in range(self.N)
            ]
            users.append({
                "id": int(u),
                "region": "land" if int(self.user_region[u]) == 0 else "sea",
                # Backlog, not "this step's task": the queue is what the delay term
                # punishes, and it was invisible to the LLM until 2026-12-11.
                "backlog_mbits": round(float(self.task_list[u] / 1e6), 2),
                "blocked": bool(self.block_flag_list[u]),
                "dist_to_uavs_m": dist_to_uavs,
                "dist_to_jammer_m": int(round(float(np.linalg.norm(user_xy - self.loc_jammer)))),
                "dist_to_eve_m": int(round(float(np.linalg.norm(user_xy - self.loc_eve)))),
            })

        uavs = []
        _batt0 = float(getattr(self, "e_battery_uav_initial", 0.0) or 0.0)
        for i in range(self.N):
            uav_xy = self.uav_positions[i]
            uavs.append({
                "id": int(i),
                # Percent, because "1250 J" means nothing without the initial value.
                "battery_pct": (int(round(100.0 * float(self.uav_batteries[i]) / _batt0))
                                if _batt0 > 0 else 100),
                "is_current_jammed_channel": int(i) == int(getattr(self, "jammed_channel", -1)),
                "dist_to_jammer_m": int(round(float(np.linalg.norm(uav_xy - self.loc_jammer)))),
                "dist_to_eve_m": int(round(float(np.linalg.norm(uav_xy - self.loc_eve)))),
            })

        # Cheap heuristic ranking, only to save the LLM arithmetic.
        # Larger score = better for the UAV: big task, near, far from Eve, not blocked.
        score = np.zeros((self.N, self.M), dtype=np.float64)
        dist = np.zeros((self.N, self.M), dtype=np.float64)
        for i in range(self.N):
            for u in range(self.M):
                d = float(np.linalg.norm(self.uav_positions[i] - self.loc_ue_list[u]))
                dist[i, u] = d
                task = float(self.task_list[u] / 1e6)
                eve_d = float(np.linalg.norm(self.loc_ue_list[u] - self.loc_eve))
                blocked_pen = 0.25 if int(self.block_flag_list[u]) == 1 and int(self.user_region[u]) == 0 else 0.0
                score[i, u] = 1.2 * task - 0.0025 * d + 0.0008 * eve_d - blocked_pen

        # ---- Responsibility zone (Voronoi), NOT a top-8 candidate list ----
        # 2026-12-12 fix. The old version gave every UAV its own top-8 by `score`,
        # and because `score` is dominated by the global task term the four lists
        # overlapped heavily: the union covered only ~55 % of the UEs. Everything
        # outside the union had its prior squeezed by (1-alpha), so those UEs went
        # unserved for the whole episode. Measured on v55: coverage 18.7/25 UEs,
        # end-of-episode backlog 82.9 vs 41.1 Mb, completion 0.789 vs 0.894,
        # throughput -11.7 %. Assigning each UE to its NEAREST UAV makes the four
        # zones disjoint and their union exactly the whole user set, so nothing can
        # be systematically dropped while the spatial separation is preserved.
        owner = dist.argmin(axis=0)
        zones = {i: [] for i in range(self.N)}
        for u in range(self.M):
            zones[int(owner[u])].append(int(u))
        cap = int(np.ceil(self.M / max(self.N, 1))) + 2
        for _ in range(self.M):  # rebalance one UE at a time; never empties a zone
            big = max(zones, key=lambda i: len(zones[i]))
            if len(zones[big]) <= cap:
                break
            small = min(zones, key=lambda i: len(zones[i]))
            if small == big or len(zones[small]) >= len(zones[big]) - 1:
                break
            far = max(zones[big], key=lambda u: dist[big, u])
            zones[big].remove(far)
            zones[small].append(far)

        zone_hint = {}
        for i in range(self.N):
            # Inside a zone order by priority (backlog-dominated score); the ids
            # stay the only thing published, because `score` ignores battery.
            zone_hint[f"uav_{i}"] = sorted(zones[i], key=lambda u: -score[i, u])

        _max_steps = int(getattr(self, "max_episode_steps", 0) or 80)
        return {
            "step": int(self.step_counter),
            "steps_left": max(0, _max_steps - int(self.step_counter)),
            # 2026-12-14: the prompt's "前半集/后半集" rule was hard-coded at
            # steps_left > 40, which is exactly half of an 80-slot episode and
            # therefore never true when the episode is shortened to 40 slots.
            # Publishing the length lets the prompt stay horizon-agnostic.
            "episode_len": int(max(_max_steps, 1)),
            "map_size_m": float(self.ground_width),
            "coastline_y_m": float(self.coastline_y),
            "uavs": uavs,
            "users": users,
            "responsibility_zone_for_uav": zone_hint,
            "jammer": {
                "x": int(round(float(self.loc_jammer[0]))),
                "y": int(round(float(self.loc_jammer[1]))),
                "power_ratio": round(float(self.p_jammer_t / max(self.p_jammer_max, 1e-12)), 3),
                "current_jammed_channel": int(getattr(self, "jammed_channel", -1)),
            },
            "eve": {
                "x": int(round(float(self.loc_eve[0]))),
                "y": int(round(float(self.loc_eve[1]))),
            },
        }

    def _rank_shaped_prior(self, p: np.ndarray) -> np.ndarray:
        """Rebuild a prior from its RANKING only, at a width we control.

        Why not use the LLM's numbers directly: on disk the same "give 3-5
        candidates a higher probability" instruction produced eff_n 2.62
        (v55, 3.3/25 users non-zero), 5.37 (v56) and 18.13 (v63, where the
        entropy gate then threw away 59.5 % of the priors).  The ordering is
        stable, the sharpness is not -- so keep the ordering and set the
        sharpness here.

        Only candidates the planner actually named (p > 0) are ranked.  Ranking
        the zeroed tail would rank by array index and hand a fixed bonus to the
        lowest user ids -- a silent bias unrelated to the LLM.

        Mass: ranks 1..k get geomspace(top1 -> _PRIOR_RANK_TAIL); everyone else
        shares the remainder evenly, so coverage is 25/25 by construction.
        """
        m = int(p.size)
        if m <= 1 or self.prior_rank_top1 <= 0.0:
            return p
        p = np.asarray(p, dtype=float)
        pos = np.flatnonzero(p > 0.0)
        if pos.size == 0:
            return p
        order = pos[np.argsort(-p[pos], kind="stable")]
        k = int(min(max(1, self.prior_rank_topk), order.size))
        top1 = float(self.prior_rank_top1)
        tail = float(min(_PRIOR_RANK_TAIL, 0.5 * top1))
        w = np.geomspace(top1, tail, k) if k > 1 else np.array([top1], dtype=float)
        rest = 1.0 - float(w.sum())
        if rest <= 1e-9:
            # top1 too large for this k: shrink the head to leave a 1 % tail.
            w = w / float(w.sum()) * 0.99
            rest = 0.01
        q = np.full(m, rest / max(m - k, 1), dtype=float)
        q[order[:k]] = w
        q = np.clip(q, 0.0, None)
        s = float(q.sum())
        if s <= 0.0:
            return p
        return (q / s).astype(p.dtype)

    def _apply_mutex_by_distance(self):
        """Give each UAV a top-1 that no other UAV also claims.

        The planner is told its zone never overlaps, so it does not coordinate;
        measured on disk, 34.1 % of recorded rounds have two or more UAVs' argmax
        on the same user.  At execution time step() keeps only one claimant
        (allowed_agent_for_uid) and the others are silently demoted to their
        second choice, so the prior keeps proposing a user its own UAV may not
        win while never telling it what to do instead.

        Rule: greedy assignment in order of "how strongly the UAV wants its
        own top-1".  Each UAV walks its probability ranking and takes the
        highest-ranked user nobody has claimed yet; ties on desire are broken by
        distance to the user, matching how step() resolves duplicates.  Only
        positions are exchanged, so the multiset of probabilities -- and hence
        the prior width / eff_n -- is exactly preserved.
        """
        if not getattr(self, "_llm_ready", False):
            return
        priors = getattr(self, "llm_priors", None)
        if not priors:
            return
        agents = [a for a in self.possible_agents if a in priors]
        n = len(agents)
        m = int(getattr(self, "M", 0) or 0)
        if n < 2 or m < n:
            # m < n makes a collision-free assignment impossible; leave it alone
            # rather than invent a rule the environment does not follow.
            return
        rows = {}
        for i, aid in enumerate(agents):
            p = np.asarray(priors[aid], dtype=float).reshape(-1)
            if p.size != m:
                return
            rows[i] = p
        try:
            pos = np.asarray(self.uav_positions, dtype=float)
            ue = np.asarray(self.loc_ue_list, dtype=float)
            dist = np.linalg.norm(pos[:, None, :] - ue[None, :, :], axis=2)
        except Exception:
            dist = None

        order = {i: np.argsort(-rows[i], kind="stable") for i in rows}
        top = {i: int(order[i][0]) for i in rows}
        desire = {i: float(rows[i][top[i]]) for i in rows}

        def _tie(i):
            # Higher desire first; when equal, the UAV nearer the user wins the
            # argument, which is exactly the rule step() applies to duplicates.
            if dist is not None and i < dist.shape[0]:
                return (-desire[i], float(dist[i, top[i]]), i)
            return (-desire[i], 0.0, i)

        assigned = {}
        used = set()
        for i in sorted(rows, key=_tie):
            for cand in order[i]:
                cand = int(cand)
                if cand not in used:
                    assigned[i] = cand
                    used.add(cand)
                    break

        changed = 0
        for i, aid in enumerate(agents):
            if i not in assigned or assigned[i] == top[i]:
                continue
            q = rows[i].copy()
            a, b = top[i], assigned[i]
            q[a], q[b] = q[b], q[a]
            priors[aid] = q.astype(np.float32)
            changed += 1
        return changed

    def _update_policy_priors(self):
        # Called by reset() in the base class before the subclass is fully ready.
        if not getattr(self, "_llm_ready", False):
            self._fallback_policy_priors()
            return

        if not getattr(self, "use_llm", False):
            self._fallback_policy_priors()
            return

        # v79: explicit hard switch to skip all teacher/LLM prior generation
        # (used by plain MAPPO A and after teacher withdrawal in F-Off/F-Decay).
        # When set, no env-state build and no planner call is performed at all.
        if getattr(self, "skip_llm_calls", False):
            self._fallback_policy_priors()
            return

        if getattr(self, "llm_prior_mode", "real") == "placebo":
            self._placebo_policy_priors()
            return

        # Warm start: do not call the LLM at all for the first N episodes.  The
        # actor trains on its own (uniform priors, zero API cost) so the prior
        # does not override an untrained policy from episode 1.  Default 0 is a
        # no-op, so every earlier arm stays bit-identical.
        _delay = int(getattr(self, "llm_delay_episodes", 0) or 0)
        if _delay > 0 and int(getattr(self, "current_episode", 0)) <= _delay:
            self._fallback_policy_priors()
            if (getattr(self, "llm_debug", False)
                    and int(getattr(self, "current_episode", 0)) == 1
                    and not getattr(self, "_delay_printed", False)):
                print(f"[LLM] warm start: skipping LLM for the first {_delay} episodes.")
                self._delay_printed = True
            return

        # After warmup, stop calling LLM and fall back to uniform priors.
        warmup = int(getattr(self, "llm_warmup_episodes", 0))
        if warmup > 0 and int(getattr(self, "current_episode", 0)) > warmup:
            if getattr(self, "llm_debug", False) and not getattr(self, "_warmup_fallback_printed", False):
                print(f"[LLM] warmup finished at episode {self.current_episode}; using uniform fallback.")
                self._warmup_fallback_printed = True
            self._fallback_policy_priors()
            return

        try:
            env_state = self._build_llm_env_state()
            plan = self.llm_joint_planner.generate_joint_plan(
                env_state=env_state,
                num_uavs=self.N,
                max_retries=self.llm_max_retries,
            )
        except Exception as e:
            print(f"[LLM] _update_policy_priors failed, fallback used: {e}")
            self._fallback_policy_priors()
            return

        uniform = np.ones(self.M, dtype=np.float32) / max(self.M, 1)
        uav_priors = plan.get("uav_priors", {}) if isinstance(plan, dict) else {}

        # ---- Zone floor: never let a zone member be dropped ----
        # The prompt tells the planner to give every zone member a non-zero
        # probability, but qwen-flash still zeroes 1-3 members per call. Measured
        # on the new prompt (2026-12-12, n=2): 90 % of non-zeros fell inside the
        # assigned zone, yet the four-way union covered only 18-21 of 25 users.
        # Enforcing it here instead of re-prompting makes the union exactly the
        # whole user set by construction. This is the v55 failure mode: coverage
        # 18.7/25 UEs -> end-of-episode backlog 82.9 vs 41.1 Mb (-11.7 %
        # throughput, completion 0.789 vs 0.894).
        #
        # 2026-12-13: the outside used to be zeroed outright, which turned every
        # prior into "each UAV may only serve its own Voronoi cell".  The
        # offline audition (A3, 400 ep, zero API) showed that hard boundary is
        # WORSE than the unzoned prior (throughput -4.41 % vs -3.46 %): an idle
        # UAV could not help a loaded neighbour.  Keep only a floor on both
        # sides and let the planner's ranking decide -- coverage stays
        # guaranteed, scheduling stays free.
        ZONE_FLOOR = 0.03
        OUTSIDE_FLOOR = 0.004   # 1/10 of uniform (1/25); never zero, never flat
        _zone_sets = {}
        for _k, _v in (env_state.get("responsibility_zone_for_uav") or {}).items():
            try:
                _zone_sets[str(_k).replace("uav_", "")] = set(int(u) for u in _v)
            except (TypeError, ValueError):
                pass

        for i, aid in enumerate(self.possible_agents):
            p = np.asarray(uav_priors.get(aid, uniform), dtype=np.float32).reshape(-1)
            if p.size != self.M:
                p = uniform.copy()
            else:
                p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
                p = np.maximum(p, 0.0)
                if self.prior_rank_top1 > 0.0:
                    # Rebuild from the ranking BEFORE the zone floor.  The floor
                    # writes the constant 0.03/0.004 into the tail, and ranking
                    # those constants would rank by array index rather than by
                    # the planner.  The rebuild already gives every user mass,
                    # so the floor is not needed on this path.
                    p = self._rank_shaped_prior(p)
                    ps = float(np.sum(p))
                    p = uniform.copy() if ps <= 1e-8 else p / ps
                else:
                    _zone = _zone_sets.get(str(i))
                    if _zone and len(_zone) < self.M:
                        # Inside the zone: floor whatever the LLM zeroed, keep its
                        # ranking.  Outside: a small floor instead of zero, so a
                        # neighbour can still be helped (hard zones cost throughput).
                        _mask = np.zeros(self.M, dtype=bool)
                        _mask[list(_zone)] = True
                        p = np.where(_mask, np.maximum(p, ZONE_FLOOR),
                                     np.maximum(p, OUTSIDE_FLOOR))
                    ps = float(np.sum(p))
                    p = uniform.copy() if ps <= 1e-8 else p / ps
            self.llm_priors[aid] = (p if self.use_llm_uav else uniform).astype(np.float32)

        # After every prior is in place: make the argmaxes mutually exclusive so
        # we stop proposing users this UAV cannot win at execution time.
        if self.prior_mutex_dist > 0.0 and self.use_llm_uav:
            self._apply_mutex_by_distance()

        jp = plan.get("jammer_plan", {}) if isinstance(plan, dict) else {}
        theta = float(jp.get("theta", jp.get("angle", 0.0))) % (2.0 * math.pi)
        distance = float(np.clip(jp.get("distance", jp.get("move_distance", 0.0)), 0.0, 1.0))
        power = float(np.clip(jp.get("power", jp.get("power_ratio", 0.0)), 0.0, 1.0))
        target_channel = int(np.clip(jp.get("target_channel", jp.get("channel", 0)), 0, max(self.N - 1, 0)))

        if not self.use_llm_jammer:
            theta, distance, power, target_channel = 0.0, 0.0, 0.0, 0
        self.jammer_macro_plan = {
            "theta": theta,
            "angle": theta,
            "distance": distance,
            "power": power,
            "power_ratio": power,
            "target_channel": target_channel,
        }

        if getattr(self, "llm_debug", False):
            _interval = max(1, int(self.prior_update_interval))
            _total = 1 + max(0, (int(self.T) - 2) // _interval)
            _idx = 1 + int(self.step_counter) // _interval
            print(
                f"[LLM] priors updated at step={self.step_counter} "
                f"(episode call {_idx}/{_total}). "
                f"jammer_plan: ch={target_channel}, power={power:.2f}, dist={distance:.2f}, theta={theta:.2f}"
            )

    def get_jammer_macro_plan(self):
        """Return normalized LLM jammer macro plan for JammerDDQNAgent prior construction."""
        jp = getattr(self, "jammer_macro_plan", {}) or {}
        theta = float(jp.get("theta", jp.get("angle", 0.0))) % (2.0 * math.pi)
        distance = float(np.clip(jp.get("distance", jp.get("move_distance", 0.0)), 0.0, 1.0))
        power = float(np.clip(jp.get("power", jp.get("power_ratio", 0.0)), 0.0, 1.0))
        target_channel = int(np.clip(jp.get("target_channel", jp.get("channel", 0)), 0, max(self.N - 1, 0)))
        return {
            "theta": theta,
            "angle": theta,
            "distance": distance,
            "power": power,
            "power_ratio": power,
            "target_channel": target_channel,
        }

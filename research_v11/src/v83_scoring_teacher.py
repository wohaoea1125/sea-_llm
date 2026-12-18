#!/usr/bin/env python
"""v83 structured scheduling-score teacher (shared by T6/T7/T8).

All features are derived ONLY from the observable `llm_observation` schema used in
v81/v82: 25 users, 4 UAVs, distances, backlog, urgency rank, blocked flag,
region, responsibility zones, jammer power ratio, and Eve positions. No future
information, reward labels, or hidden environment state is used.

Feature normalization (fixed, state-independent bounds):
  backlog_norm       = clip(backlog_mbits / 10.0, 0, 1)          [Mbits]
  urgency_norm       = (25 - urgency_rank) / 24                 [0..1], 1 = most urgent
  closeness_norm     = 1 - clip(dist_to_uav_m / 800.0, 0, 1)    [m], 1 = closest
  ssr_proxy_norm     = clip(ssr_proxy_mbps / 10.0, 0, 1)        deterministic geometry proxy
  eve_safety_norm    = clip(dist_to_eve_m / 800.0, 0, 1)        [m], 1 = farthest from Eve
  jammer_safety_norm = clip(dist_to_jammer_m / 800.0, 0, 1)     [m], 1 = farthest from jammer
  unblocked_norm     = 0 if (land and link_blocked) else 1
  sea_flag           = 1 if region == 'sea' else 0
  zone_bonus         = 1 if uid in responsibility_zone_for_uav[i] else 0
  battery_norm       = battery_pct / 100                        (row-constant; neutral for matching)

Joint assignment: maximize sum_i S[i, u_i] with distinct legal users via
scipy.optimize.linear_sum_assignment. If the score is additive this is the exact
assignment optimum for the interpreted score matrix (not necessarily the exact
global optimum of the original non-additive environment).
"""
from __future__ import annotations
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

FEATURES = [
    "backlog_norm", "urgency_norm", "closeness_norm", "ssr_proxy_norm",
    "eve_safety_norm", "jammer_safety_norm", "unblocked_norm", "sea_flag",
    "zone_bonus", "battery_norm",
]

# Human-designed T6 weights (sum abs = 1.0; all non-negative interpretable).
T6_WEIGHTS = {
    "backlog_norm": 0.30, "urgency_norm": 0.10, "closeness_norm": 0.25,
    "ssr_proxy_norm": 0.15, "eve_safety_norm": 0.08, "jammer_safety_norm": 0.04,
    "unblocked_norm": 0.06, "sea_flag": 0.0, "zone_bonus": 0.02, "battery_norm": 0.0,
}

# Pre-declared T7 search space (low-cost random search over this finite grid).
T7_SPACE = {
    "backlog_norm": [0.1, 0.2, 0.3, 0.4, 0.5],
    "urgency_norm": [0.0, 0.1, 0.2],
    "closeness_norm": [0.1, 0.2, 0.3, 0.4, 0.5],
    "ssr_proxy_norm": [0.0, 0.1, 0.2, 0.3],
    "eve_safety_norm": [0.0, 0.05, 0.1],
    "jammer_safety_norm": [0.0, 0.05],
    "unblocked_norm": [0.0, 0.1],
    "sea_flag": [0.0, 0.05],
    "zone_bonus": [0.0, 0.05],
    "battery_norm": [0.0],
}
T7_N_CANDIDATES = 16
T7_SEED = 830001

C0 = 3e8
PI = math.pi


def _two_ray_gain(tx, rx, freq_hz=2.4e9, epsilon_r=80.0):
    tx_h, rx_h = float(tx[2]), float(rx[2])
    lamb = C0 / float(freq_hz)
    v1 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h - tx_h], dtype=float)
    v2 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h + tx_h], dtype=float)
    d1, d2 = max(float(np.linalg.norm(v1)), 0.1), max(float(np.linalg.norm(v2)), 0.1)
    theta_inc = np.arccos(np.clip((tx_h + rx_h) / d2, -1.0, 1.0))
    sin_t = math.sin(theta_inc) / math.sqrt(epsilon_r)
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t ** 2))
    cos_i = math.cos(theta_inc)
    gamma = (cos_i - math.sqrt(epsilon_r) * cos_t) / (cos_i + math.sqrt(epsilon_r) * cos_t)
    return lamb / (4 * PI) * (np.exp(-1j * 2 * PI * d1 / lamb) / d1 +
                              gamma * np.exp(-1j * 2 * PI * d2 / lamb) / d2)


def _fspl_gain(d3d_m, freq_hz=2.4e9, excess_db=1.0):
    d = max(float(d3d_m), 1.0)
    fspl = 20.0 * math.log10(d) + 20.0 * math.log10(freq_hz) - 147.55
    return 10.0 ** (-(fspl + float(excess_db)) / 10.0)


def ssr_proxy(obs: dict, uav_id: int, user: dict) -> float:
    """Deterministic geometry-only secrecy-capacity proxy in Mbps (no fading/jammer)."""
    ue = np.array([user["x_m"], user["y_m"], 15.0 if user["region"] == "land" else 5.0], dtype=float)
    uav = obs["uavs"][uav_id]
    uav_xyz = np.array([uav["x_m"], uav["y_m"], 100.0], dtype=float)
    eve_xyz = np.array([obs["eve"]["x_m"], obs["eve"]["y_m"], 15.0], dtype=float)
    if user["region"] == "sea":
        gb = abs(_two_ray_gain(ue, uav_xyz)) ** 2
        ge = abs(_two_ray_gain(ue, eve_xyz)) ** 2
    else:
        db = float(np.linalg.norm(ue - uav_xyz))
        de = float(np.linalg.norm(ue - eve_xyz))
        gb = _fspl_gain(db, excess_db=(20.0 if user.get("link_blocked") else 1.0))
        ge = _fspl_gain(de, excess_db=20.0)
    sinr_b = 1.0 * gb / 1e-13
    sinr_e = 1.0 * ge / 1e-13
    return max(0.0, math.log2(1.0 + sinr_b) - math.log2(1.0 + sinr_e))


def feature_tensor(obs: dict) -> np.ndarray:
    """Return X of shape (4, 25, 10) in FEATURES order."""
    N = len(obs["uavs"])
    M = len(obs["users"])
    X = np.zeros((N, M, len(FEATURES)), dtype=float)
    zones = obs.get("responsibility_zone_for_uav", {})
    zone_sets = {i: set(int(u) for u in zones.get(f"uav_{i}", [])) for i in range(N)}
    for i in range(N):
        uav = obs["uavs"][i]
        batt = float(uav.get("battery_pct", 100)) / 100.0
        for u in obs["users"]:
            uid = int(u["id"])
            d = float(u["dist_to_uavs_m"][i])
            row = [
                float(np.clip(float(u["backlog_mbits"]) / 10.0, 0.0, 1.0)),
                float(25 - int(u["urgency_rank"])) / 24.0,
                1.0 - float(np.clip(d / 800.0, 0.0, 1.0)),
                float(np.clip(ssr_proxy(obs, i, u) / 10.0, 0.0, 1.0)),
                float(np.clip(float(u["dist_to_eve_m"]) / 800.0, 0.0, 1.0)),
                float(np.clip(float(u["dist_to_jammer_m"]) / 800.0, 0.0, 1.0)),
                0.0 if (u.get("link_blocked") and u.get("region") == "land") else 1.0,
                1.0 if u.get("region") == "sea" else 0.0,
                1.0 if uid in zone_sets[i] else 0.0,
                batt,
            ]
            X[i, uid, :] = row
    return X


def weights_vector(weights: dict) -> np.ndarray:
    return np.array([float(weights.get(f, 0.0)) for f in FEATURES], dtype=float)


def apply_rules(base_weights: dict, obs: dict, rules: list[dict] | None = None) -> dict:
    """Whitelist state-dependent weight adjustments.

    Allowed rule: {"when": {"steps_left_lte": int} OR {"jammer_power_gt": float},
                   "adjust": {feature: delta in [-0.5, 0.5]}}
    Multiple conditions in `when` are ANDed. Up to 3 rules; resulting weights
    clipped to [-2, 2].
    """
    w = {f: float(base_weights.get(f, 0.0)) for f in FEATURES}
    if not rules:
        return w
    if len(rules) > 3:
        raise ValueError("at most 3 rules")
    for r in rules:
        when = r.get("when", {})
        ok = True
        if "steps_left_lte" in when:
            ok = ok and int(obs["steps_left"]) <= int(when["steps_left_lte"])
        if "jammer_power_gt" in when:
            ok = ok and float(obs["jammer"]["power_ratio"]) > float(when["jammer_power_gt"])
        if not ok:
            continue
        adj = r.get("adjust", {})
        for k, v in adj.items():
            if k not in FEATURES:
                raise ValueError(f"unknown feature {k}")
            dv = float(v)
            if not (-0.5 <= dv <= 0.5):
                raise ValueError("rule adjustment out of [-0.5,0.5]")
            w[k] += dv
    return {f: float(np.clip(w[f], -2.0, 2.0)) for f in FEATURES}


def score_matrix(obs: dict, weights: dict, rules: list[dict] | None = None) -> np.ndarray:
    w = apply_rules(weights, obs, rules)
    X = feature_tensor(obs)
    S = X @ weights_vector(w)
    # deterministic tiny preference for lower UID on exact ties
    S = S - 1e-9 * np.arange(len(obs["users"]))[None, :]
    return S


def assign_uids(obs: dict, weights: dict, rules: list[dict] | None = None) -> list[int]:
    S = score_matrix(obs, weights, rules)
    N = S.shape[0]
    legal = set(int(u) for u in obs.get("legal_uids", range(S.shape[1])))
    if len(legal) < N:
        raise ValueError("fewer legal users than UAVs")
    # Mask illegal columns with large negative cost.
    for j in range(S.shape[1]):
        if j not in legal:
            S[:, j] = -1e12
    rows, cols = linear_sum_assignment(-S)
    out = [None] * N
    for r, c in zip(rows, cols):
        if out[int(r)] is not None:
            raise RuntimeError("assignment duplicate row")
        out[int(r)] = int(c)
    if any(x is None for x in out) or len(set(out)) != N:
        # deterministic sequential fallback (should never trigger for full legal mask)
        chosen, out = set(), []
        for i in range(N):
            cand = sorted(legal - chosen, key=lambda u: (-S[i, u], u))
            out.append(int(cand[0])); chosen.add(int(cand[0]))
    return [int(x) for x in out]


def make_t7_candidates() -> list[dict]:
    rng = np.random.default_rng(T7_SEED)
    cands = []
    for _ in range(T7_N_CANDIDATES):
        w = {}
        for f in FEATURES:
            vals = T7_SPACE[f]
            w[f] = float(vals[int(rng.integers(0, len(vals)))])
        cands.append(w)
    return cands


def validate_llm_policy(obj: Any) -> tuple[dict, list[dict]]:
    """Strict whitelist validator for T8 JSON; raises ValueError on violation."""
    if not isinstance(obj, dict):
        raise ValueError("root must be object")
    allowed_root = {"weights", "rules", "rationale"}
    if set(obj.keys()) - allowed_root:
        raise ValueError(f"unexpected root keys: {set(obj.keys()) - allowed_root}")
    if "weights" not in obj or not isinstance(obj["weights"], dict):
        raise ValueError("weights object required")
    if set(obj["weights"].keys()) != set(FEATURES):
        raise ValueError("weights must contain exactly the declared feature keys")
    weights = {}
    for f in FEATURES:
        v = obj["weights"][f]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"weight {f} must be numeric")
        if not (-2.0 <= float(v) <= 2.0):
            raise ValueError(f"weight {f} out of [-2,2]")
        weights[f] = float(v)
    rules = obj.get("rules", [])
    if not isinstance(rules, list) or len(rules) > 3:
        raise ValueError("rules must be a list of at most 3 items")
    clean_rules = []
    for r in rules:
        if not isinstance(r, dict) or set(r.keys()) != {"when", "adjust"}:
            raise ValueError("each rule must have exactly when and adjust")
        when = r["when"]
        if not isinstance(when, dict) or not when or set(when.keys()) - {"steps_left_lte", "jammer_power_gt"}:
            raise ValueError("allowed when keys: steps_left_lte, jammer_power_gt")
        cw = {}
        if "steps_left_lte" in when:
            cw["steps_left_lte"] = int(when["steps_left_lte"])
            if not (0 <= cw["steps_left_lte"] <= 80):
                raise ValueError("steps_left_lte out of [0,80]")
        if "jammer_power_gt" in when:
            cw["jammer_power_gt"] = float(when["jammer_power_gt"])
            if not (0.0 <= cw["jammer_power_gt"] <= 1.0):
                raise ValueError("jammer_power_gt out of [0,1]")
        adj = r["adjust"]
        if not isinstance(adj, dict) or not adj or set(adj.keys()) - set(FEATURES):
            raise ValueError("adjust must reference declared features only")
        ca = {}
        for k, v in adj.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("adjust values must be numeric")
            if not (-0.5 <= float(v) <= 0.5):
                raise ValueError("adjust values out of [-0.5,0.5]")
            ca[k] = float(v)
        if "steps_left_lte" not in cw and "jammer_power_gt" not in cw:
            raise ValueError("empty condition")
        clean_rules.append({"when": cw, "adjust": ca})
    if "rationale" in obj and not isinstance(obj["rationale"], str):
        raise ValueError("rationale must be string")
    return weights, clean_rules
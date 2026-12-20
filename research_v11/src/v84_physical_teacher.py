#!/usr/bin/env python
"""v84 physics-aware structured scheduling-score teacher and policy schema.

Features use ONLY deployment-available fields from the v81-v83 observable
`llm_observation` schema plus fixed, known channel-model parameters from the
environment configuration (no future fading, no future arrivals, no hidden
reward/state, no test labels).  Deterministic large-scale link estimates are
computed from current UAV/user/Eve/jammer coordinates and current blocker flag;
they replace the un-jammed, un-semantic `ssr_proxy` of v83.

Feature definitions (all clipped to [0, 1] unless noted):
  backlog_norm              clip(backlog_mbits / 10, 0, 1)
  service_cost_norm         0.5*clip(dist_ue_uav/800,0,1) + 0.5*est_compute_energy_norm
  unblocked_norm            0 if land & link_blocked else 1
  sea_flag                  1 if region == sea else 0
  zone_bonus                1 if uid in responsibility_zone_for_uav[i] else 0
  battery_norm              uav battery_pct / 100 (row constant, neutral in matching)
  legal_link_q_norm         clip(log2(1+SNR_b_ls)/20, 0, 1)
  eve_link_q_norm           clip(log2(1+SNR_e_ls)/20, 0, 1)
  secrecy_margin_norm       clip(max(log2(1+SNR_b_ls)-log2(1+SNR_e_ls),0)/10, 0, 1)
  jammed_secrecy_capacity_norm clip(max(log2(1+SINR_b_jam)-log2(1+SINR_e_jam),0)/10,0,1)
  est_processed_norm        clip(expected processed bits in 1 slot / 10e6, 0, 1)
  est_compute_energy_norm   clip(expected edge+local compute energy / 500 J, 0, 1)

Deterministic channel model:
  legal sea link: |two_ray_gain|^2 (no Rician fading)
  legal land link: FSPL + (20 dB if blocked else 1 dB excess)
  Eve sea link: |two_ray_gain|^2 * eve_rx_gain_linear (-20 dB)
  Eve land link: GroundChannel path loss A_U+10*alpha*log10(d) (alpha=1.7,
    A_U=68.8) * 30 dB tx/rx gain * eve_rx_gain_linear
  jammer->UAV: deterministic FSPL + 1 dB LOS excess (jammer is ground node,
    UAV at 100 m; path loss only); jammer->Eve: GroundChannel path-loss only.
Jammed secrecy capacity uses current `jammer.power_ratio` and UAV's
`is_current_jammed_channel`, deterministic large-scale legal/Eve/jammer links
and the same physical-layer interference equations as the environment; it is
a smooth rate-based secrecy proxy, not the saturated semantic table.

Expected processed bits and compute energy use the student actor's greedy
deterministic continuous action (offload_ratio, semantic_k) at the current
state, passed by the candidate generator (`offk_list`; required, no silent
fallback).  This is a shared fixed-greedy-prefix approximation for P5/P6/P7
and is not recomputed per candidate UID.  No simulator call and no future
channel sample is used; computing features costs O(UAVs*users) arithmetic
per state.
"""
from __future__ import annotations
import math
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from sea_env_noLLM import semantic_similarity
except Exception:  # pragma: no cover
    from ..sea_env_noLLM import semantic_similarity  # type: ignore

C0 = 3e8
PI = math.pi
FREQ_HZ = 2.4e9
EPS_R = 80.0
P_UL = 1.0
NOISE = 1e-13
B_UAV = 1e6
P_JAM_MAX = 1.0
EVE_RX_LIN = 10.0 ** (-20.0 / 10.0)
EVE_JAM_GAIN_LIN = 1.0
EVE_JAM_RESIDUAL = 1.0
GROUND_A_U = 68.8
GROUND_ALPHA = 1.7
GROUND_TX_RX_LIN = 10.0 ** (30.0 / 10.0)
F_UE, F_UAV, CYCLES_PER_BIT = 1.0e9, 2.5e9, 1000.0
DELTA_T = 1.0
R_BIT = 1e-27
AVG_SEM_INFO = 15.0
SENTENCE_DEN = 43.0
K_REF = 10.0

FEATURES_V84 = [
    "backlog_norm", "service_cost_norm", "unblocked_norm", "sea_flag",
    "zone_bonus", "battery_norm", "legal_link_q_norm", "eve_link_q_norm",
    "secrecy_margin_norm", "jammed_secrecy_capacity_norm",
    "est_processed_norm", "est_compute_energy_norm",
]

ALLOWED_INTERACTION_PAIRS = [
    ("backlog_norm", "jammed_secrecy_capacity_norm"),
    ("backlog_norm", "secrecy_margin_norm"),
    ("backlog_norm", "legal_link_q_norm"),
    ("backlog_norm", "service_cost_norm"),
    ("secrecy_margin_norm", "jammed_secrecy_capacity_norm"),
]


def _two_ray_gain(tx, rx):
    tx_h, rx_h = float(tx[2]), float(rx[2])
    lamb = C0 / FREQ_HZ
    v1 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h - tx_h], dtype=float)
    v2 = np.array([rx[0] - tx[0], rx[1] - tx[1], rx_h + tx_h], dtype=float)
    d1, d2 = max(float(np.linalg.norm(v1)), 0.1), max(float(np.linalg.norm(v2)), 0.1)
    theta_inc = np.arccos(np.clip((tx_h + rx_h) / d2, -1.0, 1.0))
    sin_t = math.sin(theta_inc) / math.sqrt(EPS_R)
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t ** 2))
    cos_i = math.cos(theta_inc)
    gamma = (cos_i - math.sqrt(EPS_R) * cos_t) / (cos_i + math.sqrt(EPS_R) * cos_t)
    return lamb / (4 * PI) * (np.exp(-1j * 2 * PI * d1 / lamb) / d1 +
                              gamma * np.exp(-1j * 2 * PI * d2 / lamb) / d2)


def _fspl_lin(d3d_m, excess_db):
    d = max(float(d3d_m), 1.0)
    fspl = 20.0 * math.log10(d) + 20.0 * math.log10(FREQ_HZ) - 147.55
    return 10.0 ** (-(fspl + float(excess_db)) / 10.0)


def _ground_path_lin(d_m):
    d = max(float(d_m), 1.0)
    pl_db = GROUND_A_U + 10.0 * GROUND_ALPHA * math.log10(d)
    return GROUND_TX_RX_LIN * 10.0 ** (-pl_db / 10.0)


def _offsets(offk_list):
    """Return per-UAV (offload_ratio, semantic_k).

    v84-Live correction: missing off/k is an explicit error rather than a silent
    neutral fallback. The evaluation scripts pass the student actor's greedy
    deterministic (offload_ratio, semantic_k) at the current decision state;
    this is a shared fixed-greedy-prefix approximation for P5/P6/P7, not
    recomputed per candidate UID. It is recorded in the v84-Live README/audit.
    """
    if offk_list is None:
        raise ValueError("offk_list is required: student actor greedy offload_ratio/semantic_k per UAV")
    if len(offk_list) != 4:
        raise ValueError(f"offk_list must have 4 UAV entries, got {len(offk_list)}")
    out = []
    for x in offk_list:
        if isinstance(x, dict):
            if "offload_ratio" not in x or "semantic_k" not in x:
                raise ValueError("offk dict requires offload_ratio and semantic_k")
            off, k = float(x["offload_ratio"]), int(x["semantic_k"])
        else:
            if len(x) < 2:
                raise ValueError("offk tuple requires (offload_ratio, semantic_k)")
            off, k = float(x[0]), int(round(x[1]))
        if not (0.0 <= off <= 1.0) or k < 1:
            raise ValueError(f"invalid off/k: {off}, {k}")
        out.append((off, k))
    return out


def feature_tensor_v84(obs: dict, offk_list=None) -> np.ndarray:
    if "uavs" not in obs or "users" not in obs:
        raise ValueError("observation missing required 'uavs' or 'users'")
    if "jammer" not in obs or "eve" not in obs:
        raise ValueError("observation missing required 'jammer' or 'eve'")
    jammer = obs["jammer"]; eve = obs["eve"]
    for key in ("x_m", "y_m", "power_ratio"):
        if key not in jammer:
            raise ValueError(f"observation jammer missing required field {key}")
    for key in ("x_m", "y_m"):
        if key not in eve:
            raise ValueError(f"observation eve missing required field {key}")
    if "responsibility_zone_for_uav" not in obs:
        raise ValueError("observation missing required responsibility_zone_for_uav")
    N = len(obs["uavs"]); M = len(obs["users"])
    X = np.zeros((N, M, len(FEATURES_V84)), dtype=float)
    zones = obs["responsibility_zone_for_uav"]
    zone_sets = {i: set(int(u) for u in zones.get(f"uav_{i}", [])) for i in range(N)}
    offk = _offsets(offk_list)
    jam_pr = float(jammer["power_ratio"])
    p_jam = P_JAM_MAX * jam_pr
    j_xyz = np.array([jammer["x_m"], jammer["y_m"], 1.5], dtype=float)
    e_xyz = np.array([eve["x_m"], eve["y_m"], 15.0], dtype=float)
    lcr = F_UE / CYCLES_PER_BIT
    ecr = F_UAV / CYCLES_PER_BIT
    for i in range(N):
        uav = obs["uavs"][i]
        for key in ("x_m", "y_m", "battery_pct", "is_current_jammed_channel"):
            if key not in uav:
                raise ValueError(f"observation uav[{i}] missing required field {key}")
        batt = float(uav["battery_pct"]) / 100.0
        uav_xyz = np.array([uav["x_m"], uav["y_m"], 100.0], dtype=float)
        d_jb = float(np.linalg.norm(j_xyz - uav_xyz))
        g_jb = _fspl_lin(d_jb, 1.0)
        d_je = float(np.linalg.norm(j_xyz - e_xyz))
        g_je = _ground_path_lin(d_je)
        beta = 1.0 if (jam_pr > 0.0 and int(uav.get("is_current_jammed_channel", 0)) == 1) else 0.0
        I_b = beta * p_jam * g_jb
        I_e = beta * EVE_JAM_RESIDUAL * EVE_JAM_GAIN_LIN * p_jam * g_je
        off, k = offk[i]
        for u in obs["users"]:
            for key in ("id", "x_m", "y_m", "region", "backlog_mbits", "link_blocked", "dist_to_uavs_m"):
                if key not in u:
                    raise ValueError(f"observation user missing required field {key}")
            uid = int(u["id"])
            if uid < 0 or uid >= M or len(u["dist_to_uavs_m"]) <= i:
                raise ValueError(f"invalid uid or dist_to_uavs_m for user id={uid}")
            d = float(u["dist_to_uavs_m"][i])
            reg = u["region"]
            blocked = bool(u["link_blocked"]) and reg == "land"
            ue_xyz = np.array([u["x_m"], u["y_m"], 15.0 if reg == "land" else 5.0], dtype=float)
            if reg == "sea":
                gb = abs(_two_ray_gain(ue_xyz, uav_xyz)) ** 2
                ge = abs(_two_ray_gain(ue_xyz, e_xyz)) ** 2 * EVE_RX_LIN
            else:
                gb = _fspl_lin(d, 20.0 if blocked else 1.0)
                de = float(np.linalg.norm(ue_xyz - e_xyz))
                ge = _ground_path_lin(de) * EVE_RX_LIN
            snr_b = P_UL * gb / NOISE
            snr_e = P_UL * ge / NOISE
            q_b = math.log2(1.0 + max(snr_b, 0.0))
            q_e = math.log2(1.0 + max(snr_e, 0.0))
            # jammed physical-layer secrecy-capacity proxy (smooth, rate-based)
            sinr_b_j = P_UL * gb / (NOISE + I_b + 1e-18)
            sinr_e_j = P_UL * ge / (NOISE + I_e + 1e-18)
            q_b_j = math.log2(1.0 + max(sinr_b_j, 0.0))
            q_e_j = math.log2(1.0 + max(sinr_e_j, 0.0))
            jam_cap_norm = float(np.clip(max(q_b_j - q_e_j, 0.0) / 10.0, 0.0, 1.0))
            # action-conditioned deterministic processed bits / compute energy
            sim = semantic_similarity(int(k), float(snr_b)) if snr_b > 0 else 0.0
            rb = B_UAV * math.log2(1.0 + max(snr_b, 0.0))
            sr = rb * (AVG_SEM_INFO * sim) / (max(int(k), 1) * SENTENCE_DEN) if rb > 0 and sim > 0 else 0.0
            task_bits = max(float(u["backlog_mbits"]), 0.0) * 1e6
            tl = task_bits * (1.0 - off); te = task_bits * off
            pl = min(tl, lcr * DELTA_T)
            ec = DELTA_T / (1.0 / sr + 1.0 / ecr) if sr > 0 and ecr > 0 else 0.0
            pe = min(te, ec)
            tp = pl + pe
            t_l = pl / (lcr + 1e-12); t_e = pe / (ecr + 1e-12)
            e_s = R_BIT * 10.0 * (F_UAV ** 3) * t_e
            e_l = R_BIT * (F_UE ** 3) * t_l
            e_est = e_s + e_l
            est_cost = 0.5 * float(np.clip(d / 800.0, 0.0, 1.0)) + 0.5 * float(np.clip(e_est / 500.0, 0.0, 1.0))
            X[i, uid, :] = [
                float(np.clip(float(u["backlog_mbits"]) / 10.0, 0.0, 1.0)),
                float(np.clip(est_cost, 0.0, 1.0)),
                0.0 if blocked else 1.0,
                1.0 if reg == "sea" else 0.0,
                1.0 if uid in zone_sets[i] else 0.0,
                batt,
                float(np.clip(q_b / 20.0, 0.0, 1.0)),
                float(np.clip(q_e / 20.0, 0.0, 1.0)),
                float(np.clip(max(q_b - q_e, 0.0) / 10.0, 0.0, 1.0)),
                jam_cap_norm,
                float(np.clip(tp / 10e6, 0.0, 1.0)),
                float(np.clip(e_est / 500.0, 0.0, 1.0)),
            ]
    return X


def _finite(x):
    return isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def _validated_policy(policy: dict) -> dict:
    if not isinstance(policy, dict):
        raise ValueError("policy must be dict")
    allowed = {"weights", "interactions", "rules", "rationale", "name"}
    if set(policy) - allowed:
        raise ValueError(f"unexpected keys: {set(policy) - allowed}")
    w_in = policy.get("weights", {})
    if not isinstance(w_in, dict) or set(w_in) - set(FEATURES_V84):
        raise ValueError("weights keys must be subset of FEATURES_V84")
    for f, v in w_in.items():
        if not _finite(v):
            raise ValueError(f"non-finite weight for {f}")
    weights = {f: float(w_in.get(f, 0.0)) for f in FEATURES_V84}
    if abs(weights["battery_norm"]) > 1e-12:
        raise ValueError("battery_norm is a row constant and must have weight 0")
    inter = []
    for it in policy.get("interactions", []) or []:
        if not isinstance(it, dict) or set(it) - {"a", "b", "weight"}:
            raise ValueError("bad interaction")
        if not _finite(it.get("weight")):
            raise ValueError("non-finite interaction weight")
        a, b = str(it["a"]), str(it["b"])
        if a not in FEATURES_V84 or b not in FEATURES_V84:
            raise ValueError("unknown interaction feature")
        if (a, b) not in ALLOWED_INTERACTION_PAIRS and (b, a) not in ALLOWED_INTERACTION_PAIRS:
            raise ValueError("interaction pair not allowed")
        inter.append({"a": a, "b": b, "weight": float(np.clip(it["weight"], -0.5, 0.5))})
    if len(inter) > 2:
        raise ValueError("at most 2 interactions")
    rules = []
    for r in policy.get("rules", []) or []:
        if not isinstance(r, dict) or set(r) - {"when", "weight_adjust"}:
            raise ValueError("bad rule")
        when = r.get("when", {})
        if not isinstance(when, dict) or set(when) - {"steps_left_lte", "jammer_power_gt"} or not when:
            raise ValueError("bad rule condition")
        adj = r.get("weight_adjust", {})
        if not isinstance(adj, dict) or set(adj) - set(FEATURES_V84):
            raise ValueError("unknown rule feature")
        for f, v in adj.items():
            if not _finite(v):
                raise ValueError(f"non-finite rule adjustment for {f}")
            if f == "battery_norm":
                raise ValueError("battery_norm cannot be adjusted by a rule")
        adj = {f: float(np.clip(v, -0.5, 0.5)) for f, v in adj.items()}
        rules.append({"when": dict(when), "weight_adjust": adj})
    if len(rules) > 3:
        raise ValueError("at most 3 rules")
    return {"weights": weights, "interactions": inter, "rules": rules}


# v84-Live P7 fairness domain: exactly the P6 search expression domain
# (max 1 interaction, max 1 rule, same allowed pairs, thresholds and ranges).
P6_WEIGHT_BOUNDS = {
    "backlog_norm": (0.0, 1.0),
    "service_cost_norm": (-0.6, 0.2),
    "unblocked_norm": (0.0, 0.4),
    "sea_flag": (-0.1, 0.1),
    "zone_bonus": (0.0, 0.1),
    "battery_norm": (0.0, 0.0),
    "legal_link_q_norm": (0.0, 0.8),
    "eve_link_q_norm": (-0.6, 0.0),
    "secrecy_margin_norm": (0.0, 0.9),
    "jammed_secrecy_capacity_norm": (0.0, 0.9),
    "est_processed_norm": (0.0, 0.8),
    "est_compute_energy_norm": (-0.4, 0.0),
}
P7_ALLOWED_CONDITIONS = ({"steps_left_lte": 20}, {"jammer_power_gt": 0.75})


def validate_p7_policy(policy: dict) -> dict:
    """Strict v84-Live P7 schema + whitelist validation in the P6 domain."""
    if not isinstance(policy, dict):
        raise ValueError("policy must be dict")
    allowed_keys = {"weights", "interactions", "rules", "rationale"}
    if set(policy) - allowed_keys:
        raise ValueError(f"unexpected top-level keys: {set(policy) - allowed_keys}")
    if set(policy) != allowed_keys:
        raise ValueError(f"policy must contain exactly {sorted(allowed_keys)}")
    w_in = policy["weights"]
    if not isinstance(w_in, dict) or set(w_in) != set(FEATURES_V84):
        raise ValueError("weights must contain exactly all 12 feature keys")
    for f in FEATURES_V84:
        v = w_in[f]
        if not _finite(v):
            raise ValueError(f"non-finite weight for {f}")
        lo, hi = P6_WEIGHT_BOUNDS[f]
        if float(v) < lo - 1e-12 or float(v) > hi + 1e-12:
            raise ValueError(f"weight {f}={v} outside P6-compatible range [{lo},{hi}]")
    inter = policy["interactions"]
    if not isinstance(inter, list) or len(inter) > 1:
        raise ValueError("interactions must be a list with at most 1 item")
    for it in inter:
        if not isinstance(it, dict) or set(it) != {"a", "b", "weight"}:
            raise ValueError("bad interaction object")
        if not _finite(it["weight"]) or abs(float(it["weight"])) > 0.3 + 1e-12:
            raise ValueError("interaction weight must be finite and in [-0.3,0.3]")
        a, b = it["a"], it["b"]
        if not isinstance(a, str) or not isinstance(b, str):
            raise ValueError("interaction features must be strings")
        if (a, b) not in ALLOWED_INTERACTION_PAIRS and (b, a) not in ALLOWED_INTERACTION_PAIRS:
            raise ValueError("interaction pair not in allowed P6 pairs")
    rules = policy["rules"]
    if not isinstance(rules, list) or len(rules) > 1:
        raise ValueError("rules must be a list with at most 1 item")
    for r in rules:
        if not isinstance(r, dict) or set(r) != {"when", "weight_adjust"}:
            raise ValueError("bad rule object")
        when = r["when"]
        if not isinstance(when, dict) or when not in P7_ALLOWED_CONDITIONS:
            raise ValueError("rule condition must be steps_left_lte=20 or jammer_power_gt=0.75")
        adj = r["weight_adjust"]
        if not isinstance(adj, dict) or len(adj) != 1:
            raise ValueError("rule weight_adjust must contain exactly one feature")
        f, dv = next(iter(adj.items()))
        if f not in FEATURES_V84 or f == "battery_norm":
            raise ValueError("rule adjustment feature must be a valid non-battery feature")
        if not _finite(dv) or abs(float(dv)) > 0.2 + 1e-12:
            raise ValueError("rule adjustment must be finite and in [-0.2,0.2]")
    rationale = policy["rationale"]
    if not isinstance(rationale, str) or len(rationale) > 1200:
        raise ValueError("rationale must be a string of at most 1200 chars")
    base = _validated_policy({"weights": w_in, "interactions": inter, "rules": rules})
    out = {
        "weights": base["weights"],
        "interactions": [{"a": it["a"], "b": it["b"], "weight": float(it["weight"])} for it in inter],
        "rules": [{"when": dict(r["when"]), "weight_adjust": {k: float(v) for k, v in r["weight_adjust"].items()}} for r in rules],
        "rationale": rationale,
    }
    return out


def score_matrix_v84(obs: dict, policy: dict, offk_list=None) -> np.ndarray:
    p = _validated_policy(policy)
    X = feature_tensor_v84(obs, offk_list)
    w = dict(p["weights"])
    for r in p["rules"]:
        when = r["when"]
        ok = True
        if "steps_left_lte" in when:
            if "steps_left" not in obs:
                raise ValueError("observation missing required steps_left for rule")
            ok = ok and int(obs["steps_left"]) <= int(when["steps_left_lte"])
        if "jammer_power_gt" in when:
            ok = ok and float(obs["jammer"]["power_ratio"]) > float(when["jammer_power_gt"])
        if ok:
            for f, dv in r["weight_adjust"].items():
                w[f] += dv
    wv = np.array([w[f] for f in FEATURES_V84], dtype=float)
    S = X @ wv
    for it in p["interactions"]:
        ia = FEATURES_V84.index(it["a"]); ib = FEATURES_V84.index(it["b"])
        S = S + it["weight"] * X[:, :, ia] * X[:, :, ib]
    return S - 1e-9 * np.arange(X.shape[1])[None, :]


def assign_uids_v84(obs: dict, policy: dict, offk_list=None) -> list[int]:
    S = score_matrix_v84(obs, policy, offk_list)
    legal = set(int(u) for u in obs.get("legal_uids", range(S.shape[1])))
    for j in range(S.shape[1]):
        if j not in legal:
            S[:, j] = -1e12
    rows, cols = linear_sum_assignment(-S)
    return [int(c) for _, c in sorted(zip(rows, cols))]


# Human-designed physics-aware P5 (frozen before any evaluation; NOT tuned on reward)
P5_POLICY = {
    "name": "P5_human_physics",
    "weights": {
        "backlog_norm": 0.90,
        "service_cost_norm": -0.50,
        "unblocked_norm": 0.50,
        "sea_flag": 0.0,
        "zone_bonus": 0.10,
        "battery_norm": 0.0,
        "legal_link_q_norm": 0.80,
        "eve_link_q_norm": -0.50,
        "secrecy_margin_norm": 1.00,
        "jammed_secrecy_capacity_norm": 1.20,
        "est_processed_norm": 0.70,
        "est_compute_energy_norm": -0.30,
    },
    "interactions": [],
    "rules": [],
}


if __name__ == "__main__":
    # quick schema smoke
    p = _validated_policy(P5_POLICY)
    print("v84 features:", len(FEATURES_V84), p["weights"]["jammed_secrecy_capacity_norm"])
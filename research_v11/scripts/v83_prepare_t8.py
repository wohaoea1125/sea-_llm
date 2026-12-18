#!/usr/bin/env python
"""v83 Stage 3: prepare T8 LLM-generated structured score prompt/schema/budget.

ZERO paid API calls. The budget file is written with `enabled: false`; a future
real call requires explicit owner authorization. No API key is stored here.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v83_scoring_teacher as T  # noqa: E402

PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
OUT = ROOT / "reports" / "v83_2026-12-18" / "llm_t8_prep"
OUT.mkdir(parents=True, exist_ok=True)

PROMPT = """You are designing a reusable, interpretable scheduling-score policy for a maritime UAV edge-computing system (4 UAVs, 25 users, one jammer and one eavesdropper). You will NOT choose user IDs directly. You must output feature weights and optionally a few bounded state-dependent weight adjustments. A deterministic linear-assignment solver will maximize the total score over four distinct legal users.

System objectives (unchanged v53): maximize secure semantic work and delivered throughput, reduce user backlog and deadline delay, respect UAV energy/battery constraints and legal action constraints. Each step assigns exactly one distinct user ID (0..24) to each UAV (uav_0..uav_3); the user's backlog, distance, region (land/sea), blocked-link flag, distance to jammer/eavesdropper, and UAV battery are observable. The jammer may be active on one UAV channel; `jammer_power_ratio` is 0 or 0.75 in observed states.

Observable features S[i,u] (all already normalized to a common bounded scale; weights operate on these normalized values, never on raw units):
- backlog_norm: clip(user backlog_mbits / 10.0, 0, 1). Unit Mbits; larger means more queued work/urgency.
- urgency_norm: (25 - urgency_rank) / 24, in [0,1]; 1 = largest backlog (most urgent). It is the rank-normalized version of backlog_mbits: on the 72 dev states backlog and urgency have Spearman rank correlation 0.998 and identical priority ordering. Do not treat it as an independent signal; weights on backlog_norm and urgency_norm jointly shape one monotone backlog preference.
- closeness_norm: 1 - clip(dist_to_uav_m / 800.0, 0, 1), in [0,1]; 1 = closest UAV-user pair; proxies low flight delay/energy.
- ssr_proxy_norm: clip(ssr_proxy_mbps / 10.0, 0, 1), in [0,1]; deterministic geometry-only secrecy-capacity proxy computed from the same observable distances/positions and Eve position; it models path loss/two-ray geometry but ignores fading and jammer, and clips at 10 Mbps. It is NOT the hidden exact SSR or reward.
- eve_safety_norm: clip(dist_to_eve_m / 800.0, 0, 1); 1 = farthest from eavesdropper (better secrecy geometry).
- jammer_safety_norm: clip(dist_to_jammer_m / 800.0, 0, 1); 1 = farthest from jammer.
- unblocked_norm: 1 if not (land and link_blocked), else 0; blocked land links are impaired.
- sea_flag: 1 if user region is sea else 0.
- zone_bonus: 1 if user is in this UAV's responsibility zone else 0. Zones are disjoint and cover all 25 users, but this is ONLY a SOFT score bonus: all 25 users are legal for every UAV and zone membership is NOT a hard constraint.
- battery_norm: UAV battery_pct / 100. It is a row-constant per UAV. Because every UAV must be assigned exactly one user, it adds the same constant to every entry in a UAV's row and therefore has ZERO effect on the assignment result; set it to 0 (it is included only for schema completeness).

Joint assignment: maximize sum_{i=0..3} S(i, u_i) over distinct legal users u_i in 0..24 using linear_sum_assignment. Scores are additive; this is exact for the score matrix, not necessarily for the non-additive environment.

Score definition:
S(i,u) = sum_f weights[f] * feature_f(i,u) + sum_r active_rule_r(i,u) adjustments, with state-dependent rules optional.
A rule is: {"when": {"steps_left_lte": <int 0..80>} and/or {"jammer_power_gt": <float 0..1>}, "adjust": {feature_name: delta in [-0.5, 0.5]}}. Conditions are ANDed; at most 3 rules; unknown keys/operators are forbidden.

Development diagnostics from an earlier direct-UID LLM teacher on 72 dev states: direct UID selection achieved raw mean delta reward about 2.00, below heuristic 2.57 and random legal 2.48; it mildly favored close users and did not consistently exploit Eve/jammer/secrecy features; teacher value was strongest at early student checkpoints and near zero/negative at ep400. Therefore prefer a robust, interpretable scoring policy rather than only picking nearest or largest-backlog users, and consider whether state-dependent rules over early/late steps or jammer-active states help.

Return ONLY one strict JSON object (no prose, no markdown) with this schema:
{
  "weights": { "backlog_norm": number, "urgency_norm": number, "closeness_norm": number, "ssr_proxy_norm": number, "eve_safety_norm": number, "jammer_safety_norm": number, "unblocked_norm": number, "sea_flag": number, "zone_bonus": number, "battery_norm": number },
  "rules": [ { "when": { "steps_left_lte": int } , "adjust": { "urgency_norm": number } } ],
  "rationale": "short explanation"
}
All weights must be within [-2, 2]. Include all 10 weight keys. `rules` may be [] or up to 3 valid rules.
"""

SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "v83 LLM generated structured scheduling score policy",
    "type": "object",
    "additionalProperties": False,
    "required": ["weights", "rules", "rationale"],
    "properties": {
        "weights": {
            "type": "object", "additionalProperties": False,
            "required": T.FEATURES,
            "properties": {f: {"type": "number", "minimum": -2.0, "maximum": 2.0} for f in T.FEATURES},
        },
        "rules": {
            "type": "array", "maxItems": 3,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["when", "adjust"],
                "properties": {
                    "when": {
                        "type": "object", "additionalProperties": False, "minProperties": 1,
                        "properties": {
                            "steps_left_lte": {"type": "integer", "minimum": 0, "maximum": 80},
                            "jammer_power_gt": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                    },
                    "adjust": {
                        "type": "object", "additionalProperties": False, "minProperties": 1,
                        "properties": {f: {"type": "number", "minimum": -0.5, "maximum": 0.5} for f in T.FEATURES},
                    },
                },
            },
        },
        "rationale": {"type": "string", "maxLength": 1000},
    },
}


def main() -> int:
    (OUT / "llm_prompt_v83.txt").write_text(PROMPT, encoding="utf-8")
    (OUT / "llm_response_schema_v83.json").write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")

    budget = {
        "enabled": False,
        "owner_authorization_required": True,
        "model": "qwen-flash-2025-07-28",
        "base_url": "https://maas.qianwenaiapi.com/compatible-mode/v1",
        "reasoning_note": "Offline single reusable policy generation, not per-state/per-step calls.",
        "planned_requests": 1,
        "max_requests_with_parse_retries": 3,
        "max_prompt_tokens_per_call": 6000,
        "max_completion_tokens_per_call": 600,
        "price_assumption_cny_per_million_input_output": [0.15, 1.5],
        "price_assumption_usd_per_million_input_output": [0.05, 0.4],
        "estimated_cost_1_call_cny": 0.0018,
        "max_cost_cny": 0.01,
        "max_cost_usd": 0.003,
        "retry_policy": "Retry only on API/transport error or strict JSON parse/validation failure; no reward-based selection among LLM outputs.",
        "api_key_env": "LLM_API_KEY (read from D:\\LLM_MAPPO-main\\.env at runtime; never stored in files/logs)",
    }
    (OUT / "llm_budget_v83.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2), encoding="utf-8")

    # White-list validation / mock dry-run (explicitly mock; not real T8 result).
    mock = {
        "weights": {**T.T6_WEIGHTS},
        "rules": [{"when": {"steps_left_lte": 40}, "adjust": {"urgency_norm": 0.05}}],
        "rationale": "mock validation only; not a real LLM output",
    }
    w, rules = T.validate_llm_policy(mock)
    states = [json.loads(l) for l in (PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for st in states:
        uids = T.assign_uids(st["llm_observation"], w, rules)
        rows.append({"state_idx": int(st["state_idx"]), "mock": True, "uids": ";".join(map(str, uids)),
                     "legality": len(set(uids)) == 4 and all(0 <= u <= 24 for u in uids)})
    (OUT / "mock_policy_v83.json").write_text(json.dumps(mock, ensure_ascii=False, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "t8_mock_candidates72.csv", index=False)
    meta = {"mock_all_valid": all(r["legality"] for r in rows), "n_states": len(rows),
            "mock_not_real": True, "schema_validated": True,
            "budget_enabled": False, "real_api_calls": 0,
            "prompt_tokens_estimate": len(PROMPT.split()) * 1.3}
    (OUT / "prepare_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
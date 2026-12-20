#!/usr/bin/env python
"""v84-Live schema hotfix1 zero-API end-to-end tests.

Tests the OLD frozen schema defect, fixed schema positives/negatives, the
adversarial regression inputs from the 3 real API attempts (NO reward
evaluation, NO freezing/selection), and an independently constructed mock
response through the complete post-call pipeline including scoring and legal
joint UID generation on a real cached development state.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import v84_physical_teacher as P  # noqa: E402

PREP = ROOT / "reports" / "v84_live_2026-12-20" / "llm_p7_prep"
OLD_SCHEMA = json.loads((PREP / "llm_response_schema_v84.json").read_text(encoding="utf-8"))
NEW_SCHEMA = json.loads((PREP / "llm_response_schema_v84_hotfix1.json").read_text(encoding="utf-8"))
OLD_VAL = jsonschema.Draft202012Validator(OLD_SCHEMA)
NEW_VAL = jsonschema.Draft202012Validator(NEW_SCHEMA)
OUT = ROOT / "reports" / "v84_live_2026-12-20" / "schema_hotfix1_test_report.json"

BASE_W = {
    "backlog_norm": 0.5, "service_cost_norm": -0.1, "unblocked_norm": 0.1,
    "sea_flag": 0.0, "zone_bonus": 0.05, "battery_norm": 0,
    "legal_link_q_norm": 0.3, "eve_link_q_norm": -0.2,
    "secrecy_margin_norm": 0.4, "jammed_secrecy_capacity_norm": 0.5,
    "est_processed_norm": 0.2, "est_compute_energy_norm": -0.1,
}


def valid_steps():
    return {
        "weights": copy.deepcopy(BASE_W),
        "interactions": [{"a": "backlog_norm", "b": "secrecy_margin_norm", "weight": 0.1}],
        "rules": [{"when": {"steps_left_lte": 20}, "weight_adjust": {"secrecy_margin_norm": 0.1}}],
        "rationale": "schema hotfix positive test with steps rule",
    }


def valid_jammer():
    p = valid_steps()
    p["rules"] = [{"when": {"jammer_power_gt": 0.75}, "weight_adjust": {"jammed_secrecy_capacity_norm": 0.1}}]
    p["rationale"] = "schema hotfix positive test with jammer rule"
    return p


def valid_norule():
    p = valid_steps()
    p["interactions"] = []
    p["rules"] = []
    p["rationale"] = "schema hotfix positive test without rule/interaction"
    return p


def strict_ok(obj):
    NEW_VAL.validate(obj)
    P.validate_p7_policy(obj)
    return True


def strict_reject(obj):
    reasons = []
    try:
        NEW_VAL.validate(obj)
    except jsonschema.ValidationError as e:
        reasons.append("schema:" + str(e).splitlines()[0][:160])
    try:
        P.validate_p7_policy(obj)
    except Exception as e:
        reasons.append("whitelist:" + str(e)[:160])
    return len(reasons) > 0, reasons


def main():
    rows = []

    def record(name, expected, passed, detail=""):
        rows.append({"test": name, "expected": expected, "passed": bool(passed), "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    # 1. Reproduce old defect on a structurally valid steps-rule policy.
    old_rej = False
    old_err = ""
    try:
        OLD_VAL.validate(valid_steps())
    except jsonschema.ValidationError as e:
        old_rej = True
        old_err = str(e).splitlines()[0][:220]
    record("old_schema_reproduces_additionalProperties_defect", True, old_rej, old_err)

    # 2-4. Fixed schema positives.
    for name, obj in [("fixed_valid_steps_left_lte", valid_steps()),
                      ("fixed_valid_jammer_power_gt", valid_jammer()),
                      ("fixed_valid_no_rule_no_interaction", valid_norule())]:
        try:
            strict_ok(obj)
            record(name, True, True, "schema + P6 whitelist pass")
        except Exception as e:
            record(name, True, False, f"{type(e).__name__}: {e}")

    # 5. Negative suite.
    neg = []
    p = valid_steps(); p["when_extra"] = 1; neg.append(("extra_top_level_field", p))
    p = valid_steps(); p["rules"][0]["when"]["extra"] = 1; neg.append(("extra_when_field", p))
    p = valid_steps(); p["rules"][0]["when"] = {"steps_left_lte": "20"}; neg.append(("wrong_type_string_steps", p))
    p = valid_steps(); p["rules"][0]["when"] = {"steps_left_lte": 30}; neg.append(("illegal_steps_threshold_30", p))
    p = valid_steps(); p["rules"][0]["when"] = {"steps_left_lt": 20}; neg.append(("illegal_operator_key", p))
    p = valid_steps(); p["rules"][0]["when"] = {"jammer_power_gt": 0.5}; neg.append(("illegal_jammer_threshold_0.5", p))
    p = valid_steps(); p["weights"]["backlog_norm"] = 1.5; neg.append(("over_range_weight", p))
    p = valid_steps(); p["interactions"] = [p["interactions"][0], {"a": "backlog_norm", "b": "legal_link_q_norm", "weight": 0.1}]; neg.append(("multiple_interactions", p))
    p = valid_steps(); p["rules"] = [p["rules"][0], {"when": {"steps_left_lte": 20}, "weight_adjust": {"eve_link_q_norm": -0.1}}]; neg.append(("multiple_rules", p))
    p = valid_steps(); p["weights"]["unknown_feature"] = 0.1; neg.append(("unknown_weight_feature", p))
    p = valid_steps(); p["weights"]["battery_norm"] = 0.05; neg.append(("battery_nonzero_weight", p))
    p = valid_jammer(); p["rules"][0]["weight_adjust"] = {"battery_norm": 0.1}; neg.append(("battery_in_rule_adjust", p))
    p = valid_steps(); p["interactions"][0] = {"a": "backlog_norm", "b": "eve_link_q_norm", "weight": 0.1}; neg.append(("unknown_interaction_pair", p))
    p = valid_steps(); p["rules"][0]["weight_adjust"] = {"secrecy_margin_norm": 0.3}; neg.append(("rule_delta_over_0.2", p))
    p = valid_steps(); p["interactions"][0]["weight"] = 0.5; neg.append(("interaction_weight_over_0.3", p))
    for name, obj in neg:
        ok, reasons = strict_reject(obj)
        record("reject_" + name, True, ok, "; ".join(reasons))

    # 6. Regression on the 3 real API responses under fixed schema, purely as validator regression.
    # Not frozen, not scored, no reward evaluated, not selected for any experiment.
    RES = ROOT / "reports" / "v84_live_2026-12-20" / "p7_real_result.json"
    regression = []
    if RES.exists():
        res = json.loads(RES.read_text(encoding="utf-8"))
        for a in res.get("attempts", []):
            raw = a.get("raw_response")
            if not raw:
                continue
            obj = json.loads(raw)
            try:
                strict_ok(obj)
                regression.append({"attempt": a["attempt"], "fixed_schema_and_whitelist": "pass",
                                   "used_for_policy_or_reward": False})
            except Exception as e:
                regression.append({"attempt": a["attempt"], "fixed_schema_and_whitelist": f"fail: {e}",
                                   "used_for_policy_or_reward": False})
        record("regression_3_previous_real_responses_fixed_schema_only", True,
               all(x["fixed_schema_and_whitelist"] == "pass" for x in regression),
               json.dumps(regression, ensure_ascii=False))

    # 7. Independently constructed mock response through full post-call pipeline.
    mock = valid_jammer()
    mock["rationale"] = "independent deterministic mock for E2E hotfix pipeline"
    mock_raw = json.dumps(mock, ensure_ascii=False)
    e2e = {"mock_not_real_llm": True}
    try:
        obj = json.loads(mock_raw)
        NEW_VAL.validate(obj)
        pol = P.validate_p7_policy(obj)
        canonical = json.dumps(pol, sort_keys=True, ensure_ascii=False)
        sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        e2e.update({"schema_pass": True, "whitelist_pass": True, "canonical_sha256": sha,
                    "serialized_chars": len(canonical)})

        # Build a real cached development state using existing v83-Live confirm states and DeployGate_s0 ep100.
        import eval_v80_2026_12_17 as E  # noqa: E402
        import v81_stage2_teacher_audit as V81  # noqa: E402
        import v82_teacher72_fair_compare as V82  # noqa: E402
        from v84_controls_eval import decode_off_k  # noqa: E402
        CONF = ROOT / "reports" / "v83_live_2026-12-18" / "confirm"
        states = [json.loads(l) for l in (CONF / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rr = next(r for r in states if int(r["train_seed"]) == 0 and int(r["ckpt_ep"]) == 100)
        runner = E.S.build_runner("DeployGate_s0", 100, seed=98000)
        runner.agent.actor.eval()
        M = int(runner.env.M); actor = runner.agent.actor
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents = st["snap"], st["obs"], st["agents"]
        a_greedy = st["greedy_action"]
        offk = [decode_off_k(runner.env, a_greedy[aid]) for aid in agents]
        uids = P.assign_uids_v84(rr["llm_observation"], pol, offk)
        legal = V81._legality(uids, M)
        conf = V81._conflicts(uids)
        act, _ = V81._action_from_uids(actor, obs_dict, agents, uids, M)
        # score matrix also loads cleanly on this state
        sc = P.score_matrix_v84(rr["llm_observation"], pol, offk)
        e2e.update({
            "state_idx": int(rr["state_idx"]), "scene_seed": int(rr["scene_seed"]),
            "gate_step": int(rr["gate_step"]), "agents": list(agents),
            "candidate_uids": list(map(int, uids)), "uid_legality_rate": float(legal),
            "internal_uid_conflicts": float(conf), "score_matrix_shape": list(sc.shape),
            "continuous_action_shape": [len(act)], "e2e_pass": bool(legal == 1.0 and conf == 0.0 and sc.shape[0] == len(agents)),
        })
        record("mock_e2e_schema_whitelist_serialize_hash_score_assign_legal", True, e2e["e2e_pass"], json.dumps(e2e, ensure_ascii=False))
    except Exception as e:
        e2e["error"] = f"{type(e).__name__}: {e}"
        e2e["e2e_pass"] = False
        record("mock_e2e_schema_whitelist_serialize_hash_score_assign_legal", True, False, e2e["error"])

    report = {
        "created_at_utc+8": time.strftime("%Y-%m-%dT%H:%M:%S+0800"),
        "old_schema": "llm_response_schema_v84.json", "old_schema_sha256": hashlib.sha256((PREP / "llm_response_schema_v84.json").read_bytes()).hexdigest(),
        "new_schema": "llm_response_schema_v84_hotfix1.json", "new_schema_sha256": hashlib.sha256((PREP / "llm_response_schema_v84_hotfix1.json").read_bytes()).hexdigest(),
        "all_passed": all(r["passed"] for r in rows),
        "n_tests": len(rows), "n_passed": sum(r["passed"] for r in rows),
        "tests": rows, "previous_real_responses_regression": regression, "mock_e2e": e2e,
        "note": "Previous 3 real responses used ONLY as validator regression; never frozen, never reward-evaluated, never selected for experiments.",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v84-live] all_passed={report['all_passed']} ({report['n_passed']}/{report['n_tests']}) report={OUT}", flush=True)
    return 0 if report["all_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
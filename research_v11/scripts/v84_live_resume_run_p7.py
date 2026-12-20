#!/usr/bin/env python
"""v84-Live Schema Hotfix & Resume: new authorized P7 real LLM generation.

New owner authorization (2026-12-20): model qwen-flash-2025-07-28; one normal
request; max 3 new calls including strict parse/transport retries; prompt
<=6000, completion <=800; new cost cap CNY 0.00751765 (prior actual
0.00248235 + new <= 0.01). First valid policy frozen immediately. Deterministic
validator/code defect -> stop, do not auto-retry. Old HALTED artifacts untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v84_physical_teacher as P  # noqa: E402

ENV_PATH = Path(r"D:\LLM_MAPPO-main\.env")
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
OUTDIR = ROOT / "reports" / "v84_live_2026-12-20"
PREP = OUTDIR / "llm_p7_prep"
OUTFILE = OUTDIR / "p7_hotfix1_real_result.json"
FROZEN_POLICY = OUTDIR / "p7_hotfix1_policy_frozen.json"
RUNTIME_BUDGET = OUTDIR / "llm_budget_runtime_p7_hotfix1.json"
TEST_REPORT = OUTDIR / "schema_hotfix1_test_report.json"
OLD_RESULT = OUTDIR / "p7_real_result.json"
TZ = timezone(timedelta(hours=8))

MAX_CALLS = 3
MAX_PROMPT = 6000
MAX_COMPLETION = 800
NEW_CAP_CNY = 0.00751765
PRIOR_ACTUAL_CNY = 0.00248235
CUM_CAP_CNY = 0.01
PRICE_IN = 0.15 / 1e6
PRICE_OUT = 1.5 / 1e6
CONS_MAX_CALL_CNY = MAX_PROMPT * PRICE_IN + MAX_COMPLETION * PRICE_OUT  # 0.0021


def load_key() -> str:
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("LLM_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("LLM_API_KEY not found in .env")


def scrub(text: str, key: str) -> str:
    if not isinstance(text, str):
        return text
    text = text.replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "[REDACTED]", text)


def parse_strict(content: str, schema_obj: dict, validator):
    """Returns (policy_or_None, reason, deterministic_code_defect)."""
    s = content.strip()
    if not s:
        return None, "empty response", False
    if s.startswith("```"):
        return None, "markdown fence not allowed; expected pure JSON", False
    try:
        obj = json.loads(s)
    except Exception as e:
        return None, f"invalid json: {type(e).__name__}: {str(e)[:180]}", False
    try:
        validator.validate(obj)
    except jsonschema.ValidationError as e:
        return None, f"strict json schema invalid: {str(e).splitlines()[0][:240]}", False
    except Exception as e:
        return None, f"DETERMINISTIC_SCHEMA_CODE_DEFECT: {type(e).__name__}: {str(e)[:240]}", True
    try:
        pol = P.validate_p7_policy(obj)
    except (ValueError, TypeError, KeyError) as e:
        return None, f"P6-domain whitelist invalid: {type(e).__name__}: {str(e)[:240]}", False
    except Exception as e:
        return None, f"DETERMINISTIC_WHITELIST_CODE_DEFECT: {type(e).__name__}: {str(e)[:240]}", True
    return pol, "ok", False


def main() -> int:
    if OUTFILE.exists() and OUTFILE.name == "p7_hotfix1_real_result.json":
        prior = json.loads(OUTFILE.read_text(encoding="utf-8"))
        if prior.get("frozen") and prior.get("ok"):
            print(f"[v84-live-hotfix1] frozen P7 already exists, refusing to re-call: {OUTFILE}", flush=True)
            return 0

    prompt_path = PREP / "llm_prompt_v84.txt"
    schema_path = PREP / "llm_response_schema_v84_hotfix1.json"
    budget_path = PREP / "llm_budget_v84_hotfix1.json"
    prompt = prompt_path.read_text(encoding="utf-8")
    schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    test_rep = json.loads(TEST_REPORT.read_text(encoding="utf-8"))

    # Mandatory pre-call gates.
    if not test_rep.get("all_passed"):
        raise SystemExit("REFUSE: hotfix zero-API test report is not all_passed")
    schema_sha = hashlib.sha256(schema_path.read_bytes()).hexdigest()
    if schema_sha != budget["schema_sha256"] or schema_sha != test_rep["new_schema_sha256"]:
        raise SystemExit("REFUSE: hotfix schema SHA256 mismatch with frozen budget/test report")
    if not (budget["new_cost_cap_cny"] == NEW_CAP_CNY and round(PRIOR_ACTUAL_CNY + NEW_CAP_CNY, 8) <= CUM_CAP_CNY + 1e-12):
        raise SystemExit("REFUSE: budget files mismatch authorization")
    if abs(CONS_MAX_CALL_CNY - 0.0021) > 1e-12 or MAX_CALLS * CONS_MAX_CALL_CNY > NEW_CAP_CNY + 1e-12:
        raise SystemExit("REFUSE: conservative 3-call cost exceeds new cap")
    if not OLD_RESULT.exists():
        raise SystemExit("REFUSE: prior HALTED record missing")
    old_res = json.loads(OLD_RESULT.read_text(encoding="utf-8"))
    if not (old_res.get("ok") is False and old_res.get("frozen") is False and abs(old_res.get("total_cost_cny", 0) - PRIOR_ACTUAL_CNY) < 1e-9):
        raise SystemExit("REFUSE: prior HALTED record integrity check failed")
    est_prompt_tokens = int((len(prompt) + 3) // 4 + 40)
    if est_prompt_tokens > MAX_PROMPT:
        raise SystemExit("REFUSE: prompt estimate exceeds cap")

    key = load_key()
    os.environ["V81_LLM_API_KEY"] = key
    os.environ["V81_LLM_BASE_URL"] = BASE_URL
    os.environ["V81_ENABLE_LLM_API"] = "1"
    validator = jsonschema.Draft202012Validator(schema_obj)

    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    activation = datetime.now(TZ).isoformat(timespec="seconds")
    runtime = {
        "enabled": True,
        "owner_authorized": True,
        "authorized_plan": "Schema Hotfix & Resume (owner 2026-12-20)",
        "activation_time_utc+8": activation,
        "model": "qwen-flash-2025-07-28",
        "base_url": BASE_URL,
        "new_max_calls": MAX_CALLS,
        "max_prompt_tokens_per_call": MAX_PROMPT,
        "max_completion_tokens_per_call": MAX_COMPLETION,
        "new_cost_cap_cny": NEW_CAP_CNY,
        "prior_actual_cost_cny": PRIOR_ACTUAL_CNY,
        "cumulative_cost_cap_cny": CUM_CAP_CNY,
        "pricing_cny_per_million_input_output": [0.15, 1.5],
        "conservative_max_cost_per_call_cny": round(CONS_MAX_CALL_CNY, 8),
        "conservative_max_cost_3_calls_cny": round(3 * CONS_MAX_CALL_CNY, 8),
        "price_check": "Alibaba Cloud Model Studio qwen-flash public list price checked 2026-12-20: CNY 0.15/1M input, CNY 1.5/1M output (conservative non-batch); recorded actual usage-based cost",
        "prompt_file": str(prompt_path), "prompt_sha256": prompt_sha,
        "schema_file": str(schema_path), "schema_sha256": schema_sha,
        "budget_file": str(budget_path), "budget_file_sha256": hashlib.sha256(budget_path.read_bytes()).hexdigest(),
        "hotfix_test_report": str(TEST_REPORT), "hotfix_test_report_sha256": hashlib.sha256(TEST_REPORT.read_bytes()).hexdigest(),
        "hotfix_all_tests_passed": True,
        "prior_halted_result": str(OLD_RESULT), "prior_halted_commit": "b2e2cf4",
        "retry_protocol": "max 3 new calls; retry only API/transport or strict schema/whitelist failure; deterministic validator/code defect -> stop immediately; first valid policy frozen immediately; no reward-based retry",
    }
    RUNTIME_BUDGET.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")

    import openai
    client = openai.OpenAI(api_key=key, base_url=BASE_URL, timeout=60.0)

    attempts = []
    calls = 0
    new_cost = 0.0
    frozen_policy = None
    ok = False
    stopped_by_code_defect = False

    for attempt in range(1, MAX_CALLS + 1):
        if calls >= MAX_CALLS:
            break
        if new_cost + CONS_MAX_CALL_CNY > NEW_CAP_CNY + 1e-12 or PRIOR_ACTUAL_CNY + new_cost + CONS_MAX_CALL_CNY > CUM_CAP_CNY + 1e-12:
            attempts.append({"attempt": attempt, "stage": "budget_guard", "reason": "budget guard stop before call",
                             "new_cumulative_cost_cny": round(new_cost, 8)})
            break
        t0 = time.perf_counter()
        rec = {"attempt": attempt, "request_start_time_utc+8": datetime.now(TZ).isoformat(timespec="seconds")}
        try:
            calls += 1
            resp = client.chat.completions.create(
                model="qwen-flash-2025-07-28",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=MAX_COMPLETION,
                response_format={"type": "json_object"},
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            ptok = int(getattr(usage, "prompt_tokens", 0) or 0)
            ctok = int(getattr(usage, "completion_tokens", 0) or 0)
            if ptok > MAX_PROMPT or ctok > MAX_COMPLETION:
                raise RuntimeError(f"token cap exceeded: prompt={ptok} completion={ctok}")
            c_cny = ptok * PRICE_IN + ctok * PRICE_OUT
            new_cost += c_cny
            rec.update({
                "model_requested": "qwen-flash-2025-07-28",
                "model_actual": str(getattr(resp, "model", "") or ""),
                "response_time_utc+8": datetime.now(TZ).isoformat(timespec="seconds"),
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": ptok, "completion_tokens": ctok,
                "cost_cny": round(c_cny, 8), "new_cumulative_cost_cny": round(new_cost, 8),
                "raw_response": scrub(content, key),
            })
            if new_cost > NEW_CAP_CNY + 1e-12 or PRIOR_ACTUAL_CNY + new_cost > CUM_CAP_CNY + 1e-12:
                rec["retry_reason"] = "cost guard exceeded; stop"
                attempts.append(rec)
                break
            parsed, reason, code_defect = parse_strict(content, schema_obj, validator)
            rec["parse_validation_reason"] = reason
            if code_defect:
                rec["retry_reason"] = "DETERMINISTIC_CODE_DEFECT_STOP"
                rec["stopped_by_code_defect"] = True
                attempts.append(rec)
                stopped_by_code_defect = True
                break
            if parsed is not None:
                rec["parsed_policy"] = parsed
                frozen_policy = parsed
                ok = True
                attempts.append(rec)
                break
            rec["retry_reason"] = reason
            attempts.append(rec)
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            err = scrub(f"{type(e).__name__}: {str(e)[:300]}", key)
            new_cost += CONS_MAX_CALL_CNY
            rec.update({
                "error": err, "retry_reason": "api_or_transport_error",
                "latency_ms": round(latency_ms, 2), "cost_cny": round(CONS_MAX_CALL_CNY, 8),
                "new_cumulative_cost_cny": round(new_cost, 8),
            })
            attempts.append(rec)

    frozen_at = datetime.now(TZ).isoformat(timespec="seconds") if ok else None
    canon = json.dumps(frozen_policy, sort_keys=True, ensure_ascii=False) if frozen_policy else None
    policy_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest() if canon else None
    if ok:
        FROZEN_POLICY.write_text(json.dumps({
            "frozen": True, "real": True, "mock": False,
            "frozen_at_utc+8": frozen_at, "model_requested": "qwen-flash-2025-07-28",
            "prompt_sha256": prompt_sha, "schema_file": "llm_response_schema_v84_hotfix1.json", "schema_sha256": schema_sha,
            "policy_canonical_sha256": policy_sha, "policy": frozen_policy,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "real": True, "mock": False,
        "authorized_run": "v84_live_2026-12-20_schema_hotfix1_resume_owner_authorized",
        "authorized_plan": runtime["authorized_plan"],
        "activation_time_utc+8": activation, "frozen": bool(ok), "ok": bool(ok),
        "frozen_at_utc+8": frozen_at,
        "stopped_by_code_defect": stopped_by_code_defect,
        "model_requested": "qwen-flash-2025-07-28",
        "model_actual": next((a.get("model_actual") for a in attempts if a.get("model_actual")), None),
        "base_url": BASE_URL, "n_api_calls": calls, "max_calls": MAX_CALLS,
        "prompt_file": str(prompt_path), "prompt_sha256": prompt_sha,
        "schema_file": str(schema_path), "schema_sha256": schema_sha,
        "budget_file": str(budget_path), "budget_sha256": runtime["budget_file_sha256"],
        "hotfix_test_report": str(TEST_REPORT), "hotfix_all_tests_passed": True,
        "prompt_chars": len(prompt), "estimated_prompt_tokens_local": est_prompt_tokens,
        "total_prompt_tokens_actual": sum(int(a.get("prompt_tokens", 0) or 0) for a in attempts),
        "total_completion_tokens_actual": sum(int(a.get("completion_tokens", 0) or 0) for a in attempts),
        "new_total_cost_cny": round(new_cost, 8),
        "prior_halted_actual_cost_cny": PRIOR_ACTUAL_CNY,
        "cumulative_cost_cny": round(PRIOR_ACTUAL_CNY + new_cost, 8),
        "new_cost_cap_cny": NEW_CAP_CNY, "cumulative_cost_cap_cny": CUM_CAP_CNY,
        "attempts": attempts,
        "final_raw_response": next((a.get("raw_response", "") for a in reversed(attempts) if "raw_response" in a), ""),
        "policy": frozen_policy,
        "policy_canonical_sha256": policy_sha,
        "frozen_policy_file": str(FROZEN_POLICY) if ok else None,
        "note": "Schema hotfix1 resume under new owner authorization. Prior 3 real responses preserved as HALTED records and used only as validator regression; never frozen/evaluated/selected. First valid policy frozen immediately.",
    }
    OUTFILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v84-live-hotfix1] ok={ok} calls={calls} new_cost={new_cost:.8f} cum_cost={PRIOR_ACTUAL_CNY+new_cost:.8f} stopped_by_code_defect={stopped_by_code_defect}", flush=True)
    if ok:
        print(f"[v84-live-hotfix1] policy_sha256={policy_sha}", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
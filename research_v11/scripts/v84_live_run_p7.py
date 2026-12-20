#!/usr/bin/env python
"""v84-Live: authorized real-LLM P7 physics-aware structured policy generation.

Owner authorization (2026-12-20, Plan A): model qwen-flash-2025-07-28; normal
request 1, at most 3 calls including API/transport/strict-schema parse retries;
prompt <=6000 tokens; completion <=800 tokens; total cost <= CNY 0.01; no
qwen-plus or stronger model; no per-state/online paid calls. Key is read at
runtime from D:/LLM_MAPPO-main/.env and never written/logged. First valid
policy is frozen immediately; no reward-based retry or prompt editing.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v84_physical_teacher as P  # noqa: E402

ENV_PATH = Path(r"D:\LLM_MAPPO-main\.env")
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
PREP = ROOT / "reports" / "v84_live_2026-12-20" / "llm_p7_prep"
OUTDIR = ROOT / "reports" / "v84_live_2026-12-20"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTFILE = OUTDIR / "p7_real_result.json"
RUNTIME_BUDGET = OUTDIR / "llm_budget_runtime_p7.json"
TZ = timezone(timedelta(hours=8))

MAX_CALLS = 3
MAX_PROMPT = 6000
MAX_COMPLETION = 800
MAX_COST_CNY = 0.01
PRICE_CNY_IN = 0.15 / 1e6
PRICE_CNY_OUT = 1.5 / 1e6
CONSERVATIVE_MAX_PER_CALL_CNY = MAX_PROMPT * PRICE_CNY_IN + MAX_COMPLETION * PRICE_CNY_OUT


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


def parse_strict(content: str, schema: dict):
    s = content.strip()
    if not s:
        return None, "empty response"
    if s.startswith("```"):
        return None, "markdown fence not allowed; expected pure JSON"
    try:
        obj = json.loads(s)
    except Exception as e:
        return None, f"invalid json: {type(e).__name__}: {str(e)[:180]}"
    try:
        import jsonschema  # type: ignore
        jsonschema.validate(instance=obj, schema=schema)
    except ImportError:
        pass
    except Exception as e:
        return None, f"strict json schema invalid: {type(e).__name__}: {str(e)[:240]}"
    try:
        pol = P.validate_p7_policy(obj)
    except Exception as e:
        return None, f"whitelist/P6-domain invalid: {type(e).__name__}: {str(e)[:240]}"
    return pol, "ok"


def main() -> int:
    if OUTFILE.exists():
        prior = json.loads(OUTFILE.read_text(encoding="utf-8"))
        if prior.get("frozen") and prior.get("ok"):
            print(f"[v84-live] frozen P7 policy already exists, refusing to re-call: {OUTFILE}", flush=True)
            return 0

    prompt_path = PREP / "llm_prompt_v84.txt"
    schema_path = PREP / "llm_response_schema_v84.json"
    budget_path = PREP / "llm_budget_v84.json"
    prompt = prompt_path.read_text(encoding="utf-8")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    base_budget = json.loads(budget_path.read_text(encoding="utf-8"))
    est_prompt_tokens = int((len(prompt) + 3) // 4 + 40)
    if est_prompt_tokens > MAX_PROMPT:
        raise SystemExit(f"estimated prompt tokens {est_prompt_tokens} > {MAX_PROMPT}")
    if not (base_budget.get("primary_model") == "qwen-flash-2025-07-28"
            and base_budget.get("primary_max_requests_with_parse_retries") == 3
            and base_budget.get("max_cost_primary_cny") == MAX_COST_CNY
            and base_budget.get("max_completion_tokens_per_call") == MAX_COMPLETION
            and base_budget.get("max_prompt_tokens_per_call") == MAX_PROMPT
            and base_budget.get("optional_stronger_reasoning_control", {}).get("enabled") is False):
        raise SystemExit("prepared budget file does not match authorized Plan A; refusing to call")

    key = load_key()
    os.environ["V81_LLM_API_KEY"] = key
    os.environ["V81_LLM_BASE_URL"] = BASE_URL
    os.environ["V81_ENABLE_LLM_API"] = "1"

    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    schema_sha = hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    author_time = datetime.now(TZ).isoformat(timespec="seconds")
    runtime = {
        "enabled": True,
        "owner_authorized": True,
        "authorized_plan": "Plan A (owner 2026-12-20 message)",
        "authorized_run": "v84_live_2026-12-20_owner_authorized_P7_physics_LLM",
        "activation_time_utc+8": author_time,
        "model": "qwen-flash-2025-07-28",
        "base_url": BASE_URL,
        "planned_requests": 1,
        "max_requests_with_parse_retries": MAX_CALLS,
        "max_prompt_tokens_per_call": MAX_PROMPT,
        "max_completion_tokens_per_call": MAX_COMPLETION,
        "max_cost_cny": MAX_COST_CNY,
        "pricing_cny_per_million_input_output": [0.15, 1.5],
        "conservative_max_cost_per_call_cny": round(CONSERVATIVE_MAX_PER_CALL_CNY, 8),
        "conservative_max_cost_3_calls_cny": round(3 * CONSERVATIVE_MAX_PER_CALL_CNY, 8),
        "price_check_note": "uses same documented CNY pricing assumption as v83-Live runtime; actual usage cost recorded per call and guarded <= CNY 0.01",
        "api_key_source": "D:/LLM_MAPPO-main/.env LLM_API_KEY (runtime only; never stored/logged)",
        "estimated_prompt_tokens_local": est_prompt_tokens,
        "prompt_file": str(prompt_path),
        "schema_file": str(schema_path),
        "budget_file": str(budget_path),
        "prompt_sha256": prompt_sha,
        "schema_sha256": schema_sha,
        "budget_file_sha256": hashlib.sha256(budget_path.read_bytes()).hexdigest(),
        "budget_guard": "before each call: cumulative actual cost + conservative per-call max <= max_cost_cny; after call: actual usage cost added and checked; stop if exceeded",
        "retry_protocol": "retry identical prompt only on API/transport error or strict schema/whitelist parse failure; max 3 calls; no reward-based retry",
    }
    RUNTIME_BUDGET.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")

    import openai  # local import after guards
    client = openai.OpenAI(api_key=key, base_url=BASE_URL, timeout=60.0)

    attempts = []
    calls = 0
    cost_cny = 0.0
    frozen_policy = None
    ok = False

    for attempt in range(1, MAX_CALLS + 1):
        if calls >= MAX_CALLS:
            break
        if cost_cny + CONSERVATIVE_MAX_PER_CALL_CNY > MAX_COST_CNY + 1e-12:
            attempts.append({"attempt": attempt, "stage": "budget_guard", "reason": "budget guard stop before call",
                             "cumulative_cost_cny": round(cost_cny, 8)})
            break
        req_start = datetime.now(TZ).isoformat(timespec="seconds")
        t0 = time.perf_counter()
        rec = {"attempt": attempt, "request_start_time_utc+8": req_start}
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
            c_cny = ptok * PRICE_CNY_IN + ctok * PRICE_CNY_OUT
            cost_cny += c_cny
            rec.update({
                "model_requested": "qwen-flash-2025-07-28",
                "model_actual": str(getattr(resp, "model", "") or ""),
                "response_time_utc+8": datetime.now(TZ).isoformat(timespec="seconds"),
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "cost_cny": round(c_cny, 8),
                "cumulative_cost_cny": round(cost_cny, 8),
                "raw_response": scrub(content, key),
            })
            if cost_cny > MAX_COST_CNY + 1e-12:
                rec["retry_reason"] = "cost guard exceeded; stop"
                attempts.append(rec)
                break
            parsed, reason = parse_strict(content, schema)
            rec["parse_validation_reason"] = reason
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
            # Conservative accounting for an API exception that might have been sent/billed.
            cost_cny += CONSERVATIVE_MAX_PER_CALL_CNY
            rec.update({
                "error": err,
                "retry_reason": "api_or_transport_error",
                "latency_ms": round(latency_ms, 2),
                "cost_cny": round(CONSERVATIVE_MAX_PER_CALL_CNY, 8),
                "cumulative_cost_cny": round(cost_cny, 8),
            })
            attempts.append(rec)

    result = {
        "real": True,
        "mock": False,
        "authorized_run": runtime["authorized_run"],
        "authorized_plan": runtime["authorized_plan"],
        "activation_time_utc+8": author_time,
        "frozen": bool(ok),
        "ok": bool(ok),
        "frozen_at_utc+8": datetime.now(TZ).isoformat(timespec="seconds") if ok else None,
        "model_requested": "qwen-flash-2025-07-28",
        "model_actual": next((a.get("model_actual") for a in attempts if a.get("model_actual")), None),
        "base_url": BASE_URL,
        "n_api_calls": calls,
        "max_calls": MAX_CALLS,
        "prompt_sha256": prompt_sha,
        "schema_sha256": schema_sha,
        "prompt_file": str(prompt_path),
        "schema_file": str(schema_path),
        "budget_file": str(budget_path),
        "prompt_chars": len(prompt),
        "estimated_prompt_tokens_local": est_prompt_tokens,
        "total_prompt_tokens_actual": sum(int(a.get("prompt_tokens", 0) or 0) for a in attempts),
        "total_completion_tokens_actual": sum(int(a.get("completion_tokens", 0) or 0) for a in attempts),
        "total_cost_cny": round(cost_cny, 8),
        "total_cost_note": "sum of actual usage-based cost for successful responses plus conservative per-call max for exception attempts",
        "attempts": attempts,
        "final_raw_response": next((a.get("raw_response", "") for a in reversed(attempts) if "raw_response" in a), ""),
        "policy": frozen_policy,
        "policy_canonical_sha256": (hashlib.sha256(json.dumps(frozen_policy, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest() if frozen_policy else None),
        "note": "Authorized one-shot P7 Plan A. Frozen immediately upon first schema/whitelist/P6-domain valid policy; no reward-based retry or reselection; no stronger model.",
    }
    OUTFILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v84-live] ok={ok} calls={calls} cost_cny={cost_cny:.8f} frozen={ok}", flush=True)
    if ok:
        print(f"[v84-live] policy_sha256={result['policy_canonical_sha256']}", flush=True)
    else:
        print("[v84-live] no valid policy after authorized attempts; NOT retrying beyond budget", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
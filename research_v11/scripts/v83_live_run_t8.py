#!/usr/bin/env python
"""v83-Live: authorized real-LLM T8 structured scheduling policy generation.

Owner authorization (2026-12-18): model qwen-flash-2025-07-28; 1 planned call,
at most 3 calls including parse/transport retries; prompt <=6000 tokens;
completion <=600 tokens; total cost <= CNY 0.01. Key is read at runtime from
D:/LLM_MAPPO-main/.env and never written/logged. Once a valid policy is
obtained it is frozen immediately; no reward-based reselection or extra calls.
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
import v83_scoring_teacher as T  # noqa: E402

ENV_PATH = Path(r"D:\LLM_MAPPO-main\.env")
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
PREP = ROOT / "reports" / "v83_2026-12-18" / "llm_t8_prep"
OUTDIR = ROOT / "reports" / "v83_live_2026-12-18"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTFILE = OUTDIR / "t8_real_result.json"
RUNTIME_BUDGET = OUTDIR / "llm_budget_runtime.json"
TZ = timezone(timedelta(hours=8))

MAX_CALLS = 3
MAX_PROMPT = 6000
MAX_COMPLETION = 600
MAX_COST_CNY = 0.01
MAX_COST_USD = 0.003
PRICE_CNY_IN = 0.15 / 1e6
PRICE_CNY_OUT = 1.5 / 1e6
PRICE_USD_IN = 0.05 / 1e6
PRICE_USD_OUT = 0.4 / 1e6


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


def parse_strict(content: str):
    s = content.strip()
    if not s:
        return None, "empty response"
    try:
        obj = json.loads(s)
    except Exception as e:
        return None, f"invalid json: {type(e).__name__}: {str(e)[:180]}"
    try:
        weights, rules = T.validate_llm_policy(obj)
    except Exception as e:
        return None, f"schema/whitelist invalid: {type(e).__name__}: {str(e)[:180]}"
    return {"weights": weights, "rules": rules, "rationale": str(obj.get("rationale", ""))}, "ok"


def main() -> int:
    if OUTFILE.exists():
        prior = json.loads(OUTFILE.read_text(encoding="utf-8"))
        if prior.get("frozen") and prior.get("ok"):
            print(f"[v83-live] frozen policy already exists, refusing to re-call: {OUTFILE}", flush=True)
            return 0

    prompt = (PREP / "llm_prompt_v83.txt").read_text(encoding="utf-8")
    schema = json.loads((PREP / "llm_response_schema_v83.json").read_text(encoding="utf-8"))
    base_budget = json.loads((PREP / "llm_budget_v83.json").read_text(encoding="utf-8"))
    est_prompt_tokens = int((len(prompt) + 3) // 4 + 40)
    if est_prompt_tokens > MAX_PROMPT:
        raise SystemExit(f"estimated prompt tokens {est_prompt_tokens} > {MAX_PROMPT}")

    key = load_key()
    os.environ["V81_LLM_API_KEY"] = key
    os.environ["V81_LLM_BASE_URL"] = BASE_URL
    os.environ["V81_ENABLE_LLM_API"] = "1"

    runtime = {
        "enabled": True,
        "owner_authorized": True,
        "authorized_run": "v83_live_2026-12-18_owner_authorized_T8",
        "model": "qwen-flash-2025-07-28",
        "base_url": BASE_URL,
        "planned_requests": 1,
        "max_requests_with_parse_retries": MAX_CALLS,
        "max_prompt_tokens_per_call": MAX_PROMPT,
        "max_completion_tokens_per_call": MAX_COMPLETION,
        "max_cost_cny": MAX_COST_CNY,
        "max_cost_usd": MAX_COST_USD,
        "pricing_cny_per_million_input_output": [0.15, 1.5],
        "pricing_usd_per_million_input_output": [0.05, 0.4],
        "api_key_source": "D:/LLM_MAPPO-main/.env LLM_API_KEY (runtime only; never stored)",
        "estimated_prompt_tokens_local": est_prompt_tokens,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
    }
    RUNTIME_BUDGET.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")

    import openai  # local import after guard
    client = openai.OpenAI(api_key=key, base_url=BASE_URL, timeout=60.0)

    attempts = []
    calls = 0
    cost_cny = cost_usd = 0.0
    frozen_policy = None
    ok = False

    for attempt in range(1, MAX_CALLS + 1):
        if calls >= MAX_CALLS:
            break
        if cost_cny + 0.0018 > MAX_COST_CNY or cost_usd + 0.0006 > MAX_COST_USD:
            attempts.append({"attempt": attempt, "stage": "budget_guard", "reason": "budget guard stop before call"})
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
            c_cny = ptok * PRICE_CNY_IN + ctok * PRICE_CNY_OUT
            c_usd = ptok * PRICE_USD_IN + ctok * PRICE_USD_OUT
            cost_cny += c_cny
            cost_usd += c_usd
            rec.update({
                "model_requested": "qwen-flash-2025-07-28",
                "model_actual": str(getattr(resp, "model", "") or ""),
                "response_time_utc+8": datetime.now(TZ).isoformat(timespec="seconds"),
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "cost_cny": round(c_cny, 8),
                "cost_usd": round(c_usd, 8),
                "raw_response": scrub(content, key),
            })
            parsed, reason = parse_strict(content)
            rec["parse_validation_reason"] = reason
            if parsed is not None:
                rec["parsed_policy"] = parsed
                frozen_policy = parsed
                ok = True
                attempts.append(rec)
                break
            else:
                rec["retry_reason"] = reason
                attempts.append(rec)
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            err = scrub(f"{type(e).__name__}: {str(e)[:300]}", key)
            rec.update({
                "error": err,
                "retry_reason": "api_or_transport_error",
                "latency_ms": round(latency_ms, 2),
                "cost_cny": 0.0,
                "cost_usd": 0.0,
            })
            # conservative worst-case cost accounting for timed-out exception after send
            cost_cny += 0.0018
            cost_usd += 0.0006
            attempts.append(rec)

    result = {
        "real": True,
        "mock": False,
        "authorized_run": runtime["authorized_run"],
        "frozen": bool(ok),
        "ok": bool(ok),
        "frozen_at_utc+8": datetime.now(TZ).isoformat(timespec="seconds") if ok else None,
        "model_requested": "qwen-flash-2025-07-28",
        "base_url": BASE_URL,
        "n_api_calls": calls,
        "max_calls": MAX_CALLS,
        "prompt_sha256": runtime["prompt_sha256"],
        "schema_sha256": runtime["schema_sha256"],
        "prompt_chars": len(prompt),
        "estimated_prompt_tokens_local": est_prompt_tokens,
        "total_prompt_tokens_actual": sum(int(a.get("prompt_tokens", 0) or 0) for a in attempts),
        "total_completion_tokens_actual": sum(int(a.get("completion_tokens", 0) or 0) for a in attempts),
        "total_cost_cny": round(cost_cny, 8),
        "total_cost_usd": round(cost_usd, 8),
        "attempts": attempts,
        "final_raw_response": next((a.get("raw_response", "") for a in reversed(attempts) if "raw_response" in a), ""),
        "policy": frozen_policy,
        "policy_canonical_sha256": (hashlib.sha256(json.dumps(frozen_policy, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest() if frozen_policy else None),
        "note": "Authored/authorized one-shot T8 generation. Frozen immediately upon first schema/whitelist-valid policy; no reward-based retry or reselection.",
    }
    OUTFILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v83-live] ok={ok} calls={calls} cost_cny={cost_cny:.6f} cost_usd={cost_usd:.6f} frozen={ok}", flush=True)
    if ok:
        print(f"[v83-live] policy_sha256={result['policy_canonical_sha256']}", flush=True)
    else:
        print("[v83-live] no valid policy after authorized attempts; NOT retrying beyond budget", flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
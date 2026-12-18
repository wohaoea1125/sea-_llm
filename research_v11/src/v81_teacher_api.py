"""Guarded real-LLM teacher interface prepared for v81 (DISABLED by default).

No network call is made unless ALL of the following hold:
  * llm_budget_v81.json has ``enabled: true``;
  * environment variable ``V81_ENABLE_LLM_API=1`` is set;
  * the configured API key environment variable exists.

The caller must also obtain explicit user authorization before enabling.
This module exposes deterministic prompt construction, strict JSON parsing,
schema/legality validation, retries, hard call/token/cost caps, and a mock
client used by the zero-API test suite.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
DEFAULT_BUDGET = PREP / "llm_budget_v81.json"
DEFAULT_PROMPT = PREP / "llm_prompt_v81.txt"
NUM_USERS = 25
NUM_UAVS = 4
UAV_KEYS = [f"uav_{i}" for i in range(NUM_UAVS)]


def load_budget(path: Path | str = DEFAULT_BUDGET) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_prompt(template_path: Path | str, env_state: Dict[str, Any]) -> str:
    tmpl = Path(template_path).read_text(encoding="utf-8")
    state_json = json.dumps(env_state, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"))
    return tmpl.replace("__ENV_STATE_JSON__", state_json)


def estimate_prompt_tokens(prompt: str) -> int:
    # Conservative ASCII/JSON estimate: ~4 chars/token + 80 chat overhead.
    return int((len(prompt) + 3) // 4 + 80)


def parse_joint_uids(text: str, num_users: int = NUM_USERS,
                     num_uavs: int = NUM_UAVS) -> Tuple[bool, str, Dict[str, int]]:
    """Parse and validate a strict JSON joint-UID response.

    Accepts an optional markdown code fence; rejects prose surrounding JSON.
    Returns (ok, reason, uids_dict).
    """
    if not isinstance(text, str) or not text.strip():
        return False, "empty response", {}
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.S | re.I)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"invalid json: {e}", {}
    if not isinstance(obj, dict) or set(obj.keys()) != {"uav_uids"}:
        return False, "top-level schema must contain only uav_uids", {}
    body = obj.get("uav_uids")
    if not isinstance(body, dict):
        return False, "uav_uids must be an object", {}
    if set(body.keys()) != set(UAV_KEYS):
        return False, "uav_uids must contain exactly uav_0..uav_3", {}
    out = {}
    for k in UAV_KEYS:
        v = body[k]
        if isinstance(v, bool) or not isinstance(v, int):
            return False, f"{k} must be integer", {}
        if v < 0 or v >= int(num_users):
            return False, f"{k} out of range [0,{num_users-1}]", {}
        out[k] = int(v)
    vals = list(out.values())
    if len(set(vals)) != len(vals):
        return False, f"duplicate UIDs: {vals}", {}
    return True, "ok", out


def uids_to_list(uids: Dict[str, int]) -> List[int]:
    return [int(uids[k]) for k in UAV_KEYS]


class V81LLMTeacher:
    """Budgeted chat-completions client (disabled unless explicitly enabled)."""

    def __init__(self, budget_path: Path | str = DEFAULT_BUDGET,
                 client: Optional[Any] = None):
        self.budget = load_budget(budget_path)
        self.client = client
        self.calls = 0
        self.total_tokens_est = 0
        self.cost_usd_est = 0.0
        self.cost_cny_est = 0.0
        self.enabled_env = (
            bool(self.budget.get("enabled", False))
            and os.environ.get("V81_ENABLE_LLM_API") == "1"
            and (client is not None or
                 bool(os.environ.get(self.budget.get("api_key_env", "V81_LLM_API_KEY"), "")))
        )
        if client is not None:
            self._mock = True
        else:
            self._mock = False
            if self.enabled_env:
                try:
                    import openai  # type: ignore
                    self.client = openai.OpenAI(
                        api_key=os.environ[self.budget.get("api_key_env", "V81_LLM_API_KEY")],
                        base_url=os.environ.get(self.budget.get("base_url_env", "V81_LLM_BASE_URL"), None) or None,
                        timeout=float(self.budget.get("timeout_s", 30.0)),
                    )
                except Exception:
                    self.client = None

    def _cost(self, ptok: int, ctok: int, currency: str = "CNY") -> float:
        p = self.budget.get("pricing", {}).get(currency, {})
        return (ptok * float(p.get("input_per_million", 0.0)) +
                ctok * float(p.get("output_per_million", 0.0))) / 1e6

    def _fallback(self, reason: str, raw: str = "") -> Dict[str, Any]:
        return {
            "ok": False, "uids": {}, "uids_list": [], "reason": reason,
            "raw": raw, "api_called": False, "parsed": False,
            "latency_ms": 0.0, "prompt_tokens_est": 0, "completion_tokens_est": 0,
        }

    def request(self, env_state: Dict[str, Any]) -> Dict[str, Any]:
        b = self.budget
        if self.client is None:
            return self._fallback("API disabled (zero-API protocol; explicit authorization required)")
        prompt = build_prompt(self.budget.get("prompt_path", DEFAULT_PROMPT), env_state)
        ptok = estimate_prompt_tokens(prompt)
        max_prompt = int(b.get("max_prompt_tokens_per_call", 0))
        if max_prompt and ptok > max_prompt:
            return self._fallback(f"prompt estimate {ptok} > max_prompt_tokens_per_call {max_prompt}")
        max_calls = int(b.get("max_calls_total", 0))
        if max_calls and self.calls >= max_calls:
            return self._fallback("max_calls_total budget exceeded")
        max_tokens_total = int(b.get("max_total_tokens", 0))
        max_comp = int(b.get("max_completion_tokens_per_call", 320))
        max_cost_cny = float(b.get("max_estimated_cost_cny", 0.0))
        if max_tokens_total and self.total_tokens_est + ptok + max_comp > max_tokens_total:
            return self._fallback("max_total_tokens budget exceeded")
        if max_cost_cny and self.cost_cny_est + self._cost(ptok, max_comp, "CNY") > max_cost_cny:
            return self._fallback("max_estimated_cost_cny budget exceeded")

        retries = int(b.get("max_retries_per_state", 0))
        last_raw = ""
        t0 = time.perf_counter()
        for attempt in range(retries + 1):
            if self.calls >= max_calls:
                return self._fallback("max_calls_total budget exceeded during retry", last_raw)
            if self._mock:
                resp = self.client(prompt, attempt)
                if isinstance(resp, tuple):
                    content, usage = resp
                else:
                    content, usage = str(resp), None
            else:
                kwargs = dict(
                    model=self.budget.get("pinned_model", self.budget.get("model", "qwen-flash")),
                    messages=[{"role": "user", "content": prompt}],
                    temperature=float(self.budget.get("temperature", 0.0)),
                    max_tokens=max_comp,
                )
                if self.budget.get("response_format_json_object", True):
                    kwargs["response_format"] = {"type": "json_object"}
                try:
                    resp = self.client.chat.completions.create(**kwargs)
                except Exception as e:
                    # Count the attempted call conservatively for the budget guard.
                    self.calls += 1
                    last_raw = f"API_ERROR: {type(e).__name__}: {str(e)[:200]}"
                    continue
                content = resp.choices[0].message.content or ""
                usage = resp.usage
            self.calls += 1
            if usage is not None and hasattr(usage, "prompt_tokens"):
                ptok_act = int(getattr(usage, "prompt_tokens", ptok))
                ctok_act = int(getattr(usage, "completion_tokens", max_comp))
            elif isinstance(usage, dict):
                ptok_act = int(usage.get("prompt_tokens", ptok))
                ctok_act = int(usage.get("completion_tokens", max_comp))
            else:
                ptok_act, ctok_act = ptok, int(min(max_comp, max(1, len(content) // 4 + 20)))
            self.total_tokens_est += ptok_act + ctok_act
            self.cost_cny_est += self._cost(ptok_act, ctok_act, "CNY")
            self.cost_usd_est += self._cost(ptok_act, ctok_act, "USD")
            ok, reason, uids = parse_joint_uids(content)
            last_raw = content
            if ok:
                return {
                    "ok": True, "uids": uids, "uids_list": uids_to_list(uids),
                    "reason": "ok", "raw": content, "api_called": True,
                    "parsed": True, "attempts": attempt + 1,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "prompt_tokens_est": ptok_act, "completion_tokens_est": ctok_act,
                    "cost_cny_est": self._cost(ptok_act, ctok_act, "CNY"),
                }
        return self._fallback(f"invalid response after {retries + 1} attempts", last_raw)


class MockLLMClient:
    """Scripted client for zero-API parser/interface tests."""

    def __init__(self, outputs: List[Any]):
        self.outputs = list(outputs)
        self.i = 0

    def __call__(self, prompt: str, attempt: int):
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return out
"""Guarded real-LLM teacher interface prepared for v80 (DISABLED by default).

No network call is made unless ``enabled=True`` in the budget JSON AND the
environment variable ``V80_ENABLE_LLM_API=1`` is set AND the API key env var
exists.  The audit and v80 training never enable it.  This module only wraps
the existing ``LLMJointPlanner`` with:
  * hard budget guards (max calls, tokens, estimated USD cost),
  * schema validation against ``llm_response_schema_v80.json`` semantics,
  * deterministic fallback to uniform priors when disabled/exhausted/invalid.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUDGET = ROOT / "reports" / "v80_2026-12-17" / "teacher_audit" / "llm_budget_v80.json"


def validate_plan(plan: Dict[str, Any], num_users: int = 25, num_uavs: int = 4):
    """Validate/normalise a plan; return (ok, reason, normalised_plan)."""
    if not isinstance(plan, dict) or not isinstance(plan.get("uav_priors"), dict):
        return False, "missing uav_priors dict", {}
    out = {}
    for i in range(num_uavs):
        k = f"uav_{i}"
        if k not in plan["uav_priors"]:
            return False, f"missing {k}", {}
        v = plan["uav_priors"][k]
        if not isinstance(v, (list, tuple)) or len(v) != num_users:
            return False, f"{k} length != {num_users}", {}
        arr = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return False, f"{k} contains non-finite values", {}
        if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
            return False, f"{k} out of [0,1]", {}
        arr = np.clip(arr, 0.0, None)
        s = float(arr.sum())
        if s <= 1e-12:
            return False, f"{k} zero mass", {}
        if abs(s - 1.0) > 1e-2:
            # allow normalising but flag obviously unnormalised rows
            arr = arr / s
        out[k] = (arr / float(arr.sum())).tolist()
    return True, "ok", {"uav_priors": out, "jammer_plan": plan.get("jammer_plan", {})}


class BudgetedLLMTeacher:
    def __init__(self, budget_path: Path | str = DEFAULT_BUDGET):
        self.budget = json.loads(Path(budget_path).read_text(encoding="utf-8"))
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.estimated_cost_usd = 0.0
        self._planner = None
        self.enabled = bool(self.budget.get("enabled", False)) and \
            os.environ.get("V80_ENABLE_LLM_API") == "1" and \
            bool(os.environ.get(self.budget.get("api_key_env", "V80_LLM_API_KEY"), ""))
        if self.enabled:
            from llm_joint_planner import LLMJointPlanner
            self._planner = LLMJointPlanner(
                num_users=25, num_uavs=4,
                model=self.budget.get("model", "qwen-flash"),
                base_url=os.environ.get(self.budget.get("base_url_env", "V80_LLM_BASE_URL"), ""),
                api_key_env=self.budget.get("api_key_env", "V80_LLM_API_KEY"),
                temperature=0.2,
                max_tokens=int(self.budget.get("max_completion_tokens_per_call", 450)),
                timeout=30.0, debug=False,
                use_llm_uav=True, use_llm_jammer=False)

    def _fallback(self, reason: str):
        return {"uav_priors": {f"uav_{i}": [1.0 / 25.0] * 25 for i in range(4)},
                "jammer_plan": {}, "status": "fallback", "reason": reason,
                "api_called": False}

    def plan(self, env_state: Dict[str, Any], num_uavs: int = 4):
        if not self.enabled:
            return self._fallback("API disabled (zero-API protocol)")
        if self._planner is None:
            return self._fallback("planner not initialised")
        b = self.budget
        if self.calls + 1 > int(b.get("max_calls", 0)):
            return self._fallback("max_calls budget exceeded")
        prompt_tok = min(int(b.get("max_prompt_tokens_per_call", 1600)),
                         max(1, len(json.dumps(env_state)) // 4 + 250))
        comp_tok = int(b.get("max_completion_tokens_per_call", 450))
        if (self.prompt_tokens + self.completion_tokens + prompt_tok + comp_tok) > int(b.get("max_total_tokens", 0)):
            return self._fallback("max_total_tokens budget exceeded")
        pricing = b.get("pricing_placeholder_usd_per_1m_tokens", {})
        add_cost = (prompt_tok * float(pricing.get("input", 0.0)) +
                    comp_tok * float(pricing.get("output", 0.0))) / 1e6
        if self.estimated_cost_usd + add_cost > float(b.get("max_estimated_cost_usd", 0.0)):
            return self._fallback("max_estimated_cost budget exceeded")
        raw = self._planner.generate_joint_plan(env_state=env_state, num_uavs=num_uavs,
                                                max_retries=1)
        ok, reason, plan = validate_plan(raw, 25, num_uavs)
        self.calls += 1
        self.prompt_tokens += prompt_tok
        self.completion_tokens += comp_tok
        self.estimated_cost_usd += add_cost
        if not ok:
            return self._fallback("invalid schema: " + reason)
        plan.update({"status": "ok", "api_called": True,
                     "estimated_prompt_tokens": prompt_tok,
                     "estimated_completion_tokens": comp_tok,
                     "estimated_cost_usd": add_cost})
        return plan
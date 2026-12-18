#!/usr/bin/env python
"""Runner for the v81 72-state real-LLM teacher experiment (API DISABLED by default).

Default behaviour: exits without network if the budget is disabled or
V81_ENABLE_LLM_API!=1.  ``--mock-zone-soft`` is a zero-API dry-run that returns
each state's zone_soft suggestion as if it were the LLM response; it is only a
parser/interface test and is labelled as mock in every output row.

Paid API calls require prior explicit user authorization (budget + env flag).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v81_teacher_api as API  # noqa: E402

PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", default=str(PREP / "llm_budget_v81.json"))
    ap.add_argument("--states", default=str(PREP / "llm_states72.jsonl"))
    ap.add_argument("--out", default=str(PREP / "llm72_results.jsonl"))
    ap.add_argument("--mock-zone-soft", action="store_true",
                    help="Zero-API dry run: scripted mock returns zone_soft UIDs.")
    a = ap.parse_args()
    budget = API.load_budget(a.budget)
    states = [json.loads(l) for l in Path(a.states).read_text(encoding="utf-8").splitlines() if l.strip()]
    mock = None
    if a.mock_zone_soft:
        outputs = []
        for s in states:
            u = s["zone_soft_uids"]
            outputs.append(json.dumps({"uav_uids": {f"uav_{i}": int(u[i]) for i in range(4)}}))
        mock = API.MockLLMClient(outputs)
    teacher = API.V81LLMTeacher(budget_path=a.budget, client=mock)
    real_enabled = bool(budget.get("enabled", False)) and not a.mock_zone_soft
    if (not a.mock_zone_soft) and (teacher.client is None or not real_enabled):
        print("[v81-llm72] REFUSED: real LLM API is disabled. "
              "Set budget.enabled=true and V81_ENABLE_LLM_API=1 only after authorization. "
              "Use --mock-zone-soft for a zero-API dry run.", flush=True)
        return 2

    rows = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for s in states:
            res = teacher.request(s["llm_observation"])
            ok = bool(res.get("ok"))
            uids = [int(x) for x in res.get("uids_list", [])] if ok else []
            fallback = not ok
            final_uids = uids if ok else list(s["student_greedy_uids"])
            rec = {
                "state_idx": int(s["state_idx"]), "arm": s["arm"],
                "train_seed": int(s["train_seed"]), "ckpt_ep": int(s["ckpt_ep"]),
                "scene_seed": int(s["scene_seed"]), "gate_step": int(s["gate_step"]),
                "mock": bool(a.mock_zone_soft),
                "llm_ok": ok, "reason": res.get("reason", ""),
                "attempts": int(res.get("attempts", 0)),
                "llm_uids": uids, "fallback": bool(fallback),
                "fallback_policy": "student_greedy_uids",
                "final_uids": final_uids,
                "zone_soft_uids": list(s["zone_soft_uids"]),
                "student_greedy_uids": list(s["student_greedy_uids"]),
                "legality_rate": (len([u for u in uids if 0 <= u < 25 and len(set(uids)) == len(uids)]) / max(len(uids), 1)) if uids else 0.0,
                "internal_uid_conflict_rate": (len(uids) - len(set(uids))) / max(len(uids), 1) if uids else 1.0,
                "uid_agreement_zone_soft": float(np.mean([int(x == y) for x, y in zip(uids, s["zone_soft_uids"])])) if uids else 0.0,
                "uid_agreement_greedy": float(np.mean([int(x == y) for x, y in zip(uids, s["student_greedy_uids"])])) if uids else 0.0,
                "latency_ms": float(res.get("latency_ms", 0.0)),
                "prompt_tokens_est": int(res.get("prompt_tokens_est", 0)),
                "completion_tokens_est": int(res.get("completion_tokens_est", 0)),
                "cost_cny_est": float(res.get("cost_cny_est", 0.0)),
                "raw": res.get("raw", "") if not a.mock_zone_soft else "",
            }
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = len(rows)
    summary = {
        "n_states": n, "mock": bool(a.mock_zone_soft),
        "api_called_real": bool(real_enabled and not a.mock_zone_soft and teacher.calls > 0),
        "n_calls": int(teacher.calls),
        "ok_rate": float(np.mean([r["llm_ok"] for r in rows])) if n else 0.0,
        "fallback_rate": float(np.mean([r["fallback"] for r in rows])) if n else 0.0,
        "legality_rate_mean": float(np.mean([r["legality_rate"] for r in rows])) if n else 0.0,
        "internal_uid_conflict_rate_mean": float(np.mean([r["internal_uid_conflict_rate"] for r in rows])) if n else 0.0,
        "uid_agreement_zone_soft_mean": float(np.mean([r["uid_agreement_zone_soft"] for r in rows])) if n else 0.0,
        "uid_agreement_greedy_mean": float(np.mean([r["uid_agreement_greedy"] for r in rows])) if n else 0.0,
        "latency_ms_mean": float(np.mean([r["latency_ms"] for r in rows])) if n else 0.0,
        "prompt_tokens_sum_est": int(sum(r["prompt_tokens_est"] for r in rows)),
        "completion_tokens_sum_est": int(sum(r["completion_tokens_est"] for r in rows)),
        "cost_cny_est": float(teacher.cost_cny_est),
        "cost_usd_est": float(teacher.cost_usd_est),
        "note": ("MOCK dry run: no real API call; rows only test parser/interface."
                 if a.mock_zone_soft else
                 "Real API run; reward/SSR evaluation must be run separately with "
                 "the same deployment-consistent protocol."),
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
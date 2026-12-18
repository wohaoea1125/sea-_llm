#!/usr/bin/env python
"""v82-Live: authorized real-LLM 72-state teacher audit (<=144 calls, <=0.12 CNY).

Loads the API key from D:/LLM_MAPPO-main/.env at runtime (never writes or logs it),
sets V81_LLM_BASE_URL from the owner-provided endpoint, enables the runtime budget
copy with enabled=true, and records every raw output/token/latency/failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v81_teacher_api as API  # noqa: E402

ENV_PATH = Path(r"D:\LLM_MAPPO-main\.env")
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
V81_PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
OUTDIR = ROOT / "reports" / "v82_live_2026-12-18"
OUTDIR.mkdir(parents=True, exist_ok=True)


def load_key() -> str:
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("LLM_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("LLM_API_KEY not found in .env")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTDIR / "llm_real_results72.jsonl"))
    ap.add_argument("--budget-out", default=str(OUTDIR / "llm_budget_runtime.json"))
    ap.add_argument("--max-states", type=int, default=0)
    args = ap.parse_args()

    key = load_key()
    os.environ["V81_LLM_API_KEY"] = key
    os.environ["V81_LLM_BASE_URL"] = BASE_URL
    os.environ["V81_ENABLE_LLM_API"] = "1"

    base_budget = json.loads((V81_PREP / "llm_budget_v81.json").read_text(encoding="utf-8"))
    runtime_budget = dict(base_budget)
    runtime_budget["enabled"] = True
    runtime_budget["authorization_required"] = False
    runtime_budget["authorized_run"] = "v82_live_2026-12-18_owner_authorized"
    runtime_budget["authorized_cap_cny"] = 0.12
    runtime_budget["authorized_cap_usd"] = 0.034
    runtime_budget["max_estimated_cost_cny"] = min(float(base_budget["max_estimated_cost_cny"]), 0.12)
    runtime_budget["max_estimated_cost_usd"] = min(float(base_budget["max_estimated_cost_usd"]), 0.034)
    runtime_budget["max_calls_total"] = 144
    runtime_budget["base_url_used"] = BASE_URL
    # Never write the key into any file.
    Path(args.budget_out).write_text(json.dumps(runtime_budget, ensure_ascii=False, indent=2), encoding="utf-8")

    states = [json.loads(l) for l in (V81_PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_states:
        states = states[: args.max_states]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    prior_calls = prior_tokens = 0
    prior_cny = prior_usd = 0.0
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            done[int(r["state_idx"])] = r
            prior_calls += int(r.get("attempts", 0))
            prior_tokens += int(r.get("prompt_tokens_actual", 0)) + int(r.get("completion_tokens_actual", 0))
            prior_cny += float(r.get("cost_cny_est", 0.0))
            prior_usd += float(r.get("cost_usd_est", 0.0))

    teacher = API.V81LLMTeacher(budget_path=args.budget_out)
    if teacher.client is None:
        print("[v82-live] client init failed", flush=True)
        return 3
    teacher.calls = prior_calls
    teacher.total_tokens_est = prior_tokens
    teacher.cost_cny_est = prior_cny
    teacher.cost_usd_est = prior_usd

    attempts_log = []
    orig_create = teacher.client.chat.completions.create

    def wrapped_create(**kwargs):
        t0 = time.perf_counter()
        try:
            resp = orig_create(**kwargs)
        except Exception as e:
            attempts_log.append({"error": f"{type(e).__name__}: {str(e)[:300]}", "latency_ms": (time.perf_counter() - t0) * 1000.0})
            raise
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        rec = {
            "model": getattr(resp, "model", ""),
            "content": content,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        ok, reason, uids = API.parse_joint_uids(content)
        rec.update({"parse_ok": bool(ok), "parse_reason": reason, "uids_list": API.uids_to_list(uids) if ok else []})
        attempts_log.append(rec)
        return resp

    teacher.client.chat.completions.create = wrapped_create

    with open(out, "a", encoding="utf-8") as f:
        for s in states:
            sidx = int(s["state_idx"])
            if sidx in done:
                continue
            attempts_log.clear()
            t0 = time.perf_counter()
            try:
                res = teacher.request(s["llm_observation"])
            except Exception as e:
                res = {"ok": False, "uids": {}, "uids_list": [], "reason": f"exception: {type(e).__name__}: {str(e)[:200]}",
                       "raw": "", "api_called": True, "parsed": False, "attempts": len(attempts_log),
                       "latency_ms": (time.perf_counter() - t0) * 1000.0,
                       "prompt_tokens_est": 0, "completion_tokens_est": 0,
                       "cost_cny_est": 0.0, "cost_usd_est": 0.0}
            ok = bool(res.get("ok"))
            uids = [int(x) for x in res.get("uids_list", [])] if ok else []
            fallback = not ok
            final_uids = uids if ok else list(s["student_greedy_uids"])
            # actual token totals from captured attempts (exact usage), fall back to res
            ptok = sum(int(a.get("prompt_tokens", 0)) for a in attempts_log)
            ctok = sum(int(a.get("completion_tokens", 0)) for a in attempts_log)
            if ptok == 0 and ctok == 0:
                ptok = int(res.get("prompt_tokens_est", 0))
                ctok = int(res.get("completion_tokens_est", 0))
            cost_cny = 0.0
            cost_usd = 0.0
            p = runtime_budget["pricing"]
            cost_cny = (ptok * float(p["CNY"]["input_per_million"]) + ctok * float(p["CNY"]["output_per_million"])) / 1e6
            cost_usd = (ptok * float(p["USD"]["input_per_million"]) + ctok * float(p["USD"]["output_per_million"])) / 1e6
            rec = {
                "state_idx": sidx, "arm": s["arm"], "train_seed": int(s["train_seed"]),
                "ckpt_ep": int(s["ckpt_ep"]), "scene_seed": int(s["scene_seed"]),
                "gate_step": int(s["gate_step"]),
                "mock": False, "api_called": bool(len(attempts_log) > 0 or res.get("api_called")),
                "llm_ok": ok, "reason": res.get("reason", ""),
                "attempts": int(len(attempts_log) if attempts_log else res.get("attempts", 0)),
                "model_actual": (attempts_log[-1].get("model", "") if attempts_log else ""),
                "llm_uids": uids, "fallback": bool(fallback),
                "fallback_policy": "student_greedy_uids" if fallback else "",
                "fallback_reason": res.get("reason", "") if fallback else "",
                "final_uids": final_uids,
                "zone_soft_uids": list(s["zone_soft_uids"]),
                "student_greedy_uids": list(s["student_greedy_uids"]),
                "prompt_tokens_actual": int(ptok),
                "completion_tokens_actual": int(ctok),
                "cost_cny_est": float(cost_cny),
                "cost_usd_est": float(cost_usd),
                "latency_ms": float(res.get("latency_ms", (time.perf_counter() - t0) * 1000.0)),
                "legality_rate": (len([u for u in uids if 0 <= u < 25 and len(set(uids)) == len(uids)]) / max(len(uids), 1)) if uids else 0.0,
                "internal_uid_conflict_rate": ((len(uids) - len(set(uids))) / max(len(uids), 1)) if uids else 1.0,
                "uid_agreement_zone_soft": float(sum(int(x == y) for x, y in zip(uids, s["zone_soft_uids"])) / max(len(uids), 1)) if uids else 0.0,
                "uid_agreement_greedy": float(sum(int(x == y) for x, y in zip(uids, s["student_greedy_uids"])) / max(len(uids), 1)) if uids else 0.0,
                "raw": res.get("raw", "") if ok else "",
                "attempt_records": list(attempts_log),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[v82-live] state {sidx} ok={ok} attempts={rec['attempts']} model={rec['model_actual']} "
                  f"ptok={ptok} ctok={ctok} calls_total={teacher.calls} cost_cny={teacher.cost_cny_est:.6f}", flush=True)
            if teacher.calls >= 144 or teacher.cost_cny_est > 0.12 or teacher.cost_usd_est > 0.034:
                print("[v82-live] BUDGET GUARD STOP", teacher.calls, teacher.cost_cny_est, teacher.cost_usd_est, flush=True)
                break

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {
        "n_states": len(rows), "n_ok": int(sum(r["llm_ok"] for r in rows)),
        "ok_rate": float(sum(r["llm_ok"] for r in rows) / max(len(rows), 1)),
        "fallback_rate": float(sum(r["fallback"] for r in rows) / max(len(rows), 1)),
        "total_attempts": int(sum(r["attempts"] for r in rows)),
        "prompt_tokens_total": int(sum(r["prompt_tokens_actual"] for r in rows)),
        "completion_tokens_total": int(sum(r["completion_tokens_actual"] for r in rows)),
        "cost_cny_est_total": float(sum(r["cost_cny_est"] for r in rows)),
        "cost_usd_est_total": float(sum(r["cost_usd_est"] for r in rows)),
        "model_actuals": sorted(set(r["model_actual"] for r in rows if r["model_actual"])),
        "base_url_used": BASE_URL, "mock": False,
    }
    (OUTDIR / "llm_real_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
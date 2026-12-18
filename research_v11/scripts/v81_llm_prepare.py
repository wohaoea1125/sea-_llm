#!/usr/bin/env python
"""Prepare the 72-state real-LLM teacher experiment (zero-API by default).

Selects 72 states from the 288-state v81 Stage-2 pool: 4 states per
(arm, train_seed, ckpt) stratum = 18 strata x 4 = 72, with scenes
93001/93003/93006/93008 and gate steps 1/41 balanced 36/36.

Performs zero-API tests (prompt information inventory, strict parser, mock
client retry/fallback, budget guard), writes prompts/schema/budget and a cost
quote report.  It NEVER performs a real paid API call.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v81_teacher_api as API  # noqa: E402

STAGE2 = ROOT / "reports" / "v81_2026-12-18" / "stage2"
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
PREP.mkdir(parents=True, exist_ok=True)

# Pre-locked 72-state selection: one gate step per chosen scene, 2 step-1 and
# 2 step-41 states per (arm, seed, ckpt) stratum.
SELECT = {
    93001: 1,
    93003: 41,
    93006: 1,
    93008: 41,
}
ALLOWED_TOP = {
    "episode_len", "steps_left", "step", "map_size_m", "coastline_y_m",
    "legal_uids", "joint_constraint", "uavs", "users",
    "responsibility_zone_for_uav", "jammer", "eve",
}


def build_llm_observation(state: dict) -> dict:
    """Construct the fixed LLM-visible observation from environment-allowed data.

    Only current-step observable quantities are included; no reward terms,
    teacher labels, future information, or hidden state.
    """
    es = state["env_state"]
    geo = state["geometry"]
    uav_xy = geo["uav_positions_xy_m"]
    user_xy = geo["user_positions_xy_m"]
    M = int(state["M"])
    N = int(state["N"])
    # Urgency proxy derived strictly from the observable queue backlog.
    backlogs = [float(u["backlog_mbits"]) for u in es["users"]]
    order = sorted(range(M), key=lambda i: (-backlogs[i], i))
    rank = {u: r + 1 for r, u in enumerate(order)}
    uavs = []
    for i, u in enumerate(es["uavs"]):
        uavs.append({
            "id": int(u["id"]),
            "x_m": round(float(uav_xy[i][0]), 2),
            "y_m": round(float(uav_xy[i][1]), 2),
            "battery_pct": int(u["battery_pct"]),
            "energy_constraint": "battery_pct limits feasible motion/compute",
            "is_current_jammed_channel": int(u["is_current_jammed_channel"]),
            "dist_to_jammer_m": int(u["dist_to_jammer_m"]),
            "dist_to_eve_m": int(u["dist_to_eve_m"]),
        })
    users = []
    for i, u in enumerate(es["users"]):
        users.append({
            "id": int(u["id"]),
            "region": u["region"],
            "x_m": round(float(user_xy[i][0]), 2),
            "y_m": round(float(user_xy[i][1]), 2),
            "backlog_mbits": float(u["backlog_mbits"]),
            "urgency_rank": int(rank[int(u["id"])]),
            "link_blocked": bool(u["blocked"]),
            "legal_selectable": True,
            "dist_to_uavs_m": list(map(int, u["dist_to_uavs_m"])),
            "dist_to_jammer_m": int(u["dist_to_jammer_m"]),
            "dist_to_eve_m": int(u["dist_to_eve_m"]),
        })
    return {
        "step": int(es["step"]),
        "steps_left": int(es["steps_left"]),
        "episode_len": int(es["episode_len"]),
        "map_size_m": float(es["map_size_m"]),
        "coastline_y_m": float(es["coastline_y_m"]),
        "legal_uids": list(range(M)),
        "joint_constraint": "choose 4 distinct user IDs, one per uav_0..uav_3",
        "uavs": uavs,
        "users": users,
        "responsibility_zone_for_uav": es["responsibility_zone_for_uav"],
        "jammer": {
            "x_m": round(float(geo["jammer_xy_m"][0]), 2),
            "y_m": round(float(geo["jammer_xy_m"][1]), 2),
            "power_ratio": float(es["jammer"]["power_ratio"]),
            "current_jammed_channel": int(es["jammer"]["current_jammed_channel"]),
        },
        "eve": {
            "x_m": round(float(geo["eve_xy_m"][0]), 2),
            "y_m": round(float(geo["eve_xy_m"][1]), 2),
        },
    }


def main() -> int:
    states = [json.loads(l) for l in (STAGE2 / "stage2_states.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key = {(s["arm"], int(s["train_seed"]), int(s["ckpt_ep"]),
               int(s["scene_seed"]), int(s["gate_step"])): s for s in states}
    selected = []
    for arm in ("A", "FDecay"):
        for sd in (0, 1, 2):
            for ck in (100, 200, 400):
                for scene, step in SELECT.items():
                    k = (arm, sd, ck, scene, step)
                    if k not in by_key:
                        raise KeyError(f"missing stage2 state {k}")
                    selected.append(by_key[k])
    assert len(selected) == 72, len(selected)
    assert len({s["state_idx"] for s in selected}) == 72

    template_path = PREP / "llm_prompt_v81.txt"
    schema_path = PREP / "llm_response_schema_v81.json"
    recs = []
    prompt_estimates = []
    for s in selected:
        obs = build_llm_observation(s)
        assert set(obs.keys()) == ALLOWED_TOP, set(obs.keys()) ^ ALLOWED_TOP
        prompt = API.build_prompt(template_path, obs)
        ptok = API.estimate_prompt_tokens(prompt)
        prompt_estimates.append(ptok)
        zone_uids = list(map(int, s["candidates"]["zone_soft"]["uids"]))
        rec = {
            "state_idx": int(s["state_idx"]),
            "arm": s["arm"], "train_seed": int(s["train_seed"]),
            "ckpt_ep": int(s["ckpt_ep"]), "scene_seed": int(s["scene_seed"]),
            "gate_step": int(s["gate_step"]),
            "llm_observation": obs,
            "prompt_tokens_est": int(ptok),
            "zone_soft_uids": zone_uids,
            "student_greedy_uids": list(map(int, s["student_greedy_uids"])),
            "candidate_zone_uids": zone_uids,
            "response_path": f"llm_responses_state_{int(s['state_idx']):03d}.json",
        }
        recs.append(rec)

    # Prompt information-safety scan: no teacher/reward/future hints.
    forbidden = ["zone_soft", "heuristic", "random_legal", "mappo", "student",
                 "teacher", "delta_g", "ground truth", "reward", "future", "oracle"]
    full_prompts = [API.build_prompt(template_path, r["llm_observation"]) for r in recs]
    violations = []
    for r, p in zip(recs, full_prompts):
        low = p.lower()
        for w in forbidden:
            if w in low:
                violations.append({"state_idx": r["state_idx"], "token": w})
    assert not violations, violations[:3]

    max_prompt = max(prompt_estimates)
    max_comp = 320
    max_retries = 1
    n_planned = 72
    max_calls_total = n_planned * (1 + max_retries)
    max_prompt_budget = int(math.ceil(max_prompt / 50.0) * 50 + 100)
    max_total_tokens = max_calls_total * (max_prompt_budget + max_comp)
    # Official list prices retrieved 2026-12-18 from Alibaba Cloud Model Studio
    # qwen-flash documentation (CNY: Beijing, <=128k; USD: international <=256k).
    in_cny, out_cny = 0.15, 1.5          # CNY per 1M tokens
    in_usd, out_usd = 0.05, 0.40         # USD per 1M tokens
    cost_initial_cny = (n_planned * max_prompt_budget * in_cny +
                        n_planned * max_comp * out_cny) / 1e6
    cost_worst_cny = (max_calls_total * max_prompt_budget * in_cny +
                      max_calls_total * max_comp * out_cny) / 1e6
    cost_initial_usd = (n_planned * max_prompt_budget * in_usd +
                        n_planned * max_comp * out_usd) / 1e6
    cost_worst_usd = (max_calls_total * max_prompt_budget * in_usd +
                      max_calls_total * max_comp * out_usd) / 1e6
    budget = {
        "version": "v81",
        "enabled": False,
        "authorization_required": True,
        "model": "qwen-flash",
        "pinned_model": "qwen-flash-2025-07-28",
        "provider": "Alibaba Cloud Model Studio (DashScope)",
        "region_for_quote": "Beijing (CNY) / international (USD)",
        "base_url_env": "V81_LLM_BASE_URL",
        "api_key_env": "V81_LLM_API_KEY",
        "prompt_path": str(template_path),
        "schema_path": str(schema_path),
        "temperature": 0.0,
        "top_p": 1.0,
        "response_format_json_object": True,
        "max_completion_tokens_per_call": max_comp,
        "max_prompt_tokens_per_call": max_prompt_budget,
        "measured_prompt_tokens_max": int(max_prompt),
        "max_calls_initial": n_planned,
        "max_retries_per_state": max_retries,
        "max_calls_total": int(max_calls_total),
        "max_total_tokens": int(max_total_tokens),
        "max_estimated_cost_cny": round(cost_worst_cny, 6),
        "max_estimated_cost_usd": round(cost_worst_usd, 6),
        "pricing": {
            "CNY": {"input_per_million": in_cny, "output_per_million": out_cny},
            "USD": {"input_per_million": in_usd, "output_per_million": out_usd},
        },
        "pricing_source": {
            "url_cny": "https://help.aliyun.com/zh/model-studio/qwen-flash",
            "url_usd": "https://www.alibabacloud.com/help/zh/model-studio/model-pricing",
            "retrieved": "2026-12-18",
            "note": "qwen-flash list price, <=128k CNY / <=256k USD; no cache/batch discount assumed",
        },
        "planned_initial_cost_cny_upper": round(cost_initial_cny, 6),
        "planned_initial_cost_usd_upper": round(cost_initial_usd, 6),
        "timeout_s": 30.0,
    }
    budget_path = PREP / "llm_budget_v81.json"
    budget_path.write_text(json.dumps(budget, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(PREP / "llm_states72.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sel_df = pd.DataFrame([{k: r[k] for k in ("state_idx", "arm", "train_seed",
                                               "ckpt_ep", "scene_seed", "gate_step",
                                               "prompt_tokens_est")} for r in recs])
    sel_df.to_csv(PREP / "llm_selection72.csv", index=False)

    # ---------------- zero-API tests --------------------------------------
    tests = []
    def check(name, cond, detail=""):
        tests.append({"name": name, "passed": bool(cond), "detail": str(detail)})
        if not cond:
            raise AssertionError(f"{name}: {detail}")

    valid = '{"uav_uids":{"uav_0":1,"uav_1":2,"uav_2":3,"uav_3":4}}'
    ok, reason, uids = API.parse_joint_uids(valid)
    check("parser_valid", ok and uids["uav_3"] == 4, reason)
    ok, reason, uids = API.parse_joint_uids("```json\n" + valid + "\n```")
    check("parser_fenced", ok, reason)
    ok, reason, _ = API.parse_joint_uids('{"uav_uids":{"uav_0":1,"uav_1":1,"uav_2":3,"uav_3":4}}')
    check("parser_rejects_duplicate", not ok and "duplicate" in reason, reason)
    ok, reason, _ = API.parse_joint_uids('{"uav_uids":{"uav_0":1,"uav_1":2,"uav_2":3,"uav_3":25}}')
    check("parser_rejects_range", not ok, reason)
    ok, reason, _ = API.parse_joint_uids('{"uav_uids":{"uav_0":"1","uav_1":2,"uav_2":3,"uav_3":4}}')
    check("parser_rejects_type", not ok, reason)
    ok, reason, _ = API.parse_joint_uids("prose " + valid)
    check("parser_rejects_prose", not ok, reason)
    ok, reason, _ = API.parse_joint_uids('{"uav_uids":{"uav_0":1,"uav_1":2,"uav_2":3,"uav_3":4},"extra":0}')
    check("parser_rejects_extra_keys", not ok, reason)

    # default disabled interface: no client, no network
    t_disabled = API.V81LLMTeacher(budget_path=budget_path)
    res = t_disabled.request(recs[0]["llm_observation"])
    check("disabled_returns_fallback", (not res["ok"]) and (not res["api_called"]),
          res["reason"])

    # mock retry: invalid then valid
    mock = API.MockLLMClient([
        "not json",
        json.dumps({"uav_uids": {f"uav_{i}": recs[0]["zone_soft_uids"][i] for i in range(4)}}),
    ])
    t_mock = API.V81LLMTeacher(budget_path=budget_path, client=mock)
    res = t_mock.request(recs[0]["llm_observation"])
    check("mock_retry_success", res["ok"] and res.get("attempts") == 2 and t_mock.calls == 2,
          f"attempts={res.get('attempts')} calls={t_mock.calls}")

    # mock 72-state parsing: feed each state's zone_soft suggestion as response
    mock2 = API.MockLLMClient([
        json.dumps({"uav_uids": {f"uav_{i}": r["zone_soft_uids"][i] for i in range(4)}})
        for r in recs
    ])
    t_mock2 = API.V81LLMTeacher(budget_path=budget_path, client=mock2)
    ok_count = 0
    for r in recs:
        rr = t_mock2.request(r["llm_observation"])
        ok_count += int(rr["ok"] and len(set(rr["uids_list"])) == 4)
    check("mock_72_state_parse", ok_count == 72, f"ok={ok_count}")
    check("mock_72_calls", t_mock2.calls == 72, f"calls={t_mock2.calls}")

    # budget guard: force max_calls tiny
    b2 = dict(budget)
    b2["max_calls_total"] = 1
    b2["enabled"] = True
    tmp_budget = PREP / "_tmp_budget_test.json"
    tmp_budget.write_text(json.dumps(b2), encoding="utf-8")
    mock3 = API.MockLLMClient([json.dumps({"uav_uids": {f"uav_{i}": recs[0]["zone_soft_uids"][i] for i in range(4)}})])
    t_guard = API.V81LLMTeacher(budget_path=tmp_budget, client=mock3)
    r1 = t_guard.request(recs[0]["llm_observation"])
    r2 = t_guard.request(recs[1]["llm_observation"])
    tmp_budget.unlink(missing_ok=True)
    check("budget_calls_guard", r1["ok"] and (not r2["ok"]) and "max_calls" in r2["reason"],
          r2["reason"])

    # verify all selected observations contain allowed info categories
    required_categories = {
        "uav_positions": all("x_m" in u and "y_m" in u for r in recs for u in r["llm_observation"]["uavs"]),
        "user_positions": all("x_m" in u and "y_m" in u for r in recs for u in r["llm_observation"]["users"]),
        "task_queue_and_urgency": all("backlog_mbits" in u and "urgency_rank" in u for r in recs for u in r["llm_observation"]["users"]),
        "legal_links": all("link_blocked" in u and "legal_selectable" in u for r in recs for u in r["llm_observation"]["users"]),
        "jamming_risk": all("dist_to_jammer_m" in u for r in recs for u in r["llm_observation"]["users"]) and all("power_ratio" in r["llm_observation"]["jammer"] for r in recs),
        "secrecy_context": all("dist_to_eve_m" in u for r in recs for u in r["llm_observation"]["users"]) and all("x_m" in r["llm_observation"]["eve"] for r in recs),
        "energy_constraint": all("battery_pct" in u for r in recs for u in r["llm_observation"]["uavs"]),
    }
    for k, v in required_categories.items():
        check("info_has_" + k, v, v)

    test_report = {
        "n_tests": len(tests), "n_passed": sum(int(t["passed"]) for t in tests),
        "all_passed": all(t["passed"] for t in tests),
        "api_called_real": False,
        "tests": tests,
        "selection_counts": {
            "arm": Counter(r["arm"] for r in recs),
            "train_seed": Counter(str(r["train_seed"]) for r in recs),
            "ckpt_ep": Counter(str(r["ckpt_ep"]) for r in recs),
            "gate_step": Counter(str(r["gate_step"]) for r in recs),
            "scene_seed": Counter(str(r["scene_seed"]) for r in recs),
        },
    }
    (PREP / "llm_zero_api_tests.json").write_text(
        json.dumps(test_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # report
    lines = [
        "# v81 真实 LLM 教师小规模实验准备（零 API）",
        "",
        f"- 状态抽取：从 288 条 Stage-2 状态中按 18 个 (arm,train_seed,ckpt) 分层各取 4 条，共 **{len(recs)}** 条；gate step 1/41 各 36 条。",
        "- 信息输入清单：UAV 位置/电量/受扰信道/距干扰机与窃听者距离、用户位置/区域/任务队列 backlog/urgency_rank/阻塞链路标记/距 UAV、干扰机与窃听者距离、合法 UID 列表与联合去重约束、责任区、干扰机位置/功率/目标信道、Eve 位置；不含 reward、教师标签、未来信息或隐藏真值。",
        "- 真实 LLM 和 zone_soft 使用同一当前步环境观测；zone_soft 使用其中的距离/backlog/区域/阻塞子集，LLM 额外显式看到绝对坐标（仍为环境当前可观测信息，不含隐藏信息）。",
        f"- 模型：`qwen-flash`，固定版本 `qwen-flash-2025-07-28`；temperature=0.0，JSON object 输出，严格 schema。",
        f"- 题目最大 prompt token 估算：{max_prompt}；预算按每条 {max_prompt_budget} prompt tokens + {max_comp} completion tokens、最多 {max_retries} 次重试（{max_calls_total} 次调用上限）计。",
        f"- 官方列表价（2026-12-18 查询）：CNY 北京 ≤128k：输入 ¥{in_cny}/M，输出 ¥{out_cny}/M；USD 国际 ≤256k：输入 ${in_usd}/M，输出 ${out_usd}/M。",
        f"- 费用上限（未计缓存/Batch 折扣）：初始 72 次约 **¥{cost_initial_cny:.4f} / ${cost_initial_usd:.4f}**；含全部重试的最坏预算 **¥{cost_worst_cny:.4f} / ${cost_worst_usd:.4f}**。",
        "- API 当前保持关闭：`llm_budget_v81.json` 中 `enabled=false`；需用户明确授权后才可设置 `V81_ENABLE_LLM_API=1` 并提供 key。",
        f"- 零 API 测试：{test_report['n_passed']}/{test_report['n_tests']} 全部通过；真实 API 调用次数 = 0。",
        f"- 价格来源：{budget['pricing_source']['url_cny']} ; {budget['pricing_source']['url_usd']}",
        "",
        "## 产物",
        "- `llm_prompt_v81.txt`：固定英文提示词模板",
        "- `llm_response_schema_v81.json`：严格 JSON schema",
        "- `llm_budget_v81.json`：预算与模型锁定（默认关闭）",
        "- `llm_states72.jsonl`：72 条状态/观测/提示统计",
        "- `llm_selection72.csv`：72 条状态清单",
        "- `llm_zero_api_tests.json`：零 API 解析器/模拟接口/预算保护测试",
    ]
    (PREP / "llm_prep_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[v81-llm-prep] states={len(recs)} max_prompt_tokens={max_prompt} "
          f"initial_cost_cny={cost_initial_cny:.4f} worst_cost_cny={cost_worst_cny:.4f} "
          f"tests={test_report['n_passed']}/{test_report['n_tests']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
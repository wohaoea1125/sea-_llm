# v84-Live — Real Physics-Aware LLM Teacher P7（2026-12-20）

> **状态：HALTED — P7 真实调用已执行 3 次，全部因预冻结 JSON Schema 自身缺陷被严格校验拒绝；按 Plan A 授权“含重试最多 3 次请求、3 次失败即停止、不额外调用”，未冻结任何 P7 策略，未进入 P7 开发评估、新独立确认或 v85 训练。**
>
> 本次未发生 reward-based 重试、未更换模型、未修改冻结 prompt/schema、未做逐状态在线调用。

## 0. 核心结论

1. **调用前公平性核对已完成**（见 `pre_call_audit.md`）：P7 已收紧到与冻结 P6 相同的表达域（≤1 交互、≤1 规则、相同权重范围与允许条件），P5/P6 冻结策略仍通过校验且 `battery_norm` 权重强制为 0；固定 greedy 前缀 `off/k` 近似已在 prompt 与代码注释中明确并对 P5/P6/P7 一致。
2. **真实 API 调用按授权执行**：`qwen-flash-2025-07-28`，共 **3 次** HTTP 请求（正常 1 次 + 严格校验失败重试 2 次），累计 prompt **5199 tokens**、completion **1135 tokens**、费用 **¥0.00248235**（远低于 ¥0.01 上限）。模型返回版本均为 `qwen-flash-2025-07-28`。
3. **3 次均未通过 strict schema 校验，但原因是预冻结 schema 的 bug，不是模型输出不合法**：`rules.items.properties.when` 在父层设置了 `additionalProperties: false`，但允许的属性（`steps_left_lte` / `jammer_power_gt`）只写在 `oneOf` 分支里；JSON Schema 2020-12 中父层 `additionalProperties` 不认识子 schema 属性，因此任何合法规则条件都被拒绝（`Additional properties are not allowed ('steps_left_lte' was unexpected)` / `'jammer_power_gt'`）。
4. **事后仅做静态白名单诊断（未看奖励、未冻结、未用于任何评估）**：3 份原始响应经 `validate_p7_policy`（P6 域白名单）均可通过：
   - Attempt 1：interaction `backlog_norm × jammed_secrecy_capacity_norm = +0.15`；rule `steps_left_lte=20 → secrecy_margin_norm +0.1`。
   - Attempt 2：interaction `backlog_norm × secrecy_margin_norm = +0.2`；rule `jammer_power_gt=0.75 → jammed_secrecy_capacity_norm +0.15`。
   - Attempt 3：interaction `backlog_norm × secrecy_margin_norm = +0.2`；rule `steps_left_lte=20 → secrecy_margin_norm +0.1`。
   **尽管静态白名单成立，3 次调用均未通过调用时预注册的严格 schema 校验，按协议不做事后救回、不在 3 次中挑选有利输出、不重新解释为合法冻结策略。**
5. 因此按授权边界：**P7 未冻结 → 无 P7 开发评估 → 无新独立确认 → 不触发 v85 训练探针**；同时也不触发“P7 正式失败后转向动作维度”的结论，因为本轮失败是基础设施/schema 校验缺陷导致的无效试验，不是教师质量失败。

## 1. 调用前修正（零 API）

- 修复旧 v84 README 第 14 行恒等式符号：`gate_diff = raw_diff − opportunity_loss_diff + avoided_loss_diff`，并在 `experiment_log.md §90` 同步修正；确认 `0.425 − 0.246 + (−0.118) = +0.061`。
- 在旧 v84 README §2.4 表补 `Random legal 2` 行（数据源 `stage2_ssr/uid_audit_candidate_summary.csv`）：均值 ΔG `−0.143`、均值 ΔSSR `−0.105`、流级 joint 正率 `0.281`、状态 joint 正率 `0.500`、状态正收益 `0.500`、状态正 SSR `0.375`、平均改变 UID 数 `3.94`、生成时间 `0.598 ms/状态`、`states_with_both_positive_any_stream=0.375`、`positive_ssr_rate_stream=0.375`。
- `src/v84_physical_teacher.py`：新增 `_finite`；`feature_tensor_v84` 必需字段缺失显式报错；`offk_list` 必填校验；`_validated_policy` 强制 `battery_norm` 权重为 0；新增 `P6_WEIGHT_BOUNDS` 与 `validate_p7_policy`（P6 同域：12 权重范围、≤1 交互、≤1 规则、rule 仅两个允许条件、禁止调整 battery）。smoke test 通过（P5/P6 兼容）。
- 已保存冻结文件：`llm_p7_prep/llm_prompt_v84.txt`（6620 chars，本地估算 1695 tokens）、`llm_response_schema_v84.json`、`llm_budget_v84.json`；运行时预算/哈希/授权信息写入 `llm_budget_runtime_p7.json`。API Key 仅从 `D:\LLM_MAPPO-main\.env` 运行时读取，未写入任何产物。

## 2. 真实 P7 调用结果

| Attempt | 触发重试原因（调用时严格校验） | Prompt tok | Completion tok | 费用 (¥) | 延迟 (ms) | 实际模型 | 返回时间 (UTC+8) |
|---|---|---:|---:|---:|---:|---|---|
| 1 | `additionalProperties` 拒绝 `steps_left_lte` | 1733 | 358 | 0.00079695 | 7686.59 | qwen-flash-2025-07-28 | 2026-12-20T16:15:43+08:00 |
| 2 | `additionalProperties` 拒绝 `jammer_power_gt` | 1733 | 418 | 0.00088695 | 3088.71 | qwen-flash-2025-07-28 | 2026-12-20T16:15:47+08:00 |
| 3 | `additionalProperties` 拒绝 `steps_left_lte` | 1733 | 359 | 0.00079845 | 2780.43 | qwen-flash-2025-07-28 | 2026-12-20T16:15:50+08:00 |
| **合计** | 3 次均 strict-schema fail | **5199** | **1135** | **0.00248235** | — | — | — |

- 单价假设：输入 ¥0.15/M、输出 ¥1.5/M；实际费用按 usage 计算；预算守卫每次调用前检查“累计实际 + 单次保守上界 ¥0.0021 ≤ ¥0.01”。
- 完整原始响应（已 scrub 密钥）、校验原因、tokens、延迟、费用、模型版本、prompt/schema SHA256 均保存在 `p7_real_result.json`；未冻结策略，`policy=null`，`frozen=false`，`ok=false`。

## 3. Schema 缺陷与流程教训

- 缺陷位置：`llm_response_schema_v84.json` → `properties.rules.items.properties.when`。父对象有 `"additionalProperties": false`，但无同级 `"properties"`；两个合法键只存在于 `oneOf` 的两个分支中。
- 正确写法（仅供下一次新授权使用，**未修改本次冻结文件**）：在每个 `oneOf` 分支内分别写 `"additionalProperties": false`（并保留 `required`），或在父层列出两键但用 `oneOf` 约束取值；同时用一条合法示例和一条非法示例对 schema 做正反自测。
- 流程教训：调用前 smoke test 覆盖了 `validate_p7_policy`，但没有用 `jsonschema` 对合法示例做端到端正向验证，导致 schema 语法通过但语义过严未被发现。
- 3 份输出均显示模型实际理解了 prompt 的 P6 域约束（权重范围、1 交互、1 规则、battery=0、允许条件均命中），但按协议不能事后改变校验规则来“救回”其中任何一份。

## 4. 授权与后续边界

- Plan A 授权已按上限执行完毕：3 次请求全部消耗、总费用 ¥0.00248 < ¥0.01；**不再发起第 4 次调用**，不切换到 qwen-plus 或其他模型。
- 未进入任何奖励评估或状态级反事实计算；未使用旧 72 开发/确认状态；未启动 v84-Live 独立确认；未启动 v85 训练。
- 若用户希望继续获得真实 P7：需要新的明确授权，使用修正后的 schema（新建文件并记录新 SHA256）执行一次新调用；该新调用不应被视为本轮旧授权的“重试”。在获得新授权前，本轮研究成果停留在“调用前审计 + 真实 API 失败记录 + schema 缺陷定位”。

## 5. 产物清单

- `pre_call_audit.md`（公平性/常数/off/k 近似/预算审计）
- `llm_p7_prep/llm_prompt_v84.txt`、`llm_response_schema_v84.json`、`llm_budget_v84.json`（调用时冻结原样）
- `llm_budget_runtime_p7.json`（授权激活时间、SHA256、预算守卫）
- `p7_real_result.json`（真实 3 次调用完整记录；无冻结策略）
- `scripts/v84_live_run_p7.py`（真实调用 runner）
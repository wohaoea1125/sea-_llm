# v81 真实 LLM 教师小规模实验准备（零 API）

- 状态抽取：从 288 条 Stage-2 状态中按 18 个 (arm,train_seed,ckpt) 分层各取 4 条，共 **72** 条；gate step 1/41 各 36 条。
- 信息输入清单：UAV 位置/电量/受扰信道/距干扰机与窃听者距离、用户位置/区域/任务队列 backlog/urgency_rank/阻塞链路标记/距 UAV、干扰机与窃听者距离、合法 UID 列表与联合去重约束、责任区、干扰机位置/功率/目标信道、Eve 位置；不含 reward、教师标签、未来信息或隐藏真值。
- 真实 LLM 和 zone_soft 使用同一当前步环境观测；zone_soft 使用其中的距离/backlog/区域/阻塞子集，LLM 额外显式看到绝对坐标（仍为环境当前可观测信息，不含隐藏信息）。
- 模型：`qwen-flash`，固定版本 `qwen-flash-2025-07-28`；temperature=0.0，JSON object 输出，严格 schema。
- 题目最大 prompt token 估算：1947；预算按每条 2050 prompt tokens + 320 completion tokens、最多 1 次重试（144 次调用上限）计。
- 官方列表价（2026-12-18 查询）：CNY 北京 ≤128k：输入 ¥0.15/M，输出 ¥1.5/M；USD 国际 ≤256k：输入 $0.05/M，输出 $0.4/M。
- 费用上限（未计缓存/Batch 折扣）：初始 72 次约 **¥0.0567 / $0.0166**；含全部重试的最坏预算 **¥0.1134 / $0.0332**。
- API 当前保持关闭：`llm_budget_v81.json` 中 `enabled=false`；需用户明确授权后才可设置 `V81_ENABLE_LLM_API=1` 并提供 key。
- 零 API 测试：19/19 全部通过；真实 API 调用次数 = 0。
- 价格来源：https://help.aliyun.com/zh/model-studio/qwen-flash ; https://www.alibabacloud.com/help/zh/model-studio/model-pricing

## 产物
- `llm_prompt_v81.txt`：固定英文提示词模板
- `llm_response_schema_v81.json`：严格 JSON schema
- `llm_budget_v81.json`：预算与模型锁定（默认关闭）
- `llm_states72.jsonl`：72 条状态/观测/提示统计
- `llm_selection72.csv`：72 条状态清单
- `llm_zero_api_tests.json`：零 API 解析器/模拟接口/预算保护测试
## 零 API 模拟运行
- `v81_run_llm72.py --mock-zone-soft`：72/72 解析成功，合法率 1.0，UID 冲突率 0.0，回退率 0.0，mock 延迟 0.03 ms，估算 token 142,641（prompt 140,063 + completion 2,578），按 ¥0.15/¥1.5 估算 ¥0.0249（仅模拟）；`api_called_real=false`。
- 未带 mock 运行真实入口：返回码 2 并拒绝（API 关闭）；未创建任何结果文件，真实 API 调用次数 = 0。


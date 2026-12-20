# v84-Live 调用前公平性与动作正确性审计（2026-12-20，Plan A 授权）

## 1. P6/P7 表达空间对齐

- 已核对 `scripts/v84_p6_search.py`：P6 候选生成实际为最多 **1 个交互项**（5 个白名单特征对，权重 ∈ {−0.3,−0.15,+0.15,+0.3}）与最多 **1 条规则**（条件仅 `steps_left_lte=20` 或 `jammer_power_gt=0.75`，仅调整 1 个特征、delta ∈ {−0.2,+0.2}），基础权重来自每个特征的有限网格。
- 因此将 P7 schema/prompt 收紧为同一 P6 表达域：最多 1 个交互项（权重 [−0.3,+0.3]，仅 5 个允许对）；最多 1 条规则（仅两条件、仅 1 个非 battery 特征调整、delta [−0.2,+0.2]）；基础权重按特征限定为 P6 网格 min/max：backlog [0,1]、service_cost [−0.6,0.2]、unblocked [0,0.4]、sea [−0.1,0.1]、zone [0,0.1]、battery 0、legal_link_q [0,0.8]、eve_link_q [−0.6,0]、secrecy_margin [0,0.9]、jammed_secrecy_capacity [0,0.9]、est_processed [0,0.8]、est_compute_energy [−0.4,0]。
- `src/v84_physical_teacher.py::validate_p7_policy` 执行严格校验，不通过即判解析失败，不执行任意生成代码。冻结的 P6 策略未修改、未重新搜索。
- 非 LLM 对照集合：T6/T7/P5/P6 为非 LLM；T8 为旧 LLM 对照（不纳入最强非 LLM 教师）；P7 为新真实 LLM 教师。

## 2. 特征与动作对应关系

- **固定 greedy off/k 近似（P5/P6/P7 一致）**：候选生成前取当前状态学生 actor 的 greedy 动作，按环境动作解码得到每架 UAV 的 `(offload_ratio, semantic_k)`，作为 `offk_list` 传给统一 `feature_tensor_v84`。`est_processed_norm` 与 `est_compute_energy_norm` 以及 `service_cost_norm` 使用这组固定 greedy 值；它们**不是**对每个候选 UID 按顺序前缀重新计算后的连续动作（`_action_from_uids` 会按前缀 mask 重算连续头）。该近似对 P5/P6/P7 完全相同，并已写入 P7 prompt；本审计明确记录，不声称其为候选动作条件下的精确估计。
- **其余特征**：backlog、service_cost 的距离部分、unblocked、sea、zone、legal_link_q、eve_link_q、secrecy_margin、jammed_secrecy_capacity 只使用当前合法可观测字段与公开固定信道常数，不使用未来任务到达、未来信道采样、真实未来奖励、隐藏状态或测试标签。
- **缺失字段**：v84-Live 已移除静默默认；`feature_tensor_v84` 对缺失的 uavs/users/jammer/eve/zone 及 uav/user 必填字段显式 `ValueError`；`offk_list` 缺失也显式报错。`score_matrix_v84` 在规则使用 `steps_left` 而观测缺失时显式报错。本批 72 状态字段均齐全，无缺失。
- **battery_norm**：行常数，`_validated_policy` 强制权重 0；P7 schema `const: 0` 且规则禁止调整 battery；P5/P6 冻结策略 battery 权重均为 0。

## 3. 固定物理常数核对（对照 `sea_env_noLLM.py`）

| 量 | 环境值 | v84 物理模块 | 说明 |
|---|---|---|---|
| 上行功率 `p_uplink` | 1.0 W | `P_UL=1.0` | 一致 |
| 噪声功率 | 1e-13 W | `NOISE=1e-13` | 一致 |
| 单位 UAV 带宽 | 1 MHz | `B_UAV=1e6` | 一致 |
| 载频 | 2.4 GHz | `FREQ_HZ=2.4e9` | 一致 |
| 海面 two-ray 介电常数 | 80.0 | `EPS_R=80.0` | 一致 |
| 陆地 A2G 额外损耗 | LOS 1 dB / NLOS 20 dB | 1 dB / blocked 20 dB | 模块为确定大尺度 LOS 近似（忽略环境随机 LOS 抽样、shadowing/small fading） |
| 陆地 Eve GroundChannel | A_U=68.8, alpha=1.7, transmit 25 dB + receive 5 dB = 30 dB | `A_U=68.8, alpha=1.7, TX/RX=10^3` | 一致（模块为确定大尺度，无 shadowing/small fading） |
| Eve RX 增益 | −20 dB | `EVE_RX_LIN=10^-2` | 一致 |
| Jammer 最大功率 | 1.0 W | `P_JAM_MAX=1.0` | 一致 |
| Jammer→Eve 残余 | residual=1.0, gain=1.0 | 一致 | 模块用确定大尺度路径（无 shadowing/small fading） |
| Jammer→UAV | A2G LOS 路径（1 dB）+ 随机 small fading | 确定 FSPL+1 dB | 大尺度一致，省略衰落 |
| 计算频率/周期/能耗系数 | f_ue=1e9, f_uav=2.5e9, s=1000, r=1e-27, Δt=1 s | 一致 | 一致 |
| 语义信息/句长 | 15 / 43 | `AVG_SEM_INFO=15`, `SENTENCE_DEN=43` | 一致 |

结论：所有固定功率、噪声、路径损耗主项与算力参数与环境一致；差异仅为模块刻意采用无衰落、无 shadowing 的确定性大尺度估计（已在 prompt 与 README 说明），不构成阻塞性错误。

## 4. 成本与预算守卫

- 模型：`qwen-flash-2025-07-28`；正常 1 次；仅 API/传输/严格 schema 失败重试同一 prompt，含重试最多 3 次；prompt ≤6000 tokens，completion ≤800 tokens。
- 价格假设 ¥0.15/1M input、¥1.5/1M output；单次保守上界 `6000*0.15/1e6 + 800*1.5/1e6 = ¥0.0021`，3 次最坏 ¥0.0063 < 总上限 **¥0.01**。运行时逐次调用前检查累计 cost + 单次保守上界 ≤ ¥0.01；调用后按实际 usage 计费并再次检查；超限立即停止。
- API Key 仅从 `D:\LLM_MAPPO-main\.env` 的 `LLM_API_KEY` 运行时读取，不输出/不写日志/不提交；原始响应写入前 scrub key。
- 无 qwen-plus 或其他更强模型；无逐状态/在线付费调用；首次合法策略立即冻结，评估后不重调 prompt、不重复调用。

## 5. 已冻结文件

- `reports/v84_live_2026-12-20/llm_p7_prep/llm_prompt_v84.txt`（约 1695 估算 tokens）
- `reports/v84_live_2026-12-20/llm_p7_prep/llm_response_schema_v84.json`
- `reports/v84_live_2026-12-20/llm_p7_prep/llm_budget_v84.json`
- SHA256 与调用时间戳由 `scripts/v84_live_run_p7.py` 在调用前写入 runtime budget/result 文件。
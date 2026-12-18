# v83-Live — Real LLM-Generated Structured Scheduling Policy（2026-12-18，真实 T8 API 已授权并冻结）

## 0. 结论摘要

- **真实 T8 已按授权完成且只调用 1 次**：`qwen-flash-2025-07-28`，1 次成功、0 重试，prompt 1209 / completion 286 tokens，费用 **¥0.00061035（$0.00017485）**，延迟 5112 ms；策略 `policy_canonical_sha256=319f7363…46bc65`，已立即冻结，后续未再调用 LLM。
- **开发集（v82/v83 原 72 状态）T8 点估计最好但不显著优于 T6/T7**：原始 ΔG **3.651**、DeployGate 净收益 **3.334**（高于调用前任务书给出的 3.13 初步目标，也高于 T6 2.792 / T7 2.930）。但 T8−T6 gate +0.542 95% CI [−0.115, 1.236]、T8−T7 gate +0.404 [−0.276, 1.052]，主口径 CI 跨 0；对 T1–T5 主口径均显著正（T8−T2 gate 的 model-run 敏感性 CI 跨 0）。
- **T8 的动态规则在开发集从未触发**：`steps_left` 只有 40/80（规则要求 ≤20），`jammer.power_ratio` 只有 0.0/0.75（规则要求严格 >0.75），所以 `any_rule_active_states=0`，T8 与 T8-static 在 72 状态上 UID/收益完全一致。
- **T8 相对 T6/T7 的问题是“过线但不够稳、安全指标未同步占优”**：开发集 T8 的 P10 −0.129、最差 −4.834、正收益率 81.9% 均好于 T6/T7，且 holdout 原始 4.541 / gate 4.129 明显更高；但 T8 相对 T0 的 ΔSSR 为 +0.0257（T6 +0.0270），ΔDelay +0.0169 s、ΔEComp +53.39 J，均未形成安全通信优势。
- **独立确认集（零新增 API，新场景/新随机流/独立学生运行）给出 NO-GO**：冻结 T8 的 DeployGate 净收益 **3.099**，最强非 LLM 对照 T6 为 **3.037**，差 **+0.061**（95% CI [−0.602, 0.588]），低于预注册最小有意义收益 +0.25，且 ΔSSR 相对 T0 为 **−0.0273**，触发预注册退化线（≥−0.01）。T8 原始 3.685 高于 T6 3.260，但不够形成“可靠教师质量或安全通信优势”。**因此不提交 200 回合 MAPPO 短训方案、不启动任何短训或长训，也不重调提示词或再次调用 LLM 选有利结果。**
- **最终回答核心问题**：真实 LLM 生成的可复用结构化调度策略在开发集能追平并略优于人工评分/参数搜索（点估计），但在独立确认集上未能证明 ≥+0.25 的可部署净收益优势或 SSR 优势；当前证据不足以支持进入 LLM-MAPPO 知识迁移训练。

---

## 1. 授权、预算与调用前核对

### 1.1 真实 T8 调用记录（唯一一次）

| 项目 | 值 |
|---|---|
| 模型 | `qwen-flash-2025-07-28`（实际返回同版本） |
| 授权预算 | 正常 1 次；含解析/传输失败重试最多 3 次；prompt ≤6000、completion ≤600 tokens；总费用 ≤¥0.01 |
| 实际调用 | 1 次，成功 1 次，无重试 |
| 请求/冻结时间（UTC+8） | 2026-12-18T17:04:36 / 2026-12-18T17:04:41 |
| 延迟 | 5112 ms |
| tokens | prompt 1209 / completion 286 |
| 费用 | **¥0.00061035 / $0.00017485** |
| prompt / schema sha256 | `f133665a…259847` / `0bd67536…dd764e` |
| 冻结策略 sha256 | `319f736354991aceba8a5efac21533865ec77783a43a2ba5bf3d5980d446bc65` |
| API Key | 仅运行时由 `.env` 读取，未输出、未记录、未提交 |

结果文件：`t8_real_result.json`（`real=true, mock=false, frozen=true, ok=true`）；运行时预算 `llm_budget_runtime.json`（enabled=true，无 key）；公开展示预算 `../v83_2026-12-18/llm_t8_prep/llm_budget_v83.json` 仍保持 enabled=false。Mock T8 只保留在 `../v83_2026-12-18/llm_t8_prep/`，未与真实结果混用。

### 1.2 冻结的 T8 策略

权重：`backlog_norm 1.2 / urgency_norm 1.1 / closeness_norm 0.8 / ssr_proxy_norm 1.5 / eve_safety_norm 1.3 / jammer_safety_norm 1.4 / unblocked_norm 0.6 / sea_flag 0.3 / zone_bonus 0.2 / battery_norm 0.0`。

动态规则：
1. `when {"steps_left_lte":20} → adjust {"urgency_norm":+0.3}`
2. `when {"jammer_power_gt":0.75} → adjust {"jammer_safety_norm":+0.4}`

真实调用只生成这一次离线结构化 JSON；白名单解析 + 严格 schema 校验通过后立即冻结；未因任何评估结果重调。

### 1.3 调用前快速核对结论

- **T7−T6 符号修正**：README/日志原先把 raw、gate 差值符号写反。以原始 CSV 与 `stats_all9` 重算，T7−T6 原始 **+0.085**（95% CI [−0.776, +0.964]）、DeployGate 净收益 **+0.138**（[−0.407, +0.704]）；`v83_analyze_all8.py` 已加入显式 `("t7_search_score","t6_human_score")` 配对并重跑，方向与 CI 一致。
- **`jammed_uav_frac=0.25`**：每状态恰 1/4 架 UAV 当前处于被干扰信道，且 4 架 UAV 必须各分配 1 个用户，因此该指标恒为 1/4；它是环境暴露量，不是教师主动避干扰能力的度量。
- **`battery_norm`**：每架 UAV 一行的行常数，且每行必须匹配一个用户，在线性匹配中不改变任何分配；提示词明确告知 LLM “set it to 0 / ZERO effect on assignment”，T8 也确实给 0。
- **`urgency_norm` 与 backlog**：urgency 是 backlog 的秩归一化，72 状态 Spearman 均值 0.998、排序完全一致；提示词已说明二者不是独立信号，权重共同形成单调 backlog 偏好；T8 权重同时给 1.2/1.1。
- **SSR proxy 物理含义**：无衰落、无干扰的确定性几何代理（land FSPL/blocked 20 dB，sea two-ray，clip 到 10 Mbps；实测 p50 1.53、p99 8.66、max 12.69 Mbps），不是真实 SSR；提示词已明确。
- **责任区**：`zone_bonus` 是软评分偏好，不是硬合法约束；全部 25 个用户对所有 UAV 合法，T6/T7/T8 的提示/特征口径一致。
- **信息隔离**：T8 提示词不包含 T6/T7 具体权重、最终测试标签或额外隐藏信息；仅含此前 T5 直接 UID 的开发诊断。特征、归一化、联合分配器、DeployGate 与评价协议完全冻结。

---

## 2. 开发集 72 状态评估（与 T0–T7 完全同协议）

状态、学生检查点、随机流、H=10、连续动作处理、冻结 DDQN 与 DeployGate 均复用 v82/v83。原始统计见 `combined_all9/`。

### 2.1 T0–T8 总表

| 教师 | 原始 ΔG 均值 | 中位 | 正收益状态率 | P10 | 最差状态 | DeployGate 净收益 | Original Gate | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 MAPPO greedy | 0.000 | 0.000 | 0.0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| T1 MAPPO sampled | 2.241 | 0.967 | 62.5% | −1.443 | −8.251 | 2.195 | 0.000 | 3.005 |
| T2 Random legal | 2.484 | 1.540 | 66.7% | −1.386 | −6.728 | 2.526 | 1.689 | 3.324 |
| T3 Heuristic | 2.571 | 1.944 | 68.1% | −0.728 | −11.592 | 2.213 | 1.786 | 3.277 |
| T4 Zone soft | 2.465 | 2.641 | 75.0% | −1.301 | −7.840 | 2.126 | 1.446 | 3.260 |
| T5 Real LLM UID | 1.999 | 1.125 | 59.7% | −1.649 | −13.603 | 1.897 | 1.611 | 3.065 |
| T6 Human score | 3.140 | 2.715 | 77.8% | −0.830 | −8.527 | 2.792 | 1.530 | 3.725 |
| T7 Search score | 3.225 | 2.554 | 75.0% | −0.197 | −8.006 | 2.930 | 2.191 | 3.854 |
| **T8 Real LLM score** | **3.651** | **2.942** | **81.9%** | **−0.129** | **−4.834** | **3.334** | **1.893** | **4.161** |
| T8-static（关闭规则） | 3.651 | 2.942 | 81.9% | −0.129 | −4.834 | 3.334 | 1.893 | 4.161 |

T8 DeployGate 接受率 69.4%（50/72），误收 11.1%，误拒 23.6%；接受样本均值 4.801，接受负收益比例 16.0%，距 Oracle 0.828。合法率 1.0、内部冲突 0；与 greedy 逐 UAV 一致率 0.0799、精确联合动作一致率 0。T8 与 T8-static 在开发集全部 72 状态完全一致。

### 2.2 配对差异（18-strata cluster bootstrap；括号另注 model-run 敏感性）

| 对比 | 原始 ΔG 差 [95% CI] | DeployGate 净收益差 [95% CI] |
|---|---|---|
| T8−T6 | +0.511 [−0.294, +1.346] | +0.542 [−0.115, +1.236]（model-run [+0.122, +1.033]） |
| T8−T7 | +0.427 [−0.394, +1.183] | +0.404 [−0.276, +1.052] |
| T8−T5 | +1.653 [+0.911, +2.397] | +1.437 [+0.965, +1.912] |
| T8−T2 | +1.167 [+0.300, +1.991] | +0.808 [+0.041, +1.584]（model-run [−0.115, +1.706]） |
| T8−T1 | +1.410 [+0.665, +2.019] | +1.139 [+0.562, +1.708] |
| T8−T3 | +1.080 [+0.442, +1.740] | +1.120 [+0.422, +1.800] |
| T8−T4 | +1.186 [+0.390, +2.039] | +1.207 [+0.368, +2.105] |
| T8−T0 | +3.651 [+2.299, +4.967] | +3.334 [+2.098, +4.442] |
| T8−T8-static | 0.000 [0, 0] | 0.000 [0, 0] |

**解释**：T8 相对 T1–T5 主口径均显著正；相对 T6/T7 主口径 95% CI 跨 0，只是点估计领先，不能宣称统计显著优于人工评分或参数搜索。

### 2.3 分阶段（ep100 / ep200 / ep400）

| 阶段 | T8 原始 ΔG | 正收益率 | T8 P10 | T8−T6 | T8−T7 | T8−T5 |
|---|---:|---:|---:|---|---|---|
| ep100 | 6.053 | 95.8% | 2.530 | −0.243 [−1.007, 0.838] | −0.314 [−1.503, 0.662] | +2.139 [+1.265, +2.818] |
| ep200 | 4.132 | 83.3% | −0.011 | +0.955 [+0.038, +2.086] | +1.430 [+0.292, +2.319] | +1.096 [−0.085, +2.167] |
| ep400 | 0.769 | 66.7% | −2.906 | +0.823 [−1.073, +2.533] | +0.164 [−1.526, +1.500] | +1.723 [+0.190, +3.364] |

T8 相对 T6/T7 在 ep100 略低（CI 跨 0），ep200 显著正（主口径），ep400 点估计为正但 CI 宽；说明其优势主要出现在中等训练阶段而非最早阶段。

### 2.4 tune / holdout 子集

| 教师 | tune 原始 | tune 正收益率 | tune gate | holdout 原始 | holdout 正收益率 | holdout gate |
|---|---:|---:|---:|---:|---:|---:|
| T6 Human score | 2.476 | 77.8% | 2.139 | 3.804 | 77.8% | 3.444 |
| T7 Search score | 3.423 | 80.6% | 3.419 | 3.027 | 69.4% | 2.441 |
| **T8 Real LLM score** | **2.762** | **75.0%** | **2.539** | **4.541** | **88.9%** | **4.129** |

T8 在未用于任何选择的 holdout 场景上明显高于 T6/T7；但在 tune 上低于 T7（与 T7 参数搜索使用 tune r=0 流有关）。

**T7 调参流敏感性补充**（`combined_all9/t7_tune_r12_stream_diagnostic.csv`、`t7_tune_r12_stats.json`）：T7 选择时使用 r=0 的 tune 流均值 4.249；只用未参与选择的 r=1、2 流时，T7 tune 均值降至 **3.009**（T6 2.379，T8 2.436），T7−T6 +0.631 CI [−0.743, +1.938]，CI 跨 0。说明 T7 的调参收益对选择流敏感，不能把 r=0 tune 当作独立验证。

### 2.5 物理指标（相对 T0 均值；72 状态 3 对 CRN 均值）

| 教师 | ΔSSR (M-suts/s) | ΔThroughput (Mb) | ΔDeadline delay (s) | ΔEfly (J) | ΔEcomp (J) | ΔEndBacklog (Mb) |
|---|---:|---:|---:|---:|---:|---:|
| T5 Real LLM UID | −0.0058 | +0.923 | +0.0102 | −7.539 | +32.17 | −0.899 |
| T6 Human score | +0.0270 | +1.324 | +0.0151 | +0.72 | +44.87 | −1.268 |
| T7 Search score | +0.0143 | +1.502 | +0.0190 | +0.35 | +46.38 | −1.456 |
| **T8 Real LLM score** | **+0.0257** | **+1.531** | **+0.0169** | +0.77 | +53.39 | −1.488 |

T8 吞吐/末端积压略优，但 SSR 没有超过 T6，死线时延与计算能耗均略高于 T6/T7；不存在“安全通信明确更强”的证据。

### 2.6 事后 oracle 独有性（非可部署性能）

T8 相对非 LLM 候选 T1/T2/T3/T4/T6/T7 的事后严格最佳状态 **9/72**，其中 T8 正收益且独有最佳 **9/72 = 12.5%**；这 9 个状态平均 ΔG 3.984，相对 best-nonLLM 平均增益 +0.936；但全 72 状态 T8−best-nonLLM 均值 **−2.511**、中位 −1.873，仅 9 个状态 >0。该指标是事后 oracle 诊断，不是可部署性能。

### 2.7 T6/T7/T8 特征选择百分位

| 教师 | backlog | urgency | closeness | Eve-safety | Jammer-safety | SSR-proxy | in-zone | sea | mean dist (m) | mean backlog (Mb) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T6 | 0.750 | 0.746 | 0.615 | 0.597 | 0.612 | 0.728 | 0.684 | 0.514 | 274.0 | 2.577 |
| T7 | 0.851 | 0.851 | 0.557 | 0.543 | 0.616 | 0.394 | 0.896 | 0.618 | 308.0 | 2.933 |
| **T8** | **0.708** | **0.709** | **0.466** | **0.761** | **0.733** | **0.773** | 0.649 | 0.514 | **328.1** | 2.455 |

T8 与 T5 明显不同：它显著提高 Eve/Jammer 安全与 SSR 几何权重，选人远离 Eve 与 Jammer（0.761/0.733）、SSR-proxy 0.773 最高；但 closeness 仅 0.466（低于随机），说明它并不偏好近距离，平均距离最长。这与其权重一致，也提醒“SSR-proxy 百分位高”不等于真实 SSR 收益最高。

### 2.8 动态规则审计与 T8-static 消融

- 开发集 `steps_left∈{40,80}`、`jammer.power_ratio∈{0.0,0.75}`；规则 1 需 ≤20、规则 2 需严格 >0.75，故 **两条规则在 72 状态均不触发**，`any_rule_active_states=0`；T8 与 T8-static 的 UID 在 72/72 状态相同，原始与 gate 差均为 0。
- 结论：T8 的开发集收益全部来自基础权重，而非状态依赖规则；无法在开发集区分动态规则贡献。按授权不修改冻结策略、不重新调用 LLM 挑选更有利规则。
- 独立确认集的新场景 `jammer.power_ratio∈{0.0, 0.5, 0.75, 1.0}`，规则 2 在 **9/72** 状态触发，T8 与 T8-static 仅 70/72 状态 UID 相同；但 T8−T8-static 原始 −0.0044 [−0.0114, 0]，gate +0.0249 [−0.0029, +0.0776]，规则贡献仍很小且不确定，不是主要收益来源。动态规则并未产生主要收益，因此本轮不新增“同规则表达空间的非 LLM 对照”。

---

## 3. 进入独立确认的筛选判定

- 调用前任务书给出的初步目标是 T8 门控净收益 **≥3.13**（明确为“优先进入独立确认的初步目标而非唯一硬性标准”，并允许在接近 T6/T7 时凭 SSR、负收益尾部或跨场景泛化优势进入）。开发集 T8 gate **3.334** > 3.13，点估计高于 T6/T7，P10 与 worst 明显更好，holdout 明显更高，因此按任务书进入零新增 API 的独立确认。
- 诚实说明时间顺序：3.13 目标来自调用前任务书；正式细化后的独立确认筛选阈值（相对最强非 LLM 对照的最小有意义增益 +0.25、95% CI 下界 ≥0、≥2/3 学生运行同向、物理/尾部护栏）记录在 `confirm_prereg.json`，写入时间 **2026-12-18T17:10:08+08:00**，早于独立确认评估执行，但晚于开发集 T8 结果查看；除 3.13 外，不把任何事后阈值冒充预注册。

---

## 4. 独立确认（零新增 API）

### 4.1 设计

- 学生运行：`v81_DeployGate_seed0/1/2`（未参与 v82/v83 开发 72 状态选择的独立运行）；检查点 ep100/200/400。
- 新场景：`97001/97003/97006/97008/97011/97013/97016/97018`（8 个全新 scene seed，gate step 1/41 交替各 4 个）；新 `state_idx=6001..6072`；全部 CRN、Original Gate、DeployGate 随机流随之独立。
- 早期检查点 ep0/10/50：现有训练 run 未保存这些检查点；未为确认实验新增训练，故仅使用 ep100/200/400，并在 `confirm_prereg.json` 中如实记录。
- 对照：T8（frozen）、T6、T7、Random legal（T2）、MAPPO greedy（T0）、MAPPO sampled（T1）；另附 T8-static 审计项。
- 确认过程中未修改 T8 权重/规则，零 API 调用。

### 4.2 确认结果

| 教师 | 原始 ΔG | 中位 | 正收益率 | P10 | 最差 | DeployGate 净收益 | 接受率 | 误收率 | 误拒率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 Greedy | 0.000 | 0.000 | 0.0% | 0.000 | 0.000 | 0.000 | 0.0% | — | — |
| T1 Sampled | 1.086 | 0.624 | 51.4% | −2.218 | −14.445 | 1.691 | 59.7% | 23.6% | 15.3% |
| T2 Random | 2.393 | 1.460 | 61.1% | −1.188 | −11.388 | 2.453 | 62.5% | 18.1% | 16.7% |
| T6 Human score | 3.260 | 2.385 | 70.8% | −0.108 | −7.253 | 3.037 | 66.7% | 13.9% | 18.1% |
| T7 Search score | 2.818 | 1.596 | 65.3% | −0.214 | −5.874 | 2.810 | 70.8% | 18.1% | 12.5% |
| **T8 Real LLM** | **3.685** | **2.367** | **68.1%** | **+0.400** | −8.122 | **3.099** | 70.8% | 20.8% | 18.1% |
| T8-static | 3.689 | 2.367 | 68.1% | +0.437 | −8.122 | 3.074 | 69.4% | 20.8% | 19.4% |

配对差异（9-strata cluster bootstrap；括号为 3 个学生运行的 cluster 敏感性）：

| 对比 | 原始 ΔG 差 [95% CI] | DeployGate 净收益差 [95% CI] |
|---|---|---|
| T8−T6 | +0.425 [−0.025, +0.786] | +0.061 [−0.602, +0.588]（[−0.571, +0.590]） |
| T8−T7 | +0.867 [−0.145, +1.784] | +0.289 [−0.515, +1.083]（[−0.369, +0.905]） |
| T8−T2 | +1.292 [+0.739, +1.919] | +0.646 [−0.318, +1.635]（[−0.541, +1.580]） |
| T8−T1 | +2.599 [+1.399, +3.835] | +1.407 [+0.277, +2.609] |
| T8−T0 | +3.685 [+2.000, +5.514] | +3.099 [+1.022, +5.294] |
| T8−T8-static | −0.004 [−0.011, 0.000] | +0.025 [−0.003, +0.078] |

确认集物理（相对 T0）：T8 ΔSSR **−0.0273**、ΔThr +1.803 Mb、ΔDelay +0.0233 s、ΔEfly +6.629 J、ΔEcomp +54.40 J、ΔEndBacklog −1.797 Mb；T6 ΔSSR −0.0144、ΔDelay +0.0191、ΔEcomp +46.30。学生运行层面 T8−T6 的 gate 差：seed0 +0.165、seed1 +0.590、seed2 −0.571（2/3 正）。

### 4.3 预注册判定与决定

- 最强非 LLM 对照：T6（gate 3.037）。T8−T6 = **+0.061**，低于最小有意义增益 **+0.25**；95% CI 跨 0；虽然 2/3 学生运行同向，但不满足主要 GO 标准。
- 替代 GO（增益接近但 SSR/P10 明显占优）：T8 SSR 相对最强对照低 0.0128（要求 ≥+0.02），不满足。
- 护栏：合法率 1.0、delay、末端积压、计算能耗、P10 通过；但 **ΔSSR 相对 T0 = −0.0273，低于预注册护栏 −0.01**，整体护栏未通过。
- **最终判定：NO-GO**（`confirm/confirm_decision.json`）。不进入 200 回合 MAPPO 短训，不启动任何训练，不重复调用 LLM，不修改提示词寻找更有利规则。
- 可报告的科学结论：真实 LLM 结构化评分在开发集点估计领先、尾部与 holdout 较好，但在独立状态/独立学生运行上仅与人工评分相当（gate +0.06，CI 跨 0），且 SSR 略退化；因此“真实 LLM 可复用结构化调度知识优于人工设计与普通参数搜索”在当前 1 次调用、72+72 状态证据下**未被证实**。若要继续该方向，应在不改变本轮冻结 T8 结论的前提下，另行预注册新假设与新机制（例如显式安全语义约束、不同的可观测特征或规则表达），而不是继续增加零 API 诊断版本。

---

## 5. 产物与复现

- 真实调用与冻结：`t8_real_result.json`、`llm_budget_runtime.json`、`t8_eval.log`、`t8_cache/`、`t8_cand_raw72.csv`、`t8_gate72.csv`。
- T0–T8 合并统计：`combined_all9/`（`summary_raw_all9.csv`、`summary_gates_all9.csv`、`paired_raw_diffs_all9.csv`、`paired_gate_diffs_all9.csv`、`summary_split_tune_holdout_all9.csv`、`summary_raw_by_ckpt_all9.csv`、`summary_gate_by_ckpt_all9.csv`、`summary_physical_all9.csv`、`t8_unique_positive_summary.json`、`t8_rule_activation_summary.json`、`feature_rank_summary_t6_t7_t8.csv`、`stats_all9.json`、`t7_tune_r12_stream_diagnostic.csv`、`t7_tune_r12_stats.json`）。
- 独立确认：`confirm_prereg.json`（顶层）、`confirm/confirm_states72.jsonl`、`confirm/confirm_cand_raw72.csv`、`confirm/confirm_gate72.csv`、`confirm/confirm_summary.csv`、`confirm/confirm_gate_summary.csv`、`confirm/confirm_paired_raw.csv`、`confirm/confirm_paired_gate.csv`、`confirm/confirm_physical.csv`、`confirm/confirm_by_ckpt.csv`、`confirm/confirm_by_student_run.csv`、`confirm/confirm_rule_activation_summary.json`、`confirm/confirm_stats.json`、`confirm/confirm_decision.json`、`confirm_eval.log`、`confirm_analyze.log`。
- 脚本：`scripts/v83_live_run_t8.py`、`v83_live_eval_t8.py`、`v83_live_analyze_all9.py`、`v83_live_confirm.py`、`v83_live_confirm_analyze.py`、`v83_live_plot_all.py`。
- 图（`figures/`，英文科研图）：`fig1_all9_raw_and_deploygate.png`、`fig2_t8_paired_differences.png`、`fig3_t8_value_by_stage.png`、`fig4_t8_tune_holdout_split.png`、`fig5_physical_profile_all9.png`、`fig6_feature_percentile_t6_t7_t8.png`、`fig7_t8_policy_and_rule_audit.png`、`fig8_independent_confirmation.png`。
- 复现顺序：`python scripts/v83_live_confirm.py` → `python scripts/v83_live_confirm_analyze.py` → `python scripts/v83_live_plot_all.py`（零 API；T8 调用结果已冻结，不重跑 `v83_live_run_t8.py`）。
# v82-Live：真实 LLM 教师 72 状态开发集审计

> 执行日期：2026-12-18。真实 API 调用在项目所有者授权下完成：**72/72 状态最终解析成功，实际 76 次调用，费用 ¥0.03994 / $0.01299，低于授权上限 ¥0.12 / $0.034**。未启动新的 MAPPO 训练、未做新的规则教师参数搜索、未做额外付费状态测试。保持 v53 奖励、物理模型、冻结 DDQN、合法动作掩码、学生检查点与正式评估协议不变。

## 0. 一句话结论

**真实 LLM 在 72 状态开发集初筛中没有表现出优于规则教师或随机合法候选搜索的调度知识**：其原始平均 ΔG = **1.999**、DeployGate 净收益 = **1.897**，在 T0–T5 六个候选中均为（除 MAPPO Greedy 外）最低点估计；与 Heuristic / Zone Soft / Random Legal / MAPPO Sampled 的所有配对 95% CI 均跨 0，但与 Greedy 的差显著为正。按预设分支判为 **情况 B/C 之间：无正面优势，暂不进入真实 LLM-MAPPO 长训**。

## 1. 真实 LLM 执行与费用

- 模型：`qwen-flash-2025-07-28`（`/models` 验证存在；72 条响应实际模型版本全部为 `qwen-flash-2025-07-28`）。
- 接口：`https://maas.qianwenaiapi.com/compatible-mode/v1`；key 仅在运行时从本地 `.env` 读入进程环境变量，**未写入任何日志、README、代码、CSV 或图表**。
- 输入：复用 `v81_2026-12-18/llm_prep/llm_states72.jsonl` 的 72 个固定状态、`llm_prompt_v81.txt`、`llm_response_schema_v81.json`。
- 预算守卫：运行时副本 `llm_budget_runtime.json`（`enabled=true`、调用上限 144、费用上限 ¥0.12/$0.034，无 API key）；原始 `llm_budget_v81.json` 保持 `enabled=false` 未改。
- 每状态初始 1 次请求、最多 1 次重试。4 个状态（state 79/101/127/223）首次遇到 `RateLimitError 429`，均重试 1 次成功；无解析失败、无回退输出。
- 统计：总调用 **76**；首次成功 68/72 = **94.44%**，最终合法率 **100%**（72/72）；UID 冲突率 **0%**；平均延迟 972.6 ms，中位 739.5 ms，P95 2478.4 ms。
- Token 与成本：prompt tokens 233,935；completion tokens 3,231；估算费用 **¥0.03993675 / $0.01298915**（低于 ¥0.12 / $0.034 上限；每状态均值约 ¥0.000555）。
- 原始产物：`llm_real_results72.jsonl`（含每次 attempt 的 raw 输出、解析 UID、token、延迟、错误与成本）、`llm_real_summary.json`、`llm_real_run.log`。

| 指标 | 数值 |
|---|---:|
| 状态数 / 最终成功 | 72 / 72（100%） |
| 首次成功 / 总调用 | 68 / 76 |
| 首次 429 重试 / 解析失败 / 回退 | 4 / 0 / 0 |
| prompt / completion tokens | 233,935 / 3,231 |
| 费用 CNY / USD | ¥0.03994 / $0.01299 |
| 授权上限 CNY / USD | ¥0.120000 / $0.034000 |
| 平均 / 中位 / P95 延迟 | 972.6 / 739.5 / 2478.4 ms |

## 2. 协议与数据一致性核查

- 72 个状态取自 v81 固定 `llm_states72.jsonl`（3 个训练阶段 ep100/200/400 × 6 个 arm+train_seed 运行 × 每个 stratum 4 个状态，共 18 strata）。
- T5 评估脚本 `scripts/v82_live_eval_t5.py` 复用 v82 `v82_teacher72_fair_compare.py` 的同一状态集、同一冻结学生权重、同一合法动作掩码、同一部署一致首步/确定性连续头逻辑；复核 3 对独立 CRN 流：seed `840000 + state_idx*131 + r*7919`，offset `251 + 137*r + (state_idx%19)`，H=10；DeployGate 单对独立流：seed `920000 + state_idx*97`，offset `71 + state_idx%13`，H=10；Original Gate 按 v80 协议：seed `770000 + state_idx*97`，offset 0，随机连续头。
- T0–T4 复用 v82 `teacher72/cand_raw72.csv` 与 `gate72.csv`，与 T5 按 `state_idx` 逐状态核对后合并到 `combined_all6/`。
- 每种候选生成器使用一个联合四 UAV UID 动作，三对复核流和门控流均独立于门控判断。统计分母为全部 72 个请求，失败/回退记为失败但本轮最终无失败。

## 3. 信息公平审计

| 检查组 | 核查结果 |
|---|---|
| 全局/局部状态访问 | LLM、Heuristic、Zone Soft 均从环境全局 `env_state` 派生输入；MAPPO 使用其训练时的局部/结构化观测（不含 LLM 的所有人工特征）。三者共享同一 72 状态快照和同一合法掩码。**并非字段完全相同的输入集**。 |
| 责任区是否额外人工知识 | **是**。`responsibility_zone_for_uav` 作为系统预分区同时提供给 LLM 提示词与 Zone Soft；Heuristic 不读取该分区。该额外知识并非 LLM 独有，且 LLM 仍低于不使用分区的 Heuristic，因此不能把 LLM 的表现归因于额外分区优势。 |
| 派生特征（距离、紧迫度） | LLM 收到预计算的 UAV–用户距离、用户–Jammer/Eve 距离、`urgency_rank`（backlog 排名）、`link_blocked`；Heuristic 用原始坐标/距离、backlog 与 Eve 距离自行打分，未使用 `urgency_rank`、Jammer 距离和阻塞标志。这些均可由共同全局状态计算；LLM 获得更多派生摘要但未转化为优势。 |
| Eve / Jammer 可观测性 | 本仿真中 Eve 与 Jammer 的坐标、干扰功率比、当前被干扰信道对规则教师和 LLM 均作为系统可观测状态暴露；不是 LLM 独有的预测能力。MAPPO 不做该显式访问。 |
| 合法动作掩码 | LLM 提示词明确给出 `legal_uids` 与四 UID 互异约束；规则教师与 MAPPO 使用同一环境合法掩码。最终 LLM 合法率 100%。 |
| 数值精度 | LLM JSON 中坐标/距离/backlog 经四舍五入（如距离整数、backlog 两位小数、电量整数百分比），规则教师在连续浮点 `env_state` 上打分；这是对 LLM 略不利的量化差异。 |

**审计结论**：不能将所有输入严格称为字段完全同一；但 LLM 拿到的是包含责任区、紧迫度排名、Eve/Jammer 距离等更丰富（部分人工派生）的全局信息，反而没有超过使用子集信息的 Heuristic 或采样/随机候选，因此“LLM 因额外信息获胜”不成立。若后续需要严格受控比较，应把 LLM 输入裁剪到与 Heuristic 相同字段，作为补充条件报告。

## 4. 六种候选生成器：T0–T5 全量比较

### 4.1 原始候选质量（未门控，3 对独立 CRN 验证流均值）

| 候选 | 平均 ΔG | 中位（状态均值） | 中位（流） | 正收益状态率 | 正收益轨迹率 | P10 | 最差状态 | 合法率 | 与 Greedy 逐 UAV 一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 MAPPO Greedy | 0.000 | 0.000 | 0.000 | 0% | 0% | 0.000 | 0.000 | 100% | 100% |
| T1 MAPPO Sampled | 2.241 | 0.967 | 2.141 | 62.5% | 61.6% | −1.443 | −8.251 | 100% | 6.25% |
| T2 Random Legal | 2.484 | 1.540 | 2.329 | 66.7% | 64.4% | −1.386 | −6.728 | 100% | 3.82% |
| T3 Heuristic | **2.571** | 1.944 | 2.524 | 68.1% | 63.4% | −0.728 | −11.592 | 100% | 23.96% |
| T4 Zone Soft | 2.465 | 2.641 | 2.440 | 75.0% | 66.2% | −1.301 | −7.840 | 100% | 13.19% |
| T5 Real LLM | **1.999** | 1.125 | 2.032 | 59.7% | 58.8% | −1.649 | −13.603 | 100% | 6.25% |

- T5 内部冲突率 0%；精确联合匹配 Greedy 0%；与各候选逐 UAV 一致率：vs Heuristic 0.132，vs Zone Soft 0.125，vs Random 0.038，vs MAPPO Sampled 0.045（低一致率说明是独立候选，不是复制规则）。
- T5 within-state stream SD = 4.775（与 T1–T4 的 4.3–5.1 同量级）。

### 4.2 实际门控净收益（H=10，独立复核三对均值，拒绝记 0，分母 72）

| 候选 | Orig 接受率 | Deploy 接受率 | Orig 净收益 | **DeployGate 净收益** | Oracle 无限制 | 同接受数 top-k Oracle（DG） | DG−Oracle | 误收率 DG | 误拒率 DG | 接受样本负收益占比 DG | 每次请求额外模拟步 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 Greedy | 31.9% | 0% | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0% | 0% | — | 20 |
| T1 Sampled | 0.0% | 58.3% | 0.000 | 2.195 | 3.005 | 2.993 | 0.810 | 15.3% | 19.4% | 26.2% | 20 |
| T2 Random | 37.5% | 61.1% | 1.689 | **2.526** | 3.324 | 3.286 | 0.799 | 15.3% | 20.8% | 25.0% | 20 |
| T3 Heuristic | 54.2% | 54.2% | 1.786 | 2.213 | 3.277 | 3.207 | 1.064 | 13.9% | 27.8% | 25.6% | 20 |
| T4 Zone Soft | 51.4% | 62.5% | 1.446 | 2.126 | 3.260 | 3.221 | 1.134 | 13.9% | 26.4% | 22.2% | 20 |
| T5 Real LLM | **45.8%** | **52.8%** | **1.611** | **1.897** | **3.065** | **3.026** | **1.168** | 12.5% | 19.4% | 23.7% | 20 |

- 接受样本条件均值仅作描述：DeployGate 下 T5 = 3.594（Orig 3.515），不是每请求净收益，不能与平均净收益混用。
- T5 的 DeployGate 相对于其 Original Gate 点估计提高 +0.286（1.611→1.897），但净收益仍低于 T1–T4 的全部候选，也低于 T0–T4 合并对比中的 Random 2.526。
- 候选生成成本：T5 每状态平均 ¥0.000555 API 费用、972.6 ms 延迟；T1–T4 无 API 费用，规则生成耗时 0.05–1.0 ms 量级；全部候选门控额外模拟成本均为 20 步/请求（Oracle 60 步/请求，仅作上界参考，不是可实现算法）。

## 5. LLM 配对比较（18-stratum cluster bootstrap 5000 次）

所有差为 `Real LLM − comparator`，状态级配对；同一 stratum 内 4 个状态共享运行/场景簇，不作 72/216 个独立训练种子的解释。

| 比较 | 原始 ΔG 差 [95% CI] | DeployGate 净收益差 [95% CI] | LLM 胜/负状态数（原始） |
|---|---:|---:|---:|
| LLM − Heuristic | −0.572 [−1.493, 0.367] | −0.316 [−1.134, 0.455] | 36 / 36 |
| LLM − Zone Soft | −0.466 [−1.328, 0.424] | −0.229 [−1.146, 0.682] | 26 / 46 |
| LLM − Random Legal | −0.485 [−1.543, 0.577] | −0.629 [−1.482, 0.150] | 30 / 42 |
| LLM − MAPPO Sampled | −0.242 [−0.993, 0.567] | −0.298 [−0.895, 0.216] | 35 / 37 |
| LLM − MAPPO Greedy | +1.999 [0.712, 3.315] | —（相对 Greedy 0 的 DeployGate 净值为 1.897） | 43 / 29 |

- 预先固定的强对照：**原始候选质量对照 Heuristic**（LLM − Heuristic = −0.572，CI 跨 0），**实际门控净收益对照 Random Legal**（LLM − Random = −0.629，CI 跨 0）。两者均无正向优势证据。
- Original Gate 下 LLM 相对 Sampled 的差为 +1.611 [0.660, 2.637]，但这是 Original Gate 的接受规则差异（Sampled 在 Original Gate 下接受率为 0），不构成对可实现 DeployGate 的正面证据。
- T1–T4 相对 MAPPO Greedy 零参考的 18-strata 配对 95% CI（原始）：Sampled +2.241 [1.058, 3.362]；Random +2.484 [1.271, 3.808]；Heuristic +2.571 [1.269, 4.029]；Zone +2.465 [1.297, 3.644]。DeployGate 净值相对 Greedy 0：Sampled 2.195 [1.186, 3.243]；Random 2.526 [1.305, 3.796]；Heuristic 2.213 [0.916, 3.629]；Zone 2.126 [0.921, 3.335]。LLM 原始相对 Greedy +1.999 [0.712, 3.315]。
- Bootstrap 敏感性：按训练 model-run（`arm×train_seed`，6 clusters）重抽样，原始 LLM−Heuristic CI 为 [−1.260, 0.218]，LLM−Zone [−1.212, 0.313]，LLM−Random [−1.555, 0.717]，LLM−Sampled [−1.143, 0.606]，结论不变。主统计对 gate 只报告 18-strata cluster CI；由于每 stratum 仅 4 个状态，簇级 CI 本身具有小簇保守性，未把状态当独立种子。

## 6. 分训练阶段（ep100 / ep200 / ep400）

样本量：每阶段 24 个状态，6 个 run-level clusters（每个 cluster 4 状态），分阶段 bootstrap 2000 次（6 clusters，CI 较粗，仅作阶段趋势的证据，不作精确显著性宣称）。

| 阶段 | T5 原始 ΔG | T5 Original 净收益 | T5 DeployGate 净收益 | T5 Oracle | T5 DG 接受率 | LLM−Heuristic（原始） | LLM−Zone（原始） | LLM−Random（原始） | LLM−Sampled（原始） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ep100 | 3.914 | 2.628 | 3.979 | 4.312 | 62.5% | −1.307 [−2.107, −0.567] | −1.158 [−2.126, −0.201] | −1.050 [−2.791, 1.111] | −0.076 [−1.024, 0.871] |
| ep200 | 3.036 | 2.215 | 2.613 | 3.842 | 58.3% | +0.611 [−1.419, 2.376] | +1.058 [−0.558, 2.411] | +0.991 [−0.493, 2.214] | −0.404 [−1.493, 1.166] |
| ep400 | −0.954 | −0.009 | −0.900 | 1.042 | 37.5% | −1.021 [−2.425, 0.267] | −1.298 [−2.490, −0.112] | −1.397 [−2.827, −0.104] | −0.248 [−1.845, 1.326] |

- **真实 LLM 是否只在学生较弱的早期有效？** 不是。ep100 LLM 原始收益 3.914，但 Heuristic 5.221、Zone 5.072、Random 4.963、Sampled 3.990；LLM 在 ep100 甚至显著低于 Heuristic 与 Zone，仅在 ep200 点估计高于规则候选但 CI 跨 0。
- **规则教师在 ep400 接近 0 时，LLM 是否仍能提供正收益？** 不能。ep400 LLM 原始 −0.954、DeployGate −0.900，且显著低于 Zone（−1.298 [−2.490, −0.112]）与 Random（−1.397 [−2.827, −0.104]）；Heuristic ep400 也只有 0.067，Random 0.444，Zone 0.345。
- **是否支持缩短教师参与窗口？** 本轮**不支持**“LLM 可替代后期规则教师”或“只在早期用 LLM”的方案；三个检查点不足以定出最优退出时刻，且 6-cluster 分阶段 CI 精度有限，不能据此直接确定退出点。
- 各阶段合法率均为 100%（T5 以及 T1–T4）。

## 7. 安全语义通信物理性能（相对 MAPPO Greedy，三对复核均值）

| 候选 | ΔSSR (M-suts/s) | ΔThroughput (Mb) | ΔDeadlineDelay (s) | ΔEnergyFly (J) | ΔEnergyCompute (J) | ΔEndBacklog (Mb) | ΔMeanBacklog (Mb) |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1 Sampled | −0.0177 | +1.112 | +0.0133 | −6.081 | +36.285 | −1.084 | −1.284 |
| T2 Random | +0.0250 | +0.982 | +0.0112 | +1.039 | +33.353 | −0.946 | −1.163 |
| T3 Heuristic | −0.0340 | +1.460 | +0.0178 | −8.854 | +46.757 | −1.424 | −1.763 |
| T4 Zone Soft | +0.0409 | +0.994 | +0.0122 | −4.709 | +31.721 | −0.958 | −1.074 |
| T5 Real LLM | −0.0058 | +0.923 | +0.0102 | −7.539 | +32.168 | −0.899 | −1.220 |

- T5 的奖励/吞吐收益并未靠严重牺牲 SSR/deadline delay 换来：SSR 变化仅 −0.0058，deadline delay +0.0102 s，吞吐 +0.923 Mb，积压下降约 0.90 Mb；计算能耗上升约 32.2 J（所有候选均因更积极的用户选择而提高计算能耗约 31.7–46.8 J）。
- **知识差异证据**：T5 物理轮廓与 Heuristic/Zone/Random 不完全相同（例如 SSR 略负、吞吐 +0.923 低于 Heuristic +1.460），但没有形成“规则教师做不到的新安全语义通信知识”的证据；自然语言策略输出的独特候选并不转化为正向安全/延迟优势。

## 8. 对 v82 历史统计口径的更正（不覆盖旧原始 CSV）

1. **Oracle 同接受数口径**：v82 原报告称“同接受率 k 下 oracle 收益” zone_soft 5.383（以及 heuristic 4.950、random 5.468、sampled 4.743）。该数值不是条件均值，也不是全局同 k top-k oracle；已按统一口径重算（按三对复核均值排序取前 k 个状态的净收益，其余记 0）：
   - Zone k=45：**3.221** ≤ 无限制 Oracle **3.260**；
   - Heuristic k=39：**3.207** ≤ **3.277**；
   - Random k=44：**3.286** ≤ **3.324**；
   - Sampled k=42：**2.993** ≤ **3.005**；
   - 真实 LLM k=38：**3.026** ≤ **3.065**。
   满足“限制接受数量的 Oracle 不得超过无限制正收益 Oracle”。旧 `gate72.csv` 派生列保留作历史记录，更正后的派生结果在 `combined_all6/summary_gates_all6.csv`。
2. **H=20 标准差与方差**：v82 第 5 节列出的 within-state stream SD 为 H=10 约 4.32–5.13、H=20 约 7.07–7.73；这是**标准差约增大 1.5 倍**，对应**方差约增大 2.1–2.2 倍**。原表述“方差约增大 1.5 倍”已更正。H=20 门控净收益下降与本轮继续使用 H=10 的决定不变。
3. **T1–T4 对 Greedy 零参考的配对 CI** 已补入第 5 节。
4. **Bootstrap 相关性**：主分析以 18 strata 为 cluster（同 stratum 内 4 状态共享运行与场景，保持聚类依赖），不是 72 个独立状态；另对 raw 提供了 model-run（6 clusters）敏感性 CI，点估计方向与显著性结论一致。分阶段仅 6 clusters，CI 较宽，报告已明确不将其外推为独立训练种子推断。

## 9. 英文图表

`figures/`：
- `fig1_six_candidates_raw_reward.png`：六种候选原始平均反事实收益（非门控）。
- `fig2_six_candidates_positive_distribution.png`：正收益率与状态收益分布。
- `fig3_gate_original_deploygate_oracle.png`：DeployGate vs Original Gate vs Oracle（净收益与接受率）。
- `fig4_llm_paired_differences.png`：LLM 相对 Heuristic/Random/Zone/Sampled 的原始与 DeployGate 配对差及 95% CI。
- `fig5_teacher_value_by_stage.png`：ep100/200/400 原始与 DeployGate 教师价值变化。
- `fig6_physical_joint_comparison.png`：SSR、吞吐、deadline delay、飞行能耗、计算能耗、End backlog 联合对照。
- `fig7_llm_api_latency_cost.png`：真实 LLM 延迟分布、合法率/重试/token/费用。
绘图脚本 `scripts/plot_v82_live.py`（300 dpi，英文标注，数据直接来自 `combined_all6/` 与 `llm_real_results72.jsonl`）。

## 10. 预设分支判定与下一步科研建议

**分支判定：情况 B/C 之间（无正面优势，略偏 C 的谨慎侧）。**

- 真实 LLM 原始收益 1.999 低于 Heuristic 2.571、Random 2.484、Zone 2.465、Sampled 2.241；DeployGate 净收益 1.897 低于 Random 2.526、Heuristic 2.213、Sampled 2.195、Zone 2.126。所有配对 CI 跨 0，不能宣称规则教师统计显著更优，但**也不存在任何 LLM 正向优势证据**；ep100 与 ep400 的若干对比 CI 还落在负侧。
- 因此**不满足情况 A**，不得进入真实 LLM 辅助 MAPPO 长训，也不申请下一阶段付费预算。
- 按情况 B 允许的范围，**最多准备一轮有明确机制依据的提示词改进方案**：例如把 LLM 输入裁剪到与 Heuristic 相同字段以消除人工特征差异、显式给出安全语义通信的 SSR/deadline/能量权衡评分框架、要求输出可解释的候选约束/动态评分而非裸 UID；该方案必须在**新的独立状态集**上预注册后再测试，禁止在已观察的 72 状态上反复搜索提示词并把最优结果宣称为独立测试性能。
- 同时按情况 C 准备**不直接输出 UID 的替代路线**：LLM 生成动态评分函数、调度规则或候选约束，交由规则执行器/小规模搜索落地；只有在独立确认集上教师质量仍显著优于随机合法搜索和启发式时，才重新讨论知识注入机制（one-hot 蒸馏或相对偏好损失/UE 局部梯度平衡）。
- 在教师质量未过独立确认之前，不启动新的 MAPPO 长训、不再做新的规则教师参数搜索、不新增复杂网络。

## 11. 四个必答问题

1. **真实 LLM 能否提供传统规则教师无法稳定提供的调度知识？**
   本轮 72 状态开发集没有证据支持。LLM 候选与规则候选 UID 一致率低（0.125–0.132），物理轮廓也略有不同，但原始 ΔG 和门控净收益点估计都低于 Heuristic/Zone/Random，且配对 CI 均跨 0；ep100 与 ep400 还显著低于部分规则候选。

2. **其优势能否通过实际可实现门控复现？**
   没有正向优势可复现。DeployGate 把 LLM 净收益从 Original Gate 1.611 提到 1.897，但 LLM 净收益仍低于所有 T1–T4 候选，且 LLM−Random/Heuristic/Zone/Sampled 的 DeployGate 差均跨 0。

3. **真实 LLM 的优势是否超出随机合法候选搜索的收益？**
   否。随机合法候选原始 2.484 vs LLM 1.999；DeployGate 净收益 2.526 vs LLM 1.897；配对差 −0.485（原始，CI [−1.543, 0.577]）和 −0.629（门控，CI [−1.482, 0.150]），点估计均偏向 Random，且无 LLM 优势证据。

4. **是否值得进入下一阶段真实 LLM-MAPPO 训练？**
   目前**不值得**。真实 LLM 已成功完成 72 状态真实调用且成本可控，但教师质量未超过普通启发式/多数规则/随机合法候选搜索；应先按情况 B/C 做至多一轮机制性提示词改进（在新独立状态集预注册测试）或转向动态评分函数/调度规则约束路线，待独立确认集出现稳定正优势后再评估真实 LLM-MAPPO 训练与预算。

## 12. 复现与产物清单

```powershell
# 仅说明流程；key 只从 .env 读取，不写入文件/日志
& D:\anaconda\python.exe research_v11\scripts\v82_live_check_api.py
& D:\anaconda\python.exe research_v11\scripts\v82_live_run_llm72.py
& D:\anaconda\python.exe research_v11\scripts\v82_live_eval_t5.py
& D:\anaconda\python.exe research_v11\scripts\v82_live_analyze_all6.py
& D:\anaconda\python.exe research_v11\scripts\plot_v82_live.py
```

- 真实 API 原始输出/解析/重试：`llm_real_results72.jsonl`
- 汇总：`llm_real_summary.json`、`combined_all6/llm_api_summary.json`、`combined_all6/llm_attempt_records72.csv`
- T5 仿真原始：`t5_cand_raw72.csv`、`t5_gate72.csv`、`t5_cache/`
- 全六候选合并：`combined_all6/cand_raw72_all6.csv`、`gate72_all6.csv`、`summary_*_all6.csv`、`paired_*_all6.csv`、`paired_llm_by_ckpt.csv`、`stats_all6.json/md`
- 图表：`figures/fig1–fig7*.png`
- 配置与脚本：`llm_budget_runtime.json`（无 key）、`scripts/v82_live_*.py`、`scripts/plot_v82_live.py`
- 未包含 API key；`.env` 不在提交路径中。
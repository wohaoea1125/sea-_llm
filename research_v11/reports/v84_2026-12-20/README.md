# v84 — Physics-Aware and Security-Constrained LLM Scheduling（2026-12-20，零新增 API 阶段）

> **本轮状态**：已完成第一至第三阶段审计/诊断，并完成第四至第六阶段的**零 API** 代码准备、P5/P6 公平非 LLM 对照与 Reward-and-Security Gate 开发集评估；**尚未执行 P7 真实 LLM 调用**，不进入 MAPPO 训练，不修改 v83 冻结 T8。所有付费调用等待用户在本文 §7 方案上的明确授权。

## 0. 核心结论

1. **v83-Live 报告存在三处需修订的问题**（不改 NO-GO 结论）：
   - 确认集 T8 原 `P10=+0.400` 是“状态内 3 条流 P10 的跨状态平均”，不是跨 72 状态平均收益的 P10；正确跨状态 P10 为 **−1.952**，按预注册 `P10≥−1.0` **不通过**（T8/T8-static 正收益率同为 68.1% 不再矛盾）；
   - 开发集 T6/T7 的 ΔEfly 正确值是 **−4.410 J / −14.066 J**（原 v83-Live README 与日志 §89 的 +0.72/+0.35 为转录笔误，原始 CSV 与脚本一直正确）；
   - 开发集 T8 ΔDeadline delay **+0.0169 s 高于 T6 +0.0151 s、低于 T7 +0.0190 s**，原“高于 T6/T7”错误。完整修订见 `stage1_audit/report_corrections.md`。
2. **v83 SSR proxy 与真实 SSR 基本无关**：确认集 7200 个 (UAV,user) 配对中，v83 几何代理与真实首步语义 SSR 的 Spearman 仅 **+0.036**；被干扰 UAV 上为 **−0.204**；状态内平均 **−0.042**（51.6% 的 UAV-状态内为负）。真实首步 SSR 有 71% 为零，语义相似度表在 SNR≥约 10 dB 即饱和；无衰落、无干扰、无饱和语义的代理无法反映真实 SSR 排序。
3. **T8 相对 T6 的选择画像**：T8 选择比 T6 距离 UAV 远 **+73.4 m**、离 Eve 远 **+30.6 m**、离 Jammer 远 **+41.5 m** 的用户，海面用户占比低 **5.9 个百分点**，blocked/backlog/proxy 均值差异 CI 跨 0；它偏好“高 proxy 百分位”只是因为相对同状态其他候选略高，绝对 proxy 并未显著高于 T6。其高奖励状态主要来自更长距离、更高任务处理量/吞吐；这与真实 SSR 下降、飞行能耗较高一致。
4. **UID 动作空间存在有限但真实的同时改善空间**：16 个预注册状态 × 11 候选 × 2 条 CRN 流（352 条 H=10 分支）反事实审计中，**14/16** 状态存在至少一个候选同时满足平均 ΔG>0 且 ΔSSR>0（非 LLM 候选生成器 **13/16**）。但普通教师（T6/T7/T8/random）平均 ΔSSR 仍为负；最佳的 `true_ssr_plus_proxy` 生成器达到 ΔG **+2.894**、ΔSSR **+0.043**，但它使用当前状态的真实首步 SSR 反事实（约 700 ms/状态额外模拟成本），**仅作可控性 oracle 诊断，不是可部署策略**。结论：不在 UID 管道停止，而是继续物理特征 + 安全门控的 v84 验证，但必须控制预期与计算成本。
5. **DeployGate 优势损失可精确分解**：确认集 T8−T6 raw **+0.425** → gate **+0.061**，损失约 **85.6%**。恒等式 `gate_diff = raw_diff − opportunity_loss_diff + avoided_loss_diff`（其中 `avoided_loss_diff = −0.118` 表示 T8 比 T6 少避免了 0.118/请求的负收益损失）：T8 误拒正收益机会损失比 T6 多 **+0.246/请求**，同时负收益避免能力弱 **0.118/请求**；T8 接受率更高（0.708 vs 0.667）但接受样本负收益率更高（29.4% vs 20.8%）、接受均值更低（4.375 vs 4.556）。T8 的 raw 优势未转化为更可靠的可部署门控收益。
6. **新物理特征有效但 P5/P6 非 LLM 对照未超过 v83 强教师**：12 个物理感知特征中，`secrecy_margin_norm`、`jammed_secrecy_capacity_norm`、`eve_link_q_norm` 等的状态内真实首步 SSR 相关性明显优于旧 proxy（|ρ|≈0.27–0.33）。但在已观察的 72 确认状态作为**开发数据**（非盲测）上：
   - P5 人工物理教师 raw **2.001**、gate **1.729**、ΔSSR **+0.017**（牺牲收益换取更低能耗和略正 SSR）；
   - P6 同表达空间自动搜索 raw **3.508**、gate **3.049**、ΔSSR **−0.011**；P6−T6 gate **+0.011** CI [−0.764, +0.766]，未达 +0.25；
   - P6−T8 gate −0.050、raw −0.177；P6−P5 raw +1.507 [+0.509,+2.511]、gate +1.320 [+0.392,+2.289]，但 ΔSSR −0.029 [−0.063,+0.004]。
   说明：新特征能帮助搜索到与 T6/T8 相当的策略，但**尚未证明能超越它们**；P7 真实 LLM 尚未生成，当前不能判断 LLM 是否能利用该表达空间产生额外价值。
7. **Reward-and-Security Gate 第一版失败（负面结果）**：在相同 H=10 单门控分支上增加 `ΔSSR_gate ≥ −0.01` 后，接受率大幅下降（如 T8 0.708→0.542），所有教师 gate 净收益显著下降（T8 3.099→1.940，T6 3.037→1.414，P6 3.049→1.434），且被接受样本的真实 raw ΔSSR 并未改善（T8 −0.043→−0.024 仍为负，T6 −0.010→−0.018 更差）。根因是单条 H=10 门控分支的 ΔSSR 估计与真实 3 流 raw ΔSSR 相关性仅约 −0.10 至 +0.29，MAE 0.21–0.26 M-suts/s，接近噪声；它只是减少了接受率，没有改善收益-安全权衡。按用户要求**不默认增加 H**，本轮不把 RS Gate 宣称为成功机制。

---

## 1. 第一阶段：v83-Live 数据与报告核对

完整修订日志：`stage1_audit/report_corrections.md`；更正表：`../v83_live_2026-12-18/combined_all9/summary_p10_corrected_dev.csv`、`../v83_live_2026-12-18/confirm/confirm_p10_corrected.csv`。

### 1.1 P10 口径修正

原 `delta_g_p10` 是对每状态 3 条流数组取 P10，再跨状态求均值；正确的跨状态 P10 应直接对 72 个 `delta_g_mean` 取 10 分位：

| 数据集 | 教师 | 原始均值 | 正收益率 | 正确跨状态 P10 | 原（状态内流 P10 均值） | 最差状态 |
|---|---|---:|---:|---:|---:|---:|
| dev | T6 | 3.140 | 77.8% | −1.680 | −0.830 | −8.527 |
| dev | T7 | 3.225 | 75.0% | −2.439 | −0.197 | −8.006 |
| dev | T8 / T8-static | 3.651 | 81.9% | −2.135 | −0.129 | −4.834 |
| confirm | T6 | 3.260 | 70.8% | −2.879 | −0.108 | −7.253 |
| confirm | T7 | 2.818 | 65.3% | −3.248 | −0.214 | −5.874 |
| confirm | T8 / T8-static | 3.685 / 3.689 | 68.1% | −1.952 | +0.400 / +0.437 | −8.122 |

确认集 T8−T6 主指标 +0.061<+0.25、ΔSSR −0.0273<−0.01；正确 P10 口径下 T8 的 −1.952<−1.0，尾部护栏也不通过；**NO-GO 结论不变且更强**。注意 T8 跨状态 P10 好于 T6/T7，但绝对水平未达到预注册护栏。

### 1.2 其他核对

- **ΔEfly**：T6 −4.4097 J、T7 −14.0664 J、T8 +0.7730 J（原始 CSV 正确；README/日志转录错误已更正并保留日志）。
- **deadline delay**：T8 +0.0169 s 高于 T6 +0.0151 s、低于 T7 +0.0190 s。
- **SSR proxy 最大值**：原始未截断 max 开发集 12.6861 Mbps、确认集 13.1044 Mbps；`feature_tensor` 中 `clip(proxy/10,0,1)` 正确，归一化后最大 1.0。
- **jammed_uav_frac=0.25**：每状态恰 1/4 UAV 在被干扰信道且 4 架必须各选 1 人，UID 不改变该值；不能用于判断主动避干扰能力。
- **battery_norm**：行常数，线性匹配中零作用，权重应设 0。
- **backlog 与 urgency**：状态内 `urgency_rank` 是 backlog 的秩归一化，每状态 Spearman≈0.998（最低 0.995）；二者高度重复。v84 新特征模块已删除 urgency，仅保留 backlog。
- **责任区**：软评分偏好，不是硬合法约束；全部 25 用户合法，T6/T7/T8 口径一致。
- **独立确认按检查点**：ep100 T8−T6 gate +0.564 [state CI 0.094,1.093]；ep200 +0.549 [−0.279,1.403]；ep400 **−0.929** [−2.257,0.323]（raw +0.042 [−1.155,1.197]）。开发集 ep200 的 T8 优势在确认集 ep200 仅方向一致但 CI 跨 0，未稳定复现；ep400 gate 为负。

---

## 2. 第二阶段：UID 调度对真实 SSR 的可控性诊断

### 2.1 环境 SSR 机制核对

`src/sea_env_noLLM.py` 中：
- 真实 SSR 为 `_semantic_secrecy_rate_suts_per_s(sinr_b, sinr_e, k)`：`phi_b/phi_e = B_uav * semantic_entropy_sut * semantic_similarity(k, SINR) / (k * avg_sentence_len)`，`SSR = max(phi_b - phi_e, 0)`；`semantic_similarity` 查表并随 SNR 在约 10 dB 以上饱和（k≈10 时平台约 0.97–0.98），这是真实 SSR 大量为 0 的直接原因之一。
- 合法链路：海面 two-ray + Rician 衰落；陆地 `land_a2g_channel`（FSPL+LOS/NLOS 额外损耗+shadowing/small fading，`link_blocked` 强制 NLOS）。Eve 链路：海面 two-ray，陆地 GroundChannel（alpha=1.7, A_U=68.8, 30 dB 收发增益, Eve RX −20 dB）。
- Jammer：只对 `channel_id==jammed_channel` 的 UAV 生效；`I_b = beta * p_jam * g_jb`，`I_e = beta * eve_jam_residual * eve_jam_gain * p_jam * g_je`；具体数值随每状态 `power_ratio∈{0,0.5,0.75,1.0}` 变化。
- 动作：`act[0]` 为 UID（教师唯一控制的维度），`act[1..4]` 的发射速率、轨迹、offload ratio、semantic_k 由学生 actor 按候选 UID 前缀输出；H=10 后续完全由学生 greedy 续演。因此 UID 只通过“选择哪个用户的几何/区域/blockage/任务量”间接影响首步与后续连续动作，不能单独决定 k、offload 和轨迹。
- 首步真值评估：对 72 个确认状态快照、每状态重建一次 `_update_adversary()` 后的随机流状态，对 4 UAV ×25 用户逐一恢复 RNG 状态调用 `_calculate_comm_compute`（与 `env.step` 相同 `channel_id=i` 和 greedy actor 的 off/k；任务可用量 <0.1 Mb 时按环境规则记 SSR=0）。共 7200 次首步配对。

### 2.2 SSR proxy 与真实 SSR 的相关性

结果文件：`stage2_ssr/ssr_proxy_correlation_summary.json`、`ssr_proxy_vs_true_first_step_pairs.csv`、`ssr_proxy_vs_true_within_state_uav_spearman.csv`。

| 切片 | n | Spearman | Pearson |
|---|---:|---:|---:|
| 全部配对 | 7200 | **+0.036** | −0.061 |
| 海面用户 | 3456 | +0.211 | +0.087 |
| 陆地用户 | 3744 | +0.046 | +0.035 |
| 被干扰 UAV | 1800 | **−0.204** | −0.279 |
| 未被干扰 UAV | 5400 | +0.038 | +0.185 |
| jammer power_ratio=0.0 | 3600 | +0.005 | −0.177 |
| 0.5 | 2400 | +0.061 | +0.070 |
| 0.75 | 300 | +0.033 | −0.029 |
| 1.0 | 900 | +0.085 | +0.081 |

状态-UAV 内单独排序的 Spearman 均值 **−0.042**、中位 −0.009、P10 −0.432、P90 +0.355，51.6% 为负。真实首步 SSR 均值 0.321 M-suts/s、中位 0、71% 为零；proxy 原始 max 13.1044 Mbps、归一化 max 1.0。结论：旧 proxy 几乎不携带真实 SSR 的用户排序信息；在受干扰 UAV 上甚至反向——这直接解释了 T8 选择高 proxy 百分位用户却导致独立集真实 SSR 下降。

### 2.3 T8 相对 T6 的选择差异与代表状态

结果：`stage2_ssr/selected_pair_feature_means.csv`、`selected_pair_feature_paired_diffs.csv`、`representative_states_t8.csv`。

| 指标（72 状态 ×4 UAV 均值） | T6 | T7 | T8 | T8−T6 [95% CI] |
|---|---:|---:|---:|---|
| 海面用户占比 | 0.431 | 0.635 | 0.372 | −0.059 [−0.104,−0.014] |
| blocked 占比 | 0.090 | 0.125 | 0.094 | +0.003 [−0.007,+0.017] |
| 到 UAV 距离 (m) | 276.4 | 302.0 | 349.7 | **+73.4 [54.4,93.7]** |
| 到 Eve 距离 (m) | 288.3 | 250.4 | 318.9 | **+30.6 [19.5,42.7]** |
| 到 Jammer 距离 (m) | 293.9 | 301.5 | 335.4 | **+41.5 [31.4,52.5]** |
| backlog (Mb) | 2.605 | 2.836 | 2.658 | +0.053 [−0.008,+0.121] |
| v83 SSR proxy (Mbps) | 5.069 | 2.223 | 5.182 | +0.113 [−0.103,+0.337] |

T8 不是“绝对 proxy 更高”，而是相对于同状态其他用户选择了更高的 proxy 百分位；同时明显选择更远、更少海面用户。其高收益代表状态（`state_idx=6004`、`6028`）raw ΔG +25.45/+19.00、ΔSSR +0.88/+0.53，ΔEfly −51.2/−4.8 J、ΔEcomp +172.5/+160.0 J、Δprocessed +6.35/+4.25 Mb；而负 SSR 代表状态（6032、6010、6006、6069、6020）T8 多选择远距离/低处理或高 Eve 泄漏组合，ΔSSR −0.36～−0.48，其中 6020 T8 raw −2.824 vs T6 +2.743，ΔSSR −0.359 vs T6 +0.024。说明 T8 的高奖励主要来自任务处理/吞吐和特定几何，而不是安全 SSR。

### 2.4 小规模预限定预算候选 UID 反事实审计

预注册：`stage2_ssr/uid_audit_prereg.json`（16 个等距确认状态、11 个候选策略、2 条 CRN H=10 流，共 352 条候选分支 + 32 条共享 greedy 基线；全部候选同一模拟预算；结果 `uid_audit_352branches.csv`、`uid_audit_state_candidate_means.csv`、`uid_audit_candidate_summary.csv`、`uid_audit_oracle_per_state.csv`）。

| 候选生成器 | 平均 ΔG | 平均 ΔSSR | 流级 joint 正率 | 状态 joint 正率 | 是否可部署 |
|---|---:|---:|---:|---:|---|
| T6 Human (v83 feat) | 1.538 | −0.083 | 0.375 | 0.688 | 是 |
| T7 Search (v83 feat) | 1.670 | −0.112 | 0.344 | 0.438 | 是 |
| T8 LLM (v83 feat) | 1.638 | −0.123 | 0.344 | 0.500 | 是 |
| Random legal 2 | −0.143 | −0.105 | 0.281 | 0.500 | 是 |
| Random legal | 0.868 | −0.127 | 0.312 | 0.562 | 是 |
| proxy_only | 0.642 | −0.144 | 0.188 | 0.375 | 是（旧特征） |
| true_ssr_first_step | 1.424 | −0.052 | 0.406 | 0.500 | **否（需真实反事实）** |
| true_ssr_plus_backlog | 1.986 | −0.064 | 0.344 | 0.500 | **否** |
| backlog_near | 1.425 | −0.101 | 0.438 | 0.562 | 是 |
| true_ssr_plus_eve | 0.920 | −0.049 | 0.312 | 0.562 | **否** |
| true_ssr_plus_proxy | **2.894** | **+0.043** | **0.469** | **0.625** | **否** |

- **存在性**：14/16 状态存在至少一个候选同时平均 ΔG>0、ΔSSR>0；非 LLM 候选生成器 13/16。说明 UID 空间对奖励和 SSR 并非完全不可控，不应立即停止该路线。
- **但普通/可部署候选的 ΔSSR 均值普遍为负**；`true_ssr_plus_proxy` 是事后 oracle 诊断（首步真实 SSR 排序约需 100 次模拟器调用/状态，增加约 700 ms/状态），不是可部署性能，不能作为教师。
- P5/P6 的新物理特征正是试图用可观测几何+信道模型+干扰状态近似这种排序，而不调用未来信道/真实 SSR。

---

## 3. 第三阶段：DeployGate 优势损失分解

数据：`stage3_gate/dev_gate_loss_summary.csv`、`confirm_gate_loss_summary.csv`、`t8_vs_t6_gate_decomposition.json`、`*_gate_rows_merged.csv`。

### 3.1 恒等式与 T8−T6 分解

对每个 teacher，定义 `net = mean(1[gate=1] * verify)`，则精确恒等式：
`net = raw_mean − opportunity_loss + avoided_negative_loss`，其中 `opportunity_loss` 为误拒正收益状态的 verify 损失/请求，`avoided_negative_loss` 为所有被拒绝负收益状态避免的损失/请求。

确认集：
- T8 raw 3.685、gate 3.099；T6 raw 3.260、gate 3.037。
- `raw_diff = +0.425`；`gate_diff = +0.061`；`opportunity_loss_diff = +0.246`；`avoided_loss_diff = −0.118`（即 T8 避免的负收益损失比 T6 少 0.118/请求）；校验 `0.425 − 0.246 + (−0.118) = +0.061`。
- 即 T8 相对 T6 的 raw 优势中，约 **57.8%** 被更高的误拒正收益机会损失吃掉（0.246/0.425），另 **27.7%** 被更低的负收益避免能力抵消（0.118/0.425），最终仅剩 14.4%。
- 开发集对照：raw_diff +0.511、gate_diff +0.542（opportunity_loss_diff −0.126、avoided_loss_diff −0.096），说明该损失结构对场景/状态抽样敏感；v83 开发集上 T8 的低误拒率未在确认集复现。

### 3.2 门控误差、误收/误拒与 SSR 符号

| 指标（确认集 72 状态） | T6 | T7 | T8 |
|---|---:|---:|---:|
| 接受率 | 0.667 | 0.708 | 0.708 |
| 误收率 | 0.139 | 0.181 | 0.208 |
| 误拒率 | 0.181 | 0.125 | 0.181 |
| 接受样本均值 | 4.556 | 3.966 | 4.375 |
| 接受负收益率 | 0.208 | 0.255 | 0.294 |
| 门控估计 MAE | 4.639 | 3.848 | 4.960 |
| 门控估计偏差 | +0.364 | +0.151 | +0.423 |
| 门控估计 vs 真值相关 | 0.568 | 0.636 | 0.501 |
| 真实 ΔSSR>0 状态接受率 | 0.667 | 0.769 | 0.567 |
| 真实 ΔSSR≤0 状态接受率 | 0.667 | 0.674 | 0.810 |
| 真实 ΔSSR>0 状态 gate 净收益 | 5.119 | 4.470 | 4.509 |
| 真实 ΔSSR≤0 状态 gate 净收益 | 1.550 | 1.871 | 2.091 |
| 误收损失中来自 ΔSSR>0 状态 | 0 | −0.094 | −4.296 |

- T8 的接受率与 T6 同为约 0.7，但误收率更高（0.208 vs 0.139）、接受负收益率更高（0.294 vs 0.208）；尤其在真实 SSR 正状态上接受率只有 0.567（T6 0.667），净收益 4.509 低于 T6 5.119；T8 在 SSR 负状态反而更激进（0.810 vs 0.667）。
- 相关性（确认集）：`|gate_error|` 与 UID 改变代理数 r=0.142、与 jammer power r=0.145、与 `|ΔSSR|` r=0.398、与 `|ΔThr|` r=−0.140；带符号 gate_error 与 ΔSSR r=−0.522、与 ΔDelay r=−0.016。门控误差与物理/动作变化只有弱到中等相关，无法用简单特征解释全部误差；门控估计本身方差是主因。

---

## 4. 第四阶段：物理感知特征模块

实现：`src/v84_physical_teacher.py`（特征函数 `feature_tensor_v84`、策略 schema/白名单校验 `_validated_policy`、联合分配 `assign_uids_v84`）。所有特征仅使用 `llm_observation` 的部署时可观测字段 + 环境固定公开参数，不使用未来任务到达、未来信道采样、真实未来奖励、隐藏状态或测试标签；不调用模拟器、不需要未来信道样本。

| 特征 | 公式 / 单位 | 归一化 | 物理含义与部署可用性 |
|---|---|---|---|
| `backlog_norm` | backlog_mbits / 10 | clip [0,1] | 队列工作量；观测直接可得 |
| `service_cost_norm` | 0.5·clip(d_ue_uav/800 m)+0.5·est_compute_energy_norm | clip [0,1] | 用户相关飞行距离 + 计算服务成本；d 观测、能耗由当前 actor off/k 估算 |
| `unblocked_norm` | 1 除非 land 且 link_blocked | {0,1} | 合法链路阻塞指示；观测可得 |
| `sea_flag` | region==sea | {0,1} | 海面/陆地链路类型；观测可得 |
| `zone_bonus` | uid ∈ responsibility_zone[i] | {0,1} | 责任区软偏好；非硬约束 |
| `battery_norm` | battery_pct/100 | [0,1] | 行常数，对匹配无作用；保留透明但权重应 0 |
| `legal_link_q_norm` | log2(1+SNR_b_ls)/20，SNR=P_ul·g_b_ls/N0 | clip [0,1] | 确定性大尺度合法链路质量：海面 two-ray；陆地 FSPL+LOS 1 dB / blocked 20 dB；P_ul=1 W、N0=1e-13 W 固定；部署可用 |
| `eve_link_q_norm` | log2(1+SNR_e_ls)/20 | clip [0,1] | 确定性大尺度 Eve 链路质量（陆地 GroundChannel α=1.7, A_U=68.8, 30 dB 收发增益, Eve RX −20 dB；海面 two-ray）；越高越危险 |
| `secrecy_margin_norm` | max(log2(1+SNR_b_ls)−log2(1+SNR_e_ls),0)/10 | clip [0,1] | 大尺度合法 vs Eve 速率差（bps/Hz）；部署可用 |
| `jammed_secrecy_capacity_norm` | max(log2(1+SINR_b_jam)−log2(1+SINR_e_jam),0)/10 | clip [0,1] | 当前干扰下物理层保密容量代理；使用 jammer power_ratio、is_current_jammed_channel、jammer→UAV FSPL LOS、jammer→Eve GroundChannel；不依赖饱和语义表 |
| `est_processed_norm` | 预计单 slot 处理比特 / 10 Mb | clip [0,1] | 给定当前 actor 的 (offload_ratio, semantic_k) 与大尺度合法 SINR、语义相似度、本地/边缘算力（f_ue=1e9, f_uav=2.5e9, s=1000）估算；单位 Mb；无未来信息 |
| `est_compute_energy_norm` | 预计单 slot 计算能耗 / 500 J | clip [0,1] | 同一确定性估算：κ·10·f_uav³·t_edge + κ·f_ue³·t_local，κ=1e-27；单位 J |

说明与缺失处理：
- 观测 schema 未提供每用户 deadline/waiting-time 合法字段，本模块不伪造该特征，仅保留 backlog（ urgency 已因与 backlog 秩相关 0.998 删除）。
- 所有必需字段在 72 个状态均存在且无缺失；模块对缺失的 jammer/eve 字段有保守默认位置 0，但生产部署应先做 schema 存在性校验，禁止静默补齐。
- `est_processed_norm`/`est_compute_energy_norm` 使用候选生成时当前学生 actor 的确定性连续动作（off/k）；无需模拟器调用；特征生成 O(UAV×用户) 算术。Python 原型 P5/P6 候选生成约 **18 ms/状态**（可与基线对比计入计算预算）；没有额外反事实 H=10 模拟成本。
- 特征验证（7200 配对）：与真实首步 SSR 的状态-UAV 内平均 Spearman：`jammed_secrecy_capacity_norm` +0.326（79% 状态正）、`secrecy_margin_norm` +0.304（78%）、`sea_flag` +0.279、`legal_link_q_norm` +0.192、`service_cost_norm` −0.147、`eve_link_q_norm` −0.270（77% 负，符合“Eve 链路越强越危险”）；旧 v83 proxy 为 −0.042。数据：`stage2_ssr/v84_feature_vs_true_first_step_corr.csv`、图 `fig2_ssr_proxy_vs_physics_features.png`。

---

## 5. 第五阶段：公平结构化对照 P0–P7

### 5.1 对照定义与公平性

| 编号 | 策略 | 特征 | 表达空间 / 生成方式 | 状态 |
|---|---|---|---|---|
| P0 | MAPPO Greedy | 学生原策略 | 无教师 | 冻结 |
| P1 | Random Legal | 无 | 随机合法 UID | 已有 |
| P2 | 冻结 T6 Human | v83 10 特征 | 人工线性权重 | 冻结 |
| P3 | 冻结 T7 Search | v83 10 特征 | 16 候选随机搜索线性权重 | 冻结 |
| P4 | 冻结 T8 LLM | v83 10 特征 | 真实 LLM 权重 + 2 规则（不重调） | 冻结 |
| P5 | 人工物理评分 | **v84 12 特征** | 人工线性权重（先验冻结，未按奖励调参） | **本轮已冻结并评估（开发）** |
| P6 | 自动搜索物理评分 | **v84 12 特征** | 同一 v84 表达空间（权重+交互+规则），24 候选随机搜索 | **本轮已冻结并评估（开发）** |
| P7 | 真实 LLM 物理策略 | **v84 12 特征** | 同一 v84 表达空间，真实 LLM 生成 | **待授权，尚未调用** |

P5/P6/P7 共享：相同 `feature_tensor_v84`、相同联合 Hungarian 分配、相同合法动作约束、相同评价协议与门控预算；P7 提示词不含 T6/T7/T8 具体权重或测试标签（见 §7）。旧 72 开发状态与 72 确认状态均已被观察，因此 v84 中均**仅作为开发数据**，不能作为最终盲测；最终独立确认必须使用新场景/新训练种子/新随机流。

### 5.2 P5 人工权重（评估前冻结）

`backlog 0.90 / service_cost −0.50 / unblocked 0.50 / sea 0.0 / zone 0.10 / battery 0.0 / legal_link_q 0.80 / eve_link_q −0.50 / secrecy_margin 1.00 / jammed_secrecy_capacity 1.20 / est_processed 0.70 / est_compute_energy −0.30`，无交互、无规则。

### 5.3 P6 自动搜索预算与冻结策略

`scripts/v84_p6_search.py`，预注册见 `p6_search/p6_candidates_prereg.json`、`p6_search_prereg.json`：
- 24 个随机候选（有限网格 + 可选 1 个允许交互 + 可选 1 条规则），在 24 个平衡开发状态（arm A / FDecay × seeds 0,1 × ep100/200/400，每层 2 个状态）用 1 条 CRN H=10 流评估；总分支 24×24+24=600 条；约 124 s；
- 选择指标：平均 raw ΔG（平局看平均 ΔSSR）；这是用户要求的有明确定义的公平自动搜索对照，不是无假设静态权重搜索；
- 选中候选 9：`backlog 0.8 / service_cost +0.2 / unblocked 0.4 / sea −0.1 / zone 0.0 / battery 0.0 / legal_link_q 0.2 / eve_link_q −0.4 / secrecy_margin 0.0 / jammed_secrecy_capacity 0.6 / est_processed 0.5 / est_compute_energy 0.0`，交互 `backlog×secrecy_margin = −0.3`，无规则；搜索子集上 raw 3.996、ΔSSR +0.047。注意 `service_cost` 权重为正属于搜索子集上的过拟合信号，未再调整（已冻结）。

### 5.4 开发集评估结果（复用 72 确认状态作为开发数据，非盲测）

`scripts/v84_controls_eval.py`，结果 `controls_eval/controls_cand_raw72.csv`、`controls_gates72.csv`、`controls_raw_summary.csv`、`controls_gate_summary.csv`、`controls_paired_diffs.csv`。预注册 `controls_eval/controls_eval_prereg.json` 写入于评估前，含 RS Gate 阈值 `tau_ssr=0.01` 与 P5/P6 冻结策略。

| 教师 | Raw ΔG | 正收益率 | 跨状态 P10 | 最差 | ΔSSR (M-suts/s) | ΔThr (Mb) | ΔDelay (s) | ΔEfly (J) | ΔEcomp (J) | ΔEndBacklog (Mb) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T6 human | 3.260 | 70.8% | −2.879 | −7.253 | −0.014 | 1.507 | 0.019 | 6.834 | 46.300 | −1.507 |
| T7 search | 2.818 | 65.3% | −3.248 | −5.874 | −0.061 | 1.579 | 0.022 | 0.661 | 43.797 | −1.596 |
| T8 LLM | 3.685 | 68.1% | −1.952 | −8.122 | −0.027 | 1.803 | 0.023 | 6.629 | 54.401 | −1.797 |
| **P5 human physics** | **2.001** | 61.1% | −2.363 | −6.089 | **+0.017** | 0.850 | 0.009 | 7.567 | 29.587 | −0.864 |
| **P6 search physics** | **3.508** | 75.0% | −1.807 | −6.010 | −0.011 | 1.661 | 0.021 | 5.124 | 51.030 | −1.673 |

| 教师 | Original Gate | DeployGate | RS Gate | 接受率 (O/D/RS) | 误收率 (O/D/RS) | 误拒率 (O/D/RS) | 生成时间 (ms/状态) |
|---|---:|---:|---:|---|---|---|---|---:|
| T6 | 2.426 | 3.037 | 1.414 | .694/.667/.458 | .208/.139/.125 | .222/.181/.375 | 0 |
| T7 | 2.120 | 2.810 | 1.516 | .625/.708/.500 | .181/.181/.153 | .208/.125/.306 | 0 |
| T8 | 2.836 | 3.099 | 1.940 | .667/.708/.542 | .208/.208/.194 | .222/.181/.333 | 0 |
| P5 | 1.333 | 1.729 | 1.384 | .597/.611/.569 | .236/.208/.208 | .250/.208/.250 | 18.2 |
| P6 | 2.647 | 3.049 | 1.434 | .639/.639/.486 | .181/.181/.167 | .292/.292/.431 | 17.8 |

配对差异（state bootstrap 95% CI，`controls_paired_diffs.csv`）：

| 对比 | Raw | DeployGate | RS Gate | ΔSSR |
|---|---:|---:|---:|---:|
| P5−T6 | −1.259 [−2.126,−0.387] | −1.308 [−2.134,−0.512] | −0.030 [−0.850,+0.797] | +0.032 [−0.007,+0.072] |
| P6−T6 | +0.248 [−0.655,+1.101] | +0.011 [−0.764,+0.766] | +0.021 [−0.942,+1.094] | +0.003 [−0.042,+0.048] |
| P5−T8 | −1.683 [−2.568,−0.774] | −1.370 [−2.139,−0.589] | −0.556 [−1.657,+0.381] | +0.045 [+0.002,+0.087] |
| P6−T8 | −0.177 [−1.096,+0.703] | −0.050 [−0.865,+0.715] | −0.506 [−1.289,+0.240] | +0.016 [−0.026,+0.058] |
| P6−P5 | +1.507 [+0.509,+2.511] | +1.320 [+0.392,+2.289] | +0.050 [−0.837,+1.092] | −0.029 [−0.063,+0.004] |
| T8−T6 | +0.425 [−0.095,+0.942] | +0.061 [−0.524,+0.605] | +0.527 [−0.265,+1.494] | −0.013 [−0.041,+0.015] |

解释：
- P5 以大幅收益下降换取了较低计算能耗（29.6 vs 46.3/54.4 J）、较低 delay 与略正 SSR (+0.017)，说明新物理特征可用于安全/能耗优先策略，但不足以成为强奖励教师。
- P6 在相同新特征/同表达空间搜索后 raw 3.508、gate 3.049，与 T6/T8 点估计接近，但相对 T6/T8 的 gate 差均未达到 +0.25 且 CI 跨 0；它在开发集上并未展示超过 v83 强教师的能力。
- 与 P5 相比，P6 的收益提升显著（+1.32 gate），但 SSR 相对更低（−0.029 [−0.063,+0.004]），再次说明“收益/SSR 权衡”而非单纯安全可控。
- 当前没有 P7，不能给出“物理感知 LLM 是否超过同表达空间非 LLM”的最终答案；需要先执行一次授权 LLM 生成，再进入新的独立盲测。

---

## 6. 第六阶段：Reward-and-Security Gate 评估

实现与预注册：`controls_eval/controls_eval_prereg.json`、`scripts/v84_controls_eval.py`；与 DeployGate 使用**完全相同的候选分支、H=10、greedy continuation、gate CRN 与基线分支**，不增加模拟步数，仅复用同一分支的 `dSSR_h10`，接受条件为 `dG_gate > 0` 且 `dSSR_gate ≥ −0.01 M-suts/s`（与 v83 预注册 SSR 护栏一致的 per-step mean 单位）；门控估计随机流（`gseed_d=920000+sidx*97`）与最终独立验证流（`840000+sidx*131+r*7919`）严格分离。

结果：
- 接受率普遍下降：T6 0.667→0.458、T7 0.708→0.500、T8 0.708→0.542、P5 0.611→0.569、P6 0.639→0.486；
- gate 净收益全部下降：T6 3.037→1.414、T7 2.810→1.516、T8 3.099→1.940、P5 1.729→1.384、P6 3.049→1.434；
- 被接受候选的真实 raw ΔSSR 没有改善：T6 −0.010→−0.018、T7 −0.039→−0.028、T8 −0.043→−0.024、P6 −0.033→−0.022（均为接受子集均值）；误收率虽略降（T8 0.208→0.194），但误拒率大增（T8 0.181→0.333），净效果负。
- 根因：单条 H=10 门控分支的 `dSSR_gate` 与真实 raw `d_ssr_msuts` 的相关性仅 T6 0.206、T7 0.292、T8 0.006、P5 0.054、P6 −0.101；MAE 0.205–0.264 M-suts/s，偏置 −0.035～+0.022。它近似噪声，无法作为可靠的 SSR 安全护栏。按任务书不默认增加 H（v82 已显示 H 增加不一定改善门控），本版本判定 **RS Gate 作为一种机制失败**；若未来要保留“安全门控”思想，必须先解决 SSR 估计方差或改用更低维/多流/解析风险上界，而不是继续叠单一 H=10 分支。
- 计算成本：RS Gate 相对 DeployGate 无额外模拟步（零额外 H=10 分支）；候选生成成本 P5/P6 ~18 ms/状态；增加的计算主要是设计/校验成本，不能以“SSR 护栏通过”或“接受率下降”宣称成功。

---

## 7. 第七阶段：v84 真实 LLM 调用申请（等待明确授权，尚未调用）

已准备但**禁用**的文件：`llm_p7_prep/llm_prompt_v84.txt`、`llm_response_schema_v84.json`、`llm_budget_v84.json`（`enabled=false`，明确标注未授权、禁止调用）。本轮**没有发出任何付费 API 请求**；v83-Live 授权不延伸到 v84。

### 7.1 推荐方案

- **主模型**：`qwen-flash-2025-07-28`，与 v83 T8 直接可比，且成本极低；**不建议本轮默认增加更强推理模型**，因为本轮是新特征/新表达空间的机制验证，且只有一个离线策略生成任务，增加模型臂会引入预算与解释混杂。若用户希望探索模型能力对照，可在授权中**额外**加入**一个固定版本的 qwen-plus 级更强推理模型**作为可选第二臂（执行前锁定确切 model id 与单价），两臂策略分别冻结、分别报告，不根据开发奖励选择/重调。
- **请求次数**：主模型正常 **1 次**；仅 API/传输错误或白名单 JSON schema 解析失败允许重试，含重试 **最多 3 次**；可选更强模型同样正常 1 次、含重试最多 3 次。禁止因评估奖励不理想重调 prompt 或重新调用；禁止逐状态/在线调用；只生成一次离线可复用 JSON 策略。
- **Token 上限**：每次 prompt ≤ **6000 tokens**，completion ≤ **800 tokens**（比 v83 的 600 略增，以容纳 12 特征权重 + ≤2 交互 + ≤3 规则的 JSON 与简短 rationale；仍低于预算上限；实际 v83 completion 仅 286）。
- **费用估算与上限**：按 qwen-flash 占位价 ¥0.15/¥1.5 每百万输入/输出 tokens，1 次上限成本 ≈ ¥0.0021；含 3 次 ≤¥0.0063；**主模型总费用上限 ¥0.01**（与 v83 相同）。若授权可选更强模型，另设**总费用上限 ¥0.05**（两模型合计，含各自重试），实际以运行时返回 usage 计费并落盘；不得超限。
- **API Key**：仅运行时从 `D:\LLM_MAPPO-main\.env` 的 `LLM_API_KEY` 读取，不输出、不记录、不提交；日志与预算文件不含 key。
- **解析与冻结协议**：白名单 JSON parser + 严格 schema 校验（`src/v84_physical_teacher._validated_policy` 同等严格校验 + JSON Schema）；不执行任意生成代码；保存完整原始响应、解析后策略、模型名、请求/冻结时间、token、延迟、费用、重试原因与策略 canonical sha256；首次合法策略立即冻结，后续不修改；若 3 次后仍无合法策略则记录失败并停止，不继续付费调用。Mock 与真实结果严格分开命名，禁止混用。
- **信息隔离**：prompt 不含 T6/T7/T8 权重、测试标签、最终盲测结果；只解释新特征物理定义、旧 proxy 的已知问题与表达空间；P7 与 P5/P6 共享相同特征、联合分配与评价协议；不在 prompt 中泄露评估集奖励。

### 7.2 授权请求（请用户明确选择）

1. **方案 A（推荐）**：仅授权主模型 `qwen-flash-2025-07-28` 正常 1 次（含解析/传输重试最多 3 次，prompt ≤6000，completion ≤800），总费用上限 ¥0.01；按 §7.1 协议生成并立即冻结 P7，然后在新的独立盲测状态上评估；零 MAPPO 训练。
2. **方案 B（可选）**：在方案 A 基础上，额外授权一个固定版本的 qwen-plus 级更强推理模型正常 1 次（含重试最多 3 次，相同 token 上限），总费用上限提高至 ¥0.05；两模型各自生成、冻结与评估；不因结果优劣追加调用。

请在回复中明确授权方案 A 或 B（以及若选 B 的确切模型 ID/单价确认）；在收到明确授权前，不会调用任何新增付费 API。

---

## 8. 第八阶段：独立确认与停止条件（预先规定，待 P7 后执行）

在所有新策略（P7 主/可选模型）评估前记录以下标准并冻结：
- **主指标**：相对**最强公平非 LLM 对照**的 DeployGate 净收益至少 **+0.25**；公平对照必须包括同特征/同表达空间的 P6，以及冻结 P2/T6、P3/T7、P4/T8；最强对照在独立确认集评估前以开发集冻结策略集合为准（不事后按盲测结果挑选较弱对照）。
- **统计**：95% 配对 bootstrap CI 下界 ≥0；至少 2/3 独立学生训练运行方向为正；使用 student-run cluster 敏感性分析，不把同一模型多个状态当独立训练种子。
- **安全护栏**：相对贪心基线 ΔSSR 不低于预注册退化线 `−0.01 M-suts/s`；并检查 P7 相对 P6 的 ΔSSR 非劣边界（建议同样预先定为 −0.01，避免“以安全护栏通过掩盖教师价值下降”）；尾部风险要求正确跨状态 P10 ≥ −1.0，最差状态不显著劣于最强非 LLM 对照（建议允许差 ≤1.0，按 v83 预注册口径）；delay/末端积压/计算能耗沿用 v83 护栏并同时报告。
- **新独立确认集**：必须使用全新场景 seeds、训练随机流、任务到达/干扰随机流和尽可能独立的学生训练种子；当前 72 开发状态与 72 确认状态均已用于 v84 开发分析，**不能作为最终盲测**；若现有运行无 ep0/10/50 检查点，不为此盲目启动长训，优先利用已有可用检查点并明确记录；确认期间不修改 P7 权重/规则、不新增 API。
- **停止条件**：若 P7 在独立确认集上仍不能超过同表达能力非 LLM 教师（P6）且无可靠的 SSR 优势，则停止当前 UID 结构化教师路线的重复开发，提交新的研究定位建议（例如：将知识迁移对象从 UID 选择转向 semantic_k/offload/轨迹连续动作；或采用显式约束优化/安全风险上界替代单分支门控；或重新定位 LLM 为离线约束生成器而非重复权重搜索），不再增加零 API 诊断版本。

---

## 9. 第九阶段：MAPPO 训练预案（仅在未来确认通过后提交，不提前启动）

若 P7（或更强公平策略）在独立确认集满足 §8 标准，则立即提交 200 回合 MAPPO 短训方案与计算时间估算，实验组：
- A：Vanilla MAPPO；
- B：Random Legal + 同门控；
- C：最强人工结构化教师（T6 或新 P5，按预注册）/ 最强人工 + 同门控；
- D：同表达空间搜索教师（P6）+ 同门控；
- E：物理感知 LLM 教师（P7）+ 同门控；
- F：LLM 教师 + 原 DeployGate（安全验证机制消融）。

训练与评估保持 v53 奖励、环境物理模型、基础 MAPPO 参数、冻结 DDQN 相同；先 200 回合探索性筛选，预算允许且存在学习潜力再到 500 回合；最终 2000 回合多种子正式确认。评估时完全撤掉教师，使用 greedy 固定评估；评价指标包括固定评估奖励、前期曲线 AUC、达标 episode/环境交互步、SSR、吞吐、delay、能耗、任务完成率与积压、反事实成本、运行时间与 API 成本；结论基于多种子配对而非最佳单种子。**本轮不启动任何训练。**

---

## 10. 产物与复现

- 修订：`stage1_audit/report_corrections.md`；更正表 `../v83_live_2026-12-18/combined_all9/summary_p10_corrected_dev.csv`、`../v83_live_2026-12-18/confirm/confirm_p10_corrected.csv`、`../v83_live_2026-12-18/confirm/confirm_by_ckpt_full.csv`、`../v83_live_2026-12-18/confirm/confirm_paired_by_ckpt.csv`；`../v83_live_2026-12-18/README.md` 与 `experiment_log.md §89` 已修订。
- 第二阶段：`stage2_ssr/ssr_proxy_vs_true_first_step_pairs.csv`、`ssr_proxy_correlation_summary.json`、`ssr_proxy_vs_true_within_state_uav_spearman.csv`、`t6_t7_t8_selected_pair_features.csv`、`selected_pair_feature_means.csv`、`selected_pair_feature_paired_diffs.csv`、`representative_states_t8.csv`、`uid_audit_prereg.json`、`uid_audit_352branches.csv`、`uid_audit_state_candidate_means.csv`、`uid_audit_candidate_summary.csv`、`uid_audit_oracle_per_state.csv`、`uid_audit_summary.json`、`v84_feature_vs_true_first_step_corr.csv`。
- 第三阶段：`stage3_gate/dev_gate_loss_summary.csv`、`confirm_gate_loss_summary.csv`、`dev_gate_rows_merged.csv`、`confirm_gate_rows_merged.csv`、`t8_vs_t6_gate_decomposition.json`。
- 第四至第六阶段：`src/v84_physical_teacher.py`；`p6_search/`（预注册、24 候选结果、冻结 `p6_policy.json`）；`controls_eval/`（预注册、`controls_cand_raw72.csv`、`controls_gates72.csv`、`controls_raw_summary.csv`、`controls_gate_summary.csv`、`controls_paired_diffs.csv`）；`llm_p7_prep/`（prompt、schema、budget，全部禁用）。
- 脚本：`scripts/v84_stage2_ssr_diag.py`、`v84_stage2_teacher_diff.py`、`v84_stage2_uid_audit.py`、`v84_stage3_gate_loss.py`、`v84_p6_search.py`、`v84_controls_eval.py`、`v84_plot_all.py`。
- 图（`figures/`，英文科研图）：`fig1_v83_p10_correction.png`、`fig2_ssr_proxy_vs_physics_features.png`、`fig3_uid_controllability_audit.png`、`fig4_gate_loss_decomposition.png`、`fig5_controls_dev_raw_gate.png`、`fig6_gate_estimator_accuracy.png`。
- 复现顺序（零 API）：`v84_stage2_ssr_diag.py` → `v84_stage2_teacher_diff.py` → `v84_stage2_uid_audit.py` → `v84_stage3_gate_loss.py` → `v84_p6_search.py` → `v84_controls_eval.py` → `v84_plot_all.py`。P7 授权后另走独立调用脚本并冻结，不重跑上述开发评估。
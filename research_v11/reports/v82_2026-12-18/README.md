# v82 — Real LLM Teacher Quality and Counterfactual Validation（2026-12-18，零真实 LLM API）

> 本轮执行状态：**v82 本身为真实 LLM API 禁用（`enabled=false`，0 次真实调用）**；后续 v82-Live 已在项目所有者授权下完成 72 状态真实调用，见 `reports/v82_live_2026-12-18/README.md`。v82 已完成 v81 报告修正、72 状态 T0–T4 公平教师比较、Original Gate / DeployGate / Oracle 分离、H=10/H=20 配对随机流与重复随机流方差分析、英文图表与复现脚本。未启动新的长程训练。**统计更正（v82-Live 复核）**：原“同接受率 k 的 Oracle 收益 5.383/4.950/5.468/4.743”口径有误，已改为全局 top-k 口径（≤ 无限制 oracle）：zone 3.221、heuristic 3.207、random 3.286、sampled 2.993；旧值为历史派生列，原始 CSV 未改。H=20 的数值是 within-state stream **SD**，标准差约增大 1.5×，对应方差约增大 2.1–2.2×。

## 1. 结论摘要

1. **v81 报告已复核修正**：zone_soft 二分类决策不一致率为 **44.10%（127/288）**，严格符号不一致率为 **39.58%（114/288）**；v81 所称 DeployGate oracle 净收益 2.944 是同一组 3 对复核收益既选又算的 **in-sample 上界**，存在事后选择偏差；诚实单对门控留出净收益为 **1.911**。动作头归因更正为：UE 随机化造成约 66–69 分下降（主要来源），连续动作随机化造成约 27–28 分下降。stage1 原始数据为 **1536 行**（非 1728），8 个检查点 × 8 场景 × 4 模式。H=20 的 36 状态复核同时改变 horizon 与随机流，不能作纯 horizon 因果解释。v81 的预注册标准、失败筛选记录与 `STOP_AT_500` 决策均未修改。
2. **72 状态公平比较（T0–T4）**：所有候选均为单个联合 UID 动作、相同状态/学生检查点/合法掩码/随机流/模拟预算、3 对独立部署一致 CRN 复核。原始平均 ΔG：**T3 Heuristic 2.571 > T2 Random legal 2.484 > T4 Zone soft 2.465 > T1 MAPPO sampled 2.241 > T0 MAPPO greedy 0**。Zone soft 对 heuristic 的配对差为 **−0.106（95% cluster CI [−1.224, 0.793]）**，对 random 的配对差为 **−0.019（[−0.813, 0.907]）**，对 MAPPO sampled 为 **+0.224（[−0.711, 1.068]）**，均跨 0；**没有证据表明 zone_soft 规则教师比 heuristic/random 候选生成器提供更好的调度知识**。
3. **门控分离**：在 72 状态上，zone_soft 的实际可实现 **DeployGate（1 对 H=10 独立流）** 每次请求净收益 **2.126**，高于 **Original Gate 1.446**（差 +0.680，95% CI [−0.076, 1.464]），但仍显著低于 **Oracle 3.260**（差距 1.134，约 35% 的 oracle 收益未实现）。DeployGate 在 zone_soft 上接受率 62.5%，接受样本负收益比例 22.2%，误收率 13.9%（FP/全部），误拒率 26.4%（FN/全部）。**更正口径**：同接受数量 k（k=45）的全局 top-k oracle 净收益为 **3.221**（无接受数量限制的 oracle 为 3.260，top-k ≤ 无限制；原报告 5.383 为错误派生口径），说明单对 H=10 反事实门控的主要损失来自**筛选噪声/误判**，而不是候选动作完全没有价值。
4. **H=10 vs H=20 配对随机流**：固定相同 seed/offset，H=20 的原始平均 ΔG 比 H=10 略高（zone_soft +0.647，95% CI [0.022, 1.227]；其他教师 +0.48 至 +0.66，CI 多跨 0），但重复随机流的估计方差更大（within-state stream SD：H=10 约 4.3–5.1，H=20 约 7.1–7.7）。用 H=20 做门控**没有提高**净收益：zone_soft 从 2.126 降到 1.982，random 从 2.526 降到 2.069，heuristic 从 2.213 到 2.134，sampled 从 2.195 到 1.793。H=20 的高方差抵消了均值略增，**不支持把 H=20 作为更优门控预算**。
5. **教师价值随学生成熟快速衰减**：ckpt ep100 时四类候选原始 ΔG 约 5.0–5.2（heuristic 5.22，random 4.96，zone 5.07，sampled 3.99）；ep200 降到 2.0–3.4；ep400 时 heuristic 0.067、random 0.444、zone 0.345、sampled −0.706。**中后期（ep400）任何候选教师的边际价值都接近 0，个别候选的 DeployGate 净收益为负**（heuristic −0.145，sampled −0.459）。这解释了 v80/v81 中教师蒸馏主要影响早期训练、后期纯 PPO 占主导的现象。
6. **T5 Real LLM 尚未评估（0 次真实 API 调用）**：未收到项目所有者对 72 状态真实调用的明确预算授权，因此没有启用 `qwen-flash-2025-07-28`。本轮无法回答“真实 LLM 是否优于规则教师”；任何把 mock 或规则回退结果当真实 LLM 输出的做法都被禁止。
7. **是否值得进入真实 LLM 完整训练**：**当前不值得直接启动长程训练**。现有证据先要回答“真实 LLM 在 72 状态上是否优于 heuristic/zone_soft”；在此之前应保持零 API 默认禁用，待所有者授权小预算（初始 72 calls，最坏含 1 次重试 144 calls，¥0.0567 / 最坏 ¥0.1134，约 $0.0166 / $0.0332）完成 72 状态真实教师质量测试，再决定是否进入 A / Rule-DG / LLM-DG 对照路线。

## 2. v81 修正复核（详见 `v81_corrections.md` 与 `v81_corrections/`）

- 已修正 `reports/v81_2026-12-18/README.md`、`stage1/actionhead_report.md`、`stage2/stage2_report.md`、`deploygate_eval/deploygate_stage4_report.md` 的相应数据；保留原始失败记录与预注册文件 `deploygate_eval/screen_criteria_prereg.json`、`screen_summary.json`。
- 修正值：二分类不一致率 **(51 FP + 76 FN)/288 = 44.10%**；严格符号不一致率 **114/288 = 39.58%**；Original Gate 净收益 1.233；in-sample oracle 2.944（上界）；诚实单对 DeployGate 留出净收益 1.911；oracle 相对诚实单对高估 +1.034（约 +54%）。
- 动作头归因：ep2000 固定另一动作头时，**UE 随机化下降 A 69.04 / FDecay 65.82 分（66–69 分）**，**连续动作随机化下降 A 28.15 / FDecay 26.82 分（27–28 分）**；原 v81 报告写反，已更正。
- ep500 DeployGate 物理与奖励分项、UE 局部梯度比已补算并写入 `deploygate_stage4_report.md`：DeployGate ep451–500 训练窗口 delay_reward −0.905、throughput_reward +1.243、security_reward +0.337；UE 梯度比 ep1–200 0.852、ep201–500 0.259（FDecay 0.834/0.299）。

## 3. 72 状态公平教师比较（T0–T4；T5 禁用）

- 状态：`reports/v81_2026-12-18/llm_prep/llm_selection72.csv` 与 `llm_states72.jsonl` 的 72 个预选开发状态（18 strata：2 arms × 3 train seeds × 3 ckpts ep100/200/400，每 stratum 4 条，固定 scene/gate_step）。
- 协议：所有候选生成器仅生成一个联合 4-UAV UID 动作；部署一致评估使用 3 对独立 CRN 轨迹（`840000+state_idx*131+r*7919`, offset `251+137*r+(state_idx%19)`, H=10），首步 UID 为候选项，连续头为学生 actor 在候选自身合法前缀下的确定性输出，后续为同一无教师学生 greedy 确定性策略。未门控原始质量与门控后净收益分开报告。
- 合法性：T0–T4 全部 **合法性率 1.0、内部 UID 冲突率 0.0**（所有候选均为合法、互不重复 UID）。

| 候选来源 | n | 原始平均 ΔG | 中位 ΔG | 状态级 P10 均值 | 最差状态均值 | 正收益状态率 | 正收益流率 | 与 greedy 代理一致率 | 精确联合一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T3 Heuristic | 72 | **2.571** | 1.944 | −0.728 | −11.592 | 68.1% | 63.4% | 0.240 | 4.2% |
| T2 Random legal | 72 | **2.484** | 1.540 | −1.386 | −6.728 | 66.7% | 64.4% | 0.038 | 0.0% |
| T4 Zone soft | 72 | **2.465** | 2.641 | −1.301 | −7.840 | 75.0% | 66.2% | 0.132 | 0.0% |
| T1 MAPPO sampled | 72 | 2.241 | 0.967 | −1.443 | −8.251 | 62.5% | 61.6% | 0.063 | 0.0% |
| T0 MAPPO greedy | 72 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0% | 0.0% | 1.000 | 100% |
| T5 Real LLM | — | **NOT RUN** | — | — | — | — | — | — | — |

配对差（按 state 配对，18 strata cluster bootstrap 4000 次）：

| 配对差 | 平均差 | 95% CI | 正值比例 |
|---|---:|---|---:|
| Zone soft − Heuristic | −0.106 | [−1.224, 0.793] | 44.4% |
| Zone soft − Random legal | −0.019 | [−0.813, 0.907] | 51.4% |
| Zone soft − MAPPO sampled | +0.224 | [−0.711, 1.068] | 47.2% |
| Heuristic − Random legal | +0.087 | [−1.000, 1.336] | 59.7% |
| Heuristic − MAPPO sampled | +0.330 | [−0.642, 1.271] | 45.8% |

- **解释**：T1–T4 的原始 ΔG 均显著高于 T0（配对差均约 −2.2 至 −2.6，T0 为严格零）；但 T1–T4 彼此差异很小且 CI 均跨 0，说明 72 状态上**“换一个不同 UID 动作”本身就能获得约 2.2–2.6 分的平均改善，zone_soft 的规则知识没有带来超出随机/启发式候选的额外增益**。不同候选的差异远小于同一候选跨状态的波动（state SD 约 4.6–5.3）。
- 物理变化（部署一致，teacher−student greedy，3 对均值）：所有候选平均提高吞吐（+0.98 至 +1.46 Mb）、降低 end backlog（−0.95 至 −1.42 Mb），deadline delay 略增（+0.011 至 +0.018 s），计算能耗增加（+31.7 至 +46.8 J），飞行能耗方向不一致（−8.9 至 +1.0 J）。zone_soft 的 ΔSSR 为 +0.041 M-suts/s，吞吐 +0.994 Mb，delay +0.0122 s，efly −4.71 J，ecomp +31.72 J，end backlog −0.958 Mb。**没有看到 zone_soft 造成明显物理约束退化，但这些变化也不是 zone_soft 独有。**

## 4. 实际门控与 Oracle 分离

门控协议：Original Gate 完全复现 v80/v81（采样首步、随机后续、seed `770000+state_idx*97` offset 0 H=10）；DeployGate 使用 1 对 H=10 独立部署一致流（seed `920000+state_idx*97`, offset `71+state_idx%13`）；独立复核始终使用 3 对部署一致流（与门控流不同 seed/offset），**复核结果不参与接受决策**。接受则使用复核均值，拒绝记 0，对全部 72 请求平均。Oracle 定义为 `max(复核均值, 0)`，是理想筛选参考（in-sample 上界）。

| 教师 | 接受率 Orig / DG / Oracle | 误收率 Orig / DG（FP/全部） | 误拒率 Orig / DG（FN/全部） | 接受样本负收益比例 Orig / DG | 净收益 Orig Gate | 净收益 DeployGate | 净收益 Oracle（无限制） | DG 与 Oracle 差距 | 同 k 全局 top-k Oracle 净收益（DG） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zone soft | 51.4% / 62.5% / 75.0% | 11.1% / 13.9% | 34.7% / 26.4% | 21.6% / 22.2% | 1.446 | **2.126** | 3.260 | 1.134 | 3.221（k=45） |
| Heuristic | 54.2% / 54.2% / 68.1% | 13.9% / 13.9% | 27.8% / 27.8% | 25.6% / 25.6% | 1.786 | 2.213 | 3.277 | 1.064 | 3.207（k=39） |
| Random legal | 37.5% / 61.1% / 66.7% | 9.7% / 15.3% | 38.9% / 20.8% | 25.9% / 25.0% | 1.689 | **2.526** | 3.324 | 0.799 | 3.286（k=44） |
| MAPPO sampled | 0.0% / 58.3% / 62.5% | 0.0% / 15.3% | 62.5% / 19.4% | — / 26.2% | 0.000 | 2.195 | 3.005 | 0.810 | 2.993（k=42） |
| MAPPO greedy | 31.9% / 0.0% / 0.0% | 31.9% / 0.0% | 0.0% / 0.0% | — / — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

- 关键观察：
  - **Original Gate 对 MAPPO greedy 仍接受了 31.9% 的请求**，但部署一致评估下该动作与学生 greedy 完全相同、真实 ΔG 严格为 0；这是原门控目标不一致的直接证据。
  - **DeployGate 点估计在四类候选上均优于 Original Gate**：zone_soft +0.680（95% CI [−0.076, 1.464]）、heuristic +0.427（[−0.395, 1.310]）、random +0.836（[0.209, 1.576]）、sampled +2.195（[1.114, 3.257]）；但 zone/heuristic 的 18-cluster 自助 CI 跨 0，不能宣称显著。
  - **DeployGate 仍未接近 Oracle**：zone_soft 2.126 vs oracle 3.260，差距 1.134（约 35%）；即便接受数量限制为相同 k=45，全局 top-k oracle 净收益为 3.221（≤ 无限制 3.260），说明单对 H=10 门控的接受决策噪声很大。原报告 5.383 为错误派生值（既非全局 top-k 也非条件均值），已在 `v82_live_2026-12-18/combined_all6/` 中按统一定义重算，历史原始 CSV 未覆盖。
  - 额外模拟成本：每次门控判断 1 对 H=10 共 20 环境步（72 请求 = 1,440 步）；Oracle 需 3 对独立复核 60 步/请求（72 请求 = 4,320 步）。DeployGate 与 Original Gate 的门控步数相同，没有增加预算。

## 5. H=10 vs H=20 配对随机流与重复随机流方差

- 配对方式：验证流使用与 H=10 完全相同的 `seed 840000+state_idx*131+r*7919` 与 offset，仅把 horizon 从 10 延长到 20；H=20 轨迹是同一随机流前缀的延长，因此均值差主要反映 horizon，而非更换随机流。重复随机流方差用同一状态 3 条独立流的 within-state SD 汇总。
- 原始平均 ΔG（H=10 → H=20）：zone_soft 2.465 → 3.112（差 +0.647，95% CI [0.022, 1.227]）；heuristic 2.571 → 3.234（+0.663，CI [−0.300, 1.615]）；random 2.484 → 2.968（+0.484，CI [−0.238, 1.211]）；sampled 2.241 → 2.906（+0.664，CI [−0.088, 1.418]）。
- 估计噪声：within-state stream **标准差（SD）**（H=10 / H=20）：zone_soft 4.897 / 7.222；heuristic 4.323 / 7.236；random 5.129 / 7.730；sampled 4.841 / 7.069。**H=20 的 SD 约增大 1.5 倍，对应方差约增大 2.1–2.2 倍**（不是“方差增大 1.5 倍”）。
- 门控净收益（同一 DeployGate 流延长到 H=20 再与 H=10 复核指标比较）：zone_soft 1.982 vs 2.126；heuristic 2.134 vs 2.213；random 2.069 vs 2.526；sampled 1.793 vs 2.195。**H=20 接受率略有变化（zone 66.7% vs 62.5%），但净收益全部下降**。结论：H=20 不是更好的门控预算；更长 horizon 增加均值也显著增加估计噪声，不能支持 v81 的“H=20 更敏感”作单一因果解释。

## 6. 训练阶段差异

| ckpt_ep | Heuristic | Random | Zone soft | MAPPO sampled | MAPPO greedy | 说明 |
|---:|---:|---:|---:|---:|---:|---|
| 100 | 5.221 | 4.963 | 5.072 | 3.990 | 0.000 | 早期学生弱，所有候选均高价值，教师知识不稀缺 |
| 200 | 2.425 | 2.045 | 1.978 | 3.440 | 0.000 | 价值快速下降 |
| 400 | 0.067 | 0.444 | 0.345 | −0.706 | 0.000 | 后期边际价值接近 0；教师差异远小于状态噪声 |

DeployGate 净收益在 ep400：heuristic −0.145、sampled −0.459、random +0.168、zone +0.256；在 ep100 约 4.2–5.3（heuristic 4.64、random 5.32、zone 4.73、sampled 4.17），ep200 约 1.39–2.87。**在早期高价值区，不同候选差距仍不大；在后期低价值区，门控噪声足以让净收益转负。** 这提醒后续训练中教师蒸馏应当主要作用于早期（与 FDecay ep500 后关闭教师一致），不应期待后期持续提供增益。

## 7. 真实 LLM 状态、可观测性与公平对照

- 状态：`teacher72/llm_status72.csv` 记录 72 状态全部为 `api_disabled_no_owner_authorization`，`api_enabled_in_budget=0`，`api_calls=0`。`llm_budget_v81.json` 保持 `enabled=false`；未设置 `V81_ENABLE_LLM_API=1`；未生成真实结果文件；`llm72_mock_results.jsonl` 仅为 parser/接口 mock（用 zone_soft UID 回显），**不当作真实 LLM 结果**。
- 可观测性审计：
  - `llm_observation`（`sea_env_LLM._build_llm_env_state`）包含 UAV 位置/电量/干扰信道、用户位置/区域/blocked/backlog/距离、`responsibility_zone_for_uav`、`jammer` 与 `eve` 位置。**没有**未来轨迹、真实反事实奖励、已有教师答案、oracle 标签或正式评估结果。
  - MAPPO/环境观测 `sea_env_noLLM._get_obs`（612–637 行）本身包含归一化的 UAV 位置/电量、UE 位置、全局任务队列 `task_list`、blocked、**jammer 与 Eve 位置**、jammer 功率；`get_jammer_state` 也包含同样字段。因此在本模拟器中，LLM 与 MAPPO 获得的是同一可观测状态类别（LLM 侧四舍五入到较粗精度），**不是相对 MAPPO 的额外信息上界**；属于 fair-information 对照。若未来“真实系统”假设 Eve/Jammer 位置或全局队列不可合法观测，则必须同时遮蔽 MAPPO 与 LLM 的相应输入，并单独报告额外信息上界对照。
- 预算与接口：`qwen-flash-2025-07-28`（阿里云百炼/DashScope，`V81_LLM_API_KEY` / `V81_LLM_BASE_URL`）；每状态 1 次联合四 UAV 请求，最多额外重试 1 次，总调用上限 144；最大 prompt 2050 / completion 320 tokens；预算上限初始 72 次 ¥0.0567（$0.0166），最坏 144 次 ¥0.1134（$0.0332）。该预算尚未被授权。
- 真实调用执行后的记录要求（已具备接口）：每条原始输出、解析 UID、合法性/冲突、token 用量、延迟、失败原因；`llm_ok=false`、解析失败和 fallback 需单独统计，fallback 动作不得计入真实 LLM 有效输出。真实付费调用前还需确认模型可用性、区域与实时计费。

## 8. 后续算法路线（准备，不自动启动）

- 本轮不启动新的真实 LLM 长程训练。若所有者授权并在 72 状态真实测试中看到 LLM 相对 heuristic 与 zone_soft 均积极且无物理退化，再准备：
  - **A**：原始 MAPPO。
  - **Rule-DG**：规则教师（zone_soft）+ DeployGate + 原有 one-hot 蒸馏。
  - **LLM-DG**：真实 LLM 教师 + 完全相同的 DeployGate、one-hot 蒸馏、训练预算与调用频率；只改变教师来源。
- 之后若需要，再考虑 **LLM-Pref**（反事实奖励加权联合动作相对偏好损失，替代 one-hot）与 **LLM-GB**（UE 局部梯度平衡）；不能同时修改教师类型、蒸馏损失与梯度机制后声称证明其中任一机制独立作用。所有辅助学习保持原始 PPO 真实 on-policy 轨迹、GAE、Critic 与 PPO ratio 正确。
- 真实 LLM 72 状态测试的启用条件（待所有者明确授权）：确认预算与调用上限 → 设置 `enabled=true` 且显式 `V81_ENABLE_LLM_API=1`（仅在授权后）→ 运行 `scripts/v81_run_llm72.py` → 将 `llm72_results.jsonl` 接入 v82 同协议评估（T5 与 T0–T4 同状态、同学生、同掩码、同随机流、同 3 对复核）。

## 9. 对四个最终问题的回答

1. **真实 LLM 是否比现有规则教师提供更好的候选动作？** **尚不能回答**：T5 真实调用的 0 次，无真实 LLM 数据。现有规则基准显示 zone_soft 并不优于 heuristic/random，因此不能假设 LLM 天然会更好；必须完成授权后的 72 状态真实测试。
2. **真实 LLM 的收益能否通过实际可实现门控在独立随机轨迹上复现？** **尚无真实 LLM 数据**。规则教师的证据是：DeployGate 相对于 Original Gate 有正的点估计改善（zone_soft 1.446→2.126），但单对 H=10 门控仍只实现 oracle 3.260 的一大部分而非全部（差 1.134），且 22.2% 接受样本在独立复核下为负。真实 LLM 必须经过同一独立复核协议检验。
3. **教师知识贡献能否与随机候选搜索贡献区分开？** 在 72 状态规则基准上**不能**：zone_soft 相对 random legal 的配对差 −0.019（CI [−0.813, 0.907]），相对 heuristic −0.106（CI [−1.224, 0.793]）；候选搜索本身（任意非 greedy 合法 UID）即带来约 2.2–2.6 分平均增益。未来需用相同 UID 候选集与相同门控的 LLM vs 规则对照才能区分真实 LLM 知识贡献。
4. **下一轮是否值得投入真实 LLM 辅助 MAPPO 完整训练？** **现在不值得直接投入长训**。应先以已准备的小预算（¥0.0567，最坏 ¥0.1134）完成 72 状态真实 LLM 教师质量测试；只有真实 LLM 通过独立复核门控且相对 heuristic/zone_soft 有稳定正增益、无明显物理退化，才进入 LLM-DG 与 Rule-DG 的对照训练。当前继续零 API、零长训等待授权。

## 10. 产物与复现

- 脚本：
  - `scripts/v82_audit_v81_corrections.py`（v81 修正复核）
  - `scripts/v82_teacher72_fair_compare.py`（72 状态 T0–T4 比较、门控/oracle、H10/H20 配对；`--workers 4` 可复现，每 stratum 缓存 `teacher72/cache/`）
  - `scripts/v82_analyze_teacher72.py`（cluster bootstrap、阶段汇总）
  - `scripts/plot_v82_teacher72.py`（英文科研图）
- 数据：`teacher72/cand_raw72.csv`、`gate72.csv`、`summary_raw_candidates.csv`、`summary_gates.csv`、`paired_candidate_diffs.csv`、`stats_summary.json/md`、`llm_status72.csv`、`summary_meta.json`、`summary_*_by_*.csv`。
- 图：`figures/fig1_raw_candidate_reward.png`、`fig2_positive_rate_distribution.png`、`fig3_paired_candidate_scatter.png`、`fig4_gate_oracle_comparison.png`、`fig5_teacher_quality_by_stage.png`、`fig6_physical_tradeoff.png`、`fig7_api_cost_latency.png`、`fig8_horizon_repeated_stream.png`。T5 相关图明确标记“not run / API disabled”，未伪造 LLM 数据。
- v81 修正：`v81_corrections.md`、`v81_corrections/v81_correction_metrics.json` 及五张物理/梯度 CSV；已同步更正 v81 README 与三份阶段报告。
- 实验日志：`experiment_log.md` §86（本轮）；v81 §85 保留并指向 v82 更正。
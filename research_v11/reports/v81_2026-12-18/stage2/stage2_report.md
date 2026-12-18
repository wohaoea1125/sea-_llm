# v81 第二阶段：288 状态部署一致教师质量审计

> **v82 更正说明（2026-12-18）**：已重新核对 51 FP / 76 FN / 288 的二分类不一致率为 44.10%，并与严格符号不一致率 39.58% 分开报告；明确 2.944 是同一组 3 对复核收益既选又算的 in-sample oracle 上界（存在事后选择偏差），诚实单对 DeployGate 留出净收益为 1.911；H=20（36 状态）同时改变 horizon 与随机流，属混杂对照。原审计记录与预注册规则均保留。详见 `reports/v82_2026-12-18/v81_corrections.md`。

## 1. 协议与可复现性

- 状态网格：`arm(A/FDecay) × train_seed(0/1/2) × ckpt_ep(100/200/400) × scene 93001..93008 × gate_step(1/41)` = **288 状态**；每个状态评估 5 个教师候选（zone_soft、simple heuristic、random legal、mappo_sampled、mappo_greedy）= **1440 行**。
- 状态轨迹：学生 greedy 确定性（UE argmax + continuous deterministic）+ 冻结 v53 ep800 DDQN 推进至 gate step；保存完整 obs、obs_hash、env_rng_state、完整 env_state、几何/能量场、学生 greedy/sample 前缀与候选首步动作，可重放（`stage2_states.jsonl`，288 行；`stage2_teacher_raw.csv`，1440 行）。
- 原门控协议（复现 v77–v80）：首步教师复制学生 on-policy sampled 动作并仅替换 UE UID，连续头沿用学生采样值；后续分支学生 stochastic 采样；CRN。
- 部署一致协议：首步学生用 greedy 联合 UID + 确定性连续头；教师用联合 UID + 学生 actor 在教师自身合法前缀下的确定性连续头；后续双方均使用同一无教师学生 greedy 确定性策略；CRN。
- 流分离：门控主评估流与 3 对独立复核流使用不同 seed/offset；H=10（主）并预锁 36 个状态做 H=20 独立复核；所有 5 个候选的合法性/冲突率均为 1.0 / 0.0（合法 UID、无内部重复）。

## 2. 总体结果（288 状态，逐状态均值，描述性；不作跨 seed 独立重复推断）

| teacher | 原门控接受率 | 接受且 ΔG_deploy>0 | 接受但 ΔG_deploy≤0 | 拒绝但 ΔG_deploy>0 | 平均 ΔG_deploy | 原门控净收益（拒绝=0） | DeployGate 净收益（3对复核 oracle） | 接受样本 P10 / min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zone_soft | 0.583 | 0.406 | **0.177** | **0.264** | 2.078 | 1.233 | 2.944 | −2.914 / −7.959 |
| heuristic | 0.653 | 0.493 | 0.160 | 0.229 | 3.120 | 2.243 | 3.741 | −2.557 / −7.211 |
| random_legal | 0.427 | 0.285 | 0.142 | 0.340 | 1.941 | 1.137 | 3.000 | −3.205 / −9.282 |
| mappo_sampled | 0.000 | 0.000 | 0.000 | 0.639 | 2.272 | 0.000 | 3.106 | — |
| mappo_greedy | 0.434 | 0.000 | 0.434 | 0.000 | 0.000 | 0.000 | 0.000 | — |

- zone_soft：原门控接受 168/288（TP 117 + FP 51），拒绝 120/288（FN 76 + TN 44）；**二分类决策不一致率 = (51+76)/288 = 127/288 = 44.10%**（正确率 55.90%）。被接受样本中 **51/168（30.4%）** 在独立部署一致 greedy 复核下 ΔG≤0；被拒样本中 **76/120（63.3%）** ΔG>0（占全部 26.4%）。**严格符号不一致率**（原门控独立复核均值 `orig_verify_mean` 与部署复核均值 `deploy_delta_greedy_mean` 符号翻转，288 个状态均非零）= 114/288 = **39.58%**；两个指标分母相同但比较对象不同，不可混用。接受样本负收益尾部：P10 = −2.914，min = −7.959；接受样本中 22.0% 的 ΔG < −1，3.6% < −5。
- 每次请求净收益（拒绝按 0）的定义与数值：
  - **Original Gate 实际净收益** = mean(gate_orig_bit × deploy_delta_greedy_mean) = **1.233**（门控流与 3 对部署复核流独立，无偏）。
  - **DeployGate oracle（v81 原 2.944）= in-sample 上界** = mean(max(deploy_delta_greedy_mean, 0))；它用同一 3 对复核均值既选接受又算净收益，存在事后选择偏差（赢家诅咒），不能作为可实现门控收益。
  - **实际可实现单对 DeployGate 留出净收益** = **1.911**（3 折：任取 1 对复核做 gate，另 2 对独立流均值评估，折均 1.890/1.848/1.993；接受率 0.594/0.656/0.604）。oracle 比诚实单对高估 +1.034（约 +54%）；诚实单对相对原门控提升 +0.677/请求（1.55×）。
- 物理量（部署一致，teacher−student greedy 分支）：zone_soft 平均 ΔSSR −0.008 MS/s、Δ吞吐 +1.164 Mb、Δ飞行能耗 +4.38 J、Δ计算能耗 +38.8 J、Δdelay +0.0136 s、Δend backlog −1.15 Mb；即净收益主要不是来自 SSR 或低时延，反而平均略增时延、略降终端积压/SSR。
- H=20 预锁子集（**36 状态**）：H=10 3 对均值 2.726（正收益率 0.778）vs H=20 单独立流均值 0.987（正收益率 0.500）、符号一致率 61.1%、Pearson r=0.278、H20−H10 均值 −1.739（SD 8.343）。**该对照同时改变预测范围（H=10→20）与随机流（3 对均值→单条独立流），不能解释为纯 horizon 因果效应**；v82 用匹配随机流的 H=10/H=20 对分离。

## 3. 分训练 seed（zone_soft）

| train_seed | n | 原门控接受率 | 接受但 ΔG≤0 | 拒绝但 ΔG>0 | 原门控净收益 | 诚实单对 DeployGate | in-sample oracle | 差（诚实−原） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 0.667 | 0.198 | 0.167 | 1.607 | 1.748 | 2.843 | +0.141 |
| 1 | 96 | 0.573 | 0.167 | 0.302 | 1.035 | 2.220 | 3.185 | +1.185 |
| 2 | 96 | 0.510 | 0.167 | 0.323 | 1.058 | 1.764 | 2.805 | +0.706 |

3/3 训练 seed 的诚实单对 DeployGate 净收益都高于原门控（方向一致 3/3 ≥ 2/3）；原表 2.843/3.185/2.805 为 in-sample oracle 上界。每个 seed 都约 17–20% 状态被原门控接受但部署复核非正，说明不一致不是 seed 特例。

## 4. 预注册条件与自动决策

- 条件 1：原门控存在训练/部署不一致 → `p_acc_nonpos ≥ 0.05` 或 `sign_mismatch_rate > 0.10`。实际 0.177 / 0.396，**满足**。
- 条件 2：独立复核支持部署一致门控净收益更高，且至少 2/3 训练 seed 方向一致 → 3/3 满足，**满足**。
- 决策：`deploygate_supported_for_training = true`（写入 `stage2_deploygate_decision.json`）。
- 因此按用户指令自动实现并启动 **DeployGate seed0/1/2 从零训练至 ep500**（配置见 `runs/v81_DeployGate_seed{0,1,2}/v81_config.json`；完整状态 ckpt 存于各 run `ckpt/`）。

## 5. 关键解释与限制

- 原门控的问题是 **目标不一致**：它比较的是学生当时 on-policy sampled 动作的随机续演收益，而不是部署时的 greedy 确定性策略。因此在 18% 状态误收、26% 状态误拒。
- 但不能把离线 oracle 的 2.944 直接等同于 DeployGate 训练收益：训练时只做 **1 对** CRN、H=10 的门控模拟（预算不增加），单次 ΔG 噪声大（独立复核 3 对均值标准差平均 4.63/√3 个数量级），且 H=20 符号一致率仅 0.611；DeployGate 训练能否在有限预算下把筛选优势转成 greedy 学习效率，需要 ep500 工程筛选和后续严格续训来检验。
- heuristic/random 的 deploy ΔG 总体均值更高（3.12/1.94）并不等于更好的稳定教师：它们的原门控误收率仍约 14–16%、误拒率更高（23–34%），且无 seed 一致性结构；这提示“更强教师规则”不是唯一变量，门控对齐本身独立重要。

## 6. 产物

- `stage2_states.jsonl`、`stage2_teacher_raw.csv`、`cache/*.json`（18 个分任务缓存）
- `stage2_summary_overall.csv`、`stage2_summary_by_seed.csv`、`stage2_summary_by_stage.csv`
- `stage2_deploygate_decision.json`
- `figures/fig_s2_gate_vs_deploy_benefit.png`、`fig_s2_teacher_quality_overview.png`、`fig_s2_seed_consistency.png`、`fig_s2_teacher_physical_effects.png`、`fig_s2_h20_consistency.png`
# v80 — Multi-seed Validation of Annealed Teacher Distillation（2026-12-17）

## 0. 结论先行（按预注册判据）

- **v80 按从零训练协议完成 3 个独立训练种子（0/1/2）× 两臂（A / FDecay）× 2000 集 × 80 步。**
- **主判据（ep2000、teacher-removed、greedy、main 48 配对场景）**：
  - A：**275.31 ± 9.30**（mean ± SD across training seeds）
  - FDecay：**270.05 ± 8.34**
  - 同一训练 seed 配对差 FDecay − A：`+5.82, +1.54, −23.12`，均值 **−5.25**，SD 15.62，跨 seed 95% CI **[-44.06, +33.55]**，2/3 seed 为正。
- **独立 confirm 48 新场景**（99501–99548，预先锁定）：A **270.02 ± 13.73**，FDecay **267.38 ± 7.79**；配对差 `+9.66, +9.88, −27.45`，均值 **−2.64**，SD 21.49，95% CI **[-56.02, +50.75]**，2/3 seed 为正。
- **结论：FDecay 没有在从零多种子中复现 v79 的 +20 分增益，平均主判据反而低于 A；seed2 在两套场景均明显更差。** 虽然 2/3 种子为正，但平均增益为负、跨 seed 方差大，未达到“平均增益稳定为正”和“约 5%”的工程筛选线；按预注册成功判据，**不能宣称 FDecay 是稳定有效的方法，也不应直接进入 LLMDecay 算法实验**。
- 次口径同样不支持 FDecay：main/confirm 的 stochastic 与 mixed 在校验的每个训练 seed 上均为负差（0/3 seed 为正）：
  - main stochastic：A 181.36 vs F 172.64，配对差 **−8.72**（95% CI [-25.76, +8.32]）
  - confirm stochastic：A 181.09 vs F 173.98，差 **−7.11**（[-21.32, +7.10]）
  - main mixed：A 214.18 vs F 204.09，差 **−10.09**（[-30.81, +10.63]）
  - confirm mixed：A 206.04 vs F 202.37，差 **−3.66**（[-7.96, +0.63]）
- **样本效率/成本两面性**：在线训练奖励早期 FDecay 明显更快（online AUC ep1–500：−11.82 vs A −36.60），但固定 greedy 评估 AUC 反而大幅落后（全 11 检查点梯形 AUC：F 162.60 vs A 204.89），且 total simulation steps 比 A 多 12.48%（179,960 vs 160,000）、墙钟 69.5 vs 62.3 min（约 +11.6%）。因此不能把 FDecay 当作“部署学习效率更高”的候选保留。
- **物理/SSR**：main ep2000 greedy SSR A 1.322 vs F 1.318（配对差 −0.004，CI [-0.306, +0.298]），confirm 也仅 +0.038 且 CI 跨 0；没有可靠的 SSR 提升。FDecay 一致缩短 UAV–UE 距离（main −25.2 m，3/3 seed；confirm −23.0 m）、数值上降低飞行/计算能耗并略增 jammer loss dB，但吞吐、SINR_b、secrecy rate、任务完成率基本不变；deadline delay 一致变差（main +0.030 s，3/3 seed）。用户级 SSR 均值相同但 p10 更低、用户间标准差更高；Jain 公平性略低、P95 等待略高。**v79 的 SSR 优势未复现，谈不上来自可靠保密链路提升。**
- **教师质量零 API 审计**：zone_soft 规则教师在固定 18 状态上合法率/无 UID 冲突均 1.0，正收益比例 0.667、平均反事实 ΔG +2.48，优于启发式（0.333 / +0.90）和随机合法 UID（0.500 / −0.41）；但后期正收益比例降到 0.50，说明规则教师质量本身也随状态分布漂移。真实 LLM 接口、提示词、JSON schema 与预算已准备，**本轮 0 次付费调用**。

---

## 1. v79 前置修正与定义核对（已完成，详见 v79 README §8）

产物：`reports/v79_2026-12-16/corrections_v80/` 与 `reports/v79_2026-12-16/README.md` §8。

- **固定评估 AUC 修正**：按真实 episode 间隔做梯形积分，不再只看 10 个检查点算术平均；算术平均单独报告。
  - main greedy 梯形 AUC：A 259.60 / F 206.30 / FOff 236.17 / FDecay 246.16 / D 183.70 / C 185.31
  - confirm greedy 梯形 AUC：A 232.73 / F 184.76 / FOff 212.92 / FDecay 224.07 / D 170.07 / C 172.16
- **完整历史成本**：包含前 200 集共享前缀（v79 F/FOff/FDecay/C 前缀有旧教师调用/反事实模拟记录）。
  - v79 全历史额外反事实 sim steps：F +80,000（+50.0%，总 240k，墙钟 129.96 min）、C +80,000、FDecay +19,960（+12.48%，总 179,960，墙钟 106.46 min）、FOff +8,000（+5.0%）、D 0；A 前缀缺少旧 `selective_diag` 墙钟记录。
  - 教师先验调用/门控联合评估：F 4000/4000、FDecay 998/998、FOff 400/400、C 4000/4000、D 4000/4000（A 前缀旧代码 400 次教师调用，续训 0）。
- **阈值交互步数拆分**：真实 episode 交互步与含反事实总模拟步分别统计（见 v80 表，v79 表在 `corrections_v80/threshold_steps_full_history.csv`）。
- **后期统计**：v79 late greedy main A late mean 278.45 ± 6.71、峰值 291.87@ep1250、final 270.76（后期下降 −21.1）；FDecay late mean 291.76 ± 1.38、峰值 293.35@ep1750、final 291.08；confirm late A 274.43 vs FDecay 290.53。FDecay 的 ep2000 优势确实部分来自 A 的后期回落，需用多 seed 复核（本轮 v80 显示 with from-scratch 后并不稳定）。
- **日志定义核对**：
  - `grad_diag_long.csv` 的 `entropy_pre/post` 是 masked UE 自然熵（nats），未归一化；平均 log 合法数 3.15586。
  - `gn_sel` **已经乘 beta**；`kl_pre_post` 是 whole-actor KL，不是分动作头 KL（日志字段限制）。
  - `entropy_anneal_apply=False`，熵系数常数 0.01/0.005；LR cosine T_max=2000（ep200 时 lr_actor≈2.999e-4，并未衰减到 0）。
  - 蒸馏梯度 100% 落在 `ue_enc`/attention 参数；v79 F 局部蒸馏/PPO 比 0.57→0.46、local cosine −0.08~−0.09；C/D 1.1–1.3、cosine −0.17~−0.21。
  - 结论：v79 各臂物理奖励贡献记录在 `reward_components_by_window.csv`；本轮不将不同阶段/不同评估场景/不同种子的结果当作独立训练重复。

---

## 2. v80 实验协议与可复现性

### 2.1 训练协议（完全从零）

| 项目 | 设置 |
|---|---|
| 训练臂 | A：原始 MAPPO，全程无教师；FDecay：ep1–200 gated one-hot distillation β=0.1；ep201–499 β 线性衰减；ep500 起 β=0、实际关闭教师生成/BC/反事实模拟；ep500–2000 纯 PPO |
| 训练 seeds | **0, 1, 2**（3 个独立训练种子；原计划建议 0–4，本轮先完成 0–2，所有统计以训练 seed 为主重复单位） |
| 初始模型 | 从 ep1 开始，**不使用旧 checkpoint**、不做 weight-only warm start、不重置优化器冒充完整训练 |
| 环境/物理 | v53 奖励与物理模型不变；每集 80 步；总 2000 集；冻结 v53 ep800 DDQN；不同时训练 Jammer |
| 网络/PPO | 原始 MAPPO 网络、PPO 超参、更新间隔、LR 调度器（T_max=2000）各组一致；`reward_scaling=True`；`rollout_episodes=10` |
| 教师 | `zone_soft` 规则教师；`alpha_prior=0`；反事实 H=10、delta=0、每 40 步一次；teacher refresh 40；原合法动作 mask |
| 诊断 | 每 PPO update 记录 `grad_diag_long.csv`；active 阶段记录 `selective_diag_*.csv`；每 100 集保存 full-state ckpt，指定里程碑 100/200/300/400/500/750/1000/1250/1500/1750/2000 全齐（每 run 23 个 ckpt） |

### 2.2 可复现性核对

- Smoke：A/FDecay ep1–10 online reward 完全一致；β 边界测试 ep1/100/200=0.1、ep201=0.0996667、ep350=0.05、ep499=0.0003333、ep≥500=0，且 ep≥500 `sel_mode inactive`、`env.skip_llm_calls=True`。
- **FDecay seed0 ep1–200 online reward 与 v78-F seed0 最大差 = 0.0**，确认前 200 集参数/路径与 v78-F 逐位一致。
- 训练日志核对：6 个 run 均 2000 行完整、`uav_episode_reward` 无 NaN；仅 `jammer_*_hist` 可选列因冻结 Jammer 为 NaN（预期）；每个 run 23 个 ckpt。训练进程均 `rc=0`、`[END] training completed`：A seed0/1/2 用时 60.1/62.8/63.9 min；FDecay seed0/1/2 用时 67.0/70.7/70.8 min。
- 所有评估与汇总均使用原始 `raw_eval_*.csv` 重算汇总，保留完整原始行。

### 2.3 固定评估协议与预注册

- 主判据预先固定：**ep2000 teacher-removed greedy reward**（main 48 配对场景，评估种子 98001–98048）；禁止根据有利结果更改。
- 预锁定 confirm 场景：**48 个新场景，评估种子 99501–99548**，未参与选模/调参。
- 评估模式：greedy + continuous deterministic（主）；UE stochastic + continuous stochastic；UE stochastic + continuous deterministic（mixed）。
- 因 CPU 吞吐限制的**非主模式**成本修订（主判据不变）：main greedy 全 11 检查点、confirm greedy ep1500/1750/2000；main stochastic/mixed 检查点 [500,1000,1500,2000]，confirm stochastic/mixed 仅 ep2000。修订文件 `stage_eval/eval_protocol_amendment_cost.json`。
- 指标定义：后期指标 = ep1500/1750/2000 检查点 greedy reward 平均；部署学习效率 AUC = 主 main greedy 11 检查点按真实 episode 间隔梯形积分（并另报算术平均）；confirm greedy 仅 3 点，其 AUC 为 1500–2000 区间描述值，不能和 11 点 AUC 直接比较；confirm stochastic/mixed 单点无 AUC。

---

## 3. 训练结果（多种子）

### 3.1 在线训练汇总（每 seed 一值，mean ± SD across seeds）

| 指标 | A | FDecay |
|---|---:|---:|
| online AUC ep1–200 | −94.67 ± 5.41 | −87.07 ± 8.71 |
| online AUC ep1–500 | −36.60 ± 2.73 | **−11.82 ± 1.94** |
| online AUC ep1–1000 | 44.32 ± 6.57 | **59.99 ± 3.19** |
| online AUC ep1–2000 | 108.23 ± 3.35 | 112.76 ± 1.21 |
| online AUC ep201–2000 | 130.78 ± 4.28 | 134.95 ± 2.25 |
| 末 100 集 reward | **175.53 ± 2.63** | 173.16 ± 9.07 |
| 末 200 集 reward | **175.73 ± 1.56** | 170.39 ± 9.02 |
| 末 100 集 SSR | 1.402 ± 0.020 | 1.428 ± 0.114 |
| 末 100 集 deadline delay | 0.621 ± 0.018 | 0.640 ± 0.025 |
| 末 100 集 flight energy (J) | 18,375 ± 7,030 | 16,334 ± 5,401 |
| 墙钟训练时间 (min) | 62.27 ± 1.96 | 69.50 ± 2.17 |
| 额外反事实 sim steps | 0 | 19,960 |
| 总模拟步数（真实 160,000 步） | 160,000 | 179,960（+12.48%） |
| 教师先验调用 / gate 联合评估 | 0 / 0 | 998 / 998 |

逐 seed 末 100 集在线 reward：A 174.31 / 173.72 / 178.54；FDecay 169.27 / 183.53 / 166.68。**FDecay 仅 seed1 在线末段更高，seed0/2 更低；最终在线奖励并未整体提升。** 在线 AUC 早中期提升主要来自教师活跃期（ep1–500），不转化为最终策略质量。

### 3.2 持续达到奖励门槛：真实交互步 vs 总模拟步

定义：首次 episode e 满足 trailing 10 集均值 ≥ th 且随后 10 集均值 ≥ th；总模拟步 = 80×e + 当时累计反事实 sim steps。

| 门槛 | A 首次 ep（real steps / total steps） | FDecay 首次 ep（real steps / total steps） |
|---|---|---|
| −50 | 253.3 ± 12.1（20,267 / 20,267） | **179.7 ± 40.3**（14,373 / **21,560**） |
| 0 | 328.3 ± 17.6（26,267 / 26,267） | **271.0 ± 12.1**（21,680 / **32,520**） |
| +50 | 417.0 ± 20.7（33,360 / 33,360） | **345.3 ± 27.7**（27,627 / **41,440**） |

结论：仅按真实交互 episode 数 FDecay 更早跨门槛（约 −29% episodes）；但计入反事实模拟后，**总环境模拟步在三个门槛都更高**（+6.4% / +23.8% / +24.2%），不能宣称总模拟样本效率更高。

---

## 4. 固定场景评估结果

### 4.1 主判据：ep2000 greedy（main / confirm）

| seedset | A mean ± SD | FDecay mean ± SD | 配对差 F−A（每 seed） | 均值 [95% CI] | 正 seed |
|---|---:|---:|---|---:|---:|
| main 48 | 275.31 ± 9.30 | 270.05 ± 8.34 | +5.82 / +1.54 / −23.12 | **−5.25 [−44.06, +33.55]** | 2/3 |
| confirm 48 | 270.02 ± 13.73 | 267.38 ± 7.79 | +9.66 / +9.88 / −27.45 | **−2.64 [−56.02, +50.75]** | 2/3 |

**解释**：seed0 和 seed1 在 confirm 上均有约 +9.7~+9.9 的正差，但 main 上仅 +5.8/+1.5；seed2 两套场景分别 −23.1/−27.5，主导使平均变为负。v79 的 +20.32/+20.79 无法在 from-scratch 3 seeds 复现；不能只报 seed0/1。

### 4.2 固定 greedy 轨迹（main 48，跨 3 seed 均值）

| ckpt | A reward | FDecay reward | A SSR | FDecay SSR |
|---:|---:|---:|---:|---:|
| 100 | −629.6 | −1016.9 | 1.885 | 2.024 |
| 200 | −272.5 | −424.1 | 1.755 | 1.832 |
| 300 | 133.5 | −23.7 | 1.615 | 1.655 |
| 400 | 193.3 | 113.4 | 1.518 | 1.584 |
| 500 | 243.7 | 171.4 | 1.425 | 1.556 |
| 750 | 266.1 | 247.3 | 1.395 | 1.524 |
| 1000 | 271.6 | 256.4 | 1.380 | 1.365 |
| 1250 | 276.8 | 264.3 | 1.407 | 1.302 |
| 1500 | 269.0 | 274.3 | 1.307 | 1.317 |
| 1750 | 269.7 | 275.6 | 1.316 | 1.388 |
| 2000 | **275.3** | **270.1** | 1.322 | 1.318 |

FDecay 仅在 ep1500/1750 的跨 seed 均值略高于 A（+5.3/+5.9），但在 ep2000 反转（−5.25）；早期 100–1250 全部低于 A。confirm 均值也呈相同形状：A 1500/1750/2000 = 261.91/265.41/270.02，FDecay = 270.61/271.50/267.38。

### 4.3 后期稳定性能（ep1500/1750/2000 平均）

- main：A 271.32 ± 4.28，FDecay 273.29 ± 9.05；逐 seed 配对 F−A：`+9.33, +10.01, −13.41`，均值 **+1.98**，SD 13.33。
- confirm：A 265.78 ± 3.47，FDecay 269.83 ± 7.23；逐 seed 配对：`+6.78, +12.93, −7.55`，均值 **+4.05**，SD 10.51。
- 后期均值略正但同样由 seed0/1 驱动、seed2 为负；跨 seed 波动大于均值。

### 4.4 学习效率 AUC（独立 seed 统计）

| seedset / mode | 臂 | 梯形 AUC (mean ± SD) | 算术平均 | 备注 |
|---|---|---:|---:|---|
| main greedy 11 ckpt | A | **204.89 ± 17.98** | **117.90** | early100–500 −34.63；mid100–1000 130.09；late1000–2000 272.21 |
| main greedy 11 ckpt | FDecay | 162.60 ± 6.04 | 37.09 | early −189.30；mid 43.99；late 269.35 |
| confirm greedy 3 ckpt | A | 265.69 ± 1.85 | 265.78 | 仅 1500–2000 |
| confirm greedy 3 ckpt | FDecay | 270.25 ± 8.03 | 269.83 | 仅 1500–2000 |
| main stochastic 4 ckpt | A / F | 152.63 ± 4.69 / 151.24 ± 2.76 | 147.54 / 147.23 | ep2000 差距见 §4.1 |
| main mixed 4 ckpt | A / F | 190.30 ± 5.19 / 188.32 ± 4.22 | 186.28 / 184.01 | ep2000 差距见 §4.1 |
| confirm stochastic ep2000 only | A / F | NaN（单点无 AUC） | 181.09 / 173.98 | — |
| confirm mixed ep2000 only | A / F | NaN（单点无 AUC） | 206.04 / 202.37 | — |

逐 seed main greedy AUC：A `217.33 / 184.27 / 213.07`；FDecay `167.50 / 155.85 / 164.44`。**每个 seed 的固定 greedy AUC 都低于 A**，且差值主要来自 ep100–500 教师期固定 greedy 表现滞后；虽然在线 reward early AUC 更高，部署确定性策略没有更早学到好策略。

### 4.5 次口径 stochastic / mixed（ep2000）

| | main A | main FDecay | main 配对 F−A | confirm A | confirm FDecay | confirm 配对 F−A |
|---|---:|---:|---:|---:|---:|---:|
| stochastic | 181.36 ± 1.59 | 172.64 ± 8.32 | **−8.72 [−25.76, 8.32]，0/3** | 181.09 ± 3.23 | 173.98 ± 2.97 | **−7.11 [−21.32, 7.10]，0/3** |
| mixed | 214.18 ± 8.20 | 204.09 ± 0.14 | **−10.09 [−30.81, 10.63]，0/3** | 206.04 ± 4.01 | 202.37 ± 3.57 | **−3.66 [−7.96, 0.63]，0/3** |

FDecay 在 stochastic/mixed 全部 3 个 seed 上均低于 A，v79 中 FDecay 的 sampled 口径优势未复现。

---

## 5. 物理指标、SSR 来源、公平性与用户级指标（ep2000 greedy）

### 5.1 main / confirm 配对 F−A 关键物理量（mean diff，95% CI，正 seed 数）

| 指标 | main 48 | confirm 48 |
|---|---:|---:|
| reward | −5.25 [−44.06, 33.55]，2/3 | −2.64 [−56.02, 50.75]，2/3 |
| SSR | −0.004 [−0.306, 0.298]，2/3 | +0.038 [−0.243, 0.318]，2/3 |
| throughput | +0.064 [−2.47, 2.60]，1/3 | −0.040 [−2.68, 2.60]，2/3 |
| deadline delay (s) | **+0.030 [+0.003, +0.058]，3/3（变差）** | +0.033 [−0.009, +0.074]，3/3（变差） |
| sojourn (s) | +0.019 [−0.352, 0.390]，1/3 | +0.023 [−0.404, 0.450]，1/3 |
| completion | +0.0003 [−0.0056, 0.0063]，2/3 | −0.0000 [−0.0076, 0.0076]，2/3 |
| flight energy (J) | −876 [−13,118, +11,367]，1/3 | −425 [−12,883, +12,034]，2/3 |
| compute energy (J) | **−601 [−1,133, −69]，0/3** | −651 [−1,335, +33]，0/3 |
| Jain fairness | −0.005 [−0.032, 0.021]，1/3 | −0.006 [−0.039, 0.027]，1/3 |
| P95 user wait (slots) | +0.057 [−1.13, +1.24]，1/3 | +0.064 [−1.42, +1.54]，1/3 |
| mean user wait (slots) | −0.001 [−0.012, +0.010]，2/3 | −0.001 [−0.017, +0.015]，2/3 |
| max unserved steps | +0.222 [−2.43, +2.88]，1/3 | +0.132 [−3.02, +3.28]，1/3 |
| user-level mean SSR | +0.002 [−0.055, +0.058]，2/3 | +0.016 [−0.045, +0.078]，2/3 |
| user-level SSR p10 | −0.003 [−0.015, +0.009]，1/3 | −0.001 [−0.010, +0.008]，2/3 |
| user-level SSR std | +0.037 [−0.024, +0.097]，3/3 | +0.043 [−0.008, +0.094]，3/3 |
| UAV–UE distance (m) | **−25.17 [−32.77, −17.58]，0/3** | **−22.99 [−29.81, −16.17]，0/3** |
| UAV–jammer distance (m) | −28.88 [−62.31, +4.54]，0/3 | **−21.46 [−42.69, −0.23]，0/3** |
| SINR_b (dB) | +0.20 [−1.60, +2.00]，2/3 | +0.13 [−1.46, +1.72]，2/3 |
| jammer loss (dB) | +0.34 [−0.04, +0.73]，3/3 | +0.23 [−0.23, +0.68]，3/3 |
| secrecy rate (bps) | −0.14e6 [−3.00e6, +2.73e6]，1/3 | −0.62e6 [−3.81e6, +2.58e6]，1/3 |
| UAV path length (m) | −0.9 [−119, +117]，1/3 | +2.4 [−117, +122]，2/3 |
| policy normalized entropy | −0.006 [−0.062, +0.050]，2/3 | −0.005 [−0.062, +0.051]，2/3 |
| top1 prob / margin | +0.006 / +0.003 | +0.006 / +0.003 |

**SSR 归因**：v80 没有 SSR 的稳定提升。FDecay 策略的几何变化最一致：**更靠近 UE（约少 23–25 m）且更靠近 jammer（约少 21–29 m）**，造成 jammer loss 略增、SINR_b/吞吐/secrecy rate 基本不变；同时计算能耗一致更低（−5.0% main）、飞行能耗均值更低但跨 seed 方差大；deadline delay 一致增加约 5%。结合用户级指标（均值同、p10 更低、std 更高、Jain 略降），没有“保密链路增强或用户调度公平改善”的证据；若硬说奖励/SSR 的任何小差异，主要来自几何距离与能耗变化，而非可靠 SSR 增益。

---

## 6. 训练诊断：UE 梯度、教师 gate 与 beta

- 实际 β 调度符合协议：A 全程 0；FDecay ep1–200=0.1，ep201–499 线性下降，ep500 起 `gn_sel=0`、beta=0，后续 ckpt 都是纯 PPO 状态。
- FDecay 蒸馏梯度全部落在 UE attention 参数（`gn_sel_cont_head=gn_sel_base=0` 同样适用于 v53 结构）；每 PPO update 的 UE 局部蒸馏/PPO 梯度范数比：ep1–200 均值 **0.834**（跨 3 seed 0.83 左右），ep201–500 均值 **0.299**；local cosine 在该定义下近 0（≈−0.0004 / +0.0003），整体 cosine 更低是因为 PPO 总梯度主要在连续头；ep≥500 后 `gn_sel=0` 完全交还 PPO。
- 教师 gate：每个 seed 共 gate 联合评估 **998 次**（ep1–200 每集 2 次=400；ep201–500 每集 2 次=598；总计 998），接受率 ep1–200 **0.653**、ep201–500 **0.559**（总接受 1786/2994 跨 3 seed 合并约 0.597）；教师候选与学生动作 agreement 仅约 0.047/0.063（one-hot 蒸馏目标与当前 argmax 差异大）。
- 额外反事实 sim steps：每 seed 19,960（前缀 ep1–200 = 8,000，衰减期 ep201–500 = 11,960），与设计一致；v80 FDecay 前 200 集与 v78-F 数值逐位一致说明实现无漂移。
- **限制**：`kl_pre_post` 仍是 whole-actor KL（日志不支持分头 KL 分解）；未修改 v53 奖励/物理；奖励分项贡献已在 v79 `reward_components_by_window.csv` 记录，本轮网络/奖励未变故不重复改变奖励定义。

---

## 7. 零 API 教师质量审计与真实 LLM 接口/预算准备

### 7.1 固定测试集与结果（`reports/v80_2026-12-17/teacher_audit/`）

- 固定状态：v79_FDecay ckpt ep200/1000/2000 × scenes 96001–96003 × gate steps 1/41 = 18 个状态；frozen v53 DDQN，H=10，3 条共同随机数反事实轨迹；完全零 API。

| 教师 | 合法率 | UID 冲突率 | 学生一致率 | 正收益率 | ΔG_disc mean / median | 复现符号一致率 | ΔSSR / Δthroughput / ΔEfly / Δbacklog | 延迟 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **zone_soft 规则** | 1.0 | 0.0 | 0.3056 | **0.6667** | **+2.479 / +1.198** | 0.611 | +168.3k / +728.3k / −11.42 / −0.761 | 0.457 ms |
| 简单启发式 | 1.0 | 0.0 | 0.5000 | 0.3333 | +0.901 / 0 | 0.583 | −62.7k / +639.4k / −0.857 / −0.601 | 0.053 ms |
| 随机合法 UID | 1.0 | 0.0 | 0.0417 | 0.5000 | −0.407 / +0.021 | 0.667 | +96.1k / +349.9k / +5.637 / −0.397 | 0.094 ms |

- 分阶段 zone_soft：early positive 1.0 / mean ΔG +5.52；mid 0.5 / +0.44；late 0.5 / +1.47。启发式 early 0.833/+4.26 → late 0.167/−0.01；随机 legal 无稳定正收益。说明 zone_soft 在这些固定状态上优于启发式/随机，但**后期正收益率降到 50%**，不是全程强教师；18 状态样本小，只作零 API 基线。
- 解释：zone_soft 与启发式均合法且有较高 Δthroughput，但 zone_soft 的 ΔSSR 平均 +168k、Δbacklog −0.76、正收益率/ΔG 最高；random legal 平均 ΔG 为负。教师价值有状态依赖，不能假定对所有阶段都有利。

### 7.2 真实 LLM 接口与预算（已准备，**未启用/0 调用**）

- `src/v80_teacher_api.py`：`BudgetedLLMTeacher`，必须同时 `budget enabled`、环境变量 `V80_ENABLE_LLM_API=1` 且有 API key 才会调用；JSON schema 校验与预算硬限制，默认 fallback；本轮未触发。
- 资产：`teacher_audit/llm_prompt_v80.txt`、`llm_response_schema_v80.json`、`llm_budget_v80.json`。
- 预算配置（占位价，批准前需替换真实报价）：`enabled=false`，model 占位 `qwen-flash`，`max_calls=1000`，`max_prompt_tokens_per_call=1600`，`max_completion_tokens_per_call=450`，`max_total_tokens=2,050,000`，`max_estimated_cost_usd=5.0`（占位价 input $0.15/1M、output $0.60/1M）。
- 计划成本：50 集短程（每集 2 次、refresh 40 slots）=100 calls，最大约 **$0.051**；完整 FDecay 499 活跃集 =998 calls，最大约 **$0.509**。
- **本轮实际付费 LLM API 调用 = 0**；待用户明确确认预算/供应商后再运行真实 LLM 教师审计与 LLMDecay。

---

## 8. 成功判据逐条核对与最终结论

| 预注册判据 | v80 结果 | 是否通过 |
|---|---|---|
| 多数独立训练 seed 获正最终 greedy 增益，平均稳定、后期良好 | main 2/3 正但均值 −5.25（CI 跨 0），seed2 −23.1；confirm 2/3 正但均值 −2.64，seed2 −27.5；后期均值略正但 seed2 负 | **否** |
| 平均 greedy 增益约 ≥5% 且 SSR 积极改善 | main −1.91%、confirm −0.98%；SSR ≈0 | **否** |
| 优势只出现在 seed0 则不能称稳定 | 不仅 seed0，seed1 也小正；但 seed2 明显负，整体未复现 v79 +20 | **不满足稳定性** |
| 最终奖励相当但 online 样本效率更高可保留为样本效率候选，须查部署与总计算成本 | online 早/中 AUC 更高，但固定 greedy AUC 大幅更差且 stochastic/mixed 全负；总模拟步 +12.48%、墙钟 +11.6% | **否（不保留为部署候选）** |
| 200 集不足判断长期 | v79 已修正；v80 再次显示早期与 ep2000 排序不同，必须多种子长训 | 已按此设计 |

**最终判定**：在 v53 奖励/物理、冻结 DDQN、zone_soft 教师、从零 2000 集、3 独立训练 seed、预注册 ep2000 greedy 主判据下，**FDecay 未显示相对 A 的稳健长期性能/样本效率收益；v79 的正向结果没有在从零多 seed 协议中复现。** 因此：
1. **不宣称 FDecay 稳定有效**，不以其为依据启动 LLMDecay 算法实验；
2. 建议先做机制诊断（重点解释 seed2 早期/后期差异、v79 weight-only warm start 与 v80 从零连续训练的状态差异、random init/优化器状态对 teacher 早期偏置的敏感性），再决定是否值得做 UDecay/GDecay 对照；
3. 教师接口和预算已就绪，但真实 LLM 调用需下一阶段明确授权后再进行；不会把规则教师结果当作真实 LLM 证据。

---

## 9. 产物与图表索引

### 9.1 报告/CSV/配置/日志

- 主报告：`reports/v80_2026-12-17/README.md`（本文件）
- 汇总 CSV：
  - `train_summary_multiseed.csv`、`train_summary_multiseed_agg.csv`
  - `threshold_steps_multiseed.csv`
  - `fixed_eval_cross_seed_summary.csv`（每 seedset/mode/arm/ckpt 的跨 seed mean/SD/95%CI）
  - `fixed_eval_paired_F_vs_A_cross_seed.csv`（每 seed 配对场景均值再跨 seed 统计，含 `mean_diff/sd_diff/CI/n_positive_seeds/per_seed_diffs`）
  - `fixed_eval_auc_by_seed.csv`、`fixed_eval_auc_cross_seed_summary.csv`
- 固定评估原始与逐 seed 汇总：`stage_eval/raw_eval_{main,confirm}_{greedy,stochastic,mixed}.csv`、`fixed_eval_{seedset}_{mode}_{summary,paired}.csv`、`eval_protocol_preregister.json`、`eval_protocol_amendment_cost.json`
- 阶段快照：`stage_reports/stage_ep{0500,1000,1500,2000}.md`
- 训练原始 CSV/配置/日志：`train_logs/{A,FDecay}_seed{0,1,2}/`（含 `MAPPO_DDQN_LLM_*.csv`、`diag_ppo_LLM_*.csv`、`grad_diag_long.csv`、`selective_diag_*.csv`、`v80_config.json`、`resolved_runner.yaml`、`train_stdout.log`；未复制巨大 `link_diag`）
- 完整状态 checkpoint：`runs/v80_{A,FDecay}_seed{0,1,2}/ckpt/ckpt_epXXXXX.pt`（每 run 23 个，含全部预注册里程碑；runs 目录按项目约定不入 git，但本地完整保留）
- v79 修正：`reports/v79_2026-12-16/corrections_v80/`、`reports/v79_2026-12-16/README.md` §8
- 教师审计/LLM 准备：`reports/v80_2026-12-17/teacher_audit/{teacher_audit_raw.csv,teacher_audit_summary.csv,teacher_audit_report.md,fixed_test_states.jsonl,llm_prompt_v80.txt,llm_response_schema_v80.json,llm_budget_v80.json}`
- 代码：`scripts/run_v80_multiseed.py`、`scripts/run_v80_suite.py`、`scripts/eval_v80_2026_12_17.py`、`scripts/analyze_v80_2026_12_17.py`、`scripts/v80_stage_snapshot.py`、`scripts/v80_copy_logs.py`、`scripts/v80_teacher_audit.py`、`scripts/analyze_v79_corrections.py`、`src/v80_teacher_api.py`

### 9.2 英文科研图表（`reports/v80_2026-12-17/figures/`）

1. `fig1_train_reward_multiseed.png`：A/FDecay 3 seeds 在线训练 reward（50-ep rolling）均值+跨 seed min-max 阴影
2. `fig2_train_zoom_500_1000.png`：前 500/前 1000 集局部放大
3. `fig3_fixed_eval_greedy_multiseed.png`：greedy 固定评估 main 轨迹与 confirm 新场景（mean±SD，细线为每 seed）
4. `fig4_fixed_eval_stochastic_multiseed.png`：stochastic 固定评估
5. `fig5_fixed_eval_mixed_multiseed.png`：mixed 固定评估
6. `fig6_final_greedy_paired_scatter.png`：ep2000 greedy 每 seed 配对散点（main / confirm）
7. `fig7_ssr_multiseed.png`：greedy SSR 多种子轨迹
8. `fig8_joint_final_metrics.png`：reward/SSR/throughput/energy/delay/sojourn/completion/Jain 联合配对差
9. `fig9_train_cost_efficiency.png`：额外模拟步、总模拟步 vs 真实交互、墙钟时间、持续阈值 episode
10. `fig10_ue_grad_gate.png`：UE 局部梯度比、教师 gate 接受率、实际 beta 调度
11. `fig11_fairness_wait_userssr.png`：Jain、P95 等待、用户级平均 SSR
12. `fig12_ssr_attribution.png`：SSR/吞吐/secrecy/SINR/jammer loss/UAV-UE距离/路径/能耗相对变化
13. `fig13_teacher_quality_audit.png`：零 API 教师质量审计（正收益率、平均 ΔG）

### 9.3 统计与局限声明

- **推断主重复单位是独立训练 seed（n=3）**；所有均值/SD/95%CI 先对每 seed 求场景均值，再跨训练 seed 统计（t 临界 df=2，t=4.303）。48/48 个配对场景的 SE/t 只作描述性，不作为 n=144 的独立训练样本。
- 3 seeds 的 95% CI 很宽；结论方向明确（未复现正增益、次口径全负），但精确效应量仍需更多 seed 才能收紧。
- v80 是严格从零训练，与 v79 weight-only warm start 不同；v79 的 +20 可能部分来自 warm-start/优化器/RNG 状态处理与单 seed 波动，本轮不将其作为可重复结论。
- 未修改 v53 奖励/物理/80步/网络/PPO 超参/LR 调度器/合法 mask；未训练 Jammer；未改 `alpha_prior=0`；反事实 H=10/delta=0/每40步。
- 真实 LLM API 本轮未授权、0 调用；预算为占位价估算，需下一阶段确认。
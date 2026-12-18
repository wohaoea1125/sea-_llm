# v81 第一阶段：动作头分解与 seed2 诊断

数据：`stage1_actionhead_raw.csv`（**1536 行** = 2 arms × 3 seeds × 8 ckpts × 4 modes × 8 scenes）、`stage1_actionhead_summary.csv`（192 行）、`stage1_cross_seed_summary.csv`、`stage1_F_minus_A_by_seed.csv`、`stage1_F_minus_A_cross_seed.csv`、`stage1_seed2_contrast.csv`；图在 `figures/`。**v82 更正：原写 1728 行有误，已核对原始 CSV 为 1536 行。**

## 1. 方法

- 使用 v80 已有 A / FDecay 训练 seed 0/1/2 的完整 checkpoint（ep100/200/300/500/750/1500/1750/2000），**零额外训练**。
- 8 个独立诊断场景 `97001..97008`（与 v80 main `98001..98048`、confirm `99501..99548`、v81 Stage-2 dev `93001..93008` 均不重叠）。
- 每检查点 4 种评估模式：
  - `greedy`：UE greedy (argmax) + continuous deterministic (`tanh(mean)`)；
  - `greedy_contstoch`：UE greedy + continuous stochastic；
  - `mixed`：UE stochastic + continuous deterministic；
  - `stochastic`：UE stochastic + continuous stochastic。
- 固定评估全程不启用教师/先验；greedy 按 UAV 顺序联合去重；每条 episode 80 步；记录奖励分项、SSR、吞吐、完成率、sojourn、deadline delay、飞行/计算能耗、UE 熵/top1/margin、连续同 UID 长度、队列积压、Jain、P95 等待、max unserved、用户级 SSR、几何与保密链路量。
- 统计单位：训练 seed（n=3）；汇总为 mean ± SD across training seeds，配对差为同 seed F−A。场景内平均后再跨 seed 汇总，未把 3×8 当作 24 个独立训练重复。

## 2. 主结果（ep2000，跨 3 seed）

| 模式 | A reward | FDecay reward | 配对差 F−A [95% CI] | 正 seed |
|---|---:|---:|---:|---:|
| greedy（主） | 281.16 ± 14.16 | 273.57 ± 12.50 | −7.58 [−54.81, +39.64] | 2/3 |
| greedy_contstoch | 253.01 ± 7.87 | 246.76 ± 19.20 | −6.25 [−73.39, +60.89] | 1/3 |
| mixed | 212.12 ± 11.58 | 207.76 ± 5.88 | −4.36 [−47.20, +38.49] | 1/3 |
| stochastic | 179.53 ± 1.51 | 172.10 ± 7.43 | −7.43 [−25.25, +10.39] | 1/3 |

- 四种动作头组合下 FDecay ep2000 均值都略低于 A；greedy 下 2/3 seed 为正但均值仍负，且跨 seed 方差大（配对 SD 19.01，95% CI 跨 0）。
- 动作头分解（保持另一动作头固定）：固定连续头为 deterministic 时，UE 随机化（`greedy`→`mixed`）使 reward 下降约 **A 69.04 / FDecay 65.82 分（66–69 分）**；固定 UE 为 greedy 时，连续动作随机化（`greedy`→`greedy_contstoch`）下降约 **A 28.15 / FDecay 26.82 分（27–28 分）**；两者同时随机（`greedy`→`stochastic`）下降约 A 101.63 / FDecay 101.48 分。**UE 随机化是奖励下降的主要来源（66–69 分），连续动作随机化额外贡献约 27–28 分**（v82 更正：原报告将两者写反）。F vs A 的差异并未集中在某一个头，四种组合均小幅为负。
- ep2000 greedy 物理量：A vs F：SSR 1.334 vs 1.326（配对 −0.008）、完成率 0.959 vs 0.959、deadline delay 0.609 vs 0.629 s（配对 +0.020 s，3/3 变差）、飞行能耗 10035 vs 9017 J（配对 −1018 J）、计算能耗 11900 vs 11529 J；Jain 0.969 vs 0.969，P95 等待 8.84 vs 8.83，同 UID 连续长度 1.001 vs 1.001（greedy 下均几乎每步切换 UID）。

## 3. 早期：greedy 性能显著落后

greedy ep200：A −228.15 ± 152.58 vs FDecay −379.89 ± 125.72，配对差 **−151.75**（95% CI [−571.95, +268.46]，跨 seed 方差极大），0/3 seed 为正；完成率 A 0.838 vs F 0.763；end backlog A 62.4 vs F 91.8 Mb；P95 用户等待 15.93 vs 18.98 steps；飞行能耗 A 64.1k vs F 55.2k J；SSR A 1.630 vs F 1.771（配对 +0.141）。

greedy ep500：A 238.68 vs F 194.85，配对 −43.83，0/3 seed 为正；完成率 0.958 vs 0.941；end backlog 16.2 vs 22.4 Mb；SSR 1.342 vs 1.520（+0.177）；完成率与队列在 ep200/300 明显落后，直到 ep750 左右才追平（greedy reward：A 均值 264.5 vs F 263.0，见 `stage1_actionhead_summary.csv`）。

结合 v80 在线训练早期 reward 更高，说明**教师蒸馏提高的是训练期 on-policy 采样分布下的回报/可塑性，但没有在早期转化为 greedy 部署策略优势**；早期 greedy 的滞后不能用“在线训练更快”掩盖。

## 4. seed2 退化诊断

greedy ep2000 每 seed reward：
- A：265.25 / 285.83 / 292.39（seed2 比 seed0/1 均值高 +16.85，是 A 最强 seed）；
- FDecay：270.41 / 287.35 / 262.96（seed2 比 seed0/1 均值低 −15.92），seed2 单点 F−A = −29.43（seed0/1 分别为 +5.16/+1.52）。
- 轨迹：FDecay seed2 ep500 203.0（A seed2 248.5）→ ep750 268.5（A 255.6）→ ep1500 271.2（A 278.6）→ ep1750 256.9（A 272.6）→ ep2000 263.0（A 292.4）。**seed2 并非只在早期教师期落后；它在 ep750 已追平并一度略超，但在教师退出后的纯 PPO 后半程出现回落**，而 A seed2 持续上升到 292.4。
- seed2 其他指标（ep2000 greedy，F vs A）：完成率 0.957 vs 0.961；deadline delay 0.675 vs 0.638 s；SSR 1.453 vs 1.428；end backlog 需查表（表中显著）；归一化 UE 熵 0.926 vs 0.958（F seed0/1 分别为 0.941/0.944）；Jain 0.964 vs 0.975。**F seed2 呈现低熵、较低完成率、较高时延与较高 SSR 的组合**，更像后期策略退化/欠服务积累，而不是稳定地提升保密性能。
- 该诊断只是相关证据：seed2 的后期回落发生在 β=0 之后，不能归因于教师门控的直接作用；它提示多 seed 方差主要来自自主 PPO 后期的稳定性差异，单 seed 的 v79 +20 结论不可靠。

## 5. 与 v80 结论的关系

- 第一阶段的动作头分解与 v80 主结果一致：ep2000 greedy 均值 FDecay 低于 A，且差距在 all four modes 下都存在；早期 greedy 明显落后，后期优势依赖 seed（seed2 反例）。
- 没有证据表明 FDecay 在某个单独动作头（UE 或 continuous）上稳定占优；四种模式均未复现 v79 的大幅正增益。
- 这为 v81 Stage-2 “部署一致协议教师质量审计”提供了动机：训练期 on-policy 门控是否真的对齐 greedy 部署仍需独立审计；但不会改变 v80 的总体结论，也不构成对 FDecay 的有效性背书。

## 6. 产物

- `stage1_actionhead_raw.csv`：逐 (arm, seed, ckpt, mode, scene) 原始行（**1536 行**）。
- `stage1_actionhead_summary.csv`：每行含场景均值和场景间 SD。
- `stage1_cross_seed_summary.csv`：跨 seed mean/SD/95% CI（t 临界值 df=2）。
- `stage1_F_minus_A_by_seed.csv` / `stage1_F_minus_A_cross_seed.csv`：同 seed 配对差与跨 seed 汇总。
- `stage1_seed2_contrast.csv`：seed2 与 seed0/1 均值的逐指标对比。
- `figures/fig_s1_*`：reward/completion/delay/SSR/energy/行为诊断/seed2 对照图。
# v77–v80 论文结果汇总（供论文图表与正文引用）

> 所有数值以训练 seed 为独立重复单位；48 个配对场景仅作固定评价集，不能当作 48 个独立训练样本。统计口径与原始报告：`reports/v77_selective_distill_2026-12-16/README.md`、`reports/v78_2026-12-16/README.md`、`reports/v79_2026-12-16/README.md`、`reports/v80_2026-12-17/README.md`。

## 1. 研究脉络

| 版本 | 目的 | 关键结果 | 结论 |
|---|---|---|---|
| v77 | 首次实现 one-hot 选择性教师蒸馏（200 集，seed 0，规则教师 zone_soft，零 API） | ep200 greedy：A −108.2±10.6、B（无条件）−431.0±15.0、C（队级门控，接受率 0.635）−408.7±15.0；stochastic：A −72.54、B −50.87、C −41.23 | 200 集内教师臂 greedy 明显落后，但 stochastic 有正向信号；需长程与动作头拆解 |
| v78 | 门控/强度消融 + 动作头诊断（200 集） | 六臂 A/B/C/D/E/F 的 ep200 greedy 均落后 A；UE/连续动作头四组合显示蒸馏主要影响 UE 头；F（β=0.1）为低强度候选 | 200 集不足以判断；候选 F 进入长程 |
| v79 | 长程与教师退出（ep201→2000，seed 0，weight-only warm start，非严格续训） | FDecay（β 0.1→0，ep500 退出）ep2000 greedy main **+20.32**（配对 t=3.48）、confirm **+20.79**（t=3.60） | 单 seed、warm start 且优势部分来自 A 后期回落，必须 from-scratch 多种子复核 |
| v80 | 从零多种子验证（3 seeds × 2000 集，A vs FDecay） | 主判据 ep2000 greedy main：A **275.31±9.30** vs F **270.05±8.34**（配对差 −5.25，95% CI [−44.06,+33.55]）；confirm：A 270.02±13.73 vs F 267.38±7.79（−2.64） | **FDecay 的 +20 分增益未复现**，不能宣称稳定有效；不进入 LLMDecay 算法实验 |

## 2. v79 修正（v80 报告 §1）

- 固定评估 AUC 改为按真实 episode 间隔梯形积分：main greedy A 259.60 / F 206.30 / FOff 236.17 / FDecay 246.16 / D 183.70 / C 185.31；confirm A 232.73 / F 184.76 / FOff 212.92 / FDecay 224.07 / D 170.07 / C 172.16。
- 完整历史成本含前 200 集共享前缀反事实模拟：F +80,000（+50.0%，总 240k，129.96 min）、FDecay +19,960（+12.48%，总 179,960，106.46 min）、FOff +8,000（+5.0%）、D 0；教师先验/门控联合评估 F 4000、FDecay 998、FOff 400、C/D 4000。
- 日志定义：`grad_diag_long.csv` entropy 为 masked UE 自然熵（nats，未归一化，平均 log 合法数 3.15586）；`gn_sel` 已乘 beta；`kl_pre_post` 为 whole-actor KL（非分头）；entropy_anneal_apply=False；LR cosine T_max=2000；蒸馏梯度 100% 落在 `ue_enc`。
- v79 late greedy main：A 278.45±6.71（峰值 291.87@ep1250，final 270.76，后期回落 −21.1）；FDecay 291.76±1.38（峰值 293.35@ep1750，final 291.08）。**FDecay ep2000 的 +20 优势部分来自 A 的后期下降。**

## 3. v80 核心结果（from-scratch，3 训练 seeds）

### 3.1 主判据（ep2000 teacher-removed greedy）
- main 48（98001–98048）：A 275.31±9.30，FDecay 270.05±8.34；每 seed 配对差 F−A = +5.82, +1.54, −23.12（均值 −5.25，SD 15.62，95% CI [−44.06,+33.55]，2/3 seed 正）。
- confirm 48（99501–99548，预锁新场景）：A 270.02±13.73，F 267.38±7.79；配对差 +9.66, +9.88, −27.45（均值 −2.64，SD 21.49，95% CI [−56.02,+50.75]，2/3 正）。
- 其他动作头组合 ep2000（main/confirm）：stochastic A 181.36/181.09 vs F 172.64/173.98（配对 −8.72/−7.11，0/3 正）；mixed A 214.18/206.04 vs F 204.09/202.37（−10.09/−3.66，0/3 正）。

### 3.2 学习效率与成本
- 在线训练 reward AUC：ep1–200 A −94.67 vs F −87.07；ep1–500 A −36.60 vs F −11.82；ep1–1000 A 44.32 vs F 59.99；ep1–2000 A 108.23 vs F 112.76（末 100 集 175.53±2.63 vs 173.16±9.07）。
- 固定 greedy 全 11 检查点梯形 AUC：A 204.89±17.98 vs F 162.60±6.04（每 seed 均低）；分窗 early100–500 A −34.63 vs F −189.30；mid100–1000 A 130.09 vs F 43.99；late1000–2000 A 272.21 vs F 269.35。
- 总模拟成本：A 160,000 步、墙钟 62.27±1.96 min；FDecay 179,960 步（+12.48%）、墙钟 69.50±2.17 min（+11.6%）；每 seed 998 次 gate events、998 次教师先验调用。
- 达到持续奖励门槛所需真实交互步数：见 `reports/v80_2026-12-17/threshold_steps_multiseed.csv` 与 paper_fig4。

### 3.3 物理/SSR/公平性（ep2000 greedy 配对 F−A）
- SSR：main −0.004（95% CI [−0.306,+0.298]），confirm +0.038（CI [−0.243,+0.318]）——**无可靠 SSR 提升**。
- deadline delay：main +0.030 s（CI [+0.003,+0.058]，3/3 变差）；confirm +0.033 s（3/3 变差）。
- UAV–UE 距离：main −25.17 m（CI [−32.77,−17.58]，0/3 变正）、confirm −22.99 m；UAV–jammer −28.88 m；jammer loss +0.34 dB；计算能耗 main −601 J（CI [−1133,−69]）、confirm −651 J；吞吐 +0.064 Mb、完成率 +0.0003、sojourn +0.019 s、Jain −0.005、P95 wait +0.057、mean_d_ue_uav −25.17 m。**一致变化是更靠近 UE/jammer、计算能耗更低、delay 变差；不是保密链路增强。**

### 3.4 教师质量零 API 审计（18 状态）
- zone_soft：合法率 1.0、无冲突 0.0、UID agreement 0.306、正收益率 0.667、mean ΔG +2.479、median +1.198、复现率 0.611、延迟 0.457 ms；分阶段正收益率 early 1.0 / mid 0.5 / late 0.5。
- heuristic：正收益率 0.333、mean ΔG +0.901；random_legal：正收益率 0.5、mean ΔG −0.407。真实 LLM 接口/schema/预算已准备，0 付费调用。

## 4. 论文图表对应

| 文件 | 内容 |
|---|---|
| `paper_fig1_online_learning_multiseed.png` | v80 在线训练曲线（3 seeds 均值 + min-max，全 2000 集与前 1000 集放大） |
| `paper_fig2_fixed_eval_and_modes.png` | main greedy 固定评估轨迹、ep2000 配对散点、三动作头组合 main/confirm |
| `paper_fig3_physical_tradeoffs.png` | ep2000 greedy 12 项物理/公平性/用户级指标配对差 |
| `paper_fig4_cost_efficiency.png` | 早期在线 AUC、额外反事实模拟步、墙钟时间、达奖励 0 门槛交互步数 |
| `paper_fig5_teacher_gate_audit.png` | v80 18 状态教师审计 + v81 288 状态原门控 vs 部署一致门控净收益与分 seed |
| `paper_fig6_v81_deploygate_screen.png` | v81 DeployGate ep100–500 greedy 筛选曲线与教师审计分 seed 对照 |
| `paper_table_v80_final_metrics.csv` | v80 ep2000 main/confirm × greedy/stochastic/mixed × A/FDecay 指标表（mean/SD） |

v80 原图（`reports/v80_2026-12-17/figures/fig1–fig13.png`）与 v81 阶段图（`stage1/figures/fig_s1_*.png`、`stage2/figures/fig_s2_*.png`）保留作为补充材料。
# v81 — Deployment-Aligned Teacher Evaluation and Knowledge Transfer（2026-12-18，零真实 LLM API）

> **v82 更正说明（2026-12-18）**：本报告中动作头归因、stage1 行数、二分类不一致率、DeployGate “oracle” 净收益定义及 H=20 流/范围混杂已按下文修订并保留原始失败记录；完整复核见 `reports/v82_2026-12-18/v81_corrections.md`。预注册筛选标准与 STOP_AT_500 决策未改动。

## 0. 结论先行

- **阶段一（代码审计 + 动作头诊断）已完成**：原门控比较的是学生 on-policy 采样动作的 10 步 CRN 续演收益，而部署使用 greedy 确定性策略；这是目标错位。v80 动作头诊断显示 ep2000 greedy A 281.16±14.16 vs FDecay 273.57±12.50（配对差 −7.58，95% CI [−54.81,+39.64]，2/3 seed 正）；FDecay 早期 greedy 明显落后（ep200 −379.9 vs A −228.2，0/3 seed 正），约 ep750 才追平；**UE 随机化是奖励下降主要来源（固定连续头时 66–69 分），连续动作随机化贡献约 27–28 分**。
- **阶段二（288 状态教师审计）已完成并自动触发 DeployGate**：原门控下 zone_soft 接受率 58.3%，其中 **17.7% 状态接受但部署一致 ΔG≤0**、**26.4% 状态拒绝但部署一致 ΔG>0**；**二分类决策不一致率 44.10%（127/288）**，**严格符号不一致率 39.58%（114/288）**。原门控实际净收益 1.233；v81 所称 “DeployGate oracle 2.944” 为同一 3 对复核收益既选又算的 in-sample 上界（存在事后选择偏差），诚实单对门控留出估计为 **1.911**（3/3 seed 仍优于原门控），满足预锁条件 `deploygate_supported_for_training=true`。H=20 为 36 状态独立流复核，符号一致率 61.1%，范围与流效应混杂。
- **阶段三/四（DeployGate 实现与 ep100–500 筛选）已完成，自动决策 STOP_AT_500**：从 ep1 从零训练 3 seeds × 500 集，ep100–500 main48 greedy AUC：A −34.63、FDecay −189.30、DeployGate −128.72（阈值 −111.96）；DeployGate 相对 FDecay 在 3/3 seed 改善（+73.57/+32.13/+76.04），ep500 均值 206.71 vs FDecay 171.39，但仍低于 A 243.73，**只消除 FDecay→A 差距的 39.2%**，未达 50% 筛选线；ep500 delay 0.6108 vs FDecay 0.5895（+0.0213 s，略超预锁 +0.02 s 边界；仍低于 A 0.6283）。按预锁规则 **不续训至 ep2000**，不将 500 集结果写成长期结论。
- **真实 LLM 教师 72 条实验零 API 准备完成**：已选定 18 strata × 4 = 72 状态，提示词/JSON schema/观测构造/预算/重试/解析测试 19/19 通过；mock dry-run 72/72 成功；真实 API 默认禁用且实际调用 **0 次**。qwen-flash 报价（2026-12-18 查询）：初始 72 calls 上限 ¥0.0567 / $0.0166；含 1 次重试最多 144 calls 上限 **¥0.1134 / $0.0332**（max_completion_tokens=320/次，max_prompt_tokens≤2050/次）。**等待用户确认预算后才可启用。**
- **论文整理完成**：生成 6 张合并论文图（`figures/paper_fig1..6.png`）和 v77–v80 结果汇总（`figures/paper_results_v77_v80.md`）；原 v80 13 张图保留。

## 1. 阶段一：代码审计与 v80 模型动作头诊断

产物：`stage1/code_audit.md`、`stage1/actionhead_report.md`、`stage1/stage1_actionhead_raw.csv`（**1536 行** = 2 arms × 3 seeds × 8 ckpts × 4 modes × 8 scenes）、`stage1_actionhead_summary.csv`（192 行）、`stage1_cross_seed_summary.csv`、`stage1_F_minus_A_by_seed.csv`、`stage1_F_minus_A_cross_seed.csv`、`stage1_seed2_contrast.csv`、`stage1/figures/fig_s1_*.png`（17 张）。

关键审计结论（6 项，详见 `code_audit.md`）：
1. 门控比较的是学生当时 on-policy 采样动作 `a_dict`，不是 greedy 部署动作；
2. 反事实后续 h≥1 两分支共用学生随机采样续演（`evaluate=False`），部署时却是 greedy；
3. UE 头与连续头为同一 obs 并行独立输出头；
4. 首步教师分支只替换 UID、保留学生采样 continuous；
5. 两分支 CRN 通过深拷贝 env + 保存/恢复 torch/numpy/python + env RNG 实现，live env 不 step，PPO buffer 只存学生采样动作与 sel_info，无数据污染；
6. `teacher_action_agreement` 是逐 UAV UID 匹配比例均值，非严格联合动作一致；v79 为 weight-only warm start，非严格断点续训。

动作头诊断（8 个锁定场景 97001–97008，2 arms × 3 seeds × 8 ckpts × 4 modes）：ep2000 greedy A 281.16±14.16 vs F 273.57±12.50；greedy_contstoch A 253.01±7.87 vs F 246.76±19.20；mixed 212.12±11.58 vs 207.76±5.88；stochastic 179.53±1.51 vs 172.10±7.43。保持连续头 deterministic 时 UE 随机化引起约 66–69 分下降（A 69.04 / F 65.82），保持 UE greedy 时连续头随机化引起约 27–28 分下降（A 28.15 / F 26.82）；UE 随机化为主要来源。早期 ep200 A −228.15±152.58 vs F −379.89±125.72（配对 −151.75，0/3 正）；ep500 A 238.68 vs F 194.85（0/3 正）；ep750 左右追平。seed2 F ep500 203.0 → ep750 268.5 → ep1500 271.2 → ep1750 256.9 → ep2000 263.0（A seed2 292.4），呈现后期纯 PPO 回落与低熵/较低完成率/较高时延。

## 2. 阶段二：288 状态部署一致教师质量审计

产物：`stage2/stage2_report.md`、`stage2_states.jsonl`（288）、`stage2_teacher_raw.csv`（1440）、`stage2_summary_overall.csv`、`stage2_summary_by_seed.csv`、`stage2_summary_by_stage.csv`、`stage2_deploygate_decision.json`、`stage2/figures/fig_s2_*.png`（5 张）。

- 网格：arm(A/FDecay) × seed(0/1/2) × ckpt(100/200/400) × scene 93001–93008 × gate step(1/41) = 288 状态 × 5 教师（zone_soft、heuristic、random_legal、mappo_sampled、mappo_greedy）；合法性/无内部冲突均 1.0/0.0。
- zone_soft：原门控接受 168/288（58.3%）；TP 117、FP 51（17.71%）、FN 76（26.39%）、TN 44；**二分类决策不一致率 (51+76)/288 = 44.10%**；原门控独立复核流与部署复核流的**严格符号不一致率 = 114/288 = 39.58%**；平均部署 ΔG 2.078（中位 1.653，正收益率 67.0%）；原门控实际净收益 1.233；in-sample oracle 2.944 为同一 3 对复核收益既选又算的上界，诚实单对 DeployGate 留出净收益 1.911；接受样本 P10 −2.914、min −7.959、负收益比例 30.4%、<−1 比例 22.0%、<−5 比例 3.6%；延迟 1.56 ms。
- 分 seed（每 96 状态）：seed0 原门控/诚实单对 1.607/1.748；seed1 1.035/2.220；seed2 1.058/1.764，3/3 改善（v81 原表 2.843/3.185/2.805 为 in-sample oracle，需按上述口径修正）。
- 对照教师（原/新 in-sample）：heuristic 2.243/3.741、误收 16.0%、误拒 22.9%；random_legal 1.137/3.000、误收 14.2%、误拒 34.0%；mappo_sampled 0/3.106；mappo_greedy 0/0（接受率 43.4%，但 deploy ΔG=0）。**结论不变**：zone_soft 的 oracle 上界仍低于 heuristic/random/mappo_sampled，必须单独验证候选生成器质量。
- 物理（部署一致 teacher−student）：zone_soft 平均 ΔSSR −0.008 MS/s、Δ吞吐 +1.164 Mb、Δefly +4.38 J、Δecomp +38.83 J、Δdelay +0.0136 s、Δend_backlog −1.148 Mb。
- H=20 预锁 36 状态独立复核：H=10 3对均值 2.726（正收益率 77.8%）vs H=20 单独立流均值 0.987（正收益率 50.0%）、符号一致率 61.1%、r=0.278；**horizon 与随机流混杂**，不能作 pure horizon 因果解释（v82 用配对流分离）。
- 自动决策（预注册规则未改）：原门控确有不一致（p_acc_nonpos=0.177 ≥ 0.05、sign_mismatch=0.396 > 0.10），独立复核 3/3 seed 支持部署一致门控更高净收益 → **`deploygate_supported_for_training = true`**，进入阶段三/四。

## 3. 阶段三/四：DeployGate 实现与有限预算筛选（STOP_AT_500）

### 3.1 实现与验证
- `src/teacher_filter.py` 新增 `deployment_action_from_uids()` / `TeamTeacherGate.evaluate_deploy()`：`gate = G_teacher_deploy − G_student_greedy_deploy > 0`；学生首步 greedy 联合 UID + 确定性连续；教师首步 zone_soft 联合 UID + 该教师合法前缀下 actor 的 tanh(mean) 连续；后续双方同一无教师学生 greedy 确定性；CRN/快照/extra_sim_steps 与旧门控一致。
- `src/mappo_train_v17_LLM.py`：`selective_distill="deploy_gated"` 分支接入，PPO buffer 仍存真实 on-policy 采样动作与 sel_info；`src/train_mappo_sea_noLLM.py` 新增 `--warm_start_restore_full_state` 严格恢复 optimizer/scheduler/ret_std/torch/numpy/python/CUDA/env RNG（缺 full_state 抛错）。本阶段从零训练未用续训参数。
- 单测 `unit_tests/deploygate_unit_tests.json` all_passed=true（strict_resume 全 true；deploygate_equivalence delta_gate_production=reference=10.8906，abs diff 0.0，branch_steps=20）；10 集 smoke `unit_tests/deploygate_smoke10.log` 通过。

### 3.2 预锁筛选结果
- 训练：`scripts/run_v81_deploygate.py`，seeds 0/1/2，ep1→500 从零，配置 `runs/v81_DeployGate_seed{0,1,2}/v81_config.json`（v80 FDecay 配置：beta 0.1 ep1–200 / 线性 ep201–499 / ep500 关；H=10、margin=0、interval=40；zone_soft；alpha_prior=0；冻结 v53 ep800 DDQN；2000 集 LR T_max 不变；save_full_state=True）。每 seed 25.8–25.9 min，日志 `deploygate_train/seed{0,1,2}_{stdout,stderr}.log`，[END] 完整，stderr 空，ckpt ep100–500 全齐。
- 评估（预注册规则 `deploygate_eval/screen_criteria_prereg.json`，评估前写入）：main48、greedy、teacher-removed，ckpts 100–500；raw 720 行 `deploygate_eval/raw_eval_main_greedy_screen.csv`。

| 指标（3-seed mean） | A (v80 from-scratch) | FDecay (v80 from-scratch) | DeployGate (v81 from-scratch) |
|---|---:|---:|---:|
| ep100–500 greedy AUC（时间归一化梯形） | −34.63 | −189.30 | −128.72 |
| ep500 greedy reward | 243.73 | 171.39 | 206.71 |
| ep500 SSR (M-suts/s) | 1.4249 | 1.5555 | 1.5520 |
| ep500 deadline delay (s) | 0.6283 | 0.5895 | 0.6108 |
| ep1–500 extra counterfactual sim steps | 0 | 19,960 | 19,960 |

- 每 seed DeployGate ep100–500 greedy：seed0 −953.7/−219.5/19.8/167.7/196.4；seed1 −1062.8/−400.1/−23.3/145.1/202.1；seed2 −1058.5/−234.9/74.2/153.8/221.7。配对 AUC 差（DG−F）：+73.57/+32.13/+76.04（3/3 正）。
- 预锁条件：c1 AUC 阈值 −111.96 → **FAIL**（−128.72，只消除 39.2% 差距）；c2 ≥2/3 seed 改善 → PASS（3/3）；c3 ep500 均值超 FDecay → PASS；c4 无严重物理退化 → **FAIL**（delay +0.0213 s > +0.02 s 边界，SSR 通过；该 delay 仍低于 A）；c5 预算不增加 → PASS（998 gate events/seed，接受率 0.577/0.581/0.598；19,960 extra sim steps = FDecay）。
- **自动决策：`STOP_AT_500`，不续训到 ep2000**（详见 `deploygate_eval/deploygate_stage4_report.md`、`screen_summary.json/md`）。失败主因 c1：部署一致门控改善了 FDecay 的早期 greedy 曲线，但幅度不足以跨过与 A 中点的工程筛选线；c4 为边界失败。

## 4. 真实 LLM 教师 72 条实验的零 API 准备

产物在 `llm_prep/`：`llm_states72.jsonl`（72 状态，18 strata = arm×seed×ckpt，每 stratum 4 条，scene/step 固定 93001/93003/93006/93008 对应 step 1/41/1/41）、`llm_selection72.csv`、`llm_prompt_v81.txt`、`llm_response_schema_v81.json`、`llm_budget_v81.json`、`llm_zero_api_tests.json`、`llm_prep_report.md`、`llm72_mock_results.jsonl/.summary.json`。
- 观测只含物理可见信息（UAV/UE 坐标、电量、受扰信道、距 jammer/eve、backlog/urgency/link_blocked/合法 UID 与去重约束、责任区、jammer 位置/功率/目标信道、Eve 位置），禁止泄露 zone_soft/heuristic/random/mappo/teacher/delta_g/reward/future/oracle 等字段；校验通过。
- 解析器测试 19/19 通过（合法/围栏 JSON/重复 UID/越界/类型/解释文本/额外键/默认禁用回退/mock 重试/预算上限守卫等）；mock dry-run 72/72 成功、合法率 1.0、UID 冲突 0、回退 0；真实入口不带 mock 返回码 2 并拒绝，未生成任何结果文件。
- 预算（enabled=false，等待授权）：qwen-flash / pinned `qwen-flash-2025-07-28`；中国区 ≤128k：输入 ¥0.15/M、输出 ¥1.5/M；国际区 ≤256k：$0.05/M、$0.40/M（阿里云百炼官方定价页，2026-12-18 查询：`https://help.aliyun.com/zh/model-studio/qwen-flash`、`https://www.alibabacloud.com/help/zh/model-studio/model-pricing`）。测温 max prompt 1947 tokens；初始 72 calls 预算 ¥0.0567 / $0.0166；最坏 144 calls ¥0.1134 / $0.0332；max_total_tokens 341,280；max_completion_tokens_per_call 320。**实际调用 0 次；未经用户确认不得设置 `V81_ENABLE_LLM_API=1` 或修改 `enabled`。**

## 5. 论文图表与 v77–v80 结果整理

- `figures/paper_fig1_online_learning_multiseed.png`：v80 A/FDecay 在线训练曲线（3 seeds 均值 + min-max，前 1000 集放大）。
- `figures/paper_fig2_fixed_eval_and_modes.png`：main greedy 固定评估轨迹 + seed 配对散点 + 三动作头组合（greedy/stochastic/mixed，main/confirm）。
- `figures/paper_fig3_physical_tradeoffs.png`：SSR、吞吐、完成率、delay、sojourn、能耗、Jain、P95 wait、用户级 SSR 等 12 项配对差。
- `figures/paper_fig4_cost_efficiency.png`：在线 AUC、额外模拟步、墙钟时间、达到奖励 0 门槛交互步数。
- `figures/paper_fig5_teacher_gate_audit.png`：v80 18 状态教师审计与 v81 288 状态门控对齐/分 seed 净收益。
- `figures/paper_fig6_v81_deploygate_screen.png`：v81 DeployGate ep100–500 greedy 曲线与教师审计分 seed 净收益。
- `figures/paper_table_v80_final_metrics.csv`、`figures/paper_results_v77_v80.md`：论文用结果表与 v77–v80 结果脉络。

## 6. 产物索引

- 阶段一：`stage1/`（报告、raw/summary CSV、17 张图）
- 阶段二：`stage2/`（报告、288 states、1440 raw、汇总 CSV、决策 JSON、5 张图）
- 阶段三/四：`deploygate_train/`（训练日志、pids）、`deploygate_eval/`（预注册规则、raw/summary、筛选脚本输出、stage4 报告）、`runs/v81_DeployGate_seed{0,1,2}/`（配置、训练 CSV、selective_diag、grad_diag_long、ckpt ep100–500）
- 单测/smoke：`unit_tests/deploygate_unit_tests.json`、`unit_tests/deploygate_smoke10.log`
- LLM 准备：`llm_prep/`
- 论文图：`figures/paper_*`
- 代码：`src/teacher_filter.py`、`src/mappo_train_v17_LLM.py`、`src/train_mappo_sea_noLLM.py`、`src/v81_teacher_api.py`、`scripts/v81_*.py`、`scripts/run_v81_deploygate.py`、`scripts/eval_v81_deploygate.py`、`scripts/test_v81_deploygate.py`、`scripts/analyze_v81_deploygate_screen.py`、`scripts/plot_v81_paper_figures.py`

## 7. 限制与未决事项

- DeployGate 仅完成 ep100–500 有限预算筛选且未通过预锁条件，未进行 ep500–2000 长训、confirm 评估或 stochastic/mixed 评估；结论仅限“本轮筛选不通过”，不能外推为“DeployGate 长期无效”。
- 阶段二 H=20 符号一致率 61.1%，门控收益对 horizon 敏感；288 状态审计仍以训练 seed 为主要重复单位描述，不把状态数当独立训练样本。
- 真实 LLM 教师尚未运行；需用户确认预算与是否启用后再进行 72 条实验，并保持零 API 直到授权。
- 后续 UDecay/GDecay/LLMDecay 消融未启动（按预锁规则，DeployGate 筛选未通过时不自动进入）。
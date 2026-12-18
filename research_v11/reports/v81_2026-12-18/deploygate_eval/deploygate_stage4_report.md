# v81 第三/四阶段：DeployGate 实现与 ep100–500 有限预算筛选（STOP_AT_500）

> **v82 补充（2026-12-18）**：预注册规则与 `STOP_AT_500` 失败记录不变；本节补充 ep500 物理/奖励分项与 UE 局部蒸馏梯度比，并注明 oracle 净收益口径更正（v81 的 2.944 为 in-sample 上界，诚实单对为 1.911）。详见 `reports/v82_2026-12-18/v81_corrections.md` 与 `v81_corrections/` 数据表。

## 1. DeployGate 实现与验证（摘要，详见 unit_tests/ 与 stage2/stage2_report.md）

- 新门控 `TeamTeacherGate.evaluate_deploy()`：`gate = G_teacher_deploy − G_student_greedy_deploy > 0`。学生首步为 greedy 联合 UID + 确定性连续头；教师首步为 zone_soft 联合 UID + 学生 actor 在教师自身合法前缀下的确定性连续头；后续双方共享同一无教师学生 greedy 确定性策略（`evaluate=True`）；CRN 快照/深拷贝/RNG 隔离与旧门控一致。
- `mappo_train_v17_LLM.py` 增加 `selective_distill="deploy_gated"` 分支；PPO buffer 仍存真实 on-policy 采样动作与 `sel_info`，不影响 PPO 目标；`train_mappo_sea_noLLM.py` 增加 `--warm_start_restore_full_state` 严格恢复（optimizer/scheduler/ret_std/torch/numpy/python/CUDA/env RNG），缺 full_state 抛错；本阶段从零训练未使用该续训参数（供未来若通过时使用）。
- 单元测试 `unit_tests/deploygate_unit_tests.json`：strict_resume 全项 true；deploygate_equivalence 与 stage2 参考分支完全一致（`delta_gate_production = reference = 10.8906`，abs diff 0.0，branch_steps=20，gate=1）；all_passed=true。
- 10 集 smoke `unit_tests/deploygate_smoke10.log` 通过（非正式结果）。
- 正式训练配置 `runs/v81_DeployGate_seed{0,1,2}/v81_config.json`：v80 FDecay 配置，beta=0.1 ep1–200 / 线性衰减 ep201–499 / ep500 起 0 关闭教师生成+BC+反事实；H=10、margin=0、interval=40、zone_soft、alpha_prior=0、冻结 v53 ep800 DDQN、2000 集预算、save_full_state=True。**从 ep1 从零训练，未用旧 checkpoint 初始化。**

## 2. 预锁筛选结果（评估前已写入 `screen_criteria_prereg.json`）

预锁规则：在 main 48 配对场景、ep100/200/300/400/500、teacher-removed greedy 下，至少 2/3 seed 配对 AUC 改善、ep500 均值超 FDecay、SSR 不退化超过 0.05 且 delay 不增加超过 0.02 s、额外模拟步数不增加超过 1%，并且 AUC 至少消除 FDecay 与 A 之间一半差距（阈值 = F + 0.5×(A−F)，AUC 为时间归一化梯形积分）。

| 指标（3-seed mean） | A (v80, from-scratch) | FDecay (v80, from-scratch) | DeployGate (v81, from-scratch) |
|---|---:|---:|---:|
| ep100–500 greedy AUC（时间归一化梯形） | **−34.63** | −189.30 | **−128.72** |
| ep500 greedy reward | 243.73 | 171.39 | 206.71 |
| ep500 SSR (M-suts/s) | 1.4249 | 1.5555 | 1.5520 |
| ep500 deadline delay (s) | 0.6283 | 0.5895 | **0.6108** |
| ep1–500 extra counterfactual sim steps | 0 | 19,960 | 19,960 |
| ep1–500 wall-clock (each seed) | ~ | ~ | 25.8–25.9 min |

- 阈值 = −111.96；DeployGate AUC = −128.72，只消除 **39.2%** 的 FDecay→A 差距（24,232 / 61,865 raw integral；归一化后 60.58/154.66 分），未达 50% 门槛。
- 每 seed ep100–500 greedy 轨迹（main48 均值）：seed0 −953.7 → −219.5 → 19.8 → 167.7 → 196.4；seed1 −1062.8 → −400.1 → −23.3 → 145.1 → 202.1；seed2 −1058.5 → −234.9 → 74.2 → 153.8 → 221.7。每 seed 配对 AUC 差（DG−F）分别为 +73.57、+32.13、+76.04（3/3 为正），说明相对 FDecay 有稳定改善，但整体仍低于 A。
- ep500 SSR：DG 1.552 vs F 1.556（略低 0.0036，远小于 0.05 阈值，且高于 A 1.425）；ep500 delay：DG 0.6108 vs F 0.5895（+0.0213 s，略超预锁 +0.02 s 边界，故 c4 按严格规则判 FAIL；相对 A 0.6283 仍更低）。c4 是边界失败，但 c1 是明确失败。
- 门控预算：DG 三 seed 均 998 次 gate events、576/580/597 accepted（接受率 0.577/0.581/0.598，与 FDecay v80 seed0 0.576 接近），额外模拟步数 19,960，与 FDecay 前缀完全一致，无额外预算（c5 PASS）。

| 条件 | 结果 |
|---|---|
| c1 AUC 消除至少一半 FDecay→A 差距（≥ −111.96） | **FAIL**（−128.72） |
| c2 ≥2/3 seed 配对 AUC 相对 FDecay 改善 | PASS（3/3） |
| c3 ep500 均值超 FDecay | PASS（206.71 > 171.39） |
| c4 SSR/delay 无严重退化 | **FAIL**（delay +0.0213 s，超 0.02 s 边界；SSR 通过） |
| c5 门控模拟预算不增加 | PASS（19,960 = FDecay） |

### 2.1 ep500 物理与奖励分项（main48 greedy，3 seed 均值；v82 补算）

| 指标 | A | FDecay | DeployGate |
|---|---:|---:|---:|
| reward | 243.73 | 171.39 | 206.71 |
| SSR (M-suts/s) | 1.425 | 1.556 | 1.552 |
| throughput (Mb) | 383.83 | 375.04 | 378.67 |
| deadline delay (s) | 0.628 | 0.590 | 0.611 |
| task completion | 0.958 | 0.934 | 0.943 |
| sojourn (s) | 3.957 | 5.189 | 4.697 |
| end backlog (Mb) | 16.00 | 24.96 | 21.46 |
| flight energy (J) | 39,218.8 | 33,476.8 | 33,324.1 |
| compute energy (J) | 11,422.2 | 11,649.2 | 11,450.6 |
| Jain fairness | 0.943 | 0.772 | 0.849 |
| P95 user wait (s) | 9.30 | 11.80 | 11.05 |
| max unserved (s) | 11.54 | 15.13 | 14.07 |
| user_ssr_mean | 0.335 | 0.348 | 0.354 |

- 训练日志 ep451–500 窗口奖励分项（3 seed 均值）：DeployGate delay_reward −0.905、throughput_reward +1.243、security_reward +0.337、semantic_floor_penalty −0.209、processed_reward +1.243；A −0.932 / +1.234 / +0.328 / −0.220 / +1.234；FDecay −0.911 / +1.242 / +0.345 / −0.202 / +1.242。
- UE 局部蒸馏/PPO 梯度比（`gn_sel_ue_enc / gn_ppo_ue_enc` 窗口均值）：DeployGate ep1–200 **0.852**（cos −0.016）、ep201–500 **0.259**（cos +0.002）；FDecay ep1–200 0.834（cos +0.013）、ep201–500 0.299（cos +0.000）；ep1–500 整体 DeployGate 0.496 vs FDecay 0.513。DeployGate 在蒸馏前缀内给 UE 局部编码器施加了更强梯度，衰减后回落至与 FDecay 相近。
- 数据表：`reports/v82_2026-12-18/v81_corrections/deploygate_ep500_physical_eval_{mean,by_seed}.csv`、`deploygate_ep500_train_components_ep451_500_mean.csv`、`deploygate_ue_grad_{mean,by_seed}.csv`。

## 3. 自动决策与后续

**`decision = STOP_AT_500`（all_pass = false）。按用户预锁规则不继续训练到 ep2000，不把 500 集有限预算结果写成长期结论。**

失败原因归纳：
1. **部署一致门控在早期确实改善了 FDecay 的 greedy 学习曲线（3/3 seed，ep500 均值 +35.3 分相对 FDecay）**，但改善幅度不足以跨过“消除一半与 A 的差距”的工程筛选线（只消除 39.2%）；A 在 ep500 仍领先 37.0 分，说明 FDecay 早期落后并非仅由门控目标错位造成，衰减/退出窗口与 on-policy 探索本身也在影响早期部署性能。
2. **delay 边界退化**（+0.0213 s，略高于预锁的 +0.02 s），即便该差异相对 A 仍更优，严格预锁规则下不可事后放宽。
3. 因此 v81 不进入 2000 集长训，也不据此启动 UDecay/GDecay/LLMDecay 后续消融；真实 LLM 72 条实验仍保持零 API 准备状态，等待用户确认预算后再决定是否执行。

## 4. 统计与限制

- DeployGate 只有 ep100–500、3 个训练 seed；以上均以训练 seed 为重复单位，48 个场景仅作固定配对评价集，未将 3×48 当作独立训练样本。
- 未做 confirm 场景评估，未做 stochastic/mixed 模式评估，因为候选未通过阶段筛选，按规则停止。
- 单次筛选结果不能证明 DeployGate 长期无效；只能说明在当前预锁工程判据与预算下，**不满足自动续训条件**。若未来重启，需要重新预锁新规则并在报告中明确这是一次新的阶段筛选，不可用本轮 ep500 曲线代替 ep2000 长期结论。

## 5. 产物

- 训练：`reports/v81_2026-12-18/deploygate_train/seed{0,1,2}_{stdout,stderr}.log`、`pids.txt`；`runs/v81_DeployGate_seed{0,1,2}/`（含 `v81_config.json`、训练 CSV、`selective_diag_*.csv`、`grad_diag_long.csv`、`ckpt/ckpt_ep00100..00500.pt`）
- 评估：`reports/v81_2026-12-18/deploygate_eval/raw_eval_main_greedy_screen.csv`（720 行）、`summary_main_greedy_screen.csv`、`screen_criteria_prereg.json`、`screen_summary.json`、`screen_summary.md`
- 论文图：`reports/v81_2026-12-18/figures/paper_fig1..6`（fig6 含 DeployGate ep100–500 与教师审计对照）
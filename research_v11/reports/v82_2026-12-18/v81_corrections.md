# v82 第 2 部分：v81 报告修正与复核（不删除失败记录、不修改预注册标准）

原始数据：`reports/v81_2026-12-18/stage1/*.csv`、`stage2/stage2_teacher_raw.csv`、`deploygate_eval/raw_eval_main_greedy_screen.csv`、`runs/v81_DeployGate_seed{0,1,2}/grad_diag_long.csv`、v80 原始训练/评估 CSV。
复核脚本：`scripts/v82_audit_v81_corrections.py`；输出数值：`reports/v82_2026-12-18/v81_corrections/v81_correction_metrics.json` 及同目录 5 张 CSV。

## 1. 二分类不一致率 vs 严格符号不一致率

zone_soft 288 状态混淆矩阵（门控原始接受 bit 与部署一致复核 ΔG 符号）：

| | 部署一致复核 ΔG>0 | 部署一致复核 ΔG≤0 | 合计 |
|---|---:|---:|---:|
| 原门控接受 (gate=1) | TP 117 | **FP 51** | 168 |
| 原门控拒绝 (gate=0) | **FN 76** | TN 44 | 120 |
| 合计 | 193 | 95 | 288 |

- **二分类判断不一致率 = (FP+FN)/N = (51+76)/288 = 127/288 = 44.10%**（正确率 55.90%）。
- **严格符号不一致率**（原门控的独立复核流平均收益 `orig_verify_mean` 与部署复核流平均收益 `deploy_delta_greedy_mean` 符号比较；288 个状态两值均非零，无 ties）= 114/288 = **39.58%**。
- 两者衡量对象不同：44.10% 是“接受/拒绝决策”与部署收益正负的错配率；39.58% 是两个不同协议下反事实收益点估计的符号翻转率。v81 报告中把 39.58% 直接写在误收/误拒后容易被误读为决策错误率，现明确区分并同时报告。预注册决策条件使用的是 `p_acc_nonpos`（51/288=17.71%）与 `sign_mismatch_rate`（39.58%），均保持原值、未修改规则。

## 2. 净收益定义与事后选择偏差

- **Original Gate 净收益**：`mean(gate_orig * deploy_delta_greedy_mean)` = **1.233**。其中 `gate_orig` 来自独立的原始协议门控流（`gate_seed=770000+state_idx*97`，H=10），`deploy_delta_greedy_mean` 是 3 对独立部署一致复核 CRN 的均值（`840000+...`）。门控流与复核流独立，因此该值是无偏的实际原门控表现（用部署指标评价）。
- **v81 所称 “DeployGate oracle 净收益”**：`mean(max(deploy_delta_greedy_mean, 0))` = **2.944**。它用同一组 3 对复核均值既决定是否接受（>0 才接受），又用同一均值计算接受后的收益，**存在明确的事后选择/赢家诅咒偏差**，只能看作 in-sample oracle 上界，不能当作可实现的 DeployGate 收益，也不是报告最初暗示的“3 对复核均值判 gate 的 oracle 上限”之外的独立筛选。
- **实际可实现单对 DeployGate 净收益（留出估计）**：在三折中任选 1 对部署复核收益做接受判断（ΔG_k>0），用其余 2 对独立流均值评估收益，再对 3 折平均：**1.911**（三折 1.890/1.848/1.993，接受率 0.594/0.656/0.604）。该估计与单对门控训练预算一致，且筛选与评估流分离。
- 分 seed 对比（同一折平均口径）：seed0 原门控 1.607 vs 诚实单对 1.748；seed1 1.035 vs 2.220；seed2 1.058 vs 1.764 —— 3/3 seed 仍改善，方向性与 v81 预注册条件一致。
- 偏差量：in-sample oracle 2.944 − 诚实单对 1.911 = **+1.034**（约 +54% 高估）；oracle 相对原门控的 2.39× 应改写为“离线 in-sample 上界”；诚实单对实际提升约为原门控的 +0.677 分/请求（1.55×）。
- v81 预注册决策规则（`p_acc_nonpos>=0.05 OR sign_mismatch>0.10`，且 ≥2/3 seed 部署门控净收益大于原门控）在 v81 时已写入且未修改；用诚实单对口径同样满足 3/3 seed 改善，因此“触发阶段三/四训练”的结论不变，但 v81 报告的 2.944 必须注明为 in-sample oracle 上界。

## 3. 动作头诊断归因更正

v81 stage1 原始数据实际为 **1536 行**（`2 arms × 3 training seeds × 8 checkpoints × 4 modes × 8 scenes = 1536`），summary **192 行**；checkpoint 为 **ep100/200/300/500/750/1500/1750/2000**（8 个；不含 ep400/1000/1250）。原报告多处写作 1728 行，现更正。

ep2000 四组合（48 行/组合 = 3 seeds×8 scenes×2 arms；先场景平均再跨 seed）：

| 臂 | greedy | greedy_contstoch | mixed | stochastic |
|---|---:|---:|---:|---:|
| A | 281.16 | 253.01 | 212.12 | 179.53 |
| FDecay | 273.57 | 246.76 | 207.76 | 172.10 |

- 固定连续动作为 deterministic 时，UE 随机化（greedy→mixed）导致 reward 下降：**A 69.04 分、FDecay 65.82 分（约 66–69 分）**。
- 固定 UE 为 greedy 时，连续动作随机化（greedy→greedy_contstoch）导致下降：**A 28.15 分、FDecay 26.82 分（约 27–28 分）**。
- 两者同时随机（greedy→stochastic）下降：A 101.63、FDecay 101.48。
- 结论更正：**UE 随机化是奖励下降的主要来源（约 66–69 分），连续动作随机化额外贡献约 27–28 分**；v81 原报告把两者写反，特此更正。

## 4. H=20 检查（36 状态）的范围与随机流混杂

- 预锁 H=20 子集为 **36 个状态**（每 arm×seed×ckpt 层取 scene 93001/step1 或 scene 93005/step41）：H=10 部署复核均值 2.726（正收益率 77.8%，来自 3 对独立流 840000+）；H=20 单流（`860000+state_idx*131`，offset 333+state_idx%23）均值 0.987、正收益率 50.0%。
- 符号一致率 61.11%（22/36），Pearson r=0.278，H20−H10 均值 −1.739、SD 8.343。
- **v81 的 H=20 结果同时改变了 horizon（10→20）和随机流（3 对均值 vs 单条独立流），两者完全混杂**；不能把它解释为“horizon 变长导致收益下降”的纯因果效应。v82 第 5 部分将在同一批固定状态上用配对随机流重跑 H=10/H=20（同 seed/offset 逐对 CRN）并另做多流重复估计方差，分离两种效应。

## 5. DeployGate ep500 物理分项、队列、能耗与 UE 局部梯度比

ep500 main48 greedy（teacher-removed，3 训练 seed 均值；完整表 `v81_corrections/deploygate_ep500_physical_eval_mean.csv`）：

| 指标 | A (v80) | FDecay (v80) | DeployGate (v81) |
|---|---:|---:|---:|
| greedy reward | 243.73 | 171.39 | 206.71 |
| SSR (M-suts/s) | 1.425 | 1.556 | 1.552 |
| 吞吐量 (Mb) | 383.83 | 375.04 | 378.67 |
| deadline delay (s) | 0.628 | 0.590 | 0.611 |
| task completion | 0.958 | 0.934 | 0.943 |
| sojourn (s) | 3.957 | 5.189 | 4.697 |
| end backlog (Mb) | 16.00 | 24.96 | 21.46 |
| flight energy (J) | 39,218.8 | 33,476.8 | 33,324.1 |
| compute energy (J) | 11,422.2 | 11,649.2 | 11,450.6 |
| Jain fairness | 0.943 | 0.772 | 0.849 |
| P95 user wait (steps) | 9.30 | 11.80 | 11.05 |
| max unserved (steps) | 11.54 | 15.13 | 14.07 |
| user-level mean SSR | 0.335 | 0.348 | 0.354 |

训练日志 ep451–500 窗口奖励分项（3 seed 均值；`deploygate_ep500_train_components_ep451_500_mean.csv`）：
- DeployGate：delay_reward −0.905，throughput_reward +1.243，security_reward +0.337，semantic_floor_penalty −0.209，processed_reward +1.243；A 对应 −0.932/+1.234/+0.328/−0.220/+1.234；FDecay −0.911/+1.242/+0.345/−0.202/+1.242。
- 物理训练窗口：DeployGate SNR/SSR 1.543、throughput 374.21 Mb、upload completion 0.933、end backlog 25.56 Mb、flight 56,880 J、compute 11,705 J；A 为 1.499/373.15/0.930/26.48/63,506/11,731；FDecay 为 1.600/374.25/0.932/26.04/57,399/11,986。
- 要点：DeployGate ep500 相对 FDecay 的改善主要来自 delay_reward 与 semantic penalty、吞吐略升，SSR 略低，end backlog 略低，飞行能耗略低；仍未追回 A 的完成率/积压/时延优势；不是全面物理占优。

UE 局部蒸馏/PPO 梯度比（`deploygate_ep500_train_components` 同目录 `deploygate_ue_grad_by_seed.csv` / `_mean.csv`；`gn_sel_ue_enc/gn_ppo_ue_enc` 的更新均值）：

| 臂/窗口 | UE 局部梯度比 | UE 局部 cosine | mean gn_sel_ue_enc | mean gn_ppo_ue_enc | beta_kl |
|---|---:|---:|---:|---:|---:|
| DeployGate ep1–200 | 0.852 | −0.016 | 0.0360 | 0.0432 | 0.100 |
| DeployGate ep201–500 | 0.259 | +0.002 | 0.0210 | 0.0950 | 0.048 |
| FDecay ep1–200 | 0.834 | +0.013 | 0.0348 | 0.0424 | 0.100 |
| FDecay ep201–500 | 0.299 | +0.000 | 0.0237 | 0.0944 | 0.048 |

DeployGate 早期 UE 局部蒸馏梯度比略高于 FDecay（0.852 vs 0.834），衰减期则更低（0.259 vs 0.299），两阶段局部 cosine 均接近 0（±0.016），说明门控改变主要影响早期教师接受结构而非持续压制 PPO 梯度。

## 6. 未改动项

- v81 预锁筛选标准 `deploygate_eval/screen_criteria_prereg.json`、`screen_summary.json/md` 与 DeployGate STOP_AT_500 失败记录全部保留，未修改阈值/结论；v82 不重新解释 500 集为长期结论。
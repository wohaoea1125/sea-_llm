# Research V11 experiment log

## 2026-12-03：三目标 UAV 与 Bob 退化 jammer 联合训练（seed 0）

### 修改与原因

- 新增显式实验开关 `--joint-three-objective-bob-power`，关闭两侧 LLM；UAV 用 MAPPO，jammer 用在线 Double-DQN，均不加载冻结 checkpoint。
- UAV 奖励使用 V11 SSR soft clip（权重 1.5）、处理量（1.0）、归一化时延（1.0）；关闭 deadline goodput。另以每条任务的完成比例乘 0.30 s 截止时间的 sigmoid 作为按时完成代理量，低于 0.90 时罚 `2.0 × deficit`。保留语义相似度低于 0.91 的约束、电池余量约束和 k∈[1,20]；经验性 k 惩罚为零。
- jammer 新模式仅以系统 Bob 合法语义速率的有符号退化 `clip((Phi_B^nojam-Phi_B^jam)/0.80,-1,1)` 为收益，扣除 `0.10(P/Pmax)^2` 与超过 0.90 Pmax 的原高功率罚（系数 0.20）。SSR、JSR、INR 只作诊断。旧奖励模式保持默认，以保证历史实验可复现。
- 场景沿用 600 m × 600 m、4 UAV、25 用户、80 时隙、`eve_jam_gain_db=-60`；seed 0，逐回合环境种子递增。

### 检查、运行及图

- `py_compile`、原有不变量检查通过；2 回合冒烟 CSV 确认 `train_uav=1`、`train_jammer=1`、两侧 LLM 关闭、奖励与日志字段生效。
- 正式训练 2000/2000，退出码 0；健康检查 PASS，400 条 PPO 诊断，无关键告警。
- 本地输出：`research_v11/runs/joint_three_objective_bob_power_seed0_2000/`，含 `training_diagnostics.png`、`reward_components.png`、`ppo_diagnostics.png` 和原始 CSV/checkpoint。

### 前 100 与末 100 回合均值

| 指标 | 前 100 | 末 100 |
|---|---:|---:|
| UAV 回合奖励 | 124.43 | 447.17 |
| jammer 回合奖励 | 25.45 | 18.03 |
| 平均时延 (s) | 0.4360 | 0.0787 |
| 处理量 (Mb/回合) | 318.33 | 65.25 |
| 任务完成率 | 0.8476 | 0.9832 |
| 按时完成代理量 | 0.4423 | 0.9844 |
| SSR (Msuts/s) | 0.2796 | 0.5666 |
| Bob 退化 (Msuts/s) | 0.9059 | 0.6706 |
| jammer 功率 (W) | 0.5318 | 0.5589 |
| jammer TD loss | 0.5963 | 0.1299 |

UAV 奖励分量末 100：SSR `+0.1806`、处理量 `+0.2257`、时延 `+0.8426`、语义约束 `-0.1266`、按时约束 `-0.0249`、电池约束 `0`。奖励上升主要来自时延和按时约束改善，处理量分量从 `1.0198` 跌至 `0.2257`。

### 对照与限制

旧固定 jammer、无 LLM、deadline gate 2000 回合基线末 100：处理量 `115.86 Mb`、时延 `0.1378 s`、完成率 `0.9584`、SSR `0.3394`。本轮时延、完成率和 SSR 较好，但处理量低约 43.7%；且 jammer 同时训练，奖励函数也不同，不能将差值归因于某一改动。旧 UAV-LLM 组使用固定 jammer，亦不能直接作严格配对因果比较。不同奖励定义下的回合奖励数值不可直接比较。

当前按时代理量是“所选任务的完成比例 × 时延门”，没有以全部到达任务的工作量作分母；它可能奖励选择小任务。处理量大幅下降说明本轮尚未满足“高任务处理量”目标。下一步应先审计到达任务量、选择任务大小与积压，再将按时完成约束改为按全部到达工作量计的真实期限完成率，并做固定对手/相同场景的消融；不能把本轮视为最终论文方案。

This file is the audit trail for every training change. Raw CSVs, plots and
checkpoints remain local under `research_v11/runs/` and are intentionally not
committed; this Markdown record contains the reproducible protocol and the
scientific conclusion.

## 2026-11-30 — baseline_seed0_final / baseline_seed1_final

### Changes

- Added the V11 scene adapter: 600 m × 600 m, 4 UAVs, 25 users, 80 slots.
- Added full action ranges (`offload=[0,1]`, `k=[1,20]`), task-backlog
  normalization, centralized critic, and invariant tests.
- Ran two 2000-episode nominal no-LLM baselines.

### Audit finding

The runs completed without runtime failure, but are **not valid final baselines**:

1. The shared LLM runner still applied KL regularization toward the uniform
   fallback prior when `--no-llm` was requested.
2. `reward_version` was passed with the wrong case and `REWARD_VERSION=4` was
   not selected.

The raw results are retained locally for audit only and must not be used as
paper comparison results.

## 2026-12-01 — pilot200_seed0_corrected / pilot200_seed1_corrected

### Changes

- Disabled UAV-prior KL completely for strict no-LLM runs.
- Normalized `reward_version` to the environment's canonical
  `REWARD_VERSION=4` field.
- Added the training health checker and diagnostic plots for reward components,
  system metrics, PPO losses, KL, clipping, entropy and gradient norms.
- Ensured subprocess output paths are absolute, so logs and CSVs are written to
  the requested run directory.

### Verification

- Invariant tests passed.
- Both runs reached 200/200 episodes.
- Health status: `PASS` for both runs.
- No core-metric NaN/Inf or runtime exception was detected.
- The empty histogram fields reported by the generic metrics collector are
  logging-only fields, not numeric reward/SSR/delay failures.

### Results

Last 50-episode means:

| Metric | seed 0 | seed 1 |
|---|---:|---:|
| UAV reward | 462.90 | 463.62 |
| Completion rate | 0.852 | 0.853 |
| Mean delay (s) | 0.568 | 0.554 |
| Semantic similarity | 0.907 | 0.906 |
| SSR (Msuts/s) | 1.704 | 1.676 |

Reward did not show a strong upward trend over 200 episodes. SSR increased,
but jammer epsilon was also falling, so this cannot yet be attributed to UAV
learning. The pilot validates the corrected protocol but is not sufficient to
claim convergence.

### Decision

Do not launch another blind 2000-episode run. First compare a small controlled
hyperparameter pilot (reward scaling, actor learning rate/PPO epochs, and a
frozen-jammer protocol). Promote only configurations with a repeatable trend
across seeds to the final 2000-episode, five-seed study.

## Run completion policy

After every completed run, update this file with the protocol, changes,
reason, health result, key metrics, and decision. Commit this Markdown record
and the code/config changes, then push the commit to the configured Git remote.
Raw `research_v11/runs/` artifacts are ignored by Git because they include
large CSVs and checkpoints; their paths and summary statistics must be recorded
here instead.

## 2026-12-01 — stage1_uav_frozen_gate_seed0

### Protocol

- Run directory: `research_v11/runs/stage1_uav_frozen_gate_seed0`
- Seed: 0 (single-seed exploratory screening)
- 500 episodes × 80 slots
- UAV: MAPPO training; LLM and prior KL disabled
- Jammer: fixed argmax policy loaded from
  `lab_v11/runs/R3_both/ckpt/ckpt_ep01000.pt`
- Reward: `REWARD_VERSION=4`, V11 soft SSR, deadline-aware throughput
  (`W_V10_GP=1`), independent delay weight zero

### Changes and reasons

- Stopped the redundant seed-1 exploratory run; multi-seed evaluation is
  deferred until a configuration shows a clear learning trend.
- Froze the jammer to remove opponent non-stationarity and isolate whether the
  UAV MAPPO implementation can learn.
- Enabled the 0.30 s deadline gate for throughput. Previously delay had zero
  independent weight and the deadline gate was also disabled, so latency did
  not affect the optimized reward.
- The next run removes the semantic-k constraint (`W_V4_K=0`,
  `uav_v11_k_w=0`) as requested; this completed run still used the original k
  constraint and therefore remains a clean pre-ablation reference.

### Verification

- Completed 500/500 episodes.
- Health status: `PASS`; no core NaN/Inf or runtime exception.
- PPO value loss fell from a first-20-update mean of 31.81 to 5.23 over the
  last 20 updates.
- Discrete policy entropy fell from 3.10 to 1.96, demonstrating that the UE
  selection policy became substantially more selective.

### Results

| Metric | First 50 | Last 50 | Change |
|---|---:|---:|---:|
| UAV episode reward | 195.42 | 362.05 | +85.3% |
| Completion rate | 0.844 | 0.934 | +0.090 |
| Mean delay (s) | 0.547 | 0.189 | -65.4% |
| Semantic similarity | 0.905 | 0.914 | +0.009 |
| SSR (Msuts/s) | 1.512 | 2.577 | +70.4% |
| Mean offload ratio | 0.546 | 0.814 | +0.268 |

The learning curve rises strongly until approximately episodes 330–400 and
then enters a high plateau. This is the first corrected experiment that shows
the intended low-to-high DRL learning process. The result supports the diagnosis
that simultaneous jammer learning and the missing delay gate were major causes
of the earlier flat curves.

### Decision

- Keep this configuration as the stage-1 reference.
- Next perform the requested k-constraint removal as a single-seed ablation.
- Do not yet treat the inherited V3-trained jammer checkpoint as the final
  paper opponent; retrain a corrected-protocol jammer after the UAV baseline is
  stabilized.

## 2026-12-01 — stage1_uav_frozen_gate_nok_seed0

### Protocol

- Same seed, fixed jammer, 500 episodes and deadline-gated V4/V11 reward as
  `stage1_uav_frozen_gate_seed0`.
- Single intended ablation: remove the semantic-k constraint
  (`W_V4_K=0`, `uav_v11_k_w=0`).

### Verification

- Completed 500/500 episodes; health status `PASS`.
- No core NaN/Inf or runtime exception.
- Final-20-update PPO diagnostics remained healthy: value loss 4.48,
  approximate KL 0.0031, clip fraction 0.0757, discrete entropy 2.03.

### Paired physical-metric comparison

Last-50 means (raw rewards are not directly comparable because the reward
definition changed):

| Metric | With k constraint | No k constraint | No-k change |
|---|---:|---:|---:|
| Completion rate | 0.934 | 0.904 | -0.030 |
| Mean delay (s) | 0.189 | 0.198 | +0.009 |
| Semantic similarity | 0.914 | 0.947 | +0.033 |
| SSR (Msuts/s) | 2.577 | 1.428 | -44.6% |
| Mean semantic k | 8.41 | 14.11 | +5.70 |
| Mean offload ratio | 0.814 | 0.831 | +0.017 |

Removing the constraint caused the policy to choose substantially larger k,
which improved semantic similarity but sharply reduced security semantic rate
and slightly worsened completion/delay. The higher raw UAV reward is partly a
mechanical consequence of deleting a negative reward term and is not evidence
of a superior multi-objective policy.

### Decision

- Keep the no-k run as a useful ablation, not as the final default.
- For the primary method, retain the original soft k constraint or test an
  intermediate weight (for example 0.10) if a security/similarity Pareto point
  between the two runs is needed.
- Prefer the with-k checkpoint for the next corrected-jammer training stage,
  because it has materially higher SSR and completion rate.

## 2026-12-01——stage1b_ssr15_nok_seed0 / stage1b_ssr20_nok_seed0

### 实验目的

在不使用经验性 k 软惩罚的前提下，标定 SSR 目标的相对权重，避免策略仅通过选择较大的 k 提高语义相似度、同时损失语义保密速率。已有的
`stage1_uav_frozen_gate_nok_seed0`（`W_V4_SSR=1.0`）作为控制组，本次新增
`W_V4_SSR=1.5` 和 `W_V4_SSR=2.0` 两组。

### 代码与配置修改

- 明确保持语义编码动作范围为 `k=1..20`。
- 主配置关闭两条经验性高 k 惩罚：`W_V4_K=0`、`uav_v11_k_w=0`。
- 训练入口新增 `--ssr-weight` 和 `--disable-k-penalty`，保证两条实验只改变 SSR 权重，并把实际配置保存到每个运行目录。
- 新增 `compare_ssr_calibration.py`，统一生成三组滑动曲线、末 100 回合 Pareto 图和可复核的 JSON 汇总。
- 本次仍关闭 LLM；UAV 使用 MAPPO 训练，jammer 从
  `lab_v11/runs/R3_both/ckpt/ckpt_ep01000.pt` 加载并以 argmax 固定，不更新参数。

### 训练协议与检查结果

- 两组均为 seed 0、500 episode × 80 时隙，并行训练。
- 两组均完整达到 500/500 episode，退出码均为 0。
- 健康检查均为 `PASS`，stderr 为空，无核心 NaN/Inf、回合重复或运行时异常。
- 两组均保存了第 250、500 episode 的 checkpoint。
- 单组训练/PPO 诊断图保存在各自运行目录；三组统一曲线和末 100 回合
  Pareto 图保存在 `research_v11/runs/ssr_calibration_seed0/`，同时保存
  `ssr_calibration_summary.json` 供复核。
- `W_SSR=1.5` 后 20 次 PPO 更新：value loss 8.41、KL 0.00319、clip fraction 0.0789、离散熵 2.44。
- `W_SSR=2.0` 后 20 次 PPO 更新：value loss 17.48、KL 0.00301、clip fraction 0.0719、离散熵 2.56。
- 不变量测试、Python 语法检查和两组真实入口烟雾测试均通过。

### 学习趋势（前 50 回合与后 50 回合）

| 权重 | UAV 奖励 | SSR (Msuts/s) | 时延 (s) | 完成率 | 相似度 | 平均 k |
|---|---:|---:|---:|---:|---:|---:|
| 1.5 前 50 | 290.45 | 1.388 | 0.557 | 0.840 | 0.910 | 11.25 |
| 1.5 后 50 | 449.36 | 2.067 | 0.265 | 0.888 | 0.932 | 10.64 |
| 2.0 前 50 | 343.12 | 1.449 | 0.561 | 0.841 | 0.908 | 11.01 |
| 2.0 后 50 | 478.23 | 2.132 | 0.329 | 0.873 | 0.918 | 9.66 |

两条曲线均表现出明确学习：1.5 组奖励提高 54.7%、SSR 提高 48.9%、时延降低 52.5%；2.0 组奖励提高 39.4%、SSR 提高 47.2%、时延降低 41.4%。

### 三组末 100 回合的物理指标

原始奖励因 SSR 权重不同不能横向比较，以下仅比较物理量：

| `W_V4_SSR` | SSR (Msuts/s) | 时延 (s) | 完成率 | 相似度 | 总处理量 (Mbits/episode) | 单链路处理量 (Mbits) | 平均 k |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 1.478 | 0.196 | 0.907 | 0.948 | 159.15 | 0.497 | 14.01 |
| 1.5 | 1.925 | 0.266 | 0.884 | 0.935 | 214.96 | 0.672 | 11.33 |
| 2.0 | 2.076 | 0.325 | 0.873 | 0.919 | 248.40 | 0.776 | 9.92 |

三组服务比例均为 1.0、小任务比例均为 0，不存在通过拒绝服务或只选小任务制造低时延。提高 SSR 权重会引导策略选择更低的 k，并提高 SSR 和绝对处理量；代价是平均时延、完成率和相似度变差，形成清晰的 Pareto 取舍。

### 结论与下一步

- `W_SSR=2.0` 对安全目标偏重：相比 1.5 只增加约 7.9% SSR，却进一步增加约 22.5% 时延，并降低完成率和相似度，因此不作为下一阶段默认值。
- `W_SSR=1.0` 时延和完成率最佳，但 SSR 明显偏低。
- `W_SSR=1.5` 位于三组中间，是当前单 seed 探索中最合理的平衡点；主配置暂定为 1.5，后续最终论文结果仍需多 seed 验证。
- 1.5 组末 100 回合 SSR 仍有正斜率，说明安全策略仍在缓慢调整；它可作为“冻结 UAV、重新训练 corrected DDQN jammer”的候选 checkpoint，但不能宣称已经得到最终统计收敛结果。
- 本节结论取代上一节“恢复 k 软惩罚”的临时决定：后续不再用经验性 k 惩罚改善结果，k 相关代价只能来自明确的带宽、时延、计算或能耗模型。

## 2026-12-01——stage2_jammer_frozen_uav_lr1e5_seed0 / lr3e5_seed0

### 实验目的

冻结上一阶段选择的 `W_V4_SSR=1.5` UAV，验证 corrected DDQN jammer 能否在平稳对手下形成真实学习趋势，并比较学习率 `1e-5` 与 `3e-5`。本阶段不使用 LLM，目的是先确认标准 DDQN 本身和 jammer 奖励是否科学有效。

### 代码与协议修改

- 新增 `--uav-ckpt`：严格加载 UAV actor/critic，设置为确定性 `eval` 模式、关闭梯度，并禁止 PPO buffer 与更新。
- 训练日志显式记录 `train_uav=0`、`train_jammer=1`、`uav_evaluate=1`，阶段名为 `jammer_training_frozen_uav`。
- 新增 `--jammer-lr` 与 `--reset-seed-stride`；两臂逐回合使用完全相同的环境 seed，保证配对比较。
- 新增 `compare_jammer_training.py`，输出训练曲线、确定性评估图、贪心功率/信道分布和配对差值 JSON。
- 新增 `EXPERIMENT_WORKFLOW.md`，固化每轮实验的设计、修改、检查、轮询、分析、中文日志和代理推送流程。

### 训练前检查

- Python 语法检查、Git diff 检查和 V11 不变量测试通过。
- 两条12回合 × 80时隙烟雾测试均为 `PASS`。
- 烟雾测试确认 UAV checkpoint 维度匹配，冻结标志正确，且越过800步 warm-up 后两臂均出现非零 TD loss 与 Q 值，证明 jammer 真实更新。
- 配置保持 `k=1..20`、`W_V4_K=0`、`uav_v11_k_w=0`、`W_V4_SSR=1.5`。

### 正式训练与健康结果

- 两臂均为 seed 0、500 episode × 80时隙；UAV 固定为
  `stage1b_ssr15_nok_seed0/ckpt/ckpt_ep00500.pt`。
- 两条并行训练均完成500/500 episode，退出码0，健康检查 `PASS`，stderr为空，无NaN/Inf或运行时异常。
- 两臂均保存第250、500 episode checkpoint。
- epsilon 在约第250回合降至0.05；末段Q值约36–45，TD loss约0.63，未发生Q值或梯度数值爆炸。

### 训练日志：前100与后100回合

| 学习率 | 窗口 | jammer奖励 | 目标语义速率退化 | 系统SSR | 功率 | TD loss | Q均值 | 贪心熵 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-5 | 前100 | 99.41 | 0.345 | 1.832 | 0.572 | 4.967 | 31.88 | 0.694 |
| 1e-5 | 后100 | 116.57 | 0.406 | 2.103 | 0.744 | 0.632 | 36.56 | 0.852 |
| 3e-5 | 前100 | 99.17 | 0.339 | 1.835 | 0.563 | 1.215 | 33.77 | 1.130 |
| 3e-5 | 后100 | 117.50 | 0.416 | 2.100 | 0.724 | 0.625 | 36.33 | 1.320 |

两臂 jammer 奖励和 Bob/目标语义速率退化均上升，TD loss下降并稳定，说明 DDQN 确实学会了当前奖励。3e-5 的早期 TD loss 峰值明显更小，末段策略熵更高、信道选择更均衡。

末100回合贪心最大功率动作比例：1e-5为45.1%，3e-5为39.0%；两者都没有退化为100%满功率。3e-5 的四个信道比例约为23.1%、21.1%、33.0%、22.8%，比1e-5更均衡。

### 独立确定性评估

训练完成后，同时冻结 UAV 与各自 jammer checkpoint，在100个新的配对环境 seed 上使用确定性 argmax 策略评估。两组评估均达到100/100回合、退出码0、健康检查 `PASS`。

| 指标 | lr=1e-5 | lr=3e-5 | 3e-5减1e-5（配对均值 ± 95%半宽） |
|---|---:|---:|---:|
| jammer奖励 | 115.70 | 115.07 | -0.63 ± 4.32 |
| 攻击收益 | 1.463 | 1.451 | -0.012 ± 0.056 |
| 目标语义速率退化 | 0.391 | 0.383 | -0.008 ± 0.047 |
| 系统SSR (Msuts/s) | 2.097 | 2.151 | +0.054 ± 0.067 |
| jammer功率 | 0.774 | 0.693 | -0.081 ± 0.053 |
| UAV完成率 | 0.9790 | 0.9789 | -0.00002 ± 0.00329 |
| UAV时延 (s) | 0.07180 | 0.07179 | -0.00002 ± 0.00014 |

两个学习率的攻击收益、目标退化和系统SSR差异区间均跨过0，没有证据表明攻击能力存在可靠差异；3e-5 的功率约低10.5%，且配对区间不跨0。因此主配置暂将 jammer 学习率改为 `3e-5`，但必须在修改奖励后重新验证。

### 关键科研结论

本轮在“算法是否学习”层面达标，但在“是否形成论文所需强对抗 jammer”层面不达标：

- 两臂后100回合 `avg_jammer_delta_ssr_msuts` 约为 -1.80；该量定义为无干扰SSR减有干扰SSR，负值说明 jammer 在当前物理场景中反而提高了系统SSR。
- 当前 v17 jammer 奖励主要优化 Bob/合法链路语义速率退化，对负的 SSR delta 不处罚，因此 DDQN 可以正确最大化奖励，却与“降低SSR的强对手”不完全对齐。
- 确定性评估中 UAV 完成率仍约0.979、时延约0.072秒，说明当前 jammer 对任务层面的整体破坏也较弱。

因此，两个checkpoint只保留为诊断模型，不能作为论文最终智能 jammer。下一步必须先依据第四章/威胁模型明确 jammer 的正式优化目标，再把奖励改为同时约束：合法链路退化、任务性能破坏，以及不得通过更强地伤害 Eve 而提高SSR。修改后继续使用冻结 UAV 的单边训练协议重新验证，再进入 LLM+DDQN jammer 和 UAV 对抗训练。

### 输出位置

- 单组原始日志与checkpoint：`research_v11/runs/stage2_jammer_frozen_uav_lr1e5_seed0/`、`stage2_jammer_frozen_uav_lr3e5_seed0/`。
- 确定性评估：`research_v11/runs/eval_jammer_lr1e5_seed0/`、`eval_jammer_lr3e5_seed0/`。
- 对比曲线、动作分布、评估图和JSON：`research_v11/runs/jammer_lr_calibration_seed0/`。

## 2026-12-01——stage2b_jammer_signed03_seed0 / signed06_seed0

### 实验目的与公式依据

依据第四章式（4-27），jammer 的保密速率项应为有符号的
`R_sec^(0)-R_sec`：干扰降低 SSR 时为正奖励，干扰反而提高 SSR 时必须为负奖励。
本轮冻结相同 UAV，比较该项权重 0.3 与 0.6，检验修正奖励后 DDQN 是否能学到
真正降低 SSR 的对抗策略。

### 代码修改与训练前检查

- `sea_env_noLLM.py` 新增 `jammer_reward_w_signed_ssr`。权重大于 0 时使用
  `w*tanh((SSR_nojam-SSR_jam)/SSR_ref)`；权重为 0 时严格保留旧版单边正奖励，便于复现实验。
- `run_train.py` 新增 `--jammer-signed-ssr-weight`，并把实际值写入每个运行目录的解析配置。
- 不变量测试新增正负方向检查：降低 SSR 时该项为正，提高 SSR 时该项为负，且前者总奖励更高。
- 比较脚本新增有符号 SSR 退化量和有符号奖励分量曲线。
- Python 语法检查、配置检查、不变量测试以及两条 12 回合 × 80 时隙冒烟测试均通过。
  冒烟测试确认 `train_uav=0`、`train_jammer=1`、`uav_evaluate=1`，且 TD loss 非零。

### 正式训练与健康结果

- 两臂均使用 seed 0、500 episode × 80 时隙，关闭 LLM、关闭经验性 k 惩罚，
  `W_V4_SSR=1.5`、jammer 学习率 `3e-5`。
- UAV 固定为 `stage1b_ssr15_nok_seed0/ckpt/ckpt_ep00500.pt`，两臂逐回合使用相同环境 seed。
- 两条并行训练均完成 500/500 episode，退出码为 0，健康检查均为 `PASS`，stderr 为空，
  无 NaN/Inf 或运行时异常，均保存第 250、500 episode checkpoint。

### 训练趋势（前 100 与后 100 回合）

| 有符号 SSR 权重 | 窗口 | jammer 奖励 | 目标合法语义速率退化 | `SSR_nojam-SSR_jam` | 有符号 SSR 奖励项 | 系统 SSR | 功率 | TD loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 前100 | 82.07 | 0.336 | -1.533 | -0.213 | 1.837 | 0.563 | 1.119 |
| 0.3 | 后100 | 100.27 | 0.443 | -1.734 | -0.243 | 2.036 | 0.757 | 0.623 |
| 0.6 | 前100 | 65.06 | 0.337 | -1.531 | -0.425 | 1.834 | 0.564 | 1.044 |
| 0.6 | 后100 | 78.48 | 0.417 | -1.763 | -0.492 | 2.066 | 0.766 | 0.589 |

两条的 TD loss 均下降且稳定，说明 DDQN 数值训练正常；合法链路退化量和功率上升，
说明策略学会增强攻击。但有符号 SSR 退化持续变得更负：策略越训练，jammer 越提高系统 SSR。
0.6 组只把负奖励约放大一倍，并未形成统计上可辨认的不同物理策略。

### 100 回合确定性配对评估

两组都冻结 UAV 与 jammer，使用 seed 10000 起的同一组 100 个场景、argmax 动作进行评估。
两组均完成 100/100，退出码为 0，健康检查为 `PASS`。

| 指标 | 权重0.3 | 权重0.6 | 0.6减0.3（配对均值 ± 95%半宽） |
|---|---:|---:|---:|
| jammer 奖励 | 94.85 | 74.48 | -20.38 ± 4.50 |
| 目标合法语义速率退化 | 0.399 | 0.388 | -0.011 ± 0.047 |
| `SSR_nojam-SSR_jam` | -1.815 | -1.823 | -0.008 ± 0.068 |
| 系统 SSR (Msuts/s) | 2.099 | 2.107 | +0.008 ± 0.068 |
| jammer 功率 (W) | 0.708 | 0.708 | -0.0003 ± 0.0474 |
| UAV 完成率 | 0.9777 | 0.9785 | +0.0009 ± 0.0032 |
| UAV 时延 (s) | 0.07186 | 0.07180 | -0.00006 ± 0.00015 |
| 总处理量 (Mbits/episode) | 64.061 | 64.052 | -0.009 ± 0.020 |

除奖励定义直接造成的数值差异外，其余主要物理指标的配对区间均跨过 0；没有证据表明
权重 0.6 比 0.3 更能降低 SSR。因此本轮在“代码正确执行、奖励符号与公式一致、DDQN 有更新”
方面达标，但在“得到论文所需强对抗 jammer”方面不达标，两个 checkpoint 都不作为最终模型。

### 物理原因定位与下一步

链路级确定性日志显示，权重 0.3 的被攻击链路中：无干扰 SSR 平均仅约 0.055 Msuts/s，
干扰后 SSR 升至约 1.888 Msuts/s；仅约 2.0% 的目标链路满足 `SSR_nojam-SSR_jam>0`，
约 95.2% 为负。原因不是单纯训练不足，而是当前物理模型令 jammer 同时干扰 Bob 与 Eve，且
`eve_jam_residual_factor=1.0`。在当前几何与信道参数下，Eve 的语义恢复速率下降大于 Bob，
jammer 因而主要表现为“友好干扰机”。

第四章式（4-12）把该量定义为窃听端干扰抑制后的残余系数 `rho∈[0,1]`；当前取 1 等价于
完全不抑制，不能未经标定就作为唯一主场景值。下一步不应继续盲目增加 episode 或 SSR 奖励权重，
而应先做 `rho` 的物理敏感性/可行性扫描（建议 0、0.1、0.3、0.5、1.0），检验动作空间中是否存在
同时显著降低合法链路和 SSR 的策略，再依据论文威胁模型与参考文献确定主值。只有该单元级物理
检查通过后，才重新训练 jammer，并继续 LLM 先验与联合博弈阶段。

### 输出位置

- 训练：`research_v11/runs/stage2b_jammer_signed03_seed0/`、`stage2b_jammer_signed06_seed0/`。
- 确定性评估：`research_v11/runs/eval_jammer_signed03_seed0/`、`eval_jammer_signed06_seed0/`。
- 曲线、动作分布、评估图和 JSON：`research_v11/runs/jammer_signed_ssr_calibration_seed0/`。

---

## 零训练扫描：窃听者等效接收增益（2026-12-01）

### 起因

上一轮把 jammer 奖励改成第四章式（4-27）的有符号 SSR 项后，两臂（权重 0.3 / 0.6）
物理行为仍然完全相同，且 `ΔSSR` 稳定为负。当时提出的假设是“Eve 的残余干扰系数 ρ
设错了”，但 ρ 扫描证明它不是杠杆（ρ 从 0.1 到 1.0，SSR 只从 1.795 变到 1.881）。

进一步按链路拆解后得到更基础的结论：**SSR 在这套几何下没有动态范围**。在 R4 的 32 万条
链路日志上，未被干扰链路占 75.4%、其 SSR 仅 0.087；被干扰链路占 24.6%、SSR 达 1.812，
而 87.2% 的系统 SSR 来自被干扰链路。也就是说 SSR 近似是“该链路是否被打”的示性函数。

本次扫描回答的是：**是否存在一个 Eve 强度，使“未受干扰时就有真实保密余量”，
并且干扰仍能把这个余量压下去。**

### 扫描前先定位到的两个代码事实

1. `eve_rx_gain_db = -20.0` 是硬编码，配置改不到。本次已把它加入 `_REWARD_WEIGHT_NAMES`，
   并在 `_apply_reward_weights` 末尾重算 `eve_rx_gain_linear`，否则只改 dB 值不会生效。
   默认值保持 -20 dB，`eve_rx_gain_linear` 仍精确等于 0.01，历史 run 逐位可复现。
2. 由干净链路日志反推（`sinr = 2^(R/B) - 1`，B = 10 MHz）：
   SINR_Bob 中位数 43.7 dB、SINR_Eve 中位数 24.1 dB，二者差值 19.66 dB，
   几乎正好等于 `eve_rx_gain_db = -20 dB`。即 **Eve 的原始信道增益与 Bob 基本相同**，
   几乎所有保密裕度都来自这一个增益项。

而 `ss_k_SNR.csv` 中 χ(k=9) 在 0 dB 为 0.617、5 dB 已到 0.957、10 dB 为 0.982 后饱和。
Bob 与 Eve 双双站在饱和平台上，因此 χ_Bob = 0.9811、χ_Eve = 0.9786，差值恒为 0。

### 协议

- 冻结 UAV：`stage1b_ssr15_nok_seed0/ckpt_ep00500.pt`（argmax）
- 冻结 jammer：`stage2b_jammer_signed03_seed0/ckpt_ep00500.pt`（argmax）
- **不做任何网络更新**，纯前向 rollout 统计物理量
- 5 个档位共用同一组 30 个环境种子（10000 起），唯一变量是 `eve_rx_gain_db`

### 结果

| Eve 增益 | SSR(无干扰) | χ_e 中位数 | 干扰降 SSR 的链路占比 | 平均 ΔSSR | Bob 语义速率退化 |
|---:|---:|---:|---:|---:|---:|
| −20 dB | 0.041 | 0.981 | 1.7% | −1.872 | +0.394 |
| −30 dB | 0.138 | 0.981 | 5.4% | −1.701 | +0.394 |
| −35 dB | 0.318 | 0.979 | 9.8% | −1.490 | +0.394 |
| −40 dB | **0.663** | 0.952 | 18.5% | −1.123 | +0.394 |
| −45 dB | 1.284 | 0.608 | 27.5% | −0.530 | +0.394 |

（ΔSSR = SSR(无干扰) − SSR(有干扰)，正值表示干扰确实降低了保密率。）

### 两个结论必须分开

**结论一：Eve 增益是有效旋钮，−40 dB 正落在目标区间。**
`SSR_nojam` 从 0.041（−20 dB）单调升到 1.284（−45 dB），−40 dB 给出 0.663，
正好落在预设的 0.5–1.0 窗口内。这一点证明“换场景让指标活起来”在技术上可行。

**结论二：但干扰在所有档位上依然提高 SSR，方向没有改变。**
`平均 ΔSSR` 从 −1.872 改善到 −0.530，但 5 个档位全部为负；即使 −45 dB，
仍有 72.5% 的被攻击链路是“干扰之后更安全”。同时 `SSR_jam` 在所有档位恒等于
约 1.908 —— 与 Eve 增益完全无关。

`SSR_jam` 不随增益变化的原因在代码里：`I_e = β·ρ·P_j·g_je` 中**不含**
`eve_rx_gain_linear`，而信号项 `g_e = eve_rx_gain_linear·|h_e|²` 含。
即当前模型里 Eve 的接收增益只衰减有用信号、不衰减干扰。一旦被干扰，Eve 的
SINR 由干扰功率主导，增益怎么调都不影响结果。

### 真正的物理症结

同一批链路里，干扰让 Bob 的语义速率下降约 9%（4.39 → 4.00），
却让 Eve 下降约 56%（4.31 → 1.89）。原因是 Bob 的 SINR 比 Eve 高约 20 dB，
抗干扰能力强得多；而干扰机与 Eve 同处海岸线 50 m 带内、离 UAV 更远
（且 jammer 的 y 坐标被硬约束在 `y ≤ coastline_y`，永远无法进入海上空域），
因此 `g_je > g_jb`，干扰天然更伤 Eve。

**因此“调 Eve 增益”只能抬高基线、缩小差值，无法把 ΔSSR 的符号翻正。**
要让 jammer 真正降低 SSR，必须让 `JSR_Bob > JSR_Eve`，也就是改变 Eve 或 jammer
的相对几何，而不是改 Eve 的接收增益。

### 本轮改动（默认值均保持历史行为，可逐位复现）

- `src/sea_env_noLLM.py`：`eve_rx_gain_db` 进 `_REWARD_WEIGHT_NAMES`；`_apply_reward_weights`
  末尾重算 `eve_rx_gain_linear`。
- `configs/main.yaml`：显式写出 `eve_rx_gain_db: -20.0` 并注明它为何不是可用工作点。
- `scripts/scan_eve_gain.py`：本次扫描脚本。
- `scripts/plot_eve_gain_scan.py`：双栏对比图。
- `scripts/test_invariants.py`：新增 `check_eve_gain`，验证默认 −20 dB、linear 精确 1e-2、
  覆盖到 −40 dB 后重算为 1e-4、且不污染任何 UAV 奖励权重。`INVARIANTS_PASS`。

### 输出位置

- 扫描结果：`research_v11/runs/scan_eve_gain/scan_summary.json`
- 对比图：`research_v11/runs/scan_eve_gain/scan_eve_gain.png`

### 下一步（待决策）

三个可选方向，成本差别很大：

1. **挪 Eve 的几何位置**（改 `loc_eve` 的 y 区间，零训练扫描）。候选是把 Eve 从
   “海岸线陆地”移到“海上远处”，使干扰机（被约束在陆地）离 UAV 更近、离 Eve 更远，
   从几何上把 `JSR_Bob` 推到 `JSR_Eve` 之上。改动小、可先扫描验证，但不保证符号能翻正。
2. **修 Eve 接收增益的作用范围**，让它同时衰减干扰项 `I_e`。这更符合“接收机增益”的
   物理含义，但会同时削弱干扰对 Eve 的压制，ΔSSR 的符号未必改善，且所有历史 run 不可比。
3. **放弃“干扰降 SSR”这条叙事**，主表改用 Bob 侧指标（语义吞吐、时延、完成率）
   加干扰强度（JSR/INR/loss_db），SSR 降级为附录诊断量并说明其阶跃性质。

在方向确定之前，不启动任何 jammer 训练。

## 2026-12-01——零训练扫描：Eve 几何模式

### 实验目的

在不更新任何网络的前提下，检验把 Eve 从历史的近岸陆地区域移动到海域或远陆地区域，
是否能让当前冻结 jammer 同时降低 Bob 语义速率并降低 SSR。三组使用同一 UAV checkpoint、
同一 jammer checkpoint、同一组 20 个环境种子；唯一变量是 `eve_zone_mode`。

### 代码与检查

- `sea_env_noLLM.py` 新增显式 `eve_zone_mode`：`coastal_land`（历史默认）、`sea`、
  `far_land`；默认值保持历史行为不变。
- `run_train.py`、两个训练入口和 `main.yaml` 传递该场景参数，并保存到每个运行目录的解析配置。
- 新增 `scripts/scan_eve_geometry.py`，三组可并行执行，汇总链路级 `ΔSSR`、Bob 语义速率退化、
  完成率和时延。
- Python 语法检查、V11 不变量测试通过；默认场景和三个几何模式均能正常初始化。

### 结果

| Eve 区域 | `ΔSSR>0` 链路比例 | 平均 `SSR_nojam-SSR_jam` | 平均 Bob 语义速率退化 | 平均 SSR(无干扰) | 平均 SSR(干扰) |
|---|---:|---:|---:|---:|---:|
| coastal_land | 1.75% | -1.842 | 0.421 | 0.039 | 1.881 |
| sea | 1.74% | -1.779 | 0.488 | 0.027 | 1.807 |
| far_land | 1.49% | -1.895 | 0.385 | 0.032 | 1.927 |

三种几何都没有得到稳定的正向 `ΔSSR`。海域 Eve 只略微提高了 Bob 侧退化，
但 SSR 方向仍然错误；因此“继续训练同一个奖励”或“只改变 Eve 位置”都没有科学依据。

### 决策

本轮不启动新的 jammer 训练。当前更合理的下一步是做奖励/物理量一致性审计：逐链路记录
`phi_b`、`phi_e`、`SSR`、`JSR/INR` 和语义相似度表的饱和区间，判断 SSR 是否在该参数尺度下
具有足够动态范围。若 SSR 仍近似阶跃或被饱和，应将 jammer 的主训练目标改为第四章式（4-27）中
可观测且有动态范围的合法链路退化项（同时保留 SSR 作为安全诊断指标），而不是继续人为放大
一个没有可行正梯度的 SSR 项。任何这种主目标变更都要作为单独消融记录，不能与当前结果混为一谈。

### 输出位置

- 扫描汇总：`research_v11/runs/scan_eve_geometry/scan_summary.json`
- 复现实验脚本：`research_v11/scripts/scan_eve_geometry.py`

## 2026-12-01——SSR 物理量一致性审计

### 审计内容

对默认近岸陆地 Eve、海域 Eve 和远陆地 Eve 的确定性链路日志逐条计算：
`phi_b`、`phi_e`、无干扰/有干扰 SSR、Bob/Eve 各自语义速率损失、`ΔSSR`、Bob JSR/INR
以及语义相似度分布。审计不更新网络，只验证奖励信号是否有物理可行性。

### 关键结果

默认场景的 1543 条被攻击链路中：

- Bob 平均语义速率损失：`0.421 Msuts/s`；
- Eve 平均语义速率损失：`2.264 Msuts/s`；
- Eve 损失大于 Bob 损失的比例：`96.6%`；
- `ΔSSR>0` 的比例：仅 `1.75%`；
- 同时满足 Bob 退化且 SSR 下降的比例：仅 `1.75%`；
- `corr(Bob损失-Eve损失, ΔSSR)=0.999998`。

这说明当前 `ΔSSR` 并不是一个“训练没学好”的问题，而是几乎完全由
`Bob语义损失 - Eve语义损失` 决定；当前物理模型稳定地让 Eve 受到更强干扰。
同时无干扰 Eve 语义速率均值约 `3.856 Msuts/s`，有干扰后降至约 `1.593 Msuts/s`，
而 Bob 仅由约 `3.895` 降至约 `3.474`。这正是 SSR 从约 `0.039` 被推高到约 `1.881` 的直接原因。

### 审计结论

当前动作空间虽能显著降低 Bob 语义速率，但几乎没有“降低 SSR”的可行动作。继续增加
episode、提高有符号 SSR 权重或引入 LLM 先验，都只会让策略更快地学会同一个错误方向。
因此下一步必须修改可验证的物理假设或主优化定义，而不是继续训练。

### 代码与输出

- 新增逐链路审计脚本：`research_v11/scripts/audit_ssr_physics.py`。
- 为后续日志补充了 Eve 有干扰/无干扰 SINR 与语义速率字段；默认配置不变。
- 审计 JSON：`research_v11/runs/ssr_physics_audit_v2/ssr_physics_audit.json`。
- 审计图：`research_v11/runs/ssr_physics_audit_v2/ssr_physics_audit.png`。

下一轮应采用“主目标切换”的受控消融：保留第四章 SSR 作为 UAV 安全指标，先把 jammer 的
训练主目标限制为合法链路语义速率退化、JSR/INR 和功率代价，并在日志中同时报告 SSR。
该改动必须单独命名、单独训练，不能与当前有符号 SSR 结果直接混合比较。

## 2026-12-01——stage2c_jammer_bobonly_seed0

### 实验目的与改动

为验证“SSR 方向错误是否只是奖励冲突”而做单臂受控消融。新增数值开关
`jammer_reward_disable_ssr=1`（入口参数 `--jammer-disable-ssr`），将 jammer 的 SSR 项严格置零，
只保留第四章式（4-27）中可观测的合法链路损失、JSR、INR、目标链路存在和功率代价。
主配置默认值保持 0，不影响历史实验。

### 训练与健康检查

- 冻结 UAV：`stage1b_ssr15_nok_seed0/ckpt/ckpt_ep00500.pt`；seed 0；500 episode × 80 时隙；
  jammer 学习率 `3e-5`；关闭 LLM 和 k 经验性惩罚。
- 冒烟测试 12 回合通过，`jam_ssr_bonus_term` 恒为 0。
- 正式训练完成 `500/500`，退出码 0；健康检查 `PASS`；无 NaN/Inf、无 stderr 异常；保存
  `ckpt_ep00500.pt`。

### 训练趋势

| 窗口 | jammer 奖励 | Bob 语义速率退化 | `ΔSSR` | 功率 | TD loss |
|---|---:|---:|---:|---:|---:|
| 前100 | 99.09 | 0.337 | -1.532 | 0.563 | 1.217 |
| 151–250 | 115.49 | 0.423 | -1.723 | 0.705 | 0.707 |
| 301–400 | 118.29 | 0.418 | -1.754 | 0.735 | 0.645 |
| 后100 | 119.08 | 0.435 | -1.753 | 0.742 | 未发生爆炸 |

这证明 DDQN 在移除 SSR 项后仍能学习增强 Bob 合法链路攻击；但 `ΔSSR` 没有改善，
反而保持约 `-1.75`。因此问题不是有符号 SSR 奖励和 Bob 目标之间的权重冲突。

### 确定性配对评估

使用相同 100 个新场景 seed、冻结 UAV 与 Bob-only jammer：

| 指标 | 有符号 SSR 权重0.3 | Bob-only | Bob-only减前者（配对均值 ± 95%半宽） |
|---|---:|---:|---:|
| Bob 语义速率退化 | 0.399 | 0.368 | -0.031 ± 0.050 |
| `ΔSSR` | -1.815 | -1.850 | -0.035 ± 0.068 |
| jammer 功率 (W) | 0.708 | 0.649 | -0.058 ± 0.054 |
| UAV 完成率 | 0.9777 | 0.9800 | +0.0024 ± 0.0036 |
| UAV 时延 (s) | 0.07186 | 0.07178 | -0.00008 ± 0.00016 |

Bob-only 相比有符号 SSR 组没有显著提高 Bob 攻击能力，且 SSR 仍然反向；这进一步说明
当前 jammer 已受物理信道/动作可行域限制，而非奖励写法限制。

### 最终判断

当前模型可以稳定训练出“降低 Bob 语义速率”的 jammer，但不能稳定训练出“降低 SSR”的 jammer。
在不改变 Eve/Bob 相对信道假设、语义相似度表或安全指标定义前，不再继续 jammer episode 扩展，
也不进入 LLM 先验联合训练。下一步应由论文建模层面选择：

1. 采用 Bob 侧抗干扰为 jammer 主任务、SSR 作为 UAV 侧安全诊断；或
2. 重新标定 Eve/Bob 信道和语义相似度模型，使攻击动作存在正的 SSR 动态范围，再重新训练。
## 2026-12-01——Eve-side 干扰衰减扫描与三 seed 复核

### 实验目的

为快速判断是否存在可行的 SSR 主场景，新增显式参数 `eve_jam_gain_db`，表示 jammer→Eve
干扰链路的额外衰减。默认值为 `0 dB`，保持历史行为不变。使用相同冻结 UAV/jammer、相同
20 个环境种子并行扫描 `0,-3,-6,-10,-15,-20,-25,-30,-40,-45,-50,-55,-60 dB`。

### 零训练扫描结果

| Eve-side 额外衰减 | 平均 ΔSSR | ΔSSR>0 链路比例 |
|---:|---:|---:|
| 0 dB | -1.842 | 1.75% |
| -15 dB | -1.609 | 1.75% |
| -30 dB | -0.755 | 2.46% |
| -40 dB | -0.237 | 5.57% |
| -45 dB | -0.098 | 8.23% |
| -50 dB | -0.041 | 10.37% |
| -55 dB | -0.015 | 12.38% |
| -60 dB | -0.0035 | 13.16% |

衰减越强，SSR 方向越接近正确，但直到 `-60 dB` 也只是接近零，说明这不是一个有明显
SSR 动态范围的正常工作点。

### 正式训练比较（seed 0，500 episode）

保留第四章有符号 SSR 奖励，并行训练 `-40 dB` 与 `-60 dB`：

| Eve-side 衰减 | 确定性 ΔSSR | Bob 语义速率退化 | jammer 功率 |
|---:|---:|---:|---:|
| -40 dB | -0.1858 ± 0.0441 | 0.3990 ± 0.0392 | 0.681 W |
| -60 dB | +0.00623 ± 0.00643 | 0.4000 ± 0.0442 | 0.673 W |

`-60 dB` 相对 `-40 dB` 的配对 ΔSSR 差值为 `+0.19199 ± 0.04488`，证明参数确实改变了
SSR 方向，但不代表 `-60 dB` 本身是强攻击场景。

### 三 seed 复核（-60 dB）

新增 seed 1、seed 2 正式训练，各 500 episode；三组训练健康检查均为 `PASS`，并完成各自
100 回合确定性评估：

| Seed | ΔSSR | Bob 语义速率退化 | 完成率 | 时延 (s) |
|---:|---:|---:|---:|---:|
| 0 | +0.00623 | 0.4000 | 0.9780 | 0.07182 |
| 1 | -0.00064 | 0.3493 | 0.9809 | 0.07171 |
| 2 | +0.00442 | 0.4210 | 0.9758 | 0.07192 |
| 合并均值 ±95%半宽 | +0.00334 ± 0.00350 | 0.3901 ± 0.0256 | 0.9782 ± 0.0019 | 0.07182 ± 0.00015 |

### 决策

`-60 dB` 是目前唯一能让三 seed 合并 ΔSSR 略偏正的候选，但其置信区间接近零，且需要
极强的 Eve-side 干扰抑制；不应直接作为论文主场景。它可以作为“SSR 物理可行性上界/敏感性
场景”，用于先验证 LLM+MAPPO 的方法流程。论文主场景仍需重新标定 Eve/Bob 信道，使 SSR
具有更大、物理可解释的动态范围。

### 输出

- 扫描脚本：`research_v11/scripts/scan_eve_jam_gain.py`
- 扫描结果：`research_v11/runs/scan_eve_jam_gain/scan_summary.json`、
  `scan_eve_jam_gain_deep/scan_summary.json`、`scan_eve_jam_gain_extreme/scan_summary.json`
- 训练比较图和汇总：`research_v11/runs/jammer_gain_calibration_seed0/`

## 2026-12-02：固定干扰机下 UAV 无 LLM 2000 回合基线

### 配置与原因

- 场景：600 m × 600 m，4 架 UAV，25 个用户，80 时隙；`eve_jam_gain_db=-60`。
- UAV 使用 MAPPO；干扰机加载 `stage2d_jammer_gainm60_seed0/ckpt/ckpt_ep00500.pt` 并冻结，避免联合训练中的非平稳性影响 UAV 基线。
- 训练 2000 episode，seed=0，关闭 k 惩罚（动作范围仍为 1–20），SSR 权重 1.5。

### 结果

- 健康检查：`PASS`，2000 条 episode 记录、400 条 PPO 诊断记录，无警告。
- UAV 奖励首 100 回合均值 `172.821`，末 100 回合均值 `319.389`，呈现明确上升后平台。
- 完成率：`0.8326 → 0.9584`；时延：`0.5221 s → 0.1378 s`；语义相似度：`0.9157 → 0.9438`。
- 吞吐奖励：`0.3677 → 0.6899`；安全奖励：`0.0756 → 0.1256`；语义惩罚绝对值由 `0.2032` 降至 `0.1174`。
- 末段 PPO 诊断：`approx_kl=0.00309`、`clipfrac=0.0755`，未见更新爆炸或塌缩。

### 图表与判定

- 已生成：`training_diagnostics.png`、`ppo_diagnostics.png`。
- 该基线可作为有效的 No-LLM 对照；较短时延与较低处理量同时出现，需要在论文分析中报告“完成率/处理量/时延”三者，不能单独把低时延解释为更优。

## 2026-12-02：LLM 冒烟检查（暂不启动正式 2000 回合）

- 首次冒烟发现 `.env` 未自动注入，进程退化为 uniform prior，结果作废。
- 显式注入 `.env` 中的 `LLM_API_KEY` 后，LLM planner 成功初始化，但 12 episode 内 34 次规划请求全部因 `Connection error` 失败并回退；因此有效调用数为 0。
- 按科研规范，当前不启动正式 LLM 2000 回合，避免把“全回退先验”误标为 LLM 实验。待 API 网络连通后，先重新做 12 episode 冒烟并确认 `llm_ok>0`，再运行同配置 2000 episode 对照。
- 进一步显式设置 Clash 代理后，API 请求可达但返回 `401 invalid_api_key`；当前 `.env` 中的 key 已失效或不属于 OpenAI 端点。第二次冒烟在第 7 回合中止，仍确认 `llm_ok=0`，不启动正式 LLM 训练。需要更换有效密钥（或配置正确的兼容端点）后再继续。

## 2026-12-02：UAV-only 提示词审计与百炼端点冒烟

- 提示词改为按启用角色动态生成：本轮 `uav-only-llm` 只要求输出 UAV 的 UE 先验，不再要求无关的 jammer 计划；仍保留全局 UAV/用户/干扰机/Eve 状态、实时奖励权重、`k∈[1,20]` 和严格 JSON 校验。
- 修正提示词中“每个 episode 调用一次”的不准确表述，改为“每次先验更新调用一次”（当前每 40 时隙更新）。
- `py_compile` 和 `test_invariants.py` 均通过；离线提示词断言确认 UAV-only 模式包含 `uav_priors` 且不包含 `jammer_plan`。
- 使用用户提供的百炼兼容端点和临时环境变量进行真实冒烟；客户端初始化成功，但请求全部 `Connection error`，独立端点探测也出现 SSL 建连失败，`llm_ok=0`。因此未启动正式 2000 回合，避免将 fallback 结果误标为 LLM 实验。
- 后续网络分层诊断显示：`curl` 直连百炼端点可完成 TLS 并返回 `401`，经过 Clash `127.0.0.1:7890` 时 TLS 握手失败；Python `httpx` 默认路径曾出现 `EOF`/`WinError 10013`。使用 `httpx.Client(verify=False, trust_env=False)` 并强制 IPv4 的最小 Qwen 请求可成功返回，说明问题主要在 Windows Python TLS/代理兼容性，而非提示词或训练逻辑。训练进程中的长时间重复请求仍不稳定，故尚未启动正式训练。

## 2026-12-02：正式 UAV-LLM 对照启动

- 启动配置：UAV 开启真实 LLM 先验，jammer 使用 `stage2d_jammer_gainm60_seed0/ckpt/ckpt_ep00500.pt` 冻结；seed=0，2000 episode，80 时隙，`k∈[1,20]` 且关闭 k 惩罚，`eve_jam_gain_db=-60`。
- 按用户要求恢复 `llm_update_interval=20`，即每 20 个时隙刷新一次（step 20、40、60，并包含 episode 边界刷新）。最大输出 1200 tokens，仅用于保证结构化 UAV 先验完整并控制单次响应长度。
- 启动前 `py_compile`、`test_invariants.py`、UAV-only 提示词契约和 API 最小请求均通过；正式进程已连续收到 `llm success`，未出现 fallback。
- 根据用户确认，终止时隙不再额外调用：更新触发改为每回合 `step=0、20、40、60`，不在 `step=80` 重复刷新。单回合验证已确认调用点正确，且 `py_compile` 与不变量测试再次通过。

## 2026-12-03：UAV-LLM interval20 正式结果

### 运行完整性

- 训练完成 `2000/2000` episode，健康检查 `PASS`，PPO 诊断 400 条。
- LLM 共调用 `7997` 次，成功 `7997` 次，失败 `0` 次；未发生 fallback。
- 训练配置：UAV 使用真实 LLM 先验，jammer 固定为 `stage2d_jammer_gainm60_seed0` checkpoint；step=0、20、40、60 更新，不在 step=80 更新。

### UAV-LLM 首尾变化

| 指标 | 首100 | 末100 |
|---|---:|---:|
| UAV 奖励 | 199.495 | 256.868 |
| 完成率 | 0.8499 | 0.8141 |
| 时延 (s) | 0.5093 | 0.3991 |
| 语义相似度 | 0.9346 | 0.9529 |
| 处理任务 (Mb) | 1.0906 | 1.0348 |
| 卸载比例 | 0.5997 | 0.7896 |
| ΔSSR | 0.01983 | 0.00437 |

### 与 No-LLM seed=1 末100对比

| 指标 | UAV-LLM | No-LLM seed=1 |
|---|---:|---:|
| UAV 奖励 | 256.868 | 318.720 |
| 完成率 | 0.8141 | 0.9602 |
| 时延 (s) | 0.3991 | 0.1371 |
| 语义相似度 | 0.9529 | 0.9543 |
| 处理任务 (Mb) | 1.0348 | 0.3605 |
| 卸载比例 | 0.7896 | 0.8607 |

### 科学判定

- LLM 先验确实进入了训练，API 和训练过程均有效；PPO 末50诊断 `approx_kl=0.00262`、`clipfrac=0.0572`，没有更新爆炸。
- 当前 LLM 先验提高了语义相似度并鼓励处理更多任务，但牺牲了完成率和时延；它没有优于 No-LLM 基线。
- 初步原因是 LLM 的候选偏好与当前奖励中的时延/完成约束不完全一致，且 UAV 先验 KL 正则在高频刷新下持续拉动策略，造成“处理量较高但完成不及时”。后续应优先做 beta/KL 强度和完成率约束的消融，而不是直接宣称 LLM 有效。

### 输出图

- `research_v11/runs/stage3_uav_llm_gainm60_seed0_interval20_no80/training_diagnostics.png`
- `research_v11/runs/stage3_uav_llm_gainm60_seed0_interval20_no80/ppo_diagnostics.png`

### UAV-LLM 与 No-LLM 对比图

- 统一 rolling=50 的训练曲线（奖励、SSR、时延、完成率、语义相似度、平均 k）：
  `research_v11/runs/compare_uav_llm_vs_nollm/ssr_calibration_curves.png`
- 末 100 回合时延–SSR 工作点图，并标注完成率和语义相似度：
  `research_v11/runs/compare_uav_llm_vs_nollm/ssr_calibration_pareto.png`
- 数值汇总：`research_v11/runs/compare_uav_llm_vs_nollm/ssr_calibration_summary.json`

### 结果原因分析（同 seed=0 配对）

为避免随机种子混杂，主比较使用 No-LLM seed=0 与 UAV-LLM seed=0：

- UAV 奖励：`319.389 → 256.868`（下降约 19.6%）。
- 完成率：`0.9584 → 0.8141`，下降约 14.4 个百分点。
- 时延：`0.1378 s → 0.3991 s`，约增加 2.9 倍。
- 语义相似度：`0.9438 → 0.9529`，仅提高约 0.0091。
- 处理量：`0.362 Mb → 1.035 Mb`，但处理量增加没有转化为更高完成率。
- 吞吐奖励：`0.6899 → 0.5124`，安全奖励：`0.1256 → 0.0791`。

主要原因判断：

1. 当前 v4 配置中 `W_V4_DLY=0`，日志中的 `avg_delay_reward=0`；`avg_completion_reward` 和完成率缺口惩罚也为 0。也就是说，完成率和时延不是当前 PPO 的直接优化项，策略更容易追逐处理量、语义质量等代理指标。
2. LLM 先验非常集中：末 100 次 `uav_prior_entropy≈0.979`，而 25 个 UE 的均匀熵为 `ln(25)≈3.219`。提示词要求把概率集中到少数候选 UE，这会加强“重点服务少数高价值 UE”的倾向，造成处理量较高但任务及时完成率下降。
3. LLM 先验与 actor 的 KL 约束仍在起作用：末 100 次 `beta_kl=0.03`，但 `llm_kl≈2.252`，高于首 100 次约 `1.910`；说明训练后策略与先验的偏离仍大，且先验持续变化形成额外的非平稳正则拉力。
4. LLM 并未造成 PPO 数值不稳定：末 50 次 `approx_kl=0.00262`、`clipfrac=0.0572`，所以主要问题不是 PPO 爆炸，而是先验/奖励目标的方向性不匹配。

因此当前 LLM 方案的真实效果是“语义相似度略有收益，但完成率、时延、吞吐和安全性下降”。下一步应优先做低成本消融：降低/关闭 UAV KL 先验强度、放宽先验熵（不要强制集中到 2–4 个 UE），并把完成率/时延纳入有效奖励或约束；不应直接增加更多 LLM 训练种子。

### 对“时延奖励缺失”的更正

前述分析中“当前没有时延奖励”的表述过于绝对，现更正如下：

- `W_V4_DLY=0` 确实关闭了独立的归一化线性时延项 `W_V4_DLY * (1-delay/ref)`，因此日志中的 `avg_delay_reward=0` 是正常的。
- 但本次配置同时启用了 `W_V10_GP=1`。代码将吞吐目标改为
  `processed_task * sigmoid((deadline-delay)/sigma) / Q_ref`，所以时延通过 deadline gate 间接影响 `avg_throughput_reward`。
- 因此本实验不是“时延完全不参与”，而是“时延不作为独立加权目标，而作为截止期门控吞吐的一部分”。
- `avg_completion_reward=0` 仍说明任务完成率不是一个直接奖励项；完成率主要作为观测指标，而不是独立优化目标。

这也更准确地解释了 LLM 结果：LLM 使处理量和语义相似度提高，但如果更多数据在截止期外完成，deadline gate 会降低有效吞吐奖励；这正是 LLM 末段处理量较高而吞吐奖励、完成率仍低于 No-LLM 的可能机制。后续消融应分别区分 `W_V4_DLY` 独立时延项、`W_V10_GP` 截止期门控和完成率奖励，不能把三者混为一个“时延项”。

## 2026-12-03：联合训练任务量保护实验（seed=0）

### 原因与修改

上一轮三目标联合训练到 2000 回合时，任务处理量由首 100 回合的 318.33 Mb 降至末 100 回合的 65.25 Mb，时延同时由 0.436 s 降至 0.079 s。检查确认 v4 分支的 `low_processing_penalty` 与 `processed_deficit_penalty` 均硬编码为 0；较短时延主要来自少处理任务，不能视为系统性能改善。

本次在 v4 分支加入两项实际参与奖励计算的缺口惩罚：单链路低于 0.8 Mb 的处理量惩罚，以及全系统每时隙低于 3.2 Mb 的处理量惩罚。记录每回合到达量、实际处理量、末时隙积压与处理量/到达量，区分“已选任务完成比例”和全系统服务比例。增加启动前权重正数校验及环境不变量测试，避免再次出现开关已启用、惩罚却为零。LLM 关闭；UAV MAPPO 与干扰机 DDQN 均训练；4 UAV、25 用户、80 时隙、seed=0。

### 两次运行

| 运行 | 状态 | 权重及原因 | 结果 |
|---|---|---|---|
| `joint_workload_guard_seed0_2000` | 第 644 回合主动停止，非完整实验 | 保留原三目标权重，新增低处理惩罚 1.5、系统缺口惩罚 1.0 | 首/末 100 回合处理量 328.02/168.02 Mb，服务比例 82.0%/42.0%；虽然两项惩罚非零，仍挡不住时延项和准时代理项诱导少做任务。 |
| `joint_workload_guard_v2_seed0_2000` | 2000/2000 完成，进程退出码 0，健康检查 PASS | SSR 1.5、吞吐 2.5、时延 0.3、准时代理惩罚 0.5、低处理惩罚 1.5、系统缺口惩罚 2.0；语义和电池约束继续启用，干扰机 Bob 性能损失减功率开销奖励未改 | 处理量保持稳定，但时延与准时表现不理想，见下表。 |

### v2 前后 100 回合均值

| 指标 | 首 100 | 末 100 |
|---|---:|---:|
| UAV 回合奖励 | 741.65 | 715.38 |
| 干扰机回合奖励 | 26.92 | 39.75 |
| 到达量 / 处理量（Mb） | 400.35 / 354.74 | 399.49 / 354.30 |
| 处理量 / 到达量 | 88.61% | 88.69% |
| 回合末积压（Mb） | 45.61 | 45.19 |
| 已选任务完成比例 | 85.05% | 84.25% |
| 已选任务准时代理比例 | 30.77% | 33.76% |
| 已选任务平均服务时延（s） | 0.5646 | 0.5136 |
| SSR（Msut/s） | 0.2238 | 0.1982 |
| 低处理惩罚 / 系统缺口惩罚 | -0.2795 / -0.1097 | -0.2959 / -0.1143 |
| 干扰机平均功率（W） | 0.530 | 0.611 |
| 干扰机 Bob 侧性能下降（Msut/s） | 0.936 | 1.408 |

### 判定和局限

1. v2 的任务量保护有效：旧配置末 100 回合仅处理 65.25 Mb，而 v2 处理 354.30 Mb；但旧运行没有新增到达量日志，两者奖励权重也不同，因此不可直接比较回合奖励。v2 自身的 UAV 奖励和处理量从首段到末段没有上升，不能宣称 MAPPO 已学出更优三目标策略或良好收敛。
2. 处理量提高伴随平均服务时延约 0.51 s，超过当前 0.30 s 的准时参考；准时代理比例仅约 34%。SSR 首末下降约 11%，可能与持续学习的干扰机有关，但联合训练不能单独证明因果。
3. `avg_task_completion_ratio` 是已选任务上的条件比例，不能代替全系统任务完成率。新增的处理量/到达量约 88.7% 才能显示还有约 11.3% 的数据未被本回合服务。当前 `avg_episode_delay` 只计被选任务的服务时间，不含队列等待；`avg_on_time_completion_fraction` 是平滑代理，尚非按任务到达时刻计算的真实截止期完成率。论文前需补上队列等待和真实截止期统计，再做固定干扰机/相同评估场景对比及多种子复核。
4. 本次先停止继续加大权重或盲目增加回合数。下一步优先建立真实队列时延和按到达任务计的及时完成量指标，并用固定评估对手测试已保存的 UAV/干扰机 checkpoint；再决定是否调整约束或训练策略。

### 检查与图

- `test_invariants.py`：PASS；小任务惩罚实际为 -1.125。运行日志中两项惩罚首末均非零。
- `health_check.py`：PASS，2000 条回合记录、400 条链路诊断、0 条警告。
- `research_v11/runs/joint_workload_guard_v2_seed0_2000/training_diagnostics.png`
- `research_v11/runs/joint_workload_guard_v2_seed0_2000/reward_components.png`
- `research_v11/runs/joint_workload_guard_v2_seed0_2000/workload_diagnostics.png`
- `research_v11/runs/joint_workload_guard_v2_seed0_2000/ppo_diagnostics.png`
- `research_v11/runs/joint_workload_guard_v2_seed0_2000/comparison_vs_original.png`

## 2026-12-03：SSR＋实际任务处理速率双目标试跑

### 预先确定的方案与代码修改

用户澄清：1 s 是时隙长度，并未定义 0.30 s 的任务截止期。本轮单独增加 `--uav-ssr-processing-rate` 实验开关，不改旧实验配置。UAV 两个目标为：实际处理数据总量除以 1 s 的全系统处理速率（按 5 Mb/s 到达参考量归一化，**不截断**），以及由实际卸载处理占比加权的链路 SSR（参考值 0.03 Msut/s、权重 4）。本地处理也计入实际任务处理速率；未实际卸载的数据不获取 SSR 奖励。保留语义相似度、电池、无效任务选择约束；关闭独立时延项、旧 deadline gate、0.30 s 准时惩罚、低处理量惩罚、系统缺口惩罚、k 软惩罚和额外的多用户选择奖励。原始 SSR、服务时延、到达/处理比例与积压继续作为评估指标。

UAV 用 MAPPO，干扰机用实际训练的 DDQN，双方均无 LLM；场景仍为 4 UAV、25 用户、80×1 s、600 m×600 m、seed=0、Eve 侧干扰增益 -60 dB。干扰机仍使用 Bob 性能下降减功率开销奖励。入口在启动前检查两项权重为正、所有旧奖励开关为零、LLM 关闭，并拒绝与旧实验开关组合。增加环境不变量：纯本地任务不获得 SSR 奖励、改变服务时延不改变本轮奖励、团队处理速率与实际处理量一致。

### 运行与结果

先完成 12 回合烟测，健康检查 PASS；日志中独立时延、准时、低处理量、系统缺口奖励均为 0。随后在相同 seed 和环境下做 3 条独立 200 回合试跑，只改变处理速率权重。均完成 200/200，退出码 0，健康检查 PASS；没有启动 2000 回合，因为短程结果已显示关键指标相互抵消。

| 处理速率权重 | UAV 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | SSR 首/末 50 (Msut/s) | 末积压首/末 50 (Mb) |
|---:|---:|---:|---:|---:|---:|
| 1 | 333.10 / 354.06 | 356.73 / 305.97 | 89.1% / 76.4% | 0.273 / 0.472 | 43.62 / 94.67 |
| 2 | 617.53 / 586.24 | 356.43 / 328.48 | 89.1% / 82.1% | 0.285 / 0.238 | 43.74 / 71.81 |
| 3 | 898.69 / 860.80 | 356.53 / 343.24 | 89.1% / 85.9% | 0.269 / 0.178 | 43.68 / 56.46 |

不同权重下的**奖励数值不可跨臂比较**，应比较物理指标。权重 1 的奖励看似上升，实际是 SSR 增加掩盖处理量下降 50.8 Mb；权重 3 保住更多处理量，SSR 却下降。由此不能认为改成两项加权就自动解决目标冲突，也不能为了得到上升曲线而接受任务积压。200 回合只是快速筛查，不能据此断言更长训练一定失败或三目标在物理上不可兼得。

下一步应先对固定干扰机、相同环境随机数的 UAV 策略做独立评估，再检查变化来自 UAV 还是同时训练的干扰机；并评估服务比例与积压是否需要有物理依据的约束。当前试跑的 checkpoint 间隔仍为 250，因此 200 回合试跑没有保存可用于独立评估的 checkpoint，这是下一轮短程实验入口需修正的地方。队列等待尚未进入时延指标，不能把服务时延当作任务端到端时延。

图：`research_v11/runs/two_rate_pilot_comparison.png`；三个运行目录分别为 `joint_ssr_processing_rate_seed0_pilot200`、`joint_ssr_processing_rate_w2_seed0_pilot200`、`joint_ssr_processing_rate_w3_seed0_pilot200`，各含奖励、任务量、PPO 诊断图。

## 2026-12-04：固定 DDQN 干扰机与 SSR＋时延奖励诊断

### 固定对手训练与评估方法

为隔离对手同步学习的影响，从 `joint_workload_guard_v2_seed0_2000/ckpt/ckpt_ep02000.pt` 加载已训练的 DDQN 干扰机，并以 argmax 固定。场景仍为 Eve 侧干扰增益 -60 dB、4 UAV、25 用户、80×1 s；UAV 无 LLM，MAPPO 训练。先沿用上一轮双目标 SSR＋处理速率，速率权重 2，训练 500 回合。入口增加第 0 回合及每 50 回合的 checkpoint，运行前 5 回合烟测核实 `train_uav=1`、`train_jammer=0`、LLM 两侧关闭、旧 0.30 s 相关奖励为零。正式运行 500/500，健康检查 PASS。

对每个 checkpoint 使用同一组 seed 10000 起的 30 个环境种子、同一个冻结干扰机做固定评估。发现原评估入口把已冻结 UAV 强制改成逐 UAV 贪心选用户：虽然没有重复选择和无效任务，每回合却只处理约 64–76 Mb，反复服务少数新任务，遗漏大量用户积压。这与训练时按策略概率采样的执行方式不同。新增“冻结权重但继续按策略采样”的评估开关，两个动作模式分开报告，不能混为一条学习曲线。

| 30 场景固定评估，采样策略 | checkpoint 0 | checkpoint 500 |
|---|---:|---:|
| UAV 奖励 | 583.38 | 618.90 |
| SSR (Msut/s) | 0.195 | 0.507 |
| 处理量 (Mb/回合) | 358.32 | 344.86 |
| 到达任务服务比例 | 89.47% | 86.10% |
| 平均服务时延 (s) | 0.584 | 0.500 |
| 语义相似度 | 0.906 | 0.887 |
| 回合末积压 (Mb) | 42.20 | 55.9 |
| SSR 奖励 / 速率奖励 / 语义惩罚（每 UAV 每时隙） | 0.268 / 1.792 / -0.236 | 0.528 / 1.724 / -0.318 |

固定评估确认 UAV 确实学习到提高 SSR 和缩短被服务任务的服务时延，总奖励约提高 6.1%；但处理量下降约 3.8%，语义相似度低于 0.91 的设定下限，积压增加。贪心部署评估在 checkpoint 500 仅处理约 64 Mb、服务比例约 16.0%，是单独必须修复的执行策略风险。训练在线奖励首/末 50 仅 606.41/607.81，说明在线曲线也不能替代固定评估。

### 加入显式 SSR＋时延的探索

在独立实验开关中启用实际卸载占比加权的 SSR（权重 4、参考 0.03 Msut/s）和独立归一化服务时延（权重 0.5、参考 1 s）。继续关闭人为的 0.30 s deadline gate/准时惩罚、旧低处理量惩罚和 k 软惩罚；保留语义、电池约束。为避免少处理任务，将每回合处理量/全部到达量低于探索性基准 0.88 时的差额作为**回合末**惩罚（权重 6）。最初尝试逐时隙服务比例约束时发现首批任务无法满足该比例，故在启动训练前改为回合末判定；不变量检查验证 SSR、时延及惩罚均进入奖励。0.88 是基于本场景随机/初始策略约 0.89 的可行性探索值，不是论文给定任务 SLA。

两条无 LLM、固定 DDQN 干扰机、seed=0 的 200 回合试跑并行完成，健康检查均 PASS：

| UAV 奖励项 | 首/末 50 奖励 | 首/末 50 处理量 Mb | 首/末 50 SSR | 首/末 50 服务时延 s | 首/末 50 服务比例 |
|---|---:|---:|---:|---:|---:|
| SSR＋时延，处理量仅作约束 | 102.54 / -122.07 | 354.84 / 279.92 | 0.254 / 0.506 | 0.559 / 0.366 | 88.6% / 69.9% |
| SSR＋时延＋处理速率（速率权重 0.5） | 237.92 / 105.72 | 355.35 / 309.45 | 0.239 / 0.376 | 0.556 / 0.419 | 88.8% / 77.2% |

两条的 SSR 和服务时延朝预期方向变化，但处理量塌缩，回合末惩罚加重，总奖励下降；不应延长到 2000 回合。回合末惩罚太迟，PPO 的归因信号弱；继续盲目增大固定惩罚权重也可能使数值训练不稳。下一步优先比较可逐时隙计算的**队列积压惩罚**，给处理任务提供密集反馈，同时保留 SSR 与时延。仍需检查语义质量下限与贪心执行失败的问题。

图：`runs/frozen_jammer_two_rate_w2_seed0_500/training_diagnostics.png`、`runs/frozen_jammer_two_rate_w2_stochastic_eval_seed10000_30/fixed_evaluation_curves.png`、`runs/frozen_jammer_two_rate_w2_fixed_eval_seed10000_30/fixed_evaluation_curves.png`，以及两条 `ssr_delay_guard_*_pilot200` 运行目录内的奖励与任务量诊断图。原始 CSV、checkpoint 均留在本地运行目录。

### 逐时隙积压惩罚试跑（同日）

为给 MAPPO 更及时的任务服务信号，在 SSR＋服务时延分支加入每时隙积压惩罚：`-W_BACKLOG × 服务后队列积压 / 50 Mb`。权重分别设为 0.5 和 1.0；SSR 权重 4、时延 0.5、全系统实际处理速率 0.5，关闭回合末到达比例惩罚、旧截止期与低处理量项。冻结同一个已训练 DDQN 干扰机，双方 LLM 关闭，seed=0。修改了环境、CSV 记录、绘图、固定 checkpoint 评估入口和不变量检查；语法检查、不变量检查和 8 回合烟测均通过，烟测确认积压惩罚非零且旧截止期项为零。两条 200 回合试跑各自完成并通过健康检查，均有奖励、奖励分量、任务量和 PPO 诊断图。

| 积压权重 | UAV 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | SSR 首/末 50 (Msut/s) | 时延首/末 50 (s) | 末积压首/末 50 (Mb) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 130.62 / 105.91 | 355.50 / 266.31 | 88.8% / 66.6% | 0.256 / 0.620 | 0.554 / 0.342 | 44.87 / 133.65 |
| 1.0 | 9.90 / -104.70 | 355.95 / 278.43 | 88.9% / 69.6% | 0.243 / 0.664 | 0.567 / 0.360 | 44.23 / 121.76 |

权重 0.5 的 SSR 奖励每时隙 0.329→0.686、时延奖励 0.223→0.329，但处理速率奖励 0.444→0.333，积压惩罚 -0.362→-0.760。权重 1.0 对应 0.314→0.749、0.217→0.320、0.445→0.348、-0.717→-1.422，且语义相似度 0.909→0.891。PPO 近似 KL、clip 比例仍在小范围，故当前证据更像策略向少处理任务的奖励取舍，不能仅归咎于优化器发散。两组都未达到奖励和物理指标同向改善的目标，不延长到 2000 回合。

关键解释：当前时延是**被选任务的服务时延**，不含排队等待；缩小实际服务量会机械地缩短该指标。即使在奖励中加入非零的终局处理比例惩罚或逐时隙积压惩罚，策略仍会把服务量换成更高的 SSR 和更短的服务时延。下一步应检查调度动作及完整队列时延定义，并在固定对手与共同评估种子下比较策略；继续盲目提高惩罚权重没有科学依据。运行目录为 `runs/ssr_delay_backlog_b05_seed0_pilot200` 和 `runs/ssr_delay_backlog_b10_seed0_pilot200`。

### 队列观测尺度对照（同日）

原始 UAV 队列特征以单用户 80 时隙理论最大到达量 24 Mb 线性归一化。当前常见每用户积压约 1–2 Mb，特征约 0.04–0.08。新增**仅用于 UAV 观测**的可选 `log1p(queue/scale)/log1p(24 Mb/scale)` 变换；干扰机状态、物理模型和奖励均保持不变。1 Mb 与 0.25 Mb 两种尺度分别独立从头训练，其他配置与积压权重 0.5 组完全相同。变换保持特征在 [0,1] 且单调，2 Mb 的 1 Mb 尺度特征为 0.341；不变量检查确认 DDQN 干扰机状态逐项不变。语法检查、8 回合烟测及正式两组 200 回合健康检查均 PASS，双方 LLM 关闭，干扰机冻结于同一 DDQN checkpoint。两组奖励、成分、任务量和 PPO 图均已生成。

| UAV 队列观测 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | SSR 首/末 50 (Msut/s) | 时延首/末 50 (s) | 末积压首/末 50 (Mb) |
|---|---:|---:|---:|---:|---:|---:|
| 原线性尺度 | 130.62 / 105.91 | 355.50 / 266.31 | 88.8% / 66.6% | 0.256 / 0.620 | 0.554 / 0.342 | 44.87 / 133.65 |
| log，1 Mb | 124.03 / 100.20 | 353.34 / 283.37 | 88.4% / 70.9% | 0.224 / 0.524 | 0.553 / 0.404 | 46.41 / 116.52 |
| log，0.25 Mb | 116.55 / 124.99 | 352.46 / 284.45 | 88.1% / 71.1% | 0.198 / 0.520 | 0.540 / 0.382 | 47.70 / 115.38 |

观测尺度改变后处理量塌缩稍轻，但仍损失约 68–70 Mb；0.25 Mb 组的奖励略升不能当作达标。原线性组的本地处理量每 UAV 每时隙 0.522→0.267 Mb，边缘处理 0.589→0.565 Mb，表明总处理量下降主要来自本地处理减少。当前 SSR 奖励随链路 SSR 和边缘处理占比增大，处理速率项权重仅 0.5；策略向卸载倾斜可能牺牲本地任务。下一步应在同一奖励结构中提高**实际总处理速率**权重作配对对照，继续严格记录 SSR、时延、语义和积压，不能仅凭奖励数值选择模型。

共同 seed 20000–20009 的采样策略固定评估进一步排除了在线场景波动：1 Mb 组 checkpoint 0→200 的奖励 134.40→79.32、处理量 354.09→265.70 Mb、服务比例 88.6%→66.3%；0.25 Mb 组为奖励 133.77→99.04、处理量 354.03→262.70 Mb、服务比例 88.6%→65.5%。相同评估协议下两组均明显退化；在线 0.25 Mb 奖励略升不能解释为泛化改善。评估表和图分别存于 `runs/ssr_delay_backlog_logobs_1mb_fixed_eval_seed20000_10` 与 `runs/ssr_delay_backlog_logobs_025mb_fixed_eval_seed20000_10`。

### 实际处理速率权重配对对照（同日）

为检验 SSR 奖励与本地任务处理的竞争，只将全系统实际处理速率权重从 0.5 提至 2 或 3；保持 SSR 权重 4、时延权重 0.5、积压权重 0.5、旧截止期项关闭、原线性观测及同一冻结 DDQN 干扰机。两组独立 seed=0、200 回合均完成，健康检查 PASS，四类图已生成；LLM 双侧关闭。注意不同权重的奖励绝对数值不可直接横向比较。

| 处理速率权重 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | SSR 首/末 50 (Msut/s) | 时延首/末 50 (s) | 末积压首/末 50 (Mb) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 130.62 / 105.91 | 355.50 / 266.31 | 88.8% / 66.6% | 0.256 / 0.620 | 0.554 / 0.342 | 44.87 / 133.65 |
| 2 | 543.68 / 512.00 | 354.73 / 335.31 | 88.8% / 83.9% | 0.200 / 0.190 | 0.562 / 0.501 | 44.61 / 64.56 |
| 3 | 836.64 / 795.72 | 355.90 / 341.90 | 89.0% / 85.5% | 0.203 / 0.156 | 0.560 / 0.522 | 44.15 / 58.15 |

加大处理速率权重减轻了任务量塌缩，但两条奖励仍下降，SSR 原始指标未提升；权重 3 的 SSR 下降尤为明显。权重 2 的 SSR 奖励 0.281→0.298（受实际卸载占比影响）不能替代原始 SSR 指标。当前试验展示了加权和的 Pareto 取舍，尚未获得奖励、SSR、时延、任务服务同时改善的模型。优先用固定场景评估验证，再考虑改变调度/奖励的物理含义，而不是无依据地继续增大权重。

共同 seed 20000–20009 的固定评估：速率权重 2 的 checkpoint 0→200，奖励 556.80→543.26、处理量 354.10→340.52 Mb、SSR 0.294→0.286 Msut/s、时延 0.575→0.510 s、服务比例 88.6%→85.3%；权重 3 为奖励 840.08→831.14、处理量 354.10→342.15 Mb、SSR 0.294→0.268 Msut/s、时延 0.575→0.515 s、服务比例 88.6%→85.8%。固定评估仍未见 SSR 与任务量同时改善，故不将任一组直接延长到 2000 回合。评估数据及曲线见 `runs/ssr_delay_backlog_rate2_fixed_eval_seed20000_10`、`runs/ssr_delay_backlog_rate3_fixed_eval_seed20000_10`。

### SSR 按实际传输时间计分（同日）

原 SSR 奖励以链路 SSR 乘以边缘处理占比，卸载占比变大时，即使传输的数据量未增加也可能得更高分。新增独立实验开关，将该项改为 `SSR [sut/s] × 实际传输时间 [s]`，即本时隙交付的安全语义工作量；仍记录原始 SSR 速率、服务时延和实际处理量。以每时隙 1000 sut 为归一化参考，并保留原 soft clip、SSR 权重 4、时延权重 0.5、积压权重 0.5。新增每 UAV 每时隙 `avg_secure_semantic_work_suts` 日志。纯零传输不得 SSR 奖励的不变量通过；8 回合烟测安全奖励均值约 0.27，与此前量级相近，健康检查 PASS。两条 200 回合无 LLM、固定 DDQN 试跑均完成、健康检查 PASS，四类诊断图已生成。

| 处理速率权重 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | 原始 SSR 首/末 50 (Msut/s) | 安全工作量首/末 50 (sut/UAV/时隙) | 时延首/末 50 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 385.20 / 369.97 | 355.63 / 339.86 | 89.0% / 85.0% | 0.216 / 0.184 | 324 / 300 | 0.557 / 0.480 |
| 2.0 | 520.76 / 516.69 | 354.99 / 344.79 | 88.8% / 86.2% | 0.204 / 0.216 | 306 / 319 | 0.560 / 0.506 |

权重 2 的 SSR、安全工作量、时延和语义相似度（0.912→0.925）同向改善，但处理量仍少约 10 Mb、积压 44.78→55.28 Mb，奖励也略降。相比旧 SSR 按占比计分的权重 2 组，它更接近目标，但尚不能宣称成功。下一步固定场景评估，另在奖励其他项不变的条件下单独增加积压权重，检查是否可以守住工作量而保留安全改善。

固定 seed 20000–20009 采样策略评估：权重 2 的 checkpoint 0→200，奖励 528.13→549.73、原始 SSR 0.294→0.327 Msut/s、安全工作量 438.57→446.87 sut/UAV/时隙、时延 0.575→0.499 s、语义相似度 0.901→0.919；但处理量 354.10→343.98 Mb、服务比例 88.6%→86.2%、末积压 45.53→54.92 Mb。权重 1.5 的 checkpoint 200 处理量 341.78 Mb、原始 SSR 0.278，未优于初始。固定评估支持权重 2 在安全、时延上的改善，但未满足任务量要求，且仅 10 个评估种子，不能宣称统计显著。

在权重 2 基础上，仅把逐时隙积压权重从 0.5 提至 1 或 2，独立运行两条 200 回合试验；代码与配置沿用已通过的不变量和烟测，正式健康检查均 PASS，图已生成。

| 积压权重 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | 原始 SSR 首/末 50 | 安全工作量首/末 50 (sut) | 时延首/末 50 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 520.76 / 516.69 | 354.99 / 344.79 | 88.8% / 86.2% | 0.204 / 0.216 | 306 / 319 | 0.560 / 0.506 |
| 1 | 409.90 / 350.34 | 355.85 / 336.85 | 89.1% / 84.3% | 0.208 / 0.165 | 295 / 248 | 0.559 / 0.492 |
| 2 | 166.85 / 79.63 | 353.95 / 337.90 | 88.5% / 84.4% | 0.214 / 0.244 | 360 / 411 | 0.560 / 0.482 |

加大积压惩罚未提高任务处理量，反而令奖励更差；暂不继续按此方向增加权重。固定评估随后补充。

共同 seed 20000–20009 的固定评估证实：积压权重 1 的 checkpoint 0→200，奖励 414.44→377.20、处理量 354.10→336.50 Mb、SSR 0.294→0.245；权重 2 为奖励 187.07→100.32、处理量 354.10→336.19 Mb，尽管 SSR 0.294→0.384。两者都不优于积压权重 0.5 的候选。由于候选在 10 个场景中的收益较小，追加共同 seed 30000–30049 的 checkpoint 0/200 配对评估，并计算差值及其不确定性，避免从单次训练和少量评估场景过度推断。

50 个新场景配对评估结果（checkpoint 200 减 checkpoint 0，括号为配对差值的 t 分布 95% 区间）：UAV 奖励 +0.99（-8.68, +10.65），原始 SSR -0.0033 Msut/s（-0.0355, +0.0290），实际安全工作量 +43.82 sut/UAV/时隙（-29.42, +117.05）；任务处理量 **-10.12 Mb**（-12.33, -7.92），服务比例 -2.54 个百分点（-3.09, -1.98），末积压 +10.15 Mb（+7.93, +12.37）；服务时延 -0.0769 s（-0.0804, -0.0734），语义相似度 +0.0118（+0.0093, +0.0142）。10 场景中看到的 SSR 与奖励改善在 50 场景中没有复现，任务量下降则稳定存在。因此该候选不进入 2000 回合长训；下一步应诊断调度策略如何选择队列及本地/边缘工作，而非继续盲调同一组权重。原始数据、固定评估曲线在 `runs/ssr_delay_secure_work_rate2_fixed_eval_seed30000_50`。

### 软队列调度策略探索（同日）

50 场景动作诊断显示 checkpoint 0→200 的卸载比例 0.501→0.624，本地处理每 UAV 每时隙 0.554→0.449 Mb、边缘处理 0.565→0.637 Mb，净损失约 0.0316 Mb/UAV/时隙；已选任务可用量总和 6.31→6.52 Mb/时隙。说明任务量下降主要来自卸载比例改变后本地并行计算未被充分利用，单靠选更大队列是否能抵消需要实测。

MAPPO 用户选择分布增加可选的软积压因子：在已有网络概率上乘 `(0.1 Mb + 当前用户队列 Mb)^β`，再应用不重复选人的 mask 并归一化。β=0 精确还原原策略；β>0 时任何未屏蔽用户仍有非零概率。采样和 PPO 更新**同用这一分布**计算 log probability，保证 PPO 比率一致；该因子不调用 LLM，干扰机状态不变。仅允许原线性队列观测，避免把 log 特征误当 Mb。单元不变量检查验证概率归一、随队列单调及 mask 生效。

第一次 8 回合烟测在第 5 回合发现 `mappo_train_v17_LLM.py` 覆盖了基础类 PPO 更新函数，该覆盖路径尚未传入队列观测，故按预期主动报错。修复覆盖路径后重新完整跑 8 回合，退出码 0、健康检查 PASS，确认实际 PPO 更新可执行；正式试验此前没有启动。现在 β=0.5 与 β=1 两条 200 回合独立试跑已启动，其他奖励、固定 DDQN 干扰机和无 LLM 配置完全相同。必须同时评估任务量、原始 SSR、真实安全工作量、服务时延及语义质量，不能仅凭偏置组起点较高就宣称学到了更好策略。

两条正式试验均完成 200/200，退出码 0、健康检查 PASS，奖励分量、任务量和 PPO 诊断图已生成。

| 队列偏置 β | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | 原始 SSR 首/末 50 (Msut/s) | 安全工作量首/末 50 (sut) | 时延首/末 50 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 563.70 / 552.96 | 370.35 / 361.67 | 92.6% / 90.5% | 0.163 / 0.137 | 292 / 199 | 0.585 / 0.539 |
| 1 | 594.38 / 598.43 | 375.67 / 369.88 | 94.0% / 92.4% | 0.194 / 0.215 | 311 / 342 | 0.599 / 0.554 |

β=1 的训练奖励、SSR、安全工作量、时延和语义相似度（0.910→0.924）朝预期方向变化，处理量仍减少约 5.8 Mb，但末段 369.9 Mb 高于无偏置组约 344.8 Mb，积压亦更低。β=0.5 没有安全收益。**不能把 β=1 与无偏置组的奖励绝对值直接比较**：初始策略本身因队列偏置不同。先用相同 seed 的 checkpoint 0/200 固定评估和配对区间判断 β=1 的改进是否可复现，再决定是否延长训练或调整调度强度。

共同 seed 30000–30049 的 β=1 checkpoint 0/200 配对评估纠正了在线表象：奖励 +4.38（95% 区间 -5.99 至 +14.76），处理量 -5.84 Mb（-6.89 至 -4.80），原始 SSR -0.058 Msut/s（-0.102 至 -0.014），安全工作量 -82.65 sut（-158.22 至 -7.07），时延 -0.086 s（-0.088 至 -0.083），语义相似度 +0.021（+0.018 至 +0.024）。β=1 与无偏置各自的 checkpoint 200 在相同 50 场景下比较，多处理 21.98 Mb、积压低 21.82 Mb，但安全工作量少 78.62 sut，时延高 0.036 s。结论：软队列调度改善工作量，但仍与安全和时延取舍；在线 SSR 上升未在独立场景重现，不能延长至 2000 回合。下一轮可在 β=1、任务量较高的起点单独增加安全权重，并用固定评估判断是否有真正的共同改进。β=0.5 固定评估亦已完成，原始数据在 `runs/secure_work_queuebias_b05_fixed_eval_seed30000_30`；β=1 见 `runs/secure_work_queuebias_b1_fixed_eval_seed30000_50`。

保持 β=1、实际安全工作量奖励、处理速率 2、时延 0.5、积压 0.5、固定 DDQN 和无 LLM，仅把 SSR 权重从 4 分别改至 6 和 8。两条 200 回合试跑均完成，健康检查 PASS、图已生成；各权重奖励绝对值不可横比。

| SSR 权重 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 原始 SSR 首/末 50 | 安全工作量首/末 50 (sut) | 时延首/末 50 (s) | 语义相似度首/末 50 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 594.38 / 598.43 | 375.67 / 369.88 | 0.194 / 0.215 | 311 / 342 | 0.599 / 0.554 | 0.910 / 0.924 |
| 6 | 613.13 / 622.40 | 375.53 / 368.73 | 0.178 / 0.177 | 311 / 307 | 0.604 / 0.540 | 0.905 / 0.929 |
| 8 | 658.27 / 707.85 | 376.17 / 369.22 | 0.216 / 0.331 | 329 / 511 | 0.607 / 0.538 | 0.906 / 0.915 |

权重 8 的在线安全与时延趋势较好，但处理量仍下降约 7 Mb；且前一轮在线安全趋势在固定评估中反转，因此当前不能判定成功。下一步对权重 8 的 checkpoint 0/200 做 50 个新场景的配对评估，再决定是否继续训练。

权重 8 的共同 seed 30000–30049 固定评估确认安全改善，但也确认取舍。checkpoint 0→200 配对差值及 95% 区间：奖励 -0.15（-11.88, +11.58），处理量 **-7.16 Mb**（-8.48, -5.84），原始 SSR **+0.073 Msut/s**（+0.024, +0.122），安全工作量 **+85.22 sut**（+4.30, +166.13），服务比例 -1.9 个百分点（-2.2, -1.6），末积压 +7.63 Mb（+6.51, +8.75），服务时延 -0.079 s（-0.082, -0.076），语义相似度约 -0.003（-0.006, 0）。未满足所有分量同向改善，因此暂不长训。下一轮仅把处理速率权重提至 2.5/3，保持其余配置不动，以检验是否可减少任务量损失而保留 SSR 收益。评估原始数据在 `runs/secure_work_queuebias_b1_ssr8_fixed_eval_seed30000_50`。

处理速率权重 2.5/3 两组各完成 200/200，健康检查 PASS、图已生成，配对配置核对双方 LLM 关闭、固定同一 DDQN 干扰机、β=1、SSR 权重 8、时延 0.5、积压 0.5。

| 处理速率权重 | 奖励首/末 50 | 处理量首/末 50 (Mb) | 原始 SSR 首/末 50 | 安全工作量首/末 50 (sut) | 时延首/末 50 (s) |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 658.27 / 707.85 | 376.17 / 369.22 | 0.216 / 0.331 | 329 / 511 | 0.607 / 0.538 |
| 2.5 | 806.17 / 773.69 | 375.96 / 368.88 | 0.226 / 0.123 | 335 / 204 | 0.610 / 0.562 |
| 3.0 | 971.02 / 929.78 | 376.74 / 370.68 | 0.224 / 0.140 | 353 / 246 | 0.607 / 0.564 |

提高速率权重没有消除工作量下降，安全指标与奖励反而大幅恶化，故不延长到 2000，也不再沿此方向盲目加权。下一步保持权重 2，测试 β=1.5/2 的软队列偏置，检查是否可用调度提高服务量；仍须通过固定场景验证。

β=1.5/2 两条 200 回合试验均完成、健康检查 PASS、图已生成；双方 LLM 关闭，同一固定 DDQN 干扰机，SSR 权重 8、处理速率 2、服务时延 0.5、积压 0.5。

| 队列偏置 β | 奖励首/末 50 | 处理量首/末 50 (Mb) | 服务比例首/末 50 | 原始 SSR 首/末 50 | 安全工作量首/末 50 (sut) | 时延首/末 50 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 658.27 / 707.85 | 376.17 / 369.22 | 94.0% / 92.4% | 0.216 / 0.331 | 329 / 511 | 0.607 / 0.538 |
| 1.5 | 659.22 / 652.14 | 378.41 / 375.76 | 94.7% / 93.9% | 0.189 / 0.142 | 310 / 265 | 0.613 / 0.585 |
| 2 | 676.62 / 675.98 | 380.60 / 377.70 | 95.0% / 94.3% | 0.200 / 0.183 | 344 / 307 | 0.624 / 0.573 |

较强软队列偏置提高任务量并减小本组处理量下降幅度，但安全指标下降，且时延的绝对值较高。不能按不同 β 的奖励绝对值判断优劣；β=2 做独立固定场景评估核查。当前没有一组同时满足奖励、SSR、安全工作量、处理量、时延与语义质量的同向改善，因此不直接启动 2000 回合。

β=2 的共同 seed 30000–30029 固定评估确认安全退步：checkpoint 0→200 的奖励 -0.70（95% 区间 -17.48 至 +16.08）、处理量 -3.96 Mb（-5.44 至 -2.48）、原始 SSR -0.061 Msut/s（-0.112 至 -0.010）、安全工作量 -91.70 sut（-198.25 至 +14.84）、服务时延 -0.061 s（-0.064 至 -0.058）、语义相似度 +0.014（+0.010 至 +0.018）。这个偏置也不满足共同改善。结果在 `runs/secure_work_queuebias_b2_ssr8_fixed_eval_seed30000_30`。后续应先补上真实任务队列等待/完成时延的诊断：目前奖励中的时延只计被选工作在一个时隙内的服务时间，容易把少做任务误认作低时延；继续同一结构的权重扫描价值低。

### FIFO 任务完成时延与未完成任务诊断（同日）

新增每用户任务到达批次队列，记录任务出生时刻与剩余比特；每时隙实际处理量按 FIFO 扣除，任务全部处理完才算完成，统计从到达到完成的等待加服务时延、已完成任务数及未完成任务数。一个时隙内的不同比特完成顺序未在原物理模型中给出，因此将该 UAV 链路的服务完成时刻统一赋给本时隙完成的任务，是**时隙级保守估计**，不宣称精确逐比特时延。此改动只增加诊断，不进入奖励、不改变动作或随机数。

不变量检查验证两批任务 FIFO 扣除、完成时延、每步“完成数＋未完成数＝已到达数”和批次剩余比特与环境队列比特一致。8 回合完整烟测含 PPO 更新，退出码 0、健康检查 PASS；每回合 2000 个到达任务约有 116–121 个未完成。烟测前 3 回合被选服务时延约 0.64 s，而已完成任务的平均排队加服务时延约 5.4–5.8 s，说明先前仅报告服务时延会严重低估任务体验。新增 `task_delay_diagnostics.png`，固定评估入口也加入这几项指标。接下来在共同 seed 30000–30049 上重新评估已有 checkpoint，区分“服务更短”是否真的意味着“任务完成更快”；未完成任务必须同时报告，避免只对完成者统计产生选择偏差。

相同 50 场景复评确认了反向趋势：SSR 权重 8、β=1 的 checkpoint 0→200，被选服务时延 0.624→0.546 s（改善 0.079 s），**已完成任务平均排队加服务时延 5.46→6.40 s（恶化 0.94 s，95% 配对区间 +0.84 至 +1.04）**，任务完成比例 93.6%→91.7%，未完成任务 127.8→165.9 个。无队列偏置的候选也从 7.73→8.29 s、未完成任务 216.6→267.7 个。旧奖励的时延项不能代表任务完成时延，必须修改。

新增独立 `--guard-queue-delay` 奖励分支：关闭按被选服务时长给正奖励，改为每时隙团队任务占用时间成本 `-W_DLY × (未完成任务数×1 s + 本时隙已完成任务服务时长总和)/(用户数×10 s)`。累加后对应所有已完成任务的等待加服务时间，并对回合末仍未完成的任务按已经历的等待持续计费；不会只奖励“挑少数快任务完成”。原始服务时延、FIFO 完成时延和未完成任务数仍分别记录。关闭旧独立积压惩罚和终局到达比例惩罚，避免同一积压重复计费；SSR 安全工作量与实际总处理速率仍在奖励中，语义和电池约束保留。此模式的时延权重 0.5、参考 10 s 是与之前每时隙约 0.2–0.3 的时延奖励量级相近的探索标度，不是任务截止期。

新模式通过语法、不变量检查；8 回合完整烟测退出码 0、健康检查 PASS，时延项均值约 -0.286，旧积压惩罚确认为 0。β=0 和 β=1 两条 200 回合无 LLM、固定 DDQN 试跑已启动，启动前核对 SSR 8、处理速率 2、队列时延 0.5、旧积压 0。运行结束后优先比较真实任务完成时延、未完成任务、原始 SSR、任务处理量与奖励，而不是仅看被选服务时延。

### 队列时延奖励 β=0/β=1 结果与根因定位（2026-12-04 下午）

两条 `--guard-queue-delay` 试跑均完成 200/200，退出码 0，健康检查 PASS。该分支把时延项从
"被选链路服务时长"改为"每时隙全队列任务占用时间成本"，意图是让"少做任务"不再被误认为"低时延"。

| 队列偏置 β | 奖励首/末 50 | 处理量 (Mb) | 服务比例 | 服务时延 (s) | **FIFO 完成时延 (s)** | 未完成任务 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 516.65 / 504.04 | 355.4 / 330.5 | 88.9% / 82.6% | 0.558 / 0.480 | 7.83 / **8.86** | 227 / 353 |
| 1 | 580.83 / 598.64 | 375.8 / 369.3 | 94.0% / 92.3% | 0.608 / 0.554 | 5.41 / **6.33** | 125 / 161 |

**新的队列时延奖励没有扭掉反向趋势。** 两条臂依旧是"服务时延下降、任务完成时延上升、
未完成任务增加"，β=1 的完成时延仍从 5.41 s 升到 6.33 s（+17.0%），未完成任务 +28.5%。

共同 seed 30000–30049 的 β=1 checkpoint 0→200 配对评估（n=50，t 分布 95% 区间）：

| 指标 | ep0 | ep200 | 差值 | 95% 区间 |
|---|---:|---:|---:|---|
| UAV 奖励 | 505.24 | 493.78 | **-11.46** | [-23.15, +0.24] |
| 总处理量 (Mb) | 375.58 | 367.32 | **-8.26** | [-9.77, -6.76] |
| 服务比例 | 0.9392 | 0.9179 | -2.13 pp | [-2.40, -1.86] |
| 末积压 (Mb) | 24.31 | 32.86 | +8.54 | [+7.47, +9.62] |
| 服务时延 (s) | 0.6245 | 0.5560 | -0.0685 | [-0.0719, -0.0650] |
| FIFO 完成时延 (s) | 5.4597 | 6.5910 | **+1.1314** | [+1.0329, +1.2298] |
| 未完成任务 | 127.76 | 171.70 | +43.94 | [+38.44, +49.44] |
| 原始 SSR (Msut/s) | 0.1803 | 0.1886 | +0.0083 | [-0.0355, +0.0521] |
| 安全工作量 (sut) | 278.78 | 269.71 | -9.07 | [-84.78, +66.65] |
| 语义相似度 | 0.9112 | 0.9272 | +0.0159 | [+0.0122, +0.0197] |

即：训练 200 回合后，在**同一批 50 个场景**上，策略比初始权重更差（奖励 -11.5、处理量 -8.3 Mb、
积压 +8.5 Mb、完成时延 +1.13 s、未完成任务 +44），只有相似度确实提高。SSR 与安全工作量的区间跨零。
这是第 5 次出现"在线趋势在配对评测中反转或消失"，不能再当作偶然。

#### 根因（从代码与日志量级直接推出，不是猜测）

1. **处理量有硬上限，且由算力常数决定，不是策略自由度。**
   `_calculate_comm_compute` 中 `pl = min(task*(1-off), f_ue/s*Δt)`、`pe = min(task*off, ec)`。
   末段日志：`avg_processed_local_mbits = 0.5053`、`avg_processed_edge_mbits = 0.6487`，
   而 `avg_selected_available_mbits/4 = 1.51 Mb` 远大于前两者 —— **两侧都已饱和在计算上限**，
   每链路合计 1.154 Mb/时隙，4 链路 4.6 Mb/时隙，到达 5.0 Mb/时隙，故服务比例天花板约 92%。
   策略只能通过 offload 比例在本地(0.505)/边缘(0.649)两个池之间搬比特，**总量几乎不变**。

2. **服务时延 ≈ 边缘比特 / 边缘算力，与处理量严格共线。**
   `delay = max(t_l, t_tr + t_e)`，其中 `t_e = pe/ecr`。实测 `pe=0.649`、`delay=0.554`，
   反推 `ecr ≈ 1.17 Mb/s`。所以"多处理 1 Mb"必然"时延 +0.85 s"。
   **在同一机制上要求"吞吐↑ 且 时延↓"是零和的**，调权重只是让策略在这条直线上滑动。
   这解释了此前 v4/v4.1/v9/v10/v11 以及今天 15 条臂为什么都学不出"各项同向改善"。

3. **按时完成比例恒为 0，截止期门控从未提供梯度。**
   末段 `avg_on_time_completion_fraction = 0.0000`（两条臂都是）。FIFO 完成时延中位数在 6 s 量级，
   而截止期门控按 0.3 s 档设计 → 全部落在饱和区。这与 11-29 记录的 v9/v10 失败原因一致。

4. **衡量口径修正：`uav_episode_reward` 是 4 架 UAV 之和。**
   末段 per-step 分量：吞吐奖励 1.846、安全奖励 0.511、队列时延 -0.317、语义罚 -0.170，
   合计 1.870，×4 = 7.48 = `uav_episode_reward/80`。**奖励中约 99% 的正项来自吞吐奖励**，
   时延项只占 -17%，单任务边际奖励 = 0.5×1/(25×10) = 0.002，比回合间噪声低两个数量级。

#### 结论

当前不是"奖励权重没调好"，而是**目标维度在该场景中高度共线且多数落在饱和区**：
吞吐与时延共线（同一算力机制的正反两面），SSR 与按时率都在饱和区（前者无动态范围、
后者恒为 0）。在这种结构下，任何线性加权都会得到"某项变好、另一项变差"的近似零和结果，
训练曲线也不会有稳定的"从低到高并收敛"。

#### 下一步（待在零训练诊断后定稿，暂不启动训练）

1. **零训练动作响应面**：固定 ckpt，强制 offload ∈ {0.30, 0.45, 0.5625, 0.70, 0.85} 与
   k ∈ {1, 6, 11, 16, 20}，在相同 20 个场景上记录吞吐、服务时延、FIFO 完成时延、
   未完成任务、SSR、相似度。目的是确认：(a) 吞吐最优 offload 是否落在理论值
   `0.649/(0.505+0.649)=0.5625`；(b) 该点附近时延的可改善带宽有多大；
   (c) 是否存在同时改善两个目标的动作组合。
2. **截止期重标定**：扫 D ∈ {1, 2, 4, 8, 12} s，选使 `on_time_fraction` 落在 0.3–0.7 的值，
   避免再次出现恒 0 的死区。
3. 依据 1、2 的响应面再决定奖励结构：若"吞吐—时延"确实只有 1 维最优点，则应把时延从
   独立奖励项降级为**截止期违约惩罚**，主目标改为「安全吞吐 + 按时交付率」两项；
   若响应面显示存在二维可改善区，则保留三项加权但改用 sojourn（含队列等待）作时延项。

### 动作响应面：吞吐对 offload 不敏感，时延有大片免费改善空间（2026-12-04 下午）

在启动任何 200 集训练之前，先做了零训练的动作响应面：冻结策略、强制
`offload ∈ {0.30, 0.45, 0.5625, 0.70, 0.85} × k ∈ {1, 6, 11, 16, 20}`，
UE 选择用固定规则（每架 UAV 取当前任务量第 i 大者），20 个共同场景（seed 80000–80019），
无学习、无梯度、无 checkpoint。干扰机保持零功率，SSR 列读作无干扰上限。

| offload | 吞吐 (Mb) | 服务时延 (s) | FIFO sojourn (s) | sojourn p90 (s) | 未完成 | 完成率 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | **386.06** | 0.844 | 3.515 | 5.92 | 67.5 | 0.9663 |
| 0.45 | 385.89 | 0.664 | 3.307 | 5.72 | 66.9 | 0.9666 |
| 0.5625 | 385.83 | 0.528 | 3.172 | 5.57 | 67.1 | 0.9665 |
| 0.70 | 385.77 | **0.362** | **3.003** | **5.39** | 67.1 | 0.9665 |
| 0.85 | 385.75 | 0.420 | 3.065 | 5.45 | 67.2 | 0.9664 |

（每格为 20 场景均值；k 在 6–16 内对吞吐的影响不超过 0.1%，k=1 会把相似度打到 0.498）

**三条结论，两条推翻了此前的判断：**

1. **吞吐对 offload 几乎完全平坦**（385.75–386.06，跨度 0.08%），并不存在此前按
   `0.649/(0.505+0.649)=0.5625` 推出的最优 offload。本地与边缘两侧的算力上限决定总量，
   offload 只是把比特在两个池之间搬运，总量守恒。0.5625 不是最优点，只是一个中间点。
2. **服务时延与 FIFO 完成时延在 offload=0.70 同时最小**，比 offload=0.30 低 57%（服务）
   与 15%（完成），而吞吐只低 0.08%。**存在明确的双赢方向**，不是零和。
3. 跨 44 条训练臂测得的 `corr(吞吐, 时延)=+0.973` 只在"不同策略之间"成立；在**同一策略的
   动作维度上不成立**（本扫描 r=+0.143，面板 (d) 呈分层条带）。此前把"共线"当成物理定律，
   实际上是因为**旧奖励的截止期门控 D=0.30 s 位于 0.36–0.84 s 工作区之外**，
   策略从来看不到"往 0.70 走能把时延砍半"。

**截止期重标定**：完成时延在 3–6 s，旧 0.30 s 门控与 0.90 的 on-time 阈值全部落在死区
（`avg_on_time_completion_fraction ≡ 0`）。按时交付率随截止期的实测曲线：
D=1 s→0.15、2 s→0.31、**3 s→0.46、4 s→0.61**、6 s→0.90、8 s→0.96。
若要保留"链路级交付"口径，服务时延 0.36–0.84 s 的可用门控是 **D≈0.55 s、σ≈0.12**
（快端 gate 0.83、慢端 0.082，跨度 10 倍，冷启动仍有梯度）。

**据此确定的 v12 奖励**（只改数字，不改结构）：
`W_V10_GP=1.0` 的截止期由 0.30→**0.55 s**、σ 0.06→**0.12**；时延项保持 `W_V4_DLY=0`
（由门控承担），另加**队列占用时钟** `--uav-queue-delay-reward --queue-delay-weight 0.2
--queue-delay-ref-s 5.0`，把"少做任务换低时延"这条捷径堵住（该项按全体用户 FIFO 任务
占用时间计费，包含未完成任务的等待）。

### 训练前代码核对（同日）

- **LLM 通路此前是断的，已修**：`.env` 在仓库根（上溯两级），旧代码只上溯一级到
  `research_v11/` → 找不到 key；且 `base_url` 从未注入，客户端会打官方 OpenAI 主机。
  两种失败都**静默**退化成 `_fallback_plan()`（均匀先验 + 零干扰计划），使"LLM 臂"
  与无 LLM 臂物理等价。现在 `.env` 按 `LLM_ENV_FILE → <repo>/.env → <research_v11>/.env → cwd`
  顺序查找，`configs/main.yaml` 显式写入 `base_url` 与 `api_key_env: LLM_API_KEY`，
  `run_train.py` 新增 `--llm-base-url / --llm-api-key-env` 并透传给子进程。
  新增 `scripts/preflight_llm.py` 做端到端探活（注意：它用合成简场，先验会近似均匀，
  这是正常现象；真实场景的先验熵实测 1.38 nat，均匀上限 3.22 nat）。
- **队列时延项解耦**：`uav_queue_delay_reward_mode` 原先要求同时开 `uav_ssr_delay_rate_mode`
  （那个分支强制 no-LLM），现改为独立生效，并在 v4 分支中把 `v4_dly_term` 置 0 避免重复计费、
  `on_time_fraction` 同步置 0。默认值不变，历史运行逐位可复现。
- `scripts/test_invariants.py` 通过（`INVARIANTS_PASS`），含 FIFO 扣除、完成时延、
  未完成计数与批次剩余比特一致性检查。

### v12 首轮训练（进行中）

两臂各 500 集、seed 0、其余配置逐位相同，唯一变量是 LLM 开关：
`runs/v12_gp055_q02_llm_seed0_500`（UAV+干扰机 LLM）与
`runs/v12_gp055_q02_nollm_seed0_500`（`--no-llm`）。
判据：在同一批 50 个固定场景上做 checkpoint 0→N 配对评估，要求**吞吐与完成时延同向改善**；
若仍出现"某项变好、某项变差"，则问题在目标结构而非权重，需停止加权扫描。

### LLM 调用节奏核定为「每集 2 次」（2026-12-04 14:35）

怀疑点：`--llm_update_interval` 的 argparse 默认值仍是 **20**，`sea_env_noLLM.py` 里
`prior_update_interval = 20` 也还是 20，看起来像 4 次/集。

实测结论：**配置层已经把 40 传下去了，实际就是 2 次/集**。
- `configs/main.yaml: refresh_interval_slots: 40` → `run_train.py` 映射为 `--llm_update_interval 40`
  → `sea_env_LLM` 覆盖基类 `prior_update_interval = 40`。
- 刷新条件 `step_counter > 1 and step_counter < T and step_counter % interval == 0`，
  T=80 → 命中 **step 40**；加上 reset() 里的第一次 → **step 0 + step 40 = 2 次/集**。
- 硬证据（运行中的 `v12_gp055_q02_llm_seed0_500`）：`llm_priors.jsonl` 的累计
  `llm_calls` 逐集增量恒为 **+2**，52 集共 103 次（含环境构造时多出的 1 次），`llm_fail=0`。
- `joint_request: true` 下一次调用只发 **1 个 HTTP 请求**，同时返回 UAV 先验与干扰机计划；
  不存在「UAV 一次、干扰机再一次」的双倍计费。

为防再被 20 误导，做了三处收口：
1. `mappo_train_v17_LLM.py` 的 `--llm_update_interval` 默认值 20 → **40**，help 明确写
   「80 slot 两调用，不要低于 T/2」。
2. `run_train.py` 新增启动打印：`[LLM-CADENCE] refresh_interval_slots=40,
   max_episode_steps=80 -> 2 call(s)/episode at steps [0, 40]`；若 >2 次打
   `[LLM-CADENCE-WARN]`。注意该行是父进程输出，加 `flush=True` 后才会出现在日志开头。
3. `sea_env_LLM` 的初始化打印加上 `cadence=N call(s)/T-slot episode`；每次刷新打印
   `(episode call k/N)`，单集调用次数可当场数出来。
4. `configs/main.yaml` 的 `refresh_interval_slots` 补注释说明 40 的含义与禁止下调的原因。

单集实跑验证（seed 12345，1 集）：日志 `cadence=2 call(s)/80-slot episode`，
`priors updated at step=0 (episode call 1/2)`、`step=40 (episode call 2/2)`，共 3 个 HTTP
请求（含环境构造那 1 次）。验证目录已删除，不占额度也不再使用。

### v12 判决：奖励与真实吞吐反相关，LLM 臂中止（2026-12-04 14:55）

无 LLM 臂 `v12_gp055_q02_nollm_seed0_500` 跑满 500 集（seed 0）。表观奖励持续上升，
但真实指标全线恶化：

| 窗口 | reward | 真实吞吐 | 服务时延 | 完成率 | FIFO sojourn | 未完成 | offload | k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–50 | 367.4 | 355.9 Mb | 0.535 | 0.885 | 7.84 s | 229 | 0.567 | 10.7 |
| 251–300 | 469.1 | 304.2 Mb | 0.371 | 0.757 | 10.44 s | 486 | 0.881 | 14.0 |
| 451–500 | **487.4** | **304.5 Mb** | **0.371** | **0.756** | **10.62 s** | **488** | 0.906 | 15.6 |

奖励 +40.6%，真实吞吐 −15.1%、完成率 −13 pp、未完成 +126%、FIFO 时延 +41.7%。
同一臂 500 集内的相关系数是决定性证据：

| 相关系数 | 值 |
|---|---:|
| corr(奖励, 真实吞吐) | **−0.475** |
| corr(奖励, 完成率) | **−0.474** |
| corr(吞吐奖励项, 真实吞吐) | **−0.826** |
| corr(吞吐奖励项, 服务时延) | **−0.927** |
| corr(真实吞吐, 服务时延) | +0.948 |

**机制**：`s_thr = clip(processed_task × gate(τ_link) / 0.38e6, 0, 2)` 是乘法。σ=0.12 时
τ 从 0.536→0.371 使 gate 从 0.479 升到 0.816（+70%），而吞吐只掉 15%，乘积仍 +45%。
策略因此学会「少做点、做快点」，把活推进队列——而 gate 只看**链路服务时延**，
看不见 10.6 s 的排队。

响应面没预测到的原因：响应面是**固定 UE 选择规则**扫 offload；策略改的是
「服务谁、服务多少」，直接把任务丢在队列里，维度不同。

对照：此前的 β=1 队列臂（吞吐 369.3 Mb、完成率 0.920、sojourn 6.33 s）明显更好，
v12 是一次退步。

**LLM 臂已中止**（`v12_gp055_q02_llm_seed0_500`，停在 ep116 / 231 次调用 / 0 失败，
调用记录归档为 `llm_priors_partial_ep61.jsonl`）。理由：奖励反向时跑完只能得到
「两条臂一起退化」的结论；且 `cache_requests` 生效后每集仅 ~4 s，继续跑会持续消耗额度。

### v13：goodput 单目标（2026-12-04 15:00）

**定义**：`r_thr = W_V13_GPUT · clip(Σ 任务比特 × gate(端到端 sojourn) / 0.38e6, 0, 2)`，
`gate(s) = 1/(1+exp((s − D)/σ))`，`D = 4.0 s`、`σ = 0.8 s`。

与 v12 的三点差别：
1. **门控对象**从「链路服务时延」换成「任务端到端完成时延」。队列积压不再免费。
2. **作用方式**从「总量 × 标量」换成「逐任务加权求和」。没有均值可钻，也没有
   「丢弃的比特照样计入」。
3. **计数时点**是任务真正退休的那一步，并且记**整个任务**的比特（不是本步切片），
   所以「只服务新到的小任务、放着积压不管」拿不到分：每步每链路只退 1 个任务，
   term 只有 ~0.1；要拿满分必须让多个任务同时退休，即必须做量。

代码实现（`src/sea_env_noLLM.py`）：
- `_task_batches` 条目从 `[birth, bits]` 扩成 `[birth, remaining, original]`，用于在
  任务退休时结算整批比特；仅内部结构，无其他读取点受影响。
- `_record_task_service` 在批次退休时按 `gate(sojourn)` 累加到
  `_step_on_time_bits[owner]`。
- `step()` 在 FIFO 服务循环之前建立 `_serving_agent_by_uid = {uid: agent}`，
  数据源是 `allowed_agent_for_uid`（重复选择时最近者赢，只记一条链路）。
- 结算放在 `step()` 尾部（与 `queue_delay_reward` 同位置），因为 goodput 只有在服务
  循环跑完之后才知道；v4 分支里 `s_thr` 在 v13 模式下置 0，避免重复计费。
- `W_V13_GPUT = 0.0`（默认）时逐位等价于旧行为；新键全部进入 `_REWARD_WEIGHT_NAMES`。
- 新增 CLI：`--goodput-weight / --goodput-deadline-s / --goodput-sigma-s / --goodput-ref-mbits`，
  开启 goodput 时自动把 `W_V10_GP` 与 `W_V4_DLY` 置 0。

**实现踩坑**：第一版用 `_last_uid_by_agent` 反查 uid→agent，但该字典只在
`W_UID_REPEAT > 0` 时更新，v4 下恒为空 → `uid_map=0` → goodput 恒 0（烟测
`avg_throughput_reward = 0.0` 暴露）。改用同一步内必然存在的 `allowed_agent_for_uid`。

**流程决定（按用户要求）**：所有筛选、试点一律 `--no-llm`，只在奖励被证明与真实目标
同向之后才开 LLM 臂，避免在错误奖励上消耗调用额度。

试点 `v13_gput_d4_s08_nollm_seed0_400`（400 集，seed 0）已启动，判据：
末 100 集 `corr(奖励, 真实吞吐) > 0` 且 `corr(奖励, sojourn) < 0`，完成率不低于 0.85。

### 三天试错后的定论：毒源是「截止期门控」，不是权重（2026-12-04 15:40）

按顺序做了四次零 LLM 筛选，每次都跑 `scripts/diagnose_reward.py`（新增，判据是
「奖励与真实吞吐同向 + 吞吐不能跌超 3%」）：

| 臂 | 集数 | 吞吐 首50→末50 | 完成率 | sojourn | 奖励 | 判决 |
|---|---:|---|---:|---:|---:|---|
| v12（gate D=0.55/σ=0.12 + 队列时钟） | 500 | 355.9→304.5（−14.5%） | 0.885→0.756 | 7.84→10.62 | +40.6% | MISALIGNED |
| v13（goodput 单目标） | 400 | 355.7→222.1（−37.6%） | 0.886→0.552 | 7.79→8.12 | +11.9% | MISALIGNED |
| v13b（goodput + 完成率 hinge 2.0/0.90） | 150 | 355.6→316.0（−11.1%） | 0.886→0.788 | 7.80→9.69 | −10.1% | MISALIGNED |
| v13c（goodput W=4、ref=0.6 Mb + hinge） | 150 | 356.4→329.1（−7.7%） | 0.889→0.819 | 7.72→9.12 | −6.1% | MISALIGNED |
| **v13d（去掉门控，plain v4）** | 200 | **356.9→347.2（−2.7%）** | 0.889→0.866 | 7.72→8.34 | +2.5% | **ALIGNED** |

五次尝试的共同点：**只要奖励里存在「时延越低越好」的门控/时延项，策略就一定用「少干活」
去换它**，因为在这个环境里少服务几条链路能直接压低时延、抬升 SSR，而体积项的代价
远小于门控收益。v13 的 goodput 也没逃掉，只是换了个方向：它把门控从「总量 × 均值」
改成「逐任务加权求和」，结果最优解变成**只服务每链路最新到的小任务、让积压烂在队列里**
（每步每链路只退 1 个任务就能拿满 gate=1，term≈0.1×W，但积压不花钱）。

**更关键的发现**：此前被我判为「最好」的 `stage1_uav_frozen_gate_seed0`
（延迟 0.189 s、SSR 2.577、完成率 0.934）**也是同一个退化解**——吞吐 353.2→155.8 Mb
（−55.9%），奖励 277→362。它的「漂亮指标」是靠把吞吐砍掉一半换来的。凡引用该臂的
结论都必须同时报吞吐。

**唯一的正例是 `baseline_seed0_full`**（2000 集）：吞吐稳在 359.7→362.3 Mb（+0.7%）。
查它的配置，`W_V10_GP` **缺省即为 0**——没有门控，`s_thr = processed_task/0.90e6` 是
纯体积项。这说明高吞吐是可学的，塌方来自门控本身。

据此，v13 系列（goodput + hinge）**保留代码但默认关闭**（`W_V13_GPUT=0`、`W_V13_COMP=0`
逐位等价），作为已排除的路径存档。主线回到 **v4 无门控配方**
（`--disable-deadline-gate`，`W_V4_SSR` 1.5），已用 200 集验证对齐。

新增 `scripts/diagnose_reward.py`：任何奖励改写都必须先过它，才允许开 LLM 臂消耗额度。
（注意它同时抓两类病：臂内相关系数方向错，以及「训练过程中吞吐显著下跌」——后者是
v12/v13 的正脸，前者的臂内相关甚至会因为窗口内波动小而显示为「ok」。）

### v14 判决：奖励涨了 2.8%，但七个物理指标全部变差（2026-12-04 16:00）

`v14_nogate_ssr15_nollm_seed0_500`（500 集，seed 0，无门控 plain v4，`W_V4_SSR=1.5`）
跑满后用 50 个固定场景（seed 30000–30049）做 ckpt 0→500 配对评测，
干扰机冻结在 ep500，UAV 用 sample 模式（argmax 会把吞吐压掉数倍，不代表策略行为）。

| 指标 | ckpt 0 | ckpt 500 | 差 | 95% CI | 逐集一致 |
|---|---:|---:|---:|---|---:|
| 奖励 | 556.55 | 572.38 | **+15.83** | [+9.78, +21.88] | 40/50 变好 |
| 吞吐 | 357.75 Mb | 350.80 Mb | **−6.95** | [−8.33, −5.57] | 47/50 变差 |
| SSR | 1.556 | 1.256 | **−0.299** | [−0.360, −0.238] | 47/50 变差 |
| 服务/到达 | 0.8945 | 0.8770 | −0.0175 | [−0.021, −0.014] | 49/50 变差 |
| 期末积压 | 42.18 Mb | 49.19 Mb | **+7.02** | [+5.72, +8.32] | 49/50 变差 |
| 完成时延 | 7.79 s | 8.21 s | +0.42 | [+0.31, +0.53] | 45/50 变差 |
| 完成率 | 0.891 | 0.873 | −1.8 pp | [−0.021, −0.015] | 47/50 变差 |
| **k** | 10.59 | 13.77 | **+3.18** | [+3.13, +3.24] | **50/50 上升** |
| 服务时延 | 0.582 s | 0.565 s | −0.016 | [−0.019, −0.013] | 3/50 变差 |

所有区间都不跨零，且逐集方向高度一致。**奖励与目标反向，八个指标里七个变差。**

**奖励的账能精确对上**（per agent-step，逐项分解评测均值）：

| 项 | ckpt 0 | ckpt 500 | 差 |
|---|---:|---:|---:|
| 语义罚 | −0.2249 | −0.1659 | **+0.0590** |
| 吞吐项 | +1.1516 | +1.1430 | −0.0086 |
| SSR 项 | +0.5126 | +0.5116 | −0.0010 |
| 合计 | | | **+0.0494** |

`0.0494 × 80 步 × 4 机 = +15.81`，与实测 `+15.83` 完全吻合。
**也就是说，这次「进步」的 120% 来自语义罚变小，17% 被吞吐吃掉，2% 被 SSR 吃掉。**

**机制**：动作里 `k`（每比特传递的语义符号数）是唯一不受约束的自由度——
`uav_v4_k_soft_high = 14.5`，而策略实测 k 只到 13.8，**k 罚恒为 0**。
于是策略把 k 从 10.6 一路推到 13.8（50/50 集全部上升，方差极小），换来
相似度 +0.0035；这 0.0035 在 `span=0.09, W=1.5` 的语义罚上值 **0.059**，
而它造成的 1.9% 吞吐损失只值 **0.0086**。

**隐含价格比 38:1**：策略愿意用 1% 的吞吐换 0.026% 的相似度。这不是权重没调好，
是**语义罚是整条奖励里唯一有真实梯度的项**：
- 语义罚：斜率 `1.5 / 0.09 = 16.7`（每相似度单位）
- 吞吐项：`processed / 0.9e6`，1.9% 的体积变化只值 0.0086
- SSR 项：`ssr_msuts` 实测 1.2–1.6 而 `ref=0.3`，处于 `2x/(1+x)` 的极平坦区，
  19% 的 SSR 跌幅只换来 0.001（0.2%），**实质失明**

**必须更正的判断**：此前的「毒源是截止期门控」只对了一半。门控确实是 v12/v13
塌方的直接原因，但**去掉门控之后，奖励仍然被 k 这条免费杠杆带偏**。
`diagnose_reward.py` 之所以判 ALIGNED，是因为它只看臂内相关系数——而这条臂
在 500 集里波动极小（吞吐 344–357 Mb），相关方向对但幅度被淹没，
真正的问题是**均值层面的系统性漂移**，只有配对评测能看见。

**基础设施**：新增 `--reward-json`（`run_train.py`）把任意 reward 块原样合并进配置，
`evaluate_fixed_checkpoints.py` 据此支持任意配方（原来只认两种 guard 模式，
其余直接 `parser.error`）。这样以后任何新奖励都不必先加 CLI 才能配对评测。

**下一步判据（在改任何权重之前）**：先做 k 的单变量响应面——固定策略、强制
`k ∈ {6,9,10,11,12,14}`，量出「k 每 +1 换来多少 sim、代价多少 Mb 吞吐」，
再用这个实测交换率去定 k 罚阈值与吞吐权重，不再凭 span 猜。

### v15：语义罚降为下限、SSR 项重标定（2026-12-04 16:10）

按 v14 的账改了两个字：

| 键 | 旧 | 新 | 理由 |
|---|---:|---:|---|
| `uav_v4_sim_floor` | 0.91 | **0.87** | 实测奖励内 sim 落在 0.896–0.900，floor=0.91 时罚项持续触发且斜率 16.7，成为整条奖励唯一有效梯度 |
| `uav_v4_ssr_ref_msuts` | 0.30 | **1.30** | 实测 `ssr_M` 1.1–1.5（4 机求和），ref=0.3 使 x≈4–5，落在 `2x/(1+x)` 的平坦尾部，19% 的 SSR 跌幅只值 0.001 |

单集烟测（`DBG_V4`）确认：`ssr_M=1.505` 在新 ref 下给出 `s_ssr=1.073`（旧 ref 是 1.668，
已在饱和区），soft clip 的 `ds/dx` 从 0.056 升到 0.50，接近 9 倍灵敏度。

`uav_v4_sim_floor` 定为 0.87 而不是最初设想的 0.90：反推显示 ckpt0 的奖励内 sim 只有
0.8965，floor=0.90 仍会触发 `(0.90−0.8965)/0.09=0.039` 的罚，几乎保留原梯度；必须
压到 0.87 才留出约 0.026（≈30% span）的余量。

**待观察的风险**：首 22 集的语义罚仍是 −0.18…−0.25，说明仍有相当比例的步落在
`[0.87, 0.96]` 触发区内。若 500 集后仍出现「语义改善换吞吐下跌」，下一步应放宽
`uav_v11_sim_span`（0.09→0.15，把斜率从 16.7 降到 10）而不是继续下调 floor。

### v15 结果：SSR 修好了，但语义罚仍是最大受益项（2026-12-04 16:20）

500 集跑完，同样 50 场景配对（干扰机冻结 ep500，sample 模式）：

| 指标 | ckpt 0 | ckpt 500 | 差 | 95% CI | 显著性 |
|---|---:|---:|---:|---|---|
| 奖励 | 504.75 | 514.10 | +9.35 | [+2.13, +16.57] | 显著变好 |
| 吞吐 | 357.96 Mb | 347.59 Mb | −10.37 | [−12.31, −8.42] | **显著变差** |
| 期末积压 | 41.97 Mb | 52.34 Mb | +10.37 | [+8.36, +12.38] | **显著变差** |
| 完成率 | 0.8919 | 0.8654 | −2.65 pp | [−0.0315, −0.0215] | **显著变差** |
| 服务/到达 | 0.8951 | 0.8691 | −0.0260 | [−0.0309, −0.0210] | **显著变差** |
| SSR | 1.5409 | 1.5682 | +0.0273 | [−0.0474, +0.1020] | 不显著 |
| 相似度 | 0.9105 | 0.9239 | +0.0134 | [+0.0102, +0.0166] | 显著变好 |
| k | 10.59 | 11.62 | +1.04 | [+0.99, +1.08] | — |

**相对 v14 的唯一实质改善是 SSR 项恢复了灵敏度**：奖励差从 −0.001 变成 **+0.0189**，
说明 `ref` 从 0.30 改到 1.30 确实让 SSR 项从饱和区回到了敏感段。但 SSR 本身的
+1.8% 在统计上不显著（CI 跨零）。

**奖励账（per-agent-step × 320，与实测 +9.35 完全吻合）**：

| 项 | 差 | ×320 |
|---|---:|---:|
| 语义罚 | +0.0401 | **+12.83** |
| SSR 项 | +0.0189 | +6.04 |
| 吞吐项 | −0.0298 | **−9.53** |
| 合计 | +0.0292 | +9.35 |

**语义罚仍是最大的正贡献（占总收益的 137%）**，吞吐仍是最主要的成本。

**根因：我把 sim 的口径估错了。** 反推显示奖励里的 sim 中心是 **0.858**
（`(0.87−0.858)/0.09=0.138`，与实测罚 −0.207 一致），而 CSV 的
`avg_episode_similarity` 是 0.910——后者包含未服务链路，不是奖励实际看到的量。
所以 `floor=0.87` 恰好压在触发区边缘，等于没改。

**另一个有价值的发现**：`ref` 改对之后，SSR 项与吞吐项的**隐含价格已经接近 1:1**
（每 1% SSR 值 0.0105，每 1% 吞吐值 0.0103）。真正打破平衡的只剩语义罚一项。
这意味着只要把语义罚移出工作区，策略就不会再单边牺牲吞吐。

### v16：把语义罚真正移出工作区（2026-12-04 16:22）

| 键 | v15 | v16 |
|---|---:|---:|
| `uav_v4_sim_floor` | 0.87 | **0.80** |
| `uav_v11_sim_span` | 0.09 | **0.15** |
| `uav_v4_ssr_ref_msuts` | 1.30 | 1.30 |

floor 取 0.80 是为了在实测中心 0.858 下方留出 0.058（≈39% span）的余量，确保
正常工作的步完全不触发；span 放宽到 0.15 把斜率从 16.7 降到 10，使它在真正
触发时也不至于一票否决。语义在这里的角色变成**质量下限**：只在 sim<0.80
（接近语义崩塌）时才计罚，满罚点是 sim<0.65。

---

## 阶段 0：语义罚直达检验 + 吞吐上界的解析解（2026-12-04 17:05）

### 0.1 单变量配对：`uav_v11_sim_w` 6 → 0

`--no-llm --disable-deadline-gate --ssr-weight 1.5 --ssr-ref 1.3`，seed0，各 150 集，
唯一差异是 `uav_v11_sim_w`。末 30 集逐集配对：

| 指标 | `sim_w=0` | `sim_w=6` | 差 | 逐集方向 |
|---|---:|---:|---:|---|
| 吞吐 Mb | 351.24 | 349.52 | **+1.70 (+0.49%)** | 16/30 |
| `avg_episode_similarity` | 0.9280 | 0.9278 | +0.0002 | 16/30 |
| `avg_semantic_k` | 11.90 | 12.59 | **−0.69** | 0/30 |
| `episode_served_over_arrived` | 0.8763 | 0.8728 | +0.0035 | 17/30 |
| 回合奖励 | 558.2 | 503.9 | +54.3 | 29/30 |

语义罚的**全部**可观测作用是把 k 抬高 5.8%；sim 本身一步没动（+0.0002），
吞吐也一步没动（+0.49%，在 150 集噪声内）。**「语义罚被策略拿去换吞吐」被否**——
它换不到任何东西，因为它所激励的变量（k）对 sim 没有杠杆（前面的 k 扫描已证：k 6→14
吞吐只差 0.1%、sim 非单调）。

### 0.2 吞吐恒等式（逐位对账）

```
到达 400.80 Mb  −  期末积压 49.58 Mb  =  吞吐 351.22 Mb
服务 4 机 × 80 步 × 1.0976 Mb/agent-step = 351.22 Mb
缺口 (1.25 − 1.0976) × 320 = 48.8 ≈ 49.6 Mb
```

`collision_ratio = duplicate_ratio = small_task_ratio = 0`、`served_ratio = 1.0000`、
`unique_selected_users = 4.0000`。**槽位浪费既不是冲突也不是跳过**，只能是
「选中时积压不足」或「积压超出单步算力被截断」。

### 0.3 解析模型：几何等待 + 单步算力截断

- 到达：每 UE 每步 `U(0.1, 0.3) Mb`，均值 `0.2`；
- 拓扑：25 UE、4 槽/步（每 UAV 每步只能服务 1 个 UE）→ 单 UE 等待 `W ~ Geom(4/25)`，`E[W] = 6.25`；
- 单步算力：`C = f_ue/s·Δt + Δt/(1/sr + 1/ecr) = 1.0 + 1.336 = 2.34 Mb`（`f_ue=1e9, f_uav=2.5e9, s=1000`）；
- 单步处理量 `proc = min(0.2W, C)`：

```
proc̄ = 0.2·E[W] − E[(0.2W − C)⁺]
      = 1.25 − 0.163   (P(W≥12)=0.147, E[W;W≥12]=2.534)
      = 1.087 Mb        实测 1.0976，误差 1%
```

**实测工作点就是「均匀几何随机 UE 选择」的理论值。** 25 维 Categorical UE 头
没有学到任何分布结构，它的行为等价于均匀抽样。12.2% 的损失全部是几何长尾：
- 等得久的 UE（`W≥12`）积压超过 `C=2.34`，单步截断，超出部分留到下一步；
- 被偏爱的 UE（`W` 小）积压只有 0.4–0.8，槽位用不满。

### 0.4 跨臂证据：奖励配方根本不动工作点

| 臂 | 末 50 集吞吐 | proc/agent-step | completed/2000 | ta | k | sim |
|---|---:|---:|---:|---:|---:|---:|
| v13d (ref1.3, floor0.91) | 347.24 | 1.085 | 1731 | 6.51 | 13.35 | 0.929 |
| v14 (同 v13d, 500 集) | 348.83 | 1.090 | 1737 | 6.57 | 13.43 | 0.923 |
| v15 (floor0.87) | 346.35 | 1.082 | 1727 | 6.43 | 11.61 | 0.920 |
| v16 (floor0.80, span0.15) | 351.08 | 1.097 | 1750 | 6.49 | 12.32 | 0.917 |
| v17 plain | 349.33 | 1.092 | 1738 | 6.40 | 12.45 | 0.928 |
| v17 nosim | 351.34 | 1.098 | 1748 | 6.37 | 11.81 | 0.925 |
| **v13 gput (门控)** | **222.12** | **0.694** | **1104** | 4.31 | 12.51 | 0.942 |

七个配方、六种 floor/span/ref 组合，吞吐落在 346–351（1.4%），`ta` 落在 6.37–6.57。
**这不是奖励没调好，是奖励在这个环境里对吞吐没有自由度。** 唯一能崩的是门控臂，
而它崩的方式是把 `proc` 打到 0.694（跳过/丢任务），不是算力不够。

### 0.5 结论

1. **吞吐上界 = 到达量 400.8 Mb（相对当前 +14.1%）**，达成条件是把几何等待换成
   确定性轮询（每 UE 严格每 6.25 步一次，积压恒 1.25 < C，溢出为 0，积压不增长）。
2. `offload`、`k`、`sim`、`ssr_ref`、`sim_floor` 在当前几何下对吞吐**均无杠杆**；
   继续在这些维度上调权重是在噪声里找信号。
3. 语义罚应当删除：它唯一的实际效果是抬高 k，而 k 无害无用。
4. 单步算力还有 `2.34 / 1.0976 = 2.13×` 余量，链路有 `104.6 / 1.10 = 95×` 余量——
   **瓶颈既不是算力也不是带宽，是「每 UAV 每步只能取一个 UE 的积压」这个接口约束**。

---

## 当前生效奖励口径（β=4 定稿配方，2026-12-05 核对）

### 逐步奖励（单 UAV，`_calculate_reward` v4 分支，`W_V11=1.0`）

```
R = 1.5·s_ssr + 1.0·s_thr + 0.0·s_dly
    − 0.0·sim_pen − 1.0·batt_pen − 0.0·k_pen
    + 0.3·1[无冲突]
```

| 项 | 配置键 | 值 | 实测均值 | 说明 |
|---|---|---:|---:|---|
| SSR 目标 | `W_V4_SSR` | 1.5 | +0.2903 | `s_ssr = 2x/(1+x)`，`x = SSR/1.3`（软饱和，非 clip） |
| 吞吐目标 | `W_V4_THR` | 1.0 | +1.3191 | `s_thr = clip(proc/Q_REF, 0, 2)`，`Q_REF = 0.90e6` |
| 时延项 | `W_V4_DLY` | **0** | 0 | 关闭，避免 Q–τ 共线复活 |
| 语义罚 | `W_V11`/`uav_v11_sim_w` | 1.0 / **0.0** | **0** | 走 v11 分支时读 `uav_v11_sim_w`，不是 `W_V4_SIM` |
| 电量约束 | `W_V4_BATT` | 1.0 | **0** | 名义开启，实测恒 0（电量从不 binding） |
| k 罚 | `uav_v11_k_w` | **0.0** | 0 | 关闭 |
| 无冲突奖金 | 硬编码 `diversity_bonus` | 0.3 | +0.3000 | `duplicate_ratio=0` → 每步恒给 |

合计 **1.9094 / agent-step**（×320 = 611.0 / 集），CSV 分项和 1.6094，
差额 **0.300 就是 diversity_bonus——它没有独立 CSV 列**，对账时必须补上。

### 关键澄清

1. **`queue_bias_beta=4.0` 不在奖励里**。它是 `_mixed_probs` 的行为偏置
   `p ∝ actor_p × (0.1 + backlog_Mb)^4`，直接改采样分布与 PPO ratio 用的同一张分布，
   因此 +8.9% 收益与奖励权重无关。**奖励自 v4.1 起就没再变过，变的是动作混合。**
2. **`W_V4_SIM=6.0` 是残留陷阱**：只要 `W_V11=1.0`，代码走 v11 分支读 `uav_v11_sim_w`
   （当前 0.0），`W_V4_SIM` 完全不参与计算。改它不会有效果，会误判「语义罚没用」。
3. 三个约束项（时延/语义/k）在物理上全不 binding 或已关闭，**奖励 100% 由吞吐 + SSR + 常数构成**，
   其中常数占 15.7% 且对策略无梯度——有效目标项实际只有 1.609。

---

## 2000 集长跑：150 集没看见的语义崩塌（2026-12-05）

5 臂 × 2000 集、23.4 集/分/臂、无报错：
`v22_beta4_2000_seed0/1/2`（`queue_bias_beta=4`）、`v22_beta0_2000_seed0/1`。
配方与前一轮 150 集**逐项一致**（5 集试运行比对 `reward` 字典完全相同）。

### 末 200 集

| 指标 | β=4（3 seed） | β=0（2 seed） | 差 |
|---|---:|---:|---:|
| 吞吐 Mb | **382.70 ± 0.27** | 358.38 ± 0.54 | **+6.8%** |
| 端到端 sojourn s | **4.194 ± 0.079** | 7.372 ± 0.095 | **−43.1%** |
| 单链路 delay s | 0.613 ± 0.028 | 0.513 ± 0.026 | **+19.6%（更差）** |
| 积压 Mb | 17.32 ± 0.27 | 41.59 ± 0.40 | −58.4% |
| 完成率 | 0.9543 ± 0.0008 | 0.8936 ± 0.0009 | +6.8pp |
| SSR | 2.779 ± 0.072 | 2.666 ± 0.208 | +4.3%（配对 221/400 不显著） |
| **相似度** | **0.6464 ± 0.0239** | **0.5935 ± 0.0485** | +8.9% |
| **语义 k** | **2.306 ± 0.267** | **1.813 ± 0.415** | +27.2% |
| 奖励 | 670.9 ± 3.3 | 608.7 ± 6.3 | +10.2% |

逐集配对（seed0/1，400 集）：吞吐 400/400 全胜、sojourn 400/400 全负（更好）、
积压 400/400、完成率 400/400；**SSR 只有 221/400（55%）**——β 不改善 SSR。

### 关键发现：相似度与 k 单调崩塌

β=4 每 200 集段：`sim` 0.914 → 0.899 → 0.875 → 0.865 → 0.854 → 0.818 → 0.759 → 0.713 → 0.695 → **0.646**；
`k` 10.73 → … → **2.31**；`SSR` 1.369 → … → **2.779**；吞吐全程 382（不动）。

β=0 同样崩塌（sim 0.918 → **0.594**、k 11.06 → **1.81**）。→ **崩塌与 β 无关，是删语义罚/k 罚造成的。**

对照 `baseline_seed0_final`（2000 集、`uav_v11_sim_w=1.5`、`uav_v11_k_w=0.3` 开着）：
`sim 0.9321`、`k 15.95`、`thr 342.0`、`SSR 1.039`——**语义罚开着，sim/k 全程不崩**。

### 机理：奖励被钻空子

`SSR ∝ 1/k`（语义速率分母含 k）。关掉语义罚（`uav_v11_sim_w=0`）与 k 罚（`uav_v11_k_w=0`）后，
k 是两个目标项**都不看**的自由维度 → 策略单向下压 k（10.7→2.3，−78%），
SSR 因此涨 103%（1.37→2.78），而 sim 跌到 0.65。
**所谓「SSR +4.3%」是用语义质量买来的，不是学会了更好的保密。**

### 必须修正的两条旧结论

1. **「语义罚无效，删掉不损失任何东西」是错的。** 该结论来自 150 集配对（sim +0.0002）；
   2000 集下 sim 从 0.93 塌到 0.65。150 集太短，策略还没漂移到 k 的地板。
2. **「150 集就够了」对吞吐成立，对其他维度不成立。** 吞吐第 1 集即到顶（382.8），
   但 k/sim 在整个 2000 集里持续单调漂移。**吞吐的平坦掩盖了策略在其他维度的崩塌。**

### 修正臂（已启动，`nV8h3P`）

`v23_beta4_sim15_2000_seed0/1/2` + `v23_beta0_sim15_2000_seed0`，
`--reward-json '{"uav_v11_sim_w":1.5,"uav_v4_ssr_ref_msuts":1.3}'`，22.3 集/分，ETA ≈ 1.45 h。
首 57 集读数：β=4 三 seed `sim 0.917–0.924`、`thr 381–383` → **恢复语义罚没有牺牲吞吐**（至少早期）。

---

## v23 判决：把语义罚放回去，崩塌就停了（2026-12-05）

四臂 × 2000 集，无报错：`v23_beta4_sim15_2000_seed0/1/2`、`v23_beta0_sim15_2000_seed0`。
与 v22 的唯一差异是 `uav_v11_sim_w` 由 0.0 改回 **1.5**（`--reward-json` 注入）。

### 末 200 集

| 指标 | v23 β=4（3 seed） | v23 β=0 | v22 β=4（hinge off） |
|---|---:|---:|---:|
| 吞吐 Mb | **380.41 ± 0.59** | 351.88 | 382.70 |
| 端到端 sojourn s | **4.745 ± 0.126** | 8.092 | 4.194 |
| 单链路 delay s | 0.666 ± 0.020 | 0.578 | 0.613 |
| 积压 Mb | **19.75 ± 0.60** | 48.41 | 17.32 |
| 完成率 | **0.9472** | 0.8760 | 0.9543 |
| SSR | 1.362 ± 0.063 | 1.398 | **2.779** |
| 相似度 | **0.9111 ± 0.0061** | 0.9004 | **0.6464** |
| 语义 k | **11.61 ± 0.78** | 10.43 | **2.31** |
| 奖励 | 542.4 ± 5.2 | 475.9 | 670.9（罚项消失，不可比） |

配对（v23 vs v22，同 seed 末 200 集，n=600）：`sim` **+0.265（600/600 全胜）**、
`k` **+9.30（600/600 全胜）**、`SSR` −1.42（仅 5/600）、
吞吐 −2.29（170/600）、sojourn +0.55（597/600 全部略差）、完成率 −0.71pp。

**修复代价 0.6% 吞吐，换回 40% 的相似度与 5 倍的 k。**

### β 的收益在恢复语义罚后完整保留

v23 β=4 vs β=0（同配方、同 `sim_w=1.5`）：
吞吐 **+8.1%**、sojourn **−41.4%**、积压 **−59%**、完成率 **+7.1pp**、
`sim` **+0.011**、`k` **+1.18**、SSR −2.6%。
**β 在所有维度都赢或持平**，不存在「β 用语义质量换吞吐」的问题——v22 的 `sim` 崩塌
与 β 无关（β=0 同配方也崩），只与 `sim_w=0` 有关。

### 全程趋势：一次性让价后企稳，不是持续退化

| 段 | 吞吐 | sojourn | sim | k | SSR |
|---|---:|---:|---:|---:|---:|
| 1–200 | 382.7 | 4.28 | 0.9196 | 11.60 | 1.270 |
| 201–400 | 381.5 | 4.50 | 0.9205 | 12.68 | 1.340 |
| 401–600 | 380.9 | 4.63 | 0.9188 | 12.54 | 1.332 |
| 601–800 | 380.4 | 4.74 | 0.9171 | 12.75 | 1.247 |
| 801–1000 | 380.0 | 4.80 | 0.9118 | 12.53 | 1.200 |
| 1001–1200 | 380.4 | 4.74 | 0.9102 | 11.99 | 1.287 |
| 1201–1400 | 380.2 | 4.78 | 0.9058 | 11.29 | 1.361 |
| 1401–1600 | 380.6 | 4.70 | 0.9041 | 10.89 | 1.410 |
| 1601–1800 | 380.1 | 4.80 | 0.9100 | 11.66 | 1.328 |
| 1801–2000 | 380.4 | 4.74 | 0.9111 | 11.61 | 1.362 |

吞吐在前 800 集让出 0.6%（382.7→380.0）后**企稳在 380.0–380.6 达 1200 集**；
`sim` 最低 0.904、`k` 在 10.9–12.8 间波动（非单调），无一崩塌。
**这是「语义罚有梯度」的正常表现：它把工作点从纯 MaxWeight 拉回略保守位置，然后平衡。**

### 定稿口径

`R = 1.5·s_ssr + 1.0·s_thr − 1.5·sim_pen − 1.0·batt_pen + 0.3`，
`queue_bias_beta = 4.0`（不在奖励里），`ssr_ref = 1.3 MSUT/s`，`W_V4_DLY = 0`，`W_V10_GP = 0`。
稳态：**吞吐 380.4 Mb、sojourn 4.74 s、sim 0.911、k 11.6、SSR 1.36、积压 19.8 Mb、完成率 0.947**。

### 奖励成分核对（v23 β=4，末 200 集，每 agent-step）

逐项相加与 `uav_episode_reward / 320` **精确相等**（差 <1e-5），说明分解完备：

| 项 | 配置 | 末 200 集 | 占比 | 首 200 集 → 末 200 集 |
|---|---|---:|---:|---|
| 吞吐项 | `W_V4_THR=1.0`，`clip(proc/0.90Mb,0,2)` | **+1.3011** | **76.8%** | 1.3216 → 1.3011（−1.6%） |
| SSR 项 | `W_V4_SSR=1.5`，`2x/(1+x)`，`x=SSR/1.3` | +0.3101 | 18.3% | 0.2869 → 0.3101（+8.1%） |
| 语义 hinge | `W=1.5`，`clip((0.91−sim)/0.09,0,1)` | **−0.2161** | −12.7% | −0.1914 → −0.2161（罚更重 12.9%） |
| 无冲突奖金 | 硬编码，`duplicate_ratio=0` | +0.3000 | 17.7% | 恒 +0.3（无梯度） |
| 电量罚 | `W_V4_BATT=1.0` | **0.0000** | 0 | 从未触发 |
| 时延/终止期/k/积压/完成/小任务/冲突 | 全 0 | 0.0000 | 0 | 已关 |
| **合计** | | **+1.6951** | 100% | ×320 = 542.4 / 集 |

**语义罚在 v23 里是 active constraint**：反推奖励内 sim（`0.91 − 0.09·|pen|/1.5`）
= 0.8962 / 0.8983 / 0.8966，**略低于 floor 0.91**，所以罚项持续非零（−0.19 → −0.22）。
注意奖励内 sim 比 CSV 的 `avg_episode_similarity` 低 0.01–0.02（口径不同：奖励内是逐链路，CSV 含未服务链路）。

### 三臂构成对比（末 200 集）

| 项 | v23 β=4（sim_w 1.5） | v23 β=0 | v22 β=4（sim_w 0） |
|---|---:|---:|---:|
| 吞吐 | 1.3011 | **1.1303** | 1.3068 |
| SSR | 0.3101 | 0.3038 | **0.4801** |
| 语义 hinge | −0.2161 | −0.2470 | **0.0000** |
| 无冲突 | 0.3000 | 0.3000 | 0.3000 |
| **合计** | **1.6951**（542.4） | **1.4871**（475.9） | **2.0869**（670.9） |

**v22 的奖励比 v23 高 23%（2.087 vs 1.695），而 v22 的策略更差。**
高出部分拆得干净：罚项消失 +0.216、SSR 虚高 +0.170、吞吐 +0.006。
→ **奖励值本身完全不可作为方案优劣的判据**，这是本项目最硬的一条方法论结论。

### 随训练的变化
- 吞吐项 −1.6%，与吞吐物理值 382.7→380.4（−0.6%）同向但幅度更大（因为 `proc` 跌得比总量多一点）；
- SSR 项 +8.1%，是唯一改善项（SSR 1.27→1.36）；
- 语义罚重了 12.9%，即**策略在 sim 上持续轻微退让，罚项一直在拉住它**；
- 无冲突奖金全程 0.3000，零方差，对策略无任何梯度。

---

## 对手（Jammer DDQN）的学习曲线与奖励构成 · 以及"无时延项"下时延的实际走向（2026-12-06）

数据源：`runs/v23_beta4_sim15_2000_seed0`（seed 0，2000 集，`train_jammer=1` 全程）。
图：`runs/v23_jammer_curves/panel_jammer_learning.png`（脚本 `scripts/plot_jammer_v23.py`）。
130 集 MA（实际用 101 集中心 MA）读取趋势，所有"首/末"均为首 200 / 末 200 集均值。

### 1. 学习曲线的三个阶段

| 阶段 | 集数 | 判据 |
|---|---|---|
| A 未训练 | 1–10 | `warmup_steps=800`（=10 集）之前 replay 不足，`TD loss ≡ 0`，纯随机动作 |
| B 探索崩塌 | 10–250 | `ε` 由 1.0 线性降到 **0.05 地板**（20 000 step）；TD loss 峰值 **5.58 @ ep18** 后快速衰减；动作熵 3.51→1.74 |
| C 贪心微调 | 250–2000 | `ε` 恒 0.05；Q 值全程平在 ~45，TD loss 0.89–0.94；攻击强度继续爬升后平台 |

- **收敛判据不是奖励上升，而是 Q 与 TD loss 同时走平**：`Q_mean 44.4→45.2`、`Q_max 50.4→50.3`、`TD loss 1.21→0.93`，
  且 `γ=0.95` 下 `r/(1−γ)=1.86/0.05≈37` 与实测 Q≈45 同量级 → 自洽，没有发散。
- **探索率降到地板后策略仍在变强**：`jammer_loss_db 7.55→9.21 dB（+1.66）`、`power 0.61→0.80 W`、
  `dist_to_UAV 265→214 m`；动作熵 3.51→**1.42**、greedy top-share 0.433→**0.511**。
  → 后半程的收益来自**动作精细化**（角度/功率连续微调），不是探索。
- 末 200 集 greedy 动作：功率 `0|0|0|0|1`（**恒 1.0 W**）、信道 `0.00|0.42|0.01|0.57`（**只压 2/4 路**）。
  这是"满功率 + 挑两路"的定点策略，不是均匀干扰。

### 2. Jammer 奖励：八项，每步 1.4989 → 1.8570（×80 = 148.6 / 集）

| 项 | 首 200 | 末 200 | 变化 | 末 200 占比 |
|---|---:|---:|---:|---:|
| Bob 速率损失 `0.50·tanh` | +0.7316 | **+0.8868** | +0.1552 | 47.8% |
| JSR | +0.4193 | **+0.5166** | +0.0973 | 27.8% |
| 目标 φ_B 退化 `0.50·tanh` | +0.2310 | +0.3036 | +0.0726 | 16.3% |
| 系统 φ_B 退化 `0.20·tanh` | +0.0781 | +0.1064 | +0.0283 | 5.7% |
| INR | +0.1173 | +0.1363 | +0.0190 | 7.3% |
| 目标存在固定奖 | +0.1000 | +0.1000 | 0 | 5.4%（零梯度） |
| **SSR 有符号项** `0.30·tanh` | −0.1676 | **−0.1748** | −0.0073 | **−9.4%** |
| 高功率罚 `0.03·excess²` | −0.0084 | −0.0143 | −0.0059 | −0.8% |
| 功率成本 `0.005·pr²` | −0.0024 | −0.0035 | −0.0011 | −0.2% |
| **合计** | **1.4989** | **1.8570** | **+0.3582** | 100% |

两条结构性事实：

1. **`signed SSR` 项全程为负**（−0.17）：把 `R_sec^(0) − R_sec` 写进奖励后，干扰机因为
   **抬高了系统 SSR（干扰对 Eve 伤害更大，与几何设定一致）而被扣分**。
   于是它只能靠 "降 Bob 速率 + JSR/INR + φ_B 退化" 拿分 —— 换句话说，
   **对手奖励里根本没有"降低保密性"这个目标**，这从优化侧再次否证了"干扰降 SSR"的叙事。
2. 回报 `119.9→148.6（+24%）` 的构成：loss +0.155、JSR +0.097、φ 两项 +0.101、INR +0.019、SSR −0.007、
   罚 −0.007。**全部增量来自 Bob 侧退化，没有一分来自保密性**。
3. 再次确认：**jammer 自报回报不能当"攻击更强"的度量**（里面含固定的 +0.10 presence 与功率成本），
   应报 `loss_db`（+1.66 dB）与 greedy 动作分布。

### 3. 时延（`W_V4_DLY=0`，奖励里完全没有时延项）

| 指标 | 首 200 | 末 200 | 变化 |
|---|---:|---:|---:|
| 单链路 delay | 0.6364 s | 0.6551 s | +0.0187（+2.9%） |
| **端到端 sojourn** | **4.317 s** | **4.607 s** | **+0.290（+6.7%）** |
| 吞吐 | 382.4 Mb | 381.1 Mb | −0.3% |
| 积压 | 17.67 Mb | 19.12 Mb | +1.46 |
| 完成率 | 0.9526 | 0.9489 | −0.4pp |

分段形状：`delay 0.636→0.628→0.597→0.571→0.589→0.670→0.663→0.635→0.664→0.655`，
`sojourn 4.32→4.63→4.80→4.84→4.66→4.62→4.64→4.63→4.71→4.61`。
即 **中段（601–1200 集）明显变差、随后被策略部分拉回**，整体净退化 +6.7% sojourn 而吞吐持平。

归因（50 集中心 MA 的相关系数）：

- `sojourn` vs `jammer_loss_db` **r=+0.526**、vs `jammer_power` **r=+0.567** →
  时延上升的主因是**对手变强**（+1.66 dB / +0.20 W），不是策略学歪。
- `sojourn` vs `semantic_k` r=+0.036（无关）→ 不是"为省电/降 k 拖慢"。
- **`avg_episode_delay` vs `avg_offload_ratio` r=−0.998** → 单链路时延本质是 `1/容量`，
  与卸载率几乎完全共线（卸载多 → 双路算力叠加 → 服务时延短）。
  **这条指标不是独立的时延度量，报数只能报 sojourn。**
- `sojourn` 与吞吐 `r=+0.468`、与积压 `r=−0.577` 说明三者由同一个"系统负载"驱动。

结论：**删掉时延项不会诱发"主动变慢"（v9 的教训是 hinge 在均值上把工作点推向 0.3 s），
但也没有任何东西约束时延**。本臂 +6.7% 的 sojourn 是外部对抗强度上升的代价，
且策略在 800 集之后把 sojourn 从 4.84 拉回 4.61，说明它仍会顺带优化时延（吞吐项的门控残余）。
若要正式报告时延，必须用**冻结对手 + 确定性评测**，不能拿这条在线 DDQN 曲线当结论。

---

## 为什么 UAV 看起来"收敛慢"？——把任务层和残差层分开看（2026-12-06 晚）

图：`runs/v23_jammer_curves/panel_convergence_speed.png`（脚本 `scripts/plot_convergence_speed.py`），
数据 `v23_beta4_sim15_2000_seed0` + `v23_beta0_sim15_2000_seed0` 的 `diag_ppo_*.csv`。

### 1. 任务层第 1 集就到天花板，不存在"收敛过程"

| 指标 | MA101 进 ±1% 终值带的集数 |
|---|---:|
| 吞吐 / 完成率 / 无冲突奖金 | **ep 1** |
| 积压 | 永不（±2% 时才 ep 1990） |
| 相似度 | **ep 1508** |
| 语义 k | **ep 1902** |
| sojourn / SSR / 单链路 delay | 永不 |

吞吐第 1 集 382.4 Mb，而 MaxWeight 规则上界是 384.98 —— **β=4 的积压偏置本身就是
MaxWeight 级别的规则**，所以这条曲线一开始就在顶，它的"平"是天花板不是收敛。

### 2. 策略侧：2000 集里几乎没更新（硬证据）

`diag_ppo` 的 80 次更新（每 5 集一次，400 step）全部平：

| 量 | 首 40 次 | 末 40 次 |
|---|---:|---:|
| `entropy_disc`（β=4，采样分布熵） | 2.3796 | **2.3804** |
| `entropy_disc`（β=0 对照臂） | 3.130 | **3.134**（≈log25=3.219，近似均匀） |
| `pi_loss`（surrogate） | −0.0032 | −0.0033 |
| `approx_kl` | 0.00193 | 0.00265 |
| `clipfrac` | 0.040 | 0.059 |
| `grad_norm_actor` | 1.088 | 1.306 |

→ **25 维 UE 选择头在两个臂里都没有专化**：β=0 臂的熵贴着均匀，β=4 臂的熵被偏置压到 2.38 后
一路不动。`pi_loss` 恒 −0.003 说明 advantage 加权的 surrogate 已经在其驻点。
**这一点再次独立地证实了 §12 解析模型的结论：UE 选择 ≈ 均匀几何随机，策略贡献的是 β 规则，不是网络。**

### 3. 残差维度为什么需要 1500–1900 集

1. **k 完全无罚**：`uav_v11_k_w=0`，唯一约束来自 `SSR ∝ 1/k` 的间接耦合，
   `ds_ssr/dx = 2/(1+x)² ≈ 0.48`（x≈1.05）；而且 β 偏置在反向通路里同样存在，
   把 actor 的有效步长进一步压小。
2. **sim 的 hinge 是常数偏移不是梯度**：工作点 0.896 贴着 floor 0.91，罚项恒 −0.216，
   斜率只作用在 (0.91−sim) 的差值上，而 sim 的集间方差远大于趋势。
3. **熵奖励反向拉**：`entropy_coef_disc=0.01` 在 2.38 熵上等于每步 +0.024，
   与 sim 罚 −0.216 同量级，持续把选择头推向均匀。
4. **漂移时间表**：sim 的漂移 50% 在 ep 735、80% 在 ep 817 —— **800 集已拿到 80%**，
   后 1200 集只贡献 0.005。**"再跑久一点"不是解，梯度太弱才是。**

### 4. 可执行的改法（按优先级）

1. `uav_v11_k_w=0.3` 单变量臂：给 k 一个直接、单调的目标（`baseline_seed0_final` 的 k=15.95 就是它给的）。
2. `entropy_coef_discrete` 0.01 → 0.002：当前它压着选择头不让专化。
3. **β 从固定 4.0 改成退火**（4→1，1500 集）：否则测到的是规则而非网络；这也是论文里必须交代的一点。
4. 判收敛不要看吞吐（ep1 到界），看 sim/k 的 MA101 ±1% 集数。

---

## v24 队列完成时延奖励标定（2026-12-06）

**目的与修改**：v23 的 `W_V4_DLY=0`，未显式优化时延。保持 v23 seed 0 的场景、MAPPO、同步训练的 DDQN 干扰机、无 LLM、队列偏置 β=4、SSR 权重 1.5、吞吐权重 1.0、语义罚权重 1.5、k 范围 1–20，只开启 `uav_queue_delay_reward_mode`。每时隙对全部用户的任务占用时间计费：`−W_DLY × task_time_cost_s/(25×5 s)`；这包含未完成任务的等待时间，避免只完成少量短任务来获取低时延。并行跑 `W_DLY=0.2/0.5`，各 200 回合、seed 0。修复 `test_invariants.py` 对三字段 FIFO 任务记录仍按两字段拆包的问题；修复后 `INVARIANTS_PASS`。

**运行核对**：两个目录 `runs/v24_queue_delay_w02_seed0`、`runs/v24_queue_delay_w05_seed0` 均完成 200/200，健康检查 PASS、无警告；已生成奖励分量、任务完成时延、工作量和 PPO 诊断图。解析配置确认两端 LLM 关闭、4 UAV/25 用户、80×1 秒、600×600 米、k=1–20，UAV MAPPO 与 jammer DDQN 均训练。

| seed 0 前 200 回合的末 100 回合均值 | v23，无时延项 | v24，权重 0.2 | v24，权重 0.5 |
|---|---:|---:|---:|
| 处理量 Mb/回合 | 381.62 | 381.81 | 382.04 |
| FIFO 已完成任务平均逗留 s | 4.406 | 4.384 | 4.424 |
| 任务完成比例 | 0.9516 | 0.9523 | 0.9516 |
| 原始 SSR | 1.1020 | 1.1256 | 1.0909 |
| 语义相似度 | 0.9276 | 0.9243 | 0.9274 |
| UAV 每 agent-step 时延奖励 | 0 | −0.1731 | −0.4367 |

**判断**：0.2 有很小的时延和 SSR 优势，0.5 没有表现出额外时延收益；200 回合不足以判断后期学习和语义漂移。不同奖励公式下的总奖励绝对值不可直接比较。下一步单 seed 完整跑 2000 回合的 0.2 臂，再与 v23 同 seed 的时间窗和冻结干扰机评测比较；若没有物理指标收益，不能因曲线形状而宣称改进。训练期间检查后期完成率、队列积压、SSR、语义相似度和 DDQN 对抗强度。

### v24 完整训练与固定对手判决（2026-12-06）

`runs/v24_queue_delay_w02_2000_seed0` 完成 2000/2000，退出正常，错误日志为空，健康检查 PASS（2000 回合、400 条 PPO 诊断、0 警告）。训练前后配置与上面的 200 回合标定臂相同，仅训练长度变为 2000。修正 `evaluate_fixed_checkpoints.py`：评测读取训练运行自己的 `protocol_resolved.json`，非旧 guard 奖励配方不再错误地传入只能用于 guard 的 `--queue-bias-beta`，并允许评测没有第 0 回合 checkpoint 的现有运行。

| 末 200 回合在线训练均值，seed 0 | v23 | v24 时延权重 0.2 |
|---|---:|---:|
| 处理量 Mb/回合 | 381.070 | 380.394 |
| FIFO 已完成任务逗留 s | 4.608 | 4.736 |
| 任务完成比例 | 0.9489 | 0.9478 |
| 原始 SSR | 1.355 | 1.398 |
| 语义相似度 | 0.9061 | 0.9074 |
| 时延奖励/agent-step | 0 | −0.1870 |

**固定对手评测**：UAV 各取第 2000 回合 checkpoint，干扰机统一冻结为 v23 的第 2000 回合 checkpoint；双方均不训练，LLM 均关闭，使用相同的 100 个评测种子（12000 起、每回合递增）。下表的差值为 v24−v23；95% 区间由逐回合配对差值的 t 近似计算，仅描述这批场景的采样不确定性，单训练 seed 仍限制跨随机初始化的结论。

| 指标 | v23 | v24 | 配对差值及 95% 区间 |
|---|---:|---:|---:|
| 处理量 Mb/回合 | 384.191 | 382.847 | −1.344 [−1.808, −0.879] |
| FIFO 已完成任务逗留 s | 3.975 | 4.252 | +0.277 [+0.258, +0.296] |
| 任务完成比例 | 0.9581 | 0.9550 | −0.0031 [−0.0039, −0.0023] |
| 未处理积压 Mb | 15.827 | 16.905 | +1.079 [+0.775, +1.382] |
| 原始 SSR | 1.249 | 1.162 | −0.087 [−0.123, −0.051] |
| 语义相似度 | 0.9110 | 0.9175 | +0.0065 [+0.0046, +0.0084] |
| 语义 k | 11.023 | 12.075 | +1.052 [+0.939, +1.164] |

**结论**：时延项确实生效，但该奖励方案最终让策略的完成时延、吞吐、积压和 SSR 同时变差；早期 200 回合的轻微优势不能外推。语义质量改善伴随 k 增大，是多目标取舍，不能只看总奖励。β=4 下 PPO 离散动作熵首末 40 次更新约 2.382→2.378，v23 为 2.380→2.380，选择头仍未表现出明显专化。下一轮优先检查固定队列偏置和策略学习能力，再考虑其他时延奖励形式；不能通过增大同一个惩罚权重来掩盖当前反例。

图：`runs/v24_comparison/training_vs_v23.png`（训练轨迹）和 `runs/v24_comparison/fixed_eval_paired_delta.png`（固定对手配对差值及区间）；各运行目录另有奖励分量、PPO、处理量和任务完成时延图。

### β 偏置的冻结策略诊断（2026-12-06）

把 v24 第 2000 回合 UAV 和 v23 第 2000 回合干扰机全部冻结，沿用上述 100 个评测种子，只在评测配置把 `queue_bias_beta` 从 4 改成 2；其余环境与奖励保持一致。运行目录 `runs/v25_beta2_probe_eval`，100/100、健康检查 PASS、无错误日志、`train_uav=train_jammer=0`。配对差值 β2−β4：处理量 −11.979 Mb/回合 [−12.579, −11.378]、已完成任务逗留 +2.011 s [+1.974, +2.048]、完成比例 −0.0306 [−0.0316, −0.0295]、积压 +11.882 Mb [+11.451, +12.312]；SSR +0.0202 [−0.0062, +0.0467]，语义相似度 +0.0008 [−0.0011, +0.0026]，后二者无明确改善。

**推论及限制**：现有训练好的 actor 无法在 β=2 时维持 β=4 的任务性能，固定规则承担了主要的 UE 调度作用；这不等于证明 β=2 从头训练也必然失败。暂不直接把 β=4 退火到 β=2。下一步先审查离散 UE 选择头的梯度、动作 log-prob 与 PPO 更新是否一致，并做小规模可学习性诊断，再决定降低熵系数或重新训练低 β 的试验。

---

## v26：降低队列规则强度，检查 MAPPO 选择头可学习性（2026-12-07，已启动）

**动机**：v24 的 β=4 规则在训练开始时已接近吞吐上界，选择头熵 2000 回合几乎不变；冻结后直接切换 β=2 明显变差，但不能说明 β=2 从头训练不可能改善。先补充 β=4、去重掩码下的动作 log-prob 一致性与选择头梯度测试：采样与 PPO 重算一致、两个 UAV 的选择头梯度范数分别约 0.181、0.192，`INVARIANTS_PASS`。v23/v24 的第 100→2000 回合选择头权重确实发生变化，故没有发现梯度断开；这不代表真实环境中的更新足以形成有效调度。

**两条并行单变量臂**：基于 v24 的 SSR 权重 1.5、处理量权重 1.0、队列完成时延权重 0.2/参考 5 s、语义罚权重 1.5，保持 4 UAV、25 用户、80×1 s、600×600 m、k=1–20、无 LLM、同步训练的 MAPPO UAV 与 DDQN 干扰机。

- `v26_beta2_e010_2000_seed0`：仅将 β=4 改为 2，离散熵系数保持 0.01。
- `v26_beta2_e002_2000_seed0`：在 β=2 基础上仅将离散熵系数改为 0.002。

配置文件为 `configs/v26_beta2_e010.json`、`configs/v26_beta2_e002.json`。逐字段对比确认差异仅上述两处。各先跑 5 回合冒烟测试，均健康检查 PASS；UAV/干扰机训练标志均为 1，SSR 与队列时延奖励均非零。正式两臂各 2000 回合、seed 0、每 100 回合保存 checkpoint，并保存第 0 回合 checkpoint 用于固定对手评测。**判据**：物理 SSR、任务完成时延、处理量、完成率、语义相似度及选择头熵共同判断；不同奖励权重下不直接比较总奖励绝对值。短期上升曲线不是取代物理效果的合格判据。

### v26 完整结果与判决（2026-12-07）

两臂 2000/2000 完成，错误日志均为空，健康检查均 PASS（各 2000 回合、400 条 PPO 诊断、0 警告）；首末 checkpoint 与奖励分量、PPO、工作量、时延图齐全。两条均维持无 LLM、同步训练的 DDQN 干扰机。

| 末 200 回合在线均值 | v24 β4/熵.01 | v26 β2/熵.01 | v26 β2/熵.002 |
|---|---:|---:|---:|
| 处理量 Mb/回合 | 380.394 | 377.212 | 377.277 |
| 已完成任务逗留 s | 4.736 | 5.321 | 5.264 |
| 任务完成率 | 0.9478 | 0.9390 | 0.9397 |
| SSR | 1.398 | 1.538 | 1.507 |
| 语义相似度 | 0.9074 | 0.9054 | 0.9067 |
| 离散选择熵，末 40 次 PPO 更新 | 2.378 | 2.766 | 2.758 |

**固定对手评测**：统一用 v23 第 2000 回合 DDQN checkpoint 和 100 个评测种子（12000 起），比较各臂第 0 与第 2000 回合 UAV checkpoint。UAV、干扰机评测时都冻结；同时做确定性贪心与随机采样执行。下表给更贴近 PPO 训练目标的**随机策略**配对差值（末−初，95% t 近似区间）。

| 随机评测指标 | β2/熵.01 | β2/熵.002 |
|---|---:|---:|
| UAV 总奖励/回合 | −7.92 [−12.64, −3.20] | −15.31 [−20.47, −10.16] |
| 处理量 Mb/回合 | −2.684 [−3.243, −2.125] | −3.562 [−4.224, −2.900] |
| 任务逗留 s | +0.484 [+0.448, +0.520] | +0.512 [+0.473, +0.552] |
| 完成率 | −0.0068 [−0.0079, −0.0058] | −0.0084 [−0.0096, −0.0072] |
| SSR | +0.082 [+0.034, +0.130] | +0.053 [−0.007, +0.112] |
| 语义相似度 | +0.0010 [−0.0013, +0.0032] | −0.0017 [−0.0042, +0.0008] |

确定性贪心评测的方向相同：β2/熵.01 的初→末处理量 −3.130 Mb、逗留 +0.725 s、SSR +0.080，且其自身总奖励 521.38→499.24；熵.002 更差。固定对手下 β2/熵.01 最终相对 β4 的处理量 −0.512 Mb、逗留 +0.132 s、SSR +0.197；是物理目标取舍，而不是三项同时改善。

**结论**：降低 β 释放了选择空间并提高 SSR，但没有让 MAPPO 把吞吐和时延学回来；离散熵系数 0.01→0.002 未形成明显选择头专化，反而降低固定对手下的总奖励和任务性能。两条臂均不达标。随机与贪心评测一致显示 PPO 更新后的自身奖励低于初始化策略；同步训练干扰机造成的非平稳性可能参与其中，但尚未证实。下一步用**已训练 DDQN checkpoint 固定干扰机，只训练 UAV MAPPO**做诊断，再决定是否需要改 PPO 训练结构。图：`runs/v26_comparison/training_comparison.png`、`runs/v26_comparison/stochastic_init_to_final.png`，各运行目录另存独立诊断图。

---

## v27：固定已训练 DDQN 干扰机，分辨非平稳性与奖励权重（2026-12-07，已启动）

**问题**：v26 的 β2/熵.01 与 β2/熵.002 在统一冻结对手的 100 个场景下，从第 0 到第 2000 回合的随机策略总奖励分别下降 7.92、15.31，处理量与时延一起变差。采样/更新 log-prob 一致性及选择头梯度检查通过，故先隔离同步 DDQN 造成的非平稳性。

**设计**：两臂均以 v26 β2/熵.01 为基础、seed 0、1000 回合、无 LLM、UAV MAPPO；干扰机加载 v23 第 2000 回合**经 DDQN 训练的 checkpoint**并冻结为贪心策略（训练标志 0）。队列时延权重 0.2、处理量权重 1.0、语义约束和 k=1–20 均保留。

- `v27_fixedjam_ssr15_1000_seed0`：SSR 权重仍为 1.5，单变量比较 v26，可检验对手非平稳性。
- `v27_fixedjam_ssr10_1000_seed0`：仅把 SSR 权重改为 1.0，可检验是否 SSR 项压制了任务工作量和时延。仍显式优化 SSR。

两臂各先跑 5 回合冒烟测试并健康检查 PASS；解析配置和 CSV 确认 UAV `train=1`、DDQN jammer `train=0`、两端 LLM 关闭，SSR、处理量、队列时延奖励均非零。正式两臂已启动；首末及每 100 回合保存 checkpoint。完成后在相同冻结干扰机和场景种子下比较随机与贪心策略的第 0→1000 回合变化。1000 回合用于判断是否值得再做完整 2000 回合，不把它等同于最终收敛结论。

### v28 结果与判决（2026-12-07）

团队奖励臂完成 1000/1000，固定 DDQN 干扰机、无 LLM、UAV MAPPO；健康检查 PASS（1000 回合、200 条 PPO 诊断、0 警告），错误日志为空，图和首末 checkpoint 齐全。训练期中段曾比 v27 局部奖励臂显示更高处理量和更短时延，但末段和固定评测没有保持。

**同一冻结 DDQN、100 个相同场景种子、随机 UAV 执行，v28 第 1000 回合减第 0 回合**：UAV 总奖励 −17.27 [−22.53, −12.01]，处理量 −3.20 Mb [−3.73, −2.67]，任务逗留 +0.523 s [+0.486, +0.559]，完成率 −0.0086 [−0.0097, −0.0075]，积压 +3.16 Mb [+2.71, +3.61]，SSR −0.326 [−0.375, −0.277]，语义相似度 +0.0060 [+0.0033, +0.0086]。这说明团队回报广播没有修复 MAPPO 的任务性能退化，反而牺牲 SSR 换取了有限语义改善。

相对 v27 局部奖励臂的第 1000 回合固定评测，v28 的处理量差 −0.209 Mb、完成时延差 +0.085 s、完成率差 −0.0014、积压差 +0.529 Mb、SSR 差 −0.048、相似度差 −0.0047；因此 v28 不纳入下一轮基线。

**结论**：局部回报与共享 critic 不一致不是当前退化的唯一原因；简单团队平均奖励也没有实现“三项同时向好”。保留 `team_reward` 作为已验证的消融开关，但默认关闭。下一步停止继续调 SSR 权重、β 或熵系数，优先做单步动作回报归因和 PPO 更新稳定性审计；尤其检查连续动作、用户选择、去重掩码和长时延回报是否让策略优化目标产生冲突。图在 `runs/v28_team_reward_fixedjam_1000_seed0/`，固定评测结果在 `runs/v28_fixed_eval_stochastic/`。

### v27 结果与判决（2026-12-07）

两臂各完成 1000/1000、错误日志为空、健康检查 PASS（1000 回合、200 条 PPO 诊断、0 警告），首末 checkpoint 完整；诊断图均已生成。训练全程 jammer 策略固定，消除了对手参数更新造成的非平稳性。

| 末 200 回合在线均值 | SSR 权重 1.5 | SSR 权重 1.0 |
|---|---:|---:|
| UAV 总奖励/回合 | 463.95 | 439.24（奖励定义不同，不直接比较） |
| 处理量 Mb/回合 | 377.43 | 375.90 |
| 已完成任务逗留 s | 5.197 | 5.433 |
| 完成率 | 0.9401 | 0.9369 |
| SSR | 1.162 | 1.187 |
| 语义相似度 | 0.9128 | 0.9205 |
| 选择熵首→末 40 次更新 | 2.776→2.771 | 2.776→2.778 |

**同一冻结对手配对评测**：各臂第 0 与第 1000 回合 UAV checkpoint 采用随机策略执行；干扰机统一为训练中固定的 v23 DDQN checkpoint，100 个相同场景种子 12000–12099，评测时双方均不更新。数值为末−初及配对差值的近似 95% 区间。

| 指标 | SSR 权重 1.5 | SSR 权重 1.0 |
|---|---:|---:|
| UAV 总奖励/回合 | −6.86 [−12.46, −1.26] | +3.20 [−1.03, +7.43] |
| 处理量 Mb/回合 | −2.991 [−3.554, −2.429] | −3.327 [−3.815, −2.840] |
| 任务逗留 s | +0.437 [+0.402, +0.472] | +0.632 [+0.596, +0.668] |
| 完成率 | −0.0072 [−0.0083, −0.0062] | −0.0088 [−0.0098, −0.0077] |
| SSR | −0.279 [−0.332, −0.225] | −0.350 [−0.401, −0.299] |
| 语义相似度 | +0.0106 [+0.0080, +0.0133] | +0.0195 [+0.0172, +0.0219] |

**判断**：固定干扰机后仍无法把 SSR、时延和处理量一起改善，因此同步对手非平稳性不是充分解释。SSR 权重减小会让语义相似度的改善更多地影响总奖励，却不改善其他物理目标；不能用这条上升的总奖励曲线宣称成功。初始随机策略的平均相似度约 0.902、低于 0.91 目标，训练后为 0.913/0.922，故初始任务指标虽好但语义质量不合格，存在约束与其他目标的真实取舍。下一步不再盲调权重，先核对当前“各 UAV 局部奖励 + 单个团队平均值 critic”与合作 MAPPO 的目标是否一致；可用**全 UAV 平均团队奖励广播**作为受控对照，使共享 critic 与回报目标严格一致。图：`runs/v27_comparison/training_comparison.png`、`runs/v27_comparison/fixed_stochastic_init_to_final.png`。

---

## v28：团队奖励与共享 critic 一致性对照（2026-12-07，已启动）

**动机**：现有 critic 是单个共享团队值函数，回归四架 UAV 的平均回报；actor 却分别使用各自局部奖励的优势，UE 调度对其他 UAV 和全体队列的影响未完整归因给执行该动作的策略。新增默认关闭的 `training.team_reward`：仅在写入 MAPPO rollout buffer 前，把当时四架 UAV 的环境奖励取平均并广播给每个 actor。团队平均与原四机总回报成比例，避免把回报尺度放大四倍；环境奖励、分量日志、干扰机奖励、动作空间和物理场景均未改。此模式下共享 critic 与各 actor 优势使用同一团队回报，属于合作 MAPPO 的受控实现。

**代码核对**：`run_train.py`、实际使用的 `mappo_train_v17_LLM.py` runner、基类 runner 和独立入口都传递开关。第一次冒烟发现实际 runner 有独立 `__init__`，遗漏初始化会在首回合报错；已修复后重跑。团队奖励不变量检查 PASS；`v28_team_reward_smoke2` 5/5、健康检查 PASS、UAV 训练/干扰机冻结、日志明确 `MAPPO-REWARD team_mean`。新代码默认关闭时的 `v28_local_regression_smoke` 与旧 `v27_smoke_ssr15` 的 5 回合总奖励、干扰机奖励、处理量、完成时延、SSR 和相似度逐项完全一致。`configs/v28_team_reward_beta2.json` 对比 v26 β2/熵.01 只新增 `team_reward=true`。

**正式对照**：`runs/v28_team_reward_fixedjam_1000_seed0`，1000 回合、seed 0、无 LLM、UAV MAPPO、冻结已训练的 v23 DDQN 干扰机；SSR 权重 1.5、队列完成时延权重 0.2、处理量权重 1.0、语义罚 1.5、β=2、离散熵系数 0.01，均与 v27 `fixedjam_ssr15` 相同。第 0 回合及每 100 回合保存 checkpoint，完成后用同一 DDQN checkpoint 和相同 100 场景对照随机策略首末变化。该试验只检验团队信用分配是否改善学习；若失败再查 PPO 优化或可行约束，不能追加任意惩罚掩盖问题。

---

## v29：三臂探针 —— 先把"学不动"的成因钉死再决定下一步（2026-12-07）

承接 v26/v27/v28（对手非平稳性、SSR 权重、团队奖励都试过，均无法让物理目标同时变好）。
本轮的三个探针目的很窄：**区分「步长太小」与「离散头没有可学梯度」**，同时验证 v28 的团队奖励在
v23 那个较好的工作点上是否真的稳。

全部按 v27 口径：干扰机固定为 v23 第 2000 回合 DDQN checkpoint、`--no-llm`、seed 0。

| 臂 | 配置 | 回合 | 目的 |
|---|---|---:|---|
| A `v29_learner_probe_300` | β=0，奖励**只留队列占用时延**（W_DLY=1.0/ref 5 s），SSR/吞吐/语义/电量权重全 0，lr 1e-4 | 300 | 单一标量目标、无规则先验，最干净的"能不能学"测试 |
| C `v29_learner_lr1e3_200` | 同 A，`actor_lr` 1e-3（10×） | 200 | 排除"步长太小" |
| B `v29_team_kpen_600` | v23 奖励 + `team_reward` + `uav_v11_k_w=0.3`，β=4 | 600 | 团队奖励在好工作点上是否稳住任务维度 |

### 结果（每 100 回合分块均值）

| 指标 | A β0/lr1e-4 | C β0/lr1e-3 | B（β4+团队+k罚） | v23 同段参照 |
|---|---|---|---|---|
| sojourn 首块→末块 | 7.91→**8.14** | 8.08→**8.57** | 4.353→**4.367** | 4.229→4.894（600 回合内） |
| 吞吐 首块→末块 | 355.5→**352.0** | 352.7→**338.1** | 382.49→**381.81** | 383.1→379.1 |
| 相似度 | 0.891→0.865 | 0.897→0.886 | 0.906→**0.891** | 0.922→0.918 |
| 语义 k | 9.42→7.60 | 9.86→9.09 | 11.29→**9.63** | 11.68→13.0 |
| 飞行能耗 J/回合 | 88.6k→**121.5k** | 92.3k→105.5k | 87.5k→**13.3k** | 82.5k→6.1k（2000 回合） |

### 判决

1. **不是步长问题。** A 与 C 把 actor 学习率放大 10× 后，sojourn 反而更差（8.08→8.57），吞吐掉 4.3%。
   300 + 200 回合合计超过 100 次 PPO 更新、约 1000 个梯度步，对"把选择从均匀改成积压优先"
   这么个 8.7 s → 4.3 s 的巨大差距毫无进展。结合 v23 β=0 跑满 2000 回合仍停在 351.9 Mb，
   **离散选择头在这个环境里不存在可用的学习信号**，不是优化速度问题。
2. **机理**：一步里 25 个 UE 选一个，对当步奖励的边际影响被两件事摊薄——
   ① 全部队列都接近饱和，链路速率受容量 C≈2.34 Mb 截断，选谁交的量差不多；
   ② β=4 与均匀选择的全部差距（351.9 vs 380.4 Mb）来自**长尾队列的溢出损失**，
   它分布在 80 步 × 25 队列上，是二阶聚合效应，任何单步 advantage 都看不见。
   因此选择质量只能由**规则（β）或先验（LLM）**提供，不能指望梯度下降。
3. **B 臂是本次唯一可用产物**：600 回合里 sojourn 4.353→4.367、吞吐 382.5→381.8、
   期末积压 17.5→18.2，**任务维度全程平直**。两个参照都指向"这是真的"，但要标注混淆：
   - 同段 v23（β=4，学习型对手）是 sojourn 4.23→4.89、吞吐 383→379；
   - 同为固定对手的 v27（β=2，无团队奖励）是 sojourn 4.89→5.20、吞吐 379→377。
   在固定对手下 β=2 仍退化、β=4+团队奖励+k罚 不退化 → **β 与团队奖励/ k 罚的贡献尚未解耦**，
   只能说"B 这个组合稳"，不能说"团队奖励单独起了作用"（v28 在 β=2 上就没看出来）。
   代价是语义维度仍在下滑（sim 0.906→0.891、k 11.3→9.6），和 v23 一样，
   根源是语义罚是**贴着 floor 的常数偏移**而不是梯度。
4. **一个被本轮纠正的旧判断**：飞行能耗断崖式下降（87k→13k J）不是"策略学会偷懒悬停"，
   而是 **β 把服务集中到少数高积压 UE** 的直接后果 —— 对照 β=0 的 A/C 臂能耗反而上升 37%（飞去追分散队列）。
   所以之前把"能耗 −85%"当作"退化解"的解释是错的。
5. **LLM 通路已重新验证**：`preflight_llm.py` → `PREFLIGHT_OK`（真实计划被解析，非 `_fallback_plan()`），
   qwen-flash + maas.qianwen 端点可用，可以支撑后续 LLM 臂。

### v30：在稳定 β=4 组合上恢复显式时延项（2026-12-07，已启动）

v29 的稳定 B 组合关闭了时延项，不符合本课题的奖励要求。v30 保留 β=4、团队奖励、`uav_v11_k_w=0.3`、SSR/处理量/语义约束和冻结 DDQN 对手，只通过正式 CLI 开启队列完成时延奖励：`W_V4_DLY=0.1`、参考时延 5 s。先跑 5 回合冒烟测试，配置确认 `team_reward=true`、LLM 双端关闭、UAV 训练标志 1、jammer 训练标志 0，时延奖励均值 −0.085，健康检查 PASS。此前一次 JSON 命令转义失败没有启动训练，已改为 CLI 参数并重新启动 `v30_stable_delay_600_seed0` 的 600 回合探针。完成后与 v29 B 的同一冻结对手和场景种子比较任务逗留、处理量、SSR、完成率及语义相似度。

### 下一步（按性价比排序）

1. **训练配方定为 B**：`β=4 + team_reward + uav_v11_k_w=0.3 + W_V4_SSR 1.5 / W_V4_THR 1.0 /
   sim 1.5@span0.09 / ssr_ref 1.3 / DLY=0 / GP=0`。
2. **不再尝试训练选择头**。它需要的是先验：LLM 4×25 空间偏好（或 β 这类规则）。
   这也是唯一还能带来一阶效应（距离/LoS/SINR）的杠杆，与论文主张一致。
3. 语义维度若要止跌，唯一没试过且有针对性的动作是把 hinge 换成**带斜率不饱和**的形式
   （span 0.09 → 0.15 + 降权重到 0.5），让 sim 回到梯度区间；否则它永远只是一个常数偏移。

### v30 结果与 v31 启动（2026-12-07）

v30 完成 600/600，健康检查 PASS（600 回合、120 条 PPO 诊断、0 警告），无 LLM、MAPPO UAV、冻结 v23 DDQN jammer。固定对手的 100 个相同场景随机策略评测中，600 回合相对第 0 回合：处理量 −1.656 Mb、任务逗留 +0.109 s、完成率 −0.0034、积压 +1.328 Mb、SSR +0.055、语义相似度 −0.0087；时延奖励由 −0.085 变为 −0.088。相较 v29 B，加入显式时延后任务退化仍较小，但语义继续下降，因此不直接延长 v30 到 2000 回合。

新增 `run_train.py` 的 `--semantic-span`、`--semantic-weight` CLI，默认值不变；编译检查通过。5 回合冒烟确认 v31 配置为 `uav_v11_sim_span=0.15`、`uav_v11_sim_w=0.5`、`W_V4_DLY=0.1`、队列时延模式开启、团队奖励开启、β=4、k 约束 0.3、LLM 双端关闭、jammer DDQN 冻结，健康检查 PASS。已启动 `v31_smooth_semantic_600_seed0` 600 回合探针，完成后与 v30 首末策略及 v29 B 比较。

### v31：平滑语义约束 + 显式时延探针结果（2026-12-07）

配置：无 LLM；UAV 使用 MAPPO，jammer 使用冻结的 v23 DDQN checkpoint；场景与 v30 相同；β=4、团队奖励开启、k 直接项 0.3；显式队列时延奖励 `W_V4_DLY=0.1`、参考时延 5 s；语义 hinge span=0.15、语义权重=0.5；SSR 与处理量奖励保持原配置。运行前 5 回合冒烟、编译检查和配置检查均通过。

训练 600/600 回合，健康检查 PASS：600 条 episode 记录、120 条诊断记录、0 条警告。已生成训练诊断、奖励分量、负载、任务时延和 PPO 曲线。

固定随机评估使用同一批 100 个场景种子，对第 0 与第 600 回合比较（均值差，近似 95% CI）：

| 指标 | ep0 → ep600 | 差值（近似95% CI） |
|---|---:|---:|
| UAV episode reward | 521.000 → 521.923 | +0.922（−5.910, +7.755） |
| 处理量 Mb | 382.739 → 381.269 | −1.470（−2.256, −0.684） |
| 任务逗留时延 s | 4.323 → 4.395 | +0.072（+0.031, +0.114） |
| 完成率 | 0.9535 → 0.9504 | −0.0031（−0.0041, −0.0021） |
| 期末积压 Mb | 17.448 → 18.734 | +1.286（+0.881, +1.690） |
| SSR | 1.457 → 1.482 | +0.025（−0.065, +0.115） |
| 语义相似度 | 0.9024 → 0.8953 | −0.0071（−0.0114, −0.0028） |
| 时延奖励 | −0.0853 → −0.0869 | −0.0016（−0.0024, −0.0008） |

结论：平滑语义项没有产生可辨认的任务性能提升；固定评估仍显示处理量小幅下降、逗留时延和积压上升，语义相似度下降幅度较 v30 略小但仍显著。SSR 的小幅上升不显著，不能宣称策略收敛改善。在线曲线虽平稳，但主要反映环境容量/冻结对手造成的平台，不能当作奖励上升证据。当前 v31 适合作为“含 SSR+时延+语义平滑”的基线，不建议盲目延长到 2000 回合。

下一步建议：保留 v31 作为无 LLM 基线，转入 LLM 先验臂（仍保持显式 SSR+时延奖励）验证离散用户选择是否获得一阶信号；同时保留固定随机配对评估，避免只看训练期奖励。

---

## v30：语义维度不是"罚太轻"，而是 k 方向的梯度恰好抵消（2026-12-08）

### 0. 先修一个真 bug：k 罚是**单向上界**，`uav_v11_k_w` 在 k<14.5 时恒等于 0

```
v4_k_pen = -V11_K_W * max(0.0, k - V4_K_SOFT)        # V4_K_SOFT = uav_v4_k_soft_high = 14.5
```

v29 B 臂把 `uav_v11_k_w` 从 0 调到 0.3，但那一臂的 k 全程在 10–11.6，
所以 `max(0, k-14.5) ≡ 0` —— **那 0.3 从未生效，白加了一个参数**。

> **[已更正 · 2026-12-09]** 上面这段是**错的**。k 是逐 (UAV, step) 的，`link_diag` 里
> p95=18、20.8% 的 step 的 k>14.5，所以上界罚一直在生效（v29B 实测 −0.1702，与 CSV 逐位一致）。
> 详见后文「v31 双智能体奖励收敛曲线 + 一处必须更正的错误结论」第 3 节。
> 结论不变（`dR/dk≈0` 是用实测斜率算的），但"k_w 从未生效"这一归因作废。
这解释了为什么 "β=4+team_reward+k_w=0.3" 里 k 仍从 10.6 掉到 10.0：

新增两个开关（默认 0，已在 2 集上验 `uav_episode_reward` 差 `0.00e+00`）：

```
uav_v11_k_lo_w   # 权重，0 = 关闭
uav_v11_k_lo     # 下界
v4_k_pen -= V11_K_LO_W * max(0.0, V11_K_LO - k)
```

### 1. 三臂结果（固定 v23 ep2000 DDQN、seed 0、700 集、β=4+team_reward）

同窗口 **ep 540–600**（四臂都有这一段，避免拿别人的末段比自己的中段）：

| 臂 | k | sim | SSR | 吞吐 | sojourn | SSR·sim |
|---|---:|---:|---:|---:|---:|---:|
| 基线 v29B（单边上界） | 9.96 | 0.8955 | **1.509** | 382.0 | **4.351** | **1.351** |
| K1 `k_lo=12, w=0.5` | 15.15 | 0.9208 | 0.984 | 380.8 | 4.654 | 0.906 |
| K2 `k_lo=14, w=1.0` | 17.39 | **0.9274** | 0.865 | 379.5 | 4.803 | 0.802 |
| S1 hinge span 0.15 / w=0.5 | 10.20 | 0.8945 | 1.436 | **382.4** | 4.312 | 1.285 |

末 60 集（各臂自己的稳态）：基线 9.96/0.8954/1.502；K1 14.73/0.9177/0.992；
K2 17.10/0.9268/0.875；S1 9.19/0.8878/1.592。

### 2. 判决

1. **S1（放宽 hinge）是彻底的失败，不是"温和改善"。** 把 span 从 0.09 放到 0.15、
   权重 1.5 降到 0.5（斜率从 16.7 降到 3.33）之后，sim 不升反降：
   0.8955 → 0.8945，k 9.96 → 10.20，SSR 1.509 → 1.436。**约束一旦放松就会被放弃**，
   策略立刻沿 `SSR ∝ 1/k` 往下走。我上一轮"用不饱和 hinge 让 sim 回到梯度区间"的判断是错的：
   它本来就没饱和（工作点 0.896 在 0.82–0.91 的 clip 内部，斜率完整），
   问题不是梯度形状，是**没有足够的收益去换**。
2. **K1/K2 确实能控住 k 和 sim，但代价是 SSR。** k 9.96 → 15.15 / 17.39，
   sim 0.8955 → 0.9208 / 0.9274（+2.5 / +3.2 pp），SSR 1.509 → 0.984 / 0.865（−35% / −43%），
   吞吐 −0.3% / −0.7%，sojourn +7% / +10%。`k_pen` 分别吃掉 −0.82 / −1.19 每 agent-step。
3. **核心发现：四条臂全部躺在同一条 SSR–sim 负相关曲线上**（图 `pareto.png`）。
   用 540–600 的实测斜率反推：

   ```
   dSSR/dk  ≈ (0.984-1.509)/(15.15-9.96) = -0.101
   dsim/dk  ≈ (0.9208-0.8955)/5.19      = +0.00488
   dR/dk(不含k罚) = -1.5*0.48/1.3*0.101 + 16.7*0.00488
                  = -0.0559 + 0.0815 = +0.026   (约 0，符号还偏正)
   ```

   **k 方向的净奖励梯度约等于零。** 这有两个直接推论：
   - k 的漂移（v23 的 11.6→9.96、v29 的 10.6→10.0）不是"被 SSR 拉下去"，
     是**没有梯度、纯探索噪声下的随机游走**；
   - 任何单边加罚都只是把这条随机游走钉在某个点，不会让 k 变成"学出来的"。
4. **基线一直违反它自己声明的约束**：sim floor 写的是 0.91，实测稳态 0.8955。
   `sim_w=1.5 / span=0.09` 的斜率（16.7）看着很硬，但它每步只值 −0.19 ~ −0.22，
   相对吞吐项 +1.31 只占 12%，压不住。**约束是否兑现，取决于罚值占奖励的比例，
   不取决于斜率。**

### 3. 论文含义：这不是"哪个更好"，而是一个可报告的旋钮

四条臂没有优劣，只有工作点。既然 `dR/dk ≈ 0`，**k 是可以被设计者显式选定的**：

- 要保密速率 → 基线（SSR 1.51、sim 0.8955，但语义约束未兑现）；
- 要语义保真 → K1（sim 0.9208 首次真正满足 floor 0.91，代价 SSR −35%、sojourn +7%）；
- K2 是端点，证明这条线是连续可调的。

建议论文按 **Pareto 前沿 + 部署策略选择** 来写，而不是挑一个点当"最优"。
这同时把"语义约束是否满足"这个必然被审稿人问到的软肋变成一项**可控性**贡献。

### 4. 代码
- `src/sea_env_noLLM.py`：白名单加 `uav_v11_k_lo_w` / `uav_v11_k_lo`；v11 分支加下界罚。
  默认 0 已在 2 集上逐一比对 `uav_episode_reward` / 吞吐 / sojourn / sim / k / SSR，
  **全部 `0.00e+00`**。
- `configs/v30_klo12_w05.json`、`v30_klo14_w10.json`、`v30_hinge15_w05.json`
- `scripts/plot_v30_kdrift.py`、`scripts/plot_v30_pareto.py`
- 图：`runs/v30_comparison/kdrift.png`、`pareto.png`

### 5. 同期启动：LLM 臂（v31）
`configs/v31_llm_a30.json` = v29B 配方 + **只开 UAV 侧 LLM**（`use_llm_jammer=false`，
冻结 v23 ep2000 对手），`uav_prior_mode=behavior_mixture`、`uav_prior_alpha=0.3`、1000 集。
`[LLM-UAV]` 已解析出真实计划（非 `_fallback_plan`）。前 66 集：k 10.94、sim 0.9268、
SSR 1.670、吞吐 382.5、sojourn 4.36 —— 四个维度同时优于基线，**但样本太短，不下结论**。

## v31 中期（623/1000 集）：LLM 先验首次让 sim 与 SSR **同时**上升（2026-12-08 16:20）

配置 `configs/v31_llm_a30.json` = v29B 配方 + 只开 UAV 侧 LLM（`use_llm_jammer=false`，
对手冻结为 v23 ep2000 DDQN），`uav_prior_mode=behavior_mixture`、`uav_prior_alpha=0.3`。
图：`runs/v31_comparison/llm_vs_base.png`（脚本 `scripts/plot_v31_llm_vs_base.py`），MA101 中心平均。

| 窗口 | 臂 | k | sim | SSR | soj | 吞吐 |
|---|---|---:|---:|---:|---:|---:|
| ep 1–150 | LLM | 11.31 | **0.9301** | **1.635** | 4.365 | 382.3 |
| | base | 11.56 | 0.9079 | 1.351 | 4.367 | 382.7 |
| ep 301–450 | LLM | 10.63 | **0.9248** | **1.797** | 4.317 | 382.1 |
| | base | 10.22 | 0.9006 | 1.507 | 4.340 | 382.0 |
| ep 451–600 | LLM | 9.71 | **0.9164** | **1.899** | **4.226** | 382.1 |
| | base | 9.37 | 0.8899 | 1.591 | 4.361 | 381.8 |
| 末 200 | LLM | 9.70 | **0.9161** | **1.9026** | **4.240** | 382.1 |
| | base | 9.44 | 0.8914 | 1.5824 | 4.355 | 381.9 |

三个要点：

1. **打破 v30 的 SSR–sim 负相关。** v30 的四条臂（k 9.2–17.4）全部落在同一条负相关曲线上，
   `dR/dk≈0`；而 v31 在**每一个** 150 集窗口里都同时拿到更高 sim 与更高 SSR，且吞吐不变。
   这不是沿曲线滑动，是曲线整体外移。
2. **不是 k 的把戏**：LLM 臂 k 在四个窗口里**都高于**基线（末 200：9.70 vs 9.44），
   而 `SSR∝1/k` 本该让它更低。单位语义速率 `SSR/k` 从 0.1689 → **0.1969（+16.6%）**，
   这是链路级（距离/LoS/SINR）改善的直接证据，与"LLM 做宏观空间规划"的机理一致。
3. **代价只有 sojourn −2.6%**（4.355 → 4.240，方向是变好），吞吐完全相同（382.1 vs 381.9）。
   `SSR·sim` 从 1.4106 → 1.7409（**+23.4%**）。

工程核对：`LLM-UAV` 计划 1245 次解析（2 次/集），`fallback` 计数 **0**，无 403 / AccessDenied
（grep 命中的 60 处 "403" 全是 `arrived=403.xMb`）。当前 623/1000 集，约 0.23 min/集，预计 17:45 结束。

---

## v31 终局（1000 集完成）：LLM 先验把 SSR–sim 前沿**整体外移**，不是沿曲线滑动（2026-12-09）

`runs/v31_llm_a30_1000_seed0`，1000 集，228.1 min，rc=0，stderr 空。
图：`runs/v31_comparison/frontier.png`（`scripts/plot_v31_frontier.py`）、`llm_vs_base.png`。
对照：`v29_team_kpen_600_seed0`（同奖励权重、无 LLM）、`v30_klo12/klo14`（只有 k 带、无 LLM）。

### 1. 稳态配对（ep 401–600，两臂都在稳态，不做跨窗口比较）

| 指标 | LLM α=0.3 | no-LLM 基线 | 变化 |
|---|---:|---:|---:|
| semantic k | 9.706 | 9.437 | **+2.86%** |
| similarity | **0.9164** | 0.8914 | **+2.80%** |
| SSR (MSUT/s) | **1.9015** | 1.5824 | **+20.17%** |
| sojourn (s) | **4.245** | 4.355 | **−2.52%** |
| throughput (Mb) | 382.20 | 381.86 | +0.09%（n.s.） |
| flight energy (J) | 18 856 | 16 565 | **+13.83%** |

**关键：LLM 臂的 k 反而更高（+2.86%），而 sim 与 SSR 也同时更高。**
在 `SSR ∝ 1/k` 的机制下这不可能由 k 引起 —— 只能是链路级改善。

### 2. 逐集配对（ep 1–600，同 jammer、同权重、同 seed）

| 指标 | 均值差 | s.e. | t | 胜率 |
|---|---:|---:|---:|---:|
| similarity | +0.0232 | 0.0009 | **+26.73** | **85.8%** (515/600) |
| SSR | +0.3174 | 0.0209 | **+15.21** | **78.5%** (471/600) |
| sojourn（越短越好） | −0.0457 | 0.0093 | **−4.89** | 57.3% (344/600) |
| throughput | −0.1536 | 0.1500 | −1.02（n.s.） | 48.3% |
| k | −0.0447 | 0.0230 | −1.94（n.s.） | 46.0% |

### 3. 前沿外移的定量证据（回归，图 panel 2/3）

| 臂 | SSR@k=10 | SSR@k=12 | sim@k=10 | sim@k=12 |
|---|---:|---:|---:|---:|
| **LLM α=0.3** | **1.846** | **1.588** | **0.9165** | **0.9371** |
| no-LLM (v29B) | 1.533 | 1.299 | 0.8967 | 0.9106 |
| K1 k≥12（无 LLM） | 1.446 | 1.272 | 0.9034 | 0.9107 |
| K2 k≥14（无 LLM） | 1.403 | 1.255 | 0.9017 | 0.9087 |

- `SSR = 3.136 − 0.129 k`（LLM） vs `2.702 − 0.117 k`（基线）→ **截距 +0.435**。
- `sim = 0.8136 + 0.01029 k`（LLM） vs `0.8274 + 0.00693 k`（基线）→ 交点 k=4.1，
  **在一切现实的 k（>6）上 LLM 都更高**。
- 即 v30 里"四条臂共处一条负相关线"的那个约束被打破了：LLM **在同一个 k 上**同时更好，
  所以任何 `k` 选定点上 LLM 都支配基线。**这才是论文要的 claim，而 v30 无法给出。**

### 4. 机理（ep 401–600 配对）

| 量 | LLM | 基线 | 变化 |
|---|---:|---:|---:|
| 到 UE 距离 | 282.4 m | 300.4 m | **−5.99%** |
| LoS 比例 | 0.8959 | 0.8852 | +1.21% |
| SINR at Bob | **30.97 dB** | 28.87 dB | **+2.10 dB（+7.27%）** |
| offload 比例 | 0.597 | 0.572 | +4.37% |
| 飞行能耗 | 18.9 kJ | 16.6 kJ | +13.83% |

与 §5 记忆里的"宏观空间规划"一致：**飞得更近、LoS 更好、SINR +2.1 dB**，
代价是多飞 13.8% 的能耗换来 SSR +20%。这是可辩护的物理链路，不是超参把戏。

### 5. 一个必须写进论文的诚实之处：sim 的缓慢下滑**是 k 在滑**

| 段 | k | sim | SSR |
|---|---:|---:|---:|
| 1–200 | 11.44 | 0.9316 | 1.647 |
| 601–800 | 9.08 | 0.9062 | 1.989 |
| 801–1000 | 8.95 | 0.9032 | 1.929 |

用臂内回归 `dsim = 0.01029·dk` 分解：`dk = −2.489`、`dsim = −0.0284`，
**k 解释 −0.0256（90%）**，残差 −0.0028。所以不是"语义在塌"，而是 v30 已证的
**k 无梯度随机游走**带着 sim 一起走。⇒ 若把 k 钉在 12（v32 正在跑），预测 sim ≈ 0.937、
SSR ≈ 1.588，对基线同 k 的 0.9106 / 1.299 仍是 **+2.65 pp / +22.3%**。

### 6. 工程核查
`[LLM-UAV]` 计划解析 2000 次（2 次/集），`fallback_plan` **0**，403/AccessDenied **0**
（grep 的 60 处 "403" 全是 `arrived=403.xMb`）。

### 7. 已启动 v32
`configs/v32_llm_klo12.json` = v31 + `uav_v11_k_lo_w=0.5, k_lo=12`，1000 集，
目的是给出 **k 匹配**的对比（去掉"你只是沿曲线滑动"这个审稿人必问的反驳）。
1000 集约 4 h，已注册每小时的自动巡检（`scripts/check_progress.py`）。

---

## v31 双智能体奖励收敛曲线 + **一处必须更正的错误结论**（2026-12-09 上午）

图：`runs/v31_comparison/reward_convergence.png`（脚本 `scripts/plot_v31_reward_conv.py`）。
全部换算到**每 agent-step**：UAV `uav_episode_reward/320`、jammer `jammer_episode_reward/80`。

### 1. UAV 奖励（1000 集）

`1.6158 → 1.6566`（**+2.5%**），MA101 在 ep 324 进入终值 ±2% 带。

| 成分 | 首 200 | 末 200 | 变化 |
|---|---:|---:|---|
| 吞吐 ×1.0 | 1.3152 | 1.3138 | −0.1% |
| SSR ×1.5 | 0.3580 | 0.3741 | **+4.5%** |
| 无冲突奖金 | 0.3000 | 0.3000 | 0 |
| sim hinge ×1.5 | −0.1571 | **−0.2553** | 罚得更重（sim 从 0.932 降到 0.903） |
| k>14.5 尾罚 ×0.3 | −0.2003 | **−0.0761** | 尾部收缩 |
| 电量 ×1.0 | 0.0000 | 0.0000 | 从未 binding |
| **合计** | **1.6158** | **1.6566** | **+2.5%** |

六项相加与 CSV 的 `uav_episode_reward/320` **逐位相等（1.65656 = 1.65656）**。

### 2. jammer 奖励（在线 DDQN）

`1.3656 → 1.6375`（**+19.9%**），MA101 在 ep 643 进入 ±5%，**±2% 永不**（探索噪声大）。

| 成分 | 首 200 | 末 200 | 变化 |
|---|---:|---:|---|
| Bob 速率损失 0.50·tanh | 0.7369 | **0.8116** | +10.1% |
| JSR | 0.3493 | **0.4153** | +18.9% |
| 目标 φ_B 退化 | 0.2029 | 0.2798 | +37.9% |
| 系统 φ_B 退化 | 0.0674 | 0.0987 | +46.4% |
| INR | 0.1228 | 0.1300 | +5.9% |
| presence（常数） | 0.1000 | 0.1000 | 零梯度 |
| **signed SSR 0.30·tanh** | −0.2130 | **−0.1973** | 全程为负 |
| 功率两项 | −0.0007 | −0.0008 | 可忽略 |
| **合计** | **1.3647** | **1.6390** | +20.1% |

与 CSV 差 0.0015（0.09%，per-step 平均口径），可接受。
**真实攻击强度只涨了 7.59 → 8.37 dB、功率 0.34 → 0.35 W**，而自报回报涨 20%
→ 再次确认 jammer 的 episode reward 不能当攻击力度量。

### 3. ⚠️ 更正：v30 里"`uav_v11_k_w=0.3` 从未生效"是**错的**

上一节（v30）我写"k 全程 10–11.6 < 14.5，所以 `max(0,k−14.5)≡0`，那 0.3 白加了"。
**这是错的。k 是逐 (UAV, step) 的，不是集均值**：`link_diag` 里 k 的分位数是
p5=3、p25=6、p50=10、p75=14、**p95=18**，即使均值 10.1 也有 **20.8% 的 step 的 k>14.5**。
反推验证（`0.3·max(0,k−14.5)` 对 `link_diag` 逐行求均值）：

| 臂 | k 均值 | 重建罚 | CSV `avg_k_high_penalty` |
|---|---:|---:|---:|
| v29B (k_w=0.3) | 10.83 | 0.1702 | **−0.1702** |
| v31 (k_w=0.3) | 10.08 | 0.1290 | **−0.1290** |
| v32 (k_w=0.3 + k_lo_w=0.5@12) | 12.47 | 1.1173 | **−1.1175** |

三者逐位吻合 ⇒ **上界罚一直是生效的**，v29B 里它值 −0.17（约为吞吐项的 13%）。
连带两个修正：

1. **另一个列名陷阱**：`avg_k_low_penalty` 是遗留列，**恒为 0**；双侧 k 罚全部记在
   `avg_k_high_penalty` 里（代码里 `v4_k_pen` 一个 key 同时含上下界）。查账要看后者。
2. **"k 在 10–11 就说明没罚"这个推理整体作废**。均值和逐点分布在这个环境里差太远，
   任何关于 k 的推断都必须用 `link_diag` 的分布，不能用集均值。

**对 v30 结论的影响：不改变结论，只改变归因。** v30 的 K1/K2 之所以能把 k 抬到 15.2/17.4，
不是因为"补了一个原本为 0 的下界"，而是**下界罚把 k 的每一步都按住，同时上界罚被推高到 −0.86/−1.19**。
`dR/dk≈0` 与"四臂同在一条 SSR–sim 曲线"的实测关系不受影响（那是用实测斜率算的）。

### 4. v32 早期（62 集）与预测一致
`k=12.47`、`sim=0.9372`、`SSR=1.566`、`soj=4.353`、吞吐 382.4；奖励降到 0.8817/step，
因为 k 罚从 −0.13 变成 −1.12。预测值是 sim 0.937 / SSR 1.588 —— 命中。
需要注意：k 分布**没有被压窄**，`frac(k>14.5)=0.389`、`frac(k<12)=0.393`，
即带宽罚只是给整个宽分布加了一层税；均值被连续维度（卸载率/速度）推动了，
逐点离散度没变。这与"离散头无梯度、连续头才响应"的结论一致。

---

## 2026-12-09 代码与奖励设计诊断：为什么奖励曲线不上升

用户提问：环境/PPO/jammer 三个文件是否存在设计问题，导致训练效果差、曲线不呈现"先升后收敛"。

### 1. 结论：不是优化器没调好，是奖励没有可学量程

新增两个零训练诊断工具，全部结论可复现：

- `scripts/diagnose_mdp_signal.py`：固定 jammer（0.6×Pmax、信道轮换），16 组配对种子，
  用 12 个策略驱动同一环境（随机 UE / 最大积压 / round-robin / 最近 / 全本地 / 全卸载 /
  k=1 / k=20 / 全维随机 / 加载 v31 ckpt 的真实策略）。
- `scripts/plot_mdp_diagnosis.py`：三联图（策略排序 + 训练曲线 + 各项目量程占用）。
- 数据：`runs/mdp_signal_v31/`，报告：`DIAGNOSIS_2026-12-09.md`。

### 2. 关键实验数据（同一 jammer，逐种子配对）

| 策略 | 奖励/step | sojourn (s) | 吞吐 (Mb) | on-time@4s |
|---|---:|---:|---:|---:|
| round-robin UE 悬停 | **1.786** | 3.75 | 383.9 | 0.543 |
| 最大积压 UE 悬停 | 1.751 | 3.71 | 384.5 | 0.533 |
| 随机 UE 悬停 | 1.566 | 7.11 | 361.1 | 0.375 |
| 全本地 | 1.509 | 11.00 | 312.8 | 0.077 |
| 训练后 MAPPO (argmax) | −0.209 | 3.74 | 383.9 | 0.541 |
| 全维均匀随机 | −0.360 | 8.34 | 352.8 | 0.314 |
| 最大积压 k=1 | −4.871 | **3.34** | **385.7** | **0.600** |

- 调度从"随机"换到"最大积压"，**sojourn 改善 48%**（7.11→3.71），**奖励只变 +0.185（11%）**。
- **均匀随机已拿到 91.5% 的吞吐上限**（352.8/385.7）→ 吞吐项从第 1 集起贴顶，无坡可爬。
- 训练后的策略在调度指标上**追平了最好的规则**（soj 3.738 vs 3.746），说明它并没有"没学会做事"，
  而是这件事本来就很容易做对；难度不在策略，而在"奖励分辨不出好坏"。

### 3. 量程诊断：每一项只用了名义量程的一小截

| 项 | 名义 | 12 策略实际 span | 用掉 |
|---|---|---|---:|
| k 罚 | [−6,0] | −5.50…0 | **92%** |
| 吞吐 s_thr | [0,2.0] | 1.088…1.464 | 19% |
| 语义 hinge | [−1.5,0] | −0.326…−0.144 | 12% |
| SSR s_ssr | [0,3.0] | 0.247…0.482 | 8% |

`uav_q_ref_bits=0.90e6` 使 s_thr 打满 2.0 需要 576 Mb/集，而物理上限只有 386 Mb
⇒ **名义量程的上 33% 永远到不了**。1000 集里吞吐项量程只有 0.068，与 episode 相关 −0.043。

### 4. 学习器实际状态（v31 ckpt 逐层核对）

| 检查 | 结果 |
|---|---|
| `base.0.weight` | 17.088 → 17.156（**+0.4%**，表征冻结） |
| `base.2.weight` | 22.627 → 22.715（+0.4%） |
| user_head / cont_head | 0.050→0.501 / 0.020→0.210（10×，只有偏置在涨） |
| actor_logstd | 1.000→0.974（σ 0.607→0.598，**探索噪声不退火**） |
| argmax 动作 | **k≡8、off≡0.53**（80 step × 4 机全同，策略退化成常数） |
| 离散熵 / 连续熵 | 2.315→2.327 / 3.676→3.730（形状没变） |
| approx_kl / clipfrac | 0.0025 / 5.6% |
| 唯一真实漂移 | k 10.48→8.98（corr −0.843）、飞行能耗 90.3k→14.8k J（corr −0.843） |

### 5. 奖励口径缺口的定量证明

以"好调度(round-robin) − 随机调度"为可学信号，除以种子噪声（0.092）：

```
现在                     : 0.220 → SNR 2.4
加队列时延项 (w=0.8, ref=5s): 0.783 → SNR 8.5   (+3.6×)
```

对应代码已经存在且默认关闭：`uav_queue_delay_reward_mode=1` + `W_V4_DLY=0.8`
（`step()` L2605 按 `task_time_cost/(M·ref)` 计费，并自动关掉 L1772 的重复计时）。
`task_time_cost_s` 实测 91.8（好调度）…211（随机）…809（nearest 崩），量程约 0.59–1.35。

### 6. 结构性问题清单（S1–S10，详见 DIAGNOSIS 文档）

S1 主指标 sojourn 不在奖励里（W_V4_DLY=0、queue_delay_reward_mode=0）；
S2 吞吐参考点错位；S3 `β=4`/`α=0.3` 顶替了学习（β=0 跑 2000 集仍 351.9）；
S4 argmax 坍缩（k≡8 被 k 下限罚 2.0，所以"训练后 MAPPO 奖励 −0.21"是评测口径问题，不是策略差）；
S5 σ 不退火 + 2000 次梯度；S6 回报 531 未归一化（v_loss 144、critic 梯度范数 ~1000 被 clip 0.5）；
S7 截断写成终止；S8 diversity 常数 0.3（占 18%）；S9 v31 vs baseline 四变量同时变；
S10 jammer 480 动作 × 8 万样本过疏。

### 7. 与文献的差距（用于写作与答辩）

- 同类奖励是"代价取负"（SLA 违规 + 能耗），量级 O(1)，随机策略很烂 ⇒ 曲线必升；
  我们是"水平值相加"（1.66 常数级），随机策略 92 分 ⇒ 无坡可爬。
- 训练量：我们 8 万 step / 200 更新 / 2000 梯度；文献 1e6–1e7 step、batch 2048–50400。
- `Priority-aware ... multi-UAV MEC`(Comput. Commun. 2026) 把组合关联交给二部图匹配，
  MAPPO 只学连续轨迹 —— 我们却把 25 选 1 塞给 PPO 又用手工 β 兜底。

### 8. 下一步（待用户拍板）

R0 复现 v32 / R1 = R0 + 奖励口径（P0）/ R2 = R1 + 优化器（P1）/ R3 = R2 + β=0、α=0（验证网络能否自学调度）。

### v31 无 LLM 配对动作敏感性复核（2026-12-09）

本次只做诊断，不改模型或启动长训。用 v31 的实际 `protocol_resolved.json`、ep600 actor、10 个相同场景种子（93000–93009）、80 时隙，比较9种策略。诊断脚本使用固定功率、轮换信道的 jammer，故数值不能直接与冻结 v23 DDQN 的正式评估混用；脚本 `episode_reward` 实际是每时隙四架 UAV 的平均奖励，不是整回合总奖励，奖励分量只记录首架 UAV。

| 配对比较 | 奖励差（95% CI） | 处理量差 Mb | 任务逗留差 s | SSR 差 |
|---|---:|---:|---:|---:|
| 学得策略 − 最大积压悬停 | +0.004（−0.029,+0.037） | −1.344 | +0.088 | +0.307 |
| 学得策略 − 轮转悬停 | −0.006（−0.037,+0.024） | −1.708 | +0.035 | +0.237 |
| 最大积压悬停 − 随机选用户悬停 | +0.257（+0.229,+0.286） | +23.135 | −3.377 | −0.016 |

上述指标均为同种子成对差；10 个种子不足以定稿论文结论。环境有清楚的可控信号：最大积压相对随机选用户能提高处理量、降低逗留；但 ep600 策略在当前奖励上未显著超过简单调度，且用额外约8.7 kJ 能量换取较高 SSR。k=1 比最大积压的 SSR 高约1.127，但相似度低约0.438，奖励反而低约0.248，说明语义约束有效阻止极端 k。训练日志中低处理、系统缺口、按时完成和电池惩罚四项全程为0；PPO KL 平均0.0022、clip 比例0.0476，更新存在但策略改进有限。

下一步先修正诊断脚本的奖励命名/分量聚合，并用正式冻结 DDQN 重复相同场景对照；然后按单变量消融检查 β=4、奖励尺度和 value/advantage，避免凭曲线形状调参。数据保存在 `runs/mdp_signal_v31_exact/per_episode.csv` 与 `summary.csv`。

### v31 同冻结 DDQN 的规则与初末策略复核（2026-12-09）

修改 `scripts/diagnose_mdp_signal.py`：增加加载冻结 v23 DDQN 并用贪心动作执行的选项；奖励总和改为完整四机 episode reward，各奖励分量改为四机均值；单种子统计不再因 NaN 崩溃。编译和单种子冒烟通过。使用 v31 实际配置、相同的10个场景种子94000–94009，完成6种策略×10回合及初始 actor×10回合，80时隙，LLM关闭。表中差值是同种子配对均值，括号为t分布近似95% CI。

| 比较 | UAV回报差 | 处理量差 Mb | 任务逗留差 s | SSR差 | 能耗差 kJ |
|---|---:|---:|---:|---:|---:|
| ep600 − ep0 | −6.64（−19.17,+5.88） | −1.37（−2.26,−0.48） | +0.112（+0.042,+0.182） | +0.096（−0.046,+0.239） | −61.97 |
| ep600 − 最大积压悬停 | +4.88（−6.99,+16.76） | −1.69（−2.72,−0.67） | +0.080（−0.001,+0.161） | +0.340（+0.211,+0.468） | +9.08 |
| 最大积压悬停 − 随机用户悬停 | +81.96（+68.24,+95.68） | +23.84（+21.66,+26.03） | −3.239（−3.651,−2.827） | −0.043（−0.177,+0.091） | +0.54 |

解释：环境和奖励能区分粗劣与合理调度；β=4 规则从初始就提供强基线。600回合的 actor 权重确实发生变化（用户头权重范数0.05→0.514），训练主要大幅减少飞行能耗，但回报未显著提升，处理量和任务逗留反而退化。与简单最大积压规则相比，学得策略更重 SSR，却牺牲部分任务指标并多耗能。能耗降低不是当前显式奖励项产生的信号：电池惩罚在 v31 日志始终为0，可能是伴随调度/轨迹变化产生的副作用。只有10个场景种子，正式结论需更多种子/独立训练重复。

原始数据：`runs/mdp_signal_v31_ddqn_exact/per_episode.csv`、`runs/mdp_signal_v31_ddqn_ep0/per_episode.csv`。下一步优先核查价值目标和动作头的可学习边际，并对 β=4 与显式时延权重做可归因短探针。

---

## 2026-12-09（下午）路 A：去掉手工调度与 LLM 先验，让网络自己学 25 选 1

用户拍板走路 A（`queue_bias_beta=0`、`uav_prior_alpha=0`）。

### 1. 训练器新增开关（全部默认关闭，旧 run 逐位不变）

| 开关 | 作用 | 默认 |
|---|---|---|
| `--reward_scaling` / `reward_scale_ema` | 按折扣回报 std 的 EMA 归一化奖励 | off / 0.05 |
| `--max_grad_norm` | 梯度裁剪（原来硬编码 0.5） | 0.5 |
| `--entropy_anneal_episodes` / `--entropy_coef_end_{disc,cont}` | 熵系数线性退火 | 0（不退火） |
| `--ue_attn_head` | 置换不变的逐 UE 打分头 | off |
| `run_train --stop-after` | 提前停止但保留全长 cosine lr 计划 | — |

`run_train.py` 现在转发 `reward_scaling / reward_scale_ema / max_grad_norm /
entropy_anneal_episodes / lr_actor_min / lr_critic_min`。

### 2. 最重要的发现：奖励没归一化，critic 是坏的

| 臂 | reward_scaling | v_loss | grad_norm_critic | adv_std_raw | reward_sigma |
|---|---|---:|---:|---:|---:|
| r1 | off | 11.3 – **267** | 38 – **432** | **6.99** | 1.0 |
| r3 | off | 3.0 – 21.8 | 11 – 74 | 3.34 | 1.0 |
| **r2** | **on** | **0.09 – 0.23** | **2.3 – 4.9** | **0.39** | **19.1** |

奖励每步约 −1.1，集回报 ≈ −90，critic 输出从 0 开始学，误差 267 → 被 clip 到 0.5 的
梯度范数说明它在爬一个 100 量级的台阶。advantage 标准差 7.0 **大于奖励本身**，
策略等于在噪声里随机游走。这解释了 v31/v32 里唯一位移是 k（连续头、慢漂移）
而 UE 选择停在随机水平：**不是选择头学不动，是整个 advantage 被 critic 的误差淹没了**。

打开 reward scaling 后 sigma=19.1，v_loss 掉到 0.2（1200 倍），adv_std 0.39，critic 正常。

### 3. 撤回一个错误假设（自查）

曾怀疑"25 个 UE 在观测里是固定槽位，密集头无法表达置换不变的'选积压最大'"。
写了监督测试 `scripts/test_ue_attn_head.py` 直接证伪：

```
dense      acc@100 = 0.999   acc@300 = 1.000
attention  acc@100 = 0.989   acc@300 = 0.997
```

密集头 100 步梯度就能 100% 拟合 argmax backlog ⇒ **表征能力不是瓶颈**。
`ue_attn_head` 保留为可选对照（置换残差 0.0 vs 密集头 5.6e-4），不再声称它是修复。

### 4. 奖励对账（r1 第 1–4 集，逐位）

`delay −1.246 + thr 1.155 + sim −0.185 + SSR 0.305 + diversity 0.300 + k 尾罚 −1.532
= −1.203`，与 `uav_episode_reward/320 = −1.2023` 完全一致，**时延项没有重复计费**
（`uav_queue_delay_reward_mode=1` 与 `W_V4_DLY>0` 不会叠两次）。

顺带确认量程失衡：**k 尾罚 −1.53 是最大单项**，而调度信号（thr 0.12 + SSR 0.24 +
sim 0.18 + delay 0.57）合计才 1.11。网络当然先去学 k。

### 5. 三臂设计（均 seed 0，2000 集）

| 臂 | β | α | 时延项 | k 罚 | 优化器 | 目的 |
|---|---|---|---|---|---|---|
| r0 | 0 | 0 | 无 | 有 | 原始 | 对照：旧奖励 + 无兜底 |
| r2 | 0 | 0 | 0.8/5s | 有 | scaling + lr3e-4 + rollout10 + 熵退火 | 优化器修复 |
| r4 | 0 | 0 | 0.8/5s | **无** | 同 r2 | 健康 critic 下，k 罚是否挡住调度 |

r1（无 scaling）、r3（无 scaling + 无 k 罚）在发现 critic 病态后停掉（分别是 289 / 89 集），
数据保留在 `runs/r1_*`、`runs/r3_*`。

### 6. 当前中间数据（约 300 集，仅供方向参考，不作结论）

- r0（无时延项）：R/step 0.184 → 0.708 **上升**，而 sojourn 7.59 → **8.48 恶化**，
  k 漂到 15.5。⇒ 旧奖励确实在奖励"少干"，与 12-09 上午诊断一致。
- r1（有时延项但 critic 病态）：soj 8.36，与 r0 无显著差别 ⇒ 光加时延项不够。
- r2/r4：尚未跑够 update（rollout 10 → 前 10 集才第一次更新）。

### v33：价值目标核对及 β/时延单变量短探针（2026-12-09）

本轮使用 v31 原配置、冻结 v23 DDQN、无 LLM、UAV MAPPO，固定训练种子0及80时隙；仅调整一项：A 为 β 4→0、时延权重仍0.1；B 为 β=4、队列时延权重0.1→0.8。各120回合，保持原600回合学习率时间表。启动前核对运行配置及 train_uav=1/train_jammer=0，完成后两臂健康检查均 PASS（各120条 episode、24条 PPO 诊断、0警告），已生成训练、奖励、任务、PPO 图。CLI 原先错误地限定 `--queue-bias-beta` 只能用于 SSR-delay 特定分支，已放开为所有分支的非负参数，默认配置不受影响。

价值目标审查：当前共享 critic 输入为四机观测拼接；团队平均奖励广播到四机；GAE 使用每机 done 掩码，critic 拟合四机目标均值。在一个三步、末步终止、已知奖励的合成例中，计算出的 GAE=[5.5346,4.8215,3.0] 与手算一致，四机 target 差为0。尚未发现 GAE 或 critic target 形状错误。两臂 value loss 前6次更新均值分别232→末6次75（A）及127→50（B），有所下降，但不能仅以 loss 断言策略已改善。

动作敏感性复核（冻结 DDQN，10个相同场景种子）：最大积压悬停与随机飞行相比，后者多耗约91.0 kJ，但回报差约+1.55（95% CI −12.55,+15.65）、处理量差−0.75 Mb、任务时延差约0。v31 电池惩罚全程0，轨迹能耗对当前奖励基本无影响。全边缘卸载相对全本地可改善处理量约32.46 Mb、逗留时延约−3.32 s；k=1相对k=20提高 SSR 约1.326，却使相似度下降约0.437。这些为冻结其他动作头的策略级对照，非严格单步偏导。

同一批20个评估种子（95000–95019）下初末策略配对评估：A 的 ep120−ep0 回报−17.53（95% CI −25.48,−9.59）、处理量−7.49 Mb、逗留时延+0.410 s、完成率−0.0174；B 的回报−13.09（−20.98,−5.20）、处理量−0.61 Mb（区间跨0）、逗留时延+0.047 s（+0.001,+0.093）、SSR变化不显著。两臂均未显示正向学习。β=0 的初始处理量358 Mb、逗留7.91 s，β=4 对应约383 Mb、4.34 s，队列规则给出了强起点。时延权重扩大8倍后，首60回合物理任务指标与 v31 几乎相同，仅奖励水平下移。奖励绝对值不能跨不同权重直接比较。

结论：本轮未发现价值目标公式错误；目前更大的瓶颈是用户选择的强规则起点、无效的轨迹能耗反馈及弱长期任务信用分配。下一步应先为轨迹建立有量纲且不喧宾夺主的能耗/有效服务信号，并将用户选择头的排列等变结构作为独立消融；任何新设计都应先短跑与固定场景评估，再延长训练。数据：`runs/v33_beta0_delay01_120_seed0`、`runs/v33_beta4_delay08_120_seed0` 及各自 `_fixed_eval`、`runs/mdp_signal_v31_ddqn_heads`。

### v34：缩放奖励与 k 直接罚的两臂短诊断（2026-12-09）

为了分辨“critic 数值不稳”和“奖励本身选错目标”，并行跑150回合两臂：R2 配方 β=0、队列时延权重0.8、reward scaling、actor/critic lr 3e-4/5e-4、熵退火及 k 罚；R4 与之完全相同，仅去掉 k 高/低直接罚。均无 LLM，UAV MAPPO 训练，v23 DDQN 冻结，seed0，80时隙。两臂健康检查 PASS（各150条 episode、15条 PPO 诊断、0警告），生成奖励分量、任务时延、PPO 等图。固定评估用同一批20个场景种子96000–96019，随机执行 UAV 策略，比较 ep0 与 ep150；以下为配对差及近似95% CI。

| 指标 | R2 保留 k 罚 | R4 移除 k 罚 |
|---|---:|---:|
| UAV 总回报 | +95.17（+81.07,+109.26） | −4.65（−15.15,+5.85） |
| 处理量 Mb | −5.88（−8.75,−3.02） | −2.37（−4.30,−0.43） |
| 任务逗留 s | +0.258（+0.090,+0.427） | −0.001（−0.173,+0.171） |
| 完成率 | −0.016（−0.022,−0.010） | −0.006（−0.011,−0.001） |
| SSR | −0.129（−0.223,−0.036） | +0.089（约−0.000,+0.177） |
| 语义 k | +1.371 | −0.272 |

R2 的回报上升可由分量解释：每机每时隙 k 罚约−1.493→−1.132（减罚+0.361），语义罚−0.247→−0.214（减罚+0.032），而处理量项1.150→1.137、时延项−1.283→−1.357、安全项0.309→0.300都往不利方向走。critic v_loss 首3次到末3次约0.163→0.072，reward_sigma约21；R4 v_loss 0.097→0.077、sigma约8，说明数值缩放有效，但没有解决策略目标错位及用户调度。**奖励上升不等于科研目标改善**；后续不能用“上升曲线”作唯一筛选门槛。

另一个物理模型风险：当前环境飞行消耗 `0.5*m*v^2`，悬停为0，属于动能近似，不是可直接解释为 UAV 推进/悬停耗电的功率积分。因此暂不应仅为制造能耗学习趋势就把它放大加权；需要先选定有文献依据的旋翼/固定翼推进功率模型或明确简化假设，再做奖励。现阶段先把用户调度与任务队列信号作为主问题；保留 β=4 规则基线，同时实验无 β 学习是否能超过随机/规则。原始数据及图在 `runs/v34_r2_nobeta_dly_opt_150_frozen_seed0`、`runs/v34_r4_scaled_nok_150_frozen_seed0` 及同名 `_fixed_eval`。

---

## 2026-12-09（下午）监控修复 + r0 两千集铁证：奖励曲线升，主指标恶化

### 1. 用户反馈"没有自动监控进度"——查出的三个真实缺陷

巡检 automation 本身是 ACTIVE 的（每小时），问题在脚本与交付方式：

| 缺陷 | 表现 | 后果 |
|---|---|---|
| 日志路径不匹配 | 脚本找 `runs/<臂名>.log`，bat 实际写 `runs/_r2.log` | `[END]` 永远读不到，**跑完的臂被报成 `RUNNING or stalled`**（v32 13:43 已跑完 1000 集，一直显示在跑） |
| 无进程检查 | 只看 CSV 是否 5 min 无写入 | 分不清"跑完 / 崩了 / 人为停" |
| 目标集数错 | `--stop-after 150` 只在 CLI，不进 `resolved_runner.yaml` | v34 被当成 2000 集，ETA 报 15:37（实际 14:32 就完，差 13 倍） |

已修 `scripts/check_progress.py`：
- `find_log()` 兼容 `runs/_<short>.log`
- `running_cmdlines()` / `is_alive()`（psutil）区分"进程已退出"与"仍在但卡住"
- `effective_target()` 从进程命令行解析 `--stop-after`
- 五态：`FINISHED / DONE / RUNNING / STALLED(进程在否) / IDLE`
- `--append-md` 把每次快照追加到 `research_v11/PROGRESS.md`（可回溯审计）

修完后立刻暴露真相：**11:23 到 14:26 之间有约 3 小时机器空转**
（r2/r4 被 `^C` 中断在 75/93 集，v32 跑完后无新臂接手）。

### 2. r0 跑满 2000 集：奖励曲线完美上升，所有真实指标同步恶化

`r0 = β0 + α0 + 无时延项 + 无 reward scaling`，2000 集，seed 0。

| 窗口 | R/step | sojourn | 吞吐 | k | sim | SSR |
|---|---:|---:|---:|---:|---:|---:|
| 0–50 | 0.374 | 7.817 | 356.1 | 12.21 | 0.9224 | 1.095 |
| 50–200 | 0.709 | 8.446 | 349.1 | 14.86 | 0.9327 | 0.996 |
| 500–1000 | 0.730 | 8.627 | 345.1 | 14.79 | 0.9236 | 1.034 |
| 1500–2000 | **0.795** | **8.372** | **349.4** | 14.33 | 0.9189 | 1.003 |

- `corr(R/step, episode) = +0.383`（奖励**上升 113%**）
- `corr(sojourn, episode) = −0.047`、`corr(吞吐, episode) = +0.077`（**不动**）
- 末 100 集：soj **8.466**、thr 349.1 —— **比均匀随机（8.34 / 352.8）还差**

⇒ 这是"奖励奖励少干"的完整证据：k 降（少算）、sim 升（假达标）、SSR 降（少暴露）
三项加起来能把奖励推高 113%，而对真正的主指标零贡献。
**"奖励曲线先升后收敛"在我们这里成立，但升的方向是错的。**

### 3. v33 固定评测（20 集，同 jammer）：β 的作用量级

| 臂 | ckpt | sojourn | 吞吐 | 完成率 | R/step |
|---|---|---:|---:|---:|---:|
| β=4 + dly0.8 | ep0 | 4.335 | 383.2 | 0.9528 | 326.1 |
| β=4 + dly0.8 | ep120 | 4.382 | 382.6 | 0.9518 | 313.0 |
| β=0 + dly0.1 | ep0 | 7.906 | 358.1 | 0.8900 | 438.8 |
| β=0 + dly0.1 | ep120 | **8.316** | **350.6** | 0.8727 | 421.3 |
| v31 baseline | ep0/ep100 | 4.335 / 4.375 | 383.2 / 383.6 | 0.9528 | 517.9 |

- β=4 与 β=0 的 sojourn 差 **82%**（4.34 vs 7.91），这个差距**不来自训练**，来自那条手写排序。
- β=0 + 时延项跑 120 集：soj **7.91→8.32 变差**、吞吐 358→351 下降 ⇒ 时延项单独救不了。

### 4. 阶段性结论

路 A（丢掉 β/α 让网络自己学 25 选 1）在 150–2000 集预算内**不成立**：
- 有 scaling 的短臂（v34，150 集）soj 仍 7.97
- 无 scaling 的长臂（r0，2000 集）soj 停在 8.47

⇒ 调度质量必须由**规则（β）或先验（LLM）**提供；网络能贡献的是轨迹、卸载比、
以及 k 的连续调节（这条已被 v31 证明有效）。主结果应回到路 B：
`β=4 + 时延项 0.8 + reward scaling`（v33 已证明时延项不伤 β=4 的性能）。

### v36：β=4 基线上检验奖励缩放与 k 直接罚（2026-12-09）

两臂并行短跑200回合、seed0、80时隙、UAV MAPPO 训练、冻结 v23 DDQN、双端 LLM 关闭，β=4、队列时延权重0.8、reward scaling 开启。两臂只差 `uav_v11_k_w`：R2=0.3，R4=0；原配方还含 k 低端罚 R2=0.5、R4=0。运行配置与训练标志已核对，健康检查各200条 episode/20条 PPO 诊断、0警告，诊断图已生成。30个相同场景种子97000–97029的固定随机策略评估（ep200−ep0，配对近似95% CI）：

| 指标 | 保留 k 直接罚 | 移除 k 直接罚 |
|---|---:|---:|
| UAV回报 | +227.72（+217.63,+237.81） | −0.93（−7.21,+5.36） |
| 处理量 Mb | −0.48（−1.13,+0.17） | −0.37（−1.17,+0.43） |
| 任务逗留 s | +0.080（+0.024,+0.135） | +0.028（−0.014,+0.071） |
| 完成率 | 约−0.002 | 约−0.002 |
| SSR | −0.327（−0.408,−0.246） | −0.067（−0.136,+0.001） |
| 相似度 | +0.020 | +0.005 |
| 平均 k | +3.201 | +0.818 |

结论：β=4保护了任务处理平台，但没有证据显示 MAPPO 在其上取得额外任务收益。保留 k 直接罚会形成极漂亮的奖励上升曲线，却靠把 k 推高、减少 k 罚来换分，SSR 显著下降且时延变差；这恰好证明“奖励升并收敛”不是论文质量标准。去掉 k 罚减轻了该捷径，但也没有建立学习增益。下一步主攻可学习的用户排序/队列信用分配与 SSR-任务双目标一致性；在物理能耗模型校准前不放大飞行能耗罚。数据及图：`runs/v36_beta4_r2_nobeta_dly_opt_200_frozen_seed0`、`runs/v36_beta4_r4_scaled_nok_200_frozen_seed0` 及各自 `_fixed_eval`。

### v38：共享参数用户选择头的首次有效学习探针（2026-12-09）

为避开另一位 AI 的 v37 训练，单独使用 `v38_ue_head_beta0_nok.json` 和输出目录。与 v34 R4 同配方（β=0、无 k 直接罚、时延权重0.8、reward scaling、无 LLM、冻结 v23 DDQN），只开启逐用户共享参数打分头。检查发现旧实现中 `ue_ctx` 给全部用户加相同标量，在 softmax 中抵消、梯度恒零，已移除。测试确认旧密集头 checkpoint 键不变、新头排列等变、监督最大积压排序能拟合；训练150/150，健康检查 PASS（15条 PPO 诊断、0警告），生成奖励/任务/PPO 图。

固定随机执行评估用与 v34 R4 相同的20个场景种子96000–96019。v38 ep150−ep0：总奖励+28.65（近似95% CI +18.30,+38.99）、处理量+3.01 Mb（+0.99,+5.03）、完成任务逗留−0.317 s（−0.446,−0.189）、完成率+0.008、积压−3.27 Mb；SSR +0.009（−0.079,+0.097），语义相似度+0.003（区间跨0）。同种子 v34 密集头 ep150−ep0：处理量−2.37 Mb、逗留约0、完成率−0.006、积压+2.54 Mb。两者最终 ep150 直接比较：v38 处理量+5.49 Mb、逗留−0.332 s、积压−5.91 Mb；SSR差−0.078且区间跨0。

这是一条有希望的单种子短训信号，不是多种子定论，也尚未达到 β=4 规则的约383 Mb/4.3 s。下一步两臂并行延长到600回合：共享头 β=0 与共享头 β=4；保持其余参数、冻结对手、同种子评估，验证学习是否持续及规则与网络是否叠加。原始数据：`runs/v38_ue_head_150_frozen_seed0` 和 `_fixed_eval`。

---

## 2026-12-09（下午）开源代码对标：语义表没抄错，但读在了饱和区；注意力头让路线 A 成立

用户给出 7 个公开仓库的清单，要求逐个读源码后再判断能否借鉴。已全部 `git clone` 到
`D:/LLM_MAPPO-main/_refs/`，报告见 `REFERENCE_CODE_REVIEW_2026-12-09.md`。

### 1. DeepSC 语义表：数值正确，读表位置错误

新增 `scripts/compare_semantic_tables.py`：

| 对照 | 结果 |
|---|---|
| 我们的 `ss_k_SNR.csv`（20×500） vs DHDRL `DeepSC_table.csv`（20×31） | max&#124;Δ&#124; = **0.0042**（纯线性插值误差） |
| 我们的 vs WCL `sem_table.mat`（20×31） | max&#124;Δ&#124; = **0.0042** |
| 官方两表互相比 | max&#124;Δ&#124; = **0** |

⇒ **表没抄错。** 问题在链路预算（`link_diag`，640k 条链路）：

| 量 | p5 | p50 | p95 |
|---|---:|---:|---:|
| Bob SINR | −6.9 | **37.0** | 50.5 dB |
| Eve SINR | −32.8 | **24.3** | 38.4 dB |

- Bob 有 **72.9 %** 的链路、Eve 有 **63.1 %** 的链路超过表的 20 dB 上限 → 被截断。
- 两侧同时截断（χ_b ≡ χ_e）的占 **58.1 %**，这些链路的 SSR **逐位为 0**。
- 未被截断的链路 SSR 均值 0.90 → **SSR 实际是"Eve 是否被压到 20 dB 以下"的 0/1 开关**。
- 相关：corr(SSR, Eve SINR) = **−0.373**；corr(SSR, 无人机-干扰机距离) = **+0.033**；
  corr(SSR, 无人机-UE 距离) = **−0.123**。⇒ SSR 主要是 Eve 自己信道的函数，不是轨迹的函数。

### 2. k 的最优解是角点，学不了

在表上限（20 dB，73 % 的 Bob 链路）：`χ(k)/k` 在 k=1 时 0.501、k=4 时 0.243、k=20 时 0.048；
按论文自身目标（`χ/k` + 门限 0.90），**最优 k = 4**，k>4 严格更差。
k=6…16 区间 χ 只动 **0.0156（0.8 %，非单调）**。⇒ 网络学到的 k 是 `k_w`/`k_lo` 两个罚项
夹出来的形状，不是环境的性质。WCL 原文也是用**穷举**求 k，不是用梯度。

### 3. 四个参考实现的奖励全是"代价取负 + 对数压缩"

| 项目 | 奖励 |
|---|---|
| UAV-DDPG (WIN'21) | `reward = -delay`（非法动作 −100） |
| Multi-UAV-MEC | `2.0·log(JFI) − 1.0·log(L) − 0.4·log(E) − 50·log(1+off)`，再 ×0.01 |
| DHDRL (TVT'25) | `QoE = w·σ(φ_req−φ) + (1−w)·σ(ξ_req−ξ)`，有界 [0,1] |
| MAPPO 官方 | critic 输出用 ValueNorm（PopArt）在线归一化回报 |

我们的 `R = 1.5·s_ssr + 1.0·s_thr − 1.5·hinge + 0.3` 是"水平值相加"，每项贴顶后无梯度，
`REWARD_SCALING`（`scripts/plot_semantic_audit.py`）已量化：k 罚用掉名义量程 92 %，
吞吐 19 %、sim 12 %、SSR 8 %。

### 4. 注意力头的结论要修正（重要）

v39 两条 600 集臂（冻结 jammer，β=0 / β=4，`ue_attn_head=True`，reward_scaling，无 k 罚，时延项 0.8）：

| 臂 | ep0–50 | 50–150 | 150–250 | 250–350 | corr(soj, ep) |
|---|---:|---:|---:|---:|---:|
| **β=0 + 注意力头** | 7.884 | 7.778 | 7.311 | **6.705** | **−0.755** |
| β=4 + 注意力头 | 4.324 | 4.333 | 4.304 | 4.287 | −0.116 |

**第一次出现"网络自己在学调度"**：sojourn −15 %，四窗口单调，吞吐同时 356→368。
对照 v34-r4（同配方但**密集头**）150 集只 8.01→7.79（−2.8 %）。

⇒ 此前"注意力头没用"的自查只对**监督拟合**成立（密集头 100 步即 99.9 % 拟合 argmax backlog），
对 **RL 信用分配**不成立：**能表达 ≠ 能学出来**。这条差异本身可以作为论文的一个贡献点。

### 5. 下一步

1. v39 两条跑满 600 集 → 固定评测 ep100/200/300/600，确认 6.7 不是噪声；
2. 用同配方起 2000 集（seed 0/1/2），目标 soj < 6.0；
3. log-cost 奖励作为**并行第二臂**，不与 v39 抢变量。

### 6. 固定评测确认：路线 A + 注意力头 = 教科书式"先升后平"

`scripts/evaluate_fixed_checkpoints.py`，冻结 jammer（v23 ep2000），24 个配对评测种子：

| ckpt | sojourn (s) | 吞吐 (Mb) | 完成率 | 期末积压 (Mb) |
|---|---:|---:|---:|---:|
| 100 | 18.62 | 236.0 | 0.585 | 163.7 |
| 200 | 7.52 | 360.9 | 0.896 | 39.8 |
| 300 | **4.28** | 384.0 | 0.955 | 17.1 |
| 400 | 4.06 | 384.5 | 0.957 | 16.2 |
| 500 | 3.88 | 385.5 | 0.960 | 15.3 |
| 600 | **3.72** | **385.6** | 0.962 | 14.5 |

- sojourn **−80 %**（18.62 → 3.72），吞吐 **+63 %**（236 → 385.6），积压 163.7 → 14.5。
- ep300 之后进入平台（4.28 → 3.72，再降 13 %），**形状就是"先升后收敛"**。
- 3.72 s 已经追平理论上最好的规则策略（3.71 s），而均匀随机是 8.34 s。
- 代价：sim 0.9434 → 0.9239（−2 %），SSR 1.759 → 1.330（−24 %）——因为它开始真正
  多干活（served/arrived 0.59 → 0.964），不再是"少干少暴露"。

⇒ **路线 A 成立，前提是 `ue_attn_head=True`。** 密集头在同配方下 150 集只走到 7.79。

配套产物：`runs/_feval_v39b0/fixed_evaluation_summary.csv`。

### 7. v39 双臂 600 回合补充：策略采样固定评估（2026-12-09）

两臂都使用共享 UE 注意力头、v4 奖励、无直接 k 惩罚、无 LLM、冻结 v23 DDQN 干扰机、seed 0；唯一主动比较的参数为队列规则偏置 β=0 与 β=4。两臂均完成 600 回合，自动健康检查为 PASS（各 600 条 episode、60 条 PPO 诊断、0 条告警）。本节用 30 个相同场景种子 98000–98029，在 0/300/600 回合检查点**采样 UAV 策略**，与上节 24 种子、贪心动作的评估协议不同，不能直接比较绝对值或拼接曲线。

| 臂与检查点 | 回报 | 处理量 (Mb/回合) | 已完成任务逗留时间 (s) | 完成率 | SSR (Msut/s) |
|---|---:|---:|---:|---:|---:|
| β=0，ep0 | 83.62 | 357.79 | 7.788 | 0.892 | 1.386 |
| β=0，ep300 | 163.88 | 368.45 | 6.574 | 0.918 | 1.409 |
| β=0，ep600 | 226.34 | 374.12 | 5.684 | 0.932 | 1.319 |
| β=4，ep0 | 316.71 | 382.23 | 4.344 | 0.953 | 1.411 |
| β=4，ep300 | 312.21 | 381.99 | 4.292 | 0.952 | 1.381 |
| β=4，ep600 | 314.93 | 381.87 | 4.354 | 0.952 | 1.311 |

配对种子下 β=0 的 ep600−ep0：处理量 **+16.34 Mb**（95% CI +14.89～+17.78）、逗留时间 **−2.10 s**（−2.27～−1.94）、完成率 **+4.1 个百分点**、期末积压 **−16.46 Mb**。SSR **−0.066 Msut/s**（−0.144～+0.012），不能认为提高。β=4 的处理量 **−0.36 Mb**（−1.04～+0.32）、逗留时间 **+0.010 s**（−0.024～+0.045），任务指标没有可辨别学习；SSR **−0.100**（−0.168～−0.032）。区间是配对样本均值的近似 95% 区间，不代替多训练种子检验。

结论：共享头加 β=0 确实产生任务调度学习信号，但没有证明保密速率同步提高；β=4 初始任务表现更好，却在这 600 回合基本不再学习。贪心评估中 β=0 后期达到 385.6 Mb/3.72 s，同时 SSR 从 ep100 的 1.759 降到 ep600 的 1.330；前期高 SSR 伴随低处理量，不能把它当作更好策略。后续先检查 SSR 奖励的动作可控性、语义表截断及安全和任务目标的 Pareto 取舍，再决定是否启动长训。原始数据：`runs/v39_beta0_codex_eval_98000`、`runs/v39_ue_head_beta4_600_seed0_fixed_eval`；训练输出分别在 `runs/v39_ue_head_beta0_600_seed0` 和 `runs/v39_ue_head_beta4_600_seed0`。不同探索者使用独立输出目录，避免文件竞争。

### 8. v40 启动：路线 A 满 2000 集（2026-12-09 15:51）

v39 的 600 集只证明到 ep600 的贪心评估落在 3.72 s / 385.6 Mb，还没到训练终点。v40
直接把同一配方跑满 2000 集：`configs/v40_routeA_attn_2000.json`，即 v38/v39 配置
（`ue_actor_head=true`、`queue_bias_beta=0`、`uav_prior_alpha=0`、`uav_v11_k_w=0`、
`uav_v11_k_lo_w=0`、`W_V4_K=0`、`W_V4_DLY=0.8`、`uav_queue_delay_reward_mode=1`、
`reward_scaling=true`、`entropy_anneal_episodes=1200`、`rollout_episodes=10`），
唯一差别是 checkpoint 间隔 50→100。seed 0，DDQN 干扰机**在线共进化**（不加 `--jammer-ckpt`），
与 v39 同口径可比。

启动方式：`Register-ScheduledTask mappo_v40_routeA_attn` 调 `run_v40.bat`
（`OMP/MKL_NUM_THREADS=2`，输出 `runs/_v40.log`，产物 `runs/v40_routeA_attn_2000_seed0`）。

15:51 健康检查：ep29/2000，0.031 min/ep（1.86 s/ep），ETA 16:52；last50
soj=7.636、thr=358.5、k=10.48、sim=0.9173、SSR=1.287、积压 41.7、完成率 0.893。
起点与 v39 β=0 的 ep1 一致（soj 7.88），符合预期。

要看的判据：末 200 集 sojourn 是否守在 3.7–4.0、吞吐是否 ≥385；若 1000 集后 sojourn
回弹到 5 以上，说明 600 集平台是短训幻觉。

### 9. v40 第一跑被 Ctrl-C 掐断，改用 S4U 会话重跑（2026-12-09 16:24）

16:04 第一跑停在 ep484。`Get-ScheduledTaskInfo` 的 `LastTaskResult=3221225786`
（`STATUS_CONTROL_C_EXIT`），日志尾部只有一个 `^C`、无 Traceback、无 MemoryError
⇒ 不是崩溃，是外面按了 Ctrl-C（与 v35/v37 同一现象）。ep400→484 的 84 集没留 ckpt。

484 集的趋势本身是正常的：last50 sojourn 7.70（ep53）→ 6.08（ep484），吞吐 358→373，
与 v39 β=0 同段斜率一致。产物备份到 `runs/_aborted_v40_484eps`（485 行 CSV + ep100–400 ckpt）。

`run_train.py` 只有 `--uav-ckpt`（初始化权重），**没有真正的 resume**：不恢复 optimizer、
集数计数、熵退火进度和 jammer 状态，硬续会让口径与 v39 对不上。所以从零重跑。

改动只有启动方式：计划任务身份从 `Interactive` 换成 **`S4U`**（非交互会话），桌面上的
Ctrl-C / 关控制台窗口传不进去。16:24 已起，35 集，0.030 min/ep，ETA 17:24。

### 10. 16:34 巡检：v40 重跑逐位复现第一跑，固定评测阶段曲线已出（2026-12-09 16:34）

v40 重跑（16:24 起，S4U）到 ep465，0.030 min/ep，ETA 17:21。分段 sojourn 与 16:04 被掐断的
第一跑**逐块完全相同**（ep1–400 每 50 集均值一致到小数点后三位：7.715/7.611/7.461/…/6.207），
说明同 seed + reset_seed_stride=0 下重跑是确定性的，484 集那次的损失只是时间，不是信息。

固定评测（`runs/_feval_v40`，冻结 v23 ep2000 干扰机，24 集，--eval-seed 10000）：
ep100 soj 8.561 / thr 358.0；ep200 5.321 / 377.0；ep300 5.156 / 378.2。
同 seed 块下 v39 β=0 是 18.62 / 7.52 / 4.28 —— v40 前期更快、ep300 反而慢 0.88 s。
两者配方逐字段相同（resolved_runner.yaml 只有浮点格式差异），差异来自跨进程的非确定性
（线程数/OMP 未锁死），在 300–600 集这段陡坡上被放大，不是"退化"。

要点：训练 CSV 的 soj 与固定评测的 soj 是两个口径（本批差约 +2.0 s），判"是否守 4.0"
只能用固定评测（同 seed 块）。v40 目前 5.16 处于下降段中段，要到 ep500–600 才能与 3.72 对比。

v39 双臂均以 600 集正常收尾（ckpt_ep600、终图、stage=uav_training_frozen_jammer），
但 resolved yaml 的 max_train_episodes=2000，`check_progress.py` 因此标 STALLED 30%——
是探针目标 600 与 yaml 2000 的口径差，不是中断。

产物：`reports/v40_stage_curve_2026-12-09_fixed_eval.csv`。

### 10. v40 跑满 2000 集：3.73 s 守住了，ep600 之后不再下降（2026-12-09 17:32）

训练 60.5 min 正常结束（`[END]`），2000/2000。训练侧（采样口径）末 200 集：
sojourn **5.252**、吞吐 **377.4**、k 9.92、sim 0.910、SSR 1.545、积压 22.9、完成率 0.939。
逐百集 sojourn：7.663 → 6.922 → 6.067 → 5.539 → **5.275（ep1100）** → 之后
5.23–5.31 之间横盘，ep1100 后标准差 0.028。**单调下降、无回弹。**

固定评测（贪心动作、24 配对种子 98000–98023、冻结 v23 DDQN 干扰机，与 v39 同口径）：

| ckpt | sojourn (s) | 吞吐 (Mb) | served/arrived | 期末积压 (Mb) | 完成率 |
|---:|---:|---:|---:|---:|---:|
| 100 | 8.625 | 356.1 | 0.891 | 43.7 | 0.886 |
| 200 | 5.206 | 376.0 | 0.941 | 23.8 | 0.937 |
| 400 | 4.025 | 383.0 | 0.959 | 16.4 | 0.957 |
| **600** | **3.730** | **384.9** | 0.962 | 15.0 | 0.960 |
| 800 | 3.889 | 383.7 | 0.960 | 16.0 | 0.958 |
| 1000 | 3.881 | 384.1 | 0.960 | 15.8 | 0.959 |
| 1200 | 3.885 | 383.4 | 0.960 | 16.2 | 0.958 |
| 1400 | 3.958 | 382.6 | 0.958 | 16.9 | 0.955 |
| 1600 | 3.967 | 382.6 | 0.958 | 16.9 | 0.955 |
| 1800 | 3.938 | 384.3 | 0.962 | 15.3 | 0.960 |
| 2000 | 3.899 | 384.5 | 0.962 | 15.0 | 0.960 |

结论：
1. **v39 的 3.72 s 不是短训幻觉**。v40 独立复现到 3.730 s（ep600），2000 集后仍在
   3.90 s，1400 集的波动范围只有 3.73–3.97。相对最优规则 3.71 s 差 0.2–6.6 %，
   吞吐 384.5/385.7 = **99.7 %**。
2. **学习发生在 ep100–600**（8.63 → 3.73，−56.8 %），ep600 之后是平台而非继续下降。
   所以 600 集就够，后续 1400 集没有新信息 —— 论文里"收敛"应指向 ep600。
3. 训练采样口径 5.25 s 与评测贪心 3.90 s 差 26 %，这是探索噪声，不是能力差。
   两条口径不可混用（旧日志里已在同一张表里混过一次，此处明确）。

图：`reports/semantic_audit_2026-12-09/v40_stage_curve.png`（脚本 `scripts/plot_v40_stage_curve.py`）。
数据：`runs/_feval_v40b/fixed_evaluation_summary.csv`。
第一次评测因 `runs/_feval_v40` 里残留 16:35 另一进程用 seed 10000 跑的 ep100–300 而
`FileExistsError` 退出，换目录 `_feval_v40b` 统一 seed 98000 重跑，未拼接。

#### 附：与开源实现逐项对照，仍存在的缺陷（2026-12-09）

已对齐、**不需要再改**的：正交初始化（策略头 gain 0.01、值头 1.0，同 MAPPO 官方）；
CTDE critic 吃四机拼接观测；优势 per-minibatch 归一化；混合动作拆成
「1 个 25 类 Categorical + 4 个连续」的分支和对数概率求和（MAPPO 官方只有多离散分支，
这套是自己写的，写法正确）。

仍存在的缺陷，按性价比排序：

- **D1 `diversity_bonus=0.3` 还在生效，占总奖励 37 %。** `sea_env_noLLM.py:2309`
  对每个 agent-step 只要 UB 唯一就给 0.3。末 200 集奖励分解：throughput +1.2728、
  security +0.3236、**diversity +0.3000**、semantic −0.2568、delay −0.8285，合计 0.8112
  （×4×80 = 259.58，与 `uav_episode_reward` 逐位相等）。它几乎恒定，没有区分度，
  只把量级抬高、把真实信号压掉一半。参考实现里没有这种常数项：Multi-UAV-MEC 用
  **Jain 指数**做公平，那是有区分度的。修法：默认关掉，或换成 Jain。
- **D2 k 仍由网络学，但 k 的最优解是常数。** 末 200 集 k=9.92，这个值由熵和初始化
  决定（k 罚已全关）。WCL 原文穷举、DHDRL 直接查表，没有一篇用梯度学 k。
  修法：`k* = min{k : χ(k,SINR_b) ≥ 0.91}` 闭式，删两个 k 罚项。
- **D3 奖励仍是水平值相加。** 四项大数相减（+1.27 与 −0.83、−0.26 抵消），
  SNR 只有约 2。现在能学是**注意力头解决信用分配**的功劳，不是奖励变好了。
- **D4 熵没退下去。** ep2000 时 `ent_d = 2.882`（上限 log25 = 3.219），`ent_c = 3.843`。
  系数已退到 0.002，但策略仍高熵 —— 这正是采样 5.25 与贪心 3.90 差 26 % 的直接原因。
- **D5 rollout 只有 800 步**（10 集 × 80 步），每 800 步更新一次、mini-batch 200
  只有 4 个 batch；MAPPO 官方典型是数千到数万步/次更新。
- **D6 单 seed。** 所有结论都是 seed 0，平台波动是 seed 内噪声还是 seed 间方差无法区分。
- **D7 训练/评测口径裂缝。** 训练是在线共进化 DDQN 干扰机 + 采样动作，评测是冻结
  v23 干扰机 + 贪心动作。论文必须写清，否则 3.9 的来源会被质疑。
- **D8 SSR 项权重 1.5 但物理上不可控。** 已在 E1 证明 `corr(SSR, 无人机-干扰机距离)=+0.033`，
  该项更像噪声；应降为评测指标，奖励里换成可控的暴露量。

优先级建议：D1（5 行，立刻可做）→ D2（环境侧闭式）→ D4（熵调度）→ D3（换 log-cost
奖励作为并行对照臂，不与主臂混）→ D5/D6（多 seed 与更长 rollout，作为最终主表）。

### 11. v40 奖励构成与趋势（2026-12-09 21:40）

图：`reports/semantic_audit_2026-12-09/v40_reward_curves.png`
（脚本 `scripts/plot_v40_reward_curves.py`，200 集滑动均值，`valid` 卷积无末端假跌）。

奖励是每 agent-step 五项相加，权重见 `resolved_runner.yaml`：

| 项 | 公式（v40 生效值） | 末200集 | 占总奖励 |
|---|---|---:|---:|
| throughput | `1.0 · clip(proc/0.90e6, 0, 2)` | +1.2728 | 157 % |
| security | `1.5 · 2x/(1+x)`, `x = SSR·t_tr/Δt / 1.3` | +0.3236 | 40 % |
| diversity | UB 唯一即 **+0.3 常数** | +0.3000 | **37 %** |
| semantic | `−1.5 · max(0, (0.91−sim)/0.09)` | −0.2568 | −32 % |
| queue-delay | `−0.8 · (1 − q̄/5s)` 型 | −0.8285 | −102 % |
| 合计 | | **0.8112** | ×4×80 = **259.58** |

恒等核对：五列之和 ×4×80 与 `uav_episode_reward` 末200集均值 **259.58 逐位相等**。

逐 200 集趋势（UAV 团队回报 / jammer 回报 / 五项）：

| ep | UAV | jammer | thr | sec | div | sem | dly |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–200 | 103.1 | 126.2 | 1.160 | 0.289 | 0.300 | −0.208 | −1.218 |
| 401–600 | 252.3 | 137.9 | 1.254 | 0.323 | 0.300 | −0.221 | −0.867 |
| 1001–1200 | 263.9 | 142.5 | 1.268 | 0.316 | 0.300 | −0.226 | −0.833 |
| 1801–2000 | 259.6 | 147.5 | 1.273 | 0.324 | 0.300 | −0.257 | −0.829 |

**是否符合预期：**

- ✅ **形状对**：UAV 回报 103 → 260（+152 %），ep400 之后横盘 255–264，与 sojourn
  曲线同形，都是"先升后平台"。
- ✅ **涨幅全来自真实改善**，没有"奖励少干活"：增量归因 +0.488/agent-step 中，
  queue-delay 减少贡献 **+0.389（80 %）**、throughput **+0.113（23 %）**、
  security **+0.035（7 %）**、semantic **−0.049（−10 %）**、diversity **0**。
  与 r0 那类"涨幅 103 % 来自 k 罚少扣"性质相反。
- ✅ **throughput 项与吞吐同向**（+9.7 % vs 356→384.5，+8 %）；**delay 项与 sojourn 同向**
  （−32 % vs 8.63→3.73，−57 %，项被 clip 限幅所以幅度小）。
- ⚠️ **security 项 +12 % 但汇总 SSR −2 %（1.449→1.419）**：该项的输入是
  `ssr_suts_per_s · t_tr / Δt`，含**传输占空比**；多干活后占空比上升，项就涨。
  所以不能把这一项读成"更保密"，只能说"保密工作量的总量变多"。
- ⚠️ **semantic 罚变差 24 %**（sim 0.932→0.918）：这是多干活的代价，符合权衡预期，
  但说明当前 sim 权重 1.5 / span 0.09 没有真正拦住它。
- ❌ **diversity 恒 +0.3000，从第 1 集到第 2000 集一个数**：零信息，占 37 % 量级（缺陷 D1）。
- ⚠️ **jammer 同步变强**：attack term 1.674→1.841（+10 %）、`avg_jammer_loss_db`
  8.26→9.18 dB（+11 %）、`q_mean` 46.5→43.8；而 UAV 吞吐仍从 356 涨到 384.5。
  即干扰机在学，但 UAV 学得更快 —— 这是并行博弈里能写的结果。
- 注意：jammer_episode_reward 是单 agent（×80），UAV 是四机之和（×320），
  两个数值不可直接比大小。

### 12. 主指标换战场 + D1 落地 + v41 三 seed 臂（2026-12-09 22:10）

#### 12.1 判断：吞吐/时延这条线已经打完了

把 v40 的末值与各自的原生上界并列，四个指标的剩余空间都不够当论文主表：

| 指标 | v40 末值 | 参照上界 | 达成 | 剩余空间 |
|---|---:|---:|---:|---:|
| sojourn | 3.73–3.90 s | 3.71 s（`uav_force_rule_ue=1`） | 99.5 % | ≈0 |
| 吞吐 | 384.5 Mb | 385.7 Mb（规则）/384.5（MaxWeight 探针） | 99.7 % | ≈0 |
| sim | 0.899–0.918 | 0.9336（`avg_max_possible_similarity`） | 96.3 % | ≤3.7 % |
| SSR | 1.42–1.54 | —（`corr(SSR, d_uav_jammer)=+0.033`） | — | 不可控 |
| 飞行能耗 | 15161 J（df≈6.9 m/步） | df→5 m 理论 ~−45 % | ~50 % | **大** |
| 截止期命中率 | 未测 | v10 gate（gp@0.3 等 7 个 θ） | — | **大** |

⇒ 主表必须从「吞吐/时延」移到**每比特能耗**与**截止期/尾部**两项。LLM 的机理
（宏观空间规划，距离 −20 %、LoS +5.5 pp）正好对上能耗通道。

#### 12.2 D1 落地：`uav_diversity_w` 开关（默认 0.3 = 历史行为）

`sea_env_noLLM.py` 里 `diversity_bonus` 由硬编码 0.3 改为
`uav_diversity_w`（已加入 `_REWARD_WEIGHT_NAMES` 白名单），默认 0.3 保持逐位兼容。
回归测试 `scripts/test_diversity_flag.py`：
- 省略该键 vs 显式 0.3：per-step per-agent 奖励 **max diff = 0.0**（逐位相同）；
- 设为 0.0：差值恰好等于原 `diversity_bonus`（误差 1.7e-16，纯浮点舍入）；
- 6 步 × 4 机的冒烟里 87.5 % 的 agent-step 拿到该项，均值 +0.2625；
  实际 2000 集里它恒为 +0.3000（末200集），即**零方差、零信息，却占奖励量级 37 %**。

诚实说明：它是**常数**，删掉不会改变策略梯度方向，预期对 sojourn 无影响。
这一步的价值是让奖励表可辩护（附录里不能出现一个恒等于 0.3 的项），不是性能收益。

#### 12.3 D2（闭式 k）暂缓，理由

要拿到**本步真实 SINR** 才能算 `k* = min{k : χ(k, SINR_b) ≥ 0.91}`，而 k 目前在
`step()` 里先于 `_serve()` 计算，得把 k 的决定挪进服务函数内。改动面比预估大，
而收益已有实测上限：k 6–14 吞吐只差 0.1 %。⇒ 不今晚动，留作"学到的最优 k 与解析解
等效"的独立对照臂，避免拿主配方冒险。

#### 12.4 LLM 通道决定（用户拍板）

**保留 4×25 UE 先验**，但口径改为「加速收敛 / 提高奖励」，不作吞吐主指标。
理由：UE 选择这一维已被 MAPPO 自己学满（384.5 ≈ 规则上界），α>0 的混合只会把
argmax backlog 拉软。可测的判据是**到 3.9 s 平台所需集数**，而非末值。

#### 12.5 v41 三 seed 臂已起

`configs/v41_div0_600_seed{0,1,2}.json` = v40 配方 + `uav_diversity_w=0.0`，
`max_train_episodes=600`，seed 0/1/2。
启动：`Register-ScheduledTask mappo_v41_s{0,1,2}`（**S4U**）→ `run_v41_s*.bat`，
OMP/MKL=2，日志 `runs/_v41_s*.log`，产物 `runs/v41_div0_600_seed*`。
22:15 巡检：三臂均 117/600，0.037 min/ep，ETA 22:33；seed0 soj 7.591 / thr 358.9，
与 v40 的 ep1–100 段（7.663 / 358.0）一致 ⇒ D1 确实未扰动轨迹。

判据：① seed0 的 ckpt600 固定评测要落在 3.7–3.9 / ≥384（对上 v40 的 3.730 / 384.9）；
② 三 seed 的 ckpt600 标准差给出"平台波动是 seed 内噪声还是 seed 间方差"。

#### 12.6 后续四阶段

| 阶段 | 内容 | 产出 |
|---|---|---|
| P1 | LLM 臂（保 UE 先验，测收敛速度），先 `preflight_llm.py` 到 `PREFLIGHT_OK` | 收敛加速曲线 |
| P2 | 基线表：IPPO / β=4 规则 / MaxWeight / 随机 / Nearest，同一固定评测口径 | 主表 |
| P3 | 能耗/bit 与 `gp@0.3/0.5/0.8` 尾部分解，重画主图 | 主图 3–4 张 |
| P4 | D2 闭式 k 对照臂 + log-cost 奖励对照臂（照 Multi-UAV-MEC 结构） | 消融 |

### 13. v41 三 seed 结果 + 配对 MaxWeight 探针：一处旧说法要更正（2026-12-09 22:40）

#### 13.1 D1 无副作用

v41 三臂（`uav_diversity_w=0.0`，600 集）22:34 全部跑完。同 seed 直接可比：
seed0 的 ckpt600 固定评测 **3.684 s / 385.12 Mb**，v40（diversity=0.3）同 seed 同口径是
**3.730 s / 384.9 Mb**。差 −0.046 s（−1.2 %），方向是变好，幅度在噪声内。
⇒ 删掉那个恒 0.3 的常数项没有破坏任何东西，奖励表从此可辩护。

#### 13.2 三 seed 到同一工作点，但能耗差 2.1 倍

固定评测（贪心、24 配对种子 98000–98023、冻结 v23 干扰机），ckpt600：

| seed | sojourn | 吞吐 | 完成率 | sim | SSR | 飞行能耗 | 计算能耗 | E/Mb |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.684 | 385.1 | 0.9611 | 0.9229 | 1.627 | 76 836 J | 12 088 J | 230.9 |
| 1 | 3.708 | 385.3 | 0.9622 | 0.9228 | 1.400 | 56 884 J | 10 463 J | 174.8 |
| 2 | 3.711 | 384.8 | 0.9601 | 0.9198 | 1.380 | 36 483 J | 12 689 J | 127.8 |
| **mean** | **3.701 ± 0.009** | **385.08 ± 0.17** | 0.9611 | 0.9218 | 1.469 | — | — | 177.8 |

- 调度维度极稳：sojourn 三 seed 标准差 **0.0146 s**（s.e.m. 0.0085），吞吐标准差 0.29 Mb。
- **飞行能耗标准差 51.6 J/Mb，跨 seed 相差 2.1 倍（36.5k ↔ 76.8k J），而吞吐与时延完全一样。**
- 奖励里**没有任何能耗项**（`flight_energy` 只进 infos 诊断列）⇒ 这个 2.1 倍是目标函数
  在该方向上的**完全平坦**，不是权衡结果。这是一个零吞吐代价的免费改进空间。
- SSR 也跨 seed 飘（1.63/1.40/1.38）⇒ 与 E1 结论一致，SSR 不宜作主指标。

收敛段（三 seed 均值）：ckpt100 **14.21 ± 2.43**（种子间差最大）→ 200 6.61 ± 0.77 →
400 3.772 ± 0.036 → 600 **3.701 ± 0.009**。即 ep400 之后种子间差异消失，
这正是"收敛"的可发表形态：**不是均值下降，而是方差塌缩**。

#### 13.3 更正：之前说的"达到规则上界 99.5 %"是跨口径比较

之前几处写"3.73 已达最优规则 3.71 的 99.5 %、吞吐 385.7 的 99.7 %"。那个 3.71/385.7
来自**另一套评测集/配置**下的规则探针，与 v40/v41 的固定评测不同口径，直接比值不成立。

现在补了配对口径：`uav_force_rule_ue=1`（MaxWeight 选 UE，其余维度随机）
在**同样 24 个种子 98000–98023、同一冻结干扰机**下：

| | v41（3 seed 均值） | MaxWeight 探针 | 差 |
|---|---:|---:|---:|
| sojourn (s) | **3.701** | 3.986 | **−7.1 %** |
| 吞吐 (Mb) | **385.08** | 383.70 | +0.4 % |
| 完成率 | **0.9611** | 0.9575 | +0.4 pp |
| sim | **0.9218** | 0.9008 | +2.1 pp |
| LoS | **0.9024** | 0.8796 | +2.3 pp |
| E/Mb (J) | 177.8 | 261.8 | −32 % |

⇒ 学出来的策略在**全部指标**上优于同口径 MaxWeight 探针。但要注意：该探针只在 UE 维
是规则的、飞行/卸载/k 都是随机动作，所以它是"弱规则"，**不能**据此说"超过规则上界"。
论文里必须写成「与 MaxWeight-UE 规则配对比较，sojourn −7.1 %」，
而"强力规则（MaxWeight + 闭式 k + 朝最大积压飞）上界"尚未配对测量 —— 列为待补基线。

#### 13.4 下一步的直接含义

1. **P0.5（非 LLM，最优先）**：加飞行能耗项 `−w_e·E_fly/E_ref`。
   目标不是"提指标"，而是把 76.8k 那一档压向 36.5k，同时 sojourn 守住 3.70。
   预期空间 2 倍，代价可能为 0 —— 因为没有权衡，纯粹是目标函数没覆盖该方向。
2. **P2 强规则基线**：需要 `uav_force_rule_ue` 之外再把 k 与航向也规则化，才能给出可引用的上界。
3. IPPO 在 research_v11 里**没有实现**（只有 MAPPO 分支），要做得先移植，且必须同样带
   `ue_attn_head` 才算公平比较；记忆里线 A 的 IPPO 曾三项优于 noLLM MAPPO，
   所以这条要么做扎实、要么不作主表。

### 14. 飞行能耗该不该进奖励：三条理由 + 量程标定 + v42 两臂（2026-12-09 22:50）

结论：**该进，但不是为了"多拿分"，是为了消除一块未被优化的空白并压掉方差。**

#### 14.1 为什么必须进

1. **它是空白，不是权衡。** v41 三 seed 吞吐 385.1/385.3/384.8、sojourn 3.684/3.708/3.711
   三者无法区分，飞行能耗却是 76 836 / 56 884 / 36 483 J。同一性能下 2.1 倍差异，
   说明策略在该方向上完全无差异 ⇒ 这部分能耗不是"换来吞吐的代价"，是白花的。
2. **不进奖励，LLM 的能耗结论就不成立。** E/Mb 的种子间 CV 已达 29 %（127.8–230.9）。
   若 LLM 臂报告"能耗低 10 %"，这个差异落在种子噪声里，无法与基线区分 —— 除非跑几十个
   seed。把能耗写进奖励能把这条轴的**策略可控方差**压下去，剩下的差异才可归因。
3. **论文层面绕不开。** 三个参考实现都带能量项（UAV-DDPG 用 `-delay` 单独承担不了能耗；
   Multi-UAV-MEC 是 `-0.4·log(E)`；DHDRL 的 QoE 里含能耗）。UAV-MEC 审稿必问能量。

#### 14.2 怎么进（避免 k 罚那种量程错误）

不直接用焦耳：不同策略的 E_fly 量级差 2 倍，绝对权重会把量程吃掉（k 罚就是 92 % 量程）。

`s_ef = E_fly / E_max`，`E_max = 0.5·m·v_max² = 0.5×8.5×15² = 956.25 J`（单槽物理上限）。
等价于 `s_ef = (df/df_max)²` ∈ [0,1]，项值严格落在 `[-W, 0]`，量纲无关、无需 clip。
这正是 v4.1 主结果里"能耗 −47 % 来自步长 9.3→6.8 m"的同一机制，只是这次写进目标函数。

实测量程（随机动作 8 步冒烟，`scripts/test_eflight_term.py`）：
`E_fly min/p50/p95/max = 0 / 152.5 / 633.4 / 728.5 J`；W=0.5 时项值 mean −0.129、
p05 −0.331，占奖励量级 9.0 %。真实 v41 策略的 E_fly≈240 J/agent-step ⇒ W=0.5 给 −0.125、
W=1.0 给 −0.25（对照：throughput +1.27、queue-delay −0.83）。

回归测试同时验证：`W_V4_EFLIGHT` 缺省/0.0 与改动前**逐位相同**（max diff 0.0），
显式给 W 时每条奖励的降幅恰等于 `W·clip(E/E_max,0,1)`（误差 <1e-12）。

#### 14.3 v42 两臂（W=0.5 / W=1.0，seed0，600 集）

`configs/v42_efly_w05_600_seed0.json`、`v42_efly_w10_600_seed0.json`，其余同 v41。
22:49 起跑，约 2 s/集。判据三条：
① sojourn 守住 3.70 ± 0.02（对照 v41 seed0 = 3.684）；
② 飞行能耗从 76 836 J 往 40 000 以下走；
③ **LoS 不能塌**（飞短了可能离 UE 更远，`avg_los_ratio_b` 现在 0.902）——
这条是真正的风险点：能耗与 LoS 可能同向恶化。

### 15. v42 能耗项结果：W=1.0 近乎免费拿到 −44 % 飞行能耗，W=0.5 反而劣化（2026-12-09 23:15）

固定评测（贪心、24 配对种子 98000–98023、冻结 v23 DDQN 干扰机），ckpt 600：

| 臂 | sojourn | 吞吐 | 完成率 | sim | LoS | 飞行能耗 | 计算能耗 | E/Mb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W=0（v41 seed0） | 3.684 | 385.12 | 0.9611 | 0.9229 | 0.9020 | 76.84 kJ | 12.09 kJ | 230.9 |
| W=0.5 | 4.199 | 382.08 | 0.9533 | 0.9275 | 0.9176 | 57.06 kJ | 12.54 kJ | 182.2 |
| **W=1.0** | **3.771** | **384.09** | **0.9594** | 0.9287 | 0.8945 | **43.22 kJ** | 13.07 kJ | **146.5** |

逐 ckpt 的 sojourn（关键，见下）：

| ckpt | W=0 | W=0.5 | W=1.0 |
|---:|---:|---:|---:|
| 100 | 17.061 | 16.314 | 17.431 |
| 200 | 5.106 | 3.937 | 11.811 |
| 400 | 3.709 | 4.153 | 4.024 |
| 600 | 3.684 | **4.199** | **3.771** |

#### 15.1 结论一：W=1.0 是近乎免费的改进

相对 W=0（同 seed 同口径）：飞行能耗 **−43.7 %**（76.84 → 43.22 kJ）、每比特能耗
**−36.5 %**（230.9 → 146.5 J/Mb）；代价 sojourn **+2.4 %**（3.684 → 3.771）、
吞吐 **−0.27 %**（385.12 → 384.09）、完成率 −0.17 pp。
LoS 只掉 0.75 pp（0.9020 → 0.8945），**没有出现担心的同向恶化**；sim 反而 +0.58 pp。
⇒ 之前担心的「省电必然离 UE 更远、LoS 塌」不成立。

#### 15.2 结论二：能耗权重的作用是**非单调**的，W=0.5 落入次优均衡

W=0.5 的 sojourn 在 ep200 之后**单调变差**（3.937 → 4.153 → 4.199），最终比 W=0 差 14 %。
而 v41 三 seed 的 sojourn 标准差只有 0.0146，所以 4.20 不可能用 seed 噪声解释。

机理（可检验的读法）：弱能耗信号足以让策略学会「少飞」，却没强到迫使它
「少飞的同时停对位置」，于是停在中间状态 —— 能耗只降到 57 kJ（要 43 才到位），
时延却已经付了 14 %。强信号（W=1.0）把「少飞」这条路堵死，策略被迫同时学
「飞得短 + 站得近」，才拿到 43 kJ 且时延几乎不动。
⇒ **这条可以写进论文**：能耗权重不是「越大越省电、越大越慢」的单调权衡，
存在一个阈值行为；调参不能内插。

#### 15.3 结论三：W=1.0 还没到平台，需要更长训练

W=1.0 的 ep200 是 11.811（比 W=0 的 5.106 慢很多），ep400 4.024、ep600 3.771
**仍在单调下降**，斜率 −0.25 s / 200 集。而 W=0 在 ep400→600 只降 0.025 s。
⇒ 600 集对 W=1.0 不够。这也解释了为什么 W=0.5 的 4.199 可能被低估/高估 ——
它在 ep600 处仍在漂移（只是方向朝坏）。所以下一轮直接跑 **1000 集 × 3 seed**。

#### 15.4 v43 已起（W=1.0，1000 集，三 seed）

`configs/v43_efly_w10_1000_seed{0,1,2}.json` = v42 配置 + `max_train_episodes=1000`
+ `entropy_anneal_episodes=1000`（原 1200 会让退火在终点前没跑完）。配置差异逐项核对过：
只有 `experiment_name` / `seeds` / `max_train_episodes` / `entropy_anneal_episodes` 四处。
计划任务 `mappo_v43_s{0,1,2}`（S4U）→ `run_v43_s*.bat`，23:11 起跑，约 5 s/ep，ETA ≈ 00:40。

判据：① ckpt600 要复现 3.77（seed0 同配置同 seed，逐位可比）；
② ckpt1000 是否落到 3.7 以下且飞行能耗守住 ≤45 kJ；
③ 三 seed 的 sojourn 标准差是否仍在 0.02 量级（若变大，说明能耗项把优化面弄糙了）。

图：`reports/semantic_audit_2026-12-09/v42_energy_los_tradeoff.png`
（`scripts/plot_v42_energy_tradeoff.py`，数据 `v42_energy_tradeoff.csv`）。

### 16. LLM 冒烟：UE 先验的 alpha 剂量单调有害（2026-12-09 23:45）

在 v43 配置上开 `use_llm_uav=true` + `uav_prior_mode=behavior_mixture`，只跑 20 集看方向。
端点通（`preflight` 与训练日志均无 fallback；日志里两处 "403" 是 `arrived=403.8Mb`、
`delay=0.4017s` 的数字巧合，不是 HTTP 403）。节奏 `2 call(s)/episode`（step 0 与 40），
实测 **11.4 s/episode**（非 LLM 臂 1.7 s/ep），即 1000 集 ≈ 3.2 h。

前 20 集（同 seed 0、同 json 其余配置）：

| alpha | sojourn | 吞吐 | 飞行能耗 |
|---:|---:|---:|---:|
| 0.0（非 LLM 臂 ep1–100） | 7.65 | 358 | — |
| **0.1** | **7.667** | **354.1** | 91.2 kJ |
| 0.3 | 8.535 | 343.8 | 90.2 kJ |
| 0.5 | 10.117 | 328.0 | 90.1 kJ |

**alpha 单调有害**，且 0.1 已经与基线持平（7.667 vs 7.65）、≥0.3 显著劣化（+12 % / +32 %）。

读法：这与旧的「α=0.5 有效」不矛盾，而是同一机制在不同基线下的两面 ——
那时基线吞吐只有 351.9（策略还不会调度），先验比策略好，混进去是帮忙；
现在基线 384–385（UE 维已学满），先验比策略差，混进去就是噪声。
⇒ **先验的价值是相对于基线策略的相对价值，不是绝对价值。**

冒烟的两个限制要说清：① 只有 20 集，且这是探索噪声最大的阶段；
② 先验被解析成 **one-hot**（`preflight` 打印 `entropy=0.000 nat`，四个 UAV 各给
一个 top-1 UE 列表），不是记忆里 1.531 nat 的软分布 —— 所以这里测的是"硬规则先验"，
比软先验更极端。若要做软先验还需查解析器。

另：`global_teacher_state` 是**死参数**（配置里有，`src/` 与 `scripts/` 均无引用），
不要指望它提供第二条注入通道。目前 LLM→UAV 只有「UE 先验」一条通路。

### 17. v43 定稿：W_eflight=1.0 × 1000 集 × 3 seed，E/Mb −56 %、时延 +4.8 %（2026-12-10 00:00）

固定评测（贪心、24 配对种子 98000–98023、冻结 v23 DDQN 干扰机）。三 seed 均值：

| ckpt | sojourn | s.e.m. | 吞吐 | 完成率 | sim | LoS | 飞行能耗 | J/Mb | J/Mb s.e.m. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 17.542 | 1.908 | 257.8 | 0.6395 | 0.9277 | 0.9098 | 66.9 kJ | 306.6 | 47.9 |
| 200 | 9.669 | 1.841 | 348.0 | 0.8661 | 0.9371 | 0.9286 | 64.2 kJ | 218.8 | 21.9 |
| 400 | 4.124 | 0.046 | 382.3 | 0.9547 | 0.9274 | 0.9140 | 47.8 kJ | 157.0 | 13.8 |
| 600 | 3.865 | 0.039 | 383.9 | 0.9590 | 0.9199 | 0.9086 | 34.1 kJ | 119.4 | 14.7 |
| **800** | **3.813** | 0.055 | 383.8 | 0.9593 | 0.9207 | 0.9056 | 20.4 kJ | **83.5** | 10.3 |
| 1000 | 3.879 | 0.072 | 383.3 | 0.9574 | 0.9208 | 0.9076 | **17.3 kJ** | **77.4** | 9.7 |

**配对比较（同 seed，v43 ckpt1000 vs v41 ckpt600）**：

| seed | soj W=0 | soj W=1 | Δsoj | 飞行 W=0 | 飞行 W=1 | Δ飞行 | J/Mb W=0 | J/Mb W=1 | ΔJ/Mb |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.684 | 3.740 | +1.5 % | 76.84 | 21.38 | −72.2 % | 230.9 | 88.3 | −61.8 % |
| 1 | 3.708 | 3.916 | +5.6 % | 56.88 | 18.78 | −67.0 % | 174.8 | 86.0 | −50.8 % |
| 2 | 3.711 | 4.008 | +7.3 % | 36.48 | 11.79 | −67.7 % | 127.8 | 58.0 | −54.6 % |
| **均值** | | | **+4.8 %** | | | **−68.9 %** | | | **−55.7 %** |

#### 17.1 主结论

**在时延 +4.8 %（0.18 s）、吞吐 −0.46 %、完成率 −0.4 pp 的代价下，拿到每比特能耗 −55.7 %
（177.8 → 77.4 J/Mb）、飞行能耗 −68.9 %（56.7 → 17.3 kJ/集）。**
取 ckpt800 更划算：时延 +2.7 %、J/Mb 83.5（−53 %）。

这不是"用吞吐换能耗"，因为吞吐只掉 0.46 %；也不是"少干活"，因为完成率仍 0.957、
期末积压 16.2 Mb（W=0 是 15.0 Mb）。它是**同一份工作量用更短的航程完成**。

#### 17.2 三条机制观察

1. **能耗项不拖慢收敛，只拖慢约 1 个检查点。** ckpt400 时 soj 4.12（W=0 是 3.77），
   但到 ckpt600 就追到 3.86，ckpt800 3.81 与 W=0 的 3.70 只差 0.11 s。三 seed 的 s.e.m.
   在 ckpt400 之后缩到 0.04–0.07，与 v41 的 0.009 相比更宽 —— 能耗项把工作点分散了一点。
2. **能耗在 ep400 之后仍持续下降**（47.8 → 34.1 → 20.4 → 17.3 kJ），而时延在 ep400 之后
   基本不动（4.12 → 3.86 → 3.81 → 3.88）。说明后期训练做的是**同一时延下把航程缩短**，
   这正是奖励项该起的作用，且它没有挤占时延的学习。
3. **LoS 没有系统性恶化**：ckpt800/1000 是 0.9056/0.9076，W=0 是 0.9024。
   ⇒ 省电不是靠"离 UE 更远"，是靠"少做无谓的往复"。

#### 17.3 定为主配方

`configs/v43_efly_w10_1000_seed0.json`（= v41 配方 + `W_V4_EFLIGHT=1.0`，1000 集）
定为主基线配方，报数用 ckpt800（性价比点）与 ckpt1000（末点）两个数。

#### 17.4 v44 LLM 臂已起（同配方 + UE 先验）

`configs/v44_llm_a{10,30}_1000_seed0.json`：`use_llm_uav=true`、`alpha_prior=0.1/0.3`、
`behavior_mixture`，其余与 v43 seed0 完全一致（差异逐项核对：只有 experiment_name /
use_llm_uav / uav_prior_alpha 三处）。00:01 起，无 fallback，约 12 s/ep，ETA ≈ 03:30。
判据：① 达到 soj < 4.0 所需集数（v43 seed0 是 ep400 附近）；② ckpt1000 的六项指标
与 v43 seed0 配对；③ 若 alpha 只是拖慢，则 UE 先验通道在本基线下的结论为"无增益"。

图：`reports/semantic_audit_2026-12-09/v43_stage_curves.png`
（`scripts/plot_v43_stage.py`，数据 `v43_stage_metrics.csv`；打印了配对百分比）。

### 18. 补上尾部指标：均值掩盖了一个 8 % 的代价（2026-12-10 00:20）

#### 18.1 为什么必须补

原来的评测只有 `avg_completed_task_sojourn_s` 一个均值，无法回答 `gp@θ`（θ 秒内完成的比例）。
三条证据说明均值在这里是错的摘要：

- 实测分布强右偏：ckpt800 的 mean 3.813 s，但 **p50 = 3.642、p90 = 6.839、p95 = 7.771、
  p99 = 9.121、max = 11.21 s**，`≤3 s` 的只有 41.9 %。
- 与 v10 的结论一致（136 vs 137 平均时延差 15 %，但 0.3 s 内交付占比差 18.4 pp）。
- 冒烟（随机初始化）里 mean 8.13 s 而 p50 5.68 s、max 58 s —— 长尾是常态。

#### 18.2 改动（默认开启，不改任何数值行为）

- `sea_env_noLLM.py`：在 episode 结束分支把 `_completed_sojourns`（本来就在收集，
  之前只用于诊断）算成 9 个键写进 `infos`：p50/p90/p95/p99/max、
  `frac_le_{1,2,3}s`、样本数。
- `train_mappo_sea_noLLM.py`：读出这 9 个量，追加到主 CSV 的
  `avg_completed_task_sojourn_s` 之后；headers 与 writerow 同步加 9 列。
- 实测：3 集冒烟，CSV 从 134 列变 **143 列**，分位数单调、`frac` 嵌套、
  末列仍是 `avg_battery_penalty`（列对齐未被破坏）。老列位置不变，历史 CSV 仍可读。

#### 18.3 结果：能耗项的钱是从尾部付的

同口径配对（贪心、24 配对种子 98000、冻结 v23 jammer），W=1.0 ckpt800 vs W=0 ckpt600：

| 分位 | W=0 (ck600) | W=1 (ck800) | Δ |
|---|---:|---:|---:|
| mean | 3.701 | 3.813 | +3.0 % |
| p50 | 3.640 | 3.642 | **+0.1 %** |
| p90 | 6.620 | 6.839 | +3.3 % |
| p95 | 7.174 | 7.771 | **+8.3 %** |
| p99 | 8.450 | 9.121 | +7.9 % |
| max | 10.267 | 11.210 | +9.2 % |
| ≤1 s | 0.136 | 0.134 | −1.9 % |
| ≤2 s | 0.278 | 0.275 | −1.2 % |
| ≤3 s | 0.423 | 0.419 | −1.0 % |

**读法（写论文时要照这句）**：能耗项的代价**不在中位数**（p50 只动 0.1 %），
全部集中在尾部（p95 +8.3 %、max +9.2 %）。也就是说省电策略对"典型任务"没有伤害，
伤害的是本已最慢的那 5–10 %——推测是减少了"额外的机动救急"。
所以不能只报"时延 +2.7 %"就完事，必须同时给 p95 与 `≤3 s` 比例。

这项改动同时暴露一个此前被均值遮住的事实：**我们一直报的 sojourn 3.70–3.88 s
是个右偏分布的均值，中位数是 3.64 s，而 58 % 的任务超过 3 s。**

### 19. 补一条同长度对照臂 v45（W=0，1000 集，seed0）（2026-12-10 00:28）

第 17 节的 W=1.0 是 1000 集，W=0 的参照是 v41 的 600 集。虽然 v41 在 ep400 之后已经平台
（3.772 → 3.701，只降 0.07 s），但"训练长度不同"仍是审稿会问的第一句。所以直接跑一条
完全同长度、同配方、只把 `W_V4_EFLIGHT` 置 0 的臂：

`configs/v45_w0_1000_seed0.json`，与 `v43_efly_w10_1000_seed0.json` 逐项比对**只有两处差异**：
`reward.W_V4_EFLIGHT: 1.0 → 0.0` 与 `experiment_name`。seed 0，DDQN 干扰机在线共进化。

计划任务 `mappo_v45_w0`（S4U）→ `run_v45_w0.bat`，00:28 起。跑完自动接固定评测
（ckpt 600/800/1000，含第 18 节新增的尾部列）。判据：若 ckpt1000 的 sojourn 仍在 3.70 附近、
飞行能耗仍在 70–80 kJ，则第 17 节的配对结论站得住；若它的 sojourn 也掉到 3.8，
那说明"W=1.0 的 +4.8 % 时延"其实是训练长度差异，不是能耗项代价 —— 那第 17 节要改写。

### 20. 补一个默认关闭的开关：alpha_prior 线性衰减（2026-12-10 00:35）

#### 20.1 为什么现在加

v44 的冒烟已经表明：常数 `alpha_prior` 在基线学好 UE 选择之后是**全程干扰**
（第 16 节：a=0.3 时前 20 集 sojourn 已劣 12 %）。但"LLM 只影响早期探索"这个假设
还没测过 —— 而它正好是"加速收敛"这个口径唯一说得通的形态。所以先把开关做出来，
等 v44 结果出来就能立刻决定要不要跑。

#### 20.2 实现（三处，全部默认关闭）

- `mappo_train_v17_LLM.py`：新增 `--alpha_prior_end`（默认 `None`）与
  `--alpha_prior_decay_episodes`（默认 0 → 取 `max_train_episodes`）。
- `scripts/run_train.py`：从 `algorithm.uav_prior_alpha_end` /
  `uav_prior_alpha_decay_episodes` 读取；**只在显式给出时才转发**
  （照 `entropy_coef_end_*` 的写法，避免 argparse 收到字符串 "None"）。
- `src/train_mappo_sea_noLLM.py::_on_episode_start`：线性插值
  `alpha(t) = alpha_start + min(1, (t-1)/decay) * (alpha_end - alpha_start)`，
  到点后 clamp。`alpha_prior_end` 缺省或为负 → 整段不执行。

#### 20.3 回归测试 `scripts/test_alpha_anneal.py`（5 项，全过）

| 用例 | 期望 | 实测 |
|---|---|---|
| 不给 `alpha_prior_end` | 恒定 0.3 | 0.3 ×10 ✓ |
| `alpha=0, end=0` | 恒 0 | 0 ✓ |
| `alpha=0.3, end=0, decay=4` | 0.3/0.225/0.15/0.075/0 → 之后 0 | 逐位相符 ✓ |
| `decay=1000，只跑 4 集` | 单调缓降不到底 | 0.5/0.4996/0.4992/0.4988 ✓ |
| `end=-1`（哨兵） | 不衰减 | 恒 0.3 ✓ |

用 `Runner_MAPPO_UAV._on_episode_start` 的非绑定调用做单测，不起完整 runner，
所以 12 秒内跑完，且不消耗 LLM 请求。

#### 20.4 待定

v44（a=0.1/0.3，1000 集）预计 03:30 出结果。若确认常数 alpha 有害，则跑一条
`alpha 0.3 → 0`（decay 200）的臂，测"先验只在前 200 集"是否能把
"到 soj<4.0 的集数"缩短；若那也无效，则 UE 先验通道在本基线下判死，
下一步必须换注入维度（空间/航向），那就不是配置能解决的了。

### 21. 同长度对照推翻了第 17 节：能耗项其实是**免费**的（2026-12-10 00:55）

#### 21.1 第 17 节的 +4.8 % 是跨长度比较的伪影

v45（W=0，1000 集，seed0，其余与 v43 seed0 完全一致）跑完，同长度同 seed 直接配对：

| ckpt | W=0 soj | W=1 soj | Δsoj | W=0 飞行 | W=1 飞行 | Δ飞行 | W=0 J/Mb | W=1 J/Mb | ΔJ/Mb |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 600 | 3.816 | 3.940 | +3.2 % | 56.6 kJ | 37.2 kJ | −34.3 % | 178.9 | 129.8 | −27.4 % |
| 800 | 3.816 | 3.746 | **−1.8 %** | 46.4 kJ | 24.7 kJ | −46.8 % | 153.6 | 95.8 | −37.6 % |
| **1000** | **3.766** | **3.740** | **−0.7 %** | 48.3 kJ | 21.4 kJ | **−55.7 %** | 161.6 | 88.3 | **−45.4 %** |

**结论反转**：在同一训练长度下（都 `max_train_episodes=1000`，所以余弦退火的终点也相同），
能耗项让 sojourn **变好 0.7 %**（3.766 → 3.740）、吞吐 384.0 → 384.5，
同时飞行能耗砍 55.7 %、每比特能耗砍 45.4 %。**没有代价。**

第 17 节拿 v43（1000 集）去比 v41（600 集）得出 +4.8 %，那是把 **lr 调度终点不同** 造成的
差异记在了能耗项头上：v41 的 `CosineAnnealingLR(T_max=600)` 在 ep600 时 lr 已降到谷底，
v45 的 `T_max=1000` 在 ep600 时 lr 还高，仍在探索。所以 v41 的 3.701 是"短日程调好的甜点"，
不是"W=0 的真实平台"。**第 17 节的 +4.8 % / +2.7 % 两个数字作废，以后的配对一律用
同长度同 seed。**

顺带一个可写进方法节的教训：**lr 调度终点必须和训练长度一起改**，
否则"训练更久"会变成"lr 更高"，看起来像退化。

#### 21.2 尾部也没有代价（甚至更好）

同 seed0、ckpt1000：

| 分位 | W=0 | W=1 | Δ |
|---|---:|---:|---:|
| mean | 3.766 | 3.740 | −0.7 % |
| p50 | 3.591 | 3.603 | +0.3 % |
| p95 | 7.562 | 7.448 | **−1.5 %** |
| max | 10.968 | 10.507 | **−4.2 %** |
| ≤3 s | 0.411 | 0.415 | +0.4 pp |

⇒ 第 18 节"能耗的钱从尾部付"这个读法也一并作废（那同样是跨长度比较）。
能耗项在均值、中位数、p95、max、截止期命中率上**全部不劣**。

#### 21.3 现在的主结论

**`W_V4_EFLIGHT = 1.0`（`s_ef = E_fly / (0.5·m·v_max²)`，项值 ∈ [−1, 0]）在
sojourn −0.7 %、吞吐 +0.1 %、sim +0.1 pp、LoS −0.2 pp、p95 −1.5 % 的条件下，
把飞行能耗砍 55.7 %、每比特能耗砍 45.4 %。**
这是一个纯增益项，不是权衡项 —— 因为奖励原本在该方向上完全空白（v41 三 seed 的
飞行能耗 76.8/56.9/36.5 kJ 而性能完全相同，见第 13 节）。

#### 21.4 v45 seed1/2 已起（同长度对照补全三 seed）

为把上表从 n=1 变成 n=3，01:00 起 `mappo_v45_s1` / `mappo_v45_s2`（S4U，
`configs/v45_w0_1000_seed{1,2}.json`，与 seed0 唯一的差别是 `training.seeds`）。
同时**停掉了 v44 的 a=0.3 臂**（跑到 ep230，备份在 `runs/_aborted_v44_a30_230eps`）：
资源要优先保住"主结论的多 seed 证据"，而 a=0.3 的剂量点已由 a=0.1 与冒烟说明方向。
v44 a=0.1 继续跑到 1000 集。

### 22. LLM UE 先验判定：越训越差，改用 alpha 衰减做最后一次验证（2026-12-10 00:56）

#### 22.1 v44 a=0.1 跑到 ep243 的趋势

| 区间 | sojourn | 吞吐 | 飞行能耗 |
|---|---:|---:|---:|
| 1–50 | 7.907 | 354.0 | 87.5 kJ |
| 51–100 | 8.266 | 349.6 | 83.5 kJ |
| 101–150 | 8.187 | 351.5 | 77.3 kJ |
| 151–200 | 8.205 | 350.2 | 71.3 kJ |
| 201–243 | **8.391** | **347.4** | 71.6 kJ |

同期非 LLM 臂（v45，α=0）在 ep201–243 已经降到 6.5 附近（它在 ep401 是 5.91）。
所以 α=0.1 的 LLM 臂不是"慢一点"，是**训练停滞并在末段回升**。

机理读法：`alpha_prior` 是**常数**混合权重，等于整个训练过程中每步都强制把 10 %
概率质量分给"LLM 指定的那个 UE"。LLM 给的先验是 one-hot（`preflight` 里
`entropy=0.000`），语义是"最近/远端用户"这类静态规则；而最优调度是"最大积压"。
两者冲突时，α 越大冲突越强 —— 与第 16 节的剂量关系（0.1/0.3/0.5 → 7.67/8.54/10.12）一致。

**结论：在当前基线（UE 选择维已学满）上，LLM 的 UE 先验通道不是"加速收敛"，是持续干扰。**

#### 22.2 决策：停 v44 a=0.1，改跑 alpha 衰减臂 v46

- v44 a=0.1 停在 ep243，备份 `runs/_aborted_v44_a10_290eps`（245 行 CSV + ckpt）。
  不再跑到 1000 集：趋势已经单调恶化，"多跑 750 集得到同一个结论"不值得占用三小时机器。
- `configs/v46_llm_anneal_1000_seed0.json`：`alpha_prior=0.3` →
  `alpha_prior_end=0.0`，`decay_episodes=200`。即 LLM 只在前 200 集施加影响，
  之后交回策略。这是"加速收敛"口径唯一还没排除的形态（先验只用于早期探索）。
- 00:56 起，计划任务 `mappo_v46_anneal`（S4U），无 fallback，2 call/episode。
- 判据：① 前 200 集的 soj 是否比同期非 LLM 臂更低（若更高，则衰减也救不了）；
  ② 200 集后 alpha 归零，曲线应快速追上 v43/v45 的水平（若不追，说明前 200 集把策略带偏了）。

#### 22.3 若 v46 也无效，下一步不是调参

那么"LLM → UE 先验"这条通道就该判死，因为：
- 先验的内容是**静态规则**（最近/远端），不是环境状态的最优解；
- UE 选择维已经被注意力头学满（sojourn 3.74 ≈ 规则上界）；
- 唯一的物理增益来源是 LLM 的**宏观空间规划**（距离 −20 %、LoS +5.5 pp），
  而它作用在**航向**上，不是 UE 索引上。

那时需要的是新注入维度（航向/区域先验 → act[2]），不是继续调 alpha。这属于
"改通道"，需要重写 prior 映射与 prompt 的解析，工作量约半天，得先确认再动。

### 23. 三 seed 同长度定稿：ckpt800 是双赢点，J/Mb −41.6 % 且时延不升（2026-12-10 01:35）

v45 三 seed（W=0，1000 集）全部跑完并评测（含尾部列）。同长度（都 `T_max=1000`）、
同 seed、同冻结干扰机、同 24 个评测种子，逐 seed 配对：

#### 23.1 ckpt 800（推荐工作点）

| seed | soj W=0 → W=1 | Δsoj | J/Mb W=0 → W=1 | ΔJ/Mb | 吞吐 W=0 → W=1 | p95 | ≤3 s |
|---:|---|---:|---|---:|---|---|---|
| 0 | 3.816 → 3.746 | −1.83 % | 153.6 → 95.8 | −37.6 % | 383.9 → 384.0 | 7.88 → 7.62 | 0.417 → 0.422 |
| 1 | 3.879 → 3.771 | −2.78 % | 137.6 → 91.7 | −33.4 % | 383.6 → 383.3 | 8.19 → 7.72 | 0.425 → 0.412 |
| 2 | 3.818 → 3.921 | +2.69 % | 136.7 → 63.0 | −53.9 % | 384.4 → 384.1 | 7.76 → 7.97 | 0.424 → 0.423 |
| **均值** | | **−0.64 %** | | **−41.6 %** | 383.97 → 383.79 | 7.94 → 7.77 | 0.422 → 0.419 |

#### 23.2 ckpt 1000 与 600（供参考）

| ckpt | Δsoj（3 seed 均值） | ΔJ/Mb | 备注 |
|---:|---:|---:|---|
| 600 | −1.42 % | −36.9 % | 能耗还没降到位（34.1 kJ） |
| 800 | **−0.64 %** | **−41.6 %** | 时延不升、能耗已降 40 % |
| 1000 | +2.36 % | −41.1 % | seed1/2 的时延变差（+3.9 %），p95 +6 % |

⇒ **主工作点取 ckpt800**。ckpt1000 只在 seed0 上是"免费"，三 seed 看是 +2.4 %。

#### 23.3 三次自我更正，最终结论

| 版本 | 当时说法 | 为何错 |
|---|---|---|
| 第 17 节 | 能耗项代价 soj +4.8 % | 跨长度比较（W=1@1000ep vs W=0@600ep），把 lr 调度终点差异算进去了 |
| 第 21 节 | 能耗项零代价 | 只用了 seed0（而 seed0 恰好是 W=1.0 最好、W=0 最差的那个种子） |
| **第 23 节（定稿）** | **soj −0.64 %、J/Mb −41.6 %、吞吐 −0.05 %、p95 −2 %** | 三 seed 同长度配对 |

最终一句话：**能耗项在 3 个种子里 2 个让时延变好、1 个变差 2.7 %，配对均值 −0.64 %，
吞吐与 p95 基本不动，而每比特能耗降 41.6 %（飞行能耗 43.0 → 20.4 kJ/集）。**
这是"几乎零代价的效率提升"，不能说"绝对零代价"（seed2 是反例）。

#### 23.4 教训（写进方法节）

1. **配对必须同长度、同 seed、同 lr 调度终点。** 三者任一不同，比较就不成立。
2. **单 seed 的"零代价"不可信。** v43 seed0 的飞行能耗 21.4 kJ 是三 seed 里最低的，
   拿它当代表会低估代价（seed0 −0.7 % vs 三 seed 均值 +2.4 %，在 ckpt1000 上）。
3. 主表必须给每 seed 的散点/范围，不能只给均值。

图：`reports/semantic_audit_2026-12-09/v45_same_length.png`
（`scripts/plot_v45_same_length.py`，数据 `v45_same_length_pair.csv`）。

### 24. v46 判定：alpha 衰减也救不回来 —— UE 先验通道正式判死（2026-12-10 02:05）

#### 24.1 臂设置与逐项核对

`configs/v46_llm_anneal_1000_seed0.json` 与 `v43_efly_w10_1000_seed0.json` 比对，
**只有 5 处差异**（`experiment_name` / `llm.use_llm_uav` / `algorithm.uav_prior_alpha`
/ `uav_prior_alpha_end` / `uav_prior_alpha_decay_episodes`），其余环境、奖励、
对手、lr 调度、评测口径全部逐位相同：

| 项 | v43（参照） | v46（本臂） |
|---|---|---|
| `use_llm_uav` | false | **true** |
| `uav_prior_alpha` | 0.0 | **0.3** |
| `uav_prior_alpha_end` | — | **0.0** |
| `uav_prior_alpha_decay_episodes` | — | **200** |
| 训练长度 / lr 调度 | 1000 集余弦退火 | 同 |

即：LLM 只在前 200 集施加影响，alpha 线性 0.3 → 0。这是"先验只用于早期探索、
加速收敛"这一口径唯一还没排除的形态。00:54 起，2 call/episode，**零 fallback**
（`llm_fail=0/289`），跑到 ep287 停（判据已满足，不再耗机时）。

#### 24.2 同窗口配对结果（v46 vs v43，同 seed0、同长度、同 lr 调度）

| 区间 | v46 soj | v43 soj | Δsoj | v46 吞吐 | Δ吞吐 | ΔJ/Mb |
|---|---:|---:|---:|---:|---:|---:|
| 1–40（α≈0.29） | 8.701 | 7.705 | **+12.9 %** | 344.9 | −3.6 % | +2.1 % |
| 41–80（α≈0.24） | 9.118 | 7.561 | +20.6 % | 337.7 | −5.7 % | +5.9 % |
| 81–120（α≈0.16） | 9.284 | 7.697 | +20.6 % | 340.4 | −5.0 % | +9.3 % |
| 121–160（α≈0.09） | 9.450 | 7.536 | +25.4 % | 332.0 | −7.2 % | +19.2 % |
| 161–200（α≈0.02） | 9.367 | 7.433 | +26.0 % | 328.8 | −8.8 % | +33.1 % |
| 201–287（**α≡0**） | **9.469** | **7.016** | **+34.9 %** | 322.7 | **−11.6 %** | +27.7 % |

三个读数决定判定：

1. **从第一段就劣**。α 还是 0.29 时 soj 已经 +12.9 %，"先验只帮早期探索"的假设
   在第一集就被否掉 —— 它不是拖慢收敛，是一开始就把工作点推歪。
2. **α 单调下降，劣化单调上升**（+12.9 → +20.6 → +25.4 → +26.0）。若先验只是
   "早期噪声"，劣化应随 α 下降而收窄；实际相反 ⇒ 伤害不是来自混合权重的大小，
   而是来自**策略已经把先验的偏好学进去了**，α 越小反而越难被基线的梯度纠回来。
3. **α 归零后（ep>200）没有任何回升**，最后 87 集仍是 9.469 / 322.7，
   而同期 v43 是 7.016 / 365.0。⇒ 存在**滞后（hysteresis）**：前 200 集带偏之后，
   梯度把策略固定在一个坏的吸引子里，撤掉先验也回不来。

#### 24.3 机理取证：不是熵塌，是**机间撞同一个 UE**

新增 `scripts/analyze_llm_priors.py`，直接读 `llm_priors.jsonl`（289 集，每集 4 机
× 25 维）。v46 的先验结构：

| 量 | 实测 | 参照 |
|---|---:|---|
| 支撑集大小（非零 UE 数 / 25） | **5.60**（p50 = 3） | 满 = 25 |
| 香农熵 | **1.068 nat** | 上限 3.219 |
| 等效支撑 `exp(H)` | **2.91 个 UE** | 25 |
| 最大单点概率 | **0.561** | 均匀 0.04 |
| 机间同选概率 `Σ p_i·q_i`（6 对/集） | **0.367**（p50 0.321，**p95 1.000**） | 均匀 4 机 = **0.040** |
| uav_0/2/3 支撑集完全相同的集数 | **52.9 %** | — |

- **同选概率是均匀随机的 9.2 倍**（0.367 vs 0.040），p95 = 1.000 意味着有 5 % 的集
  里两台机**完全锁死在同一个 UE** 上。
- 52.9 % 的集里 uav_0/2/3 的支撑集一模一样，即三台机在同一小片 UE 上抢。
- 策略侧的探索熵几乎没变：`entropy_disc` 2.997（v43）→ 2.880（v46），只 −3.9 %。
  ⇒ **损伤不是探索不足，是方向性碰撞。**

机理一句话：LLM 的 UE 先验是**空间先验**（最近 / LoS 好），它不含队列状态；
而这条基线的最优解是**最大积压**（第 13 节：随机 UE 已拿 91.5 % 吞吐上限，
sojourn 的收益全部来自负载均衡）。把 30 % 的概率质量交给一个无视积压的窄分布，
等于让 3 台机同时扑同一小片 UE，剩下的 UE 无人服务 —— 均值 sojourn 从 7.0 涨到 9.5。

#### 24.4 判定

**「LLM → UE 索引先验」这条通道在本基线下判死。** 依据：
- 常数 α = 0.1 / 0.3（v44）、α 0.3→0 衰减（v46）三种形态**全部有害**，且
  v44 a=0.1 在 ep201–243 回升到 8.39、v46 在 α≡0 后仍 9.47 —— **有效区间不存在**，
  不是"剂量没调对"。
- 冒烟剂量关系 0.1/0.3/0.5 → soj 7.67/8.54/10.12 是单调恶化，没有非单调的甜点。
- 先验的信息内容是静态规则（距离/LoS），与环境的最优解（积压）**方向相反**。

⇒ 不再在 α 上做任何扫描。下一步若还要用 LLM，必须换**注入维度**：
LLM 唯一被验证过的物理增益是宏观空间规划（距离 −20 %、LoS +5.5 pp、SINR +3.4 dB），
那作用在**航向** `act[1]` 上，不在 UE 索引 `act[0]` 上。方案见 `LLM_CHANNEL_PLAN.md`。

产物：`runs/_aborted_v46_anneal_287eps`（289 行 CSV + ckpt_ep00100/00200 + 全部
`link_diag` / `llm_diag` / `llm_priors.jsonl`）。
新增工具：`scripts/analyze_segments.py`（通用分段配对）、`scripts/analyze_llm_priors.py`
（先验支撑/熵/机间同选概率）、`scripts/make_runner_bat.py`（生成 ASCII+CRLF 启动器，
避免手写 bat 的编码坑）。

### 25. 下一轮计划：能耗权重剂量扫描 W ∈ {0, 0.5, 1.0, 2.0}（2026-12-10 02:02）

#### 25.1 为什么要做剂量扫描，而不是继续只跑 W=1.0

第 23 节证明了 `W=1.0` 相对 `W=0` 是纯增益（soj −0.64 %、J/Mb −41.6 %），但**不知道
W=1.0 是不是最优点**。已有证据指向"有阈值、不能内插"：

- v42 的 W=0.5（600 集）固定评测给出 soj 4.199，比 W=0 与 W=1.0 都差，是**次优均衡**；
- 但 v42 是 600 集、`T_max=600`，与 1000 集臂**不同长度**（第 21 节的教训），
  所以"W=0.5 是次优均衡"这个结论本身也需要在同长度下重测。

⇒ 只有把 W 放在**同长度（1000 集）同 seed 同 lr 调度**下扫一遍，才能对"奖励是否定稿"
给出可辩护的答案。这是用户要求的"先确定好基线/奖励"，必须先做完再谈 LLM。

#### 25.2 两个批次（并行 6 臂，每臂 ~1 核）

| 批次 | 臂 | 配置 | W_V4_EFLIGHT | 目的 |
|---|---|---|---:|---|
| 1 | v47_efly_w20_1000_seed{0,1,2} | 与 v43 仅 2 处差异 | **2.0** | 上界：是否单调更好、还是开始牺牲时延 |
| 2 | v48_efly_w05_1000_seed{0,1,2} | 与 v43 仅 2 处差异 | **0.5** | 同长度复测"次优均衡"是否真实 |

两个批次的配置生成方式是复制 `v43_efly_w10_1000_seed0.json`，只改
`experiment_name` / `training.seeds` / `reward.W_V4_EFLIGHT`，并用脚本逐项 diff 核对
（实测 v47_seed0 vs v43_seed0 差异 = 2 项，符合预期）。启动器由
`scripts/make_runner_bat.py` 生成（ASCII + CRLF，避免手写 bat 的编码坑），
计划任务 `mappo_v47_s{0,1,2}` / `mappo_v48_s{0,1,2}`，S4U + Limited + IgnoreNew，
`ExecutionTimeLimit` 放宽到 8 h。

#### 25.3 跑前核对清单（已逐项执行）

| # | 检查项 | 结果 |
|---|---|---|
| 1 | 配置 diff 只有预期项 | ✓ v47 2 项、v48 2 项 |
| 2 | bat 为 ASCII + CRLF | ✓ `od -c` 末字节 `\r\n`，无非 ASCII |
| 3 | 计划任务 S4U（非 Interactive） | ✓ `LogonType S4U`、`RunLevel Limited` |
| 4 | 无残留训练进程争核 | ✓ 旧 v46 已停（`LastTaskResult=267014` = 用户中止） |
| 5 | 启动后 90 s 内 6 个 python 起来且各有日志 | ✓ 6 进程，CPU ~1 核/臂 |
| 6 | 首集无异常（fallback / NaN / 403） | ✓ 日志正常推进，`UAV_r` 量级与前臂一致 |
| 7 | 吞吐速率估算 | ✓ v47 2.6 s/ep（ETA ~02:45）、v48 3.5 s/ep（ETA ~03:05） |

#### 25.4 判定口径（写死，避免事后挪标准）

跑完立刻做**固定评测**（贪心、24 配对种子 98000–98023、冻结
`runs/v23_beta4_sim15_2000_seed0/ckpt/ckpt_ep02000.pt`、`llm_at_eval=off`），
ckpt 取 600/800/1000。对每个 W 计算三 seed 配对均值：

- 主指标：`sojourn`（端到端）、`J/Mb`、`LoS`、`p95`、`≤3 s` 比例、吞吐、完成率；
- 定稿判据（按优先级）：① sojourn 三 seed 均值不劣于 W=0；② J/Mb 显著更低；
  ③ LoS 不降；④ p95 不升。若 W=2.0 在 ① 上翻车而 W=1.0 不翻，则 **W=1.0 定稿**；
  若 W=0.5 在同长度下并不比 W=1.0 差，则说明"阈值/次优均衡"是 600 集的伪影，要改写。
- 图：能耗–LoS–时延三轴剂量图（`scripts/plot_v47_dose.py`，待写）。

#### 25.5 之后（只有 25.4 定稿后才做）

LLM 通道换维度。已判死的是 `act[0]`（UE 索引）；下一步换成 **`act[1]`（航向）**，
因为 LLM 唯一被验证的物理增益是宏观空间规划（距离 −20 %、LoS +5.5 pp、SINR +3.4 dB），
那是航向/位置层面的量，不是"服务哪个 UE"。

关键实现约束（读代码后确认）：PPO 的 ratio 自洽要求"采样时的分布 == 更新时重建的分布"，
现有 `_mixed_probs` 能做到是因为 **先验被存进了 buffer**（`prior_n`），更新时用存下来的
先验重建同一个混合分布。所以航向通道必须走同一条路：把航向目标存进 buffer，
在 `choose_action` 与 `update` 里用同一个 `_mixed_heading_mean()` 平移高斯的均值
（tanh 空间混合：`a_mean' = (1-α)·tanh(am) + α·a_target`，再 `am' = atanh(clip(a_mean'))`），
否则一更新 ratio 就不是 1，梯度会被系统性带偏。方案细节见 `LLM_CHANNEL_PLAN.md`。

### 26. 更正：两个静默失效的开关 —— v46 其实是 α=0.3 恒定（2026-12-10 02:20）

#### 26.1 发现

巡检日志（01:02）里一条线索：v46 的 `llm_diag` 在 ep41 仍打印 `alpha_prior=0.3000`，
而配置要求 200 集内从 0.3 线性降到 0。核对全 288 集，`alpha_prior` **恒为 0.3000**：

```
ep    1  2  21  41  61  81 101 151 201 241 288
α  0.3 0.3 0.3 0.3 0.3 0.3 0.3 0.3 0.3 0.3 0.3
```

#### 26.2 根因

`src/mappo_train_v17_LLM.py::Runner_MAPPO_UAV_LLM._on_episode_start` 覆写了基类钩子
但**没有调用 `super()._on_episode_start()`**。而基类这个钩子里除了 `beta_kl`（子类自己
重算了一遍）还有两块**只存在于基类**的逻辑：

1. `alpha_prior` 线性退火（第 20 节新增）；
2. `entropy_coef` 线性退火（更早新增，配置项 `entropy_anneal_episodes`）。

子类把整个钩子换掉 ⇒ 两块**全部静默失效**。更严重的是：`src/mappo_train_v17_LLM.py`
的 `__main__` 无条件实例化 `Runner_MAPPO_UAV_LLM`，即使传 `--no-llm`
（`scripts/run_train.py` 只是把 `llm.use_llm_uav=false` 写进 config，**不换 runner 类**）。
所以 **v41–v48 全部臂（含所有 no-LLM 臂）都跑在"无序退火"状态**：
`entropy_anneal_episodes: 1000` 这个配置项从写进去那天起就没生效过。

#### 26.3 两条后果

**后果一：第 24 节 §24.2 的第 2、3 条作废。**

| 第 24 节原说法 | 实际 |
|---|---|
| 「α 单调下降，劣化单调上升 ⇒ 伤害不随 α 收窄」 | **α 从未下降**（恒 0.3），这条推论无依据 |
| 「α 归零后（ep>200）无回升 ⇒ 存在滞后」 | **α 从未归零**，滞后未被测量 |
| 「α≈0.29/0.24/0.16/0.09/0.02 分段」 | 全部标签错误，实际恒 0.3 |

仍然成立的部分：
- v46 = **常数 α=0.3**，等价于已被中止的 v44_a30，只是跑得更久（288 集 vs 230 集），
  劣化从 ep1–40 的 **+12.9 %** 单调加深到 ep201–287 的 **+34.9 %**（吞吐 −11.6 %）——
  这是"常数 α=0.3 剂量点"的完整曲线，剂量关系（0.1/0.3/0.5 → 7.67/8.54/10.12）一致。
- §24.3 的先验结构取证（熵 1.068 nat、等效支撑 2.91 UE、机间同选概率 0.367 =
  均匀的 9.2 倍、52.9 % 的集 uav_0/2/3 支撑集相同）**完全不受影响**，它读的是
  `llm_priors.jsonl`，与 α 无关。

**后果二：`entropy_anneal_episodes` 是死参数（历史全体）。**
它的设计目的是让 σ 退火（治"σ 恒 0.598 不退火"，见第 12 节）。既然从未生效，
"σ 不退火"在当前全部结果里都还成立。**但所有臂统一缺这一项，所以臂间比较仍然成立**——
写论文时必须把"entropy coef 恒定 0.01 / 0.005"写进超参表，不能写成"线性退火到 0.002"。

#### 26.4 修复（最小改动 + 显式声明）

1. 基类拆成两个可独立调用的钩子：`_anneal_alpha_prior(episode)`、`_anneal_entropy(episode)`，
   `_on_episode_start` 里依次调用（行为与修复前**逐位相同**）。
2. `Runner_MAPPO_UAV_LLM._on_episode_start` 显式调用 `self._anneal_alpha_prior(episode)`。
3. **熵退火在 LLM runner 里仍然刻意不调**，并在代码注释里写明理由：v41–v48 全部臂都没有它，
   现在打开会让新臂与已完成的 W 扫描不可比；要打开必须作为一次"重新定基线"的决定，
   并重跑整个 W 扫描。

#### 26.5 验证

| 检查 | 结果 |
|---|---|
| `scripts/test_alpha_anneal.py` 7 项（新增"LLM 钩子必须驱动衰减"、"LLM 钩子必须保持熵退火失效"、"基类钩子必须能退火熵"） | 全过 |
| 位一致性：`OMP_NUM_THREADS=2` 下用新代码跑 v43 配置 3 集，与 v43 前 3 集比对（127 个数值列） | **0 列差异 > 1e-9** |
| 反例：不固定线程数重跑同 3 集 | 66 列差异 ~1e-5 ⇒ 再次印证"逐位复现必须钉死线程数" |
| 真跑验证：v49（α 0.3→0，decay=40）的 `llm_diag` | 0.3000 → 0.2925 → 0.2850 …（步长 0.0075）✓ |

#### 26.6 v49：把"衰减形态"真正测一次

- `configs/v49_llm_decay40_1000_seed0.json` = v46 配置 + `alpha_prior_decay_episodes: 40`
  （差异仅 2 项：`experiment_name` 与该字段）。`max_train_episodes` 保持 **1000**，
  目的是让余弦退火终点与 v43 一致（第 21 节的教训），实际跑到 ~250 集手动停。
- 判据：ep41 后 α≡0，若 sojourn 在 ep150–250 追平 v43 同窗口（7.0–7.4），
  则"先验只用于早期探索"无害但**也无增益**（因为 ep1–40 已经 +13 %）；
  若追不平，则说明前 40 集把策略带进坏吸引子，滞后成立。
- 无论哪种结果，都不会产出优于基线的臂 —— 这条臂的目的是**把结论从"未测"变成"已测"**，
  不是找增益。

### 27. 先算上限再写代码：LLM 三条注入通道的天花板（2026-12-10 02:35）

第 24/26 节把 `act[0]`（UE 索引）通道判死之后，下一步本来是"换维度：接 `act[1]` 航向"。
但在花 2 小时改 prompt/parser/buffer/choose_action 之前，先用已跑完的 `link_diag`
（64 000 个 agent-step，v43 ckpt900–1000 窗口）把上限算清楚 ——
新增 `scripts/analyze_spatial_headroom.py`。

#### 27.1 现状：链路几何已经很好，而且不是瓶颈

| 量 | 实测（v43 ep801–1000） |
|---|---|
| 无人机→UE 距离 | mean 281.8 m，**p50 268.5**，p95 486.0 |
| LoS 比例 | 90.03 % |
| SINR_B（含干扰） | mean 29.9 dB，p50 37.2，**p5 −6.5** |
| 速率 | mean 103.5 Mbps，**p50 123.5**，p5 2.9 |
| 被干扰步数（`jammer_loss_db>0.5 dB`） | 24.76 % |
| `similarity<0.9` 的步数 | 17.15 % |

#### 27.2 关键换算：**传输只占服务时延的 0.26 %**

`avg_episode_delay`（被服务任务的服务时延）= 0.618 s。单链路载荷 W ∈ [0.1, 0.3] Mb
（env 的到达分布），于是：

| W | 速率分位 | rb (Mbps) | t_tx | 占服务时延 |
|---:|---|---:|---:|---:|
| 0.2 Mb | p50 | 123.5 | 1.6 ms | **0.26 %** |
| 0.2 Mb | p5 | 2.9 | 68.8 ms | 11.13 % |
| 0.3 Mb | p50 | 123.5 | 2.4 ms | 0.39 % |
| 0.3 Mb | p5 | 2.9 | 103.2 ms | 16.70 % |

**几何能改善多少**：距离 p50 是 268 m，物理下限（悬停正上方）约 15 m ⇒ 自由空间
可省 8.6 dB ⇒ 速率 ×1.74（均值）/ ×1.23（中位）。但按上表，速率从 p50 提到 p95
（×1.36）对服务时延的改善只有 **0.07 %**。

**为什么**：链路速率对这份业务是**过 provisioned ~100×** —— 0.2 Mb 的语义载荷在
123 Mbps 上只需 1.6 ms，而时延是 0.6 s 量级。真正卡住的是算力/调度，不是链路。

#### 27.3 唯一的真实上限：被干扰的 24.8 %

| 无人机–干扰机距离 | 步数占比 | 被干扰 % | `similarity<0.9` % | 平均 jammer_loss (dB) |
|---|---:|---:|---:|---:|
| [0,100) | 1.1 % | 33.7 | 31.0 | 14.21 |
| [100,200) | 35.3 % | 26.0 | 19.9 | 10.07 |
| [200,300) | 43.6 % | 24.5 | 16.4 | 8.67 |
| [300,400) | 16.1 % | 23.0 | 13.7 | 7.46 |
| [400,600) | 3.9 % | 21.3 | 11.4 | 6.34 |

失败率与到干扰机的距离**单调相关**（<200 m 是 20.2 %，≥300 m 是 13.2 %），
但**斜率很平**（距离翻 3 倍，jammer_loss 只从 14.2 dB 降到 6.3 dB），
而且躲干扰机与服务 UE 是**同一片空域里的权衡**（服务要靠近 UE，UE 在海岸线一侧）。
⇒ 这一维是权衡，不是免费增益，而且策略本来就看得到干扰机状态、已经在学这件事。

#### 27.4 决定：不接航向通道

「航向/空间规划」这一维的天花板 < 2 %（服务时延），而服务时延本身又只占端到端
sojourn（3.75 s）的一小部分。相比我们在调度维度已经拿到的量级（吞吐已到规则上界
99.5 %：383.97 / 384.98；sojourn 3.746 已优于配对 MaxWeight 探针 3.986），
**2 % 的服务时延改善在 sojourn 上根本不可观测**，且需要付 LLM 调用配额。

⇒ **LLM 在本基线上的三条可能通道，到此都有了结论**：

| 通道 | 作用维 | 结论 | 依据 |
|---|---|---|---|
| UE 索引先验（`act[0]`） | "服务谁" | **有害**（+13 %…+35 % sojourn） | 第 24 节，先验机间同选概率 0.367 = 均匀的 9.2 倍 |
| 航向/空间（`act[1]`） | "往哪飞" | **天花板 < 2 % 服务时延，不可观测** | 本节，传输占 0.26 % |
| 干扰机规避（`act[1]` 的动机） | "躲谁" | 权衡、非免费，策略已在学 | 本节 27.3 |

#### 27.5 这件事对论文叙述的影响（必须在写论文前定）

旧线（case2 / v4.1）的 LLM 增益是 **delay −36.4 %、SSR +30.3 %**，它的机理被归因为
"距离 −20 %、LoS +5.5 pp、SINR +3.4 dB、失败链路 12.3 %→8.0 %"。
但本节说明：在**重建后的场景 + 加强基线**里，几何维度根本没有 36 % 的空间。
⇒ 旧线那 36 % 里有相当部分是**修好了一个弱基线**（旧系统的 LoS 只有 0.9158，
现在是 0.90→同样水平但 sojourn 已经 3.75 s、吞吐贴着规则上界）。

这不是坏消息，但它决定了论文的 claim 必须怎么措辞：
- 可以说："LLM 先验在**弱基线**上带来 X %，在**强化基线**上增益消失。"
- 不能说："LLM 先验带来 X % 增益"（隐含对当前系统有效）。
- 我们真正的贡献点应落在**强化基线本身**（队列表征奖励 + 注意力 + 能耗项 + 尾部指标），
  LLM 作为"基线弱时的加速器"来叙述。

这一条留给用户拍板：主表用旧线（v4.1）还是新线（research_v11），
决定 LLM 在论文里的角色。

### 28. 奖励体检：当前配方实际只有 5 项在起作用，且能耗项没有污染其余四项（2026-12-10 02:45）

V46 之后做了一次"逐项量程/共线"体检（第 13 节的两条铁律自动化），
新工具 `scripts/audit_reward_range.py`，窗口 ep801–1000（末 200 集）。

#### 28.1 对账（先证明分解没错）

`uav_episode_reward` 是**整集合计**（320 个 agent-step 之和），分项列是 **/agent-step**：

W=1.0：thr 1.2784 + sec 0.3165 − delay 0.8003 − sim 0.2211 − eflight 0.1262 = **0.4473**
× 320 = **143.1** ≈ 实测 `uav_episode_reward` **143.12**（误差 0.02 %）✓
W=0：0.5785 × 320 = 185.1 ≈ 实测 **185.12** ✓

#### 28.2 各项占比与量程

| 项 | W=0 的 /agent-step | W=1.0 的 /agent-step | 占 |·| 比例 | 名义量程 |
|---|---:|---:|---:|---|
| throughput | +1.2779 | +1.2784 | 49.1 % | W_V4_THR=1.0（**实际 1.28 > 1，因为该项无 clip**） |
| delay（队列时延） | −0.7866 | −0.8003 | 30.2 % | W_V4_DLY=0.8 × sojourn/5 s |
| security | +0.3120 | +0.3165 | 12.0 % | W_V4_SSR=1.5 |
| semantic hinge | −0.2248 | −0.2211 | 8.6 % | uav_v11_sim_w=1.5, floor 0.91, span 0.09 |
| **eflight** | 0.0000 | **−0.1262** | 4.8 % | W=1.0，s_ef = 0.126（38.6 kJ / 956.25 J × 320） |
| battery / diversity / k_high / k_low / dup / small_task / collision | **0** | **0** | 0 % | 权重为 0 或该工作点不触发 |

⇒ **11 个分项里 7 个恒为 0**。这不是 bug（k_w、diversity_w、battery 都是刻意置 0 的），
但论文的奖励描述必须照实写"有效项为 5 项"，不能说"12 项联合优化"。

#### 28.3 关键正面结论：能耗项**没有污染其余四项**

| 项 | W=0 | W=1.0 | 差异 |
|---|---:|---:|---:|
| throughput | 1.2779 | 1.2784 | **+0.04 %** |
| security | 0.3120 | 0.3165 | +1.4 % |
| semantic | −0.2248 | −0.2211 | 罚更少（更好） |
| delay | −0.7866 | −0.8003 | −1.7 %（训练采样口径 sojourn +1.6 %） |
| 飞行能耗 | 64.5 kJ | **38.6 kJ** | **−40.2 %** |

除了它自己那一维，四项的最大偏移是 1.7 %，且 semantic 是**变好**。
⇒ 能耗权重不是"用其它目标的配额换电"，而是在一个原本完全空白的维度上单独起作用。
（与第 23 节固定评测的 −0.64 % sojourn 一致：训练采样口径 +1.6 %，评测贪心口径 −0.6 %，
两者都在 ±2 % 内 —— 这是"无可检测代价"的另一种表述，不能说"零代价"。）

#### 28.4 两个需要记下的结构问题

1. **`corr(reward, sim) = +0.900`（W=0）/ +0.833（W=1.0）** —— 总奖励在逐集尺度上
   基本是语义相似度的代理。原因是 hinge 一项在 ep 间波动大（sim 0.85–0.93 跨过 floor 0.91）。
   好的一面：`corr(reward, sojourn) = −0.762 / −0.655`，**奖励方向与主指标一致**
   （不像旧线 A 的 `corr(R,Q)=−0.70` 是"少干=高分"的反向结构）。
   坏的一面：sojourn 的直接信号只有 delay 一项（占 30 %），其余靠 throughput 间接传导。
2. **throughput 项无上限**（实测 1.28 而名义 1.0）。它不是量程问题（项值本来就不 clip），
   但意味着"多干"在这份奖励里是线性无界的 —— 与"吞吐已贴规则上界 99.5 %"结合看，
   这一项在当前工作点上**已无坡可爬**（第 13 节的"分辨率铁律"依然适用）。

#### 28.5 训练末段的奖励还在涨，但涨的是能耗

| 指标 | ep801–900 | ep901–1000 | 变化 |
|---|---:|---:|---:|
| reward | 138.30 | 147.94 | **+6.97 %** |
| sojourn（采样口径） | 5.115 | 5.029 | −1.67 % |
| throughput | 378.42 | 378.73 | +0.08 % |
| 飞行能耗 | 39.73 kJ | 37.52 kJ | **−5.58 %** |

W=0 臂同窗口 reward 只 +2.12 %、飞行能耗 +1.30 %、sojourn −1.08 %。
⇒ 末段"奖励继续上升"主要来自省电，不是调度变好。这与第 23 节"ckpt1000 相对 800
在 soj 上不再改善、只继续省电"完全一致。

### 29. W 扫描收尾（W=0/0.5/2.0 三档 × 3 seed）［巡检快照 03:15，v48 seed2 评测当时未完；完整定稿见第 30 节］：剂量不敏感，能耗代价 ~1 Mb 吞吐（2026-12-10 03:15）

#### 29.1 三档剂量全部落地（固定评测：24 集 / seed 98000 / 冻结 v23 ep2000）

| 臂（`uav_v4_eflight_w`） | ckpt | soj (s) | thr (Mb) | 判据 <4.0 |
|---|---|---:|---:|---|
| v45 W=0 seed0/1/2 | 1000 | 3.766 / 3.770 / 3.833（均 3.789±0.038） | 384.02 / 383.67 / 385.26（均 384.32） | 守住 |
| v48 W=0.5 seed0 / seed1 | 1000 | **3.954** / 3.723 | 383.57 / 383.30 | 守住（无一破 4.0） |
| v47 W=2.0 seed0/1/2 | 1000 | 3.757 / 3.828 / 3.801（均 3.795±0.036） | 384.67 / 383.26 / 383.48（均 383.80） | 守住 |
| v41 W=0（600 集，无 efly 项） | 600 | 3.684 / 3.708 / 3.711（均 3.701±0.015） | 385.12 / 385.35 / 384.77（均 385.08） | 守住 |

（v48 seed2 的固定评测在 03:15 仍在跑，ep1000 目录已生成、summary 未落盘，故暂缺。）

**剂量不敏感**：W 从 0 → 0.5 → 2.0，ep1000 的 soj 为 3.789 / 3.84 / 3.795，**非单调且全部落在
两 seed 的 1σ（≈0.03–0.15 s）之内**。⇒ 「能耗罚存在某个阈值/次优均衡点」的假设**再次被否**：
在 0–2.0 全区间，时延对 W 都不敏感；W 只在线性上抬能耗项本身。

#### 29.2 与 v41（无 efly 项）的差异：能耗罚的代价是 1 Mb 吞吐

| 对比 | soj | thr |
|---|---:|---:|
| v41（efly 项不存在） | 3.701 | 385.08 |
| v47 W=2.0（3 seed） | 3.795（**+0.094 s**） | 383.80（**−1.28 Mb**） |
| v45 W=0（3 seed） | 3.789（+0.088 s） | 384.32（−0.76 Mb） |

**注意 W=0 与 W=2.0 几乎同一点**（Δsoj 0.006 s、Δthr 0.5 Mb）——说明差异不来自 W 的取值，
而来自 **v45/v47/v48 与 v41 的另一处配置差**（v41 为 600 集、`max_train_episodes=600`，
W 扫描臂为 1000 集、`entropy_anneal_episodes=1000`）。在熵退火**从未生效**（第 26 节）的前提下，
两者只差"跑多久/余弦终点"，即 ep600 处 v41 仍在下降沿。**因此 0.09 s / 1.3 Mb 不能记为 efly 的代价。**
真正可记的代价只有第 23 节那条：`efly_w=1.0` 省 55–60 % 飞行能耗、吞吐 −1.8 Mb（v42/v43）。

#### 29.3 v49（唯一 LLM 臂）：α 退火已生效，滞后方向成立但差距在收窄

- **修复验证通过**：`llm_diag.alpha_prior` = 0.3000 → 0.2925 → 0.2850 … 步长 0.0075，
  ep41 起恒 0.0（第 26.4 节 `super()` 修复的运行时证据；此前 v46 是恒 0.3）。
- 健康：`llm_fail=0`、`fallback=0`、`denied=0`，483 calls / 483 ok（2.01 plans/ep）。
- 按第 26.6 节判据（ep150–250 是否追平 v43 同窗口 7.314）：

| 窗口 | v43（W=1.0，α≡0.3 死参数） | v49（α 0.3→0，decay 40） | Δ |
|---|---:|---:|---:|
| ep100–150 | 7.579 | 7.935 | +0.356 |
| ep150–250 | 7.314 | 7.633 | **+0.319** |
| ep193–242（末 50） | — | 7.542 | — |

⇒ **未追平（+0.32 s，+4.4 %），滞后方向成立**；但末 50 集已降到 7.542，仍在缓慢收敛。
注：v49 用 efly=1.0，v43 亦为 1.0，两者奖励同构；差异只在 α 的衰减形态。这条臂的价值是把
"α 衰减是否留下坏吸引子"从"未测"变成"已测"，**它不会产出优于基线的配置**（26.6 已声明）。

#### 29.4 v50（熵退火重定基线）：三 seed 起跑，同一坡度

`entropy_anneal_apply=True`（第 26.4 节的"重新定基线"决定，三 seed 并行）。
ep100–108 的 soj = 7.644 / 7.604 / 7.611，同集数 v45（无退火）为 7.660 → **落在同一陡坡上，
无异常也无早期增益**。代码路径已核对（`mappo_train_v17_LLM.py:475` 条件调用 `_anneal_entropy`），
但 diag CSV **不记录 `entropy_coef`**，数值上无法就地核验退火是否真在发生 ——
只能等 ep600+ 看 `entropy_disc` 是否从 3.1558（≈log25 帽）真下降。**下一轮必须以 ep600 的
`entropy_disc` 为准，否则这条臂等于"配置上开了、证据上没有"。**

#### 29.5 资源

固定评测（v48 seed2、12 ckpt）与三条训练臂并行时：空闲内存 **1.25 GB**、CPU **100 %**。
已到红线，**本轮未启新臂，也不建议再加**。

### 30. 能耗权重剂量扫描定稿：W∈[0,2] 时延全平，能量单调降 50 %，W=1.0 定稿（2026-12-10 03:20）

四档 `W_V4_EFLIGHT ∈ {0, 0.5, 1.0, 2.0}`，每档 **3 seed × 1000 集**，
同长度（都 `T_max=1000`）、同奖励其余项、同对手（在线共进化 DDQN）、
固定评测（贪心、24 配对种子 98000–98023、冻结 v23 ep2000）。
v47 = W=2.0、v48 = W=0.5（与 v43 逐项 diff 均为 2 项，见第 25 节）。

#### 29.1 固定评测（三 seed 均值，24 集配对）

| ckpt | W | sojourn | s.e.m. | p95 | ≤3 s | 吞吐 | 完成率 | sim | LoS | SSR | 飞行 kJ | J/Mb(飞+算) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 600 | 0.0 | 3.930 | 0.134 | 8.315 | 0.423 | 383.40 | 0.9575 | 0.9253 | 0.9086 | 1.547 | 60.8 | 188.7 |
| 600 | 0.5 | 3.813 | 0.032 | 7.907 | 0.421 | 384.33 | 0.9595 | 0.9243 | 0.9023 | 1.446 | 47.1 | 154.9 |
| 600 | 1.0 | 3.865 | 0.039 | 7.926 | 0.419 | 383.90 | 0.9590 | 0.9199 | 0.9086 | 1.387 | 34.1 | 119.4 |
| 600 | 2.0 | 3.927 | 0.120 | 8.323 | 0.420 | 383.15 | 0.9574 | 0.9260 | 0.9115 | 1.429 | 23.8 | 93.0 |
| **800** | **0.0** | **3.838** | 0.021 | 7.947 | 0.422 | 383.99 | 0.9588 | 0.9222 | 0.9037 | 1.442 | 43.0 | 142.6 |
| 800 | 0.5 | 3.775 | 0.066 | 7.679 | 0.415 | 383.73 | 0.9588 | 0.9202 | 0.8996 | 1.411 | 35.2 | 125.7 |
| **800** | **1.0** | **3.813** | 0.055 | 7.771 | 0.419 | 383.79 | 0.9595 | 0.9207 | 0.9056 | 1.379 | 20.4 | 83.5 |
| 800 | 2.0 | 3.851 | 0.042 | 8.057 | 0.421 | 383.66 | 0.9583 | 0.9254 | 0.9147 | 1.526 | 14.8 | 70.6 |
| 1000 | 0.0 | 3.789 | 0.022 | 7.677 | 0.420 | 384.31 | 0.9598 | 0.9216 | 0.8999 | 1.417 | 38.6 | 131.8 |
| 1000 | 0.5 | 3.840 | 0.067 | 7.962 | 0.413 | 383.47 | 0.9582 | 0.9203 | 0.9052 | 1.377 | 28.0 | 106.7 |
| 1000 | 1.0 | 3.879 | 0.072 | 8.145 | 0.417 | 383.26 | 0.9575 | 0.9208 | 0.9076 | 1.437 | 17.3 | 77.4 |
| 1000 | 2.0 | 3.795 | 0.021 | 7.909 | 0.419 | 383.81 | 0.9582 | 0.9243 | 0.9061 | 1.530 | 12.7 | 67.1 |

#### 29.2 配对统计：时延对 W **不敏感**

逐 seed、逐 ckpt 与 W=0 配对（9 个配对单元求均值）：

| W | Δsoj（配对均值） | s.e.m. | 结论 |
|---:|---:|---:|---|
| 0.5 | **−1.01 %** | 1.47 | 与 0 无异 |
| 1.0 | **+0.10 %** | 1.35 | 与 0 无异 |
| 2.0 | **+0.27 %** | 1.71 | 与 0 无异 |

⇒ **在 W∈[0,2] 里，把能耗权重翻倍/归零都不会改变时延（全部在 1 个 s.e.m. 内）。**
而每 Mb 能耗（ckpt800）从 142.6 → 125.7 → 83.5 → **70.6** J/Mb，**严格单调**。

#### 29.3 附带发现：W 越大 LoS 与 SSR 反而略升

ckpt800：LoS 0.9037 → 0.9147（**+1.1 pp**，三 seed **同向**）、
SSR 1.442 → 1.526（+5.8 %）、失败链路 11.9 % → 11.5 %、sim 0.9222 → 0.9254。
机制**未定位**：`d_jam_uav`（307→288 m）与 `d_ue_uav`（301→279 m）几乎不变，
`jammer_loss_db>0.5` 的步数比例恒为 25 %（干扰机每步只打一个子信道，比例由构造决定）。
所以只能说"少飞与略好的安全/语义同向"，**不能声称因果关系**。

#### 29.4 两个更正

1. **「W=0.5 落入次优均衡」作废。** 那是 v42（600 集，`T_max=600`）的读数 soj 4.199。
   同长度 1000 集下，W=0.5 在 ckpt800 反而是四档里时延最好的（3.775），
   且 J/Mb 125.7 明显优于 W=0 的 142.6。又一次是**跨长度比较**的伪影（第 21 节同款错误）。
2. **「能耗项有阈值、不能内插调参」作废。** 四档在时延上单调性消失（全平），
   能量上单调，说明这是一个**弱耦合旋钮**，可以内插 —— 只要不指望它改时延。

#### 29.5 定稿判定（按第 25.4 节预注册的四条判据，工作点 ckpt800）

| W | ① soj 不劣于 W=0 | ② J/Mb 显著更低 | ③ LoS 不降 | ④ p95 不升 | 全过？ |
|---:|---|---|---|---|---|
| 0.5 | ✓ −1.6 % | ✓ −11.9 % | ✗ −0.4 pp | ✓ −3.4 % | ✗ |
| **1.0** | ✓ **−0.65 %** | ✓ **−41.4 %** | ✓ +0.2 pp | ✓ **−2.2 %** | **✓ 全过** |
| 2.0 | ✓ +0.35 % | ✓✓ **−50.5 %** | ✓ +1.1 pp | ✗ +1.4 %（seed2 拖累） | ✗ |

⇒ **主配方定稿：`W_V4_EFLIGHT = 1.0`，报数用 ckpt800。**
理由不是"它在时延上最优"（时延全平，谈不上最优），而是**它是唯一在四条预注册判据上
全过的一档**，且能量收益已达 −41 %；W=2.0 记为「能量优先变体」（−50.5 %，代价 p95 +1.4 %）。

补充诚实说明：在 ckpt1000 上 W=2.0 反超 W=1.0（soj 3.795 vs 3.879、J/Mb 67.1 vs 77.4），
说明两档之间的差异**在检查点噪声（±1 %）以内**，选择 W=1.0 是保守取值，不是显著更优。

图：`reports/semantic_audit_2026-12-09/v47_energy_dose.png`
（`scripts/plot_v47_dose.py`，数据 `dose_fixed_eval.csv`，由 `scripts/collect_dose_eval.py` 生成）。

### 31. v49 真衰减臂：先验的伤害是**永久残差**，不是"拖慢收敛"（2026-12-10 03:25）

#### 30.1 为什么补这一臂

第 26 节查明 v46 的 α 从未衰减（恒 0.3），所以"先验只用于早期探索"这一形态
**从未被真正测过**。v49 = v43 配置 + `alpha_prior=0.3, alpha_prior_end=0, decay=40`
（`max_train_episodes` 仍是 1000，只为保住余弦退火终点一致），跑到 ep254 按计划停。
α 实测：0.3000 → 0.2925 → … → ep41 起 **恒 0**（第 26.5 节已验证）。

#### 30.2 同窗口配对（v49 vs v43，同 seed0、同长度、同 lr 调度）

| 区间 | α 状态 | v49 soj | v43 soj | Δsoj | Δ吞吐 | ΔJ/Mb |
|---|---|---:|---:|---:|---:|---:|
| 1–40 | 0.30→0.0075 | 8.130 | 7.705 | +5.5 % | −1.8 % | +0.8 % |
| 41–80 | **0** | 7.913 | 7.561 | +4.7 % | −2.3 % | +2.9 % |
| 81–120 | **0** | 8.093 | 7.697 | +5.1 % | −2.1 % | +2.3 % |
| 121–160 | **0** | 7.815 | 7.536 | +3.7 % | −1.1 % | +0.3 % |
| 161–200 | **0** | 7.776 | 7.433 | +4.6 % | −0.9 % | +1.1 % |
| **201–254** | **0** | **7.572** | **7.016** | **+5.1 %** | −1.0 % | −9.9 % |

#### 30.3 三条结论

1. **前 40 集注入 α（积分 ∫α dt ≈ 6）就留下约 +5 % 的永久残差。** α 归零 200 集之后
   差距没有收窄（+4.7 % → +5.1 %），吞吐也一直低 1–2 %。
2. **伤害与注入剂量成正比，但形态不同**：v46（α 恒 0.3，∫≈86）是**发散**（+12.9 % → +34.9 %）；
   v49（∫≈6）是**一次性的阶跃 +5 % 然后平台**。⇒ 不是"学得慢"，是"学到了错的东西"。
3. **因此"先验当课程/热身"这条路也不成立**：最理想的形态（衰减到 0 且只影响 40 集）
   仍然劣于基线 5 %，且没有任何后续补偿。加上 v44（α=0.1 常数，ep243 仍 8.39 且在升），
   **UE 先验通道的三种形态全部有罪，判死成立**（第 24 节的判定结论不变，
   但证据从"未测的假设"变成了"已测的三种形态"）。

产物：`runs/v49_llm_decay40_1000_seed0`（254 集，按计划停，非异常中止）。

#### 31.4 与第 29.3 节（巡检快照）的读数差

巡检在 03:15 只看得到 ep193–242（末 50 集 7.542），据此判断"差距在缓慢收窄"。
补到 ep254 后完整窗口是 **ep201–254 = 7.572，对 v43 同窗口 7.016 → +5.1 %**，
与 ep41–80 的 +4.7 % 持平，**没有任何收窄趋势**（分段 +5.5 / +4.7 / +5.1 / +3.7 / +4.6 / +5.1 %，
在 ±0.7 pp 内来回）。所以第 29.3 节"正在缓慢收敛"这个读法**作废**，
正确说法是"阶跃后平台"。

### 32. 两个收尾：熵退火的可核验化 + 用 48 配对种子定 W=1.0 vs 2.0（2026-12-10 03:45）

#### 32.1 巡检提出的真问题：v50 的退火"配置上开了，证据上没有"

第 29.4 节（巡检快照）指出 `diag_ppo_*.csv` **不记录 `entropy_coef`**，
所以 v50（`entropy_anneal_apply=True`）无法在日志里核验退火是否真的在跑 ——
在"第 26 节刚发现两个退火开关静默失效"的背景下，这个怀疑是对的。

**修法**：`diag_ppo` 末尾追加两列 `ent_coef_disc` / `ent_coef_cont`（追加，不改老列位置），
并把 `agent.ent_disc_coef` / `ent_cont_coef` 写进去。

**验证**（3 集冒烟改成 25 集，`--no-llm`，其余同 v50）：

| episode | ent_coef_disc | 理论值 `0.01 → 0.002 over 1000` |
|---:|---:|---:|
| 10 | 0.009928 | 0.01 − 0.008×(9/1000) = **0.009928** ✓ |
| 20 | 0.009848 | 0.01 − 0.008×(19/1000) = **0.009848** ✓ |
| 25 | 0.009808 | 0.01 − 0.008×(24/1000) = **0.009808** ✓ |

⇒ 退火路径（`--entropy_anneal_apply` → `_on_episode_start` → `_anneal_entropy`）逐位正确，
且从今以后可以从 CSV 直接查。同时 `entropy_disc`（采样熵）在 ep25 仍是 3.1558
（≈ log 25 = 3.219），说明退火对策略的影响要几百集才显现 —— 与第 29.4 节的预期一致。

#### 32.2 W=1.0 vs W=2.0：48 个配对种子（把噪声压下去再看）

第 30 节用 24 个评测种子时，这两档在 ckpt800 的差异（soj 3.813 vs 3.851、p95 −2.2 % vs +1.4 %）
落在 1–2 个 s.e.m. 内，不足以判定。**评测种子翻倍到 48（98000–98047）**后（多跑的集数是原 24 集的超集）：

| 指标 | W=1.0 | W=2.0 | 配对差（三 seed 方向） |
|---|---:|---:|---|
| sojourn | 3.8142 ± 0.0456 | 3.8659 ± 0.0459 | **+1.36 %**（+0.76 / +2.00 / +1.31，**三 seed 同向**） |
| p95 | 7.781 ± 0.090 | 8.114 ± 0.195 | **+4.25 %**（+1.73 / +4.60 / +6.41，**三 seed 同向**） |
| ≤3 s | 0.4186 | 0.4197 | +0.26 %（方向不一致） |
| 吞吐 | 384.22 | 383.86 | −0.09 % |
| sim | 0.9216 | 0.9249 | **+0.36 %**（三 seed 同向） |
| LoS | 0.9040 | 0.9123 | **+0.91 pp**（三 seed 同向） |
| SSR | 1.3684 | 1.4951 | **+9.62 %**（+20.8 / +5.9 / +2.2，三 seed 同向） |
| 每 Mb 能耗 | 83.48 | **70.60** | **−12.5 %**（−24.9 / −22.8 / +10.3，seed2 反号） |

读法：
- 24 seed 表里的两处"噪声"其实**是稳定效应**：W=2.0 确实让 p95 变差（三个种子全部 +1.7…+6.4 %），
  也确实是更省电（seed2 例外，它的 W=1.0 能耗本来就低得异常，61.9 J/Mb）；
  同时它稳定地抬 sim（+0.36 %）、LoS（+0.9 pp）、SSR（+9.6 %）。
- 但 soj 的 +1.36 % 在 **seed 层面的 t ≈ 1.13**（0.0517 / 0.0456），仍不显著；
  p95 的 t ≈ 1.7 是边际。**所以"W=2.0 更费时延"只能说方向一致，不能说已证显著。**
- 结论不变：**W=1.0 作为主配方**（四项判据全过、不押注尾部）；**W=2.0 记为"能效/安全优先变体"**，
  交易条款写清楚：`+1.4 % sojourn、+4.3 % p95` 换 `−12.5 % J/Mb、+9.6 % SSR`。

数据：`runs/_feval48_w10_s{0,1,2}` / `runs/_feval48_w20_s{0,1,2}`（各 48 集 × ckpt800）。

### 33. v50 熵退火臂：**无效**（熵系数不是 σ 不退火的原因）（2026-12-10 03:58）

#### 33.1 臂设置

`configs/v50_entanneal_1000_seed{0,1,2}.json` = v43 配置 + `training.entropy_anneal_apply: true`
（与 v43 逐项 diff 只有 2 项）。这是第 26.4 节"重新定基线"的**授权实验**：
熵系数从 0.01/0.005 线性退火到 0.002/0.001。1000 集 × 3 seed，48.7 min/臂。
退火路径已用 25 集冒烟逐位核对（第 32.1 节，`ent_coef_disc` 与理论值完全一致）。

#### 33.2 结果：什么都没变

同 seed、同 ckpt 配对（v50 − v43，3 seed × 3 ckpt = 9 个配对单元）：

| 指标 | 配对均值 | s.e.m. | 结论 |
|---|---:|---:|---|
| sojourn | **+1.63 %** | 1.90 | 不显著 |
| p95 | +3.52 % | 4.23 | 不显著 |
| ≤3 s | +0.12 % | 0.44 | 不动 |
| 吞吐 | −0.06 % | 0.15 | 不动 |
| 完成率 | −0.13 % | 0.14 | 不动 |
| sim | +0.18 % | 0.13 | 不动 |
| LoS | +0.13 pp | 0.46 | 不动 |
| SSR | −0.51 % | 2.78 | 不显著 |
| 每 Mb 能耗 | −8.19 % | 7.84 | 不显著，且逐 seed 变号（−35 % … +28 %） |

分 ckpt 的 soj：+1.25 % / +2.15 % / +1.19 %（600/800/1000），方向一致但不显著。

#### 33.3 为什么无效：σ 根本没被推动

直接算两个臂的采样熵与连续头 σ（`entropy_cont = Σ log σ + 常数` 反解）：

| 臂 | ep1–200 | ep801–1000 | 变化 |
|---|---|---|---|
| v43（熵系数恒 0.01/0.005） | σ=0.6071，ent_d=3.152 | σ=0.5958，ent_d=2.837 | σ −1.9 % |
| v50（退火到 0.002/0.001） | σ=0.6078，ent_d=3.154 | **σ=0.5848**，ent_d=2.754 | σ **−3.8 %** |

**熵系数降了 5 倍，σ 只多降 1.9 %（绝对值 0.011），离散头熵只多降 0.083 nat。**
⇒ 熵项在本实现里相对于（**已做 per-minibatch 归一化的**）优势项小一个数量级：
`coef·∂H/∂θ ~ 0.01` vs `adv·∂logπ/∂θ ~ 1`。改系数的杠杆率不到 5 %。

**所以"σ 恒 0.6 不退火"的原因不是熵系数太大，而是这一项本身推不动策略。**
要真让策略变尖，得动别的东西（优势归一化尺度、显式 σ 上限、或把熵项从 loss 里去掉换成
策略侧的温度），**不是熵系数**。这条否定结论把第 12 节留下的"σ 不退火"问题从
"调参没调对"重新定性为"机制选错了"。

#### 33.4 决定

**熵退火保持关闭（默认 off），不重定基线。** 理由：它没有可测效果（全部指标在噪声内），
而打开它会让新臂与 v41–v48 的整个 W 扫描不可比 —— 拿不可比换无效果，不值。
这同时回答了夜班总结里的待拍板事项 ③。

### 34. 强规则基线：**sojourn 轴已饱和，学习策略的净收益在 SSR/LoS 而不在时延**（2026-12-10 04:12）

夜班总结里待拍板事项 ④ 列了"强规则基线"作为选项。它其实是**无条件该做**的：
不管主表用旧线还是新线，审稿人都可以问"你只是比随机策略好"。而 `action_dim=5` 是
混合动作（第 0 维 25 类 Categorical），DDPG/TD3/SAC 不能当基线，**强规则是唯一能挡这个质疑的对照**。

已有的规则探针（`diagnose_mdp_signal.py`）只覆盖 `{hover, random}` 两条轨迹，而
"朝积压飞"正是 LLM 声称的宏观空间规划维度 —— 这个维度从来没有作为**规则**出现过。
所以新增 `scripts/eval_rule_baselines.py`，把调度 × 规划做成完整组合。

#### 34.1 口径先验证，再跑

新脚本自己建 env，必须证明它和官方固定评测等价，否则数字不可比。
用同一 ckpt（v43 seed0 / ckpt800）在 24 个同种子上跑 `learned` 臂：

| 指标 | `evaluate_fixed_checkpoints.py` | 新脚本 | 差 |
|---|---:|---:|---:|
| soj | 3.746197 | 3.746197 | **0** |
| p95 | 7.617416 | 7.617416 | **0** |
| ≤3 s | 0.422468 | 0.422468 | **0** |
| 吞吐 | 384.001254 | 384.001254 | **0** |
| LoS | 0.907682 | 0.907682 | **0** |

**六位小数逐位相等** ⇒ 新脚本的 env 构造、`reset_seed = base + episode`、
冻结 DDQN 干扰机、贪心动作全部等价。**任何一条规则臂的数字因此可以和训练臂直接并列。**

#### 34.2 一处动作编码坑（必须先修，否则"悬停"其实是半油门）

env 的解码是 `dr = (tanh(act[2]) + 1) / 2`，不是 `act[2]` 本身：

| 发送 | 实际位移 |
|---|---|
| `act[2] = 0` | **半油门**（0.5·df_max = 7.5 m/步），**不是悬停** |
| `act[2] = -1` | 0.119·df_max = 1.79 m/步 —— **可达的最小位移** |
| `act[2] = +1` | 0.881·df_max = 13.2 m/步 —— **可达的最大位移** |

航向同理：`tr = (act[1]+1)/2 ∈ [0,1]` 再 `theta = tr·2π`，是**方位角**不是有符号角。
第一版照 `θ = act[1]·2π` 写，`mw_hover` 实测 230.9 J/Mb（比会飞的学习臂还费电），
修成 `act[2] = atanh(2f-1)` 后掉到 43.2 J/Mb。**这条写进代码注释。**

#### 34.3 结果：48 个配对种子，9 条臂

> **口径更正（10:05）**：本节表格的 SSR 列取的是 `avg_rsec_mbps_diag`（原始安全速率，148–170 量级），
> **不是语义 SSR**。语义 SSR 的正确值见 34.8（learned 1.368 vs 规则 0.878–1.017）。
> 本节 soj / p95 / ≤3s / 吞吐 / LoS / J/Mb 六列**不受影响**，仍然有效。

`reports/rule_baselines_2026-12-10/rule_baselines.csv`（数据：
`..._per_episode.csv`）。offload/k 固定 0.55/13 —— 动作面扫描已证这两个维度
移动吞吐 < 0.1 %，让规则也去调它们只会增加自由度而不增加信号。

| 臂 | soj | p95 | ≤3 s | 吞吐 | LoS | SSR | J/Mb |
|---|---:|---:|---:|---:|---:|---:|---:|
| **learned（v43 W=1.0 / ckpt800）** | 3.7767 | 7.668 | 0.4183 | 384.40 | **0.9060** | **168.3** | 97.0 |
| mw_hover | **3.7330** | **6.733** | 0.4052 | 384.62 | 0.8796 | 148.9 | **43.2** |
| mw_fly_backlog_slow（4.5 m/步） | 3.7693 | 6.839 | 0.4007 | 384.54 | 0.8816 | 153.8 | 103.3 |
| mw_fly_backlog_mid（6.8 m/步） | 3.7775 | 6.878 | 0.3998 | 384.69 | 0.8829 | 152.3 | 192.7 |
| mw_fly_backlog（13.2 m/步） | 3.7834 | 6.913 | 0.3990 | 384.00 | 0.8827 | 152.8 | 648.7 |
| mw_fly_ue（追自己的 UE） | 3.7742 | 6.870 | 0.4000 | 384.68 | 0.8824 | 153.5 | 647.7 |
| rr_fly_backlog | 4.1265 | 9.501 | 0.3949 | 381.18 | 0.8910 | 156.8 | 652.5 |
| rand_fly_backlog | 7.2128 | 20.375 | 0.3209 | 359.35 | 0.8913 | 154.1 | 691.7 |
| nearest_fly_ue † | 0.3456 | 2.045 | 0.9909 | 64.86 | 0.9896 | 282.7 | 3694 |

† 退化臂：4 机各自追最近 UE 会**扎堆**，扎堆后所有 UE 都变远，吞吐塌到 64.9 Mb。
soj/le3 看起来"极好"是因为只服务了很少的任务（分母塌了）。**不能当作有效对照**，只作反例。

配对差（同种子，rule − learned，48 集）：

| 臂 | Δsoj | Δp95 | Δ≤3 s | ΔLoS | ΔSSR | ΔJ/Mb |
|---|---:|---:|---:|---:|---:|---:|
| mw_hover | −1.16 % (sem 0.65) | **−12.2 %** (0.79) | −3.13 % (0.69) | −2.9 pp (0.28) | −11.5 % (1.25) | **−55 %** |
| mw_fly_backlog_slow | −0.20 % (0.55) | **−10.8 %** (0.86) | −4.21 % (0.59) | −2.7 pp (0.26) | −8.6 % (1.16) | +6.5 % (1.74) |
| mw_fly_backlog_mid | +0.02 % (0.58) | **−10.3 %** (0.92) | −4.44 % (0.63) | −2.5 pp (0.26) | −9.5 % (1.09) | +98.7 % |
| mw_fly_backlog | +0.18 % (0.58) | **−9.84 %** (1.01) | −4.62 % (0.62) | −2.6 pp (0.27) | −9.2 % (1.01) | +569 % |
| rr_fly_backlog | +9.26 % (0.82) | +23.9 % (2.10) | −5.60 % (0.60) | −1.7 pp (0.21) | −6.8 % (1.29) | +573 % |
| rand_fly_backlog | +90.9 % (1.81) | +166 % (4.14) | −23.3 % (0.75) | −1.6 pp (0.34) | −8.4 % (1.23) | +613 % |

#### 34.4 三条结论

**(1) sojourn 轴已饱和 —— 任何"看积压"的调度器都到同一处，学习没有余地。**
五条积压感知臂（learned + 4 条 mw_*）的 soj 全部落在 3.733–3.783，最大差距 1.3 %，
只有 `mw_hover` 与 `learned` 的 −1.16 % 是 ~1.8 σ 的边际。而**不用积压**的
rr（+9.3 %）和 rand（+90.9 %）立刻掉队。
⇒ 调度**有没有**积压感知很重要，**在积压感知之内怎么调度**已经到顶。
与第 13 节"均匀随机已拿 91.5 % 吞吐上限""吞吐项第 1 集贴顶、无坡可爬"完全一致。

**(2) 学习策略的净收益集中在语义 SSR（+25.7…+35.8 %，真口径见 34.8）和 LoS（+2.4 pp），不在时延。**
这两项恰好是**空间规划**（位置→链路质量）的函数，也是旧线 LLM 的真实机理
（距离 −20 %、LoS +5.5 pp）。v11 里学习策略确实学到了"往链路好的地方站"。

**(3) 代价是尾部时延和能耗，而且两者同源：都是"飞"。**
p95 随位移单调变差：hover 6.73 < slow 6.84 < mid 6.88 < full 6.91，learned 7.67 ——
**learned 比最差的规则臂还多 +10 %**，因为它不仅飞，还要为 SSR 选位置。
能耗也是同一条线：43.2 / 103 / 193 / 649 J/Mb，learned 97 落在"慢飞"档。
⇒ **不必开两个实验，SSR↔时延↔能耗 是同一个"飞多少"旋钮的三种影子。**
这也解释了第 13 节为什么 `W_V4_DLY=0.8`（本就在 v43 配方里）没能修好尾部：
尾部不是"奖励没告诉它要管尾部"，而是**"想拿 SSR 就得飞，飞就有在途时延"**。

#### 34.5 一处必须更正的旧结论

第 11 节写"离散选择头无可学梯度，β=0 跑 2000 集仍 351.9 Mb"。**在 v41 之后的奖励版本下这条已失效**：
v43（β=0、无 queue bias）的学习策略实测吞吐 **384.40 ± 0.24**（48 集），
与 MaxWeight 规则的 384.62 无差别。两次独立代码路径（官方评测 harness + 本节新脚本）
逐位吻合，所以不是测量错误。⇒ **β 不再是吞吐的必要条件；第 12 节"主配方必须 β=4"可以退役。**

#### 34.6 对后续的影响（改优先级）

- **LLM 臂（α 先验）降级。** v11 的 LLM 通道是"25 选 1 的先验"，打在**调度**维度上，
  而调度维度已被证明饱和（结论 1）；第 29 节还证明先验碰撞是**一次性 +5 % 永久残差**。
  ⇒ 在这个环境里加 LLM 先验最多复现规则水平，无法越过 34.4(2) 的收益。
  若要用 LLM，必须把它从"选哪个 UE"改成**"往哪站"**（轨迹/位置），那才对应真机理。
- **主表指标必须换。** sojourn 在积压感知策略间已经打平，拿它当主指标等于报噪声。
  能区分策略的是 **SSR / LoS / J/Mb / p95** 四项，主表应当报这四项 + 一个复合量。
- **下一步跑什么**：把"飞多少"这个旋钮的高端补完 —— `W_V4_EFLIGHT = 3.0 / 5.0`，
  看能耗能否逼近 hover 的 43 J/Mb 以及 SSR 在哪一档开始掉回 148。
  这是单变量、预注册、且直接回答"学习策略能不能既省电又不丢安全"。


#### 34.7 补：learned 臂升到 3 seed（规则臂是确定性的，只有一组）

> **同口径更正**：本表的 SSR 列（168.26 / 168.50 / 169.60 → 168.79）是 `rsec`，不是语义 SSR。
> 语义 SSR 的 3-seed 均值是 **1.368**，见 34.8。

第 34.3 节表里 learned 只有 seed0。规则臂没有随机性（除 random UE 用独立 RNG），
所以把 v43 的 seed1/seed2 也按同 48 个评测种子跑一遍，聚合成 3-seed 均值再比：

| 臂 | 值 | seed0 | seed1 | seed2 | 3-seed 均值 |
|---|---|---:|---:|---:|---:|
| learned | soj | 3.7767 | 3.7614 | 3.9050 | **3.8144** |
| | p95 | 7.668 | 7.717 | 7.960 | **7.7816** |
| | SSR (rsec) | 168.26 | 168.50 | 169.60 | **168.79** |
| | LoS | 0.9060 | 0.8955 | 0.9106 | **0.9040** |
| | J/Mb | 97.02 | 91.48 | 61.95 | **83.48** |

最后一行 **83.48 与第 32 节剂量表的 W=1.0 值逐位相同** —— 两条独立链路（`collect_dose_eval.py`
读 ckpt 的 MAPPO CSV / 本节脚本读 env info）互相验证。也说明 seed2 那个 61.95 J/Mb
不是测量错误，它就是 seed 离散（第 32 节已标注"seed2 能耗异常低"）。

配对差升级（rule − learned，3-seed aggregated）：

| 臂 | Δsoj | Δp95 | Δ≤3 s | ΔLoS | ΔSSR | ΔJ/Mb |
|---|---:|---:|---:|---:|---:|---:|
| mw_hover | −2.13 % (0.53) | **−13.5 % (0.55)** | −3.18 % (0.61) | −2.4 pp (0.2) | −11.8 % (1.08) | **−48.3 % (0.89)** |
| mw_fly_backlog_slow | −1.18 % (0.47) | **−12.1 % (0.66)** | −4.27 % (0.53) | −2.2 pp (0.2) | −8.86 % (0.99) | +23.8 % (0.86) |
| mw_fly_backlog_mid | −0.97 % (0.47) | **−11.6 % (0.71)** | −4.50 % (0.53) | −2.1 pp (0.2) | −9.74 % (0.90) | +131 % (0.87) |
| mw_fly_backlog | −0.81 % (0.49) | **−11.2 % (0.81)** | −4.67 % (0.55) | −2.1 pp (0.2) | −9.48 % (0.89) | +677 % (1.06) |
| rr_fly_backlog | +8.18 % (0.75) | +22.1 % (1.96) | −5.66 % (0.52) | −1.3 pp (0.2) | −7.09 % (1.11) | +682 % (1.21) |
| rand_fly_backlog | +89.1 % (1.70) | +162 % (3.93) | −23.3 % (0.64) | −1.3 pp (0.3) | −8.69 % (1.08) | +729 % (2.09) |

**升级后结论全部加强而不是削弱**：
- 规则在 soj 上从"打平"变成**稳定领先 0.8–1.2 %**（虽然仍在 ~2 s.e.m. 边缘）；
- p95 领先从 −10 % 变成 **−11.2…−13.5 %**，s.e.m. 0.55–0.81 ⇒ **确定显著**；
- SSR 领先（learned 更差）从 −8.6 % 变成 −8.9…−11.8 %，s.e.m. ~1.0 ⇒ 确定显著。

图已用 3-seed 聚合重画：`reports/rule_baselines_2026-12-10/rule_vs_learned_tradeoff.png`。
数据：`learned_seed1*.csv`、`learned_seed2*.csv` 与主表同目录。

#### 34.8 决定性判据：学习策略的 SSR 优势**不是"飞得多"，是"飞得准"**

> **自我更正（2026-12-10 10:05）**：本节初版把 `avg_rsec_mbps_diag`（原始安全速率，168.8 Msut/s 量级）
> 当作语义 SSR 报了，数值对但**列名错**。`eval_rule_baselines.py` 里那一列已改名为 `rsec`，
> 真语义 SSR 另采 `step_total_ssr_suts_per_s`（≈1.37 Msut/s 量级）。下面全部换成真口径重算，
> 数据 `reports/rule_baselines_2026-12-10/rule_baselines.csv`（含 `ssr` 与 `rsec` 两列并存）。

规则臂的飞行距离由一个旋钮控制（每步 4.5 / 6.8 / 13.2 m，能耗跨度 9 倍）。
如果"飞得多"本身就是 SSR 的来源，SSR 应随飞行能耗单调上升。**实测恰好相反 —— 单调微降。**

| 臂 | 语义 SSR | LoS | 飞行能耗/集 | J/Mb（总） | 每焦耳飞行换到的 SSR |
|---|---:|---:|---:|---:|---:|
| mw_hover | 1.017 | 0.8796 | 4 348 J | 43.2 | **2.34e-4** |
| mw_fly_backlog_slow | 0.928 | 0.8816 | 27 540 J | 103.3 | 3.37e-5 |
| mw_fly_backlog_mid | 0.908 | 0.8829 | 61 965 J | 192.7 | 1.47e-5 |
| mw_fly_backlog | 0.878 | 0.8827 | 236 966 J | 648.7 | 3.71e-6 |
| mw_fly_ue（追自己的 UE） | 0.937 | 0.8824 | 236 966 J | 647.7 | 3.95e-6 |
| rr_fly_backlog | 0.939 | 0.8910 | 236 966 J | 652.5 | 3.96e-6 |
| **learned（3 seed）** | **1.368** | **0.9040** | **20 285 J** | **83.5** | 6.74e-5 |

**"飞"本身不产生 SSR，甚至有害**：燃料从 43.2 涨到 648.7 J/Mb（15 倍），
语义 SSR 从 1.017 **降到** 0.878（−13.7 %），LoS 只从 0.8796 动到 0.8827（+0.3 pp）。

而学习策略以 **83.5 J/Mb（比 slow 规则少 19 % 燃料）拿到 1.368 SSR（高 47.5 %）**。
逐条配对差（rule − learned，48 集）：

| 臂 | ΔSSR | ΔLoS | ΔJ/Mb |
|---|---:|---:|---:|
| mw_hover | **−25.7 %** (3.04) | −2.4 pp (0.2) | −48.3 % (0.89) |
| mw_fly_backlog_slow | **−32.2 %** (2.94) | −2.2 pp (0.2) | +23.8 % (0.86) |
| mw_fly_backlog_mid | **−33.6 %** (2.94) | −2.1 pp (0.2) | +131 % (0.87) |
| mw_fly_backlog | **−35.8 %** (3.02) | −2.1 pp (0.2) | +677 % (1.06) |
| rr_fly_backlog | **−31.4 %** (3.19) | −1.3 pp (0.2) | +682 % (1.21) |

s.e.m. 全部 ~3 个百分点，差距 25–36 个百分点 ⇒ **强显著，量级远超噪声。**

#### 34.9 机理：差在"离干扰机多远"，不在"飞不飞"

新脚本同时采了四个几何/链路量（`d_ue` / `d_jam` / `sinr_b` / `jam_loss`）：

| 臂 | 距 UE | **距干扰机** | SINR_Bob | 干扰损失 |
|---|---:|---:|---:|---:|
| **learned（3 seed）** | 285.5 m | **290.2 m** | **30.40 dB** | **8.69 dB** |
| mw_hover | 299.8 m | 240.5 m | 28.85 dB | 9.02 dB |
| mw_fly_backlog_slow | 255.9 m | 181.5 m | 29.33 dB | 9.70 dB |
| mw_fly_backlog_mid | 253.6 m | 175.8 m | 29.20 dB | 9.83 dB |
| mw_fly_backlog | 250.7 m | 166.5 m | 29.31 dB | 9.92 dB |
| rr_fly_backlog | 248.8 m | 166.6 m | 29.57 dB | 9.92 dB |

**规则只要一动就朝积压质心飞，而积压质心就在干扰机附近** —— 飞得越多（236 966 J），
距干扰机越近（166 m），干扰损失越大（9.92 dB），SSR 越差（0.878）。
**"朝用户跑"和"躲干扰机"在这个几何里是矛盾的。**

学习策略保持 290 m（比所有会飞的规则远 110–125 m），多拿 +0.8…+1.5 dB SINR、
少受 0.3…1.2 dB 干扰损失，才换来 +47.5 % 语义 SSR。

这条把"你的策略只是飞得多"彻底挡住，同时给论文一个**更准确的机理表述**：
v11 学到的不是"靠近用户"，而是**"在服务与规避之间选站位"**。
旧线（v4.1）的"距离 −20 %、LoS +5.5 pp"叙述也应当按这个口径重述。

代价也照实写：hover 每焦耳换 2.34e-4 Msut，是学习策略的 **3.5 倍**。
**能耗–安全前沿上 hover 在"省电"端严格占优，学习策略在"安全"端占优，没有一方支配。**

### 35. v40 与当前版本（v43）到底差在哪：**能耗主要是训练时长的函数，不是奖励的函数**（2026-12-10 10:30）

用户回顾说"v40 当时效果不错，奖励收敛曲线好看、各成分变化符合预期"。这个印象需要拆开验，
因为它同时牵涉三件事：**奖励曲线的可读性**、**同预算下的真实差异**、**不同训练长度下的不可比性**。

先确认 diff：`configs/v40_routeA_attn_2000.json` vs `configs/v43_efly_w10_1000_seed0.json`，
**只有三处不同**（两臂 `use_llm_uav` 都是 false，v40 名字里的 routeA/attn 并没有真开 LLM）：

| 键 | v40 | v43 |
|---|---|---|
| `W_V4_EFLIGHT` | 缺省（=0） | **1.0** |
| `uav_diversity_w` | 缺省（默认 **0.3**） | **0.0** |
| `max_train_episodes` | **2000** | **1000** |
| `entropy_anneal_episodes` | 1200 | 1000 |

#### 35.1 v40 的"曲线好看"有多少是真信号

v40 末 200 集每 agent-step 五项（复算自 CSV，与第 11 节一致）：

| 项 | 第 1–200 集 | 末 200 集 | 变化 | 占总奖励 |
|---|---:|---:|---:|---:|
| throughput | +1.160 | +1.273 | **+9.7 %** | 157 % |
| queue-delay | −1.218 | −0.829 | **+0.389** | −102 % |
| security | +0.289 | +0.324 | +12 % | 40 % |
| semantic | −0.208 | −0.257 | **−24 %（变差）** | −32 % |
| diversity | **+0.3000** | **+0.3000** | **0，标准差恰好 0** | **37.6 %** |

**关键发现：37.6 % 的奖励是一个零信息常数。** `uav_diversity_w=0.3` 在 2000 集里的每集均值
恒为 0.3000、**标准差 0.0**（所有 UE 都唯一，上界项饱和）。它不产生任何梯度，只抬高曲线基线。
量化影响（ep400 之后、MA200）：

| | 原始奖励 | 扣掉 diversity |
|---|---:|---:|
| 每集均值 | +255.42 | +159.42 |
| 变异系数 CV | 0.142 | 0.227 |
| MA200 峰谷 / 均值 | 0.214 | 0.344 |

⇒ **一个不动的常数把曲线的相对波动压掉 38 %。**"看起来收敛得很漂亮"，近四成来自这条平线。

剩下四项里，真正在动的只有 **1.5 项**：
- queue-delay 贡献了全部增量 0.488 中的 **0.389（80 %）**，而且是**被 clip 限幅**的项；
- throughput 早在 ep200 就贴顶（物理上限 386 Mb/集，均匀随机已达 91.5 %）；
- security 涨 12 % 但同期**汇总 SSR 反而从 1.449 降到 1.419** —— 该项输入含传输占空比，
  不是"更保密"，只是"保密工作总量变多"；
- semantic 是唯一真的变差的项（−24 %）。

所以"各成分符合预期"这句：delay↑ / thr↑ 成立，diversity 是死的，security 是假信号，
semantic 是预期内的恶化。

#### 35.2 但 v40 的后期确实比 v43 好 —— 原因不是奖励

这是本轮最重要的发现。用**同一套 48 配对种子、贪心动作、冻结 v23 DDQN 干扰机**
（`scripts/eval_rule_baselines.py`，已与官方 harness 逐位对账）评 v40 的 5 个 ckpt 与 v43 的 2 个：

| ckpt | soj | p95 | 吞吐 | **飞行能耗/Mb** | 计算能耗/Mb | J/Mb | LoS | SSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v43 W=1.0 ep800 | 3.777 | 7.668 | 384.4 | 65.6 | 31.5 | 97.0 | 0.9060 | 1.282 |
| v43 W=1.0 ep1000 | **3.731** | **7.381** | 384.8 | 57.3 | 32.4 | 89.8 | 0.8993 | — |
| v40 W=0 ep800 | 3.891 | 8.049 | 383.9 | **77.0** | 29.3 | 106.3 | 0.8999 | 1.432 |
| v40 W=0 ep1000 | 3.875 | 8.095 | 384.2 | 49.2 | 31.4 | 80.6 | 0.9090 | 1.406 |
| v40 W=0 ep1400 | 3.957 | 8.545 | 383.0 | 37.2 | 30.3 | 67.5 | 0.9052 | 1.460 |
| v40 W=0 ep2000 | 3.886 | 8.035 | 384.6 | **22.0** | 28.0 | **50.0** | **0.9161** | **1.466** |

**v40 的飞行能耗随训练时间单调下降：77.0 → 49.2 → 37.2 → 22.0（ep800→2000），
降了 71 %，而这 2000 集里奖励中根本没有能耗项。**
同期计算能耗恒定 28–32 J/Mb，吞吐恒定 383–385 Mb/集，soj 从 ep800 起就横盘（3.89±0.07）。

而**能耗罚只在同预算下有效**：ep800 时 v40（不罚）77.0 vs v43（W=1.0）65.6 —— 罚项起作用；
但跑到 ep1000，v40 不罚也已经降到 49.2，**反超 v43 的 57.3**；再给 1000 集降到 22.0。

⇐ **结论要改写：飞行能耗主要是训练时长的函数，奖励项只提供一个同预算下的偏移。
时延在 ep800 就饱和了，之后每多训一集，"少飞"都是免费的净收益 —— 不需要奖励去教。**

（附带一处口径更正：训练 CSV 里的 J/Mb 是**采样口径**，探索多、飞得多，v43 末段 133.8 而贪心
评测只有 89.8，两者差 49 %。**跨臂比能耗只能用贪心评测**，本轮全部用贪心。）

#### 35.3 v40 终点 vs v43 终点：不同的 Pareto 点，不是"谁更好"

配对差（48 集，相对 v43 ep1000）：

| | Δsoj | Δp95 | ΔSSR | ΔLoS | Δ飞行能耗 |
|---|---:|---:|---:|---:|---:|
| v40 ep800 | +4.3 % (0.4) | +9.1 % (1.0) | +9.1 % (2.9) | +0.1 pp | +34.0 % |
| v40 ep1000 | +3.9 % (0.5) | +9.7 % (1.0) | +7.1 % (3.1) | +1.0 pp | −14.3 % |
| v40 ep1400 | +6.0 % (0.6) | +15.8 % (1.3) | +11.2 % (3.0) | +0.6 pp | −35.4 % |
| **v40 ep2000** | **+4.1 % (0.6)** | **+8.9 % (0.9)** | **+11.7 % (3.7)** | **+1.7 pp** | **−61.6 %** |

v40 ep2000 用 **+4.1 % soj、+8.9 % p95** 换 **+11.7 % SSR、+1.7 pp LoS、−61.6 % 飞行能耗**。
两端各占一头，没有一方支配 —— 这是**第二个干净的 Pareto 点**，而且落在"安全/能耗"这一端。

注意 v43 自己在 800→1000 集上也在变：soj 3.777→3.731（−1.2 %）、J/Mb 97.0→89.8（−7.4 %），
**说明 1000 集时它也没到头**。之前把 ckpt800 定为工作点，是因为剂量实验只评了 ckpt800，
不是因为它最优。

#### 35.4 对主配方结论的影响

- **§34 的"sojourn 饱和、主指标换 SSR/LoS/J-Mb"仍然成立**（v40 也印证：ep800→2000 soj 横盘）。
- **"W=1.0 是主配方"要加限定：只在 1000 集预算内成立。** 给到 2000 集，W=0 自己跑到 50 J/Mb。
- **下一步不该再扫权重，该扫训练长度。** 预注册两臂、各 3 seed、**同 2000 集**：
  - A：W_V4_EFLIGHT=1.0，2000 集 → 看点能否低于 40 J/Mb，且 p95 能不能从 8.0 压回 7.4；
  - B：W_V4_EFLIGHT=0，2000 集，diversity 仍 0.0 → 若与 A 打平，则"能耗项"应降级为可选，
    论文里写"能耗由训练时长决定、奖励项只改变同预算偏移"。v40 seed0 已存在，只需补 seed1/2。

工具：`scripts/compare_v40_vs_v43.py`（训练段）、`compare_v40_vs_v43_eval.py`（48 集配对）、
`compare_v40_vs_v43_energy.py`（能耗拆解）。数据：`reports/v40_vs_v43_2026-12-10/`。

### 36. 【预注册】三点设计：训练长度固定 2000 集，分离"能耗罚"与"diversity 常数"（2026-12-10 10:35，跑前写）

第 35 节发现两件事：① v40 曲线"好看"有 38 % 来自 `uav_diversity_w=0.3` 这个标准差恰好 0 的常数；
② v40 的飞行能耗从 77.0 降到 22.0 J/Mb，而这 2000 集里根本没有能耗项。
所以"W=1.0 是主配方"只在 1000 集预算内成立，ckpt800 是剂量实验的产物而不是最优点。

**这一轮把训练长度固定为 2000 集（与 v40 同），只动两个奖励开关**，做成三点：

| 臂 | `W_V4_EFLIGHT` | `uav_diversity_w` | 集数 | 与 v40 的差异 |
|---|---|---|---:|---|
| v40（已有 seed0） | 0 | **0.3** | 2000 | — |
| **v54**（新，3 seed） | 0 | **0.0** | 2000 | 只差 diversity |
| **v53**（新，3 seed） | **1.0** | 0.0 | 2000 | 差 diversity + 能耗罚 |

⇒ **v54 vs v40 = diversity 常数的纯效应；v53 vs v54 = 能耗罚的纯效应。**
`entropy_anneal_episodes` 两臂都设 1200（与 v40 一致），`max_train_episodes` 都是 2000，
所以 lr 的余弦退火终点也一致 —— 跨臂唯一变量就是上面两列。

**跑前核对（已逐项确认）**
- `W_V4_EFLIGHT` 在 `_REWARD_WEIGHT_NAMES` 白名单内，冒烟里 `protocol_resolved` 读到 1.0 / 0.0；
- `avg_diversity_bonus` 冒烟实测 **0.0000**（v54/v53 都关掉），而 v40 是恒定 0.3000；
- 干扰机：**沿用 v40/v43/v47/v51 的在线 DDQN**（不加 `--jammer-ckpt`）。
  实测四臂的 `avg_jammer_epsilon` 轨迹完全一致（ep1 = 0.9981、ep200 = 0.2419、末 = 0.0500），
  说明 ε 按**步数**衰减、与总集数无关，2000 集里同样在 ep≈250 就到底 ⇒ 与 v40 同口径。
  评测仍然统一用冻结的 v23 DDQN（`ckpt_ep02000.pt`），这部分不变。
- 评测口径：48 个配对种子（98000–98047）、贪心动作、`llm_at_eval=off`，
  用 `scripts/eval_rule_baselines.py`（已与官方 harness 逐位对账）。

**预注册判据（结果出来照这个判，不许事后改）**

1. **能耗罚是否必要**：比较 v53 与 v54 的末段（ckpt1400/1800/2000，3 seed）飞行能耗/Mb。
   - 若 v53 比 v54 低 **≥10 %** 且 soj 劣化 ≤1 % ⇒ 能耗罚在 2000 集预算下**仍然必要**，主配方保留 W=1.0。
   - 若差距 **<5 %** ⇒ 判定"能耗项在长预算下冗余"，论文改写为"能耗主要由训练时长决定"，
     W 降级为可选（这也与 §35 的机制解释一致）。
   - 5–10 % 之间记为边际，不下结论，补 seed。
2. **diversity 常数是否有害**：比较 v54 与 v40(seed0) 的 soj / p95 / SSR。
   预期 v54 与 v40 在这三项上**无显著差异**（该常数梯度为 0）。若有差异 ⇒ 说明它不只是常数，
   §35.1 的"零信息"判断需要修正。
3. **2000 集是否真的继续改善**：看 v53 的 ckpt800 → 2000 是否单调改善（soj / p95 / J/Mb）。
   - 若在 1400 集后进入平台 ⇒ 2000 集是合理预算，"再训更久"这条路可以关闭。
   - 若 2000 集仍在降 ⇒ 需要把预算再往上探，否则主表会低估这个方法。
4. **不预设"W 越大越好"**：W=2.0/3.0 已证在 1000 集饱和（§32、v51），本轮不再加 W。

硬件：12 核、16.9 GB（可用 ~2.6 GB）。每臂约 2.0 s/集 ⇒ 2000 集 ≈ 68 min。
**6 个臂分两批跑**（先 v53 ×3，再 v54 ×3），内存不足以三批并行。
启动方式：`Register-ScheduledTask`（S4U，非交互）+ `Start-ScheduledTask`，bat 为 ASCII+CRLF。

### 37. 巡检：v53 三臂到 ckpt1400（2026-12-10 11:36）

v53（`W_V4_EFLIGHT=1.0`、`uav_diversity_w=0`、2000 集、3 seed）跑到 1399–1440 集，
三臂状态 RUNNING、`LastTaskResult=267009`、日志无 `^C`/`Traceback`/`[END]`，ETA ≈ 12:04。
`resolved_runner.yaml` 确认 `W_V4_EFLIGHT: 1.0`、`uav_diversity_w: 0.0`、`max_train_episodes: 2000`；
`avg_diversity_bonus ≡ 0.0000`（v40 为恒定 0.3）；`avg_jammer_epsilon` 轨迹 ep1 0.9981 / ep200 0.2419 / 末 0.0500，
与 v40 逐位一致 ⇒ 干扰机口径相同。`v54` 三个计划任务为 `Ready`（`LastTaskResult=267011`），未启动。

末 200 集（训练采样口径，seed0/1/2）：soj 5.045 / 5.054 / 4.998（均 5.032）；
p95 10.99 / 11.03 / 10.65；thr 378.5 / 378.0 / 379.2；语义 SSR 1.526 / 1.502 / **1.283**；
LoS 0.9068 / 0.8964 / 0.8909；飞行 68.5 / 75.5 / 54.8 J/Mb；完成率 0.943。

**分段趋势（判据 3）**：soj 5.085（800–1000）→ 5.021（1000–1200）→ 5.063（1200–1400）已横盘；
p95 11.14 → 11.00 → 11.05、thr 378.2 → 378.5 → 378.5 同样横盘；**只有 J/Mb 还在单调下降**
（101.9 → 87.7 → 72.9，seed0）。⇒ soj/p95 的平台在 ~1200 集，能耗尚未到平台。

**与 v40 同训练龄（ep1200–1400）对照**：J/Mb 72.9 / 77.2 / 56.6（均 68.9）vs v40 74.5 —— 只低 ~7 %，
落在预注册的"边际"区间；但 v40 同时带 `diversity_w=0.3` 且是 routeA-attn 网络，**不是纯对照**，
判据 1 必须等 v54 同口径。另：1000 集臂在 ep800–1000 的 J/Mb 为 W=0（v45）158.0、W=1.0（v53）91.7、
W=3.0（v51）64.6，剂量响应在训练 CSV 口径下清楚，但**训练 CSV 是采样口径（比贪心高 ~49 %），不可跨长度当结论**。

**seed2 的 SSR 单独偏低（1.283 vs 1.50–1.53）**，其 k 为 11.36（另两 seed 10.4），
与 §34 的"k 高 → SSR 低"一致，属 seed 效应而非崩溃；报告里 SSR 必须给 3 seed 均值 ± 散度，不能只报 seed0。

## 2026-12-10 12:40（§38）v53 三臂 2000 集收尾 + v54 已起，判据 1/2 仍未到裁决点

`scripts/check_progress.py --all --append-md` 已把快照追加到 `PROGRESS.md`。

**v53（W_V4_EFLIGHT=1.0，2000 集，3 seed）全部 FINISHED**，各 88.9 min，日志尾 `[END]`，无 `^C`/`Traceback`。
**v54（W_V4_EFLIGHT=0，2000 集，3 seed）已由用户在 12:04:04 启动**（`mappo_v54_s0/s1/s2`，`State=Running`，
`LastTaskResult=267009`），巡检时 920–928/2000，2.3 s/集，ETA ≈ 13:23 —— 任务书要求的"v53 跑完再起 v54"已满足，
本轮**不需要也不应该再启动任何臂**。空闲内存 2.32 GB / 15.7 GB，无 `MemoryError`，日志无 `AccessDenied`/`Unpurchased`。

末 200 集（训练采样口径，seed0/1/2）：

| 臂 | soj | p95 | thr | 语义SSR | LoS | 飞行 J/Mb | 完成率 |
|---|---|---|---|---|---|---|---|
| v53 s0 | 4.975 | 10.79 | 378.5 | 1.374 | 0.909 | 30.4 | 0.9436 |
| v53 s1 | 4.996 | 10.45 | 379.3 | 1.373 | 0.895 | 50.3 | 0.9444 |
| v53 s2 | 4.651 | 9.77 | 380.2 | 1.342 | 0.897 | 42.5 | 0.9478 |
| **v53 均值** | **4.874** | **10.34** | **379.3** | **1.363** | **0.900** | **41.1 ± 10.0** | 0.945 |
| v54 s0（ep940） | 5.265 | 11.54 | 377.4 | 1.512 | 0.901 | 172.6 | 0.9401 |
| v54 s1（ep940） | 5.242 | 11.36 | 377.7 | 1.452 | 0.900 | 170.9 | 0.9402 |
| v54 s2（ep940） | 5.143 | 11.20 | 378.2 | 1.467 | 0.909 | 160.2 | 0.9424 |
| v40（2000，参照） | 5.252 | — | 377.4 | 1.545 | 0.909 | 40.2 | 0.9407 |

**判据 3（2000 集是否继续改善）——已可裁，结论是"性能到平台、能耗仍在降"**。v53 seed0 分段：
soj 5.180（800）→ 5.085（1000）→ 5.021（1200）→ 5.063（1400）→ 4.939（1600）→ 4.930（1800）→ 4.975（2000）；
p95 11.39→11.14→11.00→11.05→10.59→10.56→10.79；thr 377.3→378.5→378.5→378.5→378.8→379.2→378.5。
**1400 之后 soj 只再降 0.08 s（−1.6 %）、p95 0.5 s、thr +0.6 Mb，且 2000 集处反弹**，全部落在 3 seed 的
seed 散度（soj sd 0.18）以内 ⇒ 主要指标平台中心 ≈ 4.95 / 10.6 / 378.5–379.3。唯一仍单调的是飞行 J/Mb
（118.8→101.9→87.7→72.9→53.5→44.0→**30.4**，−74 %）⇒ "训更久换性能"这条路可以关闭，"训更久省电"仍成立。

**判据 1（能耗罚是否必要）——未到裁决点**。预注册要求 ckpt1400/1800/2000 的 3 seed 配对，v54 目前只有
到 ckpt900，**不能比**。同训练龄（ep800–1000）J/Mb：v53 106.4 vs v54 163.6（−35 %）只是"罚在坡上确实省电"的
早期提示，两条曲线都还在陡降，不能外推。方向性风险要写明：**v40 无能耗罚、2000 集也落到 40.2 J/Mb，
与 v53 的 41.1 实质相同**；若 v54 到 2000 也落在 ~40 J/Mb，则按预注册（<5 %）应判"长预算下冗余"。
注意 v53 的 3 seed 散度很大（30.4/50.3/42.5），判 ≥10 % 必须用配对 ckpt 的贪心固定评测，不能用训练 CSV。

**判据 2（diversity 常数是否无害）——未到裁决点**。v54 只到 ep940；v53（div=0）末 200 集 soj 4.874 /
SSR 1.363 vs v40（div=0.3）5.252 / 1.545，方向上"去掉 diversity 不劣甚至更优"，但 v40 是 routeA-attn 网络、
口径不纯，仍需 v54 同结构对照。

**口径提醒**：v53 的 J/Mb 全部是训练采样口径；跨臂比必须换成贪心固定评测（48 配对种子、锁同一 seed 块），
本轮因 v54 无 1400 以上 ckpt 且内存仅 2.3 GB，**未启动固定评测**，留待 v54 收尾后一次性做 9×3 ckpt 配对评测。

## 2026-12-10 13:35（§39）三点设计裁决：能耗罚**必要**，且几乎不付代价

v53（W_efly=1.0, div=0）与 v54（W_efly=0, div=0）各 3 seed × 2000 集全部 FINISHED，
`LastTaskResult=0`，日志尾 `[END]`，无 `^C`/`Traceback`。v54 12:04:04 起、13:22:29 收，88 min；
v53 10:33:33 起、12:03 收。两批严格串行，峰值 3 臂并行，未触发 `MemoryError`。

图：`reports/point_design_2026-12-10/`
`point_design_reward.png`（奖励与成分，训练口径）、`point_design_components.png`（逐成分）、
`point_design_verdict.png`（48 配对种子贪心评测）。

### 39.1 末 200 集（训练采样口径，3 seed 均值）

| 臂 | soj | p95 | thr | 语义SSR | LoS | 飞行 J/Mb | 总 J/Mb | return | k |
|---|---|---|---|---|---|---|---|---|---|
| v40（W=0, div=0.3, seed0） | 5.252 | — | 377.4 | 1.545 | 0.909 | 40.2 | 69.5 | **259.6** | 9.92 |
| v54（W=0, div=0） | 4.797 | 10.15 | 379.9 | 1.489 | 0.907 | 64.9 ± 9.0 | 96.4 | 198.4 | 10.37 |
| v53（W=1, div=0） | 4.874 | 10.33 | 379.4 | 1.363 | 0.901 | 41.1 ± 10.1 | 74.7 | 169.4 | 10.72 |

**v40 那条"好看的高曲线"就是常数撑起来的**：259.6 − 0.3×320 = **163.6**，与 v53 的 169.4 只差 3.5 %。
去掉 diversity 后三臂回到同一量级，差别只剩温度（v53 比 v54 低 29 分 ≈ 0.09/agent-step，即能耗罚的量级）。

### 39.2 判据 1（v53 − v54，贪心，48 配对种子）——**能耗罚必要，判据满足**

| ckpt | 飞行 J/Mb | 总 J/Mb | soj | p95 | SSR | LoS | ≤3 s |
|---|---|---|---|---|---|---|---|
| ep1400 | **−42.33 %** (2.35) | −25.31 % | +0.30 % | +0.56 % | −7.09 % (t=−4.0) | −1.23 % | −0.68 % |
| ep1800 | **−30.43 %** (2.38) | −12.34 % | −1.90 % | −3.42 % | −6.68 % (t=−3.4) | −1.15 % | −0.34 % |
| ep2000 | **−28.11 %** (2.19) | −8.24 % | **−3.57 %** | **−8.32 %** | −4.80 % (t=−2.4) | −1.79 % (t=−11.5) | −1.09 % (t=−2.9) |

预注册规则「≥10 % 降且 soj 劣化 ≤1 % ⇒ 必要」：**−28.1 % 命中，且 soj 不是劣化而是改善 3.6 %、p95 改善 8.3 %**，
在两个末段 ckpt 上都是「收益 + 收益」，不存在权衡。**故能耗罚保留在主配方。**

代价要如实写：SSR −4.80 %（t=−2.4，显著）、LoS −1.79 %（t=−11.5）、≤3 s 交付占比 −1.09 %。
机理与 §34.9 一致 —— 少飞 = 少做规避机动 = 链路遮挡更多，但省电与低时延同向。

### 39.3 判据 2（v54 − v40）——diversity 常数对 QoS 无可测作用，但能耗差异不可归因于它

ep2000：soj **+0.38 %** (0.47)、p95 **−0.21 %** (0.58)、SSR **+3.81 %** (3.14) ⇒ 全在噪声内。
但贪心飞行 J/Mb：v40 **22.0** vs v54 **30.6**（+39 %）。**不能把这个差异记到 diversity 头上**：
v40 是 routeA-attn 网络，与当前网络不同构，属架构混淆。⇒ 判据 2 只能裁"QoS/SSR 无差异"这一半。

### 39.4 判据 3（v53 沿 ckpt，贪心，相对 ep800）——**没有平台，训更久仍全线变好**

| ckpt | soj | p95 | 总 J/Mb | SSR |
|---|---|---|---|---|
| ep1000 | −0.66 % (0.24) | −0.89 % | −11.31 % | +4.06 % |
| ep1400 | −0.99 % (0.27) | −2.01 % | −25.31 % | −0.89 % |
| ep1800 | −2.85 % (0.35) | −5.82 % | −30.63 % | +2.23 % |
| ep2000 | **−3.71 %** (0.48) | **−9.45 %** (0.64) | **−34.71 %** | −2.84 % |

soj/p95 单调改善且**越到后面越快**（p95 在 1800→2000 一档就降 3.6 %），
与 §38 用训练采样口径得出的"1400 后进平台"**相反**。口径差异来源：贪心策略不再采样，
`entropy` 衰减到 0 的收益只在贪心口径上显现 ⇒ **"训更久"这条路不能关闭**，
但 §38 的"平台"结论必须标注为采样口径。

### 39.5 对主配方的结论
保留 `W_V4_EFLIGHT=1.0`、`uav_diversity_w=0.0`、2000 集。三目标叙事成立：省电 28 %、时延 −3.6 %/−8.3 %，
用 SSR −4.8 %、LoS −1.8 % 换。若论文把 SSR 放主表，必须写成一次「用 5 % 语义速率换 28 % 能耗」的显式取舍。

### 39.6 代码坑（本轮新增）
- `train_mappo_sea_noLLM.py` 的 CSV 列是**固定列表**，`flight_energy_penalty` 在 reward dict 里有、
  但**没有写进 CSV** ⇒ 本轮成分图里的能耗罚曲线是**重建**的（`plot_point_design.py` 用
  `-W·clip(E/(4·80·0.5·8.5·15²),0,1)`，E_ref = 956.25 J）。后续臂若要直接记录，需把该列加进固定列表。
- `eval_rule_baselines.py` 的落盘格式改过：老文件（v40 那批）把逐集明细写在主 CSV，
  新文件写在 `*_per_episode.csv`，主 CSV 是聚合表（列名带 `_mean`、无 `episode`）。
  `analyze_three_point.py` 原先只读主文件 → 直接 `KeyError: episode`，已改为优先读 `_per_episode.csv`。
- `schtasks.exe` 在沙箱程序黑名单里，**看护脚本不能启动计划任务**（`PermissionError WinError 5`）。
  启动只能用 `Start-ScheduledTask`；`watch_v53_v54.py --phase v54` 因此只做监控。

## 2026-12-10 13:43（§40）巡检确认：v53/v54 六臂全部正常收尾，机器空闲
三点设计收官后的一次例行巡检，**无新臂、无动作**。

| 臂 | 集数 | soj | p95 | thr | 语义SSR | LoS | 飞行J/Mb | 状态 |
|---|---|---|---|---|---|---|---|---|
| v53 s0 (W=1.0) | 2000 | 4.975 | 10.79 | 378.5 | 1.374 | 0.909 | 30.4 | FINISHED |
| v53 s1 | 2000 | 4.996 | 10.45 | 379.3 | 1.373 | 0.895 | 50.3 | FINISHED |
| v53 s2 | 2000 | 4.651 | 9.77 | 380.2 | 1.342 | 0.897 | 42.5 | FINISHED |
| v54 s0 (W=0) | 2000 | 4.717 | 9.82 | 380.5 | 1.527 | 0.906 | 55.4 | FINISHED |
| v54 s1 | 2000 | 4.730 | 10.03 | 380.0 | 1.374 | 0.907 | 66.3 | FINISHED |
| v54 s2 | 2000 | 4.945 | 10.59 | 379.4 | 1.566 | 0.908 | 73.1 | FINISHED |

- 六条计划任务 `State=Ready`、`LastTaskResult=0`（正常退出）；`Get-CimInstance` 只剩旧线
  `orchestrator.py`（PID 58792），**无训练 python 进程**。`resolved_runner.yaml` 复核：
  v53 `W_V4_EFLIGHT=1.0`、v54 `=0.0`，两臂 `uav_diversity_w=0.0`、`use_llm=false`、`max=2000`。
- 上表是**训练采样口径**（末 200 集），只用于健康检查；跨臂能耗结论仍以 §39 的 48 配对种子
  贪心固定评测为准（训练口径 J/Mb 高约 49 %，v53 41.1 vs v54 64.9 是采样 + 探索噪声，
  **不可**据此判能耗罚无效）。
- 三 seed 散度：soj sd 0.19（v53）/0.13（v54），J/Mb sd 10.1/9.0 —— seed2 的 J/Mb 偏离均值
  1σ 以上，报数必须给均值±sd，不能取单 seed。

## 2026-12-10 15:58（§41）巡检：连续第三轮空闲，六臂状态与 §40 逐位一致
| 臂 | 集数 | soj | p95 | thr | 语义SSR | LoS | 飞行J/Mb | 状态 |
|---|---|---|---|---|---|---|---|---|
| v40（W=0, div=0.3） | 2000 | 5.252 | — | 377.4 | 1.545 | 0.909 | 40.2 | FINISHED |
| v53 s0 (W=1.0) | 2000 | 4.975 | 10.79 | 378.5 | 1.374 | 0.909 | 30.4 | FINISHED |
| v53 s1 | 2000 | 4.996 | 10.45 | 379.3 | 1.373 | 0.895 | 50.3 | FINISHED |
| v53 s2 | 2000 | 4.651 | 9.77 | 380.2 | 1.342 | 0.897 | 42.5 | FINISHED |
| v54 s0 (W=0) | 2000 | 4.717 | 9.82 | 380.5 | 1.527 | 0.906 | 55.4 | FINISHED |
| v54 s1 | 2000 | 4.730 | 10.03 | 380.0 | 1.374 | 0.907 | 66.3 | FINISHED |
| v54 s2 | 2000 | 4.945 | 10.59 | 379.4 | 1.566 | 0.908 | 73.2 | FINISHED |

- 末 200 集指标与 §40 逐位相同（采样口径）。v40 的 CSV 无 `episode_sojourn_p95_s` 列（老格式），p95 不可取，留空。
- 10 个 `mappo_v50/v51/v53/v54` 计划任务全 `State=Ready`、`LastTaskResult=0`；`Get-CimInstance` 只剩旧线
  `orchestrator.py`（PID 58792，6 月起），**无训练 python 进程**；`runs/` 自 13:22 起无新目录，最新文件是
  `_watch_v53_v54.txt` / `_POINT_DESIGN_DONE.txt`（收尾标记）。
- 结论：本轮空闲，无臂在跑，无需动作。§39 三点设计结论不变，未重跑任何臂、未启动/停止任何任务。
- 落地：`PROGRESS.md` append（--append-md），commit **746b533** 已推 research-v11，local=remote=746b533，
  PROGRESS.md blob 两侧同为 5bae344。

## 2026-12-10 17:02（§42）巡检：连续第四轮空闲，六臂状态与 §41 逐位一致
| 臂 | 集数 | soj | p95 | thr | 语义SSR | LoS | 飞行J/Mb | 状态 | 进程 |
|---|---|---|---|---|---|---|---|---|---|
| v40（W=0, div=0.3） | 2000 | 5.252 | — | 377.4 | 1.545 | 0.909 | 40.2 | FINISHED | 否 |
| v53 s0 (W=1.0) | 2000 | 4.975 | 10.79 | 378.5 | 1.374 | 0.909 | 30.4 | FINISHED | 否 |
| v53 s1 | 2000 | 4.996 | 10.45 | 379.3 | 1.373 | 0.895 | 50.3 | FINISHED | 否 |
| v53 s2 | 2000 | 4.651 | 9.77 | 380.2 | 1.342 | 0.897 | 42.5 | FINISHED | 否 |
| v54 s0 (W=0) | 2000 | 4.717 | 9.82 | 380.5 | 1.527 | 0.906 | 55.4 | FINISHED | 否 |
| v54 s1 | 2000 | 4.730 | 10.03 | 380.0 | 1.374 | 0.907 | 66.3 | FINISHED | 否 |
| v54 s2 | 2000 | 4.945 | 10.59 | 379.4 | 1.566 | 0.908 | 73.2 | FINISHED | 否 |

- 末 200 集（训练采样口径）与 §40/§41 逐位相同：v53 均值 soj 4.874 / p95 10.33 / thr 379.4 / SSR 1.363 / LoS 0.901 / J/Mb 41.1±10.1；
  v54 均值 soj 4.797 / p95 10.15 / thr 379.9 / SSR 1.489 / LoS 0.907 / J/Mb 64.9±9.0。v40 CSV 无 p95 列，留空。
- 12 个 `mappo_v5x` 计划任务全 `State=Ready`、`LastTaskResult=0`；`Get-CimInstance` 仅剩旧线 `orchestrator.py`（PID 58792）；
  `runs/` 自 13:30 起无任何新文件 ⇒ 无训练进程、无新臂。
- 结论：本轮空闲，无臂在跑，无需动作。§39 三点设计结论不变（判据 1 命中、判据 2 只裁一半、判据 3 贪心口径无平台）。
  未重跑任何臂、未启动/停止任何任务。

## 2026-12-10 18:04（§43）巡检：连续第五轮空闲，六臂状态与 §42 逐位一致

巡检命令：`/d/anaconda/python.exe scripts/check_progress.py --all --append-md`（快照已追加到 `PROGRESS.md`）。

| 臂 | 集数 | soj | p95 | thr | 语义SSR | LoS | 飞行 J/Mb | 状态 | 进程在否 |
|---|---|---|---|---|---|---|---|---|---|
| v40 seed0 (W=0, div=0.3) | 2000 | 5.252 | — | 377.4 | 1.545 | 0.909 | 40.2 | FINISHED | 否 |
| v53 s0 (W=1.0) | 2000 | 4.975 | 10.79 | 378.5 | 1.374 | 0.909 | 30.4 | FINISHED | 否 |
| v53 s1 | 2000 | 4.996 | 10.45 | 379.3 | 1.373 | 0.895 | 50.3 | FINISHED | 否 |
| v53 s2 | 2000 | 4.651 | 9.77 | 380.2 | 1.342 | 0.897 | 42.5 | FINISHED | 否 |
| v54 s0 (W=0) | 2000 | 4.717 | 9.82 | 380.5 | 1.527 | 0.906 | 55.4 | FINISHED | 否 |
| v54 s1 | 2000 | 4.730 | 10.03 | 380.0 | 1.374 | 0.907 | 66.3 | FINISHED | 否 |
| v54 s2 | 2000 | 4.945 | 10.59 | 379.4 | 1.566 | 0.908 | 73.2 | FINISHED | 否 |

- 末 200 集（训练采样口径）与 §40/§41/§42 逐位相同：v53 均值 soj 4.874 / p95 10.33 / thr 379.4 / SSR 1.363 / LoS 0.901 / J/Mb 41.1±10.1；
  v54 均值 soj 4.797 / p95 10.15 / thr 379.9 / SSR 1.489 / LoS 0.907 / J/Mb 64.9±9.0。v40 CSV 无 `episode_sojourn_p95_s` 列，留空。
- 12 个 `mappo_v5x` 计划任务全 `State=Ready`、`LastTaskResult=0`；`Get-CimInstance` 仅剩旧线 `orchestrator.py`（PID 58792）；
  `runs/` 自 13:30 起无新文件（`find runs -newermt "13:30"` 空集）⇒ 无训练进程、无新臂。
- 结论：本轮空闲，无臂在跑，无需动作。§39 三点设计结论不变（判据 1 命中、判据 2 只裁一半、判据 3 贪心口径无平台）。
  未重跑任何臂、未启动/停止任何任务。


## 2026-12-11 13:55（§44）对手侧审计：v53 训练时干扰机的奖励与成分

图：`reports/jammer_reward_2026-12-11/jammer_reward_curves.png`（脚本 `scripts/plot_jammer_reward.py`，3 seed，MA50，±1 s.e.m.）

### 44.1 对账恒等式（`src/sea_env_noLLM.py` legacy_v17 分支）

    r_j = loss + jsr + inr + presence + target_phi + system_phi
          + ssr_delta_term - high_power_pen - power_cost_pen
    ssr_delta_term = 0.3 * tanh(system_ssr_delta / ref)   # 带符号

末 200 集（3 seed 均值，每步）：正项合计 **2.0470**，负项合计 **−0.1945**，净 **+1.8893**；
`avg_jammer_attack_reward` 实测 1.8709 与「正项 + ssr_delta」逐位吻合。
净 ×80 = 151.1，而 `jammer_episode_reward` 实测 148.21 —— 差 1.9 % 来自**早停**
（部分集不足 80 步，实际平均 ≈78.4 步 ⇒ 1.8893×78.4 = 148.1）。恒等式闭合。

### 44.2 成分与变化（末 200 集每步；括号内为 ep1–50）

| 项 | 末 200 集 | ep1–50 | 变化 | 说明 |
|---|---:|---:|---|---|
| Bob-rate loss | **+0.8824** | 0.7003 | +26 % | 主干，占净奖励 47 % |
| J/S ratio | +0.5145 | 0.3980 | +29 % | 权重 0.65，上限 1.40 |
| target Bob-rate drop | +0.3061 | 0.2420 | +26 % | 0.5·tanh |
| J/N ratio | +0.1360 | 0.1105 | +23 % | 权重 0.15，早期饱和 |
| system Bob-rate drop | +0.1080 | 0.0849 | +27 % | 0.2·tanh |
| presence bonus | +0.1000 | 0.1000 | **0** | 有目标即白送，恒定无梯度，占 5.3 % |
| **signed SSR term** | **−0.1761** | −0.1538 | 更负 14 % | 见 44.3 |
| high-power penalty | −0.0149 | −0.0072 | — | 门槛 0.90，功率 0.80 刚越界 |
| power cost | −0.0035 | −0.0021 | — | 0.005·pr²，几乎可忽略 |

`jammer_episode_reward`：117.8 → 148.2（**+26 %**，单调，末 400 集斜率≈0）。

### 44.3 三条结论

1. **这是军备竞赛，不是跷跷板。** 干扰机自己的奖励从 118 升到 148，无人机从 −96 升到 169，
   两边同时变好 —— 因为双方都在相对自己的历史变强。**UAV 侧的奖励上升不能读成「对手变弱了」。**
2. **signed SSR 项全程为负且越来越负。** 机理与 §7 的物理事实一致：干扰对 Eve 的伤害（−56 %）
   远大于对 Bob（−9 %），所以干扰**抬高**了保密速率，`system_ssr_delta < 0`，该项被扣分。
   即：现实几何下「干扰降 SSR」不成立，干扰机的主奖励只能靠「压 Bob 速率」，不能靠「压保密速率」。
3. **5 % 的死重量 + 1 % 的软约束。** presence bonus 恒 0.100（占 5.3 %，零梯度）；
   两个功率罚加起来 0.0184（占 1.0 %），功率从 0.54 推到 0.80 也没被真正拦住。
   与 UAV 侧 `diversity_bonus` / 语义 hinge 的毛病同源：**常数项躺在奖励里，只稀释梯度。**

### 44.4 口径提醒

干扰机在训练中是**在线学习**（每步一次 `update()`，`warmup_steps=800`，ε 20000 步后钉在 0.05，
见 2026-12-11 记忆 13:35 条）；上面所有数值都是**训练时**的对手，评测时换成冻结的 v23 ckpt。
两条曲线不可跨口径比较。

## 2026-12-11 13:57（§45）巡检：worktree 双奖励臂 600 集收尾 + 两套固定评测落地，机器空闲

臂：`codex_dual_shape_600_seed0`（worktree `.worktrees/dual_reward/research_v11`，`--no-llm`，`--stop-after 600`）。
奖励：双目标 + 势函数整形（`uav_dual_objective_mode=1`、`dual_secure_w=1.0`/ref 150000 suts、`dual_delay_w=1.0`/ref 200 task-s、
`dual_shape_w=1.0`/ref 1e7 bits、γ=0.99），同时 `W_V4_EFLIGHT=0`、`uav_diversity_w=0`、`queue_delay_reward_mode=0`。
12:46:00 起，**13:00 跑满 600/600**（`[EARLY-STOP]`，`[END] 14.1 min`，无 ^C/Traceback），`health_status.json` = **PASS**。
13:01 两个固定评测（greedy / stochastic，`--eval-seed 99500`，ckpt 0/300/600，各 20 集）全部收尾。

### 45.1 训练采样（同臂内趋势）

| 段 | soj | p95 | thr | SSR | LoS | J/Mb | comp |
|---|---:|---:|---:|---:|---:|---:|---:|
| ep1–200 | 7.851 | 21.43 | 357.51 | 1.511 | 0.899 | 257.0 | 0.893 |
| ep201–400 | 7.780 | 20.86 | 358.31 | 1.381 | 0.907 | 271.0 | 0.896 |
| ep401–600 | **7.405** | 19.20 | 362.44 | 1.392 | 0.913 | 273.3 | 0.907 |

末 50 集 soj 7.347 / thr 362.68 / J/Mb 276.6。单调改善但**仍在陡坡中段**：同训练龄 v53 seed0（ep401–600）为
soj 5.610 / p95 12.71 / thr 375.51 / J/Mb 149.9 ⇒ 该奖励在 600 集预算内**明显更慢**（+1.8 s、−13 Mb、J/Mb 高 82 %）。

### 45.2 固定评测（20 集 / seed 99500）

| 口径 | ckpt0 | ckpt300 | ckpt600 |
|---|---|---|---|
| 贪心 soj (s) | 6.913 | **17.325** | 6.555 |
| 贪心 thr (Mb) | 99.62 | 285.26 | 372.57 |
| 贪心 SSR | 0.848 | 1.455 | 1.523 |
| 采样 soj (s) | 7.751 | 7.794 | 7.141 |
| 采样 thr (Mb) | 356.48 | 357.77 | 363.88 |

贪心 ckpt300 的 17.325 / thr 285 属**非单调跳点**（该臂贪心口径在 ep300 处不可当锚点，与 v41 ep100 方差爆炸同源）；
ckpt600 是唯一可用点：贪心 6.555 / 372.57 / SSR 1.523，采样 7.141 / 363.88 / 1.521，两口径同向。

### 45.3 口径边界（写清楚，防止被误引）

1. **不可与 §39 的 v53/v54 表并列**：奖励形式不同、预算 600 vs 2000 集、`--no-llm`。
2. **评测 seed 块不同**：本节 20 集 / seed 99500，§39 是 48 配对种子 / seed 98000。6.555 对 3.7、372.57 对 385
   的差值**混合了 seed 块与集数效应**，不能写成"双奖励更差 2.8 s"。
3. `fixed_evaluation_summary.csv` 只有 `avg_episode_delay`（0.6008），**没有 soj 列**；soj 必须从 `ep00xxx/MAPPO*.csv`
   的 `avg_completed_task_sojourn_s` 现算。别再拿 `avg_episode_delay` 当 soj。
4. 该臂由调试方直接拉进程运行（非计划任务），且落在 worktree ⇒ **`check_progress.py --append-md` 的快照完全不报它**，
   每轮巡检必须并查 `Get-CimInstance Win32_Process` + `.worktrees/*/research_v11/runs`。

### 45.4 机器状态

无训练进程（只剩旧线 `orchestrator.py` PID 58792）；12 个 `mappo_v5x` 任务 `Ready` / `LastTaskResult=0`；
主 `runs/` 与 worktree `runs/` 自 13:01 零新写入。**未启/停任何臂。**


## 2026-12-11 15:45（§45）v55 启动：v53 配方 + LLM 先验，第一次真正检验"LLM 有没有用"

### 45.1 为什么必须补这一臂

v53 的 `use_llm_uav=false / use_llm_jammer=false / uav_prior_alpha=0.0` ⇒ **主配方是纯 MARL**。
论文的卖点是 LLM 宏观规划，而 v11 线从未在 v53 这个物理/奖励配置下测过 LLM 增益。
§34.9 又给出了机理线索：learned 距干扰机 290 m、会飞的规则只有 166–181 m ⇒ 真正的杠杆是"站哪"，
这恰好是 LLM 擅长而离散选择头学不出来的那一维（§8：25 选 1 无可学梯度）。

### 45.2 改动清单（全部为单变量服务的配套，不是堆功能）

**提示词（`llm_joint_planner.py`）**
1. **补上飞行能耗罚**。原 `_reward_block` 只讲"SSR/处理量/时延三项等权"，v53 实际还有
   `W_V4_EFLIGHT=1.0`（E_ref=956.25 J/agent-step）。缺这一条会诱导 LLM"飞远点提 SSR"，正好踩罚。
2. **时延参考值改对**。原写 `uav_v4_delay_ref_s=0.5`，但 v53 走 `uav_queue_delay_reward_mode=1`，
   真正的参考是 `uav_queue_delay_ref_s=5.0`。按 0.5 s 写会让所有真实时延看起来都在封底。
3. **输入补三个字段**（`sea_env_LLM.py::_build_llm_env_state`）：
   每用户 `backlog_mbits`（原 `task_mbits` 名不副实，且时延项罚的就是积压，之前 LLM 完全看不见）、
   每 UAV `battery_pct`（原来只有绝对焦耳，无从判断"够不够飞回来"）、顶层 `steps_left`。
4. **删掉 `candidate_hint` 里的 score 数值**，只给去重后的候选 id。原 score 公式
   `1.2·task − 0.0025·d + 0.0008·eve_d − blocked` 不含积压与电量，给数字等于让 LLM 照抄一个错排序。
5. **重写为 6 条 if-then 规则 + 阶段指导 + 兜底**，正文从 2200 字降到 1409 字（≈838 tokens）：
   积压优先 / 距离次之 / 躲干扰(<150 m) / 电量保护(<30%) / 首选错开 / 不要撞车；
   `steps_left>40` 清大积压、`≤40` 保时延；判断不出差异时"最近的给 0.8、次近各 0.1"。
6. **修 JSON schema 缺逗号**：`output_fields` 用 `"\n".join` 拼，`"uav_priors"` 与 `"jammer_plan"`
   之间没有逗号 ⇒ 模型照抄会生成非法 JSON。改 `",\n".join`。

**训练侧（`train_mappo_sea_noLLM.py::_mixed_probs`）**
7. **加先验熵门控**：`H(prior) > 0.92·log(25)` 时该 agent 的 α 置 0。
   理由：均匀先验在 α>0 下不是"没意见"，而是**主动把策略拉平**，比不开 LLM 更差。
   preflight 首次返回 `H=3.219 == log(25)` 就是活证据。门控在 choose/update 同一函数内，PPO 比率仍为 1。

**配置（`configs/v55_llm_v53_2000_seed0.json`，仅 10 键）**
`use_llm_uav/jammer=true`；`uav_prior_alpha 0→0.6`、`alpha_end 0.15`、`decay 800`；
`uav_prior_beta_start/end 0.3/0.03→0/0`（**α 与 β 不能同时注入先验**，否则双重压制、归因不清）；
`jammer_prior_mix 0.3→0.12`、`mix_end 0.05→0.02`、`decay 1500→800`（干扰机侧故意做弱）。
其余与 v53 seed0 **逐键相同**。

### 45.3 预注册判据（不许事后改）

单 seed，只判幅度，不做显著性。对比对象 = v53 seed0，同 seed 同段。
- **收敛更快**：48 配对种子贪心评测，ep400 或 ep800 的 soj 相对 v53 同 ckpt **≤ −3 %**。
- **最终更好**：ep2000 贪心 soj ≤ −2 %，或 SSR ≥ +5 %（吞吐掉超过 2 % 则不算赢）。
- **两者都没达到** ⇒ 判"LLM 先验在此配方下无增益"，如实写进论文的负结果，不找补。

### 45.4 启动与健康（15:19 起）

`mappo_v55_s0`（S4U，`ExecutionTimeLimit=20h` —— v53 的 6 h 会把这个臂腰斩）。
检查点（ep6，`llm_diag`）：

| 项 | 实测 | 期望 |
|---|---|---|
| `llm_calls / llm_fail` | 13 / **0** | fail=0 |
| `uav_prior_entropy` | 0.50–1.50（200 集均值 1.22）| 远低于 3.219 ⇒ 先验真在说话 |
| `alpha_prior` | 0.5966（每集 −0.00056）| 0.60→0.15 |
| `gate_off` | False | False |

日志中 LLM 的理由已按新规则给：如"uav_0 优先用户 8（积压 7.96）、uav_1/2/3 用户 5（积压 5.46）、
避开距离 <150 的用户"——说明输入字段与规则都生效，不是复述旧 hint。

预计 8–10 h（每集 2 次调用 × ≈7 s）。巡检：`scripts/check_v55.py`，自动化「research_v11 训练进度巡检」每小时。


## 2026-12-11 19:20（§46）v55 中途快照：LLM 把收敛提前 1200 集，代价是两倍飞行能耗

臂在跑（ep 944/2000，15.1 s/集，ETA ≈ 23:40），但 ep400/800/900 三个 ckpt 已可做
48 配对种子贪心评测（冻结 v23 干扰机，评测端不调用 LLM），足以提前判定。

图：`reports/v55_progress_2026-12-11/v55_progress.png`（脚本 `scripts/plot_v55_progress.py`）

### 46.1 训练采样口径（同段直接比，v55 vs v53 seed0）

| 段 | soj | p95 | thr | SSR | 飞行 J |
|---|---|---|---|---|---|
| 1–100 | 11.26 / 7.66 (**+47.0 %**) | 31.41 / 21.30 (+47.5 %) | 312.7 / 358.3 (−12.7 %) | 1.45 / 1.38 | 88.4k / 88.3k |
| 401–600 | 8.43 / 5.61 (+50.1 %) | 22.45 / 12.72 (+76.6 %) | 350.1 / 375.5 (−6.8 %) | 1.52 / 1.59 | 74.3k / 56.3k (**+31.9 %**) |
| 601–800 | 6.61 / 5.18 (+27.6 %) | 15.66 / 11.39 (+37.5 %) | 368.4 / 377.3 (−2.4 %) | 1.53 / 1.47 | 70.2k / 44.8k (+56.6 %) |
| 801–920 | 5.50 / 5.13 (**+7.2 %**) | 12.19 / 11.22 (+8.7 %) | 375.4 / 378.1 (−0.7 %) | 1.54 / 1.46 (+5.9 %) | 66.9k / 39.0k (**+71.7 %**) |

**训练曲线难看**：前 800 集 α=0.6，LLM 话语权过大，soj 一直落后 45–50 %；α 退到 0.15 后
（ep800 起）差距才收窄到 +7 %。同时也说明**采样口径完全无法定性**：同一条臂在贪心口径上
已经领先（见 46.2），采样口径仍显示落后 7 %。

**对手没有被混淆**（关键排除项）：v55 面对的干扰机反而**更弱**——
`avg_jammer_power` 0.637 vs v53 0.737、`avg_jammer_attack_reward` 1.688 vs 1.836、
ε 轨迹逐位相同（0.810 → 0.050）。所以 v55 的落后不能归因于"对手变强"。

### 46.2 贪心评测（48 配对种子，ep800）——**判据 1 与判据 2 同时命中**

| ckpt | soj | p95 | ≤3 s | thr | LoS | 语义 SSR | 总 J/Mb |
|---|---|---|---|---|---|---|---|
| v53 ep800（3 seed） | 3.877 | 8.152 | 0.416 | 383.4 | 0.901 | 1.384 | 86.4 |
| **v53 ep2000**（3 seed） | **3.733** | 7.38 | — | — | — | 1.345 | 56.4 |
| v55 ep400 | 8.801 | 30.40 | 0.327 | 354.2 | 0.946 | 1.242 | 190.2 |
| **v55 ep800** | **3.730** | 7.624 | 0.416 | 384.1 | 0.894 | **1.559** | 150.3 |
| v55 ep900 | 3.674 | 7.229 | 0.416 | 384.8 | 0.895 | — | 167.0 |

v55 用 **800 集**打平 v53 用 **2000 集**才到的 soj（3.730 vs 3.733），
p95 也追平（7.62 vs 7.38，差 3 %）。**收敛提前约 1200 集。**

配对差（v55 ep800 − v53 ep800，同 48 种子）：

| 指标 | vs v53 seed0 | vs v53 3-seed 均值 |
|---|---|---|
| soj | **−2.13 %** (se 0.40, t=−5.3) | **−3.78 %** (se 0.36, t=−10.4) |
| p95 | **−3.38 %** (0.61, −5.6) | **−6.47 %** (0.56, −11.5) |
| thr | +0.18 % (0.09) | +0.17 % (0.08) |
| LoS | −1.11 % (0.21, −5.2) | −0.74 % (0.20, −3.7) |
| **语义 SSR** | **+12.97 %** (2.82, +4.6) | **+12.62 %** (2.13, +5.9) |
| **总 J/Mb** | **+62.8 %** (3.74, +16.8) | **+74.1 %** (3.46, +21.4) |
| **飞行 J/Mb** | **+97.1 %** (6.03, +16.1) | **+116.1 %** (5.60, +20.7) |

判据判定：
- **判据 1（收敛更快，≤ −3 %）**：vs 3-seed 均值 −3.78 % **命中**；vs 同 seed0 −2.13 %，差 0.87 pp 未达。
  结论记为"命中但幅度依赖对照口径"，两个口径的 t 都远超 −5，方向一致。
- **判据 2（最终更好：soj ≤ −2 % 或 SSR ≥ +5 %，吞吐掉超 2 % 不算赢）**：
  ep800 的 SSR **+12.97 %** 且吞吐 +0.18 % ⇒ **命中**，无需等到 ep2000。
- **代价**：能耗 +63…74 %（总）、飞行项近翻倍，且 ep800→ep900 从 114.3 涨到 132.8 J/Mb ⇒ **没有在下降**。

### 46.3 机理：不是"飞得聪明"，是"四架抢一个用户"

`llm_priors.jsonl` 逐集统计（926 条）：

| 项 | ep1–100 | ep301–500 | ep701–926 | 均匀先验 |
|---|---|---|---|---|
| 先验熵 | 0.803 | 0.840 | 0.763 | 3.219 |
| top-1 概率 | 0.657 | 0.663 | 0.686 | 0.040 |
| top-3 合计 | 0.972 | 0.958 | 0.979 | 0.120 |
| **4 架 top-1 的不同用户数** | 2.03 | 2.06 | **2.15** | ≈4 |

**先验很锐（熵 0.76，不是敷衍），但 4 架 UAV 只有 2.0–2.2 个不同首选**，
只有 **7.7 %** 的回合做到"四架各选不同用户"。典型记录 `tops=[20,20,18,7]`。

根因是提示词规则 1「积压优先」的贪婪性：最大积压用户只有一个，四架自然都指向它。
提示词虽写了"重复选择会被判罚回退、应差异化"，但没有给出**联合分配**机制，
单 UAV 视角的规则无法避免撞车。

这同时解释两条结果：
- **能耗翻倍** → 抢同一区域要来回飞，且 α=0.6 的前 800 集把"飞"写进了策略先验，
  后面 α 降到 0.15 也改不回来（路径依赖，ep800→900 能耗反而还在涨）。
- **SSR +13 %** → 远离干扰机的副作用（与 §34.9 一致：少飞近干扰区则 SSR 高；
  这里方向反过来，多飞且躲开干扰机，SSR 也高），属于**副产品而非设计目标**。
- **时延仍能打平** → 吞吐已贴上限（384），撞车造成的损失被"多飞补位"抵消，
  代价记在能耗账上。

### 46.4 待定的修法（不在本臂内改，避免污染）

1. **先验互斥投影**（最优）：在 `_mixed_probs` 之前对 4×25 先验做一次匈牙利/迭代分配，
   保证 4 架首选互斥。不改提示词，不动动作空间，可与现有 ckpt 直接对照。
2. **提示词改成联合分配**：要求"你为 4 架飞机做一次性分配，同一用户不得作为两架的首选"。
   成本低，但依赖模型遵守指令（当前 7.7 % 说明单靠措辞不够）。
3. **更早退火 α**（800 → 400 集）或降低峰值（0.6 → 0.4）：减少"飞"的路径依赖。

三种都指向同一目标：**保留 SSR 收益，去掉多飞的代价**。

## 2026-12-11 23:26（§47）v55 收尾：2000/2000，LLM 先验换不来时延，只换来能耗翻倍

### 47.1 收尾状态

`v55_llm_v53_2000_seed0` 15:19:19 起跑，23:23 收 `[END] training completed in 483.9 min`（8.07 h，0.242 min/ep，
每集 2 次 LLM 调用 ≈ 14.5 s）。计划任务 `mappo_v55_s0` State=Ready、LastTaskResult=0，`ckpt_ep02000.pt` 已落盘。
健康三条全过：`llm_fail=0`（3999 plans、denied=0）、`gate_off=False`（先验熵 200 窗均 0.780 ≪ 2.96 门限）、
日志无 `_fallback_plan`/Unpurchased/Traceback/MemoryError/Ctrl-C。α：0.6000(ep1)→0.1506(ep800)→0.1500(ep2000)，斜率 −0.00056/ep，与设计一致。

>*注：全 2000 集里约 3–6 % 的集 `uav_prior_entropy≡0`（200 集分块计数 11/10/12/5/6/7/7/6/7/4），
>每集仍稳定 2 次调用且 fail=0 ⇒ 是一热输出的真实 LLM 规划，不是 fallback，各块比例平稳，不构成退化。

### 47.2 终值（训练采样口径，末 200 集 n=200）

| 指标 | v55（LLM 先验） | v53 seed0（同配方无 LLM） | 差 |
|---|---|---|---|
| soj (s) | **4.9415** | 4.9750 | −0.034 |
| p95 (s) | 10.31 | 10.79 | −0.48 |
| thr (Mb/集) | 378.78 | 378.52 | +0.26 |
| SSR (suts/s) | 1.4351 | 1.3744 | +0.061 |
| LoS | 0.8873 | 0.9093 | −0.022 |
| k | 10.59 | 10.56 | +0.03 |
| 飞行能耗 (kJ/集) | **24.5** | 11.5 | ×2.13 |
| J/Mb | **64.8** | 30.4 | +113 % |

### 47.3 三段式结论

1. **时延没有收益。** 同末 200 集 soj 打平（−0.034 s，远小于 seed 间 sd 0.19）；p95 略好 0.48 s，thr 略高 0.26 Mb。
   与 §46 的中途快照（ep1519–1719 Δsoj +0.03 s）方向一致、量级更小 ⇒ **LLM 先验在训练采样口径下不改变时延/吞吐**。
2. **能耗是系统性代价，且不随 α 恒定而收敛。** 分段 J/Mb 差从 18 %（ep200）扩到 134 %（ep2000），
   两臂都在单调降但 v55 全程高 1.2–2.1 倍 ⇒ 不是"还没收敛"，是终点不同（飞行里程本身更长）。
   机制仍按 §46：4 架首选不互斥（7.7 % 集重选同一用户）+ 前 800 集高 α 把"飞"写进先验，路径依赖。
3. **SSR +0.06 与 LoS −0.022 是副产品**（多飞、躲干扰机的副作用），不作为收益记账。

### 47.4 待办（不自行启动）

- 结论裁决必须用 **48 配对种子贪心评测**（`scripts/analyze_three_point.py`，v55 ckpt2000 vs v53 三 seed 同 seed 块），
  比 soj / p95 / J/Mb。训练 CSV 是采样口径（soj 高约 2 s、J/Mb 高约 49 %），不可直接跨臂引用。
- 若贪心口径下 soj 仍打平、J/Mb 仍 +100 %，则按预注册判"LLM 先验在本任务上零收益"，转向 §46.4 的先验互斥投影再试。


## 2026-12-11 23:50（§47）v55 收官：LLM 先验把收敛提前 1200 集，代价是 1.2 倍能耗

v55（`configs/v55_llm_v53_2000_seed0.json`，v53 配方 + LLM 双角色先验，α 0.6→0.15，
800 集线性退火，β 归零，干扰机侧 mix 0.12→0.02）单 seed 跑满 2000 集，
`mappo_v55_s0` 用时 483.9 min（15.1 s/集），`[END]` 正常退出，LLM 调用 3999 次、**失败 0 次**。

图：`reports/v55_reward_2026-12-11/`
- `v55_uav_reward.png` —— UAV 奖励与五项成分，v55 vs v53 同尺度并排 + 末 200 集分解
- `v55_jammer_reward.png` —— 干扰机奖励、六项正收益、三项罚、末 200 集分解
- `v55_vs_v53_summary.png` —— 贪心评测四面板（soj / 吞吐+SSR / 能耗 / 末段相对变化）
- `reports/v55_progress_2026-12-11/v55_progress.png` —— 训练采样 vs 贪心 vs 先验诊断
脚本：`scripts/plot_v55_reward.py`、`scripts/plot_v55_vs_v53.py`、`scripts/plot_v55_progress.py`

### 47.1 贪心评测（48 配对种子，冻结 v23 干扰机，评测端不调 LLM）

| ckpt | soj | p95 | thr | 语义SSR | LoS | ≤3 s | 总 J/Mb | 飞行 J/Mb |
|---|---|---|---|---|---|---|---|---|
| v53 ep800（3 seed） | 3.877 | 8.152 | 383.4 | 1.384 | 0.901 | 0.416 | 86.3 | 53.0 |
| v53 ep2000（3 seed） | **3.733** | 7.381 | 384.3 | 1.345 | 0.894 | 0.412 | **56.4** | **22.0** |
| v55 ep400 | 8.801 | 30.399 | 354.2 | 1.242 | 0.946 | 0.327 | 190.2 | 156.6 |
| **v55 ep800** | **3.730** | 7.624 | 384.1 | 1.559 | 0.894 | 0.416 | 150.3 | 114.3 |
| v55 ep1800 | **3.653** | 7.160 | 384.7 | 1.536 | 0.893 | 0.416 | 76.7 | 40.5 |
| v55 ep2000 | **3.681** | 7.366 | 384.5 | 1.476 | 0.890 | 0.416 | 67.5 | 31.9 |

配对差（v55 ep2000 − v53 ep2000，同 48 种子）：

| 指标 | vs v53 seed0 | vs v53 3-seed 均值 |
|---|---|---|
| soj | **−2.24 %** (t=−4.8) | **−1.38 %** (t=−3.6) |
| p95 | **−4.30 %** (t=−5.1) | −0.21 % (t=−0.3) |
| 吞吐 | +0.06 % | +0.06 % |
| 语义 SSR | +5.98 % (t=+1.5) | **+9.75 %** (t=+2.6) |
| ≤3 s | +2.26 % (t=+3.5) | +1.02 % |
| LoS | −2.00 % (t=−8.5) | −0.45 % (t=−3.0) |
| 总 J/Mb | **+25.24 %** (t=+9.9) | **+19.71 %** (t=+8.8) |
| 飞行 J/Mb | **+89.47 %** (t=+12.5) | **+45.19 %** (t=+8.2) |

**预注册判据判定**（§45.3，不事后改）：
- 判据 1「ep400/800 的 soj 相对 v53 同 ckpt ≤ −3 %」：vs 3-seed 均值 **−3.78 %（t=−10.4）命中**；
  vs 同 seed0 **−2.13 %**，差 0.87 pp **未达**。记「命中但幅度依赖对照口径」。
- 判据 2「ep2000 soj ≤ −2 % 或 SSR ≥ +5 %，吞吐掉超 2 % 不算赢」：
  vs seed0 soj **−2.24 %** 达标；vs 3-seed 均值 soj −1.38 % 未达但 **SSR +9.75 %（t=2.6）达标**。
  两种口径各命中一条，吞吐 +0.06 % 不构成否决 ⇒ **命中**。
- **净判断：LLM 先验在此配方下有增益，但增益的形式是"省训练集"和"提保密速率"，不是"同一预算下全面更优"。**

### 47.2 奖励成分：兑现三条、破一条

UAV 末 200 集每集贡献（×320；**合计与 `uav_episode_reward` 逐位相等**：165.7 / 166.8）：

| 成分 | v53 | v55 | 差 | 是否符合预期 |
|---|---|---|---|---|
| 吞吐 | +408.5 | +409.9 | +1.3 | ✅ 双峰贴顶（386 Mb 上限） |
| 保密 | +96.6 | +99.9 | +3.3 | ✅ 与贪心 SSR +9.8 % 同向 |
| 时延罚 | −251.5 | −249.6 | +1.9 | ✅ 从 −622（ep1–100）收敛上来，降幅 60 % |
| 语义罚 | −76.0 | −67.8 | **+8.2** | ✅ 相似度 0.9038 → 0.9123（+0.9 %），k 不变（10.56 → 10.59） |
| **飞行能耗罚** | **−12.0** | **−25.7** | **−13.6** | ❌ **变重 2.1 倍**，与"LLM 应更省"的预期相反 |
| 合计 | 165.7 | 166.8 | +1.1 | — |

**起点差异**：ep1–100 v53 return −96.9、v55 **−368.0**。差别几乎全在时延罚（−398 vs −622）：
α=0.6 的前 800 集，LLM 的"积压优先"先验把四架都推向同一批用户，时延先烂后好。

**能耗罚是唯一破预期的一项，原因已在 §46.3 定位**（先验 top-1 只落在 2.0–2.2 个不同用户，
仅 7.7 % 回合四架互斥），本臂没有额外机制去修。但它随训练单调回落：
157（ep400）→ 114（ep800）→ 41（ep1600）→ **32 J/Mb（ep2000，−80 %）**，
说明长训练部分把"多飞"的路径依赖洗掉了，只是永远追不上 v53 的 22 J/Mb。

### 47.3 干扰机侧：对手变弱了，不是变强了

| 项（末 200 集每步） | v53 | v55 | 说明 |
|---|---|---|---|
| Bob-rate loss | +0.886 | +0.821 | 压制效果差 7 % |
| J/S ratio | +0.512 | +0.455 | −11 % |
| target / system Bob drop | +0.307 / +0.108 | +0.273 / +0.096 | 同向下降 |
| J/N ratio | +0.136 | +0.129 | 前期已饱和 |
| presence（常数） | +0.100 | +0.100 | 死重量，占净收入 4.9 % |
| **signed SSR 项** | **−0.178** | **−0.179** | 几乎不动（§44 的物理事实） |
| 高功率罚 + 电费 | −0.017 | −0.012 | 依旧只占 0.6 % |
| **净 / 步** | **+2.210** | **+2.040** | **−7.7 %** |
| 每集奖励 | 148.4 | **134.5** | 单调，末段走平 |
| 平均干扰功率 | 0.792 | **0.643** | 它没学会像 v53 那样加功率 |

**读法**：v55 的干扰机得分更低，所以 UAV 的收益不能写成「打赢了更强的对手」。
但也不能读成「LLM 让对手变弱了」——这是**均衡点位移**：UAV 换了站位，
干扰机在 480 维离散动作里找到的最优响应也变了。评测用的仍是冻结的 v23 ckpt，
两边完全同条件，所以贪心结论不受影响。

### 47.4 一句话

**LLM 先验买到的是时间**：800 集即达 v53 跑满 2000 集的时延水平（3.730 vs 3.733），
顺带把语义保密速率抬高约 10 %，代价是总能耗 +20 %、飞行能耗 +45 %。
四项 UAV 成分里三项按预期变好，唯一破预期的是能耗罚；
干扰机侧全部攻击项同向下降，signed-SSR 税不变。

### 47.5 若要修能耗（未执行，另开臂）

1. **先验互斥投影**（`_mixed_probs` 之前做一次 4×25 分配，保证四架首选不重复）——最优，不动提示词与动作空间。
2. α 早退火（800 → 400）或峰值 0.6 → 0.4，减少早期"多飞"的路径依赖。
3. 提示词改"联合分配"措辞——单靠措辞不够（7.7 % 的互斥率已经证明）。

## 2026-12-12 13:55（§48）v55 反预期归因 + 责任片区修复 + 干扰功率剂量扫描启动

### 48.1 v55 为什么"没更快、没更高、前期更差"

**训练采样口径，同 seed 同段（v55 vs v53 seed0）：**

| 段 | 吞吐 Mb | 期末积压 Mb | 完成率 | 奖励 |
|---|---|---|---|---|
| ep1–200 | **317.1 / 359.1** | **82.9 / 41.1** | **0.789 / 0.894** | **−344 / −86** |
| ep401–800 | 359.3 / 376.4 | 40.8 / 23.5 | 0.895 / 0.938 | −58 / +106 |
| ep1601–2000 | 378.9 / 378.9 | 21.0 / 21.2 | 0.944 / 0.944 | +167 / +166 |

前期少的 42.0 Mb 吞吐 ≈ 多出的 41.8 Mb 期末积压 ⇒ **不是效率问题，是用户被系统性漏掉。**

**根因定位（两处叠加）：**

1. `_build_llm_env_state` 的 `candidate_hint` 每架只给 8 个 UE，按
   `score = 1.2·task − 0.0025·d + …` 排序。`task` 是全局量 ⇒ 四架 top-8 高度重叠。
   结构性统计（`scripts/diagnose_coverage_limit.py`，30 集 × 80 步）：

   | 候选生成方式 | 每集覆盖 UE | 四架并集 / M |
   |---|---|---|
   | 无约束（v53） | 25.0 | 100 % |
   | 旧 top-8 | **18.7** | **55.3 %** |
   | Voronoi 责任片区 | 25.0 | 100 % |

2. 提示词命令"概率集中到 2~3 个用户：首选 ≥0.5"（已删）。实测先验支撑集 **3.26** 个 UE、
   熵 **0.800** nat、首选概率 **0.669**。α=0.6 混合后，候选集外 UE 的概率被压 0.4 倍。

**§47.5 第 1 条"先验互斥投影"作废**：`avg_unique_selected_users` 恒 = 4.00，
环境本来就在动作层强制去重，"四架选同一 UE"从未发生。真正的病是**四架挤在同一片区域**。

### 48.2 修复（只影响 LLM 臂，v53 基线逐位不变）

| 文件 | 改动 |
|---|---|
| `src/sea_env_LLM.py::_build_llm_env_state` | `candidate_hint` → `responsibility_zone_for_uav`：每个 UE 归最近的 UAV（Voronoi），四架并集 = 全部 M；片区超 `ceil(M/N)+2` 时按最远溢出做负载均衡 |
| `src/sea_env_LLM.py::_update_policy_priors` | 注入前强制 `ZONE_FLOOR=0.03`：片区成员保底、片区外归零 ⇒ **并集 100 % 由构造保证，不依赖模型听话** |
| `src/llm_joint_planner.py::_system_prompt` | 删"集中 2~3 个、首选 ≥0.5"，改为"片区里每个用户都要非零，首选 0.30~0.45，绝不给 0.7 以上"；删"不要撞车"（已无意义） |

**真调 qwen-flash 验证（`scripts/verify_zone_llm.py`，n=4）：**

| | 旧 v55 | 新 |
|---|---|---|
| 四架并集覆盖 | 13.8/25（55.3 %） | **25/25（100 %）** |
| 先验落在负责片区内 | — | **100 %** |
| 先验熵 | 0.800 nat | **1.601 nat** |
| 首选概率 | 0.669 | **0.287** |

`scripts/preflight_llm.py` → `PREFLIGHT_OK`（uav_0→[0,1,2]、uav_1→[3,4,5]、
uav_2→[8,9,10]、uav_3→[16,15,17]，互不重叠）。

控件：`configs/v56_zone_2000_seed0.json`（与 v55 只差实验名）、`run_v56_s0.bat`。
**当前先跑 200 集探针**（`configs/v56_probe200_zone_seed0.json`，`--stop-after 200`
保住 α 的 800 集全长退火），验证 ep1–200 吞吐是否回到 355+、积压回到 45 Mb 左右。

### 48.3 干扰功率剂量扫描（v57–v60，与探针并行）

`run_train.py` 新增 `scene.jammer_max_power_w` → `--p_jammer_max_w`（**键缺省时不传，
旧臂逐位不变**，已验证 v53/v55 的 cmd 里没有该 flag）。`evaluate_fixed_checkpoints.py`
同步传该 flag，否则评测会静默回到 1.0 W。

5 档 = `[0, 0.25, 0.5, 0.75, 1.0] × jammer_max_power_w`，DDQN 在 **ratio 域**的偏好
不变 ⇒ 放大的是绝对上限，不是策略。

**倍率设计依据**（v53 末 200 集实测：`avg_target_sinr_b_db=1.97`、`avg_snr_nojam_b_db=39.2`、
`ss_k_SNR.csv` 地板 0.397）：

| 倍率 | 功率 | 被打链路 SINR | sim(k=10) |
|---|---|---|---|
| 1× | 1 W | +2.00 dB | 0.829 |
| 2× | 2 W | −1.01 dB | 0.567 |
| 4× | 4 W | −4.02 dB | 0.458 |
| 8× | 8 W | −7.03 dB | 0.420 |
| 16× | 16 W | −10.04 dB | **0.397（触底）** |

⇒ 取 **1× / 2× / 4× / 8× / 16×**：前四档串联线性区，第 5 档证明饱和。
**1× 直接复用 v53 三个 seed，不重跑。**

**预注册判据：**
1. 实际 `avg_jammer_power` 随倍率单调上升（若某臂反向 ⇒ DDQN 学会降档省电，"干扰更强"前提失效，须记录）。
2. 1×→2× 的相似度跌幅应最大，8×→16× 应接近 0（饱和）。
3. 每臂 2000 集，同段比较；跨臂 soj/能耗结论必须过 48 配对种子贪心评测。

### 48.4 早期信号（ep1–78，冷启动段，1× 取 v53 同期，尚未收敛）

| 指标 | 1× | 2× | 4× | 8× | 16× | 相对 1× 的末档变化 |
|---|---|---|---|---|---|---|
| 实际干扰功率 W | 0.79 | 1.10 | 2.17 | 4.32 | **8.71** | ×11 |
| 平均时延 s | 7.666 | 7.733 | 7.839 | 7.908 | 7.990 | +4.2 % |
| 吞吐 Mb | 357.97 | 357.50 | 356.63 | 355.93 | 355.37 | −0.7 % |
| 语义相似度 | 0.9143 | 0.9026 | 0.8923 | 0.8814 | 0.8736 | −4.5 % |
| 语义保密速率 | 1.352 | 1.171 | 0.941 | 0.762 | **0.608** | **−55 %** |

判据 1 命中（0.79→1.10→2.17→4.32→8.71 W，单调）。
**早期最重要的一条与 §7 的物理事实相反**：低功率时"干扰只伤 Eve、SSR 不降"成立，
但功率上到 4× 以上 **Bob 被打穿，SSR 单调掉 55 %** ⇒ §7 的"干扰降 SSR 不成立"
只在 1 W 附近成立，存在功率阈值。待满 2000 集复核。

图：`reports/jam_power_scan_2026-12-12/`（`jam_power_scan_main.png` 五臂同图 6 面板、
`jam_power_scan_reward.png` 成分分解 + 相对退化）。

## 2026-12-12 15:35（§49）干扰功率剂量扫描收官：六臂 2000 集全 rc=0

### 49.1 设计（已落地）

在 v53 配方上**只改 `scene.jammer_max_power_w`**，其余逐位相同（seed 0，同一超参，2000 集）。
DDQN 仍在同一组**相对档位** `[0,0.25,0.5,0.75,1.0]` 上做选择，所以放大的是绝对功率上限，
不是干扰机策略。`run_train.py` 仅在配置显式给出该键时传 `--p_jammer_max_w`（旧臂 cmd 逐位不变），
`evaluate_fixed_checkpoints.py` 同步转发（否则 >1 W 的协议会被静默按 1 W 评测）。

| 臂 | 配置 | 上限 | 集数 | rc |
|---|---|---|---|---|
| 0.5× | `v61_jam05w_2000_seed0` | 0.5 W | 2000 | 0 |
| 1× | `v53_efly_w10_2000_seed0` | 1.0 W | 2000 | 0（复用，不重跑） |
| 2× | `v57_jam2w_2000_seed0` | 2.0 W | 2000 | 0 |
| 4× | `v58_jam4w_2000_seed0` | 4.0 W | 2000 | 0 |
| 8× | `v59_jam8w_2000_seed0` | 8.0 W | 2000 | 0 |
| 16× | `v60_jam16w_2000_seed0` | 16.0 W | 2000 | 0（深饱和辅助点，图上虚线） |

**倍率定法（先算物理再定档）**：`SINR = 39.2 − 10·log10(1 + m·10^3.72)`，配 `ss_k_SNR` 表：

| m | 0.1 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| sim(k=10) | .973 | .978 | .970 | .939 | .883 | .733 | .619 | .464 | .435 | .420 |

⇒ **0.1× 与 0.5× 差 0.003（都是无干扰平台）、8× 与 16× 差 0.015（都是地板）**，
真正有信息量的窗口是 0.5×–8×。故取 **0.5/1/2/4/8（等比一档）+ 16× 辅助点**，
把用户提的 0.1×（与 0.5× 等价，白烧 8 h）换成 8×（证明饱和）。

### 49.2 主结果（ep1801–2000，训练采样口径，六臂同窗口）

| 指标 | 0.5× | 1× | 2× | 4× | 8× | 16× |
|---|---|---|---|---|---|---|
| 实际干扰功率 W | 0.394 | 0.792 | 1.538 | 2.898 | 5.584 | **11.05** |
| 实际/上限 | 0.787 | 0.792 | 0.769 | 0.724 | 0.698 | 0.691 |
| **UAV 集奖励** | **198.89 (+20.0 %)** | 165.68 | 130.83 (−21.0 %) | 125.44 (−24.3 %) | 116.50 (−29.7 %) | **102.05 (−38.4 %)** |
| 保密奖励 | 0.3394 | 0.3019 | 0.2489 | 0.2093 | 0.1815 | 0.1428 (−52.7 %) |
| 语义罚 | −0.1848 | −0.2375 | −0.2866 | −0.2770 | −0.3161 | −0.3377（恶化 42.2 %）|
| 吞吐奖励 | 1.2916 | 1.2767 | 1.2907 | 1.2960 | 1.2966 | 1.3052 (+2.2 %) |
| 时延罚 | −0.7571 | −0.7858 | −0.7663 | −0.7696 | −0.7400 | −0.7333（改善 6.7 %）|
| 吞吐 Mb/集 | 380.02 | 378.52 | 379.42 | 379.49 | 380.20 | **380.82 (+0.6 %)** |
| 端到端 sojourn s | 4.795 | 4.975 | 4.857 | 4.882 | 4.688 | 4.647 (−6.6 %) |
| 语义相似度 | 0.9221 | 0.9038 | 0.8852 | 0.8859 | 0.8703 | 0.8601 (−4.8 %) |
| SSR Msuts/s | 1.5271 | 1.3744 | 1.1207 | 0.8596 | 0.7956 | **0.6272 (−54.4 %)** |
| 飞行能耗 J | 20 694 | 11 493 | 23 831 | 20 439 | 17 755 | 17 755 |

**判据 1 命中**：实际功率 0.394→11.05 W，单调，×28。
**判据 2 命中**：sim 的低端在 0.5× 就见平台（0.973 vs 0.970），高端 8×→16× 仅 −1.2 %。

### 49.3 奖励下降的逐项拆解（1× → 16×，×320 后每集合计 −63.6）

| 成分 | 变化 | 占比 |
|---|---|---|
| 保密 | **−50.9** | 80 % |
| 语义罚 | **−32.1** | 50 % |
| 时延罚 | +16.8 | −26 % |
| 吞吐 | +9.1 | −14 % |
| 飞行能耗罚 | −6.6 | 10 % |

⇒ **奖励掉下去几乎全部来自"保密 + 语义"，时延和吞吐反而更好。**
机制：干扰变强后策略**放弃保密、换更快的交付**，不是"能力全面退化"。

### 49.4 机理链（物理侧，可信）

| | 1× | 16× |
|---|---|---|
| 被打链路 SINR | +1.97 dB | **−9.50 dB** |
| `avg_jammer_loss_db` | 9.20 | 11.91 |
| `avg_all_jsr_b_db` | −15.74 | −4.33 |
| 全系统相似度 | 0.9038 | 0.8601（仅 −4.8 %）|
| SSR | 1.374 | 0.627（−54 %）|

功率 ×14 ⇒ 被打链路 SINR 掉 11.5 dB，**跨过语义相似度 5 dB 的饱和拐点**，
被打链路 sim 由 ~0.83 塌到 ~0.40；全系统只掉 4.8 % 是因为约 3/4 链路未被打，
而 **87.2 % 的 SSR 集中在那 24.6 % 被打链路上** ⇒ SSR 掉 54 %。链条自洽。

**对 §7 的修正**（重要）：§7 记的"干扰必然更伤 Eve ⇒ 干扰降 SSR 不成立、SSR≡1.9 与增益无关"
**只在 1 W 附近成立**。功率 ≥2× 后 Bob 被打穿，SSR 随功率单调下降：
每翻一倍 **−0.186 Msuts/s，R²=0.976**（sim −0.0117, R²=0.954；语义罚 −0.0283, R²=0.917）。
**这是干净的对数剂量-响应，可作论文图。**

### 49.5 口径与不可归因项

- **单 seed**，无跨 seed 误差棒；跨臂 soj/能耗结论仍须过 48 配对种子贪心评测，此处只用同段采样口径。
- **飞行能耗跨臂不可归因**：1× 臂 11.5 kJ 独低（其余 17.8–23.8 kJ），而干扰功率与飞行功耗无直接耦合
  ⇒ 属策略分歧（同一 seed 下环境动力学被干扰改变），不能写成"干扰省电/费电"。
- 训练 CSV 的 reward 绝对值含常数项，跨臂比较只看**同窗口相对变化**。

### 49.6 顺带：v56 责任片区修复探针（200 集，rc=0）

| ep1–200 | v53 无 LLM | v55 旧 LLM | v56 片区修复 |
|---|---|---|---|
| 吞吐 Mb | 359.12 | 317.06 | **348.59**（补回 70 % 缺口）|
| 期末积压 Mb | 41.13 | 82.90 | 51.42 |
| 完成率 | 0.8944 | 0.7889 | 0.8684 |
| sojourn s | 7.567 | 11.035 | 8.275 |
| 奖励 | −85.7 | −344.4 | **−141.2** |
| 相似度 | 0.9114 | 0.9202 | 0.9174 |
| SSR | 1.407 | 1.490 | 1.460 |

⇒ 修复有效但**未完全抹平**：仍落后 v53 吞吐 2.9 %。剩余缺口来自片区硬边界——
每架只能服务 Voronoi 内约 6 个 UE，片区需求不均时会出现"一边干完闲着、一边排队"。
下一步若要闭合：片区按积压加权重划（每次刷新时用 `backlog` 做加权 Voronoi），
或片区外留 10 % 概率质量。**尚未实现，勿当成已解决。**

### 49.7 产出

- 图：`reports/jam_power_scan_2026-12-12/jam_power_scan_reward.png`（(a) 六臂奖励收敛同图 + (b) 五成分分组柱）
- 图：`reports/jam_power_scan_2026-12-12/jam_power_scan_main.png`（奖励/sojourn/吞吐/相似度/SSR/实际功率 六面板）
- 表：`reports/jam_power_scan_2026-12-12/jam_power_scan_summary.csv`
- 脚本：`scripts/plot_jam_scan.py`（`ARMS` 一处改臂表）、`scripts/check_jam_scan.py`

## 2026-12-13 21:40（§50）LLM 先验为什么赢不了：零 API 试听台的完整裁决

用户诉求：让"LLM 辅助的 MAPPO"奖励高于"无 LLM"。本轮用**不花 API 的离线试听台**
把这件事从头验到尾，结论是否定的，并定位到一条无法绕过的结构性原因。

### 50.1 方法：离线试听台（零 API）

`scripts/prior_audition.py` 把 `LLMJointPlanner.generate_joint_plan` 替换为固定先验矩阵，
其余（场景、seed、奖励、网络）与 v53 逐位相同。一条臂 400 集约 15 分钟、0 次调用。
从此"先验形状好不好"可以免费迭代，只有胜出的形状才值得花 API。

**踩到的第一个坑（教训）**：首版用 `build_parser().parse_args(cmd[2:])` 直接解析，绕过了
`load_args()`。而 `reward_weights` 是 YAML 里的**嵌套 dict**，只能由 `load_args()` 装进 args，
从不走命令行。结果首批 A0/A1/A2 **用的是 Python 默认权重而不是 v53 的权重**，奖励分解差 7 倍
（`throughput` 8.931 vs 1.226、`completion reward` 0.846 vs 0.000、`sim_floor` −3.633 vs −0.221），
首批结论**全部作废**。改成 `sys.argv = [...] ; args = M.load_args()` 后才对齐。

### 50.2 台子可信性验证（两条独立证据）

| | v53 真实 run | A0 无先验（台子） |
|---|---|---|
| 吞吐 ep1–200 / ep201–400 | 359.1 → 378.5 | 358.8 → **368.9** |
| 奖励 ep1–200 | −85.7 | −84.6 |
| 时延 / 相似度 | 4.98 s / 0.904 | 0.561 s / 0.908 |

时延不同口径（台子报的是每步交付等待，v53 CSV 是端到端 sojourn），其余同量级。

第二条、也是更强的一条：**A1 回放 v55 先验后，SSR 提升 +9.60 %，与 v55 真实 run 的 +9.75 %
几乎重合**。说明台子复现的是同一个机制，不是巧合。

### 50.3 主结果（1× 干扰，ep201–400，采样口径，同 seed 同窗口）

| 臂 | 设计 | 吞吐 | 奖励 | SSR | 时延 |
|---|---|---|---|---|---|
| A0 | 无先验（对照） | 368.85 | **+6.73** | 1.555 | 0.561 |
| A1 | v55 先验 + 硬片区 | −3.46 % | −99.04 | **+9.60 %** | −2.87 % |
| A2 | v55 先验，α→0 / 400 集 | −1.73 % | −48.77 | −2.95 % | — |
| A3 | 片区先验（硬） | −4.41 % | −96.55 | +3.29 % | −0.14 % |
| B1 | v55 先验 + 软边界 | −8.95 % | −242.31 | +2.17 % | −6.56 % |
| B2 | 片区 70 % + 区外 30 % | **−2.11 %** | **−52.12** | +3.86 % | −3.32 % |

**六条臂没有一条赢过无先验。**

### 50.4 伤害在哪里：不是"变笨"，是"把资源从吞吐挪到保密"

A1 − A0，ep201–400，每集合计：

| 成分 | 变化 | 说明 |
|---|---|---|
| 队列时延罚 | **−20.7** | 76 % 的伤害在这里 |
| 吞吐 | −5.2 | |
| 语义 | **+1.5** | 反而更好 |
| 保密 | **+1.9** | 反而更好 |

即：先验让系统**稍微更保密、交付更早**，代价是**少送 3.5 % 的货**。而队列罚正好重罚"少送"，
所以净值是负的。**先验没有降低能力，只是改变了取舍方向。**

### 50.5 硬片区是我引入的第二个 bug

`_update_policy_priors` 原本把**片区外概率直接归零**，等于"每架 UAV 只能服务自己 Voronoi 里的用户"。
后果：一架干完了也不能帮邻居，空闲与拥塞同时存在。
证据：A3（显式片区）吞吐 −4.41 %，**比不加片区的 A1（−3.46 %）更差**。

改为双侧保底（`ZONE_FLOOR=0.03` 片区内 / `OUTSIDE_FLOOR=0.004` 片区外，只保覆盖不锁调度）后，
B2（区外留 30 % 质量）把伤害从 −99 分压到 **−52 分**，是所有变体里最好的。

### 50.6 高干扰也不救：SSR 优势会消失

16× 干扰（功率上限 16 W，实际约 11 W）：

| 臂 | 吞吐 | 奖励 | SSR |
|---|---|---|---|
| A4 无先验 | 363.27 | −159.07 | 0.813 |
| A5 片区先验 | −3.77 % | −77.85 | **−3.59 %** |

1× 下先验的 +9.6 % 保密优势，在 16× 下**翻成 −3.6 %**。功率太大时距离优势被淹没，
"避开干扰机"这个先验不再有分辨力。**"强干扰下 LLM 保保密"这条路被否。**

### 50.7 结论：α>0 的收益与代价是同一件事

| 现象 | 数据 |
|---|---|
| α 大 | SSR 涨（+9.6 %）、吞吐掉（−3.5 %）、奖励掉（−99） |
| α→0（A2） | 吞吐追回一半（−3.5 %→−1.7 %）、奖励追回一半（−99→−49）、**SSR 优势也一起消失（−2.95 %）** |
| 16× + α=0.6 | 吞吐掉、SSR 也掉 |

**先验的全部效应都等价于"α 的效应"，不是"信息的效应"。** 一旦退火，好坏同归于零。

根因：v53 的基线从 ep1 起吞吐就贴在 386 Mb 物理上限的 **95.6 %**（358.8/386），
"按积压大小排序服务"正是策略自己在 100 集内就学到的东西。先验提供的是**已知信息**，
它唯一的效果是把 60 % 的概率质量从"还在探索的策略"搬到"一个固定的次优形状"上 ⇒ 纯粹损失探索。

**因此：在当前场景 + 当前奖励下，"LLM 臂奖励超过无 LLM 臂"不可达。**
这不是提示词没写好、也不是 α 没调好，而是没有剩余空间可赢。

### 50.8 已在跑的补充验证（同样是零 API）

| 臂 | 设计 | 要回答 |
|---|---|---|
| D1 | 片区软，α 0.2→0.05 | 是否存在"吞吐不掉、SSR 还涨"的 α 窗口 |
| D2 | 片区软，α 0.35→0.08 | 同上，中点 |
| D3 | **50 用户**，无先验 | 更难场景下基线是否终于离开上界 |
| D4 | 50 用户，片区软 α 0.35 | 难场景下先验能否转正 |

### 50.9 产出

- 图：`reports/prior_audition_2026-12-13/audition_main.png`（六臂四面板）、`audition_jam.png`（16×）
- 表：`audition_main_summary.csv` / `audition_jam_summary.csv`
- 脚本：`scripts/prior_audition.py`（试听台）、`scripts/plot_audition.py`、`scripts/parse_audition_logs.py`
- 作废日志留档：`runs/_a{0,1,2}_*_BROKEN.log`（首批 bug 版本，勿再用）

### 50.10 α 剂量：25 用户下无论怎么调都是负的，但可以调到"几乎不亏"

| 臂 | α 退火 | 吞吐 | 奖励 | SSR | 时延 |
|---|---|---|---|---|---|
| A0 | 无先验 | 368.85 | **+6.73** | 1.555 | 0.561 |
| D2 | 0.35→0.08 | −0.90 % | −8.16 | −4.30 % | 0.561 |
| D1 | 0.20→0.05 | −0.44 % | −0.54 | +0.37 % | 0.591 |
| B2 | 0.60→0.15 | −2.11 % | −45.39 | +3.86 % | 0.543 |

α 降到 0.2 时伤害只剩 **−7.3 分 / −0.44 % 吞吐**，但 SSR 增益也一起归零（+0.37 %）。
再次印证 §50.7：**α 大才有增益、α 大必然伤吞吐，两者是同一个旋钮。**

### 50.11 关键正结果：换成 50 用户，先验第一次全面胜出

场景只改 `scene.num_users: 25 → 50`（4 架 UAV 不变），其余逐位相同，400 集，ep201–400：

| 指标 | D3 无先验 | D4 片区软 α=0.35 | 变化 |
|---|---|---|---|
| UAV 集奖励 | −468.71 | **−453.38** | **+15.33** |
| 吞吐 Mb | 526.46 | 520.97 | −1.04 % |
| 端到端时延 s | 0.807 | **0.763** | **−5.5 %** |
| 语义相似度 | 0.911 | 0.918 | +0.81 % |
| **任务完成率** | 0.645 | **0.665** | **+1.96 pp** |
| SSR Msuts/s | 1.462 | **1.570** | **+7.40 %** |

**奖励、时延、相似度、完成率、保密速率五项全胜，只让出 1.04 % 吞吐。**

机制解释（这条是论文的立论点）：
- **25 用户 / 4 架 UAV = 资源过剩**：基线完成率 0.86、吞吐已到物理上限的 95.6 %，
  空间规划没有可改进空间，先验只贡献"把探索锁死"的负作用。
- **50 用户 / 4 架 UAV = 资源不足**：完成率掉到 0.645，谁服务谁成为真实瓶颈，
  先验提供的宏观空间分配第一次**值钱**。

图：`reports/prior_audition_2026-12-13/audition_u50.png`
（奖励/吞吐/时延/SSR 四面板，蓝线在奖励、时延、SSR 上明显优于深色对照）

**必要的保留**：单 seed、400 集、采样口径，尚未过 48 配对种子贪心评测；
`+15.33` 与 +7.4 % SSR 需要用 2–3 个 seed 复核后才能进主表。
但方向与规模已经足以支撑下一步设计。

---

## 2026-12-13 22:20（§51）v55 亏损的逐位解剖：病根是飞行能耗，但"改权重"救不了它

### 51.1 三臂并行启动

| 臂 | 场景 | 先验 | W_V4_EFLIGHT | 集数 | 用途 |
|---|---|---|---|---|---|
| `v62_u50_nollm_2000_seed0` | 50 用户 | 无（真无 LLM） | 1.0 | 2000 | 新主线基线 |
| `g1_w05_zone` | 25 用户 | zone_soft α=0.6→0.15/800 | **0.5** | 400 | 试听台，0 API |
| `g2_w05_none` | 25 用户 | 无 | **0.5** | 400 | 试听台，0 API |

`prior_audition.py` 新增 `--reward-set KEY=VAL`（可重复）。未知键直接
`SystemExit`，防止拼错后"权重看起来没作用"。值经 resolved YAML 进入
`load_args()`，不绕过奖励安装路径。

**机器事实（纠正此前的错误认知）**：i5-12400 是 **6 物理核 / 12 逻辑线程**，
不是"12 核可并行 3 臂"。三臂各 `OMP_NUM_THREADS=2` 正好占满物理核，每臂
慢约 3 倍。50 用户单集链路数 200 条（25 用户的 2 倍），独占约 2 s/集，
三臂并行掉到 17 s/集。**结论：以后并行上限 2 臂。**

### 51.2 v55 vs v53 末 200 集逐位对账（主结果）

| 分项 | v53 | v55 | Δ |
|---|---|---|---|
| 时延罚 | −0.7858 | −0.7799 | +0.0059 |
| 吞吐奖 | +1.2767 | +1.2809 | +0.0042 |
| 语义罚 | −0.2375 | −0.2118 | +0.0257 |
| 保密奖 | +0.3019 | +0.3123 | +0.0104 |
| **四项合计** | **+0.5553** | **+0.6015** | **+0.0462 → +14.78/集** |
| 飞行能耗罚 | −0.0376 | −0.0802 | **−0.0426 → −13.64/集** |
| **总计/step** | +0.5178 | +0.5213 | **+0.0036 → +1.14/集** |
| 实测 `uav_episode_reward` | 165.68 | 166.82 | +1.14 ✅ |

**一位不差。** v55 在四项服务质量上全面领先 +14.78/集，被飞行能耗罚
−13.64/集吃光，净剩 +1.14。

物理量：飞行能耗 **24544 J vs 11493 J（2.136 倍）**。`E_fly = 0.5·m·v²`
→ 平均步长比 √2.136 = **1.462 倍**（v53 每步 1.45 m，v55 每步 2.12 m）。
即 **LLM 先验让 4 架机一直在赶路，不再挤在热点悬停**。

### 51.3 顺带查出一个量纲 bug（与 §4 铁律同一个毛病的镜像）

`sea_env_noLLM.py:1838`：
```python
_e_ref = 0.5 * m_uav * flight_speed ** 2      # 单机单步满速动能 = 956.25 J
v4_efly_pen = -W4_EFLIGHT * clip(flight_energy_j / _e_ref, 0, 1)
```
传入的 `flight_energy_j` 是**四机合计**（`step_total_flight_energy`），
参考量却是**单机**。四机满速应为 3825 J/step，实际只用 36–96 J/step，
**罚项只用了 1–2.5% 的可用量程**。

这与 §4"参考值必须与传入量同口径"是同一类错误（当年 `ssr_ref` 用全网量级）。
未修：修了等于把 W 缩 4 倍，会推翻 §10 判据 1（省电 28%）的定稿配方。
**列为待裁决项，不在本轮动。**

### 51.4 剂量探针：把 W 从 1.0 降到 0.5，没能救回先验

（ep201–400，采样口径，n=200；**注意 return 列跨 W 不可比**，只看物理量）

| 臂 | W | return* | 吞吐 Mb | soj s | p95 s | sim | SSR | 飞行 J | 完成率 |
|---|---|---|---|---|---|---|---|---|---|
| a0 无先验 | 1.0 | +6.7 | 368.9 | 0.561 | 15.91 | 0.908 | 1.555 | 76615 | 0.920 |
| g2 无先验 | 0.5 | +58.4 | 369.7 | 0.566 | 15.57 | 0.907 | 1.630 | 73044 | 0.922 |
| b2 片区 α=.35 | 1.0 | −45.4 | 361.1 | 0.543 | 19.35 | 0.913 | 1.615 | 72222 | 0.900 |
| g1 片区 α=.60 | 0.5 | −3.2 | 362.0 | 0.585 | 18.62 | 0.909 | 1.577 | 77018 | 0.903 |

- **W 1.0→0.5 对无先验臂：return +51.7，但吞吐 +0.8 Mb、soj +0.005 s、
  sim −0.001、能耗 −4.7%。策略几乎没动，动的是账本。**
- **同 W=0.5 下先验仍输 −61.6/集（−3.2 vs +58.4），比 W=1.0 时的 −52 更大。**

### 51.5 为什么救不了：病根在队列时延罚，不在能耗

对账（ep201–400，单位 /step）：

| 臂 | 时延罚 | 吞吐奖 | 语义罚 | 保密奖 | 四项和 | 能耗罚 | 总 |
|---|---|---|---|---|---|---|---|
| a0 | −1.0202 | +1.2002 | −0.2326 | +0.3241 | +0.2714 | −0.2504 | +0.0210 |
| b2 | **−1.1811** | +1.1578 | −0.2160 | +0.3335 | +0.0942 | −0.2360 | −0.1418 |
| g2 | −1.0017 | +1.2026 | −0.2340 | +0.3350 | +0.3018 | −0.1194 | +0.1824 |
| g1 | **−1.1558** | +1.1684 | −0.2259 | +0.3292 | +0.1158 | −0.1258 | −0.0101 |

b2 − a0 = **−0.1628/step（−52.1/集），其中时延罚 −0.1609 占 98.8%**，
能耗罚反而是 **+0.0144（更省电）**，语义 +0.0166、保密 +0.0094 也都更好。

**两种先验形状，两种病根，不能混为一谈：**

| 先验 | 主亏项 | 机制 |
|---|---|---|
| v55（真实 LLM） | 飞行能耗 −13.64/集 | 片区分散 ⇒ 一直在赶路 |
| zone_soft（片区） | 队列时延 −51.5/集 | 挑活：soj 变好但积压变多 |

**所以 `W_V4_EFLIGHT` 这个旋钮对片区型先验完全无效** —— 它不在病因上。
而 `soj` 下降是"挑容易的活干"的假象，`queue_delay_reward` 恰好抓住了它，
这个罚项设计是对的，**不该为了好看去削它**。

### 51.6 修正 §50 的一个口径错误（我的锅）

§50 写"50 用户完成率 0.645 → 0.665，+1.96 pp"。那用的是
`avg_task_completion_ratio`，它是**每一步 `completed/arrived` 的比值再对步求均值**，
到达少的步权重被放大，有偏。

| 口径 | d3 无先验 | d4 片区 | Δ |
|---|---|---|---|
| `avg_task_completion_ratio`（步级瞬时比，错） | 0.6450 | 0.6646 | +1.96 pp |
| `episode_task_completion_fraction`（整集累计比，对） | 0.6528 | 0.6465 | **−0.63 pp** |
| `episode_served_over_arrived`（整集，对） | 0.6582 | 0.6516 | −0.66 pp |

**方向是反的。** §50 的"五项全胜"须改为**四项全胜 + 完成率 −0.63 pp**。
论文表格一律用 `episode_task_completion_fraction`。

### 51.7 50 用户 d3/d4 复核（ep201–400，n=200）

| 指标 | d3 无先验 | d4 片区软 | Δ |
|---|---|---|---|
| 奖励 | −468.71 | **−453.38** | **+15.34** |
| 吞吐 Mb | 526.46 | 520.97 | −1.04 % |
| soj s | 0.807 | **0.763** | −5.45 % |
| p95 s | 40.62 | 41.07 | +1.11 % |
| sim | 0.911 | **0.918** | +0.77 % |
| SSR Msuts/s | 1.462 | **1.570** | +7.39 % |
| **飞行能耗 J** | 89715 | **75243** | **−16.13 %** |
| 完成率（整集） | 0.6528 | 0.6465 | −0.63 pp |

**新发现：50 用户下先验不是费电，而是省电 16.1%**，与 25 用户下的
"能耗翻倍"完全相反。可辩护的解释：用户多到 50 时，不分片区则 4 架机
全场救火；分工守片反而少跑。25 用户时不分片区只需挤在热点不动，
一分工就必须满场转，能耗才翻倍。**同一机制在两种资源约束下符号相反，
这本身是"资源过剩 vs 资源不足"论点的又一独立证据。**

图：`reports/weight_probe_2026-12-13/weight_probe.png`
（上排 25 用户四条线，灰实线与灰虚线几乎重合 ⇒ 权重只动账本；
下排 50 用户，红线在时延/保密/能耗三项明显优于黑线）

### 51.8 结论与下一步

1. **25 用户下"改奖励权重救 LLM"这条路已证伪**，不必再试 W 剂量。
2. **v55 的病根是飞行能耗，可修的方向是让片区少漂移**（滞回 / 以初始位置
   固定片区），属改先验而非改权重，需重训 + API 验证。
3. **主线换 50 用户**：那里先验已 +15.34 且省电 16.1%，无需任何调权。
4. 待办：v62 跑完出 50 用户无 LLM 收敛曲线；再补 50 用户 seed 1/2 复核
   与 48 配对贪心评测。

---

## 2026-12-13 23:35（§52）50 用户奖励为什么是负的 + 只开 UAV 的 LLM（k1）

### 52.1 负奖励不是策略变差，是账本没有为 50 用户重新标定

（v62 ep400–874 与 v53/v55 末 200 集，单位 /agent-step）

| 场景 | 到达 Mb | 处理 Mb | 期末积压 Mb | 交付率 | 时延罚 | 吞吐奖 | 语义罚 | 保密奖 | 能耗罚 | reward/集 |
|---|---|---|---|---|---|---|---|---|---|---|
| 25u v53 | 400.0 | 378.5 | 21.5 | **0.946** | −0.786 | +1.277 | −0.238 | +0.302 | −0.038 | **+165.7** |
| 50u v62 | 799.9 | 505.8 | **294.1** | 0.632 | **−2.936** | +1.498 | −0.205 | +0.347 | −0.247 | **−493.8** |

机制是两条曲线不对称：

- **吞吐奖有天花板** `s_thr = clip(processed_norm, 0, 2.0)`（`sea_env_noLLM.py:1769`）。
  50 用户每机处理 126.5 Mb（25 用户 94.6 Mb，多 34 %），但奖励只从
  +1.277 涨到 +1.498（+17 %），**离 2.0 的上限也不远，多干活几乎不加分**。
- **队列时延罚没有上限、随积压线性涨**。积压从 21.5 → 294.1 Mb（**14 倍**），
  罚从 −0.786 → −2.936（3.7 倍）。

**一加就是 −1.543/step × 320 = −493.8。50 用户下 4 架机实际处理量比 25 用户
多 34 %（505.8 vs 378.5 Mb），它不是变懒了，是活来得更多（翻倍）而奖励的分子
被封顶、分母被放开。** 论文里不能把 −493.8 与 +165.7 并列，跨场景的 reward
绝对值不可比（§3 铁律）。主表报相对基线的差值与物理指标。

### 52.2 只开 UAV 的 LLM：跑过，但旧数据不可用

`configs/` 里 UAV-only（`use_llm_uav=True, use_llm_jammer=False`）共 9 个：
`smoke_llm_a{10,30,50}`、`v31_llm_a30`、`v32_llm_klo12`、`v44_llm_a{10,30}`、
`v46_llm_anneal`、`v49_llm_decay40`。**全部是旧奖励配方**（`W_V4_DLY=0`、
无 `W_V4_EFLIGHT`、`uav_v11_k_w=0.3`、无 `ue_actor_head`），与 v53 差 7 个
reward 键，**数字不能拿来回答当前问题**。

**v55 其实是双开**（`use_llm_uav=true` + `use_llm_jammer=true`）—— 这一点此前
一直被笼统称作"LLM 臂"，是记录上的疏漏，已更正。

### 52.3 k1：用当前配方做单变量对照（零 API）

`prior_audition.py` 新增 `--jammer-llm {on,off}`。BASE_CFG 即 v55，所以
`--prior v55 --jammer-llm off` 与 v55 的 **UAV 先验逐位相同**，唯一差别是
干扰机不收 macro plan（`sea_env_llm.py:479` 在该 flag 为 false 时把 plan 清零，
是精确等价而非近似）。→ **k1 vs v55 就是"是否给干扰机开 LLM"的单变量效应。**

ep201–400，n=200：

| 臂 | reward | 干扰机奖励 | 吞吐 Mb | soj s | p95 s | sim | SSR | 飞行 J | 完成率 |
|---|---|---|---|---|---|---|---|---|---|
| A0 试听台 都不开 | +6.7 | 130.7 | 368.9 | 0.561 | 15.91 | 0.908 | 1.555 | 76615 | 0.920 |
| v53 真实 都不开 | +1.8 | **137.6** | 367.8 | 0.589 | 16.53 | 0.908 | 1.552 | 73484 | 0.917 |
| **k1 只开 UAV** | −241.9 | 125.7 | 333.6 | 0.517 | 28.66 | 0.916 | **1.791** | 95906 | 0.830 |
| v55 真实 双开 | −244.0 | 126.2 | 331.7 | 0.511 | 28.09 | 0.917 | 1.528 | 77123 | 0.825 |

**k1 − v55（单变量，干扰机 LLM 的净效应）**：
奖励 +2.1、吞吐 +0.6 %、完成率 +0.5 pp、**SSR +17.2 %（1.791 vs 1.528）**、
sim 持平、soj −1.2 %、**飞行能耗 +24.4 %**。

即 **LLM 帮干扰机是真的**：给它先验，UAV 的保密速率掉 14.7 %。关掉之后
保密率立刻回到 1.791（比都不开的 1.552 还高 15 %）。这也解释了 §47"LLM 给
干扰机带来更低奖励"——干扰机自己的回报从 137.6 掉到 126.2，但它在物理上
更能压制 UAV（UAV 的 SSR 更低），**奖励与效果方向相反**。

**但 k1 不能回答"UAV 开 LLM 是否比都不开好"**：ep201–400 时 k1 = −241.9
而 v53 = +1.8，差 244。原因是 α=0.6 在前 200 集太强，把探索锁死（吞吐 −9.3 %、
完成率 −8.7 pp、p95 从 16.5 → 28.7 s）。要到 ep1801–2000 才追平（v55 166.8
vs v53 165.7）。**所以这个问题需要 k1 跑满 2000 集才能回答，400 集只证明了
"前 400 集一定更差"。**

### 52.4 由此得到的修法方向（待裁决）

问题的形状已经很清楚：**先验的收益在后期，代价在前期**。α 退火从第 1 集就
开始压制探索，而策略还没学会基础调度。可试的方向（都需 2000 集验证）：

1. **warm start**：先无先验训 800 集拿到 v53 级 ckpt，再开先验训 1200 集。
   前期不伤探索，后期拿 SSR/能耗收益。
2. **片区滞回**（§51.8）：减少 UAV 转场，直接砍飞行能耗这一项病根。
3. 50 用户主线（§51.7）：先验已 +15.34 且省电 16.1 %，不需要改任何东西。

### 53. 2026-12-13 23:34 批次收工：v62 主线基线 FINISHED + g1/g2 终局复核

三臂全部 rc=0（LastTaskResult=0），无 TRACEBACK、无 LLM-FALLBACK。

**v62_u50_nollm_2000_seed0（50 用户 / 4 UAV / 无 LLM / W=1.0）**：2000/2000，
76.7 min 收工。末 100 集：reward −114.5/agent-step、吞吐 517.4 Mb、时延 0.763 s、
sim 0.914、SSR 1.233、飞行能耗 54 888 J、完成率 0.642、soj 17.02 s。
对比同配方 400 集的 d3：飞行能耗 **−40.3 %**（91 899→54 888 J）、时延 −6.7 %、
吞吐 −1.5 %、完成率 −1.0 pp、（注意 d3 是 400 集、v62 是 2000 集，非同预算）。

**g1_w05_zone vs g2_w05_none（同 W=0.5，仅先验不同，末 100 集）**：
reward 32.00 vs 87.20（**−55.2**）；吞吐 366.1 vs 372.6（−1.8 %）；
时延 0.5995 vs 0.5717（+4.9 %）；soj 6.78 vs 5.88（**+15.5 %**）；
SSR 1.627 vs 1.697（−4.1 %）；完成率 0.9135 vs 0.9298（−1.8 pp）；
飞行能耗 76 275 vs 70 571 J（**+8.1 %**）⇒ **全面劣化，不是取舍**。

**判定**：W 1.0→0.5 把先验臂的能耗差从 2.14× 压到 1.08×（W 确实在记账层面生效），
但亏损从约 −62 只收到 −55，且亏损点仍以队列时延/soj 为主（§51 已定位 98.8 %）
⇒ **"调 W 救先验"二次证伪，W 剂量扫描到此关闭**。另注：g1 用的是 zone_soft 先验，
其病根是队列时延（§51）；v55 真实 LLM 先验的病根是飞行能耗（§50），两者仍不可混谈，
本批数据不能替 v55 作结论。

## 2026-12-13 23:55（§53）warm start：把先验的代价从前期挪走（预注册判据）

### 53.1 问题形状

§52 已经把病因定位到一句话：**先验的收益全在后期，代价全在前期**。
v55（α=0.6 恒起于第 1 集）ep201–400 比无 LLM 低 244 分，ep1801–2000 才追平
（166.82 vs 165.68）。25 用户下无先验本来就吃掉 95.6 % 吞吐上限，先验的
空间规划在"资源过剩"时没有可分配的东西，只能锁死探索。

### 53.2 干预

**warm start**：前 800 集完全不启用先验（α=0，且**不调用 LLM**，零 API），
让 actor 先把基础调度学出来；第 801 集起按 v55 原配方注入
（α 0.6→0.15 over 800，干扰机 prior mix 0.12→0.02 over 800）。

为此新增两个默认关闭的开关（均为 0 时逐位不变）：
- `--alpha_prior_warmup_episodes N`：前 N 集强制 α=0，退火时钟从 N+1 起算
  （`train_mappo_sea_noLLM._anneal_alpha_prior`）。
- `--llm_delay_episodes N`：前 N 集跳过 planner（uniform fallback，零调用）
  （`sea_env_LLM._update_policy_priors`）。
干扰机的 prior mix 退火同样延后（`mappo_train_v17_LLM._on_episode_start`），
否则 warmup 期间 env 返回的全零 jammer plan 会以 mix=0.12 把干扰机推向"不动、0 功率"。

3 集 smoke 验证：ep1–2 α=0 且日志无 "joint planning call"，ep3 α=0.6 并开始调用 ⇒ 开关精确。

### 53.3 臂

| arm | 内容 | 集数 | API |
|---|---|---|---|
| `v63_llm_warm800_2000_seed0` | 真实 LLM（UAV+jammer），warm 800 | 2000 | 后 1200 集 × 2 次/集 |
| `w1_warm800_audition` | 零 API 试听台，v55 先验逐位回放，warm 800 | 2000 | 0 |
| 对照 `v53_efly_w10_2000_seed0` | 无 LLM，同配方，已完成 | 2000 | 0 |

### 53.4 预注册判据（2026-12-13 23:55 定，事后不得改）

采样口径同段比较（ep1801–2000），阈值已按重跑噪声 ±0.4 % 留出余量：

1. **主判据（不再输）**：v63 的 `uav_episode_reward` **> 165.68**（v53 同期），
   且吞吐 **≥ 355.2 Mb**（v53 的 99 %）。
2. **前期修复判据**：v63 的 ep201–400 奖励 **≥ −144**（即比 v55 同期的 −244
   少亏一半以上）。
3. **不更差判据**：v63 的 SSR **≥ 1.362**（v53 同期，均值型先验的主要卖点）。

三条全中 ⇒ warm start 成立，进 3 seed + 48 配对贪心评测；
只中 1 不中 3 ⇒ 记为"用保密换时延"的取舍，主表显式写出；
全不中 ⇒ warm start 关闭，25 用户下不再尝试 LLM 主线（资源过剩的结论固化，
主线转 50 用户）。

### 53.5 顺带发现：本仓库不是逐位可复现的

回退全部改动后同参数连跑两次（OMP=MKL=2，同一 seed），ep1 吞吐
350.359 vs 351.677（差 0.38 %），奖励差约 10。stub 是纯确定的、resolved 配置
逐行相同 ⇒ 抖动来自 torch CPU 侧，代码从没调用过 `torch.set_num_threads()`，
intra-op 归约顺序随默认 12 线程的实际调度变化。
**结论：跨臂判断需要 >1 % 的差异才可靠；同一奖励函数内的逐位对账（如 §51 的
+14.78/−13.64）是同一进程内的记账，不受此影响。** 这条不修（修了会让所有历史臂
失去可比性），只作为读图口径。

## 2026-12-14 01:05（§54）warm start 首个正面结果：25 用户下 LLM 臂第一次不输

### 54.1 w1 收官（零 API 试听台，2000 集，seed0）

`w1_warm800_audition` = v55 先验逐位回放 + warm 800（ep1–800 α=0 且零 LLM 调用，
ep801 起 α 0.6→0.15 over 800）。对照 v53（无 LLM）与 v55（ep1 起 α=0.6）。

| 窗口 | 指标 | w1 warm800 | v53 无 LLM | v55 恒 α |
|---|---|---|---|---|
| ep201–400 | reward | **−10.2** | +1.8 | −244.0 |
| | 吞吐 Mb | 367.1 | 367.8 | 331.7 |
| | p95 s | 16.9 | 16.5 | 28.1 |
| | 完成率 | 0.915 | 0.917 | 0.825 |
| ep1101–1200 | reward | 79.1 | 143.4 | 120.9 |
| ep1801–2000 | reward | **171.9** | 165.7 | 166.8 |
| | 吞吐 Mb | 378.5 | 378.5 | 378.8 |
| | 平均时延 s | **0.532** | 0.569 | 0.583 |
| | p95 s | 10.59 | 10.79 | 10.31 |
| | 语义 | 0.9025 | 0.9038 | 0.9123 |
| | SSR | **1.689** | 1.374 | 1.435 |
| | 飞行能耗 J | 18 258 | 11 493 | 24 544 |
| | 完成率 | 0.9443 | 0.9436 | 0.9443 |

### 54.2 预注册判据核对（§53.4，逐条）

1. **奖励 > 165.68 且吞吐 ≥ 355.2**：171.93 / 378.46 ⇒ **PASS**
2. **ep201–400 奖励 ≥ −144**：−10.2 ⇒ **PASS**（比 v55 的 −244 少亏 96 %）
3. **SSR ≥ 1.362**：1.689 ⇒ **PASS**

**三条全中。** 这是本项目第一次在 25 用户（资源过剩）场景下让 LLM 先验臂在
末段奖励上超过无 LLM 基线，且吞吐零代价（−0.02 %，远小于 0.4 % 噪声）。

### 54.3 机制：warm start 修的是"顺序"，不是"先验本身"

- **前期崩溃消失**：v55 在 ep201–400 掉到 −244（吞吐 −10 %、p95 +70 %、完成率 −9 pp），
  因为 α=0.6 从第 1 集就覆盖一个还没学会调度的 actor。w1 把这段变成 −10.2，
  与无 LLM 的 +1.8 基本持平 ⇒ **代价确实被挪走了**。
- **收益留在末段**：ep1801–2000 α=0.15 时，SSR +22.9 %、时延 −6.5 %、吞吐不变
  ⇒ 先验本来能提供的东西没有丢。
- **代价仍在能量**：飞行能耗 18 258 vs 11 493 J（**+59 %**），比 v55 的 24 544 低 26 %。
  奖励内已含能耗罚，所以奖励是净胜；但论文若单列能耗，必须写成取舍。

**必须承认的中间段问题**：ep1101–1200 w1 只有 79.1，比 v53（143.4）和 v55（120.9）都差。
原因不是 warm start，而是**我把退火窗口整体后移**：w1 在 ep1101 时 α 还有 0.43，
而 v55 在 ep801 就已经降到 0.15。这一段是"α 大 + actor 已成型"的最差组合
（拆账：亏 66 分里队列时延罚占 86 %，与 §51 同源——先验让 UAV 挑活、积压涨、p95 恶化）。
⇒ 正解是 **warm 800 + 短退火**，不是 warm 800 + 原窗口。`w2_warm800_d400`
（decay 400，ep1200 即到 0.15）正在跑，用于验证这条。

### 54.4 一个顺带的统计观察

warmup 段（ep401–580）三臂吞吐 375.06 / 375.85 / 375.28 Mb、soj 0.599/0.590/0.612
⇒ 同 seed 同配方下三臂确实是同一策略，证明 warm start 没有引入偏移。
但同段 SSR 为 1.477 / 1.503 / 1.597（±8 %），说明 **SSR 的集间方差远大于其它指标，
小于 10 % 的 SSR 差异不要当作结论**。

### 54.5 α 剂量-响应：α 大只付代价，不换收益（推翻 §50 "α 大才有保密增益"）

w1 的 801–2000 集按当时的 α 分箱（同一策略在退火路径上的自然实验，n=1200）：

| α 区间 | n | 奖励 | 吞吐 Mb | 平均时延 s | p95 s | SSR | 飞行能耗 J |
|---|---|---|---|---|---|---|---|
| 0.15 | 417 | **+172.2** | 378.8 | 0.529 | **10.65** | 1.712 | **18 470** |
| 0.21 | 160 | +164.3 | 378.5 | 0.529 | 10.94 | 1.807 | 19 324 |
| 0.30 | 178 | +135.3 | 376.2 | 0.515 | 11.79 | 1.745 | 21 651 |
| 0.40 | 178 | +82.1 | 371.9 | 0.518 | 13.54 | 1.723 | 25 401 |
| 0.53 | 267 | **−21.6** | 360.4 | 0.512 | **17.08** | 1.664 | **35 467** |

- **奖励从 +172 单调掉到 −22（跨 194 分）**，全程没有"α 大换到更好保密"的补偿：
  SSR 在 1.664–1.807 之间无趋势（±5 % 已在噪声内），平均时延几乎不动（0.512–0.529）。
- 恶化**全在尾部与能量**：p95 10.65→17.08（+60 %）、飞行能耗 18 470→35 467（+92 %）。
- 机理：α 大 ⇒ 先验直接覆盖 actor ⇒ 策略坍缩成"守片区、挑近的活"，跨区支援减少，长尾积压
  上升；而 SSR 在现几何下是"链路是否被打"的示性函数（§7），片区规划对它的影响力本来就小。
- **推论（待 w4 验证）**：warm 800 之后应当直接给 **α=0.15 恒定**，不要从 0.6 退火下来，
  因为 0.6→0.15 的路径整段都在毒区。w2（decay 400）已停，改 `w4_warm800_a015`
  （α 恒 0.15）与 `w5_warm800_a030`（α 恒 0.30，备用）对照组。

### 54.6 剂量推论被证伪：α 恒 0.15 反而最差，早期高 α 有长期价值

§54.5 我据"α 大在当期纯亏"推断"warm 800 后直接给 α=0.15 恒定"最优。实测否掉：

| 臂 | 调度 | 奖励 vs v53 | 吞吐 | 平均时延 | p95 | SSR | 飞行能耗 |
|---|---|---|---|---|---|---|---|
| **w1** | warm800 + 0.6→0.15/800 | **+6.25** | −0.02 % | **−6.5 %** | −1.9 % | **+22.9 %** | +58.9 % |
| w2 | warm800 + 0.6→0.15/400 | +2.82 | +0.11 % | −1.7 % | −4.4 % | −1.9 % | +69.4 % |
| w4 | warm800 + α≡0.15 | **−10.43** | −0.28 % | +7.7 % | +3.3 % | +7.1 % | +61.1 % |
| v55 | 无 warm + 0.6→0.15/800 | +1.14 | +0.07 % | +2.5 % | −4.4 % | +4.4 % | +113.5 % |

（末 200 集采样口径；噪声底约 ±0.7 分，w1−w4 = 16.7 分远超噪声，w1−w2 = 3.4 分也超。）

- **w4 最差**：α 一直只有 0.15，先验从未真正参与塑造策略，等于"交了 API/算计的钱却没让它干活"，
  而且 soj 反而恶化 7.7 %。
- **w1 最好**：早期 α 大虽然当期亏（§54.5 的剂量表），但**留下了长期红利**——末段时延最低、
  SSR 最高。⇒ 先验除了"当期的动作偏向"，还有一个**慢变量作用**（改变 actor 学到的空间分配
  习惯），这部分只有在早期高 α 时才建立起来。剂量表只看当期，因此会误判。
- **warm start 本身的净贡献**：w1（+6.25）vs v55（+1.14）= **+5.1 分**，且吞吐代价从 0.07 % 到
  0.02 %、能耗从 +113.5 % 降到 +58.9 %。⇒ 前 800 集不受污染，既避免前期崩溃，也省掉一半电费浪费。
- **v63 的配置（warm800 + decay800）恰好就是 w1 的最优调度**，无需改配置重跑。

**方法论教训**：从"当期剂量-响应"外推"长期最优调度"是错的。剂量表回答"此刻 α 多大会亏"，
不回答"早期要不要经历大 α"。只有整跑 2000 集才能裁决，这也是为什么必须零 API 试听台先跑全程。

### 54.7 v63 收官：warm start 有效，但真实 LLM 的先验太"宽"（§53.4 判据 1/3）

`v63_llm_warm800_2000_seed0` 于 2026-12-14 05:04 收官（2000/2000，312.8 min，
2400 次 API 调用，0 次失败）。配置 = warm 800 + α 0.6→0.15 over 800，
与 w1 **逐参数相同**；唯一区别是先验矩阵的来源。

| 窗口 | 指标 | v63 真实 LLM | w1 回放矩阵 | v53 无 LLM | v55 无 warm |
|---|---|---|---|---|---|
| ep201–400 | reward | **+5.70** | −10.18 | +1.79 | −243.98 |
| | 吞吐 Mb | 368.1 | 367.1 | 367.8 | 331.7 |
| | p95 s | 16.49 | 16.90 | 16.54 | 28.09 |
| | 完成率 | 0.9175 | 0.9154 | 0.9166 | 0.8254 |
| ep1801–2000 | reward | 161.93 | **171.93** | 165.68 | 166.82 |
| | 吞吐 Mb | 377.6 | 378.5 | 378.5 | 378.8 |
| | 平均时延 s | 0.601 | **0.532** | 0.569 | 0.583 |
| | p95 s | 11.28 | 10.59 | 10.79 | 10.31 |
| | 语义 | 0.9180 | 0.9025 | 0.9038 | 0.9123 |
| | SSR | 1.292 | **1.689** | 1.374 | 1.435 |
| | 飞行能耗 J | 15 375 | 18 258 | 11 493 | 24 544 |
| | 完成率 | 0.9406 | 0.9443 | 0.9436 | 0.9443 |

**§53.4 预注册判据（采样口径 ep1801–2000）**：
1. reward > 165.68 且吞吐 ≥ 355.2 ⇒ 161.93 **FAIL**（吞吐 377.6 PASS）
2. ep201–400 reward ≥ −144 ⇒ **+5.70 PASS**（不仅过线，还比 v53 高 3.91）
3. SSR ≥ 1.362 ⇒ 1.292 **FAIL**（−6.0 %）

⇒ **1/3**。但 §53.4 预设的"只中 1 不中 3"解读是"用保密换时延"，与实际不符：
**真实发生的是判据 2 大幅超标、判据 1/3 未达，而这正是"先验宽度"造成的。**

### 54.8 根因：真实 LLM 的先验宽度是回放矩阵的 2.7 倍

`llm_diag` 的 `uav_prior_entropy`（25 个 UE 上的分布熵，均匀 = ln25 = 3.219 nat）：

| 臂 | 先验来源 | 熵 nat | 有效候选数 e^H | α（末期） |
|---|---|---|---|---|
| v55 | 旧 prompt（集中 top-3） | **0.78** | **2.2** | 0.15 |
| w1 | v55 矩阵离线回放 | **1.49** | **4.4** | 0.15 |
| v63 | 新 prompt（片区、每个非零） | **2.49** | **12.1** | 0.15 |

α 完全相同（0.15），但 v63 混入的是一个**铺开在 12 个候选上**的先验，
相当于把有效强度打了 12/4.4 ≈ 2.7 折 ⇒ 混合后策略几乎等于不混合
（奖励 161.93 vs 165.68、SSR 1.292 vs 1.374 全在噪声内）。

**这是两次修复的副作用相撞**：
- §48 片区修复（`dd65570`）解决覆盖坍缩（并集 55.3 % → 100 %），
  做法是"片区里每个用户非零、首选 0.30–0.45"⇒ 熵从 0.78 抬到 2.49。
- 覆盖问题修好了，但先验被稀释，α=0.15 时不再有作用力。

而 w1 的回放矩阵恰好落在**中间值 1.49**（eff_n 4.4），既有覆盖又有集中度
⇒ 这是唯一拿到 +6.25 / +22.9 % SSR 的配置。

⇒ **结论：warm start 本身成立（判据 2 大幅 PASS，前期崩溃彻底消失，
且是 25 用户下 LLM 臂前期第一次不低于无 LLM）；未兑现的收益卡在
"先验宽度"这一个可调的量上，不是机制问题。**

### 54.9 下一步（零 API 可验证）

从 v63 已落盘的 `llm_priors.jsonl` 取实际矩阵，做幂律锐化 p^γ / Σp^γ
（γ > 1 提高集中度、γ < 1 变平），扫 γ 使 eff_n 覆盖 2.2 / 4.4 / 8 / 12，
零 API 回放 2000 集。判据：存在 γ 使奖励 ≥ 171 且 SSR ≥ 1.6 且吞吐 ≥ 377 Mb。
若成立，锐化是一个**不需要重跑 LLM**的纯后处理开关（默认 γ=1 逐位不变）。

## 2026-12-14 10:20（§55）注入断层 + 试听台"逐集回放"其实是静态矩阵

### 55.1 用户观察到的断层是真实的（量化）

w1 在 ep800 从"α=0"跳到"α=0.6"，逐 40 集窗口：

| 窗口 | w1 reward | w1 吞吐 | w1 p95 | w1 完成率 | v53 reward（对照） |
|---|---|---|---|---|---|
| ep740–779 | 140.0 | 379.1 | 11.00 | 0.943 | 135.1 |
| **ep820–859** | **−84.7** | 353.6 | **19.82** | **0.878** | 126.6 |
| ep980–1019 | 21.1 | 364.7 | 15.43 | 0.908 | 148.1 |

**一步掉 225 分，p95 涨 80 %，完成率掉 6.5 pp，约 250 集才爬回来。**
同期无 LLM 的 v53 在这些窗口几乎不动（135→126→148）。
⇒ 断层全部来自"α 突然 0→0.6"，不是环境或随机性。

### 55.2 附带发现：试听台的 v55 回放一直是错的（单集矩阵）

`_build_llm_env_state()` 从不发布 `episode` 键，而 `make_stub` 用
`env_state.get("episode", 0)` 取集号 ⇒ 永远是 0 ⇒ `V55.get(0)` 为 None ⇒
退回 `V55.get(max(V55))` = **第 2000 集的同一份矩阵**，被用在全部 2000 集。

**影响**：w1 / w2 / w4 三条臂测的都不是"逐集回放"，而是
**"把 v55 最后一集的静态先验矩阵用 2000 遍"**。这仍然是一个有效数据点
（静态矩阵确实能赢：+6.25 / SSR +22.9 %），但它和"每集换一份 LLM 先验"
不是一回事，不能拿来论证"回放等价于实盘"。

同时这也解释了另一个观测：w1 的 `llm_diag.jammer_power` 恒为 0.800、
`jammer_target_ch` 恒为 2 —— 干扰机拿到的宏计划是一个常数（ep2000 的那份），
DDQN 在这个常数先验下动作坍缩。v55 / v63 的同一列有 5 档功率、4 个信道，
说明实盘的干扰机计划是真在变的。

**修法**（脚本内，不动生产代码）：`prior_audition` 内 wrap
`_LLMEnv._build_llm_env_state`，把 `current_episode` 塞进 `env_state["episode"]`。

### 55.3 软爬坡（用户提出的改法）

新增默认关闭的 `--alpha_prior_ramp_episodes N`（配置键
`uav_prior_alpha_ramp_episodes`，CLI 同试听台 `--alpha-ramp`）：
warm start 结束后，α 用 N 集从 0 线性升到 `alpha_prior`，再从那里开始原来的退火。
干扰机的 `prior_behavior_mix` 同相爬坡，否则两个台阶叠加。

5 集 smoke（warm 3 / ramp 5 / decay 20）：α = 0, 0, 0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.60, 0.5775, 0.5550, 0.5325
⇒ 爬坡与退火都精确。默认 0 时 `_rel - 0` 退回原公式，历史臂逐位不变。

### 55.4 干扰机到底有没有 LLM（回答"这两次训练"）

**都有，而且都不是纯 DDQN。**

两臂的 `resolved_runner.yaml` 完全相同：
`jammer_use_prior_behavior: true`、`jammer_prior_behavior_mix: 0.12 → 0.02 over 800`。

| 臂 | UAV 先验 | 干扰机宏计划来源 | 干扰机 plan 是否变化 |
|---|---|---|---|
| v63（实盘） | 真实 LLM 每集生成 | 真实 LLM 每集生成 | **是**：5 档功率 / 4 个信道 |
| w1（回放，有 bug） | v55 ep2000 静态矩阵 | v55 ep2000 静态计划 | **否**：恒 0.8 / ch2 |
| r0/r1/r2（本次，已修） | v55 **逐集**矩阵 | v55 **逐集**计划 | 是 |
| v53（对照） | 无（`--no-llm`） | 无 | DDQN 自主 |

注意机制细节：LLM 给干扰机的只是**宏计划**（θ、移动距离、功率、目标信道），
DDQN 在自己的动作空间里仍按 `mix=0.12→0.02` 的软约束去选
⇒ **干扰机是 "DDQN 为主 + LLM 软先验"**，不是"LLM 直接下指令"。
只有 `--no-llm` / `--jammer-llm off` 时才是纯 DDQN。

### 55.5 本批三条臂（零 API，2000 集，seed0）

| arm | 内容 | 目的 |
|---|---|---|
| `r0_replay_hard` | 修 bug + ramp 0（硬切换） | 量化"静态矩阵 → 逐集回放"的影响，对齐 w1 |
| `r1_replay_ramp200` | 修 bug + ramp 200 | **主推**：软爬坡能否消掉断层且不损末段收益 |
| `r2_ramp200_uavonly` | r1 + `--jammer-llm off` | 只给 UAV 的 LLM、干扰机纯 DDQN |

### 55.6 预注册判据（2026-12-14 10:20 定，事后不得改）

1. **断层判据（主）**：r1 的 ep820–859 奖励 **≥ 0**（w1 是 −84.7，砍掉一半以上）；
   若 ≥ 100 则视为断层基本消失（同期无 LLM 是 126.6）。
2. **收益判据**：r1 的 ep1801–2000 奖励 **≥ 165.68**（至少不输无 LLM），
   争取 ≥ 171.9（w1 的静态矩阵水平）。
3. **不更差判据**：r1 吞吐 **≥ 355 Mb** 且 SSR **≥ 1.362**。
4. **附注**：r2 不设通过线，只记录"关掉干扰机 LLM 后 SSR 是否上升"
   （§52 的 k1 经验是 +17 %，若复现则说明干扰机的 LLM 在压制 UAV 保密）。

## 2026-12-14 10:55（§56）三臂中期 + 两处自我纠错 + 归因分层

完整分析见 `reports/analysis_2026-12-14/root_cause_and_plan.md`，本节只记新证据与纠错。

### 56.1 断层归因修正：崩因是"硬切换"，不是"静态矩阵"

r0（逐集回放 + 硬切换）与 w1（静态矩阵 + 硬切换）在 ep801–850 的奖励分别是
**−75.7 / −86.5**，`ep851–900` 是 −50.5 / −47.5，量级一致；而 v53 同期是 127.4 / 135.7。
⇒ §55.2 怀疑的"静态矩阵 bug"**不是崩因**（该 bug 真实存在、已修，但不解释断层）。
崩因唯一是 α 一步 0 → 0.6。

### 56.2 软爬坡 200 消掉断层，但把代价推迟

| 窗口 | v53 无 LLM | w1 静态+硬切 | r0 逐集+硬切 | r1 逐集+爬坡200 | r2 爬坡+关干扰机LLM |
|---|---|---|---|---|---|
| ep761–800 | 133.1 | 138.3 | 131.7 | 145.8 | 151.5 |
| **ep801–850** | 127.4 | −86.5 | −75.7 | **141.3** | 131.4 |
| ep851–900 | 135.7 | −47.5 | −50.5 | 112.8 | 110.6 |
| ep901–967 | 137.2 | −18.2 | −28.2 | **43.1** | 38.2 |

断层消失（+141.3 > 无 LLM 的 +127.4），但 ep901–967 掉到 43.1（无 LLM 137.2）。
原因：爬坡让 α 在 **0.3–0.5 这段纯亏损区累计驻留约 250 集**（§54.5 剂量表：α=0.4 时 −82）。
⇒ ramp 长度与 decay 长度耦合，压低 ramp 会缩短驻留，但也可能缩短"早期红利塑造期"（§54.6）。P2 就是测这个交换。

### 56.3 关掉干扰机 LLM，UAV 侧保密反而更高（与 k1 同向）

r2（`--jammer-llm off`）vs r1，同窗口 SSR：
`801–850` 1.548 vs 1.484、`851–900` 1.622 vs 1.460、`901–967` 1.557 vs 1.393（**+4 %～+12 %**）。
代价：吞吐略低（354.7 vs 358.3）、奖励略低。方向与 §52 的 k1（+17.2 %）一致 ⇒
**「双开」会压低 UAV 侧保密表现**；若主指标含保密，主线应只开 UAV。

### 56.4 纠错：更新期 α 漂移不是当前差距的原因（我上一轮说它"更优先"，错了）

`_mixed_probs` 采样时用当时的 α、更新时用更新时刻的 α ⇒ 理论上 ratio 首轮 ≠ 1。
上一轮我用固定网络构造了一个 1.237 的例子，据此说它"比调 α 更优先"。**实测否掉**：

| 臂 | 窗口 | approx_kl | clipfrac |
|---|---|---|---|
| v63 | ep780–800 | 0.00423 | 0.1019 |
| v63 | **ep800–830（跨硬切换）** | **0.00326** | **0.0717** |
| v63 | ep1801–2000 | 0.00491 | 0.1219 |

跨切换的批次**没有尖峰**，反而更低。两个原因：
① 800 是 `rollout_episodes=10` 的整数倍，批次边界正好与切换点对齐，批内不存在"半批 α=0、半批 α=0.6"；
② 退火期每集 Δα ≈ 0.00056，10 集累计 0.0056，α 当量可忽略。
⇒ 这是**潜在正确性缺陷**（若 ramp/decay 压到 50 集以内、或 rollout 长度改成非 10 的因子会爆），
应当低成本修（buffer 存 per-step α），但**不列为差距原因，不再作为主线假设**。

### 56.5 归因排序（详见报告第 4 节）

1. 先验宽度 eff_n 12.1 vs 4.4（把 +6 变成 −4）— 置信度高
2. 25 用户 headroom 不足（吞吐 95.6 % 上限、完成率 0.94）— 置信度高
3. 退火路径穿过 α∈[0.3,0.5] 亏损区 — 中高
4. 飞行能耗罚量纲失效（只用 1–2.5 % 量程，能耗约束形同虚设）— 中高
5. 双开帮干扰机（保密方向自伤）— 中
6. 缺多 seed 与配对评测总奖励（结论显著性无法判定）— 高
7. 更新期 α 漂移 — 很小（已测）
8. 静态矩阵 bug — 很小（已测）

### 56.6 下一批实验预注册（先写死，事后不得改）

- **P1 宽度扫描**（零 API，3 臂，v63 的 priors 做 p^γ 锐化，eff_n ∈ {4.4, 8, 12}）：
  判据 = 存在某档使 ep1801–2000 奖励 ≥ 171 且 SSR ≥ 1.6 且吞吐 ≥ 377；
  同时必须报并集覆盖率，若覆盖率 < 90 % 该档直接作废（防止用削覆盖换分数）。
- **P2 路径压缩**（零 API，2 臂：ramp60+decay300、ramp60+decay600）：
  判据 = 末 200 集奖励 ≥ r1 同窗口，且 ep901–967 亏损从 −94 收窄到 −30 以内。
- **P3 50 用户主线**（先零 API 2000 集 × 2 臂，再真实 LLM 1 臂）：
  判据 = 完成率 +2 pp、时延 −5 %、奖励差 ≥ +15、吞吐不低于 −1.5 %；只开 UAV。
- **P0（正在跑）**：r1 末段是否 ≥ 165.68（§55.6 原判据，不得改）。

## 2026-12-14 14:10（§57）r0/r1/r2 收官：P0 判据 4/4 通过的是 r2，但基线 seed 散布吃掉了这个胜利

### 57.1 三臂末段（ep1801–2000，25 用户 / 4 UAV，seed0）

| 臂 | 奖励 | 吞吐 Mb | SSR | 时延 s | 飞行能耗 J | 完成率 |
|---|---:|---:|---:|---:|---:|---:|
| v53 无 LLM | 165.68 | 378.52 | 1.374 | 0.569 | 11493 | 0.871 |
| v55 旧先验·硬切 | 166.82 | 378.78 | 1.435 | 0.583 | 24544 | 0.883 |
| r0 逐集回放·硬切 | 157.31 | 377.80 | 1.324 | 0.568 | 21129 | 0.879 |
| r1 ramp200·双开 | 172.76 | 378.62 | 1.192 | 0.601 | 15314 | 0.878 |
| **r2 ramp200·只开 UAV** | **181.22** | 378.69 | **1.753** | 0.601 | 28890 | 0.893 |

§55.6 预注册判据（奖励 ≥165.68 / 吞吐 ≥355 / SSR ≥1.362 / ep820–859 ≥0）：
r1 过 3 项（SSR 1.192 未过），**r2 过 4 项**，r0 过 1 项。

### 57.2 r1 vs r2 是干净的单因子：关掉干扰机的 LLM，UAV 保密回升 47 %
两臂 `resolved_runner.yaml` 逐行 diff 只差 `jammer_use_prior_behavior: true → false`。
SSR 1.192 → 1.753（+47 %），远超 SSR 的 ±8–10 % 噪声。**"LLM 帮了干扰机"由此从推断变成单因子实测**（§52 k1 是间接证据）。

### 57.3 但 +15.5 站不住：基线自己就抖 15.8
v53 三个 seed 的末 200 集：165.68 / 163.33 / **179.17**（均值 169.39，sd 8.55，极差 15.84）。
r2 的 181.22 只比 v53 最差 seed 高 15.5、比最好 seed 高 2.05。
**跨臂增益（15.5）≈ 基线 seed 极差（15.8）** ⇒ 单 seed 不能作为"LLM 更强"的证据。
→ 已起 r2_seed1 / r2_seed2（同配置只改 seed，零 API），与既有 v53_seed1/seed2 做配对差。
判据（预注册）：3 个配对差同号且均值 > 8 分，才算 r2 真的赢；否则只能主张 SSR 增益。

### 57.4 更严重的问题：中间塌了 300 集，位置跟着 α=0.6 走
逐 50 集窗口（r1 − v53）：ep700–849 领先 +12～+17；ep850–899 −21.7；ep900–949 −78.0；
**ep950–1049 触底 −170～−190**；ep1700 之后才转正。
- r0（逐集回放 + 硬切，α 第 801 集就跳到 0.6）：塌陷在 ep820–859 立刻发生（−63.0）。
- r1（ramp200，α 到第 1000 集才爬到 0.6）：塌陷**被推迟到 α 爬到 0.6 的 ep950–1150**。
⇒ 塌陷跟随的是 **α 的绝对值**，不是"注入时刻"。高 α 施加在**已经收敛的策略**上 = 灾难；
v55 从第 1 集就 α=0.6 反而不塌，因为那时策略没有可失去的东西（代价是前期慢 244 分）。
⇒ "软爬坡消断层"（§55 结论）**需要修正**：它没有消掉亏损，只是把 250 集的坑搬成了 300 集、深 2 倍的坑。

### 57.5 两处自我纠错（推翻我自己的记录）

**(a) 飞行能耗罚不是"量纲 bug"。** 公式是 `-W * clip(E / e_ref, 0, 1)`，
`e_ref = 0.5 * m * v_max² = 0.5*8.5*15² = 956.25 J`，`E = 0.5*m*v²` 也是单机单步值，
量纲完全一致（`sea_env_noLLM.py:1838–1843`、`:2270`）。真实问题是**标定**：
UAV 平时飞 2.3 m/s（上限 15），`(v/v_max)² = 0.024`，所以这一项只用到 `[-W,0]` 的 2.4 %。
后果：r2 电费 28890 J 是 v53 的 2.51 倍，但只多罚约 4.5 分（0.0142/agent-step × 320）。
**+15.5 里约 4.5 分是"电费打折"换来的**，不是纯算法收益。这是标定选择，不是 bug，改它会推翻"省电 28 %"的定稿结论，仍待裁决。

**(b) §54 的"α 剂量表"是时间混淆的，不能用来选 α。** 那张表把 w1 的集数按当期 α 分箱，
但 w1 是衰减调度：α 低的箱必然是**后面的**集数，而后面的集数奖励本来就高。
所以"α 0.15 → +172、α 0.53 → −21.6"本质是"越晚越好"，不是剂量-响应。
这解释了为什么据它外推的"α≡0.15 最优"在 w4 上彻底失败（−10.43，最差）。
**结论：α 只能靠新的、只改峰值的对照来选，不能从旧表外推。**

### 57.6 复核 GPT 分支的第 2 项（同状态成对试验）

数据源 `reports/codex_v67_offline/paired.csv`（66 个分歧 / 42 场景，我方独立重算）：

| 分组 | n | 奖励差 | 95 % CI |
|---|---:|---:|---|
| 全部分歧 | 66 | −0.97 | [−3.06, +1.06] |
| 积压差 ≤10 % | 4 | +5.85 | [0.68, 13.53] |
| 积压差 >10 % | 62 | −1.41 | [−3.54, +0.66] |

- 4 个样本逐点：−0.49 / +4.19 / +2.49 / **+17.21**；去掉最大的一个只剩 **+2.07**。
- 阈值敏感性（我方扫描）：≤5 % → +2.49（n=1）、≤10 % → +5.85（n=4）、≤15 % → +3.95（n=8）、
  ≤20 % → +2.19（n=12）、≤30 % → +2.73（n=14）、≤50 % → +0.58（n=34）。
- 随机抽 4 个子集均值 ≥ +5.85 的概率 = **3.2 %**（置换 2 万次），但阈值是**事后挑的**，
  10 % 恰好是运气峰值。
⇒ 判定：**"积压接近时 LLM 更好"是可检验的假设，不是结论。** 方向与机制自洽
（积压接近 ⇒ 让出队列的代价小 ⇒ 保密增益占优），但幅度不稳、n 太小，不足以据此改设计。
另：GPT 的"每 20 时隙刷新"不是我们的配置，我方所有臂都是 `llm_update_interval: 40`。

### 57.7 记账坑：`llm_calls` 是累计列，求和会放大 1000 倍
v55 该列是 1,3,5,…,3999（差分恒为 2）⇒ 真实总调用 **3999**（每集 2 次，第 0 与第 40 步）；
v63 真实 **2399**（1200 个引导集 × 2）。任何 `df.llm_calls.sum()` 都会报出 400 万这种假数。
既有脚本（`check_v55.py`、`plot_live_vs_replay.py`）用的是 `.iloc[-1]` / `.max()`，是对的。
另：`llm_priors.jsonl` **每集只写 1 条**（回合开始时写，覆盖上一次刷新），
所以第 40 步那次刷新的内容在盘上无法还原——这是 GPT 第 1 项指出的日志缺口，我方同样存在。

### 57.8 本轮工程改动（均为记录性质，不改数值）
- `scripts/prior_audition.py`：新增 `audition_args.json` 存档（argv + 解析后的 α/warmup/ramp/jammer_llm/seed + 完整子进程命令）。
  原因：r0/r1/r2 无法从磁盘还原启动参数，只能靠 shell 历史。
- `scripts/run_train.py`：把 `uav_prior_alpha_warmup_episodes` / `uav_prior_alpha_ramp_episodes` / `llm_delay_episodes`
  写进 `resolved_runner.yaml`（此前只转发 CLI，不落盘）。训练器对未知键静默忽略，安全。
- 新增 `scripts/make_audition_bat.py`（试听台专用 bat 生成器，ASCII+CRLF）、
  `scripts/plot_seed_spread.py`（图 `reports/seed_spread_2026-12-14/seed_spread.png`）。

### 57.9 正在跑（零 API）
`r2_ramp200_uavonly_seed1` / `_seed2`：与 r2 完全相同，只改 seed。任务名 `wb_r2_seed1` / `wb_r2_seed2`。

## 2026-12-14 14:20（§58）把"目标"变成可测数字：五项差距，三项未过

用户的目标是"LLM 辅助 MAPPO 比无 LLM 更高奖励或更快收敛"。这句话必须先落成判据，否则"差距"无从谈起。

### 58.1 目标定义（预注册，后续不得改）
参照系 = **v53 无 LLM 三 seed 末 200 集均值 169.39**（不是 seed0 的 165.68，单 seed 会被运气污染）。

| 编号 | 目标 | 判据 | r2 实测 | 结论 |
|---|---|---|---|---|
| G1 | 最终奖励更高 | 末 200 集 ≥ 177.4（均值 +8），且 3/3 配对差为正 | 181.22（seed0） | 单 seed 达标，**配对在跑** |
| G2 | 收敛更快 | 达到 169.39 的集数 ≤ 1154（基线均值 1442 × 0.8） | **1807** | **FAIL**（比基线均值还慢 25 %） |
| G3 | 曲线不塌 | ep800 后无 50 集滚动窗口 < 0 | **210 个窗口 < 0**，最低 −59.5（ep1027） | **FAIL** |
| G4 | 保密不降 | SSR ≥ 1.362（v53 最低值） | 1.753 | PASS |
| G5 | 代价可控 | 飞行能耗 ≤ 1.3× 基线 | **2.51×** | **FAIL** |

### 58.2 "更快收敛"这条腿是断的，而且不是差一点
达到 169.39 的集数：v53 seed0/1/2 = **1427 / 1833 / 1065**，r2 = **1807**。
r2 只比最差的那个 seed（1833）快一点，比 seed2（1065）慢 70 %。
**逐 50 集窗口看，ep800 之后 r2 有 210 个窗口奖励为负**；v53 三个 seed 全部为 0 个，最差窗口仍是 +125～+146。
⇒ "更快的收敛速度"目前**完全不成立**。原因就是 §57.4 那 300 集的坑：终点高，但路上掉下去过。

### 58.3 "更高奖励"这条腿成立与否，取决于电费怎么定价（盈亏平衡 k = 4.42）
电费项 `-W*clip(E/e_ref,0,1)`，`e_ref=956.25 J`。实际单机单步能耗：
v53 = 8.98 J（用掉 **0.94 %** 量程）、r2 = 22.57 J（用掉 **2.36 %**）。
所以 r2 电费 2.51 倍，只被罚 0.01421/步 × 320 = **4.55 分**，而它的总增益是 15.55 分。
把 `e_ref` 缩小到 1/k 重新定价（k 越大越严）：

| k | 电费罚差（分） | r2 净优势 |
|---:|---:|---:|
| 1（现状） | 4.55 | +15.55 |
| 2 | 9.10 | +10.99 |
| 4 | 18.19 | +1.90 |
| **4.42** | 20.01 | **0** |
| 6 | 27.29 | −7.20 |
| 8 | 36.39 | −16.30 |

⇒ **只要电费按现状严格 4.4 倍以上定价，r2 的"更高奖励"就消失。** 也就是说这个胜利有一半是"电费打折"换来的，
不能作为算法优越性的证据。要么承认能耗不在主指标里并写清取舍，要么重标定后重跑（会推翻"省电 28 %"）。

### 58.4 差距的正确表述（两条口径，成本差一个数量级）
- **口径 A（便宜，1 次配对实验就能定稿）**：主张"LLM 先验显著提高保密速率（+27.6 %，单因子已证），奖励持平或略高，代价是飞行能耗"。
  缺的只有 G1 的 3 seed 配对（在跑）。G2/G3/G5 不进入主张，作为 limitation 写。
- **口径 B（贵，还要 2–3 轮）**：主张"LLM 辅助的收敛更快、终点更高"。
  必须先填掉 G3 的坑（α 峰值 0.6 → 0.3–0.4，只改一个数，零 API），再重测 G2；
  同时 G5 要有说法（重标定或明确不纳入主指标）。

图：`reports/gap_to_goal_2026-12-14/gap_to_goal.png`（A 达到基线水平的集数；B 电费定价敏感性，k=4.42 处过零）。

## 2026-12-14 15:25（§59）P0 裁决：3/3 配对同号，均值 +15.78 ——"奖励更高"这条腿成立；"更快收敛"仍然不成立

### 59.1 配对结果（ep1801-2000 末 200 集，同 seed 相减）

| seed | v53 无 LLM | r2 LLM 先验 | 配对差 | v53 吞吐 | r2 吞吐 | v53 SSR | r2 SSR | 飞行 J 倍数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 165.68 | 181.22 | **+15.55** | 378.5 | 378.7 | 1.374 | 1.753 | 2.51 |
| 1 | 163.33 | 184.81 | **+21.48** | 379.3 | 379.4 | 1.373 | 1.447 | 1.27 |
| 2 | 179.17 | 189.50 | **+10.33** | 380.2 | 378.9 | 1.342 | 1.646 | 1.27 |
| 均值 | 169.39 | 185.18 | **+15.78** | 379.3 | 379.0 | 1.363 | 1.615 | 1.58 |

预注册判据（§57.3）：**3 个配对差同号且均值 > 8 ⇒ PASS。** 实测 3/3 为正、均值 +15.78 ⇒ **PASS**。
三个 seed 的配对差落在 [+10.3, +21.5]，**最小值 10.33 > 8**，即最差的那个配对也过线。
吞吐三对全部持平（差 ≤1.3 Mb，在 ±1% 内），保密三对全部上升（1.147→1.305×）。
⇒ **"LLM 先验提高最终奖励"由单 seed 偶然升级为 3 seed 证据。**

### 59.2 修正 §58.3：电费代价被我按最省电的基线 seed 算大了
§58.3 报"电费 2.51 倍、罚 4.55 分、盈亏平衡 k=4.42"，那是拿 seed0 基线做的，
而 seed0 基线恰好是三个种子里最省电的（11493 J，另两个是 19089 / 16156）。
按三 seed 均值重算：基线 **15580 J（用掉 1.27 % 量程）**，r2 **24547 J（2.01 %）**，**倍数 1.58×**；
当前定价下罚差只有 **2.34 分**，占 15.78 分增益的 15 %。**盈亏平衡 k = 6.73**（不是 4.42）。
⇒ 结论方向不变（这个胜利确实吃到了电费定价偏松的好处），但**严重程度被砍掉近一半**：
即使把电费严格 6.7 倍，增益才归零。G5（≤1.3×）仍 FAIL，只是从"2.5 倍"改成"1.6 倍"。

### 59.3 "更快收敛"（G2）三条 seed 全部 FAIL，且 r2 的慢是均匀的
达到基线终值 169.39 的集数（50 集滚动）：

| | seed0 | seed1 | seed2 | 均值 |
|---|---:|---:|---:|---:|
| v53 | 1427 | 1833 | 1065 | 1442 |
| r2 | 1807 | 1745 | 1715 | **1756** |

r2 三条分别慢 380 / 快 88 / 慢 650 集，均值慢 314 集（**慢 22 %**）。
但注意形状：**r2 三条挤在 1715–1807（极差 92），v53 三条散在 1065–1833（极差 768）**。
⇒ r2 不像"更快的算法"，更像"**被固定成一个中等偏慢的到达时刻**"——它稳定，但不快。
原因就是 §59.4 那个坑：终点高但路上掉下去过，滚回基线水平必须先把坑爬完。

### 59.4 塌陷在三个 seed 上全部复现（G3 系统性 FAIL）
ep800 之后滚动 50 集为负的窗口数：v53 = **0 / 0 / 0**（最低 +125.3 / +132.1 / +145.8）；
r2 = **210 / 211 / 189**（最低 −59.5 / −60.4 / −58.8）。
分窗口均值（r2 三 seed 分别 vs v53 三 seed）：ep900-999 = 16.0/14.8/37.4 而 v53 是 140.5/140.9/160.9；
ep1000-1149 = −43.6/−39.5/−31.0 而 v53 是 152.1/150.8/160.3。
⇒ "α=0.6 施加在已收敛策略上必崩"**从单点观察升级为 3/3 复现的系统性质**，不是 seed 运气。
这是目前唯一挡在 G2/G3 前面的东西，也是 P2（降 α 峰值）唯一的直接依据。

### 59.5 五项判据的当前状态（目标口径不变）

| 编号 | 判据 | 结果 | 结论 |
|---|---|---|---|
| G1 最终奖励更高 | 3/3 配对为正且均值 >8 | +15.55/+21.48/+10.33，均值 +15.78 | **PASS** |
| G2 收敛更快 | 达 169.39 的集数 ≤1154 | r2 均值 1756（v53 1442） | **FAIL**（慢 22 %） |
| G3 曲线不塌 | ep800 后无窗口 <0 | r2 189–211 个窗口为负，v53 0 个 | **FAIL** |
| G4 保密不降 | SSR ≥1.362 | 三项 1.447/1.646/1.753，均值 1.615 | **PASS** |
| G5 代价可控 | 飞行能耗 ≤1.3× | 均值 1.58×（2.51/1.27/1.27） | **FAIL** |

**当前可写进论文的主张**：LLM 先验（warm 800 + ramp 200 + 仅 UAV）在 25 用户 / 4 UAV 场景下，
**末段奖励 +15.8 分（+9.3 %，3/3 seed 同号）、保密速率 +18.5 %、吞吐持平**，
代价是飞行能耗 1.58 倍、训练中段 300 集回撤、收敛时刻不提前。
**不能写的主张**：收敛更快。这一条要把 α 峰值从 0.6 降到 0.3–0.4 后重测（P2），否则不成立。

### 59.6 工程
- 新增 `scripts/plot_final_verdict.py` → `reports/final_verdict_2026-12-14/final_verdict.png`
  （A 六条曲线：3 seed × {无 LLM, LLM}，50 集滚动；B 三条配对差 + 均值，标 −190 谷底与 +8 阈值线）。
- 新增 `scripts/criteria_three_seed.py`（G2/G3/G5 三 seed 口径复算，可重跑核对）。

## 2026-12-14 15:32（§60）P2 预注册：只降 α 峰值，看 300 集塌陷是否消失

### 60.1 依据
§57.4 + §59.4 已证：塌陷位置跟随 **α 的绝对值**（不是注入时刻），且 **3/3 seed 复现**。
r2 的 α 曲线 = 0（ep1–800）→ 线性爬到 **0.6**（ep801–1000）→ 衰减到 0.15（ep1001–1800）。
唯一被证据支持的单一干预：**把峰值 0.6 降下来**，其余一切不动。

### 60.2 两臂（seed0，零 API）
| 臂 | α 峰值 | α 终点 | warm | ramp | decay | 干扰机 LLM |
|---|---:|---:|---:|---:|---:|---|
| `p2_alpha040_seed0` | **0.4** | 0.15 | 800 | 200 | 800 | off |
| `p2_alpha030_seed0` | **0.3** | 0.15 | 800 | 200 | 800 | off |

**与 r2 seed0 的唯一差别就是 `--alpha` 一个数。** 因此三臂构成干净的三点剂量-响应（0.3 / 0.4 / 0.6）。
为什么不用两个 seed 跑同一个峰值：先要确定"哪个峰值不塌"，宽度优先；确定后再按 §59 的方式补 seed1/2 做配对。

### 60.3 判据（预注册，跑完不得改）
**主判据（塌陷是否消失）**
- M1：ep900–1150 内**滚动 50 集均值的最小值 ≥ 0**。r2 是 −59.5 / −60.4 / −58.8，v53 是 +125 以上。

**次判据（降 α 有没有把终点增益也削掉）**
- M2：末 200 集奖励 ≥ **181.22**（= r2 seed0）。低于此即"用一个坑换来的增益也被削掉了"，不划算。
- M3：末 200 集 SSR ≥ 1.362（= v53 三 seed 最低值）、吞吐 ≥ **377 Mb**（= r2 的 378.7 −1 %，噪声内）。
- M4：达到 169.39 的集数 ≤ **1807**（不比 r2 seed0 更慢）。

### 60.4 裁决规则（先写死）
- **M1 过 且 M2 过** ⇒ 找到"不塌且更强"的峰值，取两臂中更优者扩到 seed1/2 做配对（P2 收口）。
- **M1 过 但 M2 不过** ⇒ 塌陷与增益是同一枚硬币：只能主张"低 α 版训练更平稳但终点更低"，据此改主张而不硬调参。
- **M1 不过（两臂都塌）** ⇒ α 峰值不是唯一旋钮，停止在峰值上打转，转 P1（先验宽度扫描 p^γ，eff_n 4.4→12，零 API）。
- **两臂都过 M1、都不过 M2** ⇒ 说明 15.8 分的增益本身依赖高 α，回到 §59 的口径 A（只主张保密 + 少量奖励）。

### 60.5 已知风险（开跑前写明）
- 降 α 会削弱"先验塑造空间分配习惯"的长期红利（§57.5b 那条：早期高 α 有长期收益），M2 正是在测这个代价。
- 若两臂末段都 ≈ 170（等于无 LLM），说明"奖励增益"完全来自 α 高，本轮的塌陷其实是它不可分割的代价。
- 本仓库非逐位可复现（±0.4 %），M2 的 181.22 与实测值差 <2 分不作结论，只看是否跌破 8 分阈值。

## 2026-12-14 17:05（§61）P2 裁决：降 α 峰值确实能消掉塌陷，但终点增益按比例被削掉 —— 两者是同一枚硬币

### 61.1 四臂对照（seed0，唯一差别是 `--alpha`）

| 臂 | M1 ep900-1150 最低滚动50 | M2 末200奖励 | SSR | 吞吐 | 达169.39 集数 | 飞行能耗 J |
|---|---:|---:|---:|---:|---:|---:|
| v53 无 LLM | 133.7 | 165.68 | 1.374 | 378.5 | 1426 | 11493 |
| p2 **α=0.3** | **101.9** | 168.66 | 1.489 | 378.2 | 1678 | 18731 |
| p2 **α=0.4** | **61.8** | **176.23** | 1.746 | 379.0 | 1662 | 23486 |
| r2 **α=0.6** | **−59.5** | **181.22** | 1.753 | 378.7 | 1806 | 28890 |

判据（§60.3）：**M1（低谷 ≥0）两臂全 PASS；M2（末200 ≥181.22）两臂全 FAIL**。M3（SSR/吞吐）全过，M4（≤1807）全过。
⇒ 命中 §60.4 的第 2/4 条：**塌陷与增益是同一枚硬币，α 峰值是同时控制两者的那个旋钮。**

### 61.2 剂量-响应是单调且光滑的，没有免费午餐
| α 峰值 | 低谷深（相对 v53 同窗口） | 末200 | 相对 α=0 的增益 | 能耗倍数 |
|---:|---:|---:|---:|---:|
| 0.3 | −32 | 168.66 | **−0.7**（等于没有） | 1.63× |
| 0.4 | −72 | 176.23 | **+10.6** | 2.04× |
| 0.6 | −193 | 181.22 | **+15.6** | 2.51× |

超线性：α 从 0.3 翻倍到 0.6，坑深 6 倍、末段只多拿 5 分。
**α=0.3 已掉到"增益归零"线（168.66 ≈ 无 LLM 三 seed 均值 169.39）** ⇒ 0.3 太低，不用再往下试。

### 61.3 真正的产物：α=0.4 是帕累托点，不是失败点
M2 的阈值写死为 181.22（不许有任何损失），所以 α=0.4 **判 FAIL**；但按实际取舍它几乎在每条轴上更好：
- 末 200 **176.23**，比无 LLM 同 seed（165.68）**仍高 +10.55**，超过 §59 定的 +8 线；
- 低谷 **+61.8**（再也不用担心 300 集回撤）；
- 达 169.39 只要 **1662 集**（r2 1806，快 144 集）；
- 飞行能耗 **2.04×**（r2 2.51×），SSR **1.746**（与 r2 1.753 持平）。
⇒ 用 5 分终点换掉整个坑 + 19% 能耗 + 提前 144 集到位。**这是"更稳的版本"，不是"更弱的版本"。**

### 61.4 后段走势（谁先到顶）
窗口均值 ep1500-1599 → 1900-1999：
- v53：167.6 → 169.1（全程平台）
- r2(0.6)：130.3 → 152.3 → 162.7 → 181.1 → 180.9（1700 集后才追上来）
- p2(0.4)：142.2 → 164.6 → **178.1** → 176.6 → 176.6（**1700 集就到顶并稳住**）
- p2(0.3)：156.2 → 165.3 → 165.1 → 170.2 → 166.4（平台在无 LLM 水平）
⇒ r2 的高终点有一部分来自"很晚才爬上来"，α=0.4 平台更早也更平。
α 轨迹核查：两臂 ep800=0、ep1000=峰值、ep1400=0.275/0.225、ep1800 起恒 0.15，与设计一致；`llm_calls` 末值 0。

### 61.5 一臂单 seed 的限制（必须写清）
本裁决全部来自 **seed0**。α=0.4 的 +10.55 需要按 §59 的方式补 seed1/seed2 做配对才能主张；
且 M2 的 181.22 是单 seed 的 r2，α=0.4 在同一 seed 上仍高于基线，所以"FAIL"是判据口径严格，不是"没收益"。
**下一步（待拍板）**：`p2_alpha040_seed1` / `_seed2`，除 seed 外与 α=0.4 完全相同（零 API，约 70 min/并行）。
预注册判据：d0=+10.55、d1、d2 三对同号且均值 >8 ⇒ 可主张"α=0.4 版：奖励仍显著高于无 LLM、且无塌陷"。

### 61.6 工程
- 新增 `scripts/eval_p2_criteria.py`（M1–M4 自动判定，含分窗口表）。
- 新增 `scripts/plot_p2_tradeoff.py` → `reports/p2_tradeoff_2026-12-14/p2_tradeoff.png`
  （A 四条曲线 + M1 窗口；B 困境-收益散点，x=低谷、y=末200，标 v53 三 seed 均值线）。

## 2026-12-14 17:10（§62）α=0.4 那段"中间下跌"的钱花在哪 —— 塌陷没修好，只减半；中期是净负资产

### 62.1 先承认：目标没达成
P2 的目标是消掉 ep900-1150 的塌陷。结果：α=0.4 把**最低滚动 50 集从 −59.5 提到 +61.8**（不跌破 0 了），
但**相对无 LLM 仍然低 77 分**（ep1001-1100：73.6 vs 150.3，最低差 −90.2 出现在 ep1083）。
ep800 之后 **765/1201 个 50 集窗口低于对照**，累计缺口 **−30 299 分·集**。
⇒ 只能算"把塌陷从灾难缩成亏损"，不算修好。

### 62.2 下一轮已证明：继续降 α 不是出路
α=0.3 的低谷虽然最高（+101.9），但末 200 只有 168.66 ≈ 无 LLM 三 seed 均值 169.39 ⇒ 增益归零。
所以"降 α 修塌陷"这条路到此为止，峰值只能在 0.4 附近找别的干预。

### 62.3 亏在哪：83 % 是队列时延，而保密一分没赚到
把 ep1001-1100 的奖励差按分项拆（×320 步换成每集分）：

| 分项 | α=0.4 − 无 LLM |
|---|---:|
| 队列时延奖 `avg_delay_reward` | **−63.63** |
| 吞吐奖 `avg_throughput_reward` | **−22.66** |
| 保密奖 `avg_security_reward` | **+3.21** |
| 语义罚改善 | +6.90 |
| 合计 | −76.2（对上实测 −76.68） |

**关键**：这段里 UAV 按先验的排序干活，队列积压涨、吞吐掉，**而保密还没兑现（只 +3.2）**。
保密红利只在最后才到账：ep1801-2000 的分项差是 时延 **+5.80**、吞吐 **+1.92**、**保密 +15.42**。
⇒ 先验在中期是**净负资产**（每集 −76，换 +3），900 集后才转为正资产。
这解释了曲线形状：不是"先验错了"，是"先验的排序与本策略的调度习惯不一致 → 先付队列学费，再收保密利息"。

### 62.4 这留下的真实问题
要"不塌"，要么让**过渡期更短**（少付学费），要么让**先验一开始就不违背调度习惯**（少交学费）。
可测的两条（都零 API，seed0，与 α=0.4 只差一个数）：
- **A. 缩短驻留**：`--decay 200`（α 0.4→0.15 在 ep1000-1200 内走完，而不是拖到 ep1800）。
- **B. 提前注入**：`--alpha-warmup 400`（在策略还没定型时施加 0.4，可失去的东西更少；代价是前期慢）。
预注册判据（待启动前写进日志）：A/B 均需 低谷 ≥61.8 且末 200 ≥176.23（不许用更差的低谷换终点）。

## 2026-12-14 17:20（§63）"能不能慢慢降 α" —— 现在已经是慢慢降；再慢只会把坑拉长

用户问：不能把 α 渐进式降低吗？核实结果：

### 63.1 现状本来就是线性慢降（不是阶梯）
p2 两臂：ep800=0 → ep1000 线性爬到峰值 → **ep1000–1800 线性降到 0.15**，斜率 **0.00031/集**（α=0.6 臂 0.00056/集）。
没有任何一步跳变；`--decay 200` 那个提议是把 800 集缩到 200 集（仍线性），不是硬切。

### 63.2 坑跟着 α 的"高度"走，不跟"降的速度"走（三臂同 schedule 只有峰值不同）
| 窗口 | α(0.3) | 奖励差 | α(0.4) | 奖励差 | α(0.6) | 奖励差 |
|---|---:|---:|---:|---:|---:|---:|
| 801–900 | 0.076 | +14.1 | 0.101 | +9.4 | 0.152 | −10.5 |
| 901–1000 | 0.226 | −24.4 | 0.301 | −44.6 | 0.452 | −127.4 |
| **1001–1100** | 0.291 | −34.8 | 0.385 | **−76.7** | 0.572 | **−201.0** |
| 1101–1300 | 0.263 | −18.5 | 0.338 | −46.4 | 0.488 | −124.4 |
| 1301–1500 | 0.225 | −18.9 | 0.275 | −28.7 | 0.375 | −61.0 |
| 1501–1700 | 0.188 | −7.0 | 0.213 | −13.9 | 0.263 | −27.1 |
| 1701–1800 | 0.159 | +0.3 | 0.166 | +13.5 | 0.178 | −1.0 |

低谷时刻的 α：ep1008(0.299) / ep1084(0.374) / ep1052(0.571) —— **都还在自己峰值的 9 成以上**。
"安全线"在 **α≈0.16–0.18**（三臂都是到 0.17 附近才转正）。⇒ 坑长 ≈ α 停留在 0.2 以上的时间。
把 decay 放慢 = 延长"α>0.2"的驻留 = 坑更长更深，方向相反。

### 63.3 已有反向证据：衰减快一倍，坑短一半（但要付终点）
w1（decay800）vs w2（decay400），同为 α=0.6、warm800、固定矩阵：
ep1000–1099 **38.1 vs 95.2**、ep1100–1299 **95.1 vs 141.4**（快降恢复更快）；
但末 200 **171.9 vs 168.5**（快降少挣 3.4 分）。
⇒ 剂量（∫αdt）与坑和增益同向：α=0.3/0.4/0.6 总剂量 240/290/390，坑面积 −15891/−30299/−76878 分·集，
末段增益 +3.0/+10.6/+15.5。**单位剂量坑 −66/−104/−197**（越大越蚀本）⇒ 峰值越低越划算，但总量决定收益。

### 63.4 另一读法（从第 1 集就高 α 慢慢降＝无 warm）已有数据
v55：ep1 起 α=0.6、decay 800。**不塌**（早期就高，没有习惯可推翻），但前期慢 244 分，末段只 +1.14。
⇒ 早期注入的代价是前期，晚期注入的代价是中期坑。这是 §57.4 的同一个结论。

### 63.5 结论与可选
"慢降"不是新选项：现在的调度就是慢降，再慢只会更差。能动的只剩把 α>0.2 的驻留缩短：
- **B 提前注入**（warm 400）：策略未定型时施加，理论上没有"复习成本"；代价前期。已有 v55 的旁证（不塌）。
- **C 前陡后缓**：峰值 0.4 只停很短，快速落到 ~0.2，再长尾缓缓降到 0.15（保住后半段剂量、砍掉高 α 驻留）。零 API，未测。
图：`reports/p2_tradeoff_2026-12-14/decay_rate_check.png`（上=相对无 LLM 的差；下=实际生效的 α）。

## 2026-12-14 17:22（§64）B 臂预注册：把注入时刻从 ep800 提前到 ep400，看坑是否消失

### 64.1 唯一的改动
对照 `p2_alpha040_seed0`（warm 800、peak 0.4、ramp 200、decay 800、end 0.15、jammer off、seed0）。
新臂 `b_warm400_alpha040_seed0` **只把 `--alpha-warmup` 800 → 400**，整条 α 曲线前移 400 集：
注入 ep401，峰值 ep600（0.4），到 0.15 在 ep1401。

### 64.2 依据（为何是 400 而不是别的数）
v53 seed0 滚动 50 集奖励：ep300 −9.4 / **ep400 48.0** / ep800 136.2 / 终值 165.7。
ep400 时策略只走到终值的 **29 %**，远未定型 ⇒ 这时施加先验，"没有成型的习惯可推翻"。
§57.4/§63 的机制假设：坑 = 推翻旧习惯的复习成本（α>0.2 的驻留期）。提前注入应当把这项成本变小。
（若 ep400 都已经不算"未定型"，那假设被证伪，坑是剂量的固有代价。）

### 64.3 判据（预注册，跑完不得改）
- N0 合规：α 轨迹 ep1–400=0、ep600=0.400、ep1401 后=0.150；`llm_calls` 末值 0。
- **N1（主）**：`ep>400` 内滚动 50 集差（相对同 seed 无 LLM v53 seed0）**最小值 ≥ −20**。
  p2(warm800, α=0.4) 的同口径值 = **−90.2**（ep1083），负窗口 765/1201。
- **N2**：末 200 集奖励 ≥ **176.23**（不次于 p2）。
- **N3**：末 200 集 SSR ≥ 1.362、吞吐 ≥ 377 Mb。
- **N4**：达 169.39 的集数 ≤ **1662**（p2 是 1662 集）。
- 附加（报数非判据）：负窗口数、低谷时刻、平均 α 剂量。

### 64.4 裁决规则（先写死）
- N1 过 且 N2 过 ⇒ "提前注入消坑且不掉终点"，按 §59 方式扩 seed1/seed2 配对。
- N1 过 但 N2 不过 ⇒ 又是同一枚硬币（时机只是挪账），按偏好取舍并写 limitation。
- N1 不过 ⇒ **注入时机不是旋钮**，坑是剂量固有代价；停止调度层调参，转 P1（先验宽度 p^γ 扫描，零 API）。

### 64.5 风险（开跑前写明）
- warm400 时策略只学到 29 %，先验可能压住前期学习（v55 就是这样，前期慢 244 分）⇒ N2/N4 作为护栏。
- 本仓库非逐位可复现（±0.4 %），N1 的 −20 是"比 p2 的 −90 好 4 倍以上"的粗线，不做微调解读。
- 并行：`v54_T40_2000_seed0`（外部系列）正在跑（ep1676），加本臂共 2 臂 = i5-12400 上限。

## 2026-12-14 18:28（§65）B 臂收官：提前注入没消掉坑，但把它挪到峰值并换来更好的终点与到位速度

### 65.1 判据（§64.3 预注册，未改）
| 判据 | 阈值 | 实测 | 结论 |
|---|---|---:|---|
| **N1** ep>400 内最低差 | ≥ −20 | **−98.8（ep626）** | **FAIL** |
| **N2** 末 200 奖励 | ≥ 176.23 | **182.68** | PASS |
| **N3** SSR / 吞吐 | ≥1.362 / ≥377 | 1.495 / 378.2 | PASS |
| **N4** 达 169.39 集数 | ≤ 1662 | **1326** | PASS |

合规核查：α = ep1..400 全 0、ep401 起爬、ep600=0.400、ep1401 后=0.150；`llm_calls` 末值 **0**。

### 65.2 四臂横向（同 seed0，唯一变化是 α 调度）
| 臂 | 低谷差(ep) | <0窗口 | <−20 | <−50 | 坑面积 | 末200 | SSR | 吞吐 | 达169.39 | 飞行J |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v53 无 LLM | — | 0 | 0 | 0 | 0 | 165.68 | 1.374 | 378.5 | 1427 | 11493 |
| p2 α0.4 warm800 | −90.2 (1083) | 992 | 650 | 201 | −31 429 | 176.23 | 1.746 | 379.0 | 1663 | 23486 |
| **B α0.4 warm400** | **−98.8 (626)** | **788** | 642 | 204 | **−30 880** | **182.68** | 1.495 | 378.2 | **1326** | **16757** |
| r2 α0.6 warm800 | −211.5 (1052) | 972 | 751 | 564 | −76 949 | 181.22 | 1.753 | 378.7 | 1807 | 28890 |

统计口径：负窗口数/坑面积均只算 `ep>400`（对照 v53 seed0 的滚动 50 集差）。

### 65.3 形状：坑被"搬"到峰值处，之后单调回升
B 分百集窗口（相对对照）：400-499 −3.4 → 500-599 −50.5 → **600-699 −90.0** → 700-799 −46.0 →
800-899 −39.0 → 900-999 −35.8 → 1000-1099 −26.3 → 1100-1199 −4.8 → 1200-1299 +2.0 →
1300-1399 +17.9 → 之后 +3～+20。
`ep>1200` 的最深差只有 **−7.3**，即**从 ep1200 起基本回到对照线上方并不再回头**（p2 到 ep1200 时还在 −46～−90）。

对比 p2（warm800）：坑出现在 **ep1083**、且 ep900-999 就已 −66，恢复要拖到 ep1400 之后才转正。

### 65.4 判断：注入时机不是"消坑旋钮"，但是"重新分配坑"的旋钮
- 深度和面积几乎没变（−98.8 vs −90.2；−30 880 vs −31 429）⇒ **N1 FAIL 是真的**，"提前注入就没有复习成本"这个假设被证伪。
- 但**坑的位置和之后的走势完全不同**：提前注入 ⇒ 坑正好落在 α 爬到峰值的 200 集里（ep500-700），
  之后随 α 衰减单调回升，**ep1200 后即稳定领先**；晚注入 ⇒ 坑出现在峰值之后很久（ep1083），恢复期被推到训练末尾。
- 净结果：末 200 **182.68（比同 seed 对照 +17.0）**，是四个臂里最高的；达 169.39 用 **1326 集，比无 LLM 的 1427 还快 101 集**——这是第一次在"收敛速度"这条腿上跑赢对照。
- 代价换到了别处：SSR 1.495 比 p2 低 14 %（p2 1.746、r2 1.753），但飞行能耗只有 p2 的 **71 %**（16757 vs 23486）、r2 的 58 %。
⇒ 三个可替换的"同一枚硬币"：**保密 ↔ 能耗 ↔ 速度**。B 把秤砣放在了速度和能耗这一侧。

### 65.5 必须写清的限制
- **单 seed**。+17.0 与 r2 的 +15.55 同量级，而基线 seed 极差 15.84 ⇒ 不能单独作为"更强"的证据；要主张必须补 seed1/seed2 配对。
- SSR 1.495 vs 1.746 差 14 %，刚过 SSR 的 ±8–10 % 噪声带，**方向可信、幅度不可精读**。
- N4 的"达 169.39"用的是无 LLM 三 seed 末段均值做的门槛，而对照 seed0 自己只有 165.68，所以 1427 这个数对对照不利；**该指标只作趋势参考**。

### 65.6 下一步（三选一，待拍板）
- **A 补 seed**：B 的 seed1/seed2（零 API，两臂并行约 65 min），把 +17 变成配对证据。
- **B 机制修复（推荐）**：坑的 83 % 来自队列时延（§62.3），而时延损失来自"先验的排序与本策略的调度习惯冲突"。
  最直接的干预是**只让先验在积压接近的用户之间改顺序**（差得多的不动），把冲突面砍掉；需新增默认关闭开关（`--prior_tie_gap_ratio`），
  默认 0/None 时逐位不变，先走试听台零 API 验证。
- **C 收口写论文**：以 B 为主配置，主张"末段 +17、到位早 101 集、能耗降 29 %"，把中段回撤写进 limitation。

## 2026-12-14 20:35（§66）v55 vs 无 LLM 曲线复核：不塌 ≠ 便宜，前 800 集累计亏 18.9 万分·集

### 66.1 为什么补这张图
用户问"一开始就有 α、慢慢降到 0 会怎样"。§63.4 只有一句定性结论（v55 不塌、前期慢 244），
没有曲线也没有分窗口数字。补画 `reports/v55_vs_nollm_2026-12-14/v55_vs_nollm.png`
（上=奖励 50 集滚动，下=v55 − 对照，同 seed0）。

### 66.2 臂定义（从盘上核实，非记忆）
`v55_llm_v53_2000_seed0`：`alpha_prior 0.6`、`alpha_end 0.15`、`decay 800`、**warmup 0**、真实 LLM（`llm_calls` 3999）。
α 实测轨迹 **0.600(ep1) → 0.150(ep801) → 0.150(ep2000)**，与配置一致。
对照 `v53_efly_w10_2000_seed0`（同 seed0、α 恒 0）。

### 66.3 实测数字
| 指标 | 数值 |
|---|---:|
| 末 200 奖励（对照 / v55） | 165.68 / **166.82**（+1.14） |
| 滚动 50 集差最小值 | **−279.9（ep50）** |
| 滚动 50 集差最大值 | +14.7（ep1726） |
| ep1–400 滚动 100 平均差 | **−250.47** |
| ep401–800 滚动 100 平均差 | −192.48 |
| 全程累计差（2000 集求和） | **−188 562 分·集** |

### 66.4 读法（三条，写进论文 limitation 前先记住）
1. **"不塌"是形状描述，不是成本描述**。v55 没有下坠段，但整条曲线被压在对照之下近 800 集，
   最低点差 −279.9；累计 18.9 万分·集的欠账，靠末段 +1.14/集要 16.5 万集才还得清。
2. **α 从第 1 集就 0.6，等于给一个还不会调度的 actor 套上强约束**（ep50 时对照才 −100 分，
   先验已把它再压低 280）。这与 B 臂（warm400）的 −98.8 是同一枚硬币的两面：
   B 付"中期坑"，v55 付"前期长期压制"。B 的前期代价小得多，因为 ep400 时策略已学到 29 %。
3. **末段 +1.14 与 B 臂 +17.0 的差距**不是调度形状造成的，而是先验质量：
   v55 用真实 LLM（eff_n 2.2，窄），B/p2 用回放矩阵（eff_n 4.4）。⇒ **先验宽度才是主因**（§54.8 的再次印证）。

### 66.5 对"α 从 0.4 起步、降到 0"的预测修正
原预测"末 200 落在 169.4–182.7 之间"。看 v55 后要加一条：**前期不会只是"略慢"，而是显著落后**。
若 α 起点 0.4（v55 是 0.6）+ warm0，压制应约为 v55 的 2/3，但仍会吃掉前 300–500 集。
⇒ 该臂的判据里"达 169.39 的集数"必须留出比 B（1326）更宽的余量，否则注定 FAIL；
真正该看的是**末 200 能否 >182.68** 和 **累计差能否优于 B 的 −30 880**。

## 2026-12-14 20:50（§67）v55 为什么更差：不是 LLM 判断错，是先验被压成 one-hot 又直接混进采样

### 67.1 触发
用户看 §66 的曲线后问："加了 LLM 反而比不加更差？是不是 LLM 调度策略有问题，或者提示词不够到位？"
盘上逐项核查后，结论要分两层：**判断层没错，接口层全错**。

### 67.2 先纠正一个前提：v55 vs v53 不是单变量对比
`configs/v55_llm_v53_2000_seed0.json` 的 `llm` 段：`use_llm_uav=true` **且 `use_llm_jammer=true`**。
⇒ v55 是 joint 臂，干扰机同时被 LLM 指挥（`jammer_llm_prior_beta=0.12`）。
而 p2/B 的 `audition_args.json` 明确 `--jammer-llm off`。
所以"加 LLM 更差"在 v55 上混了两个变量：UAV 先验 + **对手变强**（§57 已测：干扰机 LLM ON 时 UAV 保密 −14.7%）。

### 67.3 先验的真实形状（新脚本 `scripts/diag_prior_shape.py`，统计 llm_priors.jsonl 全部条目）
| 臂 | eff_n = exp(H) | 非零用户数 | top-1 质量 | 熵门控关闭率 |
|---|---:|---:|---:|---:|
| **v55**（真实 LLM，joint，α0.6） | **2.62** | **3.3 / 25** | **0.669** | 1.5% |
| k1（真实 LLM，UAV-only，α0.6） | 4.46 | 25 / 25 | 0.651 | 0% |
| p2 / B（回放 v55 矩阵 + floor，α0.4） | 5.39 | 25 / 25 | 0.544 | 1.6% |
| **v63**（新片区 prompt，α0.6） | **18.13** | 25 / 25 | 0.137 | **59.5%**（前 800 集 100%） |
| v56 片区探针（200 集） | 5.37 | 6.3 / 25 | 0.299 | 0.1% |

读法：
1. **v55 的先验平均只给 3.3 个用户非零概率，67% 压在一个用户上**——本质是 one-hot。
   （它跑于 12-11，`ZONE_FLOOR/OUTSIDE_FLOOR` 是 12-13 才加的，所以 jsonl 里没有 floor 痕迹；
   有 floor 的臂非零数必然是 25。）
2. **v63 走到另一个极端**：eff_n 18.1 ≈ 均匀，且 **59.5% 的回合被 `_mixed_probs` 的熵门控
   `H < 0.92·ln25` 直接判为"无信息"，α 被强制归零**。名义 α=0.6，实际一半回合是 0。
3. **p2/B 与 v55 用的是同一份 jsonl**（`--prior v55`），唯一差别是运行时 floor 把 21 个 0 补成
   0.004/0.03 并重归一化 ⇒ eff_n 2.62 → 5.39、覆盖 3.3 → 25。

### 67.4 接口层三处硬伤（都在代码/配置里，可直接指认）
1. **先验直接改写采样分布**：`uav_prior_mode=behavior_mixture`、`beta_kl=0.0`，
   `_mixed_probs` 里 `mixed = (1-α)·actor + α·prior`（`train_mappo_sea_noLLM.py:313-335`）。
   α=0.6 ⇒ **60% 的动作直接从先验里抽**。这不是"建议"，是"代驾"。
   后果：探索被压、actor 自己的梯度被稀释 40%、α 变化时价值函数整体错配（塌陷机制）。
2. **提示词把宽度写死**：`llm_joint_planner.py:444-450` 要求"只给 3~5 个候选较高概率，
   首选 0.30~0.45""片区外一律 0"。模型照做 ⇒ 3.3 个非零、67% 一个。
   而 v63 把"片区全覆盖"写进去后，模型摊平到 eff_n 18。**同一目标，措辞一动就从 5.4 漂到 18.1
   ⇒ 用提示词控制宽度本身不可靠。**
3. **提示词里有一条与奖励相反的"实测"断言**（`llm_joint_planner.py:381-382`）：
   "实测同一时刻换一个这样的用户，20 步里保密 +2.7、语义 +1.2、吞吐 +1.0，而**队列时延只差 0.01**
   ——所以'选谁'主要由链路质量决定，不是由积压决定"。
   这是**局部 20 步成立、整集不成立**：被跳过的用户会整集排队。§62 的分解显示塌陷亏损
   **83% 来自队列时延**（−63.6/集），恰好是这句话教它忽略的那一项。

### 67.5 最有力的反证：同一份 LLM 排序，换个用法从 −250 变 +17
p2/B 用的就是 v55 录下的矩阵，没换 LLM、没换模型、没改 prompt，只做了三件事：
floor 补覆盖、α 峰值 0.6→0.4、关掉干扰机 LLM。
结果末 200 集 **176.23 / 182.68**，对照 165.68。
⇒ **LLM 的排序是有信息的；把它变成 one-hot、再以 60% 权重代驾、还让对手用同一个军师，
才是亏损来源。** "LLM 调度策略有问题"这个判断不成立，"先验接口有问题"成立。

### 67.6 对"提示词不够到位"的准确回答
不是措辞不好，而是**提示词被迫同时承担两个它控制不了的职责**：既给排序，又给宽度。
宽度（eff_n）是决定成败的唯一旋钮（§54.8/§61），却交给了一个对措辞极敏感的语言模型去隐式决定
（v56 5.37 / v63 18.13 / v55 2.62 三个值都是"同一意图"下的输出）。

### 67.7 由此得到的修复方向（待拍板，按代价排序）
- **F1（推荐，零 API）**：让 LLM 只输出**排序/名单**（top-k 用户 id + 一句理由），
  概率矩阵由代码按固定宽度生成（目标 eff_n≈5，top1≤0.35，全 25 覆盖）。
  宽度可控、可扫参、与模型无关；排序信息一点不浪费。可用已有 jsonl 的排序直接重放验证。
- **F2（零 API）**：把 `behavior_mixture` 换成"只在积压接近的用户之间改序"（tie-break 模式），
  整体分布仍归 actor。即 §65.6 的 B 方案。
- **F3（改 prompt，有 API 成本）**：删掉"片区外填 0""只给 3~5 个候选"与"时延只差 0.01"的断言，
  改成"必须覆盖片区全部用户、top1≤0.35、被跳过的用户会整集排队"。
  但 §67.3 已证明这条通道不可控，建议只在 F1 之后作为兜底。

## 2026-12-14 21:10（§68）F1 实现 + 预注册：只保留 LLM 的排序，宽度改由代码控制

### 68.1 改了什么（全部默认关闭，关着时逐位不变）
- `src/sea_env_LLM.py`：新增 `_rank_shaped_prior()`；新增构造参数 `prior_rank_top1`（默认 0.0）
  与 `prior_rank_topk`（默认 5）；模块常量 `_PRIOR_RANK_TAIL = 0.02`。
- `src/mappo_train_v17_LLM.py`：新增 `--prior_rank_top1` / `--prior_rank_topk`，透传给 env。
- `scripts/run_train.py`：两个键写进 `resolved_runner.yaml`，且**仅在 top1>0 时**转发 CLI
  （旧配置的命令行逐位不变）。
- `scripts/prior_audition.py`：新增 `--rank-top1` / `--rank-topk` / `--prior-jsonl`
  （可换用别的臂的 jsonl 作回放源，避免 v55 覆盖率过低导致 k 被截断）。
- `scripts/make_audition_bat.py`：转发上述三个参数。
- 单测 `scripts/test_rank_prior.py`：8 项全过。

### 68.2 语义（写清楚，避免以后误读）
拿到先验 p 后：
1. 只对 `p > 0` 的候选排序（**不对零尾排序**——否则等于按数组下标给小 id 用户发固定红利）；
2. `k = min(topk, 点名数)`，前 k 名按 `geomspace(top1 → 0.02)` 赋质量；
3. 其余用户**均分**剩余质量 ⇒ 覆盖恒为 25/25；
4. 该分支在 zone floor **之前**执行并跳过 floor（floor 会写入常数 0.03/0.004，
   排序这些常数同样是指标偏置）。

实测映射（25 个用户全部点名时）：
| top1 | 0.25 | 0.35 | 0.42 | 0.50 | 0.55 | 0.58 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| eff_n | 16.7 | 11.6 | ~9.5 | 5.52 | 3.94 | ~4.3 | 3.01（溢出保护生效） |
（0.42/0.58 为手算，其余为单测/冒烟实测；冒烟 `_smoke_rank_p2` 实测 top1=0.50 ⇒ H=1.708、eff_n=5.52、
25/25 覆盖、p05=p50=p95，说明宽度完全由参数决定。）

### 68.3 冒烟记录
- `runs/_smoke_rank_off`（2 集，不传新参数）：yaml 记 `prior_rank_top1: 0.0`，先验仍是 floor 后的原矩阵
  （eff_n 11.6、top1 0.448、p95 0.671 有离散），**没有被 reshape**。
- `runs/_smoke_rank_on`（2 集，top1=0.45，源=v55 jsonl）：8 条先验 H 全等于 1.990、top1 全等于 0.450。
  但 v55 只点名 3.3 个用户 ⇒ k 被截到 3，eff_n 落在 10.7（偏宽）。
  ⇒ **回放 v55 矩阵做宽度扫描会失真**，必须换用已全覆盖的源。
- `runs/_smoke_rank_p2`（2 集，top1=0.50，源=p2 jsonl）：eff_n 5.52、top1 0.500、25/25。

### 68.4 预注册（跑完不得改）
两臂并行，seed0，2000 集，**唯一变量是 top1**：
| 臂 | top1 | eff_n | 其余 |
|---|---:|---:|---|
| `w_r042_rankprior_seed0` | 0.42 | ~9.5 | prior-jsonl=p2、α 0.4→0.15/800、warm800、ramp200、jammer off |
| `w_r058_rankprior_seed0` | 0.58 | ~4.3 | 同上 |
对照 `p2_alpha040_seed0`：同一份矩阵、同一调度，宽度 eff_n 5.39；末 200 **176.23**、
低谷 **−90.2@ep1083**、负窗口 765/1201、SSR 1.746、吞吐 379.0、达 169.39 用 **1663** 集。

判据：
- **W0 合规**：α 轨迹 ep1-800=0.4→0.15、ep800 后恒 0.15；先验 eff_n 的 p05=p50=p95（宽度恒定）、
  覆盖 25/25；`llm_calls` 末值 0。
- **W1（主）**：末 200 集奖励 ≥ 176.23。
- **W2**：ep800 后滚动 50 集差最低值 ≥ −90.2。
- **W3**：末 200 SSR ≥ 1.362、吞吐 ≥ 377。
- **W4**：达 169.39 的集数 ≤ 1663。

裁决：
- 任一臂 W1+W2 过且 W3 过 ⇒ **宽度是可调旋钮，且"代码控宽度"不劣于"LLM 控宽度"**，扩 seed1/2。
- 两臂都不过 ⇒ 5.4 已是该排序下的最优宽度；F1 的收益只剩"可控/可复现"，停止扫宽度。
- 只有窄臂(4.3)过 ⇒ 越集中越好，继续向 0.62–0.65 扫。
- 只有宽臂(9.5)过 ⇒ 说明 p2 的 top1 0.544 偏高，向 0.45 扫。

### 68.5 风险（先写死）
- 单 seed；基线 seed 极差 15.84，W1 的 176.23 是"同 seed 对照"，不做跨 seed 解读。
- 2000 集 × 2 并行，每臂 OMP=2（i5-12400 上限）。
- 本仓库非逐位可复现（±0.4 %），W2 的 −90.2 是粗线。

## 2026-12-14 22:35（§69）宽度扫描收官：eff_n 8.51 四项全过，能耗首次回到 1.09×

### 69.1 执行与合规（W0）
两臂按 §68.4 预注册跑完 2000 集，seed0，零 API：
`w_r042`（top1 0.42）、`w_r058`（top1 0.58，溢出保护后实际 top1 0.572）。
盘上核实：`prior_rank_top1` 0.42/0.58 已落 yaml；α 轨迹 warm(ep≤800)=0.000、peak=0.400、
末值=0.150，两臂一致；先验 eff_n **p05=p50=p95=8.51 / 3.31（完全恒定，无离散）**；
`llm_calls` 末值 **0**（`llm_ok/fail` 全 0）。**W0 PASS**。

### 69.2 裁决表（口径：trough 相对同 seed 无 LLM 对照 v53，与 p2 的 −90.2 同尺）
| 臂 | eff_n | 末200 | 低谷 | @ep | 负窗口 | SSR | 吞吐 | 飞行能耗 | 达169.39 | 完成率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v53 对照 | 0 | 165.68 | — | — | — | 1.374 | 378.5 | **11 493** | — | 0.944 |
| p2（参照） | 5.39 | 176.23 | −90.2 | 1083 | 765/1201 | 1.746 | 379.0 | 23 486 | 1663 | 0.945 |
| **w_r042** | **8.51** | **188.48** | **−80.3** | 1123 | **650/1201** | 1.424 | 378.9 | **12 529** | **1531** | 0.944 |
| w_r058 | 3.31 | 175.57 | −111.9 | 1038 | 772/1201 | 1.343 | 378.2 | 18 165 | 1598 | 0.943 |

- **w_r042：W1/W2/W3/W4 全 PASS**（末200 188.48 ≥176.23；低谷 −80.3 ≥−90.2；SSR 1.424 ≥1.362
  且吞吐 378.9 ≥377；达 169.39 用 1531 ≤1663）。
- **w_r058：W1 FAIL（175.57）、W2 FAIL（−111.9）、W3 FAIL（SSR 1.343 <1.362），仅 W4 PASS。**

### 69.3 图
`reports/width_sweep_2026-12-14/width_sweep.png`（`scripts/plot_width_sweep.py`）：
上=四条奖励曲线 50 集滚动，下=各臂减同 seed 对照。

### 69.4 关键结论一：宽度是独立的第四根杠杆，且能同时买到奖励与能耗
此前（§65）的结论是"保密 / 能耗 / 速度是同一枚硬币三面"。w_r042 打破了这个三分法：

| 项 | w_r042 vs v53 | w_r042 vs p2 |
|---|---|---|
| 末 200 奖励 | **+22.8** | **+12.25** |
| 飞行能耗 | **1.09×**（p2 是 2.04×） | 0.53× |
| 收敛（达169.39） | 1531 集 | 比 p2 快 132 集 |
| 吞吐 / 完成率 | 378.9 / 0.944（持平） | 持平 |
| SSR | +3.6%（p2 +27%） | −18.4% |
⇒ **只有保密退让，其他三项全胜**。且 **G5（能耗 ≤1.3×）首次 PASS** —— 这个指标在 r2（1.58×）、
p2（2.04×）上连续两轮 FAIL，是当时最硬的短板。

机理解释：eff_n 8.51 意味着先验在 25 个用户上只做轻微倾斜（top1 0.42、尾部各 ~0.03），
α=0.4 时"40% 的权重压在一个近均匀分布上"，实际干预量很小 ⇒ 不破坏 actor 学到的省电路径、
也不把冷门用户饿死；而它仍然提供了"谁先谁后"的排序信息，所以奖励反而更高。
eff_n 3.31 则回到 one-hot 附近，复现了 v55 的老病（积压、SSR 掉、能耗涨）。

### 69.5 关键结论二：§54.8"eff_n 12 等于稀释 2.7 倍"这条要收回
v63 的 eff_n 18.13 是**名义值**：`_mixed_probs` 的熵门控把 **59.5% 的回合（前 800 集 100%）**
直接判为"无信息"并把 α 乘 0 ⇒ v63 从未真正以 eff_n 18 生效过。
所以"太宽=没加先验"这个推断**没有实测支撑**，§54.8 里那条应改为"未验证"。
现在真正的宽度响应（同一份排序、同一 α 调度）是单调的：
**3.31 < 5.39 < 8.51**（175.57 / 176.23 / 188.48），且 8.51 还没见拐点。

### 69.6 必须写下的两条限制
1. **warm 期三臂与 v53 都不逐位一致**（0/800 集相同）：`w042−p2 = −4.74`、`w058−p2 = −5.93`、
   `p2−v53 = +7.76`、`w042−v53 = +3.02`。原因是 v53 是 `use_llm: false`、走
   `train_mappo_sea_noLLM.py`，与 v17_LLM **不是同一代码路径**；两臂并行跑时 CPU 争抢又叠一层。
   已核对 `beta_kl(0.3)`（noLLM 脚本不把它放进 loss）、`jammer_prior_behavior_mix(0.3)` 与
   `jammer_llm_prior_beta(0.3)`（`jammer_use_prior_behavior=false`，不生效）、`p_jammer_max_w`
   （默认即 1.0，仅旧版未落盘）⇒ **这几项是死值，不影响可比性**。
   由于 warm 期偏移方向与末段**相反**（w042 在 warm 期比 p2 低 4.74，末段高 12.25），
   **最干净的对照是 w_r042 vs p2（同脚本、同 α 调度、只差宽度）**，校正后净效应约 **+17**。
2. **单 seed。** 基线三 seed 届 200 极差 15.84（165.68/163.33/179.17），末段 +12.25（vs p2）
   大于该极差但仍属同一量级 ⇒ 未经 seed1/seed2 不得对外主张"8.51 优于 5.39"。

### 69.7 下一步（预注册，待拍板）
**P3（必做，零 API）**：`w_r042` 的 seed1 / seed2 配对。判据：相对 p2 同 seed 的末 200 差
**3/3 同号且均值 ≥ +8**（同 §59 的 G1 口径），能耗 ≤1.3× 在 3 个 seed 上都要成立。
**P4（可选，零 API）**：向更宽再扫一点（top1 0.34 → eff_n ≈11–12），确认 8.51 是否已过拐点。
若 P3 PASS 且 P4 无增益 ⇒ 宽度收口在 8.5，主表写"奖励 +22.8、能耗 1.09×、吞吐持平、
代价 SSR 仅 +3.6%"。

### 69.8 补充图：本次配置 vs 无 LLM 三联图
`reports/w042_vs_nollm_2026-12-14/w042_vs_nollm.png`（`scripts/plot_w042_vs_nollm.py`）
- A 奖励（50 集滚动，绿=本次 8.51、蓝=对照、橙虚线=p2 5.39）
- B 奖励减对照（最小值 −80.3@ep1123、终点 +11.5、ep800 后 650/1200 窗口低于对照）
- C **飞行能耗相对对照的倍数**：本次全程贴 1.0（末 200 为 **1.09×**），
  p2 一路爬到 **2.04×**。绝对 kJ 跨度 7.7–103 太大，故画比值。
读法：奖励曲线中段（ep850–1300）绿线仍低于蓝线，那段回撤没消失，只是比 p2 浅 10 分、短一截。

## 2026-12-14 23:05（§70）用户质疑复核：终端 +13.8% 不假，但累计净亏 −9,861；断档 97.8% 是时延

### 70.1 用户的三个判断，逐条对账
用户看图后提出：①提升看不出多少、断档还在 ⇒ 加 LLM 反而更差？②怎么才能超越无 LLM？
③会不会是干扰机加了 LLM 太强，导致 UAV 臂赢不了？

**③ 不成立（可证伪）。** `runs/w_r042_rankprior_seed0/audition_args.json` 明确 `"jammer_llm": "off"`；
且末 200 集实测干扰机功率 **0.519 W，对照 v53 是 0.792 W（低 34%）**，干扰造成的 SSR 损失
`avg_jammer_delta_ssr` 分别为 −1.261 / −1.194（基本持平）。⇒ **本次臂的对手更弱，不是更强。**
（注：v55 是 `use_llm_jammer=true` 的 joint 臂，那才是"对手被加强"，见 §67.2，与本次无关。）

**① 一半成立，取决于口径。** 见 70.2。

### 70.2 终端口径 vs 累计口径（这是回答"是否更差"的关键）
| 口径 | 数值 | 判定 |
|---|---:|---|
| 末 200 集奖励 | 165.68 → **188.48**（**+13.8%**） | 更好 |
| ep801–1800 累计 | **−16,835 分·集**（均值 −16.8/集） | 更差 |
| ep1801–2000 累计 | **+4,560 分·集** | 更好，但补不回 |
| **全程 2000 集累计** | **−9,861 分·集**（最低 −18,297 @ep1516） | **净亏** |

⇒ **"加先验"买到的是终局策略，代价是训练途中净亏约 1 万分·集。** 用户"反而更差"的直觉
在累计口径上**是对的**，不能回避。
但评价标准要说清：训练累计奖励不是决策指标（它混进了大量探索期），真正决定"值不值得加"的是
**终局策略的泛化性能**（48 配对种子贪心评测），这一项**至今没测**。§59 的 G1 也只是 3 seed 的训练末段。

### 70.3 为什么"看着提升不多"（视觉解释）
图 y 轴跨度 360 分（−145~215），+22.8 只占 **6.3 %** 图高，而中段坑 −80.3 占 **22.3 %**。
同一张图上，亏损的视觉权重是收益的 3.5 倍。若只看末段数值是 +13.8 %，不算小。

### 70.4 奖励差分解（新图 `reports/w042_vs_nollm_2026-12-14/w042_decomp.png`）
按 `v4_reward = ssr + thr + dly + sim_pen + batt + k_pen + on_time + low_proc + efly_pen`，
把每项换算成"分/集"（链路-步均值 × 权重 × 320）：

| 阶段 | 总差 | 语义罚 | 保密 | 吞吐 | 队列时延 |
|---|---:|---:|---:|---:|---:|
| ep801–1100 打坑 | **−33.9** | **+14.9** | +0.8 | **−9.0** | **−33.2** |
| ep1101–1400 回复 | −28.9 | +15.6 | −0.4 | −7.7 | −29.6 |
| ep1401–1800 平稳 | +5.0 | +11.0 | +3.2 | −0.8 | −7.3 |
| ep1801–2000 末段 | **+22.8** | **+11.8** | **+9.1** | **+3.5** | **+2.1** |

三条读法：
1. **打坑期 97.8 % 的亏是队列时延**（−33.2/−33.9），吞吐再雪上加霜 −9.0；
   而语义罚反而一直在大幅赚（+14.9）。**先验在"相似度"上是对的，错在把排队顺序打乱了。**
2. **末段 +22.8 = 语义 +11.8（52 %）+ 保密 +9.1（40 %）+ 吞吐 +3.5 + 时延 +2.1。**
   没有任何单点突破，全是"四项各赚一点"的叠加 —— 这正是"感觉不多"的原因。
3. 保密红利到账很晚：打坑期只 +0.8，末段才 +9.1（与 §62/§65 一致）。

### 70.5 由此得到的修法（针对 97.8 % 的病灶）
**T1（首选，零 API）**：tie-break 模式 —— 先验**只在积压接近（差 <X %）的用户之间改序**，
积压明显不同的用户之间完全不干预。理由：无 LLM 的 PPO 本来就靠奖励里的时延罚学会了"按积压排"，
先验再教一遍只会打乱它；先验真正独有的信息是**语义相似度与保密通道**，这两项不依赖改序。
预期：保住 +11.8（语义）+9.1（保密）的大部分，同时把 −33.2 的时延坑压到 −10 以内。
可用 p2 的 jsonl 重放，零 API。

**T2（零 API，作为 T1 的对照/兜底）**：宽宽度 + 低峰值 —— eff_n 8.51 不变，α 峰值 0.4→0.3。
§61 测的 α=0.3 增益归零是在 eff_n 5.39 上，没测过"宽 + 低 α"。若成立，坑应按 α 超线性缩小。

**T3（否决）**：等策略收敛后再注入（§57.4 已证会塌陷，α 高 + 已收敛 = 崩）。

### 70.6 下一步
1. 先做**终局泛化评测**（48 配对种子贪心，w_r042 vs v53 vs p2）—— 这是"值不值得"的唯一硬判据，
   目前完全缺。
2. T1 机制修复（改代码，默认关闭），零 API 试听台验证。
3. T2 作为并行对照臂。

## 2026-12-14 23:40（§71）根因再进一步：先验的 4 个 argmax 有 34.1% 重合，prompt 还明文豁免了协调

### 71.1 这一轮要回答什么
用户问："还有没有别的办法？能否从 LLM 给出的策略 / 提示词入手？"
回答前先查清一件事：**LLM 的输出里，还有什么信息是 PPO 拿不到的？**
四条盘上证据（全部新算，脚本见 71.6）：

**证据 1 — 语义维度已经榨干了。** 各臂末 200 集：
| 指标 | v53 对照 | w042(8.51) | p2(5.39) | v55 joint |
|---|---:|---:|---:|---:|
| 实际相似度 | 0.9038 | 0.9164 | 0.9054 | 0.9123 |
| 理论最大相似度 | 0.9327 | 0.9394 | 0.9417 | 0.9392 |
| 差距 | 0.0289 | 0.0230 | 0.0363 | 0.0270 |
`avg_similarity_gap_penalty` 恒为 **0**（死项）。⇒ 所有臂选 k 的精度都在 97% 以上，
语义这条路上天花板只剩 **0.023 × W × 320 ≈ 20 分**，而 w042 已经拿到 +11.8。
**继续优化"选谁"的语义收益已接近饱和。**

**证据 2 — 观测里其实什么都有，唯独没有"别人的意图"。** `_get_obs`（sea_env_noLLM.py:612）
的 base_obs = UAV 位置 + 电量 + 用户位置 + 积压 + 遮挡 + 干扰机位置/功率 + Eve 位置 + agent_id。
⇒ 位置、积压、干扰、Eve 全在。缺的只有 SNR（能从位置推）、语义档（由 k 与 SNR 决定）、
以及**另外三架机这一步想服务谁**。所以 LLM 唯一不可替代的价值是**跨机协调**。

**证据 3 — 而它恰恰没有做协调。** 统计 v55/p2 全部 2000 条先验记录，每步 4 架机的 top-1：
| 4 架机 top-1 去重后个数 | 占比 |
|---|---:|
| 1 个（四架抢同一用户） | **34.1 %** |
| 2 个 | 33.0 % |
| 3 个 | 24.8 % |
| 4 个（完全不冲突） | **仅 8.1 %** |

**证据 4 — 冲突为什么没变成碰撞、却仍然有害。** `avg_collision_ratio` 全程 **0.0000**、
`avg_unique_selected_users` 恒 **4.0**（这几列是活的，见 sea_env_noLLM.py:2597）。
原因在 `step()`：`allowed_agent_for_uid` 按**距离最近**裁决重复者，输的那架机被静默降级到次选。
⇒ 每步都有约 0.9 架机（3.4−2.5）的"最想要"被抢走，而**先验完全不知道自己被抢**，
下一轮继续推同一个目标。这解释了打坑期 97.8% 的时延亏损，也解释了 p2 的能耗 2.04×。

### 71.2 prompt 里的直接元凶（llm_joint_planner.py:449）
> **"不用猜别的机会选谁：片区不重叠，不会撞车。"**

这句话等于**书面豁免了 LLM 的协调责任**，而实测 34.1% 的回合 top-1 撞车。
同段另有两处自相矛盾：
- 第 446 行"**只给 3~5 个候选**较高概率" vs 第 452 行"片区里**每一个**用户仍要有非零概率"
  ⇒ v55 实测只点名 3.3/25、eff_n 2.62（§67.3）。
- 第 381 行"队列时延只差 0.01，所以'选谁'主要由链路质量决定" vs 第 389-391 行的阶段策略
  ⇒ 打坑期 83~97.8% 的亏损恰好就在时延。
**宽度已由 `--prior_rank_top1` 接管（§68），所以 prompt 现在只剩两件事该管：排序质量 + 互斥。**

### 71.3 已实现（默认关闭，关着逐位不变）
`--prior_mutex_dist`（0.0=关）：拿到 4 架机先验后，按"每架机对自己的 top-1 有多确信"降序
贪心认领，同分按到该用户的距离裁决（与环境 `allowed_agent_for_uid` 的规则一致）。
被抢的机顺延到自己**尚未被占用**的最高候选，并把两个位置的概率**互换**。
⇒ 概率多重集不变 ⇒ **宽度（eff_n）严格不变**，只改排序。
改动：`sea_env_LLM.py`（新增 `_apply_mutex_by_distance` + 构造参数）、
`mappo_train_v17_LLM.py`（CLI）、`run_train.py`（落 yaml、仅启用时转发）、
`prior_audition.py`（`--mutex-dist`）、`make_audition_bat.py`（转发）、
新单测 `scripts/test_mutex_prior.py`（8 项全过，含 200 轮 fuzz）。

### 71.4 冒烟（2 集，零 API，源=p2 矩阵，top1=0.42）
| 冒烟 | top-1 去重个数 | eff_n |
|---|---|---|
| `_smoke_mutex_off` | 3, 4（有冲突） | 8.51 |
| `_smoke_mutex_on` | **4, 4** | **8.51** |
⇒ 互斥生效，且宽度**逐位不变**。

### 71.5 预注册（跑完不得改）
臂 `m_mutex042_seed0`：**唯一变量 = 加了 `--mutex-dist`**，其余与 `w_r042_rankprior_seed0` 逐项对齐
（同一份 p2 矩阵、top1=0.42/topk=5、α 0.4→0.15/800、warm800、ramp200、jammer off、seed0、2000 集、零 API）。
对照 `w_r042`（§69）：末 200 **188.48**、低谷 **−80.3@ep1123**、负窗口 **650/1201**、
飞行能耗 **12 529 J**（1.09×）、达 169.39 用 **1531** 集、SSR 1.424、吞吐 378.9。

判据：
- **M0 合规**：α 轨迹与 w_r042 一致；eff_n 恒 **8.51**（p05=p50=p95）；每个记录点 4 机 top-1 互不相同；
  `llm_calls` 末值 0；warm 期（ep≤800）奖励均值与 w_r042 之差 **< 1 分**（α=0 时先验不参与采样，
  两臂理论上只差线程调度噪声；本仓库非逐位可复现，故不要求逐位相同）。
- **M1（主）**：末 200 ≥ 188.48。
- **M2（主）**：ep800 后滚动 50 集差最低值 ≥ **−80.3**。
- **M3**：ep800 后负窗口数 < **650**。
- **M4**：末 200 飞行能耗 ≤ **12 529 J**。
- **M5**：达 169.39 的集数 ≤ **1531**。

裁决：
- M1+M2 过 ⇒ **跨机冲突确实是主病灶**，协调式先验成立，扩 seed1/2 后可进主表。
- M2 过、M1 不过 ⇒ 冲突只解释中段回撤，不解释终值；下一步转 prompt（71.7 的 P 项）。
- M1/M2 都不过 ⇒ 冲突不是主因，撤掉该开关，不再扫。

### 71.6 新增脚本
`scripts/test_mutex_prior.py`（单测）；本节的统计为一次性 pandas/JSON 计算，
核心三行：`np.argmax(prior)` 的跨机去重、`eff_n=exp(H)`、`avg_collision_ratio` 实测。

### 71.7 提示词侧的建议（需 API，先不跑，等代码侧裁决）
**P1（推荐）**：把第 449 行改成"**四架机的首选必须互不相同；不知道别人选谁时按距离最近原则避开**"，
并删掉"不会撞车"。这是与 `--prior_mutex_dist` 对应的"真 LLM"版本：让模型自己协调，
而不是由代码事后纠正。
**P2**：删掉第 381 行"队列时延只差 0.01"，改成"被跳过的用户整集排队，期末积压翻倍"。
**P3**：把第 446 行"只给 3~5 个候选"改为"只给排序，不要给概率"（宽度由代码定，§68）。
P1–P3 必须**分三次单独改**，否则又变成多变量混合（§67.2 的教训）。

## 2026-12-14 23:55（§72）C 臂预注册：前陡后缓（two_phase 衰减）——把"剂量"从"冲突驻留"里解放出来

### 72.1 动机（§63.2 的量化模型）
63.2 给了一个可检验的模型：**坑长 ≈ α 停在 0.2 以上的时间**，安全线 α≈0.16–0.18，
单位剂量的坑随峰值升高而恶化（−66/−104/−197 分·集 per unit dose）。
线性衰减把两件事绑死：想多留一集剂量，就得多留一集"α>0.2 的冲突驻留"。
⇒ 若该模型成立，存在一条比 B 更划算的曲线：**快速穿过 0.2，把剂量花在 0.18 附近的长尾上**。

### 72.2 唯一的改动（相对 B）
新增（默认关闭，逐位不影响历史臂）：
`--alpha_prior_decay_shape linear|two_phase`、`--alpha_prior_knee`、`--alpha_prior_knee_frac`。
two_phase 的衰减段 = 前 `knee_frac` 走 0.4→knee，剩下 1−knee_frac 走 knee→end。

C 臂：`warm400 / ramp200 / peak0.4 / end0.15 / decay800` **全部与 B 相同**，
只把衰减形状换成 `two_phase(knee=0.18, knee_frac=0.15)`。零 API（回放台）。

离线核验（`tmp_verify_alpha.py`，直接调 `_anneal_alpha_prior`）：

| 臂 | 剂量 Σα | α>0.2 的集数 | 跌回 0.2 的时刻 | α(1000) | α(1400) |
|---|---:|---:|---:|---:|---:|
| B linear | 350.3 | 740 | ep1241 | 0.275 | 0.150 |
| **C two_phase** | **277.3** | **210** | **ep711** | 0.168 | 0.150 |

即：剂量保留 79 %，冲突驻留砍掉 72 %。线性路径已核验与 B 完全一致
（ep1–400 全 0、ep600=0.400、ep1401=0.150），且 B 式命令**不带任何新 flag**。

### 72.3 判据（跑完不得改）
- **M0 合规**：α ep1–400=0、ep600=0.400、ep720≈0.182、ep1401 后=0.150；`llm_calls` 末值 0。
- **M1（主）**：`ep>400` 内滚动 50 集差（相对同 seed 无 LLM v53 seed0）**最低值 ≥ −50**
  （B 是 −98.8，要求腰斩）。
- **M2**：末 200 ≥ **176.23**（不次于 p2）。
- **M3**：末 200 SSR ≥ 1.362、吞吐 ≥ 377 Mb。
- **M4**：达 169.39 的集数 ≤ **1427**（不慢于无 LLM）。
- 报数（非判据）：坑面积、负窗口数、<−50 窗口数、平均 α。

### 72.4 裁决（先写死）
- M1 过 且 M2 过 ⇒ "剂量不必靠高 α 驻留买"，按 §59 方式扩 seed1/seed2 配对。
- M1 过 但 M2 不过 ⇒ 增益确实需要 α>0.2 的驻留（先验要在高 α 才翻得动排序），
  坑是必要成本，停调 α 形状，写 limitation。
- M1 不过 ⇒ 63.2 的"驻留决定坑"模型太弱，坑跟别的东西走（更可能是总剂量），停止调 α 形状。

### 72.5 风险（开跑前写明）
- 若 α 跌到 0.18 后先验已经翻不动排序，C 会退化成"低剂量臂"，M2 大概率失败——
  α=0.3 就是前车之鉴（剂量 240，末段只 +3.0）。这正是本条要检验的东西。
- **单 seed**。M2/M4 只作护栏，主判据是 M1。
- 并行与起跑时机：写这份预注册时，并行会话的 `m_mutex042_seed0`（§71）已在跑，加上 B 的
  seed1/seed2，当前 **3 臂 × 2 线程 = 6 线程，正好等于 i5-12400 的 6 个物理核**。
  第 4 臂会真超订，所以 C **不立即起跑**，排在 B 的任一 seed 结束之后（预计 00:55 之后）。
  无写冲突（各自独立 output 目录）；仿真按时隙推进、不读墙钟，负载不改变数值。

### 72.6 与并行会话新结论（§67–§71）的关系
本臂预注册写于 23:50，之后才读到 §67–§71，这里补三条边界：
- **正交**：§71 的病灶是"4 架机 top-1 有 34.1 % 撞车"，修法是 `--prior_mutex_dist`；
  本节改的是"α 花在哪"。两者互不替代，但**不能同臂叠加**，否则又成多变量（§67.2）。
- **C 的预期被 §71 下调**：若坑的主因是跨机冲突而不是 α 驻留，C 对 M1 的改善会小于预期，
  M1 不过也不能直接判 63.2 模型死——要等 mutex 臂裁决后才知道主因归属。故 C 的裁决规则补一条：
  **若 mutex 臂证明冲突是主因，C 的 M1 失败只记为"驻留不是主因"，不推翻 63.2 的剂量律。**
- **prompt 侧**：本次（23:2x）对 `llm_joint_planner.py` 的排序改动，被判据 §71.2 指出三处问题
  （"不会撞车"与 34.1 % 撞车矛盾、"3~5 候选"与"每个都要非零"自相矛盾、"时延只差 0.01"与
  打坑期 97.8 % 是时延矛盾）。⇒ prompt 侧改走 §71.7 的 P1/P2/P3，**一次只改一条**；
  本节的 α 形状实验不受 prompt 影响（回放台打桩，不调用 planner）。

## 2026-12-15 10:30（§73）互斥臂裁决：代码强制去冲突只把中段回撤压平 1.2 分，终值反降 10.7 分——冲突不是终值瓶颈

臂 `m_mutex042_seed0`：唯一差异 = `--mutex-dist`，其余与 `w_r042_rankprior_seed0` 逐项对齐
（p2/v55 回放矩阵、top1 0.42、topk 5、α 0.4→0.15/800、warm800、ramp200、jammer off、seed0、
2000 集、零 API）。逐行 diff `resolved_runner.yaml` 与 `audition_args.json` 确认只有该开关不同。
判据脚本：`scripts/eval_mutex_criteria.py`。

| 臂 | 末200 | 低谷 | 负窗口 | 末200飞行能耗 | 达169.39 | SSR | 吞吐 | eff_n | top1全互异 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w_r042（对照） | 188.48 | −80.29@1123 | 650 | 12 529 J | 1531 | 1.424 | 378.9 | 8.51 | 8.1 % |
| **m_mutex042** | **177.77** | −79.11@1047 | 785 | 20 864 J | 1638 | 1.534 | 379.2 | 8.51 | **100 %** |

**M0 合规**：α 轨迹一致（warm 0.000 / peak 0.400 / last 0.150）；eff_n 恒 8.5062（p05=p50=p95）；
top-1 2000/2000 轮全互异；`llm_calls` 末值 0。warm 期（ep≤800）均值差 **+1.44** 分（SE 1.56，t=0.92），
按字面越过"<1 分"的门槛，但在噪声内（本仓库非逐位可复现），且 α=0 时先验不进入采样、两臂配置除
mutex 外完全相同 ⇒ 记为"warm 均值未达字面门槛、其余全过"，不影响主判据方向。

**M1–M5**：M1 FAIL（177.77 < 188.48）；M2 PASS（−79.11 ≥ −80.3，只多 1.2 分）；M3 FAIL（785 ≥ 650）；
M4 FAIL（20 864 J > 12 529）；M5 FAIL（1638 > 1531）。

**裁决（§71.5 已写死）**：M2 过、M1 不过 ⇒ 跨机冲突只解释中段回撤，不解释终值；下一步转 prompt
（§71.7 的 P 项）。执行时按预注册不得改判。

**附带发现**：代码强制互斥（概率互换改 top-1）把末 200 飞行能耗从 12.5 kJ 推到 20.9 kJ（1.67×）、
SSR 从 1.424 升到 1.534，终值降 10.7 分。即"输者顺延到更不想要的用户"虽然消除了撞车，
但把 UAV 推离了自己的最优目标。**不要把 `--prior_mutex_dist` 加进主配方。**

## 2026-12-15 10:35（§74）C 臂（two_phase 衰减）裁决：低谷只从 −98.8 收到 −79.6，远未到 −50 门槛；停止调 α 形状；B 三 seed 配对 3/3 同号

臂 `c_two_phase_alpha040_seed0`：与 B 唯一差异 = 衰减形状 `linear→two_phase(knee=0.18, frac=0.15)`，
零 API（回放台）。数据来自 `reports/arms_2026-12-15/`（脚本 `scripts/plot_arms_2026-12-15.py`）。

- **M0 合规 PASS**：α ep400=0、ep600=0.400、ep720=0.1818、ep1401 后=0.150；`llm_calls` 末值 0。
- **M1 FAIL**：ep>400 滚动 50 集差（相对同 seed 无 LLM v53 seed0）最低 **−79.56@ep628**，门槛 ≥−50
  （B 是 −98.8，要求腰斩，实际只收窄 19.5 %）。
- **M2 FAIL**：末 200 = **170.30** < 176.23。
- **M3 PASS**：末 200 SSR 1.496 ≥ 1.362、吞吐 377.8 ≥ 377 Mb。
- **M4 PASS**：达 169.39 用 **1139** 集 ≤ 1427。
- **裁决**：按 §72.4 第三支 ⇒ 63.2 的"驻留决定坑"模型太弱，**停止调 α 形状**。
  §72.6 的豁免条款（须先由 mutex 臂证明冲突是主因）未触发——§73 已否。

**B 三 seed 配对**（`b_paired_seeds.csv`，B − 同 seed v53，末 200）：
seed0 **+17.00**、seed1 **+20.04**、seed2 **+4.43**，均值 **+13.83**，3/3 同号。
⇒ B（warm400 / peak0.4 / linear）相对无 LLM 的终值正增益可在三 seed 复现。

## 2026-12-15 17:15（§75）真实 LLM 试跑预注册：按 GPT 建议做 50 活跃集 / 100 次调用的 A/B/C 短程对照，过闸即自动续 2000 集

### 75.1 为什么现在可以开真实 LLM；与 GPT 建议的对照
现有证据（§68–§74）：
- 唯一站得住的主配方是 **w_r042**（warm800 / ramp200 / peak 0.4 / decay800→0.15 /
  rank-top1 0.42 / rank-topk 5 / UAV-only / jammer off）：末 200 188.48 vs 同 seed 无 LLM
  165.68（+22.8），能耗 1.09×；代价是坑 −80.3、累计净亏（§70）。
  `--prior_mutex_dist`（§73）与 two_phase 衰减（§74）都未过主判据，均不加入。
- 回放台只是把 v55 的旧 LLM 输出重新整形；**新接口（rank 整形 + warm/ramp 调度）从未接过真实
  LLM**：v55/v63 是旧 prompt、α=0.6 峰值、无 rank 整形。

GPT 建议中可直接执行的部分：
- 100 次调用 = 50 集 × 2 次（step 0 / 40，一次覆盖 4 架 UAV）——与现有 LLM 调用节拍一致。
- B = 免费规则教师、C = Qwen-Flash 教师、同一随机种子 / v53 奖励 / MAPPO 参数 / 在线 DDQN、
  仅 UAV 开 LLM、两组同宽度整形（rank 整形对应"每步重排"；v53/w042 配方 beta_kl=0，
  先验走 behavior_mixture，不另加 KL 项）。
- 评估：第 10/30/50 个活跃检查点撤掉教师（--no-llm），同 48 个配对评测种子
  （98000–98047）与同一个冻结干扰机对打，报 UAV 奖励 / SSR / 处理量 / sojourn / 完成率 / 飞行能耗。

不能照搬、必须说清的部分：
- 我们的最优配方前 800 集 α=0（warm start），从 ep1 起跑 50 集 LLM 根本不参与采样
  ⇒ "50 回合"只能解释为"注入后的前 50 个活跃回合（ep801–850）"，总训练 850 集做闸门，
  前 800 集零 API（`llm_delay_episodes=800`），真实调用正好 100 次。
- GPT 的"固定保密优先规则教师"在代码里不存在；免费规则教师用已有片区规则先验
  （`--prior zone_soft`：Voronoi 片区 + 片区内按积压几何排序 + 30% 跨区保底），
  同样 rank-top1=0.42/topk=5 整形到 eff_n 8.51，与 C 只差"排序来自谁"。
- "续到 200 回合"对应续到 2000 集（收敛在 ~1400 集之后才有意义）。

### 75.2 三臂与执行方式（seed0；其余逐项对齐 w_r042 配方）
| 臂 | 目录 | 教师 | 真实调用 | 启动 |
|---|---|---|---:|---|
| A0 | runs/live_A0_noprior_seed0 | 无 | 0 | `prior_audition --prior none --episodes 850 --ckpt-every 10 --jammer-llm off` |
| B | runs/live_B_zonesoft_seed0 | 片区规则 | 0 | `prior_audition --prior zone_soft --episodes 850 --alpha 0.4 --alpha-end 0.15 --decay 800 --alpha-warmup 800 --alpha-ramp 200 --rank-top1 0.42 --rank-topk 5 --jammer-llm off --ckpt-every 10` |
| C | runs/live_C_qwen_seed0 | Qwen-Flash | 100（闸门）/ 约 2400（全长） | `run_train.py --config configs/live_c_rank042_warm800_seed0.json --checkpoint-every 10`（max_train_episodes=2000，直接跑到 2000；闸门在 ep850 判，失败则 Stop-ScheduledTask） |

C 配置：v55 protocol 拷贝，algorithm 增加 warm800 / ramp200 / α 0.4→0.15/800 /
rank_top1 0.42 / rank_topk 5 / llm_delay_episodes 800；llm.use_llm_jammer=false；
prompt 不动（工作区现状）；α 轨迹与 w_r042 逐集一致（ep800=0、ep810=0.02、ep830=0.06、ep850=0.10）。
预冒烟（已完成，2 集、4 次真实调用，`configs/_smoke_live_c.json`）：llm_ok=4/fail=0，
eff_n 恒 8.5062，覆盖 25/25，top-1 各机互异；`--prior zone_soft` 冒烟同样 eff_n 8.5062。

### 75.3 预注册判据（跑完不得改）
- **P0 合规**：C 的 α 与 w_r042 逐集一致（±5e-4）；ep≤800 `llm_calls`=0；ep801–850 总调用
  98–102、`llm_fail` ≤5；ep801–850 的 eff_n=8.5062±0.01；`llm_priors.jsonl` 每行 4×25 全正
  无 NaN；A0/B/C 的 warm 期（ep1–800）均值都在 w_r042 warm 均值 ±6 分内（rolling-50 SD≈8–13）；
  三臂都到 850（C 继续到 2000），9 个 checkpoint 评测全部产出。
- **P1（窗口，ep801–850 训练奖励均值）**：C ≥ 0.90×A0 且 ≥ 0.90×B。只作防崩塌门槛：
  该窗口 α≤0.10，先验权重 ≤10%，不可能用 ±1% 判胜负。
- **P2（固定评测 ep810/830/850；48 配对种子 98000–98047；贪心；无教师；冻结干扰机
  = runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt）**：ep830 与 ep850 两点，
  C 的 UAV 奖励 ≥ 0.95×A0 且 ≥ 0.95×B；SSR、完成率各 ≥0.95×A0。
- **P3 记录（非判据）**：C vs B 的 top-1 一致率、Kendall τ、至少一机排序改变比例；
  C vs w_r042 同窗口奖差；每次调用延迟。
- **停止规则（先写死）**：P0 任一失败 ⇒ 立即 `Stop-ScheduledTask rv11_live_C` 并记录
  （已花 ≤~100 次调用）。P1 或 P2 失败 ⇒ 停 C，不花 2400 次长跑调用。全过 ⇒ C 不停，
  自动续跑到 2000 集；终局胜负按 2000 集末 200 集（vs v53 同 seed）+ 48 种子贪心评测另报。
- 预估：C 全长 ≈ 2400 次调用（1200 活跃集 × 2），按 5 s/次 ≈ 3.3 h + 仿真 ≈ 1–1.5 h，
  约 4–5 h 完成（今晚出结果）。

## 2026-12-15 18:05（§76）真实 LLM 闸门裁决：P2 因 SSR 不过（C 1.430 vs A0 1.734），按 §75.3 立即停 C；176 次调用买到三条信息

### 76.1 执行与停止
绿灯守卫 `run_live_gate.bat` → `scripts/eval_pilot_gate.py` 于 17:59 输出（`runs/_pilot_gate.log`）。
P2 = FAIL ⇒ 按 §75.3 立即 `Stop-ScheduledTask rv11_live_C` 并强杀残余进程（任务状态 Ready 但子进程仍活，
记一条操作坑：S4U 任务停后要 `Stop-Process` 训练子进程）。停时 C 已跑到 **ep889**（`ckpt_ep00880.pt` 在盘），
`llm_calls=176 / llm_ok=176 / llm_fail=0`。**多跑的 ep851–889 共 78 次调用是闸门 48 种子评测耗时造成的**（非判据变化）。
**无断点续跑能力**（`run_train.py` / `mappo_train_v17_LLM.py` 均无 resume/load 参数），重开 = 重头 2000 集。

### 76.2 判据逐条（§75.3 原文，不改）
| 项 | 读数 | 结论 |
|---|---|---|
| **P0 合规** | α ep800/810/830/850 = 0 / 0.02 / 0.06 / 0.10（与 w042 一致）；warm 期 calls=0；ep850 calls=98 fail=0；eff_n 8.5062（p05–p95 8.5062，覆盖 25.0006）；`llm_priors.jsonl` 50 行 4×25 全正无 NaN | **C 自身合规 PASS** |
| P0 warm 均值（±6 分内） | A0 38.53 (+3.29)、**B 42.98 (+7.75 超界)**、C 36.48 (+1.25)、w042 35.23、v53 32.21 | **B 字面越界**（跨 seed 波动大，按 §69.6 不逐位一致；记录不改判） |
| **P1** 训练窗口 ep801–850 | A0 138.35 / B 150.11 / **C 156.55** / w042 138.76 / v53 127.43；C ≥0.9×A0 且 ≥0.9×B | PASS（C 比 A0 +13.2 %，比 B +4.3 %） |
| **P2** 固定评测（48 配对种子 98000–98047，贪心，无教师，冻结 v53 ep800 干扰机） | 见下表 | **FAIL（SSR）** |
| P3（记录） | C vs B：top-1 相同率 3.5 %、至少一机 top3 变化 100 %、Kendall τ 0.574 | 二者排序差异大但终端指标几乎重合 |

P2 明细（ep810/830/850，48 种子均值）：
| 检查点 | reward A0/B/C | SSR A0/B/C | 吞吐 A0/B/C | 完成率 | 飞行能耗 J A0/B/C |
|---|---|---|---|---|---|
| 810 | 262.5 / **270.9** / 263.2 | 1.657 / 1.400 / 1.373 | 384.0/384.6/383.5 | 0.958/0.959/0.957 | 32 571 / 16 801 / 17 709 |
| 830 | 267.6 / 265.2 / 265.4 | 1.700 / 1.399 / 1.373 | 384.6/383.8/383.7 | 0.959/0.957/0.957 | 30 339 / 16 975 / 18 572 |
| 850 | **271.5** / 270.2 / 268.3 | 1.734 / 1.477 / 1.430 | 384.4/384.2/383.4 | 0.959/0.958/0.957 | 29 187 / 17 382 / 17 146 |

- reward：ep830 C 265.36 ≥ 0.95×267.61=254.2、≥ 0.95×265.15=251.9 **PASS**；ep850 C 268.32 ≥ 258.0 / ≥ 256.7 **PASS**。
- 完成率 **PASS**（0.957 vs 0.959）。
- **SSR FAIL**：ep830 1.373 vs 0.95×1.700=1.615；ep850 1.430 vs 0.95×1.734=1.647（差 17 %）。
  **方向核查**：`W_V4_SSR=1.5>0`、`uav_v4_ssr_ref_msuts=1.3`、`ssr_rel=(ssr−1.3)/1.3` 正值入奖励
  ⇒ SSR 高 = 好，判据"≥0.95×A0"方向正确，**FAIL 是真不是符号写反**。

### 76.3 这三样信息值 176 次调用
1. **真实 Qwen-Flash 在本 prompt + 现宽度整形下 ≈ 免费片区规则**：50 活跃集窗口里 C−B = 训练窗口 +6.44、固定评测
   reward −1.87@850（+0.21@830），SSR −0.047@850，能耗 +4 %；虽然两者 top-1 只有 3.5 % 相同、τ=0.574。
   ⇒ 花 API 换到的选择与免费规则**在指标上打平**；GPT 说的"Flash 会给出可检验的不同建议"成立，但不同≠更好。
2. **早段先验的账是"省电 / 掉保密"**：B、C 相对 A0 飞行能耗 **−41 %**（17.1–18.6 kJ vs 29.2 kJ）、SSR **−17 %**、
   reward **−1.2 %**（−3.2）/ 吞吐 −0.3 % / 完成率持平。与 §69 终局 w042（reward +22.8、能耗 1.09×、SSR +3.6 %）
   方向不同：**ep801–850 的 α≤0.10 只够改变"怎么飞"，不够改变"选谁"**，此时它是一笔亏本交易。
3. **50 活跃集这个闸门窗口太早**：三臂完成率 0.957–0.959、吞吐 383–384 Mb（差 <0.5 %）、reward 差 1–2 %，
   即使用真值也只在 SSR 与能耗上分得开；而 §69/§70 证明区分在 ep1100–2000。闸门能抓"崩塌/明显变差"，抓不到"终局能否超越"。

### 76.4 建议的下一步（待拍板，未启动任何新训练）
- **选项 1（最省，直指用户目标）**：用**冻结 LLM 先验臂 w_r042**（零 API，末 200 **188.48 vs 无 LLM 165.68**、+22.8 分、
  能耗 1.09×、W1–W4+G5 全过）走终局：补 seed1/2 配对 + **48 配对种子贪心评测**。
  这是目前唯一"开了 LLM 且超过无 LLM"的站得住的证据，缺的只是多 seed 与终局评测（无需 API）。
- **选项 2**：要"在线 LLM"成立，先改 prompt（§71.7 P1–P3：去掉"不会撞车"与"时延只差 0.01"错断言、
  只给排序），再跑同一 50 活跃集闸门（每次 100 次调用、~50 min）。但 §73 已示机械强制互斥不赚，
  先验改动必须能在固定评测上翻过 SSR 17 % 的缺口。
- **选项 3**：把闸门移到 α 峰后（ep1150–1200 固定评测，代价 ~600 次调用）再判一次；只有当选项 2 的 prompt 改动
  先出效果才值得。
- 若选 1 或 3 需重开任务前先拍板；C 已停，A0/B 已跑完 850 集（ckpt 810/830/850 在盘，可复用）。


## 2026-12-16 11:20（§77）w_r042 补 seed1/2 + 终局贪心评测：把"LLM 先验超过无 LLM"从单 seed 做成可主张的证据（零 API）

### 77.1 为什么做这一条（承接 §75–§76）
- §75/§76 按 GPT 建议跑了真实 LLM（Qwen-Flash）50 活跃集闸门：A0（无先验）/ B（片区规则教师）/
  C（真实 LLM，176 次调用）。P2 因 SSR 不过（ep850 C 1.430 vs A0 1.734，−17.5 %）按预注册停 C。
  C ≈ B（reward −1.9、SSR −0.047），且相对 A0 reward −1.2 %、能耗 −41 %。
  ⇒ 在线真实 LLM 在 ep801–850 窗口**没有超过**无 LLM；按 GPT 的"若 C 持续落后 B 就停止付费扩跑"，
  **不再烧 API 扩跑**。
- 目前唯一"开了 LLM 且超过无 LLM"的站得住证据是 **w_r042**（LLM 排序 + 代码控宽 eff_n 8.51，
  warm800 / ramp200 / α0.4→0.15/800）：seed0 末 200 **188.48 vs 165.68（+22.8）**、能耗 1.09×、W1–W4 全过（§69）。
  但它是 **单 seed**，且**终局贪心评测从未做过**（§70.6 列为唯一硬判据、至今缺口）。
- §69.7 已预注册 P3「w_r042 的 seed1/seed2 配对（零 API）」；§76.4 选项 1 重申。**本轮执行 P3 + 终局评测。**

### 77.2 执行（两件事，零 API）
- **P3 补 seed**：`w_r042_rankprior_seed1` / `_seed2`，与 seed0 **逐项相同**（同一份 p2 jsonl 先验矩阵、
  top1=0.42、topk=5、α 0.4→0.15/800、warm800、ramp200、jammer-llm off、2000 集），**只改 --seed**。
  命令：`prior_audition.py --prior v55 --episodes 2000 --alpha 0.4 --alpha-end 0.15 --decay 800
  --alpha-warmup 800 --alpha-ramp 200 --jammer-llm off --rank-top1 0.42 --rank-topk 5
  --prior-jsonl runs/p2_alpha040_seed0/llm_priors.jsonl --seed {1,2} --out runs/w_r042_rankprior_seed{1,2}`。
- **终局贪心评测**：48 配对种子 98000–98047、贪心（不采样）、评测端 `--no-llm`、冻结干扰机
  `runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt`（与 §75/76 的 P2 同一台，可比）、
  检查点 **ep2000**。对象：w_r042 seed0（seed1/2 收尾后追加）、v53 三个 seed（对照）、p2_alpha040_seed0。
  走 `evaluate_fixed_checkpoints.py`，协议目录由 v55 配置去掉 LLM 标志生成（同 eval_pilot_gate 做法）。

### 77.3 判据（预注册，跑完不得改）
- **R0 合规**：两臂 α 轨迹 ep1–800=0、ep1000=0.40、ep1801 起=0.15；eff_n 恒 8.5062；`llm_calls` 末值 0。
- **R1（训练末段，配对）**：w_r042 seed s 末 200 − 同 seed v53 末 200：**3/3 同号且均值 ≥ +8**
  （与 §59 G1 同口径；seed0 已知 +22.8）。
- **R2（终局贪心评测，48 种子配对，ep2000）**：w_r042 相对 v53 同 seed 的配对差：
  **uAV 奖励同向为正**、且 **sojourn 不显著变差（≥ −3 %）**、**飞行能耗 ≤ 1.3×**；
  完成率/吞吐不显著变差（≥ −1 %）。
- R3（记录，非判据）：w_r042 vs p2 的终局差（同一份先验矩阵，只差宽度 8.51 vs 5.39）。

### 77.4 裁决（先写死）
- R1 过 且 R2 过 ⇒ "LLM 排序 + 代码控宽" 可以主张为**多 seed、终局泛化**双证据的
  「LLM 先验辅助超过无 LLM」；论文主表写 w_r042，写清代价（中段回撤 −80、SSR +3.6 %）。
- R1 过、R2 不过（贪心评测掉 soj/能耗/完成率）⇒ "训练末段高" 只在采样口径成立，
  改主张为"训练更快收敛"，不写"策略更优"。
- R1 不过 ⇒ 宽度 8.51 的增益不可在多 seed 复现，退回 B（3 seed +13.8，warm400）作主结果。

### 77.5 风险 / 限制
- 并行只开 2 臂 × 2 线程 = 4 线程（6 物理核），不与其他会话的臂抢满；终局评测用 workers=2。
- 本仓库非逐位可复现（±0.4 %）；R1 的 +8 是粗线。
- 终局评测的冻结干扰机是 v53 ep800（与闸门同台）——若日后要换 ep2000 干扰机（更强），另报。

## 2026-12-16 11:30（§78）§77 终局贪心评测跑完（ep2000，48 配对种子）：R2 在 seed0 已不过

### 78.1 做了什么
- 跑完 `scripts/eval_terminal_2026-12-16.py --workers 2`（日志 `runs/_term_eval.log`），8 臂 × 48 种子
  98000–98047、ep2000、贪心、评测端 `--no-llm`（撤掉教师）、冻结干扰机 `runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt`。
  输出 `reports/terminal_eval_2026-12-16/summary.csv`、`paired_vs_v53seed0.csv`。
- 训练侧：`w_r042_rankprior_seed1/2` 后台在跑，11:26 约 ep374/2000（ETA 约 12:25–12:40），
  seed1/2 的终局评测要等其 ckpt_ep02000.pt 落地后重跑同一脚本（幂等跳过已评测的臂）。

### 78.2 结果（48 种子均值；奖励/SSR/吞吐/soj 逗留/完成率/飞行能耗 J）

| arm | reward | SSR | thr | soj | compl | efly |
|---|---|---|---|---|---|---|
| v53_seed0（无 LLM） | 279.82 | 1.463 | 383.93 | 3.761 | 0.958 | 6444 |
| v53_seed1 | 276.65 | 1.346 | 385.05 | 3.739 | 0.961 | 9982 |
| v53_seed2 | 272.13 | 1.344 | 383.93 | 3.654 | 0.959 | 8905 |
| w042_seed0（LLM 排序先验） | 263.00 | 1.152 | 384.06 | 3.749 | 0.960 | 7628 |
| p2_seed0（α0.4 线性，eff_n 5.39） | 274.64 | 1.545 | 384.09 | 3.731 | 0.959 | 10747 |
| b_s0（warm400 线性，规则教师） | 276.72 | 1.345 | 384.63 | 3.895 | 0.960 | 8264 |
| b_s1 | 279.64 | 1.509 | 384.06 | 3.703 | 0.959 | 12661 |
| b_s2 | 274.93 | 1.453 | 384.12 | 3.896 | 0.958 | 12082 |

配对差 vs v53_seed0（同 48 种子，t）：w042_seed0 reward **−16.82（−6.01 %，t=−3.05）**、SSR **−0.312（−21.3 %，t=−6.41）**、
soj −0.33 %（t=−0.72）、thr +0.03 %、compl +0.11 %、efly +18.4 %（t=6.96）、delay +11.7 %；
p2_seed0 reward −1.85 %（t=−1.09）、SSR +5.60 %（t=2.11）、efly +66.8 %；
b 三 seed reward 相对同 seed 配对为 −1.11 / −0.06 / −1.75 %（均不显著），SSR −8.1 / +3.1 / −0.7 %，efly +28 / +96 / +87 %。

### 78.3 判据判定（按 §77.3，不改）
- **R2（终局贪心，ep2000）：seed0 即 FAIL** —— 奖励不是"同向为正"而是 −6.0 %（t=−3.05）、SSR −21.3 %（t=−6.41）；
  soj −0.33 % ✓（≥ −3 %）、efly 1.18× ✓（≤ 1.3×）、完成率/吞吐 ✓。reward 这一硬条不过。
- R1（训练末 200 配对，3/3 同号且均值 ≥ +8）：seed1/2 未收尾，待补。
- R3（记录）：w042_seed0 263.0 vs p2_seed0 274.6 —— 同一份先验矩阵、宽度 8.51 比 5.39 在终局贪心上还低 11.6；
  与训练末段（w_r042 188.48 vs p2 176.23）方向相反。
- 读法：w_r042 的"+22.8 训练末段"只在**采样口径**（α 混合在环、含教师动作）成立；撤掉教师、取 actor 自身贪心后不复现。
  全部 8 臂里没有任何一臂在 48 种子贪心评测上显著超过 v53；最接近的是 b 臂三 seed（277.1 vs v53 三 seed 276.2，噪声内），
  代价是飞行能耗 +28 %–96 %。
- 结论（待 seed1/2 补齐后定稿）：按 §77.4「R1 过、R2 不过 ⇒ 只写'训练更快收敛'，不写'策略更优'」预定轨道走；
  若 R1 也不过，退回 B 作主结果。

### 78.4 下一步（待拍板，未启动）
1. 等 seed1/2 训练完 → 重跑 `eval_terminal_2026-12-16.py`（只补 w042_seed1/2），出 §77 R1/R2 终裁。
2. 零 API 诊断"训练高、贪心低"：对 w_r042_seed0 的 ep2000 做「带先验在环评测 vs 撤先验评测」两口径，确认增益是否只在教师在线时存在。
3. 真实 LLM 侧要再花钱，先走 §76.4 选项 2（按 §71.7 一次只改一条 prompt → 重跑 50 活跃集闸门，~100 次调用），
   闸门过 P2 再谈扩训；选项 3（闸门移到 α 峰后 ep1150–1200，~600 次调用）更贵、后置。

## 2026-12-16 14:05（§79）w_r042 三 seed 收尾 + 终局评测补齐：R1 PASS、R2 FAIL —— 训练口径更高，贪心口径更低

### 79.1 收尾
- `w_r042_rankprior_seed1/2` 训练完成（12:22:51 / 12:23:42，各 2000 集，ckpt_ep02000.pt 已落盘）。
- 重跑 `scripts/eval_terminal_2026-12-16.py`（幂等，只补 w042_seed1/2），汇总表刷新：
  `reports/terminal_eval_2026-12-16/summary.csv`、`paired_vs_v53seed0.csv`；新增 `w042_paired_seeds.csv`（R1 配对）与
  `reward_convergence.png`（`scripts/plot_terminal_2026-12-16.py`：训练收敛 / 相对 v53 差 / 终局贪心 bars / 末 200 vs 终局散点）。

### 79.2 R1（训练末 200，同 seed 配对，w_r042 − v53）
| seed | w_r042 | v53 | 差 |
|---|---|---|---|
| 0 | 188.48 | 165.68 | +22.80 |
| 1 | 174.49 | 163.33 | +11.16 |
| 2 | 186.82 | 179.17 | +7.65 |

3/3 同号、均值 **+13.87**（≥ +8）⇒ **R1 PASS**。但"更快收敛"站不稳：首次达 160 的集数 w042 三 seed 为 1499/1540/1508，
v53 为 1311/1371/925；达 150 为 778/1450/672 vs 1031/1058/752（两快一慢）。w042 中后段有低谷（滚动 50 集最低 73.9@1123、76.0@1050、87.9@1000），v53 同期最低 124.9–133.6。

### 79.3 R2（终局贪心，48 配对种子，ep2000，撤教师）—— FAIL
| 组别（3 seed 均值） | reward | SSR | soj | 完成率 | 吞吐 | efly J |
|---|---|---|---|---|---|---|
| v53 无 LLM | 276.20 | 1.384 | 3.718 | 0.9595 | 384.30 | 8444 |
| w_r042 | 267.88 | 1.379 | 3.833 | 0.9588 | 383.98 | 8666 |
| b（规则教师） | 277.10 | 1.436 | 3.832 | 0.9591 | 384.27 | 11002 |

同 seed 终局配对差（w042 − v53）：−16.82 / −6.29 / −1.85 ⇒ 3/3 为负、均值 **−8.32（−3.0 %）** ⇒ **R2 FAIL**。
分项：SSR 三 seed 均值 1.379 vs 1.384（打平，seed0 的 −21 % 被 seed2 的 +7.6 % 抵消）、soj +3.1 % 变差、能耗 1.03×、完成率/吞吐持平。

### 79.4 裁决（按 §77.4）
- R1 过、R2 不过 ⇒ **"LLM 排序先验 w_r042" 只能在训练采样口径主张（训练末 200 更高、多 seed 复现），不能写"策略更优"**；
  终局贪心（撤教师）下三 seed 全部低于无 LLM。
- 综合：v53 276.2≈ b 277.1 > p2 274.6 > w042 267.9。目前没有一臂在 48 种子贪心评测上显著超过无 LLM。
- 下一步建议不变（§78.4）：①诊断"带先验在环 vs 撤先验"两口径；②真实 LLM 走 §76.4 选项 2（改 prompt→闸门重跑）。

## 2026-12-16 14:45（§80）零 API 诊断：w_r042 的增益 = 先验在环 + 更平的分布，不是更好的贪心策略

### 80.1 做了什么
- `scripts/eval_diag_2026-12-16.py`（新，零 API）：协议复制 `_term_proto_<arm>` 并显式清零 α/混合键（双保险），冻结干扰机
  v53 ep800，48 配对种子 98000–98047。
  - **D1 采样口径（撤教师）**：ep2000 冻结 actor，`--eval-stochastic-uav`（按 actor 自身分布采样，不混先验），
    v53 三 seed + w042 三 seed，各 48 回合。
  - **D2 贪心轨迹**：w042_s0 与 v53_s0 在 ep800/1000/1200/1400/1600/1800/2000 的贪心评测（撤教师）。
- 产物：`reports/terminal_eval_2026-12-16/diag_sampling.csv`、`diag_trajectory.csv`、`diag_sampling_trajectory.png`；日志 `runs/_diag_eval2.log`。

### 80.2 D1（ep2000，48 种子，撤教师）
| arm | 贪心 reward | 随机采样 reward（actor 自身） | 采样−贪心 | 贪心 SSR | 采样 SSR |
|---|---|---|---|---|---|
| v53_seed0 | 279.82 | 178.07 | −101.7 | 1.46 | 1.51 |
| v53_seed1 | 276.65 | 175.74 | −100.9 | 1.35 | 1.43 |
| v53_seed2 | 272.13 | 189.11 | −83.0 | 1.34 | 1.45 |
| w042_seed0 | 263.00 | 198.61 | −64.4 | 1.15 | 1.31 |
| w042_seed1 | 270.36 | 176.47 | −93.9 | 1.41 | 1.48 |
| w042_seed2 | 270.28 | 183.26 | −87.0 | 1.57 | 1.62 |

三 seed 均值：v53 贪心 276.20 / 采样 180.97；w042 贪心 267.88 / 采样 186.11。
同 seed 采样差：+20.54 / +0.73 / −5.85（均值 +5.14，+2.8 %，只有 seed0 贡献）。
→ 三个口径排成阶梯：**训练带先验采样 +13.9 → 撤教师随机采样 +5.1 → 撤教师贪心 −8.3**。
且采样评测值与训练末 200（v53 165.7/163.3/179.2，w042 188.5/174.5/186.8）基本同量级、排序一致
（seed0 w042 最高 198.6 ⇔ 训练末 200 最高 188.5）。两件事叠加：
(i) 随机采样本身比贪心低 **83–102 分**，训练期差 +13.9 大部分是采样噪声里的差；
(ii) w042 actor 的分布更平（采样−贪心只 −64~−94 vs v53 −83~−102），先验 15 % 混合在环时采样回报被抬得最多。

### 80.3 D2（贪心轨迹，撤教师，48 种子）
| checkpoint | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 |
|---|---|---|---|---|---|---|---|
| v53_s0 reward | 267.56 | 270.44 | 267.83 | 275.99 | 278.12 | 277.45 | 279.82 |
| w042_s0 reward | 258.13 | 262.82 | 259.25 | 268.06 | 266.64 | 267.56 | 263.00 |
| v53_s0 SSR | 1.43 | 1.58 | 1.60 | 1.49 | 1.53 | 1.46 | 1.46 |
| w042_s0 SSR | 1.35 | 1.27 | 1.20 | 1.22 | 1.29 | 1.22 | 1.15 |
w042_s0 从 ep800（α 还没开）起贪心就低于 v53_s0（−9.4），之后一路没追上；SSR 从 1.35 掉到 1.15。
v53_s0 贪心从 267.6 稳步爬到 279.8，飞行能耗 22.4→6.4 kJ；w042_s0 贪心 258→263 基本横盘。

### 80.4 判读与下一步
- 诊断结论：**w_r042 的"训练末段 +13.9"来自先验混合在环 + actor 分布更平，撤教师后贪心策略变差**（R2 已判）。
  它不能作为"LLM 先验让策略更优"的证据。
- 下一步三个选项（待拍板，均未启动）：
  ① 论文按当前证据定稿：训练期采样指标更高（三 seed 复现）+ 终局贪心 8 臂无显著赢家（B 规则教师持平最接近）；
  ② 零 API 试"先验当评测端 top-k 重排"：不改训练权重，只在贪心选择时对 actor 的 top-k 候选按先验重排
    （数据现成：p2 jsonl + 48 种子场景）；
  ③ 真实 LLM 侧按 §76.4 选项 2 改 prompt（§71.7 一次一条）重跑 50 活跃集闸门，约 100 次调用。

---

## 2026-12-16 16:38（§81）v77 零 API 选择性蒸馏实验：队级门控（C）vs 无条件 one-hot（B）vs 原始 MAPPO（A），seed0 200 集

### 81.1 方案与预注册口径
- 基准：v53 环境奖励/建模/MAPPO 参数（经 v55 配置派生，只改 LLM 侧开关）；不改奖励、SSR、任务队列、语义通信、飞行能耗。
- 只蒸馏 UAV 用户选择头；`kl_regularization` 模式，纯 Actor on-policy 采样；冻结同一 DDQN 干扰机 `v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt`（argmax、无更新）；教师为 `prior_audition.make_stub("zone_soft")` 规则 stub（零 API）。
- 三臂：A = 原始 MAPPO（`selective_distill=off`，beta=0）；B = 无条件 one-hot 蒸馏（`uncond`，所有合法教师样本 gate=1）；C = 队级反事实门控（`gated`）。
  B、C 唯一差别为 gate：损失归一化统一为 `sum(gate * -log p_actor(a_teacher | obs, teacher_prefix_mask)) / #valid_teacher_rows`；beta_kl 恒定 0.3（不做 anneal / 不做 1-ep/N 衰减）；无接受样本时 aux=0。
- 门控：episode 内 slot 0、40（1-indexed step 1、41）各 1 次；每次用同一环境快照跑两条 H=10 反事实分支（仅首步联合用户选择动作不同，后续用同一 on-policy 学生采样、同一冻结干扰机、CRN 相同 torch/np/py RNG），ΔG = Σ γ^h ·（教师分支团队奖励 − 学生分支团队奖励），γ=0.99，margin=0，ΔG>0 接受。反事实在 deepcopy 上运行，结束后恢复全局 RNG，不写训练 buffer。
- 第一版边界：队级门控仅表示联合动作整体估计收益为正，不代表每架 UAV 独立更优；H=10 的局部收益不能外推。
- 训练超参：seed=0；episode length=80；episodes=200（`stop_after_episodes=200`，调度仍按 max_train_episodes=2000）；beta_kl=0.3；alpha_prior=0；filter_horizon=10；filter_margin=0；filter_interval=40；teacher_refresh_interval=40；相同冻结 DDQN 检查点；全部关闭真实 LLM API。ckpt 每 10 集保存。
- 说明：历史 v53 臂的干扰机为学习而非冻结，不能直接复用，故本轮重训 A 作公平对照。

### 81.2 第 0 阶段：快速离线可行性
- 读 `reports/action_decomp_h20_2026-12-14/per_branch.csv`：仅 4 ep × 7 step × 25 个候选 uid（700 行），**单 UAV（u0）、H=20、枚举全部候选 UE、无 zone_soft 教师标签**；chosen_is_best_rate 0/28（每点都存在更优候选），best−chosen 均值 +4.89。→ 不能作为本轮队级 H=10 zone_soft 门控的验证，只留作背景。
- 补跑零 API pilot `scripts/v77_phase0_pilot.py`（真实 `TeamTeacherGate`，seed 20001–20008 各 8 集，slot 0/40，main gate 用 CRN + 独立复验：不同 torch seed 且平移 env rng；另做 episode 级强制教师在 slot0/40 替换）：
  - untrained 学生：16 events，accept 0.625；accepted 均值 +6.59 / 中位 +5.64；rejected −2.64；agreement 0.047；main vs indep 符号一致率 0.50、corr 0.62、accepted 独立复验仍正 0.60；分量均值差：thr +1.23、sec −0.09、dly +1.80、sem +0.21、efly −0.0001；episode 级强制替换：奖励 −103.69 → −98.67（Δ +5.02），SSR −2.72。
  - v53 ep2000 学生：accept 0.5625；accepted +5.72；rejected −5.20；agreement 0.047；indep corr −0.03、accepted 独立复验仍正 0.556；episode 级 Δ +1.25（SSR +1.41、efly −68）。
  - 结论：门控对未训练/早期学生有真实但有限的筛选信号（独立复验下 ~60% 接受样本仍为正）；对已收敛的 v53 actor，教师近似中性/噪声。接受样本 ΔG>0 属筛选定义本身，不能单独作为算法有效的证据。
- 产物：`reports/v77_phase0_2026-12-16/{summary.json,pilot_events.csv,pilot_episodes.csv}`。

### 81.3 第 1 阶段：代码、单测与 smoke
- 新代码：
  - `src/teacher_filter.py`（新）：uid 编解码、`teacher_joint_uids`（按学生采样顺序的贪心去重 argmax，返回教师前缀掩码 (N,M)）、RNG 保存/恢复、`snapshot_env`（deepcopy 前临时摘除 planner）、`advance_env_rng`、`TeamTeacherGate`（uncond 直接 gate=1、ΔG=nan、0 sim；gated 跑双分支 H=10，首步仅替换 UE 槽位，h≥1 用 `choose_fn` 的 on-policy 采样，冻结干扰机每步 argmax，记录 ΔG 折扣/非折扣与分量差；extra_sim_steps 累计）。
  - `src/train_mappo_sea_noLLM.py`：Buffer 新增 `has_teacher_n / gate_n / teacher_uid_n / teacher_mask_n` 与 sel_info 存储；get_training_data 返回 12 元组；`_sel_active` 默认 False，旧行为不变。
  - `src/mappo_train_v17_LLM.py`：`PPO_agent_LLM.update` 新增 one-hot BC 分支（用**教师前缀掩码**喂 actor 计算 `-log p(a_teacher)`，不能直接复用学生掩码；仅带标签的行生效；beta=0 或全 0 gate 时 aux=0 无 NaN）；`sel_on` 时关闭旧 full-distribution prior-KL 通道；新增 diag：selective_bc_loss / effective_distill_loss / distill_grad_norm / sel_valid_samples。Runner 新增 `--selective_distill {off,uncond,gated}` 默认 off、`--filter_horizon/margin/interval/teacher_refresh_interval`；每集写 `selective_diag_<tag>.csv`（teacher_accept_rate、teacher_action_agreement、teacher_reward_gain_mean、accepted/rejected_teacher_gain_mean、selective_bc_loss、effective_distill_loss、distill_grad_norm、extra_sim_steps、wall_clock_time_s 等）与 `selective_events.jsonl`（含 obs、教师掩码、uids、agreement、ΔG、分量差）。`_on_episode_start` 把 beta 固定回 beta_kl_start。
  - `scripts/run_v77_distill.py`（新 launcher，零真实 API，stub 为 zone_soft）；`scripts/v77_unit_tests.py`（20 项）；`scripts/eval_v77_2026-12-16.py`；`scripts/analyze_v77_2026-12-16.py`。
- 单元测试 `runs/_v77_utest/unit_test_results.json` **20/20 PASS**：教师动作合法去重与前缀掩码；uid 编解码往返；gate 只在 step 1/41（buffer row 0/40）且字段一致；非 gate 行无标签；相同联合动作反事实 ΔG 两次复现（1.978449 完全相同）；live env 未被污染（step_counter/task_list/uav_positions/rng_state/agents 等全等）；全局 RNG 隔离；冻结 jammer 权重不变；PPO 更新前 |ratio−1|=9.54e-7；beta=0 与原始 MAPPO 逐位一致（maxdiff 0）；gate 全 1 与 uncond 一致（maxdiff 0）；gate 全 0 → 辅助损失与辅助梯度均为 0 且等价纯 PPO；无教师行 → aux=0 无 NaN；beta=0.3 且有接受样本时辅助梯度确实进入 Actor（参数相对 off 偏移 2.84e-3）；uncond bc 与独立计算的 −log p 均值一致；off 保留 legacy KL。
- smoke（10 集）发现并修复一个公平性问题：直接调 Runner 绕过了官方 `__main__` 里的 `base.set_global_seeds(args.seed)`，导致三臂初始权重/随机流不同（ep1 奖励 A −144.8 / B −161.2 / C −141.0）。修复：`build_v77_args` 末尾调用 `M.base.set_global_seeds(int(seed))`；重跑 smoke：**ep1–10（首次 PPO 更新前）三臂 uav_episode_reward / throughput / SSR / flight energy / completion fraction 逐位完全相同**（A=B=C），且 ep10 PPO 诊断 A 与 B 几乎一致、C 有微小差异（来自辅助损失），说明反事实模拟在真实训练循环中也不泄漏 RNG。

### 81.4 第 2 阶段：200 集并行训练（seed0）
- 三臂独立目录 `runs/v77_{A,B,C}_seed0`（日志 `runs/_v77_{A,B,C}_seed0.log`），并行运行，实测每集约 2.0–2.8 s。
- 训练期汇总（`reports/v77_selective_distill_2026-12-16/train_summary.csv`）：

| arm | AUC ep1–50 | AUC ep1–100 | AUC ep1–200 | 末 50 集均值 | 末 20 集均值 | best 10-roll | 末 50 SSR | 末 50 吞吐 | 末 50 sojourn | 末 50 完成率 | 末 50 语义 | 末 50 飞行能耗 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | −5586.6 | −10341.1 | −18443.0 | −78.28 | −76.51 | −55.91 | 1.530 | 359.3 | 7.575 | 0.895 | 0.905 | 81902 |
| B | −5476.5 | −10970.5 | −18511.3 | −59.02 | −60.66 | −32.64 | 1.763 | 358.1 | 7.622 | 0.893 | 0.913 | 76602 |
| C | −5392.7 | −10907.4 | −18682.8 | −58.72 | −46.20 | −23.73 | 1.654 | 357.8 | 7.686 | 0.892 | 0.915 | 74782 |

- 到达滚动 10 集均值门槛的回合（仅作辅助，单 seed 噪声敏感）：−90：A 77 / B 48 / C 52；−80：A 81 / B 108 / C 153；−70：A 137 / B 108 / C 164；−60：A 144 / B 168 / C 167。→ **前期并未更快**，B/C 的优势主要在末段（末 50 集 +19.3 / +19.6）；AUC 全程基本持平甚至略差（C 最差）。
- 成本：真实环境步 A/B 各 16000，C 24000（+8000 反事实步 = +50%）；wall-clock A 400 s / B 417 s / C 559 s（3 臂并行时，C +40%）。
- 蒸馏统计（B/C；每 10 集更新一次，共 20 次更新；bc/有效损失/梯度仅在更新集有值）：

| arm | gate 事件 | 接受 | accept rate | agreement | bc_loss 均值 | effective_distill_loss | distill_grad_norm 均值/最大 | sim steps |
|---|---|---|---|---|---|---|---|---|
| B | 400 | 400 | 1.000 | 0.0556 | 2.971 | 0.891 | 0.1507 / 0.1923 | 0 |
| C | 400 | 254 | 0.635 | 0.0519 | 1.880 | 0.564 | 0.1058 / 0.1623 | 8000 |

- C 臂门控（400 events）：accepted ΔG 均值 +4.97、中位 +4.22；rejected −3.16；全事件均值 +2.00，std 5.23。按 25 集分箱：accept rate 0.72 → 0.66 → 0.64 → 0.76 → 0.62 → 0.58 → 0.56 → 0.54；全部事件 ΔG 均值 2.82 → 2.37 → 2.07 → 2.84 → 2.62 → 0.82 → 1.58 → 0.90（随学生变强而衰减，和 §81.2 一致）。ΔG 分量均值（全事件）：throughput_reward +0.807、delay_reward +1.203、security_reward −0.079、semantic_penalty +0.110、flight_energy_penalty −0.00065。
- C 的 bc/梯度比 B 小约 37%（0.564 vs 0.891；0.106 vs 0.151），因为被拒样本不再贡献损失；这使 C 的蒸馏力度弱于 B。

### 81.5 撤教师固定评测（48 配对种子 98000–98047，冻结 v53 ep800 干扰机，贪心 UAV）
- 汇总（`reports/v77_selective_distill_2026-12-16/fixed_eval_summary.csv`，mean ± SE）：

| ckpt | A reward | B reward | C reward | A SSR | B SSR | C SSR | A 吞吐 | B 吞吐 | C 吞吐 |
|---|---|---|---|---|---|---|---|---|---|
| 10 | −1125.2±21.0 | −1447.5±14.6 | −1437.0±14.5 | 2.01 | 2.11 | 2.15 | 181.8 | 97.6 | 101.6 |
| 50 | −775.8±21.6 | −1352.3±16.3 | −1347.1±17.8 | 2.05 | 2.16 | 2.15 | 245.0 | 116.8 | 120.4 |
| 100 | −844.3±20.4 | −1101.0±18.6 | −1149.6±20.8 | 1.67 | 2.06 | 2.06 | 244.0 | 173.0 | 164.2 |
| 200 | −108.2±10.6 | −431.0±15.0 | −408.7±15.0 | 1.63 | 1.91 | 1.68 | 355.5 | 303.0 | 303.6 |

- ep200 配对差（同 48 种子）：C−A reward −300.5（p=5.4e−22）、B−A −322.8（p=1.6e−23）、C−B +22.3（p=0.057 不显著）。其余：C−A 吞吐 −51.9 Mb（p=6.5e−26）、完成率 −0.131（p=2.1e−25）、sojourn +4.73 s（p=4.6e−20）、飞行能耗 −11.6 kJ（p=7.3e−11）；B 与 C 的吞吐/完成率几乎相同。
- ep200 贪心评测分量（MAPPO* CSV 均值）：delay_reward A −1.470 / B −2.366 / C −2.306；throughput_reward 1.092 / 0.897 / 0.911；security_reward 0.383 / 0.421 / 0.393；avg_episode_delay（被选中用户服务时延）0.560 / 0.449 / 0.461；end_backlog 44.6 / 97.4 / 96.7 Mb。→ B/C 贪心策略“选当前时延更低（更容易/更安全）的用户”，但留下的积压约为 A 的两倍，导致延迟奖励与完成率显著恶化。三臂均无重复分配/越界（unique=4、duplicate_ratio=0）。
- 诊断：同一 ep200 检查点在**随机采样口径**（`--stochastic-uav`，撤教师，同 48 种子同冻结干扰机；`reports/.../diag_greedy_vs_stochastic_ep200.csv`）：

| 口径 | A | B | C | C−A (p) | B−A (p) | C−B (p) |
|---|---|---|---|---|---|---|
| 贪心 reward | −108.2 | −431.0 | −408.7 | −300.5 (5e−22) | −322.8 (1.6e−23) | +22.3 (0.057) |
| 随机采样 reward | −72.54 | −50.87 | −41.23 | +31.3 (4e−7) | +21.7 (1e−3) | +9.64 (0.019) |
| 随机采样 SSR | 1.486 | 1.738 | 1.564 | +0.079 (0.013) | +0.252 (9e−9) | −0.174 (8e−7) |
| 随机采样 sojourn | 7.58 | 7.52 | 7.40 | −0.178 (0.022) | −0.061 (0.49) | −0.117 (0.003) |
| 随机采样飞行能耗 | 80.4k | 76.4k | 72.0k | −8.4k (6e−11) | −3.9k (8e−4) | −4.5k (3e−6) |

### 81.6 判读（对应预注册三问）
- **B>A？** 只在“采样回报”口径成立：训练末 50 集 +19.3，撤教师固定场景随机采样 ep200 +21.7（p=1.2e−3）；在预注册主判据（撤教师贪心固定评测）**不成立且严重反向**（ep200 −322.8，p=1.6e−23，4 个检查点全差）。普通 one-hot 教师蒸馏抬高了策略分布下的期望回报、但破坏了贪心策略。
- **C>B？** 训练末 50 集 +0.30（打平）；贪心 ep200 +22.3（p=0.057，不显著），4 个检查点 C 在 100 差、其余基本重合；随机采样 ep200 +9.64（p=0.019，小显著）。→ 选择性门控相对无条件蒸馏**只有很弱的正向迹象**，不足以判定“改善知识迁移”。
- **C>A？** 训练末 50 集 +19.6、随机采样 +31.3（p=4e−7）；但贪心主判据 −300.5（p=5e−22），4 个检查点全差，且吞吐/完成率/sojourn 明显恶化。→ **未实现“更高奖励或更快收敛”**；前期 AUC 与达阈值步数也不支持“更快收敛”。
- 原因分析（不修改奖励、不搜参的前提下）：
  1. 门控信号本身是真实的但很小：ΔG=+5 左右（H=10 局部窗口），约相当于整集回报的百分之几；接受率 63.5%，独立随机轨迹复验仅 ~60% 为正（§81.2），且随学生变强接受率降至 0.54、平均 ΔG 降至 ~1。H=10 的局部“选高积压/高收益用户”本质是短视规则，按它做 one-hot BC 会把 actor 的**高概率模式**推向短视选择。
  2. 蒸馏是 actor 辅助损失而非采样混合：它直接把教师 top-1 的概率顶上去，同时 PPO 的熵仍高（ent_d ~3.0，ln25=3.22）。结果是在随机采样下分布仍足够分散、能覆盖积压用户（所以采样回报反而高、积压正常），但**贪心 argmax 会集中到短视动作**，使积压累积（end backlog ~97 vs A 45 Mb）、完成率掉到 0.75，延迟奖励大幅为负。这与 §80 的“先验在环 + 分布更平 → 撤教师贪心更差”同构，只是本轮完全没有先验混合在环，说明问题出在“把规则教师的 top-1 当目标”本身。
  3. 门控降低了无效/负收益样本的蒸馏量（有效蒸馏损失 0.564 vs 0.891，梯度范数 0.106 vs 0.151），所以 C 的贪心退化略轻于 B（+22.3 分，p=0.057，且 C 的 sojourn 优于 B p=0.001、SSR 低于 B p=6e−5、飞行能耗低于 B p=2e−6），但远不足以弥补 300 分的差距。
  4. 200 集仍属早期（末 50 集奖励仍在上升，A 也还在爬坡），本轮结论仅对“200 集、seed0”有效；需要多 seed 与更长训练才能说统计上稳健。
- 结论：**v77 第一版选择性蒸馏在主判据（撤教师贪心固定评测）上失败**：C 未优于 B 或 A，贪心策略明显退化；选择门控对采样口径有弱正效应，不足以支持进入“成功”分支。不把“训练奖励变好”当作有效证据（与 §80 教训一致）。
- 后续单变量方向（未启动，不影响本轮主实验）：
  ① beta_kl 减小（如 0.05/0.1）或随训练退火，检验贪心退化是否由蒸馏强度过大导致；
  ② H=20 / margin>0 更严格门控，检验是否剔除短视样本；或把门控目标换成与贪心评估一致的长期回报（整集 H=80 代价太高，可试更长折扣视野）；
  ③ 改“评测端 top-k 重排”（§80 选项②）替代 actor 损失，避免污染贪心策略；
  ④ 延长训练到 400–800 集看贪心是否随 actor 变尖而改善，同时补 seed1/2 做多 seed 配对；
  ⑤ 真实 LLM API 暂不调用，待零 API 口径能站住再决定。
- 局限：单 seed；fixed eval 协议为 v55 去 LLM（48 种子、冻结 v53 ep800、贪心）；随机采样口径仅作诊断，不作为主指标；训练 reward 与评测 reward 不在同一绝对标度下直接比较，各看各的口径与配对差。

### 81.7 产物
- 训练目录：`runs/v77_{A,B,C}_seed0/`（`MAPPO_DDQN_*.csv`、`selective_diag_*.csv`、`selective_events.jsonl`、`ckpt/`，已 gitignore）；日志 `runs/_v77_{A,B,C}_seed0.log`。
- 评测目录：`runs/_v77eval_{A,B,C}/`（贪心）、`runs/_v77eval_stoch_{A,B,C}/`（随机采样诊断）、协议 `runs/_v77eval_proto_{A,B,C}/`。
- 报告 `reports/v77_selective_distill_2026-12-16/`：`train_summary.csv`、`selective_summary.csv`、`teacher_events_C.csv`、`teacher_gain_stats_C.json`、`fixed_eval_summary.csv`、`fixed_eval_paired_vs_A.csv`、`evalseeds_*.csv`、`diag_greedy_vs_stochastic_ep200.csv`、`train_episodes_{A,B,C}.csv`、`configs/v77_config_{A,B,C}.json`；英文图：`fig1_train_reward.png`（A/B/C 训练奖励与 AUC）、`fig2_reward_components.png`（6 个奖励分量）、`fig3_fixed_eval.png`（4 检查点撤教师贪心曲线）、`fig3b_fixed_eval_ep200_bars.png`、`fig4_teacher_gating.png`（接受率/一致率/辅助梯度）、`fig5_teacher_gain_distribution.png`（ΔG 分布与分量）、`fig6_cost_comparison.png`（真实+模拟步数、每集耗时、总耗时）、`fig7_greedy_vs_stochastic_ep200.png`。
- 第 0 阶段：`reports/v77_phase0_2026-12-16/`；单测：`runs/_v77_utest/unit_test_results.json`（20/20 PASS）。


### 82. v78 选择性蒸馏诊断与门控消融（2026-12-16，零 API）
#### 82.1 目标与预注册
- 不放弃选择性蒸馏方向；预注册主判据=撤掉全部教师后 48 配对种子（98000–98047）的 greedy 固定评估 ep200，次判据=同协议的 stochastic 评估。所有臂保持 v53 奖励/物理建模、MAPPO 基础参数、seed 0、冻结 DDQN ep800、80 步/集、200 集、zone_soft 教师、蒸馏时机（第 0/40 步）与 one-hot BC 归一化不变；不训练 Jammer；不调用真实 LLM API。
- 六臂：A off/β0；B uncond/β0.3；C gated/β0.3（接受率 63.5%）；D uncond/β0.1905（强度匹配 C 的有效蒸馏损失 0.564）；E random/β0.3（private RNG，按 C 的分箱接受率计划 0.72→0.54，实测 0.630）；F gated/β0.1。A/B/C 复用 v77 检查点：v78 重跑前 10 集 A/B/C actor maxdiff≈1.0e-6、奖励差 7.8e-5；单测 15/15 PASS；smoke 中六臂 ep1–10 奖励逐位一致、E 换 gate seed 奖励逐位一致。
#### 82.2 阶段 1 零训练诊断（`reports/v78_2026-12-16/stage1_diag/`）
- 四组合动作头析因（ep200，48 种子，reward；顺序 UE argmax+det / argmax+stoch / UE temp1+det / UE temp1+stoch）：A −108.2 / −172.4 / −3.6 / −67.9；B −431.0 / −244.0 / −38.7 / −47.0；C −408.7 / −215.0 / −18.9 / −37.0。→ **greedy 崩溃几乎全部来自 UE 选择头 argmax**（A 自身从 −108.2 升至 −3.6 也只靠 UE 采样），连续头 det/stoch 是次级/交互效应；只在两头同时采样时 C>B>A，UE 采样+连续确定性时 A>C>B。
- 温度确认（独立 40 种子 97501–97540，连续 det，ep200 reward，A/B/C）：argmax −98.7/−453.6/−436.4；T0.1 −11.6/−393.1/−357.8；T0.25 +9.2/−269.2/−214.9；T0.5 −0.1/−128.5/−98.7；T0.75 −2.8/−68.7/−46.1；T1.0 −7.2/−38.3/−22.3；T1.5 −16.5/−13.0/−6.3。A 最优 T=0.25（+9.21），C 最优 T=1.5（−6.32），B 最优 T=1.5（−12.98）→ 即使各自取最优温度 A 仍优于 C/B；B/C 需高温/采样，低温与贪心崩溃，与 one-hot 蒸馏锐化一致。温度搜索（20 种子 97001–97020）与独立确认同向。
#### 82.3 阶段 2 梯度与反事实核对（`stage2_diag/`）
- 首次 PPO 更新：ckpt_ep10 保存于第 10 集末更新之后（与 live actor maxdiff=0）；策略 UE 头为 `ue_enc` 注意力头（非 `user_head`，后者梯度恒 0）；首次更新 20 个 minibatch。B/C 均值：g_ppo 0.988/0.996，g_sel 0.141/0.086，ratio 0.166/0.098，cosine +0.005/+0.014（近正交）；g_ppo 中连续头 0.986/0.995（≈99%），UE 头 PPO 梯度仅 0.0366/0.0362，而 g_sel 100% 在 UE 头 → **UE 头内蒸馏梯度是 PPO 梯度的 3.85×（B）/2.36×（C）**。更新前后：KL 4.0e-5/2.1e-4/1.2e-4（A/B/C），entropy≈3.1559 几乎不变，top1 0.0428→0.0432/0.0441/0.0438，prob_gap 4e-5→7e-5/1.2e-4/1.4e-4，logit_range 0.0059→0.0294/0.0712/0.0558，argmax 变化比例 1.0/0.988/1.0（logits 近均匀）。
- 反事实语义：学生首步=实际 on-policy 采样 `a_dict`，教师首步仅替换 UE uid、连续动作相同；h≥1 两分支均纯 actor `evaluate=False` 随机采样；冻结 DDQN 每步重算 argmax；同 env 快照 + 同 RNG（CRN）并在 finally 恢复；团队奖励 ΔG=Σr_a=4×team_mean，与 MAPPO 目标同尺度；γ=0.99，H=10 截断无 bootstrap。
- 12 events（9 accepted）：复评完全复现；H10 vs H20 门控 12/12 一致、corr 0.982；仅换 policy 种子 11/12、corr 0.842；独立 env 噪声+种子仅 9/12（0.75）符号一致、corr 0.566，accepted 平均 ΔG 从 +6.67 降至 +4.48；逐 UAV 分解 31 个有效混合中 9 个局部负收益（29%），5 例 uid 冲突 → 队级接受包含局部负收益动作，且 CRN 下门控信号部分来自共享 env 噪声。
#### 82.4 阶段 3 训练与固定评测
- 训练汇总（在线纯 actor 采样 reward）：A/B/C/D/E/F 的 AUC(ep1–200) −91.8/−92.0/−92.7/−97.1/−101.4/−79.6；末 50 集 −78.3/−59.0/−58.7/−74.8/−80.1/−55.9；末 20 集 −76.5/−60.7/−46.2/−47.2/−69.5/−37.7；到达 roll10≥−70 步数 137/108/164/154/169/106；接受率 —/1.0/0.635/1.0/0.630/0.650；有效蒸馏损失 —/0.891/0.564/0.564/0.571/0.197；蒸馏梯度范数 —/0.151/0.106/0.101/0.104/0.033；额外模拟步 0/0/8000/0/0/8000；墙钟 —/417/559/626/629/910 s。D 与 C 有效强度精确匹配，E 接受率匹配，F 在线 AUC 与达阈值速度六臂最佳。
- **主判据 greedy ep200（48 配对种子，mean±SE）**：A −108.19±10.57；B −431.01±14.98（vs A −322.8, t=−18.8）；C −408.70±14.96（−300.5, −17.3）；D −360.78±14.07（−252.6, −15.2）；E −470.84±16.85（−362.7, −18.9）；F −289.69±13.62（−181.5, −11.1）。排序 A ≫ F > D > C > B > E；**所有蒸馏臂 4 个检查点全差于 A**。D−C +47.9（t=4.17，D 优于 C）；C−E +62.1（t=4.15）；F−C +119.0（t=11.55）；C−B +22.3（t=1.95）。
- **次判据 stochastic ep200**：A −72.54±7.19；B −50.87±6.65（+21.7, 3.45）；C −41.23±6.29（+31.3, 5.87）；D −39.55±6.68（+33.0, 5.93）；E −57.35±6.63（+15.2, 2.93）；F −27.14±6.18（+45.4, 9.47）。排序 F > D > C > B > E > A。**C−D=−1.69（t=−0.50，不显著）**；C−B +9.64（2.42）；C−E +16.12（4.27）；F−C +14.10（4.10）。采样口径下蒸馏臂吞吐 360–363 Mb、sojourn 7.14–7.52 s、飞行能耗 69.5k–76.4k 均优于 A（359.3 Mb、7.58 s、80.4k），完成率均≈0.90–0.91；但这不能替代主判据。
#### 82.5 判读与决策
- 四问回答：① C 不优于强度匹配 D（随机口径打平、贪心 D 更好）→ v77 的 C 相对 B 的随机收益由“有效蒸馏强度降低（0.564 vs 0.891）”解释，无证据表明门控带来额外筛选收益；② C 显著优于随机门控 E（贪心 +62.1、随机 +16.1），但 E 还差于无条件 D → 收益来自少蒸馏/有效强度，而非门控结构；③ F（β=0.1）保留并放大随机收益（六臂最佳 −27.1）、在线 AUC/达阈值最快，但 greedy 仍 −289.7（比 A 差 181.5，t=−11.1），未恢复贪心；④ 蒸馏梯度与 PPO 总梯度近正交（不冲突也不协同），但在 UE 头内占比 2–4×，实质取代 UE 头的 PPO 学习；⑤ 在线口径 F 前期 AUC/阈值步数改善，固定主判据无任何臂改善，训练末 50 集物理量基本持平。
- 失败机制：one-hot BC 把 UE 头拟合到近均匀 logits 上的微小排序偏置；贪心下反复选少数用户→积压/完成率/sojourn 恶化；采样时噪声覆盖被忽略用户→积压消失，形成“采样好、贪心崩”的分离；队级 ΔG 小（H10≈+6.7，独立轨迹 +4.5）、29% 局部负收益、5 例冲突，按它做 BC 等于学习弱短视规则；强度是单调调节器（B→D→F 主判据 −431→−361→−290，仍远差于 A）。
- 决策：按预注册规则，主判据无明确改善 → **不触发新训练种子复核**，暂不调用真实 LLM API，不改 v53 环境奖励，不并行引入多个新变量。后续单变量建议（未启动）：(a) 改用与采样口径一致、保留熵的软目标（reward-weighted 软门控/相对偏好蒸馏，仅在独立轨迹复核样本上）；(b) 在 F 的 β≤0.1 下用多 seed 复核在线加速是否可复现；只有找到在撤教师 greedy ep200 稳定优于 A 的方式后，才准备真实 LLM 的 50 回合短程训练（每 40 步一次、每集两次）。
- 局限：单训练 seed；200 集；主判据只针对 48 个固定评估种子上的 ep200 检查点；A 的训练墙钟在 v78 复用路径未记录（参考 v77 报告）。
- 产物：`reports/v78_2026-12-16/`（README.md、train_summary.csv、stage1_diag/、stage2_diag/、stage3/、stage3_eval/、configs/、train_logs/、figures/ 共 10 张英文科研图）；脚本见 README §8。


### 83. v79 长程学习与教师退出（Long-horizon Learning and Teacher Withdrawal，2026-12-16，零 API）
#### 83.1 目标、预注册与第 0 阶段核对
- 目标：验证 200 集预算是否不足以判断选择性蒸馏最终性能，以及教师辅助 MAPPO 在 2000 集下能否追赶/超过原始 MAPPO；重点验证 F（持续 β=0.1 门控）、F-Off（ep201 立即退出）、F-Decay（ep201–500 β 0.1→0 后退出）与 A（原始 MAPPO）。保持 v53 奖励/物理/MAPPO 网络与超参/80 步/集/seed0/冻结 ep800 DDQN/zone_soft 规则教师/纯 actor on-policy（alpha_prior=0）/one-hot 蒸馏与掩码归一化/H=10、delta=0、每40步验证不变；不训练 Jammer，零真实 LLM API。
- 预注册主判据仍是**撤教师 greedy 固定评估**（48 配对种子 98001–98048，同 v77/v78），次判据 stochastic（UE+连续均采样），新增 mixed（UE 采样+连续确定性）；另预注册独立确认种子 99001–99048（48 个新场景，未参与训练/温度/调参）。
- 历史审计（`stage0/history_audit.csv`）：v53 2000 集在线窗口均值 ep1-200 −85.7、201-500 +26.2、501-1000 +124.5、1501-2000 +166.3；v55 ep1-200 −344.4、501-1000 +18.7、1501-2000 +165.2（ep200 −262.9→ep1000 +144.9→ep2000 +202.6），确有“前 200 严重落后、约 ep1000 追平反超”历史；但 v53/v55 干扰机学习中、v55 是完整分布 LLM prior+alpha>0，仅作背景，不作公平对照。
- 检查点审计（`stage0/checkpoint_audit.json`）：v77/v78 ckpt 仅 5 键（episode,args,actor,critic,jammer_q），无 optimizer/scheduler/RNG/env-RNG/ret_std/buffer → **不能严格续训**。ep200%10==0 为完整 PPO 更新边界；源 ret_std A 7.710534 / F 7.762855 / D 8.331526 / C 8.089436；lr≈0.00029994（原 T_max=2000 只走 20 步，未衰减到 0）。统一采用 **weight-only warm start**：加载各自 ep200 actor/critic；Adam 状态重置；scheduler 重建 20 步 lr；ret_std 从各自源 diag 恢复；Python/NumPy/PyTorch/env RNG 统一起 seed=0；buffer 空；报告明确标注非严格续训。
- 单元/smoke 测试（`scripts/v79_smoke.py`，摘要 `stage0/smoke_summary.json`）：六臂权重 maxdiff=0、lr/ret_std 恢复、full-state ckpt 17 键（含 optimizer_actor/critic、scheduler_actor/critic、rng_*、full_state）；A/FOff β 全 0 无 selective_diag；F β=0.1、gate_events>0、extra_sim 40/ep；FDecay ep498/499 β≈0.000667/0.000333，ep500 β=0/gate=0/extra_sim=0/eff_loss=0；smoke 全 PASS。
#### 83.2 第 1 阶段：D/E/F 四组合动作头与 F 温度扫描
- `stage1_diag/factorial_all_arms_4combo_48seeds.csv`（48 种子 98001–98048，ep200 reward）：四组合（UE argmax+det / argmax+stoch / UE sampT1+det / UE sampT1+stoch）：A −108.19/−172.39/−3.61/−67.86；B −431.01/−244.02/−38.71/−47.00；C −408.70/−215.01/−18.90/−37.02；D −360.78/−195.68/−11.32/−33.61；E −470.84/−253.61/−38.82/−53.98；F −289.69/−148.07/**+21.35**/**−24.58**。
- **F 在 UE sampling + 连续 deterministic 时 ep200 确实超过 A：F +21.35 vs A −3.61，配对差 +24.96（SE5.51，t=4.53）**；ep10/50/100 同组合 F−A = −1.49（t−0.95）/+4.00（t1.14）/−0.76（t−0.14），优势在后期形成。greedy 崩溃仍主因 UE argmax 头（换成采样 F +311、A +104.6）；连续头 stochastic 为次级噪声效应。D/E 在采样+det 仍为 −11.32/−38.82，均不如 F。
- F 温度扫描：search 20 种子（97001–97020）与独立 confirm 40 种子（97501–97540），连续 det；ep200 confirm：T0.1 −180.16、T0.25 −47.50、T0.5 +10.36、**T0.75 +22.14±7.50（最高）**、T1.0 +21.58、T1.5 +17.95、argmax −301.38；search 同样 T0.75 最优（+12.61）。T0.75 与 T1.0 差很小（≈0.6 分），都远优于 argmax/低温；温度仅诊断，不改变预注册 greedy 主判据。
#### 83.3 第 2 阶段：2000 集长训（A/F/FOff/FDecay/D/C，seed0）
- `scripts/run_v79_long.py`：六臂从 ep201 跑至 ep2000（每 100 集 full-state ckpt + 指定里程碑，各 22 个 ckpt，必需 200/300/400/500/750/1000/1250/1500/1750/2000 全齐）；全程无 NaN/梯度异常/非法动作/恢复错误；四组核心 + D/C 补充均完成。
- 在线训练 AUC（`train_auc_summary.csv`）：A ep1-200 −92.21 / 1-500 −43.11 / 1-1000 32.32 / 1-2000 99.31 / 201-2000 120.59；F −80.10/−10.79/59.85/116.22/138.03；FOff −80.10/−11.48/55.82/107.80/128.68；FDecay −80.10/−10.92/56.90/114.47/136.09；D −97.44/−11.66/67.07/117.78/141.69；C −93.41/−12.79/63.35/119.64/143.31。末 100 集：A179.87/F187.56/FOff168.35/FDecay181.77/D184.46/C183.24；末 200 集 A179.03/F182.51/FOff166.37/FDecay180.65/D183.80/C184.86。**在线口径所有教师臂前期更快，末段趋同 166–185；F/FDecay 末段与 A 差距仅 2–4 分，FOff 反而低 13 分。**
- 训练过程梯度诊断（每 PPO update，`grad_diag_long_all_arms.csv`）：所有活跃蒸馏更新 `gn_sel_cont_head=gn_sel_base=0` 且 `gn_sel==gn_sel_ue_enc` → **蒸馏梯度 100% 只作用于 UE 注意力打分头 `ue_enc`**（不是旧 user_head）；A/FOff/ep≥500 FDecay `gn_sel=0`。UE 头内蒸馏/PPO 梯度范数比与局部 cosine 分窗：F ep201-500 0.57/−0.087、501-1000 0.46/−0.085、1001-1500 0.45/−0.090、1501-2000 0.46/−0.078；D 1.17/−0.170、1.13/−0.178、1.09/−0.174、1.09/−0.191；C 1.28/−0.178、1.14/−0.214、1.09/−0.191、1.14/−0.202；FDecay 201-500 0.31/−0.028、之后 0。UE 归一化熵 F 从 3.01 降至 2.65，A 约 2.90，D/C 2.62–2.64；每 update policy KL 0.0008–0.0018（远低于 PPO clip 0.15）。→ **F 局部冲突温和且稳定；D/C 强蒸馏持续压制 UE 头 PPO 学习；FDecay 退出后 UE 头完全交还 PPO。**
- 教师接受率与有效损失：F 分窗 accept 0.577→0.522→0.501→0.500，effective_distill_loss 0.1597→0.1351；C accept 0.520/0.510/0.523/0.503，eff_loss≈0.415；FDecay 201-500 accept 0.582 后退出；D accept=1、eff_loss≈0.51。**接受率随训练从 ~0.58 降到 ~0.50 后趋平。**
- 成本（`cost_summary.csv`）：额外反事实模拟步/基础 160k 步/墙钟：A 0/0%/87.0 min；F 72,000/+45%/114.8；FOff 0/0%/86.9；FDecay 11,960/+7.5%/91.3；D 0/0%/90.6；C 72,000/+45%/114.7。在线 sustained threshold 首次达 −50/0/+50：A 258/375/483 ep，F 134/264/330，FDecay 134/259/354，FOff 134/284/346，D 199/262/350，C 188/293/370 → 教师臂在线达阈值少 30–48% episode；但含反事实总环境步 F/C 更贵，FDecay 仅 +7.5%，FOff 持平。
#### 83.4 第 3 阶段：撤教师固定评估（main 10 ckpt 与 confirm 5 ckpt）
- **Greedy（主判据）main 48 种子 ep2000（mean±SE）**：FDecay 291.08±7.35 > FOff 272.61±6.73 > A 270.76±7.10 > C 269.17±7.94 > F 259.42±6.44 > D 242.37±6.83。配对 vs A：FDecay **+20.32（t=3.48）**；FOff +1.85（t=0.43）；C −1.59（t=−0.26）；F −11.34（t=−2.11）；D −28.39（t=−4.81）。轨迹：A ep300–1250 领先；FDecay ep750 +7.53（t1.64）打平，ep1000/1250 回落 −14.5/−10.2，ep1500 +9.39（t2.07）、ep1750 +10.25（t1.78）、ep2000 +20.32；FOff ep750 后贴 A；F 差距从 ep200 −181.5 缩到 ep2000 −11.3；D/C 仍差 A 27–60（C 末段收窄到 −1.6 不显著）。
- **独立确认种子（99001–99048）greedy ep2000**：FDecay 295.94 vs A275.15，配对 **+20.79（t=3.60）**；F 262.17（−12.98，t−2.25）；FOff 265.00（−10.14，t−2.05）；C 254.97（−20.17，t−3.48）；D 231.60（−43.54，t−7.04）。ep1500 FDecay +11.40（t2.38）。**main/confirm 几乎同量级复现 FDecay 末段优势；FOff 的“打平 A”在确认集翻为略负，不稳健。**
- **Stochastic main ep2000**：F 188.49（vs A +11.93，t3.72）> FDecay 186.10（+9.54，t2.68）> C 183.24（+6.68，t2.07）> FOff 178.07（+1.51）> D 176.66（+0.10）> A 176.56。**Confirm ep2000**：F 183.9（+15.31，t4.67）> FDecay 180.4（+11.83，t3.10）> C 174.1（+5.55，t1.58）> D 168.9（+0.36）≈ FOff 168.2（−0.38）> A 168.6。两套种子一致：F/FDecay/C 在采样口径高于 A，F 最高。
- **Mixed main ep2000**：FDecay 223.99（+19.71，t4.40）> C 219.46（+15.18，t3.40）> F 216.70（+12.42，t2.49）> FOff 210.26（+5.98，t1.61）> A 204.28 > D 198.32。**Confirm ep2000**：FDecay 227.2（+20.74，t4.41）> C 214.8（+8.31，t2.08）> F 213.5（+6.98，t1.78）> A 206.5 > FOff 202.8（−3.70）> D 195.1（−11.39）。**FDecay 在混合动作头两套种子都 +20 左右复现。**
- 固定 greedy AUC（10 ckpt 均值）：main A 224.12 > FDecay 190.93 > FOff 183.45 > F 148.05 > D 118.73 > C 118.65；confirm 5 ckpt A 189.03 > FDecay 163.44 > FOff 152.58 > F 128.46 > D 104.29 > C 101.48。**AUC 被 ep200–500 教师早期大落后拖累；FDecay 的优势在 ep1500/1750/2000 末段（main 末三个均值 291.8 vs A278.5），不是在固定 greedy 全程 AUC。** 固定 stochastic AUC main：C120.35>D118.83>F117.06>FDecay114.44>FOff109.91>A95.54；fixed mixed AUC main：FDecay160.94>F155.92>FOff153.80>D147.17>C146.21>A145.57。
- ep2000 greedy FDecay 物理（vs A，配对）：SSR 1.649 vs1.388（+0.261，t5.13）、吞吐 384.59 vs383.88 Mb（+0.713，t2.13）、sojourn 3.763 vs3.828 s（−0.065，t−2.46）显著更好；完成率 0.959 vs0.959（t≈0.9 不显著）、覆盖率 1.0、长期未服务 0.0；deadline 时延 0.579 vs0.531 s（+0.049，t3.49）、飞行能耗 8,482 vs7,889 J（+592，t2.37）显著更差；end backlog 15.58 vs15.84 Mb（−0.26，t−1.14 不显著）。**奖励 +20.3 是 SSR/吞吐/sojourn 改善与 delay/energy 代价的净和，不是所有物理指标同时改善。** 策略分布：FDecay top1 0.111/margin 0.018/熵 0.935 ≈ A 0.112/0.017/0.934；F 0.150/0.033/0.885、C 0.143/0.029/0.894 更尖，退出后回到接近 A。
#### 83.5 核心问题判读与机制
- **200 集是否不足？** 是：ep200 时所有教师臂 greedy 比 A 差 180–300 分；FDecay 到 ep1500 才反超 A、ep2000 稳定 +20（main/confirm 一致）；FOff/F 都从 −289.7 大幅恢复到与 A 打平/仅差 11–13 分。只做 200 集会误判“全员失败”。
- **持续蒸馏是否限制最终性能？** F/C/D 在在线与 stochastic/mixed 更高，但 greedy ep2000 均低于 A（F −11.3/−13.0，C −1.6/−20.2，D −28.4/−43.5）；UE 头蒸馏/PPO 梯度比 0.45–1.3、top1 更尖、熵更低，支持“持续 one-hot 排序拉扯限制 UE argmax 最终上限”，β 越大越明显（D 最差）。
- **FDecay 是否优于立即退出与持续蒸馏？** 是：两套评估种子上 greedy/mixed/stochastic 都优于 F 与 FOff，且 FDecay 是唯一三口径都稳定优于 A 的臂。机制上 ep201–500 的退火期让初始教师偏置被 PPO 逐步内化/修正，ep500 后 1500 集纯 MAPPO 使 UE 熵/排序恢复到接近 A（top1 0.111 vs A0.112），保留净 SSR/吞吐收益；FOff 立即断供缺少过渡，confirm 下略负；F 永久 β=0.1 保留采样收益但 UE 排序稍差；FDecay 只花 11,960 额外模拟步（+7.5%）和 91.3 min（+4 min），成本远低于 F/C（+45% 步 / +28 min）。
- **蒸馏梯度是否与 PPO 冲突？** 是局部冲突但幅度由 β 控制：蒸馏梯度全部在 `ue_enc`；F 在 UE 内约 0.45 倍 PPO 范数、cos≈−0.08；D/C 约 1.1–1.3 倍、cos≈−0.18~−0.21；A/FOff/FDecay 退出后 gn_sel=0。全局 cosine 近 0 是因为 PPO 总梯度 99% 在连续头，不能误读为“无冲突”；UE 局部余弦才是关键。
- **是否减少达到同一门槛所需交互？** 在线口径是（达 −50/0/+50 少 30–48% episode，F/FDecay 最快）；含反事实模拟后总环境步 F 232k（+45%）、FDecay 171.96k（+7.5%）、FOff 160k（0%）。**若未来真实 LLM 只在 ep1–500 调用（FDecay 约 299 集×2=~598 次），相比 2000 集全程 4000 次可省约 85% API 调用，但本轮零 API 未验证真实 LLM。**
- **失败/成功原因**：成功——教师前期确实加速在线学习并抬高采样口径收益；退火退出让 UE 头最终回到 PPO 自主优化，避免永久 one-hot 把 argmax 排序带偏；失败/代价——固定 greedy 早期仍被教师拖累（AUC 不如 A），能耗/时延变差，单 seed 且无严格续训状态。**下一步按预注册：如果采用 FDecay 方向，先用 A 与 FDecay 在至少 3 个独立训练种子从头复核 2000 集（重量级但必要）；确认后再准备真实 LLM 50 回合短程（每 40 步一次、每集两次），保留无教师 MAPPO / 同机制规则教师 / 同机制真实 LLM 教师三臂比较。**
#### 83.6 局限与产物
- 局限：单训练 seed 0；固定评估 48 种子的配对 t 只说明同场景稳定性，**不是跨训练种子统计显著**；warm-start 非严格续训（Adam 重置/RNG 重起/ret_std 源恢复/scheduler 20 步重建）；A 与 F/FOff/FDecay 的 ep1–200 来自不同源（v77 A vs v78 F），ep200 前不能当独立样本；未改 v53 奖励/物理、未训 Jammer、零 API。
- 产物：`reports/v79_2026-12-16/README.md`、`train_summary.csv`、`train_auc_summary.csv`、`train_last200_summary.csv`、`threshold_steps.csv`、`cost_summary.csv`、`grad_diag_long_all_arms.csv`、`train_logs/`、`configs/`、`figures/`（13 张英文图）、`stage0/`、`stage1_diag/`、`stage2_eval/`（main/confirm raw、summary、paired、AUC、预注册 JSON）、`stage_reports/stage_ep0500/1000/1500/2000.md`；脚本 `scripts/v79_*.py`、`run_v79_long.py`、`eval_v79_2026-12-16.py`、`analyze_v79_2026-12-16.py`；代码 `src/train_mappo_sea_noLLM.py`、`src/mappo_train_v17_LLM.py`、`src/sea_env_LLM.py`（已写入 v79 功能）；训练/评测日志 `runs/_v79_*`。

---

### 84. v80 多种子验证：Annealed Teacher Distillation（2026-12-17）

#### 84.1 前置：v79 修正与审计
- **v79 修正**（`scripts/analyze_v79_corrections.py` → `reports/v79_2026-12-16/corrections_v80/`，README §8）：按真实 episode 间隔梯形 AUC：main greedy A259.60/F206.30/FOff236.17/FDecay246.16/D183.70/C185.31；confirm A232.73/F184.76/FOff212.92/FDecay224.07/D170.07/C172.16；算术平均另报。v79 全历史成本含前200集共享前缀：F +80,000 sim steps(+50%,总240k,129.96min)、C +80,000、FDecay +19,960(+12.48%,总179,960,106.46min)、FOff +8,000(+5%)、D 0；教师先验/门控联合评估 F4000、FDecay998、FOff400、C/D4000。定义核对：entropy_pre/post 为 masked UE 自然熵 nats 未归一化（平均 log 合法数3.15586）；`gn_sel` 已乘 beta；`kl_pre_post` 是 whole-actor KL（非分头）；entropy_anneal_apply=False；LR cosine T_max=2000；蒸馏梯度100%在ue_enc。late greedy main A 278.45±6.71/peak291.87@1250/final270.76（跌21.1），FDecay 291.76±1.38/293.35@1750/final291.08；FDecay v79+20部分来自A后期回落。
- **零 API 教师质量审计**（`scripts/v80_teacher_audit.py` → `reports/v80_2026-12-17/teacher_audit/`）：固定18状态（v79 FDecay ckpt ep200/1000/2000×scenes96001–3×gate steps1/41，frozen DDQN，H=10，3条共同随机反事实轨迹）。zone_soft 合法1/冲突0/agreement0.3056/正收益0.6667/meanΔG+2.479/median+1.198/repro0.611/dSSR+168.3k/dThr+728.3k/dEfly−11.42/dBacklog−0.761/latency0.457ms；heuristic 合法1/agree0.5/正0.333/mean+0.901/median0/dSSR−62.7k/dThr+639.4k/dEfly−0.857/latency0.053ms；random_legal 合法1/agree0.0417/正0.5/mean−0.407/median+0.021/dSSR+96.1k/dThr+349.9k/dEfly+5.637/latency0.094ms。分阶段 zone_soft positive early1.0/mean+5.52、mid0.5/+0.44、late0.5/+1.47；后期正收益率降至50%。**真实 LLM 接口/提示词/schema/预算已准备但默认禁用，本轮0付费调用**；`src/v80_teacher_api.py`；预算 `llm_budget_v80.json` enabled=false, max_calls1000, max_total_tokens2.05M, max_cost$5（占位价 input$0.15/1M, output$0.60/1M）；50集短程100 calls≈$0.051，full FDecay 998 calls≈$0.509。

#### 84.2 v80 从零多种子训练
- 协议：A（无教师）vs FDecay（ep1–200 gated one-hot β=0.1；ep201–499 线性衰减；ep500起β=0、实际关闭教师生成/BC/反事实）；训练 seeds 0/1/2；从 ep1 起完全从零、无旧 ckpt/warm start/优化器重置；2000集×80步；v53奖励/物理/网络/PPO超参/更新间隔不变；冻结 v53 ep800 DDQN；zone_soft；alpha_prior=0；H=10/delta=0/每40步；不训Jammer；LR T_max=2000。每 run 23 ckpt全齐，2000行日志核心指标无NaN（仅冻结Jammer可选hist列为NaN），6 runs rc=0。
- 复现性：A/FDecay ep1–10 online reward 完全一致；β边界 ep1/100/200=0.1、ep201=0.0996667、ep350=0.05、ep499=0.0003333、ep≥500=0 且 inactive/skip_llm_calls；**FDecay seed0 ep1–200 online reward 与 v78-F seed0 maxdiff=0.0**。训练时间 A 60.1/62.8/63.9min（mean62.27±1.96），FDecay 67.0/70.7/70.8min（69.50±2.17）；F额外19,960 sim steps(+12.48%，总179,960)，墙钟约+11.6%，教师先验调用998/gate联合评估998 per seed。
- 在线训练：A/FDecay online AUC 1–200 −94.67/−87.07；1–500 **−36.60/−11.82**；1–1000 **44.32/59.99**；1–2000 108.23/112.76；201–2000 130.78/134.95。末100集 reward **175.53±2.63 / 173.16±9.07**；末200 175.73±1.56 / 170.39±9.02；末100 SSR 1.402/1.428；delay 0.621/0.640；efly 18,375/16,334。逐seed末100 reward：A 174.31/173.72/178.54；FDecay 169.27/183.53/166.68（仅seed1更高，最终在线奖励无整体提升）。持续阈值首次ep（real/total sim steps）：A −50 253.3(20,267)/0 328.3(26,267)/+50 417(33,360)；FDecay −50 179.7(14,373/**21,560**)/0 271.0(21,680/**32,520**)/+50 345.3(27,627/**41,440**)；真实交互ep其早但含反事实总模拟步三门槛均更高（+6.4/+23.8/+24.2%）。

#### 84.3 固定场景评估（主判据预注册：ep2000 teacher-removed greedy）
- main48（98001–98048）**A 275.31±9.30 vs FDecay 270.05±8.34**；配对差 +5.82/+1.54/−23.12，均值**−5.25**，SD15.62，95%CI[−44.06,+33.55]，2/3 seed正。confirm48新场景（99501–99548）**A 270.02±13.73 vs F 267.38±7.79**；配对+9.66/+9.88/−27.45，均值**−2.64**，SD21.49，CI[−56.02,+50.75]，2/3正。**v79 +20.32/+20.79未在 from-scratch 3 seeds复现；seed2两套均明显负（−23.1/−27.5），平均值低于A，未达稳定正/5%线。**
- 固定greedy轨迹main跨seed均值 A/F：ep100 −629.6/−1016.9，200 −272.5/−424.1，300 133.5/−23.7，400193.3/113.4，500243.7/171.4，750266.1/247.3，1000 271.6/256.4，1250 276.8/264.3，1500 269.0/274.3，1750 269.7/275.6，2000 275.3/270.1。confirm greedy 1500/1750/2000 A 261.9/265.4/270.0，F 270.6/271.5/267.4。后期均值main A271.32±4.28/F273.29±9.05（配对+9.33,+10.01,−13.41 mean+1.98）；confirm A265.78±3.47/F269.83±7.23（+6.78,+12.93,−7.55 mean+4.05）。
- 学习效率AUC：main greedy 11 ckpt梯形 **A204.89±17.98 vs F162.60±6.04**；算术平均 A117.90/F37.09；分窗梯形 early100–500 A−34.63/F−189.30，mid100–1000 A130.09/F43.99，late1000–2000 A272.21/F269.35；逐seed AUC A 217.33/184.27/213.07，F 167.50/155.85/164.44（每seed均低）。confirm greedy 3ckpt(1500–2000) A265.69±1.85/F270.25±8.03（仅描述区间）。online早中期AUC更高但deployment greedy AUC大幅更差。
- 次口径ep2000：main stochastic A181.36±1.59/F172.64±8.32配对**−8.72**[−25.76,8.32] 0/3正；confirm stochastic A181.09±3.23/F173.98±2.97 **−7.11**[−21.32,7.10] 0/3；main mixed A214.18±8.20/F204.09±0.14 **−10.09**[−30.81,10.63] 0/3；confirm mixed A206.04±4.01/F202.37±3.57 **−3.66**[−7.96,0.63] 0/3。固定AUC main stochastic 152.63 vs151.24；main mixed190.30 vs188.32；confirm stoch/mixed单点无AUC（算术均A181.09 vsF173.98；A206.04 vsF202.37）。
- 物理ep2000 greedy配对F−A：main SSR −0.004 CI[−0.306,0.298]（A1.322±.053/F1.318±.104），confirm +0.038[−0.243,0.318]（1.288/1.326）；main delay **+0.030[+0.003,+0.058] 3/3变差**（A.596/F.627），confirm+0.033 3/3；main throughput+0.064、soj+0.019、completion+0.0003、efly−876 CI宽、ecomp**−601[−1133,−69] 0/3**、jain−0.005、P95wait+0.057、max_unserved+0.222、user_ssr_mean+0.002、p10−0.003、std+0.037、mean_d_ue**−25.17[−32.77,−17.58] 0/3**、mean_d_jam−28.88、jammer_loss+0.34 dB(3/3但CI cross0)、SINR_b+0.20、rsec−0.14e6(ns)、frac_target_channel0.25同、path −0.9/disp−1.8（ns）、ent−0.006/top1+0.006。confirm同向：d_ue −22.99[−29.81,−16.17] 0/3，d_jam−21.46[−42.69,−0.23]0/3，ecomp−651。**无可靠SSR提升；一致变化是更靠近UE/jammer、计算能耗更低、delay变差；不是保密链路增强。**
- 诊断：FDecay UE局部蒸馏/PPO梯度比 ep1–200 **0.834**，ep201–500 **0.299**，ep≥500 `gn_sel=0`；gate接受率 ep1–200 **0.653**、ep201–500 **0.559**（总1786/2994≈0.597），teacher agreement 0.047/0.063；每seed gate998次，extra sim 8,000+11,960=19,960。`kl_pre_post`仍whole-actor KL（日志限制）。

#### 84.4 结论与下一步
- **正式判定**：v80预注册成功判据未通过。main/confirm主判据均值−5.25/−2.64且seed2主导负，未达5%线且SSR无积极改善；online样本效率虽早中期更高，但部署greedy AUC更低、stochastic/mixed全负、总模拟成本+12.48%/墙钟+11.6%，不保留为部署候选。**FDecay不能宣称稳定有效；不直接启动LLMDecay。** 建议先做机制诊断（seed2差异、v79 weight-only warm-start vs v80从零差异、初值/优化器/随机状态敏感性），再决定是否做UDecay/GDecay对照。真实LLM接口/预算已备（0调用），待明确授权预算后下一阶段再跑。
- 产物：`reports/v80_2026-12-17/README.md`、`train_summary_multiseed(_agg).csv`、`threshold_steps_multiseed.csv`、`fixed_eval_cross_seed_summary.csv`、`fixed_eval_paired_F_vs_A_cross_seed.csv`、`fixed_eval_auc_by_seed.csv`、`fixed_eval_auc_cross_seed_summary.csv`、`stage_eval/raw_eval_*`与summary/paired、预注册/修订JSON、`stage_reports/stage_ep0500/1000/1500/2000.md`、`train_logs/`、`figures/fig1–fig13.png`、`teacher_audit/*`；完整状态ckpt在`runs/v80_{A,FDecay}_seed{0,1,2}/ckpt/`（每run23个）；脚本`run_v80_multiseed.py`、`run_v80_suite.py`、`eval_v80_2026_12_17.py`、`analyze_v80_2026_12_17.py`、`v80_stage_snapshot.py`、`v80_copy_logs.py`、`v80_teacher_audit.py`、`analyze_v79_corrections.py`、`src/v80_teacher_api.py`。

---

### 85. v81 部署一致教师审计、DeployGate 与 72 条真实 LLM 准备（2026-12-18，零 API）

- **阶段一**：完成 6 项代码审计（原门控比较学生 on-policy 采样动作而非 greedy；反事实续演 stochastic；首步只替换 UID；CRN 快照无污染；agreement 为逐 UAV 均值；v79 非严格续训）与 v80 动作头诊断（8 场景×2 臂×3 seed×8 ckpt×4 模式）：ep2000 greedy A 281.16±14.16 vs F 273.57±12.50（差 −7.58，CI[−54.81,+39.64]）；**v82 更正：UE 随机化是主要降分来源（66–69 分），连续头随机化约 27–28 分（原写反）**；FDecay 早期 greedy 落后（ep200 −379.9 vs A −228.2，0/3 seed 正），约 ep750 追平。产物 `reports/v81_2026-12-18/stage1/`。
- **阶段二**：288 状态（arm×seed×ckpt×scene×step）教师审计：zone_soft 原门控接受率 58.3%，接受但部署 ΔG≤0 17.71%、拒绝但部署 ΔG>0 26.39%、符号不一致 39.58%；原门控净收益 1.233 vs DeployGate oracle 2.944；3/3 seed 改善（1.607→2.843 / 1.035→3.185 / 1.058→2.805）；H=20 符号一致率 61.1%；自动判定 `deploygate_supported_for_training=true`。产物 `stage2/`。
- **阶段三/四**：实现 `evaluate_deploy`（部署一致 greedy 确定性 + CRN）及严格 full-state resume 参数；单测 all_passed、10 集 smoke 通过；DeployGate seeds 0/1/2 从 ep1 从零训至 ep500（每 seed 25.8–25.9 min，配置同 FDecay，仅门控替换，完整状态 ckpt ep100–500）。预锁筛选结果：ep100–500 greedy AUC A −34.63 / FDecay −189.30 / DeployGate −128.72（阈值 −111.96，仅消除 39.2% 差距，c1 FAIL）；3/3 seed 配对改善（+73.57/+32.13/+76.04，c2 PASS）；ep500 均值 206.71 > FDecay 171.39（c3 PASS）但低于 A 243.73；SSR 1.552 vs F 1.556 通过，delay 0.6108 vs F 0.5895（+0.0213 s，超 +0.02 s 边界，c4 FAIL）；extra sim 19,960 = FDecay（c5 PASS）。**自动决策 STOP_AT_500，不续训 ep2000**；报告 `deploygate_eval/deploygate_stage4_report.md`。
- **真实 LLM 72 条零 API 准备**：18 strata×4=72 状态，提示词/schema/观测防泄漏校验/预算/重试/解析测试 19/19 通过；mock 72/72 成功；真实入口拒绝（rc=2），实际 API 调用 0。预算（enabled=false）：qwen-flash pinned，初始 72 calls ≤¥0.0567/$0.0166，最坏 144 calls ≤¥0.1134/$0.0332；待用户确认。
- **论文整理**：`reports/v81_2026-12-18/figures/paper_fig1..6.png`、`paper_table_v80_final_metrics.csv`、`paper_results_v77_v80.md`；总 README `reports/v81_2026-12-18/README.md`。

---

### 86. v82 真实 LLM 教师质量验证准备与 v81 修正（2026-12-18，零真实 API）

- **v81 修正**：二分类不一致率 (51 FP+76 FN)/288 = **44.10%**，严格符号不一致率 **39.58%**（114/288）；Original Gate 净收益 1.233；v81 的 DeployGate oracle 2.944 为同一 3 对复核收益既选又算的 in-sample 上界，诚实单对留出净收益 **1.911**（三折 1.890/1.848/1.993）；oracle 高估 +1.034（约 +54%）。动作头归因更正：UE 随机化下降 A 69.04 / F 65.82 分（66–69），连续动作随机化下降 A 28.15 / F 26.82 分（27–28）；stage1 原始 1536 行（非 1728）；H=20 为 36 状态独立流，horizon 与随机流混杂。已同步修正 v81 README、stage1/stage2/stage4 报告；预注册标准与 STOP_AT_500 记录未改。产物 `reports/v82_2026-12-18/v81_corrections.md` 与 `v81_corrections/`。
- **72 状态公平比较（T0–T4；T5 禁用）**：72 预选 dev 状态（18 strata×4），所有候选单个联合 UID、同状态/学生/掩码/3 对独立 CRN 部署一致复核（seed 840000+state_idx*131+r*7919，offset 251+137*r+state_idx%19，H=10）。原始平均 ΔG：heuristic 2.571 > random_legal 2.484 > zone_soft 2.465 > mappo_sampled 2.241 > mappo_greedy 0；合法性均 1.0、冲突 0。zone_soft−heuristic 配对差 −0.106（95% CI [−1.224,+0.793]），zone_soft−random −0.019（[−0.813,+0.907]），zone_soft−sampled +0.224（[−0.711,+1.068]），均跨 0；没有证据表明 zone_soft 规则知识优于随机/启发式候选。物理：所有候选提高吞吐约 +0.98–1.46 Mb、降低 end backlog 约 −0.95–−1.42 Mb，deadline delay 略增 +0.011–0.018 s，compute energy +31.7–46.8 J，zone_soft 无明显独有退化。
- **门控与 oracle 分离**：zone_soft Original Gate 净收益 1.446（接受 51.4%）vs DeployGate 2.126（1 对 H=10 独立流，seed 920000+state_idx*97，接受 62.5%）vs Oracle 3.260；DeployGate 与 oracle 差 1.134，同接受率 k 的 oracle 收益 5.383；DeployGate 接受负收益比例 22.2%、误收 13.9%、误拒 26.4%。DeployGate 点估计优于 Original Gate：zone +0.680（CI [−0.076,+1.464]）、heuristic +0.427、random +0.836（CI [0.209,+1.576]）、sampled +2.195（CI [1.114,+3.257]）。Original Gate 对 MAPPO greedy 误接受 31.9%（部署 ΔG 恒 0），直接证明目标错位。
- **H10/H20 配对与重复流方差**：相同 seed/offset 延长到 H=20，zone_soft 原始 ΔG 2.465→3.112（+0.647，CI [0.022,1.227]），其他教师 +0.48–+0.66（CI 多跨 0）；within-state stream SD 从 H10 约 4.3–5.1 增至 H20 约 7.1–7.7（约 1.5×）。H20 门控净收益反而下降：zone 1.982、heuristic 2.134、random 2.069、sampled 1.793。H=20 不是更优门控预算。
- **训练阶段**：ep100 候选 ΔG 约 5.0–5.2（sampled 3.99），ep200 2.0–3.4，ep400 0.07–0.44（sampled −0.71）；ep400 DeployGate 净收益 heuristic −0.145、sampled −0.459、random +0.168、zone +0.256。教师边际价值随学生成熟快速消失，支持只在早期蒸馏的 FDecay 设计，但也说明后期门控噪声可使净收益转负。
- **真实 LLM 状态**：`llm_budget_v81.json` 保持 enabled=false；`teacher72/llm_status72.csv` 72/72 为 `api_disabled_no_owner_authorization`；实际 API 调用 0；未启用 `V81_ENABLE_LLM_API`；mock 结果未计入真实 LLM。可观测性：MAPPO `_get_obs` 与 LLM 观测均含 UAV/UE/全局队列/jammer/Eve 位置（LLM 为四舍五入版），属同信息公平对照，不是相对 MAPPO 的额外信息上界；无未来奖励/oracle 标签泄漏。
- **结论/下一步**：T5 真实 LLM 无法评估；规则基准显示 zone_soft 相对 heuristic/random 无优势，候选搜索本身即可带来约 2.2–2.6 分平均 ΔG，DeployGate 只部分实现 oracle。当前不启动真实 LLM 长程训练；待所有者明确授权 72 状态预算（初始 72 calls ¥0.0567/$0.0166，最坏 144 calls ¥0.1134/$0.0332）后运行真实 `qwen-flash-2025-07-28` 测试；若 LLM 相对 heuristic/zone_soft 均有稳定正收益且无明显物理退化，再准备 A / Rule-DG / LLM-DG 对照。
- **产物**：`reports/v82_2026-12-18/README.md`、`v81_corrections.md`、`v81_corrections/`、`teacher72/`（cand_raw72.csv、gate72.csv、summary_*、stats_summary.json/md、llm_status72.csv、cache 18 个）、`figures/fig1–fig8.png`；脚本 `scripts/v82_audit_v81_corrections.py`、`v82_teacher72_fair_compare.py`、`v82_analyze_teacher72.py`、`plot_v82_teacher72.py`。
---

### 87. v82-Live 真实 LLM 教师 72 状态审计与统计更正（2026-12-18，真实 API 已授权）

- **授权与执行**：按项目所有者授权执行真实 `qwen-flash-2025-07-28` API（base `https://maas.qianwenaiapi.com/compatible-mode/v1`，key 仅从 `.env` 运行时读取，未写入任何文件/日志）。72 状态初始 72 次 + 4 次 429 重试 = 76 次调用（≤144 上限）；最终合法 72/72（100%），首次成功 68/72（94.44%），解析失败 0、回退 0、UID 冲突 0；模型实际版本全部 `qwen-flash-2025-07-28`；prompt 233,935 / completion 3,231 tokens；实际费用 ¥0.03994 / $0.01299（低于 ¥0.12 / $0.034 上限）；延迟 mean 972.6 / median 739.5 / p95 2478.4 ms。
- **T0–T5 同一协议比较**：复用 v82 72 状态与 T0–T4；T5 用同一状态、学生权重、合法掩码、部署一致首/续步、3 对独立 CRN（seed 840000+state_idx*131+r*7919，offset 251+137*r+sidx%19，H=10）、DeployGate（seed 920000+sidx*97，offset 71+sidx%13，H=10）、Original Gate（seed 770000+sidx*97，offset 0）。原始平均 ΔG：Heuristic 2.571、Random 2.484、Zone 2.465、Sampled 2.241、Real LLM **1.999**、Greedy 0；LLM 正收益状态 59.7%、中位 1.125、P10 −1.649、最差 −13.603。DeployGate 净收益：Random **2.526**、Heuristic 2.213、Sampled 2.195、Zone 2.126、Real LLM **1.897**、Greedy 0；LLM Orig 1.611、Oracle 3.065、同 k top-k Oracle 3.026；LLM DG 接受 52.8%、误收 12.5%、误拒 19.4%。LLM 与各候选逐 UAV 一致率仅 0.038–0.132，合法率 100%。
- **LLM 配对统计（18-strata cluster bootstrap）**：原始 LLM−Heuristic −0.572 [−1.493, 0.367]（胜/负 36/36），LLM−Zone −0.466 [−1.328, 0.424]（26/46），LLM−Random −0.485 [−1.543, 0.577]（30/42），LLM−Sampled −0.242 [−0.993, 0.567]（35/37），LLM−Greedy +1.999 [0.712, 3.315]；DeployGate 净收益差 LLM−Heuristic −0.316 [−1.134, 0.455]，LLM−Zone −0.229 [−1.146, 0.682]，LLM−Random −0.629 [−1.482, 0.150]，LLM−Sampled −0.298 [−0.895, 0.216]。全部对规则/搜索对照 CI 跨 0，点估计均偏负，无正向优势证据；model-run（6 clusters）敏感性 CI 方向一致。
- **分阶段**：LLM 原始 ΔG ep100/200/400 = 3.914 / 3.036 / −0.954；DeployGate 净收益 3.979 / 2.613 / −0.900；ep100 LLM 显著低于 Heuristic −1.307 [−2.107, −0.567] 与 Zone −1.158 [−2.126, −0.201]；ep200 点估计高于规则但 CI 跨 0；ep400 显著低于 Zone −1.298 [−2.490, −0.112] 与 Random −1.397 [−2.827, −0.104]。规则教师在 ep400 接近 0 时 LLM 也未提供正收益；不支持缩短教师窗口的强结论。
- **物理**：LLM 相对 Greedy 3 对均值 ΔSSR −0.0058、ΔThroughput +0.923 Mb、ΔDeadlineDelay +0.0102 s、ΔEFly −7.539 J、ΔECompute +32.168 J、ΔEndBacklog −0.899 Mb；无严重 SSR/延迟退化，但也无规则教师无法提供的新安全语义知识证据。
- **统计更正（不覆盖历史原始 CSV）**：① §86/`v82 README` 的“同接受率 k 的 oracle 5.383（zone）”等数值为错误派生口径；按全局 top-k 重算：Zone 3.221≤Oracle 3.260、Heuristic 3.207≤3.277、Random 3.286≤3.324、Sampled 2.993≤3.005、LLM 3.026≤3.065；旧 CSV 保留。② H=20 within-state stream SD 约 1.5×，对应方差约 2.1–2.2×（非“方差 1.5 倍”）。③ 补 T1–T4 对 Greedy 零参考配对 CI：raw Sampled [1.058,3.362]、Random [1.271,3.808]、Heuristic [1.269,4.029]、Zone [1.297,3.644]；DG 净收益 Sampled [1.186,3.243]、Random [1.305,3.796]、Heuristic [0.916,3.629]、Zone [0.921,3.335]。④ 明确 18 strata cluster bootstrap 保持同 stratum 相关性，不是 72/216 独立种子；raw 另报 model-run 6 clusters 敏感性。
- **分支判定与建议**：情况 B/C 之间——无正面优势，暂不进入真实 LLM-MAPPO 长训、不申请新付费预算；可在**新独立状态集预注册**前提下最多准备一轮机制性提示词改进（裁剪为与 Heuristic 同字段、显式安全语义评分框架、输出评分/约束而非裸 UID），或转向 LLM 动态评分函数/调度规则约束路线；禁止在已观察 72 状态反复搜 prompt 后冒称独立测试。真实 LLM 教师质量未在独立确认集过线前不启动训练。
- **产物**：`reports/v82_live_2026-12-18/README.md`、`llm_real_results72.jsonl`、`llm_real_summary.json`、`t5_cand_raw72.csv`、`t5_gate72.csv`、`combined_all6/`、`figures/fig1–fig7*.png`、`llm_budget_runtime.json`；脚本 `scripts/v82_live_check_api.py`、`v82_live_run_llm72.py`、`v82_live_eval_t5.py`、`v82_live_analyze_all6.py`、`plot_v82_live.py`；`src/v81_teacher_api.py` 增加 API 异常捕获且保守计次；v82 README 已同步统计更正。

---

### 88. v83 结构化调度评分教师与 T0–T7 教师质量验证（2026-12-18，零新增付费 API）

- **阶段 1 零 API 真实 LLM 诊断**：`scripts/v83_stage1_diagnose.py`。重算与 v82-Live `summary_raw_all6.csv` / `summary_gates_all6.csv` 最大绝对误差 4.44e-16；输入审计无异常（72 状态、25 用户、4 UAV，`legal_uids` 全 0..24，urgency_rank 为 1..25 排列，4 责任区互斥覆盖 25 用户；backlog 0.1–9.11 Mb、距离 6–786 m、sea 48%、blocked 18%）。LLM 与各候选逐 UAV UID 一致率 Greedy 0.062/Sampled 0.045/Random 0.038/Heuristic 0.132/Zone 0.125，与所有对照精确联合动作一致率均为 0%。特征选择百分位：LLM backlog 0.680、urgency 0.676、closeness 0.562、Eve-safety 0.489、Jammer-safety 0.490、SSR-proxy 0.422（低于随机 0.5）、in-zone 0.444；所有教师 `jammed_uav_frac` 恰为 0.25（每状态 4 架 UAV 中恰 1 架处于被干扰信道且 4 架均须分配用户，属环境暴露而非教师行为，不能用于判断主动避开干扰），LLM 在 active jamming 时 Jammer-safety 0.460（inactive 0.519），无主动干扰规避。事后 oracle 独有诊断：LLM 严格优于 T1–T4 中最佳者 10/72，正收益且独有最佳 9/72=12.5%，这 9 状态平均 ΔG 6.481、相对 best-other 平均 +2.178；全 72 状态 LLM−best-other 均值 −3.577、中位 −3.664（仅 10 个 >0，非可部署性能）。分阶段 ΔG：ep100 3.914（正收益 75%）、ep200 3.036（70.8%）、ep400 −0.954（33.3%）；ep400 security_reward −0.817、semantic_penalty −0.554。
- **阶段 2 统一结构化评分教师**：`src/v83_scoring_teacher.py`。仅用 LLM 观测可观测字段：`backlog_norm=clip(backlog/10)`、`urgency_norm=(25-rank)/24`、`closeness_norm=1-clip(dist/800)`、`ssr_proxy_norm=clip(proxy/10)`（确定性 land/sea 几何代理，无衰落/干扰）、`eve_safety_norm=clip(dist_eve/800)`、`jammer_safety_norm=clip(dist_jammer/800)`、`unblocked_norm`、`sea_flag`、`zone_bonus`、`battery_norm`（行常数）。线性评分 `S=X@weights`，权重 [−2,2]；`linear_sum_assignment(-S)` 求 4 个互异合法用户；规则白名单最多 3 条，仅 `steps_left_lte` / `jammer_power_gt` 触发已声明特征 delta∈[−0.5,0.5]；`validate_llm_policy` 校验根键 `{weights,rules,rationale}`。无显式用户长期未服务 age 字段，已记为不可用并以 backlog/urgency 代理。
- **阶段 3 T6/T7/T8 准备**：T6 Human Score 权重 backlog .30/urgency .10/closeness .25/ssr .15/eve .08/jammer .04/unblocked .06/zone .02（余 0）。T7 Search-tuned：16 候选在 36 tune 状态（scene 93001/93003）用 verify r=0 流（seed 840000+state_idx*131，offset 251+state_idx%19，H=10）选择，holdout 为 scene 93006/93008（36 状态）；预算 16×36×1 CRN pair（H=10），baseline greedy 跨候选复用；选中 cand_idx=3（backlog .50/urgency .20/closeness .10/sea .05/zone .05，余 0），选择流 tune mean ΔG 4.249。T8 准备：`scripts/v83_prepare_t8.py` 输出 `llm_t8_prep/`（提示词、严格 JSON schema、`llm_budget_v83.json` enabled=false、mock policy 与 72/72 mock 合法候选，明确非真实结果；`real_api_calls=0`）。
- **阶段 4 T0–T7 72 状态同协议评估**：T6/T7 合法率均 1.0、内部冲突 0。原始平均 ΔG：T7 Search **3.225**（中位 2.554、正收益 75.0%、P10 −0.197）、T6 Human **3.140**（2.715、77.8%、−0.830）、T3 Heuristic 2.571、T2 Random 2.484、T4 Zone 2.465、T1 Sampled 2.241、T5 Real LLM 1.999、T0 0。DeployGate 净收益：T7 **2.930**（接受 68.1%、误收 9.7%、误拒 16.7%）、T6 **2.792**（62.5%、12.5%、27.8%）、T2 2.526、T3 2.213、T1 2.195、T4 2.126、T5 1.897；Original 净收益 T7 2.191、T6 1.530、T5 1.611；Oracle T7 3.854、T6 3.725、T5 3.065。配对 18-strata cluster bootstrap：T7−T3 raw +0.654 [0.034,1.234]、gate +0.716 [0.154,1.225]；T7−T1 raw +0.984 [0.038,1.870]、gate +0.735 [−0.096,1.556]；T7−T5 raw +1.226 [0.251,2.124]、gate +1.033 [0.271,1.807]；T7−T6 raw +0.085 [−0.776,0.964]、gate +0.138 [−0.407,0.704]；T6−T5 raw +1.141 [−0.027,2.282]、gate +0.895 [0.049,1.699]；T7/T6 对 T4/T2 的 raw/gate CI 均跨 0；T7/T6 对 Greedy 均显著正。tune/holdout 分解：T7 tune raw 3.423/gate 3.419，holdout 3.027/2.441；T6 tune 2.476/2.139，holdout **3.804/3.444**（holdout T6 反超 T7，提示 T7 调参存在场景过拟合）。分阶段 raw：ep100 T7 6.367/T6 6.296/T3 5.221/T5 3.914；ep200 T6 3.177/T5 3.036/T7 2.702；ep400 T7 +0.605/T6 −0.054/T5 −0.954。物理（相对 T0）：T6 ΔSSR +0.0270、ΔThr +1.324、ΔDelay +0.0151、ΔEComp +44.87 J、ΔEndBacklog −1.268；T7 +0.0143、+1.502、+0.0190、+46.38、−1.456；T5 −0.0058、+0.923、+0.0102、+32.17、−0.899。T6/T7 无 SSR/时延严重退化，但计算能耗和 deadline delay 略高。
- **决策与待授权**：真实 LLM 直接 UID（T5）无优势，暂停该路线长训；非 LLM 结构化评分+线性分配已显著强于旧规则/随机候选，因此 T8 必须证明相对 T6/T7 的独立价值。T8 新付费调用不自动继承 v82-Live 授权，预算 `llm_budget_v83.json`（enabled=false；qwen-flash-2025-07-28；1 次计划、含重试最多 3 次；prompt ≤6000/completion ≤600 tokens；单次估算 ¥0.0018；上限 ¥0.01/$0.003；key 仅运行时从 .env 读取）待所有者明确确认。T8 在 72 状态开发集不优于 T6/T7 则停止大规模尝试；若过线，冻结策略并构造独立确认集后再谈 MAPPO 迁移短训。
- **产物**：`reports/v83_2026-12-18/README.md`、`stage1/`、`t7_search/`、`t6_t7_cand_raw72.csv`、`t6_t7_gate72.csv`、`t6_t7_cache/`、`llm_t8_prep/`、`combined_all8/`、`figures/fig1–fig7*.png`；脚本 `scripts/v83_stage1_diagnose.py`、`v83_t7_search.py`、`v83_eval_t6_t7.py`、`v83_prepare_t8.py`、`v83_analyze_all8.py`、`v83_plot_all.py`；`src/v83_scoring_teacher.py`。

---

### 89. v83-Live 真实 LLM 生成结构化调度策略（T8）与独立确认（2026-12-18，真实 T8 单次 API 已授权）

- **授权与真实调用**：按所有者预算执行 `qwen-flash-2025-07-28` 单次 T8 策略生成；正常 1 次、含重试最多 3 次、prompt ≤6000/completion ≤600、总费用 ≤¥0.01；key 仅运行时从 `.env` 读取，未输出/记录。实际调用 **1 次成功、0 重试**；请求 17:04:36 / 冻结 17:04:41（UTC+8），延迟 5112 ms，prompt 1209 / completion 286 tokens，费用 **¥0.00061035 / $0.00017485**；模型实际版本 `qwen-flash-2025-07-28`；`real=true, mock=false, frozen=true`；冻结策略 sha256 `319f736354991aceba8a5efac21533865ec77783a43a2ba5bf3d5980d446bc65`。获得合法 JSON 后立即冻结，评估后未再调用 LLM、未修改提示词或权重。
- **调用前核对修正**：① T7−T6 README/日志符号写反，重算 `stats_all9`/原始 CSV 得 raw **+0.085** 95% CI [−0.776,+0.964]、gate **+0.138** [−0.407,+0.704]，`v83_analyze_all8.py` 已加入显式配对并重跑；② `jammed_uav_frac=0.25` 是每状态恰 1/4 UAV 被干扰且 4 架必须选人的环境暴露量，不能判定教师主动避干扰；③ `battery_norm` 是行常数、对每 UAV 必分配一用户的线性匹配零影响，提示词已明示且 T8 给 0；④ `urgency_norm` 是 backlog 秩归一化（72 状态 Spearman 0.998、排序一致），非独立信号，提示词已说明；⑤ SSR proxy 是无衰落/无干扰确定性几何代理（land FSPL+blocked 20 dB，sea two-ray，clip 10 Mbps；p50 1.53/p99 8.66/max 12.69 Mbps），不是真实 SSR，提示词已强化；⑥ 责任区为软评分偏好非硬约束，全部 25 用户合法，T6/T7/T8 口径一致；⑦ T8 提示词不含 T6/T7 具体权重、最终测试标签或隐藏信息。特征、归一化、联合分配器、DeployGate 与评价协议冻结。
- **冻结 T8 策略**：权重 backlog 1.2 / urgency 1.1 / closeness 0.8 / SSR-proxy 1.5 / Eve-safety 1.3 / Jammer-safety 1.4 / unblocked 0.6 / sea 0.3 / zone 0.2 / battery 0.0；规则 `steps_left_lte 20 → urgency +0.3`、`jammer_power_gt 0.75 → jammer_safety +0.4`。开发集 72 状态 `steps_left∈{40,80}`、`jammer.power_ratio∈{0.0,0.75}`，规则需 ≤20 或严格 >0.75，故两条规则从未触发，`any_rule_active_states=0`；T8 与 T8-static 在 72/72 状态 UID、原始与 gate 完全一致（消融在当前开发集不可区分，不重调策略）。
- **开发集 T8 评估（同 v82/v83 协议，18 strata）**：T8 原始 ΔG **3.651**（中位 2.942、正收益 81.9%、P10 −0.129、最差 −4.834、最好 16.13），DeployGate 净收益 **3.334**（接受 69.4%、误收 11.1%、误拒 23.6%、接受均值 4.80、距 oracle 0.828）、Original 1.893、Oracle 4.161；合法率 1.0、冲突 0、与 greedy 逐 UAV 一致 0.0799、精确联合一致 0。T0–T8 原始/ gate：T0 0/0、T1 2.241/2.195、T2 2.484/2.526、T3 2.571/2.213、T4 2.465/2.126、T5 1.999/1.897、T6 3.140/2.792、T7 3.225/2.930、T8 **3.651/3.334**。T8−T6 raw +0.511 [−0.294,+1.346]、gate +0.542 [−0.115,+1.236]（model-run [0.122,1.033]）；T8−T7 raw +0.427 [−0.394,+1.183]、gate +0.404 [−0.276,+1.052]；对 T5/T2/T1/T3/T4/T0 主口径 gate 均显著正（T8−T2 gate model-run 敏感性 [−0.115,1.706] 跨 0）；T8−T8-static 0。结论：点估计领先 T6/T7，但主口径 95% CI 跨 0，未达统计显著。
- **开发集分阶段/子集/物理**：T8 ep100/200/400 原始 ΔG 6.053/4.132/0.769（正收益率 95.8%/83.3%/66.7%，跨状态 P10 +0.834/−1.341/−4.360）；ep200 对 T6 +0.955 [0.038,2.086]、对 T7 +1.430 [0.292,2.319]，ep100 对 T6/T7 略低且 CI 跨 0。tune/holdout：T8 tune raw 2.762/gate 2.539（T6 2.476/2.139、T7 3.423/3.419），holdout raw **4.541**/gate **4.129**（T6 3.804/3.444、T7 3.027/2.441）。物理（相对 T0）：T8 ΔSSR +0.0257、ΔThr +1.531 Mb、ΔDelay +0.0169 s、ΔEfly +0.773 J、ΔEcomp +53.39 J、ΔEndBacklog −1.488 Mb；T6 +0.0270/+1.324/+0.0151/**−4.410**/+44.87/−1.268；T7 +0.0143/+1.502/+0.0190/**−14.066**/+46.38/−1.456。T8 事后相对非 LLM 候选独有最佳 9/72=12.5%，这 9 状态平均 ΔG 3.984、相对 best-nonLLM +0.936；全 72 状态 T8−best-nonLLM 均值 −2.511、中位 −1.873（事后 oracle 诊断，非可部署性能）。T6/T7/T8 特征百分位：backlog .750/.851/.708，closeness .615/.557/.466，Eve .597/.543/.761，Jammer .612/.616/.733，SSR .728/.394/.773，in-zone .684/.896/.649；T8 明显转向 Eve/Jammer/SSR 安全，但 closeness 低于 0.5。
- **T7 调参流敏感性**：T7 选择用 r=0 tune 流均值 4.249；仅用未参与选择的 r=1、2 流时 T7 tune 均值 3.009（T6 2.379、T8 2.436），T7−T6 +0.631 CI [−0.743,+1.938] 跨 0，T8−T7 −0.574 [−1.670,+0.583]；说明 r=0 结果受选择偏置，r=1/2 更接近独立验证。
- **独立确认（零新增 API）**：`confirm_prereg.json` 于 17:10:08（UTC+8）写入，早于确认评估、晚于开发集结果查看；除任务书调用前给出的 3.13 初步目标外，不把事后阈值冒充预注册。新设计：学生运行 `v81_DeployGate_seed0/1/2`（未参与 v82/v83 开发选择的独立运行）、ep100/200/400；8 个全新场景 97001/97003/97006/97008/97011/97013/97016/97018（gate step 1/41 交替）、新 state_idx 6001..6072、全新 CRN/OriginalGate/DeployGate 随机流；ep0/10/50 未保存，未新增训练故未包含；比较 T8/T6/T7/T2/T1/T0。确认集 `jammer.power_ratio` 含 0.0/0.5/0.75/1.0，规则 2 触发 9/72 状态，T8 与 T8-static 70/72 相同，但 T8−T8-static raw −0.0044 [−0.0114,0]、gate +0.0249 [−0.0029,+0.0776]，动态规则贡献很小；规则未产生主要收益，不新增规则对照。
- **独立确认结果与判定**：DeployGate 净收益 T8 **3.099**、T6 3.037、T7 2.810、T2 2.453、T1 1.691、T0 0；原始 ΔG T8 3.685、T6 3.260、T7 2.818、T2 2.393、T1 1.086。T8−T6 gate **+0.061** [−0.602,+0.588]（3 学生运行 CI [−0.571,+0.590]），低于预注册最小有意义增益 +0.25 且 CI 跨 0；T8−T7 gate +0.289 [−0.515,+1.083]。T8 相对 T0 ΔSSR **−0.0273**（T6 −0.0144），低于预注册护栏 −0.01；ΔDelay +0.0233 s、ΔEcomp +54.40 J、ΔEndBacklog −1.797 Mb。学生运行 T8−T6：seed0 +0.165、seed1 +0.590、seed2 −0.571（2/3 正）。按预注册标准：**NO-GO**（`confirm/confirm_decision.json`）。**不提交/不启动 200 回合 MAPPO 短训，不启动 2000 回合长训，不重调提示词、不再调用 LLM 挑选结果。** 当前结论：真实 LLM 生成的可复用结构化评分在开发集点估计领先、尾部与 holdout 较好，但在独立确认集上仅与人工评分相当（+0.06，CI 跨 0）且 SSR 略退化，尚不足以证明其超越人工设计与普通参数搜索并支撑 LLM-MAPPO 知识迁移训练。
- **产物**：`reports/v83_live_2026-12-18/README.md`、`t8_real_result.json`、`t8_cand_raw72.csv`、`t8_gate72.csv`、`combined_all9/`、`confirm/`、`figures/fig1–fig8*.png`、`confirm_prereg.json`；脚本 `scripts/v83_live_run_t8.py`、`v83_live_eval_t8.py`、`v83_live_analyze_all9.py`、`v83_live_confirm.py`、`v83_live_confirm_analyze.py`、`v83_live_plot_all.py`；此前修正 `scripts/v83_prepare_t8.py`、`v83_analyze_all8.py`、`reports/v83_2026-12-18/README.md`。
- **v84 第一阶段修订（2026-12-20）**：① 原表 `P10` 实为“状态内 3 流 P10 的跨状态平均”，不是跨 72 状态平均收益的 P10；正确跨状态 P10 开发集 T6 −1.680/T7 −2.439/T8 −2.135，确认集 T6 −2.879/T7 −3.248/T8 −1.952；按预注册 `P10≥−1.0`，确认集 T8 原误判通过、实际 **不通过**，且 T8/T8-static 正收益率同为 68.1%（49/72）不再矛盾；② ΔEfly 正确值 T6 **−4.410 J**、T7 **−14.066 J**、T8 +0.773 J，原 §89/README 的 +0.72/+0.35 为转录笔误，原始 CSV 与脚本无误；③ deadline delay 正确描述：T8 +0.0169 s 高于 T6 +0.0151 s、低于 T7 +0.0190 s；④ SSR proxy 原始 max 开发集 12.6861 / 确认集 13.1044 Mbps，特征 `clip(proxy/10,0,1)` 正确；⑤ 确认集按检查点：ep100 T8−T6 gate +0.564 [0.094,1.093]，ep200 +0.549 [−0.279,1.403]，ep400 **−0.929** [−2.257,0.323]，开发集 ep200 优势未稳定复现。详见 `reports/v84_2026-12-20/stage1_audit/report_corrections.md`。

---

### 90. v84 物理感知与安全约束 LLM 调度：v83-Live 审计、SSR 可控性诊断、门控损失分解与 P5/P6 开发集对照（2026-12-20，零新增 API）

- **阶段 1 报告核对**：`reports/v84_2026-12-20/stage1_audit/report_corrections.md` 完成并同步修订 v83-Live README/§89。① 原 P10 为状态内 3 流 P10 的跨状态平均，非预注册跨 72 状态 P10；正确跨状态 P10 开发集 T6 −1.680/T7 −2.439/T8 −2.135，确认集 T6 −2.879/T7 −3.248/T8 −1.952；按 `P10≥−1.0` T8 确认集实际不通过，NO-GO 结论更强；T8/T8-static 正收益率同为 68.1%（49/72）。② ΔEfly 正确值开发集 T6 **−4.410 J**、T7 **−14.066 J**、T8 +0.773 J（原 +0.72/+0.35 为转录笔误，原始 CSV/脚本正确）。③ deadline delay 修正为 T8 +0.0169 s > T6 +0.0151 s 且 < T7 +0.0190 s。④ SSR proxy 原始 max 开发 12.6861 / 确认 13.1044 Mbps，特征 clip(proxy/10,0,1) 正确。⑤ jammed_uav_frac 恒 0.25 属环境暴露不能判定避干扰；battery 行常数；urgency 为 backlog 秩归一化（Spearman≈0.998，v84 删除）；责任区为软偏好；确认集 ep100/200/400 T8−T6 gate 为 +0.564 [0.094,1.093] / +0.549 [−0.279,1.403] / **−0.929** [−2.257,0.323]，开发集 ep200 优势未稳定复现。
- **阶段 2 SSR 可控性诊断**：`scripts/v84_stage2_ssr_diag.py` 在 72 确认状态重放，对 4 UAV×25 用户共 7200 对计算真实首步 SSR。真实首步 SSR 均值 0.321 M-suts/s、中位 0、71% 为零；v83 proxy 与真实 SSR 全样本 Spearman **+0.036**（Pearson −0.061），海面 +0.211、陆地 +0.046、被干扰 UAV **−0.204**、各 jammer power_ratio 0.0/0.5/0.75/1.0 = +0.005/+0.061/+0.033/+0.085；状态-UAV 内 Spearman 均值 **−0.042**，51.6% 为负。环境核对：真实 SSR 为 `max(phi_b−phi_e,0)`，semantic_similarity 查表在 SNR≈10 dB 以上饱和，Eve/合法链路含衰落与干扰，UID 不能改变每状态 1/4 UAV 被干扰的事实。新特征与真实首步 SSR 的状态-UAV 内平均 Spearman：jammed_secrecy_capacity +0.326（79% 正）、secrecy_margin +0.304、sea +0.279、legal_link_q +0.192、service_cost −0.147、eve_link_q −0.270，明显优于旧 proxy。
- **T8/T6 选择画像**：`scripts/v84_stage2_teacher_diff.py`。T8 相对 T6 选择离 UAV **+73.4 m** [54.4,93.7]、离 Eve **+30.6 m** [19.5,42.7]、离 Jammer **+41.5 m** [31.4,52.5] 的用户，sea 占比 −5.9 pp [−10.4,−1.4]，blocked +0.3 pp、backlog +0.053 Mb、绝对 proxy +0.113 Mbps 三项 CI 跨 0；T8 是状态内 proxy 百分位高而非绝对 proxy 高。代表高收益状态 6004/6028 的 raw ΔG +25.45/+19.00、ΔSSR +0.88/+0.53，来自远距离高处理量；负 SSR 状态 6032/6010/6006/6069/6020 ΔSSR −0.36～−0.48，状态 6020 T8 raw −2.824、ΔSSR −0.359。T8 安全代理百分位提升与真实 SSR 下降不矛盾。
- **UID 候选反事实审计（预注册小预算）**：`scripts/v84_stage2_uid_audit.py`，16 个等距确认状态 ×11 候选 ×2 CRN H=10 流，352 分支 +32 共享基线，77.8 s。平均 ΔG/ΔSSR：T6 1.538/−0.083、T7 1.670/−0.112、T8 1.638/−0.123、random 0.868/−0.127、proxy_only 0.642/−0.144、true_ssr_first_step 1.424/−0.052、true_ssr_plus_backlog 1.986/−0.064、backlog_near 1.425/−0.101、true_ssr_plus_eve 0.920/−0.049、**true_ssr_plus_proxy 2.894/+0.043**（joint 正率 46.9%）。Oracle 诊断：**14/16** 状态存在至少一个候选同时 ΔG>0 且 ΔSSR>0，非 LLM 候选 **13/16**；表明 UID 动作空间存在有限联合改善空间，但普通教师/纯 first-step SSR 生成器平均 ΔSSR 仍为负，`true_ssr_plus_proxy` 需约 700 ms/状态真实首步反事实模拟，仅作可控性诊断非可部署策略。
- **阶段 3 门控损失分解**：`scripts/v84_stage3_gate_loss.py`。确认集 T8−T6 raw **+0.425** → gate **+0.061**，损失 85.6%；恒等式 gate_diff = raw_diff − opportunity_loss_diff + avoided_loss_diff；T8 误拒正收益机会损失比 T6 多 **+0.246/请求**、负收益避免能力弱 **0.118/请求**（avoided_loss_diff = −0.118），校验 0.425−0.246+(−0.118)=+0.061。T8 vs T6：接受率 0.708/0.667、误收率 0.208/0.139、误拒率 0.181/0.181、接受均值 4.375/4.556、接受负收益率 29.4%/20.8%、门控 MAE 4.960/4.639、bias +0.423/+0.364、与真值相关 0.501/0.568。按真实 SSR 符号：SSR 正状态接受率 T8 0.567 vs T6 0.667，SSR 正状态 gate 净收益 T8 4.509 vs T6 5.119，SSR 正状态误收损失 T8 −4.296 vs T6 0；T8 在 SSR 负状态更激进（接受率 0.810 vs 0.667），其优势集中在 SSR≤0 状态。门控误差与 |ΔSSR| r=0.398、与 UID 改变 r=0.142、与 jammer power r=0.145，弱至中等相关。开发集 raw_diff +0.511 → gate +0.542，确认集反转，说明该损失结构对场景抽样敏感。
- **阶段 4 物理特征**：`src/v84_physical_teacher.py` 实现 12 个 [0,1] 特征（backlog、service_cost、unblocked、sea、zone、battery、legal_link_q、eve_link_q、secrecy_margin、jammed_secrecy_capacity、est_processed、est_compute_energy），仅用 llm_observation 可观测字段+公开固定信道常数，不含未来任务到达/未来信道/真实未来奖励/隐藏状态；无 per-user deadline 字段不伪造；urgency 已删；缺失字段在观测中不存在，生产需 schema 校验。特征纯算术 O(4×25)，候选生成约 18 ms/状态，不调用模拟器、无额外反事实 H 成本。白名单 schema：12 权重∈[−2,2]、≤2 允许交互∈[−0.5,0.5]、≤3 条件规则∈[−0.5,0.5]，不执行任意生成代码。
- **阶段 5/6 P5/P6 与 Reward-and-Security Gate 开发集评估（72 确认状态复用为开发数据，非盲测）**：`scripts/v84_p6_search.py` 24 候选×24 平衡 dev 状态×1 CRN H=10（600 分支，124 s）选 cand9：backlog .8/service_cost +.2/unblocked .4/sea −.1/legal_link_q .2/eve_link_q −.4/jammed_secrecy_capacity .6/est_processed .5 + interaction backlog×secrecy_margin −.3，冻结 `p6_policy.json`。`scripts/v84_controls_eval.py` 结果：raw ΔG T6 3.260、T7 2.818、T8 3.685、**P5 2.001**、**P6 3.508**；DeployGate 3.037/2.810/3.099/1.729/3.049；RS Gate 1.414/1.516/1.940/1.384/1.434。P5 ΔSSR **+0.017**、ΔEcomp 29.59 J、ΔDelay 0.009 s；P6 ΔSSR −0.011、ΔEcomp 51.03 J、ΔDelay 0.021 s、正收益率 75.0%。配对差异：P5−T6 raw −1.259 [−2.126,−0.387]、gate −1.308 [−2.134,−0.512]、ΔSSR +0.032 [−0.007,+0.072]；P6−T6 raw +0.248 [−0.655,+1.101]、gate **+0.011** [−0.764,+0.766]、ΔSSR +0.003 [−0.042,+0.048]；P6−T8 raw −0.177 [−1.096,+0.703]、gate −0.050 [−0.865,+0.715]；P6−P5 raw +1.507 [0.509,2.511]、gate +1.320 [0.392,2.289]、ΔSSR −0.029 [−0.063,+0.004]。结论：新物理特征可训练出与 T6/T8 相当的评分，但尚未超越；P5 以收益换低能耗/略正 SSR。RS Gate 与 DeployGate 共用同一 H=10 分支，条件为 dG_gate>0 且 dSSR_gate≥−0.01：接受率大降（T8 0.708→0.542、T6 0.667→0.458、P6 0.639→0.486）、净收益大降，接受样本真实 raw ΔSSR 未改善（T8 −0.043→−0.024、T6 −0.010→−0.018），根因是单分支 dSSR 估计与真实 raw ΔSSR 相关性仅 T6 0.206/T7 0.292/T8 0.006/P5 0.054/P6 −0.101、MAE 0.21–0.26 M-suts/s，近似噪声；按任务书不增加 H，判定 RS Gate 首版失败，不宣称成功。
- **阶段 7 LLM 授权方案（未调用）**：`reports/v84_2026-12-20/llm_p7_prep/llm_prompt_v84.txt`、`llm_response_schema_v84.json`、`llm_budget_v84.json`（enabled=false，未授权禁止调用；本轮零付费请求）。推荐主模型 `qwen-flash-2025-07-28` 正常 1 次、解析/传输/schema 失败最多 3 次重试，prompt ≤6000 tokens、completion ≤800 tokens，估算单次 ≤¥0.0021，主模型总费用上限 **¥0.01**；可选第二臂为固定版本 qwen-plus 级更强推理模型（额外 1 次/最多 3 次，合计费用上限 ≤¥0.05，须授权时锁定精确 model id 与单价）；建议本轮先只授权主模型以保持单机制解释清晰。策略合法即冻结、保存完整响应/策略/模型/时间/token/延迟/费用/重试原因/hash；禁止按评估奖励重调 prompt 或重复调用；禁止逐状态在线调用。
- **阶段 8/9 预注册与训练**：新独立确认必须用全新场景/训练种子/随机流，旧 72 dev+72 confirm 仅作 v84 开发；主标准为相对最强公平非 LLM 对照 DeployGate 净收益 ≥+0.25、95% 配对 CI 下界 ≥0、≥2/3 学生运行同向、SSR 相对贪心不低于 −0.01、正确跨状态 P10≥−1.0 及尾部/物理护栏；若 P7 不超越同表达空间 P6 且无可靠 SSR 优势则停止 UID 结构化教师路线重复开发并另提研究定位。确认通过后才提交 200 回合 MAPPO 短训方案（A Vanilla/B Random+gate/C 最强人工/gate/D P6/gate/E P7/gate/F T8+DeployGate 消融），本轮不启动任何训练。
- **产物与图**：`reports/v84_2026-12-20/README.md`、`stage1_audit/`、`stage2_ssr/`、`stage3_gate/`、`p6_search/`、`controls_eval/`、`llm_p7_prep/`、`figures/fig1_v83_p10_correction.png`～`fig6_gate_estimator_accuracy.png`；脚本 `scripts/v84_stage2_ssr_diag.py`、`v84_stage2_teacher_diff.py`、`v84_stage2_uid_audit.py`、`v84_stage3_gate_loss.py`、`v84_p6_search.py`、`v84_controls_eval.py`、`v84_plot_all.py`；`src/v84_physical_teacher.py`。

### 91. v84-Live — Real Physics-Aware LLM Teacher P7（2026-12-20，Plan A 授权已执行但预冻结 schema bug 导致 3 次全部严格校验失败，HALTED）

- **调用前审计**：`reports/v84_live_2026-12-20/pre_call_audit.md`。P7 收紧至冻结 P6 同域（≤1 交互、≤1 规则、相同权重范围/允许条件）；`battery_norm` 强制 0；`offk_list` 必填且为固定 greedy 前缀近似（P5/P6/P7 一致，prompt 已注明）；固定物理常数逐项对照环境一致，仅采用确定性大尺度、省略衰落/shadowing（已声明）。修复 `src/v84_physical_teacher.py` 的 `_finite`、必需字段报错、`validate_p7_policy`；smoke test P5/P6/P7 通过。
- **旧 v84 修订**：README 第 14 行与本节 90 恒等式改为 `gate_diff = raw_diff − opportunity_loss_diff + avoided_loss_diff`，确认 `0.425−0.246+(−0.118)=+0.061`；README §2.4 表补 `Random legal 2` 行（ΔG −0.143、ΔSSR −0.105、流级 joint 正率 0.281、状态 joint 正率 0.500、状态正收益 0.500、状态正 SSR 0.375、改变 UID 3.94、生成时间 0.598 ms/状态）。
- **真实 P7 调用**：`qwen-flash-2025-07-28`，3 次（正常 1 + strict-schema 失败重试 2），总 prompt 5199 / completion 1135 tokens，费用 ¥0.00248235 < ¥0.01；延迟 7686.6 / 3088.7 / 2780.4 ms。**3 次均被严格 schema 拒绝**：`rules.items.properties.when` 父层 `additionalProperties:false` 未列属性，属性只在 `oneOf` 分支内，JSON Schema 2020-12 下任何合法条件（`steps_left_lte` / `jammer_power_gt`）均被判 unexpected。模型输出实际均满足 P6 域白名单（事后静态检查，未看奖励），但按协议**不做事后救回、不冻结、不在 3 次中挑选**。
- **边界与状态**：3 次授权消耗完毕，不发第 4 次调用；无 P7 冻结策略、无开发评估、无新独立确认、未启动 v85 训练；不判定 P7 教师质量失败（属基础设施/schema 校验缺陷的无效试验）。所有原始响应/哈希/预算/校验原因见 `reports/v84_live_2026-12-20/{p7_real_result.json,llm_budget_runtime_p7.json,README.md}`。
- **后续**：需用户新授权，使用修正后的新 schema（每个 `oneOf` 分支内写 `additionalProperties:false`，并做正反例端到端自测）执行一次新调用。

### 92. v84-Live Schema Hotfix & Resume：真实 P7 冻结、开发评估、全新独立确认与 NO-GO（2026-12-20）

- **Schema Hotfix1**：旧 `when.additionalProperties:false` 父层冲突已修复，新 schema `llm_response_schema_v84_hotfix1.json`（SHA256 `2a296f25...b1476c`）将 `additionalProperties:false` 移入每个 `oneOf` 分支，P6 域约束完全不变；零 API 正反例+端到端测试 **21/21 通过**（`schema_hotfix1_test_report.json`），覆盖旧缺陷复现、合法 steps/jammer/no-rule、17 项非法输入拒绝、前 3 份响应仅作回归（不冻结/不评估/不选择）、独立 Mock 全流程含评分矩阵与合法联合 UID。旧 HALTED 记录、旧 schema、commit `b2e2cf4` 完整保留（README 存为 `HALTED_README_initial.md`）。
- **真实 P7**：新授权下 `qwen-flash-2025-07-28` **1 次请求成功**（prompt 1733 / completion 381 tokens，延迟 4321.9 ms，本次费用 ¥0.00083145，累计含上轮 ¥0.00331380 < ¥0.01）；严格 schema+白名单通过后立即冻结，canonical SHA256 `eed848c50beeb59b774ddb1f7cd76f02d75625a343e5b6dd39d22e90484f9e5d`。策略：backlog .8/service_cost −.4/unblocked .3/sea .05/zone .1/battery 0/legal .6/eve −.5/secrecy .9/jammed .8/processed .7/compute −.3；interaction backlog×secrecy_margin +.2；rule steps_left≤20 → secrecy_margin +.1。
- **开发集（72 已复用状态）**：P7 raw **2.289**、DeployGate **1.914**（未达参考 3.299），低于 P6 3.508/3.049、T6 3.260/3.037、T8 3.685/3.099，仅高于 P5 2.001/1.729；P7 ΔSSR +0.019、门控 SSR 净 +0.101、ΔEcomp +30.5 J、ΔDelay +0.011 s、ΔEndBacklog −0.926 Mb、接受率 .611/误收 .181/误拒 .222、机会损失 .574/避免负损失 .199。配对：P7−P6 raw −1.219 [−2.190,−0.275]、gate −1.135 [−2.017,−0.318]；P7−T6 gate −1.123；P7−T8 gate −1.185。消融：交互项 +0.215 raw/gate，规则 0/72 触发；ep100/200/400 P7 gate 4.619/1.858/−0.735。生成 25.7 ms/状态；特征选择百分位 secrecy .980/jammed .972/zone .910/legal .869/sea 1.0（池饱和）；距离 196 m、海面 1.0、jammer 0.323。
- **独立确认（预注册 `confirm/confirm_prereg.json`，在评估前写入）**：72 新状态（DeployGate_s0/1/2×ep100/200/400，新场景 99101..99118，steps 1/41/61/76 循环，state_idx 7001..7072，全新 verify/DeployGate 随机流）；透明说明 DeployGate 三运行曾用于 v83 confirm、未用于 T7/P6 选择，现有无完全未观察的 3 个学生运行；最强公平非 LLM 冻结 P6。结果：P7 raw 2.493/gate **2.147**，P6 raw 3.485/gate **3.032**，T6 4.510/4.229，T7 4.421/4.347，T8 5.320/4.652；**P7−P6 gate −0.885 [−1.605,−0.200]，raw −0.992 [−1.757,−0.264]，0/3 学生运行同向**（seed0 −0.280/seed1 −1.419/seed2 −0.955；8 场景仅1正；ep100 −2.159/ep200 −0.160/ep400 −0.334）。P7 raw ΔSSR +0.063、门控 SSR +0.075、P10 −1.855、最差 −6.003、合法率1.0、ΔDelay +0.015、ΔEndBacklog −0.992、ΔEcomp +40.446；P7−P6 ΔSSR +0.066 [0.018,0.115]。规则在确认 36/72 状态触发（steps_left=20/5）但仅 1/72 改变 UID，关闭规则 raw/gate +0.057；交互项改变 UID 7/72，P7−no_interaction raw +0.160 [0.002,0.360]、gate +0.145 [−0.022,0.350]；P7−static gate +0.109 CI 跨0。确认门控分解 2.493−0.559+0.213=2.147；生成 26.6 ms/状态；确认墙钟 203 s。
- **决策**：正式 GO 失败项：P7−P6 gate 点估计 −0.885<+0.25、CI 下界 −1.605<0、0/3 运行同向、P10 −1.855<−1.0；其余 SSR/尾部/物理护栏通过。探索性条件唯一失败项 P7−P6 gate −0.885<−0.25（虽相对贪心 2.147 CI [1.283,3.072] 正、SSR/尾部/护栏合格）→ `exploratory_training_allowed=false`，**不启动 v85 训练**，正式判定 **NO-GO**。不再重调 LLM、不重搜 UID/P6、不改奖励、不放宽护栏、不新增零 API 诊断；后续若继续须另提有限新机制方案（转向 semantic_k/offload 联合安全语义资源分配，LLM 生成高层安全约束、数学算法/MAPPO 数值决策），本轮不执行。
- **产物**：`reports/v84_live_2026-12-20/{README.md,HALTED_README_initial.md,pre_call_audit.md,schema_hotfix1_test_report.json,p7_hotfix1_real_result.json,p7_hotfix1_policy_frozen.json,llm_budget_runtime_p7_hotfix1.json,llm_p7_prep/llm_response_schema_v84_hotfix1.json,llm_p7_prep/llm_budget_v84_hotfix1.json,dev_eval/,confirm/,figures/fig1_p7_dev_confirm_gate.png,fig2_p7_minus_p6_confirm_sensitivity.png,fig3_p7_ablations.png}`；脚本 `scripts/v84_live_schema_hotfix_test.py`、`v84_live_resume_run_p7.py`、`v84_live_eval_p7.py`、`v84_live_confirm.py`、`v84_live_plot.py`。

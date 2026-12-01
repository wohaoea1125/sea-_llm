# Research V11 experiment log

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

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

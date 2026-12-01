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

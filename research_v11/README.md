# V11 Global-Teacher MAPPO Experiments

This directory defines the new V11 experiment protocol for the sea-land UAV
semantic-secure MEC scenario. The physical environment remains the existing
V11 environment. Training entrypoints and analysis scripts must treat
`configs/main.yaml` as the protocol source of truth.

## Fixed main scene

- Square area: 600 m x 600 m
- Coastline ratio: 0.5
- UAVs: 4
- Mobile users: 25
- Jammer: one adversarial DDQN agent
- Eavesdropper: one passive receiver with the existing random motion model
- Episode horizon: 80 slots
- Slot duration: 1 s
- UAV maximum speed: 15 m/s (the existing environment's `flight_speed`)
- Jammer maximum speed: 5 m/s (`v_adv`)

The 80-slot horizon is retained from the validated V11 runs. It allows a UAV
to react to several channel, task, and jammer changes while keeping rollouts
tractable. A 40-slot horizon is reserved for a sensitivity experiment.

## Learning protocol

The main UAV algorithm is MAPPO with a centralized value function and
decentralized actors. LLM priors are training-time teacher information. Each
UAV actor samples from its own masked policy. The UAV prior is used only in an
auxiliary KL term with a scheduled coefficient. The default behavior policy is
not replaced by an actor-prior mixture.

The jammer uses Double-DQN. Its LLM prior affects behavior exploration through
a scheduled mixture with the Q-network action distribution. The prior is not
inserted into the TD target or the jammer reward.

At every prior refresh, one joint LLM request returns all UAV service priors and
the jammer action prior. The global state is visible to this training-time
teacher. The actors and jammer do not receive the global LLM prompt as an
execution observation. The final evaluation phase disables all LLM calls.

## V11 reward protocol

The main reward configuration is the complete V11 shape revision used by the
R3 experiment family:

- `REWARD_VERSION: 4`
- `W_V11: 1`
- `uav_v11_sim_w: 1.5`
- `uav_v11_sim_span: 0.09`
- `uav_v11_k_w: 0.30`
- deadline-gated processed task reference: 0.38 Mb
- semantic similarity floor: 0.91
- soft semantic-symbol upper reference: 14.5

The physical meaning of each reward component is unchanged. Every training
run must log raw physical metrics separately from reward components.

## Required logs

Each run writes the following records:

- episode-level reward, objective components, and physical metrics
- per-link SSR, semantic similarity, SINR, delay, processed bits, offload ratio,
  selected user, and semantic symbol count
- MAPPO policy loss, value loss, entropy by action head, KL-to-prior, GAE and
  return statistics, gradient norms, and action standard deviations
- jammer epsilon, Q statistics, TD loss, target update count, selected action,
  prior probability, and jammer reward components
- every LLM request, state hash, parsed prior, retry/failure status, token
  usage when available, and prior entropy
- checkpoints with the full protocol configuration and random seeds

The logs are intended to support convergence plots, reward decomposition,
prior-quality audits, paired evaluation, and seed-level uncertainty analysis.

## Entry point

Run a single seed after installing the repository's normal Python dependencies
with:

```text
python research_v11/scripts/run_train.py --output-dir research_v11/runs/smoke
```

The adapter writes `protocol_resolved.json` and the flat legacy-runner
configuration into the run directory before starting training.

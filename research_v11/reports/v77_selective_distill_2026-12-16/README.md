# v77 Selective Teacher Distillation — Report (2026-12-16, seed 0, 200 episodes, zero LLM API)

## Setup
- Base: v53 env reward/model + MAPPO hyper-parameters (via `configs/v55_llm_v53_2000_seed0.json`, LLM flags overridden).
- Arms: **A** = plain MAPPO (`selective_distill=off`, beta=0); **B** = MAPPO + unconditional one-hot teacher distillation (`uncond`, gate=1 for every valid teacher row); **C** = MAPPO + team-level counterfactual gate (`gated`).
- Teacher: `prior_audition.py::make_stub("zone_soft")` (zero API). Frozen DDQN jammer: `runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt`.
- Loss (B and C differ **only** in gate): `actor_loss = ppo_loss + beta_kl * sum(gate * -log p_actor(a_teacher | obs, teacher_prefix_mask)) / #valid_teacher_rows`, beta_kl = 0.3 constant, alpha_prior = 0.
- Gate: slots 0 and 40 (1-indexed steps 1, 41); counterfactual rollout H = 10, gamma = 0.99, margin = 0, CRN (same torch/np/py RNG restored before each branch), frozen jammer argmax, done on a deepcopy, global RNG restored afterwards.
- Params: seed 0, 80 steps/episode, 200 episodes, `stop_after_episodes=200` (LR schedule still uses `max_train_episodes=2000`), checkpoints every 10 episodes.
- Fairness: `base.set_global_seeds(seed)` now called inside the launcher; smoke test confirmed A/B/C trajectories are bit-identical for episodes 1–10 (before the first PPO update).

## Headline results

| | A | B | C |
|---|---|---|---|
| Training reward, last 50 eps | −78.28 | −59.02 | −58.72 |
| Training reward, last 20 eps | −76.51 | −60.66 | −46.20 |
| AUC (ep 1–200, reward sum) | −18443.0 | −18511.3 | −18682.8 |
| Greedy fixed-eval reward @ep200 (48 seeds) | **−108.2 ± 10.6** | −431.0 ± 15.0 | −408.7 ± 15.0 |
| Stochastic fixed-eval reward @ep200 (48 seeds, diagnostic) | −72.54 | −50.87 | **−41.23** |
| Greedy fixed-eval reward @ep10/50/100 | −1125 / −776 / −844 | −1448 / −1352 / −1101 | −1437 / −1347 / −1150 |
| Teacher accept rate (C) | — | 1.000 | 0.635 |
| Teacher-student top-1 agreement | — | 0.0556 | 0.0519 |
| Effective distill loss / grad norm (update eps) | — | 0.891 / 0.151 | 0.564 / 0.106 |
| Extra simulation steps | 0 | 0 | 8000 (+50 %) |
| Wall-clock (3 parallel arms) | 400 s | 417 s | 559 s |

Paired (same 48 eval seeds) at ep200: greedy C−A = −300.5 (p = 5.4e−22), B−A = −322.8 (p = 1.6e−23), C−B = +22.3 (p = 0.057); stochastic C−A = +31.3 (p = 4.3e−7), B−A = +21.7 (p = 1.2e−3), C−B = +9.64 (p = 0.019).

C gate events (400 total): accepted ΔG mean +4.97 / median +4.22, rejected −3.16; acceptance declines from 0.72 (ep 1–25) to 0.54 (ep 176–200); ΔG component means (all events): throughput +0.81, delay +1.20, security −0.08, semantic +0.11, flight energy −0.0007.

## Interpretation
- Pre-registered primary endpoint (teacher-removed **greedy** fixed evaluation) **FAILS**: C is not better than B or A; both distilled arms degrade sharply versus A at every checkpoint (ep10/50/100/200).
- B > A only under the sampling protocol (training reward and stochastic fixed eval); C > B is weak (significant only under stochastic sampling at ep200, p = 0.019; greedy difference n.s.).
- Mechanism: the one-hot BC term (beta = 0.3) pushes the actor's mode toward the myopic top-1 of the zone_soft rule; under sampling the distribution is still soft enough to cover backlog users (good sampled reward), but the greedy argmax accumulates backlog (end backlog 97 vs 45 Mb, completion 0.75 vs 0.88 at ep200), producing large negative delay reward. This mirrors §80 ("prior in the loop → flatter distribution → worse greedy policy"), now with a pure actor auxiliary loss and no prior mixing at sampling.
- Limitation: single seed (0), 200 episodes (early: entropy still ≈ 3.0 of ln 25 = 3.22); diagnostic stochastic protocol is not the primary metric.

## Files
- `train_summary.csv` — per-arm AUC, last-50/20 means, threshold steps, physical metrics, cost.
- `selective_summary.csv`, `teacher_events_C.csv`, `teacher_gain_stats_C.json` — gate/distillation statistics.
- `fixed_eval_summary.csv`, `fixed_eval_paired_vs_A.csv`, `evalseeds_*.csv` — greedy 48-seed fixed evaluation.
- `diag_greedy_vs_stochastic_ep200.csv` — greedy vs stochastic diagnostic at ep200.
- `train_episodes_{A,B,C}.csv` — per-episode training logs.
- `configs/v77_config_{A,B,C}.json` — resolved per-arm configs; `unit_test_results.json` — 20/20 PASS.
- Figures (English): `fig1_train_reward.png`, `fig2_reward_components.png`, `fig3_fixed_eval.png`, `fig3b_fixed_eval_ep200_bars.png`, `fig4_teacher_gating.png`, `fig5_teacher_gain_distribution.png`, `fig6_cost_comparison.png`, `fig7_greedy_vs_stochastic_ep200.png`.

Code: `src/teacher_filter.py`, `src/train_mappo_sea_noLLM.py`, `src/mappo_train_v17_LLM.py`, `scripts/run_v77_distill.py`, `scripts/v77_unit_tests.py`, `scripts/v77_phase0_pilot.py`, `scripts/eval_v77_2026-12-16.py`, `scripts/analyze_v77_2026-12-16.py`. Log: `experiment_log.md` §81.
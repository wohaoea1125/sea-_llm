# v79 analysis corrections (2026-12-17, pre-v80)

This document corrects the v79 report on AUC integration, full-history cost, threshold-step accounting, late checkpoint comparison, and verifies definitions of logged entropy and beta-weighted gradient norms.

## 1. Fixed-eval AUC: trapezoid by actual episode spacing vs arithmetic checkpoint mean

### main

   arm  n_checkpoints  episode_weighted_auc  trapezoid_area_reward_ep  arithmetic_ckpt_mean
     A             10                259.60                 467287.00                224.12
     F             10                206.30                 371336.69                148.05
  FOff             10                236.17                 425102.86                183.45
FDecay             10                246.16                 443089.69                190.93
     D             10                183.70                 330665.58                118.73
     C             10                185.31                 333564.54                118.65

### confirm

   arm  n_checkpoints  episode_weighted_auc  trapezoid_area_reward_ep  arithmetic_ckpt_mean
     A              5                232.73                 418917.34                189.03
     F              5                184.76                 332567.16                128.46
  FOff              5                212.92                 383248.43                152.58
FDecay              5                224.07                 403326.25                163.44
     D              5                170.07                 306128.76                104.29
     C              5                172.16                 309880.20                101.48

Observation: the arithmetic checkpoint mean over-samples early checkpoints (4 of 10 main checkpoints lie in ep200-500, only 17% of the 200-2000 episode span), whereas the trapezoid integral weights each interval by its actual duration; the longer late intervals (250 episodes each) receive proportionally more weight. Consequently the episode-weighted AUC is higher than the arithmetic mean for every arm (e.g. main greedy A 259.60 vs 224.12; FDecay 246.16 vs 190.93; confirm greedy A 232.73 vs 189.03; FDecay 224.07 vs 163.44). Both summaries are reported; neither changes the qualitative finding that FDecay's advantage is concentrated at the end (and that its early greedy AUC is below A).

## 2. Late / peak / final fixed-eval behaviour (greedy main and confirm)

### main greedy

   arm  ep1000  ep1500  ep1750  ep2000  late_mean_1500_1750_2000  late_std  peak_reward  peak_ckpt  final_reward  final_minus_peak
     A  287.32  281.47  283.11  270.76                    278.45      6.71       291.87       1250        270.76            -21.11
     F  244.92  258.33  261.86  259.42                    259.87      1.81       274.22       1250        259.42            -14.80
  FOff  281.04  261.06  266.39  272.61                    266.69      5.78       281.04       1000        272.61             -8.43
FDecay  272.81  290.86  293.35  291.08                    291.76      1.38       293.35       1750        291.08             -2.27
     D  228.74  230.68  256.11  242.37                    243.05     12.73       256.11       1750        242.37            -13.74
     C  230.88  244.58  248.96  269.17                    254.24     13.12       269.17       2000        269.17              0.00

### confirm greedy

   arm  ep1000  ep1500  ep1750  ep2000  late_mean_1500_1750_2000  late_std  peak_reward  peak_ckpt  final_reward  final_minus_peak
     A  267.29  273.72     NaN  275.15                    274.43      1.01       275.15       2000        275.15              0.00
     F  235.66  257.60     NaN  262.17                    259.88      3.23       262.17       2000        262.17              0.00
  FOff  268.38  253.60     NaN  265.00                    259.30      8.06       268.38       1000        265.00             -3.38
FDecay  266.95  285.12     NaN  295.94                    290.53      7.65       295.94       2000        295.94              0.00
     D  228.51  231.80     NaN  231.60                    231.70      0.14       231.80       1500        231.60             -0.20
     C  232.96  246.50     NaN  254.97                    250.74      5.99       254.97       2000        254.97              0.00

A does show a late dip: in the main set greedy A falls from 291.9 at ep1250 to 281.5 at ep1500, 283.1 at ep1750, and 270.8 at ep2000, so part of the ep2000 +20.32 FDecay margin comes from A's final-checkpoint drop. However FDecay's late mean (1500/1750/2000) is also the highest (291.8 vs A 278.5 main) and it stays positive in the independent confirm set (details below), so the advantage is not solely a single-checkpoint artefact. Both final and late mean are therefore reported together.

## 3. Full-history cost (incl. shared ep1..200 prefix)

   arm  extra_counterfactual_sim_steps_full_history  total_env_simulation_steps  extra_overhead_frac_full_history  prefix_wall_minutes_from_episode_sum  continuation_wall_minutes  full_history_wall_minutes  teacher_prior_generation_calls_2per_active_ep  gate_teacher_joint_action_evaluations
     A                                         0.00                   160000.00                              0.00                                   NaN                      87.00                        NaN                                            400                                      0
     F                                     80000.00                   240000.00                              0.50                                 15.16                     114.80                     129.96                                           4000                                   4000
  FOff                                      8000.00                   168000.00                              0.05                                 15.16                      86.90                     102.06                                            400                                    400
FDecay                                     19960.00                   179960.00                              0.12                                 15.16                      91.30                     106.46                                            998                                    998
     D                                         0.00                   160000.00                              0.00                                 10.43                      90.60                     101.03                                           4000                                   4000
     C                                     80000.00                   240000.00                              0.50                                  9.32                     114.70                     124.02                                           4000                                   4000

Correction: v79 cost_summary.csv counted only ep201-2000 counterfactual steps (e.g. F=72000). Including the shared prefix (F/FOff/FDecay/C 8000 each) gives F=80000 (+50.0%), C=80000 (+50.0%), FDecay=19960 (+12.48%), FOff=8000 (+5.0%), D=0. Thus FDecay's full-history simulation overhead is 12.5%, not 7.5%; its online-interaction saving (reaching thresholds 30-48% earlier in real env steps) does not imply an equal total-compute saving once counterfactual branches are counted. A prefix has no selective_diag/wall-clock log; F/FOff/FDecay use the same v78_F prefix wall sum, C uses v77_C; v79 continuation wall comes from the completion lines of _v79_{arm}.out.

## 4. Sustained reward thresholds in real interaction vs total simulated steps

- **A**: th=-50: ep=258 real=20640 extra=0 total=20640; th=0: ep=375 real=30000 extra=0 total=30000; th=50: ep=483 real=38640 extra=0 total=38640
- **F**: th=-50: ep=134 real=10720 extra=5360 total=16080; th=0: ep=264 real=21120 extra=10560 total=31680; th=50: ep=330 real=26400 extra=13200 total=39600
- **FOff**: th=-50: ep=134 real=10720 extra=5360 total=16080; th=0: ep=284 real=22720 extra=8000 total=30720; th=50: ep=346 real=27680 extra=8000 total=35680
- **FDecay**: th=-50: ep=134 real=10720 extra=5360 total=16080; th=0: ep=259 real=20720 extra=10360 total=31080; th=50: ep=354 real=28320 extra=14160 total=42480
- **D**: th=-50: ep=199 real=15920 extra=0 total=15920; th=0: ep=262 real=20960 extra=0 total=20960; th=50: ep=350 real=28000 extra=0 total=28000
- **C**: th=-50: ep=188 real=15040 extra=7520 total=22560; th=0: ep=293 real=23440 extra=11720 total=35160; th=50: ep=370 real=29600 extra=14800 total=44400

Fixed-eval greedy thresholds are also in threshold_steps_full_history.csv, separately for main and confirm; the confirm set is the locked independent scene set and is not used for tuning.

## 5. Entropy, gradient and beta definitions verified in source

- `grad_diag_long.csv` `entropy_pre/post` is natural entropy of the masked 25-user UE categorical distribution (sum -p log p, nats), averaged over the sampled diagnostic batch; it is NOT normalised. For the 4 sequential UAV slots the legal counts are 25,24,23,22, so the average log-legal divisor is mean(log([25,24,23,22])) = 3.15586. Dividing by this gives normalised UE entropy ~0.9-1.0. Fixed-eval `ent_norm` divides each agent-step by log(n_legal) before averaging, so its definition differs slightly but is bounded [0,1].

- `L_actor = L_PPO + beta_kl * selective_bc_loss`; the logged `gn_sel` is computed by autograd on `sel_term = beta_kl * sel_bc`, so **it is already multiplied by beta** (and `effective_distill_loss = beta_kl * selective_bc_loss`). Dividing gn_sel by beta recovers the pure BC gradient norm (reported as `gn_sel_div_beta_mean`).

- Action-head diagnostic: across all active arms the distillation gradient lies 100% in the actual UE encoder/attention scoring parameters (`gn_sel_ue_enc == gn_sel`, cont/base sel norms are exactly 0). `gn_ppo_cont_head` and `gn_ppo_ue_enc` show the PPO split; logged `kl_pre_post` is the whole-actor pre/post-update policy KL, not a per-head KL (the existing logs do not separate discrete and continuous KL; this is recorded as a logging limitation).

Gradient summary (active windows):

   arm    window  beta_mean  gn_sel_beta_weighted_mean  gn_sel_div_beta_mean  ue_local_ratio_gn_sel_over_gn_ppo_ue_mean  local_ue_cosine_mean  ue_enc_share_of_ppo_grad_mean  cont_head_share_of_ppo_grad_mean  policy_kl_pre_post_mean
     C   201-500      0.300                      0.156                 0.521                                      1.285                -0.178                          0.160                             0.956                    0.002
     C  501-1000      0.300                      0.250                 0.835                                      1.140                -0.214                          0.238                             0.932                    0.002
     C 1001-1500      0.300                      0.279                 0.929                                      1.095                -0.191                          0.242                             0.926                    0.002
     C 1501-2000      0.300                      0.271                 0.904                                      1.138                -0.202                          0.201                             0.936                    0.002
     D   201-500      0.191                      0.153                 0.802                                      1.166                -0.170                          0.165                             0.960                    0.002
     D  501-1000      0.191                      0.248                 1.302                                      1.126                -0.178                          0.230                             0.938                    0.001
     D 1001-1500      0.191                      0.256                 1.341                                      1.086                -0.174                          0.227                             0.933                    0.002
     D 1501-2000      0.191                      0.257                 1.348                                      1.088                -0.191                          0.215                             0.944                    0.002
     F   201-500      0.100                      0.052                 0.518                                      0.575                -0.087                          0.111                             0.967                    0.001
     F  501-1000      0.100                      0.070                 0.703                                      0.457                -0.085                          0.167                             0.946                    0.001
     F 1001-1500      0.100                      0.087                 0.868                                      0.452                -0.090                          0.178                             0.948                    0.001
     F 1501-2000      0.100                      0.088                 0.880                                      0.459                -0.078                          0.164                             0.951                    0.001
FDecay   201-500      0.048                      0.022                 0.485                                      0.299                -0.028                          0.101                             0.967                    0.001
FDecay  501-1000      0.000                      0.000                 0.000                                      0.000                 0.000                          0.138                             0.950                    0.001
FDecay 1001-1500      0.000                      0.000                 0.000                                      0.000                 0.000                          0.160                             0.956                    0.001
FDecay 1501-2000      0.000                      0.000                 0.000                                      0.000                 0.000                          0.163                             0.949                    0.001

## 6. Learning-rate / entropy schedule check

The v78/v79/v80 configs use cosine LR with T_max=max_train_episodes=2000, so the 200-episode v78 pilot did NOT decay LR to zero (lr_actor ~2.999e-4 at ep200; 3e-5 floor only approached at ep2000). `entropy_anneal_apply` is False in the resolved command, so both entropy coefficients stay at their constants (disc 0.01, cont 0.005) despite `entropy_anneal_episodes=1200` in the config; v80 uses the same resolved hyperparameters, keeping A/FDecay identical and avoiding a hidden schedule change.

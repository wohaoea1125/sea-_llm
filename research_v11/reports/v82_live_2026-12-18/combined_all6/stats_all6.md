# v82-Live all-six summary

## Raw candidates
      teacher            label  n_states  mean_delta_g  median_state_mean  median_stream_delta  std_across_states  mean_p10  worst_state_mean  best_state_mean  positive_state_rate  positive_stream_rate  uid_legality_rate  internal_conflict_rate  agreement_agent_greedy  exact_joint_match_greedy  mean_within_state_stream_sd  latency_ms_mean  api_cost_cny_mean
 mappo_greedy  T0 MAPPO greedy        72      0.000000           0.000000             0.000000           0.000000  0.000000          0.000000         0.000000             0.000000              0.000000                1.0                     0.0                1.000000                  1.000000                     0.000000         0.000000                NaN
mappo_sampled T1 MAPPO sampled        72      2.241163           0.967060             2.141295           4.772046 -1.442872         -8.250825        15.516699             0.625000              0.615741                1.0                     0.0                0.062500                  0.000000                     4.841456         0.000000                NaN
 random_legal  T2 Random legal        72      2.484014           1.540080             2.328561           5.318260 -1.385664         -6.727995        17.515091             0.666667              0.643519                1.0                     0.0                0.038194                  0.000000                     5.128824         0.050000                NaN
    heuristic     T3 Heuristic        72      2.571055           1.944004             2.524404           5.143276 -0.727741        -11.591943        20.048532             0.680556              0.634259                1.0                     0.0                0.239583                  0.041667                     4.322799         0.150000                NaN
    zone_soft     T4 Zone soft        72      2.464996           2.640515             2.439761           4.557660 -1.301135         -7.839938        13.101987             0.750000              0.662037                1.0                     0.0                0.131944                  0.000000                     4.897312         1.000000                NaN
     real_llm      T5 Real LLM        72      1.998797           1.124953             2.032292           5.288017 -1.649470        -13.602658        16.047701             0.597222              0.587963                1.0                     0.0                0.062500                  0.000000                     4.775439       972.615792           0.000555

## Gates (oracle top-k <= unrestricted oracle by construction)
      teacher  orig_accept_rate  deploy_accept_rate  net_original_gate  net_deploy_gate  net_oracle_unrestricted  oracle_topk_same_k_deploy  deploy_gap_to_oracle  deploy_false_accept_rate  deploy_false_reject_rate
 mappo_greedy          0.319444            0.000000           0.000000         0.000000                 0.000000                   0.000000              0.000000                  0.000000                  0.000000
mappo_sampled          0.000000            0.583333           0.000000         2.194910                 3.005197                   2.993341              0.810287                  0.152778                  0.194444
 random_legal          0.375000            0.611111           1.689122         2.525581                 3.324108                   3.285807              0.798528                  0.152778                  0.208333
    heuristic          0.541667            0.541667           1.786196         2.213268                 3.276892                   3.207476              1.063624                  0.138889                  0.277778
    zone_soft          0.513889            0.625000           1.446130         2.126340                 3.259865                   3.220615              1.133525                  0.138889                  0.263889
     real_llm          0.458333            0.527778           1.611198         1.896979                 3.065382                   3.025635              1.168403                  0.125000                  0.194444

## Key paired diffs (18-stratum cluster bootstrap)

- raw_real_llm_minus_heuristic: -0.572 CI [-1.493, 0.367]
- raw_real_llm_minus_zone_soft: -0.466 CI [-1.328, 0.424]
- raw_real_llm_minus_random_legal: -0.485 CI [-1.543, 0.577]
- raw_real_llm_minus_mappo_sampled: -0.242 CI [-0.993, 0.567]
- raw_real_llm_minus_mappo_greedy: 1.999 CI [0.712, 3.315]
- raw_mappo_sampled_minus_mappo_greedy: 2.241 CI [1.058, 3.362]
- raw_random_legal_minus_mappo_greedy: 2.484 CI [1.271, 3.808]
- raw_heuristic_minus_mappo_greedy: 2.571 CI [1.269, 4.029]
- raw_zone_soft_minus_mappo_greedy: 2.465 CI [1.297, 3.644]
- gate_net_real_llm_minus_heuristic: -0.316 CI [-1.134, 0.455]
- gate_net_real_llm_minus_zone_soft: -0.229 CI [-1.146, 0.682]
- gate_net_real_llm_minus_random_legal: -0.629 CI [-1.482, 0.150]
- gate_net_real_llm_minus_mappo_sampled: -0.298 CI [-0.895, 0.216]
- gate_net_mappo_sampled_minus_mappo_greedy: 2.195 CI [1.186, 3.243]
- gate_net_random_legal_minus_mappo_greedy: 2.526 CI [1.305, 3.796]
- gate_net_heuristic_minus_mappo_greedy: 2.213 CI [0.916, 3.629]
- gate_net_zone_soft_minus_mappo_greedy: 2.126 CI [0.921, 3.335]
- gate_orig_real_llm_minus_heuristic: -0.175 CI [-1.154, 0.790]
- gate_orig_real_llm_minus_zone_soft: 0.165 CI [-0.957, 1.302]
- gate_orig_real_llm_minus_random_legal: -0.078 CI [-0.882, 0.725]
- gate_orig_real_llm_minus_mappo_sampled: 1.611 CI [0.660, 2.637]

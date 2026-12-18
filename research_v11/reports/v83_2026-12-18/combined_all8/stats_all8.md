# v83 all-eight summary (T0-T7; T8 not run)

## Raw candidates
        teacher                   label  n_states  mean_delta_g  median_state_mean  median_stream_delta  std_across_states  mean_p10  worst_state_mean  best_state_mean  positive_state_rate  positive_stream_rate  uid_legality_rate  internal_conflict_rate  agreement_agent_greedy  exact_joint_match_greedy  mean_within_state_stream_sd  latency_ms_mean  api_cost_cny_mean
   mappo_greedy         T0 MAPPO greedy        72      0.000000           0.000000             0.000000           0.000000  0.000000          0.000000         0.000000             0.000000              0.000000                1.0                     0.0                1.000000                  1.000000                     0.000000         0.000000                NaN
  mappo_sampled        T1 MAPPO sampled        72      2.241163           0.967060             2.141295           4.772046 -1.442872         -8.250825        15.516699             0.625000              0.615741                1.0                     0.0                0.062500                  0.000000                     4.841456         0.000000                NaN
   random_legal         T2 Random legal        72      2.484014           1.540080             2.328561           5.318260 -1.385664         -6.727995        17.515091             0.666667              0.643519                1.0                     0.0                0.038194                  0.000000                     5.128824         0.050000                NaN
      heuristic            T3 Heuristic        72      2.571055           1.944004             2.524404           5.143276 -0.727741        -11.591943        20.048532             0.680556              0.634259                1.0                     0.0                0.239583                  0.041667                     4.322799         0.150000                NaN
      zone_soft            T4 Zone soft        72      2.464996           2.640515             2.439761           4.557660 -1.301135         -7.839938        13.101987             0.750000              0.662037                1.0                     0.0                0.131944                  0.000000                     4.897312         1.000000                NaN
       real_llm  T5 Real LLM direct UID        72      1.998797           1.124953             2.032292           5.288017 -1.649470        -13.602658        16.047701             0.597222              0.587963                1.0                     0.0                0.062500                  0.000000                     4.775439       972.615792           0.000555
 t6_human_score T6 Human-designed Score        72      3.139854           2.715403             3.182860           5.009125 -0.829770         -8.527133        17.518733             0.777778              0.708333                1.0                     0.0                0.090278                  0.000000                     5.136020         1.000000           0.000000
t7_search_score   T7 Search-tuned Score        72      3.224795           2.553758             3.186078           5.052296 -0.197208         -8.006293        16.489966             0.750000              0.708333                1.0                     0.0                0.149306                  0.000000                     4.511092         1.000000           0.000000

## Gates
        teacher  orig_accept_rate  deploy_accept_rate  net_original_gate  net_deploy_gate  net_oracle_unrestricted  oracle_topk_same_k_deploy
   mappo_greedy          0.319444            0.000000           0.000000         0.000000                 0.000000                   0.000000
  mappo_sampled          0.000000            0.583333           0.000000         2.194910                 3.005197                   2.993341
   random_legal          0.375000            0.611111           1.689122         2.525581                 3.324108                   3.285807
      heuristic          0.541667            0.541667           1.786196         2.213268                 3.276892                   3.207476
      zone_soft          0.513889            0.625000           1.446130         2.126340                 3.259865                   3.220615
       real_llm          0.458333            0.527778           1.611198         1.896979                 3.065382                   3.025635
 t6_human_score          0.569444            0.625000           1.530315         2.791609                 3.724880                   3.637739
t7_search_score          0.611111            0.680556           2.190709         2.929716                 3.853757                   3.825042

## Key paired diffs

- raw_real_llm_minus_heuristic: -0.572 CI [-1.509, 0.328]
- raw_real_llm_minus_zone_soft: -0.466 CI [-1.324, 0.446]
- raw_real_llm_minus_random_legal: -0.485 CI [-1.531, 0.566]
- raw_real_llm_minus_mappo_sampled: -0.242 CI [-1.034, 0.569]
- raw_real_llm_minus_mappo_greedy: 1.999 CI [0.707, 3.286]
- raw_t6_human_score_minus_t7_search_score: -0.085 CI [-0.936, 0.772]
- raw_t7_search_score_minus_t6_human_score: 0.085 CI [-0.776, 0.964]
- raw_t6_human_score_minus_heuristic: 0.569 CI [-0.201, 1.348]
- raw_t6_human_score_minus_zone_soft: 0.675 CI [-0.288, 1.659]
- raw_t6_human_score_minus_random_legal: 0.656 CI [-0.478, 1.781]
- raw_t6_human_score_minus_mappo_sampled: 0.899 CI [-0.066, 1.796]
- raw_t6_human_score_minus_real_llm: 1.141 CI [0.030, 2.286]
- raw_t6_human_score_minus_mappo_greedy: 3.140 CI [1.547, 4.669]
- raw_t7_search_score_minus_heuristic: 0.654 CI [0.041, 1.236]
- raw_t7_search_score_minus_zone_soft: 0.760 CI [-0.007, 1.657]
- raw_t7_search_score_minus_random_legal: 0.741 CI [-0.245, 1.927]
- raw_t7_search_score_minus_mappo_sampled: 0.984 CI [0.038, 1.884]
- raw_t7_search_score_minus_real_llm: 1.226 CI [0.232, 2.161]
- raw_t7_search_score_minus_mappo_greedy: 3.225 CI [1.955, 4.634]
- gate_net_real_llm_minus_heuristic: -0.316 CI [-1.114, 0.449]
- gate_net_real_llm_minus_zone_soft: -0.229 CI [-1.140, 0.728]
- gate_net_real_llm_minus_random_legal: -0.629 CI [-1.453, 0.131]
- gate_net_real_llm_minus_mappo_sampled: -0.298 CI [-0.899, 0.210]
- gate_net_t6_human_score_minus_t7_search_score: -0.138 CI [-0.693, 0.432]
- gate_net_t7_search_score_minus_t6_human_score: 0.138 CI [-0.407, 0.704]
- gate_net_t6_human_score_minus_heuristic: 0.578 CI [-0.116, 1.319]
- gate_net_t6_human_score_minus_zone_soft: 0.665 CI [-0.256, 1.585]
- gate_net_t6_human_score_minus_random_legal: 0.266 CI [-0.614, 1.130]
- gate_net_t6_human_score_minus_mappo_sampled: 0.597 CI [-0.267, 1.472]
- gate_net_t6_human_score_minus_real_llm: 0.895 CI [0.053, 1.707]
- gate_net_t7_search_score_minus_heuristic: 0.716 CI [0.160, 1.234]
- gate_net_t7_search_score_minus_zone_soft: 0.803 CI [-0.129, 1.795]
- gate_net_t7_search_score_minus_random_legal: 0.404 CI [-0.470, 1.287]
- gate_net_t7_search_score_minus_mappo_sampled: 0.735 CI [-0.100, 1.562]
- gate_net_t7_search_score_minus_real_llm: 1.033 CI [0.280, 1.778]
- gate_net_mappo_sampled_minus_mappo_greedy: 2.195 CI [1.165, 3.224]
- gate_net_random_legal_minus_mappo_greedy: 2.526 CI [1.307, 3.842]
- gate_net_heuristic_minus_mappo_greedy: 2.213 CI [0.913, 3.645]
- gate_net_zone_soft_minus_mappo_greedy: 2.126 CI [0.954, 3.399]
- gate_net_real_llm_minus_mappo_greedy: 1.897 CI [0.606, 3.157]
- gate_net_t6_human_score_minus_mappo_greedy: 2.792 CI [1.371, 4.273]
- gate_net_t7_search_score_minus_mappo_greedy: 2.930 CI [1.697, 4.189]

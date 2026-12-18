# v83 Stage 1 代表性状态诊断

所有收益均为相对 MAPPO Greedy 的原始 ΔG（3 对独立复核流均值）。

## State 207 (HIGH) — arm FDecay seed 1 ep100 scene 93008 gate_step 41

- LLM UIDs: `7;21;14;19`; raw output: `{"uav_uids": {"uav_0": 7, "uav_1": 21, "uav_2": 14, "uav_3": 19}}`
- Greedy UIDs: `21;23;24;20`; Heuristic: `7;3;15;6`; Zone: `23;0;1;2`; Random: `8;20;7;24`
- ΔG: LLM **16.048**, greedy 0, sampled 6.131, random 15.160, heuristic 12.880, zone 11.708; best other 15.160 (random_legal)
- Reward components: throughput 4.543, security 2.849, delay 6.173, semantic_penalty 2.895, flight_energy_penalty 0.049, processed_task 6285735
- Physical: ΔSSR 0.3942, ΔThr 6.286 Mb, ΔDelay 0.0473 s, ΔEfly -46.56 J, ΔEcomp 274.62 J, ΔEndBacklog -6.207 Mb
- LLM chosen-feature percentiles: backlog 0.46, urgency 0.46, closeness 0.65, Eve-safety 0.38, SSR-proxy 0.46; in-zone 0.00; jammed UAV frac 0.25
- Environment: step 40/80, jammer power_ratio 0.75, jammed channel 3; UAV battery [86, 87, 87, 87]
- Responsibility zones: `{'uav_0': [11, 17, 10, 1, 18, 21, 19, 24, 12], 'uav_1': [3, 9, 2, 4, 14, 23], 'uav_2': [15, 0, 8, 22, 13], 'uav_3': [7, 6, 5, 16, 20]}`

## State 149 (HIGH) — arm FDecay seed 0 ep100 scene 93003 gate_step 41

- LLM UIDs: `8;15;13;17`; raw output: `{"uav_uids": {"uav_0": 8, "uav_1": 15, "uav_2": 13, "uav_3": 17}}`
- Greedy UIDs: `18;2;24;22`; Heuristic: `8;0;12;17`; Zone: `12;8;24;22`; Random: `1;0;21;15`
- ΔG: LLM **14.505**, greedy 0, sampled 10.666, random 17.515, heuristic 20.049, zone 9.480; best other 20.049 (heuristic)
- Reward components: throughput 5.977, security 0.822, delay 7.216, semantic_penalty 1.000, flight_energy_penalty 0.015, processed_task 7083850
- Physical: ΔSSR 0.1281, ΔThr 7.084 Mb, ΔDelay 0.0745 s, ΔEfly -13.99 J, ΔEcomp 256.44 J, ΔEndBacklog -7.067 Mb
- LLM chosen-feature percentiles: backlog 0.67, urgency 0.67, closeness 0.52, Eve-safety 0.25, SSR-proxy 0.26; in-zone 0.00; jammed UAV frac 0.25
- Environment: step 40/80, jammer power_ratio 0.75, jammed channel 3; UAV battery [90, 89, 90, 90]
- Responsibility zones: `{'uav_0': [12, 17, 15, 19, 21, 16, 23, 13, 18], 'uav_1': [8, 0, 7, 10, 4, 5, 2], 'uav_2': [20, 14, 1, 9, 24], 'uav_3': [11, 6, 3, 22]}`

## State 255 (HIGH) — arm FDecay seed 2 ep100 scene 93008 gate_step 41

- LLM UIDs: `24;5;16;20`; raw output: `{"uav_uids": {"uav_0": 24, "uav_1": 5, "uav_2": 16, "uav_3": 20}}`
- Greedy UIDs: `23;24;19;21`; Heuristic: `20;3;15;2`; Zone: `20;0;1;2`; Random: `12;7;9;19`
- ΔG: LLM **13.310**, greedy 0, sampled 12.750, random 14.020, heuristic 9.873, zone 10.050; best other 14.020 (random_legal)
- Reward components: throughput 5.828, security 2.219, delay 6.308, semantic_penalty -0.425, flight_energy_penalty -0.040, processed_task 6174304
- Physical: ΔSSR 0.1727, ΔThr 6.174 Mb, ΔDelay 0.0876 s, ΔEfly 37.86 J, ΔEcomp 166.85 J, ΔEndBacklog -6.015 Mb
- LLM chosen-feature percentiles: backlog 0.64, urgency 0.64, closeness 0.39, Eve-safety 0.90, SSR-proxy 0.48; in-zone 0.50; jammed UAV frac 0.25
- Environment: step 40/80, jammer power_ratio 0.75, jammed channel 3; UAV battery [87, 88, 89, 88]
- Responsibility zones: `{'uav_0': [1, 10, 12, 17, 18, 21, 23, 19, 24], 'uav_1': [20, 5, 16, 4, 14, 13], 'uav_2': [2, 6, 7, 8, 22], 'uav_3': [3, 15, 0, 9, 11]}`

## State 90 (LOW) — arm A seed 1 ep400 scene 93006 gate_step 1

- LLM UIDs: `14;24;8;13`; raw output: `{"uav_uids": {"uav_0": 14, "uav_1": 24, "uav_2": 8, "uav_3": 13}}`
- Greedy UIDs: `19;24;18;22`; Heuristic: `24;18;8;13`; Zone: `19;24;0;14`; Random: `4;11;3;1`
- ΔG: LLM **-13.603**, greedy 0, sampled -2.411, random -0.840, heuristic -11.592, zone -2.494; best other -0.840 (random_legal)
- Reward components: throughput -0.314, security -8.683, delay -0.242, semantic_penalty -4.980, flight_energy_penalty 0.040, processed_task -467632
- Physical: ΔSSR -0.9477, ΔThr -0.468 Mb, ΔDelay 0.0075 s, ΔEfly -38.66 J, ΔEcomp -47.90 J, ΔEndBacklog 0.379 Mb
- LLM chosen-feature percentiles: backlog 0.63, urgency 0.63, closeness 0.80, Eve-safety 0.48, SSR-proxy 0.43; in-zone 0.75; jammed UAV frac 0.25
- Environment: step 0/80, jammer power_ratio 0.0, jammed channel 0; UAV battery [100, 100, 100, 100]
- Responsibility zones: `{'uav_0': [19, 0, 5, 12], 'uav_1': [24, 15, 7], 'uav_2': [18, 8, 1, 4, 9, 2, 3, 11, 6], 'uav_3': [13, 20, 22, 14, 17, 23, 16, 21, 10]}`

## State 47 (LOW) — arm A seed 0 ep400 scene 93008 gate_step 41

- LLM UIDs: `11;24;13;8`; raw output: `{"uav_uids": {"uav_0": 11, "uav_1": 24, "uav_2": 13, "uav_3": 8}}`
- Greedy UIDs: `11;14;0;13`; Heuristic: `0;20;14;13`; Zone: `23;0;1;2`; Random: `9;20;15;8`
- ΔG: LLM **-6.865**, greedy 0, sampled -3.984, random -2.677, heuristic -6.971, zone -4.098; best other -2.677 (random_legal)
- Reward components: throughput -0.556, security -2.276, delay -1.010, semantic_penalty -3.221, flight_energy_penalty 0.178, processed_task -236726
- Physical: ΔSSR -0.2539, ΔThr -0.237 Mb, ΔDelay 0.0191 s, ΔEfly -169.88 J, ΔEcomp -62.49 J, ΔEndBacklog 0.403 Mb
- LLM chosen-feature percentiles: backlog 0.62, urgency 0.62, closeness 0.54, Eve-safety 0.65, SSR-proxy 0.34; in-zone 0.50; jammed UAV frac 0.25
- Environment: step 40/80, jammer power_ratio 0.75, jammed channel 3; UAV battery [87, 86, 90, 91]
- Responsibility zones: `{'uav_0': [11, 17, 12, 19, 1, 10, 21, 18, 24], 'uav_1': [0, 7, 13, 23, 16, 9], 'uav_2': [20, 3, 2, 22, 5], 'uav_3': [14, 4, 8, 15, 6]}`

## State 160 (LOW) — arm FDecay seed 0 ep200 scene 93001 gate_step 1

- LLM UIDs: `4;23;15;10`; raw output: `{"uav_uids": {"uav_0": 4, "uav_1": 23, "uav_2": 15, "uav_3": 10}}`
- Greedy UIDs: `23;24;14;18`; Heuristic: `23;21;20;18`; Zone: `4;8;14;20`; Random: `23;20;24;6`
- ΔG: LLM **-6.613**, greedy 0, sampled -1.966, random -2.279, heuristic 2.106, zone -4.167; best other 2.106 (heuristic)
- Reward components: throughput -2.581, security -3.384, delay 0.097, semantic_penalty -1.000, flight_energy_penalty 0.035, processed_task -2509745
- Physical: ΔSSR -0.4322, ΔThr -2.510 Mb, ΔDelay -0.0290 s, ΔEfly -33.77 J, ΔEcomp -84.41 J, ΔEndBacklog 2.725 Mb
- LLM chosen-feature percentiles: backlog 0.81, urgency 0.80, closeness 0.60, Eve-safety 0.32, SSR-proxy 0.41; in-zone 0.25; jammed UAV frac 0.25
- Environment: step 0/80, jammer power_ratio 0.0, jammed channel 3; UAV battery [100, 100, 100, 100]
- Responsibility zones: `{'uav_0': [23, 19, 16, 4, 7, 5, 1, 9, 11], 'uav_1': [21, 15, 24, 6, 2, 10, 8, 0], 'uav_2': [22, 14, 17, 3], 'uav_3': [20, 18, 13, 12]}`

## State 117 (NEAR-ZERO) — arm A seed 2 ep200 scene 93003 gate_step 41

- LLM UIDs: `24;6;13;8`; raw output: `{"uav_uids": {"uav_0": 24, "uav_1": 6, "uav_2": 13, "uav_3": 8}}`
- Greedy UIDs: `0;22;15;23`; Heuristic: `6;0;8;24`; Zone: `20;0;1;23`; Random: `6;9;20;0`
- ΔG: LLM **-0.010**, greedy 0, sampled -0.489, random -4.682, heuristic -3.990, zone 0.003; best other 0.003 (zone_soft)
- Reward components: throughput -0.037, security -0.834, delay 0.396, semantic_penalty 0.442, flight_energy_penalty 0.059, processed_task -161204
- Physical: ΔSSR -0.0648, ΔThr -0.161 Mb, ΔDelay 0.0081 s, ΔEfly -56.63 J, ΔEcomp -30.34 J, ΔEndBacklog 0.556 Mb
- LLM chosen-feature percentiles: backlog 0.68, urgency 0.68, closeness 0.55, Eve-safety 0.38, SSR-proxy 0.35; in-zone 0.50; jammed UAV frac 0.25
- Environment: step 40/80, jammer power_ratio 0.75, jammed channel 1; UAV battery [84, 87, 87, 88]
- Responsibility zones: `{'uav_0': [24, 4, 19, 5, 18, 2, 16, 13, 21], 'uav_1': [6, 9, 12, 15, 7, 14], 'uav_2': [8, 1, 11, 3, 17], 'uav_3': [0, 10, 20, 22, 23]}`

## State 282 (NEAR-ZERO) — arm FDecay seed 2 ep400 scene 93006 gate_step 1

- LLM UIDs: `14;23;8;19`; raw output: `{"uav_uids": {"uav_0": 14, "uav_1": 23, "uav_2": 8, "uav_3": 19}}`
- Greedy UIDs: `18;24;8;13`; Heuristic: `24;18;8;13`; Zone: `19;24;0;14`; Random: `6;0;15;18`
- ΔG: LLM **-0.093**, greedy 0, sampled 3.419, random 1.344, heuristic -1.487, zone 11.074; best other 11.074 (zone_soft)
- Reward components: throughput 0.594, security -0.473, delay 0.381, semantic_penalty -0.563, flight_energy_penalty 0.034, processed_task 231378
- Physical: ΔSSR 0.0171, ΔThr 0.231 Mb, ΔDelay -0.0000 s, ΔEfly -32.94 J, ΔEcomp 14.56 J, ΔEndBacklog -0.266 Mb
- LLM chosen-feature percentiles: backlog 0.77, urgency 0.74, closeness 0.55, Eve-safety 0.56, SSR-proxy 0.41; in-zone 0.25; jammed UAV frac 0.25
- Environment: step 0/80, jammer power_ratio 0.0, jammed channel 0; UAV battery [100, 100, 100, 100]
- Responsibility zones: `{'uav_0': [19, 0, 5, 12], 'uav_1': [24, 15, 7], 'uav_2': [18, 8, 1, 4, 9, 2, 3, 11, 6], 'uav_3': [13, 20, 22, 14, 17, 23, 16, 21, 10]}`

## State 128 (NEAR-ZERO) — arm A seed 2 ep400 scene 93001 gate_step 1

- LLM UIDs: `4;23;10;15`; raw output: `{"uav_uids": {"uav_0": 4, "uav_1": 23, "uav_2": 10, "uav_3": 15}}`
- Greedy UIDs: `23;24;14;18`; Heuristic: `23;21;20;18`; Zone: `4;8;14;20`; Random: `11;22;1;15`
- ΔG: LLM **-0.147**, greedy 0, sampled 1.958, random 0.567, heuristic -0.474, zone 0.441; best other 1.958 (mappo_sampled)
- Reward components: throughput 0.480, security -0.772, delay -0.249, semantic_penalty 0.500, flight_energy_penalty -0.043, processed_task 517888
- Physical: ΔSSR -0.0920, ΔThr 0.518 Mb, ΔDelay 0.0030 s, ΔEfly 41.41 J, ΔEcomp 24.97 J, ΔEndBacklog -0.310 Mb
- LLM chosen-feature percentiles: backlog 0.81, urgency 0.80, closeness 0.60, Eve-safety 0.32, SSR-proxy 0.49; in-zone 0.25; jammed UAV frac 0.25
- Environment: step 0/80, jammer power_ratio 0.0, jammed channel 3; UAV battery [100, 100, 100, 100]
- Responsibility zones: `{'uav_0': [23, 19, 16, 4, 7, 5, 1, 9, 11], 'uav_1': [21, 15, 24, 6, 2, 10, 8, 0], 'uav_2': [22, 14, 17, 3], 'uav_3': [20, 18, 13, 12]}`

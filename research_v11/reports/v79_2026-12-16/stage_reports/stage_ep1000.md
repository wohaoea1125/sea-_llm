# v79 阶段快照：ep1000

说明：单 seed 初步观察，不是最终统计结论；所有组共享 ep1–200 历史前缀（A 来自 v77 A，F/F-Off/F-Decay 来自 v78 F，D 来自 v78 D，C 来自 v77 C），ep200 为 warm-start 分支点，F-Decay 在 ep500 教师退出。

## 1. 在线训练（截至 ep1000，最后100集均值）

| arm    |   last_ep |   mean_last100 |   mean_201_to_stage |   ssr_last100 |   thr_last100 |   soj_last100 |   compl_last100 |   efly_last100 |   backlog_last100 |
|:-------|----------:|---------------:|--------------------:|--------------:|--------------:|--------------:|----------------:|---------------:|------------------:|
| A      |      1000 |        136.957 |              63.459 |         1.620 |       377.424 |         5.149 |           0.941 |      37124.539 |            22.324 |
| F      |      1000 |        157.168 |              94.832 |         1.501 |       377.556 |         5.269 |           0.940 |      26255.823 |            22.627 |
| FOff   |      1000 |        143.477 |              89.793 |         1.386 |       377.873 |         5.173 |           0.942 |      32781.031 |            21.950 |
| FDecay |      1000 |        146.300 |              91.148 |         1.473 |       377.821 |         5.203 |           0.940 |      32878.639 |            22.579 |
| D      |      1000 |        162.213 |             108.192 |         1.531 |       378.018 |         5.197 |           0.941 |      27753.274 |            22.330 |
| C      |      1000 |        161.764 |             102.546 |         1.524 |       378.125 |         5.149 |           0.942 |      30426.087 |            21.875 |

- F 最近100集：gate_events 均值 2.00/ep，accept_rate 0.460，extra_sim_steps 4000，effective_distill_loss 均值 0.1222
- FDecay 最近100集：gate_events 均值 0.00/ep，accept_rate nan，extra_sim_steps 0，effective_distill_loss 均值 0.0000
- C 最近100集：gate_events 均值 2.00/ep，accept_rate 0.530，extra_sim_steps 4000，effective_distill_loss 均值 0.4360
- D 最近100集：gate_events 均值 2.00/ep，accept_rate 1.000，extra_sim_steps 0，effective_distill_loss 均值 0.5189

## 2. 固定场景评估（teacher-removed greedy，48 配对种子，reward 均值）

| arm    |   1000 |
|:-------|-------:|
| A      | 287.32 |
| C      | 230.88 |
| D      | 228.74 |
| F      | 244.92 |
| FDecay | 272.81 |
| FOff   | 281.04 |

## 3. 固定场景评估（teacher-removed stochastic，48 配对种子，reward 均值）

| arm    |   1000 |
|:-------|-------:|
| A      | 154.5  |
| C      | 166.62 |
| D      | 164.19 |
| F      | 162.32 |
| FDecay | 154.04 |
| FOff   | 157.39 |

## 4. 固定场景评估（mixed UE-stochastic + continuous-deterministic，48 配对种子，reward 均值）

| arm    |   1000 |
|:-------|-------:|
| A      | 206.8  |
| C      | 194.74 |
| D      | 189.2  |
| F      | 194.55 |
| FDecay | 191.87 |
| FOff   | 197.16 |

# v81 DeployGate ep100–500 工程筛选结果

- DeployGate eval raw: `D:\LLM_MAPPO-main\research_v11\reports\v81_2026-12-18\deploygate_eval\raw_eval_main_greedy_screen.csv`
- 预锁规则: `D:\LLM_MAPPO-main\research_v11\reports\v81_2026-12-18\deploygate_eval\screen_criteria_prereg.json`

| 指标 | A (v80) | FDecay (v80) | DeployGate (v81) |
|---|---:|---:|---:|
| ep100–500 greedy AUC (trapezoid, main48, 3-seed mean) | -34.63 | -189.30 | -128.72 |
| ep500 greedy reward (3-seed mean) | 243.73 | 171.39 | 206.71 |
| ep500 SSR (3-seed mean) | 1.4249 | 1.5555 | 1.5520 |
| ep500 deadline delay s (3-seed mean) | 0.6283 | 0.5895 | 0.6108 |
| extra sim steps ep1–500 (mean) | — | 19960 | 19960 |

阈值 = FDecay AUC + 0.5*(A−FDecay) = -111.96；DeployGate AUC = -128.72。
每 seed 配对 AUC 差 (DeployGate−FDecay): seed0 +73.57, seed1 +32.13, seed2 +76.04（正 3/3）。

| 条件 | 结果 |
|---|---|
| c1 AUC 消除至少一半差距 | FAIL |
| c2 ≥2/3 seed 配对 AUC 改善 | PASS |
| c3 ep500 均值超 FDecay | PASS |
| c4 SSR/delay 无严重退化 | FAIL |
| c5 门控模拟预算不增加 | PASS |

**决策: STOP_AT_500**（all_pass=False）

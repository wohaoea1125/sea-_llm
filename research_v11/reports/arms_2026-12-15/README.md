# α 调度三臂收敛对比（2026-12-15）

由 `scripts/plot_arms_2026-12-15.py` 生成。口径：每集奖励（T=80 未变），50 集滑动均值。

- `reward_convergence_alpha_schedule.png`：四联图（收敛 / 相对 v53 的差 / α 实测轨迹 / 末段奖励-能耗）
- `arm_metrics.csv`：低谷、坑面积、负窗口、末 200 奖励/SSR/吞吐/能耗/soj、达 169.39 集数
- `b_paired_seeds.csv`：B 三 seed 与同 seed v53 的配对差
- `c_verdict.csv`：§72 预注册判据 M0–M4 的裁决

注意：mutex 臂（§71）的对照是 w_r042，不是 v53 seed0，图中只作参考，不参与本表裁决。

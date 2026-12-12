# research_v11 训练进度巡检记录

每次巡检一行一个快照，最新在最下方。

```
=== research_v11 progress  2026-12-09 14:29 ===
== v34_r4_scaled_nok_150_frozen_seed0  (43/150 episodes)
  last50 : k= 10.66  sim=0.9026  SSR=1.439  soj=8.021  thr=354.4  blg=45.38  comp=0.8835
  last200: k= 10.66  sim=0.9026  SSR=1.439  soj=8.021  thr=354.4  blg=45.38  comp=0.8835
  STATE  : RUNNING  43/150 (28.7%)  0.034 min/ep  ETA ~14:32

== v34_r2_nobeta_dly_opt_150_frozen_seed0  (44/150 episodes)
  last50 : k= 10.58  sim=0.9045  SSR=1.522  soj=7.972  thr=356.1  blg=44.26  comp=0.8864
  last200: k= 10.58  sim=0.9045  SSR=1.522  soj=7.972  thr=356.1  blg=44.26  comp=0.8864
  STATE  : RUNNING  44/150 (29.3%)  0.034 min/ep  ETA ~14:32

== v33_beta4_delay08_120_seed0  (120/600 episodes)
  last50 : k= 11.53  sim=0.9104  SSR=1.403  soj=4.397  thr=382.4  blg=18.06  comp=0.9522
  last200: k= 11.07  sim=0.9059  SSR=1.418  soj=4.354  thr=382.3  blg=17.84  comp=0.9526
  STATE  : STALLED  120/600 (20.0%)  CSV 已 182 min 无写入  (进程已退出)

== v33_beta0_delay01_120_seed0  (120/600 episodes)
  last50 : k= 11.37  sim=0.9078  SSR=1.377  soj=8.258  thr=349.9  blg=49.23  comp=0.8737
  last200: k= 10.99  sim=0.9056  SSR=1.440  soj=8.113  thr=352.1  blg=47.49  comp=0.8784
  STATE  : STALLED  120/600 (20.0%)  CSV 已 182 min 无写入  (进程已退出)

== r4_scaled_nok_2000_seed0  (92/2000 episodes)
  last50 : k= 10.70  sim=0.9180  SSR=1.330  soj=7.684  thr=357.1  blg=42.89  comp=0.8896
  last200: k= 10.62  sim=0.9189  SSR=1.347  soj=7.718  thr=356.9  blg=43.11  comp=0.8891
  STATE  : STALLED  92/2000 (4.6%)  CSV 已 186 min 无写入  (进程已退出)

== r2_nobeta_dly_opt_2000_seed0  (75/2000 episodes)
  last50 : k= 10.87  sim=0.9191  SSR=1.277  soj=7.804  thr=355.2  blg=44.58  comp=0.8857
  last200: k= 10.78  sim=0.9196  SSR=1.311  soj=7.749  thr=355.7  blg=44.13  comp=0.8869
  STATE  : STALLED  75/2000 (3.8%)  CSV 已 186 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 15:30 ===
== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : RUNNING  600/2000 (30.0%)  0.035 min/ep  ETA ~16:19

== v39_ue_head_beta0_600_seed0  (600/2000 episodes)
  last50 : k= 11.19  sim=0.9066  SSR=1.403  soj=5.819  thr=373.8  blg=25.70  comp=0.9320
  last200: k= 11.05  sim=0.9053  SSR=1.390  soj=5.966  thr=373.6  blg=26.55  comp=0.9303
  STATE  : RUNNING  600/2000 (30.0%)  0.035 min/ep  ETA ~16:19

== v38_ue_head_150_frozen_seed0  (150/2000 episodes)
  last50 : k= 10.63  sim=0.9014  SSR=1.418  soj=7.741  thr=358.2  blg=42.40  comp=0.8914
  last200: k= 10.56  sim=0.9024  SSR=1.458  soj=7.813  thr=356.8  blg=43.36  comp=0.8887
  STATE  : STALLED  150/2000 (7.5%)  CSV 已 25 min 无写入  (进程已退出)

== v37_r4_nok_2000_seed0  (7/2000 episodes)
  last50 : k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  last200: k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  STATE  : STALLED  7/2000 (0.3%)  CSV 已 36 min 无写入  (进程已退出)

== v36_beta4_r2_nobeta_dly_opt_200_frozen_seed0  (200/2000 episodes)
  last50 : k= 13.48  sim=0.9173  SSR=1.135  soj=4.447  thr=382.0  blg=18.29  comp=0.9509
  last200: k= 12.28  sim=0.9132  SSR=1.259  soj=4.380  thr=382.5  blg=17.78  comp=0.9523
  STATE  : STALLED  200/2000 (10.0%)  CSV 已 40 min 无写入  (进程已退出)

== v36_beta4_r4_scaled_nok_200_frozen_seed0  (200/2000 episodes)
  last50 : k= 11.24  sim=0.9044  SSR=1.375  soj=4.360  thr=382.5  blg=17.55  comp=0.9535
  last200: k= 10.87  sim=0.9029  SSR=1.396  soj=4.343  thr=382.5  blg=17.52  comp=0.9532
  STATE  : STALLED  200/2000 (10.0%)  CSV 已 40 min 无写入  (进程已退出)

== v35_r4_nok_2000_seed0  (6/2000 episodes)
  last50 : k= 10.45  sim=0.9061  SSR=1.650  soj=7.777  thr=355.4  blg=45.59  comp=0.8831
  last200: k= 10.45  sim=0.9061  SSR=1.650  soj=7.777  thr=355.4  blg=45.59  comp=0.8831
  STATE  : STALLED  6/2000 (0.3%)  CSV 已 51 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 15:51 ===
== v40_routeA_attn_2000_seed0  (40/2000 episodes)
  last50 : k= 10.53  sim=0.9167  SSR=1.272  soj=7.710  thr=357.7  blg=42.32  comp=0.8913
  last200: k= 10.53  sim=0.9167  SSR=1.272  soj=7.710  thr=357.7  blg=42.32  comp=0.8913
  STATE  : RUNNING  40/2000 (2.0%)  0.032 min/ep  ETA ~16:54

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 23 min 无写入  (进程已退出)

== v39_ue_head_beta0_600_seed0  (600/2000 episodes)
  last50 : k= 11.19  sim=0.9066  SSR=1.403  soj=5.819  thr=373.8  blg=25.70  comp=0.9320
  last200: k= 11.05  sim=0.9053  SSR=1.390  soj=5.966  thr=373.6  blg=26.55  comp=0.9303
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 23 min 无写入  (进程已退出)

== v38_ue_head_150_frozen_seed0  (150/2000 episodes)
  last50 : k= 10.63  sim=0.9014  SSR=1.418  soj=7.741  thr=358.2  blg=42.40  comp=0.8914
  last200: k= 10.56  sim=0.9024  SSR=1.458  soj=7.813  thr=356.8  blg=43.36  comp=0.8887
  STATE  : STALLED  150/2000 (7.5%)  CSV 已 46 min 无写入  (进程已退出)

== v37_r4_nok_2000_seed0  (7/2000 episodes)
  last50 : k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  last200: k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  STATE  : STALLED  7/2000 (0.3%)  CSV 已 58 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 16:04 ===
== v40_routeA_attn_2000_seed0  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : RUNNING  484/2000 (24.2%)  0.029 min/ep  ETA ~16:48

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 36 min 无写入  (进程已退出)

== v39_ue_head_beta0_600_seed0  (600/2000 episodes)
  last50 : k= 11.19  sim=0.9066  SSR=1.403  soj=5.819  thr=373.8  blg=25.70  comp=0.9320
  last200: k= 11.05  sim=0.9053  SSR=1.390  soj=5.966  thr=373.6  blg=26.55  comp=0.9303
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 36 min 无写入  (进程已退出)

== v38_ue_head_150_frozen_seed0  (150/2000 episodes)
  last50 : k= 10.63  sim=0.9014  SSR=1.418  soj=7.741  thr=358.2  blg=42.40  comp=0.8914
  last200: k= 10.56  sim=0.9024  SSR=1.458  soj=7.813  thr=356.8  blg=43.36  comp=0.8887
  STATE  : STALLED  150/2000 (7.5%)  CSV 已 59 min 无写入  (进程已退出)

== v37_r4_nok_2000_seed0  (7/2000 episodes)
  last50 : k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  last200: k= 10.48  sim=0.9029  SSR=1.562  soj=7.891  thr=355.2  blg=45.39  comp=0.8834
  STATE  : STALLED  7/2000 (0.3%)  CSV 已 70 min 无写入  (进程已退出)
```

## 2026-12-09 16:05 巡检补充：v39 固定评测的 seed 块口径裂缝（已修）

- 现象：`runs/v39_ue_head_beta0_600_seed0_fixed_eval/` 里 ep00000 与 ep00600 用 `Global seed = 98000`
  （98000–98029），而 ep00100–ep00500 用 `Global seed = 10000`（10000–10029）。跨块不可比。
- 同 ckpt600、同冻结干扰机（v23 ep2000）、30 集：seed 98000 块 soj **5.684** / thr **374.1**；
  seed 10000 块 soj **3.728**（sem 0.026，range 3.463–3.988）/ thr **385.5**。→ 块效应 ≈ +1.96 s（+52%）。
- 因此 PROGRESS 早前"ep600 退化到 5.68"是**假象**；3.72/385.6 的基准结论成立。
- 重评产物：`runs/_feval_v39b0_ep600_s10000/`（--eval-seed 10000 --eval-episodes 30 --checkpoint-episodes 600）。
- 铁律补充：阶段曲线必须固定 seed 块，否则不许解读某 ckpt 的"退化"。

```
=== research_v11 progress  2026-12-09 16:34 ===
== v40_routeA_attn_2000_seed0  (372/2000 episodes)
  last50 : k= 11.14  sim=0.9101  SSR=1.436  soj=6.399  thr=370.8  blg=29.43  comp=0.9235
  last200: k= 11.19  sim=0.9107  SSR=1.409  soj=6.810  thr=367.2  blg=32.82  comp=0.9147
  STATE  : RUNNING  372/2000 (18.6%)  0.029 min/ep  ETA ~17:21

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 65 min 无写入  (进程已退出)

== v39_ue_head_beta0_600_seed0  (600/2000 episodes)
  last50 : k= 11.19  sim=0.9066  SSR=1.403  soj=5.819  thr=373.8  blg=25.70  comp=0.9320
  last200: k= 11.05  sim=0.9053  SSR=1.390  soj=5.966  thr=373.6  blg=26.55  comp=0.9303
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 65 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 17:33 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 125 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 17:39 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 130 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 18:42 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 194 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 19:44 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 255 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 20:47 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 319 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 21:50 ===
== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min

== _aborted_v40_484eps  (484/2000 episodes)
  last50 : k= 11.29  sim=0.9112  SSR=1.413  soj=6.075  thr=373.2  blg=27.17  comp=0.9292
  last200: k= 11.24  sim=0.9106  SSR=1.414  soj=6.303  thr=371.2  blg=28.78  comp=0.9249
  STATE  : FINISHED in 0.0 min

== v39_ue_head_beta4_600_seed0  (600/2000 episodes)
  last50 : k= 11.20  sim=0.9021  SSR=1.296  soj=4.363  thr=382.5  blg=17.82  comp=0.9524
  last200: k= 11.12  sim=0.9028  SSR=1.338  soj=4.335  thr=382.4  blg=17.72  comp=0.9529
  STATE  : STALLED  600/2000 (30.0%)  CSV 已 381 min 无写入  (进程已退出)
```

```
=== research_v11 progress  2026-12-09 22:53 ===
== v42_efly_w05_600_seed0  (168/600 episodes)
  last50 : k= 10.61  sim=0.9155  SSR=1.478  soj=7.465  thr=359.7  blg=39.89  comp=0.8973
  last200: k= 10.52  sim=0.9152  SSR=1.401  soj=7.596  thr=358.4  blg=41.65  comp=0.8929
  STATE  : RUNNING  168/600 (28.0%)  0.034 min/ep  ETA ~23:08

== v42_efly_w10_600_seed0  (169/600 episodes)
  last50 : k=  9.87  sim=0.9104  SSR=1.614  soj=7.482  thr=359.2  blg=40.60  comp=0.8956
  last200: k= 10.17  sim=0.9128  SSR=1.462  soj=7.597  thr=358.8  blg=41.27  comp=0.8937
  STATE  : RUNNING  169/600 (28.2%)  0.034 min/ep  ETA ~23:08

== _probe_rule_98000  (24/24 episodes)
  last50 : k= 10.64  sim=0.9008  SSR=1.456  soj=3.986  thr=383.7  blg=16.06  comp=0.9575
  last200: k= 10.64  sim=0.9008  SSR=1.456  soj=3.986  thr=383.7  blg=16.06  comp=0.9575
  STATE  : FINISHED in 0.0 min

== v41_div0_600_seed2  (600/600 episodes)
  last50 : k= 10.80  sim=0.9080  SSR=1.463  soj=5.465  thr=375.8  blg=24.34  comp=0.9361
  last200: k= 10.74  sim=0.9069  SSR=1.425  soj=5.715  thr=374.5  blg=25.58  comp=0.9331
  STATE  : FINISHED in 23.0 min

== v41_div0_600_seed1  (600/600 episodes)
  last50 : k= 10.76  sim=0.9111  SSR=1.544  soj=5.485  thr=376.9  blg=23.41  comp=0.9384
  last200: k= 10.79  sim=0.9096  SSR=1.501  soj=5.634  thr=375.9  blg=24.47  comp=0.9355
  STATE  : FINISHED in 23.0 min

== v41_div0_600_seed0  (600/600 episodes)
  last50 : k=  9.41  sim=0.8927  SSR=1.681  soj=5.402  thr=376.2  blg=23.42  comp=0.9382
  last200: k=  9.63  sim=0.8972  SSR=1.628  soj=5.538  thr=375.6  blg=24.31  comp=0.9363
  STATE  : FINISHED in 23.0 min

== v40_routeA_attn_2000_seed0  (2000/2000 episodes)
  last50 : k=  9.84  sim=0.8978  SSR=1.560  soj=5.258  thr=377.2  blg=22.44  comp=0.9405
  last200: k=  9.92  sim=0.8991  SSR=1.545  soj=5.252  thr=377.4  blg=22.42  comp=0.9407
  STATE  : FINISHED in 60.5 min
```

```
=== research_v11 progress  2026-12-09 23:56 ===
== v43_efly_w10_1000_seed2  (1000/1000 episodes)
  last50 : k= 10.66  sim=0.9091  SSR=1.509  soj=5.280  thr=377.4  blg=22.49  comp=0.9403
  last200: k= 10.72  sim=0.9111  SSR=1.504  soj=5.317  thr=377.1  blg=22.83  comp=0.9396
  STATE  : FINISHED in 38.5 min

== v43_efly_w10_1000_seed1  (1000/1000 episodes)
  last50 : k= 10.31  sim=0.9065  SSR=1.535  soj=4.985  thr=378.6  blg=21.69  comp=0.9433
  last200: k= 10.48  sim=0.9076  SSR=1.521  soj=5.047  thr=378.3  blg=21.89  comp=0.9425
  STATE  : FINISHED in 38.5 min

== v43_efly_w10_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.76  sim=0.9097  SSR=1.458  soj=5.006  thr=378.7  blg=21.36  comp=0.9431
  last200: k= 10.97  sim=0.9097  SSR=1.427  soj=5.072  thr=378.6  blg=21.52  comp=0.9430
  STATE  : FINISHED in 38.5 min

== _smoke_llm_a50  (20/20 episodes)
  last50 : k= 10.41  sim=0.9284  SSR=1.369  soj=10.117  thr=328.0  blg=72.05  comp=0.8161
  last200: k= 10.41  sim=0.9284  SSR=1.369  soj=10.117  thr=328.0  blg=72.05  comp=0.8161
  llm    : plans=41  fallback=0  denied=0  (2.05 plans/ep)
  STATE  : FINISHED in 3.9 min

== _smoke_llm_a10  (20/20 episodes)
  last50 : k= 10.43  sim=0.9192  SSR=1.388  soj=7.667  thr=354.1  blg=45.12  comp=0.8841
  last200: k= 10.43  sim=0.9192  SSR=1.388  soj=7.667  thr=354.1  blg=45.12  comp=0.8841
  llm    : plans=41  fallback=0  denied=0  (2.05 plans/ep)
  STATE  : FINISHED in 3.9 min

== _smoke_llm_a30  (20/20 episodes)
  last50 : k= 10.48  sim=0.9258  SSR=1.344  soj=8.535  thr=343.8  blg=56.19  comp=0.8564
  last200: k= 10.48  sim=0.9258  SSR=1.344  soj=8.535  thr=343.8  blg=56.19  comp=0.8564
  llm    : plans=41  fallback=0  denied=0  (2.05 plans/ep)
  STATE  : FINISHED in 3.8 min

== v42_efly_w05_600_seed0  (600/600 episodes)
  last50 : k= 10.75  sim=0.9108  SSR=1.568  soj=5.416  thr=377.1  blg=23.43  comp=0.9384
  last200: k= 10.74  sim=0.9110  SSR=1.551  soj=5.547  thr=375.9  blg=24.24  comp=0.9363
  STATE  : FINISHED in 21.4 min

== v42_efly_w10_600_seed0  (600/600 episodes)
  last50 : k= 10.69  sim=0.9066  SSR=1.436  soj=5.456  thr=375.7  blg=23.90  comp=0.9372
  last200: k= 10.37  sim=0.9072  SSR=1.537  soj=5.680  thr=374.9  blg=25.02  comp=0.9345
  STATE  : FINISHED in 21.4 min
```

```
=== research_v11 progress  2026-12-10 01:02 ===
== v45_w0_1000_seed2  (292/1000 episodes)
  last50 : k= 10.98  sim=0.9102  SSR=1.416  soj=6.566  thr=368.4  blg=31.80  comp=0.9173
  last200: k= 10.91  sim=0.9125  SSR=1.367  soj=7.150  thr=363.5  blg=36.47  comp=0.9056
  STATE  : RUNNING  292/1000 (29.2%)  0.037 min/ep  ETA ~01:29

== v45_w0_1000_seed1  (297/1000 episodes)
  last50 : k= 10.10  sim=0.9073  SSR=1.619  soj=6.537  thr=369.2  blg=31.31  comp=0.9190
  last200: k= 10.15  sim=0.9100  SSR=1.531  soj=7.092  thr=364.3  blg=36.06  comp=0.9069
  STATE  : RUNNING  297/1000 (29.7%)  0.037 min/ep  ETA ~01:28

== v46_llm_anneal_1000_seed0  (35/1000 episodes)
  last50 : k= 10.41  sim=0.9231  SSR=1.393  soj=8.678  thr=345.0  blg=54.93  comp=0.8598
  last200: k= 10.41  sim=0.9231  SSR=1.393  soj=8.678  thr=345.0  blg=54.93  comp=0.8598
  llm    : plans=72  fallback=0  denied=0  (2.06 plans/ep)
  STATE  : RUNNING  35/1000 (3.5%)  0.224 min/ep  ETA ~04:38

== _aborted_v44_a10_290eps  (244/1000 episodes)
  last50 : k= 11.04  sim=0.9279  SSR=1.749  soj=8.396  thr=347.7  blg=52.47  comp=0.8659
  last200: k= 10.73  sim=0.9260  SSR=1.664  soj=8.255  thr=349.8  blg=50.24  comp=0.8714
  STATE  : FINISHED in 0.0 min

== _aborted_v44_a30_230eps  (230/1000 episodes)
  last50 : k= 10.41  sim=0.9292  SSR=1.963  soj=9.535  thr=325.6  blg=75.06  comp=0.8096
  last200: k= 10.31  sim=0.9250  SSR=1.741  soj=9.395  thr=331.2  blg=68.94  comp=0.8244
  STATE  : FINISHED in 0.0 min

== v45_w0_1000_seed0  (1000/1000 episodes)
  last50 : k= 11.05  sim=0.9092  SSR=1.458  soj=4.957  thr=378.8  blg=21.04  comp=0.9441
  last200: k= 11.01  sim=0.9081  SSR=1.418  soj=4.981  thr=378.8  blg=21.21  comp=0.9438
  STATE  : DONE  1000/1000 (100%)  CSV 完整，日志缺 [END] 行

== _smoke_alpha_anneal  (3/3 episodes)
  last50 : k= 10.39  sim=0.9171  SSR=1.289  soj=7.588  thr=357.6  blg=44.51  comp=0.8877
  last200: k= 10.39  sim=0.9171  SSR=1.289  soj=7.588  thr=357.6  blg=44.51  comp=0.8877
  STATE  : FINISHED in 0.1 min

== _smoke_alpha_const  (3/3 episodes)
  last50 : k= 10.39  sim=0.9171  SSR=1.289  soj=7.588  thr=357.6  blg=44.51  comp=0.8877
  last200: k= 10.39  sim=0.9171  SSR=1.289  soj=7.588  thr=357.6  blg=44.51  comp=0.8877
  STATE  : FINISHED in 0.1 min
```

```
=== research_v11 progress  2026-12-10 02:07 ===
== v48_efly_w05_1000_seed2  (66/1000 episodes)
  last50 : k= 10.60  sim=0.9181  SSR=1.373  soj=7.558  thr=358.7  blg=41.44  comp=0.8934
  last200: k= 10.59  sim=0.9177  SSR=1.344  soj=7.578  thr=358.3  blg=41.83  comp=0.8925
  STATE  : RUNNING  66/1000 (6.6%)  0.060 min/ep  ETA ~03:03

== v48_efly_w05_1000_seed1  (67/1000 episodes)
  last50 : k= 10.67  sim=0.9166  SSR=1.229  soj=7.476  thr=358.4  blg=41.75  comp=0.8929
  last200: k= 10.60  sim=0.9178  SSR=1.232  soj=7.538  thr=358.5  blg=41.79  comp=0.8927
  STATE  : RUNNING  67/1000 (6.7%)  0.059 min/ep  ETA ~03:03

== v47_efly_w20_1000_seed1  (140/1000 episodes)
  last50 : k= 10.20  sim=0.9151  SSR=1.530  soj=7.546  thr=358.7  blg=41.29  comp=0.8937
  last200: k= 10.29  sim=0.9148  SSR=1.405  soj=7.559  thr=358.5  blg=41.39  comp=0.8934
  STATE  : RUNNING  140/1000 (14.0%)  0.048 min/ep  ETA ~02:49

== v47_efly_w20_1000_seed0  (141/1000 episodes)
  last50 : k= 10.23  sim=0.9114  SSR=1.484  soj=7.610  thr=358.7  blg=41.96  comp=0.8924
  last200: k= 10.28  sim=0.9143  SSR=1.420  soj=7.643  thr=358.2  blg=42.17  comp=0.8920
  STATE  : RUNNING  141/1000 (14.1%)  0.048 min/ep  ETA ~02:48

== v48_efly_w05_1000_seed0  (66/1000 episodes)
  last50 : k= 10.30  sim=0.9151  SSR=1.376  soj=7.655  thr=357.8  blg=42.43  comp=0.8907
  last200: k= 10.34  sim=0.9166  SSR=1.366  soj=7.638  thr=357.7  blg=42.52  comp=0.8906
  STATE  : RUNNING  66/1000 (6.6%)  0.060 min/ep  ETA ~03:03

== v47_efly_w20_1000_seed2  (139/1000 episodes)
  last50 : k= 10.08  sim=0.9098  SSR=1.413  soj=7.572  thr=359.0  blg=40.97  comp=0.8942
  last200: k= 10.29  sim=0.9127  SSR=1.321  soj=7.622  thr=358.5  blg=41.75  comp=0.8926
  STATE  : RUNNING  139/1000 (13.9%)  0.049 min/ep  ETA ~02:49

== _aborted_v46_anneal_287eps  (288/1000 episodes)
  last50 : k= 10.30  sim=0.9294  SSR=2.071  soj=9.572  thr=320.7  blg=79.51  comp=0.7979
  last200: k=  9.95  sim=0.9247  SSR=1.984  soj=9.409  thr=328.4  blg=71.62  comp=0.8178
  STATE  : FINISHED in 0.0 min

== v45_w0_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.21  sim=0.9146  SSR=1.426  soj=5.237  thr=377.5  blg=22.34  comp=0.9409
  last200: k= 11.26  sim=0.9124  SSR=1.393  soj=5.300  thr=377.1  blg=22.71  comp=0.9400
  STATE  : FINISHED in 36.9 min

== v45_w0_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.79  sim=0.9046  SSR=1.587  soj=4.993  thr=378.1  blg=22.25  comp=0.9419
  last200: k= 10.02  sim=0.9061  SSR=1.557  soj=5.065  thr=378.4  blg=21.88  comp=0.9425
  STATE  : FINISHED in 36.9 min

== _aborted_v44_a10_290eps  (244/1000 episodes)
  last50 : k= 11.04  sim=0.9279  SSR=1.749  soj=8.396  thr=347.7  blg=52.47  comp=0.8659
  last200: k= 10.73  sim=0.9260  SSR=1.664  soj=8.255  thr=349.8  blg=50.24  comp=0.8714
  STATE  : FINISHED in 0.0 min
```

```
=== research_v11 progress  2026-12-10 03:12 ===
== v50_entanneal_1000_seed1  (104/1000 episodes)
  last50 : k= 10.37  sim=0.9121  SSR=1.394  soj=7.602  thr=358.2  blg=42.08  comp=0.8914
  last200: k= 10.41  sim=0.9153  SSR=1.367  soj=7.563  thr=358.5  blg=41.56  comp=0.8929
  STATE  : RUNNING  104/1000 (10.4%)  0.083 min/ep  ETA ~04:26

== v50_entanneal_1000_seed2  (101/1000 episodes)
  last50 : k= 10.29  sim=0.9158  SSR=1.397  soj=7.562  thr=358.2  blg=41.92  comp=0.8920
  last200: k= 10.42  sim=0.9159  SSR=1.309  soj=7.597  thr=358.3  blg=41.87  comp=0.8923
  STATE  : RUNNING  101/1000 (10.1%)  0.085 min/ep  ETA ~04:28

== v50_entanneal_1000_seed0  (103/1000 episodes)
  last50 : k= 10.44  sim=0.9119  SSR=1.336  soj=7.654  thr=358.3  blg=41.70  comp=0.8927
  last200: k= 10.38  sim=0.9142  SSR=1.330  soj=7.662  thr=358.3  blg=41.80  comp=0.8924
  STATE  : RUNNING  103/1000 (10.3%)  0.083 min/ep  ETA ~04:27

== v49_llm_decay40_1000_seed0  (240/1000 episodes)
  last50 : k= 10.17  sim=0.9244  SSR=1.843  soj=7.542  thr=360.8  blg=39.17  comp=0.8984
  last200: k= 10.29  sim=0.9244  SSR=1.721  soj=7.816  thr=354.6  blg=45.62  comp=0.8831
  llm    : plans=483  fallback=0  denied=0  (2.01 plans/ep)
  STATE  : RUNNING  240/1000 (24.0%)  0.259 min/ep  ETA ~06:29

== v48_efly_w05_1000_seed2  (1000/1000 episodes)
  last50 : k= 10.47  sim=0.9044  SSR=1.481  soj=4.995  thr=378.1  blg=21.88  comp=0.9427
  last200: k= 10.63  sim=0.9073  SSR=1.468  soj=4.950  thr=378.9  blg=21.07  comp=0.9443
  STATE  : FINISHED in 65.0 min

== v48_efly_w05_1000_seed1  (1000/1000 episodes)
  last50 : k= 10.92  sim=0.9090  SSR=1.432  soj=4.913  thr=379.1  blg=21.06  comp=0.9445
  last200: k= 10.75  sim=0.9084  SSR=1.454  soj=4.968  thr=378.9  blg=21.23  comp=0.9440
  STATE  : FINISHED in 65.0 min

== v48_efly_w05_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.88  sim=0.9137  SSR=1.483  soj=5.222  thr=377.1  blg=22.33  comp=0.9409
  last200: k= 10.82  sim=0.9125  SSR=1.512  soj=5.198  thr=377.7  blg=22.28  comp=0.9412
  STATE  : FINISHED in 65.0 min
```

```
=== research_v11 progress  2026-12-10 04:17 ===
== v51_efly_w30_1000_seed2  (78/1000 episodes)
  last50 : k= 10.48  sim=0.9160  SSR=1.314  soj=7.662  thr=358.5  blg=41.93  comp=0.8923
  last200: k= 10.50  sim=0.9163  SSR=1.291  soj=7.636  thr=358.3  blg=42.02  comp=0.8921
  STATE  : RUNNING  78/1000 (7.8%)  0.040 min/ep  ETA ~04:54

== v51_efly_w30_1000_seed0  (79/1000 episodes)
  last50 : k= 10.44  sim=0.9139  SSR=1.324  soj=7.659  thr=357.3  blg=42.71  comp=0.8901
  last200: k= 10.42  sim=0.9156  SSR=1.335  soj=7.635  thr=357.6  blg=42.38  comp=0.8912
  STATE  : RUNNING  79/1000 (7.9%)  0.040 min/ep  ETA ~04:53

== v51_efly_w30_1000_seed1  (79/1000 episodes)
  last50 : k= 10.25  sim=0.9139  SSR=1.320  soj=7.473  thr=358.1  blg=41.60  comp=0.8932
  last200: k= 10.32  sim=0.9156  SSR=1.292  soj=7.542  thr=358.2  blg=41.73  comp=0.8929
  STATE  : RUNNING  79/1000 (7.9%)  0.040 min/ep  ETA ~04:53

== _smoke_v51  (5/5 episodes)
  last50 : k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  last200: k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  STATE  : FINISHED in 0.1 min

== v50_entanneal_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.29  sim=0.9151  SSR=1.467  soj=5.035  thr=378.4  blg=21.56  comp=0.9427
  last200: k= 11.31  sim=0.9131  SSR=1.387  soj=5.073  thr=378.3  blg=21.40  comp=0.9431
  STATE  : FINISHED in 48.7 min

== v50_entanneal_1000_seed1  (1000/1000 episodes)
  last50 : k= 11.40  sim=0.9147  SSR=1.403  soj=5.160  thr=378.6  blg=22.10  comp=0.9420
  last200: k= 11.26  sim=0.9129  SSR=1.426  soj=5.240  thr=377.7  blg=22.67  comp=0.9402
  STATE  : FINISHED in 48.7 min

== v50_entanneal_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.26  sim=0.9082  SSR=1.575  soj=5.057  thr=377.9  blg=21.90  comp=0.9425
  last200: k= 10.35  sim=0.9078  SSR=1.577  soj=5.093  thr=377.8  blg=22.08  comp=0.9419
  STATE  : FINISHED in 48.7 min
```

```
=== research_v11 progress  2026-12-10 10:33 ===
== v53_efly_w10_2000_seed0  (7/2000 episodes)
  last50 : k= 10.49  sim=0.9221  SSR=1.388  soj=7.586  thr=358.2  blg=42.44  comp=0.8920
  last200: k= 10.49  sim=0.9221  SSR=1.388  soj=7.586  thr=358.2  blg=42.44  comp=0.8920
  STATE  : RUNNING  7/2000 (0.3%)  0.035 min/ep  ETA ~11:43

== v53_efly_w10_2000_seed2  (7/2000 episodes)
  last50 : k= 10.43  sim=0.9125  SSR=1.161  soj=7.645  thr=356.2  blg=44.48  comp=0.8864
  last200: k= 10.43  sim=0.9125  SSR=1.161  soj=7.645  thr=356.2  blg=44.48  comp=0.8864
  STATE  : RUNNING  7/2000 (0.3%)  0.035 min/ep  ETA ~11:43

== v53_efly_w10_2000_seed1  (7/2000 episodes)
  last50 : k= 10.48  sim=0.9213  SSR=1.218  soj=7.651  thr=359.7  blg=40.56  comp=0.8961
  last200: k= 10.48  sim=0.9213  SSR=1.218  soj=7.651  thr=359.7  blg=40.56  comp=0.8961
  STATE  : RUNNING  7/2000 (0.3%)  0.035 min/ep  ETA ~11:43

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min

== _smoke_v51  (5/5 episodes)
  last50 : k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  last200: k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  STATE  : FINISHED in 0.1 min
```

```
=== research_v11 progress  2026-12-10 11:36 ===
== v53_efly_w10_2000_seed0  (1399/2000 episodes)
  last50 : k= 10.44  sim=0.9069  SSR=1.544  soj=5.049  thr=378.9  blg=21.52  comp=0.9428
  last200: k= 10.46  sim=0.9062  SSR=1.525  soj=5.065  thr=378.4  blg=21.41  comp=0.9432
  STATE  : RUNNING  1399/2000 (70.0%)  0.045 min/ep  ETA ~12:04

== v53_efly_w10_2000_seed2  (1392/2000 episodes)
  last50 : k= 11.15  sim=0.9067  SSR=1.287  soj=4.958  thr=379.0  blg=21.37  comp=0.9437
  last200: k= 11.38  sim=0.9081  SSR=1.286  soj=4.992  thr=379.1  blg=21.09  comp=0.9443
  STATE  : RUNNING  1392/2000 (69.6%)  0.045 min/ep  ETA ~12:04

== v53_efly_w10_2000_seed1  (1399/2000 episodes)
  last50 : k= 10.87  sim=0.9125  SSR=1.493  soj=5.051  thr=378.1  blg=22.02  comp=0.9422
  last200: k= 10.35  sim=0.9077  SSR=1.538  soj=5.045  thr=378.1  blg=21.62  comp=0.9431
  STATE  : RUNNING  1399/2000 (70.0%)  0.045 min/ep  ETA ~12:04

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min

== _smoke_v51  (5/5 episodes)
  last50 : k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  last200: k= 10.39  sim=0.8990  SSR=1.561  soj=8.013  thr=354.6  blg=45.76  comp=0.8834
  STATE  : FINISHED in 0.1 min
```

```
=== research_v11 progress  2026-12-10 12:40 ===
== v54_efly_w00_2000_seed2  (920/2000 episodes)
  last50 : k= 10.48  sim=0.9060  SSR=1.440  soj=5.075  thr=378.6  blg=21.17  comp=0.9438
  last200: k= 10.58  sim=0.9074  SSR=1.461  soj=5.146  thr=378.2  blg=21.78  comp=0.9424
  STATE  : RUNNING  920/2000 (46.0%)  0.039 min/ep  ETA ~13:23

== v54_efly_w00_2000_seed0  (926/2000 episodes)
  last50 : k= 11.46  sim=0.9158  SSR=1.478  soj=5.248  thr=377.9  blg=22.04  comp=0.9413
  last200: k= 11.37  sim=0.9155  SSR=1.520  soj=5.265  thr=377.4  blg=22.55  comp=0.9401
  STATE  : RUNNING  926/2000 (46.3%)  0.039 min/ep  ETA ~13:22

== v54_efly_w00_2000_seed1  (928/2000 episodes)
  last50 : k= 11.71  sim=0.9147  SSR=1.379  soj=5.164  thr=378.2  blg=22.45  comp=0.9408
  last200: k= 11.87  sim=0.9198  SSR=1.449  soj=5.250  thr=377.6  blg=22.65  comp=0.9402
  STATE  : RUNNING  928/2000 (46.4%)  0.039 min/ep  ETA ~13:22

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 13:43 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 14:55 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 15:58 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 17:01 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 18:04 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 19:06 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 20:08 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 21:12 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 22:14 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-10 23:16 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 00:19 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 01:20 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 02:22 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 03:24 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 04:26 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 05:28 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 06:29 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 07:31 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 08:34 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 09:37 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 10:50 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 11:52 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 12:54 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

### 脚本盲区补记 · 12:54（手工，非 check_progress.py 输出）

新臂 `codex_dual_shape_600_seed0` 正在跑，但**落在 worktree 里**，`scripts/check_progress.py` 只看
`research_v11/runs/`，所以上面快照完全没报它。路径：`.worktrees/dual_reward/research_v11/runs/codex_dual_shape_600_seed0`。

- 进程：PID 52472（`run_train.py --config configs/codex_dual_queue_shape.json --stop-after 600 --no-llm`）
  + 子进程 PID 98472（worktree 内 `mappo_train_v17_LLM.py`）；**不是计划任务**（12 个 `mappo_v5x` 全 Ready）。
- 启动 12:46:00，600 集预算，1.42 s/集；12:55:19 已 395 集（66%），ETA ≈ 13:00。
- 配置性质：奖励从"分项加权求和"换成**双目标 + 势函数整形**
  `uav_dual_objective_mode=1 / dual_secure_weight=1.0(ref 150000 suts) / dual_delay_weight=1.0(ref 200 task-s) /
  dual_shape_weight=1.0(ref 1e7 bits, γ=0.99)`，同时 `W_V4_SSR/THR/DLY=0`、`queue_delay_reward_mode=0`、`W_V4_EFLIGHT=0`。
- 当前值（ep202–400 段）：soj 7.78、p95 19.7、thr 359.6、SSR 1.33、LoS 0.903、k 11.3、sim 0.905、eJ 97.9 kJ、J/Mb 274。
- 同训练龄对照（同 seed0）：v53 ep302–400 soj 6.265 / thr 371.1 / eJ 69.1 kJ ⇒ 新臂**收敛更慢**（+1.5 s、−11.5 Mb），
  但 600 集预算 + 全新奖励形式，前段落后不能作结论。
- health_status.json = PASS，critical/warnings 空；`--no-llm` 故无 LLM 调用风险。未启/停任何臂。

```
=== research_v11 progress  2026-12-11 13:57 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

### worktree 臂收尾 · 13:57（手工，非 check_progress.py 输出）

`codex_dual_shape_600_seed0` 已于 **13:00 跑满 600/600**（`[EARLY-STOP] stop_after_episodes=600`，日志尾 `[END] training completed in 14.1 min`，
无 ^C / Traceback），紧随其后两个固定评测（greedy / stochastic，`--eval-seed 99500`，ckpt 0/300/600）**13:01 全部收尾**。
`health_status.json` = **PASS**（critical / warnings 均空，episode_rows 600、diag_rows 60）。

现在**无训练进程**：`Get-CimInstance Win32_Process` 只剩旧线 `orchestrator.py`（PID 58792, --max_runs 3）；
12 个 `mappo_v5x` 计划任务全 `State=Ready` / `LastTaskResult=0`；`research_v11/runs/` 与 worktree `runs/` 自 13:01 起零新写入。

| 口径 | ckpt | soj (s) | p95 (s) | thr (Mb) | SSR | 备注 |
|---|---|---|---|---|---|---|
| 训练采样 ep401–600 | 600 | 7.405 | 19.20 | 362.44 | 1.392 | 末 200 集，LoS 0.913、J/Mb 273、comp 0.907 |
| 训练采样 ep1–200 | 200 | 7.851 | 21.43 | 357.51 | 1.511 | 前段 |
| 训练采样 ep201–400 | 400 | 7.780 | 20.86 | 358.31 | 1.381 | 中段 |
| 贪心评测（20 集） | 0 | 6.913 | 25.67 | 99.62 | 0.848 | ep0 基座 |
| 贪心评测（20 集） | 300 | 17.325 | 47.23 | 285.26 | 1.455 | **非单调，不可作锚点** |
| 贪心评测（20 集） | 600 | 6.555 | 17.20 | 372.57 | 1.523 | 训练信号有效的方向 |
| 采样评测（20 集） | 600 | 7.141 | 18.32 | 363.88 | 1.521 | 与贪心同向 |

口径提醒（三条，别踩）：
1. 该臂是**双目标 + 势函数整形**奖励（`uav_dual_objective_mode=1`、`dual_secure_w=1.0(ref 150000 suts)`、
   `dual_delay_w=1.0(ref 200 task-s)`、`dual_shape_w=1.0(ref 1e7 bits, γ=0.99)`，`W_V4_EFLIGHT=0`、`uav_diversity_w=0`、`--no-llm`）。
   **不能与 §39 的 v53/v54 表混算**：奖励形式不同、预算 600 vs 2000 集。
2. 固定评测是 **20 集 / seed 99500**，与 §39 的 **48 配对种子 / seed 98000** 不同块 ⇒ 贪心 ep600 的 6.555 / 372.57
   只能当同臂内趋势，**不得直接对 3.7 / 385 下结论**（历史上 seed 块差曾造出 1.96 s 的假退化）。
3. 评测目录的 `fixed_evaluation_summary.csv` 只有 `avg_episode_delay`，**没有 soj 列**；soj 必须从 `ep00xxx/MAPPO*.csv`
   的 `avg_completed_task_sojourn_s` 现算。

```
=== research_v11 progress  2026-12-11 15:01 ===
== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed1  (1000/1000 episodes)
  last50 : k=  9.61  sim=0.9049  SSR=1.664  soj=4.969  thr=378.5  blg=21.65  comp=0.9435
  last200: k=  9.67  sim=0.9034  SSR=1.617  soj=4.997  thr=378.5  blg=21.58  comp=0.9432
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 16:03 ===
== v55_llm_v53_2000_seed0  (161/2000 episodes)
  last50 : k= 10.43  sim=0.9203  SSR=1.569  soj=10.974  thr=319.4  blg=80.57  comp=0.7948
  last200: k= 10.41  sim=0.9210  SSR=1.492  soj=11.185  thr=315.3  blg=84.67  comp=0.7844
  llm    : plans=324  fallback=0  denied=0  (2.01 plans/ep)
  STATE  : RUNNING  161/2000 (8.1%)  0.272 min/ep  ETA ~00:23

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 17:05 ===
== v55_llm_v53_2000_seed0  (394/2000 episodes)
  last50 : k= 10.93  sim=0.9177  SSR=1.556  soj=9.420  thr=338.6  blg=61.17  comp=0.8436
  last200: k= 10.87  sim=0.9172  SSR=1.522  soj=10.034  thr=331.4  blg=68.59  comp=0.8245
  llm    : plans=791  fallback=0  denied=0  (2.01 plans/ep)
  STATE  : RUNNING  394/2000 (19.7%)  0.268 min/ep  ETA ~00:16

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 18:08 ===
== v55_llm_v53_2000_seed0  (655/2000 episodes)
  last50 : k= 10.33  sim=0.9113  SSR=1.457  soj=7.308  thr=364.1  blg=35.97  comp=0.9063
  last200: k= 10.45  sim=0.9136  SSR=1.508  soj=7.962  thr=356.3  blg=43.78  comp=0.8870
  llm    : plans=1313  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  655/2000 (32.8%)  0.257 min/ep  ETA ~23:53

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 19:10 ===
== v55_llm_v53_2000_seed0  (921/2000 episodes)
  last50 : k=  9.69  sim=0.9041  SSR=1.573  soj=5.386  thr=375.8  blg=24.28  comp=0.9360
  last200: k= 10.05  sim=0.9099  SSR=1.552  soj=5.706  thr=374.3  blg=25.84  comp=0.9322
  llm    : plans=1844  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  921/2000 (46.0%)  0.251 min/ep  ETA ~23:40

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 20:13 ===
== v55_llm_v53_2000_seed0  (1185/2000 episodes)
  last50 : k=  9.51  sim=0.9056  SSR=1.598  soj=5.194  thr=377.9  blg=21.95  comp=0.9416
  last200: k=  9.35  sim=0.9046  SSR=1.655  soj=5.215  thr=378.0  blg=22.08  comp=0.9415
  llm    : plans=2372  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  1185/2000 (59.2%)  0.248 min/ep  ETA ~23:35

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 21:16 ===
== v55_llm_v53_2000_seed0  (1446/2000 episodes)
  last50 : k=  9.72  sim=0.9053  SSR=1.587  soj=5.038  thr=378.3  blg=21.72  comp=0.9428
  last200: k=  9.55  sim=0.9080  SSR=1.675  soj=5.014  thr=378.6  blg=21.39  comp=0.9435
  llm    : plans=2893  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  1446/2000 (72.3%)  0.247 min/ep  ETA ~23:33

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 22:19 ===
== v55_llm_v53_2000_seed0  (1715/2000 episodes)
  last50 : k= 10.65  sim=0.9187  SSR=1.530  soj=4.892  thr=379.0  blg=21.26  comp=0.9437
  last200: k= 10.56  sim=0.9135  SSR=1.471  soj=4.952  thr=378.6  blg=21.36  comp=0.9434
  llm    : plans=3431  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  1715/2000 (85.8%)  0.245 min/ep  ETA ~23:28

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-11 23:22 ===
== v55_llm_v53_2000_seed0  (1993/2000 episodes)
  last50 : k= 10.67  sim=0.9122  SSR=1.460  soj=4.975  thr=378.9  blg=20.81  comp=0.9446
  last200: k= 10.58  sim=0.9120  SSR=1.435  soj=4.942  thr=378.8  blg=20.92  comp=0.9444
  llm    : plans=3989  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : RUNNING  1993/2000 (99.7%)  0.242 min/ep  ETA ~23:24

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

## 2026-12-11 23:26 v55 收尾：2000/2000 HEALTHY（耗时 8.07 h）

- `[END] training completed in 483.9 min`；`mappo_v55_s0` State=Ready / LastTaskResult=0；`ckpt_ep02000.pt` 已落盘。
- 健康：`llm_fail=0`（3999 plans，2.00 plans/ep）、denied=0、日志 `_fallback_plan`/Unpurchased/AccessDenied/Traceback/MemoryError/Ctrl-C 全 0；
  `gate_off=False`（末 200 集先验熵均 0.780，上限 3.219）。
- α 退火：0.6000(ep1) → 0.5443(100) → 0.3756(400) → 0.2631(600) → 0.1506(800) → 0.1500(2000)，斜率 −0.00056/ep。
- 末 50 集：soj 4.962 / thr 378.7 / SSR 1.486；末 200 集：soj 4.9415 / p95 10.31 / thr 378.78 / SSR 1.4351 / LoS 0.8873 / k 10.59 / eJ 24.5 kJ / J/Mb 64.8。
- vs v53 seed0 同末 200 集：Δsoj **−0.034 s**、Δp95 −0.48 s、Δthr +0.26 Mb、ΔLoS −0.022、ΔSSR +0.061、**J/Mb 64.8 vs 30.4（+113 %）**。
- 分段 J/Mb（v55 / v53，每 200 集）：278.7/236.8 → 232.5/199.8 → 212.1/150.0 → 190.5/118.8 → 176.5/101.9 → 146.0/87.7 → 115.0/72.9 → 87.6/53.5 → 75.6/44.0 → 64.9/30.4 ⇒ 全程系统性偏高，α 恒定于 0.15 后差距未收敛。
- 判读见 `experiment_log.md §47`：时延/吞吐零净收益，代价是飞行能耗翻倍；"先验是否令能耗罚失效"须 48 配对种子贪心评测裁决（训练 CSV 是采样口径）。

```
=== research_v11 progress  2026-12-12 00:27 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 01:30 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 02:31 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 03:33 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 04:35 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 05:37 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 06:39 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 07:41 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 08:46 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 10:05 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 11:08 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 12:10 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

```
=== research_v11 progress  2026-12-12 13:12 ===
== v55_llm_v53_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.57  sim=0.9124  SSR=1.486  soj=4.962  thr=378.7  blg=20.82  comp=0.9444
  last200: k= 10.59  sim=0.9123  SSR=1.435  soj=4.941  thr=378.8  blg=20.95  comp=0.9443
  llm    : plans=4001  fallback=0  denied=0  (2.00 plans/ep)
  STATE  : FINISHED in 483.9 min

== v54_efly_w00_2000_seed2  (2000/2000 episodes)
  last50 : k=  9.97  sim=0.9019  SSR=1.516  soj=5.062  thr=379.2  blg=21.20  comp=0.9438
  last200: k=  9.81  sim=0.9018  SSR=1.566  soj=4.945  thr=379.4  blg=20.68  comp=0.9451
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.12  sim=0.9021  SSR=1.471  soj=4.755  thr=379.9  blg=19.95  comp=0.9474
  last200: k=  9.90  sim=0.9006  SSR=1.527  soj=4.717  thr=380.5  blg=19.39  comp=0.9486
  STATE  : FINISHED in 76.9 min

== v54_efly_w00_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.05  sim=0.9126  SSR=1.430  soj=4.670  thr=380.4  blg=19.74  comp=0.9476
  last200: k= 11.39  sim=0.9118  SSR=1.374  soj=4.730  thr=380.0  blg=20.07  comp=0.9466
  STATE  : FINISHED in 76.9 min

== v53_efly_w10_2000_seed2  (2000/2000 episodes)
  last50 : k= 10.50  sim=0.9018  SSR=1.363  soj=4.640  thr=380.0  blg=19.83  comp=0.9479
  last200: k= 10.68  sim=0.9023  SSR=1.342  soj=4.651  thr=380.2  blg=19.77  comp=0.9478
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed0  (2000/2000 episodes)
  last50 : k= 10.31  sim=0.9021  SSR=1.400  soj=4.934  thr=378.2  blg=21.43  comp=0.9437
  last200: k= 10.56  sim=0.9038  SSR=1.374  soj=4.975  thr=378.5  blg=21.47  comp=0.9436
  STATE  : FINISHED in 88.9 min

== v53_efly_w10_2000_seed1  (2000/2000 episodes)
  last50 : k= 11.10  sim=0.9071  SSR=1.327  soj=4.999  thr=379.3  blg=20.85  comp=0.9443
  last200: k= 10.92  sim=0.9056  SSR=1.373  soj=4.996  thr=379.3  blg=20.95  comp=0.9444
  STATE  : FINISHED in 88.9 min

== v51_efly_w30_1000_seed2  (1000/1000 episodes)
  last50 : k= 11.68  sim=0.9115  SSR=1.326  soj=5.275  thr=377.3  blg=22.89  comp=0.9396
  last200: k= 11.63  sim=0.9138  SSR=1.386  soj=5.288  thr=377.3  blg=22.92  comp=0.9396
  STATE  : FINISHED in 39.3 min

== v51_efly_w30_1000_seed0  (1000/1000 episodes)
  last50 : k= 10.77  sim=0.9108  SSR=1.522  soj=4.986  thr=378.5  blg=21.47  comp=0.9434
  last200: k= 11.01  sim=0.9105  SSR=1.428  soj=5.076  thr=378.1  blg=21.85  comp=0.9423
  STATE  : FINISHED in 39.3 min
```

---

## 2026-12-12 14:25 干扰功率剂量扫描（巡检快照，第 1 轮）

阶段：在 v53 配方（无 LLM）上只改 `scene.jammer_max_power_w`，其余逐位相同。
档位 = `[0, 0.25, 0.5, 0.75, 1.0] × max_power`，DDQN 在 ratio 域偏好不变。

```
       arm |  mult |        ep |     % |   reward |    sim |    thr |    soj |    SSR |   Pjam |    Efly
    1x_v53 |    1x | 2000/2000 | 100.0 |    166.8 |  0.902 |  379.0 |  4.903 |  1.334 |  0.785 |    9.8k
    2x_v57 |    2x |  835/2000 |  41.8 |    125.9 |  0.901 |  377.9 |  5.031 |  1.266 |  1.366 |   42.5k
    4x_v58 |    4x |  837/2000 |  41.9 |     93.2 |  0.884 |  378.8 |  5.093 |  0.859 |  2.871 |   34.9k
    8x_v59 |    8x |  838/2000 |  41.9 |     63.6 |  0.877 |  378.5 |  5.144 |  0.949 |  5.381 |   54.3k
   16x_v60 |   16x |  836/2000 |  41.8 |     43.3 |  0.867 |  377.9 |  5.142 |  0.699 | 10.587 |   53.0k
 probe_v56 |     - |  160/200  |  80.0 |   -118.8 |  0.913 |  350.6 |  7.883 |  1.438 |  0.602 |   80.0k
```

另发现清单外第 7 条臂 **0.5x_v61**（`v61_jam05w_2000_seed0`，0.5 W，13:57:57 起，584/2000）。

- **判据 1 成立**：实际平均干扰功率随倍率严格单调 —
  0.5x 0.32 W / 1x 0.79 W / 2x 1.42 W / 4x 2.77 W / 8x 5.63 W / 16x 10.52 W；
  功率利用率 65%–79%，倍率升高**未见 DDQN 降档省电**。
- **同训练龄 ep700–800（n=100，唯一可比口径）**：
  soj 5.137/5.229/5.266/5.216/5.262、thr 377.6/377.3/377.6/377.3/377.3、
  sim 0.908/0.901/0.882/0.877/0.866、SSR 1.436/1.249/0.850/0.948/0.702、J/Mb 110.9/115.8/119.1/150.8/177.8。
  ⇒ 16x 相对 1x：时延 +2.4%、吞吐持平、相似度 −4.6%、SSR −51%、J/Mb +60%。
- **与物理预期偏离**：sim 未饱和在 0.40 地板，16x 仍 0.866（0.5x 0.924 → 单调缓降）。
- 健康：六臂日志 mtime 均在 15 s 内，Traceback/`_fallback_plan`/Unpurchased/AccessDenied/MemoryError/真实 Ctrl-C/`[END]` 全 0；
  probe_v56 `llm_ok=335 / llm_fail=0`、先验熵 1.626（ceiling 3.219）、α=0.5061 ⇒ 先验未退化均匀。
- 工具坑：`check_jam_scan.py` 的 `[进程]` 列把 v57–v60 全报 0（实际每臂 2 个 python 进程存活，CSV 每秒写入），**不能单独用它判进程掉线**。
  另 `--help` 只有 `--json`，无 `--append-md`，快照须手工追加。

## 2026-12-12 15:28 干扰功率剂量扫描（巡检快照，第 2 轮 · 全部收尾）

```
       arm |  mult |        ep |     % |   reward |    sim |    thr |    soj |    SSR |   Pjam |    Efly
    1x_v53 |    1x | 2000/2000 | 100.0 |    166.8 |  0.902 |  379.0 |  4.903 |  1.334 |  0.785 |    9.8k
    2x_v57 |    2x | 2000/2000 | 100.0 |    128.0 |  0.881 |  379.4 |  4.881 |  1.176 |  1.576 |   22.5k
    4x_v58 |    4x | 2000/2000 | 100.0 |    124.2 |  0.881 |  379.3 |  4.870 |  0.870 |  3.066 |   18.3k
    8x_v59 |    8x | 2000/2000 | 100.0 |    112.9 |  0.869 |  379.9 |  4.725 |  0.772 |  5.205 |   16.5k
   16x_v60 |   16x | 2000/2000 | 100.0 |    100.6 |  0.859 |  381.5 |  4.687 |  0.646 | 11.608 |   16.5k
 probe_v56 |     - |  200/200  | 100.0 |   -111.8 |  0.913 |  353.2 |  7.996 |  1.526 |  0.625 |   80.5k
```

清单外第 7 条臂 **0.5x_v61** 也已 2000/2000 收尾。

- **全部完成，无臂在跑**：六条计划任务均 `State=Ready` / `LastTaskResult=0`，全部日志尾 `[END]`（v56 为 `[EARLY-STOP] stop_after_episodes=200`），
  无 Traceback / `_fallback_plan` / AccessDenied / Unpurchased / MemoryError；唯一存活 python 进程是旧线 `orchestrator.py`（PID 58792）。
- 用时：v57–v60 各 93.3 min（≈2.80 s/ep，5 臂并发下与 1h 前 2.6 s/ep 一致）、v61 89.5 min、v56 54.1 min（16.2 s/ep，LLM 2 次/集）。
- **配置核对**：v57–v61 与 `v53_efly_w10_2000_seed0.json` 的 133 个叶子键中仅 `scene.jammer_max_power_w` 不同（另 1 项为 output_dir）⇒ 逐位相同成立。
  `W_V4_EFLIGHT=1.0`、`use_llm=false`、`max_train_episodes=2000` 全一致。v53 本身该键缺省（=1.0 W）。
- **判据 1 成立**：实际平均干扰功率严格单调 0.394 → 0.792 → 1.538 → 2.898 → 5.583 → 11.051 W（0.5x→16x），无 DDQN 降档导致的回退。
  但功率利用率随倍率缓降 78.7% → 79.2% → 76.9% → 72.4% → 69.8% → 69.1% ⇒ DDQN 确有**轻微降档**，幅度不足以破判据。
- **末 200 集（同 seed0、同 2000 集，唯一可比口径）**：

  | 倍率 | soj (s) | thr (Mb) | sim | SSR | J/Mb | eJ (J) |
  |---|---|---|---|---|---|---|
  | 0.5x | 4.795 | 380.02 | 0.9221 | 1.527 | 54.46 | 20694 |
  | 1x | 4.975 | 378.52 | 0.9038 | 1.374 | 30.36 | 11493 |
  | 2x | 4.857 | 379.42 | 0.8852 | 1.121 | 62.81 | 23831 |
  | 4x | 4.882 | 379.49 | 0.8859 | 0.860 | 53.86 | 20439 |
  | 8x | 4.687 | 380.20 | 0.8703 | 0.796 | 46.70 | 17755 |
  | 16x | 4.647 | 380.82 | 0.8601 | 0.627 | 46.62 | 17755 |

  ⇒ 16x 相对 1x：soj **−0.33 s（更好）**、thr +2.3 Mb、sim −0.044、SSR **−54%**、J/Mb +54%。
- **两条物理预期均未证实**：
  1. "8x 之后 sim 饱和在 0.40 地板" —— 16x 仍 0.8601（0.5x 0.9221 起单调缓降，全程只掉 0.062）；
  2. "功率 2x 把被打链路 SINR 从 +2 dB 压到 −1 dB" 未在端到端指标上留下时延/吞吐痕迹 —— 吞吐反而随功率略升（378.5→380.8），
     soj 略降，符合"SSR 下降但调度不受损"的读法。这两条要判死必须查 `link_diag` 的 SINR 分布，不能只凭 soj/thr。
- **能耗非单调**：1x 的 J/Mb 30.36 异常低（0.5x 54.46、2x 62.81）⇒ 能耗项对干扰功率无单调响应，1x 是局部最优；
  跨臂能耗结论仍必须走 48 配对种子贪心评测，训练 CSV 是采样口径。
- v56（LLM 责任片区修复验证臂）：`llm_ok=200/集`（calls=399/集）、`llm_fail=0`、先验熵均 1.5913（末 1.6709，ceiling 3.219）、
  α 0.6000→0.4881（ep200，斜率 −0.00056/ep 与设计一致）⇒ 先验未退化均匀、无 fallback。200 集 soj 7.996 / thr 353.2 属冷启动前段，不足以判修复效果。
- **link_diag 实证（ep>1800，每臂 64000 行）**：干扰功率放大只动**左尾**、不动中位数 —

  | 倍率 | SINR_b p50 (dB) | SINR_b p5 (dB) | SINR_e p50 (dB) | 相似度 p50 |
  |---|---|---|---|---|
  | 0.5x | 37.48 | −4.46 | 24.66 | 0.976 |
  | 1x | 37.49 | −7.04 | 24.76 | 0.974 |
  | 2x | 37.56 | −10.82 | 24.88 | 0.974 |
  | 4x | 37.49 | −13.21 | 24.50 | 0.976 |
  | 8x | 37.29 | −15.77 | 24.87 | 0.974 |
  | 16x | 37.10 | −19.09 | 24.73 | 0.974 |

  ⇒ 16x 把被打链路的 5% 分位从 −4.5 dB 压到 −19.1 dB（−14.6 dB），但**中位 SINR 与相似度 p50 都不动**（37.5 dB / 0.974 恒定饱和）。
  这解释了为什么 soj/thr 几乎不变而 sim 只掉 0.06、SSR 掉 54%：功率放大是"把少数链路打死"，不是"整体压垮"。
  也解释了"sim 饱和在 0.40"的预期为何落空——相似度本来就贴着饱和顶（0.974），地板是**均值**被拖下来，不是单链路掉到 0.40。

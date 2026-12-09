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

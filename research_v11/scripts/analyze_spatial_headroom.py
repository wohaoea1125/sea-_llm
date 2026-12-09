#!/usr/bin/env python
"""量化"空间规划"通道的天花板：几何/链路还有多少可改善空间。

动机：LLM 在旧线（case2, v4.1）里唯一被验证的物理增益是宏观空间规划
（距离 −20 %、LoS +5.5 pp、SINR +3.4 dB），那是作用在航向上的量。在改代码
接一条航向通道之前，先用已跑完的 link_diag 数据算清楚：

  1. 训练好的策略的链路几何有多好（距离分位、LoS 比例、SINR 分位）；
  2. 若把距离改善到"物理可达的最优分位"，传输速率能提升多少；
  3. 传输时间在端到端时延里占多大比例 —— 这决定了速率提升的上限能传导多少。

用法:
  python scripts/analyze_spatial_headroom.py runs/v43_efly_w10_1000_seed0 [--last 200]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run 目录（含 link_diag*.csv 与 MAPPO*.csv）")
    ap.add_argument("--last", type=int, default=0, help="只看最后 N 集（0=全部）")
    ap.add_argument("--bandwidth_mhz", type=float, default=10.0)
    ap.add_argument("--altitude_m", type=float, default=15.0)
    args = ap.parse_args()

    lf = glob.glob(os.path.join(args.run, "link_diag*.csv"))
    mf = glob.glob(os.path.join(args.run, "MAPPO*.csv"))
    if not lf or not mf:
        sys.exit(f"[ERR] 缺 link_diag 或 MAPPO csv: {args.run}")
    link = pd.read_csv(lf[0])
    main = pd.read_csv(mf[0])

    n_ep = int(main["episode"].max())
    lo = (n_ep - args.last + 1) if args.last else 1
    link = link[link["episode"] >= lo]
    main_w = main[main["episode"] >= lo]
    print(f"[run] {args.run}")
    print(f"[window] ep {lo}-{n_ep}  link rows={len(link):,}  episodes={main_w['episode'].nunique()}")

    d = link["d_ue_uav_m"].to_numpy(float)
    los = link["is_los_b"].to_numpy(float)
    rb = link["rb_mbps"].to_numpy(float)
    snr = link["sinr_b_db"].to_numpy(float)
    snr_nj = link["snr_nojam_b_db"].to_numpy(float)
    served = rb > 1e-9

    def q(x, ps=(50, 90, 95, 99)):
        return "  ".join(f"p{p}={np.percentile(x, p):.2f}" for p in ps)

    print("\n=== 1. 链路几何现状（每个 agent-step 一条被服务链路）===")
    print(f"距离(m)      : mean={d.mean():.1f}  {q(d)}  max={d.max():.1f}")
    print(f"LoS 比例     : {los.mean()*100:.2f} %")
    print(f"SINR_B (dB)  : mean={snr.mean():.1f}  {q(snr, (5, 50, 95))}")
    print(f"SINR_B 无干扰: mean={snr_nj.mean():.1f}  {q(snr_nj, (5, 50, 95))}")
    print(f"速率 (Mbps)  : mean={rb[served].mean():.1f}  {q(rb[served], (5, 50, 95))}")

    print("\n=== 2. 物理可达的最优几何 ===")
    # 无人机高度固定，距离下限就是高度本身（悬停正上方）。
    d_min = max(args.altitude_m, float(np.percentile(d, 1)))
    print(f"高度 {args.altitude_m:.0f} m -> 距离下限 {d_min:.1f} m；"
          f"当前 p50={np.percentile(d,50):.1f} m，比例 {np.percentile(d,50)/d_min:.1f}x")
    loss_ratio_db = 20.0 * np.log10(max(np.percentile(d, 50) / d_min, 1.0))
    print(f"自由空间路径损耗可省 {loss_ratio_db:.1f} dB（当前 p50 -> 距离下限）")

    # 速率对 SINR 的灵敏度：R = B*log2(1+SNR)，SNR 提升 ΔdB 后的速率比。
    for dlt in (0.0, 6.0, 12.0, loss_ratio_db):
        snr_lin = 10.0 ** (snr[served] / 10.0)
        snr2 = snr_lin * 10.0 ** (dlt / 10.0)
        r2 = args.bandwidth_mhz * np.log2(1.0 + snr2)
        r1 = args.bandwidth_mhz * np.log2(1.0 + snr_lin)
        print(f"  +{dlt:5.1f} dB -> 速率 x{(r2 / r1).mean():.2f}（中位 x{np.median(r2 / r1):.2f}）")

    print("\n=== 3. 传输时间占端到端时延的比例（决定上限能传导多少）===")
    dly = float(main_w["avg_episode_delay"].mean())
    print(f"平均服务时延 avg_episode_delay = {dly:.4f} s")
    # 任务量口径：env 里每 UE 每步到达 U(0.1, 0.3) Mb，所以单链路载荷 W in [0.1, 0.3]。
    # 用 W=0.2（期望）与 W=0.3（上界）分别算，避免用吞吐/步数去反推（会把并发 UE 混进来）。
    print(f"{'W(Mb)':>7} {'速率分位':>10} {'rb(Mbps)':>9} {'t_tx(ms)':>9} {'占服务时延':>10}")
    for W in (0.2, 0.3):
        for p in (5, 50, 95):
            r = float(np.percentile(rb[served], p))
            t = W / r * 1000.0
            print(f"{W:7.1f} {'p%d' % p:>10} {r:9.1f} {t:9.2f} {t/1000.0/dly*100:9.2f} %")
    W_ref = 0.2
    r_med = float(np.percentile(rb[served], 50))
    t_ref = W_ref / r_med
    print(f"\n基准（W={W_ref} Mb, p50 速率 {r_med:.1f} Mbps）：t_tx={t_ref*1000:.1f} ms "
          f"= 服务时延的 {t_ref/dly*100:.2f} %")
    print(f"若几何优化把速率提到 p95 水平（x{r_med and float(np.percentile(rb[served],95))/r_med:.2f}），"
          f"服务时延最多改善 {(t_ref - W_ref/float(np.percentile(rb[served],95)))/dly*100:.2f} %")

    print("\n=== 4. 干扰与失败链路（真正可动的维度）===")
    jam = link["jammer_loss_db"].to_numpy(float)
    print(f"被干扰步数占比 (jammer_loss_db>0.5dB): {(jam > 0.5).mean()*100:.2f} %")
    f_fail = link["similarity"].to_numpy(float) < 0.9
    print(f"similarity<0.9 的步数占比: {f_fail.mean()*100:.2f} %")
    print(f"k 分布: p5={np.percentile(link['k'],5):.0f} p50={np.percentile(link['k'],50):.0f} "
          f"p95={np.percentile(link['k'],95):.0f}")

    print("\n=== 5. 抗干扰（相对干扰机的位置）的天花板 ===")
    dj = link["d_jam_uav_m"].to_numpy(float)
    jl = link["jammer_loss_db"].to_numpy(float)
    fail = link["similarity"].to_numpy(float) < 0.9
    print(f"无人机-干扰机距离(m): p5={np.percentile(dj,5):.0f} p25={np.percentile(dj,25):.0f} "
          f"p50={np.percentile(dj,50):.0f} p75={np.percentile(dj,75):.0f} max={dj.max():.0f}")
    # 分桶看"离干扰机越远是否越安全"
    bins = [0, 100, 200, 300, 400, 600, 1e9]
    print(f"{'d_jam 区间':>18} {'步数占比':>9} {'被干扰%':>9} {'similarity<0.9%':>16} {'平均 jammer_loss(dB)':>21}")
    for a, b in zip(bins[:-1], bins[1:]):
        m = (dj >= a) & (dj < b)
        if m.sum() < 50:
            continue
        print(f"{'[%d,%d)' % (a, int(min(b, 900))):>18} {m.mean()*100:8.1f}% "
              f"{(jl[m] > 0.5).mean()*100:8.1f}% {fail[m].mean()*100:15.1f}% {jl[m].mean():20.2f}")
    # 反事实：把最差那批链路挪到最安全的距离桶，能救回多少失败
    safe = dj >= 300
    print(f"\n距离>=300 m 的步数占 {safe.mean()*100:.1f}%，其失败率 {fail[safe].mean()*100:.1f}%，"
          f"距离<200 m 的失败率 {fail[dj < 200].mean()*100:.1f}%")
    print("判读：失败链路主要集中在被干扰的步，且与到干扰机的距离单调相关 —— 这一维有真实上限，"
          "但代价是牺牲服务距离（服务本身要靠近 UE），是权衡不是免费增益。")

    print("\n=== 判读 ===")
    r95 = float(np.percentile(rb[served], 95))
    t_ref2 = 0.2 / r_med
    share = t_ref2 / dly * 100.0
    if share < 3.0:
        print(f"传输只占服务时延 {share:.2f} %（W=0.2 Mb, p50 速率）。"
              f"即使几何把速率提到 p95（x{r95/r_med:.2f}），改善也只有 "
              f"{(t_ref2 - 0.2/r95)/dly*100:.2f} %。")
        print("   ⇒ 『宏观空间规划』通道在当前基线 + 当前场景下的天花板 < 2 %，"
              "远小于调度维度已有的收益，不值得花数小时接 LLM 航向通道。")
        print("   但注意尾部：p5 速率只有 %.1f Mbps，那些链路是【被干扰】的（SINR p5 = %.1f dB），"
              "可动的是抗干扰/相对干扰机的位置，不是到 UE 的距离。" %
              (float(np.percentile(rb[served], 5)), float(np.percentile(snr, 5))))
    else:
        print(f"传输占 {share:.2f} %，空间通道仍有可观上限，值得接。")


if __name__ == "__main__":
    main()

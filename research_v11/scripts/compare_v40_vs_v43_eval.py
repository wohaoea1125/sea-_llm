"""v40 vs v43 的两件事：
1) 同一套 48 配对种子、贪心动作下的物理指标对比（v40 五个 ckpt × v43 ckpt800）
2) v40 奖励曲线"看起来很收敛"的成分归因：多少来自常数项
"""
import glob

import numpy as np
import pandas as pd

D = "reports/v40_vs_v43_2026-12-10"
COLS = ["soj", "p95", "le3", "thr", "los", "ssr", "efly", "ecomp", "j_per_mb_total",
        "d_ue", "d_jam", "sinr_b", "jam_loss"]


def load_learned(path):
    e = pd.read_csv(path)
    e = e[e["policy"] == "learned"].set_index("episode").sort_index()
    return e[COLS]


base = load_learned(f"{D}/../rule_baselines_2026-12-10/rule_baselines_per_episode.csv")  # v43 seed0
rows = [("v43 W=1.0 ep800", base)]
for ep in (800, 1000, 1400, 1800, 2000):
    try:
        rows.append((f"v40 ep{ep}", load_learned(f"{D}/v40_ep{ep}_per_episode.csv")))
    except FileNotFoundError:
        print("missing", ep)

print("=== 48 配对种子 / 贪心动作 / 冻结 v23 DDQN 干扰机 ===")
print("%-18s %6s %6s %6s %7s %6s %6s %7s %7s %7s" % (
    "ckpt", "soj", "p95", "le3", "thr", "LoS", "SSR", "J/Mb", "d_JAM", "SINRb"))
for nm, d in rows:
    print("%-18s %6.3f %6.3f %6.3f %7.1f %6.4f %6.3f %7.1f %7.1f %7.2f" % (
        nm, d.soj.mean(), d.p95.mean(), d.le3.mean(), d.thr.mean(), d.los.mean(),
        d.ssr.mean(), d.j_per_mb_total.mean(), d.d_jam.mean(), d.sinr_b.mean()))

print()
print("=== v40 各 ckpt 相对 v43 的配对差（同 48 集）===")
print("%-12s %10s %10s %10s %10s %10s" % ("v40 ckpt", "dsoj%", "dp95%", "dSSR%", "dLoS(pp)", "dJMb%"))
for nm, d in rows[1:]:
    out = [nm]
    for c in ("soj", "p95", "ssr", "los", "j_per_mb_total"):
        a = base[c].values
        b = d[c].values
        dd = b - a
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        if c == "los":
            out.append("%+.3f(%.3f)" % (dd.mean(), se))
        else:
            out.append("%+.1f(%0.1f)" % (100 * dd.mean() / abs(a.mean()),
                                         100 * se / abs(a.mean())))
    print("%-12s %10s %10s %10s %10s %10s" % tuple(out))

# ---- 奖励曲线"看起来收敛"的成分归因 ----
print()
print("=== v40 奖励曲线：常数项对'看起来收敛'的贡献 ===")
raw = pd.read_csv(sorted(glob.glob("runs/v40_routeA_attn_2000_seed0/MAPPO*.csv"))[0])
rw = raw["uav_episode_reward"].values          # 每集合计（= 320 × 每 agent-step 均值）
div_ps = raw["avg_diversity_bonus"].values     # 每 agent-step
AG = 4 * 80


def stats(x, lo=400):
    x = x[lo:]
    ma = pd.Series(x).rolling(200, min_periods=50).mean().dropna().values
    return x.mean(), x.std(ddof=1) / abs(x.mean()), (ma.max() - ma.min()) / abs(ma.mean())


m, cv, rng = stats(rw)
share = div_ps.mean() * AG / m
print("  v40 原始奖励       每集均值 %+8.2f   每 agent-step %+7.4f   CV %.3f   MA200 峰谷/均值 %.3f"
      % (m, m / AG, cv, rng))
print("  diversity 常数项   每集 %+8.2f   每 agent-step %+7.4f   占总奖励 %.1f %%   标准差 %.1e"
      % (div_ps.mean() * AG, div_ps.mean(), 100 * share, div_ps.std(ddof=1)))
sub = rw - div_ps * AG
m2, cv2, rng2 = stats(sub)
print("  扣掉 diversity 后  每集均值 %+8.2f   每 agent-step %+7.4f   CV %.3f   MA200 峰谷/均值 %.3f"
      % (m2, m2 / AG, cv2, rng2))
print("  => 一个零信息常数把曲线的相对波动压掉 %.0f %%（CV %.3f -> %.3f），"
      % (100 * (1 - cv / cv2), cv, cv2))
print("     把 MA200 的峰谷压掉 %.0f %%（%.3f -> %.3f）。曲线更平有一部分是假象。"
      % (100 * (1 - rng / rng2), rng, rng2))

print()
print("=== 五项逐 200 集（UAV 团队回报，每集）===")
segs = [(1, 200), (401, 600), (1001, 1200), (1801, 2000)]
cols = ["avg_throughput_reward", "avg_security_reward", "avg_diversity_bonus",
        "avg_semantic_penalty", "avg_queue_delay_penalty"]
have = [c for c in cols if c in raw.columns]
cs = [c for c in raw.columns if "reward" in c and c not in have]
if len(have) < 5:
    print("  (列名需确认，现有 reward 列：)", cs[:12])

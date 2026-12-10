"""拆解 v40 / v43 各 ckpt 的能耗来源：飞行 vs 计算，以及吞吐与 k。
全部来自同一套 48 配对种子、贪心动作的评测。
"""
import glob

import numpy as np
import pandas as pd

D = "reports/v40_vs_v43_2026-12-10"
RB = "reports/rule_baselines_2026-12-10/rule_baselines_per_episode.csv"


def ld(path):
    e = pd.read_csv(path)
    return e[e["policy"] == "learned"].set_index("episode").sort_index()


rows = [
    ("v43 W=1.0 ep800", ld(RB)),
    ("v43 W=1.0 ep1000", ld(f"{D}/v43_ep1000_per_episode.csv")),
    ("v40 W=0 ep800", ld(f"{D}/v40_ep800_per_episode.csv")),
    ("v40 W=0 ep1000", ld(f"{D}/v40_ep1000_per_episode.csv")),
    ("v40 W=0 ep1400", ld(f"{D}/v40_ep1400_per_episode.csv")),
    ("v40 W=0 ep2000", ld(f"{D}/v40_ep2000_per_episode.csv")),
]

print("%-18s %7s %7s %8s %8s %8s %7s %7s %7s" % (
    "ckpt", "soj", "p95", "thr", "Efly", "Ecomp", "E_tr", "J/Mb", "LoS"))
for nm, d in rows:
    efly, ecomp, thr = d.efly.mean(), d.ecomp.mean(), d.thr.mean()
    print("%-18s %7.3f %7.3f %8.1f %8.0f %8.0f %7.1f %7.1f %7.4f" % (
        nm, d.soj.mean(), d.p95.mean(), thr, efly, ecomp, efly / thr, (efly + ecomp) / thr,
        d.los.mean()))

print()
print("=== 关键比值：每单位吞吐的飞行能耗 vs 计算能耗 ===")
for nm, d in rows:
    thr = d.thr.mean()
    print("  %-18s 飞行 %6.1f J/Mb   计算 %6.1f J/Mb   飞行占比 %4.0f %%"
          % (nm, d.efly.mean() / thr, d.ecomp.mean() / thr,
             100 * d.efly.mean() / (d.efly.mean() + d.ecomp.mean())))

print()
print("=== 与 v43 ep1000 的配对差 ===")
base = rows[1][1]
print("%-18s %10s %10s %10s %10s %10s" % ("vs v43 ep1000", "dsoj%", "dp95%", "dSSR%", "dLoS(pp)", "dEfly%"))
for nm, d in rows:
    out = [nm]
    for c in ("soj", "p95", "ssr", "los", "efly"):
        a, b = base[c].values, d[c].values
        dd = b - a
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        if c == "los":
            out.append("%+.3f(%.3f)" % (dd.mean(), se))
        else:
            out.append("%+.1f(%0.1f)" % (100 * dd.mean() / abs(a.mean()),
                                         100 * se / abs(a.mean())))
    print("%-18s %10s %10s %10s %10s %10s" % tuple(out))

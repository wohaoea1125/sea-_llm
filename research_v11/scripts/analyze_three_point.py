#!/usr/bin/env python
"""§36 三点设计的批量固定评测 + 预注册判据检查。

三个臂（训练长度都是 2000 集，只差两个奖励开关）：

    v40   W_V4_EFLIGHT=0    uav_diversity_w=0.3   只作对照（seed0）
    v54   W_V4_EFLIGHT=0    uav_diversity_w=0.0   3 seed
    v53   W_V4_EFLIGHT=1.0  uav_diversity_w=0.0   3 seed

流程：对每个 (run, ckpt, seed) 调 `eval_rule_baselines.py --policies learned`，
结果落 `reports/three_point/<run>_ep<ckpt>.csv`；已有就跳过。
然后用**同一批评测种子**做配对检验，输出：

  判据 1  v53 vs v54  末段飞行能耗/Mb（epoch 1400/1800/2000），soj 作为代价
  判据 2  v54 vs v40  末段 soj / p95 / SSR（diversity 常数应当无影响）
  判据 3  v53 沿 ckpt 800 -> 2000 的轨迹（是否还在改善 / 何时进平台）

用法：
  python scripts/analyze_three_point.py                 # 评测 + 出表
  python scripts/analyze_three_point.py --no-eval       # 只出表（数据已在）
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
EVAL = ROOT / "scripts" / "eval_rule_baselines.py"
OUT = ROOT / "reports" / "three_point"

ARMS = {
    "v40": {"run": "v40_routeA_attn_2000_seed0", "seeds": [0], "flat": True},
    "v54": {"run": "v54_efly_w00_2000_seed", "seeds": [0, 1, 2]},
    "v53": {"run": "v53_efly_w10_2000_seed", "seeds": [0, 1, 2]},
}
METRICS = ["soj", "p50", "p95", "le3", "thr", "sim", "los", "ssr",
           "j_per_mb_total", "efly", "ecomp", "d_ue", "d_jam", "sinr_b", "jam_loss"]


def run_dir(tag: str, seed: int) -> str:
    """v40 只有 seed0 且目录名不带 seed 后缀；v53/v54 带。"""
    spec = ARMS[tag]
    return spec["run"] if spec.get("flat") else f"{spec['run']}{seed}"


def load_arm(tag: str, ckpt: int) -> pd.DataFrame:
    """把一个臂在该 ckpt 上的所有 seed 合成一条按 episode 对齐的均值序列。

    注意两种落盘格式（踩过）：
      * 老格式（v40 那批）：逐集明细直接写在 `<run>_epXXXXX.csv`；
      * 新格式：`<run>_epXXXXX.csv` 是聚合表（每行一个 policy、列名带 `_mean`），
        逐集明细在 `<run>_epXXXXX_per_episode.csv`。
    所以优先读 `_per_episode.csv`，读不到再退回主文件，并显式要求 `episode` 列。
    """
    frames = []
    for s in ARMS[tag]["seeds"]:
        stem = OUT / f"{run_dir(tag, s)}_ep{ckpt:05d}"
        f = Path(str(stem) + "_per_episode.csv")
        if not f.is_file():
            f = Path(str(stem) + ".csv")
        if not f.is_file():
            return None
        d = pd.read_csv(f)
        if "episode" not in d.columns or "policy" not in d.columns:
            raise SystemExit(
                f"[format] {f.name} 没有 episode/policy 列（这是聚合表，不是逐集明细）；"
                "请检查 eval_rule_baselines.py 的落盘格式")
        d = d[d["policy"] == "learned"].set_index("episode").sort_index()
        frames.append(d[METRICS])
    return pd.concat(frames).groupby(level=0).mean()


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str):
    """返回 (b 相对 a 的百分比差, 标准误百分比, 绝对差, 绝对标准误)。"""
    x = a[col].values
    y = b[col].values
    n = min(len(x), len(y))
    d = y[:n] - x[:n]
    ref = max(abs(x[:n].mean()), 1e-9)
    se = d.std(ddof=1) / np.sqrt(n)
    return 100 * d.mean() / ref, 100 * se / ref, d.mean(), se


def fmt_pct(v, s):
    return f"{v:+.2f}% ({s:.2f})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=int, nargs="+", default=[800, 1000, 1400, 1800, 2000])
    ap.add_argument("--seeds", default="98000-98047")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if not args.no_eval:
        for tag, spec in ARMS.items():
            for ckpt in args.ckpts:
                for s in spec["seeds"]:
                    run = run_dir(tag, s)
                    ck = ROOT / "runs" / run / "ckpt" / f"ckpt_ep{ckpt:05d}.pt"
                    if not ck.is_file():
                        print(f"[skip] no ckpt: {run} ep{ckpt}", flush=True)
                        continue
                    run_ep = run
                    out = OUT / f"{run_ep}_ep{ckpt:05d}.csv"
                    if out.is_file():
                        continue
                    cfg = ROOT / "runs" / run / "protocol_resolved.json"
                    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                    cmd = [PY, str(EVAL), "--config", str(cfg), "--policies", "learned",
                           "--learned-ckpt", str(ck), "--seeds", args.seeds,
                           "--out", str(out)]
                    print(f"[eval] {run_ep} ep{ckpt}", flush=True)
                    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
                    if r.returncode != 0 or not out.is_file():
                        raise RuntimeError(f"eval failed: {run_ep} ep{ckpt}")

    print()
    print("=" * 100)
    print("三点设计：训练长度都是 2000 集，只差两个奖励开关")
    print("=" * 100)
    print(f"{'arm':6s} {'ckpt':>5s} {'soj':>7s} {'p95':>7s} {'≤3s':>7s} {'thr':>7s} "
          f"{'LoS':>7s} {'SSR':>7s} {'flyJ/Mb':>8s} {'J/Mb':>8s} {'dJAM':>6s}")
    table = {}
    for tag in ("v40", "v54", "v53"):
        for ckpt in args.ckpts:
            L = load_arm(tag, ckpt)
            if L is None:
                continue
            table[(tag, ckpt)] = L
            print(f"{tag:6s} {ckpt:5d} {L.soj.mean():7.4f} {L.p95.mean():7.3f} "
                  f"{L.le3.mean():7.4f} {L.thr.mean():7.1f} {L.los.mean():7.4f} "
                  f"{L.ssr.mean():7.3f} {L.efly.mean() / L.thr.mean():8.1f} "
                  f"{L.j_per_mb_total.mean():8.1f} {L.d_jam.mean():6.1f}")

    last = [c for c in args.ckpts if c >= 1400]
    if not last:
        last = args.ckpts[-1:]
    print()
    print("-" * 100)
    print("判据 1：能耗罚在 2000 集预算下还必要吗？（v53 - v54，负=更省电）")
    print("-" * 100)
    for ckpt in last:
        if ("v53", ckpt) not in table or ("v54", ckpt) not in table:
            continue
        a, b = table[("v53", ckpt)], table[("v54", ckpt)]
        j = paired(b, a, "j_per_mb_total")
        f = paired(b, a, "efly")
        s = paired(b, a, "soj")
        p = paired(b, a, "p95")
        print(f"  ep{ckpt:<5d} 飞行J/Mb {fmt_pct(*f[:2])}  总J/Mb {fmt_pct(*j[:2])}  "
              f"soj {fmt_pct(*s[:2])}  p95 {fmt_pct(*p[:2])}")

    print()
    print("-" * 100)
    print("判据 2：diversity 常数（0.3）有没有实际作用？（v54 - v40，应为 0）")
    print("-" * 100)
    for ckpt in args.ckpts:
        if ("v54", ckpt) not in table or ("v40", ckpt) not in table:
            continue
        a, b = table[("v54", ckpt)], table[("v40", ckpt)]
        s = paired(a, b, "soj")
        p = paired(a, b, "p95")
        r = paired(a, b, "ssr")
        print(f"  ep{ckpt:<5d} soj {fmt_pct(*s[:2])}  p95 {fmt_pct(*p[:2])}  "
              f"SSR {fmt_pct(*r[:2])}")

    print()
    print("-" * 100)
    print("判据 3：v53 沿 ckpt 是否还在改善？（相对 ep800）")
    print("-" * 100)
    if ("v53", 800) in table:
        base = table[("v53", 800)]
        for ckpt in args.ckpts:
            if ckpt == 800 or ("v53", ckpt) not in table:
                continue
            cur = table[("v53", ckpt)]
            s = paired(base, cur, "soj")
            j = paired(base, cur, "j_per_mb_total")
            p = paired(base, cur, "p95")
            r = paired(base, cur, "ssr")
            print(f"  ep{ckpt:<5d} soj {fmt_pct(*s[:2])}  p95 {fmt_pct(*p[:2])}  "
                  f"总J/Mb {fmt_pct(*j[:2])}  SSR {fmt_pct(*r[:2])}")

    # 落盘
    rows = []
    for (tag, ckpt), L in table.items():
        rows.append(dict(arm=tag, ckpt=ckpt, n=int(len(L)),
                         **{m: float(L[m].mean()) for m in METRICS},
                         j_per_mb_flight=float(L.efly.mean() / L.thr.mean())))
    pd.DataFrame(rows).to_csv(OUT / "three_point_summary.csv", index=False)
    print()
    print(f"[saved] {OUT / 'three_point_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""α 调度三臂（B seed0/1/2、C two_phase）与对照 v53 的奖励收敛对比。

只读 MAPPO_DDQN CSV + llm_diag CSV，输出 4 联图、指标表与 §72 判据裁决。
所有奖励按 per-episode（T=80 未变，故与论文里的"每集分"同口径）。

用法：
  D:\\anaconda\\python.exe scripts/plot_arms_2026-12-15.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "arms_2026-12-15"

BASE = "v53_efly_w10_2000"
ARMS = {
    "v53 s0": f"{BASE}_seed0", "v53 s1": f"{BASE}_seed1", "v53 s2": f"{BASE}_seed2",
    "B s0": "b_warm400_alpha040_seed0",
    "B s1": "b_warm400_alpha040_seed1",
    "B s2": "b_warm400_alpha040_seed2",
    "C knee": "c_two_phase_alpha040_seed0",
    "mutex": "m_mutex042_seed0",
}
THRESH = 169.39      # 无 LLM 三 seed 末段均值，§64.3 的 N4/M4 门槛
WIN = 50


def load_run(name: str) -> pd.DataFrame:
    cands = [c for c in sorted(glob.glob(str(ROOT / "runs" / name / "MAPPO_DDQN_*.csv")))
             if "link_diag" not in Path(c).name]
    if not cands:
        raise SystemExit(f"[ERR] no MAPPO csv for {name}")
    df = pd.read_csv(cands[-1])
    df = df[df["episode"] > 0].reset_index(drop=True)
    df["r"] = df["uav_episode_reward"]
    df["roll"] = df["r"].rolling(WIN, min_periods=WIN // 5).mean()
    return df


def load_alpha(name: str) -> pd.DataFrame:
    """α 轨迹只在 LLM 刷新点写，按 episode 取均值。"""
    cands = sorted(glob.glob(str(ROOT / "runs" / name / "llm_diag_*.csv")))
    if not cands:
        return pd.DataFrame(columns=["episode", "alpha_prior"])
    df = pd.read_csv(cands[-1])
    return df.groupby("episode", as_index=False)["alpha_prior"].mean()


def first_reach(df: pd.DataFrame, thr: float) -> int | None:
    hit = df.index[df["roll"] >= thr]
    return int(df.loc[hit[0], "episode"]) if len(hit) else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    D = {k: load_run(v) for k, v in ARMS.items()}
    base = D["v53 s0"][["episode", "roll"]].rename(columns={"roll": "base_roll"})

    # ---------- 指标表 ----------
    rows, paired = [], []
    for lab, d in D.items():
        m = d.merge(base, on="episode", how="left")
        m["diff"] = m["roll"] - m["base_roll"]
        lo, hi = (801, 2001) if lab == "mutex" else (401, 2001)
        w = m[(m["episode"] >= lo) & (m["episode"] < hi)].dropna(subset=["diff"])
        tail = d.tail(200)
        rows.append({
            "arm": lab,
            "r_last200": float(tail["r"].mean()),
            "r_roll_last": float(d["roll"].iloc[-1]),
            "min_diff": float(w["diff"].min()) if len(w) else np.nan,
            "min_diff_ep": int(m.loc[w["diff"].idxmin(), "episode"]) if len(w) else None,
            "neg_wins": int((w["diff"] < 0).sum()),
            "lt_neg50": int((w["diff"] < -50).sum()),
            "hole_area": float(w["diff"].clip(upper=0).sum()),
            "ssr": float(tail["avg_ssr_msuts_per_s"].mean()),
            "thr_mb": float(tail["total_episode_throughput_mbits"].mean()),
            "efly_kj": float(tail["total_flight_energy_joules"].mean()) / 1e3,
            "soj_s": float(tail["avg_completed_task_sojourn_s"].mean()),
            "reach169": first_reach(d, THRESH),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "arm_metrics.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # ---------- B 的配对（同 seed 对同 seed） ----------
    for s in (0, 1, 2):
        b, v = D[f"B s{s}"]["r"].tail(200).mean(), D[f"v53 s{s}"]["r"].tail(200).mean()
        paired.append({"seed": s, "B_last200": b, "v53_last200": v,
                       "diff_ep": b - v, "diff_step": (b - v) / 80.0})
    pt = pd.DataFrame(paired)
    pt.to_csv(OUT / "b_paired_seeds.csv", index=False)
    print("\n[B 配对] 同 seed 末 200：")
    print(pt.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  均值 diff = {pt['diff_ep'].mean():.2f} 分/集 "
          f"({pt['diff_step'].mean():.3f}/步), 全正 = {bool((pt['diff_ep'] > 0).all())}")

    # ---------- §72 判据 M0–M4 ----------
    c = D["C knee"]
    ca = load_alpha("c_two_phase_alpha040_seed0")
    alpha_at = {ep: float(ca.loc[ca["episode"] == ep, "alpha_prior"].iloc[0])
                for ep in (400, 600, 720, 1401) if (ca["episode"] == ep).any()}
    crow = tab[tab["arm"] == "C knee"].iloc[0]
    alpha_last = float(ca["alpha_prior"].iloc[-1]) if len(ca) else np.nan
    verdict = [
        ("M0 α 合规", "ep400=0, ep600=0.40, ep720≈0.182, ep1401+=0.15, 末值可读",
         f"ep400={alpha_at.get(400)}, ep600={alpha_at.get(600)}, "
         f"ep720={alpha_at.get(720)}, ep1401={alpha_at.get(1401)}, 末={alpha_last:.3f}",
         "—"),
        ("M1 低谷 ≥ −50", "−50", f"{crow['min_diff']:.1f} @ ep{crow['min_diff_ep']}",
         "PASS" if crow["min_diff"] >= -50 else "FAIL"),
        ("M2 末200 ≥ 176.23", "176.23", f"{crow['r_last200']:.2f}",
         "PASS" if crow["r_last200"] >= 176.23 else "FAIL"),
        ("M3 SSR≥1.362 且 吞吐≥377", "1.362 / 377",
         f"{crow['ssr']:.3f} / {crow['thr_mb']:.1f}",
         "PASS" if (crow["ssr"] >= 1.362 and crow["thr_mb"] >= 377) else "FAIL"),
        ("M4 达169.39 ≤ 1427 集", "1427", str(crow["reach169"]),
         "PASS" if (crow["reach169"] is not None and crow["reach169"] <= 1427) else "FAIL"),
    ]
    vt = pd.DataFrame(verdict, columns=["判据", "阈值", "实测", "结论"])
    vt.to_csv(OUT / "c_verdict.csv", index=False)
    print("\n[§72 C 臂裁决]")
    print(vt.to_string(index=False))

    # ---------- mutex 有自己的对照（§71.5 的 w_r042），不与 v53 比 ----------
    try:
        wr = load_run("w_r042_rankprior_seed0")
        mm = D["mutex"]
        j = mm[["episode", "roll"]].merge(
            wr[["episode", "roll"]].rename(columns={"roll": "w_roll"}), on="episode")
        j["d"] = j["roll"] - j["w_roll"]
        sub = j[j["episode"] > 800]
        print("\n[mutex vs 自己的对照 w_r042]")
        print(f"  末200  {mm['r'].tail(200).mean():.2f} vs {wr['r'].tail(200).mean():.2f}"
              f"  -> {mm['r'].tail(200).mean() - wr['r'].tail(200).mean():+.2f}"
              f"   (M1 阈值 188.48)")
        print(f"  ep>800 最低差 {sub['d'].min():.1f} @ ep{int(j.loc[sub['d'].idxmin(), 'episode'])}"
              f"   (M2 阈值 −80.3)  负窗口 {int((sub['d'] < 0).sum())}/1200")
    except SystemExit:
        print("\n[mutex] 找不到 w_r042 对照，跳过")

    # ---------- 图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    fig.suptitle("LLM prior α schedule: B (warm400, linear decay) vs C (two_phase decay), "
                 "against the no-LLM control", fontsize=12.5)

    ax = axes[0, 0]
    for s in (0, 1, 2):
        d = D[f"v53 s{s}"]
        ax.plot(d["episode"], d["roll"], color="tab:blue", lw=1.0, alpha=0.45)
    ax.plot([], [], color="tab:blue", lw=1.2, label="v53 no-LLM (3 seeds)")
    for s, st in ((0, "-"), (1, "--"), (2, ":")):
        d = D[f"B s{s}"]
        ax.plot(d["episode"], d["roll"], st, color="tab:orange", lw=1.4, label=f"B seed{s}")
    ax.plot(D["C knee"]["episode"], D["C knee"]["roll"], "-", color="tab:red", lw=2.0,
            label="C two_phase")
    ax.plot(D["mutex"]["episode"], D["mutex"]["roll"], "-", color="0.55", lw=1.1,
            label="mutex (§71, other prior)")
    ax.axvspan(400, 720, color="tab:red", alpha=0.06)
    ax.set_xlabel("episode"); ax.set_ylabel("reward / episode (50-ep mean)")
    ax.set_title("(a) convergence"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for lab, c_, lw in (("B s0", "tab:orange", 1.2), ("B s1", "tab:orange", 1.2),
                        ("B s2", "tab:orange", 1.2), ("C knee", "tab:red", 2.0),
                        ("mutex", "0.55", 1.1)):
        d = D[lab].merge(base, on="episode", how="left")
        ax.plot(d["episode"], d["roll"] - d["base_roll"], color=c_, lw=lw, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(-50, color="tab:green", ls="--", lw=1.0, label="M1 threshold −50")
    ax.axvline(400, color="k", ls=":", lw=0.8)
    ax.set_xlim(0, 2000); ax.set_ylim(-220, 60)
    ax.set_xlabel("episode"); ax.set_ylabel("Δ vs v53 seed0 (50-ep mean)")
    ax.set_title("(b) the hole"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for lab, c_, name in (("b_warm400_alpha040_seed0", "tab:orange", "B (linear)"),
                          ("c_two_phase_alpha040_seed0", "tab:red", "C (two_phase)")):
        a = load_alpha(lab)
        ax.plot(a["episode"], a["alpha_prior"], "-", color=c_, lw=1.8, label=name)
    ax.axhline(0.2, color="k", ls="--", lw=0.9, label="conflict line ~0.2")
    ax.set_xlim(0, 2000); ax.set_ylim(0, 0.45)
    ax.set_xlabel("episode"); ax.set_ylabel("α actually applied")
    ax.set_title("(c) α trajectories (dose 350 vs 277, ep>0.2: 740 vs 210)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    order = ["v53 s0", "B s0", "C knee", "mutex"]
    vals = [tab.set_index("arm").loc[a, "r_last200"] for a in order]
    en = [tab.set_index("arm").loc[a, "efly_kj"] for a in order]
    x = np.arange(len(order))
    ax.bar(x - 0.2, vals, 0.4, color=["tab:blue", "tab:orange", "tab:red", "0.55"],
           label="reward last200 (left)")
    ax.set_ylabel("reward / episode, last 200")
    axc = ax.twinx()
    axc.bar(x + 0.2, en, 0.4, color="none", edgecolor="k", hatch="//",
            label="flight energy kJ (right)")
    axc.set_ylabel("flight energy (kJ)")
    ax.set_xticks(x); ax.set_xticklabels(order, fontsize=8)
    for xi, v in zip(x, vals):
        ax.text(xi - 0.2, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_title("(d) terminal reward vs flight energy")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=(0, 0, 1, 0.955))
    png = OUT / "reward_convergence_alpha_schedule.png"
    fig.savefig(png, dpi=150)
    print(f"\n[written] {png}")
    print(f"[written] {OUT / 'arm_metrics.csv'}, b_paired_seeds.csv, c_verdict.csv")
    (OUT / "README.md").write_text(
        "# α 调度三臂收敛对比（2026-12-15）\n\n"
        "由 `scripts/plot_arms_2026-12-15.py` 生成。口径：每集奖励（T=80 未变），50 集滑动均值。\n\n"
        "- `reward_convergence_alpha_schedule.png`：四联图（收敛 / 相对 v53 的差 / α 实测轨迹 / 末段奖励-能耗）\n"
        "- `arm_metrics.csv`：低谷、坑面积、负窗口、末 200 奖励/SSR/吞吐/能耗/soj、达 169.39 集数\n"
        "- `b_paired_seeds.csv`：B 三 seed 与同 seed v53 的配对差\n"
        "- `c_verdict.csv`：§72 预注册判据 M0–M4 的裁决\n\n"
        "注意：mutex 臂（§71）的对照是 w_r042，不是 v53 seed0，图中只作参考，不参与本表裁决。\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
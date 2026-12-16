#!/usr/bin/env python
"""Write an interim stage snapshot report for v79 (ep500/1000/1500/2000)."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v79_2026-12-16"
ARMS = ["A", "F", "FOff", "FDecay", "D", "C"]
SRC = {"A": "v77_A_seed0", "F": "v78_F_seed0", "FOff": "v78_F_seed0",
       "FDecay": "v78_F_seed0", "D": "v78_D_seed0", "C": "v77_C_seed0"}


def load(arm):
    vf = glob.glob(str(ROOT / "runs" / f"v79_{arm}_seed0" / "MAPPO_DDQN_LLM_*.csv"))
    v = pd.read_csv(vf[0]) if vf else pd.DataFrame()
    sf = glob.glob(str(ROOT / "runs" / SRC[arm] / "MAPPO_DDQN_LLM_*.csv"))
    s = pd.read_csv(sf[0]) if sf else pd.DataFrame()
    if len(s):
        s = s[s.episode <= 200]
    d = pd.concat([s, v], ignore_index=True, sort=False).drop_duplicates("episode", keep="last")
    return d.sort_values("episode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    a = ap.parse_args()
    st = a.stage
    lines = [f"# v79 阶段快照：ep{st}", "",
             "说明：单 seed 初步观察，不是最终统计结论；所有组共享 ep1–200 历史前缀（A 来自 v77 A，F/F-Off/F-Decay 来自 v78 F，D 来自 v78 D，C 来自 v77 C），"
             "ep200 为 warm-start 分支点，F-Decay 在 ep500 教师退出。", ""]
    rows = []
    for arm in ARMS:
        d = load(arm)
        if d.empty:
            continue
        cur = d[d.episode <= st]
        last = cur[cur.episode > st - 100]
        r = {"arm": arm, "last_ep": int(cur.episode.iloc[-1]),
             "mean_last100": float(last.uav_episode_reward.mean()) if len(last) else None,
             "mean_201_to_stage": float(cur[cur.episode >= 201].uav_episode_reward.mean()) if len(cur[cur.episode >= 201]) else None,
             "ssr_last100": float(last.avg_ssr_msuts_per_s.mean()) if len(last) else None,
             "thr_last100": float(last.total_episode_throughput_mbits.mean()) if len(last) else None,
             "soj_last100": float(last.avg_completed_task_sojourn_s.mean()) if len(last) else None,
             "compl_last100": float(last.episode_task_completion_fraction.mean()) if len(last) else None,
             "efly_last100": float(last.total_flight_energy_joules.mean()) if len(last) else None,
             "backlog_last100": float(last.end_backlog_mbits.mean()) if len(last) else None}
        rows.append(r)
    df = pd.DataFrame(rows)
    lines.append("## 1. 在线训练（截至 ep%d，最后100集均值）" % st)
    lines.append("")
    try:
        lines.append(df.to_markdown(index=False, floatfmt=".3f"))
    except Exception:
        lines.append(df.to_string(index=False))
    lines.append("")
    # selective stats recent window
    for arm in ["F", "FDecay", "C", "D"]:
        f = glob.glob(str(ROOT / "runs" / f"v79_{arm}_seed0" / "selective_diag_*.csv"))
        if not f:
            continue
        sd = pd.read_csv(f[0])
        sd = sd[(sd.episode <= st) & (sd.episode > st - 100)]
        if len(sd):
            lines.append(f"- {arm} 最近100集：gate_events 均值 {sd.gate_events.mean():.2f}/ep，"
                         f"accept_rate {sd.teacher_accept_rate.mean():.3f}，"
                         f"extra_sim_steps {sd.extra_sim_steps.sum():.0f}，"
                         f"effective_distill_loss 均值 {sd.effective_distill_loss.mean():.4f}")
    lines.append("")
    # eval summary if present
    mode_labels = [("greedy", "teacher-removed greedy"), ("stochastic", "teacher-removed stochastic"),
                   ("mixed_stoch_det", "mixed UE-stochastic + continuous-deterministic")]
    sec = 2
    for mode, label in mode_labels:
        ev = REP / "stage2_eval" / f"fixed_eval_main_{mode}_summary.csv"
        if not ev.exists():
            continue
        ed = pd.read_csv(ev)
        ed = ed[ed.checkpoint_episode <= st]
        if len(ed):
            piv = ed.pivot_table(index="arm", columns="checkpoint_episode", values="reward")
            lines.append(f"## {sec}. 固定场景评估（{label}，48 配对种子，reward 均值）")
            lines.append("")
            try:
                lines.append(piv.round(2).to_markdown())
            except Exception:
                lines.append(piv.round(2).to_string())
            lines.append("")
            sec += 1
    out = REP / "stage_reports"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"stage_ep{st:04d}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", p)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
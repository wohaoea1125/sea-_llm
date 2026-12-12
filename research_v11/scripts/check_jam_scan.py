"""巡检：干扰功率剂量扫描 4 臂 + v56 责任片区探针。

判据（预注册，事后不改）：
1. 五臂 `avg_jammer_power` 应随倍率近似单调上升。若某臂反而下降，
   说明 DDQN 学会了"降档省电"，该臂的"干扰更强"前提不成立，须记录。
2. 每个臂 rc/日志无 Traceback、无 `[LLM] ... fallback`（探针臂）。
3. 16 W 臂允许训练奖励为负（物理上被打崩），但 episode 必须推进。

Usage:
    /d/anaconda/python.exe scripts/check_jam_scan.py [--json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

ARMS = {
    "1x_v53": ("runs/v53_efly_w10_2000_seed0", 1.0, 2000),
    "2x_v57": ("runs/v57_jam2w_2000_seed0", 2.0, 2000),
    "4x_v58": ("runs/v58_jam4w_2000_seed0", 4.0, 2000),
    "8x_v59": ("runs/v59_jam8w_2000_seed0", 8.0, 2000),
    "16x_v60": ("runs/v60_jam16w_2000_seed0", 16.0, 2000),
    "probe_v56": ("runs/v56_probe200_zone_seed0", None, 200),
}


def arm_state(run: str, total: int) -> dict:
    csvs = glob.glob(os.path.join(run, "MAPPO_*.csv"))
    d = {"run": run, "total": total, "episode": 0, "alive": False}
    if csvs:
        import pandas as pd
        df = pd.read_csv(csvs[0])
        d["episode"] = int(df["episode"].max())
        if len(df) >= 20:
            t = df.tail(20)
            d.update(
                reward=round(float(t["uav_episode_reward"].mean()), 1),
                sim=round(float(t["avg_episode_similarity"].mean()), 4),
                thr=round(float(t["total_episode_throughput_mbits"].mean()), 1),
                soj=round(float(t["avg_completed_task_sojourn_s"].mean()), 3),
                ssr=round(float(t["avg_ssr_msuts_per_s"].mean()), 4),
                pow=round(float(t["avg_jammer_power"].mean()), 3),
                tgt_sinr=round(float(t.get("avg_target_sinr_b_db",
                                           df["avg_sinr_b_db"]).mean()), 2),
                efly=round(float(t["total_flight_energy_joules"].mean()) / 1e3, 1),
            )
    return d


def proc_count(tag: str) -> int:
    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             f"Where-Object {{ $_.CommandLine -like '*{tag}*' }} | Measure-Object).Count"],
            capture_output=True, text=True, timeout=25)
        return int((ps.stdout or "0").strip() or 0)
    except Exception:
        return -1


def log_health(run: str) -> str:
    log = "runs/_" + os.path.basename(run).split("_")[0] + "_" + (
        "probe.log" if "probe" in run else
        {"v53": "s0.log"}.get(os.path.basename(run).split("_")[0], "s0.log"))
    if not os.path.exists(log):
        return "no-log"
    txt = open(log, "rb").read().decode("utf-8", "ignore")
    if "Traceback" in txt:
        return "TRACEBACK"
    if "fallback used" in txt:
        return "LLM-FALLBACK"
    if "[END]" in txt:
        return "FINISHED"
    return "running"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = {}
    for name, (run, mult, total) in ARMS.items():
        s = arm_state(run, total)
        s["mult"] = mult
        rows[name] = s

    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
        return

    hdr = f"{'arm':>10} | {'mult':>5} | {'ep':>9} | {'%':>5} | {'reward':>8} | {'sim':>6} | {'thr':>6} | {'soj':>6} | {'SSR':>6} | {'Pjam':>6} | {'Efly':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows.items():
        pct = 100.0 * s["episode"] / max(s["total"], 1)
        m = "-" if s["mult"] is None else f"{s['mult']:g}x"
        print(f"{name:>10} | {m:>5} | {s['episode']:4d}/{s['total']:<4d} | {pct:5.1f} | "
              f"{s.get('reward', 0):8.1f} | {s.get('sim', 0):6.3f} | {s.get('thr', 0):6.1f} | "
              f"{s.get('soj', 0):6.3f} | {s.get('ssr', 0):6.3f} | {s.get('pow', 0):6.3f} | "
              f"{s.get('efly', 0):6.1f}k")

    print("\n[进程]  " + "  ".join(f"{k}={proc_count(k.split('_')[0])}"
                                   for k in rows))
    print("[日志]  " + "  ".join(f"{k}={log_health(v[0])}" for k, v in ARMS.items()))

    vals = [(s["mult"], s.get("pow")) for s in rows.values()
            if s["mult"] is not None and s.get("pow") is not None]
    vals.sort()
    if len(vals) >= 2:
        mono = all(b[1] >= a[1] for a, b in zip(vals, vals[1:]))
        print(f"[判据1] 实际干扰功率随倍率单调上升: {mono}")
        print("        " + "  ".join(f"{m:g}x:{p:.2f}W" for m, p in vals))


if __name__ == "__main__":
    main()

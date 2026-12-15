#!/usr/bin/env python
"""Gate evaluation for the section-75 real-LLM pilot (A0 / B / C).

Pre-registered criteria (experiment_log section 75.3, do not edit thresholds):
  P0 compliance : C alpha == w_r042, llm_calls==0 for ep<=800, 98..102 calls by
                  ep850, llm_fail<=5, eff_n==8.5062+-0.01 after ep801, priors all
                  positive 4x25, warm means within +-6 of w_r042.
  P1 training window (ep801..850 mean reward): C >= 0.90 * min(A0, B)
  P2 fixed checkpoint eval (ep810/830/850, 48 paired seeds 98000..98047, greedy,
     teacher removed, frozen jammer = v53 ep800):
        at ep830 and ep850,
        C reward >= 0.95*min(A0, B); C SSR >= 0.95*A0; C completion >= 0.95*A0.

Also reports P3 (non-binding): C vs B top-1 agreement / rank change on ep801-850
and C vs w_r042 same-window reward difference.

Usage:  /d/anaconda/python.exe scripts/eval_pilot_gate.py [--skip-eval] [--workers 2]
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "A0": "live_A0_noprior_seed0",
    "B": "live_B_zonesoft_seed0",
    "C": "live_C_qwen_seed0",
}
CKPTS = [810, 830, 850]
BASE_PROTOCOL = ROOT / "configs" / "v55_llm_v53_2000_seed0.json"
FROZEN_JAMMER = ROOT / "runs" / "v53_efly_w10_2000_seed0" / "ckpt" / "ckpt_ep00800.pt"
W042 = "w_r042_rankprior_seed0"
V53 = "v53_efly_w10_2000_seed0"
EVAL_SCRIPT = ROOT / "scripts" / "evaluate_fixed_checkpoints.py"


def mappo_csv(run: str) -> Path:
    cands = sorted(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv")))
    if not cands:
        raise SystemExit(f"no MAPPO csv for {run}")
    return Path(cands[-1])


def load_eps(run: str) -> pd.DataFrame:
    d = pd.read_csv(mappo_csv(run))
    return d[d.episode > 0].reset_index(drop=True)


def load_diag(run: str) -> pd.DataFrame:
    f = sorted(glob.glob(str(ROOT / "runs" / run / "llm_diag*.csv")))
    return pd.read_csv(f[0]) if f else pd.DataFrame()


def prep_eval_dir(arm: str) -> Path:
    run = ARMS[arm]
    src_ck = ROOT / "runs" / run / "ckpt"
    proto_dir = ROOT / "runs" / f"_eval_pilot_proto_{arm}"
    ck_dir = proto_dir / "ckpt"
    ck_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    cfg["experiment_name"] = f"eval_pilot_{arm}"
    cfg["llm"]["use_llm_uav"] = False
    cfg["llm"]["use_llm_jammer"] = False
    (proto_dir / "protocol_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for ep in CKPTS:
        src = src_ck / f"ckpt_ep{ep:05d}.pt"
        if not src.is_file():
            raise SystemExit(f"missing checkpoint {src}")
        dst = ck_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    return proto_dir


def run_fixed_eval(arm: str, workers: int) -> Path:
    proto = prep_eval_dir(arm)
    out = ROOT / "runs" / f"_feval_pilot_{arm}"
    summary = out / "fixed_evaluation_summary.csv"
    if summary.exists():
        return out
    if out.exists():
        # A previous failed attempt can leave a half-written ep dir and
        # evaluate_fixed_checkpoints refuses non-empty output dirs.
        shutil.rmtree(out)
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--train-run", str(proto),
        "--jammer-ckpt", str(FROZEN_JAMMER),
        "--output-dir", str(out),
        "--eval-seed", "98000",
        "--eval-episodes", "48",
        "--workers", str(workers),
        "--checkpoint-episodes", *[str(e) for e in CKPTS],
    ]
    print("[eval]", arm, "->", out.name, flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT.parent))
    if rc:
        raise SystemExit(f"evaluate_fixed_checkpoints failed for {arm}: rc={rc}")
    return out


COLS = {
    "reward": "uav_episode_reward",
    "ssr": "avg_ssr_msuts_per_s",
    "thr": "total_episode_throughput_mbits",
    "soj": "avg_completed_task_sojourn_s",
    "compl": "episode_task_completion_fraction",
    "efly": "total_flight_energy_joules",
}


def read_eval(arm: str) -> pd.DataFrame:
    out = ROOT / "runs" / f"_feval_pilot_{arm}"
    rows = []
    for ep in CKPTS:
        f = glob.glob(str(out / f"ep{ep:05d}" / "MAPPO*.csv"))
        if not f:
            raise SystemExit(f"missing eval csv for {arm} ep{ep}")
        d = pd.read_csv(f[0])
        r = {"arm": arm, "ckpt": ep, "n": len(d)}
        for k, c in COLS.items():
            r[k] = float(d[c].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Tau-b between two rankings without scipy."""
    n = len(a)
    ra = np.argsort(np.argsort(-a, kind="stable"), kind="stable")
    rb = np.argsort(np.argsort(-b, kind="stable"), kind="stable")
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            x = np.sign(ra[i] - ra[j]) * np.sign(rb[i] - rb[j])
            if x > 0:
                conc += 1
            elif x < 0:
                disc += 1
    return (conc - disc) / max(conc + disc, 1)


def p3_stats():
    out = {}
    pb = ROOT / "runs" / ARMS["B"] / "llm_priors.jsonl"
    pc = ROOT / "runs" / ARMS["C"] / "llm_priors.jsonl"
    if not (pb.exists() and pc.exists()):
        return out
    bb = {json.loads(l)["episode"]: json.loads(l) for l in pb.open(encoding="utf-8")}
    cc = {json.loads(l)["episode"]: json.loads(l) for l in pc.open(encoding="utf-8")}
    eps = sorted(e for e in range(801, 851) if e in bb and e in cc)
    top1_same, top1_n, tau_all, any_change = 0, 0, [], 0
    for e in eps:
        chg = False
        for k in ("uav_0", "uav_1", "uav_2", "uav_3"):
            a = np.asarray(bb[e]["uav_priors"][k], float)
            b = np.asarray(cc[e]["uav_priors"][k], float)
            ta, tb = int(np.argmax(a)), int(np.argmax(b))
            top1_same += int(ta == tb)
            top1_n += 1
            if ta != tb or (np.argsort(-a, kind="stable")[:3].tolist()
                            != np.argsort(-b, kind="stable")[:3].tolist()):
                chg = True
            if top1_n <= 40:
                tau_all.append(kendall_tau(a, b))
        any_change += int(chg)
    out = {"n_episodes": len(eps),
           "top1_same": (top1_same / top1_n) if top1_n else float("nan"),
           "any_top3_change": (any_change / len(eps)) if eps else float("nan"),
           "mean_tau": float(np.mean(tau_all)) if tau_all else float("nan")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    runs = {k: load_eps(v) for k, v in ARMS.items()}
    ref_w = load_eps(W042)
    ref_v = load_eps(V53)
    for a, d in runs.items():
        print(f"{a}: episodes={len(d)}")

    # ---------- P1 training window ----------
    win = {}
    for a in ("A0", "B", "C"):
        d = runs[a]
        x = d[(d.episode >= 801) & (d.episode <= 850)].uav_episode_reward
        win[a] = float(x.mean()) if len(x) == 50 else float("nan")
    win["w042"] = float(ref_w[(ref_w.episode >= 801) & (ref_w.episode <= 850)]
                        .uav_episode_reward.mean())
    win["v53"] = float(ref_v[(ref_v.episode >= 801) & (ref_v.episode <= 850)]
                       .uav_episode_reward.mean())
    print("\n--- P1 training window ep801-850 mean reward ---")
    print({k: round(v, 2) for k, v in win.items()})

    # ---------- P0 compliance ----------
    dg = load_diag(ARMS["C"])
    p0 = {}
    a = dg.set_index("episode")["alpha_prior"]
    p0["alpha_ok"] = all(abs(float(a.get(e, np.nan)) - t) < 5e-4
                         for e, t in {800: 0.0, 810: 0.02, 830: 0.06, 850: 0.10}.items()) \
        if len(dg) >= 850 else None
    if len(dg) >= 850:
        calls_warm = int(dg.loc[dg.episode <= 800, "llm_calls"].iloc[-1])
        calls_850 = int(dg.loc[dg.episode == 850, "llm_calls"].iloc[0])
        fail_850 = int(dg.loc[dg.episode == 850, "llm_fail"].iloc[0])
        sub = dg[(dg.episode >= 801) & (dg.episode <= 850)]
        eff = np.exp(sub.uav_prior_entropy.astype(float))
        p0.update(calls_warm=calls_warm, calls_850=calls_850, fail_850=fail_850,
                  eff_min=float(eff.min()), eff_max=float(eff.max()))
        pf = ROOT / "runs" / ARMS["C"] / "llm_priors.jsonl"
        ok_pos, n_rows = True, 0
        for line in pf.open(encoding="utf-8"):
            r = json.loads(line)
            if not (801 <= int(r["episode"]) <= 850):
                continue
            n_rows += 1
            for k, v in r["uav_priors"].items():
                arr = np.asarray(v, float)
                if arr.size != 25 or not np.all(np.isfinite(arr)) or not np.all(arr > 0):
                    ok_pos = False
        p0.update(prior_rows=n_rows, prior_positive_ok=ok_pos)
    warm_means = {}
    for name, run in {"A0": ARMS["A0"], "B": ARMS["B"], "C": ARMS["C"]}.items():
        d = runs[name]
        w = d[d.episode <= 800].uav_episode_reward
        warm_means[name] = float(w.mean()) if len(w) >= 800 else float("nan")
    wm_w042 = float(ref_w[ref_w.episode <= 800].uav_episode_reward.mean())
    print("\n--- P0 compliance (C) ---")
    print("alpha_ok:", p0.get("alpha_ok"), "| calls_warm:", p0.get("calls_warm"),
          "calls_850:", p0.get("calls_850"), "fail_850:", p0.get("fail_850"),
          "| eff:", p0.get("eff_min"), p0.get("eff_max"),
          "| prior_rows:", p0.get("prior_rows"), "pos_ok:", p0.get("prior_positive_ok"))
    print("warm means:", {k: round(v, 2) for k, v in warm_means.items()},
          "w042:", round(wm_w042, 2))

    # ---------- P2 fixed eval ----------
    if not args.skip_eval:
        for arm in ("A0", "B", "C"):
            try:
                run_fixed_eval(arm, args.workers)
            except SystemExit as exc:
                print("[wait]", exc)
    evals = {}
    for arm in ("A0", "B", "C"):
        try:
            evals[arm] = read_eval(arm)
        except SystemExit as exc:
            print("[missing eval]", exc)
    if len(evals) == 3:
        tab = pd.concat(evals.values()).pivot(index="ckpt", columns="arm",
                                              values=["reward", "ssr", "thr", "soj", "compl", "efly"])
        print("\n--- P2 fixed eval (48 seeds, greedy, no teacher) ---")
        print(tab.round(3).to_string())
        p2 = True
        for ep in (830, 850):
            c = evals["C"].set_index("ckpt").loc[ep]
            a0 = evals["A0"].set_index("ckpt").loc[ep]
            b = evals["B"].set_index("ckpt").loc[ep]
            r_ok = c.reward >= 0.95 * min(a0.reward, b.reward)
            s_ok = c.ssr >= 0.95 * a0.ssr
            cm_ok = c.compl >= 0.95 * a0.compl
            print(f"ep{ep}: reward C={c.reward:.2f} A0={a0.reward:.2f} B={b.reward:.2f} "
                  f"{'PASS' if r_ok else 'FAIL'} | SSR {c.ssr:.3f} vs A0 {a0.ssr:.3f} "
                  f"{'PASS' if s_ok else 'FAIL'} | compl {c.compl:.3f} vs {a0.compl:.3f} "
                  f"{'PASS' if cm_ok else 'FAIL'}")
            p2 = p2 and r_ok and s_ok and cm_ok
        print("P2:", "PASS" if p2 else "FAIL")
    else:
        print("[P2] not ready: run after A0/B reach 850 and C reaches 850")

    # ---------- P3 stats ----------
    print("\n--- P3 (non-binding) ---")
    print("C vs B priors:", p3_stats())
    print("window diff C-A0:", round(win["C"] - win["A0"], 2) if np.isfinite(win["C"]) else "NA",
          " C-B:", round(win["C"] - win["B"], 2) if np.isfinite(win["C"]) else "NA",
          " C-w042:", round(win["C"] - win["w042"], 2) if np.isfinite(win["C"]) else "NA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

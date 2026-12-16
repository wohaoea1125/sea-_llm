#!/usr/bin/env python
"""v79 fixed-scene evaluation (teacher removed, frozen DDQN jammer) for arms
A / F / FOff / FDecay / D / C.

Three pre-registered evaluation modes, same frozen DDQN jammer
(runs/v53_efly_w10_2000_seed0/ckpt/ckpt_ep00800.pt), 80 steps/episode, exactly
the v55/v77/v78 no-LLM protocol (use_llm_uav=False, use_llm_jammer=False):

  greedy            : UE selection argmax + continuous action deterministic
                      (PRIMARY criterion, identical to v78 primary)
  stochastic        : UE selection softmax(T=1) + continuous action sampled
                      (SECONDARY criterion)
  mixed_stoch_det   : UE selection softmax(T=1) + continuous action deterministic
                      (added diagnostic criterion in v79)

Seed sets
---------
  main      : 98001..98048 (48 paired scenes, identical to v77/v78 longitudinal)
  confirm   : 99001..99048 (48 NEW independent scenes, pre-registered here and
              never used for any training/temperature choice)

Outputs under reports/v79_2026-12-16/stage2_eval/:
  eval_protocol_preregister.json
  raw_eval_{seedset}_{mode}.csv
  evalseeds_{seedset}_{mode}_{arm}_ep{XXXXX}.csv
  fixed_eval_{seedset}_{mode}_summary.csv
  fixed_eval_{seedset}_{mode}_paired.csv
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v78_diag_stage1 as S  # noqa: E402

ARMS = ["A", "F", "FOff", "FDecay", "D", "C"]
SRC_RUN = {
    "A": "v77_A_seed0", "F": "v78_F_seed0", "FOff": "v78_F_seed0",
    "FDecay": "v78_F_seed0", "D": "v78_D_seed0", "C": "v77_C_seed0",
}
SRC_PROTO = {
    "A": "_v77eval_proto_A", "F": "_v78eval_proto_F", "FOff": "_v78eval_proto_F",
    "FDecay": "_v78eval_proto_F", "D": "_v78eval_proto_D", "C": "_v77eval_proto_C",
}
RUNS = {a: f"v79_{a}_seed0" for a in ARMS}
PROTOS = {a: ROOT / "runs" / f"_v79eval_proto_{a}" / "protocol_resolved.json" for a in ARMS}
S.RUNS = dict(RUNS)
S.PROTOS = dict(PROTOS)
S.SCRATCH = ROOT / "runs" / "_v79_eval_ctx"

REP = ROOT / "reports" / "v79_2026-12-16" / "stage2_eval"
MODES = {
    "greedy": ("argmax", 1.0, "det"),
    "stochastic": ("temp", 1.0, "stoch"),
    "mixed_stoch_det": ("temp", 1.0, "det"),
}
SEEDSETS = {
    "main": list(range(98001, 98049)),
    "confirm": list(range(99001, 99049)),
}
METRICS = ["reward", "ssr", "thr", "soj", "compl", "efly", "delay", "sim",
           "end_backlog", "unserved_frac", "low_served_frac",
           "unserved_last40_frac", "unserved_first40_frac", "hhi",
           "max_share", "ent_norm", "top1", "margin"]
PAIRS = [("F", "A"), ("FOff", "A"), ("FDecay", "A"),
         ("F", "FOff"), ("F", "FDecay"), ("FDecay", "FOff"),
         ("D", "A"), ("C", "A"), ("F", "D"), ("F", "C"), ("D", "C")]


def preregister() -> Path:
    REP.mkdir(parents=True, exist_ok=True)
    p = REP / "eval_protocol_preregister.json"
    rec = {
        "v79_preregistration": True,
        "registered_before_v79_final_eval": True,
        "teacher": "removed (use_llm_uav=False, use_llm_jammer=False)",
        "jammer": "frozen DDQN v53 ep800 (argmax)",
        "steps_per_episode": 80,
        "arms": ARMS,
        "modes": {
            "greedy": {"ue_head": "argmax", "continuous_head": "deterministic",
                       "role": "PRIMARY criterion"},
            "stochastic": {"ue_head": "softmax T=1", "continuous_head": "stochastic",
                           "role": "SECONDARY criterion"},
            "mixed_stoch_det": {"ue_head": "softmax T=1",
                                "continuous_head": "deterministic",
                                "role": "added diagnostic criterion"},
        },
        "seed_sets": {
            "main": {"reset_seeds": "98001..98048", "n": 48,
                     "use": "longitudinal paired evaluation (same as v77/v78)"},
            "confirm": {"reset_seeds": "99001..99048", "n": 48,
                        "use": "new independent final-confirmation scenes; never used for "
                               "training, temperature selection or interim tuning"},
        },
        "temperature_selection_seeds": {
            "search": "97001..97020", "confirm": "97501..97540",
            "note": "used only for Stage-1 F temperature scan; disjoint from eval seed sets"},
        "checkpoints": [200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000],
        "training_reward_auc_windows": [[1, 200], [1, 500], [1, 1000], [1, 2000]],
        "sustained_threshold_rule": "first episode e whose 10-episode trailing mean >= threshold "
                                    "and the next 10 episodes' mean also >= threshold "
                                    "(sustained for >=20 episodes); thresholds for ONLINE "
                                    "training reward: -90,-70,-50,0,+50,+100",
        "fixed_eval_greedy_thresholds": [-300, -250, -200, -150, -100, -50, 0],
        "diff_rule": "report absolute reward differences and paired t-statistics; never rely "
                     "on percentages around zero; seed0 is a preliminary long-horizon screen",
        "v78_primary_note": "primary criterion remains greedy; stochastic improvement does not "
                            "replace the pre-registered greedy endpoint",
    }
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        assert old == rec, "pre-registration file exists with different content"
    else:
        p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def prep_arm(arm: str) -> None:
    run_dir = ROOT / "runs" / RUNS[arm]
    ckdir = run_dir / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    src200 = ROOT / "runs" / SRC_RUN[arm] / "ckpt" / "ckpt_ep00200.pt"
    dst200 = ckdir / "ckpt_ep00200.pt"
    if not dst200.exists():
        shutil.copy2(src200, dst200)
    proto_dir = ROOT / "runs" / f"_v79eval_proto_{arm}"
    proto_dir.mkdir(parents=True, exist_ok=True)
    pp = proto_dir / "protocol_resolved.json"
    if not pp.exists():
        shutil.copy2(ROOT / "runs" / SRC_PROTO[arm] / "protocol_resolved.json", pp)


def list_ckpts(arm: str, requested=None):
    prep_arm(arm)
    have = sorted(int(Path(f).stem.rsplit("ep", 1)[-1])
                  for f in glob.glob(str(ROOT / "runs" / RUNS[arm] / "ckpt" / "ckpt_ep*.pt")))
    if requested:
        have = [e for e in have if e in set(requested)]
    return have


def summarize(seedset: str, mode: str, arms, ckpts_map) -> None:
    raw = REP / f"raw_eval_{seedset}_{mode}.csv"
    if not raw.exists():
        return
    df = pd.read_csv(raw)
    rows, prow, tables = [], [], {}
    for a in arms:
        for ep in ckpts_map[a]:
            d = df[(df["arm"] == a) & (df["ckpt"] == ep)].sort_values("reset_seed")
            if d.empty:
                continue
            d = d.copy()
            d["coverage"] = 1.0 - d["unserved_frac"]
            cols = [c for c in METRICS if c in d.columns] + ["coverage", "freq_0", "freq_1", "freq_2",
                                                              "freq_3", "freq_4"]
            d[["reset_seed"] + cols + ["arm", "ckpt", "disc_mode", "disc_temp", "cont_mode"]] \
                .to_csv(REP / f"evalseeds_{seedset}_{mode}_{a}_ep{ep:05d}.csv", index=False)
            tables[(a, ep)] = d
            r = {"arm": a, "checkpoint_episode": ep, "n": len(d), "mode": mode, "seedset": seedset}
            for k in METRICS:
                r[k] = float(d[k].mean())
                r[k + "_se"] = float(d[k].std(ddof=1) / np.sqrt(len(d)))
            r["coverage"] = float(d["coverage"].mean())
            rows.append(r)
    summ = pd.DataFrame(rows)
    if summ.empty:
        return
    summ.to_csv(REP / f"fixed_eval_{seedset}_{mode}_summary.csv", index=False)
    print(f"\n=== v79 {seedset} {mode} eval ===")
    print(summ[["arm", "checkpoint_episode", "n", "reward", "reward_se", "ssr", "thr",
                "soj", "compl", "efly", "delay", "sim", "end_backlog", "coverage",
                "unserved_last40_frac"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for (a, b) in PAIRS:
        if a not in arms or b not in arms:
            continue
        for ep in ckpts_map.get(a, []):
            if ep not in ckpts_map.get(b, []):
                continue
            da, db = tables.get((a, ep)), tables.get((b, ep))
            if da is None or db is None or da.empty or db.empty:
                continue
            m = da.set_index("reset_seed").join(db.set_index("reset_seed"),
                                                lsuffix="_a", rsuffix="_b")
            r = {"arm": a, "vs": b, "checkpoint_episode": ep, "mode": mode, "seedset": seedset}
            for k in METRICS:
                diff = m[f"{k}_a"] - m[f"{k}_b"]
                r[f"d_{k}"] = float(diff.mean())
                sd = diff.std(ddof=1)
                r[f"t_{k}"] = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else float("nan")
            prow.append(r)
    if prow:
        pdiff = pd.DataFrame(prow)
        pdiff.to_csv(REP / f"fixed_eval_{seedset}_{mode}_paired.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-sets", nargs="*", default=["main", "confirm"],
                    choices=list(SEEDSETS))
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    ap.add_argument("--arms", nargs="*", default=ARMS, choices=ARMS)
    ap.add_argument("--ckpts", type=int, nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    preregister()
    ckpts_map = {arm: list_ckpts(arm, a.ckpts) for arm in a.arms}
    if not any(ckpts_map.values()):
        raise SystemExit("no checkpoints found")
    for ss in a.seed_sets:
        for mode in a.modes:
            dm, T, cm = MODES[mode]
            tasks = []
            for arm in a.arms:
                for ep in ckpts_map[arm]:
                    tasks.append((arm, ep, dm, T, cm, SEEDSETS[ss]))
            if not tasks:
                continue
            raw = REP / f"raw_eval_{ss}_{mode}.csv"
            # Merge with any earlier raw results for other arms/ckpts to keep one table.
            # Only evaluate (arm, ckpt, seed) triples not already present in raw.
            if raw.exists():
                old = pd.read_csv(raw)
                done = set(zip(old["arm"].astype(str), old["ckpt"].astype(int),
                               old["reset_seed"].astype(int)))
                tasks_missing = []
                for (arm, ep, dm_, T_, cm_, seeds) in tasks:
                    miss = [s for s in seeds if (arm, ep, int(s)) not in done]
                    if miss:
                        tasks_missing.append((arm, ep, dm_, T_, cm_, miss))
                print(f"[resume] {ss} {mode}: existing rows={len(old)}, "
                      f"missing task groups={len(tasks_missing)}", flush=True)
                if tasks_missing:
                    tmp = REP / f"_tmp_raw_{ss}_{mode}.csv"
                    S.run_tasks(tasks_missing, a.workers, tmp)
                    new = pd.read_csv(tmp)
                    pd.concat([old, new], ignore_index=True).to_csv(raw, index=False)
                    tmp.unlink(missing_ok=True)
            else:
                S.run_tasks(tasks, a.workers, raw)
            summarize(ss, mode, a.arms, ckpts_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
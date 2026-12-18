#!/usr/bin/env python
"""Fixed-scene evaluation for v81 DeployGate checkpoints (reuses v80 rollout)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_v80_2026_12_17 as E  # noqa: E402
import v78_diag_stage1 as S  # noqa: E402

OUT_DEFAULT = ROOT / "reports" / "v81_2026-12-18" / "deploygate_eval"
SEEDSETS = {
    "main": list(range(98001, 98049)),
    "confirm": list(range(99501, 99548 + 1)),
}
MODES = {
    "greedy": ("argmax", 1.0, "det"),
    "stochastic": ("temp", 1.0, "stoch"),
    "mixed": ("temp", 1.0, "det"),
}


for _sd in (0, 1, 2):
    _key = f"DeployGate_s{_sd}"
    S.RUNS[_key] = f"v81_DeployGate_seed{_sd}"
    S.PROTOS[_key] = ROOT / "runs" / "_v79eval_proto_FDecay" / "protocol_resolved.json"
S.SCRATCH = ROOT / "runs" / "_v81_deploygate_eval_ctx"


def configure_runs(seeds, ckpts, out_dir):
    for sd in seeds:
        key = f"DeployGate_s{sd}"
        S.RUNS[key] = f"v81_DeployGate_seed{sd}"
        S.PROTOS[key] = ROOT / "runs" / "_v79eval_proto_FDecay" / "protocol_resolved.json"
    S.SCRATCH = ROOT / "runs" / "_v81_deploygate_eval_ctx"
    # pass through ckpt naming; S.build_runner uses ckpt_ep int -> ckpt_ep%05d.pt
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--ckpts", default="100,200,300,400,500,750,1000,1250,1500,1750,2000")
    ap.add_argument("--modes", default="greedy")
    ap.add_argument("--seedset", default="main", choices=list(SEEDSETS.keys()))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--raw-out", default="")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    ckpts = [int(x) for x in a.ckpts.split(",") if x.strip()]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    configure_runs(seeds, ckpts, od)
    scene_seeds = SEEDSETS[a.seedset]

    for mode in modes:
        disc_mode, disc_temp, cont_mode = MODES[mode]
        raw_path = Path(a.raw_out) if a.raw_out else od / f"raw_eval_{a.seedset}_{mode}_{a.tag}.csv"
        existing = pd.DataFrame()
        if a.skip_existing and raw_path.exists():
            existing = pd.read_csv(raw_path)
        have = set()
        if len(existing):
            for _, r in existing.iterrows():
                have.add((str(r["arm"]), int(r["train_seed"]), int(r["ckpt"]), int(r["reset_seed"])))
        tasks = []
        for sd in seeds:
            key = f"DeployGate_s{sd}"
            for ck in ckpts:
                need = [s for s in scene_seeds if ("DeployGate", sd, ck, int(s)) not in have]
                if need:
                    tasks.append((key, ck, disc_mode, disc_temp, cont_mode, need))
        print(f"[eval-v81] seedset={a.seedset} mode={mode} tasks={len(tasks)} "
              f"seeds={seeds} ckpts={ckpts}", flush=True)
        if tasks:
            new_raw = E._run_tasks(tasks, a.workers)
            all_raw = pd.concat([existing, new_raw], ignore_index=True) if len(existing) else new_raw
            all_raw = all_raw.drop_duplicates(
                subset=["arm", "train_seed", "ckpt", "reset_seed"], keep="last")
            all_raw.to_csv(raw_path, index=False)
        else:
            all_raw = existing
        # summarize per arm/seed/ckpt (scene mean)
        cols = [c for c in E.SUMMARY_COLS if c in all_raw.columns]
        rows = []
        for (arm, sd, ck), d in all_raw.groupby(["arm", "train_seed", "ckpt"]):
            r = {"seedset": a.seedset, "mode": mode, "arm": arm,
                 "train_seed": int(sd), "ckpt": int(ck), "n_scenes": int(len(d))}
            for c in cols:
                r[c] = float(d[c].mean())
            rows.append(r)
        summ = pd.DataFrame(rows).sort_values(["arm", "train_seed", "ckpt"])
        summ.to_csv(od / f"summary_{a.seedset}_{mode}_{a.tag}.csv", index=False)
        print(f"[eval-v81] wrote {raw_path} rows={len(all_raw)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
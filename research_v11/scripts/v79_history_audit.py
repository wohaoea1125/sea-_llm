#!/usr/bin/env python
"""v79 Stage 0: audit historical training logs (v53/v55/v77/v78) for long-horizon context.

Outputs reports/v79_2026-12-16/stage0/history_audit.csv and history_protocols.json.
These are *context* only: v53/v55 trained a learning DDQN jammer with a different
teacher (v55 = full-distribution LLM prior mixture at alpha>0), so they are NOT
formal fair controls for v79.  Formal controls are v77-A and v78-D/E/F (same
frozen jammer, same protocol).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "v79_2026-12-16" / "stage0"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "v53_seed0": "v53_efly_w10_2000_seed0",
    "v55_seed0": "v55_llm_v53_2000_seed0",
    "v77_A": "v77_A_seed0",
    "v77_B": "v77_B_seed0",
    "v77_C": "v77_C_seed0",
    "v78_D": "v78_D_seed0",
    "v78_E": "v78_E_seed0",
    "v78_F": "v78_F_seed0",
}
WINDOWS = [
    (1, 100), (101, 200), (1, 200), (201, 500), (301, 500),
    (501, 1000), (1001, 1500), (1501, 2000), (200, 200), (500, 500),
    (1000, 1000), (1500, 1500), (2000, 2000),
]


def main() -> int:
    rows = []
    protos = {}
    for arm, run in RUNS.items():
        f = glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN_*.csv"))
        if not f:
            continue
        d = pd.read_csv(f[0])
        r = d.set_index("episode")["uav_episode_reward"]
        rec = {"arm": arm, "run": run, "n_rows": int(len(d)),
               "max_episode": int(r.index.max()),
               "first_episode": int(r.index.min())}
        for lo, hi in WINDOWS:
            key = f"win_{lo}_{hi}" if lo != hi else f"ep{lo}"
            rec[key] = float(r.loc[lo:hi].mean()) if hi <= r.index.max() else float("nan")
        rows.append(rec)
        pj = ROOT / "runs" / run / "protocol_resolved.json"
        if pj.exists():
            p = json.loads(pj.read_text(encoding="utf-8"))
            flat = {}

            def walk(x, pre=""):
                if isinstance(x, dict):
                    for k, v in x.items():
                        walk(v, f"{pre}.{k}" if pre else k)
                else:
                    flat[pre] = x
            walk(p)
            keys = [k for k in flat if any(t in k.split(".")[-1] for t in
                    ("jammer_mode", "jammer_ckpt", "uav_ckpt", "use_llm", "selective",
                     "max_train_episodes", "team_reward", "alpha_prior", "beta_kl",
                     "seed", "prior_mode", "stochastic", "eval"))]
            protos[arm] = {"run": run, "fields": {k: flat[k] for k in keys}}
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "history_audit.csv", index=False)
    (OUT / "history_protocols.json").write_text(json.dumps(protos, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.round(1).to_string(index=False))
    for arm, v in protos.items():
        print("==", arm)
        for k, val in v["fields"].items():
            print("  ", k, "=", val)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Progress + LLM health check for the v55 (v53 + LLM prior) arm.

The main training CSV does not carry the prior diagnostics, so this reads
`llm_diag_*.csv` separately. Three things must stay true or the arm is silently
equivalent to v53:

1. `llm_fail` stays 0 (a fallback means uniform priors).
2. `uav_prior_entropy` is well below log(25)=3.219 (else the model is not saying
   anything and the entropy gate in `_mixed_probs` switches it off).
3. `alpha_prior` anneals 0.60 -> 0.15 over 800 episodes.

Usage:
    /d/anaconda/python.exe scripts/check_v55.py [--json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

RUN = "runs/v55_llm_v53_2000_seed0"
TOTAL = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    out = {"run": RUN, "ok": False}
    main_csv = glob.glob(os.path.join(RUN, "MAPPO_*.csv"))
    if not main_csv:
        out["error"] = "no MAPPO csv yet"
        print(json.dumps(out, ensure_ascii=False) if args.json else "NO_CSV")
        return
    import pandas as pd

    d = pd.read_csv(main_csv[0])
    ep = int(d["episode"].max())
    out["episode"] = ep
    out["progress_pct"] = round(100.0 * ep / TOTAL, 1)

    diag = glob.glob(os.path.join(RUN, "llm_diag_*.csv"))
    if diag:
        g = pd.read_csv(diag[0])
        last = g.tail(200)
        out["alpha_prior"] = round(float(g["alpha_prior"].iloc[-1]), 4)
        out["prior_entropy_mean200"] = round(float(last["uav_prior_entropy"].mean()), 4)
        out["entropy_ceiling"] = 3.219
        out["llm_calls_total"] = int(g["llm_calls"].iloc[-1])
        out["llm_fail_total"] = int(g["llm_fail"].iloc[-1])
        out["gate_off"] = bool(out["prior_entropy_mean200"] > 0.92 * 3.219)

    tail = d.tail(50)
    out["soj_last50"] = round(float(tail["avg_completed_task_sojourn_s"].mean()), 4)
    out["thr_last50"] = round(float(tail["total_episode_throughput_mbits"].mean()), 1)
    out["ssr_last50"] = round(float(tail["avg_ssr_msuts_per_s"].mean()), 4)

    try:
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*v55*' } | Measure-Object).Count"],
            capture_output=True, text=True, timeout=25)
        out["alive"] = ps.stdout.strip() not in ("", "0")
    except Exception:
        out["alive"] = None

    out["ok"] = (out.get("llm_fail_total", 0) == 0
                 and not out.get("gate_off", True)
                 and out.get("alive", False))

    if args.json:
        print(json.dumps(out, ensure_ascii=False))
        return

    print(f"v55 ep={out['episode']}/{TOTAL} ({out['progress_pct']}%)  alive={out['alive']}")
    print(f"  alpha={out.get('alpha_prior')}  H_prior(200)={out.get('prior_entropy_mean200')}"
          f" / ceiling 3.219  gate_off={out.get('gate_off')}")
    print(f"  llm calls={out.get('llm_calls_total')}  fails={out.get('llm_fail_total')}")
    print(f"  last50: soj={out['soj_last50']}  thr={out['thr_last50']}  ssr={out['ssr_last50']}")
    print("  VERDICT:", "HEALTHY" if out["ok"] else "CHECK")
    if not out["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

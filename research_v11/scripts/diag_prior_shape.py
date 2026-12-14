"""Diagnose the actual shape of the LLM priors written to disk.

For every episode in llm_priors.jsonl compute, per UAV:
  entropy (nat), effective support exp(H), top-1 mass, number of non-zeros,
  ratio of top-1 to uniform.
Then report how often the entropy gate in _mixed_probs would fire
(gate = H < 0.92 * ln(25) = 2.961).

Usage: python scripts/diag_prior_shape.py <run_dir> [<run_dir> ...]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def scan(run_dir: Path) -> pd.DataFrame:
    f = run_dir / "llm_priors.jsonl"
    rows = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ep = rec.get("episode")
            for aid, arr in (rec.get("uav_priors") or {}).items():
                p = np.asarray(arr, dtype=float).ravel()
                if p.size == 0 or not np.isfinite(p).all():
                    continue
                p = np.clip(p, 0.0, None)
                s = p.sum()
                if s <= 0:
                    continue
                p = p / s
                nz = p[p > 0]
                h = float(-(nz * np.log(nz)).sum())
                rows.append(dict(episode=ep, uav=aid, H=h, eff_n=float(np.exp(h)),
                                 top1=float(p.max()), nz=int((p > 0).sum()),
                                 top1_over_unif=float(p.max() * p.size),
                                 gate_off=bool(h >= 0.92 * np.log(p.size))))
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    dirs = [Path(a) if Path(a).is_absolute() else ROOT / a for a in argv[1:]]
    if not dirs:
        print(__doc__)
        return 2
    for d in dirs:
        if not (d / "llm_priors.jsonl").exists():
            print(f"{d.name}: no llm_priors.jsonl")
            continue
        df = scan(d)
        if df.empty:
            print(f"{d.name}: empty")
            continue
        print(f"\n=== {d.name}  ({df.episode.nunique()} episodes x {df.uav.nunique()} uav = {len(df)} priors)")
        print(f"  entropy H      mean {df.H.mean():.3f}  p05 {df.H.quantile(.05):.3f}  "
              f"p50 {df.H.median():.3f}  p95 {df.H.quantile(.95):.3f}   (ln25=3.219)")
        print(f"  effective n    mean {df.eff_n.mean():.2f}   p05 {df.eff_n.quantile(.05):.2f}   "
              f"p95 {df.eff_n.quantile(.95):.2f}")
        print(f"  top-1 mass     mean {df.top1.mean():.3f}  p95 {df.top1.quantile(.95):.3f}")
        print(f"  top1/uniform   mean {df.top1_over_unif.mean():.2f}x")
        print(f"  non-zeros      mean {df.nz.mean():.1f} / {int(df.nz.max())}")
        print(f"  entropy gate OFF (alpha ignored) in {100 * df.gate_off.mean():.1f}% of priors")
        by_ep = df.groupby("episode").eff_n.mean()
        for lo, hi in [(1, 200), (201, 400), (401, 800), (801, 1200), (1201, 2000)]:
            seg = by_ep[(by_ep.index >= lo) & (by_ep.index <= hi)]
            if len(seg):
                print(f"    ep{lo:4d}-{hi:4d}: eff_n {seg.mean():5.2f}   "
                      f"gate_off {100 * df[(df.episode >= lo) & (df.episode <= hi)].gate_off.mean():5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

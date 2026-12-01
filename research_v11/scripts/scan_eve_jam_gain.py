"""Parallel zero-training scan over jammer-to-Eve attenuation (dB)."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
MAIN = ROOT / "configs" / "main.yaml"
RUNS = ROOT / "runs"
UAV = RUNS / "stage1b_ssr15_nok_seed0" / "ckpt" / "ckpt_ep00500.pt"
JAM = RUNS / "stage2b_jammer_signed03_seed0" / "ckpt" / "ckpt_ep00500.pt"


def arm(gain_db: float, episodes: int, seed: int, out_root: Path) -> tuple[str, Path]:
    tag = f"gain_{gain_db:+.0f}db".replace("+", "p").replace("-", "m")
    out = out_root / tag
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    cfg = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    cfg["scene"]["eve_jam_gain_db"] = float(gain_db)
    cpath = out_root / "configs" / f"{tag}.yaml"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_train.py"), "--config", str(cpath),
           "--output-dir", str(out), "--episodes", str(episodes), "--seed", str(seed),
           "--no-llm", "--disable-k-penalty", "--ssr-weight", "1.5",
           "--uav-ckpt", str(UAV), "--jammer-ckpt", str(JAM), "--reset-seed-stride", "1"]
    with (out_root / f"{tag}_stdout.log").open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
    if rc:
        raise SystemExit(f"gain {gain_db} failed: {rc}")
    return f"{gain_db:+.0f} dB", out


def summary(run: Path) -> dict:
    link = next(run.glob("link_diag*.csv")); ep = next(run.glob("MAPPO*.csv"))
    with link.open(newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if int(float(r["is_target_channel"]))]
    d = np.asarray([float(r["jammer_delta_ssr_msuts_per_s"]) for r in rows])
    p = np.asarray([float(r["jammer_delta_phi_b_msuts_per_s"]) for r in rows])
    with ep.open(newline="", encoding="utf-8-sig") as fh: er = list(csv.DictReader(fh))
    return {"target_links": len(rows), "dssr_positive_fraction": float(np.mean(d > 0)),
            "mean_dssr": float(d.mean()), "mean_dphi_b": float(p.mean()),
            "mean_ssr_nojam": float(np.mean([float(r["ssr_nojam_msuts_per_s"]) for r in rows])),
            "mean_ssr_jam": float(np.mean([float(r["ssr_msuts_per_s"]) for r in rows])),
            "completion": float(np.mean([float(r["avg_task_completion_ratio"]) for r in er])),
            "delay_s": float(np.mean([float(r["avg_episode_delay"]) for r in er]))}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--gains", default="0,-3,-6,-10,-15")
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--out", default=str(RUNS / "scan_eve_jam_gain")); a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    gains = [float(x) for x in a.gains.split(",")]
    with ThreadPoolExecutor(max_workers=len(gains)) as pool:
        pairs = list(pool.map(lambda g: arm(g, a.episodes, a.seed, out), gains))
    table = {label: summary(path) for label, path in pairs}
    (out / "scan_summary.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())

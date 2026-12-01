"""Zero-training feasibility scan over Eve's geometry.

The default V11 Eve is in the coastal land strip, close to the land jammer.
This diagnostic keeps both frozen policies and all random seeds paired while
changing only Eve's zone.  It is not a training result and never changes the
main configuration.
"""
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
UAV_CKPT = RUNS / "stage1b_ssr15_nok_seed0" / "ckpt" / "ckpt_ep00500.pt"
JAM_CKPT = RUNS / "stage2b_jammer_signed03_seed0" / "ckpt" / "ckpt_ep00500.pt"


def run_arm(mode: str, episodes: int, seed: int, out_root: Path) -> Path:
    cfg = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    cfg["scene"]["eve_zone_mode"] = mode
    out = out_root / mode
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing arm: {out}")
    arm_cfg = out_root / "configs" / f"{mode}.yaml"
    arm_cfg.parent.mkdir(parents=True, exist_ok=True)
    arm_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_train.py"),
           "--config", str(arm_cfg), "--output-dir", str(out),
           "--episodes", str(episodes), "--seed", str(seed), "--no-llm",
           "--disable-k-penalty", "--ssr-weight", "1.5",
           "--uav-ckpt", str(UAV_CKPT), "--jammer-ckpt", str(JAM_CKPT),
           "--reset-seed-stride", "1"]
    with (out_root / f"{mode}_stdout.log").open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"geometry arm {mode} failed with exit code {rc}")
    return out


def summarise(run_dir: Path) -> dict:
    link = next(run_dir.glob("link_diag*.csv"))
    episode = next(run_dir.glob("MAPPO*.csv"))
    with link.open(newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if int(float(r["is_target_channel"])) == 1]
    d_ssr = np.asarray([float(r["jammer_delta_ssr_msuts_per_s"]) for r in rows])
    d_phi = np.asarray([float(r["jammer_delta_phi_b_msuts_per_s"]) for r in rows])
    ssr0 = np.asarray([float(r["ssr_nojam_msuts_per_s"]) for r in rows])
    ssr1 = np.asarray([float(r["ssr_msuts_per_s"]) for r in rows])
    with episode.open(newline="", encoding="utf-8-sig") as fh:
        ep = list(csv.DictReader(fh))
    return {
        "episodes": len(ep), "target_links": len(rows),
        "frac_dssr_positive": float(np.mean(d_ssr > 0)),
        "mean_dssr": float(np.mean(d_ssr)),
        "mean_dphi_b": float(np.mean(d_phi)),
        "mean_ssr_nojam": float(np.mean(ssr0)),
        "mean_ssr_jam": float(np.mean(ssr1)),
        "uav_completion": float(np.mean([float(r["avg_task_completion_ratio"]) for r in ep])),
        "uav_delay_s": float(np.mean([float(r["avg_episode_delay"]) for r in ep])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="coastal_land,sea,far_land")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--out", default=str(RUNS / "scan_eve_geometry"))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        runs = list(pool.map(lambda m: run_arm(m, args.episodes, args.seed, out), modes))
    table = {mode: summarise(run) for mode, run in zip(modes, runs)}
    (out / "scan_summary.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

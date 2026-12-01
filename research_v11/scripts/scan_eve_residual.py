"""Zero-training feasibility scan over Eve's residual-jammer coefficient rho.

Chapter 4 Eq. (4-12) defines Eve's interference as ``rho * P_j * g_je`` with
``rho in [0, 1]``: the fraction of jammer power that survives Eve's own
interference rejection.  The V11 code has carried ``rho = 1.0`` since the first
commit, i.e. an eavesdropper that rejects nothing.  Under that setting a
ground jammer parked in the same coastal strip as Eve suppresses Eve far more
than an aerial base station, so jamming *raises* secrecy and the jammer's task
"reduce SSR" is physically ill-posed.

This script answers one question without training anything:

    For which rho does the action space actually contain a policy that lowers
    Bob's semantic rate AND lowers SSR at the same time?

Protocol
--------
* UAV policy: frozen ``stage1b_ssr15_nok_seed0/ckpt_ep00500.pt`` (argmax).
* Jammer policy: frozen ``stage2b_jammer_signed03_seed0/ckpt_ep00500.pt`` (argmax).
* Same 20 environment seeds (10000..10019) for every rho, so arms are paired.
* Only ``eve_jam_residual_factor`` changes between arms.

Usage
-----
    python scripts/scan_eve_residual.py --rhos 0,0.1,0.3,0.5,1.0 --episodes 20
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
MAIN = ROOT / "configs" / "main.yaml"
RUNS = ROOT / "runs"

UAV_CKPT = RUNS / "stage1b_ssr15_nok_seed0" / "ckpt" / "ckpt_ep00500.pt"
JAM_CKPT = RUNS / "stage2b_jammer_signed03_seed0" / "ckpt" / "ckpt_ep00500.pt"


def run_arm(rho: float, episodes: int, seed_base: int, out_root: Path) -> Path:
    cfg = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    cfg["reward"]["eve_jam_residual_factor"] = float(rho)
    tag = f"rho_{rho:.2f}".replace(".", "p")
    run_dir = out_root / tag
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite existing arm: {run_dir}")
    arm_cfg = out_root / "configs" / f"{tag}.yaml"
    arm_cfg.parent.mkdir(parents=True, exist_ok=True)
    arm_cfg.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    cmd = [
        sys.executable, str(ROOT / "scripts" / "run_train.py"),
        "--config", str(arm_cfg),
        "--output-dir", str(run_dir),
        "--episodes", str(episodes),
        "--seed", str(seed_base),
        "--no-llm",
        "--disable-k-penalty",
        "--ssr-weight", "1.5",
        "--uav-ckpt", str(UAV_CKPT),
        "--jammer-ckpt", str(JAM_CKPT),
        "--reset-seed-stride", "1",
    ]
    log = out_root / f"{tag}_stdout.log"
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"arm rho={rho} failed with exit code {rc}; see {log}")
    return run_dir


def summarise(run_dir: Path) -> dict:
    links = glob.glob(str(run_dir / "link_diag*.csv"))
    epis = glob.glob(str(run_dir / "MAPPO*.csv"))
    if not links or not epis:
        raise SystemExit(f"missing logs under {run_dir}")
    rows = []
    with open(links[0], newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            if int(float(rec["is_target_channel"])) != 1:
                continue
            rows.append((float(rec["jammer_delta_ssr_msuts_per_s"]),
                         float(rec["jammer_delta_phi_b_msuts_per_s"]),
                         float(rec["ssr_nojam_msuts_per_s"]),
                         float(rec["ssr_msuts_per_s"])))
    a = np.asarray(rows, dtype=float)
    d_ssr, d_phib, ssr0, ssr1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]

    with open(epis[0], newline="", encoding="utf-8-sig") as fh:
        ep = list(csv.DictReader(fh))
    delay = np.mean([float(r["avg_episode_delay"]) for r in ep])
    compl = np.mean([float(r["avg_task_completion_ratio"]) for r in ep])
    pjam = np.mean([float(r["avg_jammer_power"]) for r in ep])

    return {
        "n_target_links": int(len(d_ssr)),
        "n_episodes": len(ep),
        "frac_dssr_positive": float((d_ssr > 0).mean()),
        "mean_dssr": float(d_ssr.mean()),
        "median_dssr": float(np.median(d_ssr)),
        "mean_dphi_b": float(d_phib.mean()),
        "mean_ssr_nojam": float(ssr0.mean()),
        "mean_ssr_jam": float(ssr1.mean()),
        "uav_delay_s": float(delay),
        "uav_completion": float(compl),
        "jammer_power_w": float(pjam),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", default="0,0.1,0.3,0.5,1.0")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=10000)
    ap.add_argument("--out", default=str(RUNS / "scan_eve_residual"))
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rhos = [float(x) for x in args.rhos.split(",")]

    table = {}
    for rho in rhos:
        run_dir = run_arm(rho, args.episodes, args.seed_base, out_root)
        table[f"{rho:.2f}"] = summarise(run_dir)
        print(f"[done] rho={rho:.2f} {table[f'{rho:.2f}']}", flush=True)

    (out_root / "scan_summary.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ("rho", "dSSR>0%", "mean dSSR", "mean dPhiB", "SSR_nojam",
           "SSR_jam", "delay", "compl")
    print("\n" + " | ".join(hdr))
    for rho, s in table.items():
        print(" | ".join([
            rho, f"{100*s['frac_dssr_positive']:.1f}", f"{s['mean_dssr']:+.3f}",
            f"{s['mean_dphi_b']:+.3f}", f"{s['mean_ssr_nojam']:.3f}",
            f"{s['mean_ssr_jam']:.3f}", f"{s['uav_delay_s']:.4f}",
            f"{s['uav_completion']:.4f}",
        ]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

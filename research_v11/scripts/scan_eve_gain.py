"""Zero-training scan over Eve's equivalent receiver gain (dB).

Why this scan exists
--------------------
The jammer reward work in stage-2b assumed that a jammer can lower the system
semantic secrecy rate (SSR).  It cannot, under the shipped scene, and the reason
is not the reward weights:

* On the R4 link log (241k clean links) SINR_Bob p50 = 43.7 dB and
  SINR_Eve p50 = 24.1 dB.  The 19.7 dB gap equals ``eve_rx_gain_db = -20`` almost
  exactly, i.e. Eve's raw channel is as strong as Bob's and the whole secrecy
  margin is that one gain term.
* chi(k, SNR) from ``ss_k_SNR.csv`` saturates at about 5 dB (k=9: 0.617 at 0 dB,
  0.957 at 5 dB, 0.982 at 10 dB).  Both endpoints sit far above the knee, so
  chi_Bob = 0.981 and chi_Eve = 0.979, and SSR = max(phi_b - phi_e, 0) = 0.

Consequently SSR is a step function of "is this link jammed", not a graded
security metric, and rho (Eve's residual-jammer coefficient) has no leverage:
scan_eve_residual.py measured 1.795 -> 1.881 across rho in [0.1, 1.0].

This script asks the complementary question, still without training anything:

    Which ``eve_rx_gain_db`` gives a clean-link secrecy margin in 0.5-1.0
    M-SUt/s AND keeps enough headroom that jamming can still reduce it?

Protocol
--------
* UAV policy: frozen ``stage1b_ssr15_nok_seed0/ckpt_ep00500.pt`` (argmax).
* Jammer policy: frozen ``stage2b_jammer_signed03_seed0/ckpt_ep00500.pt`` (argmax).
* Same environment seeds for every arm, so arms are paired episode by episode.
* Only ``eve_rx_gain_db`` changes between arms; every other knob is main.yaml.

Reported per arm
----------------
* ``ssr_nojam``       clean-link counterfactual SSR = the margin we are buying
* ``frac_dssr_pos``   share of attacked links where jamming lowers SSR (must be high)
* ``mean_dssr``       mean SSR reduction on attacked links (must be clearly > 0)
* ``chi_e_p50``       Eve's decoded-similarity median (want ~0.75-0.88, i.e. on the knee)
* ``dphi_b``          Bob-side semantic-rate damage (must stay > 0: jammer still hurts Bob)

Usage
-----
    python scripts/scan_eve_gain.py --gains -20,-30,-35,-40,-45 --episodes 30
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


def run_arm(gain_db: float, episodes: int, seed_base: int, out_root: Path) -> Path:
    cfg = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    cfg["reward"]["eve_rx_gain_db"] = float(gain_db)
    tag = f"gain_m{abs(int(gain_db)):02d}" if gain_db < 0 else f"gain_p{int(gain_db):02d}"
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
        raise SystemExit(f"arm gain={gain_db} dB failed with exit code {rc}; see {log}")
    return run_dir


def summarise(run_dir: Path) -> dict:
    links = glob.glob(str(run_dir / "link_diag*.csv"))
    epis = glob.glob(str(run_dir / "MAPPO*.csv"))
    if not links or not epis:
        raise SystemExit(f"missing logs under {run_dir}")

    clean, att = [], []
    with open(links[0], newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            ssr0 = float(rec["ssr_nojam_msuts_per_s"])
            chi_e = float(rec["chi_e"])
            if int(float(rec["is_target_channel"])) == 1:
                att.append((float(rec["jammer_delta_ssr_msuts_per_s"]),
                            float(rec["jammer_delta_phi_b_msuts_per_s"]),
                            ssr0, float(rec["ssr_msuts_per_s"]), chi_e))
            else:
                clean.append((ssr0, chi_e))

    c = np.asarray(clean, dtype=float)
    a = np.asarray(att, dtype=float)

    with open(epis[0], newline="", encoding="utf-8-sig") as fh:
        ep = list(csv.DictReader(fh))
    delay = np.mean([float(r["avg_episode_delay"]) for r in ep])
    compl = np.mean([float(r["avg_task_completion_ratio"]) for r in ep])

    d_ssr = a[:, 0] if len(a) else np.zeros(1)
    out = {
        "n_clean_links": int(len(c)),
        "n_attacked_links": int(len(a)),
        "n_episodes": len(ep),
        "ssr_nojam": float(c[:, 0].mean()) if len(c) else float("nan"),
        "ssr_nojam_p10": float(np.percentile(c[:, 0], 10)) if len(c) else float("nan"),
        "ssr_nojam_p90": float(np.percentile(c[:, 0], 90)) if len(c) else float("nan"),
        "chi_e_p50": float(np.median(c[:, 1])) if len(c) else float("nan"),
        "frac_dssr_pos": float((d_ssr > 0).mean()) if len(a) else float("nan"),
        "mean_dssr": float(d_ssr.mean()) if len(a) else float("nan"),
        "mean_dphi_b": float(a[:, 1].mean()) if len(a) else float("nan"),
        "ssr_jam": float(a[:, 3].mean()) if len(a) else float("nan"),
        "uav_delay_s": float(delay),
        "uav_completion": float(compl),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", default="-20,-30,-35,-40,-45")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=10000)
    ap.add_argument("--out", default=str(RUNS / "scan_eve_gain"))
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    gains = [float(x) for x in args.gains.split(",")]

    table = {}
    for g in gains:
        run_dir = run_arm(g, args.episodes, args.seed_base, out_root)
        key = f"{g:.0f}"
        table[key] = summarise(run_dir)
        print(f"[done] gain={g:.0f} dB {table[key]}", flush=True)

    (out_root / "scan_summary.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ("gain_dB", "SSR_nojam", "chi_e", "dSSR>0%", "mean dSSR",
           "dPhiB", "SSR_jam", "delay", "compl")
    print("\n" + " | ".join(hdr))
    for g, s in table.items():
        print(" | ".join([
            g, f"{s['ssr_nojam']:.3f}", f"{s['chi_e_p50']:.3f}",
            f"{100*s['frac_dssr_pos']:.1f}", f"{s['mean_dssr']:+.3f}",
            f"{s['mean_dphi_b']:+.3f}", f"{s['ssr_jam']:.3f}",
            f"{s['uav_delay_s']:.4f}", f"{s['uav_completion']:.4f}",
        ]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

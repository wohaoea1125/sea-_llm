"""Online training health checker for research_v11 runs.

The checker is diagnostic only: it never changes the training process or
filters data.  It writes ``health_status.json`` and returns non-zero only for
critical corruption (NaN/Inf, traceback, or invalid episode ordering).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _latest(run_dir: Path, pattern: str):
    files = list(run_dir.glob(pattern))
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _finite_check(df: pd.DataFrame):
    # Histogram columns are serialized as strings and are legitimately empty
    # before a corresponding action branch has occurred.  They are not
    # numerical health signals and must not turn an otherwise valid run into a
    # false FAIL after pandas parses empty cells as NaN.
    ignored = {c for c in df.columns if "hist" in str(c).lower()}
    numeric = df.drop(columns=list(ignored), errors="ignore").select_dtypes(include=[np.number])
    if numeric.empty:
        return True, []
    bad = ~np.isfinite(numeric.to_numpy(dtype=np.float64))
    cols = sorted(set(numeric.columns[np.any(bad, axis=0)].tolist())) if bad.any() else []
    return not bad.any(), cols


def _range_check(df: pd.DataFrame, checks):
    warnings = []
    for col, lo, hi in checks:
        if col not in df.columns or df[col].dropna().empty:
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        mn, mx = float(x.min()), float(x.max())
        if mn < lo - 1e-5 or mx > hi + 1e-5:
            warnings.append({"column": col, "min": mn, "max": mx,
                             "expected": [lo, hi]})
    return warnings


def check_run(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    result = {
        "checked_at": _now(),
        "run_dir": str(run_dir),
        "status": "PASS",
        "critical": [],
        "warnings": [],
        "progress": {},
        "files": {},
    }

    episode_csv = _latest(run_dir, "MAPPO*.csv")
    diag_csv = _latest(run_dir, "diag*.csv")
    result["files"] = {
        "episode_csv": str(episode_csv) if episode_csv else None,
        "diag_csv": str(diag_csv) if diag_csv else None,
    }

    # The process may have created the directory before the first row is flushed.
    if episode_csv is None:
        result["warnings"].append("episode_csv_not_available_yet")
    else:
        try:
            df = pd.read_csv(episode_csv)
            result["progress"] = {
                "episode_rows": int(len(df)),
                "first_episode": int(df["episode"].min()) if "episode" in df else None,
                "last_episode": int(df["episode"].max()) if "episode" in df else None,
            }
            ok, bad_cols = _finite_check(df)
            if not ok:
                result["critical"].append({"type": "nonfinite_episode_values",
                                            "columns": bad_cols})
            if "episode" in df.columns:
                ep = pd.to_numeric(df["episode"], errors="coerce").to_numpy()
                if np.any(~np.isfinite(ep)) or np.any(np.diff(ep) <= 0):
                    result["critical"].append({"type": "episode_order_or_duplicate_error"})
            result["warnings"].extend(_range_check(df, [
                ("avg_episode_similarity", 0.0, 1.0),
                ("avg_task_completion_ratio", 0.0, 1.0),
                ("avg_offload_ratio", 0.0, 1.0),
                ("avg_jammer_power", 0.0, 1.0),
                ("avg_jammer_epsilon", 0.0, 1.0),
                ("avg_target_attack_count", 0.0, 1.0),
                ("avg_episode_delay", 0.0, float("inf")),
                ("avg_processed_task_mbits", 0.0, float("inf")),
            ]))
        except Exception as exc:
            result["critical"].append({"type": "episode_csv_read_error", "error": repr(exc)})

    if diag_csv is not None:
        try:
            diag = pd.read_csv(diag_csv)
            result["progress"]["diag_rows"] = int(len(diag))
            ok, bad_cols = _finite_check(diag)
            if not ok:
                result["critical"].append({"type": "nonfinite_training_diagnostics",
                                            "columns": bad_cols})
            # These are diagnostics, not hard convergence criteria.  Warn only
            # when they are clearly pathological.
            if "clipfrac" in diag and float(pd.to_numeric(diag["clipfrac"]).max()) > 0.95:
                result["warnings"].append({"type": "ppo_clipfrac_extremely_high"})
            if "kl" in diag and float(pd.to_numeric(diag["kl"]).max()) > 1.0:
                result["warnings"].append({"type": "ppo_kl_extremely_high"})
            if "gn_a" in diag and float(pd.to_numeric(diag["gn_a"]).max()) > 1e5:
                result["warnings"].append({"type": "actor_gradient_extremely_high"})
        except Exception as exc:
            result["critical"].append({"type": "diag_csv_read_error", "error": repr(exc)})

    for name in ("stderr.log", "stdout.log"):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            if name == "stderr.log" and text.strip():
                result["warnings"].append({"type": "stderr_not_empty", "tail": text[-500:]})
            if re.search(r"Traceback \(most recent call last\)|RuntimeError:|IndexError:", text):
                result["critical"].append({"type": "runtime_exception_detected", "file": name})
        except OSError as exc:
            result["warnings"].append({"type": "log_read_error", "file": name, "error": repr(exc)})

    if result["critical"]:
        result["status"] = "FAIL"
    elif result["warnings"]:
        result["status"] = "WARN"

    output = run_dir / "health_status.json"
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, type=Path)
    args = ap.parse_args()
    result = check_run(args.run_dir)
    print(json.dumps({"status": result["status"], "progress": result["progress"],
                      "critical": result["critical"], "warnings": len(result["warnings"])},
                     ensure_ascii=False))
    return 2 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())

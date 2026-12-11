"""Render the LLM system prompt without calling the API.

Prompt edits are invisible until the API is billed, and the renderer pulls the
reward weights from the live config. This script prints exactly what the planner
will see, plus a rough token count, so a change can be reviewed before launch.

Usage
-----
    /d/anaconda/python.exe scripts/preview_llm_prompt.py
    /d/anaconda/python.exe scripts/preview_llm_prompt.py --config configs/v55_...json
    /d/anaconda/python.exe scripts/preview_llm_prompt.py --no-jammer
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "src")
from llm_joint_planner import LLMJointPlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v53_efly_w10_2000_seed0.json")
    ap.add_argument("--no-jammer", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    num_users = int(cfg["scene"].get("num_users", cfg["scene"].get("M", 25)))
    num_uavs = int(cfg["scene"].get("num_uavs", cfg["scene"].get("N", 4)))
    rw = dict(cfg["reward"])
    rver = int(rw.get("reward_version", 4))

    planner = LLMJointPlanner(
        num_users=num_users,
        num_uavs=num_uavs,
        reward_weights=rw,
        reward_version=rver,
        sim_floor=float(rw.get("uav_v4_sim_floor", 0.91)),
        sim_target=float(rw.get("uav_v4_sim_target", 0.93)),
        k_soft_high=float(rw.get("uav_v4_k_soft_high", 14.5)),
        use_llm_uav=True,
        use_llm_jammer=not args.no_jammer,
    )

    text = planner._system_prompt()
    print("=" * 78)
    print(text)
    print("=" * 78)
    chars = len(text)
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    print(f"chars={chars}  cjk={cjk}  approx_tokens={int(cjk * 1.0 + (chars - cjk) / 3.5)}")
    print(f"roles: uav=True jammer={not args.no_jammer}")


if __name__ == "__main__":
    main()

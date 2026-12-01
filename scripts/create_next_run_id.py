#!/usr/bin/env python3
"""生成下一个实验 run_id，例如 run_000001。"""
import argparse
import re
from pathlib import Path


def next_run_id(experiments_dir: Path) -> str:
    experiments_dir = Path(experiments_dir)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    max_id = 0
    if experiments_dir.exists():
        for p in experiments_dir.iterdir():
            if p.is_dir():
                m = re.match(r"run_(\d+)", p.name)
                if m:
                    max_id = max(max_id, int(m.group(1)))
    return f"run_{max_id + 1:06d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments_dir", default="experiments")
    parser.add_argument("--output", default="", help="如果提供，将 run_id 写入该文件")
    args = parser.parse_args()

    run_id = next_run_id(args.experiments_dir)
    print(run_id)
    if args.output:
        Path(args.output).write_text(run_id, encoding="utf-8")


if __name__ == "__main__":
    main()

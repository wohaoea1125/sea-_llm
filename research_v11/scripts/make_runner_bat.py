#!/usr/bin/env python
"""生成 Windows 计划任务用的启动 bat (ASCII + CRLF)。

用法:
  python scripts/make_runner_bat.py --tag v47_s0 --config v47_efly_w20_1000_seed0 --seed 0
                                  [--threads 2] [--llm] [--root D:/LLM_MAPPO-main/research_v11]

约定:
  - bat 落 <root>/run_<tag>.bat
  - 日志落 <root>/runs/_<tag>.log
  - 输出目录 <root>/runs/<config>
  - 默认二进制 D:/anaconda/python.exe
"""
import argparse
import os
import sys

ROOT_DEFAULT = "D:/LLM_MAPPO-main/research_v11"
PYEXE = "D:/anaconda/python.exe"


def w(p):
    """统一成正斜杠 -> 反斜杠 Windows 路径。"""
    return p.replace("/", "\\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--llm", action="store_true", help="不加 --no-llm")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out-name", default=None, help="输出目录名, 默认同 config")
    args = ap.parse_args()

    root = args.root.rstrip("/")
    out_name = args.out_name or args.config
    bs = chr(92)
    lines = [
        "@echo off",
        f"set OMP_NUM_THREADS={args.threads}",
        f"set MKL_NUM_THREADS={args.threads}",
        "cd /d " + w(root),
        (f"{w(PYEXE)} scripts{bs}run_train.py "
         f"--config configs{bs}{args.config}.json "
         f"--output-dir {w(root)}{bs}runs{bs}{out_name} "
         f"--seed {args.seed}" + ("" if args.llm else " --no-llm") +
         f" > {w(root)}{bs}runs{bs}_{args.tag}.log 2>&1"),
    ]
    txt = "\r\n".join(lines) + "\r\n"
    path = os.path.join(root, f"run_{args.tag}.bat")
    with open(path, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print(f"[written] {path}")
    print(txt.replace("\r\n", "\n").rstrip())


if __name__ == "__main__":
    main()

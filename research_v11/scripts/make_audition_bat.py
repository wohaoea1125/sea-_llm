#!/usr/bin/env python
"""生成 Windows 计划任务用的「试听台」启动 bat (ASCII + CRLF)。

和 make_runner_bat.py 的区别：试听台走 scripts/prior_audition.py，参数不是
config json 而是 CLI，且它内部已经把 generate_joint_plan 换成固定矩阵，
所以永远不会产生 API 调用。

用法:
  python scripts/make_audition_bat.py --tag r2_seed1 --seed 1 \
      --alpha 0.6 --alpha-end 0.15 --decay 800 \
      --alpha-warmup 800 --alpha-ramp 200 --jammer-llm off \
      --episodes 2000 --threads 2 --out-name r2_ramp200_uavonly_seed1
"""
import argparse
import os

ROOT_DEFAULT = "D:/LLM_MAPPO-main/research_v11"
PYEXE = "D:/anaconda/python.exe"


def w(p):
    return p.replace("/", "\\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prior", default="v55", choices=["none", "v55", "zone", "zone_soft"])
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--alpha-end", type=float, default=None)
    ap.add_argument("--decay", type=int, default=None)
    ap.add_argument("--alpha-warmup", type=int, default=0)
    ap.add_argument("--alpha-ramp", type=int, default=0)
    ap.add_argument("--jammer-llm", default="on", choices=["on", "off"])
    ap.add_argument("--rank-top1", type=float, default=None,
                    help="rebuild the replayed prior from its ranking at this top-1 mass")
    ap.add_argument("--rank-topk", type=int, default=5)
    ap.add_argument("--prior-jsonl", default=None,
                    help="replay another arm's llm_priors.jsonl instead of v55's")
    ap.add_argument("--mutex-dist", action="store_true",
                    help="de-conflict the four UAV priors by nearest-UAV ownership")
    ap.add_argument("--num-users", type=int, default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out-name", default=None, help="输出目录名, 默认 = tag")
    args = ap.parse_args()

    root = args.root.rstrip("/")
    out_name = args.out_name or args.tag
    bs = chr(92)

    cmd = (f"{w(PYEXE)} scripts{bs}prior_audition.py "
           f"--prior {args.prior} --episodes {args.episodes} "
           f"--alpha {args.alpha}")
    if args.alpha_end is not None:
        cmd += f" --alpha-end {args.alpha_end}"
    if args.decay is not None:
        cmd += f" --decay {args.decay}"
    if args.alpha_warmup > 0:
        cmd += f" --alpha-warmup {args.alpha_warmup}"
    if args.alpha_ramp > 0:
        cmd += f" --alpha-ramp {args.alpha_ramp}"
    if args.jammer_llm != "on":
        cmd += f" --jammer-llm {args.jammer_llm}"
    if args.rank_top1 is not None:
        cmd += f" --rank-top1 {args.rank_top1} --rank-topk {args.rank_topk}"
    if args.prior_jsonl:
        cmd += f" --prior-jsonl {args.prior_jsonl}"
    if args.mutex_dist:
        cmd += " --mutex-dist"
    if args.num_users is not None:
        cmd += f" --num-users {args.num_users}"
    cmd += f" --seed {args.seed} --out runs/{out_name}"
    cmd += f" > {w(root)}{bs}runs{bs}_{args.tag}.log 2>&1"

    lines = [
        "@echo off",
        f"set OMP_NUM_THREADS={args.threads}",
        f"set MKL_NUM_THREADS={args.threads}",
        "cd /d " + w(root),
        cmd,
    ]
    txt = "\r\n".join(lines) + "\r\n"
    path = os.path.join(root, f"run_{args.tag}.bat")
    with open(path, "wb") as fh:
        fh.write(txt.encode("ascii"))
    print(f"[written] {path}")
    print(txt.replace("\r\n", "\n").rstrip())


if __name__ == "__main__":
    main()

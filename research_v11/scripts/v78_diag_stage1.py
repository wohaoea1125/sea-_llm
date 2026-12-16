#!/usr/bin/env python
"""v78 Stage 1: zero-training diagnostics on the existing v77 checkpoints.

Re-uses the v77 fixed-evaluation protocol (v55 protocol with LLM flags off,
frozen DDQN jammer v53 ep800) and runs a *custom* rollout with independent
control over the two UAV action heads:

    --disc {argmax,temp}   user-selection head: argmax or softmax(logit/T)
    --cont {det,stoch}     continuous head: tanh(mean) or tanh(Normal(mean,std) sample)

Per-episode metrics: reward, SSR, throughput, completion fraction, completed
task sojourn, end backlog, plus user-selection head diagnostics
(normalised policy entropy, top-1 probability, top-1/top-2 gap) and the
per-user service-frequency vector.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M              # noqa: E402
from run_train import build_command           # noqa: E402

warnings.filterwarnings("ignore")
FROZEN_JAMMER = ROOT / "runs" / "v53_efly_w10_2000_seed0" / "ckpt" / "ckpt_ep00800.pt"
RUNS = {"A": "v77_A_seed0", "B": "v77_B_seed0", "C": "v77_C_seed0"}
PROTOS = {a: ROOT / "runs" / f"_v77eval_proto_{a}" / "protocol_resolved.json" for a in RUNS}
SCRATCH = ROOT / "runs" / "_v78_diag_ctx"


def build_runner(arm: str, ckpt_ep: int, seed: int = 98000):
    cfg = json.loads(PROTOS[arm].read_text(encoding="utf-8"))
    out = SCRATCH / f"{arm}_ep{ckpt_ep:05d}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = build_command(cfg, out, seed)
    saved = sys.argv
    try:
        sys.argv = [saved[0]] + cmd[2:]
        args = M.load_args()
    finally:
        sys.argv = saved
    args.seed = seed
    args.jammer_ckpt = str(FROZEN_JAMMER)
    args.uav_ckpt = str(ROOT / "runs" / RUNS[arm] / "ckpt" / f"ckpt_ep{ckpt_ep:05d}.pt")
    args.use_llm = False
    args.save_ckpt_every = 0
    args.stop_after_episodes = 0
    args.output_dir = str(out)
    args.log_path = str(out)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        M.base.set_global_seeds(seed)
        runner = M.Runner_MAPPO_UAV_LLM(args)
    return runner


@torch.no_grad()
def rollout(runner, reset_seed: int, disc_mode: str, disc_temp: float, cont_mode: str,
            record_actions: bool = False):
    env = runner.env
    actor = runner.agent.actor
    actor.eval()
    # Deterministic, paired sampling stream per scene seed (independent of arm).
    torch.manual_seed((int(reset_seed) * 1000003 + 17) % (2 ** 31 - 1))
    obs_dict, _ = env.reset(seed=int(reset_seed))
    N = int(env.N)
    M_u = int(env.M)
    counts = np.zeros(M_u, dtype=np.int64)
    counts_first = np.zeros(M_u, dtype=np.int64)
    counts_second = np.zeros(M_u, dtype=np.int64)

    ent_norm_l, ent_nat_l, top1_l, margin_l = [], [], [], []
    chosen_is_argmax = 0
    total_agent_steps = 0
    actions_log = []

    reward = 0.0
    tps, ssrs, delays, sims, flies = [], [], [], [], []
    backlog_bits = 0.0
    info = {}
    steps_done = 0
    for step in range(1, int(runner.args.max_episode_steps) + 1):
        agents_order = env.agents.copy()
        if not agents_order:
            break
        steps_done += 1
        js = env.get_jammer_state()
        jm = env.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        env.set_jammer_exec_action(ja)

        a_dict = {}
        selected = set()
        for aid in agents_order:
            mask = torch.ones(M_u, dtype=torch.float32)
            for su in selected:
                mask[su] = 0.0
            obs = torch.tensor(obs_dict[aid], dtype=torch.float32).unsqueeze(0)
            obs_in = torch.cat([obs, mask.unsqueeze(0)], dim=-1)
            up, am, astd = actor(obs_in)
            probs = up * mask.unsqueeze(0)
            rsum = probs.sum(-1, keepdim=True)
            fb = (rsum < 1e-8).float()
            probs = probs + fb * up
            probs = probs / (probs.sum(-1, keepdim=True) + 1e-8)
            p = probs[0]
            legal = mask > 0
            pl = p[legal]
            ent = float(-(pl * pl.clamp_min(1e-12).log()).sum().item())
            n_legal = int(legal.sum().item())
            ent_nat_l.append(ent)
            ent_norm_l.append(ent / math.log(max(n_legal, 2)))
            k = min(2, int(pl.numel()))
            top, _ = torch.topk(pl, k)
            top1_l.append(float(top[0].item()))
            margin_l.append(float((top[0] - top[1]).item()) if k > 1 else 0.0)

            arg_uid = int(torch.argmax(p).item())
            if disc_mode == "argmax":
                uid = arg_uid
            else:
                T = float(disc_temp)
                lg = torch.log(p.clamp_min(1e-30)) / T
                lg = lg.masked_fill(~legal, float("-inf"))
                pt = torch.softmax(lg, dim=-1)
                uid = int(torch.multinomial(pt, 1).item())
            if uid == arg_uid:
                chosen_is_argmax += 1
            total_agent_steps += 1
            counts[uid] += 1
            if step <= 40:
                counts_first[uid] += 1
            else:
                counts_second[uid] += 1
            if record_actions and len(actions_log) < 8:
                actions_log.append((step, aid, uid, arg_uid))

            selected.add(uid)
            if cont_mode == "det":
                z = am
            else:
                z = torch.distributions.Normal(am, astd).sample()
            ca = torch.tanh(z)
            ue_c = float(uid) / max(M_u - 1, 1) * 2.0 - 1.0
            a_dict[aid] = np.concatenate(
                [np.array([ue_c], dtype=np.float32), ca.squeeze(0).numpy().astype(np.float32)]
            ).astype(np.float32)

        obs_next, r_dict, term, trunc, infos = env.step(a_dict)
        obs_dict = obs_next
        reward += float(sum(float(v) for v in r_dict.values()))
        info = infos.get(next(iter(infos)), {}) if infos else {}
        tps.append(float(info.get("step_total_throughput", 0.0)))
        ssrs.append(float(info.get("step_total_ssr_suts_per_s", 0.0)))
        delays.append(float(info.get("step_avg_delay", 0.0)))
        sims.append(float(info.get("step_avg_similarity", 0.0)))
        flies.append(float(info.get("step_total_flight_energy", 0.0)))
        backlog_bits = float(info.get("step_backlog_after_service_bits", 0.0))
        if all(term.values()) or all(trunc.values()):
            break

    total_sel = max(int(counts.sum()), 1)
    freq = counts / float(total_sel)
    row = {
        "reset_seed": int(reset_seed),
        "steps": steps_done,
        "reward": reward,
        "ssr": float(np.mean(ssrs)) / 1e6 if ssrs else 0.0,
        "thr": float(np.sum(tps)) / 1e6 if tps else 0.0,
        "delay": float(np.mean(delays)) if delays else 0.0,
        "sim": float(np.mean(sims)) if sims else 0.0,
        "efly": float(np.sum(flies)) if flies else 0.0,
        "end_backlog": backlog_bits / 1e6,
        "compl": float(info.get("episode_task_completion_fraction", 0.0)),
        "soj": float(info.get("episode_mean_completed_task_sojourn_s", 0.0)),
        "ent_norm": float(np.mean(ent_norm_l)) if ent_norm_l else float("nan"),
        "ent_nat": float(np.mean(ent_nat_l)) if ent_nat_l else float("nan"),
        "top1": float(np.mean(top1_l)) if top1_l else float("nan"),
        "margin": float(np.mean(margin_l)) if margin_l else float("nan"),
        "chosen_argmax_frac": chosen_is_argmax / max(total_agent_steps, 1),
        "unserved_frac": float(np.mean(counts == 0)),
        "low_served_frac": float(np.mean(counts <= 1)),
        "unserved_last40_frac": float(np.mean(counts_second == 0)),
        "unserved_first40_frac": float(np.mean(counts_first == 0)),
        "hhi": float(np.sum(freq ** 2)),
        "max_share": float(np.max(freq)),
    }
    for u in range(M_u):
        row[f"freq_{u}"] = float(freq[u])
    if record_actions:
        row["_actions"] = actions_log
    return row


# ----------------------------------------------------------------------------
# worker plumbing
# ----------------------------------------------------------------------------
_CTX_CACHE: dict = {}


def _get_runner(arm: str, ckpt_ep: int):
    key = (arm, ckpt_ep)
    if key not in _CTX_CACHE:
        _CTX_CACHE.clear()
        _CTX_CACHE[key] = build_runner(arm, ckpt_ep)
    return _CTX_CACHE[key]


def _worker(task):
    arm, ckpt_ep, disc_mode, disc_temp, cont_mode, seeds = task
    rows = []
    runner = _get_runner(arm, ckpt_ep)
    for s in seeds:
        r = rollout(runner, int(s), disc_mode, disc_temp, cont_mode)
        r.update({"arm": arm, "ckpt": ckpt_ep, "disc_mode": disc_mode,
                  "disc_temp": float(disc_temp), "cont_mode": cont_mode})
        rows.append(r)
    return rows


def run_tasks(tasks, workers: int, out_csv: Path):
    import multiprocessing as mp
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if workers <= 1:
        for t in tasks:
            rows.extend(_worker(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for i, part in enumerate(pool.imap_unordered(_worker, tasks)):
                rows.extend(part)
                if (i + 1) % 10 == 0:
                    print(f"  [progress] {i + 1}/{len(tasks)} tasks, {len(rows)} episodes", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[saved] {out_csv} rows={len(df)}", flush=True)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["validate", "factorial", "temp_search", "temp_confirm"],
                    required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    rep = ROOT / "reports" / "v78_2026-12-16" / "stage1_diag"
    rep.mkdir(parents=True, exist_ok=True)
    arms = ["A", "B", "C"]
    ckpts = [10, 50, 100, 200]
    tasks = []
    if a.part == "validate":
        # 48 seeds 98001..98048 == previous fixed_eval protocol per-seed rows
        seeds = list(range(98001, 98049))
        for arm in arms:
            for cm, dm, T in (("det", "argmax", 1.0), ("stoch", "temp", 1.0)):
                dm_ = "argmax" if dm == "argmax" else "temp"
                tasks.append((arm, 200, dm_, T, cm, seeds))
        out = Path(a.out) if a.out else rep / "validate_ep200.csv"
    elif a.part == "factorial":
        seeds = list(range(98001, 98049))
        for arm in arms:
            for ck in ckpts:
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                tasks.append((arm, ck, "argmax", 1.0, "stoch", seeds))
                tasks.append((arm, ck, "temp", 1.0, "det", seeds))
                tasks.append((arm, ck, "temp", 1.0, "stoch", seeds))
        out = Path(a.out) if a.out else rep / "factorial_4combo_48seeds.csv"
    elif a.part == "temp_search":
        # independent scene pool for searching temperature
        seeds = list(range(97001, 97021))
        temps = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
        for arm in arms:
            for ck in ckpts:
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, ck, "temp", T, "det", seeds))
        out = Path(a.out) if a.out else rep / "temp_search_20seeds.csv"
    else:
        # independent confirmation pool (never used for choosing the temperature)
        seeds = list(range(97501, 97541))
        temps = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
        for arm in arms:
            for ck in ckpts:
                tasks.append((arm, ck, "argmax", 1.0, "det", seeds))
                for T in temps:
                    tasks.append((arm, ck, "temp", T, "det", seeds))
        out = Path(a.out) if a.out else rep / "temp_confirm_40seeds.csv"
    print(f"[{a.part}] tasks={len(tasks)} workers={a.workers} out={out}", flush=True)
    run_tasks(tasks, a.workers, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
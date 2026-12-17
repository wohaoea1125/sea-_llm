#!/usr/bin/env python
"""v80 fixed-scene evaluation for A / FDecay multi-seed checkpoints.

Modes:
  greedy     : UE argmax + continuous deterministic (PRIMARY)
  stochastic : UE softmax(T=1.0) + continuous stochastic
  mixed      : UE softmax(T=1.0) + continuous deterministic

Scene sets (locked before v80 training finishes):
  main    : seeds 98001..98048 (existing 48 paired scenes)
  confirm : seeds 99501..99548 (new independent final-confirmation scenes,
            never used in v77/v78/v79 tuning or v80 training/checkpoint selection)

Primary endpoint: teacher-removed greedy reward at ep2000 (both main and confirm).
Late-stability metric: average of ep1500/1750/2000 fixed-eval reward (main; confirm
has ep1500/1750/2000 too).  Deployment learning-efficiency metric: episode-weighted
trapezoid AUC over all 11 checkpoints (100..2000) on main.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v78_diag_stage1 as S  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v80_2026-12-17" / "stage_eval"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ["A", "FDecay"]
TRAIN_SEEDS = [0, 1, 2]
CKPTS_ALL = [100, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000]
CKPTS_CONFIRM = [1500, 1750, 2000]
SEEDSETS = {
    "main": list(range(98001, 98049)),
    "confirm": list(range(99501, 99549)),
}
MODES = {
    "greedy": ("argmax", 1.0, "det"),
    "stochastic": ("temp", 1.0, "stoch"),
    "mixed": ("temp", 1.0, "det"),
}
# dynamic arm keys: A_s0 etc -> separate run dirs, sharing v79 no-LLM eval proto
for arm in ARMS:
    for sd in TRAIN_SEEDS:
        key = f"{arm}_s{sd}"
        S.RUNS[key] = f"v80_{arm}_seed{sd}"
        S.PROTOS[key] = ROOT / "runs" / f"_v79eval_proto_{arm}" / "protocol_resolved.json"
S.SCRATCH = ROOT / "runs" / "_v80_eval_ctx"


@torch.no_grad()
def rollout_v80(runner, reset_seed: int, disc_mode: str, disc_temp: float, cont_mode: str):
    env = runner.env
    actor = runner.agent.actor
    actor.eval()
    torch.manual_seed((int(reset_seed) * 1000003 + 17) % (2 ** 31 - 1))
    obs_dict, _ = env.reset(seed=int(reset_seed))
    N, M_u = int(env.N), int(env.M)
    counts = np.zeros(M_u, dtype=np.int64)
    counts_first = np.zeros(M_u, dtype=np.int64)
    counts_second = np.zeros(M_u, dtype=np.int64)
    user_ssr_sum = np.zeros(M_u, dtype=np.float64)
    user_ssr_n = np.zeros(M_u, dtype=np.int64)
    last_served_step = np.full(M_u, -1, dtype=np.int64)
    max_gap = np.zeros(M_u, dtype=np.int64)
    wait_gaps = []

    ent_norm_l, ent_nat_l, top1_l, margin_l = [], [], [], []
    chosen_is_argmax = 0
    total_agent_steps = 0

    reward = 0.0
    tps, ssrs, delays, sims, flies, ecomps, rsecs, sinrbs, jlosses, dues, djams = [], [], [], [], [], [], [], [], [], [], []
    target_hits = []
    start_pos = np.array(env.uav_positions, dtype=np.float64, copy=True)
    path_len = np.zeros(N, dtype=np.float64)
    prev_pos = start_pos.copy()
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
            probs = probs + (rsum < 1e-8).float() * up
            probs = probs / (probs.sum(-1, keepdim=True) + 1e-8)
            p = probs[0]
            legal = mask > 0
            pl = p[legal]
            ent = float(-(pl * pl.clamp_min(1e-12).log()).sum().item())
            ent_nat_l.append(ent)
            ent_norm_l.append(ent / math.log(max(int(legal.sum().item()), 2)))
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
            chosen_is_argmax += int(uid == arg_uid)
            total_agent_steps += 1
            counts[uid] += 1
            (counts_first if step <= 40 else counts_second)[uid] += 1
            gap = (step - 1) if last_served_step[uid] < 0 else (step - 1 - last_served_step[uid])
            wait_gaps.append(int(gap))
            max_gap[uid] = max(max_gap[uid], int(gap))
            last_served_step[uid] = step - 1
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
        ecomps.append(float(info.get("step_total_compute_energy", 0.0)))
        backlog_bits = float(info.get("step_backlog_after_service_bits", 0.0))
        for aid in agents_order:
            ai = infos.get(aid, {}) or {}
            uid = int(ai.get("ue_id", 0))
            s = float(ai.get("ssr_suts_per_s", 0.0))
            user_ssr_sum[uid] += s
            user_ssr_n[uid] += 1
            rsecs.append(float(ai.get("rsec_bps", 0.0)))
            sinrbs.append(float(ai.get("sinr_b_db", 0.0)))
            jlosses.append(float(ai.get("jammer_loss_db", 0.0)))
            dues.append(float(ai.get("d_ue_uav_m", 0.0)))
            djams.append(float(ai.get("d_jam_uav_m", 0.0)))
            target_hits.append(int(ai.get("is_target_channel", 0)))
        cur_pos = np.array(env.uav_positions, dtype=np.float64, copy=True)
        path_len += np.linalg.norm(cur_pos - prev_pos, axis=1)
        prev_pos = cur_pos
        if all(term.values()) or all(trunc.values()):
            break

    # tail gap after episode end
    for u in range(M_u):
        if last_served_step[u] >= 0:
            max_gap[u] = max(max_gap[u], steps_done - 1 - last_served_step[u])
        else:
            max_gap[u] = max(max_gap[u], steps_done)
    total_sel = max(int(counts.sum()), 1)
    freq = counts / float(total_sel)
    jain = float((np.sum(freq) ** 2) / (M_u * np.sum(freq ** 2) + 1e-12))
    user_ssr = np.array([user_ssr_sum[u] / max(int(user_ssr_n[u]), 1)
                         if user_ssr_n[u] > 0 else 0.0 for u in range(M_u)]) / 1e6
    end_pos = np.array(env.uav_positions, dtype=np.float64, copy=True)
    row = {
        "reset_seed": int(reset_seed), "steps": steps_done, "reward": reward,
        "ssr": float(np.mean(ssrs)) / 1e6 if ssrs else 0.0,
        "thr": float(np.sum(tps)) / 1e6 if tps else 0.0,
        "delay": float(np.mean(delays)) if delays else 0.0,
        "sim": float(np.mean(sims)) if sims else 0.0,
        "efly": float(np.sum(flies)) if flies else 0.0,
        "ecomp": float(np.sum(ecomps)) if ecomps else 0.0,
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
        "jain": jain,
        "p95_user_wait_steps": float(np.percentile(wait_gaps, 95)) if wait_gaps else 0.0,
        "mean_user_wait_steps": float(np.mean(wait_gaps)) if wait_gaps else 0.0,
        "max_unserved_steps": float(np.max(max_gap)),
        "user_ssr_mean": float(np.mean(user_ssr)),
        "user_ssr_p10": float(np.percentile(user_ssr, 10)),
        "user_ssr_min": float(np.min(user_ssr)),
        "user_ssr_std": float(np.std(user_ssr)),
        "mean_d_ue_uav_m": float(np.mean(dues)) if dues else 0.0,
        "mean_d_jam_uav_m": float(np.mean(djams)) if djams else 0.0,
        "mean_sinr_b_db": float(np.mean(sinrbs)) if sinrbs else 0.0,
        "mean_jammer_loss_db": float(np.mean(jlosses)) if jlosses else 0.0,
        "mean_rsec_bps": float(np.mean(rsecs)) if rsecs else 0.0,
        "frac_target_channel": float(np.mean(target_hits)) if target_hits else 0.0,
        "uav_path_length_mean_m": float(np.mean(path_len)),
        "uav_disp_end_mean_m": float(np.mean(np.linalg.norm(end_pos - start_pos, axis=1))),
    }
    for u in range(M_u):
        row[f"freq_{u}"] = float(freq[u])
        row[f"user_ssr_{u}"] = float(user_ssr[u])
    return row


_CTX_CACHE: dict = {}


def _get_runner(arm_key: str, ckpt_ep: int):
    key = (arm_key, ckpt_ep)
    if key not in _CTX_CACHE:
        _CTX_CACHE.clear()
        _CTX_CACHE[key] = S.build_runner(arm_key, ckpt_ep, seed=98000)
    return _CTX_CACHE[key]


def _worker(task):
    arm_key, ckpt_ep, disc_mode, disc_temp, cont_mode, seeds = task
    arm, seed_s = arm_key.split("_s")
    train_seed = int(seed_s)
    rows = []
    runner = _get_runner(arm_key, ckpt_ep)
    for s in seeds:
        r = rollout_v80(runner, int(s), disc_mode, disc_temp, cont_mode)
        r.update({"arm_key": arm_key, "arm": arm, "train_seed": train_seed,
                  "ckpt": int(ckpt_ep), "disc_mode": disc_mode,
                  "disc_temp": float(disc_temp), "cont_mode": cont_mode})
        rows.append(r)
    return rows


def _run_tasks(tasks, workers: int):
    import multiprocessing as mp
    rows = []
    if workers <= 1:
        for t in tasks:
            rows.extend(_worker(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for i, part in enumerate(pool.imap_unordered(_worker, tasks)):
                rows.extend(part)
                if (i + 1) % 5 == 0:
                    print(f"  [progress] {i + 1}/{len(tasks)} tasks, {len(rows)} episodes", flush=True)
    return pd.DataFrame(rows)


SUMMARY_COLS = ["reward", "ssr", "thr", "delay", "soj", "compl", "sim", "efly", "ecomp",
                "end_backlog", "ent_norm", "top1", "margin", "jain",
                "p95_user_wait_steps", "max_unserved_steps", "mean_user_wait_steps",
                "user_ssr_mean", "user_ssr_p10", "user_ssr_min", "user_ssr_std",
                "unserved_frac", "unserved_last40_frac", "hhi",
                "mean_d_ue_uav_m", "mean_d_jam_uav_m", "mean_sinr_b_db",
                "mean_jammer_loss_db", "mean_rsec_bps", "frac_target_channel",
                "uav_path_length_mean_m", "uav_disp_end_mean_m"]


def summarize(raw: pd.DataFrame, ss: str, mode: str):
    recs = []
    for (arm, seed), d in raw.groupby(["arm", "train_seed"]):
        r = {"seedset": ss, "mode": mode, "arm": arm, "train_seed": int(seed)}
        for c in ["ckpt"] + SUMMARY_COLS:
            r[c] = float(d[c].mean()) if c != "ckpt" else int(d[c].iloc[0])
            r[c + "_se"] = float(d[c].std(ddof=1) / math.sqrt(len(d))) if c != "ckpt" else 0.0
        # include ep in separate trajectory table
        recs.append(r)
    # The above collapses ckpt; build proper per-ckpt summary instead
    recs = []
    for (arm, seed, ck), d in raw.groupby(["arm", "train_seed", "ckpt"]):
        r = {"seedset": ss, "mode": mode, "arm": arm, "train_seed": int(seed),
             "ckpt": int(ck), "n": int(len(d))}
        for c in SUMMARY_COLS:
            r[c] = float(d[c].mean())
            r[c + "_se"] = float(d[c].std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
        recs.append(r)
    out = pd.DataFrame(recs)
    out.to_csv(OUT / f"fixed_eval_{ss}_{mode}_summary.csv", index=False)
    # paired across scene seed for FDecay-A matched train seed & ckpt
    paired_rows = []
    for (arm, seed, ck), d in raw.groupby(["arm", "train_seed", "ckpt"]):
        if arm != "FDecay":
            continue
        base = raw[(raw.arm == "A") & (raw.train_seed == seed) & (raw.ckpt == ck)]
        if base.empty:
            continue
        m = d.merge(base, on="reset_seed", suffixes=("_f", "_a"))
        for c in SUMMARY_COLS:
            diff = m[f"{c}_f"] - m[f"{c}_a"]
            paired_rows.append({
                "seedset": ss, "mode": mode, "train_seed": int(seed), "ckpt": int(ck),
                "metric": c, "n_scene_pairs": int(len(diff)),
                "mean_diff_F_minus_A": float(diff.mean()),
                "se_diff": float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0,
                "t_diff": float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff)) + 1e-12)) if len(diff) > 1 else 0.0,
            })
    pd.DataFrame(paired_rows).to_csv(OUT / f"fixed_eval_{ss}_{mode}_paired.csv", index=False)
    # compact table printed for reward only
    if "reward" in out:
        piv = out.pivot_table(index=["arm", "train_seed"], columns="ckpt", values="reward")
        print(f"\n=== v80 {ss} {mode} reward by train seed ===")
        print(piv.to_string(float_format=lambda x: f"{x:.2f}"), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seedset", choices=list(SEEDSETS), required=True)
    ap.add_argument("--mode", choices=list(MODES), required=True)
    ap.add_argument("--arms", nargs="+", default=["A_s0", "FDecay_s0", "A_s1", "FDecay_s1", "A_s2", "FDecay_s2"])
    ap.add_argument("--ckpts", type=int, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    seeds = SEEDSETS[a.seedset]
    ckpts = a.ckpts if a.ckpts else (CKPTS_ALL if a.seedset == "main" else CKPTS_CONFIRM)
    disc_mode, disc_temp, cont_mode = MODES[a.mode]
    raw_path = OUT / f"raw_eval_{a.seedset}_{a.mode}.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        # tolerate old schema
        existing = set(zip(raw.arm_key, raw.ckpt.astype(int), raw.reset_seed.astype(int)))
    else:
        raw = pd.DataFrame()
        existing = set()
    tasks = []
    for ck in ckpts:
        for arm_key in a.arms:
            missing = [s for s in seeds if (arm_key, int(ck), int(s)) not in existing]
            if missing:
                tasks.append((arm_key, int(ck), disc_mode, disc_temp, cont_mode, missing))
    print(f"[v80-eval] {a.seedset}/{a.mode} ckpts={ckpts} tasks={len(tasks)} "
          f"missing_eps={sum(len(t[-1]) for t in tasks)} workers={a.workers}", flush=True)
    if tasks:
        new = _run_tasks(tasks, a.workers)
        raw = pd.concat([raw, new], ignore_index=True) if len(raw) else new
        # dedup in case of duplicate resumes
        raw = raw.drop_duplicates(subset=["arm_key", "ckpt", "reset_seed"], keep="last")
        raw.to_csv(raw_path, index=False)
        print(f"[v80-eval] saved raw {raw_path} rows={len(raw)}", flush=True)
    # All six arm-seed keys should be present for aggregate; summary only includes rows in raw.
    summarize(raw, a.seedset, a.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
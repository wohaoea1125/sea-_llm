#!/usr/bin/env python
"""v81 Stage 1: action-head decomposition and seed-2 diagnostics on v80 models.

Pre-locked diagnostic scenes: 97001..97008 (8 scenes), disjoint from v80 main
(98001..98048), v80 confirm (99501..99548), and v81 stage-2 dev scenes
(93001..93008).  Four action-head combinations:
  greedy              UE argmax + continuous deterministic
  greedy_contstoch    UE argmax + continuous stochastic
  mixed               UE temperature 1.0 + continuous deterministic
  stochastic          UE temperature 1.0 + continuous stochastic

Checkpoints: ep100,200,300,500,750,1500,1750,2000 for A/FDecay seeds 0,1,2.
The script records reward components, UE entropy/top1/margin, longest run of
identical UID per UAV, queue backlog and user-wait statistics in addition to
the v80 metrics.
"""
from __future__ import annotations

import argparse
import contextlib
import io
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

import eval_v80_2026_12_17 as E  # noqa: E402  (sets up v80 runner arm keys)

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v81_2026-12-18" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
E.S.SCRATCH = ROOT / "runs" / "_v81_stage1_ctx"

SCENES = list(range(97001, 97009))
CKPTS = [100, 200, 300, 500, 750, 1500, 1750, 2000]
ARMS = [f"{a}_s{s}" for a in ("A", "FDecay") for s in (0, 1, 2)]
MODES = {
    "greedy": ("argmax", 1.0, "det"),
    "greedy_contstoch": ("argmax", 1.0, "stoch"),
    "mixed": ("temp", 1.0, "det"),
    "stochastic": ("temp", 1.0, "stoch"),
}

COMP_KEYS = [
    "throughput_reward", "security_reward", "delay_reward", "semantic_penalty",
    "battery_penalty", "flight_energy_penalty", "on_time_constraint_penalty",
    "k_high_penalty", "processed_reward", "edge_processed_reward",
    "completion_reward", "semantic_rate_reward", "low_processing_penalty",
    "processed_deficit_penalty", "semantic_floor_penalty",
    "similarity_gap_penalty", "local_delay_balance_penalty",
    "absolute_processed_deficit_penalty", "completion_deficit_penalty",
    "queue_delay_reward",
]


@torch.no_grad()
def rollout_v81(runner, reset_seed: int, disc_mode: str, disc_temp: float, cont_mode: str):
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

    # per-UAV consecutive identical-UID runs
    uid_run_last = {a: None for a in env.agents}
    uid_run_cur = {a: 0 for a in env.agents}
    uid_run_max = {a: 0 for a in env.agents}
    uid_run_sum = {a: 0 for a in env.agents}
    uid_run_n = {a: 0 for a in env.agents}
    uid_repeat = 0
    uid_same_prev = 0

    reward = 0.0
    comps = {f"comp_{k}": 0.0 for k in COMP_KEYS}
    comps["comp_processed_task"] = 0.0
    comps["comp_secure_semantic_work_suts"] = 0.0
    tps, ssrs, delays, sims, flies, ecomps, rsecs, sinrbs, jlosses, dues, djams = [], [], [], [], [], [], [], [], [], [], []
    target_hits = []
    backlogs = []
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

            # consecutive same UID run length
            if uid_run_last[aid] == uid:
                uid_run_cur[aid] += 1
                uid_same_prev += 1
            else:
                if uid_run_last[aid] is not None:
                    uid_run_sum[aid] += uid_run_cur[aid]
                    uid_run_n[aid] += 1
                uid_run_cur[aid] = 1
                uid_run_last[aid] = uid
            uid_run_max[aid] = max(uid_run_max[aid], uid_run_cur[aid])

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
        backlogs.append(backlog_bits / 1e6)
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
            for k in COMP_KEYS:
                comps[f"comp_{k}"] += float(ai.get(k, 0.0))
            comps["comp_processed_task"] += float(ai.get("processed_task", 0.0))
            comps["comp_secure_semantic_work_suts"] += float(ai.get("secure_semantic_work_suts", 0.0))
        cur_pos = np.array(env.uav_positions, dtype=np.float64, copy=True)
        path_len += np.linalg.norm(cur_pos - prev_pos, axis=1)
        prev_pos = cur_pos
        if all(term.values()) or all(trunc.values()):
            break

    # close final runs
    for aid in agents_order:
        if uid_run_last[aid] is not None:
            uid_run_sum[aid] += uid_run_cur[aid]
            uid_run_n[aid] += 1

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
        "mean_backlog": float(np.mean(backlogs)) if backlogs else 0.0,
        "max_backlog": float(np.max(backlogs)) if backlogs else 0.0,
        "compl": float(info.get("episode_task_completion_fraction", 0.0)),
        "soj": float(info.get("episode_mean_completed_task_sojourn_s", 0.0)),
        "ent_norm": float(np.mean(ent_norm_l)) if ent_norm_l else float("nan"),
        "ent_nat": float(np.mean(ent_nat_l)) if ent_nat_l else float("nan"),
        "top1": float(np.mean(top1_l)) if top1_l else float("nan"),
        "margin": float(np.mean(margin_l)) if margin_l else float("nan"),
        "chosen_argmax_frac": chosen_is_argmax / max(total_agent_steps, 1),
        "uid_same_prev_rate": uid_same_prev / max(total_agent_steps, 1),
        "uid_run_mean": float(sum(uid_run_sum.values()) / max(sum(uid_run_n.values()), 1)),
        "uid_run_max": float(max(uid_run_max.values())) if uid_run_max else 0.0,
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
    row.update(comps)
    for u in range(M_u):
        row[f"freq_{u}"] = float(freq[u])
        row[f"user_ssr_{u}"] = float(user_ssr[u])
    return row


_CTX_CACHE: dict = {}


def _get_runner(arm_key: str, ckpt_ep: int):
    key = (arm_key, ckpt_ep)
    if key not in _CTX_CACHE:
        _CTX_CACHE.clear()
        _CTX_CACHE[key] = E.S.build_runner(arm_key, ckpt_ep, seed=98000)
    return _CTX_CACHE[key]


def _worker(task):
    arm_key, ckpt_ep, mode_scene_list = task
    arm, seed_s = arm_key.split("_s")
    train_seed = int(seed_s)
    runner = _get_runner(arm_key, ckpt_ep)
    rows = []
    for mname, seeds in mode_scene_list:
        disc_mode, disc_temp, cont_mode = MODES[mname]
        for s in seeds:
            r = rollout_v81(runner, int(s), disc_mode, disc_temp, cont_mode)
            r.update({"arm_key": arm_key, "arm": arm, "train_seed": train_seed,
                      "ckpt": int(ckpt_ep), "mode": mname,
                      "disc_mode": disc_mode, "disc_temp": float(disc_temp),
                      "cont_mode": cont_mode})
            rows.append(r)
    return rows


def _run_tasks(tasks, workers: int, raw_path: Path, existing: set):
    import multiprocessing as mp
    cols_key = ["arm_key", "ckpt", "mode", "reset_seed"]
    raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if workers <= 1:
        for i, t in enumerate(tasks):
            new = pd.DataFrame(_worker(t))
            raw = pd.concat([raw, new], ignore_index=True) if len(raw) else new
            raw = raw.drop_duplicates(subset=cols_key, keep="last")
            raw.to_csv(raw_path, index=False)
            print(f"  [progress] {i+1}/{len(tasks)} tasks rows={len(raw)}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for i, part in enumerate(pool.imap_unordered(_worker, tasks)):
                new = pd.DataFrame(part)
                raw = pd.concat([raw, new], ignore_index=True) if len(raw) else new
                raw = raw.drop_duplicates(subset=cols_key, keep="last")
                raw.to_csv(raw_path, index=False)
                print(f"  [progress] {i+1}/{len(tasks)} tasks rows={len(raw)}", flush=True)
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpts", type=int, nargs="+", default=CKPTS)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    a = ap.parse_args()
    raw_path = OUT / "stage1_actionhead_raw.csv"
    if raw_path.exists():
        old = pd.read_csv(raw_path)
        old = old[old.reset_seed.astype(int).isin(SCENES)]
        existing = set(zip(old.arm_key, old.ckpt.astype(int), old["mode"], old.reset_seed.astype(int)))
    else:
        existing = set()
    tasks = []
    for arm_key in a.arms:
        for ck in a.ckpts:
            mode_scene_list = []
            for m in a.modes:
                miss = [s for s in SCENES if (arm_key, int(ck), m, int(s)) not in existing]
                if miss:
                    mode_scene_list.append((m, miss))
            if mode_scene_list:
                tasks.append((arm_key, int(ck), mode_scene_list))
    print(f"[v81-stage1] arms={len(a.arms)} ckpts={len(a.ckpts)} modes={a.modes} "
          f"tasks={len(tasks)} scenes={len(SCENES)} workers={a.workers}", flush=True)
    if tasks:
        _run_tasks(tasks, a.workers, raw_path, existing)
    raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    raw = raw[raw.reset_seed.astype(int).isin(SCENES)].copy()
    raw.to_csv(raw_path, index=False)
    # write compact summaries by arm/train_seed/ckpt/mode
    metric_cols = [c for c in raw.columns if c not in
                   ("arm_key", "arm", "train_seed", "ckpt", "mode", "reset_seed",
                    "disc_mode", "disc_temp", "cont_mode")]
    agg_rows = []
    for (arm, sd, ck, m), d in raw.groupby(["arm", "train_seed", "ckpt", "mode"]):
        r = {"arm": arm, "train_seed": int(sd), "ckpt": int(ck), "mode": m,
             "n_scenes": int(len(d))}
        for c in metric_cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                r[c] = float(d[c].mean())
                r[c + "_sd"] = float(d[c].std(ddof=1)) if len(d) > 1 else 0.0
        agg_rows.append(r)
    pd.DataFrame(agg_rows).to_csv(OUT / "stage1_actionhead_summary.csv", index=False)
    print(f"[v81-stage1] wrote {OUT/'stage1_actionhead_summary.csv'} rows={len(agg_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
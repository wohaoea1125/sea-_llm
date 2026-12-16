#!/usr/bin/env python
"""v77 phase-0: offline feasibility of the team-level H=10 zone_soft gate (zero API).

Part 1: re-read the 2026-12-14 per-branch decomposition and state precisely
        why it cannot validate the v77 team-level H=10 gate (single-UAV,
        H=20, all 25 candidate UEs enumerated, no zone_soft teacher label).
Part 2: run a small pilot with the exact v77 gate implementation
        (src/teacher_filter.py):
          * two student stages: (i) untrained actor (episode-0 MAPPO init),
            (ii) trained v53 ep2000 actor (loaded, frozen);
          * N paired episodes each (same reset seed per episode);
          * at slots 0 and 40: main gate evaluation (CRN) + one independent
            replication with a different continuation RNG seed AND shifted
            environment noise -> tests whether the accepted advice still has
            positive gain on independent random trajectories;
          * episode-level forced-teacher check: full 80-slot episode with
            (student sampling) vs (teacher joint UE forced at slots 0 & 40),
            same reset seed and same torch seed.
Outputs: reports/v77_phase0_2026-12-16/{per_branch_summary.json,
pilot_events.csv, pilot_episodes.csv, summary.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from teacher_filter import (  # noqa: E402
    TeamTeacherGate, encode_uid, teacher_joint_uids,
    save_global_rng_state, restore_global_rng_state,
)
from run_v77_distill import build_v77_args  # noqa: E402

REPORT = ROOT / "reports" / "v77_phase0_2026-12-16"
PER_BRANCH = ROOT / "reports" / "action_decomp_h20_2026-12-14" / "per_branch.csv"


# ---------------------------------------------------------------------------
def analyse_per_branch() -> dict:
    d = pd.read_csv(PER_BRANCH)
    out = {
        "file": str(PER_BRANCH.relative_to(ROOT)),
        "rows": int(len(d)),
        "episodes": sorted(int(x) for x in d["episode"].unique()),
        "steps": sorted(int(x) for x in d["step"].unique()),
        "candidate_ues": int(d["uid"].nunique()),
        "n_branch_points": int(d.groupby(["episode", "step"]).ngroups),
        "columns": list(d.columns),
    }
    # per branch point: chosen uid reward vs best / mean of all candidate uids
    rows = []
    for (ep, st), g in d.groupby(["episode", "step"]):
        ch = g[g["is_chosen"]]
        if ch.empty:
            continue
        r_ch = float(ch["total"].iloc[0])
        rows.append({
            "episode": int(ep), "step": int(st),
            "chosen_uid": int(ch["chosen_uid"].iloc[0]),
            "chosen_total": r_ch,
            "best_total": float(g["total"].max()),
            "mean_total": float(g["total"].mean()),
            "best_minus_chosen": float(g["total"].max() - r_ch),
        })
    b = pd.DataFrame(rows)
    out.update({
        "chosen_is_best_rate": float((b["best_minus_chosen"] <= 1e-9).mean()),
        "best_minus_chosen_mean": float(b["best_minus_chosen"].mean()),
        "best_minus_chosen_median": float(b["best_minus_chosen"].median()),
        "frac_points_with_a_positive_alternative": float((b["best_minus_chosen"] > 1e-6).mean()),
        "note": ("2026-12-14 per-branch decomposition: SINGLE UAV (u0), H=20, all 25 "
                 "candidate UEs enumerated under v53 ep2000 greedy actor; NOT a zone_soft "
                 "teacher top-1 label, NOT team-level, NOT H=10. Cannot be used as a v77 "
                 "gate validation; kept only as context."),
    })
    return out


# ---------------------------------------------------------------------------
def make_fns(runner):
    agent = runner.agent

    def choose(obs, agents_now):
        return agent.choose_action(obs, agents_now, prior_n_dict=None,
                                   evaluate=False, current_step=0)

    def jammer(env_copy):
        js = env_copy.get_jammer_state()
        jm = env_copy.get_jammer_macro_plan()
        _, _, ja = runner._build_jammer_action("ddqn", js, jm)
        return ja
    return choose, jammer


def roll_episode(runner, gate, ep_seed: int, n_steps: int = 80,
                 gate_interval: int = 40, collect_events: bool = False,
                 force_teacher: bool = False, torch_seed: int | None = None,
                 indep_seed: int | None = None, tag: str = ""):
    env = runner.env
    agent = runner.agent
    args = runner.args
    saved = save_global_rng_state()
    try:
        if torch_seed is not None:
            torch.manual_seed(int(torch_seed))
        obs_dict, _ = env.reset(seed=int(ep_seed))
        choose_fn, jammer_fn = make_fns(runner)
        events = []
        total = 0.0
        disc = 0.0
        agg = {"throughput_mbits": 0.0, "ssr": 0.0, "fly_e": 0.0, "delay": 0.0, "sim": 0.0}
        n = 0
        for step in range(1, n_steps + 1):
            agents_order = env.agents.copy()
            js = env.get_jammer_state()
            jm = env.get_jammer_macro_plan()
            _, _, ja = runner._build_jammer_action("ddqn", js, jm)
            env.set_jammer_exec_action(ja)
            priors = {k: v.copy() for k, v in env.llm_priors.items()}
            a_dict, lp, masks = agent.choose_action(
                obs_dict, agents_order, prior_n_dict=priors,
                evaluate=False, current_step=step)
            if (step - 1) % gate_interval == 0:
                if collect_events:
                    ev = gate.evaluate(env, agent, a_dict, agents_order, priors,
                                       choose_fn, jammer_fn)
                    rec = {"tag": tag, "ep_seed": int(ep_seed), "episode": int(ep_seed),
                           "step": int(step), "student_uids": ev["student_uids"],
                           "teacher_uids": ev["teacher_uids"],
                           "agreement": ev["agreement"], "delta_main": ev["delta_disc"],
                           "delta_main_undisc": ev["delta_undisc"],
                           "gate_main": int(ev["gate"])}
                    for k, v in (ev.get("d_comps") or {}).items():
                        rec[f"d_{k}"] = v
                    if indep_seed is not None:
                        ev2 = gate.evaluate(
                            env, agent, a_dict, agents_order, priors,
                            choose_fn, jammer_fn,
                            branch_seed=int(indep_seed) + int(ep_seed) * 1000 + int(step),
                            env_noise_offset=997 + int(ep_seed) * 1000 + int(step))
                        rec["delta_indep"] = ev2["delta_disc"]
                        rec["gate_indep"] = int(ev2["gate"])
                    events.append(rec)
                if force_teacher:
                    tu, _tm = teacher_joint_uids(priors, agents_order, env.M)
                    for i, aid in enumerate(agents_order):
                        a_dict[aid] = np.array(a_dict[aid], dtype=np.float32, copy=True)
                        a_dict[aid][0] = encode_uid(tu[i], env.M)
            obs_next, r_dict, term, trunc, infos = env.step(a_dict)
            team_r = float(sum(float(r_dict[a]) for a in agents_order))
            total += team_r
            disc += (args.gamma ** (step - 1)) * team_r
            info = infos.get(agents_order[0], {}) or {}
            agg["throughput_mbits"] += float(info.get("step_total_throughput", 0.0)) / 1e6
            agg["ssr"] += float(info.get("step_total_ssr_suts_per_s", 0.0)) / 1e6
            agg["fly_e"] += float(info.get("step_total_flight_energy", 0.0))
            agg["delay"] += float(info.get("step_avg_delay", 0.0))
            agg["sim"] += float(info.get("step_avg_similarity", 0.0))
            n += 1
            obs_dict = obs_next
            if all(term.values()) or all(trunc.values()):
                break
        last_info = infos.get(agents_order[0], {}) or {}
        ep = {"tag": tag, "ep_seed": int(ep_seed), "steps": n, "team_reward": total,
              "team_reward_disc": disc, "force_teacher": int(force_teacher),
              "torch_seed": -1 if torch_seed is None else int(torch_seed)}
        ep.update(agg)
        ep["completion_fraction"] = float(last_info.get("episode_task_completion_fraction", np.nan))
        ep["sojourn_mean_s"] = float(last_info.get("episode_mean_completed_task_sojourn_s", np.nan))
    finally:
        restore_global_rng_state(saved)
    return ep, events


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=20001)
    ap.add_argument("--students", type=str, default="untrained,v53ep2000")
    ap.add_argument("--out", type=str, default=str(REPORT))
    a = ap.parse_args()
    report = Path(a.out)
    report.mkdir(parents=True, exist_ok=True)

    summary = {"per_branch": analyse_per_branch()}
    print("[phase0] per_branch:", json.dumps(summary["per_branch"], ensure_ascii=False))

    v53_ep2000 = str(ROOT / "runs" / "v53_efly_w10_2000_seed0" / "ckpt" / "ckpt_ep02000.pt")
    all_events, all_eps = [], []
    for student in [s.strip() for s in a.students.split(",") if s.strip()]:
        uav_ckpt = v53_ep2000 if student == "v53ep2000" else ""
        out_dir = ROOT / "runs" / "_v77_phase0" / student
        args, rec = build_v77_args(
            "C", out_dir, seed=0, episodes=2, beta_kl=0.3,
            filter_horizon=10, filter_margin=0.0, filter_interval=40,
            ckpt_every=0, uav_ckpt=uav_ckpt, stub_teacher=True, save_cfg=False)
        import mappo_train_v17_LLM as M
        t0 = time.time()
        runner = M.Runner_MAPPO_UAV_LLM(args)
        gate = runner._sel_filter
        print(f"[phase0] student={student} runner built in {time.time()-t0:.1f}s "
              f"(frozen_uav={getattr(runner,'uav_frozen',False)} jammer_frozen={getattr(runner,'jammer_frozen',False)})",
              flush=True)

        for ep_i in range(a.episodes):
            ep_seed = int(a.base_seed) + ep_i
            t1 = time.time()
            ep, events = roll_episode(
                runner, gate, ep_seed, n_steps=args.max_episode_steps,
                gate_interval=args.filter_interval, collect_events=True,
                force_teacher=False, torch_seed=1234 + ep_i,
                indep_seed=777000, tag=f"{student}_student")
            ep["student"] = student
            all_eps.append(ep)
            for ev in events:
                ev["student"] = student
            all_events.extend(events)
            # episode-level forced-teacher counterpart (same reset seed, same torch seed)
            ep_t, _ = roll_episode(
                runner, gate, ep_seed, n_steps=args.max_episode_steps,
                gate_interval=args.filter_interval, collect_events=False,
                force_teacher=True, torch_seed=1234 + ep_i,
                tag=f"{student}_teacher_forced")
            ep_t["student"] = student
            all_eps.append(ep_t)
            print(f"[phase0] student={student} ep={ep_i} seed={ep_seed} "
                  f"R_student={ep['team_reward']:.2f} R_teacher_forced={ep_t['team_reward']:.2f} "
                  f"dR={ep_t['team_reward']-ep['team_reward']:+.2f} "
                  f"({time.time()-t1:.1f}s) events={len(events)}", flush=True)

    ev_df = pd.DataFrame(all_events)
    ep_df = pd.DataFrame(all_eps)
    if not ev_df.empty:
        ev_df.to_csv(report / "pilot_events.csv", index=False)
    ep_df.to_csv(report / "pilot_episodes.csv", index=False)

    per_student = {}
    for student, g in ev_df.groupby("student") if not ev_df.empty else []:
        acc = g["gate_main"] == 1
        d_ind = g.get("delta_indep", pd.Series(dtype=float))
        per_student[student] = {
            "n_events": int(len(g)),
            "accept_rate_main": float(acc.mean()),
            "delta_main_mean": float(g["delta_main"].mean()),
            "delta_main_median": float(g["delta_main"].median()),
            "accepted_gain_mean": float(g.loc[acc, "delta_main"].mean()) if acc.any() else None,
            "accepted_gain_median": float(g.loc[acc, "delta_main"].median()) if acc.any() else None,
            "rejected_gain_mean": float(g.loc[~acc, "delta_main"].mean()) if (~acc).any() else None,
            "agreement_mean": float(g["agreement"].mean()),
            "sign_consistency_main_vs_indep": float(
                np.mean(np.sign(g["delta_main"].values) == np.sign(d_ind.values))) if len(d_ind) else None,
            "accepted_indep_positive_rate": float((d_ind[acc.values] > 0).mean()) if acc.any() and len(d_ind) else None,
            "corr_main_indep": float(np.corrcoef(g["delta_main"].values, d_ind.values)[0, 1]) if len(d_ind) > 2 else None,
            "indep_accept_rate": float((d_ind > 0).mean()) if len(d_ind) else None,
            "component_mean_diff": {c: float(g[c].mean()) for c in g.columns if c.startswith("d_") and c != "d_delta_main"},
        }
        epg = ep_df[ep_df["student"] == student]
        st_r = epg[epg["tag"].str.endswith("_student")].set_index("ep_seed")
        tf_r = epg[epg["tag"].str.endswith("_teacher_forced")].set_index("ep_seed")
        common = st_r.index.intersection(tf_r.index)
        if len(common):
            dr = tf_r.loc[common, "team_reward"] - st_r.loc[common, "team_reward"]
            per_student[student]["episode_forced_teacher_delta"] = {
                "mean": float(dr.mean()), "values": [float(x) for x in dr.values],
                "n": int(len(dr)),
                "student_reward_mean": float(st_r.loc[common, "team_reward"].mean()),
                "teacher_forced_reward_mean": float(tf_r.loc[common, "team_reward"].mean()),
            }
    summary["pilot"] = per_student
    (report / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("\n[phase0] summary:")
    print(json.dumps(per_student, indent=2, ensure_ascii=False))
    print(f"[phase0] wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
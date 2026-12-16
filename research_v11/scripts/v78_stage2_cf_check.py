#!/usr/bin/env python
"""v78 stage 2: counterfactual gate semantics check on live arm-C training.

Re-runs the v78 arm C configuration for 40 episodes (zero API) with a probe
subclass of Runner_MAPPO_UAV_LLM.  At 2 gate slots (1-indexed step 1, 41) of
probe episodes {1,5,10,20,30,40} it re-evaluates the team gate on the SAME
live pre-step environment state (all branch rollouts operate on deep copies;
the live env, RNG streams and buffer are untouched) and records:

  * determinism:    re-evaluation with CRN reproduces delta_G exactly
  * independent:    different env-noise offset + different branch policy seed
                    (independent trajectory replication)
  * policy-seed-only: same env noise, different torch/proc policy seed
                    (isolates continuation-policy stochasticity)
  * H=20:           TeamTeacherGate(horizon=20) on the same state
  * per-UAV decomp: for accepted events, replace only UAV i's UE slot with
                    the teacher's uid (others keep the student sampled action),
                    delta_i = G(hybrid_i) - G(student); collisions with other
                    students' uids are flagged and skipped (invalid joint action)

Output: reports/v78_2026-12-16/stage2_diag/cf_check_events.csv
"""
from __future__ import annotations

import csv
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M  # noqa: E402
import teacher_filter as _tf  # noqa: E402
from run_v78_distill import build_v78_args  # noqa: E402

OUTDIR = ROOT / "reports" / "v78_2026-12-16" / "stage2_diag"
PROBE_EPS = (1, 5, 10, 20, 30, 40)
TOTAL_EPS = 40


class ProbeRunner(M.Runner_MAPPO_UAV_LLM):
    def __init__(self, args):
        super().__init__(args)
        self.probe_rows = []

    def _sel_on_step(self, episode, step, obs_dict, a_dict, mask_dict, agents_order,
                     priors, global_step, current_jammer_mode):
        res = super()._sel_on_step(episode, step, obs_dict, a_dict, mask_dict, agents_order,
                                   priors, global_step, current_jammer_mode)
        if (res is not None) and int(episode) in PROBE_EPS:
            try:
                self._probe_event(int(episode), int(step), a_dict, agents_order, priors,
                                  int(global_step), current_jammer_mode)
            except Exception:
                print("[probe] FAILED\n" + traceback.format_exc(), flush=True)
        return res

    def _probe_event(self, episode, step, a_dict, agents_order, priors, global_step,
                     current_jammer_mode):
        gf = self._sel_filter
        agent = self.agent

        def _choose(obs, agents_now):
            return agent.choose_action(obs, agents_now, prior_n_dict=None,
                                       evaluate=False, current_step=int(global_step))

        def _jammer(env_copy):
            if current_jammer_mode != "ddqn":
                return None
            js = env_copy.get_jammer_state()
            jm = env_copy.get_jammer_macro_plan()
            _, _, ja = self._build_jammer_action(current_jammer_mode, js, jm)
            return ja

        ev0 = gf.evaluate(self.env, agent, a_dict, agents_order, priors,
                          choose_fn=_choose, jammer_fn=_jammer, episode=episode)
        ev_rep = gf.evaluate(self.env, agent, a_dict, agents_order, priors,
                             choose_fn=_choose, jammer_fn=_jammer, episode=episode)
        ev_seed = gf.evaluate(self.env, agent, a_dict, agents_order, priors,
                              choose_fn=_choose, jammer_fn=_jammer, episode=episode,
                              branch_seed=4242 + episode * 100 + step)
        ev_ind = gf.evaluate(self.env, agent, a_dict, agents_order, priors,
                             choose_fn=_choose, jammer_fn=_jammer, episode=episode,
                             branch_seed=777000 + episode * 100 + step,
                             env_noise_offset=101 + episode)
        gf20 = _tf.TeamTeacherGate(num_users=self.env.M, num_uavs=self.env.N, horizon=20,
                                   margin=0.0, interval=40, gamma=0.99, mode="gated")
        ev_h20 = gf20.evaluate(self.env, agent, a_dict, agents_order, priors,
                               choose_fn=_choose, jammer_fn=_jammer, episode=episode)
        row = {
            "episode": episode, "step": step,
            "student_uids": "-".join(map(str, ev0["student_uids"])),
            "teacher_uids": "-".join(map(str, ev0["teacher_uids"])),
            "agreement": ev0["agreement"],
            "gate": ev0["gate"], "dG_H10": ev0["delta_disc"],
            "gate_rep": ev_rep["gate"], "dG_rep": ev_rep["delta_disc"],
            "gate_seed_only": ev_seed["gate"], "dG_seed_only": ev_seed["delta_disc"],
            "gate_indep": ev_ind["gate"], "dG_indep": ev_ind["delta_disc"],
            "gate_H20": ev_h20["gate"], "dG_H20": ev_h20["delta_disc"],
        }
        for i in range(4):
            row[f"dG_uav{i}"] = float("nan")
            row[f"hybrid_collision_uav{i}"] = -1
        if ev0["gate"] > 0.5:
            snap = _tf.snapshot_env(self.env)
            saved = _tf.save_global_rng_state()
            first_student = {a: np.array(a_dict[a], dtype=np.float32, copy=True)
                             for a in agents_order}
            try:
                _tf.restore_global_rng_state(saved)
                b_s = gf._run_branch(snap, agents_order, first_student, _choose, _jammer)
                for i, aid in enumerate(agents_order):
                    u_t = int(ev0["teacher_uids"][i])
                    others = [int(ev0["student_uids"][j]) for j in range(len(agents_order)) if j != i]
                    if u_t in others:
                        row[f"hybrid_collision_uav{i}"] = 1
                        continue
                    acts = {a: first_student[a].copy() for a in agents_order}
                    acts[aid][0] = _tf.encode_uid(u_t, self.env.M)
                    _tf.restore_global_rng_state(saved)
                    b_h = gf._run_branch(snap, agents_order, acts, _choose, _jammer)
                    row[f"dG_uav{i}"] = float(b_h["disc"] - b_s["disc"])
                    row[f"hybrid_collision_uav{i}"] = 0
            finally:
                _tf.restore_global_rng_state(saved)
        self.probe_rows.append(row)
        print(f"[probe] ep={episode} slot={step-1} gate={int(ev0['gate'])} "
              f"dG={ev0['delta_disc']:+.3f} rep={ev_rep['delta_disc']:+.3f} "
              f"seed={ev_seed['delta_disc']:+.3f} ind={ev_ind['delta_disc']:+.3f} "
              f"H20={ev_h20['delta_disc']:+.3f} "
              f"dU={[None if not np.isfinite(row[f'dG_uav{i}']) else round(row[f'dG_uav{i}'], 2) for i in range(4)]}",
              flush=True)


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = ROOT / "runs" / "_v78_s2_cf_check"
    args, rec = build_v78_args("C", out, seed=0, episodes=TOTAL_EPS, ckpt_every=40,
                               experiment_prefix="v78s2cf")
    runner = ProbeRunner(args)
    runner.run()
    rows = runner.probe_rows
    if rows:
        with open(OUTDIR / "cf_check_events.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"[stage2-cf] rows={len(rows)} -> {OUTDIR / 'cf_check_events.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
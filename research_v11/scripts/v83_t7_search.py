#!/usr/bin/env python
"""v83 T7 Search-tuned Score: pre-declared low-cost random search on 36 tune states.

Search space and candidates are fixed in src/v83_scoring_teacher.py
(T7_SPACE, T7_N_CANDIDATES=16, T7_SEED=830001). Tune split = scenes 93001/93003
(2 states per stratum, 36 states); held-out scenes 93006/93008 are not used for
selection. Objective = mean raw delta_g over 36 tune states on verification
stream r=0 (H=10, same CRN protocol as v82). Tie-break: higher positive rate,
then lower candidate index.
"""
from __future__ import annotations
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_v80_2026_12_17 as E  # noqa: E402
import eval_v81_deploygate as E81  # noqa: E402,F401
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402
import v83_scoring_teacher as T  # noqa: E402

warnings.filterwarnings("ignore")

OUT = ROOT / "reports" / "v83_2026-12-18" / "t7_search"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
PREP = ROOT / "reports" / "v81_2026-12-18" / "llm_prep"
H = 10
TUNE_SCENES = {93001, 93003}


def process_stratum(task):
    arm, sd, ck, records = task
    fn = CACHE / f"{arm}_s{int(sd)}_ep{int(ck):03d}.json"
    if fn.exists():
        return json.loads(fn.read_text(encoding="utf-8"))
    t0 = time.time()
    runner = E.S.build_runner(f"{arm}_s{int(sd)}", int(ck), seed=98000)
    runner.agent.actor.eval()
    M = int(runner.env.M)
    actor = runner.agent.actor
    choose_greedy = V81._choose_greedy(runner, M)
    jammer = V81._jammer_fn(runner)
    cands = T.make_t7_candidates()
    per_cand = {k: [] for k in range(len(cands))}
    rows = []
    for rr in records:
        sidx = int(rr["state_idx"])
        if int(rr["scene_seed"]) not in TUNE_SCENES:
            continue
        obs_llm = rr["llm_observation"]
        st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
        snap, obs_dict, agents_order = st["snap"], st["obs"], st["agents"]
        a_greedy, u_greedy = st["greedy_action"], st["greedy_uids"]
        br_seed = 840000 + sidx * 131
        off = 251 + (sidx % 19)
        bs = V81._run_branch(snap, agents_order, a_greedy, choose_greedy, jammer, br_seed, off, H)
        for k, w in enumerate(cands):
            uids = T.assign_uids(obs_llm, w)
            first_dep, _ = V81._action_from_uids(actor, obs_dict, agents_order, uids, M)
            bt = V81._run_branch(snap, agents_order, first_dep, choose_greedy, jammer, br_seed, off, H)
            dg = float(bt["disc"] - bs["disc"])
            per_cand[k].append(dg)
            rows.append({"state_idx": sidx, "arm": arm, "train_seed": int(sd), "ckpt_ep": int(ck),
                         "scene_seed": int(rr["scene_seed"]), "cand_idx": k, "delta_g": dg,
                         "uids": ";".join(map(str, uids))})
    out = {"rows": rows}
    fn.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[v83-t7-search] {arm} s{sd} ep{ck} n={len(rows)} sec={time.time()-t0:.1f}", flush=True)
    return out


def worker(task):
    return process_stratum(task)


def main() -> int:
    sel = pd.read_csv(PREP / "llm_selection72.csv").sort_values("state_idx").reset_index(drop=True)
    states = {int(r["state_idx"]): r for r in
              (json.loads(l) for l in (PREP / "llm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    tasks = []
    for (arm, sd, ck), grp in sel.groupby(["arm", "train_seed", "ckpt_ep"], sort=False):
        recs = []
        for _, r in grp.iterrows():
            sidx = int(r.state_idx)
            recs.append({**r.to_dict(), "llm_observation": states[sidx]["llm_observation"]})
        tasks.append((arm, int(sd), int(ck), recs))
    import multiprocessing as mp
    rows = []
    with mp.get_context("spawn").Pool(4) as pool:
        for out in pool.imap_unordered(worker, tasks):
            rows.extend(out["rows"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "t7_search_trials.csv", index=False)

    cands = T.make_t7_candidates()
    summary = []
    for k, w in enumerate(cands):
        g = df[df.cand_idx == k]
        summary.append({
            "cand_idx": k, "n_tune_states": int(len(g)),
            "mean_delta_g": float(g.delta_g.mean()), "median_delta_g": float(g.delta_g.median()),
            "positive_state_rate": float((g.delta_g > 0).mean()),
            "worst_state": float(g.delta_g.min()),
            **{f: round(float(w[f]), 4) for f in T.FEATURES},
        })
    sdf = pd.DataFrame(summary).sort_values(
        ["mean_delta_g", "positive_state_rate", "cand_idx"], ascending=[False, False, True]).reset_index(drop=True)
    sdf.to_csv(OUT / "t7_search_summary.csv", index=False)
    best_idx = int(sdf.iloc[0].cand_idx)
    best_weights = cands[best_idx]
    meta = {
        "n_candidates": len(cands), "n_tune_states": int(df.state_idx.nunique()),
        "tune_scenes": sorted(TUNE_SCENES), "heldout_scenes": [93006, 93008],
        "eval_stream": "verify r=0: seed 840000+state_idx*131, offset 251+(state_idx%19), H=10",
        "budget": "16 candidates x 36 tune states x 1 CRN pair (H=10); baseline greedy branch reused across candidates",
        "selected_cand_idx": best_idx,
        "selected_weights": {f: float(best_weights[f]) for f in T.FEATURES},
        "selected_tune_mean_delta_g": float(sdf.iloc[0].mean_delta_g),
        "tie_break": "mean_delta_g desc, positive_state_rate desc, cand_idx asc",
    }
    (OUT / "t7_search_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(sdf.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
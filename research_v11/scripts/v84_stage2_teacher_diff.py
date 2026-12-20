#!/usr/bin/env python
"""v84 Stage 2: T8 vs T6 selected-UID physical profile and representative states."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v83_scoring_teacher as T  # noqa: E402

LIVE = ROOT / "reports" / "v83_live_2026-12-18"
OUT = ROOT / "reports" / "v84_2026-12-20" / "stage2_ssr"
OUT.mkdir(parents=True, exist_ok=True)
STATES = {int(s["state_idx"]): s for s in [json.loads(l) for l in (LIVE / "confirm" / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}


def boot_ci(x, n=4000, seed=8401):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main() -> int:
    raw = pd.read_csv(LIVE / "confirm" / "confirm_cand_raw72.csv")
    raw = raw[raw.teacher.isin(["t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"])].copy()
    rows = []
    for _, r in raw.iterrows():
        sidx = int(r["state_idx"]); obs = STATES[sidx]["llm_observation"]
        uids = [int(x) for x in str(r["cand_uids"]).split(";")]
        for i, uid in enumerate(uids):
            u = next(x for x in obs["users"] if int(x["id"]) == uid)
            rows.append({
                "state_idx": sidx, "teacher": r["teacher"], "uav_id": i, "uid": uid,
                "region_sea": int(u["region"] == "sea"), "blocked": int(bool(u["link_blocked"])),
                "dist_to_uav_m": float(u["dist_to_uavs_m"][i]), "dist_to_eve_m": float(u["dist_to_eve_m"]),
                "dist_to_jammer_m": float(u["dist_to_jammer_m"]), "backlog_mbits": float(u["backlog_mbits"]),
                "ssr_proxy_mbps": float(T.ssr_proxy(obs, i, u)),
                "jammer_power_ratio": float(obs["jammer"]["power_ratio"]),
            })
    pf = pd.DataFrame(rows)
    pf.to_csv(OUT / "t6_t7_t8_selected_pair_features.csv", index=False)
    # per state-teacher means over 4 UAV
    ps = pf.groupby(["state_idx", "teacher"]).mean(numeric_only=True).reset_index()
    wide = ps.pivot(index="state_idx", columns="teacher")
    summary = []
    for t in ["t6_human_score", "t7_search_score", "t8_llm_score", "t8_static"]:
        sub = ps[ps.teacher == t]
        rec = {"teacher": t}
        for c in ["region_sea", "blocked", "dist_to_uav_m", "dist_to_eve_m", "dist_to_jammer_m", "backlog_mbits", "ssr_proxy_mbps"]:
            rec[c] = float(sub[c].mean())
        rec["states"] = len(sub)
        summary.append(rec)
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "selected_pair_feature_means.csv", index=False)
    diffs = []
    for a in ["t8_llm_score", "t7_search_score"]:
        for c in ["region_sea", "blocked", "dist_to_uav_m", "dist_to_eve_m", "dist_to_jammer_m", "backlog_mbits", "ssr_proxy_mbps"]:
            x = (wide[(c, a)] - wide[(c, "t6_human_score")]).dropna().values
            diffs.append({"comparison": f"{a}-t6_human_score", "feature": c, "mean_diff": float(np.mean(x)),
                          "ci95_lo": boot_ci(x)[0], "ci95_hi": boot_ci(x)[1]})
    dd = pd.DataFrame(diffs)
    dd.to_csv(OUT / "selected_pair_feature_paired_diffs.csv", index=False)
    print(sm.round(3).to_string(index=False))
    print(dd.round(3).to_string(index=False))

    # Representative raw states
    t8 = raw[raw.teacher == "t8_llm_score"].set_index("state_idx")
    t6 = raw[raw.teacher == "t6_human_score"].set_index("state_idx")
    t7 = raw[raw.teacher == "t7_search_score"].set_index("state_idx")
    rep = pd.DataFrame({
        "t8_uids": t8.cand_uids, "t6_uids": t6.cand_uids, "greedy_uids": t8.greedy_uids,
        "t8_raw": t8.delta_g_mean, "t6_raw": t6.delta_g_mean, "t7_raw": t7.delta_g_mean,
        "t8_d_ssr": t8.d_ssr_msuts, "t6_d_ssr": t6.d_ssr_msuts,
        "t8_d_thr": t8.d_thr_mbits, "t6_d_thr": t6.d_thr_mbits,
        "t8_d_delay": t8.d_delay_s, "t6_d_delay": t6.d_delay_s,
        "t8_d_efly": t8.d_efly_j, "t8_d_ecomp": t8.d_ecomp_j,
        "t8_d_processed": t8.d_processed_task, "t8_d_backlog": t8.d_end_backlog_mb,
        "ckpt_ep": t8.ckpt_ep, "scene_seed": t8.scene_seed, "gate_step": t8.gate_step,
    })
    rep["jammer_power_ratio"] = [STATES[int(s)]["llm_observation"]["jammer"]["power_ratio"] for s in rep.index]
    rep["t8_uid_changed_vs_greedy"] = [int(str(a) != str(b)) for a, b in zip(t8.cand_uids, t8.greedy_uids)]
    sel = pd.concat([rep.sort_values("t8_raw", ascending=False).head(4), rep.sort_values("t8_d_ssr").head(4)]).drop_duplicates()
    sel.to_csv(OUT / "representative_states_t8.csv")
    print(sel.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
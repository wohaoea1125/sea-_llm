#!/usr/bin/env python
"""v84 Stage 2: UID controllability diagnosis for true SSR (zero API).

Uses the 72 independent-confirmation states only (replayable snapshots).
Budget: 72 states x 4 UAV x 25 users = 7200 first-step link evaluations;
no new long simulations here except the small candidate audit in a separate
script.
"""
from __future__ import annotations
import copy
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_v80_2026_12_17 as E  # noqa: E402
import eval_v81_deploygate as E81  # noqa: E402,F401
import v81_stage2_teacher_audit as V81  # noqa: E402
import v82_teacher72_fair_compare as V82  # noqa: E402
import v83_scoring_teacher as T  # noqa: E402

warnings.filterwarnings("ignore")
LIVE = ROOT / "reports" / "v83_live_2026-12-18"
CONF = LIVE / "confirm"
OUT = ROOT / "reports" / "v84_2026-12-20" / "stage2_ssr"
OUT.mkdir(parents=True, exist_ok=True)
H = 10


def decode_off_k(env, act):
    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
    an = (act + 1.0) / 2.0
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    if env._use_legacy_action_range:
        off = float(sig(float(act[3])))
        k = int(round(7 + 13 * sig(float(act[4]))))
    else:
        off = float(env.offload_range_min + (env.offload_range_max - env.offload_range_min) * float(an[3]))
        off = float(np.clip(off, env.offload_range_min, env.offload_range_max))
        k = int(round(env.k_range_min + (env.k_range_max - env.k_range_min) * float(an[4])))
        k = int(np.clip(k, env.k_range_min, env.k_range_max))
    return off, k


def main() -> int:
    t0 = time.time()
    states = [json.loads(l) for l in (CONF / "confirm_states72.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_stratum = {}
    for r in states:
        by_stratum.setdefault((int(r["train_seed"]), int(r["ckpt_ep"])), []).append(r)
    pair_rows = []
    state_info = []
    for (sd, ck), recs in sorted(by_stratum.items()):
        runner = E.S.build_runner(f"DeployGate_s{sd}", int(ck), seed=98000)
        for rr in recs:
            sidx = int(rr["state_idx"])
            obs = rr["llm_observation"]
            st = V82._build_gate_state(runner, int(rr["scene_seed"]), int(rr["gate_step"]))
            snap = st["snap"]
            agents = st["agents"]
            a_g = st["greedy_action"]
            # Apply the first-step adversary update once, exactly like env.step would.
            env = copy.deepcopy(snap)
            env._update_adversary()
            rng_state = copy.deepcopy(env.rng.bit_generator.state)
            jam_power = float(env.p_jammer_t)
            jam_power_ratio = float(obs["jammer"]["power_ratio"])
            jam_ch = int(env.jammed_channel)
            M = int(env.M)
            for i, aid in enumerate(agents):
                off, k = decode_off_k(env, a_g[aid])
                for u in obs["users"]:
                    uid = int(u["id"])
                    ta = max(float(env.task_list[uid]), 0.0)
                    env.rng.bit_generator.state = copy.deepcopy(rng_state)
                    cm = env._calculate_comm_compute(
                        env.uav_positions[i], env.loc_ue_list[uid], int(env.user_region[uid]),
                        uid, ta, off, k, channel_id=i)
                    actual_ssr = 0.0 if ta < 0.1e6 else float(cm["ssr_suts_per_s"]) / 1e6
                    proxy = float(T.ssr_proxy(obs, i, u))
                    valid_min_task = int(ta >= 0.1e6)
                    pair_rows.append({
                        "state_idx": sidx, "train_seed": sd, "ckpt_ep": ck, "scene_seed": int(rr["scene_seed"]),
                        "gate_step": int(rr["gate_step"]), "uav_id": i, "uid": uid,
                        "region": u["region"], "blocked": int(bool(u["link_blocked"])),
                        "dist_to_uav_m": float(u["dist_to_uavs_m"][i]),
                        "dist_to_eve_m": float(u["dist_to_eve_m"]), "dist_to_jammer_m": float(u["dist_to_jammer_m"]),
                        "backlog_mbits": float(u["backlog_mbits"]), "task_available_mbits": ta / 1e6,
                        "valid_min_task": valid_min_task,
                        "ssr_proxy_mbps": proxy, "ssr_proxy_norm": float(np.clip(proxy / 10.0, 0.0, 1.0)),
                        "true_ssr_first_step_msuts": actual_ssr,
                        "true_ssr_no_task_gate_msuts": float(cm["ssr_suts_per_s"]) / 1e6,
                        "jammed_uav_channel": int(i == jam_ch and jam_power > 0),
                        "jammer_power_w": jam_power, "jammer_power_ratio": jam_power_ratio,
                        "semantic_k": k, "offload_ratio": off,
                        "rb_mbps": float(cm["rb_bps"]) / 1e6, "re_mbps": float(cm["re_bps"]) / 1e6,
                        "sinr_b": float(cm["sinr_b"]), "sinr_e": float(cm["sinr_e"]),
                        "phi_b_msuts": float(cm["phi_b_msuts_per_s"]), "phi_e_msuts": float(cm["phi_e_msuts_per_s"]),
                        "similarity": float(cm["similarity"]),
                    })
            state_info.append({"state_idx": sidx, "train_seed": sd, "ckpt_ep": ck,
                               "scene_seed": int(rr["scene_seed"]), "jammer_power_ratio": jam_power_ratio,
                               "jammer_power_w": jam_power, "jammed_channel": jam_ch,
                               "greedy_uids": st["greedy_uids"]})
        print(f"[v84 s2] s{sd} ep{ck} done {time.time()-t0:.1f}s", flush=True)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(OUT / "ssr_proxy_vs_true_first_step_pairs.csv", index=False)
    pd.DataFrame(state_info).to_csv(OUT / "confirm_state_jammer_info.csv", index=False)

    # Correlations
    def corr_block(d, label):
        if len(d) < 3:
            return {"label": label, "n": int(len(d)), "spearman": np.nan, "pearson": np.nan}
        rho = spearmanr(d["ssr_proxy_mbps"], d["true_ssr_first_step_msuts"]).statistic
        return {"label": label, "n": int(len(d)),
                "spearman": float(rho) if np.isfinite(rho) else np.nan,
                "pearson": float(np.corrcoef(d["ssr_proxy_mbps"], d["true_ssr_first_step_msuts"])[0, 1])}

    corr_rows = [corr_block(pairs, "all_pairs"),
                 corr_block(pairs[pairs.region == "sea"], "sea"),
                 corr_block(pairs[pairs.region == "land"], "land"),
                 corr_block(pairs[pairs.jammed_uav_channel == 1], "jammer_targeted_uav"),
                 corr_block(pairs[pairs.jammed_uav_channel == 0], "non_targeted_uav")]
    for pw, d in pairs.groupby("jammer_power_ratio"):
        corr_rows.append(corr_block(d, f"jammer_power_ratio={pw}"))
    # within-state/uav Spearman
    within = []
    for (s, i), d in pairs.groupby(["state_idx", "uav_id"]):
        rho = spearmanr(d["ssr_proxy_mbps"], d["true_ssr_first_step_msuts"]).statistic
        if np.isfinite(rho):
            within.append({"state_idx": s, "uav_id": i, "spearman": float(rho),
                           "n": len(d), "jammed": int(d.jammed_uav_channel.iloc[0]),
                           "jammer_power_ratio": d.jammer_power_ratio.iloc[0],
                           "region_sea_frac": float((d.region == "sea").mean())})
    within = pd.DataFrame(within)
    within.to_csv(OUT / "ssr_proxy_vs_true_within_state_uav_spearman.csv", index=False)
    summary = {
        "n_pairs": int(len(pairs)), "n_states": int(pairs.state_idx.nunique()),
        "proxy_raw_max": float(pairs.ssr_proxy_mbps.max()),
        "proxy_norm_max": float(pairs.ssr_proxy_norm.max()),
        "true_ssr_first_step_mean": float(pairs.true_ssr_first_step_msuts.mean()),
        "true_ssr_first_step_p50": float(pairs.true_ssr_first_step_msuts.median()),
        "true_ssr_first_step_zero_frac": float((pairs.true_ssr_first_step_msuts <= 0).mean()),
        "correlations": corr_rows,
        "within_state_uav_spearman_mean": float(within.spearman.mean()),
        "within_state_uav_spearman_median": float(within.spearman.median()),
        "within_state_uav_spearman_p10": float(within.spearman.quantile(0.1)),
        "within_state_uav_spearman_p90": float(within.spearman.quantile(0.9)),
        "within_state_uav_frac_negative": float((within.spearman < 0).mean()),
        "note": "True SSR is first-step semantic secrecy rate at the confirmation snapshot with greedy actor continuous offload/k; 0 when task_available<0.1 Mb because env would skip. Proxy is deterministic geometry-only proxy.",
    }
    (OUT / "ssr_proxy_correlation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
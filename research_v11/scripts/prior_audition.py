#!/usr/bin/env python
"""Offline "prior audition": replay a prior with ZERO API calls.

Why this exists
---------------
The v55 arm spent ~4000 LLM calls and 8 h to answer one question: *does this
prior shape help?*  That question does not need the model at all.  A prior is
just a 4x25 probability matrix per refresh; once it has been produced (and v55
logged 2000 of them) it can be replayed offline, deterministically, in ~15 min
per 300-episode arm.

So the loop becomes:

    1. audit / invent a prior shape offline (free)
    2. only if it beats the control, pay for a real LLM run

Modes
-----
    --prior none     no prior at all (control, alpha forced to 0)
    --prior v55      replay runs/v55_llm_v53_2000_seed0/llm_priors.jsonl
                     (jammer plan replayed too, so the arm is an exact offline
                     replica of v55 -- use it to validate the bench)
    --prior zone     disjoint responsibility zones + backlog priority inside the
                     zone, top1 capped at 0.45  (the shape the new prompt asks
                     for, without paying for the model)

Everything else (seed, scene, reward, networks) is bit-identical to v53/v55.

Usage
-----
    /d/anaconda/python.exe scripts/prior_audition.py --prior v55 --episodes 300 \
        --alpha 0.6 --alpha-end 0.15 --decay 800 --out runs/a1_v55replay
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mappo_train_v17_LLM as M              # noqa: E402
from llm_joint_planner import LLMJointPlanner  # noqa: E402
from run_train import build_command          # noqa: E402
from sea_env_LLM import MultiUAVEnv as _LLMEnv  # noqa: E402

BASE_CFG = ROOT / "configs" / "v55_llm_v53_2000_seed0.json"
V55_PRIORS = ROOT / "runs" / "v55_llm_v53_2000_seed0" / "llm_priors.jsonl"

_ZONE_TOP1 = 0.45
_ZONE_FLOOR = 0.02
_OUTSIDE_SHARE = {"zone": 0.0, "zone_soft": 0.30}


def _load_priors(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[int(r["episode"])] = r
    return out


V55 = _load_priors(V55_PRIORS) if V55_PRIORS.exists() else {}


def _zone_prior(env_state: dict, m: int, n: int, outside_share: float = 0.0) -> dict:
    """Voronoi zones, backlog-ordered inside each zone.

    outside_share = 0 keeps hard zones: a UAV may only serve its own users,
    which is what A3 tested and why A3 was *worse* than the unzoned prior --
    an idle UAV could not help a loaded neighbour.  A positive share softens
    the boundary so cross-zone support remains possible.
    """
    users = env_state.get("users") or []
    uavs = env_state.get("uavs") or []
    if len(users) != m or len(uavs) != n:
        return {f"uav_{i}": [1.0 / m] * m for i in range(n)}

    # uavs only carry distances to jammer/eve in the state, so rebuild the
    # user->uav distance from the per-user `dist_to_uavs_m` list.
    dist = np.array([u["dist_to_uavs_m"] for u in users], dtype=float)  # (m, n)
    owner = np.argmin(dist, axis=1)                                     # nearest uav
    backlog = np.array([u["backlog_mbits"] for u in users], dtype=float)

    pri = {}
    for i in range(n):
        members = np.flatnonzero(owner == i)
        p = np.zeros(m, dtype=float)
        outside = np.flatnonzero(owner != i)
        if members.size == 0:
            pri[f"uav_{i}"] = (np.ones(m) / m).tolist()
            continue
        if outside.size:
            p[outside] = outside_share / outside.size
        # geometric decay in backlog rank: rank-1 gets the cap, tail fades out
        order = members[np.argsort(-backlog[members])]
        w = np.geomspace(1.0, 0.15, order.size)
        w = w / w.sum() * (1.0 - p.sum())
        p[order] = w
        p = np.maximum(p, 0.0)
        p = p / p.sum()
        pri[f"uav_{i}"] = p.tolist()
    return pri


def make_stub(mode: str):
    def _plan(self, env_state=None, num_uavs=None, max_retries=2):
        m = int(getattr(self, "num_users", 25))
        n = int(num_uavs or getattr(self, "num_uavs", 4))
        if mode == "v55":
            # The episode must come from the env: _build_llm_env_state() does not
            # publish it, so reading env_state["episode"] silently returned 0 and
            # every replay used the LAST recorded matrix (ep 2000) for all 2000
            # episodes.  w1/w2/w4 were produced that way -- a single static prior,
            # not a per-episode replay.  _patched_env_state() injects the episode.
            ep = int((env_state or {}).get("episode", 0))
            rec = V55.get(ep) or V55.get(max(V55) if V55 else 0) or {}
            pri = rec.get("uav_priors") or {}
            jp = rec.get("jammer_plan") or {}
            if pri:
                return {"uav_priors": {k: list(map(float, v)) for k, v in pri.items()},
                        "jammer_plan": jp}
        if mode in _OUTSIDE_SHARE:
            return {"uav_priors": _zone_prior(env_state or {}, m, n,
                                              _OUTSIDE_SHARE[mode]),
                    "jammer_plan": {"theta": 0.0, "angle": 0.0, "distance": 0.5,
                                    "power": 0.5, "power_ratio": 0.5, "target_channel": 0}}
        return {"uav_priors": {f"uav_{i}": [1.0 / m] * m for i in range(n)},
                "jammer_plan": {"theta": 0.0, "angle": 0.0, "distance": 0.5,
                                "power": 0.5, "power_ratio": 0.5, "target_channel": 0}}
    return _plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", choices=["none", "v55", "zone", "zone_soft"],
                    required=True)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--alpha-end", type=float, default=None)
    ap.add_argument("--decay", type=int, default=None)
    ap.add_argument("--alpha-warmup", type=int, default=0,
                    help="warm start: hold alpha=0 for the first N episodes, then "
                         "run the usual anneal from episode N+1. Lets the actor "
                         "learn the scheduling basis before the prior overrides it.")
    ap.add_argument("--alpha-ramp", type=int, default=0,
                    help="after the warm start, ramp alpha 0 -> alpha over N "
                         "episodes instead of switching it on at full strength. "
                         "Removes the step visible in the return curve at the first "
                         "guided episode. 0 = hard switch (w1/w2/w4 behaviour).")
    ap.add_argument("--alpha-shape", choices=["linear", "two_phase"],
                    default="linear",
                    help="decay shape between the alpha peak and --alpha-end. "
                         "'linear' is every earlier arm; 'two_phase' drops to "
                         "--alpha-knee inside the first --alpha-knee-frac of the "
                         "window and then eases to --alpha-end, so the dose is "
                         "spent below the ~0.2 conflict threshold instead of a "
                         "long stay above it (experiment_log 63.2).")
    ap.add_argument("--alpha-knee", type=float, default=None,
                    help="alpha the two-phase decay lands on after the fast leg "
                         "(63.2: 0.16-0.18 is the conflict-free line)")
    ap.add_argument("--alpha-knee-frac", type=float, default=None,
                    help="fraction (0,1) of the decay window used by the fast leg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jammer-max-w", type=float, default=None,
                    help="override scene.jammer_max_power_w (e.g. 16 for the "
                         "high-interference regime where secrecy has room)")
    ap.add_argument("--num-users", type=int, default=None,
                    help="override scene.num_users -- a harder coverage problem "
                         "where the no-prior baseline is NOT already saturated")
    ap.add_argument("--reward-set", action="append", default=None,
                    metavar="KEY=VAL",
                    help="override one reward weight, repeatable. "
                         "e.g. --reward-set W_V4_EFLIGHT=0.5 . Values are "
                         "installed through the same resolved-YAML path as the "
                         "config file, so nothing bypasses load_args().")
    ap.add_argument("--jammer-llm", choices=["on", "off"], default="on",
                    help="whether the jammer also receives the LLM macro plan. "
                         "BASE_CFG is v55, which has use_llm_jammer=true; pass "
                         "'off' to reproduce the UAV-only case: UAV keeps the "
                         "prior, jammer falls back to plain DDQN. "
                         "sea_env_LLM.py zeroes the plan when the flag is off, so "
                         "this is exact, not an approximation.")
    ap.add_argument("--rank-top1", type=float, default=None,
                    help="rebuild the replayed prior from its RANKING at this top-1 "
                         "mass (e.g. 0.45).  The recorded numbers are discarded, so "
                         "the prior width is controlled here instead of by the LLM. "
                         "Default: replay the matrix exactly as recorded.")
    ap.add_argument("--rank-topk", type=int, default=5,
                    help="ranked candidates that get geometric mass before the rest "
                         "is shared evenly (only with --rank-top1).")
    ap.add_argument("--prior-jsonl", type=Path, default=None,
                    help="use another arm's llm_priors.jsonl as the replay source "
                         "instead of v55's. Useful when the source matrix already "
                         "names all users (e.g. p2/k1), so the ranking rebuild sees "
                         "a full candidate list.")
    ap.add_argument("--mutex-dist", action="store_true",
                    help="de-conflict the four UAV priors by distance: a user belongs "
                         "to its nearest UAV and each prior's top-1 is swapped onto "
                         "the best-ranked user it owns. Probabilities are permuted, "
                         "so the width is unchanged. Omitted = legacy behaviour.")
    ap.add_argument("--ckpt-every", type=int, default=None,
                    help="override logging.checkpoint_interval_episodes (e.g. 10 for "
                         "pilot arms that need fixed evaluation at 810/830/850). "
                         "Omitted keeps the base config's value (100).")
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    if a.prior_jsonl is not None:
        global V55
        src = a.prior_jsonl if a.prior_jsonl.is_absolute() else ROOT / a.prior_jsonl
        if not src.exists():
            raise SystemExit(f"--prior-jsonl not found: {src}")
        V55 = _load_priors(src)
        if not V55:
            raise SystemExit(f"--prior-jsonl is empty: {src}")
        print(f"[audition] replay source = {src} ({len(V55)} episodes)", flush=True)

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg["experiment_name"] = out.name
    if a.ckpt_every is not None:
        if a.ckpt_every <= 0:
            raise SystemExit("--ckpt-every must be positive")
        cfg.setdefault("logging", {})["checkpoint_interval_episodes"] = int(a.ckpt_every)
        print(f"[audition] checkpoint every {a.ckpt_every} episodes", flush=True)
    if a.jammer_max_w is not None:
        cfg["scene"]["jammer_max_power_w"] = float(a.jammer_max_w)
    if a.num_users is not None:
        cfg["scene"]["num_users"] = int(a.num_users)
    if a.jammer_llm == "off":
        # UAV keeps its prior (use_llm_uav stays True, so `use_llm` is still True
        # and the planner path is exercised); only the jammer loses the plan.
        cfg["llm"]["use_llm_jammer"] = False
        print("[audition] jammer LLM plan DISABLED (UAV-only prior)", flush=True)
    if a.reward_set:
        rw = cfg["reward"]
        known = set(rw) | {"reward_version", "REWARD_VERSION"}
        for item in a.reward_set:
            if "=" not in item:
                raise SystemExit(f"--reward-set needs KEY=VAL, got {item!r}")
            k, v = item.split("=", 1)
            k = k.strip()
            # A typo here would silently leave the old weight in place and make
            # the arm look like "the weight does nothing". Refuse unknown keys.
            if k not in known:
                raise SystemExit(
                    f"--reward-set {k}: not a key of configs/v55 reward block. "
                    f"Known: {sorted(known)}")
            rw[k] = float(v)
            print(f"[audition] reward override {k} = {float(v)}", flush=True)
    algo = cfg["algorithm"]
    if a.alpha is not None:
        algo["uav_prior_alpha"] = float(a.alpha)
    if a.alpha_end is not None:
        algo["uav_prior_alpha_end"] = float(a.alpha_end)
    if a.decay is not None:
        algo["uav_prior_alpha_decay_episodes"] = int(a.decay)
    if a.alpha_warmup > 0:
        algo["uav_prior_alpha_warmup_episodes"] = int(a.alpha_warmup)
    if a.alpha_ramp > 0:
        algo["uav_prior_alpha_ramp_episodes"] = int(a.alpha_ramp)
    if a.alpha_shape != "linear":
        algo["uav_prior_alpha_decay_shape"] = str(a.alpha_shape)
        if a.alpha_knee is not None:
            algo["uav_prior_alpha_knee"] = float(a.alpha_knee)
        if a.alpha_knee_frac is not None:
            algo["uav_prior_alpha_knee_frac"] = float(a.alpha_knee_frac)
        if a.alpha_knee is None or a.alpha_knee_frac is None:
            raise SystemExit("--alpha-shape two_phase needs both --alpha-knee "
                             "and --alpha-knee-frac")
    if a.rank_top1 is not None:
        algo["prior_rank_top1"] = float(a.rank_top1)
        algo["prior_rank_topk"] = int(a.rank_topk)
        print(f"[audition] prior rebuilt from ranking: top1={a.rank_top1:.3f}, "
              f"topk={a.rank_topk}", flush=True)
    if a.mutex_dist:
        algo["prior_mutex_dist"] = 1.0
        print("[audition] prior argmax de-conflicted (greedy by desire, distance "
              "tie-break; probabilities permuted, width unchanged)", flush=True)
    if a.prior == "none":
        algo["uav_prior_alpha"] = 0.0
        algo["uav_prior_alpha_end"] = 0.0

    cmd = build_command(cfg, out, a.seed)
    # MUST go through load_args(): it is the only path that reads the YAML and
    # installs reward_weights (a nested dict that never travels on the CLI).
    # Using build_parser().parse_args() silently kept the Python defaults for
    # every reward weight, which changed the reward decomposition ~7x and made
    # the first audition batch incomparable with v53.
    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0]] + cmd[2:]
        args = M.load_args()
    finally:
        sys.argv = saved_argv
    args.stop_after_episodes = int(a.episodes)
    args.output_dir = str(out)
    rw = getattr(args, "reward_weights", None) or {}
    print(f"[audition] reward_weights loaded: {len(rw)} keys "
          f"(W_V4_DLY={rw.get('W_V4_DLY')} W_V4_EFLIGHT={rw.get('W_V4_EFLIGHT')} "
          f"queue_delay_mode={rw.get('uav_queue_delay_reward_mode')})", flush=True)

    LLMJointPlanner.generate_joint_plan = make_stub(a.prior)  # type: ignore[method-assign]

    # _build_llm_env_state() never published the episode, so the replayed arm
    # could not tell one episode from another.  Inject it here (script-local, the
    # production env is untouched).
    _orig_build = _LLMEnv._build_llm_env_state

    def _patched_env_state(self):
        st = _orig_build(self)
        st["episode"] = int(getattr(self, "current_episode", 0))
        return st

    _LLMEnv._build_llm_env_state = _patched_env_state  # type: ignore[method-assign]

    # Reproducibility record.  Audition arms do not go through a config json, so
    # without this file a finished run cannot be re-launched from disk alone:
    # r0/r1/r2 (2026-12-14) had to be reconstructed from the shell history.
    # Writing it changes nothing numerically -- it only documents the arm.
    _rec = {
        "argv": sys.argv[1:],
        "prior": a.prior, "episodes": int(a.episodes), "seed": int(a.seed),
        "alpha": float(algo["uav_prior_alpha"]),
        "alpha_end": algo.get("uav_prior_alpha_end"),
        "alpha_decay_episodes": algo.get("uav_prior_alpha_decay_episodes"),
        "alpha_warmup_episodes": int(algo.get("uav_prior_alpha_warmup_episodes", 0) or 0),
        "alpha_ramp_episodes": int(algo.get("uav_prior_alpha_ramp_episodes", 0) or 0),
        "alpha_decay_shape": str(algo.get("uav_prior_alpha_decay_shape", "linear")),
        "alpha_knee": algo.get("uav_prior_alpha_knee"),
        "alpha_knee_frac": algo.get("uav_prior_alpha_knee_frac"),
        "jammer_llm": a.jammer_llm,
        "num_users": int(cfg["scene"]["num_users"]),
        "jammer_max_power_w": float(cfg["scene"].get("jammer_max_power_w", 1.0)),
        "reward_set_overrides": list(a.reward_set or []),
        "resolved_command": cmd,
        "base_cfg": str(BASE_CFG),
        "note": "offline replay; LLMJointPlanner.generate_joint_plan is stubbed, "
                "zero API calls by construction",
    }
    (out / "audition_args.json").write_text(
        json.dumps(_rec, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[audition] prior={a.prior} alpha={algo['uav_prior_alpha']} "
          f"end={algo.get('uav_prior_alpha_end')} decay={algo.get('uav_prior_alpha_decay_episodes')} "
          f"warmup={_rec['alpha_warmup_episodes']} ramp={_rec['alpha_ramp_episodes']} "
           f"shape={_rec['alpha_decay_shape']} knee={_rec['alpha_knee']} "
           f"knee_frac={_rec['alpha_knee_frac']} "
          f"jammer_llm={a.jammer_llm} "
          f"episodes={a.episodes} out={out}", flush=True)
    M.Runner_MAPPO_UAV_LLM(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

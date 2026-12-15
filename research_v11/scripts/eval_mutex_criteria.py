"""Evaluate the pre-registered criteria M0-M5 for the mutex arm (section 71.5).

Arms:
  m_mutex042_seed0      = w_r042 recipe + --mutex-dist (greedy argmax de-conflict)
  w_r042_rankprior_seed0 = same replay matrix, top1=0.42/topk=5, NO mutex (section 69)
Control for trough / negative windows: v53_efly_w10_2000_seed0 (no-LLM seed0),
same yardstick as section 69.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["m_mutex042_seed0", "w_r042_rankprior_seed0"]
CTL = "v53_efly_w10_2000_seed0"
TARGET = 169.386
M1_LAST200, M2_TROUGH, M3_NEG, M4_FLY, M5_TO169 = 188.48, -80.3, 650, 12529.0, 1531


def load(run: str) -> pd.DataFrame:
    return pd.read_csv(glob.glob(str(ROOT / "runs" / run / "MAPPO_DDQN*.csv"))[0])


def roll(d: pd.DataFrame) -> pd.Series:
    s = d.uav_episode_reward.rolling(50, min_periods=50).mean()
    s.index = d.episode.values
    return s


def diag(run: str) -> pd.DataFrame:
    f = glob.glob(str(ROOT / "runs" / run / "llm_diag*.csv"))
    return pd.read_csv(f[0]) if f else pd.DataFrame()


def priors(run: str):
    f = ROOT / "runs" / run / "llm_priors.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.open(encoding="utf-8")]


def first_hit(s: pd.Series, t: float) -> int:
    hit = s[s >= t]
    return int(hit.index[0]) if len(hit) else -1


def main() -> int:
    ctl = load(CTL)
    rctl = roll(ctl)
    out = {}
    for run in ARMS:
        d = load(run)
        r = roll(d)
        g = (r - rctl).dropna()
        post = g[g.index > 800]
        last = d.tail(200)
        dg = diag(run)
        ent = np.exp(dg.uav_prior_entropy.dropna())
        pr = priors(run)
        top_n = list(range(1, 5))
        inter = 0
        nrec = 0
        for rec in pr:
            ups = rec.get("uav_priors") or {}
            tops = []
            for k in ("uav_0", "uav_1", "uav_2", "uav_3"):
                a = np.asarray(ups.get(k, []), float)
                if a.size == 25:
                    tops.append(int(np.argmax(a)))
            if len(tops) == 4:
                nrec += 1
                inter += (len(set(tops)) == 4)
        out[run] = dict(
            last200=float(last.uav_episode_reward.mean()),
            trough=float(post.min()), trough_ep=int(post.idxmin()),
            neg=int((post < 0).sum()), nwin=int(len(post)),
            fly=float(last.total_flight_energy_joules.mean()),
            to169=first_hit(r, TARGET),
            ssr=float(last.avg_ssr_msuts_per_s.mean()),
            thr=float(last.total_episode_throughput_mbits.mean()),
            eff_lo=float(ent.quantile(0.05)), eff_med=float(ent.quantile(0.50)),
            eff_hi=float(ent.quantile(0.95)),
            calls=int(dg.llm_calls.iloc[-1]) if len(dg) else -1,
            a_warm=float(dg.alpha_prior[dg.episode <= 800].max()),
            a_peak=float(dg.alpha_prior.max()), a_last=float(dg.alpha_prior.iloc[-1]),
            top1_distinct=nrec and inter / nrec, nrec=nrec,
        )

    print(f"{'arm':26s} {'last200':>8s} {'trough':>8s} {'@ep':>5s} {'neg':>5s} {'fly_J':>9s} "
          f"{'to169':>6s} {'SSR':>6s} {'thr':>7s} {'eff_p50':>7s} {'calls':>6s} {'top1_4/4':>9s}")
    for run, x in out.items():
        print(f"{run:26s} {x['last200']:8.2f} {x['trough']:8.2f} {x['trough_ep']:5d} "
              f"{x['neg']:5d} {x['fly']:9.0f} {x['to169']:6d} {x['ssr']:6.3f} {x['thr']:7.1f} "
              f"{x['eff_med']:7.2f} {x['calls']:6d} {x['top1_distinct']:9.3f}")

    m = out["m_mutex042_seed0"]
    w = out["w_r042_rankprior_seed0"]
    d_m = load("m_mutex042_seed0")
    d_w = load("w_r042_rankprior_seed0")
    warm_m = float(d_m[d_m.episode <= 800].uav_episode_reward.mean())
    warm_w = float(d_w[d_w.episode <= 800].uav_episode_reward.mean())
    print("\n--- M0 compliance ---")
    m0 = True
    print(f"alpha: warm={m['a_warm']:.3f} peak={m['a_peak']:.3f} last={m['a_last']:.3f} | "
          f"w042: {w['a_warm']:.3f}/{w['a_peak']:.3f}/{w['a_last']:.3f}")
    print(f"eff_n p05/p50/p95: {m['eff_lo']:.4f}/{m['eff_med']:.4f}/{m['eff_hi']:.4f} "
          f"(w042 {w['eff_med']:.4f})")
    print(f"top-1 all-distinct share: {m['top1_distinct']:.3f} over {m['nrec']} rounds; "
          f"llm_calls={m['calls']}")
    print(f"warm reward mean: mutex={warm_m:.3f} w042={warm_w:.3f} diff={warm_m - warm_w:+.3f}")
    print("\n--- M1-M5 ---")
    print(f"M1 last200  {m['last200']:.2f} >= {M1_LAST200}: {'PASS' if m['last200'] >= M1_LAST200 else 'FAIL'}")
    print(f"M2 trough   {m['trough']:.2f} >= {M2_TROUGH}: {'PASS' if m['trough'] >= M2_TROUGH else 'FAIL'}")
    print(f"M3 neg wins {m['neg']} < {M3_NEG}: {'PASS' if m['neg'] < M3_NEG else 'FAIL'}")
    print(f"M4 fly_J    {m['fly']:.0f} <= {M4_FLY:.0f}: {'PASS' if m['fly'] <= M4_FLY else 'FAIL'}")
    print(f"M5 to169    {m['to169']} <= {M5_TO169}: {'PASS' if 0 < m['to169'] <= M5_TO169 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

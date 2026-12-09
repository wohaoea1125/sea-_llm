"""Regression test for the optional alpha_prior annealing.

Two things must hold:

1. Default behaviour is untouched.  When `alpha_prior_end` is absent (or None),
   `_on_episode_start` must leave `agent.alpha_prior` exactly where it was, so
   every historical arm stays bit-identical.
2. When `alpha_prior_end` is set, the weight moves linearly from
   `alpha_prior` to `alpha_prior_end` over `alpha_prior_decay_episodes`,
   reaching the target and then clamping.

Run:  python scripts/test_alpha_anneal.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_mappo_sea_noLLM import Runner_MAPPO_UAV  # noqa: E402


def make_runner(alpha=0.3, end=None, decay=0, max_eps=10):
    args = SimpleNamespace(
        alpha_prior=alpha,
        alpha_prior_end=end,
        alpha_prior_decay_episodes=decay,
        max_train_episodes=max_eps,
        entropy_anneal_episodes=0,       # keep the entropy branch inert
        entropy_coef=0.01,
    )
    agent = SimpleNamespace(alpha_prior=alpha, beta_kl_start=0.3, beta_kl=0.3)
    return SimpleNamespace(args=args, agent=agent)


def step(r, episode):
    # beta_kl annealing runs first in the real hook; it only touches beta_kl.
    Runner_MAPPO_UAV._on_episode_start(r, episode)
    return r.agent.alpha_prior


def main():
    # ---- 1. legacy path: no annealing target -> constant ----
    r = make_runner(alpha=0.3, end=None)
    seen = [step(r, ep) for ep in range(1, 11)]
    assert all(abs(v - 0.3) < 1e-12 for v in seen), seen
    print("[ok] no alpha_prior_end  -> constant 0.3:", [round(v, 4) for v in seen])

    # ---- 1b. explicit 0 alpha stays 0 (no prior at all) ----
    r = make_runner(alpha=0.0, end=0.0, decay=4)
    seen = [step(r, ep) for ep in range(1, 6)]
    assert all(abs(v) < 1e-12 for v in seen), seen
    print("[ok] alpha=0 with end=0    -> stays 0:", seen)

    # ---- 2. annealed path ----
    r = make_runner(alpha=0.3, end=0.0, decay=4)
    seen = [step(r, ep) for ep in range(1, 8)]
    expect = [0.3, 0.3 * (1 - 1 / 4), 0.3 * (1 - 2 / 4), 0.3 * (1 - 3 / 4), 0.0, 0.0, 0.0]
    for got, exp in zip(seen, expect):
        assert abs(got - exp) < 1e-9, (seen, expect)
    print("[ok] decay=4 to 0.0        ->", [round(v, 4) for v in seen])

    # ---- 3. decay longer than the run: never reaches the target ----
    r = make_runner(alpha=0.5, end=0.1, decay=1000)
    seen = [step(r, ep) for ep in range(1, 5)]
    assert seen[0] == 0.5 and all(a > b for a, b in zip(seen, seen[1:])), seen
    print("[ok] decay=1000, 4 eps     ->", [round(v, 4) for v in seen])

    # ---- 4. negative end means "no annealing" (sentinel) ----
    r = make_runner(alpha=0.3, end=-1.0)
    seen = [step(r, ep) for ep in range(1, 4)]
    assert all(abs(v - 0.3) < 1e-12 for v in seen), seen
    print("[ok] end=-1 sentinel       -> constant 0.3:", [round(v, 4) for v in seen])

    print("\nALL_OK")


if __name__ == "__main__":
    main()

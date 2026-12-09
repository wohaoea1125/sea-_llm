"""Regression test for the optional alpha_prior annealing (and the entropy split).

What must hold:

1. Default behaviour untouched: when `alpha_prior_end` is absent (or negative),
   the hook leaves `agent.alpha_prior` exactly where it was, so every historical
   arm stays bit-identical.
2. When `alpha_prior_end` is set, the weight moves linearly from `alpha_prior` to
   `alpha_prior_end` over `alpha_prior_decay_episodes`, reaches the target and
   clamps there.
3. The LLM runner's overridden `_on_episode_start` must actually DRIVE that decay.
   Section 26 of the experiment log documents the bug where it did not (v46 ran
   alpha = 0.3 for all 288 episodes although the config asked for 0.3 -> 0).
4. The LLM runner must keep the entropy anneal INERT on purpose (every arm from
   v41 to v48 ran without it; enabling it silently would break comparability).

Run:  python scripts/test_alpha_anneal.py
"""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_mappo_sea_noLLM import Runner_MAPPO_UAV  # noqa: E402
from mappo_train_v17_LLM import Runner_MAPPO_UAV_LLM  # noqa: E402


class FakeEnv:
    def __init__(self):
        self.episode = 0

    def set_current_episode(self, episode):
        self.episode = episode


def make_runner(alpha=0.3, end=None, decay=0, max_eps=10, ent_anneal=0,
                ent_start=0.01, ent_end=0.002):
    args = SimpleNamespace(
        alpha_prior=alpha,
        alpha_prior_end=end,
        alpha_prior_decay_episodes=decay,
        max_train_episodes=max_eps,
        entropy_anneal_episodes=ent_anneal,
        entropy_coef=ent_start,
        entropy_coef_disc=ent_start,
        entropy_coef_end_disc=ent_end,
        entropy_coef_cont=ent_start,
        entropy_coef_end_cont=ent_end,
        llm_warmup_episodes=0,
        jammer_use_prior_behavior=False,
    )
    agent = SimpleNamespace(alpha_prior=alpha, beta_kl_start=0.3, beta_kl=0.3,
                            ent_disc_coef=ent_start, ent_cont_coef=ent_start)
    r = SimpleNamespace(args=args, agent=agent, env=FakeEnv())
    # Bind the two annealing helpers so the hook can resolve them on this fake.
    r._anneal_alpha_prior = types.MethodType(Runner_MAPPO_UAV._anneal_alpha_prior, r)
    r._anneal_entropy = types.MethodType(Runner_MAPPO_UAV._anneal_entropy, r)
    return r


def step_base(r, episode):
    Runner_MAPPO_UAV._on_episode_start(r, episode)
    return r.agent.alpha_prior


def step_llm(r, episode):
    # _log_llm_health writes CSVs; it is irrelevant here.
    r._log_llm_health = lambda ep: None
    Runner_MAPPO_UAV_LLM._on_episode_start(r, episode)
    return r.agent.alpha_prior


def main():
    # ---- 1. legacy path: no annealing target -> constant ----
    r = make_runner(alpha=0.3, end=None)
    seen = [step_base(r, ep) for ep in range(1, 11)]
    assert all(abs(v - 0.3) < 1e-12 for v in seen), seen
    print("[ok] no alpha_prior_end   -> constant 0.3:", [round(v, 4) for v in seen])

    # ---- 1b. explicit 0 alpha stays 0 (no prior at all) ----
    r = make_runner(alpha=0.0, end=0.0, decay=4)
    seen = [step_base(r, ep) for ep in range(1, 6)]
    assert all(abs(v) < 1e-12 for v in seen), seen
    print("[ok] alpha=0 with end=0   -> stays 0:", seen)

    # ---- 2. annealed path (base hook) ----
    r = make_runner(alpha=0.3, end=0.0, decay=4)
    seen = [step_base(r, ep) for ep in range(1, 8)]
    expect = [0.3, 0.3 * (1 - 1 / 4), 0.3 * (1 - 2 / 4), 0.3 * (1 - 3 / 4), 0.0, 0.0, 0.0]
    for got, exp in zip(seen, expect):
        assert abs(got - exp) < 1e-9, (seen, expect)
    print("[ok] decay=4 to 0.0       ->", [round(v, 4) for v in seen])

    # ---- 3. decay longer than the run: never reaches the target ----
    r = make_runner(alpha=0.5, end=0.1, decay=1000)
    seen = [step_base(r, ep) for ep in range(1, 5)]
    assert seen[0] == 0.5 and all(a > b for a, b in zip(seen, seen[1:])), seen
    print("[ok] decay=1000, 4 eps    ->", [round(v, 4) for v in seen])

    # ---- 4. negative end means "no annealing" (sentinel) ----
    r = make_runner(alpha=0.3, end=-1.0)
    seen = [step_base(r, ep) for ep in range(1, 4)]
    assert all(abs(v - 0.3) < 1e-12 for v in seen), seen
    print("[ok] end=-1 sentinel      -> constant 0.3:", [round(v, 4) for v in seen])

    # ---- 5. THE BUG (section 26): the LLM hook must drive the same decay ----
    r = make_runner(alpha=0.3, end=0.0, decay=4)
    seen = [step_llm(r, ep) for ep in range(1, 8)]
    expect = [0.3, 0.3 * (1 - 1 / 4), 0.3 * (1 - 2 / 4), 0.3 * (1 - 3 / 4), 0.0, 0.0, 0.0]
    for got, exp in zip(seen, expect):
        assert abs(got - exp) < 1e-9, (seen, expect)
    print("[ok] LLM hook decay=4     ->", [round(v, 4) for v in seen])

    # ---- 6. LLM hook keeps the entropy anneal inert (deliberate) ----
    r = make_runner(alpha=0.3, end=0.0, decay=4, ent_anneal=1000)
    step_llm(r, 1)
    step_llm(r, 100)
    assert abs(r.agent.ent_disc_coef - 0.01) < 1e-12, r.agent.ent_disc_coef
    print("[ok] LLM hook keeps ent anneal inert:", r.agent.ent_disc_coef)

    # ---- 7. base hook DOES anneal entropy (proves the split is wired) ----
    r = make_runner(alpha=0.3, ent_anneal=100)
    step_base(r, 51)   # (51-1)/100 = 0.5 -> 0.01 + 0.5*(0.002-0.01) = 0.006
    assert abs(r.agent.ent_disc_coef - 0.006) < 1e-9, r.agent.ent_disc_coef
    print("[ok] base hook ent anneal ->", round(r.agent.ent_disc_coef, 6))

    # ---- 8. opt-in: --entropy_anneal_apply turns it on inside the LLM runner ----
    r = make_runner(alpha=0.0, ent_anneal=100)
    r.args.entropy_anneal_apply = True
    r._log_llm_health = lambda ep: None
    Runner_MAPPO_UAV_LLM._on_episode_start(r, 51)
    assert abs(r.agent.ent_disc_coef - 0.006) < 1e-9, r.agent.ent_disc_coef
    print("[ok] LLM hook opt-in ent  ->", round(r.agent.ent_disc_coef, 6))

    print("\nALL_OK")


if __name__ == "__main__":
    main()

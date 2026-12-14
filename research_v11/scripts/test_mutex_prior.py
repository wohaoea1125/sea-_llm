"""Unit checks for the distance-based prior de-confliction (--prior_mutex_dist).

The property that matters: only POSITIONS may change.  If the multiset of
probabilities per UAV is preserved, the prior's width (eff_n) is identical
before and after, so a mutex arm differs from its control in ordering alone.

Run: /d/anaconda/python.exe scripts/test_mutex_prior.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_LLM import MultiUAVEnv  # noqa: E402


class _Stub:
    """Minimal stand-in: the method only needs these five attributes."""

    _apply_mutex_by_distance = MultiUAVEnv._apply_mutex_by_distance

    def __init__(self, n_agents=4, m=8, pos=None, ue=None, priors=None,
                 ready=True):
        self.possible_agents = [f"uav_{i}" for i in range(n_agents)]
        self.M = m
        self._llm_ready = ready
        self.llm_priors = priors if priors is not None else {}
        self.uav_positions = (np.asarray(pos, dtype=float) if pos is not None
                              else np.zeros((n_agents, 3)))
        self.loc_ue_list = (np.asarray(ue, dtype=float) if ue is not None
                            else np.zeros((m, 3)))


def _fail(msg):
    print(f"  FAIL  {msg}")
    return 1


def _ok(msg):
    print(f"  ok    {msg}")
    return 0


def main():
    fails = 0
    rng = np.random.RandomState(0)

    # ------------------------------------------------------------------ 1
    # Disabled / not ready -> priors must be untouched, object identities kept.
    st = _Stub(ready=False, priors={f"uav_{i}": np.full(8, 1 / 8) for i in range(4)})
    before = {k: v.copy() for k, v in st.llm_priors.items()}
    st._apply_mutex_by_distance()
    same = all(np.array_equal(st.llm_priors[k], before[k]) for k in before)
    fails += _ok("not-ready guard leaves priors untouched") if same else _fail(
        "not-ready guard still mutated priors")

    # ------------------------------------------------------------------ 2
    # Canonical case: all four UAVs sit next to the same user (0), so their
    # argmax collide.  Nearest-UAV ownership gives user 0 to uav_0; the other
    # three must be moved onto the best user they own.
    pos = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    ue = [[0.0, 0.0, 0.0],      # 0 -> uav_0
          [1.0, 0.0, 0.0],      # 1 -> uav_2
          [2.0, 0.0, 0.0],      # 2 -> uav_3
          [0.05, 0.0, 0.0],     # 3 -> uav_0 (tie broken by index)
          [1.2, 0.0, 0.0],      # 4 -> uav_2
          [5.0, 0.0, 0.0],      # 5 -> uav_3
          [9.0, 0.0, 0.0],      # 6 -> uav_3
          [5.1, 0.0, 0.0]]      # 7 -> uav_3
    priors = {}
    for i in range(4):
        p = np.full(8, 1 / 8)
        p[0] = 0.60                       # everybody wants user 0
        p[(i + 2) % 8] = 0.20             # plus one arbitrary second choice
        raise_ = 1.0 - p.sum()
        p[(i + 5) % 8] += raise_
        priors[f"uav_{i}"] = (p / p.sum()).astype(np.float32)
    st = _Stub(pos=pos, ue=ue, priors=priors)
    before = {k: v.copy() for k, v in st.llm_priors.items()}
    st._apply_mutex_by_distance()
    tops = [int(np.argmax(st.llm_priors[f"uav_{i}"])) for i in range(4)]
    if len(set(tops)) == 4:
        fails += _ok(f"colliding argmax broken up: tops={tops}")
    else:
        fails += _fail(f"argmax still colliding: tops={tops}")

    # Multiset preserved -> width unchanged.
    kept = True
    for k in before:
        a = np.sort(before[k].astype(np.float64))
        b = np.sort(st.llm_priors[k].astype(np.float64))
        if not np.allclose(a, b, atol=1e-7):
            kept = False
    fails += _ok("probability multiset preserved (identical eff_n)") if kept else _fail(
        "probabilities were rescaled, not permuted")

    # Each UAV's new top-1 must be distinct, and every UAV must end up owning
    # something different from its neighbours.
    distinct = len(set(tops)) == 4
    fails += _ok("all four top-1 are distinct") if distinct else _fail(
        f"top-1 still collide: {tops}")

    # Sum still 1.
    sums_ok = all(abs(float(np.sum(st.llm_priors[k])) - 1.0) < 1e-6 for k in before)
    fails += _ok("rows still sum to 1") if sums_ok else _fail("rows no longer sum to 1")

    # ------------------------------------------------------------------ 3
    # Idempotent: running twice must not change anything further.
    snap = {k: v.copy() for k, v in st.llm_priors.items()}
    st._apply_mutex_by_distance()
    idem = all(np.array_equal(st.llm_priors[k], snap[k]) for k in snap)
    fails += _ok("second application is a no-op") if idem else _fail(
        "not idempotent")

    # ------------------------------------------------------------------ 4
    # No collision to begin with -> nothing moves at all.
    pos2 = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    ue2 = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    pri = {"uav_0": np.array([0.7, 0.3], dtype=np.float32),
           "uav_1": np.array([0.2, 0.8], dtype=np.float32)}
    st2 = _Stub(n_agents=2, m=2, pos=pos2, ue=ue2, priors=pri)
    ref = {k: v.copy() for k, v in st2.llm_priors.items()}
    st2._apply_mutex_by_distance()
    untouched = all(np.array_equal(st2.llm_priors[k], ref[k]) for k in ref)
    fails += _ok("already-disjoint argmax is left alone") if untouched else _fail(
        "moved a prior that was already disjoint")

    # ------------------------------------------------------------------ 5
    # An agent that owns nothing must be skipped, not crash.
    st3 = _Stub(n_agents=2, m=2, pos=[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
                ue=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
                priors={"uav_0": np.array([0.5, 0.5], np.float32),
                        "uav_1": np.array([0.9, 0.1], np.float32)})
    try:
        st3._apply_mutex_by_distance()
        fails += _ok("agent owning no user is skipped without error")
    except Exception as exc:
        fails += _fail(f"raised on ownership-free agent: {exc}")

    # ------------------------------------------------------------------ 6
    # Randomised fuzz: never rescale, never produce a non-distribution.
    bad = 0
    for trial in range(200):
        n = rng.randint(2, 5)
        m = rng.randint(n, 13)   # m < n makes a distinct assignment impossible
        posr = rng.rand(n, 3) * 10
        uer = rng.rand(m, 3) * 10
        pr = {}
        for i in range(n):
            v = rng.rand(m).astype(np.float32)
            pr[f"uav_{i}"] = v / v.sum()
        stf = _Stub(n_agents=n, m=m, pos=posr, ue=uer, priors=pr)
        ref = {k: np.sort(v.astype(np.float64)) for k, v in pr.items()}
        stf._apply_mutex_by_distance()
        for k, sorted_ref in ref.items():
            got = np.sort(stf.llm_priors[k].astype(np.float64))
            if not np.allclose(got, sorted_ref, atol=1e-6):
                bad += 1
            if abs(float(np.sum(stf.llm_priors[k])) - 1.0) > 1e-5:
                bad += 1
        # argmax must be pairwise distinct -- that is the whole point.
        tops_f = [int(np.argmax(stf.llm_priors[f"uav_{i}"])) for i in range(n)]
        if len(set(tops_f)) != n:
            bad += 1
    fails += _ok("200 randomised rounds: multiset kept, top-1 always distinct") if bad == 0 \
        else _fail(f"{bad} fuzz violation(s)")

    print()
    if fails:
        print(f"{fails} CHECK(S) FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

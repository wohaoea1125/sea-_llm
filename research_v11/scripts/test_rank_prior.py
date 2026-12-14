"""Unit check for MultiUAVEnv._rank_shaped_prior (no env, no training)."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sea_env_LLM import MultiUAVEnv  # noqa: E402


def make(top1: float, topk: int):
    o = types.SimpleNamespace(prior_rank_top1=top1, prior_rank_topk=topk)
    return types.MethodType(MultiUAVEnv._rank_shaped_prior, o)


def stats(p: np.ndarray):
    nz = p[p > 0]
    h = float(-(nz * np.log(nz)).sum())
    return dict(sum=float(p.sum()), top1=float(p.max()), nz=int((p > 0).sum()),
                eff_n=float(np.exp(h)))


def main() -> int:
    rng = np.random.default_rng(0)
    # v55-like row: only 3 users named, one dominant
    sparse = np.zeros(25)
    sparse[[3, 11, 19]] = [0.67, 0.22, 0.11]
    # k1-like row: every user named
    dense = np.full(25, 0.01)
    dense[[3, 11, 19, 7, 21]] = [0.55, 0.20, 0.10, 0.06, 0.04]
    dense = dense / dense.sum()

    # 1) disabled -> bit-identical passthrough
    p0 = make(0.0, 5)(sparse.copy())
    assert np.array_equal(p0, sparse), "disabled path must be bit-identical"
    print("1) disabled: bit-identical  OK")

    # 2) sparse input: k is capped at the number of named users, tail is FLAT
    #    (no index-based bonus for the zeroed users)
    p1 = make(0.45, 5)(sparse.copy())
    s1 = stats(p1)
    print("2) sparse (3 named), top1=0.45 k=5 ->", {k: round(v, 4) for k, v in s1.items()})
    assert abs(s1["sum"] - 1.0) < 1e-6
    assert abs(s1["top1"] - 0.45) < 1e-6
    assert s1["nz"] == 25
    assert list(np.argsort(-p1, kind="stable")[:3]) == [3, 11, 19], "ranking lost"
    tail = np.delete(p1, [3, 11, 19])
    assert np.allclose(tail, tail[0], atol=1e-9), "tail must be flat, not index-biased"
    print("   tail flat at", round(float(tail[0]), 6), " (22 equal values)")

    # 3) dense input: k=5 applies, width lands where the docstring says
    p2 = make(0.45, 5)(dense.copy())
    s2 = stats(p2)
    print("3) dense (25 named), top1=0.45 k=5 ->", {k: round(v, 4) for k, v in s2.items()})
    assert abs(s2["sum"] - 1.0) < 1e-6
    assert abs(s2["top1"] - 0.45) < 1e-6
    assert s2["nz"] == 25
    assert 6.5 < s2["eff_n"] < 8.5, s2["eff_n"]

    # 4) top1 too large for k -> head rescaled, still a valid distribution
    p3 = make(0.95, 5)(dense.copy())
    s3 = stats(p3)
    print("4) top1=0.95 k=5 ->", {k: round(v, 4) for k, v in s3.items()})
    assert abs(s3["sum"] - 1.0) < 1e-6 and s3["nz"] == 25

    # 5) monotone in top1 (dense)
    effs = [stats(make(t, 5)(dense.copy()))["eff_n"] for t in (0.25, 0.35, 0.45, 0.55)]
    print("5) eff_n vs top1 (0.25/0.35/0.45/0.55):", [round(e, 2) for e in effs])
    assert effs == sorted(effs, reverse=True), "wider top1 must mean smaller eff_n"

    # 6) all-zero row is left untouched (the caller falls back to uniform)
    z = np.zeros(25)
    assert np.array_equal(make(0.45, 5)(z.copy()), z)
    print("6) all-zero input: untouched  OK")

    # 7) m=1 edge case must not crash
    one = make(0.45, 5)(np.array([1.0]))
    assert abs(float(one.sum()) - 1.0) < 1e-9
    print("7) m=1 edge case: OK")

    # 8) random rows: valid distribution, ranking preserved
    for _ in range(200):
        r = rng.random(25)
        r[r < 0.7] = 0.0
        q = make(float(rng.uniform(0.2, 0.8)), int(rng.integers(1, 8)))(r.copy())
        assert abs(float(q.sum()) - 1.0) < 1e-6, q.sum()
        assert (q >= 0).all()
        if r.max() > 0:
            assert int(np.argmax(q)) == int(np.argmax(r))
    print("8) 200 random rows: valid + ranking preserved  OK")
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

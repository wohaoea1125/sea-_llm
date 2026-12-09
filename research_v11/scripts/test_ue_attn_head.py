"""Unit test for the permutation-invariant UE scoring head.

Checks three things, in order of importance:
  1. With the flag off, state_dict keys are exactly the legacy ones (so every
     existing checkpoint still loads with strict=True and old runs stay
     bit-identical).
  2. With the flag on, forward() returns a valid 25-way distribution.
  3. Permuting the user slots in the observation permutes the output
     distribution identically -- that is the whole point of the head: "serve the
     largest backlog" must be expressible regardless of which slot holds which UE.

Usage: python scripts/test_ue_attn_head.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import train_mappo_sea_noLLM as base  # noqa: E402

N, M = 4, 25
OBS_DIM = 3 * N + 2 * M + M + M + 2 + 2 + 1 + N   # 121


def make_args(head: bool):
    return SimpleNamespace(
        num_users=M, num_uavs=N, hidden_sizes=[256, 256], action_dim=5,
        obs_dim=OBS_DIM, actor_obs_dim=OBS_DIM + M, ue_attn_head=head,
    )


def sample_obs(batch=3, seed=0):
    rng = np.random.default_rng(seed)
    o = np.zeros((batch, OBS_DIM), dtype=np.float32)
    for b in range(batch):
        o[b, :2 * N] = rng.uniform(0, 1, 2 * N)                    # uav xy
        o[b, 2 * N:3 * N] = rng.uniform(0.1, 1.0, N)               # battery
        o[b, 3 * N:3 * N + 2 * M] = rng.uniform(0, 1, 2 * M)       # ue xy
        o[b, 3 * N + 2 * M:3 * N + 3 * M] = rng.uniform(0, 1, M)   # backlog
        o[b, 3 * N + 3 * M:3 * N + 4 * M] = (rng.random(M) < 0.2)  # blocked
        o[b, OBS_DIM - N + (b % N)] = 1.0                          # agent one-hot
    mask = np.ones((batch, M), dtype=np.float32)
    return torch.tensor(np.concatenate([o, mask], axis=1))


def main() -> int:
    ok = True

    # ---- 1. legacy state_dict ----
    legacy = set(base.Actor(make_args(False)).state_dict().keys())
    has_attn = any(k.startswith(("ue_enc", "ue_ctx")) for k in legacy)
    print("[1] head OFF -> state_dict entries: %d, contains ue_*: %s"
          % (len(legacy), has_attn))
    if has_attn:
        print("    FAIL: flag off must not add parameters")
        ok = False

    # ---- 2. forward shape ----
    x = sample_obs()
    a_off = base.Actor(make_args(False)).eval()
    a_on = base.Actor(make_args(True)).eval()
    with torch.no_grad():
        up_off, am_off, sd_off = a_off(x)
        up_on, am_on, sd_on = a_on(x)
    print("[2] off: up%s am%s | on: up%s am%s"
          % (tuple(up_off.shape), tuple(am_off.shape), tuple(up_on.shape), tuple(am_on.shape)))
    if up_on.shape != (x.shape[0], M) or abs(float(up_on.sum(-1).mean()) - 1.0) > 1e-5:
        print("    FAIL: attention head did not return a normalised 25-way distribution")
        ok = False

    # ---- 3. permutation invariance ----
    # Move user perm[j] into slot j, in every per-user block of the observation.
    perm = torch.arange(M - 1, -1, -1)          # reverse is enough and deterministic
    xp = x.clone()
    xp[:, 3 * N:3 * N + 2 * M] = x[:, 3 * N:3 * N + 2 * M].reshape(-1, M, 2)[:, perm].reshape(-1, 2 * M)
    xp[:, 3 * N + 2 * M:3 * N + 3 * M] = x[:, 3 * N + 2 * M:3 * N + 3 * M][:, perm]
    xp[:, 3 * N + 3 * M:3 * N + 4 * M] = x[:, 3 * N + 3 * M:3 * N + 4 * M][:, perm]
    xp[:, OBS_DIM:] = x[:, OBS_DIM:][:, perm]   # the de-dup mask moves with the slots

    with torch.no_grad():
        up_on_p, _, _ = a_on(xp)
        up_off_p, _, _ = a_off(xp)

    def perm_err(u, up):
        """u[j] should equal up[perm[j]]: compare after undoing the permutation."""
        return float((u[:, perm] - up).abs().max())

    err_on = perm_err(up_on_p, up_on)
    err_off = perm_err(up_off_p, up_off)
    print("[3] permutation residual  attention: %.3e   dense head: %.3e" % (err_on, err_off))
    if err_on > 1e-5:
        print("    FAIL: attention head is not permutation invariant")
        ok = False
    print("    (the dense head reads slot positions instead, so it is expected to differ;")
    print("     part [5] checks whether that actually costs it anything)")

    # ---- 5. can EITHER head fit "argmax backlog" from labels? ----
    # This is the honest control for the architecture question: if the dense head
    # learns the ranking too, then representational capacity is not the reason the
    # actor stalls at the random-policy sojourn, and the bottleneck is the reward
    # signal / credit assignment instead.
    rng = np.random.default_rng(0)
    B = 4096
    raw = np.zeros((B, OBS_DIM), dtype=np.float32)
    raw[:, :2 * N] = rng.uniform(0, 1, (B, 2 * N))
    raw[:, 2 * N:3 * N] = 1.0
    raw[:, 3 * N:3 * N + 2 * M] = rng.uniform(0, 1, (B, 2 * M))
    q = rng.uniform(0, 1, (B, M))
    raw[:, 3 * N + 2 * M:3 * N + 3 * M] = q
    raw[:, OBS_DIM - N + 1] = 1.0
    xb = torch.tensor(np.concatenate([raw, np.ones((B, M), np.float32)], axis=1))
    yb = torch.tensor(q.argmax(axis=1), dtype=torch.long)
    print("[5] supervised fit of 'serve the largest backlog' (100 / 300 steps):")
    for head, tag in ((False, "dense"), (True, "attention")):
        torch.manual_seed(0)
        net = base.Actor(make_args(head))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        acc = {}
        for step in range(301):
            up, _, _ = net(xb)
            loss = torch.nn.functional.nll_loss(torch.log(up + 1e-12), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (100, 300):
                with torch.no_grad():
                    acc[step] = float((up.argmax(1) == yb).float().mean())
        print("    %-9s acc@100 = %.3f   acc@300 = %.3f" % (tag, acc[100], acc[300]))

    # ---- 4. gradient reaches the encoder ----
    a_on.zero_grad()
    up, _, _ = a_on(x)
    loss = -torch.log(up.gather(1, torch.zeros(x.shape[0], 1, dtype=torch.long)).squeeze(-1)).mean()
    loss.backward()
    g = float(a_on.ue_enc[0].weight.grad.abs().sum())
    print("[4] |grad| on ue_enc[0] = %.4e" % g)
    if g <= 0.0:
        print("    FAIL: no gradient reaches the scoring head")
        ok = False

    print()
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

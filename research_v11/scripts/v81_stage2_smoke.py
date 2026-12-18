import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch
import v81_stage2_teacher_audit as S
import eval_v80_2026_12_17 as E
import teacher_filter as TF

t0 = time.time()
runner = E.S.build_runner("A_s0", 100, seed=98000)
env = runner.env
M = int(env.M)
torch.manual_seed((93001 * 1000003 + 17) % (2 ** 31 - 1))
obs, _ = env.reset(seed=93001)
agents = env.agents.copy()
js = env.get_jammer_state(); jm = env.get_jammer_macro_plan()
_, _, ja = runner._build_jammer_action("ddqn", js, jm)
env.set_jammer_exec_action(ja)
a_g, u_g, m_g = S._greedy_action(runner.agent.actor, obs, agents, M)
env_state = env._build_llm_env_state()
snap = TF.snapshot_env(env)
meta = {"state_idx": 0, "arm": "A", "train_seed": 0, "ckpt_ep": 100,
        "stage": "early", "scene_seed": 93001, "gate_step": 1, "scene_index": 0}
st, rows = S._evaluate_state(runner, snap, obs, agents, env_state, meta)
print("smoke ok", len(rows), "sec", round(time.time() - t0, 2))
print({k: rows[0][k] for k in ["teacher", "gate_orig", "orig_delta_gate",
                               "deploy_delta_greedy_mean", "deploy_greedy_positive_rate",
                               "h20_deploy_delta_greedy"]})
print("state keys", len(st), "obs_hash", st["obs_hash"])
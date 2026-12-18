# v81 第一阶段：教师门控与反事实实现代码审计

审计对象：`research_v11/src/teacher_filter.py`、`src/mappo_train_v17_LLM.py`、`src/train_mappo_sea_noLLM.py`、`src/sea_env_noLLM.py`、`scripts/run_v79_long.py`。

## 1. 教师动作与学生实际采样动作，还是与当前贪心动作比较？

**结论：与训练当时学生实际 on-policy 采样动作比较，不是与贪心动作比较。**

- `train_mappo_sea_noLLM.py:1190-1195`：每个训练步调用 `agent.choose_action(..., evaluate=(uav_evaluate and ...))`。正常训练时 `uav_evaluate=False`，因此 UE 头用 `Categorical(masked_probs).sample()`，连续头用 `Normal(am, astd).sample()`（`train_mappo_sea_noLLM.py:404-418`）。
- 该采样得到的 `a_dict` 随后传入 `_sel_on_step`（`train_mappo_sea_noLLM.py:1201-1203`），`_sel_on_step` 再传给 `TeamTeacherGate.evaluate`（`mappo_train_v17_LLM.py:942-943`）。
- `teacher_filter.py:222-227` 从 `a_dict[aid][0]` 解码学生 UID；`first_student` 直接复制 `a_dict`（`teacher_filter.py:252`）。因此训练门控的 `Delta_G` 是“教师替换 UE 后的首个联合动作”相对“学生实际采样联合动作”的差异。

## 2. 反事实 rollout 后续动作采用随机采样还是贪心确定性？

**结论：后续 h>=1 步两条分支共用同一个学生策略，且是随机采样（on-policy student sampling）；不是确定性贪心。**

- `mappo_train_v17_LLM.py:929-934` 定义 `_choose` 并固定传入 `evaluate=False`：
  `agent.choose_action(obs, agents_now, prior_n_dict=None, evaluate=False, ...)`。
- `train_mappo_sea_noLLM.py:405,413` 在 `evaluate=False` 时分别 `ue_dist.sample()` 与 `cd.sample()`。
- 因此训练门控衡量的是“在随机采样续演下的期望/单条随机轨迹回报差”，而部署主判据是 greedy（UE argmax + continuous deterministic）；这是训练-部署目标不一致的核心来源之一。
- 冻结 DDQN jammer 在两条分支使用同一 `jammer_fn`（`mappo_train_v17_LLM.py:935-941`），其策略本身是 argmax 确定性选择。

## 3. 替换 UE UID 后连续动作是否具有条件依赖？是否存在教师 UID 与连续动作不一致？

**结论：网络结构上 UE 头与连续头是同一 obs 并行的独立输出头，连续头不显式以 sampled UID 为条件；但执行时首步教师分支只替换 `action[0]`（UID），保留学生采样得到的 `action[1:5]`（throttle/direction/offload/k），因此存在动作组合语义不一致和次优风险。**

- `train_mappo_sea_noLLM.py:394-418`：`actor(obs_in)` 一次输出 `up, am, astd`；UE 头采样与连续头采样互不条件化。
- `sea_env_noLLM.py:2242-2263`：环境执行时 `act[0]` 决定 UID，`act[1]` 为速度比例，`act[2]` 为方向，`act[3]` 为 offload ratio，`act[4]` 为 semantic `k`。这些量共同决定该 UAV 对所选 UID 的飞行/卸载/语义执行效果。
- `teacher_filter.py:251-257`：`first_teacher` 复制学生采样动作 `a_dict` 的全部 5 维，只将第 0 维替换为教师 UID。因此教师 UID 对应的是“学生为另一个 UID 采样出的连续动作”，而不是教师策略在该 UID 下的确定性部署连续动作。
- `teacher_filter.py:61-88` 的 `teacher_joint_uids` 只生成 UE UID 序列和合法掩码；one-hot BC 也只监督 UE 头（`mappo_train_v17_LLM.py:250-321`），没有教师连续动作目标。

## 4. 两条反事实是否使用共同外生随机数？是否污染真实训练环境、RNG 和 PPO buffer？

**结论：使用共同外生随机数（CRN）；不污染真实训练环境、全局 RNG 或 PPO buffer（仅额外累加反事实模拟步数用于成本审计）。**

- `teacher_filter.py:259`：`snap = snapshot_env(env)` 深拷贝当前训练环境；`_run_branch` 内再次 `copy.deepcopy(snap)`（`teacher_filter.py:173`），live env 不被 step。
- `teacher_filter.py:262-277`：进入反事实前保存 `torch`/`numpy`/`python` RNG；学生分支和教师分支前都恢复同一 `saved` 状态（若传 `branch_seed` 则两次 `torch.manual_seed` 为同一 seed）；`finally` 恢复原 RNG。训练调用未传 `branch_seed`，因此两分支共享同一全局 RNG 流。
- 两个 `snap` 都从同一 live env 深拷贝而来，包含同一个 `env.rng` 状态；后续 env 随机性（UE 移动、新任务、信道等）一致。
- continuation `choose_fn` 用全局 `torch` 采样，因两分支 RNG 同步，实现 common random numbers。
- live env 在反事实之后才执行真实 `env.step(a_dict)`（`train_mappo_sea_noLLM.py:1205`）；PPO buffer 存入的是学生真实采样 `a_dict` 与 `lp_dict`，`sel_info` 只携带 `gate`/`teacher_uids`/`teacher_masks`（`mappo_train_v17_LLM.py:956-957`；`train_mappo_sea_noLLM.py:86-96,1213-1217`），教师动作不进入 PPO 动作/old log-prob。
- 唯一副作用是 `extra_sim_steps` 计数增加（`teacher_filter.py:291`），以及显式日志事件写入。

## 5. `teacher_action_agreement` 是逐 UAV 一致率还是联合动作一致率？与采样还是 argmax 比较？

**结论：是逐 UAV 的 UE UID 匹配比例（4 架 UAV 的平均），不是严格联合动作一致指示；比较对象是学生实际采样动作解码出的 UID，不是 argmax。**

- `teacher_filter.py:222-233`：`s_uids` 从 `a_dict`（采样动作）解码；`agreement = mean([a == b for a,b in zip(s_uids,t_uids)])`。取值可为 0、0.25、0.5、0.75、1；只有等于 1 才代表四架 UAV 的 UID 全部一致。
- `mappo_train_v17_LLM.py:988-990` 按 episode 内所有 gate 事件的 `agreement` 求算术平均，不按步数加权；`selective_diag` 中即该平均值。

## 6. v79 ep200 optimizer/RNG 重置与 v80 完整连续训练的区别

**结论：v79 是显式 weight-only warm start（仅恢复 actor/critic 权重，其余状态重置），v80 是从 ep1 开始的完整从零训练；二者不可等同为严格断点续训，不能把 v79 单 seed 收益直接归因于机制。**

- `scripts/run_v79_long.py:20-29,63-78`：v79 从 v77/v78 的 ep200 检查点加载；`warm_start_restore_optimizer=False`；fresh Adam；cosine scheduler 仅按 20 个 PPO update steps 前进到 ep200 的 LR 位置；`ret_std` 从各自源 run 的 ep200 日志最后一行恢复；所有 RNG 流从 seed=0 重启；rollout buffer 为空。
- `src/train_mappo_sea_noLLM.py:_load_warm_start_uav`：只严格加载 `actor` 与 `critic`；optimizer 只有在 ckpt 含完整状态且显式打开 `warm_start_restore_optimizer` 时才恢复（v79 未开启）。
- v80 `scripts/run_v80_multiseed.py:56-78`：`start_episode=1`、`warm_start_ckpt=""`、`warm_start_scheduler_steps=0`、`warm_start_ret_std=0.0`、`save_full_state=True`；A/FDecay 对应 seed 使用相同初始化和 RNG 协议，从 ep1 连续训练至 ep2000（T_max=2000 余弦调度全程一致）。
- 因此 v79 的 A 与 FDecay 分别从不同历史 checkpoint 出发且优化器/RNG 被重置，v80 才是配对初始化的从零重复；v80 结果未复现 v79 的单 seed 大幅收益，说明 warm-start 与种子差异均是重要混杂因素。

## 结构性发现摘要

1. 训练门控使用 on-policy 随机学生动作与随机续演；部署主判据是 greedy 确定性，目标不一致可同时影响门控筛选与知识蒸馏方向。
2. 教师首步只替换 UE UID，保留学生的连续动作，缺少“部署一致”的连续动作输出；后续续演也没有使用确定性部署策略。
3. 门控的 `Delta_G` 是单条共同随机数轨迹差异（非期望），高方差可能使接受/拒绝噪声较大。
4. `teacher_action_agreement` 实际是逐 UAV UID 匹配率，不能直接解释为联合动作一致率。
5. v79 与 v80 的训练起点/优化器/RNG 协议不同；v80 的从零多种子结果是当前唯一可用于算法稳定性推断的训练重复单位。
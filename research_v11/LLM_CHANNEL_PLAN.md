# LLM 注入通道改造方案（待决策）

> 背景：`LLM → UE 先验` 这条通道已被实测判定无效（见 `experiment_log.md` 第 16、22 节）：
> α = 0.1 时训练到 ep243，sojourn 从 7.91 **升到 8.39**（同期非 LLM 臂在降）。
> α 越大越差，且 α=0.3→0 的衰减版（v46）前 180 集同样恶化。
>
> 原因不是"调得不好"，而是**通道选错了维度**：LLM 的真实机理是宏观空间规划
> （距离 −20 %、LoS +5.5 pp、失败链路 12.3 %→8.0 %），它作用在**航向**上；
> 而 UE 选择维已经被注意力头学满（sojourn 3.81 ≈ 规则上界），LLM 再往里塞
> "最近/远端用户"的静态规则，就是纯干扰。

---

## 1. 现在的 LLM 输出与去向

`src/llm_joint_planner.py` 一次调用产出两个字段（`_build_prompt`，约第 420–490 行）：

| 字段 | 形状 | 去向 |
|---|---|---|
| `uav_priors` | 4 × 25 概率 | → `PPO_agent._mixed_probs`，与 actor 的 UE 分布混合（`alpha_prior`） |
| `jammer_plan` | 信道/角度/距离/功率 | → 干扰机动作（我们不开 `use_llm_jammer`，所以闲置） |

prompt 里明确写了 **"先验只表达 UE 选择偏好，逐时隙的连续动作（飞行、卸载、k）由 MAPPO 决定"**
（第 447–452 行），所以现在**没有任何通往航向的通道**。

## 2. 动作空间的真实语义（`src/sea_env_noLLM.py:2242-2266`）

```
act[0] → UE 索引（25 类 Categorical）
act[1] → tr → theta = tr * 2π          ← 航向！这就是该注入的维度
act[2] → dr → df = dr * v_max * t_fly  ← 步长（能耗项直接作用在这）
act[3] → offload ∈ [0.3, 0.85]
act[4] → k ∈ [4, 16]
```

`_get_flight_parameters(tr, dr)` 第 1044 行：`df = dr*speed*t_fly, theta = tr*2π`。
所以 `act[1]` 是**单位圆上的角度**，线性映射、无 tanh、量程 [-1, 1] ↔ [-2π, 2π]。

---

## 3. 两个候选方案

### 方案 A：LLM 输出每架 UAV 的推荐航向，做**奖励塑形**（推荐）

不改策略分布，只加一项奖励，PPO 完全自洽，风险最低。

改动清单：

| 文件 | 位置 | 改动 |
|---|---|---|
| `llm_joint_planner.py` | `_build_prompt` 的 `output_fields`（~431 行） | 加 `"uav_headings": {"uav_0": 弧度, ...}`，并在 `uav_method` 里说明"给出建议航向，朝哪个方位能覆盖更多高积压 UE" |
| `llm_joint_planner.py` | `_parse_json_from_text` / `plan()`（~536 行） | 解析 `uav_headings`，非法值退回上一轮或 0，并记录 `heading_valid` 标志 |
| `train_mappo_sea_noLLM.py` | 每 `llm_update_interval` 步拿到 plan 处 | 把 `headings` 写进 `self.env.llm_uav_headings`（一个 4 元素 list） |
| `sea_env_noLLM.py` | 奖励函数（~1832 行 `v4_reward` 汇总处） | 加 `v4_dir_term = W_LLM_DIR * cos(theta_actual - theta_target_i)`，`W_LLM_DIR` 默认 0 |
| `sea_env_noLLM.py` | `_REWARD_WEIGHT_NAMES`（~360 行） | 白名单加 `"W_LLM_DIR"` |

优点：不动策略分布 —— `choose_action` 与 `update` 不需要同步改，PPO ratio 保持 1；
可默认关闭，历史实验逐位不变；判据干净（`W_LLM_DIR=0` 就是无 LLM）。

缺点：`cos` 奖励的梯度弱（只在方向错时给负值），可能像 `W_V4_EFLIGHT=0.5` 那样
落入"半吊子"均衡 —— 需要用剂量扫描（0.05 / 0.1 / 0.2）而不是单一权重。

### 方案 B：把推荐航向混进 `act[1]` 的高斯分布

`choose_action` 与 `update` 都用 `Normal(am + α·bias, astd)`，仿照现有 `_mixed_probs` 的写法。

改动清单：与 A 的前三步相同，第四步换成在 `train_mappo_sea_noLLM.py:348-380`（采样）
与 `:470-478`（重算 log_prob）同时改 `am`；并且 **buffer 必须存每步的 `bias`**
（因为 `bias` 依赖当时的位置状态，不能在 update 时重建）。

优点：直接、意图明确。
缺点：要改 buffer（多存 1 个 `[T, N]` 张量）、两处均值必须逐位一致、`atanh` 恢复
`z` 时若 bias 不为 0 会把动作推出 tanh 饱和区 —— 风险明显高于 A。

---

## 4. 验证计划（无论选 A 还是 B）

1. **预检**：`preflight_llm.py` 必须先到 `PREFLIGHT_OK`，并**新增打印** `uav_headings`；
   若解析失败率 > 20 %，`_fallback_plan()` 会让整条臂静默退化成无 LLM —— 这是
   所有 LLM 实验最容易踩的坑（第 16 节记录过一次假 403 的惊吓）。
2. **回归测试**：`W_LLM_DIR=0`（A）或 `α_dir=0`（B）时，与改动前**逐位相同**
   （照 `test_eflight_term.py` 的写法：max diff = 0.0）。
3. **冒烟 30 集**：对比 `W_LLM_DIR=0 / 0.05 / 0.1` 的 sojourn 与飞行能耗，
   确认方向对（若 30 集就劣化，直接放弃，不浪费 1000 集）。
4. **正式臂**：1000 集 × 3 seed，与 v43/v45 同长度配对；判据
   `Δsoj ≤ +3 %` 且 `ΔJ/Mb ≤ −5 %`（即 LLM 提供真信息而非噪声）。
5. **诚实底线**：如果方向项只在"飞行能耗"上有效、在时延上无收益，那就照实报
   "LLM 提供的是能效先验"，不要包装成"加速收敛"。

---

## 5. 为什么不能靠继续调 `alpha_prior`

| 观测 | 数值 |
|---|---|
| α = 0（基线）ep401 | soj 5.91（训练采样） |
| α = 0.1 常数，ep243 | soj 8.39 且仍在升 |
| α = 0.3 常数，ep69 | soj 8.96 |
| α = 0.3→0 衰减，ep181 | soj 9.35 |

α 越小伤害越小（0.1 已接近持平），但 **α → 0 就等于没有 LLM**。
也就是说这条通道的"有效区间"不存在：要么无影响，要么有害。
所以必须换维度，不是换超参。

---

## 6. 一句提醒

如果最终 LLM 只在**能耗**上有增益而时延持平，主结论应写成
"LLM 先验把策略推向更省电的空间布局"，**不要**写成"LLM 让调度更好"——
后者的证据（`LoS +5.5 pp`、`距离 −20 %`）属于空间通道，而调度通道已经被
注意力头吃满了。

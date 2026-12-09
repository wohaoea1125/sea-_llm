# 开源代码对标审查（2026-12-09）

目的：回答两个问题 —— (1) 别人的无人机 MEC / 语义通信 RL 代码是怎么写的，我们能不能借；
(2) 我们的 DeepSC 语义表是不是用错了。

所有仓库已 `git clone` 到 `D:\LLM_MAPPO-main\_refs\`，结论都可以对着源码复核。

---

## 0. 一句话结论

**语义表的数值没抄错（和官方开源表逐点一致，插值误差 0.004）；错的是"读表的位置"——
我们把 20 dB 就封顶的表，用在了 24–37 dB 的链路上。** 后果是 χ 恒为 0.98、k 完全不起作用、
SSR 在 58% 的链路上恒等于 0。

真正需要向别人学的不是"环境怎么写"，而是**奖励怎么摆**：四个参考实现无一例外都是
"代价取负 + 对数压缩 + 显式缩放"，量级 O(1)；我们是"水平值相加"，量级 1.6 且各项贴顶。

---

## 1. 逐仓库阅读笔记

### 1.1 WCL 2022《Resource Allocation for Text Semantic Communications》
仓库 `_refs/sem_wcl`（MATLAB，官方，含 `sem_table.mat`）

- **语义表**：20 行（k=1..20）× 31 列（SNR −10..20 dB，步长 1 dB）。
- **目标函数**：`S-SE = ξ(k,SNR) / k`，并做两道硬门限：
  ```matlab
  if f_n < f_th        % f_th = 0.9
      f_n = 0;
  end
  SE_n = f_n / n_sym;  % S-SE
  if SE_n < s_th       % s_th = 1/40 = 0.025
      SE_n = 0;
  end
  ```
- **k 是穷举出来的**，不是学的：`for sym_index = 1:20`，取使 `SE_n` 最大的 k。
- **SNR 定义**：`snr = 10*log10(10^(p/10) * h_large * h_small / p_noise)`，
  `p = 10 dBm`，`p_noise ≈ -121 dBm`，路损 `128.1 + 37.6*log10(d_km)`。
  → 300 m 处约 108 dB 路损，接收 SNR ≈ 16–23 dB，**正好落在表的动态范围内**。

**能借的**：k 的穷举逻辑（20 次查表，成本可忽略）；`χ/k` 这个目标形式（我们已经在用）。
**关键对照**：我们把同一张表用在了 37 dB 上，而原作者的工作点是 16–23 dB。

### 1.2 DHDRL（TVT 2025《Distributed Hierarchical DRL for Semantic-aware RA》）
仓库 `_refs/dhdrl`（TensorFlow，官方，含 `DeepSC_table.csv`）

- **表**：`DeepSC_table.csv` 是 20×31，和 `sem_table.mat` **逐元素完全相同**（max|Δ| = 0）。
- **查表**：`xi = DeepSC_table[clip(k_u, 0, 18), clip(round(SINR) + 10, 0, 30)]`
  —— 用 `round(SINR)+10` 做列索引，超出就截断。**和我们的做法一样，我们没写错。**
- **奖励（最有价值的部分）**：
  ```python
  G_R  = 1 / (1 + exp(beta  * (phi_req - phi)))    # 速率满足度
  G_A  = 1 / (1 + exp(lam   * (xi_req  - xi)))     # 准确度满足度
  qoe  = w * G_R + (1 - w) * G_A                   # 有界 [0,1]
  reward = qoe
  ```
  即**以"需求门限"为界的 sigmoid 效用**，不是原始物理量。

**能借的**：这个 `sigmoid(需求 − 实际)` 的形式。它天然满足三件事：
落在 [0,1]、在门限附近梯度最大（正好是决策最敏感的区间）、不会像我们
`s_thr = clip(proc/0.9e6, 0, 2)` 那样上 33% 的区间永远够不着。

### 1.3 MAPPO 官方（NeurIPS 2022）
仓库 `_refs/mappo_official`

- **混合动作**：`act.py` 里 `MultiDiscrete` 分支是 `DiagGaussian(cont) + Categorical(disc)`，
  `log_prob = sum(cat(log_probs))`。这是"多个离散分支"，**不是"1 个 25 类 + 4 个连续"**，
  所以要改——我们现在自己写的那套是对的，不用换。
- **critic 输出归一化**：`self.value_normalizer = self.policy.critic.v_out`（ValueNorm，PopArt），
  在线归一化回报。这是我们缺的东西，我们后来用 `reward_scaling`（回报 std 的 EMA）补上了，
  效果等价（v_loss 267 → 0.22），但**写论文时应该说 ValueNorm**，那是标准做法。
- **优势归一化**：per-mini-batch 标准化（我们已有）。

**能借的**：ValueNorm（等价替换，低优先级）；混合动作不用改。

### 1.4 Multi-UAV-MEC（`Project-Group-BTP`）
仓库 `_refs/multiuav_mec`（PyTorch，5 UAV / 100 UE / 1000 step，MAPPO+MADDPG+MATD3+MASAC）

- **奖励（最值得抄的一段）** `environment/env.py:183-206`：
  ```python
  r_fairness = ALPHA_3 * log(jfi + eps)        # ALPHA_3 = 2.0, jfi = Jain 公平指数
  r_latency  = ALPHA_1 * log(total_latency+eps)# ALPHA_1 = 1.0
  r_energy   = ALPHA_2 * log(total_energy+eps) # ALPHA_2 = 0.4
  r_offline  = ALPHA_4 * log(1+offline_rate)   # ALPHA_4 = 50.0
  reward = r_fairness - r_latency - r_energy - r_offline
  rewards = [reward] * NUM_UAVS                # 团队共享
  rewards = [r * REWARD_SCALING_FACTOR for r in rewards]   # 0.01
  ```
- 每个 UAV 额外加碰撞/越界罚（10.0），再整体 ×0.01。

**能借的（重点）**：
1. **全部取对数**——把米、秒、焦耳、比值统一压到 O(1)，且保持单调、各处相对灵敏度一致；
2. **代价取负、收益取正**——"更好"这个方向由符号保证，不靠权重调；
3. **显式 `REWARD_SCALING_FACTOR`**——一个 0.01 就把回报量级钉住；
4. **公平性用 Jain 指数**，而不是我们那种"多样性奖金 +0.3 常数"。

### 1.5 UAV-DDPG（WIN 2021）
仓库 `_refs/uavddpg`

- 动作空间和我们**几乎一样**：`[UE 编号, 飞行角度, 飞行距离, 卸载比]`，
  连续化后 tanh 输出、取整得到 UE 编号。
- 奖励极简：`reward = -delay`，非法动作 `-100`。
- 状态归一化：`state / high_state`（逐项最大物理量）。
- 物理：`p_uplink=0.1 W`、`noise=1e-11 W`、`alpha0=-30 dB@1m`，UE 在 0–100 m
  → 工作点 SNR ≈ 30 dB。

**能借的**：几乎没有（太简单）。但它的存在说明一件事：**同类论文的奖励就是一个负的时延**，
量级 O(1)，所以曲线必然先升后平。我们的 6 项相加不是"更丰富"，是"更难学"。

---

## 2. 我们自己的三个结构性问题（带数字，均可复现）

诊断图 `runs/semantic_audit/semantic_audit.png`，数据 `runs/semantic_audit/chi_vs_k.csv`，
脚本 `scripts/plot_semantic_audit.py`。

### E1. 语义表被读在饱和区

| 检查 | 数值 |
|---|---|
| 我们的表 vs 官方 `sem_table.mat` | max&#124;Δ&#124; = **0.0042**（仅插值误差）→ **数据没抄错** |
| 我们的表 vs `DeepSC_table.csv` | 同上；官方两表之间 max&#124;Δ&#124; = **0** |
| Bob SINR p5 / p50 / p95 | −6.9 / **37.0** / 50.5 dB |
| Eve SINR p5 / p50 / p95 | −32.8 / **24.3** / 38.4 dB |
| Bob 链路 SINR > 20 dB（表上限）的比例 | **72.9 %** |
| Eve 链路 SINR > 20 dB 的比例 | **63.1 %** |
| 两侧同时被截断（χ_b ≡ χ_e）的比例 | **58.1 %** |
| 这些链路上的 SSR | **0.000000**（逐位） |
| 未被截断链路上的 SSR | 0.90 MSUTs/s |
| SSR 与 Eve SINR 的相关 | **−0.373** |
| SSR 与 无人机-干扰机 距离的相关 | **+0.033** |
| SSR 与 无人机-UE 距离的相关 | **−0.123** |

⇒ **SSR 实际上是一个"Eve 是否被压到 20 dB 以下"的 0/1 开关**，而且主要开关变量是
Eve 自己的信道（无人机管不到），不是我们的轨迹。这就解释了为什么 v31 里 SSR 的
+20% 全部来自"换了服务的 UE"，而不是"飞得更好"。

### E2. k 的最优解是常数，学不了

在表的上限（20 dB，73% 的 Bob 链路都在这里）：

| k | 1 | 2 | 3 | **4** | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| χ | 0.501 | 0.723 | 0.900 | **0.971** | 0.974 | 0.973 | 0.981 | 0.971 | 0.982 | 0.967 |
| χ/k | 0.501 | 0.362 | 0.300 | **0.243** | 0.162 | 0.122 | 0.098 | 0.081 | 0.061 | 0.048 |

- 按论文自己的目标 `χ/k` + 门限 0.90，**最优 k = 4（角点解）**，k>4 严格更差。
- 在 k=6…16 区间，χ 只动 **0.016（0.8%，而且非单调）** —— 这是噪声级。
- 所以网络学到的 k 不是"任务的性质"，而是 `k_w`（上界 14.5）和 `k_lo`（下界 12）
  两个罚项夹出来的形状。这解释了所有历史现象：**k 是唯一会漂移的维度，
  而它漂移的方向由罚项决定，不由环境决定。**

### E3. 奖励是"水平值相加"，不是"代价取负"

| 现在 | 参考实现 |
|---|---|
| `R = 1.5·s_ssr + 1.0·s_thr − 1.5·hinge + 0.3` | `R = 2.0·log(JFI) − 1.0·log(L) − 0.4·log(E) − 50·log(1+off)` |
| 每项是"完成度"，贴顶后无梯度 | 每项是"代价"，无上限 |
| `s_thr` 名义上界 2.0，需 576 Mb/集，物理上 386 → **上 33% 永远到不了** | 对数项在任何量级都有梯度 |
| 回报 ≈ −90（未归一化时 v_loss 267） | 回报 O(1)，再 ×0.01 |
| 随机策略已得 92 分 → 无坡可爬 | 随机策略接近最差 → 曲线必升 |

---

## 3. 建议改动（按性价比排序）

### 补记 15:25：路线 A 在"注意力头"下成立了

刚拿到的 v39 两条臂（各 600 集，冻结 jammer，同一 reward_scaling / 无 k 罚 / 时延项 0.8）：

| 臂 | ep0–50 | 50–150 | 150–250 | 250–350 | corr(soj, ep) |
|---|---:|---:|---:|---:|---:|
| β=0 + **注意力头** | 7.884 | 7.778 | 7.311 | **6.705** | **−0.755** |
| β=4 + 注意力头 | 4.324 | 4.333 | 4.304 | 4.287 | −0.116 |

- **这是第一次网络自己在学调度**：sojourn 从 7.88 掉到 6.71（−15%），四个窗口单调下降，
  吞吐同时从 356 涨到 368 —— 不是"少干活换低时延"。
- 对照 v34-r4（同样 β=0、无 k 罚、有 scaling，但用**密集头**）：150 集只从 8.01 到 7.79（−2.8%）。
- 所以之前"注意力头没用"的结论只对**监督拟合**成立（密集头 100 步能拟合 argmax backlog），
  对 **RL 信用分配**不成立：能表达 ≠ 能学出来。这一条要在论文里写清楚，是真实的贡献点。

⇒ **P0 的优先级要改**：现在不要动奖励（会混淆变量）。先把这条臂跑满 2000 集并做固定评测，
确认 6.7 能继续往下走；log-cost 奖励作为**并行的第二臂**，而不是替代。

### P0（原计划，优先级下调为与 v39 并行）

1. **奖励改成 log-cost 形式**，照抄 `multiuav_mec` 的结构：
   ```
   R =  w_t·log(JFI)                  # 服务公平
      − w_d·log(1 + sojourn_s)        # 队列时延（主指标，现在根本没进奖励）
      − w_e·log(1 + energy_kJ)        # 能耗
      − w_c·log(1 + max(0, sim_floor − sim)/span)   # 语义约束
      − w_j·log(1 + jam_exposure)     # 被干扰暴露（替代现在的 SSR 项）
   再 × 0.05
   ```
   之所以把 SSR 换成 `jam_exposure`：E1 已证明 SSR 不可控。SSR 保留为**评测指标**。
2. **k 改成闭式解**：`k* = min{k : χ(k, SINR_b) ≥ 0.91}`，封顶 20。
   删掉 `uav_v11_k_w` / `uav_v11_k_lo_w` 两个罚项（它们现在占了奖励的最大单项）。
3. **删掉 `diversity_bonus = 0.3`**（恒定值，占 18% 死重量）。

### P1（跑完 P0 再决定）

4. 如果 P0 的曲线出现"先升后平"，再补 β=0 / α=0 两臂，验证调度是不是学出来的。
5. ValueNorm 替换 `reward_scaling`（等价，但更标准）。

### 不建议做的事

**不要在别人的代码基础上重建环境。** 理由：
- 他们的环境里没有在线学习的 jammer、没有 Eve、没有 LLM 先验、没有队列与 25 UE 调度，
  重建等于丢掉我们已经拿到的 90% 结论（前沿外移、β 的作用量级、k 罚的真相、SSR 的物理）。
- 四个参考实现的**环境**都比我们简单，我们唯一真正缺的是**奖励的摆法**，
  那是 30 行代码的事，不是一套框架的事。

---

## 4. 复现方式

```bash
cdf=/d/LLM_MAPPO-main/research_v11
/d/anaconda/python.exe scripts/plot_semantic_audit.py     # 生成四联审计图
# 对照官方表（需要 scipy）
/d/anaconda/python.exe -c "import scipy.io as sio; ..."   # 见本文件第 2 节表格
```

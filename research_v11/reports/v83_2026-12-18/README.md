# v83 — LLM-Generated Structured Scheduling Policy and Teacher Quality Validation（2026-12-18，零新增付费 API）

## 0. 本轮结论（先看这里）

- **真实 LLM 直接输出 UID（T5）在 72 个开发状态上仍不具备可证明优势**：原始平均 ΔG **1.999**、DeployGate 每请求净收益 **1.897**，低于 T3 Heuristic（2.571 / 2.213）、T2 Random（2.484 / 2.526）、T4 Zone soft（2.465 / 2.126）、T1 MAPPO sampled（2.241 / 2.195）。与这些对照的配对 CI 均跨 0，点估计偏负。
- **零 API 阶段 1 诊断已完成**：72 条真实 `qwen-flash-2025-07-28` 输出与 `summary_raw_all6.csv` / `summary_gates_all6.csv` 重算最大绝对误差 **4.44e-16**；输入审计无字段缺失/越界/责任区冲突；LLM 偏好高 backlog（百分位 0.680）和较高 urgency（0.676），对近距离仅温和偏好（0.562），但**未有效利用 Eve、Jammer、SSR 几何信息**（SSR-proxy 选择百分位 0.422，低于随机 0.5）。注：`jammed_uav_frac=0.25` 是每个状态恰有 1 架 UAV 处于被干扰信道且 4 架 UAV 必须全部选人的环境暴露量，不是教师行为；教师无法通过选人“避开被干扰 UAV”，只能通过选离 jammer 更远的用户改善链路。
- **零 API 阶段 2/3 已完成**：新增统一结构化评分教师 `src/v83_scoring_teacher.py`，仅使用 **LLM 观测中可获得的字段**，由线性权重 + 有限状态规则 + `linear_sum_assignment` 联合分配生成 4 个互异合法 UID。
  - **T6 Human-designed Score**：原始 ΔG **3.140**、DeployGate 净收益 **2.792**、正收益状态率 77.8%。
  - **T7 Search-tuned Score**：16 候选在 36 个 tune 状态选择后，72 状态原始 ΔG **3.225**、DeployGate 净收益 **2.930**、正收益状态率 75.0%。
  - **关键事实**：T7 的相对优势达到配对显著：T7−T3 raw +0.654（95% CI [0.034, 1.234]）、gate +0.716（[0.154, 1.225]）；T7−T5 raw +1.226（[0.251, 2.124]）、gate +1.033（[0.271, 1.807]）；T7−T1 raw +0.984（[0.038, 1.870]）。T7 与 T6 无显著差异（T7−T6 raw +0.085，CI [−0.776, 0.964]；gate +0.138，CI [−0.407, 0.704]）。
  - **样本外稳健性提示**：T7 在 tune 子集上更好（raw 3.423 vs T6 2.476），但**在未参与选择的 holdout 36 状态上 T6 反超**（T6 raw 3.804 / gate 3.444 vs T7 3.027 / 2.441）。这说明 T7 的调参收益部分来自 tune 场景过拟合；T6 的手工结构化评分在这批状态上泛化更好。
- **T8 LLM-generated Score 尚未真实调用**：提示词、严格 JSON schema、关闭状态预算（`enabled=false`）与 mock 白名单解析均已准备，真实 API 调用 **0**。v82-Live 授权不延伸到本轮；任何真实调用需所有者按 §5 预算重新授权。
- **核心判断**：非 LLM 的结构化评分 + 线性分配已经把「直接 UID 的 LLM/旧规则」显著拉开；因此 **T8 的真实 LLM 必须超过 T6/T7 这类强结构化对照，才能宣称 LLM 具有独立价值**。目前尚未证明 T8 有任何独立优势。

---

## 1. 阶段 1：真实 LLM 输出与状态特征零 API 诊断

脚本 `scripts/v83_stage1_diagnose.py`，输出 `reports/v83_2026-12-18/stage1/`。

### 1.1 数值核对与输入审计

- 72 状态：25 用户、4 UAV；`legal_uids` 全为 0..24；`urgency_rank` 为 1..25 排列；4 个责任区互斥且并集覆盖全部 25 用户。
- jammer `power_ratio ∈ {0.0, 0.75}`，jammed channel ∈ {0,1,3}；观测 step ∈ {0,40}，episode_len=80；battery_pct 84–94 或 100；backlog 0.1–9.11 Mb；距离 6–786 m；sea 用户 48%，blocked land 18%。
- 输入精度：LLM 提示词坐标为两位小数、距离取整米、backlog 两位小数、电量整数百分比；规则教师使用连续 `env_state`。此为轻微输入量化差异，但未发现缺失、单位错误或隐藏信息泄漏。
- 重算值与 v82-Live `summary_raw_all6.csv`、`summary_gates_all6.csv` 最大绝对误差 **4.44e-16**。

### 1.2 UID / 联合动作一致率

- LLM 与各候选的逐 UAV UID 一致率：Greedy **0.062**、Sampled **0.045**、Random **0.038**、Heuristic **0.132**、Zone **0.125**。
- LLM 与所有对照的**精确联合动作一致率均为 0%**；用户集合重叠率（平均共同选中用户数/4）与 Heuristic 0.378、Zone 0.271、Greedy 0.260、Sampled 0.181、Random 0.156。即 LLM 的联合选择与任意基线都不一样，但部分用户与 Heuristic/Zone 重合。

### 1.3 特征选择百分位（越高越偏向该属性；0.5 为随机期望）

| 教师 | backlog | urgency | closeness | Eve-safety | Jammer-safety | SSR-proxy | in-zone | sea |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 Greedy | 0.452 | 0.451 | 0.829 | 0.494 | 0.525 | 0.434 | 0.559 | 0.837 |
| T1 Sampled | 0.514 | 0.514 | 0.529 | 0.476 | 0.482 | 0.507 | 0.250 | 0.479 |
| T2 Random | 0.472 | 0.472 | 0.518 | 0.496 | 0.498 | 0.487 | 0.278 | 0.503 |
| T3 Heuristic | 0.792 | 0.791 | 0.625 | 0.505 | 0.570 | 0.443 | 0.410 | 0.580 |
| T4 Zone soft | 0.661 | 0.656 | 0.637 | 0.559 | 0.597 | 0.530 | 0.670 | 0.514 |
| **T5 Real LLM** | **0.680** | **0.676** | **0.562** | **0.489** | **0.490** | **0.422** | **0.444** | **0.608** |

- LLM 平均选择距离 302.1 m、平均 backlog 1.868 Mb；没有表现出过度的近距离偏好（Greedy 0.829 才是强近距离偏好；LLM 0.562 仅温和）。
- LLM 的 Eve-safety 0.489、Jammer-safety 0.490 均接近随机；active jamming 时 LLM 的 Jammer-safety 为 0.460（inactive 为 0.519），没有主动避开干扰的迹象；Heuristic/Zone 在 active 时反而更高（0.627 / 0.554）。
- 所有教师的 `jammed_uav_frac` 均为 0.25：每状态 4 架 UAV 中恰有 1 架当前处于被干扰信道，且联合动作要求 4 架 UAV 各服务 1 个用户，因此该指标恒为 1/4，由环境暴露决定，不能用来判断教师是否具有主动避开干扰的能力。能反映教师干扰意识的是所选用户的 `jammer_safety` 距离/百分位（LLM 0.490；active 时 0.460）。
- 结论：LLM 对高 backlog 用户有真实偏好，但**基本没有利用保密通信（Eve）与干扰（Jammer/SSR）几何信息**；其输出合法率 100% 不代表理解了安全语义通信环境。

### 1.4 事后 oracle 独有性诊断（非可部署性能）

- LLM 严格优于 T1–T4 中最佳者的状态：**10/72**；其中 LLM 正收益且独有最佳 **9/72 = 12.5%**。
- 这 9 个状态平均 LLM ΔG **6.481**，相对 best-other 平均增益 **+2.178**；但全 72 状态 LLM−best-other 均值 **−3.577**、中位 **−3.664**，仅 10 个状态 >0。属于事后 oracle 诊断，不能作为可部署性能。
- 9 个独有高收益状态详见 `stage1/llm_unique_high_states.csv`；代表性高/低/近零状态、原始提示词、输出 UID、物理状态及奖励分量见 `stage1/representative_states.md`。

### 1.5 分阶段 LLM 奖励分量归因

| 阶段 | ΔG | 正收益率 | ΔSSR | ΔThr (Mb) | ΔDelay (s) | ΔEcomp (J) | ΔEndBacklog (Mb) | security_reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ep100 | +3.914 | 75.0% | −0.0017 | +1.948 | +0.0220 | +66.76 | −1.924 | +0.108 |
| ep200 | +3.036 | 70.8% | +0.0595 | +0.733 | +0.0057 | +31.59 | −0.692 | +0.475 |
| ep400 | −0.954 | 33.3% | −0.0752 | +0.088 | +0.0029 | −1.84 | −0.080 | −0.817 |

- ep100 收益主要来自 throughput/delay reward；ep200 较好与 security_reward 转正、较高 backlog 选择一致；ep400 security_reward 与 semantic_penalty 转负、正收益状态率降至 1/3。
- 分阶段特征选择：ep100 closeness 0.615/backlog 0.616；ep200 closeness 0.530/backlog 0.709/Eve 0.522；ep400 closeness 0.541/backlog 0.716/Eve 0.493。LLM 并未表现出随阶段变化而主动增强安全语义权重。

---

## 2. 阶段 2/3：统一结构化评分教师（T6/T7）与 T8 准备

### 2.1 代码核对结论

- 责任区 `responsibility_zone_for_uav` 是最近 UAV 的 Voronoi 分区并经重平衡，互斥且覆盖全部 25 用户。
- `legal_uids` 全为 0..24，联合约束要求 4 个 UID 互异；顺序选人按 `uav_0..uav_3`，先移除此前已选 UID 再生成候选前缀掩码。
- 观测中**没有显式的「用户长期未服务 age」字段**，只有 backlog 与 urgency_rank；因此不使用不可观测的 age 特征，改以 backlog/urgency 代理。

### 2.2 共享特征、归一化与求解器（`src/v83_scoring_teacher.py`）

仅使用 `llm_observation` 可观测字段（无未来信道、无未来到达、无奖励标签、无隐藏状态）：

| 特征 | 定义/归一化 | 范围 |
|---|---|---|
| `backlog_norm` | `clip(backlog_mbits/10, 0, 1)` | [0,1] |
| `urgency_norm` | `(25 − urgency_rank)/24`；由 backlog 排序派生，与 backlog 在 72 状态 Spearman 均值 0.998、排序完全一致（仅量纲/秩化不同） | [0,1] |
| `closeness_norm` | `1 − clip(dist_to_uav_m/800, 0, 1)` | [0,1] |
| `ssr_proxy_norm` | `clip(ssr_proxy_mbps/10, 0, 1)`；确定性几何代理（land FSPL + excess 1 dB / blocked 20 dB，sea two-ray；无衰落/无干扰） | [0,1] |
| `eve_safety_norm` | `clip(dist_to_eve_m/800, 0, 1)` | [0,1] |
| `jammer_safety_norm` | `clip(dist_to_jammer_m/800, 0, 1)` | [0,1] |
| `unblocked_norm` | blocked land 为 0，其余为 1 | {0,1} |
| `sea_flag` | 海面用户为 1 | {0,1} |
| `zone_bonus` | 该用户是否属于本 UAV 责任区 | {0,1} |
| `battery_norm` | `battery_pct/100`（每行常数；因每架 UAV 必分配 1 用户，对行内排序和分配结果均无影响） | [0,1] |

- 评分 `S = X @ weights`；权重范围 [−2, 2]，规则合成后同样 clip 到 [−2, 2]。
- 联合分配：`linear_sum_assignment(-S)` 求 4 个互异合法用户；精确并列加极小低 UID 偏好；合法用户不足 4 时抛错（当前全部状态合法用户 25 个，不会触发）。
- 规则白名单：最多 3 条；`when` 仅允许 `steps_left_lte`（0..80）和/或 `jammer_power_gt`（0..1）；`adjust` 仅允许已声明特征且 delta∈[−0.5,0.5]。`validate_llm_policy` 严格校验根键 `{weights, rules, rationale}`。
- 若存在非加性协同/干扰项，评分匹配只是候选生成器，不宣称求解原问题全局最优。

### 2.3 T6 Human-designed Score

权重：`backlog 0.30 / urgency 0.10 / closeness 0.25 / ssr 0.15 / eve_safety 0.08 / jammer_safety 0.04 / unblocked 0.06 / sea 0.0 / zone 0.02 / battery 0.0`。零 API、可直接解释。

### 2.4 T7 Search-tuned Score

- 预声明空间 `T7_SPACE`：16 候选，seed 830001。
- 搜索协议：在 36 个 tune 状态（scene 93001/93003，18 strata×2）上用 verify stream r=0（seed 840000+state_idx*131，offset 251+state_idx%19，H=10）选 mean ΔG 最大者；holdout 为 scene 93006/93008（36 状态），**未参与选择**。
- 预算与成本：16 candidates × 36 tune states × 1 CRN pair（H=10），baseline greedy 分支跨候选复用；零 API、零训练。tie-break：mean ΔG desc、positive rate desc、cand_idx asc。
- 选中 `cand_idx=3`：`backlog 0.50 / urgency 0.20 / closeness 0.10 / sea 0.05 / zone 0.05`，其余 0；选择流（r=0）tune mean ΔG **4.249**。T7 在 3 条最终评估流上的 tune 均值 3.423，holdout 3.027（见 §3.3）。
- 产物：`reports/v83_2026-12-18/t7_search/`（`t7_search_summary.csv`、`t7_search_trials.csv`、`t7_search_meta.json`、`cache/`、`t7_search.log`）；脚本 `scripts/v83_t7_search.py`。

### 2.5 T8 LLM-generated Score 准备（零真实 API）

- 脚本 `scripts/v83_prepare_t8.py`，输出 `reports/v83_2026-12-18/llm_t8_prep/`：
  - `llm_prompt_v83.txt`：只生成一次离线可复用线性评分权重 + 可选 ≤3 条状态规则；含特征定义/归一化/分配器/开发诊断；不泄露 T6/T7 权重。
  - `llm_response_schema_v83.json`：严格 JSON schema，10 个 weights、≤3 rules、rationale。
  - `mock_policy_v83.json`、`t8_mock_candidates72.csv`：72/72 mock 合法，明确标记**非真实 T8 结果**。
  - `llm_budget_v83.json`：**`enabled=false`**，真实 API 调用 0；详细预算见 §5。
  - `prepare_meta.json`：`real_api_calls=0`、`budget_enabled=false`、`schema_validated=true`。

---

## 3. 阶段 4：72 个开发状态的 T0–T7 评估（同一 v82 协议/随机流）

统一协议：同一 72 个 dev 状态、同一学生权重与合法掩码、部署一致首/续步、3 对独立 CRN（seed 840000+state_idx*131+r*7919，offset 251+137*r+state_idx%19，H=10）、DeployGate（seed 920000+state_idx*97，offset 71+state_idx%13，H=10）、Original Gate（seed 770000+state_idx*97，offset 0）。所有候选均输出一个联合 UID 四元组；T6/T7 合法率 1.0、内部冲突 0。

### 3.1 原始候选质量

| 教师 | 原始平均 ΔG | 中位 | 正收益状态率 | P10 | 最差 | 最好 | 合法率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 MAPPO greedy | 0.000 | 0.000 | 0.0% | 0.000 | 0.000 | 0.000 | 1.0 |
| T1 MAPPO sampled | 2.241 | 0.967 | 62.5% | −1.443 | −8.251 | 15.517 | 1.0 |
| T2 Random legal | 2.484 | 1.540 | 66.7% | −1.386 | −6.728 | 17.515 | 1.0 |
| T3 Heuristic | 2.571 | 1.944 | 68.1% | −0.728 | −11.592 | 20.049 | 1.0 |
| T4 Zone soft | 2.465 | 2.641 | 75.0% | −1.301 | −7.840 | 13.102 | 1.0 |
| T5 Real LLM direct UID | 1.999 | 1.125 | 59.7% | −1.649 | −13.603 | 16.048 | 1.0 |
| **T6 Human-designed Score** | **3.140** | 2.715 | **77.8%** | −0.830 | −8.527 | 17.519 | 1.0 |
| **T7 Search-tuned Score** | **3.225** | 2.554 | 75.0% | **−0.197** | −8.006 | 16.490 | 1.0 |

### 3.2 DeployGate 与门控指标

| 教师 | Original 净收益 | DeployGate 净收益 | Oracle 净收益 | DG 接受率 | DG 误收率 | DG 误拒率 |
|---|---:|---:|---:|---:|---:|---:|
| T0 | 0.000 | 0.000 | 0.000 | 0.0% | 0.0% | 0.0% |
| T1 | 0.000 | 2.195 | 3.005 | 58.3% | 15.3% | 19.4% |
| T2 | 1.689 | 2.526 | 3.324 | 61.1% | 15.3% | 20.8% |
| T3 | 1.786 | 2.213 | 3.277 | 54.2% | 13.9% | 27.8% |
| T4 | 1.446 | 2.126 | 3.260 | 62.5% | 13.9% | 26.4% |
| T5 | 1.611 | 1.897 | 3.065 | 52.8% | 12.5% | 19.4% |
| **T6** | 1.530 | **2.792** | 3.725 | 62.5% | 12.5% | 27.8% |
| **T7** | 2.191 | **2.930** | 3.854 | 68.1% | 9.7% | 16.7% |

### 3.3 配对差异与子集分解（18-strata cluster bootstrap，5000 次）

| 对比 | Raw ΔG 差 [95% CI] | DeployGate 净收益差 [95% CI] |
|---|---:|---:|
| **T7 − T3 Heuristic** | **+0.654 [+0.034, +1.234]** | **+0.716 [+0.154, +1.225]** |
| T7 − T4 Zone | +0.760 [−0.022, +1.621] | +0.803 [−0.112, +1.801] |
| T7 − T2 Random | +0.741 [−0.231, +1.909] | +0.404 [−0.454, +1.281] |
| **T7 − T1 Sampled** | **+0.984 [+0.038, +1.870]** | +0.735 [−0.096, +1.556] |
| **T7 − T5 LLM UID** | **+1.226 [+0.251, +2.124]** | **+1.033 [+0.271, +1.807]** |
| T7 − T6 Human | +0.085 [−0.776, +0.964] | +0.138 [−0.407, +0.704] |
| T6 − T3 Heuristic | +0.569 [−0.175, +1.329] | +0.578 [−0.163, +1.313] |
| T6 − T4 Zone | +0.675 [−0.299, +1.620] | +0.665 [−0.235, +1.571] |
| T6 − T2 Random | +0.656 [−0.547, +1.816] | +0.266 [−0.630, +1.117] |
| T6 − T1 Sampled | +0.899 [−0.026, +1.779] | +0.597 [−0.268, +1.464] |
| T6 − T5 LLM UID | +1.141 [−0.027, +2.282] | **+0.895 [+0.049, +1.699]** |
| T7 − T0 Greedy | +3.225 [+1.952, +4.616] | +2.930 [+1.707, +4.211] |
| T6 − T0 Greedy | +3.140 [+1.578, +4.750] | +2.792 [+1.366, +4.320] |
| T5 − T3 Heuristic（参考） | −0.572 [−1.509, +0.328] | −0.316 [−1.123, +0.468] |

- 所有差异同时报告 model-run（6 clusters）敏感性，见 `combined_all8/stats_all8.json` 中 `model_run_boot_ci` 字段。
- **tune/holdout 分解（36 状态各半）**：

| 教师 | tune raw | tune gate | holdout raw | holdout gate |
|---|---:|---:|---:|---:|
| T3 Heuristic | 3.115 | 2.836 | 2.027 | 1.591 |
| T4 Zone soft | 2.164 | 1.463 | 2.766 | 2.790 |
| T2 Random | 2.141 | 2.246 | 2.827 | 2.805 |
| T5 Real LLM | 1.388 | 1.510 | 2.609 | 2.284 |
| **T6 Human Score** | 2.476 | 2.139 | **3.804** | **3.444** |
| **T7 Search Score** | **3.423** | **3.419** | 3.027 | 2.441 |

- T7 的调参收益在 tune 子集明显，但 holdout 上 T6 更高；说明 T7 搜索有场景过拟合风险。**T6/T7 的结果仍属于同一开发集分析，不是独立确认集结论。**

### 3.4 分阶段结果（原始平均 ΔG）

| 教师 | ep100 | ep200 | ep400 |
|---|---:|---:|---:|
| T1 Sampled | 3.990 | 3.440 | −0.706 |
| T2 Random | 4.963 | 2.045 | +0.444 |
| T3 Heuristic | 5.221 | 2.425 | +0.067 |
| T4 Zone soft | 5.072 | 1.978 | +0.345 |
| T5 Real LLM | 3.914 | 3.036 | −0.954 |
| **T6 Human Score** | **6.296** | **3.177** | −0.054 |
| **T7 Search Score** | **6.367** | 2.702 | **+0.605** |

- ep100 上 T6/T7 正收益状态率均为 100%；ep200 T6 为 87.5%、T5 70.8%、T7 70.8%；ep400 T7 为 54.2%、T6 45.8%、T5 33.3%。结构化评分在早期和中期均强，ep400 后教师整体价值快速衰减（与 v82 结论一致）。

### 3.5 物理指标（3 对部署一致复核均值，相对 T0）

| 教师 | ΔSSR | ΔThr (Mb) | ΔDelay (s) | ΔEFly (J) | ΔEComp (J) | ΔEndBacklog (Mb) |
|---|---:|---:|---:|---:|---:|---:|
| T1 Sampled | −0.0177 | +1.112 | +0.0133 | −6.08 | +36.29 | −1.084 |
| T2 Random | +0.0150 | +0.982 | +0.0112 | +1.04 | +33.35 | −0.946 |
| T3 Heuristic | −0.0340 | +1.460 | +0.0178 | −8.85 | +46.76 | −1.424 |
| T4 Zone soft | +0.0409 | +0.994 | +0.0122 | −4.71 | +31.72 | −0.958 |
| T5 Real LLM | −0.0058 | +0.923 | +0.0102 | −7.54 | +32.17 | −0.899 |
| **T6 Human Score** | **+0.0270** | +1.324 | +0.0151 | −4.41 | +44.87 | −1.268 |
| **T7 Search Score** | **+0.0143** | **+1.502** | +0.0190 | −14.07 | +46.38 | **−1.456** |

- T6/T7 均未出现 SSR/时延的严重退化；与高吞吐、低末端积压伴随的是更高的计算能耗（+45～46 J）和略高的 deadline delay（+0.015～0.019 s），这是吞吐导向评分策略的可预期代价，训练前需作为风险记录。

---

## 4. 阶段 5 决策与下一步

1. **暂停原直接 UID 教师路线**：T5 的真实 LLM 在开发集上无优势，且结构化 T6/T7 作为非 LLM 对照已明显更强；不启动直接 UID LLM 长训。
2. **T8 必须证明相对 T6/T7 的独立价值**：下一步仅建议在所有者授权后，用真实 LLM 按 `llm_prompt_v83.txt` 生成一次结构化评分策略（T8），以**完全相同**的特征、归一化、线性分配器与 72 状态协议评估；比较 `T8−T6`、`T8−T7`、`T8−T5`、`T8−T3/T4/T2`。
3. **不在 72 个已观察状态上反复搜 prompt**：若 T8 在开发集不优于 T6/T7，则停止大规模尝试，不继续无目的提示词搜索或规则教师长训；仅在确有必要时考虑小规模更强推理模型对照，或调整论文中 LLM 的研究定位。若 T8/T7 达到预注册优势，再冻结策略并构造新独立确认状态集（新场景/种子/到达/干扰），确认通过后才进入 MAPPO 知识迁移短训（A–F 对照）。
4. **T6/T7 的定位**：它们不是 LLM 结果，只能作为强非 LLM 对照与教师基线；论文中不得把 T6/T7 计为 LLM 贡献。

---

## 5. 等待授权的 T8 真实 API 预算（尚未授权）

来自 `reports/v83_2026-12-18/llm_t8_prep/llm_budget_v83.json`：

| 项目 | 值 |
|---|---|
| 状态 | `enabled=false`，`real_api_calls=0` |
| 模型 | `qwen-flash-2025-07-28` |
| Base URL | `https://maas.qianwenaiapi.com/compatible-mode/v1` |
| 请求方式 | 离线单次生成、可复用策略（不是逐状态/逐步调用） |
| 计划请求数 | 1 次；含解析/传输失败重试最多 3 次 |
| Token 上限 | 每次 prompt ≤6000 tokens、completion ≤600 tokens |
| 价格假设 | ¥0.15 / ¥1.5 每百万输入/输出 tokens |
| 估算单次费用 | ¥0.0018 |
| 预算上限 | **¥0.01（$0.003）** |
| Key 管理 | 运行时从 `D:\LLM_MAPPO-main\.env` 的 `LLM_API_KEY` 读取，不写入任何文件/日志 |

> 按用户要求：v82-Live 授权**不自动延伸**到本轮；需所有者明确回复授权后，才将 `enabled` 改为 true 并执行真实 T8 调用。

---

## 6. 产物与复现

- 阶段 1：`scripts/v83_stage1_diagnose.py` → `reports/v83_2026-12-18/stage1/`（`stage1_summary.json`、`input_audit.json`、`uid_agreement_matrix.csv`、`joint_match_matrix.csv`、`user_set_overlap_matrix.csv`、`feature_rank_by_state_teacher.csv`、`feature_rank_summary_by_teacher.csv`、`feature_rank_by_stage_teacher.csv`、`jammer_usage_summary.csv`、`llm_state_diagnostics.csv`、`llm_vs_best_other_by_state.csv`、`llm_unique_high_states.csv`、`unique_and_complementarity_summary.json`、`llm_stage_component_attribution.csv`、`stage_mean_delta_g_all_teachers.csv`、`representative_states.md`、`stage1_run.log`）。
- 结构化教师：`src/v83_scoring_teacher.py`；T7 搜索 `scripts/v83_t7_search.py` → `reports/v83_2026-12-18/t7_search/`；T6/T7 72 状态评估 `scripts/v83_eval_t6_t7.py` → `reports/v83_2026-12-18/t6_t7_cand_raw72.csv`、`t6_t7_gate72.csv`、`t6_t7_cache/`、`t6_t7_eval.log`。
- T8 准备：`scripts/v83_prepare_t8.py` → `reports/v83_2026-12-18/llm_t8_prep/`。
- 合并统计：`scripts/v83_analyze_all8.py` → `reports/v83_2026-12-18/combined_all8/`（`cand_raw72_all8.csv`、`gate72_all8.csv`、`summary_raw_all8.csv`、`summary_gates_all8.csv`、`paired_raw_diffs_all8.csv`、`paired_gate_diffs_all8.csv`、`summary_split_tune_holdout_all8.csv`、`summary_raw_by_ckpt_all8.csv`、`summary_gate_by_ckpt_all8.csv`、`summary_physical_all8.csv`、`summary_physical_by_ckpt_all8.csv`、`paired_structured_by_ckpt.csv`、`stats_all8.json`、`stats_all8.md`、`analyze.log`）。
- 图表：`scripts/v83_plot_all.py` → `reports/v83_2026-12-18/figures/fig1_llm_feature_profile.png`、`fig2_uid_agreement_and_complementarity.png`、`fig3_all8_raw_and_deploygate.png`、`fig4_value_by_stage_all8.png`、`fig5_structured_paired_differences.png`、`fig6_tune_holdout_split.png`、`fig7_physical_profile_all8.png`。
- 复现入口（PowerShell）：
  ```powershell
  & D:\anaconda\python.exe research_v11\scripts\v83_analyze_all8.py
  & D:\anaconda\python.exe research_v11\scripts\v83_plot_all.py
  ```
  以上两步仅读取已保存 CSV，零 API、零训练。
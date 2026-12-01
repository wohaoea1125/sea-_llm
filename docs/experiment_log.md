# 实验日志

## run_000045

### 运行类型

正式训练（进行中）

### 命令

```bash
# 使用 Claude Code Bash 后台任务机制启动
bash scripts/run_one_experiment_llm_warmup_run43.sh run_000045 > experiments/run_000045_console.log 2>&1
```

### 输出目录

`experiments/run_000045/`

### 当前状态

- 已使用后台任务机制启动，Bash 任务 ID：`bztflgsod`。
- Windows 进程 PID：`61743`。
- 训练已进展到 Episode 2/2000，指标正常（UAV ~1100，sim ~0.93）。

### 下一步

- 持续监控，若再次出现异常中断则进一步排查系统/会话原因。
- 训练正常结束后自动收集指标、绘图并提交。

## run_000044

### 运行类型

正式训练（被中断）

### 命令

```bash
nohup bash scripts/run_one_experiment_llm_warmup_run43.sh run_000044 > experiments/run_000044_console.log 2>&1 &
```

### 输出目录

`experiments/run_000044/`

### 当前状态

- 已后台启动，PID：61280（后消失）
- 训练在 Episode 32 step 80 后异常终止，无 traceback，无错误日志。
- 已收集部分指标并绘制曲线。

### 中断原因分析

- 与 run_000043 模式相同：进程在 episode 结束点（step 80）后消失。
- 可能原因：nohup 在 Windows bash 环境下未能真正脱离父 shell；会话或工具生命周期结束导致子进程被回收；系统休眠；或被手动 kill。

### 初步结果

- UAV 总奖励：约 1100-1400，稳定为正。
- 语义相似度：约 0.94-0.97。
- 平均时延：约 0.55s。
- 无 NaN / inf。

### 下一步

- 改用 Claude Code Bash 工具的 `run_in_background` 机制重新启动 run_000045，验证是否更稳定。

## run_000043

### 运行类型

正式训练（被中断）

### 命令

```bash
bash scripts/run_one_experiment_llm_warmup_run43.sh run_000043
```

### 输出目录

`experiments/run_000043/`

### 配置

- 配置文件：`case2_LLM/config_v17_llm_warmup_run41.yaml`
- seed：0
- UAV 数量：4
- UE 数量：25
- episodes：2000（计划）/ 61（实际完成）
- steps/episode：80
- LLM：deepseek-v4-flash
- LLM warmup episodes：100

### 修复内容

本轮基于 run_000041 配置，并修复了 run_000042 的两个关键问题：

1. `ss_k_SNR.csv` 路径解析：改为基于模块文件位置查找，避免从项目根目录启动时找不到文件而回退到随机 dummy 表。
2. LLM API key 加载：支持多个环境变量名和 `.env` 文件加载，解决 `LLM_API_KEY` 未正确读取导致 LLM 完全未调用的问题。

### 检查结果

- 程序能启动：是
- 环境能 reset：是
- 能完成多个 step：是（每 episode 80 step）
- CSV 能生成：是
- reward 不是 NaN：是
- loss 不是 NaN：是（未记录 loss CSV）
- 图表脚本可运行：是（已生成 png）
- LLM 是否调用：是（日志显示 joint planning call 成功）
- `ss_k_SNR.csv` 是否加载：是

### 当前状态

- 训练进程在 Episode 61 step 80 后异常终止。
- 无 Python traceback，无错误日志，控制台输出和 train.log 均戛然而止，推测为外部中断（如进程被 kill、终端关闭、系统休眠等）。
- 已收集部分指标并绘制曲线。

### 主要日志文件

- `experiments/run_000043/train.log`
- `experiments/run_000043/run_000043_console.log`

### 主要图表文件

- `experiments/run_000043/uav_reward_curve.png`
- `experiments/run_000043/jammer_reward_curve.png`
- `experiments/run_000043/uav_reward_components.png`
- `experiments/run_000043/uav_penalty_components.png`

### 初步结果

- UAV 总奖励：约 1200-1300，未出现 run_000042 的 -12650 崩溃。
- 语义相似度：约 0.94，稳定。
- 平均时延：约 0.54s。
- 任务完成率：约 0.89。
- Jammer 奖励：约 100-140，稳定。

### 下一步

- 排查训练中断原因（查看系统事件、内存、是否被手动终止）。
- 若确认环境稳定，重新启动完整训练（新 run_id，如 run_000044），继续验证长期收敛。

## 安全记录

- 2026-07-08：将 `.env.example` 中的真实 API key 替换为占位符，并在 `.gitignore` 中忽略 `.env` 文件，避免密钥泄露。

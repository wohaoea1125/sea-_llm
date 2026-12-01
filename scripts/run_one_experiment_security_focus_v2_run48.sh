#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-}"

if [ -z "$RUN_ID" ]; then
  echo "错误：必须提供 run_id，例如：bash scripts/run_one_experiment_security_focus_v2_run48.sh run_000048"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

OUT_DIR="$PROJECT_ROOT/experiments/${RUN_ID}"
CONFIG_FILE="$PROJECT_ROOT/case2_LLM/config_v17_security_focus_v2_run48.yaml"
TRAIN_ENTRY="$PROJECT_ROOT/case2_LLM/mappo_train_v17_LLM.py"

if [ -d "$OUT_DIR" ]; then
  echo "错误：实验目录已存在，禁止覆盖：${OUT_DIR}"
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "============================================"
echo "开始 security-focus v2 无 LLM 实验：${RUN_ID}"
echo "项目目录：${PROJECT_ROOT}"
echo "输出目录：${OUT_DIR}"
echo "训练入口：${TRAIN_ENTRY}"
echo "配置文件：${CONFIG_FILE}"
echo "参数变动：W_SEMANTIC 0.6->0.8, W_SECURITY 2.0->1.85, W_DELAY 1.80->1.70, max_train_episodes 1000"
echo "============================================"

if [ -f "$CONFIG_FILE" ]; then
  cp "$CONFIG_FILE" "${OUT_DIR}/config_snapshot.yaml"
  echo "已保存配置快照：${OUT_DIR}/config_snapshot.yaml"
else
  echo "警告：未找到 ${CONFIG_FILE}，本轮无法保存配置快照。" | tee -a "${OUT_DIR}/train.log"
fi

git diff > "${OUT_DIR}/git_diff_before_run.patch" 2>/dev/null || true
printf '%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" > "${OUT_DIR}/start_time.txt"

echo "开始运行 security-focus v2 无 LLM MAPPO 训练（1000 episodes）..." | tee -a "${OUT_DIR}/train.log"

set +e

python "$TRAIN_ENTRY" \
  --config "$CONFIG_FILE" \
  --output_dir "$OUT_DIR" \
  --run_id "$RUN_ID" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

TRAIN_EXIT_CODE=${PIPESTATUS[0]}

set -e

printf '%s\n' "$TRAIN_EXIT_CODE" > "${OUT_DIR}/train_exit_code.txt"
printf '%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" > "${OUT_DIR}/end_time.txt"

echo "security-focus v2 无 LLM MAPPO 训练结束，退出码：${TRAIN_EXIT_CODE}" | tee -a "${OUT_DIR}/train.log"

echo "开始收集训练指标..." | tee -a "${OUT_DIR}/train.log"
python "$PROJECT_ROOT/scripts/collect_metrics.py" \
  --run_dir "$OUT_DIR" \
  --output "${OUT_DIR}/metrics.json" \
  || echo "警告：指标收集失败，请检查 collect_metrics.py。" | tee -a "${OUT_DIR}/train.log"

echo "开始绘制训练结果图..." | tee -a "${OUT_DIR}/train.log"
python "$PROJECT_ROOT/scripts/plot_results.py" \
  --run_dir "$OUT_DIR" \
  || echo "警告：绘图失败，请检查 plot_results.py。" | tee -a "${OUT_DIR}/train.log"

git diff > "${OUT_DIR}/git_diff_after_run.patch" 2>/dev/null || true

cat > "${OUT_DIR}/runner_summary.md" <<EOF
# Runner Summary: ${RUN_ID}

- 项目根目录：${PROJECT_ROOT}
- 输出目录：${OUT_DIR}
- 训练退出码：${TRAIN_EXIT_CODE}
- 配置快照：config_snapshot.yaml
- 训练日志：train.log
- 指标文件：metrics.json
- 结果图：*.png

## 产物检查

EOF

MISSING=0
for f in "${OUT_DIR}/metrics.json" "${OUT_DIR}/uav_reward_curve.png" "${OUT_DIR}/jammer_reward_curve.png"; do
  if [ -f "$f" ]; then
    echo "- [x] $(basename "$f") 已生成" >> "${OUT_DIR}/runner_summary.md"
  else
    echo "- [ ] $(basename "$f") 缺失" >> "${OUT_DIR}/runner_summary.md"
    MISSING=1
  fi
done

if [ "$TRAIN_EXIT_CODE" -eq 0 ] && [ "$MISSING" -eq 0 ]; then
  echo "- 状态：success" >> "${OUT_DIR}/runner_summary.md"
else
  echo "- 状态：incomplete" >> "${OUT_DIR}/runner_summary.md"
fi

rm -rf experiments/latest
if ln -s "${RUN_ID}" experiments/latest 2>/dev/null; then
  echo "已更新 experiments/latest -> ${RUN_ID}" | tee -a "${OUT_DIR}/train.log"
else
  printf '%s\n' "${RUN_ID}" > experiments/latest.txt
  echo "警告：当前系统可能不支持软链接，已改为写入 experiments/latest.txt" | tee -a "${OUT_DIR}/train.log"
fi

(
  export GIT_AUTHOR_NAME="shiyan-yunxing-agent"
  export GIT_AUTHOR_EMAIL="shiyan-yunxing-agent@local"
  export GIT_COMMITTER_NAME="shiyan-yunxing-agent"
  export GIT_COMMITTER_EMAIL="shiyan-yunxing-agent@local"
  git add "experiments/${RUN_ID}/" \
    && git commit -m "实验结果：添加 ${RUN_ID}（security-focus v2 无 LLM，W_SEMANTIC=0.8，W_SECURITY=1.85，W_DELAY=1.70，1000 eps）" \
    || echo "警告：Git 提交失败，但实验产物已保留。" | tee -a "${OUT_DIR}/train.log"
)

echo "实验结束：${RUN_ID}" | tee -a "${OUT_DIR}/train.log"

exit "$TRAIN_EXIT_CODE"

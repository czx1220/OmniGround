#!/bin/bash
# TACG TVG 评测（带音频 chunk 对齐 patch）
# 用法: bash run_eval_tacg_tvg_aligned.sh <checkpoint_path> <output_dir> <gpu1> <gpu2>
set -x

if [ $# -lt 4 ]; then
    echo "用法: bash $0 <checkpoint_path> <output_dir> <gpu_avid_tvg> <gpu_longvale_tvg>"
    exit 1
fi

MODEL_PATH="$1"
RESULTS_BASE="$2"
GPU_AVID_TVG="$3"
GPU_LONGVALE_TVG="$4"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# These original evaluation patches were not included in the initial code archive.
# Stop before mutating a checkpoint or environment if a required patch is missing.
if [ ! -f "${SCRIPT_DIR}/patch_truncation.sh" ]; then
    echo "Missing original evaluation patch: scripts/eval/patch_truncation.sh. See docs/RELEASE_NOTES.md." >&2
    exit 1
fi
if [ ! -f "${SCRIPT_DIR}/patch_audio_chunk_align.py" ]; then
    echo "Missing original evaluation patch: scripts/eval/patch_audio_chunk_align.py. See docs/RELEASE_NOTES.md." >&2
    exit 1
fi

CONFIG_FILE="${MODEL_PATH}/config.json"

if [ ! -d "${MODEL_PATH}" ]; then
    echo "错误: checkpoint 路径不存在: ${MODEL_PATH}"
    exit 1
fi

# TACG config 自动修复
if [ -f "${CONFIG_FILE}" ] && grep -q "Qwen2_5OmniTACG" "${CONFIG_FILE}"; then
    echo "[auto-fix] 检测到 TACG 架构，自动修复 config.json ..."
    if [ ! -f "${MODEL_PATH}/config_training.json" ]; then
        cp "${CONFIG_FILE}" "${MODEL_PATH}/config_training.json"
        echo "[auto-fix] 已备份 config_training.json"
    else
        echo "[auto-fix] config_training.json 已存在，跳过备份"
    fi
    sed -i 's/Qwen2_5OmniTACGForConditionalGeneration/Qwen2_5OmniForConditionalGeneration/g' "${CONFIG_FILE}"
    echo "[auto-fix] config.json 架构已改为基础版本"
else
    echo "[config] 架构正常，无需修复"
fi

source "${SCRIPT_DIR}/patch_truncation.sh"

# vLLM use_audio_in_video 缓存 bug patch
python3 "${SCRIPT_DIR}/patch_vllm_audio_in_video.py"

# 使用带 audio chunk align patch 的 wrapper
WRAPPER="${SCRIPT_DIR}/run_with_audio_align.py"

declare -A TASK_GPU TASK_SCRIPT TASK_PID TASK_LOG
TASKS=("avid_tvg" "longvale_tvg")
TASK_GPU=( [avid_tvg]=${GPU_AVID_TVG} [longvale_tvg]=${GPU_LONGVALE_TVG} )
TASK_SCRIPT=( [avid_tvg]=eval_qwen25omni_avid_tvg_vllm.py
              [longvale_tvg]=eval_qwen25omni_longvale_tvg_vllm_batch_v1.py )

echo "============================================"
echo "  TACG TVG 评测 (带音频对齐 patch)"
echo "  Model: ${MODEL_PATH}"
echo "  Output: ${RESULTS_BASE}"
echo "  GPU: avid_tvg=${GPU_AVID_TVG}, longvale_tvg=${GPU_LONGVALE_TVG}"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

for task in "${TASKS[@]}"; do
    gpu=${TASK_GPU[$task]}
    script=${TASK_SCRIPT[$task]}
    output_dir="${RESULTS_BASE}/${task}"
    log_file="${output_dir}/run.log"
    mkdir -p "${output_dir}"

    if [ -f "${output_dir}/summary.json" ]; then
        echo "[跳过] ${task} -> summary.json 已存在，任务已完成"
        continue
    fi

    CUDA_VISIBLE_DEVICES=${gpu} \
    DISABLE_ZHENJIN_HOOKS=1 \
    python3 -u "${WRAPPER}" "${SCRIPT_DIR}/${script}" \
        --model_path "${MODEL_PATH}" \
        --output_dir "${output_dir}" \
        "${@:5}" \
        > "${log_file}" 2>&1 &

    TASK_PID[$task]=$!
    TASK_LOG[$task]="${log_file}"
    echo "[启动] ${task} -> GPU ${gpu}, PID ${TASK_PID[$task]}, log: ${log_file}"
done

RUNNING_TASKS=()
for task in "${TASKS[@]}"; do
    if [ -n "${TASK_PID[$task]:-}" ]; then
        RUNNING_TASKS+=("$task")
    fi
done

if [ ${#RUNNING_TASKS[@]} -eq 0 ]; then
    echo "所有任务已完成（均已跳过），无需等待"
    TOTAL_TIME=0
else
    echo ""
    echo "启动完成，开始监控 ${#RUNNING_TASKS[@]} 个任务..."
    echo ""

    START_TIME=$(date +%s)

    while true; do
        alive=0
        echo "--- $(date '+%H:%M:%S') (elapsed $(($(date +%s) - START_TIME))s) ---"
        for task in "${RUNNING_TASKS[@]}"; do
            pid=${TASK_PID[$task]}
            log=${TASK_LOG[$task]}
            if kill -0 "$pid" 2>/dev/null; then
                alive=$((alive + 1))
                last=$(tail -1 "$log" 2>/dev/null | tr -d '\r')
                echo "  [运行中] ${task} (GPU ${TASK_GPU[$task]}): ${last:-(loading...)}"
            else
                wait "$pid" 2>/dev/null
                echo "  [已完成] ${task}"
            fi
        done
        echo ""

        if [ $alive -eq 0 ]; then
            break
        fi
        sleep 60
    done

    TOTAL_TIME=$(($(date +%s) - START_TIME))
fi

TOTAL_MIN=$((TOTAL_TIME / 60))
TOTAL_SEC=$((TOTAL_TIME % 60))
echo "全部任务完成! 总耗时: ${TOTAL_MIN}分${TOTAL_SEC}秒"
echo ""

SUMMARY_FILE="${RESULTS_BASE}/summary_tvg.txt"

python3 -c "
import json, os
from datetime import datetime

results_base = '${RESULTS_BASE}'
model_path = '${MODEL_PATH}'
total_time = ${TOTAL_TIME}

lines = []
lines.append('=' * 60)
lines.append('TVG 评测汇总 (带音频对齐 patch)')
lines.append(f'Model: {model_path}')
lines.append(f'Time: {datetime.now().strftime(\"%Y-%m-%d %H:%M:%S\")}')
lines.append(f'Total: {total_time}s ({total_time // 60}min)')
lines.append('=' * 60)

for task_id, label in [('avid_tvg', 'AVID-TVG'), ('longvale_tvg', 'LongVALE-TVG')]:
    summary_path = os.path.join(results_base, task_id, 'summary.json')
    lines.append('')
    lines.append(f'--- {label} ---')
    if not os.path.exists(summary_path):
        lines.append('  (summary.json not found)')
        continue
    with open(summary_path) as f:
        s = json.load(f)
    lines.append(f'  Total: {s.get(\"total\", \"?\")}')
    lines.append(f'  R@0.3:  {s.get(\"R@0.3\", 0):.1%}')
    lines.append(f'  R@0.5:  {s.get(\"R@0.5\", 0):.1%}')
    lines.append(f'  R@0.7:  {s.get(\"R@0.7\", 0):.1%}')
    lines.append(f'  mIoU:   {s.get(\"mIoU\", 0):.4f}')

output = '\n'.join(lines) + '\n'
print(output)
with open('${SUMMARY_FILE}', 'w') as f:
    f.write(output)
print(f'汇总已写入: ${SUMMARY_FILE}')
"

#!/bin/bash
# Charades-STA TVG 评测
# 用法: bash run_eval_charades_sta_tvg.sh <checkpoint_path> <output_dir> <gpu> [--aligned]
# 示例: bash run_eval_charades_sta_tvg.sh ${DATA_ROOT}/.../checkpoint-619 ${DATA_ROOT}/.../results/my_exp 0
#        bash run_eval_charades_sta_tvg.sh ${DATA_ROOT}/.../checkpoint-619 ${DATA_ROOT}/.../results/my_exp 0 --aligned
set -x

if [ $# -lt 3 ]; then
    echo "用法: bash $0 <checkpoint_path> <output_dir> <gpu> [--aligned]"
    echo "示例: bash $0 ${DATA_ROOT}/.../checkpoint-619 ${DATA_ROOT}/.../results/charades_sta 0"
    echo "       bash $0 ${DATA_ROOT}/.../checkpoint-619 ${DATA_ROOT}/.../results/charades_sta 0 --aligned"
    exit 1
fi

MODEL_PATH="$1"
RESULTS_BASE="$2"
GPU="$3"

# 检测 --aligned 选项
USE_ALIGNED=false
EXTRA_ARGS=()
for arg in "${@:4}"; do
    if [ "$arg" = "--aligned" ]; then
        USE_ALIGNED=true
    else
        EXTRA_ARGS+=("$arg")
    fi
done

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
python3 "${SCRIPT_DIR}/patch_vllm_qwen3_audio_in_video.py"

MODEL_NAME="$(basename "${MODEL_PATH}")"
# 如果 basename 是 checkpoint-xxx，从上层目录提取实验名
if [[ "${MODEL_NAME}" == checkpoint-* ]]; then
    CKPT_NUM="${MODEL_NAME#checkpoint-}"
    # 提取实验目录名（去掉日期后缀）
    EXP_DIR="$(basename "$(dirname "$(dirname "${MODEL_PATH}")")")"
    # 去掉 qwen25omni-3b- 前缀和日期后缀 -YYYYMMDD_HHMMSS
    EXP_NAME="$(echo "${EXP_DIR}" | sed 's/^qwen25omni-3b-//; s/-[0-9]\{8\}_[0-9]\{6\}$//')"
    MODEL_NAME="${EXP_NAME}_ckpt${CKPT_NUM}"
fi
if [ "$USE_ALIGNED" = true ]; then
    OUTPUT_DIR="${RESULTS_BASE}/${MODEL_NAME}"
else
    OUTPUT_DIR="${RESULTS_BASE}/${MODEL_NAME}"
fi
LOG_FILE="${OUTPUT_DIR}/run.log"
mkdir -p "${OUTPUT_DIR}"

ALIGNED_INFO=""
if [ "$USE_ALIGNED" = true ]; then
    ALIGNED_INFO=" (带音频对齐 patch)"
fi

echo "============================================"
echo "  Charades-STA TVG 评测${ALIGNED_INFO}"
echo "  Model: ${MODEL_PATH}"
echo "  Output: ${OUTPUT_DIR}"
echo "  GPU: ${GPU}"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

if [ -f "${OUTPUT_DIR}/summary.json" ]; then
    echo "[跳过] charades_sta_tvg -> summary.json 已存在，任务已完成"
    echo ""
    echo "如需重跑，请先删除: rm ${OUTPUT_DIR}/summary.json"
    cat "${OUTPUT_DIR}/summary.json"
    exit 0
fi

START_TIME=$(date +%s)

if [ "$USE_ALIGNED" = true ]; then
    WRAPPER="${SCRIPT_DIR}/run_with_audio_align.py"
    echo "[aligned] 使用音频 chunk 对齐 patch"
    CUDA_VISIBLE_DEVICES=${GPU} \
    DISABLE_ZHENJIN_HOOKS=1 \
    python3 -u "${WRAPPER}" "${SCRIPT_DIR}/eval_qwen25omni_charades_sta_tvg_vllm.py" \
        --model_path "${MODEL_PATH}" \
        --output_dir "${OUTPUT_DIR}" \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee "${LOG_FILE}"
else
    CUDA_VISIBLE_DEVICES=${GPU} \
    DISABLE_ZHENJIN_HOOKS=1 \
    python3 -u "${SCRIPT_DIR}/eval_qwen25omni_charades_sta_tvg_vllm.py" \
        --model_path "${MODEL_PATH}" \
        --output_dir "${OUTPUT_DIR}" \
        "${EXTRA_ARGS[@]}" \
        2>&1 | tee "${LOG_FILE}"
fi

TOTAL_TIME=$(($(date +%s) - START_TIME))
TOTAL_MIN=$((TOTAL_TIME / 60))
TOTAL_SEC=$((TOTAL_TIME % 60))

echo ""
echo "============================================"
echo "  评测完成! 耗时: ${TOTAL_MIN}分${TOTAL_SEC}秒"
echo "============================================"

if [ -f "${OUTPUT_DIR}/summary.json" ]; then
    echo ""
    echo "--- Charades-STA TVG 结果 ---"
    python3 -c "
import json
with open('${OUTPUT_DIR}/summary.json') as f:
    s = json.load(f)
print(f'  Total: {s[\"total\"]}')
print(f'  R@0.3: {s[\"R@0.3\"]:.1%}')
print(f'  R@0.5: {s[\"R@0.5\"]:.1%}')
print(f'  R@0.7: {s[\"R@0.7\"]:.1%}')
print(f'  mIoU:  {s[\"mIoU\"]:.4f}')
"
fi

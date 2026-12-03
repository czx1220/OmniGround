#!/bin/bash
# Qwen2.5-Omni-3B full TACG fine-tuning with audio chunk alignment (multi-node)
# 硬件: N节点 × 8 × A100-80G
# 数据: v8_grounding_aligned_fortis_53w (530k条, 其中TVG 125,904条带tccg_meta)
# 策略: TVG数据 → CE + TACG cycle loss; 其他数据 → 纯CE loss
#
# 用法: 直接提交到多机调度平台
#       可选参数 (环境变量):
#         TACG_W=0.05      总体cycle loss权重
#         TACG_TP=0        TP边权重
#         TACG_TG=1.0      TG边权重
#         TACG_PG=0        PG边权重 (设为0则只用TG)

set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
: "${TACG_FULL_DATA:?Set TACG_FULL_DATA to your full-corpus JSONL}"
: "${WORLD_SIZE:?Set WORLD_SIZE to the number of nodes}"
: "${RANK:?Set RANK to the node rank}"
: "${MASTER_ADDR:?Set MASTER_ADDR}"
: "${MASTER_PORT:?Set MASTER_PORT}"

# ====== Storage mounts ======
# (Configure your own shared-storage mounts here so that ${DATA_ROOT},
#  ${PROJECT_ROOT}, ${MODEL_PATH}, ${VIDEO_ROOT}, and ${OUTPUT_ROOT} are reachable
#  on every node.)

# ====== Activate the Python environment ======
if [ -n "${CONDA_ROOT:-}" ]; then
    export PATH="${CONDA_ROOT}/bin:$PATH"
    source "${CONDA_ROOT}/bin/activate"
fi

# ====== 环境变量 ======
export MAX_PIXELS=1003520
export VIDEO_MAX_PIXELS=50176
export FPS_MAX_FRAMES=120
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FORCE_QWENVL_VIDEO_READER=decord
export USE_AUDIO_IN_VIDEO=true
export OMP_NUM_THREADS=16
export NUMEXPR_MAX_THREADS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=VERSION

# ====== TACG 参数 (可通过环境变量覆盖) ======
export TCCG_CYCLE_LAYERS=${TCCG_CYCLE_LAYERS:-27}
export TCCG_GAUSSIAN_SIGMA_RATIO=${TCCG_GAUSSIAN_SIGMA_RATIO:-0.15}
export TCCG_WEIGHT=${TACG_W:-0.05}
export TCCG_WEIGHT_TP=${TACG_TP:-0}
export TCCG_WEIGHT_TG=${TACG_TG:-1.0}
export TCCG_WEIGHT_PG=${TACG_PG:-0}
export TCCG_STE_GRAD_SCALE=${TCCG_STE_GRAD_SCALE:-1.0}
export TCCG_DISTANCE=${TCCG_DISTANCE:-js}

# ====== 多机多卡环境变量 ======
export NNODES=$WORLD_SIZE
export NODE_RANK=$RANK
export NPROC_PER_NODE=8

echo "NNODES: $NNODES, NODE_RANK: $NODE_RANK, MASTER_ADDR: $MASTER_ADDR, MASTER_PORT: $MASTER_PORT"

# ====== 工作目录 ======
cd ${PROJECT_ROOT}

# ====== PYTHONPATH: 确保 tacg 模块可导入 ======
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

# ====== 自动 patch: decord 多进程死锁超时兜底 ======
SCRIPT_DIR="${PROJECT_ROOT}/scripts/train"
python3 "${SCRIPT_DIR}/patch_decord_timeout.py"

# ====== 自动 patch: 禁止音频截断到30s ======
# NOTE: this rewrites a file inside your transformers installation. It is
# intentionally opt-in; set APPLY_AUDIO_TRUNC_PATCH=1 to enable. Prefer
# running in a dedicated venv so you do not mutate a shared environment.
if [ "${APPLY_AUDIO_TRUNC_PATCH:-0}" = "1" ]; then
    PROC_FILE=$(python3 -c "import transformers.models.qwen2_5_omni.processing_qwen2_5_omni as m; print(m.__file__)" 2>/dev/null)
    if [ -n "$PROC_FILE" ] && ! grep -q 'truncation.*False' "$PROC_FILE" 2>/dev/null; then
        sed -i '/audio_kwargs.*padding.*True/a\        output_kwargs["audio_kwargs"]["truncation"] = False' "$PROC_FILE"
        echo "[PATCH] 已添加 truncation=False 到 $PROC_FILE"
    else
        echo "[PATCH] truncation=False 已存在或不适用，跳过"
    fi
else
    echo "[PATCH] 音频截断 patch 未启用 (APPLY_AUDIO_TRUNC_PATCH!=1)，跳过"
fi

# ====== 训练 ======
# Full 580k mixed corpus (grounding + general). Point TACG_FULL_DATA at your copy.
FULL_DATA=${TACG_FULL_DATA:-${PROJECT_ROOT}/data/sft/v8_grounding_aligned_fortis_53w/sft_train_all_tacg.jsonl}
if [ ! -f "${FULL_DATA}" ]; then
    echo "ERROR: full corpus not found: ${FULL_DATA}" >&2
    echo "       Download the full 580k corpus and set TACG_FULL_DATA." >&2
    exit 1
fi
CHECKPOINT_DIR="${OUTPUT_ROOT}/qwen25omni-3b-fortis-grounding-aligned-tacg-v8-multinode"

# TACG log 文件
export TCCG_LOG_FILE=${CHECKPOINT_DIR}/tacg_cycle_loss.jsonl

# 日志输出到 checkpoint 目录，方便查看进度
mkdir -p ${CHECKPOINT_DIR}
LOG_FILE="${CHECKPOINT_DIR}/train_node${NODE_RANK}.log"
echo "[$(date)] Node ${NODE_RANK} starting training, log: ${LOG_FILE}"

# 记录 TACG 配置
cat > ${CHECKPOINT_DIR}/tacg_config_node${NODE_RANK}.txt <<EOF
TACG Mixed Training Config
===========================
Date:              $(date '+%Y-%m-%d %H:%M:%S')
Node:              ${NODE_RANK}/${NNODES}
Model Type:        qwen2_5_omni_tccg
Dataset:           v8_grounding_aligned_fortis_53w (530k, TVG 125,904 with tccg_meta)
Strategy:          TVG → CE + cycle loss; Others → CE only

TACG Parameters:
  cycle_layers:    ${TCCG_CYCLE_LAYERS}
  gaussian_sigma:  ${TCCG_GAUSSIAN_SIGMA_RATIO}
  cycle_weight:    ${TCCG_WEIGHT}
  weight_tp:       ${TCCG_WEIGHT_TP}
  weight_tg:       ${TCCG_WEIGHT_TG}
  weight_pg:       ${TCCG_WEIGHT_PG}
  ste_grad_scale:  ${TCCG_STE_GRAD_SCALE}
  distance:        ${TCCG_DISTANCE}
EOF

# TACG register 脚本路径
TACG_REGISTER="${PROJECT_ROOT}/tacg/register_swift.py"

swift sft \
    --model ${MODEL_PATH} \
    --model_type qwen2_5_omni_tccg \
    --template qwen2_5_omni_tccg \
    --dataset "${FULL_DATA}" \
    --split_dataset_ratio 0.001 \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --freeze_vit true \
    --freeze_aligner true \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2.5e-5 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing true \
    --attn_impl flash_attn \
    --max_length 16384 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --eval_steps 500 \
    --save_steps 500 \
    --save_total_limit 1 \
    --save_only_model true \
    --logging_steps 5 \
    --output_dir ${CHECKPOINT_DIR} \
    --deepspeed zero2 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 16 \
    --lazy_tokenize true \
    --external_plugins "${TACG_REGISTER}" "${SCRIPT_DIR}/patch_audio_chunk_align_train.py" \
    2>&1 | tee -a ${LOG_FILE}

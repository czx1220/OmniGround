#!/bin/bash
# Qwen2.5-Omni-3B TACG 训练 + 音频 chunk 对齐 patch (swift sft + DeepSpeed ZeRO-2)
# 硬件: A100-80G
# 数据: AVID + LongVALE TVG (1w subset)
# Loss: L_CE + λ_tp·D_tp(TAD,PTD) + λ_tg·D_tg(TAD,GTD) + λ_pg·D_pg(PTD,GTD)
# 区别: 在 run_tacg_v2_1w_sft.sh 基础上加载 patch_audio_chunk_align_train
#
# 用法: bash run_tacg_v2_1w_sft_aligned.sh [--gpus 0,1,2] [--weight 0.05] [--tp 0.5] [--tg 2.0] [--pg 3.0] [--tag A]
#         [--distance js|w1]
#         [--dist-tp js|w1]
#         [--dist-tg js|w1]
#         [--dist-pg js|w1]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
: "${MODEL_PATH:?Set MODEL_PATH to the base-model directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to the training output directory}"

# ====== 命令行参数解析 ======
GPUS="0,1,2,3,4,5,6,7"
TACG_W=0.1
TACG_TP=1.0
TACG_TG=1.0
TACG_PG=1.0
TAG=""
STE_SCALE=""
DISTANCE="js"
DISTANCE_TP=""
DISTANCE_TG=""
DISTANCE_PG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)      GPUS="$2";         shift 2 ;;
        --weight)    TACG_W="$2";       shift 2 ;;
        --tp)        TACG_TP="$2";      shift 2 ;;
        --tg)        TACG_TG="$2";      shift 2 ;;
        --pg)        TACG_PG="$2";      shift 2 ;;
        --tag)       TAG="$2";          shift 2 ;;
        --ste-scale) STE_SCALE="$2";    shift 2 ;;
        --distance)  DISTANCE="$2";     shift 2 ;;
        --dist-tp)   DISTANCE_TP="$2";  shift 2 ;;
        --dist-tg)   DISTANCE_TG="$2";  shift 2 ;;
        --dist-pg)   DISTANCE_PG="$2";  shift 2 ;;
        *)           echo "Unknown arg: $1"; exit 1 ;;
    esac
done

NUM_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
SUFFIX="${TAG:+${TAG}-}$(date +%Y%m%d_%H%M%S)"
CHECKPOINT_DIR="${OUTPUT_ROOT}/qwen25omni-3b-tacg-v2-1w-${SUFFIX}"

echo "=== TACG Training Config (Aligned) ==="
echo "GPUs: ${GPUS} (${NUM_GPUS} cards)"
echo "Weights: w=${TACG_W} tp=${TACG_TP} tg=${TACG_TG} pg=${TACG_PG} ste_scale=${STE_SCALE:-1.0}"
echo "Distance: default=${DISTANCE} tp=${DISTANCE_TP:-${DISTANCE}} tg=${DISTANCE_TG:-${DISTANCE}} pg=${DISTANCE_PG:-${DISTANCE}}"
echo "Output: ${CHECKPOINT_DIR}"
echo "======================================="

# ====== 环境变量 ======
export NPROC_PER_NODE=${NUM_GPUS}
export CUDA_VISIBLE_DEVICES=${GPUS}
export MAX_PIXELS=1003520
export VIDEO_MAX_PIXELS=50176
export FPS_MAX_FRAMES=120
export FORCE_QWENVL_VIDEO_READER=decord
export USE_AUDIO_IN_VIDEO=true
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
export OMP_NUM_THREADS=16
export NUMEXPR_MAX_THREADS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ====== TACG 参数 ======
export TCCG_CYCLE_LAYERS=27
export TCCG_GAUSSIAN_SIGMA_RATIO=0.15
export TCCG_WEIGHT=${TACG_W}
export TCCG_WEIGHT_TP=${TACG_TP}
export TCCG_WEIGHT_TG=${TACG_TG}
export TCCG_WEIGHT_PG=${TACG_PG}
export TCCG_STE_GRAD_SCALE=${STE_SCALE:-1.0}
export TCCG_DISTANCE=${DISTANCE}
[[ -n "${DISTANCE_TP}" ]] && export TCCG_DISTANCE_TP=${DISTANCE_TP}
[[ -n "${DISTANCE_TG}" ]] && export TCCG_DISTANCE_TG=${DISTANCE_TG}
[[ -n "${DISTANCE_PG}" ]] && export TCCG_DISTANCE_PG=${DISTANCE_PG}
export TCCG_LOG_FILE=${CHECKPOINT_DIR}/tacg_cycle_loss.jsonl

# ====== 记录超参数 ======
mkdir -p ${CHECKPOINT_DIR}
cat > ${CHECKPOINT_DIR}/hparams.txt <<EOF
TACG Training Hyperparameters (Aligned)
========================================
Date:                $(date '+%Y-%m-%d %H:%M:%S')
Tag:                 ${TAG:-none}
GPUs:                ${GPUS} (${NUM_GPUS} cards)
Model:               ${MODEL_PATH}
Dataset:             tacg_v2_avid_longvale_tvg_1w (10k samples)

TACG Parameters:
  cycle_layers:      27
  gaussian_sigma:    0.15
  cycle_weight:      ${TACG_W}
  weight_tp:         ${TACG_TP}
  weight_tg:         ${TACG_TG}
  weight_pg:         ${TACG_PG}
  ste_grad_scale:    ${STE_SCALE:-1.0}
  distance:          ${DISTANCE}
  distance_tp:       ${DISTANCE_TP:-${DISTANCE}}
  distance_tg:       ${DISTANCE_TG:-${DISTANCE}}
  distance_pg:       ${DISTANCE_PG:-${DISTANCE}}
  ptd_mode:          ${TCCG_PTD_MODE:-round}
  soft_expectation:  ${TCCG_SOFT_EXPECTATION:-false}

Training Parameters:
  learning_rate:     2.5e-5
  batch_size:        1
  grad_accum:        2
  epochs:            1
  warmup_ratio:      0.05
  scheduler:         cosine
  max_length:        16384
  deepspeed:         zero2
  freeze_vit:        true
  freeze_aligner:    true
  audio_chunk_align: true
EOF

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TACG_REGISTER="${PROJECT_ROOT}/tacg/register_swift.py"

# 10k TVG ablation split. Override with TACG_ABLATION_DATA if you download the full corpus.
ABLATION_DATA=${TACG_ABLATION_DATA:-${PROJECT_ROOT}/data/tacg_ablation_train.jsonl}
if [ ! -f "${ABLATION_DATA}" ]; then
    echo "ERROR: ablation data not found: ${ABLATION_DATA}" >&2
    exit 1
fi

swift sft \
    --model ${MODEL_PATH} \
    --model_type qwen2_5_omni_tccg \
    --template qwen2_5_omni_tccg \
    --external_plugins "${TACG_REGISTER}" "${SCRIPT_DIR}/patch_audio_chunk_align_train.py" \
    --dataset "${ABLATION_DATA}" \
    --split_dataset_ratio 0.01 \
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
    --lazy_tokenize true

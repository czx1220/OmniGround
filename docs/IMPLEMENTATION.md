# OmniGround / TACG — Code

Code accompanying the paper *OmniGround*, which introduces **TACG** (Temporal
Attention-Consistency Grounding), a training objective that supervises the consistency
among a model's internal temporal attention, its predicted timestamps, and the ground
truth. TACG adds no parameters and is removed at inference. This release contains the
core TACG loss, the training scripts (ablation and full model), the evaluation scripts
for the paper's benchmarks, and the ablation training split.

> The full training annotations and OmniGround-7B checkpoint are linked in the [main README](../README.md). See [release notes](RELEASE_NOTES.md) for unavailable components and environment caveats.

## Layout
```
tacg/                         core TACG implementation (config, model, Swift registration)
scripts/train/
  run_tacg_ablation.sh        single-node TACG ablation training (10k TVG split)
  run_tacg_full_multinode.sh  full-model TACG training (multi-node)
  convert_data_tacg.py        builds the grounding data (adds the tccg_meta field)
  patch_audio_chunk_align_train.py, patch_decord_timeout.py   training-time patches
scripts/eval/
  run_eval_charades_sta_tvg.sh          Charades-STA TVG
  run_eval_activitynet_captions_tvg.sh  ActivityNet-Captions TVG
  run_eval_avid_longvale_tvg.sh         AVID-TVG and LongVALE-TVG
  run_eval_dailyomni_worldsense_aligned.sh   DailyOmni / WorldSense
  *_vllm.py, run_with_audio_align.py, patch_vllm_*.py   eval harness + patches
scripts/analysis/
  extract_prefill_attention.py   dump last-prefill-token → audio-visual attention
  analyze_attention_gap.py       Table 1 (mIoU + Attn. wins†)
  plot_gt_aligned_gap.py         Figure 2 (GT-aligned overlay)
  README.md                      how the temporal-generation-gap analysis is run
data/
  tacg_ablation_train.jsonl   10,000-sample TVG split used for the ablations
```

## Naming note
The Python package is named `tacg`. A few tokens deliberately keep the original
`tacg` spelling because they are runtime/data/checkpoint contracts, not branding:
the registered `model_type` `qwen2_5_omni_tccg`, the `TCCG_*` environment variables,
the `tccg_meta` data field, and the corresponding class names. Keeping them ensures
released checkpoints and data files load unchanged.

## Environment
Python 3.10, PyTorch 2.8 (CUDA 12.8), `transformers` 4.57.0, `ms-swift` 4.2.0,
`deepspeed` 0.17.2, `accelerate` 1.13.0, `peft` 0.15.0, `flash-attn` 2.8.1,
and `vllm` 0.10.2 for inference/evaluation.

## Paths and data
All internal paths are replaced with placeholders. Before running, set:
`PROJECT_ROOT` (this repo), `MODEL_PATH` (Qwen2.5-Omni-3B), `DATA_ROOT`,
`VIDEO_ROOT`, and `OUTPUT_ROOT`. Video files are **not** included; the data JSON stores
dataset-relative paths such as `AVID/...` and `LongVALE/...`, which are resolved under
`VIDEO_ROOT`. Only the 10k ablation split is bundled here; the full 580k-sample corpus
(190k grounding + 390k general) is released separately.

## Usage
```bash
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH   # so `tacg` is importable

# Ablation training (single node)
bash scripts/train/run_tacg_ablation.sh

# Full training (multi-node scheduler)
bash scripts/train/run_tacg_full_multinode.sh

# Evaluation
bash scripts/eval/run_eval_avid_longvale_tvg.sh <checkpoint> <output_dir> <gpu0> <gpu1>
```
TACG behaviour is controlled by environment variables read in `tacg/register_swift.py`:
`TCCG_CYCLE_LAYERS` (default 27), `TCCG_GAUSSIAN_SIGMA_RATIO` (0.15),
`TCCG_WEIGHT` (overall), and the per-edge `TCCG_WEIGHT_TP`, `TCCG_WEIGHT_TG`,
`TCCG_WEIGHT_PG`, plus `TCCG_DISTANCE` (`js` or `w1`).

## Full-model TACG configuration
Attention layer 27, Gaussian σ = 0.15 × segment width, and the effective per-edge
weights used by the final model: λ_tp = 0.05 (attn–pred, W1), λ_tg = 0.0125 (attn–GT, JS),
λ_pg = 0.15 (pred–GT, W1).

<div align="center">

# OmniGround

### Strengthening Omni-Modal Temporal Grounding via Attention-Consistency Training

[![arXiv](https://img.shields.io/badge/arXiv-2610.25929-b31b1b.svg)](https://arxiv.org/abs/2610.25929)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://arxiv.org/abs/2610.25929)
[![Training Data](https://img.shields.io/badge/ModelScope-580K%20Training%20Data-6246EA.svg)](https://modelscope.cn/datasets/czx13927247324/OmniGround_580k_train_set)
[![Model](https://img.shields.io/badge/ModelScope-OmniGround%207B-6246EA.svg)](https://modelscope.cn/models/czx13927247324/OmniGround_7B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**Zixuan Chen**, Depeng Wang, Hao Lin, Ke Xu, Ya Guo, Huijia Zhu*, Tanfeng Sun, Xinghao Jiang*

(* Corresponding authors)

[Paper](https://arxiv.org/abs/2610.25929) · [PDF](https://arxiv.org/pdf/2610.25929) · [Citation](#citation)

</div>

## Overview

**OmniGround** improves temporal grounding in omni-modal language models. The model's internal attention often localizes an event more accurately than its generated timestamps: a **temporal generation gap**. We introduce **Temporal Attention-Consistency Grounding (TACG)** to align internal temporal attention, predicted timestamps, and ground-truth intervals during post-training.

<p align="center">
  <a href="assets/figures/overview.pdf"><img src="assets/figures/overview.png" alt="OmniGround overview" width="100%"></a>
</p>

*OmniGround closes the temporal generation gap while preserving a general-purpose omni-modal interface.*

### Highlights

- **Attention as temporal evidence:** use the model's internal audio-visual attention to improve localization.
- **Three-way consistency:** align attention–prediction, attention–ground truth, and prediction–ground truth.
- **580K-sample training mixture:** combine reconstructed temporal tasks with general omni-modal instructions in the paper.
- **Strong temporal grounding:** the paper reports **37.5 mIoU on LongVALE** and **35.7 mIoU on UnAV-100**, while retaining general audio-visual capabilities.

## News

- **[2026/12/03]** Code is now publicly available.
- **[2026/12/01]** 🎉 Congratulations! **OmniGround** has been accepted to **AAAI 2027**!
- **[2026/10]** Paper released on arXiv.

## Method

<p align="center">
  <a href="assets/figures/method.pdf"><img src="assets/figures/method.png" alt="OmniGround method" width="100%"></a>
</p>

*TACG jointly aligns temporal attention, predicted timestamps, and ground-truth intervals during post-training.*

## Release Contents

| Component | Status |
| --- | --- |
| TACG model, loss, and SWIFT registration | Included |
| Single-node ablation and multi-node training launchers | Included |
| Attention analysis and benchmark evaluation scripts | Included |
| 10,000-sample ablation annotation split | Included; videos are external |
| Full 580K training annotations | [ModelScope dataset](https://modelscope.cn/datasets/czx13927247324/OmniGround_580k_train_set) |
| OmniGround-7B checkpoint | [ModelScope model](https://modelscope.cn/models/czx13927247324/OmniGround_7B) |
| OmniGround-3B checkpoint | Not currently linked |
| Original inference audio-alignment / truncation patches | Missing from the supplied package; see [release notes](docs/RELEASE_NOTES.md) |

The paper's results are reported results, not fresh benchmarks performed by this repository release.

## Getting Started

### 1. Environment

Use a **Linux CUDA server**. Training uses multiple GPUs; the original setup uses A100-80GB GPUs. Create a dedicated Python 3.10 environment before installing dependencies:

```bash
git clone https://github.com/czx1220/OmniGround.git
cd OmniGround
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.1 --no-build-isolation
```

The supplied training environment specifies PyTorch 2.8 / CUDA 12.8, Transformers 4.57.0, and ms-swift 4.2.0. Install a CUDA-compatible PyTorch build. Keep vLLM evaluation in a separate environment: the original README lists vLLM 0.10.2, while a bundled patch targets 0.17.0; this release does **not** provide a verified single evaluation dependency lock.

### 2. Download data and weights on your GPU server

| Resource | Repository |
| --- | --- |
| Training annotations | [czx13927247324/OmniGround_580k_train_set](https://modelscope.cn/datasets/czx13927247324/OmniGround_580k_train_set) |
| OmniGround-7B weights | [czx13927247324/OmniGround_7B](https://modelscope.cn/models/czx13927247324/OmniGround_7B) |

The training annotation repository and model weights are hosted separately from this code. Raw source videos remain external resources.

```bash
# Run on the server where you will train/evaluate.
python -m pip install modelscope
modelscope download --dataset czx13927247324/OmniGround_580k_train_set \
    --local_dir /path/to/server/data/OmniGround_580k_train_set
modelscope download --model czx13927247324/OmniGround_7B \
    --local_dir /path/to/server/models/OmniGround_7B
```

### 3. Prepare data

`data/tacg_ablation_train.jsonl` contains 10,000 examples with `messages`, `videos`, and `tccg_meta`. Video paths are relative, e.g. `AVID/train_7239/...mp4` and `LongVALE/...mp4`. Obtain the corresponding datasets from their original providers and keep their directory structure under a server-side video root. See [AVID-Bench](https://github.com/czx1220/AVID-bench) for AVID.

Convert relative video paths before training; setting `VIDEO_ROOT` alone does not rewrite the JSONL:

```bash
export PROJECT_ROOT="$PWD"
export VIDEO_ROOT=/path/to/server/videos
export MODEL_PATH=/path/to/Qwen2.5-Omni-3B
export OUTPUT_ROOT=/path/to/server/outputs
python scripts/train/prepare_video_paths.py     --input data/tacg_ablation_train.jsonl     --video-root "$VIDEO_ROOT"     --output "$OUTPUT_ROOT/data/ablation.jsonl"
export TACG_ABLATION_DATA="$OUTPUT_ROOT/data/ablation.jsonl"
```

No videos, model weights, or full training corpus are downloaded automatically.

## Training

### Ablation training

```bash
bash scripts/train/run_tacg_ablation.sh --gpus 0,1,2,3,4,5,6,7
```

### Full-corpus training

Prepare the full mixed corpus separately and configure distributed rendezvous variables on **each node**. Here `WORLD_SIZE` is the number of nodes and `RANK` is the node rank expected by this launcher:

```bash
export TACG_FULL_DATA=/path/to/full_training.jsonl
export WORLD_SIZE=4
export RANK=0
export MASTER_ADDR=your-master-host
export MASTER_PORT=29500

# Effective weights: attention–prediction 0.05,
# attention–GT 0.0125, prediction–GT 0.15.
TACG_W=0.05 TACG_TP=1 TACG_TG=0.25 TACG_PG=3 TCCG_DISTANCE_TP=w1 TCCG_DISTANCE_TG=js TCCG_DISTANCE_PG=w1 bash scripts/train/run_tacg_full_multinode.sh
```

The original multi-node launcher's defaults select a TG-only configuration; use explicit weights for the full objective. Runtime names such as `qwen2_5_omni_tccg`, `TCCG_*`, and `tccg_meta` are retained for compatibility with data and checkpoints.

## Evaluation and Analysis

Evaluation scripts under `scripts/eval/` cover Charades-STA, ActivityNet-Captions, AVID, LongVALE, DailyOmni, and WorldSense. Set their annotation/video arguments explicitly; remaining `<PLACEHOLDER>` defaults are configuration templates.

Example of the standalone **vision-only** Charades evaluator in a compatible vLLM environment:

```bash
python scripts/eval/eval_qwen25omni_charades_sta_tvg_vllm.py     --model_path /path/to/inference_compatible_checkpoint     --qa_json /path/to/charades_sta_test.json     --video_dir /path/to/Charades-STA     --output_dir /path/to/results/charades
```

The audio-aligned shell launchers need the two missing original patches listed in the [release notes](docs/RELEASE_NOTES.md). They fail early instead of silently running a different inference configuration. No standalone UnAV-100 evaluator is included.

For attention extraction, temporal-gap statistics, and visualizations, follow [the analysis guide](scripts/analysis/README.md).

## Repository Structure

```text
OmniGround/
├── tacg/                  # TACG model, configuration, SWIFT registration
├── scripts/train/         # Data preparation and training
├── scripts/eval/          # Benchmark evaluation and runtime patches
├── scripts/analysis/      # Attention extraction and gap analysis
├── data/                  # 10K ablation annotation split
├── docs/                  # Implementation details and release scope
├── requirements.txt
└── CITATION.bib
```

## Citation

If you use this code or build on this work, please cite our **AAAI 2027** paper. This is an accepted, forthcoming conference citation; volume, pages, and the proceedings DOI will be added when published. The linked arXiv version is available for reading.

```bibtex
@inproceedings{chen2027omniground,
  title={OmniGround: Strengthening Omni-Modal Temporal Grounding via Attention-Consistency Training},
  author={Chen, Zixuan and Wang, Depeng and Lin, Hao and Xu, Ke and Guo, Ya and Zhu, Huijia and Sun, Tanfeng and Jiang, Xinghao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  note={Accepted, to appear},
  url={https://arxiv.org/abs/2610.25929}
}
```

## License

Source code is released under the [Apache 2.0 License](LICENSE). External datasets, media, pretrained models, and dependencies remain subject to their respective licenses. Dataset annotations included or referenced here do not grant rights to redistribute the underlying media.

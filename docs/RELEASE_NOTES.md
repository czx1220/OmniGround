# Initial code release

This release contains the author-supplied TACG implementation, training and evaluation scripts, attention analyses, and 10,000 ablation annotations. The original implementation notes are retained in `IMPLEMENTATION.md`; this file and the top-level README describe the current public package.

## Availability and reproducibility

- Full mixed training annotations and OmniGround-7B weights are linked on ModelScope from the main README. They are not bundled in Git. Raw videos remain external; an OmniGround-3B checkpoint URL is not provided.
- `scripts/eval/patch_audio_chunk_align.py` and `scripts/eval/patch_truncation.sh` are referenced by the original evaluation wrappers but absent from the supplied archive. The wrappers stop before modifying checkpoints if a required patch is absent. The training-side audio patch is a different component and has not been substituted for the missing inference patch.
- The package includes no standalone UnAV-100 evaluator.
- The original notes specify vLLM 0.10.2, but `patch_vllm_audio_in_video.py` targets 0.17.0. Evaluation environment compatibility needs verification on the intended GPU server.
- The multi-node launcher retains its original TG-only defaults. The README provides explicit weights for the full three-edge objective. Older internal dataset labels in the launcher are historical names, not a claim that the full corpus is bundled here.
- GPU training, inference, and paper metrics have not been rerun for this packaging release.

## Packaging fixes

- Correct the multi-node training script directory to `scripts/train`.
- Resolve SWIFT registration against the repository root and validate required training paths.
- Remove a private-layout PATH assumption; activate Conda only when CONDA_ROOT is provided.
- Add a standard-library utility to materialize server-side video paths without downloading data.
- Add public documentation, paper citations, dependency notes, ignore rules, and Apache-2.0 licensing.

Core model, loss, attention extraction, and evaluation metric implementations are unchanged.

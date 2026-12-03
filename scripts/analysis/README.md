# Analysis scripts — temporal generation gap

Code for the paper's preliminary analysis (Table 1, Figure 2): the model's internal
temporal attention localizes the target moment more accurately than the timestamps it
generates. The attention signal analysed here is the same last-prefill-token →
audio-visual-token attention that TACG optimises during training.

## Pipeline

```
manifest.jsonl ──► extract_prefill_attention.py ──► <out>/samples/*.pt + metadata.json
                                                          │
                          ┌───────────────────────────────┴───────────────────────────┐
                          ▼                                                            ▼
              analyze_attention_gap.py                                    plot_gt_aligned_gap.py
              (mIoU + Attn. wins† = Table 1)                               (GT-aligned overlay = Figure 2)
```

## 1. Build a manifest

One JSON object per line. `video` is resolved against `--video_root`:

```json
{"qa_id": "avid_0001", "video": "AVID/bench/qa/xxx.mp4",
 "query": "The video is 120.0 seconds long. Locate ... Respond with ONLY ... [start, end]",
 "gt_start": 12.5, "gt_end": 28.3, "duration": 120.0}
```

Optional `pred_start`/`pred_end` carry the model's generated interval; alternatively pass
`--pred_jsonl` (a `results.jsonl` from the eval harness, joined by `qa_id`).

The paper uses a **fixed random subset of 500 examples** per benchmark; sample once and
reuse for every model / dataset statistic.

## 2. Extract attention

```bash
python scripts/analysis/extract_prefill_attention.py \
    --model_path /path/to/Qwen2.5-Omni-3B \
    --manifest manifest.jsonl --video_root /path/to/videos \
    --out_dir results/analysis/base_500 \
    --layers all        # or e.g. 24,27,30 ; paper uses layer 27 for Qwen2.5-Omni-3B
```

Writes `metadata.json` + `samples/<qa_id>.pt` (tensor `attn_lasttoken_to_video`,
shape `[L,H,1,K]`).

## 3. Gap statistics (Table 1)

I_att = shortest contiguous window covering `--topp` (default 50%) of the attention mass.

```bash
python scripts/analysis/analyze_attention_gap.py \
    --dir results/analysis/base_500 --layers 24 36 --topp 0.5 \
    --out results/analysis/base_500/gap.json
```

Prints `mIoU` (mean IoU of the generated interval vs GT) and `Attn. wins†` (fraction of
**non-tied** samples where the attention interval beats the prediction).

## 4. GT-aligned overlay (Figure 2)

```bash
python scripts/analysis/plot_gt_aligned_gap.py \
    --dir results/analysis/base_500 --layer 27 --iou_max 0.5 \
    --out results/analysis/fig2_base.png
```

## Notes

- `analyze_attention_gap.py` and `plot_gt_aligned_gap.py` use per-layer normalized
  attention (so high-mass layers do not dominate) and zero the t=0 attention-sink bin by
  default (`--drop_sink 1`). Sweep `--layers`, `--topp`, `--drop_sink` for the appendix
  sensitivity tables.
- `_compute_tad_from_hidden_states` in `tacg/modeling_tacg.py` is the training-side twin
  of the extraction here; the M-RoPE handling is copied so the analysed signal matches
  what TACG trains on.

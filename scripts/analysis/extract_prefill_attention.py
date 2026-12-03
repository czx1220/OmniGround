#!/usr/bin/env python3
"""
Extract the prefill last-token attention to audio-visual tokens.

This is the data-extraction half of the "temporal generation gap" analysis in the
paper (Table 1 / Figure 2): for each sample we ask the model the grounding question
(prompt ends right before the answer), take a single forward pass, and record

    attention of the LAST prefill token  ->  every video token
                                                 (one row per layer / head)

at each transformer layer. Everything downstream (I_att extraction, IoU statistics,
GT-aligned plotting) consumes the ``.pt`` files written here.

The attention hook applies M-RoPE exactly like the TCCG training TAD path
(``tacg/modeling_tacg.py:_compute_tad_from_hidden_states``) so that the analysed
signal is the same one TACG optimises.

Manifest format (JSONL, one object per line):
    {"qa_id": "avid_0001",
     "video": "AVID/bench/qa/xxx.mp4",        # resolved against --video_root
     "query": "Locate the time segment ...",   # user text WITHOUT the <video> tag
     "gt_start": 12.5, "gt_end": 28.3, "duration": 120.0}

Optional per-line fields ``pred_start`` / ``pred_end`` (or pass ``--pred_jsonl`` to
join predictions by ``qa_id``); they are only carried into metadata for convenience.

Usage:
    python scripts/analysis/extract_prefill_attention.py \
        --model_path /path/to/Qwen2.5-Omni-3B \
        --manifest data/analysis/avid_500.jsonl \
        --video_root /path/to/videos \
        --out_dir results/analysis/base_500 \
        --layers 24,25,26,27,28,29,30,31,32,33,34,35
"""

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Media loading (mirrors the eval harness so sample counts match)
# ---------------------------------------------------------------------------

def load_video_frames(video_path, fps=2.0, max_frames=120, max_pixels=50176):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video: {video_path}")
    num_frames = max(int(total_frames / native_fps * fps), 4)
    if num_frames <= 20:
        step = native_fps / fps
        indices = [int(i * step) for i in range(num_frames) if int(i * step) < total_frames]
    else:
        num_frames = min(num_frames, max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted: {video_path}")
    h, w = frames[0].shape[:2]
    if h * w > max_pixels:
        scale = math.sqrt(max_pixels / (h * w))
        new_h = max(int(h * scale / 28) * 28, 28)
        new_w = max(int(w * scale / 28) * 28, 28)
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
    return np.array(frames)


def load_audio_from_video(video_path, sampling_rate=16000):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ['ffmpeg', '-y', '-i', video_path, '-vn', '-acodec', 'pcm_s16le',
             '-ar', str(sampling_rate), '-ac', '1', tmp_path],
            capture_output=True, check=True)
        with wave.open(tmp_path, 'rb') as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()),
                                 dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Attention hook: last prefill token -> all media tokens, with M-RoPE
# ---------------------------------------------------------------------------

class AttentionHook:
    """Capture q·k^T (post-RoPE, pre-softmax) for `query_positions` vs `key_positions`.

    Registered on each target decoder layer's ``self_attn``. Reuses the QK projections
    and the ``position_embeddings`` kwarg that Qwen2.5-Omni passes into the layer, so
    the scores match the model's real attention (including multimodal RoPE).
    """

    def __init__(self, target_layers, query_positions, key_positions,
                 num_heads, num_kv_heads, head_dim):
        self.target_layers = set(target_layers)
        self.query_positions = torch.tensor(query_positions, dtype=torch.long)
        self.key_positions = torch.tensor(key_positions, dtype=torch.long)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.attention_scores = {}
        self.handles = []

    @staticmethod
    def _apply_mrope(x, cos, sin, mrope_section):
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            apply_multimodal_rotary_pos_emb,
        )
        return apply_multimodal_rotary_pos_emb(x, x, cos, sin, mrope_section)[0]

    def hook_fn(self, layer_idx):
        def fn(module, args, kwargs, output):
            hidden = args[0] if args else kwargs.get('hidden_states')
            if hidden is None:
                return
            bsz, seq_len, _ = hidden.shape
            q = module.q_proj(hidden).view(
                bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = module.k_proj(hidden).view(
                bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.num_kv_heads != self.num_heads:
                k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

            qp = self.query_positions.to(hidden.device)
            kp = self.key_positions.to(hidden.device)
            q_slice = q[:, :, qp, :]
            k_slice = k[:, :, kp, :]

            # M-RoPE, if the layer received position_embeddings (3 sections: t/h/w).
            pos_emb = kwargs.get('position_embeddings')
            rope = getattr(module, 'rope_scaling', None) or {}
            mrope_section = rope.get('mrope_section') if isinstance(rope, dict) else None
            if pos_emb is not None and mrope_section is not None:
                cos, sin = pos_emb                       # [3, B, S, D]
                q_cos, q_sin = cos[:, :, qp, :], sin[:, :, qp, :]
                k_cos, k_sin = cos[:, :, kp, :], sin[:, :, kp, :]
                q_slice = self._apply_mrope(q_slice, q_cos, q_sin, mrope_section)
                k_slice = self._apply_mrope(k_slice, k_cos, k_sin, mrope_section)

            scores = torch.matmul(q_slice, k_slice.transpose(-2, -1)) / math.sqrt(self.head_dim)
            self.attention_scores[layer_idx] = torch.softmax(scores, dim=-1)[0].half().cpu()
        return fn

    def register(self, model):
        for layer_idx in self.target_layers:
            handle = model.layers[layer_idx].self_attn.register_forward_hook(
                self.hook_fn(layer_idx), with_kwargs=True)
            self.handles.append(handle)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def get_results(self):
        if not self.attention_scores:
            return None
        layers = sorted(self.attention_scores.keys())
        return torch.stack([self.attention_scores[l] for l in layers])   # [L,H,1,K]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_layers(spec, num_layers):
    if spec in (None, '', 'all'):
        return list(range(num_layers))
    return [int(x) for x in spec.split(',')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--manifest', required=True, help='JSONL with qa_id/video/query/gt/duration')
    ap.add_argument('--video_root', required=True, help='Video paths in the manifest resolve here')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--layers', default='all', help='"all" or comma list, e.g. 24,27,30')
    ap.add_argument('--pred_jsonl', default=None,
                    help='Optional results.jsonl to join pred_start/pred_end by qa_id')
    ap.add_argument('--limit', type=int, default=0, help='0 = all')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    samples_dir = out_dir / 'samples'
    samples_dir.mkdir(parents=True, exist_ok=True)

    pred_map = {}
    if args.pred_jsonl:
        for ln in open(args.pred_jsonl):
            d = json.loads(ln)
            pred_map[d['qa_id']] = d
        print(f'Loaded predictions for {len(pred_map)} samples from {args.pred_jsonl}')

    manifest = [json.loads(l) for l in open(args.manifest) if l.strip()]
    if args.limit:
        manifest = manifest[:args.limit]

    print(f'Loading model from {args.model_path} ...')
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map='auto',
        trust_remote_code=True, attn_implementation='flash_attention_2')
    model.eval()
    thinker = model.thinker
    device = next(thinker.parameters()).device

    text_config = thinker.config.text_config
    num_heads = text_config.num_attention_heads
    num_kv_heads = text_config.num_key_value_heads
    head_dim = text_config.hidden_size // num_heads
    layer_list = parse_layers(args.layers, text_config.num_hidden_layers)
    print(f'heads={num_heads} kv_heads={num_kv_heads} head_dim={head_dim} layers={layer_list}')

    default_system = (
        'You are Qwen, a virtual human developed by the Qwen Team, Alibaba '
        'Group, capable of perceiving auditory and visual inputs, as well as '
        'generating text and speech.')
    video_id_token = tokenizer.convert_tokens_to_ids('<|VIDEO|>')

    metadata = []
    t0 = time.time()
    for idx, m in enumerate(manifest):
        qa_id = m['qa_id']
        video_path = m['video']
        if not os.path.isabs(video_path):
            video_path = os.path.join(args.video_root, video_path)
        if not os.path.exists(video_path):
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: video not found')
            continue

        try:
            frames = [Image.fromarray(f) for f in load_video_frames(video_path)]
            audio = load_audio_from_video(video_path)
        except Exception as e:
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: media load error: {e}')
            continue

        conversation = [
            {'role': 'system', 'content': [{'type': 'text', 'text': default_system}]},
            {'role': 'user', 'content': [
                {'type': 'video', 'video': frames, 'min_pixels': 784},
                {'type': 'text', 'text': '<video>\n' + m['query']},
            ]},
        ]

        try:
            from qwen_omni_utils import process_mm_info
            text = processor.apply_chat_template(conversation, tokenize=False,
                                                 add_generation_prompt=True)
            _, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            inputs = processor(text=text, audio=[audio], images=images, videos=videos,
                               return_tensors='pt', padding=True, use_audio_in_video=True)
            inputs = inputs.to(device).to(thinker.dtype)
        except Exception as e:
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: process error: {e}')
            continue

        ids = inputs['input_ids'][0].tolist()
        video_positions = [i for i, tid in enumerate(ids) if tid == video_id_token]
        grid = inputs.get('video_grid_thw')
        if not video_positions or grid is None:
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: no video tokens')
            continue

        last_pos = len(ids) - 1
        T, H, W = [int(v) for v in grid[0].tolist()]

        hook = AttentionHook(layer_list, [last_pos], video_positions,
                             num_heads, num_kv_heads, head_dim)
        hook.register(thinker.model)
        try:
            with torch.no_grad():
                thinker(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask'),
                    pixel_values=inputs.get('pixel_values'),
                    pixel_values_videos=inputs.get('pixel_values_videos'),
                    image_grid_thw=inputs.get('image_grid_thw'),
                    video_grid_thw=grid,
                    input_features=inputs.get('input_features'),
                    feature_attention_mask=inputs.get('feature_attention_mask'),
                    return_dict=True)
        except Exception as e:
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: forward error: {e}')
            hook.remove()
            del inputs
            torch.cuda.empty_cache()
            continue
        attn = hook.get_results()
        hook.remove()

        if attn is None:
            print(f'[{idx+1}/{len(manifest)}] SKIP {qa_id}: no attention captured')
            del inputs
            torch.cuda.empty_cache()
            continue

        pt_path = samples_dir / f'{qa_id}.pt'
        torch.save({'attn_lasttoken_to_video': attn}, pt_path)

        pred = pred_map.get(qa_id, {})
        metadata.append({
            'qa_id': qa_id,
            'video_path': video_path,
            'gt_start': float(m['gt_start']), 'gt_end': float(m['gt_end']),
            'duration': float(m['duration']),
            'pred_start': pred.get('pred_start', m.get('pred_start')),
            'pred_end': pred.get('pred_end', m.get('pred_end')),
            'pred_iou': pred.get('iou', m.get('pred_iou')),
            'seq_len': len(ids), 'last_token_pos': last_pos,
            'video_grid_thw': [T, H, W],
            'layers': layer_list,
            'pt_file': pt_path.name,
        })
        eta = (time.time() - t0) / (idx + 1) * (len(manifest) - idx - 1)
        print(f'[{idx+1}/{len(manifest)}] {qa_id} grid={T}x{H}x{W} '
              f'GT=[{m["gt_start"]:.1f},{m["gt_end"]:.1f}] ETA={eta/60:.0f}min')

        del inputs
        torch.cuda.empty_cache()

    (out_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f'\nDone: {len(metadata)} samples -> {out_dir}')


if __name__ == '__main__':
    main()

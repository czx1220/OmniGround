#!/usr/bin/env python3
"""
Patch: 训练侧长视频音频 chunk 对齐到视频 chunk + per-sample video_only 支持。

功能 1 (chunk 对齐):
  超过 60s 时视频被均匀采样为 max_frames=120 帧，但音频仍按固定
  tokens_per_chunk=50（2s×25tok/s）切 chunk，导致 audio chunk 数远多于
  video chunk 数，训练时 token 交错和 RoPE 位置编码都和推理侧不一致。
  修复：将 audio 均匀分成和 video 相同的 chunk 数。

功能 2 (per-sample video_only):
  数据中标记 "video_only": true 的样本（如 ActivityNet，无音频轨），训练时
  不提取音频、不生成 audio token，与推理行为一致。
  音频提取失败的样本也自动 fallback 到纯视频模式。

用法：训练脚本 --external_plugins 指定此文件，不改任何源码。
      数据 jsonl 中需要跳过音频的样本加 "video_only": true 字段。
"""

import numpy as np
import torch

from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniPreTrainedModelForConditionalGeneration
from swift.template.templates.qwen import Qwen2_5OmniTemplate


# ==================== 工具函数 ====================

_DEBUG_COUNTER_SWIFT = [0]
_DEBUG_COUNTER_ROPE = [0]


def _uniform_split(total, n_chunks):
    """将 total 个 token 均匀分成 n_chunks 份，返回每份大小的列表。"""
    if n_chunks <= 0 or total <= 0:
        return []
    base = total // n_chunks
    remainder = total % n_chunks
    return [base + (1 if i < remainder else 0) for i in range(n_chunks)]


def _needs_align(audio_len, n_video_chunks, tokens_per_chunk):
    """audio 总 token 数超过 video chunk 容量时需要对齐。"""
    return audio_len > n_video_chunks * tokens_per_chunk


# ==================== Patch 1: swift 模板 token 拼接 ====================

_orig_get_new_tokens = Qwen2_5OmniTemplate._get_new_tokens_use_audio_in_video


def _patched_get_new_tokens_use_audio_in_video(self, i, *, video_grid_thw, video_second_per_grid, audio_lengths,
                                               video_token_id, audio_token_id):
    """Patched: 长视频音频均匀分 chunk 对齐视频。"""
    merge_size = self.processor.image_processor.merge_size
    grid_thw = video_grid_thw[i]
    height = grid_thw[1] // merge_size
    width = grid_thw[2] // merge_size
    video_token_indices = torch.arange(grid_thw[0]).reshape(-1, 1, 1)
    video_token_indices = torch.broadcast_to(video_token_indices,
                                             (video_token_indices.shape[0], height, width)).reshape(-1)
    cur_second_per_grid = video_second_per_grid[i]
    video_token_indices = (video_token_indices * cur_second_per_grid * self.position_id_per_seconds)

    tokens_per_chunk = int(self.position_id_per_seconds * self.seconds_per_chunk)
    video_chunk_indexes = self.processor.get_chunked_index(video_token_indices, tokens_per_chunk)
    n_video_chunks = len(video_chunk_indexes)
    audio_len = int(audio_lengths[i])

    if _needs_align(audio_len, n_video_chunks, tokens_per_chunk):
        audio_chunk_sizes = _uniform_split(audio_len, n_video_chunks)
        if _DEBUG_COUNTER_SWIFT[0] < 10:
            _DEBUG_COUNTER_SWIFT[0] += 1
            print(f"[ALIGN-DEBUG swift] 触发对齐: "
                  f"audio_len={audio_len} > {n_video_chunks}×{tokens_per_chunk}={n_video_chunks*tokens_per_chunk}, "
                  f"n_video_chunks={n_video_chunks}, "
                  f"video_chunk_sizes={[c[1]-c[0] for c in video_chunk_indexes]}, "
                  f"audio_chunk_sizes={audio_chunk_sizes}")
        res = []
        added_audio = 0
        for j in range(n_video_chunks):
            video_seq_length = video_chunk_indexes[j][1] - video_chunk_indexes[j][0]
            res += video_token_id * video_seq_length
            a_size = audio_chunk_sizes[j]
            res += audio_token_id * a_size
            added_audio += a_size
        if added_audio < audio_len:
            res += audio_token_id * (audio_len - added_audio)
        return res
    else:
        if _DEBUG_COUNTER_SWIFT[0] < 10:
            _DEBUG_COUNTER_SWIFT[0] += 1
            print(f"[ALIGN-DEBUG swift] 无需对齐: "
                  f"audio_len={audio_len} <= {n_video_chunks}×{tokens_per_chunk}={n_video_chunks*tokens_per_chunk}")
        return _orig_get_new_tokens(self, i, video_grid_thw=video_grid_thw,
                                    video_second_per_grid=video_second_per_grid,
                                    audio_lengths=audio_lengths,
                                    video_token_id=video_token_id,
                                    audio_token_id=audio_token_id)


# ==================== Patch 2: M-RoPE 位置编码 ====================

_orig_get_rope_index = Qwen2_5OmniPreTrainedModelForConditionalGeneration.get_rope_index


def _patched_get_rope_index(
    self,
    input_ids=None,
    image_grid_thw=None,
    video_grid_thw=None,
    attention_mask=None,
    use_audio_in_video=False,
    audio_seqlens=None,
    second_per_grids=None,
):
    """Patched: 长视频时 M-RoPE 音频位置编码均匀对齐视频 chunk。"""

    if not use_audio_in_video:
        return _orig_get_rope_index(
            self, input_ids, image_grid_thw, video_grid_thw,
            attention_mask, use_audio_in_video, audio_seqlens, second_per_grids,
        )

    seconds_per_chunk = getattr(self.config, 'seconds_per_chunk', 2.0)
    position_id_per_seconds = getattr(self.config, 'position_id_per_seconds', 25)
    t_ntoken_per_chunk = int(position_id_per_seconds * seconds_per_chunk)

    _orig_chunked = self.get_chunked_index
    _call_count = [0]
    _last_video_chunks = [0]

    def _smart_chunked_index(token_indices, tokens_per_chunk, remove_index):
        _call_count[0] += 1
        is_audio_call = (_call_count[0] % 2 == 0)

        if is_audio_call:
            n_video_chunks = _last_video_chunks[0]
            audio_total = len(token_indices)
            if _needs_align(audio_total, n_video_chunks, tokens_per_chunk):
                chunk_sizes = _uniform_split(audio_total, n_video_chunks)
                result = []
                start = 0
                for s in chunk_sizes:
                    result.append((start, start + s))
                    start += s
                if _DEBUG_COUNTER_ROPE[0] < 10:
                    _DEBUG_COUNTER_ROPE[0] += 1
                    print(f"[ALIGN-DEBUG rope] 触发对齐: "
                          f"audio_total={audio_total} > {n_video_chunks}×{tokens_per_chunk}={n_video_chunks*tokens_per_chunk}, "
                          f"audio_chunk_sizes={chunk_sizes}")
                return result
            else:
                return _orig_chunked(token_indices, tokens_per_chunk, remove_index)
        else:
            result = _orig_chunked(token_indices, tokens_per_chunk, remove_index)
            _last_video_chunks[0] = len(result)
            return result

    self.get_chunked_index = _smart_chunked_index
    try:
        output = _orig_get_rope_index(
            self, input_ids, image_grid_thw, video_grid_thw,
            attention_mask, use_audio_in_video, audio_seqlens, second_per_grids,
        )
    finally:
        self.get_chunked_index = _orig_chunked

    # DEBUG: 验证 rope position_ids 的合法性
    if output is not None:
        position_ids = output[0] if isinstance(output, tuple) else output
        if isinstance(position_ids, torch.Tensor):
            import os
            rank = int(os.environ.get('LOCAL_RANK', 0))
            max_pos = position_ids.max().item()
            min_pos = position_ids.min().item()
            shape = position_ids.shape
            seq_len = input_ids.shape[-1] if input_ids is not None else 'N/A'
            if max_pos > 131072 or min_pos < 0:
                print(f"[ALIGN-DEBUG rope WARN] rank={rank} position_ids 异常! "
                      f"shape={shape}, min={min_pos}, max={max_pos}, seq_len={seq_len}, "
                      f"audio_seqlens={audio_seqlens}, "
                      f"video_grid_thw={video_grid_thw}", flush=True)
            elif _DEBUG_COUNTER_ROPE[0] <= 10:
                print(f"[ALIGN-DEBUG rope OK] rank={rank} position_ids "
                      f"shape={shape}, min={min_pos}, max={max_pos}, seq_len={seq_len}", flush=True)

    return output


# ==================== Patch 3: packing 超长保护 ====================

_orig_packing_row = Qwen2_5OmniTemplate.packing_row
_packing_skip_counter = [0]
_packing_total_counter = [0]


def _safe_packing_row(self, row):
    """超过 max_length 时不拼第二条，避免 FlashAttention backward crash。"""
    _packing_total_counter[0] += 1

    if len(row) <= 1:
        return _orig_packing_row(self, row)

    max_len = 24576
    total = 0
    keep = []
    for r in row:
        length = r.get('length', len(r.get('input_ids', [])))
        if total + length <= max_len or not keep:
            keep.append(r)
            total += length
        else:
            break

    if len(keep) < len(row):
        _packing_skip_counter[0] += 1
        if _packing_skip_counter[0] <= 5 or _packing_skip_counter[0] % 200 == 0:
            print(f"[PACKING-SAFE] 跳过拼接: 保留{len(keep)}条(总{total}), "
                  f"丢弃{len(row)-len(keep)}条(会溢出max_length={max_len}) "
                  f"| 累计跳过{_packing_skip_counter[0]}/{_packing_total_counter[0]}次 "
                  f"({_packing_skip_counter[0]*100//_packing_total_counter[0]}%)")

    return _orig_packing_row(self, keep)


# ==================== Patch 5: per-sample video_only 支持 ====================

_orig_encode = Qwen2_5OmniTemplate.encode
_video_only_counter = [0]
_video_only_fallback_counter = [0]

# swift 的 remove_useless_columns 会删掉 video_only 字段，改用视频路径判断
VIDEO_ONLY_PATH_KEYWORDS = ('ActivityNet', 'Charades')


def _is_video_only_sample(data):
    """根据视频路径判断是否为 video_only 样本。"""
    if not isinstance(data, dict):
        return False
    videos = data.get('videos', [])
    if not videos:
        return False
    return any(any(kw in v for kw in VIDEO_ONLY_PATH_KEYWORDS) for v in videos)


def _patched_encode(self, data, *args, **kwargs):
    """检测 video_only 样本（按路径）或音频提取失败，自动切换纯视频模式。"""
    is_video_only = _is_video_only_sample(data)

    if is_video_only:
        orig_use_audio = getattr(self, 'use_audio_in_video', False)
        self.use_audio_in_video = False
        _video_only_counter[0] += 1
        if _video_only_counter[0] <= 10 or _video_only_counter[0] % 1000 == 0:
            print(f"[VIDEO-ONLY] 样本 #{_video_only_counter[0]}: 跳过音频提取 (video_only=true)")
        try:
            result = _orig_encode(self, data, *args, **kwargs)
        finally:
            self.use_audio_in_video = orig_use_audio
        return result

    # 正常处理（有音频），但如果音频提取失败则 fallback
    try:
        return _orig_encode(self, data, *args, **kwargs)
    except Exception as e:
        err_info = f"{type(e).__module__}.{type(e).__name__}: {e}".lower()
        if any(kw in err_info for kw in ('audio', 'soundfile', 'librosa', 'audioread', 'backend')):
            _video_only_fallback_counter[0] += 1
            if _video_only_fallback_counter[0] <= 10 or _video_only_fallback_counter[0] % 100 == 0:
                print(f"[VIDEO-ONLY FALLBACK] 音频提取失败, fallback 纯视频 "
                      f"(累计 {_video_only_fallback_counter[0]} 次): {e}")
            orig_use_audio = getattr(self, 'use_audio_in_video', False)
            self.use_audio_in_video = False
            try:
                result = _orig_encode(self, data, *args, **kwargs)
            finally:
                self.use_audio_in_video = orig_use_audio
            return result
        raise


# ==================== Apply ====================

Qwen2_5OmniTemplate._get_new_tokens_use_audio_in_video = _patched_get_new_tokens_use_audio_in_video
Qwen2_5OmniPreTrainedModelForConditionalGeneration.get_rope_index = _patched_get_rope_index
Qwen2_5OmniTemplate.packing_row = _safe_packing_row
Qwen2_5OmniTemplate.encode = _patched_encode


# ==================== Patch 4: forward hook 检查输入合法性 ====================

_forward_debug_counter = [0]

def _debug_forward_hook(module, args, kwargs):
    """检查 forward 输入的 position_ids 和 input_ids 是否合法"""
    global _forward_debug_counter
    _forward_debug_counter[0] += 1

    import os
    rank = int(os.environ.get('LOCAL_RANK', 0))

    position_ids = kwargs.get('position_ids', None)
    input_ids = kwargs.get('input_ids', None) if isinstance(kwargs, dict) else None

    if position_ids is not None and isinstance(position_ids, torch.Tensor):
        max_pos = position_ids.max().item()
        min_pos = position_ids.min().item()
        shape = position_ids.shape

        # 每个 rank 打印前几次 + 异常时打印
        if max_pos > 131072 or min_pos < 0:
            print(f"[FORWARD-DEBUG WARN] rank={rank} step={_forward_debug_counter[0]} "
                  f"position_ids shape={shape} min={min_pos} max={max_pos} "
                  f"input_ids_shape={input_ids.shape if input_ids is not None else 'N/A'}",
                  flush=True)
        elif _forward_debug_counter[0] <= 20:
            print(f"[FORWARD-DEBUG] rank={rank} step={_forward_debug_counter[0]} "
                  f"position_ids shape={shape} min={min_pos} max={max_pos} "
                  f"input_ids_shape={input_ids.shape if input_ids is not None else 'N/A'}",
                  flush=True)

    # 检查是否有 nan/inf 输入
    if input_ids is not None and isinstance(input_ids, torch.Tensor):
        if input_ids.max().item() > 200000:
            print(f"[FORWARD-DEBUG WARN] rank={rank} input_ids 异常大: max={input_ids.max().item()}", flush=True)


def _register_debug_hook():
    """在模型加载后注册 forward hook"""
    import swift.trainers.mixin as mixin

    _orig_train = mixin.SwiftMixin.train

    def _patched_train(self, *args, **kwargs):
        model = self.model
        # 找到 Qwen2_5OmniPreTrainedModelForConditionalGeneration
        if hasattr(model, 'module'):
            model = model.module
        if hasattr(model, 'register_forward_pre_hook'):
            model.register_forward_pre_hook(_debug_forward_hook, with_kwargs=True)
            print("[FORWARD-DEBUG] hook registered", flush=True)
        return _orig_train(self, *args, **kwargs)

    mixin.SwiftMixin.train = _patched_train


_register_debug_hook()

print("[patch_audio_chunk_align_train] 已启用：长视频音频 chunk 均匀对齐 + per-sample video_only + DEBUG hooks")

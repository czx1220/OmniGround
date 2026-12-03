"""
TACG (Temporal Cycle-Consistent Grounding) 模型定义。

三分布 Cycle Loss = λ_tp·JS(TAD, PTD) + λ_tg·JS(TAD, GTD) + λ_pg·JS(PTD, GTD)

- TAD: 从 text model forward 的 decoder 循环中直接捕获目标层(L27)的 hidden states，
       apply layernorm 后手动计算 Q·K 注意力，last_token → video_tokens，空间聚合 → [T]
- PTD: 从 logits STE digit 提取 [start, end] → Gaussian → [T]（有梯度）
- GTD: 从 GT [start, end] → Gaussian → [T]（无梯度，固定标签）

关键：直接在 text model 的 decoder 层循环中保存目标层的 hidden states（层输入），
不需要 output_hidden_states=True（避免保存全部层），梯度天然通过 checkpoint 机制正常流通。
"""

import math
import os

import torch
import torch.nn as nn
from typing import Optional, Union, List


class _GradScale(torch.autograd.Function):
    """前向不变，反向梯度乘以 scale。用于放大 STE 路径的梯度。"""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniThinkerTextModel,
    Qwen2_5OmniDecoderLayer,
    Qwen2_5OmniRotaryEmbedding,
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniThinkerCausalLMOutputWithPast,
    Qwen2_5OmniPreTrainedModel,
    apply_multimodal_rotary_pos_emb,
)
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig
from typing_extensions import Unpack
from transformers.utils import TransformersKwargs


# ======================================================================
# TACG TextModel：完整复制 Qwen2_5OmniThinkerTextModel，
# 在 decoder 层循环中加一行：当 layer_idx == capture_layer 时保存 hidden_states
# ======================================================================

class Qwen2_5OmniThinkerTextModelTACG(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniTextConfig
    _no_split_modules = ["Qwen2_5OmniDecoderLayer"]

    def __init__(self, config: Qwen2_5OmniTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2_5OmniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=config)
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        self.gradient_checkpointing = False

        # TACG: 捕获目标层的 hidden states 和 position embeddings
        self._tacg_capture_layer = -1
        self._tacg_captured_hs = None
        self._tacg_captured_pos_emb = None

        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                use_cache = False

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": text_position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        # TACG: 清空上一次的捕获
        self._tacg_captured_hs = None
        self._tacg_captured_pos_emb = None

        # TACG: 保存 position embeddings 供 TAD 使用（无可训练参数，不影响 DeepSpeed）
        self._tacg_captured_pos_emb = position_embeddings

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # TACG: 在目标层的输入处保存 hidden_states
            if layer_idx == self._tacg_capture_layer:
                self._tacg_captured_hs = hidden_states

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


def _is_rank0():
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl_pm = (p * (p / (m + eps) + eps).log()).sum(dim=-1)
    kl_qm = (q * (q / (m + eps) + eps).log()).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def wasserstein_1d(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """1D Wasserstein-1 distance between discrete distributions on [0,1]."""
    cdf_p = p.cumsum(dim=-1)
    cdf_q = q.cumsum(dim=-1)
    return (cdf_p - cdf_q).abs().sum(dim=-1) / p.shape[-1]


def timestamps_to_ptd(
    start_ratio: torch.Tensor,
    end_ratio: torch.Tensor,
    T: int,
    sigma_ratio: float = 0.15,
    device: torch.device = None,
) -> torch.Tensor:
    t = torch.linspace(0, 1, T, device=device, dtype=start_ratio.dtype)
    center = (start_ratio + end_ratio) / 2
    width = (end_ratio - start_ratio).clamp(min=0.01)
    sigma = width * sigma_ratio + 1e-4
    diff = t.unsqueeze(0) - center.unsqueeze(1)
    ptd = torch.exp(-0.5 * (diff / sigma.unsqueeze(1)) ** 2)
    ptd = ptd / ptd.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return ptd


class Qwen2_5OmniThinkerTACG(Qwen2_5OmniThinkerForConditionalGeneration):

    def __init__(self, config):
        # 在 super().__init__ 之前，monkey-patch 让它构造 TACG TextModel
        import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as _omni_module
        _orig_text_model_cls = _omni_module.Qwen2_5OmniThinkerTextModel
        _omni_module.Qwen2_5OmniThinkerTextModel = Qwen2_5OmniThinkerTextModelTACG
        try:
            super().__init__(config)
        finally:
            _omni_module.Qwen2_5OmniThinkerTextModel = _orig_text_model_cls

        self.cycle_weight = getattr(config, 'cycle_weight', 1.0)
        self.cycle_weight_tp = getattr(config, 'cycle_weight_tp', 1.0)
        self.cycle_weight_tg = getattr(config, 'cycle_weight_tg', 1.0)
        self.cycle_weight_pg = getattr(config, 'cycle_weight_pg', 1.0)
        cycle_layers = getattr(config, 'cycle_layers', [27])
        self.cycle_layer = cycle_layers[0]
        self.gaussian_sigma_ratio = getattr(config, 'gaussian_sigma_ratio', 0.15)
        self.ste_grad_scale = getattr(config, 'ste_grad_scale', 1.0)

        text_config = config.text_config
        self._num_heads = text_config.num_attention_heads
        self._num_kv_heads = text_config.num_key_value_heads
        self._head_dim = text_config.hidden_size // self._num_heads

        self._digit_ids = None
        self._dot_id = -1
        self._comma_id = -1
        self._open_bracket_id = -1
        self._close_bracket_id = -1
        self._space_id = -1

        # 设置 text model 的捕获层
        self.model._tacg_capture_layer = self.cycle_layer
        if _is_rank0():
            print(f"[TACG-INIT] TextModel uses TACG variant, capture layer={self.cycle_layer}, "
                  f"num_heads={self._num_heads} kv_heads={self._num_kv_heads} "
                  f"head_dim={self._head_dim}", flush=True)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        feature_attention_mask: Optional[torch.Tensor] = None,
        audio_feature_lengths: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        use_audio_in_video: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        video_second_per_grid: Optional[torch.LongTensor] = None,
        # TACG-specific
        cycle_duration: Optional[torch.Tensor] = None,
        cycle_gt_start_ratio: Optional[torch.Tensor] = None,
        cycle_gt_end_ratio: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen2_5OmniThinkerCausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        _step = getattr(self, '_tacg_step', 0)
        self._tacg_step = _step + 1
        _dbg = _is_rank0() and (_step < 10 or _step % 50 == 0)

        need_cycle = (
            labels is not None
            and cycle_duration is not None
            and cycle_gt_start_ratio is not None
            and video_grid_thw is not None
            and input_ids is not None
            and self._digit_ids is not None
        )

        # TACG activation tracking
        if not hasattr(self, '_tacg_cycle_count'):
            self._tacg_cycle_count = 0
            self._tacg_ce_only_count = 0
        if need_cycle:
            self._tacg_cycle_count += 1
        else:
            self._tacg_ce_only_count += 1
        if _is_rank0() and _step > 0 and _step % 100 == 0:
            _cc = self._tacg_cycle_count
            _co = self._tacg_ce_only_count
            print(f"[TACG-ACTIVATION step={_step}] "
                  f"cycle_loss_steps={_cc} ce_only_steps={_co} "
                  f"tacg_ratio={_cc/(_cc+_co):.2%}", flush=True)

        if _dbg:
            print(f"[TACG-FWD step={_step}] need_cycle={need_cycle} "
                  f"labels={labels is not None} "
                  f"cycle_duration={cycle_duration is not None} "
                  f"cycle_gt_start_ratio={cycle_gt_start_ratio is not None} "
                  f"video_grid_thw={video_grid_thw is not None} "
                  f"input_ids={input_ids is not None} "
                  f"inputs_embeds={inputs_embeds is not None} "
                  f"pixel_values_videos={pixel_values_videos is not None} "
                  f"_digit_ids={self._digit_ids is not None}", flush=True)
            if input_ids is not None:
                print(f"[TACG-FWD step={_step}] input_ids shape={input_ids.shape} "
                      f"dtype={input_ids.dtype} device={input_ids.device}", flush=True)
            if cycle_duration is not None:
                print(f"[TACG-FWD step={_step}] cycle_duration={cycle_duration.tolist()} "
                      f"gt_start_ratio={cycle_gt_start_ratio.tolist() if cycle_gt_start_ratio is not None else None} "
                      f"gt_end_ratio={cycle_gt_end_ratio.tolist() if cycle_gt_end_ratio is not None else None}",
                      flush=True)
            if video_grid_thw is not None:
                print(f"[TACG-FWD step={_step}] video_grid_thw={video_grid_thw.tolist()}", flush=True)

        # === 以下与原始 Qwen2_5OmniThinkerForConditionalGeneration.forward 完全一致 ===

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            _, _, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
            if _dbg:
                print(f"[TACG-FWD step={_step}] video scatter done: "
                      f"video_embeds={video_embeds.shape} "
                      f"video_mask_sum={video_mask.sum().item()}", flush=True)

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        if attention_mask is not None and position_ids is None:
            if (
                cache_position is None
                or (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
            ):
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids, image_grid_thw, video_grid_thw, attention_mask,
                    use_audio_in_video, audio_feature_lengths, video_second_per_grid,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        if _dbg:
            print(f"[TACG-FWD step={_step}] before model.forward, "
                  f"inputs_embeds={inputs_embeds.shape} "
                  f"capture_layer={self.model._tacg_capture_layer}", flush=True)

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        )

        if _dbg:
            captured = self.model._tacg_captured_hs
            print(f"[TACG-FWD step={_step}] model.forward done, "
                  f"captured_hs={'shape=' + str(captured.shape) if captured is not None else 'None'}",
                  flush=True)

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        if _dbg:
            print(f"[TACG-FWD step={_step}] logits shape={logits.shape}", flush=True)

        # === 原始 loss + TACG cycle loss ===

        _debug_only = os.environ.get('TCCG_DEBUG_ONLY', '').lower() in ('1', 'true')

        loss = None
        if labels is not None:
            if _debug_only:
                loss = (logits[0, 0, 0] * 0).sum()
            else:
                loss = self.loss_function(
                    logits=logits, labels=labels, vocab_size=self.config.get_text_config().vocab_size
                )
            if _dbg and not os.environ.get('TCCG_NO_CE', '').lower() in ('1', 'true'):
                print(f"[TACG-FWD step={_step}] CE loss={loss.item():.6f}"
                      f"{' (debug_only=zero)' if _debug_only else ''}", flush=True)

            if need_cycle and self.model._tacg_captured_hs is not None:
                captured = self.model._tacg_captured_hs
                captured_pos_emb = self.model._tacg_captured_pos_emb
                self.model._tacg_captured_hs = None
                self.model._tacg_captured_pos_emb = None

                if _dbg:
                    print(f"[TACG-FWD step={_step}] computing cycle loss, "
                          f"captured_hs={captured.shape} requires_grad={captured.requires_grad}",
                          flush=True)

                cycle_loss = self._compute_cycle_loss(
                    captured, input_ids, video_grid_thw, logits, labels,
                    cycle_duration, cycle_gt_start_ratio, cycle_gt_end_ratio,
                    position_embeddings=captured_pos_emb,
                    _dbg=_dbg, _step=_step,
                )

                if _dbg:
                    _cl_str = f"{cycle_loss.item():.6f}" if cycle_loss is not None else "None"
                    print(f"[TACG-FWD step={_step}] cycle_loss={_cl_str}", flush=True)

                if cycle_loss is not None:
                    if os.environ.get('TCCG_NO_CE', '').lower() in ('1', 'true'):
                        loss = self.cycle_weight * cycle_loss
                    else:
                        loss = loss + self.cycle_weight * cycle_loss
                    if _dbg:
                        print(f"[TACG-FWD step={_step}] TOTAL loss={loss.item():.6f} "
                              f"(CE + {self.cycle_weight}*cycle)", flush=True)
                elif os.environ.get('TCCG_NO_CE', '').lower() in ('1', 'true'):
                    loss = (logits[0, 0, 0] * 0).sum()
            else:
                self.model._tacg_captured_hs = None
                self.model._tacg_captured_pos_emb = None
                if os.environ.get('TCCG_NO_CE', '').lower() in ('1', 'true'):
                    loss = (logits[0, 0, 0] * 0).sum()

            if _dbg and not need_cycle and self._digit_ids is not None:
                with torch.no_grad():
                    result = self._ste_extract_timestamps(
                        logits.detach(), labels, _dbg=True, _step=_step)
                    if result is not None:
                        pred_s, pred_e = result
                        # 从 labels 解码 response 文本（含 GT timestamp）
                        _resp_text = ""
                        if labels is not None:
                            _resp = labels[0] if labels.ndim == 2 else labels
                            _resp_ids = [t.item() for t in _resp if t.item() != -100]
                            _resp_text = self._tokenizer.decode(_resp_ids) if _resp_ids else ""
                        print(f"[TACG-HARD step={_step}] "
                              f"Hard=[{pred_s.item():.1f}, {pred_e.item():.1f}] "
                              f"GT_resp={_resp_text}",
                              flush=True)
                        log_file = os.environ.get('TCCG_LOG_FILE')
                        if log_file:
                            import json
                            entry = {"step": _step,
                                     "pred_start": round(pred_s.item(), 2),
                                     "pred_end": round(pred_e.item(), 2),
                                     "gt_resp": _resp_text}
                            if cycle_duration is not None:
                                entry["duration"] = cycle_duration[0].item()
                            if cycle_gt_start_ratio is not None and cycle_duration is not None:
                                dur = cycle_duration[0].item()
                                entry["gt_start"] = round(cycle_gt_start_ratio[0].item() * dur, 2)
                                entry["gt_end"] = round(cycle_gt_end_ratio[0].item() * dur, 2)
                            with open(log_file, 'a') as f:
                                f.write(json.dumps(entry) + '\n')

        if not return_dict:
            output = (logits,) + outputs
            return (loss,) + output if loss is not None else output

        return Qwen2_5OmniThinkerCausalLMOutputWithPast(
            loss=loss, logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )

    # ------------------------------------------------------------------
    # TAD: 从 text model 捕获的单层 hidden_states 计算注意力分布
    # ------------------------------------------------------------------

    def _compute_tad_from_hidden_states(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        video_grid_thw: torch.LongTensor,
        position_embeddings: tuple,
        _dbg: bool = False,
        _step: int = 0,
    ) -> Optional[torch.Tensor]:
        video_token_id = self.config.video_token_id
        merge_size = self.config.vision_config.spatial_merge_size

        ids = input_ids[0]
        video_positions = (ids == video_token_id).nonzero(as_tuple=True)[0]

        if len(video_positions) == 0:
            if _dbg:
                print(f"[TACG-TAD step={_step}] NO video tokens found, returning None", flush=True)
            return None

        grid_t = video_grid_thw[0, 0].item()
        spatial = (video_grid_thw[0, 1].item() // merge_size) * (video_grid_thw[0, 2].item() // merge_size)
        n_vid = grid_t * spatial

        if len(video_positions) < n_vid:
            if _dbg:
                print(f"[TACG-TAD step={_step}] video tokens {len(video_positions)} < expected {n_vid}, returning None", flush=True)
            return None

        seq_len = ids.shape[0]
        query_pos = seq_len - 1
        key_positions = video_positions[:n_vid]

        layer = self.model.layers[self.cycle_layer]
        # 手动 RMSNorm，用 .data 避免触发 DeepSpeed 重复 gradient reduce
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hs_normed = hidden_states * torch.rsqrt(variance + layer.input_layernorm.variance_epsilon)
        hs_normed = hs_normed * layer.input_layernorm.weight.data

        q_hidden = hs_normed[:, query_pos:query_pos + 1, :]
        k_hidden = hs_normed[:, key_positions, :]

        bsz = q_hidden.shape[0]
        q_proj = layer.self_attn.q_proj
        k_proj = layer.self_attn.k_proj
        q = torch.nn.functional.linear(q_hidden, q_proj.weight.data, q_proj.bias.data if q_proj.bias is not None else None).view(
            bsz, 1, self._num_heads, self._head_dim,
        ).transpose(1, 2)
        k = torch.nn.functional.linear(k_hidden, k_proj.weight.data, k_proj.bias.data if k_proj.bias is not None else None).view(
            bsz, -1, self._num_kv_heads, self._head_dim,
        ).transpose(1, 2)

        # 施加 M-RoPE（多模态旋转位置编码），与模型真实 attention 一致
        # cos/sin shape: [3, batch, seq_len, head_dim]，3 维分别对应 temporal/height/width
        cos, sin = position_embeddings
        mrope_section = layer.self_attn.rope_scaling["mrope_section"]

        q_cos = cos[:, :, query_pos:query_pos + 1, :]
        q_sin = sin[:, :, query_pos:query_pos + 1, :]
        q, _ = apply_multimodal_rotary_pos_emb(q, q, q_cos, q_sin, mrope_section)

        k_cos = cos[:, :, key_positions, :]
        k_sin = sin[:, :, key_positions, :]
        _, k = apply_multimodal_rotary_pos_emb(k, k, k_cos, k_sin, mrope_section)

        if self._num_kv_heads != self._num_heads:
            k = k.repeat_interleave(self._num_heads // self._num_kv_heads, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self._head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn_mean = attn.mean(dim=(0, 1, 2))

        # [grid_t * spatial] → [grid_t, spatial] → sum over spatial → [grid_t]
        tad = attn_mean.view(grid_t, spatial).sum(dim=1)
        tad = tad / tad.sum().clamp(min=1e-8)

        if _dbg:
            print(f"[TACG-TAD step={_step}] grid_t={grid_t} spatial={spatial} n_vid={n_vid} "
                  f"T={grid_t} tad_argmax={tad.argmax().item()} "
                  f"min={tad.min().item():.6f} max={tad.max().item():.6f}", flush=True)

        return tad

    # ------------------------------------------------------------------
    # PTD: STE digit 提取时间戳
    # ------------------------------------------------------------------

    def _ste_extract_timestamps(
        self, logits: torch.Tensor, labels: torch.LongTensor,
        _dbg: bool = False, _step: int = 0,
    ) -> Optional[tuple]:
        ids = labels[0]
        resp_mask = ids != -100
        if not resp_mask.any():
            if _dbg:
                print(f"[TACG-PTD step={_step}] no response tokens (all -100)", flush=True)
            return None

        resp_indices = resp_mask.nonzero(as_tuple=True)[0]

        if _dbg:
            print(f"[TACG-PTD step={_step}] resp_indices count={len(resp_indices)} "
                  f"first={resp_indices[0].item()} last={resp_indices[-1].item()}", flush=True)

        open_pos = comma_pos = close_pos = None
        for idx in resp_indices:
            tid = ids[idx.item()].item()
            if tid == self._open_bracket_id and open_pos is None:
                open_pos = idx.item()
            elif tid == self._comma_id and comma_pos is None:
                comma_pos = idx.item()
            elif tid == self._close_bracket_id:
                close_pos = idx.item()
                break

        if _dbg:
            print(f"[TACG-PTD step={_step}] bracket scan: "
                  f"open={open_pos} comma={comma_pos} close={close_pos} "
                  f"bracket_ids=[{self._open_bracket_id},{self._comma_id},{self._close_bracket_id}]",
                  flush=True)

        if None in (open_pos, comma_pos, close_pos):
            if _dbg:
                print(f"[TACG-PTD step={_step}] missing bracket/comma, returning None", flush=True)
            return None

        start_positions = list(range(open_pos + 1, comma_pos))
        end_start = comma_pos + 1
        # 跳过 end 开头所有非数字非小数点的 token（空格等）
        valid_token_ids = set(self._digit_ids.tolist()) | {self._dot_id}
        while end_start < close_pos and ids[end_start].item() not in valid_token_ids:
            end_start += 1
        end_positions = list(range(end_start, close_pos))

        if _dbg:
            start_tokens = [ids[p].item() for p in start_positions] if start_positions else []
            end_tokens = [ids[p].item() for p in end_positions] if end_positions else []
            print(f"[TACG-PTD step={_step}] start_positions={start_positions} tokens={start_tokens} "
                  f"end_positions={end_positions} tokens={end_tokens}", flush=True)

        if not start_positions or not end_positions:
            if _dbg:
                print(f"[TACG-PTD step={_step}] empty positions, returning None", flush=True)
            return None

        pred_start = self._ste_number(logits, ids, start_positions, _dbg=_dbg, _step=_step, _label='start')
        pred_end = self._ste_number(logits, ids, end_positions, _dbg=_dbg, _step=_step, _label='end')

        if self.ste_grad_scale != 1.0:
            pred_start = _GradScale.apply(pred_start, self.ste_grad_scale)
            pred_end = _GradScale.apply(pred_end, self.ste_grad_scale)

        if _dbg:
            print(f"[TACG-PTD step={_step}] pred_start={pred_start.item():.4f} "
                  f"pred_end={pred_end.item():.4f}", flush=True)

        return pred_start, pred_end

    def _ste_number(
        self, logits: torch.Tensor, ids: torch.LongTensor, positions: List[int],
        _dbg: bool = False, _step: int = 0, _label: str = '',
    ) -> torch.Tensor:
        digit_ids = self._digit_ids.to(logits.device)
        digit_values = torch.arange(10, device=logits.device, dtype=torch.float32)

        dot_idx = None
        for i, pos in enumerate(positions):
            if ids[pos].item() == self._dot_id:
                dot_idx = i
                break

        int_positions = positions[:dot_idx] if dot_idx is not None else positions
        dec_positions = positions[dot_idx + 1:] if dot_idx is not None else []

        if _dbg:
            print(f"[TACG-STE step={_step} {_label}] dot_idx={dot_idx} "
                  f"int_pos={int_positions} dec_pos={dec_positions}", flush=True)

        value = torch.zeros(1, device=logits.device, dtype=torch.float32)
        _ptd_mode = os.environ.get('TCCG_PTD_MODE', '').lower() or \
                    ('soft' if os.environ.get('TCCG_SOFT_EXPECTATION', '').lower() in ('1', 'true') else 'round')

        n_int = len(int_positions)
        for i, pos in enumerate(int_positions):
            place = 10.0 ** (n_int - 1 - i)
            pos_logits = logits[0, pos - 1, digit_ids].float()
            probs = torch.softmax(pos_logits, dim=0)
            soft_digit = probs @ digit_values
            hard_digit = torch.round(soft_digit).clamp(0, 9)
            if _ptd_mode == 'soft':
                digit = soft_digit
            elif _ptd_mode == 'argmax':
                hard_digit = probs.argmax().float()
                digit = hard_digit - soft_digit.detach() + soft_digit
            else:
                digit = hard_digit - soft_digit.detach() + soft_digit
            value = value + place * digit
            if _dbg:
                gt_token_id = ids[pos].item()
                gt_digit = (digit_ids == gt_token_id).nonzero(as_tuple=True)[0]
                gt_digit_val = gt_digit[0].item() if len(gt_digit) > 0 else -1
                top3_vals, top3_idx = probs.topk(3)
                match = "✓" if int(hard_digit.item()) == gt_digit_val else "✗"
                with torch.no_grad():
                    full_p = torch.softmax(logits[0, pos - 1].float(), dim=0)
                    p_digits = full_p[digit_ids].sum().item()
                    soft_full = (full_p[digit_ids] @ digit_values).item()
                print(f"[TACG-STE step={_step} {_label}] int[{i}] pos={pos} place={place} "
                      f"GT={gt_digit_val} hard={hard_digit.item():.0f} {match} "
                      f"soft={soft_digit.item():.4f} "
                      f"P(digits)={p_digits:.6f} soft_full={soft_full:.4f} "
                      f"top3_digits={top3_idx.tolist()} top3_probs={[f'{v:.3f}' for v in top3_vals.tolist()]}",
                      flush=True)

        for i, pos in enumerate(dec_positions):
            place = 0.1 ** (i + 1)
            pos_logits = logits[0, pos - 1, digit_ids].float()
            probs = torch.softmax(pos_logits, dim=0)
            soft_digit = probs @ digit_values
            hard_digit = torch.round(soft_digit).clamp(0, 9)
            if _ptd_mode == 'soft':
                digit = soft_digit
            elif _ptd_mode == 'argmax':
                hard_digit = probs.argmax().float()
                digit = hard_digit - soft_digit.detach() + soft_digit
            else:
                digit = hard_digit - soft_digit.detach() + soft_digit
            value = value + place * digit
            if _dbg:
                gt_token_id = ids[pos].item()
                gt_digit = (digit_ids == gt_token_id).nonzero(as_tuple=True)[0]
                gt_digit_val = gt_digit[0].item() if len(gt_digit) > 0 else -1
                top3_vals, top3_idx = probs.topk(3)
                match = "✓" if int(hard_digit.item()) == gt_digit_val else "✗"
                with torch.no_grad():
                    full_p = torch.softmax(logits[0, pos - 1].float(), dim=0)
                    p_digits = full_p[digit_ids].sum().item()
                    soft_full = (full_p[digit_ids] @ digit_values).item()
                print(f"[TACG-STE step={_step} {_label}] dec[{i}] pos={pos} place={place} "
                      f"GT={gt_digit_val} hard={hard_digit.item():.0f} {match} "
                      f"soft={soft_digit.item():.4f} "
                      f"P(digits)={p_digits:.6f} soft_full={soft_full:.4f} "
                      f"top3_digits={top3_idx.tolist()} top3_probs={[f'{v:.3f}' for v in top3_vals.tolist()]}",
                      flush=True)

        if _dbg:
            print(f"[TACG-STE step={_step} {_label}] final value={value.item():.4f}", flush=True)

        return value.squeeze()

    # ------------------------------------------------------------------
    # Cycle loss: JS(TAD, PTD) + JS(TAD, GTD) + JS(PTD, GTD)
    # ------------------------------------------------------------------

    def _compute_cycle_loss(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor,
        video_grid_thw: torch.LongTensor,
        logits: torch.Tensor,
        labels: torch.LongTensor,
        durations: torch.Tensor,
        gt_start_ratio: torch.Tensor,
        gt_end_ratio: torch.Tensor,
        position_embeddings: tuple = None,
        _dbg: bool = False,
        _step: int = 0,
    ) -> Optional[torch.Tensor]:

        if _dbg:
            print(f"[TACG-CYCLE step={_step}] starting cycle loss computation", flush=True)

        tad = self._compute_tad_from_hidden_states(
            hidden_states, input_ids, video_grid_thw,
            position_embeddings=position_embeddings,
            _dbg=_dbg, _step=_step,
        )
        if tad is None:
            if _dbg:
                print(f"[TACG-CYCLE step={_step}] TAD is None, skipping", flush=True)
            return None
        T = tad.shape[-1]

        if _dbg:
            print(f"[TACG-CYCLE step={_step}] TAD done, T={T}", flush=True)

        need_ptd = (self.cycle_weight_tp != 0 or self.cycle_weight_pg != 0)
        duration = durations[0].to(logits.device)
        ptd = None

        if need_ptd:
            result = self._ste_extract_timestamps(logits, labels, _dbg=_dbg, _step=_step)
            if result is None:
                if _dbg:
                    print(f"[TACG-CYCLE step={_step}] PTD extraction returned None, skipping", flush=True)
                return None
            pred_start, pred_end = result

            if _dbg:
                gt_s = gt_start_ratio[0].item() * duration.item()
                gt_e = gt_end_ratio[0].item() * duration.item()
                print(f"[TACG-CYCLE step={_step}] "
                      f"GT=[{gt_s:.1f}, {gt_e:.1f}] "
                      f"Hard=[{pred_start.item():.1f}, {pred_end.item():.1f}] "
                      f"duration={duration.item():.1f}", flush=True)

            if pred_start > duration or pred_end < pred_start:
                if _dbg:
                    print(f"[TACG-CYCLE step={_step}] anomaly detected "
                          f"(start>duration or end<start), skipping", flush=True)
                return None

            start_r = (pred_start / duration).clamp(0, 1).unsqueeze(0)
            end_r = (pred_end / duration).clamp(0, 1).unsqueeze(0)
            ptd = timestamps_to_ptd(
                start_r, end_r, T,
                sigma_ratio=self.gaussian_sigma_ratio, device=tad.device,
            ).squeeze(0)

        gtd = timestamps_to_ptd(
            gt_start_ratio[:1].to(tad.device),
            gt_end_ratio[:1].to(tad.device),
            T,
            sigma_ratio=self.gaussian_sigma_ratio, device=tad.device,
        ).squeeze(0).detach()

        if _dbg:
            ptd_info = f"ptd_argmax={ptd.argmax().item()} " if ptd is not None else "ptd=None "
            start_r_info = f"start_r={start_r.item():.4f} end_r={end_r.item():.4f} " if need_ptd else ""
            print(f"[TACG-CYCLE step={_step}] distributions: "
                  f"tad_argmax={tad.argmax().item()} "
                  f"{ptd_info}"
                  f"gtd_argmax={gtd.argmax().item()} "
                  f"{start_r_info}"
                  f"gt_start_r={gt_start_ratio[0].item():.4f} "
                  f"gt_end_r={gt_end_ratio[0].item():.4f}", flush=True)

        def _get_dist_fn(edge_key: str):
            default = os.environ.get('TCCG_DISTANCE', 'js').lower()
            val = os.environ.get(f'TCCG_DISTANCE_{edge_key.upper()}', default).lower()
            return wasserstein_1d if val == 'w1' else js_divergence

        _dist_tp = _get_dist_fn('tp')
        _dist_tg = _get_dist_fn('tg')
        _dist_pg = _get_dist_fn('pg')

        zero = torch.tensor(0.0, device=tad.device)
        loss_tp = _dist_tp(tad.unsqueeze(0), ptd.unsqueeze(0)).mean() if ptd is not None else zero
        loss_tg = _dist_tg(tad.unsqueeze(0), gtd.unsqueeze(0)).mean()
        loss_pg = _dist_pg(ptd.unsqueeze(0), gtd.unsqueeze(0)).mean() if ptd is not None else zero

        cycle_loss = (
            self.cycle_weight_tp * loss_tp
            + self.cycle_weight_tg * loss_tg
            + self.cycle_weight_pg * loss_pg
        )

        if _dbg:
            def _dist_name(fn): return "W1" if fn is wasserstein_1d else "JS"
            print(f"[TACG-CYCLE step={_step}] tp={_dist_name(_dist_tp)}:{loss_tp.item():.6f} "
                  f"tg={_dist_name(_dist_tg)}:{loss_tg.item():.6f} "
                  f"pg={_dist_name(_dist_pg)}:{loss_pg.item():.6f} "
                  f"cycle_loss={cycle_loss.item():.6f}", flush=True)

        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            import json
            log_path = os.environ.get('TCCG_LOG_FILE', '')
            if log_path:
                try:
                    gt_start = gt_start_ratio[0].item() * duration.item()
                    gt_end = gt_end_ratio[0].item() * duration.item()
                    log_entry = {
                        'step': _step,
                        'cycle_loss': cycle_loss.item(),
                        'dist_tp': 'w1' if _dist_tp is wasserstein_1d else 'js',
                        'dist_tg': 'w1' if _dist_tg is wasserstein_1d else 'js',
                        'dist_pg': 'w1' if _dist_pg is wasserstein_1d else 'js',
                        'loss_tp': loss_tp.item(),
                        'loss_tg': loss_tg.item(),
                        'loss_pg': loss_pg.item(),
                        'gt_start': gt_start,
                        'gt_end': gt_end,
                        'duration': duration.item(),
                        'T': T,
                    }
                    if need_ptd:
                        p_start = pred_start.item()
                        p_end = pred_end.item()
                        inter_start = max(p_start, gt_start)
                        inter_end = min(p_end, gt_end)
                        intersection = max(0.0, inter_end - inter_start)
                        union = max(p_end - p_start, 0.0) + max(gt_end - gt_start, 0.0) - intersection
                        iou = intersection / union if union > 0 else 0.0
                        log_entry.update({
                            'pred_start': p_start,
                            'pred_end': p_end,
                            'iou': iou,
                        })
                    with open(log_path, 'a') as f:
                        json.dump(log_entry, f)
                        f.write('\n')
                except Exception:
                    pass

        return cycle_loss


class Qwen2_5OmniTACGForConditionalGeneration(Qwen2_5OmniForConditionalGeneration):

    def __init__(self, config):
        import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as _omni_module
        _orig_thinker_cls = _omni_module.Qwen2_5OmniThinkerForConditionalGeneration
        _omni_module.Qwen2_5OmniThinkerForConditionalGeneration = Qwen2_5OmniThinkerTACG
        try:
            super().__init__(config)
        finally:
            _omni_module.Qwen2_5OmniThinkerForConditionalGeneration = _orig_thinker_cls

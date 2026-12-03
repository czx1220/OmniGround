"""
TACG 模型的 Swift 注册。

训练前 `import tacg.register_swift` 即可完成注册。
支持 `swift sft --model_type qwen2_5_omni_tccg --template qwen2_5_omni_tccg ...`

关键设计：
- Loader 继承 Qwen2_5OmniLoader，复用官方兼容逻辑
- Template 重写 pre_forward_hook，在父类白名单过滤后恢复 cycle 参数和 input_ids
- Forward 与原始完全一致，仅追加 cycle loss
"""

import os
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
from transformers import PretrainedConfig, PreTrainedModel

from swift.dataset.preprocessor.core import RowPreprocessor
if 'tccg_meta' not in RowPreprocessor.standard_keys:
    RowPreprocessor.standard_keys.append('tccg_meta')

from swift.model import (
    Model, ModelGroup, ModelMeta, MultiModelKeys,
    register_model, register_model_arch,
)
from swift.model.models.qwen import Qwen2_5OmniLoader
from swift.utils import get_env_args, Processor, to_device

from swift.template import (
    StdTemplateInputs, register_template,
)
from swift.template.templates.qwen import Qwen2_5OmniTemplate, QwenTemplateMeta

from typing import Any, Dict, List

# ============================================================
# 1. Model Architecture (与默认 qwen2_5_omni 相同)
# ============================================================

register_model_arch(
    MultiModelKeys(
        'qwen2_5_omni_tccg',
        language_model=['thinker.model', 'thinker.lm_head'],
        vision_tower=['thinker.audio_tower', 'thinker.visual'],
        aligner=['thinker.audio_tower.proj', 'thinker.visual.merger'],
        generator=['talker', 'token2wav'],
    ))


# ============================================================
# 2. Model Loader — 继承官方 Loader，只添加 TACG config
# ============================================================

class Qwen2_5OmniTACGLoader(Qwen2_5OmniLoader):

    def get_config(self, model_dir: str) -> PretrainedConfig:
        config = super().get_config(model_dir)

        cycle_layers_str = get_env_args('TCCG_CYCLE_LAYERS', str, '27')
        cycle_layers = [int(x) for x in cycle_layers_str.split(',')]
        gaussian_sigma_ratio = get_env_args('TCCG_GAUSSIAN_SIGMA_RATIO', float, 0.15)
        cycle_weight = get_env_args('TCCG_WEIGHT', float, 1.0)
        cycle_weight_tp = get_env_args('TCCG_WEIGHT_TP', float, 1.0)
        cycle_weight_tg = get_env_args('TCCG_WEIGHT_TG', float, 1.0)
        cycle_weight_pg = get_env_args('TCCG_WEIGHT_PG', float, 1.0)
        ste_grad_scale = get_env_args('TCCG_STE_GRAD_SCALE', float, 1.0)

        config.cycle_layers = cycle_layers
        config.gaussian_sigma_ratio = gaussian_sigma_ratio
        config.cycle_weight = cycle_weight
        config.cycle_weight_tp = cycle_weight_tp
        config.cycle_weight_tg = cycle_weight_tg
        config.cycle_weight_pg = cycle_weight_pg
        config.ste_grad_scale = ste_grad_scale

        config.thinker_config.cycle_layers = cycle_layers
        config.thinker_config.gaussian_sigma_ratio = gaussian_sigma_ratio
        config.thinker_config.cycle_weight = cycle_weight
        config.thinker_config.cycle_weight_tp = cycle_weight_tp
        config.thinker_config.cycle_weight_tg = cycle_weight_tg
        config.thinker_config.cycle_weight_pg = cycle_weight_pg
        config.thinker_config.ste_grad_scale = ste_grad_scale
        return config

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        from tacg.modeling_tacg import Qwen2_5OmniTACGForConditionalGeneration

        self.auto_model_cls = self.auto_model_cls or Qwen2_5OmniTACGForConditionalGeneration
        model = super().get_model(model_dir, config, processor, model_kwargs)

        base_model = model.model if 'AWQ' in model.__class__.__name__ else model
        tokenizer = processor.tokenizer
        digit_ids = [tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
        base_model.thinker._digit_ids = torch.tensor(digit_ids, dtype=torch.long)
        base_model.thinker._tokenizer = tokenizer
        base_model.thinker._dot_id = tokenizer.convert_tokens_to_ids('.')
        base_model.thinker._comma_id = tokenizer.convert_tokens_to_ids(',')
        base_model.thinker._open_bracket_id = tokenizer.convert_tokens_to_ids('[')
        base_model.thinker._close_bracket_id = tokenizer.convert_tokens_to_ids(']')
        base_model.thinker._space_id = tokenizer.convert_tokens_to_ids(' ')

        return model


# ============================================================
# 3. Template — 重写 pre_forward_hook 透传 cycle 参数
# ============================================================

_TACG_FORWARD_KEYS = ('cycle_duration', 'cycle_gt_start_ratio', 'cycle_gt_end_ratio',
                       'video_grid_thw', 'input_ids')


class Qwen2_5OmniTACGTemplate(Qwen2_5OmniTemplate):

    _tacg_encode_diag = False
    _tacg_collator_diag = False
    _tacg_hook_diag = False
    _tacg_collator_total = 0
    _tacg_collator_activated = 0
    _tacg_collator_log_interval = 100

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        tccg_meta = inputs.extra_kwargs.get('tccg_meta')
        if tccg_meta:
            encoded['tacg_gt_start_sec'] = tccg_meta['gt_start_sec']
            encoded['tacg_gt_end_sec'] = tccg_meta['gt_end_sec']
            encoded['tacg_duration'] = tccg_meta['duration']
        if not Qwen2_5OmniTACGTemplate._tacg_encode_diag:
            Qwen2_5OmniTACGTemplate._tacg_encode_diag = True
            print(f"[TACG-DIAG-ENCODE] tccg_meta={tccg_meta} "
                  f"extra_kwargs_keys={list(inputs.extra_kwargs.keys())} "
                  f"encoded_has_tacg={('tacg_gt_start_sec' in encoded)}", flush=True)
        return encoded

    def pre_forward_hook(self, model, args, kwargs):
        saved = {}
        if 'cycle_duration' in kwargs:
            for k in _TACG_FORWARD_KEYS:
                if k in kwargs:
                    saved[k] = kwargs[k]

        if not Qwen2_5OmniTACGTemplate._tacg_hook_diag:
            Qwen2_5OmniTACGTemplate._tacg_hook_diag = True
            print(f"[TACG-DIAG-HOOK-BEFORE] kwargs_keys={list(kwargs.keys())} "
                  f"has_cycle_duration={'cycle_duration' in kwargs} "
                  f"saved_keys={list(saved.keys())}", flush=True)

        args, kwargs = super().pre_forward_hook(model, args, kwargs)

        if saved:
            kwargs.update(to_device(saved, model.device))

        if not getattr(self, '_tacg_hook_after_diag', False):
            self._tacg_hook_after_diag = True
            print(f"[TACG-DIAG-HOOK-AFTER] kwargs_keys={list(kwargs.keys())} "
                  f"has_input_ids={'input_ids' in kwargs} "
                  f"has_cycle_duration={'cycle_duration' in kwargs}", flush=True)

        return args, kwargs

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)

        all_start_ratio = []
        all_end_ratio = []
        all_duration = []
        has_tacg = False

        for b in batch:
            start_sec = b.get('tacg_gt_start_sec')
            end_sec = b.get('tacg_gt_end_sec')
            duration = b.get('tacg_duration')
            if start_sec is None or duration is None or duration <= 0:
                continue
            has_tacg = True
            all_start_ratio.append(start_sec / duration)
            all_end_ratio.append(end_sec / duration)
            all_duration.append(duration)

        if has_tacg and all_start_ratio:
            res['cycle_gt_start_ratio'] = torch.tensor(all_start_ratio, dtype=torch.float)
            res['cycle_gt_end_ratio'] = torch.tensor(all_end_ratio, dtype=torch.float)
            res['cycle_duration'] = torch.tensor(all_duration, dtype=torch.float)

        if not Qwen2_5OmniTACGTemplate._tacg_collator_diag:
            Qwen2_5OmniTACGTemplate._tacg_collator_diag = True
            sample_keys = list(batch[0].keys()) if batch else []
            print(f"[TACG-DIAG-COLLATOR] batch_size={len(batch)} "
                  f"sample_keys={sample_keys} "
                  f"has_tacg={has_tacg} "
                  f"res_has_cycle_duration={'cycle_duration' in res}", flush=True)

        Qwen2_5OmniTACGTemplate._tacg_collator_total += 1
        if has_tacg:
            Qwen2_5OmniTACGTemplate._tacg_collator_activated += 1
        _t = Qwen2_5OmniTACGTemplate._tacg_collator_total
        _a = Qwen2_5OmniTACGTemplate._tacg_collator_activated
        if _t % Qwen2_5OmniTACGTemplate._tacg_collator_log_interval == 0:
            print(f"[TACG-STATS] collator batches={_t} tacg_activated={_a} "
                  f"ratio={_a/_t:.2%} (last batch: {'TACG' if has_tacg else 'CE-only'})",
                  flush=True)

        return res


# ============================================================
# 4. Register Model
# ============================================================

register_model(
    ModelMeta(
        'qwen2_5_omni_tccg',
        [
            ModelGroup([
                Model('Qwen/Qwen2.5-Omni-3B', 'Qwen/Qwen2.5-Omni-3B'),
                Model('Qwen/Qwen2.5-Omni-7B', 'Qwen/Qwen2.5-Omni-7B'),
            ]),
        ],
        Qwen2_5OmniTACGLoader,
        template='qwen2_5_omni_tccg',
        is_multimodal=True,
        model_arch='qwen2_5_omni_tccg',
        architectures=['Qwen2_5OmniModel', 'Qwen2_5OmniForConditionalGeneration'],
        requires=['transformers>=4.50', 'soundfile', 'qwen_omni_utils', 'decord'],
        tags=['vision', 'video', 'audio', 'tacg'],
        additional_saved_files=['spk_dict.pt'],
        ignore_patterns=[],
    ))

# ============================================================
# 5. Register Template
# ============================================================

register_template(
    QwenTemplateMeta(
        'qwen2_5_omni_tccg',
        template_cls=Qwen2_5OmniTACGTemplate,
    ))

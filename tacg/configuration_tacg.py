"""TACG Config — 继承 Qwen2_5OmniConfig，增加 cycle loss 参数。"""

from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniConfig,
    Qwen2_5OmniThinkerConfig,
)


class Qwen2_5OmniTACGThinkerConfig(Qwen2_5OmniThinkerConfig):
    model_type = "qwen2_5_omni_tccg_thinker"

    def __init__(
        self,
        cycle_layers: list = None,
        gaussian_sigma_ratio: float = 0.15,
        cycle_weight: float = 1.0,
        cycle_weight_tp: float = 1.0,
        cycle_weight_tg: float = 1.0,
        cycle_weight_pg: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cycle_layers = cycle_layers or [27]
        self.gaussian_sigma_ratio = gaussian_sigma_ratio
        self.cycle_weight = cycle_weight
        self.cycle_weight_tp = cycle_weight_tp
        self.cycle_weight_tg = cycle_weight_tg
        self.cycle_weight_pg = cycle_weight_pg


class Qwen2_5OmniTACGConfig(Qwen2_5OmniConfig):
    model_type = "qwen2_5_omni_tccg"

    def __init__(
        self,
        cycle_layers: list = None,
        gaussian_sigma_ratio: float = 0.15,
        cycle_weight: float = 1.0,
        cycle_weight_tp: float = 1.0,
        cycle_weight_tg: float = 1.0,
        cycle_weight_pg: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cycle_layers = cycle_layers or [27]
        self.gaussian_sigma_ratio = gaussian_sigma_ratio
        self.cycle_weight = cycle_weight
        self.cycle_weight_tp = cycle_weight_tp
        self.cycle_weight_tg = cycle_weight_tg
        self.cycle_weight_pg = cycle_weight_pg

        self.thinker_config.cycle_layers = self.cycle_layers
        self.thinker_config.gaussian_sigma_ratio = gaussian_sigma_ratio
        self.thinker_config.cycle_weight = cycle_weight
        self.thinker_config.cycle_weight_tp = cycle_weight_tp
        self.thinker_config.cycle_weight_tg = cycle_weight_tg
        self.thinker_config.cycle_weight_pg = cycle_weight_pg

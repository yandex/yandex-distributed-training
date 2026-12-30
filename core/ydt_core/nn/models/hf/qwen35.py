from typing import Any, ClassVar

import attrs
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Qwen35HFLanguageModelConfig(HFLanguageModelConfigBase["Qwen35HFLanguageModel"]):
    type: ClassVar = "HF-Qwen3.5"

    def build_module(self) -> "Qwen35HFLanguageModel":
        return Qwen35HFLanguageModel(self)


class Qwen35HFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: "Qwen35HFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = Qwen3_5ForCausalLM(  # type: ignore[no-untyped-call]
            Qwen3_5TextConfig.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )


@attrs.define(slots=False)
class Qwen35DebugHFLanguageModelConfig(Qwen35HFLanguageModelConfig):
    type: ClassVar = "HF-Qwen3.5-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Qwen3_5ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": None,
            "eos_token_id": 248044,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
            "intermediate_size": 128,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 32768,
            "model_type": "qwen3_5_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 6,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
            "transformers_version": "5.3.0",
            "use_cache": False,
            "vocab_size": 248320,
        }
    )

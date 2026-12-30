from typing import Any, ClassVar

import attrs
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Qwen3HFLanguageModelConfig(HFLanguageModelConfigBase["Qwen3HFLanguageModel"]):
    type: ClassVar = "HF-Qwen3"

    def build_module(self) -> "Qwen3HFLanguageModel":
        return Qwen3HFLanguageModel(self)


class Qwen3HFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: "Qwen3HFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = Qwen3ForCausalLM(  # type: ignore[no-untyped-call]
            Qwen3Config.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )


@attrs.define(slots=False)
class Qwen3DebugHFLanguageModelConfig(Qwen3HFLanguageModelConfig):
    type: ClassVar = "HF-Qwen3-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "eos_token_id": 151643,
            "head_dim": 16,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
            "intermediate_size": 1024,
            "max_position_embeddings": 32768,
            "max_window_layers": 6,
            "model_type": "qwen3",
            "num_attention_heads": 16,
            "num_hidden_layers": 6,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-06,
            "rope_scaling": None,
            "rope_theta": 1000000,
            "sliding_window": None,
            "tie_word_embeddings": False,
            "transformers_version": "4.51.0",
            "use_cache": True,
            "use_sliding_window": False,
            "vocab_size": 151936,
        }
    )

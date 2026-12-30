from typing import Any, ClassVar

import attrs
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Llama3HFLanguageModelConfig(HFLanguageModelConfigBase["Llama3HFLanguageModel"]):
    type: ClassVar = "HF-Llama-3"

    def build_module(self) -> "Llama3HFLanguageModel":
        return Llama3HFLanguageModel(self)


class Llama3HFLanguageModel(HFLanguageModelBase):
    """HuggingFace Llama model for causal language modeling with FSDP support.

    This class wraps HuggingFace's LlamaForCausalLM and integrates it with the YDT
    training framework, providing FSDP sharding capabilities and custom forward pass.
    """

    def __init__(self, config: "Llama3HFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = LlamaForCausalLM(  # type: ignore[no-untyped-call]
            LlamaConfig.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )


@attrs.define(slots=False)
class Llama3DebugHFLanguageModelConfig(Llama3HFLanguageModelConfig):
    type: ClassVar = "HF-Llama-3-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["LlamaForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 128000,
            "eos_token_id": 128001,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
            "intermediate_size": 1024,
            "max_position_embeddings": 8192,
            "model_type": "llama",
            "num_attention_heads": 16,
            "num_hidden_layers": 6,
            "num_key_value_heads": 4,
            "pretraining_tp": 1,
            "rms_norm_eps": 1e-05,
            "rope_scaling": None,
            "rope_theta": 500000.0,
            "tie_word_embeddings": False,
            "transformers_version": "4.40.0.dev0",
            "use_cache": True,
            "vocab_size": 128256,
        }
    )

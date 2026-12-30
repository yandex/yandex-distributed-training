from typing import Any, ClassVar

import attrs
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

from ._base import DebugRouter, HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Qwen3MoEHFLanguageModelConfig(
    HFLanguageModelConfigBase["Qwen3MoEHFLanguageModel"]
):
    type: ClassVar = "HF-Qwen3-MoE"

    def build_module(self) -> "Qwen3MoEHFLanguageModel":
        return Qwen3MoEHFLanguageModel(self)


class Qwen3MoEHFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: "Qwen3MoEHFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = Qwen3MoeForCausalLM(  # type: ignore[no-untyped-call]
            Qwen3MoeConfig.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )

    def set_debug_router(self) -> None:
        for layer in self.hf_model.model.layers:
            layer.mlp.gate = DebugRouter(self.hf_model.config, layer.mlp.gate.weight)


@attrs.define(slots=False)
class Qwen3MoEDebugHFLanguageModelConfig(Qwen3MoEHFLanguageModelConfig):
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Qwen3MoeForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "decoder_sparse_step": 1,
            "eos_token_id": 151645,
            "head_dim": 16,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
            "max_position_embeddings": 40960,
            "mlp_only_layers": [],
            "model_type": "qwen3_moe",
            "moe_intermediate_size": 256,
            "norm_topk_prob": True,
            "num_attention_heads": 16,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 6,
            "num_key_value_heads": 4,
            "output_router_logits": False,
            "rms_norm_eps": 1e-06,
            "rope_scaling": None,
            "rope_theta": 1000000.0,
            "router_aux_loss_coef": 0.001,
            "sliding_window": None,
            "tie_word_embeddings": False,
            "transformers_version": "4.51.0",
            "use_cache": True,
            "use_sliding_window": False,
            "vocab_size": 151936,
        }
    )

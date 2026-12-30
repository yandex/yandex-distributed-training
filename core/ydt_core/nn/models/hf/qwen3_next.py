from typing import Any, ClassVar

import attrs
from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM

from ._base import DebugRouter, HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Qwen3MoENextHFLanguageModelConfig(
    HFLanguageModelConfigBase["Qwen3MoENextHFLanguageModel"]
):
    type: ClassVar = "HF-Qwen3-MoE-Next"

    def build_module(self) -> "Qwen3MoENextHFLanguageModel":
        return Qwen3MoENextHFLanguageModel(self)


class Qwen3MoENextHFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: "Qwen3MoENextHFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = Qwen3NextForCausalLM(  # type: ignore[no-untyped-call]
            Qwen3NextConfig.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )

    def set_debug_router(self) -> None:
        for layer in self.hf_model.model.layers:
            layer.mlp.gate = DebugRouter(self.hf_model.config, layer.mlp.gate.weight)


@attrs.define(slots=False)
class Qwen3MoENextDebugHFLanguageModelConfig(Qwen3MoENextHFLanguageModelConfig):
    type: ClassVar = "HF-Qwen3-MoE-Next-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Qwen3NextForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "decoder_sparse_step": 1,
            "eos_token_id": 151645,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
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
            "max_position_embeddings": 262144,
            "mlp_only_layers": [],
            "model_type": "qwen3_next",
            "moe_intermediate_size": 128,
            "norm_topk_prob": True,
            "num_attention_heads": 4,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 6,
            "num_key_value_heads": 2,
            "output_router_logits": False,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-06,
            "rope_scaling": None,
            "rope_theta": 10000000.0,
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 128,
            "tie_word_embeddings": False,
            "transformers_version": "4.57.0.dev0",
            "use_cache": False,
            "vocab_size": 151936,
        }
    )

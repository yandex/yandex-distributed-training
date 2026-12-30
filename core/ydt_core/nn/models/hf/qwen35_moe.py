from typing import Any, ClassVar

import attrs
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

from ._base import DebugRouter, HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Qwen35MoEHFLanguageModelConfig(
    HFLanguageModelConfigBase["Qwen35MoEHFLanguageModel"]
):
    type: ClassVar = "HF-Qwen3.5-MoE"

    def build_module(self) -> "Qwen35MoEHFLanguageModel":
        return Qwen35MoEHFLanguageModel(self)


class Qwen35MoEHFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: "Qwen35MoEHFLanguageModelConfig") -> None:
        super().__init__(config=config)
        self.hf_model = Qwen3_5MoeForCausalLM(  # type: ignore[no-untyped-call]
            Qwen3_5MoeTextConfig.from_dict(
                config.config_dict.copy(), attn_implementation="flash_attention_2"
            )
        )

    def set_debug_router(self) -> None:
        for layer in self.hf_model.model.layers:
            layer.mlp.gate = DebugRouter(self.hf_model.config, layer.mlp.gate.weight)


@attrs.define(slots=False)
class Qwen35MoEDebugHFLanguageModelConfig(Qwen35MoEHFLanguageModelConfig):
    type: ClassVar = "HF-Qwen3.5-MoE-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "bos_token_id": None,
            "eos_token_id": 248044,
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
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 262144,
            "mlp_only_layers": [],
            "model_type": "qwen3_5_moe_text",
            "moe_intermediate_size": 128,
            # TODO: add MTP
            # "mtp_num_hidden_layers": 1,
            # "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": 4,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 6,
            "num_key_value_heads": 2,
            "output_router_logits": False,
            "pad_token_id": None,
            "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000000.0,
                "rope_type": "default",
            },
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 128,
            "tie_word_embeddings": False,
            "transformers_version": "5.2.0.dev0",
            "use_cache": False,
            "vocab_size": 248320,
        }
    )

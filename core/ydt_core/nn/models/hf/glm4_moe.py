from typing import Any, ClassVar

import attrs
from transformers.models.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeForCausalLM

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class GLM4MoEHFLanguageModelConfig(HFLanguageModelConfigBase["GLM4MoEHFLanguageModel"]):
    type: ClassVar = "HF-GLM-4-MoE"

    def build_module(self) -> "GLM4MoEHFLanguageModel":
        return GLM4MoEHFLanguageModel(self)


class GLM4MoEHFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: GLM4MoEHFLanguageModelConfig) -> None:
        super().__init__(config=config)
        self.hf_model = Glm4MoeForCausalLM(  # type: ignore[no-untyped-call]
            Glm4MoeConfig.from_dict(config.config_dict.copy())
        )


@attrs.define(slots=False)
class GLM4MoEDebugHFLanguageModelConfig(GLM4MoEHFLanguageModelConfig):
    type: ClassVar = "HF-GLM-4.5-Air-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: {
            "architectures": ["Glm4MoeForCausalLM"],
            "attention_bias": True,
            "attention_dropout": 0.0,
            "head_dim": 32,
            "hidden_act": "silu",
            "hidden_size": 256,
            "initializer_range": 0.02,
            "intermediate_size": 512,
            "max_position_embeddings": 131072,
            "model_type": "glm4_moe",
            "moe_intermediate_size": 128,
            "norm_topk_prob": True,
            "num_attention_heads": 8,
            "n_group": 1,
            "topk_group": 1,
            "n_routed_experts": 8,
            "n_shared_experts": 1,
            "routed_scaling_factor": 1.0,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 1_000_000.0,
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
            "use_cache": True,
            "use_qk_norm": False,
            "vocab_size": 1024,
        }
    )

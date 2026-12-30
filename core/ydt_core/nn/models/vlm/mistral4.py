import math
from typing import Any, ClassVar, Self

import attrs
from transformers import Mistral3Config, Mistral4Config, PixtralVisionConfig

from ydt_core.nn.models.hf.config import HFConfigConvertible
from ydt_core.nn.models.mistral4 import (
    Mistral4DebugLanguageModelConfig,
    Mistral4LanguageModelConfig,
    MistralSmall4LanguageModelConfig,
)
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.mlp import SwiGLUConfig
from ydt_core.nn.modules.norm import RMSNormConfig
from ydt_core.nn.modules.rope import PixtralRotaryConfig
from ydt_core.nn.modules.vision.block import ViTTransformerBlockConfig
from ydt_core.nn.modules.vision.mistral_projector import (
    MistralMultiModalProjectorConfig,
)
from ydt_core.nn.modules.vision.pixtral import (
    PixtralVisionEmbeddingsConfig,
    PixtralVisionTransformerConfig,
)

from .base import VLM, VLMConfig


def _vision_from_hf(hf: PixtralVisionConfig) -> PixtralVisionTransformerConfig:
    if not isinstance(hf.patch_size, int) or not isinstance(hf.image_size, int):
        raise ValueError("Mistral4 requires scalar vision patch_size and image_size")
    if hf.hidden_act != "silu" or hf.attention_dropout != 0:
        raise ValueError("Mistral4 vision requires SiLU without attention dropout")
    rope: dict[str, Any] = dict(hf.rope_parameters or {})
    if rope.get("rope_type", "axial") not in ("default", "axial"):
        raise ValueError("Mistral4 vision requires axial rotary embeddings")
    if hf.hidden_size % hf.num_attention_heads:
        raise ValueError("Pixtral hidden size must be divisible by head count")
    return PixtralVisionTransformerConfig(
        dim=hf.hidden_size,
        n_layers=hf.num_hidden_layers,
        vision_embeddings=PixtralVisionEmbeddingsConfig(
            patch_size=hf.patch_size,
            num_channels=hf.num_channels,
            num_positions=(hf.image_size // hf.patch_size) ** 2,
        ),
        block=ViTTransformerBlockConfig(
            pre_attn_norm=RMSNormConfig(eps=1e-5),
            pre_ffn_norm=RMSNormConfig(eps=1e-5),
            attention=GroupedQueryAttentionConfig(
                n_heads=hf.num_attention_heads,
                n_kv_heads=hf.num_attention_heads,
                head_dim=hf.hidden_size // hf.num_attention_heads,
                causal=False,
                rope=PixtralRotaryConfig(theta=rope.get("rope_theta", 10000.0)),
            ),
            feed_forward=SwiGLUConfig(hidden_dim=hf.intermediate_size),
        ),
    )


@attrs.define(slots=False)
class Mistral4VLMConfig(VLMConfig, HFConfigConvertible[Mistral3Config]):
    type: ClassVar = "Mistral4-VLM"
    vision_encoder: PixtralVisionTransformerConfig = attrs.field(
        factory=PixtralVisionTransformerConfig
    )
    adapter: MistralMultiModalProjectorConfig = attrs.field(
        factory=MistralMultiModalProjectorConfig
    )
    language_model: Mistral4LanguageModelConfig = attrs.field(
        factory=MistralSmall4LanguageModelConfig
    )
    image_token_id: int = 10

    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        return {
            "vision_encoder.": "model.vision_tower.",
            "adapter.": "model.multi_modal_projector.",
            "language_model.model.": "model.language_model.",
            "language_model.": "",
        }

    def __attrs_post_init__(self) -> None:
        if (
            self.adapter.hidden_size != self.vision_encoder.dim
            or self.adapter.output_hidden_size != self.language_model.dim
        ):
            raise ValueError(
                "Mistral4 projector dimensions must match vision and language models"
            )
        language_norm = self.language_model.transformer.norm
        if (
            not isinstance(language_norm, RMSNormConfig)
            or self.adapter.norm_eps != language_norm.eps
        ):
            raise ValueError(
                "Mistral4 projector norm epsilon must match the language model"
            )
        if not 0 <= self.image_token_id < self.language_model.num_token_embeddings:
            raise ValueError("Mistral4 image token must be in the vocabulary")

    @classmethod
    def from_hf_config(cls, hf_config: Mistral3Config, /) -> Self:
        if not isinstance(hf_config.text_config, Mistral4Config) or not isinstance(
            hf_config.vision_config, PixtralVisionConfig
        ):
            raise ValueError(
                "Mistral4 VLM requires Mistral4 text and Pixtral vision configs"
            )
        if (
            hf_config.vision_feature_layer != -1
            or hf_config.multimodal_projector_bias
            or hf_config.projector_hidden_act != "gelu"
            or hf_config.tie_word_embeddings
        ):
            raise ValueError(
                "Mistral4 requires the final vision layer, unbiased GELU projector and untied embeddings"
            )
        lm = Mistral4LanguageModelConfig.from_hf_config(hf_config.text_config)
        vision = _vision_from_hf(hf_config.vision_config)
        return cls(
            language_model=lm,
            vision_encoder=vision,
            adapter=MistralMultiModalProjectorConfig(
                hidden_size=vision.dim,
                output_hidden_size=lm.dim,
                spatial_merge_size=hf_config.spatial_merge_size,
                norm_eps=hf_config.text_config.rms_norm_eps,
            ),
            image_token_id=hf_config.image_token_index,
        )

    def validate_hf_compatibility(self) -> None:
        self.language_model.validate_hf_compatibility()
        self.vision_encoder.validate_hf_compatibility()

    def to_hf_config(self) -> Mistral3Config:
        self.validate_hf_compatibility()
        vision = self.vision_encoder
        embeddings = vision.vision_embeddings
        rope = vision.block.attention.rope
        if not isinstance(rope, PixtralRotaryConfig):
            raise ValueError("Mistral4 vision requires Pixtral rotary embeddings")
        # HF versions use different names for Pixtral's built-in axial RoPE.
        vision_rope = dict(PixtralVisionConfig().rope_parameters or {})
        vision_rope["rope_theta"] = rope.theta
        return Mistral3Config(
            architectures=["Mistral3ForConditionalGeneration"],
            text_config=self.language_model.to_hf_config().to_dict(),
            vision_config=PixtralVisionConfig(
                hidden_size=vision.dim,
                intermediate_size=vision.block.feed_forward.hidden_dim,
                num_hidden_layers=vision.n_layers,
                num_attention_heads=vision.block.attention.n_heads,
                num_channels=embeddings.num_channels,
                patch_size=embeddings.patch_size,
                image_size=math.isqrt(embeddings.num_positions) * embeddings.patch_size,
                hidden_act="silu",
                rope_parameters=vision_rope,
            ).to_dict(),
            image_token_index=self.image_token_id,
            spatial_merge_size=self.adapter.spatial_merge_size,
            multimodal_projector_bias=False,
            projector_hidden_act="gelu",
            vision_feature_layer=-1,
            tie_word_embeddings=False,
        )

    def build_module(self) -> "Mistral4VLM":
        self.validate_hf_compatibility()
        return Mistral4VLM(self)


class Mistral4VLM(VLM):
    config: Mistral4VLMConfig

    def __init__(self, config: Mistral4VLMConfig):
        super().__init__(config)

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        result = self.config.to_hf_config().to_dict()
        if dtype is not None:
            result["dtype"] = dtype
        result["text_config"].update(
            bos_token_id=bos_token_id, eos_token_id=eos_token_id
        )
        return result


@attrs.define(slots=False)
class MistralSmall4ModelConfig(Mistral4VLMConfig):
    type: ClassVar = "Mistral-Small-4-VLM"


@attrs.define(slots=False)
class Mistral4DebugModelConfig(Mistral4VLMConfig):
    type: ClassVar = "Mistral4-VLM-debug"
    language_model: Mistral4DebugLanguageModelConfig = attrs.field(
        factory=Mistral4DebugLanguageModelConfig
    )
    vision_encoder: PixtralVisionTransformerConfig = attrs.field(
        factory=lambda: PixtralVisionTransformerConfig(
            dim=32,
            n_layers=2,
            vision_embeddings=PixtralVisionEmbeddingsConfig(
                patch_size=2, num_positions=64
            ),
            block=ViTTransformerBlockConfig(
                pre_attn_norm=RMSNormConfig(eps=1e-5),
                pre_ffn_norm=RMSNormConfig(eps=1e-5),
                attention=GroupedQueryAttentionConfig(
                    n_heads=2,
                    n_kv_heads=2,
                    head_dim=16,
                    causal=False,
                    rope=PixtralRotaryConfig(theta=10000.0),
                ),
                feed_forward=SwiGLUConfig(hidden_dim=64),
            ),
        )
    )
    adapter: MistralMultiModalProjectorConfig = attrs.field(
        factory=lambda: MistralMultiModalProjectorConfig(
            hidden_size=32, output_hidden_size=32
        )
    )

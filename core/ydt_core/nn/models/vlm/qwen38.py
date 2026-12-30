from collections.abc import Mapping
from typing import Any, ClassVar, Self, cast

import attrs
from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig as HFQwen4ExpConfig,
)

from ydt_core.nn.models.hf.config import HFConfigConvertible
from ydt_core.nn.models.qwen38 import (
    Qwen38QSADebugLanguageModelConfig,
    Qwen38QSAFlashNextLanguageModelConfig,
    Qwen38QSALanguageModel,
    Qwen38QSALanguageModelConfig,
)
from ydt_core.nn.models.vlm.base import VLM, VLMConfig
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.mlp import GELUTanhConfig
from ydt_core.nn.modules.norm import LayerNormConfig
from ydt_core.nn.modules.rope import VisionRotaryConfig
from ydt_core.nn.modules.vision.adapter import PatchMergerConfig
from ydt_core.nn.modules.vision.block import Qwen35ViTTransformerBlockConfig
from ydt_core.nn.modules.vision.configs import Qwen35VisionTransformerConfig
from ydt_core.nn.modules.vision.embeddings import Qwen35VisionEmbeddingsConfig
from ydt_core.nn.modules.vision.positional_encoding import (
    LearnablePositionalEncodingConfig,
)


@attrs.define(slots=False)
class Qwen38VLMConfig(VLMConfig, HFConfigConvertible[HFQwen4ExpConfig]):
    type: ClassVar = "Qwen3.8-VLM"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(kw_only=True)
    adapter: PatchMergerConfig = attrs.field(kw_only=True)
    language_model: Qwen38QSALanguageModelConfig = attrs.field(kw_only=True)
    video_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None

    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        return {
            "vision_encoder.": "model.visual.",
            "adapter.": "model.visual.merger.",
            "language_model.model.": "model.language_model.",
            "language_model.": "",
        }

    @classmethod
    def from_hf_config(cls, hf_config: Any, /) -> Self:
        config = hf_config if isinstance(hf_config, Mapping) else hf_config.to_dict()
        vision = config["vision_config"]
        temporal_patch_size = 2
        if vision["temporal_patch_size"] != temporal_patch_size:
            raise ValueError("Qwen3.8 image embeddings require temporal_patch_size=2")
        if vision["hidden_act"] != "gelu_pytorch_tanh":
            raise ValueError("Qwen3.8 vision requires gelu_pytorch_tanh")
        if vision.get("deepstack_visual_indexes"):
            raise ValueError("Qwen3.8 vision does not use deepstack")
        language_model = Qwen38QSALanguageModelConfig.from_hf_config(config)
        if vision["out_hidden_size"] != language_model.dim:
            raise ValueError("Vision output width must match the language model")
        hidden_size = vision["hidden_size"]
        num_heads = vision["num_heads"]
        if hidden_size % num_heads:
            raise ValueError("Vision width must be divisible by num_heads")
        head_dim = hidden_size // num_heads
        return cls(
            vision_encoder=Qwen35VisionTransformerConfig(
                dim=hidden_size,
                n_layers=vision["depth"],
                vision_embeddings=Qwen35VisionEmbeddingsConfig(
                    num_positions=vision["num_position_embeddings"],
                    patch_size=vision["patch_size"],
                    num_channels=vision["in_channels"],
                    patch_embedding_bias=True,
                    positional_encoding=LearnablePositionalEncodingConfig(),
                ),
                block=Qwen35ViTTransformerBlockConfig(
                    pre_attn_norm=LayerNormConfig(eps=1e-6),
                    attention=GroupedQueryAttentionConfig(
                        n_heads=num_heads,
                        n_kv_heads=num_heads,
                        head_dim=head_dim,
                        causal=False,
                        rope=VisionRotaryConfig(dim=head_dim // 2),
                    ),
                    pre_ffn_norm=LayerNormConfig(eps=1e-6),
                    feed_forward=GELUTanhConfig(hidden_dim=vision["intermediate_size"]),
                ),
            ),
            adapter=PatchMergerConfig(
                hidden_size=hidden_size,
                output_hidden_size=vision["out_hidden_size"],
                spatial_merge_size=vision["spatial_merge_size"],
            ),
            language_model=language_model,
            image_token_id=config["image_token_id"],
            video_token_id=config.get("video_token_id"),
            vision_start_token_id=config.get("vision_start_token_id"),
            vision_end_token_id=config.get("vision_end_token_id"),
        )

    def to_hf_config(self) -> HFQwen4ExpConfig:
        vision = self.vision_encoder
        embeddings = vision.vision_embeddings
        attention = vision.block.attention
        feed_forward = cast("GELUTanhConfig", vision.block.feed_forward)
        config_dict: dict[str, Any] = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": self.language_model.to_hf_config().to_dict(),
            "vision_config": {
                "model_type": "qwen4_exp_vision",
                "depth": vision.n_layers,
                "hidden_size": vision.dim,
                "hidden_act": "gelu_pytorch_tanh",
                "intermediate_size": feed_forward.hidden_dim,
                "num_heads": attention.n_heads,
                "in_channels": embeddings.num_channels,
                "patch_size": embeddings.patch_size,
                "spatial_merge_size": self.adapter.spatial_merge_size,
                "temporal_patch_size": 2,
                "out_hidden_size": self.adapter.output_hidden_size,
                "num_position_embeddings": embeddings.num_positions,
            },
            "image_token_id": self.image_token_id,
            "video_token_id": self.video_token_id,
            "vision_start_token_id": self.vision_start_token_id,
            "vision_end_token_id": self.vision_end_token_id,
            "tie_word_embeddings": False,
        }
        return HFQwen4ExpConfig(**config_dict)

    def build_module(self) -> "Qwen38VLM":
        return Qwen38VLM(self)


class Qwen38VLM(VLM):
    config: Qwen38VLMConfig
    language_model: Qwen38QSALanguageModel

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        vision_start_token_id: int | None = None,
        vision_end_token_id: int | None = None,
    ) -> dict[str, Any]:
        result = self.config.to_hf_config().to_dict()
        if dtype is not None:
            result["dtype"] = dtype
        result["text_config"].update(
            bos_token_id=bos_token_id, eos_token_id=eos_token_id
        )
        if vision_start_token_id is not None:
            result["vision_start_token_id"] = vision_start_token_id
        if vision_end_token_id is not None:
            result["vision_end_token_id"] = vision_end_token_id
        return result


@attrs.define(slots=False)
class Qwen38DebugVLMConfig(Qwen38VLMConfig):
    type: ClassVar = "Qwen3.8-VLM-debug"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=lambda: Qwen35VisionTransformerConfig(
            dim=32,
            n_layers=2,
            vision_embeddings=Qwen35VisionEmbeddingsConfig(
                num_positions=16,
                patch_size=4,
                num_channels=3,
                patch_embedding_bias=True,
                positional_encoding=LearnablePositionalEncodingConfig(),
            ),
            block=Qwen35ViTTransformerBlockConfig(
                pre_attn_norm=LayerNormConfig(eps=1e-6),
                pre_ffn_norm=LayerNormConfig(eps=1e-6),
                attention=GroupedQueryAttentionConfig(
                    n_heads=4,
                    n_kv_heads=4,
                    head_dim=8,
                    causal=False,
                    rope=VisionRotaryConfig(dim=4),
                ),
                feed_forward=GELUTanhConfig(hidden_dim=64),
            ),
        )
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(hidden_size=32, output_hidden_size=64)
    )
    language_model: Qwen38QSADebugLanguageModelConfig = attrs.field(
        factory=Qwen38QSADebugLanguageModelConfig
    )
    image_token_id: int = 120
    video_token_id: int | None = 121
    vision_start_token_id: int | None = 122
    vision_end_token_id: int | None = 123


@attrs.define(slots=False)
class Qwen38FlashNextVLMConfig(Qwen38VLMConfig):
    type: ClassVar = "Qwen3.8-Flash-Next-VLM"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(hidden_size=1152, output_hidden_size=2560)
    )
    language_model: Qwen38QSAFlashNextLanguageModelConfig = attrs.field(
        factory=Qwen38QSAFlashNextLanguageModelConfig
    )
    image_token_id: int = 248056
    video_token_id: int | None = 248057
    vision_start_token_id: int | None = 248053
    vision_end_token_id: int | None = 248054

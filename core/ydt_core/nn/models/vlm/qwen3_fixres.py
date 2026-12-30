from typing import ClassVar

import attrs

from ydt_core.nn.models.qwen3_moe import (
    Qwen3MoE30BA3B2507LanguageModelConfig,
    Qwen3MoE235A22B2507LanguageModelConfig,
    Qwen3MoEDebugLanguageModelConfig,
)
from ydt_core.nn.models.vlm.base import VLMConfig
from ydt_core.nn.modules.vision.adapter import ConcatMLPConfig
from ydt_core.nn.modules.vision.configs import (
    Siglip2GiantConfig,
    Siglip2So400Config,
    VisionEncoderConfigRegistry,
)


@attrs.define(slots=False)
class Qwen3FixresVLMConfig(VLMConfig):
    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        return {
            "vision_encoder.": "model.visual.",
            "adapter.": "model.visual.merger.",
            "language_model.model.": "model.language_model.",
            "language_model.": "",
        }


@attrs.define(slots=False)
class Qwen3MoEDebugFixres448ModelConfig(Qwen3FixresVLMConfig):
    type: ClassVar = "Qwen3-MoE-Nano-Fixres-448"
    vision_encoder: VisionEncoderConfigRegistry = attrs.field(
        factory=Siglip2So400Config
    )
    adapter: ConcatMLPConfig = attrs.field(
        factory=lambda: ConcatMLPConfig(
            hidden_size=1152,
            output_hidden_size=256,
        )
    )
    language_model: Qwen3MoEDebugLanguageModelConfig = attrs.field(
        factory=lambda: Qwen3MoEDebugLanguageModelConfig(num_token_embeddings=129152)
    )
    image_token_id: int = 129024


@attrs.define(slots=False)
class Qwen3MoE30BA3BFixres448ModelConfig(Qwen3FixresVLMConfig):
    type: ClassVar = "Qwen3-MoE-30B-A3B-448-fixres-VLM"
    vision_encoder: VisionEncoderConfigRegistry = attrs.field(
        factory=Siglip2So400Config
    )
    adapter: ConcatMLPConfig = attrs.field(
        factory=lambda: ConcatMLPConfig(
            hidden_size=1152,
            output_hidden_size=2048,
        )
    )
    language_model: Qwen3MoE30BA3B2507LanguageModelConfig = attrs.field(
        factory=lambda: Qwen3MoE30BA3B2507LanguageModelConfig(
            num_token_embeddings=129152
        )
    )
    image_token_id: int = 129024


@attrs.define(slots=False)
class Qwen3MoE30BA3BFixres512ModelConfig(Qwen3FixresVLMConfig):
    type: ClassVar = "Qwen3-MoE-30B-A3B-512-fixres-VLM"
    vision_encoder: VisionEncoderConfigRegistry = attrs.field(
        factory=Siglip2GiantConfig
    )
    adapter: ConcatMLPConfig = attrs.field(
        factory=lambda: ConcatMLPConfig(
            hidden_size=1536,
            output_hidden_size=2048,
        )
    )
    language_model: Qwen3MoE30BA3B2507LanguageModelConfig = attrs.field(
        factory=lambda: Qwen3MoE30BA3B2507LanguageModelConfig(
            num_token_embeddings=129152
        )
    )
    image_token_id: int = 129024


@attrs.define(slots=False)
class Qwen3MoE235BA22BFixres512ModelConfig(Qwen3FixresVLMConfig):
    type: ClassVar = "Qwen3-MoE-235B-A22B-512-fixres-VLM"
    vision_encoder: VisionEncoderConfigRegistry = attrs.field(
        factory=Siglip2GiantConfig
    )
    adapter: ConcatMLPConfig = attrs.field(
        factory=lambda: ConcatMLPConfig(
            hidden_size=1536,
            output_hidden_size=4096,
        )
    )
    language_model: Qwen3MoE235A22B2507LanguageModelConfig = attrs.field(
        factory=lambda: Qwen3MoE235A22B2507LanguageModelConfig(
            num_token_embeddings=129152
        )
    )
    image_token_id: int = 129024

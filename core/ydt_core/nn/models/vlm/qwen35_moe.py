from typing import Any, ClassVar, Self

import attrs
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig as HFQwen3_5MoeConfig,
)
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeVisionConfig as HFQwen3_5MoeVisionConfig,
)

from ydt_core.nn.models.hf.config import HFConfigConvertible
from ydt_core.nn.models.qwen35_moe import (
    Qwen35MoE35BA3BLanguageModelConfig,
    Qwen35MoE397BA17BLanguageModelConfig,
    Qwen35MoEDebugLanguageModelConfig,
    Qwen35MoELanguageModelConfig,
)
from ydt_core.nn.models.vlm.base import VLM, VLMConfig
from ydt_core.nn.modules.vision.adapter import PatchMergerConfig
from ydt_core.nn.modules.vision.configs import Qwen35VisionTransformerConfig
from ydt_core.nn.modules.vision.qwen35 import vision_from_hf, vision_to_hf


@attrs.define(slots=False)
class Qwen35MoEVLMConfig(
    VLMConfig,
    HFConfigConvertible[HFQwen3_5MoeConfig],
):
    """Native YDT config for an HF Qwen3.5-MoE conditional-generation model."""

    type: ClassVar = "Qwen3.5-MoE-VLM"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(
            hidden_size=1152,
            output_hidden_size=2048,
        )
    )
    language_model: Qwen35MoELanguageModelConfig = attrs.field(
        factory=Qwen35MoE35BA3BLanguageModelConfig
    )
    image_token_id: int = 248056

    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        return {
            "vision_encoder.": "model.visual.",
            "adapter.": "model.visual.merger.",
            "language_model.model.": "model.language_model.",
            "language_model.": "",
        }

    @classmethod
    def from_hf_config(cls, hf_config: HFQwen3_5MoeConfig, /) -> Self:
        vision_config = hf_config.vision_config
        if not isinstance(vision_config, HFQwen3_5MoeVisionConfig):
            raise TypeError("Expected a Qwen3_5MoeVisionConfig")
        vision_encoder, adapter = vision_from_hf(vision_config)
        return cls(
            vision_encoder=vision_encoder,
            adapter=adapter,
            language_model=Qwen35MoELanguageModelConfig.from_hf_config(hf_config),
            image_token_id=hf_config.image_token_id,
        )

    def to_hf_config(self) -> HFQwen3_5MoeConfig:
        return HFQwen3_5MoeConfig(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            text_config=self.language_model.to_hf_config().to_dict(),
            vision_config=vision_to_hf(self.vision_encoder, self.adapter),
            image_token_id=self.image_token_id,
            tie_word_embeddings=False,
        )

    def build_module(self) -> "Qwen35MoEVLM":
        return Qwen35MoEVLM(self)


class Qwen35MoEVLM(VLM):
    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        vision_start_token_id: int | None = None,
        vision_end_token_id: int | None = None,
    ) -> dict[str, Any]:
        config_dict = self.config.to_hf_config().to_dict()
        if dtype is not None:
            config_dict["dtype"] = dtype
        config_dict["text_config"].update(
            bos_token_id=bos_token_id, eos_token_id=eos_token_id
        )
        config_dict.update(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
        )
        return config_dict


@attrs.define(slots=False)
class Qwen35MoEDebugModelConfig(Qwen35MoEVLMConfig):
    type: ClassVar = "Qwen3.5-MoE-Nano"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(
            hidden_size=1152,
            output_hidden_size=256,
        )
    )
    language_model: Qwen35MoEDebugLanguageModelConfig = attrs.field(
        factory=lambda: Qwen35MoEDebugLanguageModelConfig(num_token_embeddings=129152)
    )
    image_token_id: int = 129024


@attrs.define(slots=False)
class Qwen35MoE35BA3BModelConfig(Qwen35MoEVLMConfig):
    type: ClassVar = "Qwen3.5-35B-A3B"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(
            hidden_size=1152,
            output_hidden_size=2048,
        )
    )
    language_model: Qwen35MoE35BA3BLanguageModelConfig = attrs.field(
        factory=lambda: Qwen35MoE35BA3BLanguageModelConfig(),
    )
    image_token_id: int = 129024


@attrs.define(slots=False)
class Qwen35MoE397BA17BModelConfig(Qwen35MoEVLMConfig):
    type: ClassVar = "Qwen3.5-397B-A17B"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(
            hidden_size=1152,
            output_hidden_size=4096,
        )
    )
    language_model: Qwen35MoE397BA17BLanguageModelConfig = attrs.field(
        factory=lambda: Qwen35MoE397BA17BLanguageModelConfig(),
    )
    image_token_id: int = 129024

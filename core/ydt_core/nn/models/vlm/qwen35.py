from typing import Any, ClassVar, Self, cast

import attrs
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config as HFQwen3_5Config,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5TextConfig as HFQwen3_5TextConfig,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5VisionConfig as HFQwen3_5VisionConfig,
)

from ydt_core.nn.models.hf.config import HFConfigConvertible
from ydt_core.nn.models.qwen35 import (
    Qwen35Dense27BLanguageModelConfig,
    Qwen35LanguageModelConfig,
)
from ydt_core.nn.models.vlm.base import VLM, VLMConfig
from ydt_core.nn.modules.vision.adapter import PatchMergerConfig
from ydt_core.nn.modules.vision.configs import Qwen35VisionTransformerConfig
from ydt_core.nn.modules.vision.qwen35 import vision_from_hf, vision_to_hf


@attrs.define(slots=False)
class Qwen35VLMConfig(
    VLMConfig,
    HFConfigConvertible[HFQwen3_5Config],
):
    type: ClassVar = "Qwen3.5-VLM"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(kw_only=True)
    adapter: PatchMergerConfig = attrs.field(kw_only=True)
    language_model: Qwen35LanguageModelConfig = attrs.field(kw_only=True)
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        return {
            "vision_encoder.": "model.visual.",
            "adapter.": "model.visual.merger.",
            "language_model.model.": "model.language_model.",
            "language_model.": "",
        }

    @classmethod
    def from_hf_config(cls, hf_config: HFQwen3_5Config, /) -> Self:
        text_config = cast("HFQwen3_5TextConfig", hf_config.text_config)
        if isinstance(text_config.eos_token_id, list):
            raise ValueError("Qwen3.5 VLM expects a single eos_token_id")
        vision_config = hf_config.vision_config
        if not isinstance(vision_config, HFQwen3_5VisionConfig):
            raise TypeError("Expected a Qwen3_5VisionConfig")
        vision_encoder, adapter = vision_from_hf(vision_config)
        return cls(
            vision_encoder=vision_encoder,
            adapter=adapter,
            language_model=Qwen35LanguageModelConfig.from_hf_config(hf_config),
            image_token_id=hf_config.image_token_id,
            video_token_id=hf_config.video_token_id,
            vision_start_token_id=hf_config.vision_start_token_id,
            vision_end_token_id=hf_config.vision_end_token_id,
            bos_token_id=text_config.bos_token_id,
            eos_token_id=text_config.eos_token_id,
        )

    def to_hf_config(self) -> HFQwen3_5Config:
        text_config = self.language_model.to_hf_config().to_dict()
        text_config.update(
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            use_cache=True,
            mamba_ssm_dtype="float32",
        )
        return HFQwen3_5Config(
            architectures=["Qwen3_5ForConditionalGeneration"],
            text_config=text_config,
            vision_config=vision_to_hf(self.vision_encoder, self.adapter),
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
            vision_end_token_id=self.vision_end_token_id,
            tie_word_embeddings=False,
        )

    def build_module(self) -> "Qwen35VLM":
        return Qwen35VLM(self)


class Qwen35VLM(VLM):
    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        config_dict = self.config.to_hf_config().to_dict()
        if dtype is not None:
            config_dict["dtype"] = dtype
        text = config_dict["text_config"]
        if bos_token_id is not None:
            text["bos_token_id"] = bos_token_id
        if eos_token_id is not None:
            text["eos_token_id"] = eos_token_id
        config_dict.update(
            bos_token_id=text["bos_token_id"], eos_token_id=text["eos_token_id"]
        )
        return config_dict


@attrs.define(slots=False)
class Qwen35Dense27BModelConfig(Qwen35VLMConfig):
    type: ClassVar = "Qwen3.5-27B"
    vision_encoder: Qwen35VisionTransformerConfig = attrs.field(
        factory=Qwen35VisionTransformerConfig
    )
    adapter: PatchMergerConfig = attrs.field(
        factory=lambda: PatchMergerConfig(hidden_size=1152, output_hidden_size=5120)
    )
    language_model: Qwen35Dense27BLanguageModelConfig = attrs.field(
        factory=lambda: Qwen35Dense27BLanguageModelConfig(),
    )
    eos_token_id: int | None = 248044


@attrs.define(slots=False)
class Qwen38Dense27BModelConfig(Qwen35Dense27BModelConfig):
    type: ClassVar = "Qwen3.8-27B"
    bos_token_id: int | None = 248044

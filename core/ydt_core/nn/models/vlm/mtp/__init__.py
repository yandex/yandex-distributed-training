from typing import ClassVar, Literal

import attrs
import cattrs
from cattrs.strategies import configure_tagged_union

from ._base import VLMWithMTPConfig
from .qwen38 import Qwen38VLMWithMTPConfig


@attrs.define(slots=False)
class QwenOSSVLMWithMTPConfig(VLMWithMTPConfig):
    type: ClassVar[str] = "Qwen-OSS"
    transformer_output_after_norm: Literal[True] = True


@attrs.define(slots=False)
class QwenYandexVLMWithMTPConfig(VLMWithMTPConfig):
    type: ClassVar[str] = "Qwen-Yandex"
    transformer_output_after_norm: Literal[False] = False


type VLMWithMTPConfigRegistry = (
    VLMWithMTPConfig
    | QwenOSSVLMWithMTPConfig
    | QwenYandexVLMWithMTPConfig
    | Qwen38VLMWithMTPConfig
)


configure_tagged_union(
    VLMWithMTPConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
    default=VLMWithMTPConfig,
)


__all__ = [
    "VLMWithMTPConfig",
    "VLMWithMTPConfigRegistry",
]

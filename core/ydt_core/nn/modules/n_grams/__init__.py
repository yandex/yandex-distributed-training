"""Concrete Engram configuration registry."""

import cattrs
from cattrs.strategies import configure_tagged_union

from .deepseek.engram import DeepSeekEngramConfig
from .qwen.engram import QwenEngramConfig

type EngramConfigRegistry = QwenEngramConfig | DeepSeekEngramConfig

configure_tagged_union(
    EngramConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
    default=QwenEngramConfig,
)

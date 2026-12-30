import cattrs
from cattrs.strategies import configure_tagged_union

from ._base import TokenizerConfigBase
from .hf import (
    GLM5HFTokenizerConfig,
    HFTokenizerConfig,
    Qwen35HFTokenizerConfig,
    Qwen38HFTokenizerConfig,
)
from .llama3 import Llama3TokenizerConfig
from .llama4 import Llama4TokenizerConfig
from .sentencepiece import SentencePieceTokenizerConfig

type TokenizerConfigRegistry = (
    Llama3TokenizerConfig
    | Llama4TokenizerConfig
    | SentencePieceTokenizerConfig
    | HFTokenizerConfig
    | Qwen35HFTokenizerConfig
    | Qwen38HFTokenizerConfig
    | GLM5HFTokenizerConfig
)

configure_tagged_union(
    TokenizerConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

__all__ = [
    "TokenizerConfigBase",
    "TokenizerConfigRegistry",
]

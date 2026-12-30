import cattrs
from cattrs.strategies import configure_tagged_union

from .base import VLM, VLMConfig
from .mistral4 import (
    Mistral4DebugModelConfig,
    Mistral4VLMConfig,
    MistralSmall4ModelConfig,
)
from .qwen3_fixres import (
    Qwen3MoE30BA3BFixres448ModelConfig,
    Qwen3MoE30BA3BFixres512ModelConfig,
    Qwen3MoE235BA22BFixres512ModelConfig,
    Qwen3MoEDebugFixres448ModelConfig,
)
from .qwen35 import (
    Qwen35Dense27BModelConfig,
    Qwen35VLMConfig,
    Qwen38Dense27BModelConfig,
)
from .qwen35_moe import (
    Qwen35MoE35BA3BModelConfig,
    Qwen35MoE397BA17BModelConfig,
    Qwen35MoEDebugModelConfig,
    Qwen35MoEVLMConfig,
)
from .qwen38 import (
    Qwen38DebugVLMConfig,
    Qwen38FlashNextVLMConfig,
    Qwen38VLMConfig,
)

type VLMConfigRegistry = (
    VLMConfig
    | Mistral4VLMConfig
    | MistralSmall4ModelConfig
    | Mistral4DebugModelConfig
    | Qwen35VLMConfig
    | Qwen35Dense27BModelConfig
    | Qwen38Dense27BModelConfig
    | Qwen3MoEDebugFixres448ModelConfig
    | Qwen35MoEDebugModelConfig
    | Qwen35MoE35BA3BModelConfig
    | Qwen35MoE397BA17BModelConfig
    | Qwen35MoEVLMConfig
    | Qwen38VLMConfig
    | Qwen38DebugVLMConfig
    | Qwen38FlashNextVLMConfig
    | Qwen3MoE30BA3BFixres448ModelConfig
    | Qwen3MoE30BA3BFixres512ModelConfig
    | Qwen3MoE235BA22BFixres512ModelConfig
)

configure_tagged_union(
    VLMConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

__all__ = [
    "VLM",
    "Qwen3MoE30BA3BFixres448ModelConfig",
    "Qwen3MoE30BA3BFixres512ModelConfig",
    "Qwen3MoE235BA22BFixres512ModelConfig",
    "Qwen3MoEDebugFixres448ModelConfig",
    "Qwen35Dense27BModelConfig",
    "Qwen35MoE35BA3BModelConfig",
    "Qwen35MoE397BA17BModelConfig",
    "Qwen35MoEDebugModelConfig",
    "Qwen35MoEVLMConfig",
    "Qwen35VLMConfig",
    "Qwen38DebugVLMConfig",
    "Qwen38Dense27BModelConfig",
    "Qwen38FlashNextVLMConfig",
    "Qwen38VLMConfig",
    "VLMConfig",
    "VLMConfigRegistry",
]

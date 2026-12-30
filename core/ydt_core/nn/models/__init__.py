import cattrs
from cattrs.strategies import configure_tagged_union

from ._base import ModelBase
from .alice import (
    AliceAI80BA3BLanguageModelConfig,
    AliceAIDebugLanguageModelConfig,
    AliceAILanguageModelConfig,
)
from .glm4_moe import (
    GLM4MoEDebugLanguageModelConfig,
    GLM4MoELanguageModelConfig,
    GLM45AirLanguageModelConfig,
)
from .gpt_oss import (
    GPTOSS20BLanguageModelConfig,
    GPTOSS120BLanguageModelConfig,
    GPTOSSDebugLanguageModelConfig,
    GPTOSSLanguageModelConfig,
)
from .hf.alice import AliceAIDebugHFLanguageModelConfig, AliceAIHFLanguageModelConfig
from .hf.glm4_moe import GLM4MoEDebugHFLanguageModelConfig
from .hf.llama3 import Llama3DebugHFLanguageModelConfig
from .hf.mistral4 import (
    Mistral4DebugHFLanguageModelConfig,
    Mistral4HFLanguageModelConfig,
)
from .hf.qwen3 import Qwen3DebugHFLanguageModelConfig
from .hf.qwen3_moe import Qwen3MoEDebugHFLanguageModelConfig
from .hf.qwen3_next import (
    Qwen3MoENextDebugHFLanguageModelConfig,
)
from .hf.qwen35 import (
    Qwen35DebugHFLanguageModelConfig,
)
from .hf.qwen35_moe import (
    Qwen35MoEDebugHFLanguageModelConfig,
)
from .hf.qwen38 import Qwen38DebugHFLanguageModelConfig, Qwen38HFLanguageModelConfig
from .language_model import LanguageModelConfig
from .llama3 import (
    Llama3DebugLanguageModelConfig,
    Llama3LanguageModelConfig,
    Llama31BLanguageModelConfig,
    Llama38BLanguageModelConfig,
    Llama370BLanguageModelConfig,
)
from .ministral3 import Ministral3LanguageModelConfig
from .mistral4 import (
    Mistral4DebugLanguageModelConfig,
    Mistral4LanguageModelConfig,
    MistralSmall4LanguageModelConfig,
)
from .qwen3 import (
    Qwen3DebugLanguageModelConfig,
    Qwen38BLanguageModelConfig,
    Qwen332BLanguageModelConfig,
)
from .qwen3_moe import (
    Qwen3MoE30BA3B2507LanguageModelConfig,
    Qwen3MoE30BA3BLanguageModelConfig,
    Qwen3MoE235A22B2507LanguageModelConfig,
    Qwen3MoE235A22BLanguageModelConfig,
    Qwen3MoEDebugLanguageModelConfig,
    Qwen3MoELanguageModelConfig,
)
from .qwen3_next import (
    Qwen3MoENext80BA3BLanguageModelConfig,
    Qwen3MoENextDebugLanguageModelConfig,
)
from .qwen35 import (
    Qwen35DebugLanguageModelConfig,
    Qwen35Dense27BLanguageModelConfig,
    Qwen35LanguageModelConfig,
)
from .qwen35_moe import (
    Qwen35MoE35BA3BLanguageModelConfig,
    Qwen35MoE122BA10BLanguageModelConfig,
    Qwen35MoE397BA17BLanguageModelConfig,
    Qwen35MoEDebugLanguageModelConfig,
    Qwen35MoELanguageModelConfig,
)
from .qwen38 import (
    Qwen38QSADebugLanguageModelConfig,
    Qwen38QSAFlashNextLanguageModelConfig,
    Qwen38QSALanguageModelConfig,
)

type LanguageModelConfigRegistry = (
    LanguageModelConfig
    | GPTOSSLanguageModelConfig
    | GPTOSS20BLanguageModelConfig
    | GPTOSS120BLanguageModelConfig
    | GPTOSSDebugLanguageModelConfig
    | Ministral3LanguageModelConfig
    | Mistral4LanguageModelConfig
    | Mistral4DebugLanguageModelConfig
    | MistralSmall4LanguageModelConfig
    | GLM4MoELanguageModelConfig
    | GLM4MoEDebugLanguageModelConfig
    | GLM45AirLanguageModelConfig
    | Llama3DebugLanguageModelConfig
    | Llama3LanguageModelConfig
    | Llama31BLanguageModelConfig
    | Llama38BLanguageModelConfig
    | Llama370BLanguageModelConfig
    | Qwen3DebugLanguageModelConfig
    | Qwen38BLanguageModelConfig
    | Qwen332BLanguageModelConfig
    | Qwen3MoEDebugLanguageModelConfig
    | Qwen3MoELanguageModelConfig
    | Qwen3MoE30BA3BLanguageModelConfig
    | Qwen3MoE30BA3B2507LanguageModelConfig
    | Qwen3MoE235A22BLanguageModelConfig
    | Qwen3MoE235A22B2507LanguageModelConfig
    | Qwen3MoENextDebugLanguageModelConfig
    | Qwen3MoENext80BA3BLanguageModelConfig
    | AliceAILanguageModelConfig
    | AliceAI80BA3BLanguageModelConfig
    | AliceAIDebugLanguageModelConfig
    | Qwen35DebugLanguageModelConfig
    | Qwen35Dense27BLanguageModelConfig
    | Qwen35LanguageModelConfig
    | Qwen35MoE397BA17BLanguageModelConfig
    | Qwen35MoEDebugLanguageModelConfig
    | Qwen35MoELanguageModelConfig
    | Qwen35MoE35BA3BLanguageModelConfig
    | Qwen35MoE122BA10BLanguageModelConfig
    | Qwen38QSALanguageModelConfig
    | Qwen38QSADebugLanguageModelConfig
    | Qwen38QSAFlashNextLanguageModelConfig
)

configure_tagged_union(
    LanguageModelConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

type HFLanguageModelConfigRegistry = (
    AliceAIHFLanguageModelConfig
    | Mistral4HFLanguageModelConfig
    | Mistral4DebugHFLanguageModelConfig
    | AliceAIDebugHFLanguageModelConfig
    | Llama3DebugHFLanguageModelConfig
    | GLM4MoEDebugHFLanguageModelConfig
    | Qwen3DebugHFLanguageModelConfig
    | Qwen3MoEDebugHFLanguageModelConfig
    | Qwen3MoENextDebugHFLanguageModelConfig
    | Qwen35DebugHFLanguageModelConfig
    | Qwen35MoEDebugHFLanguageModelConfig
    | Qwen38DebugHFLanguageModelConfig
    | Qwen38HFLanguageModelConfig
)


configure_tagged_union(
    HFLanguageModelConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


__all__ = [
    "HFLanguageModelConfigRegistry",
    "LanguageModelConfigRegistry",
    "ModelBase",
]

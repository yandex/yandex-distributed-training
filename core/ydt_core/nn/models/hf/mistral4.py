from typing import Any, ClassVar

import attrs
from transformers import Mistral4Config, Mistral4ForCausalLM

from ydt_core.nn.models.mistral4 import Mistral4DebugLanguageModelConfig

from ._base import HFLanguageModelBase, HFLanguageModelConfigBase


@attrs.define(slots=False)
class Mistral4HFLanguageModelConfig(
    HFLanguageModelConfigBase["Mistral4HFLanguageModel"]
):
    type: ClassVar = "HF-Mistral4"

    def build_module(self) -> "Mistral4HFLanguageModel":
        return Mistral4HFLanguageModel(self)


class Mistral4HFLanguageModel(HFLanguageModelBase):
    def __init__(self, config: Mistral4HFLanguageModelConfig) -> None:
        super().__init__(config=config)
        self.hf_model = Mistral4ForCausalLM(  # type: ignore[no-untyped-call]
            Mistral4Config.from_dict(config.config_dict.copy())
        )


@attrs.define(slots=False)
class Mistral4DebugHFLanguageModelConfig(Mistral4HFLanguageModelConfig):
    type: ClassVar = "HF-Mistral4-debug"
    config_dict: dict[str, Any] = attrs.field(
        factory=lambda: Mistral4DebugLanguageModelConfig().to_hf_config().to_dict()
    )

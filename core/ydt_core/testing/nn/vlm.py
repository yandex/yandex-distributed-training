import attrs

from ydt_core.nn.models.llama3 import Llama3DebugLanguageModelConfig
from ydt_core.nn.models.vlm import VLMConfig
from ydt_core.nn.modules.vision.adapter import ConcatMLPConfig
from ydt_core.nn.modules.vision.configs import Siglip2GiantConfig


@attrs.define(slots=False)
class NanoVLMConfig(VLMConfig):
    vision_encoder: Siglip2GiantConfig = attrs.field(
        factory=lambda: Siglip2GiantConfig(n_layers=2)
    )
    adapter: ConcatMLPConfig = attrs.field(
        factory=lambda: ConcatMLPConfig(hidden_size=1536, output_hidden_size=256)
    )
    language_model: Llama3DebugLanguageModelConfig = attrs.field(
        factory=lambda: Llama3DebugLanguageModelConfig(num_token_embeddings=129152)
    )
    image_token_id: int = 129024

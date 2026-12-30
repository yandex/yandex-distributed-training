from typing import ClassVar

import attrs
import cattrs
from cattrs.strategies import configure_tagged_union

from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttentionConfig,
)
from ydt_core.nn.modules.mlp import GELUTanhConfig
from ydt_core.nn.modules.norm import LayerNormConfig
from ydt_core.nn.modules.rope import VisionRotaryConfig
from ydt_core.nn.modules.transformer import fill_dense_block_defaults

from .block import (
    Qwen35ViTTransformerBlockConfig,
    ViTTransformerBlockConfig,
)
from .embeddings import (
    Qwen35VisionEmbeddingsConfig,
    VisionEmbeddingsConfig,
)
from .pixtral import PixtralVisionTransformerConfig
from .positional_encoding import (
    LearnablePositionalEncodingConfig,
)
from .transformer import (
    Qwen35VisionTransformer,
    VisionTransformer,
    VisionTransformerConfig,
    VisionTransformerConfigBase,
    fill_vision_embeddings_defaults,
)


@attrs.define(slots=False)
class Siglip2So400Config(VisionTransformerConfig):
    type: ClassVar = "Siglip2So400"
    dim: int = 1152
    n_layers: int = 26
    bias: bool = True

    vision_embeddings: VisionEmbeddingsConfig = attrs.field(
        factory=lambda: VisionEmbeddingsConfig(
            num_positions=1024,
            patch_size=14,
            num_channels=3,
            patch_embedding_bias=True,
            positional_encoding=LearnablePositionalEncodingConfig(),
        ),
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    block: ViTTransformerBlockConfig = attrs.field(
        factory=lambda: ViTTransformerBlockConfig(
            pre_attn_norm=LayerNormConfig(eps=1e-6),
            attention=GroupedQueryAttentionConfig(
                n_heads=16,
                n_kv_heads=16,
                head_dim=72,
                causal=False,
            ),
            pre_ffn_norm=LayerNormConfig(eps=1e-6),
            feed_forward=GELUTanhConfig(hidden_dim=4304),
        ),
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> VisionTransformer:
        return VisionTransformer(self)


@attrs.define(slots=False)
class Siglip2GiantConfig(VisionTransformerConfig):
    type: ClassVar = "Siglip2Giant"
    dim: int = 1536
    n_layers: int = 39
    bias: bool = True
    vision_embeddings: VisionEmbeddingsConfig = attrs.field(
        factory=lambda: VisionEmbeddingsConfig(
            num_positions=1024,
            patch_size=16,
            num_channels=3,
            patch_embedding_bias=True,
            positional_encoding=LearnablePositionalEncodingConfig(),
        ),
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    block: ViTTransformerBlockConfig = attrs.field(
        factory=lambda: ViTTransformerBlockConfig(
            pre_attn_norm=LayerNormConfig(eps=1e-6),
            attention=GroupedQueryAttentionConfig(
                n_heads=16,
                n_kv_heads=16,
                head_dim=96,
                causal=False,
            ),
            pre_ffn_norm=LayerNormConfig(eps=1e-6),
            feed_forward=GELUTanhConfig(hidden_dim=6144),
        ),
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> VisionTransformer:
        return VisionTransformer(self)


@attrs.define(slots=False)
class Qwen3VisionTransformerConfig(VisionTransformerConfig):
    type: ClassVar = "Qwen3VisionTransformer"

    dim: int = 1152
    n_layers: int = 27
    bias: bool = True
    vision_embeddings: VisionEmbeddingsConfig = attrs.field(
        factory=lambda: VisionEmbeddingsConfig(
            num_positions=2304,
            patch_size=16,
            num_channels=3,
            patch_embedding_bias=True,
            positional_encoding=LearnablePositionalEncodingConfig(),
        ),
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    block: ViTTransformerBlockConfig = attrs.field(
        factory=lambda: ViTTransformerBlockConfig(
            pre_attn_norm=LayerNormConfig(eps=1e-6),
            attention=GroupedQueryAttentionConfig(
                n_heads=16,
                n_kv_heads=16,
                head_dim=72,
                causal=False,
                rope=VisionRotaryConfig(dim=36),
            ),
            pre_ffn_norm=LayerNormConfig(eps=1e-6),
            feed_forward=GELUTanhConfig(hidden_dim=4304),
        ),
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen35VisionTransformerConfig(
    VisionTransformerConfigBase[Qwen35VisionTransformer]
):
    type: ClassVar = "Qwen35VisionTransformer"

    dim: int = 1152
    n_layers: int = 27
    bias: bool = True
    vision_embeddings: Qwen35VisionEmbeddingsConfig = attrs.field(
        factory=lambda: Qwen35VisionEmbeddingsConfig(
            num_positions=2304,
            patch_size=16,
            num_channels=3,
            patch_embedding_bias=True,
            positional_encoding=LearnablePositionalEncodingConfig(),
        ),
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    block: Qwen35ViTTransformerBlockConfig = attrs.field(
        factory=lambda: Qwen35ViTTransformerBlockConfig(
            pre_attn_norm=LayerNormConfig(eps=1e-6),
            attention=GroupedQueryAttentionConfig(
                n_heads=16,
                n_kv_heads=16,
                head_dim=72,
                causal=False,
                rope=VisionRotaryConfig(dim=36),
            ),
            pre_ffn_norm=LayerNormConfig(eps=1e-6),
            feed_forward=GELUTanhConfig(hidden_dim=4304),
        ),
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "Qwen35VisionTransformer":
        return Qwen35VisionTransformer(self)


type VisionEncoderConfigRegistry = (
    VisionTransformerConfig
    | PixtralVisionTransformerConfig
    | Siglip2So400Config
    | Siglip2GiantConfig
    | Qwen3VisionTransformerConfig
    | Qwen35VisionTransformerConfig
)

configure_tagged_union(
    VisionEncoderConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

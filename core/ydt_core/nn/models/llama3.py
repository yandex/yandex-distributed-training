from typing import Any, ClassVar, Literal, Self, cast

import attrs
from transformers.models.llama.configuration_llama import LlamaConfig as HFLlamaConfig

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    require_default_rope_parameters,
)
from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttention,
    GroupedQueryAttentionConfigBase,
    fill_rope_defaults,
)
from ydt_core.nn.modules.block import (
    DenseTransformerBlock,
    DenseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_dense_feed_forward_defaults,
)
from ydt_core.nn.modules.block import (
    fill_norm_defaults as fill_block_norm_defaults,
)
from ydt_core.nn.modules.mlp import GatedMLP, SwiGLUConfig
from ydt_core.nn.modules.norm import (
    RMSNorm,
    RMSNormConfig,
    require_uniform_norm_eps,
)
from ydt_core.nn.modules.rope import RoPE, RoPEConfig
from ydt_core.nn.modules.transformer import (
    Transformer,
    TransformerBlockDict,
    UniformBlockTransformerConfigBase,
    fill_dense_block_defaults,
)
from ydt_core.nn.modules.transformer import (
    fill_norm_defaults as fill_transformer_norm_defaults,
)

from .language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)


@attrs.define(slots=False)
class Llama3RMSNormConfig(RMSNormConfig):
    eps: float = 1e-5
    zero_centered: Literal[False] = False


@attrs.define(slots=False)
class Llama3RoPEConfig(RoPEConfig):
    interleaved: Literal[False] = False
    partial_rotary_factor: float = attrs.field(default=1.0, init=False)


@attrs.define(slots=False)
class Llama3GroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["Llama3GroupedQueryAttention"]
):
    rope: Llama3RoPEConfig = attrs.field(
        factory=lambda: Llama3RoPEConfig(theta=500000.0),
        converter=attrs.converters.optional(
            attrs.Converter(fill_rope_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    causal: Literal[True] = True
    # Plain None becomes a missing attrs type and breaks Tyro CLI generation.
    qk_norm: Literal[None] = None
    gated: Literal[False] = False

    def build_module(self) -> "Llama3GroupedQueryAttention":
        return Llama3GroupedQueryAttention(self)


class Llama3GroupedQueryAttention(GroupedQueryAttention):
    config: Llama3GroupedQueryAttentionConfig

    def __init__(self, config: Llama3GroupedQueryAttentionConfig):
        super().__init__(config=config)

    rope: RoPE


@attrs.define(slots=False)
class Llama3TransformerBlockConfig(
    DenseTransformerBlockConfigBase["Llama3TransformerBlock"]
):
    pre_attn_norm: Llama3RMSNormConfig = attrs.field(
        factory=Llama3RMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Llama3GroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Llama3RMSNormConfig = attrs.field(
        factory=Llama3RMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: SwiGLUConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Llama3TransformerBlock":
        return Llama3TransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Llama3TransformerBlock(DenseTransformerBlock):
    config: Llama3TransformerBlockConfig

    def __init__(
        self,
        config: Llama3TransformerBlockConfig,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ):
        super().__init__(
            config=config,
            block_index=block_index,
            engram_index=engram_index,
        )

    pre_attn_norm: RMSNorm
    attention: Llama3GroupedQueryAttention
    pre_ffn_norm: RMSNorm
    feed_forward: GatedMLP


@attrs.define(slots=False)
class Llama3TransformerConfig(
    UniformBlockTransformerConfigBase[Llama3TransformerBlockConfig, "Llama3Transformer"]
):
    bias: bool = False
    block: Llama3TransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: Llama3RMSNormConfig = attrs.field(
        factory=Llama3RMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def __attrs_post_init__(self) -> None:
        require_uniform_norm_eps(
            (self.norm, self.block.pre_attn_norm, self.block.pre_ffn_norm),
            model_name="Llama3",
        )

    def build_module(self) -> "Llama3Transformer":
        return Llama3Transformer(self)


class Llama3Transformer(Transformer):
    config: Llama3TransformerConfig

    def __init__(self, config: Llama3TransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[Llama3TransformerBlock]
    norm: RMSNorm


@attrs.define(slots=False)
class Llama3LanguageModelConfig(
    LanguageModelConfigBase["Llama3LanguageModel"],
    HFConfigConvertible[HFLlamaConfig],
):
    type: ClassVar = "Llama-3"
    transformer: Llama3TransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: HFLlamaConfig, /) -> Self:
        rope_parameters = require_default_rope_parameters(
            hf_config.rope_parameters, model_name="Llama3"
        )
        check_common_hf_import_constraints(
            model_name="Llama3",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )

        head_dim = hf_config.head_dim
        if head_dim is None:
            raise ValueError("Llama3 HF config must define head_dim")

        def make_norm() -> Llama3RMSNormConfig:
            return Llama3RMSNormConfig(
                eps=hf_config.rms_norm_eps,
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=Llama3TransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                block=Llama3TransformerBlockConfig(
                    pre_attn_norm=make_norm(),
                    attention=Llama3GroupedQueryAttentionConfig(
                        bias=hf_config.attention_bias,
                        n_heads=hf_config.num_attention_heads,
                        n_kv_heads=hf_config.num_key_value_heads,
                        head_dim=head_dim,
                        rope=Llama3RoPEConfig(theta=rope_parameters["rope_theta"]),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=SwiGLUConfig(
                        bias=hf_config.mlp_bias,
                        hidden_dim=hf_config.intermediate_size,
                    ),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFLlamaConfig:
        transformer = self.transformer
        block = transformer.block
        attention = block.attention
        feed_forward = block.feed_forward

        return HFLlamaConfig(
            architectures=["LlamaForCausalLM"],
            attention_bias=attention.bias,
            attention_dropout=0.0,
            head_dim=attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            intermediate_size=feed_forward.hidden_dim,
            max_position_embeddings=8192,
            mlp_bias=feed_forward.bias,
            num_attention_heads=attention.n_heads,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=attention.n_kv_heads,
            pretraining_tp=1,
            # LlamaConfig incorrectly annotates this float parameter as int.
            rms_norm_eps=cast("Any", transformer.norm.eps),
            rope_parameters={
                "rope_theta": attention.rope.theta,
                "rope_type": "default",
            },
            tie_word_embeddings=False,
            use_cache=True,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "Llama3LanguageModel":
        return Llama3LanguageModel(self)


class Llama3LanguageModel(LanguageModel):
    config: Llama3LanguageModelConfig

    def __init__(self, config: Llama3LanguageModelConfig):
        super().__init__(config=config)

    transformer: Llama3Transformer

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
        config_dict.update(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )
        return config_dict


@attrs.define(slots=False)
class Llama3DebugLanguageModelConfig(Llama3LanguageModelConfig):
    type: ClassVar = "Llama-3-debug"
    dim: int = 256
    num_token_embeddings: int = 128256
    transformer: Llama3TransformerConfig = attrs.field(
        factory=lambda: Llama3TransformerConfig(
            num_layers=6,
            block=Llama3TransformerBlockConfig(
                feed_forward=SwiGLUConfig(hidden_dim=1024),
                attention=Llama3GroupedQueryAttentionConfig(
                    n_kv_heads=4,
                    n_heads=16,
                    head_dim=16,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Llama31BLanguageModelConfig(Llama3LanguageModelConfig):
    type: ClassVar = "Llama-3-1B"
    dim: int = 2048
    num_token_embeddings: int = 128256
    transformer: Llama3TransformerConfig = attrs.field(
        factory=lambda: Llama3TransformerConfig(
            num_layers=16,
            block=Llama3TransformerBlockConfig(
                feed_forward=SwiGLUConfig(hidden_dim=8192),
                attention=Llama3GroupedQueryAttentionConfig(
                    n_kv_heads=8,
                    n_heads=32,
                    head_dim=64,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Llama38BLanguageModelConfig(Llama3LanguageModelConfig):
    type: ClassVar = "Llama-3-8B"
    dim: int = 4096
    num_token_embeddings: int = 128256
    transformer: Llama3TransformerConfig = attrs.field(
        factory=lambda: Llama3TransformerConfig(
            num_layers=32,
            block=Llama3TransformerBlockConfig(
                feed_forward=SwiGLUConfig(hidden_dim=14336),
                attention=Llama3GroupedQueryAttentionConfig(
                    n_kv_heads=8,
                    n_heads=32,
                    head_dim=128,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Llama370BLanguageModelConfig(Llama3LanguageModelConfig):
    type: ClassVar = "Llama-3-70B"
    dim: int = 8192
    num_token_embeddings: int = 128256
    transformer: Llama3TransformerConfig = attrs.field(
        factory=lambda: Llama3TransformerConfig(
            num_layers=80,
            block=Llama3TransformerBlockConfig(
                feed_forward=SwiGLUConfig(hidden_dim=28672),
                attention=Llama3GroupedQueryAttentionConfig(
                    n_kv_heads=8,
                    n_heads=64,
                    head_dim=128,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

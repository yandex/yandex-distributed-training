from typing import Any, ClassVar, Literal, Self

import attrs
from transformers.models.qwen3.configuration_qwen3 import (
    Qwen3Config as HFQwen3Config,
)

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    require_default_rope_parameters,
)
from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttention,
    GroupedQueryAttentionConfigBase,
    fill_qk_norm_defaults,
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
class Qwen3RMSNormConfig(RMSNormConfig):
    eps: float = 1e-6
    zero_centered: Literal[False] = False


@attrs.define(slots=False)
class Qwen3RoPEConfig(RoPEConfig):
    interleaved: Literal[False] = False
    partial_rotary_factor: float = attrs.field(default=1.0, init=False)


@attrs.define(slots=False)
class Qwen3SwiGLUConfig(SwiGLUConfig):
    bias: Literal[False] = False


@attrs.define(slots=False)
class Qwen3GroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["Qwen3GroupedQueryAttention"]
):
    rope: Qwen3RoPEConfig = attrs.field(
        factory=lambda: Qwen3RoPEConfig(theta=1000000.0),
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    qk_norm: Qwen3RMSNormConfig = attrs.field(
        factory=Qwen3RMSNormConfig,
        converter=attrs.Converter(fill_qk_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    causal: Literal[True] = True
    gated: Literal[False] = False

    def build_module(self) -> "Qwen3GroupedQueryAttention":
        return Qwen3GroupedQueryAttention(self)


class Qwen3GroupedQueryAttention(GroupedQueryAttention):
    config: Qwen3GroupedQueryAttentionConfig

    def __init__(self, config: Qwen3GroupedQueryAttentionConfig):
        super().__init__(config=config)

    rope: RoPE
    q_norm: RMSNorm
    k_norm: RMSNorm


@attrs.define(slots=False)
class Qwen3TransformerBlockConfig(
    DenseTransformerBlockConfigBase["Qwen3TransformerBlock"]
):
    pre_attn_norm: Qwen3RMSNormConfig = attrs.field(
        factory=Qwen3RMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen3GroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Qwen3RMSNormConfig = attrs.field(
        factory=Qwen3RMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: Qwen3SwiGLUConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Qwen3TransformerBlock":
        return Qwen3TransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen3TransformerBlock(DenseTransformerBlock):
    config: Qwen3TransformerBlockConfig

    def __init__(
        self,
        config: Qwen3TransformerBlockConfig,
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
    attention: Qwen3GroupedQueryAttention
    pre_ffn_norm: RMSNorm
    feed_forward: GatedMLP


@attrs.define(slots=False)
class Qwen3TransformerConfig(
    UniformBlockTransformerConfigBase[Qwen3TransformerBlockConfig, "Qwen3Transformer"]
):
    bias: Literal[False] = False
    block: Qwen3TransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: Qwen3RMSNormConfig = attrs.field(
        factory=Qwen3RMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def __attrs_post_init__(self) -> None:
        require_uniform_norm_eps(
            (
                self.norm,
                self.block.pre_attn_norm,
                self.block.pre_ffn_norm,
                self.block.attention.qk_norm,
            ),
            model_name="Qwen3",
        )

    def build_module(self) -> "Qwen3Transformer":
        return Qwen3Transformer(self)


class Qwen3Transformer(Transformer):
    config: Qwen3TransformerConfig

    def __init__(self, config: Qwen3TransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[Qwen3TransformerBlock]
    norm: RMSNorm


@attrs.define(slots=False)
class Qwen3LanguageModelConfig(
    LanguageModelConfigBase["Qwen3LanguageModel"],
    HFConfigConvertible[HFQwen3Config],
):
    type: ClassVar = "Qwen3"
    transformer: Qwen3TransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: HFQwen3Config, /) -> Self:
        rope_parameters = require_default_rope_parameters(
            hf_config.rope_parameters, model_name="Qwen3"
        )
        check_common_hf_import_constraints(
            model_name="Qwen3",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        if hf_config.use_sliding_window or (
            hf_config.layer_types is not None
            and any(
                layer_type != "full_attention" for layer_type in hf_config.layer_types
            )
        ):
            raise ValueError("Qwen3 YDT model does not support sliding attention")

        def make_norm() -> Qwen3RMSNormConfig:
            return Qwen3RMSNormConfig(
                eps=hf_config.rms_norm_eps,
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=Qwen3TransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                block=Qwen3TransformerBlockConfig(
                    pre_attn_norm=make_norm(),
                    attention=Qwen3GroupedQueryAttentionConfig(
                        bias=hf_config.attention_bias,
                        n_heads=hf_config.num_attention_heads,
                        n_kv_heads=hf_config.num_key_value_heads,
                        head_dim=hf_config.head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen3RoPEConfig(theta=rope_parameters["rope_theta"]),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=Qwen3SwiGLUConfig(
                        hidden_dim=hf_config.intermediate_size,
                    ),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFQwen3Config:
        transformer = self.transformer
        block = transformer.block
        attention = block.attention
        feed_forward = block.feed_forward

        return HFQwen3Config(
            architectures=["Qwen3ForCausalLM"],
            attention_bias=attention.bias,
            attention_dropout=0.0,
            head_dim=attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            intermediate_size=feed_forward.hidden_dim,
            max_position_embeddings=32768,
            max_window_layers=transformer.num_layers,
            num_attention_heads=attention.n_heads,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=attention.n_kv_heads,
            rms_norm_eps=transformer.norm.eps,
            rope_parameters={
                "rope_theta": attention.rope.theta,
                "rope_type": "default",
            },
            tie_word_embeddings=False,
            use_cache=True,
            use_sliding_window=False,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "Qwen3LanguageModel":
        return Qwen3LanguageModel(self)


class Qwen3LanguageModel(LanguageModel):
    config: Qwen3LanguageModelConfig

    def __init__(self, config: Qwen3LanguageModelConfig):
        super().__init__(config=config)

    transformer: Qwen3Transformer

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
class Qwen3DebugLanguageModelConfig(Qwen3LanguageModelConfig):
    type: ClassVar = "Qwen3-debug"
    dim: int = 256
    num_token_embeddings: int = 151936
    transformer: Qwen3TransformerConfig = attrs.field(
        factory=lambda: Qwen3TransformerConfig(
            num_layers=6,
            block=Qwen3TransformerBlockConfig(
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=1024),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4,
                    n_heads=16,
                    head_dim=16,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen38BLanguageModelConfig(Qwen3LanguageModelConfig):
    type: ClassVar = "Qwen3-8B"
    dim: int = 4096
    num_token_embeddings: int = 151936
    transformer: Qwen3TransformerConfig = attrs.field(
        factory=lambda: Qwen3TransformerConfig(
            num_layers=36,
            block=Qwen3TransformerBlockConfig(
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=12288),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=8,
                    n_heads=32,
                    head_dim=128,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen332BLanguageModelConfig(Qwen3LanguageModelConfig):
    type: ClassVar = "Qwen3-32B"
    dim: int = 5120
    num_token_embeddings: int = 151936
    transformer: Qwen3TransformerConfig = attrs.field(
        factory=lambda: Qwen3TransformerConfig(
            num_layers=64,
            block=Qwen3TransformerBlockConfig(
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=25600),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=8,
                    n_heads=64,
                    head_dim=128,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

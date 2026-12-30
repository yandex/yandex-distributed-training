from typing import Any, ClassVar, Literal, Self

import attrs
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config as HFQwen3_5Config,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5TextConfig as HFQwen3_5TextConfig,
)

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    hf_layer_types_to_ydt_full_attention_layers,
    require_default_rope_parameters,
    ydt_full_attention_layers_to_hf_layer_types,
)
from ydt_core.nn.models.language_model import fill_transformer_defaults
from ydt_core.nn.models.qwen3 import Qwen3SwiGLUConfig
from ydt_core.nn.models.qwen3_next import (
    Qwen3MoENextOutputRMSNormConfig,
    Qwen3MoENextRMSNormConfig,
)
from ydt_core.nn.models.qwen35_moe import (
    Qwen35GatedDeltaNet,
    Qwen35GatedDeltaNetConfig,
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
from ydt_core.nn.modules.mlp import GatedMLP
from ydt_core.nn.modules.norm import (
    RMSNorm,
    require_uniform_norm_eps,
)
from ydt_core.nn.modules.rope import MRoPE, MRoPEConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    Transformer,
    TransformerBlockDict,
    fill_dense_block_defaults,
)
from ydt_core.nn.modules.transformer import (
    fill_norm_defaults as fill_transformer_norm_defaults,
)

from .language_model import (
    LanguageModel,
    LanguageModelConfigBase,
)


@attrs.define(slots=False)
class Qwen35MRoPEConfig(MRoPEConfig):
    interleaved: Literal[False] = False
    theta: float = 10000.0

    mrope_section: list[int] = attrs.field(factory=lambda: [11, 11, 10])
    mrope_interleaved: Literal[True] = True


@attrs.define(slots=False)
class Qwen35GatedGroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["Qwen35GatedGroupedQueryAttention"]
):
    bias: Literal[False] = False
    rope: Qwen35MRoPEConfig = attrs.field(
        factory=Qwen35MRoPEConfig,
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    qk_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_qk_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    causal: Literal[True] = True
    gated: Literal[True] = True

    def build_module(self) -> "Qwen35GatedGroupedQueryAttention":
        return Qwen35GatedGroupedQueryAttention(self)


class Qwen35GatedGroupedQueryAttention(GroupedQueryAttention):
    config: Qwen35GatedGroupedQueryAttentionConfig

    def __init__(self, config: Qwen35GatedGroupedQueryAttentionConfig):
        super().__init__(config=config)

    rope: MRoPE
    q_norm: RMSNorm
    k_norm: RMSNorm


@attrs.define(slots=False)
class Qwen35GQATransformerBlockConfig(
    DenseTransformerBlockConfigBase["Qwen35GQATransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen35GatedGroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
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
    ) -> "Qwen35GQATransformerBlock":
        return Qwen35GQATransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen35GQATransformerBlock(DenseTransformerBlock):
    config: Qwen35GQATransformerBlockConfig

    def __init__(
        self,
        config: Qwen35GQATransformerBlockConfig,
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
    attention: Qwen35GatedGroupedQueryAttention
    pre_ffn_norm: RMSNorm
    feed_forward: GatedMLP


@attrs.define(slots=False)
class Qwen35LinearTransformerBlockConfig(
    DenseTransformerBlockConfigBase["Qwen35LinearTransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen35GatedDeltaNetConfig = attrs.field(
        factory=Qwen35GatedDeltaNetConfig,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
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
    ) -> "Qwen35LinearTransformerBlock":
        return Qwen35LinearTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen35LinearTransformerBlock(DenseTransformerBlock):
    config: Qwen35LinearTransformerBlockConfig

    def __init__(
        self,
        config: Qwen35LinearTransformerBlockConfig,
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
    attention: Qwen35GatedDeltaNet
    pre_ffn_norm: RMSNorm
    feed_forward: GatedMLP


@attrs.define(slots=False)
class Qwen35HybridDenseTransformerConfig(
    HybridBlockTransformerConfigBase[
        Qwen35GQATransformerBlockConfig,
        Qwen35LinearTransformerBlockConfig,
        "Qwen35HybridDenseTransformer",
    ]
):
    bias: Literal[False] = False

    full_attention_block: Qwen35GQATransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: Qwen35LinearTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        require_uniform_norm_eps(
            (
                self.norm,
                self.full_attention_block.pre_attn_norm,
                self.full_attention_block.pre_ffn_norm,
                self.full_attention_block.attention.qk_norm,
                self.linear_attention_block.pre_attn_norm,
                self.linear_attention_block.pre_ffn_norm,
                self.linear_attention_block.attention.o_norm,
            ),
            model_name="Qwen3.5",
        )
        if (
            self.full_attention_block.feed_forward.hidden_dim
            != self.linear_attention_block.feed_forward.hidden_dim
        ):
            raise ValueError(
                "Qwen3.5 requires MLP hidden_dim to match between full-attention "
                "and linear-attention blocks"
            )

    def build_module(self) -> "Qwen35HybridDenseTransformer":
        return Qwen35HybridDenseTransformer(self)


class Qwen35HybridDenseTransformer(Transformer):
    config: Qwen35HybridDenseTransformerConfig

    def __init__(self, config: Qwen35HybridDenseTransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[
        Qwen35GQATransformerBlock | Qwen35LinearTransformerBlock
    ]
    norm: RMSNorm


@attrs.define(slots=False)
class Qwen35LanguageModelConfig(
    LanguageModelConfigBase["Qwen35LanguageModel"],
    HFConfigConvertible[HFQwen3_5TextConfig],
):
    type: ClassVar = "Qwen3.5"
    max_position_embeddings: int = attrs.field(default=32768, kw_only=True)
    transformer: Qwen35HybridDenseTransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(
        cls, hf_config: HFQwen3_5Config | HFQwen3_5TextConfig, /
    ) -> Self:
        text_config = (
            hf_config.text_config
            if isinstance(hf_config, HFQwen3_5Config)
            else hf_config
        )
        if not isinstance(text_config, HFQwen3_5TextConfig):
            raise TypeError("Expected a Qwen3_5TextConfig")
        rope_parameters = require_default_rope_parameters(
            text_config.rope_parameters, model_name="Qwen3.5"
        )
        check_common_hf_import_constraints(
            model_name="Qwen3.5",
            hidden_act=text_config.hidden_act,
            attention_dropout=text_config.attention_dropout,
            tie_word_embeddings=(
                hf_config.tie_word_embeddings or text_config.tie_word_embeddings
            ),
        )
        if text_config.attention_bias:
            raise ValueError(
                "Qwen3.5 HF conversion does not support gated attention bias"
            )
        full_attention_layers = hf_layer_types_to_ydt_full_attention_layers(
            text_config.layer_types, num_layers=text_config.num_hidden_layers
        )
        if not rope_parameters.get("mrope_interleaved", True):
            raise ValueError("Qwen3.5 requires interleaved MRoPE")

        def make_norm() -> Qwen3MoENextRMSNormConfig:
            return Qwen3MoENextRMSNormConfig(
                eps=text_config.rms_norm_eps,
            )

        def make_output_norm() -> Qwen3MoENextOutputRMSNormConfig:
            return Qwen3MoENextOutputRMSNormConfig(
                eps=text_config.rms_norm_eps,
            )

        def make_feed_forward() -> Qwen3SwiGLUConfig:
            return Qwen3SwiGLUConfig(hidden_dim=text_config.intermediate_size)

        return cls(
            dim=text_config.hidden_size,
            num_token_embeddings=text_config.vocab_size,
            base_init_std=text_config.initializer_range,
            max_position_embeddings=text_config.max_position_embeddings,
            transformer=Qwen35HybridDenseTransformerConfig(
                num_layers=text_config.num_hidden_layers,
                full_attention_layers=full_attention_layers,
                full_attention_block=Qwen35GQATransformerBlockConfig(
                    pre_attn_norm=make_norm(),
                    attention=Qwen35GatedGroupedQueryAttentionConfig(
                        n_heads=text_config.num_attention_heads,
                        n_kv_heads=text_config.num_key_value_heads,
                        head_dim=text_config.head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen35MRoPEConfig(
                            theta=rope_parameters["rope_theta"],
                            partial_rotary_factor=rope_parameters[
                                "partial_rotary_factor"
                            ],
                            mrope_section=list(
                                rope_parameters.get("mrope_section", [11, 11, 10])
                            ),
                        ),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                ),
                linear_attention_block=Qwen35LinearTransformerBlockConfig(
                    pre_attn_norm=make_norm(),
                    attention=Qwen35GatedDeltaNetConfig(
                        num_k_heads=text_config.linear_num_key_heads,
                        num_v_heads=text_config.linear_num_value_heads,
                        head_k_dim=text_config.linear_key_head_dim,
                        head_v_dim=text_config.linear_value_head_dim,
                        conv_kernel_size=text_config.linear_conv_kernel_dim,
                        o_norm=make_output_norm(),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFQwen3_5TextConfig:
        transformer = self.transformer
        full_attention_block = transformer.full_attention_block
        full_attention = full_attention_block.attention
        linear_attention_block = transformer.linear_attention_block
        linear_attention = linear_attention_block.attention
        full_feed_forward = full_attention_block.feed_forward
        rope = full_attention.rope
        layer_types = ydt_full_attention_layers_to_hf_layer_types(
            num_layers=transformer.num_layers,
            full_attention_layers=transformer.full_attention_layers,
        )

        return HFQwen3_5TextConfig(  # type: ignore[call-arg]
            architectures=["Qwen3_5ForCausalLM"],
            attention_bias=full_attention.bias,
            attention_dropout=0.0,
            head_dim=full_attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            intermediate_size=full_feed_forward.hidden_dim,
            layer_types=layer_types,
            linear_conv_kernel_dim=linear_attention.conv_kernel_size,
            linear_key_head_dim=linear_attention.head_k_dim,
            linear_num_key_heads=linear_attention.num_k_heads,
            linear_num_value_heads=linear_attention.num_v_heads,
            linear_value_head_dim=linear_attention.head_v_dim,
            max_position_embeddings=self.max_position_embeddings,
            num_attention_heads=full_attention.n_heads,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=full_attention.n_kv_heads,
            partial_rotary_factor=rope.partial_rotary_factor,
            rms_norm_eps=transformer.norm.eps,
            rope_parameters={
                "partial_rotary_factor": rope.partial_rotary_factor,
                "rope_theta": rope.theta,
                "rope_type": "default",
                "mrope_section": list(rope.mrope_section),
                "mrope_interleaved": rope.mrope_interleaved,
            },
            tie_word_embeddings=False,
            use_cache=False,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "Qwen35LanguageModel":
        return Qwen35LanguageModel(self)


class Qwen35LanguageModel(LanguageModel):
    config: Qwen35LanguageModelConfig

    def __init__(self, config: Qwen35LanguageModelConfig):
        super().__init__(config=config)

    transformer: Qwen35HybridDenseTransformer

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
class Qwen35DebugLanguageModelConfig(Qwen35LanguageModelConfig):
    type: ClassVar = "Qwen3.5-debug"
    dim: int = 256
    num_token_embeddings: int = 248320
    transformer: Qwen35HybridDenseTransformerConfig = attrs.field(
        factory=lambda: Qwen35HybridDenseTransformerConfig(
            num_layers=6,
            full_attention_layers=[i for i in range(6) if (i + 1) % 3 == 0],
            full_attention_block=Qwen35GQATransformerBlockConfig(
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=128),
                attention=Qwen35GatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=4,
                    head_dim=128,
                    rope=Qwen35MRoPEConfig(partial_rotary_factor=0.5),
                ),
            ),
            linear_attention_block=Qwen35LinearTransformerBlockConfig(
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=128),
                attention=Qwen35GatedDeltaNetConfig(
                    num_k_heads=2,
                    num_v_heads=4,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen35Dense27BLanguageModelConfig(Qwen35LanguageModelConfig):
    type: ClassVar = "Qwen3.5-27B"
    dim: int = 5120
    num_token_embeddings: int = 248320
    max_position_embeddings: int = attrs.field(default=262144, kw_only=True)
    transformer: Qwen35HybridDenseTransformerConfig = attrs.field(
        factory=lambda: Qwen35HybridDenseTransformerConfig(
            num_layers=64,
            full_attention_layers=list(range(3, 64, 4)),
            full_attention_block=Qwen35GQATransformerBlockConfig(
                attention=Qwen35GatedGroupedQueryAttentionConfig(
                    n_heads=24,
                    n_kv_heads=4,
                    head_dim=256,
                    rope=Qwen35MRoPEConfig(
                        theta=10_000_000.0, partial_rotary_factor=0.25
                    ),
                ),
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=17408),
            ),
            linear_attention_block=Qwen35LinearTransformerBlockConfig(
                attention=Qwen35GatedDeltaNetConfig(
                    num_k_heads=16,
                    num_v_heads=48,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
                feed_forward=Qwen3SwiGLUConfig(hidden_dim=17408),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

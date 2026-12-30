from typing import Any, ClassVar, Literal, Self, cast

import attrs
from transformers.models.qwen3_moe.configuration_qwen3_moe import (
    Qwen3MoeConfig as HFQwen3MoeConfig,
)

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    require_default_rope_parameters,
)
from ydt_core.nn.modules.block import (
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.block import fill_norm_defaults as fill_block_norm_defaults
from ydt_core.nn.modules.moe import (
    MoEConfig,
    fill_experts_defaults,
    fill_router_defaults,
)
from ydt_core.nn.modules.moe.experts import MoESwiGLUConfig
from ydt_core.nn.modules.moe.router import (
    LoadBalancingLossConfig,
    TopKRouterConfig,
)
from ydt_core.nn.modules.norm import RMSNorm, require_uniform_norm_eps
from ydt_core.nn.modules.transformer import (
    Transformer,
    TransformerBlockDict,
    UniformBlockTransformerConfigBase,
    fill_sparse_block_defaults,
    validate_load_balancing_loss,
)
from ydt_core.nn.modules.transformer import (
    fill_norm_defaults as fill_transformer_norm_defaults,
)

from .language_model import (
    LanguageModel,
    LanguageModelConfigBase,
    fill_transformer_defaults,
)
from .qwen3 import (
    Qwen3GroupedQueryAttention,
    Qwen3GroupedQueryAttentionConfig,
    Qwen3RMSNormConfig,
    Qwen3RoPEConfig,
)


@attrs.define(slots=False)
class Qwen3MoERouterConfig(TopKRouterConfig):
    bias: Literal[False] = False
    gating: Literal["softmax"] = "softmax"
    bias_correction: Literal[False] = False


@attrs.define(slots=False)
class Qwen3MoEConfig(MoEConfig):
    bias: Literal[False] = False
    router: Qwen3MoERouterConfig = attrs.field(
        factory=Qwen3MoERouterConfig,
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    experts: MoESwiGLUConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_experts_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    # Plain None becomes a missing attrs type and breaks Tyro CLI generation.
    shared_expert: None = None


@attrs.define(slots=False)
class Qwen3MoETransformerBlockConfig(
    SparseTransformerBlockConfigBase["Qwen3MoETransformerBlock"]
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
    feed_forward: Qwen3MoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Qwen3MoETransformerBlock":
        return Qwen3MoETransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen3MoETransformerBlock(SparseTransformerBlock):
    config: Qwen3MoETransformerBlockConfig

    def __init__(
        self,
        config: Qwen3MoETransformerBlockConfig,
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


@attrs.define(slots=False)
class Qwen3MoETransformerConfig(
    UniformBlockTransformerConfigBase[
        Qwen3MoETransformerBlockConfig, "Qwen3MoETransformer"
    ]
):
    bias: Literal[False] = False
    block: Qwen3MoETransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: Qwen3RMSNormConfig = attrs.field(
        factory=Qwen3RMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    load_balancing_loss: LoadBalancingLossConfig | None = attrs.field(
        factory=lambda: LoadBalancingLossConfig(coef=1e-3),
        validator=validate_load_balancing_loss,
    )

    def __attrs_post_init__(self) -> None:
        require_uniform_norm_eps(
            (
                self.norm,
                self.block.pre_attn_norm,
                self.block.pre_ffn_norm,
                self.block.attention.qk_norm,
            ),
            model_name="Qwen3-MoE",
        )
        if (
            self.block.feed_forward.num_experts != self.block.num_experts
            or self.block.feed_forward.top_k != self.block.top_k
        ):
            raise ValueError("Qwen3-MoE requires a uniform routing shape")

    def build_module(self) -> "Qwen3MoETransformer":
        return Qwen3MoETransformer(self)


class Qwen3MoETransformer(Transformer):
    config: Qwen3MoETransformerConfig

    def __init__(self, config: Qwen3MoETransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[Qwen3MoETransformerBlock]
    norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoELanguageModelConfig(
    LanguageModelConfigBase["Qwen3MoELanguageModel"],
    HFConfigConvertible[HFQwen3MoeConfig],
):
    type: ClassVar = "Qwen3-MoE"
    transformer: Qwen3MoETransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: HFQwen3MoeConfig, /) -> Self:
        rope_parameters = require_default_rope_parameters(
            hf_config.rope_parameters, model_name="Qwen3-MoE"
        )
        check_common_hf_import_constraints(
            model_name="Qwen3-MoE",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        if hf_config.sliding_window is not None:
            raise ValueError("Qwen3-MoE YDT model does not support sliding attention")
        if hf_config.decoder_sparse_step != 1 or hf_config.mlp_only_layers:
            raise ValueError("Qwen3-MoE YDT model requires every layer to use MoE")
        if not hf_config.norm_topk_prob:
            raise ValueError("Qwen3-MoE YDT model requires normalized top-k weights")

        head_dim = getattr(hf_config, "head_dim", None)
        if head_dim is None:
            head_dim = hf_config.hidden_size // hf_config.num_attention_heads

        def make_norm() -> Qwen3RMSNormConfig:
            return Qwen3RMSNormConfig(
                eps=hf_config.rms_norm_eps,
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=Qwen3MoETransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                # None and zero disable the auxiliary loss.
                load_balancing_loss=(
                    LoadBalancingLossConfig(coef=hf_config.router_aux_loss_coef)
                    if hf_config.router_aux_loss_coef
                    else None
                ),
                block=Qwen3MoETransformerBlockConfig(
                    num_experts=hf_config.num_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    attention=Qwen3GroupedQueryAttentionConfig(
                        bias=hf_config.attention_bias,
                        n_heads=hf_config.num_attention_heads,
                        n_kv_heads=hf_config.num_key_value_heads,
                        head_dim=head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen3RoPEConfig(theta=rope_parameters["rope_theta"]),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=Qwen3MoEConfig(
                        num_experts=hf_config.num_experts,
                        top_k=hf_config.num_experts_per_tok,
                        router=Qwen3MoERouterConfig(),
                        experts=MoESwiGLUConfig(
                            hidden_dim=hf_config.moe_intermediate_size,
                        ),
                    ),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFQwen3MoeConfig:
        transformer = self.transformer
        block = transformer.block
        attention = block.attention
        feed_forward = block.feed_forward
        experts = feed_forward.experts

        return HFQwen3MoeConfig(  # type: ignore[call-arg]
            architectures=["Qwen3MoeForCausalLM"],
            attention_bias=attention.bias,
            attention_dropout=0.0,
            decoder_sparse_step=1,
            head_dim=attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            max_position_embeddings=40960,
            # These two annotations in HF do not match their runtime values.
            mlp_only_layers=cast("Any", []),
            moe_intermediate_size=experts.hidden_dim,
            norm_topk_prob=True,
            num_attention_heads=attention.n_heads,
            num_experts=block.num_experts,
            num_experts_per_tok=block.top_k,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=attention.n_kv_heads,
            output_router_logits=False,
            rms_norm_eps=cast("Any", transformer.norm.eps),
            rope_parameters={
                "rope_theta": attention.rope.theta,
                "rope_type": "default",
            },
            router_aux_loss_coef=(
                transformer.load_balancing_loss.coef
                if transformer.load_balancing_loss is not None
                else 0.0
            ),
            sliding_window=None,
            tie_word_embeddings=False,
            use_cache=True,
            use_sliding_window=False,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "Qwen3MoELanguageModel":
        return Qwen3MoELanguageModel(self)


class Qwen3MoELanguageModel(LanguageModel):
    config: Qwen3MoELanguageModelConfig

    def __init__(self, config: Qwen3MoELanguageModelConfig):
        super().__init__(config=config)

    transformer: Qwen3MoETransformer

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
class Qwen3MoEDebugLanguageModelConfig(Qwen3MoELanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-debug"
    dim: int = 256
    num_token_embeddings: int = 151936
    transformer: Qwen3MoETransformerConfig = attrs.field(
        factory=lambda: Qwen3MoETransformerConfig(
            num_layers=6,
            block=Qwen3MoETransformerBlockConfig(
                num_experts=32,
                top_k=8,
                feed_forward=Qwen3MoEConfig(
                    router=Qwen3MoERouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=256),
                ),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4, n_heads=16, head_dim=16
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen3MoE30BA3BLanguageModelConfig(Qwen3MoELanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-30B-A3B"
    dim: int = 2048
    num_token_embeddings: int = 151936
    transformer: Qwen3MoETransformerConfig = attrs.field(
        factory=lambda: Qwen3MoETransformerConfig(
            num_layers=48,
            block=Qwen3MoETransformerBlockConfig(
                num_experts=128,
                top_k=8,
                feed_forward=Qwen3MoEConfig(
                    router=Qwen3MoERouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=768),
                ),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4, n_heads=32, head_dim=128
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen3MoE30BA3B2507LanguageModelConfig(Qwen3MoELanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-30B-A3B-2507"
    dim: int = 2048
    num_token_embeddings: int = 151936
    transformer: Qwen3MoETransformerConfig = attrs.field(
        factory=lambda: Qwen3MoETransformerConfig(
            num_layers=48,
            block=Qwen3MoETransformerBlockConfig(
                num_experts=128,
                top_k=8,
                feed_forward=Qwen3MoEConfig(
                    router=Qwen3MoERouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=768),
                ),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4,
                    n_heads=32,
                    head_dim=128,
                    rope=Qwen3RoPEConfig(theta=10_000_000),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen3MoE235A22BLanguageModelConfig(Qwen3MoELanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-235B-A22B"
    dim: int = 4096
    num_token_embeddings: int = 151936
    transformer: Qwen3MoETransformerConfig = attrs.field(
        factory=lambda: Qwen3MoETransformerConfig(
            num_layers=94,
            block=Qwen3MoETransformerBlockConfig(
                num_experts=128,
                top_k=8,
                feed_forward=Qwen3MoEConfig(
                    router=Qwen3MoERouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1536),
                ),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4, n_heads=64, head_dim=128
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen3MoE235A22B2507LanguageModelConfig(Qwen3MoELanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-235B-A22B-2507"
    dim: int = 4096
    num_token_embeddings: int = 151936
    transformer: Qwen3MoETransformerConfig = attrs.field(
        factory=lambda: Qwen3MoETransformerConfig(
            num_layers=94,
            block=Qwen3MoETransformerBlockConfig(
                num_experts=128,
                top_k=8,
                feed_forward=Qwen3MoEConfig(
                    router=Qwen3MoERouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=1536),
                ),
                attention=Qwen3GroupedQueryAttentionConfig(
                    n_kv_heads=4,
                    n_heads=64,
                    head_dim=128,
                    rope=Qwen3RoPEConfig(theta=5_000_000),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

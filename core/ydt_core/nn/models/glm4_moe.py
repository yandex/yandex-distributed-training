import copy
from collections.abc import Sequence
from typing import Any, ClassVar, Literal, Self, cast

import attrs
from transformers.models.glm4_moe.configuration_glm4_moe import Glm4MoeConfig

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
from ydt_core.nn.modules.attention.mask import AttentionMaskConfigRegistry
from ydt_core.nn.modules.block import (
    DenseTransformerBlock,
    DenseTransformerBlockConfigBase,
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_dense_feed_forward_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.block import fill_norm_defaults as fill_block_norm_defaults
from ydt_core.nn.modules.mlp import SwiGLUConfig
from ydt_core.nn.modules.moe import (
    MoEConfig,
    fill_experts_defaults,
    fill_router_defaults,
    fill_shared_expert_defaults,
)
from ydt_core.nn.modules.moe.experts import (
    MoESwiGLUConfig,
    SharedExpertGatedMLP,
    SharedExpertSwiGLUConfig,
)
from ydt_core.nn.modules.moe.router import (
    LoadBalancingLossConfig,
    TopKRouterConfig,
)
from ydt_core.nn.modules.norm import RMSNormConfig, require_uniform_norm_eps
from ydt_core.nn.modules.rope import RoPE, RoPEConfig
from ydt_core.nn.modules.transformer import (
    Transformer,
    TransformerConfigBase,
    fill_dense_block_defaults,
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


@attrs.define(slots=False)
class GLM4MoERMSNormConfig(RMSNormConfig):
    eps: float = 1e-5
    zero_centered: Literal[False] = False


@attrs.define(slots=False)
class GLM4MoERoPEConfig(RoPEConfig):
    theta: float = 1_000_000.0
    interleaved: Literal[False] = False
    partial_rotary_factor: float = 0.5


@attrs.define(slots=False)
class GLM4MoEGroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["GLM4MoEGroupedQueryAttention"]
):
    bias: Literal[True] = True
    output_bias: Literal[False] = False
    rope: GLM4MoERoPEConfig = attrs.field(
        factory=GLM4MoERoPEConfig,
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    causal: Literal[True] = True
    qk_norm: Literal[None] = None
    gated: Literal[False] = False

    def build_module(self) -> "GLM4MoEGroupedQueryAttention":
        return GLM4MoEGroupedQueryAttention(self)


class GLM4MoEGroupedQueryAttention(GroupedQueryAttention):
    """GLM uses bias on Q/K/V projections, but not on the output projection."""

    config: GLM4MoEGroupedQueryAttentionConfig
    rope: RoPE

    def __init__(self, config: GLM4MoEGroupedQueryAttentionConfig):
        super().__init__(config=config)


@attrs.define(slots=False)
class GLM4MoEDenseTransformerBlockConfig(
    DenseTransformerBlockConfigBase["DenseTransformerBlock"]
):
    pre_attn_norm: GLM4MoERMSNormConfig = attrs.field(
        factory=GLM4MoERMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: GLM4MoEGroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: GLM4MoERMSNormConfig = attrs.field(
        factory=GLM4MoERMSNormConfig,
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
    ) -> "DenseTransformerBlock":
        return DenseTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


@attrs.define(slots=False)
class GLM4MoERouterConfig(TopKRouterConfig):
    bias: Literal[False] = False
    gating: Literal["sigmoid"] = "sigmoid"
    router_dtype: Literal["float32"] = "float32"
    bias_correction: Literal[True] = True
    bias_update_factor: float = 0.0


@attrs.define(slots=False)
class GLM4SharedExpertConfig(SharedExpertSwiGLUConfig):
    def build_module(self) -> "GLM4SharedExpert":
        return GLM4SharedExpert(self)


class GLM4SharedExpert(SharedExpertGatedMLP):
    hf_prefix = "shared_experts."


@attrs.define(slots=False)
class GLM4MoEConfig(MoEConfig):
    bias: Literal[False] = False
    router: GLM4MoERouterConfig = attrs.field(
        factory=GLM4MoERouterConfig,
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    experts: MoESwiGLUConfig = attrs.field(
        factory=MoESwiGLUConfig,  # type: ignore[arg-type]
        converter=attrs.Converter(fill_experts_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    shared_expert: GLM4SharedExpertConfig = attrs.field(
        factory=GLM4SharedExpertConfig,  # type: ignore[arg-type]
        converter=attrs.Converter(fill_shared_expert_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=attrs.validators.instance_of(GLM4SharedExpertConfig),
    )


@attrs.define(slots=False)
class GLM4MoESparseTransformerBlockConfig(
    SparseTransformerBlockConfigBase["SparseTransformerBlock"]
):
    pre_attn_norm: GLM4MoERMSNormConfig = attrs.field(
        factory=GLM4MoERMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: GLM4MoEGroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: GLM4MoERMSNormConfig = attrs.field(
        factory=GLM4MoERMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: GLM4MoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "SparseTransformerBlock":
        return SparseTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


@attrs.define(slots=False)
class GLM4MoETransformerConfig(TransformerConfigBase["Transformer"]):
    bias: Literal[False] = False
    first_k_dense_replace: int = 1
    dense_block: GLM4MoEDenseTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    sparse_block: GLM4MoESparseTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: GLM4MoERMSNormConfig = attrs.field(
        factory=GLM4MoERMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    load_balancing_loss: LoadBalancingLossConfig | None = attrs.field(
        factory=lambda: LoadBalancingLossConfig(coef=1e-3),
        validator=validate_load_balancing_loss,
    )

    def _blocks_for_flops(
        self,
    ) -> Sequence[
        GLM4MoEDenseTransformerBlockConfig | GLM4MoESparseTransformerBlockConfig
    ]:
        return tuple(
            self.dense_block if i < self.first_k_dense_replace else self.sparse_block
            for i in range(self.num_layers)
        )

    @property
    def blocks(
        self,
    ) -> Sequence[
        GLM4MoEDenseTransformerBlockConfig | GLM4MoESparseTransformerBlockConfig
    ]:
        return [
            copy.deepcopy(
                self.dense_block
                if i < self.first_k_dense_replace
                else self.sparse_block,
            )
            for i in range(self.num_layers)
        ]

    @property
    def attention_mask_spec(self) -> tuple[AttentionMaskConfigRegistry, bool]:
        attention = self.dense_block.attention
        return attention.attention_mask_config, attention.causal

    def __attrs_post_init__(self) -> None:
        if not 0 <= self.first_k_dense_replace <= self.num_layers:
            raise ValueError("first_k_dense_replace must be between 0 and num_layers")
        require_uniform_norm_eps(
            (
                self.norm,
                self.dense_block.pre_attn_norm,
                self.dense_block.pre_ffn_norm,
                self.sparse_block.pre_attn_norm,
                self.sparse_block.pre_ffn_norm,
            ),
            model_name="GLM-4.5-Air",
        )

    def build_module(self) -> "Transformer":
        return Transformer(self)


@attrs.define(slots=False)
class GLM4MoELanguageModelConfig(
    LanguageModelConfigBase["GLM4MoELanguageModel"],
    HFConfigConvertible[Glm4MoeConfig],
):
    type: ClassVar = "GLM-4-MoE"
    transformer: GLM4MoETransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: Glm4MoeConfig, /) -> Self:
        rope_parameters = require_default_rope_parameters(
            hf_config.rope_parameters, model_name="GLM-4.5-Air"
        )
        check_common_hf_import_constraints(
            model_name="GLM-4.5-Air",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        if hf_config.use_qk_norm:
            raise ValueError("GLM-4.5-Air YDT model does not support QK norm")
        if not hf_config.norm_topk_prob:
            raise ValueError("GLM-4.5-Air YDT model requires normalized top-k weights")
        if (hf_config.n_group, hf_config.topk_group) != (1, 1):
            raise ValueError("GLM-4.5-Air YDT model only supports ungrouped routing")
        if hf_config.routed_scaling_factor != 1.0:
            raise ValueError("GLM-4.5-Air YDT model requires routed_scaling_factor=1")
        if hf_config.n_shared_experts != 1:
            raise ValueError(
                "GLM-4.5-Air YDT model currently supports one shared expert"
            )

        def make_norm() -> GLM4MoERMSNormConfig:
            return GLM4MoERMSNormConfig(eps=hf_config.rms_norm_eps)

        attention = GLM4MoEGroupedQueryAttentionConfig(
            n_heads=hf_config.num_attention_heads,
            n_kv_heads=hf_config.num_key_value_heads,
            head_dim=cast("int", hf_config.head_dim),
            rope=GLM4MoERoPEConfig(
                theta=cast("float", rope_parameters["rope_theta"]),
                partial_rotary_factor=cast(
                    "float", rope_parameters.get("partial_rotary_factor", 0.5)
                ),
            ),
        )
        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=GLM4MoETransformerConfig(
                num_layers=hf_config.num_hidden_layers,
                first_k_dense_replace=hf_config.first_k_dense_replace,
                dense_block=GLM4MoEDenseTransformerBlockConfig(
                    pre_attn_norm=make_norm(),
                    attention=attention,
                    pre_ffn_norm=make_norm(),
                    feed_forward=SwiGLUConfig(hidden_dim=hf_config.intermediate_size),
                ),
                sparse_block=GLM4MoESparseTransformerBlockConfig(
                    num_experts=hf_config.n_routed_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    attention=attention,
                    pre_ffn_norm=make_norm(),
                    feed_forward=GLM4MoEConfig(
                        router=GLM4MoERouterConfig(),
                        experts=MoESwiGLUConfig(
                            hidden_dim=hf_config.moe_intermediate_size
                        ),
                        shared_expert=GLM4SharedExpertConfig(
                            hidden_dim=hf_config.moe_intermediate_size
                        ),
                    ),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> Glm4MoeConfig:
        transformer = self.transformer
        attention = transformer.sparse_block.attention
        moe = transformer.sparse_block.feed_forward
        return Glm4MoeConfig(  # type: ignore[call-arg]
            architectures=["Glm4MoeForCausalLM"],
            attention_bias=True,
            attention_dropout=0.0,
            head_dim=attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            intermediate_size=transformer.dense_block.feed_forward.hidden_dim,
            max_position_embeddings=131072,
            moe_intermediate_size=moe.experts.hidden_dim,
            n_group=1,
            n_routed_experts=transformer.sparse_block.num_experts,
            n_shared_experts=1,
            norm_topk_prob=True,
            num_attention_heads=attention.n_heads,
            num_experts_per_tok=transformer.sparse_block.top_k,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=attention.n_kv_heads,
            first_k_dense_replace=transformer.first_k_dense_replace,
            # Transformers currently annotates this float field as int.
            rms_norm_eps=cast("Any", transformer.norm.eps),
            rope_parameters={
                "partial_rotary_factor": attention.rope.partial_rotary_factor,
                "rope_theta": attention.rope.theta,
                "rope_type": "default",
            },
            routed_scaling_factor=1.0,
            tie_word_embeddings=False,
            topk_group=1,
            use_cache=True,
            use_qk_norm=False,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "GLM4MoELanguageModel":
        return GLM4MoELanguageModel(self)


class GLM4MoELanguageModel(LanguageModel):
    transformer: Transformer
    config: GLM4MoELanguageModelConfig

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
        config_dict.update(bos_token_id=bos_token_id, eos_token_id=eos_token_id)
        return config_dict


@attrs.define(slots=False)
class GLM4MoEDebugLanguageModelConfig(GLM4MoELanguageModelConfig):
    type: ClassVar = "GLM-4.5-Air-debug"
    dim: int = 256
    num_token_embeddings: int = 1024
    transformer: GLM4MoETransformerConfig = attrs.field(
        factory=lambda: GLM4MoETransformerConfig(
            num_layers=4,
            first_k_dense_replace=1,
            dense_block=GLM4MoEDenseTransformerBlockConfig(
                attention=GLM4MoEGroupedQueryAttentionConfig(
                    n_heads=8, n_kv_heads=2, head_dim=32
                ),
                feed_forward=SwiGLUConfig(hidden_dim=512),
            ),
            sparse_block=GLM4MoESparseTransformerBlockConfig(
                num_experts=8,
                top_k=2,
                attention=GLM4MoEGroupedQueryAttentionConfig(
                    n_heads=8, n_kv_heads=2, head_dim=32
                ),
                feed_forward=GLM4MoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=GLM4SharedExpertConfig(hidden_dim=128),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class GLM45AirLanguageModelConfig(GLM4MoELanguageModelConfig):
    type: ClassVar = "GLM-4.5-Air"
    dim: int = 4096
    num_token_embeddings: int = 151552
    transformer: GLM4MoETransformerConfig = attrs.field(
        factory=lambda: GLM4MoETransformerConfig(
            num_layers=46,
            first_k_dense_replace=1,
            dense_block=GLM4MoEDenseTransformerBlockConfig(
                attention=GLM4MoEGroupedQueryAttentionConfig(
                    n_heads=96, n_kv_heads=8, head_dim=128
                ),
                feed_forward=SwiGLUConfig(hidden_dim=10944),
            ),
            sparse_block=GLM4MoESparseTransformerBlockConfig(
                num_experts=128,
                top_k=8,
                attention=GLM4MoEGroupedQueryAttentionConfig(
                    n_heads=96, n_kv_heads=8, head_dim=128
                ),
                feed_forward=GLM4MoEConfig(
                    experts=MoESwiGLUConfig(hidden_dim=1408),
                    shared_expert=GLM4SharedExpertConfig(hidden_dim=1408),
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

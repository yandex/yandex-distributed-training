from typing import Any, ClassVar, Literal, Self

import attrs
from transformers.models.qwen3_next.configuration_qwen3_next import (
    Qwen3NextConfig as HFQwen3NextConfig,
)

from ydt_core.nn.models.hf.config import (
    HFConfigConvertible,
    check_common_hf_import_constraints,
    hf_layer_types_to_ydt_full_attention_layers,
    require_default_rope_parameters,
    ydt_full_attention_layers_to_hf_layer_types,
)
from ydt_core.nn.models.language_model import fill_transformer_defaults
from ydt_core.nn.modules.attention.gdn import (
    GatedDeltaNet,
    GatedDeltaNetConfigBase,
    fill_o_norm_defaults,
)
from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttention,
    GroupedQueryAttentionConfigBase,
    fill_qk_norm_defaults,
    fill_rope_defaults,
)
from ydt_core.nn.modules.block import (
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_sparse_feed_forward_defaults,
    validate_sparse_feed_forward,
)
from ydt_core.nn.modules.block import (
    fill_norm_defaults as fill_block_norm_defaults,
)
from ydt_core.nn.modules.moe import (
    MoEConfig,
    fill_experts_defaults,
    fill_router_defaults,
    fill_shared_expert_defaults,
)
from ydt_core.nn.modules.moe.experts import MoESwiGLUConfig, SharedExpertSwiGLUConfig
from ydt_core.nn.modules.moe.router import (
    LoadBalancingLossConfig,
    TopKRouterConfig,
)
from ydt_core.nn.modules.norm import (
    RMSNorm,
    RMSNormConfig,
    require_uniform_norm_eps,
)
from ydt_core.nn.modules.rope import RoPE, RoPEConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    Transformer,
    TransformerBlockDict,
    fill_sparse_block_defaults,
    validate_load_balancing_loss,
)
from ydt_core.nn.modules.transformer import (
    fill_norm_defaults as fill_transformer_norm_defaults,
)

from .language_model import (
    LanguageModel,
    LanguageModelConfigBase,
)


@attrs.define(slots=False)
class Qwen3MoENextRMSNormConfig(RMSNormConfig):
    eps: float = 1e-6
    zero_centered: Literal[True] = True


@attrs.define(slots=False)
class Qwen3MoENextOutputRMSNormConfig(RMSNormConfig):
    eps: float = 1e-6
    zero_centered: Literal[False] = False


@attrs.define(slots=False)
class Qwen3MoENextRoPEConfig(RoPEConfig):
    interleaved: Literal[False] = False
    partial_rotary_factor: float = 0.25
    theta: float = 10000000.0


@attrs.define(slots=False)
class Qwen3MoENextGatedSharedExpertSwiGLUConfig(SharedExpertSwiGLUConfig):
    bias: Literal[False] = False
    shared_expert_gate: Literal[True] = True


@attrs.define(slots=False)
class Qwen3MoENextRouterConfig(TopKRouterConfig):
    bias: Literal[False] = False
    gating: Literal["softmax"] = "softmax"
    bias_correction: Literal[False] = False


@attrs.define(slots=False)
class Qwen3MoENextMoEConfig(MoEConfig):
    bias: Literal[False] = False
    router: Qwen3MoENextRouterConfig = attrs.field(
        factory=Qwen3MoENextRouterConfig,
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    experts: MoESwiGLUConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_experts_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    shared_expert: Qwen3MoENextGatedSharedExpertSwiGLUConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_shared_expert_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class Qwen3MoENextGatedDeltaNetConfig(
    GatedDeltaNetConfigBase["Qwen3MoENextGatedDeltaNet"]
):
    bias: Literal[False] = False
    o_norm: Qwen3MoENextOutputRMSNormConfig = attrs.field(
        factory=Qwen3MoENextOutputRMSNormConfig,
        converter=attrs.Converter(fill_o_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "Qwen3MoENextGatedDeltaNet":
        return Qwen3MoENextGatedDeltaNet(self)


class Qwen3MoENextGatedDeltaNet(GatedDeltaNet):
    config: Qwen3MoENextGatedDeltaNetConfig
    hf_input_projections: ClassVar = {
        "in_proj_qkvz": ("q_proj", "k_proj", "v_proj", "g_proj"),
        "in_proj_ba": ("b_proj", "a_proj"),
    }

    def __init__(self, config: Qwen3MoENextGatedDeltaNetConfig):
        super().__init__(config=config)
        self.hf_input_heads = config.num_k_heads

    o_norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoENextGatedGroupedQueryAttentionConfig(
    GroupedQueryAttentionConfigBase["Qwen3MoENextGatedGroupedQueryAttention"]
):
    bias: Literal[False] = False
    rope: Qwen3MoENextRoPEConfig = attrs.field(
        factory=Qwen3MoENextRoPEConfig,
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    qk_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_qk_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    causal: Literal[True] = True
    gated: Literal[True] = True

    def build_module(self) -> "Qwen3MoENextGatedGroupedQueryAttention":
        return Qwen3MoENextGatedGroupedQueryAttention(self)


class Qwen3MoENextGatedGroupedQueryAttention(GroupedQueryAttention):
    config: Qwen3MoENextGatedGroupedQueryAttentionConfig

    def __init__(self, config: Qwen3MoENextGatedGroupedQueryAttentionConfig):
        super().__init__(config=config)

    rope: RoPE
    q_norm: RMSNorm
    k_norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoENextLinearTransformerBlockConfig(
    SparseTransformerBlockConfigBase["Qwen3MoENextLinearTransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen3MoENextGatedDeltaNetConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: Qwen3MoENextMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Qwen3MoENextLinearTransformerBlock":
        return Qwen3MoENextLinearTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen3MoENextLinearTransformerBlock(SparseTransformerBlock):
    config: Qwen3MoENextLinearTransformerBlockConfig

    def __init__(
        self,
        config: Qwen3MoENextLinearTransformerBlockConfig,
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
    attention: Qwen3MoENextGatedDeltaNet
    pre_ffn_norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoENextGQATransformerBlockConfig(
    SparseTransformerBlockConfigBase["Qwen3MoENextGQATransformerBlock"]
):
    pre_attn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    attention: Qwen3MoENextGatedGroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_block_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: Qwen3MoENextMoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Qwen3MoENextGQATransformerBlock":
        return Qwen3MoENextGQATransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen3MoENextGQATransformerBlock(SparseTransformerBlock):
    config: Qwen3MoENextGQATransformerBlockConfig

    def __init__(
        self,
        config: Qwen3MoENextGQATransformerBlockConfig,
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
    attention: Qwen3MoENextGatedGroupedQueryAttention
    pre_ffn_norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoENextTransformerConfig(
    HybridBlockTransformerConfigBase[
        Qwen3MoENextGQATransformerBlockConfig,
        Qwen3MoENextLinearTransformerBlockConfig,
        "Qwen3MoENextTransformer",
    ]
):
    bias: Literal[False] = False
    full_attention_block: Qwen3MoENextGQATransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: Qwen3MoENextLinearTransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: Qwen3MoENextRMSNormConfig = attrs.field(
        factory=Qwen3MoENextRMSNormConfig,
        converter=attrs.Converter(fill_transformer_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    load_balancing_loss: LoadBalancingLossConfig | None = attrs.field(
        factory=lambda: LoadBalancingLossConfig(coef=1e-3),
        validator=validate_load_balancing_loss,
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
            model_name="Qwen3-MoE-Next",
        )

        full_feed_forward = self.full_attention_block.feed_forward
        linear_feed_forward = self.linear_attention_block.feed_forward
        if full_feed_forward != linear_feed_forward:
            raise ValueError(
                "Qwen3-MoE-Next requires the same MoE config in full-attention "
                "and linear-attention blocks"
            )

    def build_module(self) -> "Qwen3MoENextTransformer":
        return Qwen3MoENextTransformer(self)


class Qwen3MoENextTransformer(Transformer):
    config: Qwen3MoENextTransformerConfig

    def __init__(self, config: Qwen3MoENextTransformerConfig):
        super().__init__(config=config)

    blocks: TransformerBlockDict[
        Qwen3MoENextGQATransformerBlock | Qwen3MoENextLinearTransformerBlock
    ]
    norm: RMSNorm


@attrs.define(slots=False)
class Qwen3MoENextLanguageModelConfig(
    LanguageModelConfigBase["Qwen3MoENextLanguageModel"],
    HFConfigConvertible[HFQwen3NextConfig],
):
    type: ClassVar = "Qwen3-MoE-Next"
    transformer: Qwen3MoENextTransformerConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @classmethod
    def from_hf_config(cls, hf_config: HFQwen3NextConfig, /) -> Self:
        rope_parameters = require_default_rope_parameters(
            hf_config.rope_parameters, model_name="Qwen3-MoE-Next"
        )
        check_common_hf_import_constraints(
            model_name="Qwen3-MoE-Next",
            hidden_act=hf_config.hidden_act,
            attention_dropout=hf_config.attention_dropout,
            tie_word_embeddings=hf_config.tie_word_embeddings,
        )
        if hf_config.attention_bias:
            raise ValueError(
                "Qwen3-MoE-Next HF conversion does not support gated attention bias"
            )
        if hf_config.decoder_sparse_step != 1 or hf_config.mlp_only_layers:
            raise ValueError("Qwen3-MoE-Next YDT model requires every layer to use MoE")
        if not hf_config.norm_topk_prob:
            raise ValueError(
                "Qwen3-MoE-Next YDT model requires normalized top-k weights"
            )

        num_layers = hf_config.num_hidden_layers
        full_attention_layers = hf_layer_types_to_ydt_full_attention_layers(
            hf_config.layer_types, num_layers=num_layers
        )

        def make_norm() -> Qwen3MoENextRMSNormConfig:
            return Qwen3MoENextRMSNormConfig(
                eps=hf_config.rms_norm_eps,
            )

        def make_output_norm() -> Qwen3MoENextOutputRMSNormConfig:
            return Qwen3MoENextOutputRMSNormConfig(
                eps=hf_config.rms_norm_eps,
            )

        def make_feed_forward() -> Qwen3MoENextMoEConfig:
            return Qwen3MoENextMoEConfig(
                num_experts=hf_config.num_experts,
                top_k=hf_config.num_experts_per_tok,
                router=Qwen3MoENextRouterConfig(),
                experts=MoESwiGLUConfig(
                    hidden_dim=hf_config.moe_intermediate_size,
                ),
                shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                    hidden_dim=hf_config.shared_expert_intermediate_size,
                ),
            )

        return cls(
            dim=hf_config.hidden_size,
            num_token_embeddings=hf_config.vocab_size,
            base_init_std=hf_config.initializer_range,
            transformer=Qwen3MoENextTransformerConfig(
                num_layers=num_layers,
                full_attention_layers=full_attention_layers,
                # None and zero disable the auxiliary loss.
                load_balancing_loss=(
                    LoadBalancingLossConfig(coef=hf_config.router_aux_loss_coef)
                    if hf_config.router_aux_loss_coef
                    else None
                ),
                full_attention_block=Qwen3MoENextGQATransformerBlockConfig(
                    num_experts=hf_config.num_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                        n_heads=hf_config.num_attention_heads,
                        n_kv_heads=hf_config.num_key_value_heads,
                        head_dim=hf_config.head_dim,
                        qk_norm=make_norm(),
                        rope=Qwen3MoENextRoPEConfig(
                            theta=rope_parameters["rope_theta"],
                            partial_rotary_factor=rope_parameters[
                                "partial_rotary_factor"
                            ],
                        ),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                ),
                linear_attention_block=Qwen3MoENextLinearTransformerBlockConfig(
                    num_experts=hf_config.num_experts,
                    top_k=hf_config.num_experts_per_tok,
                    pre_attn_norm=make_norm(),
                    attention=Qwen3MoENextGatedDeltaNetConfig(
                        num_k_heads=hf_config.linear_num_key_heads,
                        num_v_heads=hf_config.linear_num_value_heads,
                        head_k_dim=hf_config.linear_key_head_dim,
                        head_v_dim=hf_config.linear_value_head_dim,
                        conv_kernel_size=hf_config.linear_conv_kernel_dim,
                        o_norm=make_output_norm(),
                    ),
                    pre_ffn_norm=make_norm(),
                    feed_forward=make_feed_forward(),
                ),
                norm=make_norm(),
            ),
        )

    def to_hf_config(self) -> HFQwen3NextConfig:
        transformer = self.transformer
        full_attention_block = transformer.full_attention_block
        full_attention = full_attention_block.attention
        linear_attention_block = transformer.linear_attention_block
        linear_attention = linear_attention_block.attention
        full_feed_forward = full_attention_block.feed_forward
        layer_types = ydt_full_attention_layers_to_hf_layer_types(
            num_layers=transformer.num_layers,
            full_attention_layers=transformer.full_attention_layers,
        )

        rope = full_attention.rope
        return HFQwen3NextConfig(
            architectures=["Qwen3NextForCausalLM"],
            attention_bias=full_attention.bias,
            attention_dropout=0.0,
            decoder_sparse_step=1,
            head_dim=full_attention.head_dim,
            hidden_act="silu",
            hidden_size=self.dim,
            initializer_range=self.base_init_std,
            layer_types=layer_types,
            linear_conv_kernel_dim=linear_attention.conv_kernel_size,
            linear_key_head_dim=linear_attention.head_k_dim,
            linear_num_key_heads=linear_attention.num_k_heads,
            linear_num_value_heads=linear_attention.num_v_heads,
            linear_value_head_dim=linear_attention.head_v_dim,
            max_position_embeddings=262144,
            mlp_only_layers=[],
            moe_intermediate_size=full_feed_forward.experts.hidden_dim,
            norm_topk_prob=True,
            num_attention_heads=full_attention.n_heads,
            num_experts=self.transformer.full_attention_block.num_experts,
            num_experts_per_tok=self.transformer.full_attention_block.top_k,
            num_hidden_layers=transformer.num_layers,
            num_key_value_heads=full_attention.n_kv_heads,
            output_router_logits=False,
            rms_norm_eps=transformer.norm.eps,
            rope_parameters={
                "partial_rotary_factor": rope.partial_rotary_factor,
                "rope_theta": rope.theta,
                "rope_type": "default",
            },
            router_aux_loss_coef=(
                transformer.load_balancing_loss.coef
                if transformer.load_balancing_loss is not None
                else 0.0
            ),
            shared_expert_intermediate_size=(
                full_feed_forward.shared_expert.hidden_dim
            ),
            tie_word_embeddings=False,
            use_cache=False,
            vocab_size=self.num_token_embeddings,
        )

    def build_module(self) -> "Qwen3MoENextLanguageModel":
        return Qwen3MoENextLanguageModel(self)


class Qwen3MoENextLanguageModel(LanguageModel):
    config: Qwen3MoENextLanguageModelConfig

    def __init__(self, config: Qwen3MoENextLanguageModelConfig):
        super().__init__(config=config)

    transformer: Qwen3MoENextTransformer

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
class Qwen3MoENextDebugLanguageModelConfig(Qwen3MoENextLanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-Next-debug"
    dim: int = 256
    num_token_embeddings: int = 151936
    transformer: Qwen3MoENextTransformerConfig = attrs.field(
        factory=lambda: Qwen3MoENextTransformerConfig(
            num_layers=6,
            full_attention_layers=[i for i in range(6) if (i + 1) % 3 == 0],
            full_attention_block=Qwen3MoENextGQATransformerBlockConfig(
                num_experts=32,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
                attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=4,
                    head_dim=128,
                ),
            ),
            linear_attention_block=Qwen3MoENextLinearTransformerBlockConfig(
                num_experts=32,
                top_k=8,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=128),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=128
                    ),
                ),
                attention=Qwen3MoENextGatedDeltaNetConfig(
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
class Qwen3MoENext80BA3BLanguageModelConfig(Qwen3MoENextLanguageModelConfig):
    type: ClassVar = "Qwen3-MoE-Next-80B-A3B"
    dim: int = 2048
    num_token_embeddings: int = 151936
    transformer: Qwen3MoENextTransformerConfig = attrs.field(
        factory=lambda: Qwen3MoENextTransformerConfig(
            num_layers=48,
            full_attention_layers=[i for i in range(48) if (i + 1) % 4 == 0],
            full_attention_block=Qwen3MoENextGQATransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=Qwen3MoENextGatedGroupedQueryAttentionConfig(
                    n_kv_heads=2,
                    n_heads=16,
                    head_dim=256,
                ),
            ),
            linear_attention_block=Qwen3MoENextLinearTransformerBlockConfig(
                num_experts=512,
                top_k=10,
                feed_forward=Qwen3MoENextMoEConfig(
                    router=Qwen3MoENextRouterConfig(),
                    experts=MoESwiGLUConfig(hidden_dim=512),
                    shared_expert=Qwen3MoENextGatedSharedExpertSwiGLUConfig(
                        hidden_dim=512
                    ),
                ),
                attention=Qwen3MoENextGatedDeltaNetConfig(
                    num_k_heads=16,
                    num_v_heads=32,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                ),
            ),
        ),
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
